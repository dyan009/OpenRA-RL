"""Server-side trajectory recording for world-model training (format v2).

The recorder stores action-conditioned transitions at the exact points where
the game state changes::

    state_t --commands_t / actual_dt_t--> state_{t+1}

Unlike v1, each transition owns both spatial endpoints. A shard with ``N``
transitions stores ``N+1`` states, so terminal frames and shard boundaries are
explicit and do not depend on the next shard.

On-disk layout (one directory per episode)::

    <output_dir>/<timestamp>-<episode_id>/
        meta.json
        shard_00000/
            spatial.npy        (N+1, C, H, W) float16
            scalars.npy        (N+1, K)       float32
            state_ticks.npy    (N+1,)         int64
            entities.jsonl     N+1 lines
            transitions.jsonl  N lines
            rewards.npy        (N, 2)         float32  [engine, shaped]
            reward_valid.npy   (N, 2)         bool
            reward_vector.jsonl N lines
            terminated.npy     (N,)           bool
            truncated.npy      (N,)           bool
            checksums.json
            COMMITTED
        shard_00001/
            ...

Shards are written to ``shard_XXXXX.partial`` and atomically renamed after
all arrays, JSONL files, checksums, and the ``COMMITTED`` marker are complete.
Readers must ignore directories without ``COMMITTED``.

Spatial tensors are channels-first float16. The C# serializer produces
channels-last (H, W, C), so the recorder transposes them once here.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np

logger = logging.getLogger(__name__)

SPATIAL_CHANNELS = 9
RECORDING_VERSION = 2

# Order is part of the on-disk format. Do not reorder without bumping
# RECORDING_VERSION; training reads these names from meta.json.
SCALAR_KEYS = [
    "cash",
    "ore",
    "power_provided",
    "power_drained",
    "resource_capacity",
    "harvester_count",
    "units_killed",
    "units_lost",
    "buildings_killed",
    "buildings_lost",
    "army_value",
    "active_unit_count",
    "kills_cost",
    "deaths_cost",
    "assets_value",
    "experience",
    "order_count",
    "own_units",
    "own_buildings",
    "visible_enemies",
    "visible_enemy_buildings",
    "explored_percent",
]

REWARD_KEYS = ["engine", "shaped"]


def _command_to_dict(command: Any) -> dict:
    """Normalize a CommandModel / dict into a JSON-safe command dict."""
    if hasattr(command, "model_dump"):
        data = command.model_dump()
    elif isinstance(command, dict):
        data = dict(command)
    else:
        data = dict(getattr(command, "__dict__", {}))

    action = data.get("action")
    if action is not None:
        data["action"] = getattr(action, "value", action)
    return data


def _decode_spatial(obs: Optional[dict]) -> Optional[np.ndarray]:
    """Decode a base64 spatial tensor into channels-first float16."""
    if not obs:
        return None

    encoded = obs.get("spatial_map") or ""
    if not encoded:
        return None

    map_info = obs.get("map_info") or {}
    width = int(map_info.get("width", 0))
    height = int(map_info.get("height", 0))
    channels = int(obs.get("spatial_channels", 0) or 0)
    if width <= 0 or height <= 0 or channels <= 0:
        return None

    try:
        raw = base64.b64decode(encoded)
    except Exception:
        return None

    expected = width * height * channels
    if len(raw) != expected * 4:
        logger.debug(
            "Spatial payload size mismatch: got %d bytes, expected %d (%dx%dx%d)",
            len(raw),
            expected * 4,
            width,
            height,
            channels,
        )
        return None

    # C# writes a little-endian float[] in channels-last (H, W, C) order.
    arr = np.frombuffer(raw, dtype="<f4")
    arr = arr.reshape(height, width, channels).transpose(2, 0, 1)
    return arr.astype(np.float16, copy=False)


def _extract_scalars(obs: Optional[dict]) -> np.ndarray:
    """Flatten the parts of an observation that are useful for probes."""
    obs = obs or {}
    economy = obs.get("economy") or {}
    military = obs.get("military") or {}

    values = [
        economy.get("cash", 0),
        economy.get("ore", 0),
        economy.get("power_provided", 0),
        economy.get("power_drained", 0),
        economy.get("resource_capacity", 0),
        economy.get("harvester_count", 0),
        military.get("units_killed", 0),
        military.get("units_lost", 0),
        military.get("buildings_killed", 0),
        military.get("buildings_lost", 0),
        military.get("army_value", 0),
        military.get("active_unit_count", 0),
        military.get("kills_cost", 0),
        military.get("deaths_cost", 0),
        military.get("assets_value", 0),
        military.get("experience", 0),
        military.get("order_count", 0),
        len(obs.get("units") or []),
        len(obs.get("buildings") or []),
        len(obs.get("visible_enemies") or []),
        len(obs.get("visible_enemy_buildings") or []),
        float(obs.get("explored_percent", 0.0) or 0.0),
    ]
    return np.asarray(values, dtype=np.float32)


def _extract_entities(obs: Optional[dict]) -> dict:
    """Return the structured entities needed to resolve command subjects.

    Spatial density channels are not enough to distinguish unit types, health,
    production, or exact actor identities. The first model version may not use
    every field, but storing them avoids a full re-collection later.
    """
    obs = obs or {}

    def _unit(u: dict) -> dict:
        return {
            "actor_id": u.get("actor_id"),
            "type": u.get("type", ""),
            "cell_x": u.get("cell_x", 0),
            "cell_y": u.get("cell_y", 0),
            "hp_percent": u.get("hp_percent", 1.0),
            "can_attack": bool(u.get("can_attack", False)),
            "is_idle": bool(u.get("is_idle", True)),
            "current_activity": u.get("current_activity", ""),
            "stance": u.get("stance", 0),
            "facing": u.get("facing", 0),
        }

    def _building(b: dict) -> dict:
        return {
            "actor_id": b.get("actor_id"),
            "type": b.get("type", ""),
            "cell_x": b.get("cell_x", 0),
            "cell_y": b.get("cell_y", 0),
            "hp_percent": b.get("hp_percent", 1.0),
            "is_producing": bool(b.get("is_producing", False)),
            "production_progress": b.get("production_progress", 0.0),
            "producing_item": b.get("producing_item", ""),
            "is_powered": bool(b.get("is_powered", True)),
            "can_produce": list(b.get("can_produce") or []),
        }

    def _production(item: dict) -> dict:
        return {
            "queue_type": item.get("queue_type", ""),
            "item": item.get("item", ""),
            "progress": float(item.get("progress", 0.0) or 0.0),
            "remaining_ticks": int(item.get("remaining_ticks", 0) or 0),
            "remaining_cost": int(item.get("remaining_cost", 0) or 0),
            "paused": bool(item.get("paused", False)),
        }

    return {
        "tick": int(obs.get("tick", 0) or 0),
        "units": [_unit(u) for u in (obs.get("units") or [])],
        "buildings": [_building(b) for b in (obs.get("buildings") or [])],
        "production": [_production(p) for p in (obs.get("production") or [])],
        "available_production": list(obs.get("available_production") or []),
        "visible_enemies": [_unit(u) for u in (obs.get("visible_enemies") or [])],
        "visible_enemy_buildings": [
            _building(b) for b in (obs.get("visible_enemy_buildings") or [])
        ],
    }


def _sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


class TrajectoryRecorder:
    """Append-only recorder with one episode directory and atomic shards."""

    def __init__(self, config: Any, session_id: str = "", log: Optional[logging.Logger] = None):
        self.enabled = bool(getattr(config, "enabled", False))
        self.output_dir = Path(os.path.expanduser(getattr(config, "output_dir", "~/.openra-rl/trajectories")))
        self.shard_size = max(1, int(getattr(config, "shard_size", 256) or 256))
        self.min_tick_delta = int(getattr(config, "min_tick_delta", 1) or 0)
        self.max_frames = int(getattr(config, "max_frames_per_episode", 0) or 0)
        self.store_spatial = bool(getattr(config, "store_spatial", True))
        self.session_id = session_id
        self.log = log or logger

        self._lock = threading.RLock()
        self._episode_dir: Optional[Path] = None
        self._meta: dict = {}
        self._states: list[dict] = []
        self._transitions: list[dict] = []
        self._rewards: list[tuple[float, float]] = []
        self._reward_valid: list[tuple[bool, bool]] = []
        self._reward_vectors: list[Optional[dict]] = []
        self._terminated: list[bool] = []
        self._truncated: list[bool] = []
        self._shard_index = 0
        self._total_frames = 0
        self._warned_missing_spatial = False

        if self.enabled:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            self.log.info("Trajectory recording enabled -> %s", self.output_dir)

    # ── Episode lifecycle ────────────────────────────────────────────

    def start_episode(
        self,
        episode_id: str,
        session_id: str = "",
        map_name: str = "",
        extra: Optional[dict] = None,
    ) -> Optional[Path]:
        """Begin a new episode directory, finalizing any previous one."""
        if not self.enabled:
            return None

        with self._lock:
            if self._episode_dir is not None:
                self._finish_locked(result="aborted", status="aborted")

            stamp = time.strftime("%Y%m%d-%H%M%S")
            suffix = (episode_id or "episode")[:8]
            base = f"{stamp}-{suffix}"
            episode_dir = self.output_dir / base
            counter = 1
            while episode_dir.exists():
                episode_dir = self.output_dir / f"{base}-{counter}"
                counter += 1
            episode_dir.mkdir(parents=True, exist_ok=False)

            self._episode_dir = episode_dir
            self._shard_index = 0
            self._total_frames = 0
            self._reset_buffers()

            self._meta = {
                "version": RECORDING_VERSION,
                "episode_id": episode_id,
                "session_id": session_id,
                "map_name": map_name,
                "channels": SPATIAL_CHANNELS,
                "width": 0,
                "height": 0,
                "scalar_keys": list(SCALAR_KEYS),
                "reward_keys": list(REWARD_KEYS),
                "shard_size": self.shard_size,
                "frames": 0,
                "shards": 0,
                "status": "recording",
                "started_at": time.time(),
                "finished_at": None,
                "start_tick": None,
                "end_tick": None,
                "ticks": 0,
                "result": "",
            }
            if extra:
                self._meta.update(extra)
            self._write_meta_locked()
            self.log.info("Recording trajectory episode -> %s", episode_dir)
            return episode_dir

    def end_episode(self, result: str = "", status: str = "finished") -> None:
        """Flush buffered transitions and finalize metadata."""
        if not self.enabled:
            return
        with self._lock:
            self._finish_locked(result=result, status=status)

    def close(self) -> None:
        self.end_episode(status="closed")

    # ── Recording ───────────────────────────────────────────────────

    def record(
        self,
        obs_before: Optional[dict],
        obs_after: Optional[dict],
        commands: Optional[Iterable[Any]] = None,
        dt: Optional[int] = None,
        *,
        requested_ticks: Optional[int] = None,
        engine_reward: Optional[float] = None,
        shaped_reward: Optional[float] = None,
        reward_vector: Optional[dict] = None,
        command_source: str = "agent",
        policy_name: str = "",
        policy_phase: str = "",
        interrupted: bool = False,
        interrupt_reason: str = "",
        terminated: Optional[bool] = None,
        truncated: bool = False,
        end_reason: str = "",
    ) -> bool:
        """Record one transition. Returns True if a frame was written.

        ``actual_dt`` is always derived from the tick difference. ``dt`` is
        accepted for backward compatibility but is only used when tick metadata
        is missing.
        """
        if not self.enabled or self._episode_dir is None or not obs_before or not obs_after:
            return False

        with self._lock:
            if self.max_frames and self._total_frames >= self.max_frames:
                return False

            tick_before = int(obs_before.get("tick", 0) or 0)
            tick_after = int(obs_after.get("tick", tick_before) or tick_before)
            actual_dt = tick_after - tick_before
            if actual_dt < 0:
                self.log.warning(
                    "Skipping trajectory transition with negative tick delta: %d -> %d",
                    tick_before,
                    tick_after,
                )
                return False
            if actual_dt == 0 and not commands:
                return False
            if actual_dt == 0 and self.min_tick_delta > 0 and not commands:
                return False

            spatial_before = _decode_spatial(obs_before)
            spatial_after = _decode_spatial(obs_after)
            if spatial_before is None or spatial_after is None:
                if not self._warned_missing_spatial:
                    map_info = (obs_before.get("map_info") or {})
                    self.log.warning(
                        "Skipping trajectory frame: no decodable spatial tensor "
                        "(tick=%s, map=%sx%s, channels=%s)",
                        tick_before,
                        map_info.get("width"),
                        map_info.get("height"),
                        obs_before.get("spatial_channels"),
                    )
                    self._warned_missing_spatial = True
                return False

            if not self.store_spatial:
                spatial_before = np.zeros((spatial_before.shape[0], 1, 1), dtype=np.float16)
                spatial_after = np.zeros((spatial_after.shape[0], 1, 1), dtype=np.float16)

            if self._meta.get("width", 0) == 0:
                self._meta["width"] = int(spatial_before.shape[2])
                self._meta["height"] = int(spatial_before.shape[1])
                self._meta["channels"] = int(spatial_before.shape[0])
            if self._meta.get("start_tick") is None:
                self._meta["start_tick"] = tick_before

            # A tick gap means we lost observations (reset, skipped step, or a
            # recording failure). Never stitch across a gap.
            if self._states and self._states[-1]["tick"] != tick_before:
                if self._transitions:
                    self._flush_locked()
                # A tick gap must not inherit the previous shard's carry state.
                self._states = []

            state_before = {
                "tick": tick_before,
                "spatial": spatial_before,
                "scalars": _extract_scalars(obs_before),
                "entities": _extract_entities(obs_before),
            }
            state_after = {
                "tick": tick_after,
                "spatial": spatial_after,
                "scalars": _extract_scalars(obs_after),
                "entities": _extract_entities(obs_after),
            }

            if not self._states:
                self._states.append(state_before)
            elif self._states[-1]["tick"] != tick_before:
                self._states.append(state_before)

            state_index = len(self._states) - 1
            self._states.append(state_after)

            command_list = [_command_to_dict(c) for c in (commands or [])]
            transition_id = self._total_frames
            transition = {
                "transition_id": transition_id,
                "state_index": state_index,
                "next_state_index": state_index + 1,
                "tick_before": tick_before,
                "tick_after": tick_after,
                "requested_ticks": int(requested_ticks if requested_ticks is not None else (dt or actual_dt)),
                "actual_dt": actual_dt,
                "dt_zero": actual_dt == 0,
                "commands": command_list,
                "command_source": command_source,
                "policy_name": policy_name,
                "policy_phase": policy_phase,
                "interrupted": bool(interrupted),
                "interrupt_reason": interrupt_reason or "",
                "terminated": bool(terminated if terminated is not None else obs_after.get("done", False)),
                "truncated": bool(truncated),
                "end_reason": end_reason or "",
            }
            self._transitions.append(transition)
            self._rewards.append((
                float(engine_reward) if engine_reward is not None else float("nan"),
                float(shaped_reward) if shaped_reward is not None else float("nan"),
            ))
            self._reward_valid.append((engine_reward is not None, shaped_reward is not None))
            self._reward_vectors.append(reward_vector)
            self._terminated.append(transition["terminated"])
            self._truncated.append(transition["truncated"])

            self._total_frames += 1
            if len(self._transitions) >= self.shard_size:
                self._flush_locked()
            return True

    # ── Internals ───────────────────────────────────────────────────

    def _reset_buffers(self) -> None:
        self._states = []
        self._transitions = []
        self._rewards = []
        self._reward_valid = []
        self._reward_vectors = []
        self._terminated = []
        self._truncated = []

    def _flush_locked(self) -> None:
        if self._episode_dir is None or not self._transitions:
            return

        n = len(self._transitions)
        if len(self._states) != n + 1:
            raise RuntimeError(
                f"Corrupt recorder state: {len(self._states)} states for {n} transitions"
            )

        shard_name = f"shard_{self._shard_index:05d}"
        partial = self._episode_dir / f"{shard_name}.partial"
        final = self._episode_dir / shard_name
        if partial.exists():
            import shutil

            shutil.rmtree(partial)
        partial.mkdir(parents=True, exist_ok=False)

        spatial = np.stack([s["spatial"] for s in self._states], axis=0)
        np.save(partial / "spatial.npy", spatial)
        np.save(partial / "scalars.npy", np.stack([s["scalars"] for s in self._states], axis=0))
        np.save(partial / "state_ticks.npy", np.asarray([s["tick"] for s in self._states], dtype=np.int64))
        with open(partial / "entities.jsonl", "w", encoding="utf-8") as f:
            for state in self._states:
                f.write(json.dumps(state["entities"], separators=(",", ":")) + "\n")

        with open(partial / "transitions.jsonl", "w", encoding="utf-8") as f:
            for transition in self._transitions:
                f.write(json.dumps(transition, separators=(",", ":")) + "\n")

        np.save(partial / "rewards.npy", np.asarray(self._rewards, dtype=np.float32))
        np.save(partial / "reward_valid.npy", np.asarray(self._reward_valid, dtype=bool))
        with open(partial / "reward_vector.jsonl", "w", encoding="utf-8") as f:
            for vector in self._reward_vectors:
                f.write(json.dumps(vector, separators=(",", ":")) + "\n")
        np.save(partial / "terminated.npy", np.asarray(self._terminated, dtype=bool))
        np.save(partial / "truncated.npy", np.asarray(self._truncated, dtype=bool))

        checksums = {}
        for path in sorted(partial.iterdir()):
            if path.is_file():
                checksums[path.name] = _sha256_file(path)
        with open(partial / "checksums.json", "w", encoding="utf-8") as f:
            json.dump(checksums, f, indent=2)
        (partial / "COMMITTED").write_text("1\n", encoding="utf-8")

        if final.exists():
            import shutil

            shutil.rmtree(final)
        os.replace(partial, final)

        # Carry the final state into the next shard so sequence chains remain
        # valid across shard boundaries.
        carry = self._states[-1]
        self._states = [carry]
        self._transitions = []
        self._rewards = []
        self._reward_valid = []
        self._reward_vectors = []
        self._terminated = []
        self._truncated = []
        self._shard_index += 1

        self._meta["frames"] = self._total_frames
        self._meta["shards"] = self._shard_index
        if self._states:
            self._meta["end_tick"] = self._states[-1]["tick"]
        self._write_meta_locked()
        self.log.info("Flushed trajectory shard %s (%d transitions)", shard_name, n)

    def _finish_locked(self, result: str = "", status: str = "finished") -> None:
        if self._episode_dir is None:
            return
        self._flush_locked()
        self._meta["frames"] = self._total_frames
        self._meta["shards"] = self._shard_index
        self._meta["status"] = status
        self._meta["result"] = result or ""
        self._meta["finished_at"] = time.time()
        if self._meta.get("start_tick") is not None:
            end_tick = self._meta.get("end_tick")
            if end_tick is None and self._states:
                end_tick = self._states[-1]["tick"]
            self._meta["end_tick"] = end_tick
            if end_tick is not None:
                self._meta["ticks"] = max(0, int(end_tick) - int(self._meta["start_tick"]))
        self._write_meta_locked()
        self.log.info(
            "Finished trajectory episode %s (%d transitions, result=%r)",
            self._episode_dir.name,
            self._total_frames,
            result,
        )
        self._episode_dir = None
        self._meta = {}
        self._reset_buffers()
        self._total_frames = 0
        self._shard_index = 0

    def _write_meta_locked(self) -> None:
        if self._episode_dir is None:
            return
        tmp = self._episode_dir / "meta.json.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self._meta, f, indent=2)
        os.replace(tmp, self._episode_dir / "meta.json")
