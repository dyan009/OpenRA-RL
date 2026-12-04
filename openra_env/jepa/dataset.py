"""Dataset for action-conditioned JEPA training on recorded OpenRA trajectories.

Reads the v2 sharded layout written by
:class:`openra_env.jepa.recording.TrajectoryRecorder`. Each shard contains
``N`` transitions and ``N+1`` explicit states::

    spatial:     (K+1, C, S, S)   observations s_t ... s_{t+K}
    actions:     (K, M, F)        command features for each transition
    action_mask: (K, M)           valid command slots
    n_commands:  (K,)             number of commands (normalised)
    dt:          (K,)             actual game ticks covered by each transition
    scalars:     (K+1, D)         economy/military summary for probes
    dones:       (K,)
    rewards:     (K,)             shaped reward (0 when unavailable)

Maps have different sizes across episodes. They are padded to a square and
nearest-neighbour resized to ``image_size`` so one batch can hold mixed maps.

v1 episodes are rejected explicitly: v1 did not store explicit successor
frames, so silently interpreting them as v2 would hide alignment bugs.
"""

from __future__ import annotations

import json
import warnings
import zlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

# Keep in sync with openra_env.models.ActionType and the proto enum.
ACTION_TYPES = [
    "no_op",
    "move",
    "attack_move",
    "attack",
    "stop",
    "harvest",
    "build",
    "train",
    "deploy",
    "sell",
    "repair",
    "place_building",
    "cancel_production",
    "set_rally_point",
    "guard",
    "set_stance",
    "enter_transport",
    "unload",
    "power_down",
    "set_primary",
    "surrender",
    "patrol",
    "fast_advance",
]
ACTION_TO_INDEX = {name: i for i, name in enumerate(ACTION_TYPES)}

HASH_SIZE = 32
MAX_COMMANDS = 64
MAX_ENTITIES = 128
# action one-hot + actor/target hashes + target flags + command position
# + item hash + queued, then actor/target entity context (HP, position, relative
# offset). The context makes "unit 17 moves" refer to the same unit the state
# encoder observes instead of an opaque hash bucket.
COMMAND_FEATURE_DIM = (
    len(ACTION_TYPES) + HASH_SIZE * 4 + 1 + 1 + 2 + HASH_SIZE + 1 + 10
)
# type hash + position + HP + flags + production progress + item hash
# + facing + stance + remaining ticks/cost
ENTITY_FEATURE_DIM = (
    HASH_SIZE + 2 + 1 + 10 + 1 + HASH_SIZE + 2 + 1 + 2
)
# Global summaries that make unit movement and production visible even when
# mean-pooling over many static buildings. These are computed in the reader,
# so existing v2 shards remain usable.
DERIVED_FEATURE_DIM = 39
OWN_UNIT_TYPES = ("e1", "e2", "e3", "e4", "harv", "1tnk", "2tnk", "3tnk", "jeep", "arty", "apc")
# How action features obtain actor/target entity context. ``teacher`` uses the
# true state at every step and is only valid for single-step conditional
# prediction. ``initial`` grounds all commands in the first observed state, and
# ``none`` keeps only command-intrinsic fields. Open-loop rollouts must use
# ``initial`` or ``none`` so future observations cannot leak into the actions.
ACTION_CONTEXT_MODES = ("teacher", "initial", "none")

# Channels produced by ObservationSerializer.SerializeSpatialMap:
# 0 terrain, 1 height, 2 resource, 3 passability, 4 fog,
# 5 own buildings, 6 own units, 7 enemy buildings, 8 enemy units.
SPATIAL_CHANNEL_SCALES = (16.0, 16.0, 12.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)


def _hash(value: object, size: int = HASH_SIZE) -> int:
    return zlib.crc32(str(value).encode("utf-8")) % size


def _item_hash(item_type: str) -> int:
    return _hash(item_type) if item_type else 0


def _entity_context(actor_entities: Optional[dict[int, dict]], actor_id: int) -> dict:
    if not actor_entities or not actor_id:
        return {}
    return actor_entities.get(int(actor_id), {}) or {}


def encode_commands(
    commands: list[dict],
    map_width: int,
    map_height: int,
    actor_entities: Optional[dict[int, dict]] = None,
    max_commands: int = MAX_COMMANDS,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert a command list to (features, mask) for the action encoder.

    ``actor_entities`` maps actor ids to the entity context stored with the
    state. Without it the command would only contain a hash bucket; with it the
    action carries the acting unit's type, HP, cell and the target offset.
    """
    feats = np.zeros((max_commands, COMMAND_FEATURE_DIM), dtype=np.float32)
    mask = np.zeros((max_commands,), dtype=bool)

    width = max(1, int(map_width))
    height = max(1, int(map_height))
    actor_entities = actor_entities or {}
    n_action = len(ACTION_TYPES)

    for i, cmd in enumerate(commands[:max_commands]):
        action = str(cmd.get("action", "no_op"))
        action = action.split(".")[-1].lower()
        idx = ACTION_TO_INDEX.get(action, 0)
        off = 0
        feats[i, off + idx] = 1.0
        off += n_action

        actor = int(cmd.get("actor_id", 0) or 0)
        actor_entity = _entity_context(actor_entities, actor)
        feats[i, off + _hash(actor)] = 1.0
        off += HASH_SIZE
        actor_type = actor_entity.get("type", "")
        feats[i, off + _hash(actor_type)] = 1.0
        off += HASH_SIZE

        target = int(cmd.get("target_actor_id", 0) or 0)
        target_entity = _entity_context(actor_entities, target)
        feats[i, off + _hash(target)] = 1.0
        off += HASH_SIZE
        target_type = target_entity.get("type", "")
        feats[i, off + _hash(target_type)] = 1.0
        off += HASH_SIZE

        feats[i, off] = 1.0 if target > 0 else 0.0
        off += 1

        tx = float(cmd.get("target_x", 0) or 0)
        ty = float(cmd.get("target_y", 0) or 0)
        has_pos = 1.0 if (tx != 0.0 or ty != 0.0) else 0.0
        feats[i, off] = has_pos
        off += 1
        feats[i, off] = np.clip(tx / width, 0.0, 1.0)
        feats[i, off + 1] = np.clip(ty / height, 0.0, 1.0)
        off += 2

        item = str(cmd.get("item_type", "") or "")
        feats[i, off + _item_hash(item)] = 1.0
        off += HASH_SIZE

        feats[i, off] = 1.0 if cmd.get("queued") else 0.0
        off += 1

        # Actor context.
        feats[i, off] = 1.0 if actor_entity else 0.0
        off += 1
        feats[i, off] = float(actor_entity.get("hp_percent", 0.0) or 0.0)
        ax = float(actor_entity.get("cell_x", 0) or 0) / width
        ay = float(actor_entity.get("cell_y", 0) or 0) / height
        feats[i, off + 1] = np.clip(ax, 0.0, 1.0)
        feats[i, off + 2] = np.clip(ay, 0.0, 1.0)
        off += 3

        # Target entity context. For attack commands the explicit target cell
        # is normally zero, so the entity position is the useful signal.
        feats[i, off] = 1.0 if target_entity else 0.0
        off += 1
        feats[i, off] = float(target_entity.get("hp_percent", 0.0) or 0.0)
        tx_cell = float(target_entity.get("cell_x", tx) or tx)
        ty_cell = float(target_entity.get("cell_y", ty) or ty)
        feats[i, off + 1] = np.clip(tx_cell / width, 0.0, 1.0)
        feats[i, off + 2] = np.clip(ty_cell / height, 0.0, 1.0)
        off += 3
        feats[i, off] = np.clip(tx_cell / width - ax, -1.0, 1.0)
        feats[i, off + 1] = np.clip(ty_cell / height - ay, -1.0, 1.0)

        mask[i] = True

    return feats, mask


def entity_features(
    state_entities: Optional[dict],
    map_width: int,
    map_height: int,
    max_entities: int = MAX_ENTITIES,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode units, buildings, production rows and visible enemies.

    The model cannot infer exact unit types, HP, production progress or queue
    contents from the nine spatial density channels. This tensor supplies that
    structured context without changing the recorder's on-disk arrays.
    """
    state_entities = state_entities or {}
    width = max(1, int(map_width))
    height = max(1, int(map_height))
    feats = np.zeros((max_entities, ENTITY_FEATURE_DIM), dtype=np.float32)
    mask = np.zeros((max_entities,), dtype=bool)

    rows: list[dict] = []
    for unit in state_entities.get("units") or []:
        rows.append({"kind": "unit", "own": True, **_entity_row(unit)})
    for building in state_entities.get("buildings") or []:
        rows.append({"kind": "building", "own": True, **_entity_row(building)})
    for item in state_entities.get("production") or []:
        rows.append(
            {
                "kind": "production",
                "type": item.get("item", ""),
                "item": item.get("item", ""),
                "progress": item.get("progress", 0.0),
                "remaining_ticks": item.get("remaining_ticks", 0),
                "remaining_cost": item.get("remaining_cost", 0),
                "paused": item.get("paused", False),
            }
        )
    for unit in state_entities.get("visible_enemies") or []:
        rows.append({"kind": "unit", "own": False, **_entity_row(unit)})
    for building in state_entities.get("visible_enemy_buildings") or []:
        rows.append({"kind": "building", "own": False, **_entity_row(building)})

    for i, row in enumerate(rows[:max_entities]):
        off = 0
        type_name = str(row.get("type", "") or "")
        feats[i, off + _hash(type_name)] = 1.0
        off += HASH_SIZE

        feats[i, off] = np.clip(float(row.get("cell_x", 0) or 0) / width, 0.0, 1.0)
        feats[i, off + 1] = np.clip(float(row.get("cell_y", 0) or 0) / height, 0.0, 1.0)
        off += 2
        feats[i, off] = float(row.get("hp_percent", 1.0) or 0.0)
        off += 1

        is_production = row.get("kind") == "production"
        flags = [
            row.get("kind") == "building",
            bool(row.get("own", False)) and not is_production,
            not bool(row.get("own", True)) and not is_production,
            bool(row.get("can_attack", False)),
            bool(row.get("is_idle", False)),
            bool(row.get("is_powered", True)),
            bool(row.get("is_producing", False)),
            bool(row.get("is_repairing", False)),
            is_production,
            bool(row.get("paused", False)),
        ]
        feats[i, off : off + len(flags)] = np.asarray(flags, dtype=np.float32)
        off += len(flags)

        feats[i, off] = float(row.get("progress", row.get("production_progress", 0.0)) or 0.0)
        off += 1

        item = str(row.get("item", row.get("producing_item", "")) or "")
        feats[i, off + _item_hash(item)] = 1.0
        off += HASH_SIZE

        facing = float(row.get("facing", 0) or 0) / 1024.0 * 2.0 * np.pi
        feats[i, off] = np.sin(facing)
        feats[i, off + 1] = np.cos(facing)
        off += 2
        feats[i, off] = float(row.get("stance", 0) or 0) / 3.0
        off += 1
        feats[i, off] = min(1.0, float(row.get("remaining_ticks", 0) or 0) / 1000.0)
        feats[i, off + 1] = min(1.0, float(row.get("remaining_cost", 0) or 0) / 5000.0)
        mask[i] = True

    return feats, mask


def _entity_row(item: dict) -> dict:
    return {
        "type": item.get("type", ""),
        "cell_x": item.get("cell_x", 0),
        "cell_y": item.get("cell_y", 0),
        "hp_percent": item.get("hp_percent", 1.0),
        "can_attack": item.get("can_attack", False),
        "is_idle": item.get("is_idle", False),
        "is_powered": item.get("is_powered", True),
        "is_producing": item.get("is_producing", False),
        "is_repairing": item.get("is_repairing", False),
        "production_progress": item.get("production_progress", 0.0),
        "producing_item": item.get("producing_item", ""),
        "facing": item.get("facing", 0),
        "stance": item.get("stance", 0),
    }



def derived_state_features(
    state_entities: Optional[dict],
    map_width: int,
    map_height: int,
) -> np.ndarray:
    """Movement/production-sensitive summaries for the dynamics model."""
    state_entities = state_entities or {}
    width = max(1, int(map_width))
    height = max(1, int(map_height))
    units = state_entities.get("units") or []
    buildings = state_entities.get("buildings") or []
    enemies = state_entities.get("visible_enemies") or []
    enemy_buildings = state_entities.get("visible_enemy_buildings") or []
    production = state_entities.get("production") or []
    available = state_entities.get("available_production") or []
    out = np.zeros(DERIVED_FEATURE_DIM, dtype=np.float32)
    off = 0

    def _stats(rows: list[dict]) -> tuple[float, float, float, float, float]:
        if not rows:
            return 0.0, 0.0, 0.0, 0.0, 0.0
        xs = np.asarray([float(r.get("cell_x", 0) or 0) for r in rows])
        ys = np.asarray([float(r.get("cell_y", 0) or 0) for r in rows])
        hp = np.asarray([float(r.get("hp_percent", 1.0) or 0.0) for r in rows])
        return (
            float(xs.mean()),
            float(ys.mean()),
            float(xs.std()),
            float(ys.std()),
            float(hp.mean()),
        )

    ux, uy, usx, usy, uhp = _stats(units)
    bx, by, bsx, bsy, bhp = _stats(buildings)
    ex, ey, esx, esy, ehp = _stats(enemies)
    ebx, eby, ebsx, ebsy, ebhp = _stats(enemy_buildings)

    out[0] = min(2.0, len(units) / 10.0)
    out[1] = np.clip((ux - bx) / 20.0, -5.0, 5.0)
    out[2] = np.clip((uy - by) / 20.0, -5.0, 5.0)
    out[3] = min(2.0, usx / 20.0)
    out[4] = min(2.0, usy / 20.0)
    out[5] = uhp
    off = 6

    out[off] = min(2.0, len(buildings) / 10.0)
    out[off + 1] = bx / width
    out[off + 2] = by / height
    out[off + 3] = bhp
    out[off + 4] = float(np.mean([float(b.get("production_progress", 0.0) or 0.0) for b in buildings])) if buildings else 0.0
    out[off + 5] = min(2.0, sum(bool(b.get("is_producing")) for b in buildings) / 5.0)
    out[off + 6] = sum(bool(b.get("is_powered", True)) for b in buildings) / max(1, len(buildings))
    off += 7

    out[off] = min(2.0, len(enemies) / 10.0)
    out[off + 1] = ex / width
    out[off + 2] = ey / height
    out[off + 3] = ehp
    off += 4

    out[off] = min(2.0, len(enemy_buildings) / 10.0)
    out[off + 1] = ebx / width
    out[off + 2] = eby / height
    out[off + 3] = ebhp
    off += 4

    out[off] = min(2.0, len(production) / 5.0)
    out[off + 1] = float(np.mean([float(p.get("progress", 0.0) or 0.0) for p in production])) if production else 0.0
    out[off + 2] = max([float(p.get("progress", 0.0) or 0.0) for p in production], default=0.0)
    out[off + 3] = min(2.0, sum(bool(p.get("paused")) for p in production) / 5.0)
    off += 4

    out[off] = min(2.0, len(available) / 20.0)
    off += 1

    counts: dict[str, int] = {}
    for unit in units:
        name = str(unit.get("type", ""))
        counts[name] = counts.get(name, 0) + 1
    for i, name in enumerate(OWN_UNIT_TYPES):
        out[off + i] = min(2.0, counts.get(name, 0) / 10.0)
    off += len(OWN_UNIT_TYPES)

    combat = [u for u in units if u.get("can_attack") and u.get("type") not in ("harv", "mcv")]
    out[off] = min(2.0, len(combat) / 10.0)
    out[off + 1] = min(2.0, sum(bool(u.get("is_idle", False)) for u in combat) / 10.0)
    return out


def entity_context(state_entities: Optional[dict]) -> dict[int, dict]:
    """Map actor ids to the context needed by action featurization."""
    out: dict[int, dict] = {}
    state_entities = state_entities or {}
    for key, is_building in (
        ("units", False),
        ("buildings", True),
        ("visible_enemies", False),
        ("visible_enemy_buildings", True),
    ):
        for item in state_entities.get(key) or []:
            actor_id = item.get("actor_id")
            if actor_id is None:
                continue
            out[int(actor_id)] = {
                "type": item.get("type", ""),
                "cell_x": item.get("cell_x", 0),
                "cell_y": item.get("cell_y", 0),
                "hp_percent": item.get("hp_percent", 1.0),
                "is_building": is_building,
            }
    return out


def probe_indices(
    dataset: "JEPATrajectoryDataset",
    max_states: int,
) -> list[int]:
    """Select probe sequences across every episode, not just the first few.

    The dataset index is grouped by episode and then by shard/start. Taking the
    first N frames therefore covers only the earliest episodes. This helper
    round-robins over episodes and spaces starts by ``seq_len`` to avoid
    near-duplicate overlapping frames.
    """
    if max_states <= 0 or not dataset.index:
        return []
    per_sequence = dataset.seq_len + 1
    n_sequences = max(1, max_states // per_sequence)

    by_episode: dict[str, list[tuple[int, ShardRef, int, dict]]] = {}
    for position, (shard, start, meta) in enumerate(dataset.index):
        by_episode.setdefault(shard.episode, []).append(
            (position, shard, int(start), meta)
        )

    # Stratify each episode into early/mid/late thirds so the probe is not
    # fitted almost entirely on the opening seconds of every game.
    phase_queues: dict[tuple[str, str], list[int]] = {}
    tick_cache: dict[Path, np.ndarray] = {}
    for episode, rows in by_episode.items():
        buckets: dict[str, list[int]] = {"early": [], "mid": [], "late": []}
        for position, shard, start, meta in rows:
            if shard.path not in tick_cache:
                tick_cache[shard.path] = np.load(
                    shard.path / "state_ticks.npy", mmap_mode="r"
                )
            ticks = tick_cache[shard.path]
            start_tick = int(ticks[start])
            episode_start = int(meta.get("start_tick", 0) or 0)
            episode_end = int(meta.get("end_tick", 0) or 0)
            if episode_end > episode_start:
                fraction = (start_tick - episode_start) / max(
                    1, episode_end - episode_start
                )
            else:
                fraction = start / max(1, len(ticks) - 1)
            phase = (
                "early" if fraction < 1 / 3 else "mid" if fraction < 2 / 3 else "late"
            )
            buckets[phase].append(position)
        for phase, positions in buckets.items():
            phase_queues[(episode, phase)] = positions[:: max(1, dataset.seq_len)]

    selected: list[int] = []
    order = list(by_episode)
    phase_order = ("early", "mid", "late")
    phase_cursor = {phase: 0 for phase in phase_order}
    phase_counts = {phase: 0 for phase in phase_order}

    # First pass: one sequence per episode so every episode is represented
    # even with a tiny probe budget. Rotate the requested phase globally.
    for episode_index, episode in enumerate(order):
        if len(selected) >= n_sequences:
            break
        for offset in range(len(phase_order)):
            phase = phase_order[(episode_index + offset) % len(phase_order)]
            queue = phase_queues.get((episode, phase), [])
            if not queue:
                continue
            selected.append(queue.pop(0))
            phase_counts[phase] += 1
            break

    # Second pass: always take from the least-represented phase that still has
    # data, then round-robin episodes within that phase. This avoids filling
    # the budget with extra early-game samples when later phases are available.
    while len(selected) < n_sequences:
        available = [
            phase
            for phase in phase_order
            if any(phase_queues.get((episode, phase)) for episode in order)
        ]
        if not available:
            break
        phase = min(available, key=lambda item: phase_counts[item])
        found = False
        for _ in range(len(order)):
            episode = order[phase_cursor[phase] % len(order)]
            phase_cursor[phase] += 1
            queue = phase_queues.get((episode, phase), [])
            if not queue:
                continue
            selected.append(queue.pop(0))
            phase_counts[phase] += 1
            found = True
            break
        if not found:
            break
    return sorted(selected)



def apply_player_view(x: torch.Tensor, mode: str = "raw") -> torch.Tensor:
    """Apply a conservative fog mask to the raw observation tensor.

    ``raw`` keeps the serializer output. ``conservative`` masks resource
    density outside currently visible cells and enemy density outside any
    explored cell. Static terrain/height/passability remain visible.
    """
    if mode == "raw":
        return x
    if mode != "conservative":
        raise ValueError(f"Unknown visibility mode: {mode}")
    x = x.clone()
    fog = x[..., 4:5, :, :]
    x[..., 2:3, :, :] = x[..., 2:3, :, :] * (fog >= 0.999).to(x.dtype)
    x[..., 7:9, :, :] = x[..., 7:9, :, :] * (fog > 0.0).to(x.dtype)
    return x


def normalize_spatial(x: torch.Tensor) -> torch.Tensor:
    """Apply per-channel scaling to a (..., C, H, W) float tensor."""
    scales = torch.tensor(SPATIAL_CHANNEL_SCALES, dtype=x.dtype, device=x.device)
    view = (1,) * (x.dim() - 3) + (len(SPATIAL_CHANNEL_SCALES), 1, 1)
    x = x / scales.view(view)
    # Densities have long tails; compress them.
    x = x.clone()
    x[..., 5:9, :, :] = torch.log1p(x[..., 5:9, :, :]) / 2.0
    return x.clamp(-5.0, 5.0)


def _pad_and_resize(x: torch.Tensor, size: int) -> torch.Tensor:
    """Pad (C,H,W) to a square, then nearest-resize to (size,size)."""
    _, h, w = x.shape
    side = max(h, w, size)
    pad_h = side - h
    pad_w = side - w
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h))
    if x.shape[-1] != size or x.shape[-2] != size:
        x = F.interpolate(x.unsqueeze(0), size=(size, size), mode="nearest").squeeze(0)
    return x


@dataclass(frozen=True)
class ShardRef:
    episode: str
    path: Path
    num_transitions: int


def discover_episodes(root: str | Path) -> list[Path]:
    """Return v2 episode directories that contain at least one committed shard."""
    root = Path(root).expanduser()
    episodes = []
    for meta_path in sorted(root.glob("*/meta.json")):
        episode_dir = meta_path.parent
        if not any(p.is_dir() and (p / "COMMITTED").exists() for p in episode_dir.glob("shard_*")):
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if int(meta.get("version", 1)) != 2:
            warnings.warn(
                f"Skipping v{meta.get('version', 1)} episode {episode_dir.name}: "
                "only recording format v2 is supported",
                stacklevel=2,
            )
            continue
        if str(meta.get("status", "")) in {"error", "aborted"}:
            warnings.warn(
                f"Skipping incomplete episode {episode_dir.name} "
                f"(status={meta.get('status')})",
                stacklevel=2,
            )
            continue
        episodes.append(episode_dir)
    return episodes


def list_shards(episode_dir: Path) -> list[ShardRef]:
    refs = []
    for shard_dir in sorted(episode_dir.glob("shard_*")):
        if not shard_dir.is_dir() or not (shard_dir / "COMMITTED").exists():
            continue
        spatial_path = shard_dir / "spatial.npy"
        transactions_path = shard_dir / "transitions.jsonl"
        if not spatial_path.exists() or not transactions_path.exists():
            continue
        try:
            shape = np.load(spatial_path, mmap_mode="r").shape
        except Exception:
            continue
        n = int(shape[0]) - 1
        if n <= 0:
            continue
        refs.append(ShardRef(episode=episode_dir.name, path=shard_dir, num_transitions=n))
    return refs


@lru_cache(maxsize=8)
def _load_jsonl(path: str) -> list[dict]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


class JEPATrajectoryDataset(Dataset):
    """Sequence dataset over recorded v2 OpenRA transitions."""

    def __init__(
        self,
        root: str | Path,
        *,
        seq_len: int = 4,
        image_size: int = 128,
        split: str = "train",
        val_fraction: float = 0.15,
        seed: int = 42,
        frame_stride: int = 1,
        max_items: int = 0,
        scalar_mean: Optional[np.ndarray] = None,
        scalar_std: Optional[np.ndarray] = None,
        visibility_mode: str = "raw",
        require_commands: bool = False,
        min_command_transitions: int = 0,
        action_context_mode: str = "teacher",
        derived_mean: Optional[np.ndarray] = None,
        derived_std: Optional[np.ndarray] = None,
    ):
        if action_context_mode not in ACTION_CONTEXT_MODES:
            raise ValueError(
                f"Unknown action_context_mode={action_context_mode!r}; "
                f"choose from {ACTION_CONTEXT_MODES}"
            )
        self.root = Path(root).expanduser()
        self.seq_len = max(1, int(seq_len))
        self.image_size = int(image_size)
        self.frame_stride = max(1, int(frame_stride))
        self.split = split
        self.scalar_mean = scalar_mean
        self.scalar_std = scalar_std
        self.derived_mean = derived_mean
        self.derived_std = derived_std
        self.visibility_mode = visibility_mode
        self.require_commands = require_commands
        self.min_command_transitions = max(0, int(min_command_transitions))
        self.action_context_mode = action_context_mode

        episodes = discover_episodes(self.root)
        if not episodes:
            raise FileNotFoundError(
                f"No v2 recorded episodes found under {self.root}. "
                "Record new data with the current recorder."
            )

        episodes = self._split_episodes(episodes, split, val_fraction, seed)
        self.episodes = [p.name for p in episodes]

        self.index: list[tuple[ShardRef, int, dict]] = []
        if not episodes:
            # An explicit split manifest may deliberately contain no val/test
            # episodes (smoke datasets). The caller decides whether to fall
            # back to train.
            if split in {"val", "test"}:
                return
            raise FileNotFoundError(f"Split {split!r} contains no episodes under {self.root}")
        for episode_dir in episodes:
            meta = self._read_meta(episode_dir)
            for shard in list_shards(episode_dir):
                valid = self._valid_starts(shard)
                for start in valid[:: self.frame_stride]:
                    self.index.append((shard, int(start), meta))

        if max_items:
            self.index = self.index[:max_items]
        if not self.index:
            raise RuntimeError(
                f"No contiguous {self.seq_len}-step sequences found in {self.root}. "
                "Record longer episodes or lower --seq-len."
            )

    # ── Setup helpers ───────────────────────────────────────────────

    @staticmethod
    def _read_meta(episode_dir: Path) -> dict:
        try:
            return json.loads((episode_dir / "meta.json").read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _split_episodes(self, episodes: list[Path], split: str, val_fraction: float, seed: int) -> list[Path]:
        split_file = self.root / "splits" / f"{split}.json"
        if split_file.exists():
            try:
                names = set(json.loads(split_file.read_text(encoding="utf-8")))
                return [e for e in episodes if e.name in names]
            except Exception:
                warnings.warn(f"Could not read split manifest {split_file}", stacklevel=2)

        if split == "test":
            return []
        if val_fraction <= 0:
            return episodes if split == "train" else []
        if len(episodes) < 2:
            return episodes if split == "train" else []
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(episodes))
        n_val = max(1, int(round(len(episodes) * val_fraction)))
        val_idx = set(order[:n_val].tolist())
        if split == "val":
            return [ep for i, ep in enumerate(episodes) if i in val_idx]
        if split == "train":
            return [ep for i, ep in enumerate(episodes) if i not in val_idx]
        if split == "test":
            return []
        return episodes

    def _valid_starts(self, shard: ShardRef) -> list[int]:
        k = self.seq_len
        n = shard.num_transitions
        if n < k:
            return []
        transitions = _load_jsonl(str(shard.path / "transitions.jsonl"))
        ticks = np.load(shard.path / "state_ticks.npy")
        starts = []
        for i in range(0, n - k + 1):
            ok = len(ticks) == n + 1
            for j in range(i, min(i + k, n)):
                t = transitions[j]
                if int(t["tick_before"]) != int(ticks[j]) or int(t["tick_after"]) != int(ticks[j + 1]):
                    ok = False
                    break
                if int(t["actual_dt"]) != int(ticks[j + 1]) - int(ticks[j]):
                    ok = False
                    break
                # Do not let a multi-step sample cross a terminal or truncation.
                if (t.get("terminated") or t.get("truncated")) and j < i + k - 1:
                    ok = False
                    break
            if ok:
                need = max(
                    1 if self.require_commands else 0,
                    self.min_command_transitions,
                )
                if need and sum(
                    bool(transitions[j].get("commands")) for j in range(i, i + k)
                ) < need:
                    ok = False
            if ok:
                starts.append(i)
        return starts

    def __len__(self) -> int:
        return len(self.index)

    # ── Item loading ────────────────────────────────────────────────

    def __getitem__(self, idx: int) -> dict:
        shard, start, meta = self.index[idx]
        k = self.seq_len

        spatial = np.load(shard.path / "spatial.npy", mmap_mode="r")[start : start + k + 1]
        spatial = torch.from_numpy(np.array(spatial, copy=True)).float()
        scalars = np.load(shard.path / "scalars.npy", mmap_mode="r")[start : start + k + 1]
        transitions = _load_jsonl(str(shard.path / "transitions.jsonl"))[start : start + k]
        state_entities = _load_jsonl(str(shard.path / "entities.jsonl"))[
            start : start + k + 1
        ]

        width = int(meta.get("width", 0) or spatial.shape[-1])
        height = int(meta.get("height", 0) or spatial.shape[-2])
        if self.action_context_mode == "teacher":
            action_contexts = [
                entity_context(state_entity) for state_entity in state_entities[:k]
            ]
        elif self.action_context_mode == "initial":
            initial_context = entity_context(state_entities[0])
            action_contexts = [initial_context for _ in range(k)]
        else:
            action_contexts = [{} for _ in range(k)]

        action_feats, action_masks, n_commands = [], [], []
        entity_feats, entity_masks = [], []
        for commands, actor_context in zip(
            [t.get("commands", []) for t in transitions], action_contexts
        ):
            f, m = encode_commands(commands, width, height, actor_context)
            action_feats.append(f)
            action_masks.append(m)
            n_commands.append(len(commands))

        derived = torch.from_numpy(
            np.stack(
                [
                    derived_state_features(state_entity, width, height)
                    for state_entity in state_entities
                ],
                axis=0,
            )
        )
        if self.derived_mean is not None and self.derived_std is not None:
            mean = torch.as_tensor(self.derived_mean, dtype=torch.float32)
            std = torch.as_tensor(self.derived_std, dtype=torch.float32).clamp(min=1e-3)
            derived = ((derived - mean) / std).clamp(-10.0, 10.0)
        for state_entity in state_entities:
            ef, em = entity_features(state_entity, width, height)
            entity_feats.append(ef)
            entity_masks.append(em)

        frames = torch.stack([_pad_and_resize(frame, self.image_size) for frame in spatial], dim=0)
        frames = normalize_spatial(apply_player_view(frames, self.visibility_mode))

        scalars_t = torch.from_numpy(np.array(scalars, dtype=np.float32, copy=True))
        if self.scalar_mean is not None and self.scalar_std is not None:
            mean = torch.as_tensor(self.scalar_mean, dtype=torch.float32)
            std = torch.as_tensor(self.scalar_std, dtype=torch.float32).clamp(min=1e-3)
            scalars_t = ((scalars_t - mean) / std).clamp(-10.0, 10.0)

        all_actions = [
            str(c.get("action", "")).split(".")[-1].lower()
            for t in transitions
            for c in (t.get("commands") or [])
        ]
        command_flags = np.asarray(
            [
                any(a in {"move", "attack_move", "patrol"} for a in all_actions),
                any(a in {"attack", "guard", "stop"} for a in all_actions),
                any(
                    a in {"build", "train", "place_building", "deploy", "harvest", "sell", "repair"}
                    for a in all_actions
                ),
            ],
            dtype=np.float32,
        )

        rewards = np.load(shard.path / "rewards.npy", mmap_mode="r")[start : start + k]
        reward_valid = np.load(shard.path / "reward_valid.npy", mmap_mode="r")[start : start + k]
        shaped = np.asarray(rewards[:, 1], dtype=np.float32)
        valid = np.asarray(reward_valid[:, 1], dtype=bool)
        shaped = np.where(valid, shaped, 0.0)

        return {
            "spatial": frames,
            "actions": torch.from_numpy(np.stack(action_feats, axis=0)),
            "action_mask": torch.from_numpy(np.stack(action_masks, axis=0)),
            "n_commands": torch.tensor(n_commands, dtype=torch.float32) / float(MAX_COMMANDS),
            "dt": torch.tensor([int(t["actual_dt"]) for t in transitions], dtype=torch.float32),
            "scalars": scalars_t,
            "entities": torch.from_numpy(np.stack(entity_feats, axis=0)),
            "entity_mask": torch.from_numpy(np.stack(entity_masks, axis=0)),
            "derived": derived,
            "dones": torch.tensor([bool(t.get("terminated")) for t in transitions], dtype=torch.float32),
            "truncated": torch.tensor([bool(t.get("truncated")) for t in transitions], dtype=torch.float32),
            "rewards": torch.from_numpy(shaped.copy()),
            "command_flags": torch.from_numpy(command_flags),
            "episode": shard.episode,
        }

    # ── Statistics ──────────────────────────────────────────────────

    def scalar_sample(self, max_frames: int = 20000, seed: int = 0) -> np.ndarray:
        """Return a sample of raw scalar vectors for normalization."""
        rng = np.random.default_rng(seed)
        shards = sorted({(s.path, s.num_transitions) for s, _, _ in self.index})
        if not shards:
            return np.zeros((0, 1), dtype=np.float32)

        per_shard = max(1, max_frames // len(shards))
        chunks = []
        for path, n in shards:
            arr = np.load(path / "scalars.npy", mmap_mode="r")
            total = n + 1
            take = min(per_shard, total)
            if take <= 0:
                continue
            idxs = rng.choice(total, size=take, replace=False)
            chunks.append(np.asarray(arr[np.sort(idxs)], dtype=np.float32))
        if not chunks:
            return np.zeros((0, 1), dtype=np.float32)
        return np.concatenate(chunks, axis=0)

    def structured_sample(self, max_states: int = 20000, seed: int = 0) -> np.ndarray:
        """Sample raw derived-state vectors for normalization.

        Derived features have mixed scales (counts, normalized positions,
        health, production progress). Standardizing them keeps the structured
        auxiliary loss from being dominated by one feature family.
        """
        rng = np.random.default_rng(seed)
        shards: dict[Path, tuple[ShardRef, dict]] = {}
        for shard, _start, meta in self.index:
            shards.setdefault(shard.path, (shard, meta))
        if not shards:
            return np.zeros((0, DERIVED_FEATURE_DIM), dtype=np.float32)

        per_shard = max(1, max_states // len(shards))
        chunks = []
        for path, (shard, meta) in sorted(shards.items()):
            entities = _load_jsonl(str(path / "entities.jsonl"))
            total = min(len(entities), shard.num_transitions + 1)
            take = min(per_shard, total)
            if take <= 0:
                continue
            idxs = np.sort(rng.choice(total, size=take, replace=False))
            width = int(meta.get("width", 0) or 0)
            height = int(meta.get("height", 0) or 0)
            if width <= 0 or height <= 0:
                width = max(
                    [int(e.get("cell_x", 0) or 0) for e in entities] + [0]
                ) + 1
                height = max(
                    [int(e.get("cell_y", 0) or 0) for e in entities] + [0]
                ) + 1
            chunks.append(
                np.stack(
                    [
                        derived_state_features(entities[int(i)], width, height)
                        for i in idxs
                    ],
                    axis=0,
                )
            )
        if not chunks:
            return np.zeros((0, DERIVED_FEATURE_DIM), dtype=np.float32)
        return np.concatenate(chunks, axis=0)
