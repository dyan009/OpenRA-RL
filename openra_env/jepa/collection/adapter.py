"""Adapter between the collection runner and a single OpenRA environment."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Optional

import numpy as np

from openra_env.config import load_config
from openra_env.jepa.collection.config import CollectionConfig
from openra_env.jepa.collection.tasks import CollectionTask
from openra_env.jepa.recording import _decode_spatial
from openra_env.models import CommandModel
from openra_env.server.openra_environment import OpenRAEnvironment


class CollectionAdapter:
    """Owns one OpenRA session and exposes a minimal collection API."""

    def __init__(self, cfg: CollectionConfig, task: CollectionTask, output_dir: Path):
        base = load_config(config_path=cfg.base_config)
        app = base.model_copy(deep=True)
        app.game.map_name = task.map_name
        app.game.seed = task.game_seed
        app.game.record_replays = False
        app.opponent.bot_type = task.opponent
        app.recording.enabled = True
        app.recording.output_dir = str(output_dir)
        app.recording.shard_size = cfg.shard_size
        app.recording.min_tick_delta = 0
        app.recording.max_frames_per_episode = task.max_transitions

        self.cfg = cfg
        self.task = task
        self.output_dir = Path(output_dir)
        self.env = OpenRAEnvironment(config=app, multi_session=True, grpc_port=cfg.grpc_port)
        self.episode_id = ""
        self.episode_dir: Optional[Path] = None
        self.transitions = 0
        self.ticks = 0

    # ── lifecycle ───────────────────────────────────────────────────

    def reset(self) -> dict:
        self.episode_id = str(uuid.uuid4())
        self.env.reset(
            seed=self.task.game_seed,
            map_name=self.task.map_name,
            bot_type=self.task.opponent,
            episode_id=self.episode_id,
            defer_recording=True,
        )

        obs = None
        for _ in range(8):
            obs = self.env.warmup_for_collection(2)
            if obs.get("spatial_map") and obs.get("map_info", {}).get("width", 0) > 0:
                break
        if not obs or not obs.get("spatial_map"):
            raise RuntimeError(
                "OpenRA world did not produce a spatial observation after reset/warm-up"
            )

        self.ticks = int(obs.get("tick", 0))
        self.episode_dir = self.env.start_recording(
            episode_id=self.episode_id,
            extra={
                "task_id": self.task.task_id,
                "policy": self.task.policy,
                "policy_seed": self.task.policy_seed,
                "game_seed": self.task.game_seed,
                "opponent": self.task.opponent,
            },
        )
        self.transitions = 0
        return obs

    def step(
        self,
        commands: list[CommandModel],
        ticks: int,
        phase: str,
        *,
        max_tick: Optional[int] = None,
        last_transition: bool = False,
    ) -> dict:
        result = self.env.collection_step(
            commands,
            requested_ticks=ticks,
            meta={
                "command_source": "scripted_policy",
                "policy_name": self.task.policy,
                "policy_phase": phase,
            },
            max_tick=max_tick,
            last_transition=last_transition,
        )
        self.transitions += 1
        self.ticks = int(result["tick"])
        return result

    def end(self, result: str = "", status: str = "finished") -> None:
        self.env.end_recording(result=result, status=status)

    def close(self) -> None:
        try:
            self.env.close()
        except Exception:
            pass

    # ── observation helpers ─────────────────────────────────────────

    @property
    def obs(self) -> dict:
        return self.env._last_obs or {}

    def base_cell(self, obs: dict) -> Optional[tuple[int, int]]:
        for building in obs.get("buildings") or []:
            if building.get("type") == "fact":
                return int(building.get("cell_x", 0)), int(building.get("cell_y", 0))
        return None

    def enemy_estimate(self, obs: dict) -> tuple[int, int]:
        enemies = (obs.get("visible_enemy_buildings") or []) + (obs.get("visible_enemies") or [])
        if enemies:
            xs = [int(e.get("cell_x", 0)) for e in enemies]
            ys = [int(e.get("cell_y", 0)) for e in enemies]
            return int(sum(xs) / len(xs)), int(sum(ys) / len(ys))

        map_info = obs.get("map_info") or {}
        width = int(map_info.get("width", 0) or 0)
        height = int(map_info.get("height", 0) or 0)
        base = self.base_cell(obs)
        if base and width > 0 and height > 0:
            return max(0, width - 1 - base[0]), max(0, height - 1 - base[1])
        if width > 0 and height > 0:
            return width // 2, height // 2
        return 0, 0

    def resource_target(self, obs: dict) -> Optional[tuple[int, int]]:
        spatial = _decode_spatial(obs)
        if spatial is None or spatial.shape[0] < 3:
            return None
        resource = spatial[2]
        if float(resource.max()) <= 0.0:
            return None
        y, x = np.unravel_index(int(resource.argmax()), resource.shape)
        return int(x), int(y)

    def placement_candidates(self, building_type: str, obs: dict) -> list[dict]:
        try:
            return self.env._find_placement_candidates(building_type, obs)
        except Exception:
            return []
