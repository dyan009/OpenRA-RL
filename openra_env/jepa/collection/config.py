"""Configuration for scripted JEPA data collection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class CollectionConfig(BaseModel):
    output_dir: str = "~/.openra-rl/datasets/jepa-openra"
    base_config: str = "config.yaml"
    grpc_port: int = 9999

    maps: list[str] = Field(default_factory=lambda: ["singles.oramap"])
    opponents: list[str] = Field(default_factory=lambda: ["beginner"])
    opponent_weights: dict[str, float] = Field(default_factory=dict)
    policies: dict[str, float] = Field(
        default_factory=lambda: {
            "balanced": 0.30,
            "infantry_rush": 0.20,
            "vehicle_push": 0.20,
            "defensive": 0.15,
            "exploration": 0.10,
            "legal_random": 0.05,
        }
    )

    workers: int = 2
    target_transitions: int = 1000
    min_episodes: int = 4
    max_episodes: int = 0
    max_ticks_per_episode: int = 12000
    max_transitions_per_episode: int = 1200
    estimated_transitions_per_episode: int = 700
    shard_size: int = 256
    seed: int = 20261129
    retry_limit: int = 2

    # Requested advance sizes. Actual dt is always the tick difference.
    normal_ticks: int = 25
    combat_ticks: int = 5
    movement_ticks: int = 50
    idle_ticks: int = 100
    attack_cooldown: int = 60
    maneuver_cooldown: int = 300

    make_splits: bool = True
    validate_after: bool = True
    coverage_profile: str = "none"
    min_free_gb: float = 5.0

    def resolved_output(self) -> Path:
        return Path(self.output_dir).expanduser()


def load_collection_config(path: str | Path) -> CollectionConfig:
    raw = yaml.safe_load(Path(path).expanduser().read_text(encoding="utf-8")) or {}
    if isinstance(raw, dict) and "collection" in raw:
        raw = raw["collection"]
    if not isinstance(raw, dict):
        raise ValueError(f"Collection config must be a mapping: {path}")
    return CollectionConfig(**raw)


def config_to_dict(config: CollectionConfig) -> dict[str, Any]:
    return config.model_dump()
