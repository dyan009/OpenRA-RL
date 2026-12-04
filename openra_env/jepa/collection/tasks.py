"""Task generation and status tracking for JEPA data collection."""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from openra_env.jepa.collection.config import CollectionConfig


@dataclass(frozen=True)
class CollectionTask:
    task_id: str
    map_name: str
    opponent: str
    game_seed: int
    policy: str
    policy_seed: int
    max_ticks: int
    max_transitions: int

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "CollectionTask":
        return cls(**data)


def _weighted_choice(rng: random.Random, weights: dict[str, float]) -> str:
    items = [(k, max(0.0, float(v))) for k, v in weights.items() if v > 0]
    if not items:
        raise ValueError("No positive policy weights configured")
    total = sum(w for _, w in items)
    pick = rng.random() * total
    acc = 0.0
    for name, weight in items:
        acc += weight
        if pick <= acc:
            return name
    return items[-1][0]


def generate_tasks(cfg: CollectionConfig) -> list[CollectionTask]:
    if not cfg.maps:
        raise ValueError("collection.maps is empty")
    if not cfg.opponents:
        raise ValueError("collection.opponents is empty")
    if cfg.opponent_weights:
        unknown = set(cfg.opponent_weights) - set(cfg.opponents)
        if unknown:
            raise ValueError(
                f"opponent_weights contains opponents not in opponents: {sorted(unknown)}"
            )
        if not any(float(value) > 0 for value in cfg.opponent_weights.values()):
            raise ValueError("opponent_weights has no positive values")

    n = max(1, math.ceil(cfg.target_transitions / max(1, cfg.estimated_transitions_per_episode)))
    n = max(n, cfg.min_episodes)
    if cfg.max_episodes:
        n = min(n, cfg.max_episodes)

    rng = random.Random(cfg.seed)
    tasks = []
    for i in range(n):
        opponent = (
            _weighted_choice(rng, cfg.opponent_weights)
            if cfg.opponent_weights
            else cfg.opponents[i % len(cfg.opponents)]
        )
        tasks.append(
            CollectionTask(
                task_id=f"task_{i:05d}",
                map_name=cfg.maps[i % len(cfg.maps)],
                opponent=opponent,
                game_seed=cfg.seed + i * 1009,
                policy=_weighted_choice(rng, cfg.policies),
                policy_seed=cfg.seed + i * 7919,
                max_ticks=cfg.max_ticks_per_episode,
                max_transitions=cfg.max_transitions_per_episode,
            )
        )
    return tasks


def write_tasks(path: Path, tasks: Iterable[CollectionTask]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for task in tasks:
            f.write(json.dumps(task.to_dict(), separators=(",", ":")) + "\n")
    tmp.replace(path)


def load_tasks(path: Path) -> list[CollectionTask]:
    tasks = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                tasks.append(CollectionTask.from_dict(json.loads(line)))
    return tasks


def load_status(path: Path) -> dict[str, list[dict]]:
    statuses: dict[str, list[dict]] = {}
    if not path.exists():
        return statuses
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            statuses.setdefault(record.get("task_id", ""), []).append(record)
    return statuses


def append_status(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, separators=(",", ":")) + "\n")
        f.flush()


def pending_tasks(
    tasks: list[CollectionTask],
    statuses: dict[str, list[dict]],
    retry_limit: int,
) -> list[CollectionTask]:
    pending = []
    for task in tasks:
        history = statuses.get(task.task_id, [])
        completed = any(r.get("status") == "completed" for r in history)
        if completed:
            continue
        attempts = len(history)
        if attempts > retry_limit:
            continue
        pending.append(task)
    return pending
