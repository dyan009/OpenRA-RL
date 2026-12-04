"""Dataset manifests and train/val/test splits."""

from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path

from openra_env.jepa.collection.config import CollectionConfig


def _episodes(root: Path) -> list[dict]:
    episodes = []
    for meta_path in sorted(root.glob("*/meta.json")):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if int(meta.get("version", 1)) != 2:
            continue
        episode_dir = meta_path.parent
        shards = [p for p in episode_dir.glob("shard_*") if p.is_dir() and (p / "COMMITTED").exists()]
        size = sum(p.stat().st_size for p in episode_dir.rglob("*") if p.is_file())
        episodes.append(
            {
                "episode": episode_dir.name,
                "path": str(episode_dir),
                "map_name": meta.get("map_name", ""),
                "seed": meta.get("game_seed", meta.get("seed")),
                "policy": meta.get("policy", ""),
                "task_id": meta.get("task_id", ""),
                "frames": int(meta.get("frames", 0) or 0),
                "ticks": int(meta.get("ticks", 0) or 0),
                "shards": len(shards),
                "status": meta.get("status", ""),
                "result": meta.get("result", ""),
                "bytes": size,
            }
        )
    return episodes


def write_episode_index(root: Path) -> list[dict]:
    episodes = _episodes(root)
    tmp = root / "episode_index.jsonl.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for episode in episodes:
            f.write(json.dumps(episode, separators=(",", ":")) + "\n")
    tmp.replace(root / "episode_index.jsonl")
    return episodes


def _group_key(episode: dict) -> str:
    raw = f"{episode.get('map_name','')}|{episode.get('seed','')}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def make_splits(
    root: Path,
    *,
    seed: int = 42,
    train_frac: float = 0.8,
    val_frac: float = 0.1,
    test_frac: float = 0.1,
) -> dict:
    episodes = [
        e for e in _episodes(root)
        if e.get("frames", 0) > 0
        and e.get("status", "") in {"done", "truncated", "finished", "closed"}
    ]
    groups: dict[str, list[str]] = {}
    for episode in episodes:
        groups.setdefault(_group_key(episode), []).append(episode["episode"])

    keys = sorted(groups)
    rng = random.Random(seed)
    rng.shuffle(keys)

    total = max(1, len(keys))
    insufficient = total < 3
    if insufficient:
        # Explicit smoke mode: no honest held-out split is possible yet.
        n_train, n_val, n_test = total, 0, 0
    else:
        n_test = max(1, int(round(total * test_frac)))
        n_val = max(1, int(round(total * val_frac)))
        n_train = total - n_val - n_test
        while n_train < 1 and n_test > 1:
            n_test -= 1
            n_train = total - n_val - n_test
        while n_train < 1 and n_val > 1:
            n_val -= 1
            n_train = total - n_val - n_test
        if n_train < 1:
            insufficient = True
            n_train, n_val, n_test = total, 0, 0

    train_keys = keys[:n_train]
    val_keys = keys[n_train : n_train + n_val]
    test_keys = keys[n_train + n_val :]

    splits_dir = root / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    def names(selected: list[str]) -> list[str]:
        out = []
        for key in selected:
            out.extend(groups[key])
        return sorted(out)

    existing: dict[str, set[str]] = {}
    for split in ("train", "val", "test"):
        path = splits_dir / f"{split}.json"
        if path.exists():
            try:
                existing[split] = set(json.loads(path.read_text(encoding="utf-8")))
            except Exception:
                existing[split] = set()

    assigned = set().union(*existing.values()) if existing else set()
    all_episode_names = {e["episode"] for e in episodes}

    if assigned & all_episode_names:
        # Preserve previous assignments. New episodes are assigned by a stable
        # hash so adding data never reshuffles the old train/val/test sets.
        split_map = {split: set(existing.get(split, set())) & all_episode_names for split in ("train", "val", "test")}
        group_split: dict[str, str] = {}
        by_name = {e["episode"]: e for e in episodes}
        for split, names_set in split_map.items():
            for name in names_set:
                if name in by_name:
                    group_split[_group_key(by_name[name])] = split

        for episode in episodes:
            name = episode["episode"]
            if any(name in names_set for names_set in split_map.values()):
                continue
            group = _group_key(episode)
            if group in group_split:
                split_map[group_split[group]].add(name)
                continue
            bucket = int(hashlib.sha1(f"{seed}|{name}".encode()).hexdigest(), 16) % 10
            split = "test" if bucket == 0 else "val" if bucket == 1 else "train"
            split_map[split].add(name)
            group_split[group] = split
        insufficient = not (split_map["train"] and split_map["val"] and split_map["test"])
        split_map = {k: sorted(v) for k, v in split_map.items()}
        split_meta = {
            "groups": total,
            "insufficient_for_heldout": insufficient,
            "incremental": True,
            "train": len(split_map["train"]),
            "val": len(split_map["val"]),
            "test": len(split_map["test"]),
            "note": "" if not insufficient else "Missing a non-empty train/val/test split.",
        }
    else:
        split_map = {
            "train": names(train_keys),
            "val": names(val_keys),
            "test": names(test_keys),
        }
        split_meta = {
            "groups": total,
            "insufficient_for_heldout": insufficient,
            "incremental": False,
            "train": len(split_map["train"]),
            "val": len(split_map["val"]),
            "test": len(split_map["test"]),
            "note": (
                "Fewer than 3 independent groups; all episodes are in train. "
                "Collect more episodes before reporting held-out metrics."
                if insufficient else ""
            ),
        }

    for split, names_list in split_map.items():
        tmp = splits_dir / f"{split}.json.tmp"
        tmp.write_text(json.dumps(names_list, indent=2), encoding="utf-8")
        tmp.replace(splits_dir / f"{split}.json")

    (splits_dir / "split_meta.json").write_text(json.dumps(split_meta, indent=2), encoding="utf-8")
    return split_meta


def write_dataset_meta(
    root: Path,
    cfg: CollectionConfig,
    *,
    transitions: int,
    episodes: int,
    ticks: int,
) -> None:
    episode_data = _episodes(root)
    episode_bytes = sum(e.get("bytes", 0) for e in episode_data)
    ticks = sum(e.get("ticks", 0) for e in episode_data)
    meta = {
        "version": 2,
        "created_at": time.time(),
        "config": cfg.model_dump(),
        "episodes": episodes,
        "transitions": transitions,
        "ticks": ticks,
        "bytes": episode_bytes,
    }
    tmp = root / "dataset_meta.json.tmp"
    tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    tmp.replace(root / "dataset_meta.json")
