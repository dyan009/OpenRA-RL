#!/usr/bin/env python3
"""Collect scripted OpenRA trajectories for JEPA/world-model training."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openra_env.jepa.collection.config import load_collection_config  # noqa: E402
from openra_env.jepa.collection.runner import run_collection  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect scripted OpenRA trajectories for JEPA training")
    parser.add_argument(
        "--config",
        default=str(ROOT / "examples" / "config-jepa-collection.yaml"),
        help="Collection YAML config",
    )
    parser.add_argument("--output", default=None, help="Override collection.output_dir")
    parser.add_argument("--workers", type=int, default=None, help="Override collection.workers")
    parser.add_argument("--target-transitions", type=int, default=None)
    parser.add_argument("--min-episodes", type=int, default=None)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--maps", default=None, help="Comma-separated map allowlist")
    parser.add_argument("--policies", default=None, help="Comma-separated policy allowlist")
    parser.add_argument("--opponents", default=None, help="Comma-separated opponent allowlist")
    parser.add_argument("--max-ticks", type=int, default=None, help="Per-episode simulated tick limit")
    parser.add_argument("--max-transitions", type=int, default=None, help="Per-episode transition limit")
    parser.add_argument("--resume", action="store_true", help="Reuse tasks.jsonl and skip completed tasks")
    parser.add_argument("--dry-run", action="store_true", help="Print the task list without connecting")
    parser.add_argument("--no-validate", action="store_true")
    args = parser.parse_args()

    cfg = load_collection_config(args.config)
    if args.output:
        cfg.output_dir = args.output
    if args.workers is not None:
        cfg.workers = args.workers
    if args.target_transitions is not None:
        cfg.target_transitions = args.target_transitions
    if args.min_episodes is not None:
        cfg.min_episodes = args.min_episodes
    if args.max_episodes is not None:
        cfg.max_episodes = args.max_episodes
    if args.seed is not None:
        cfg.seed = args.seed
    if args.maps:
        cfg.maps = [m.strip() for m in args.maps.split(",") if m.strip()]
    if args.policies:
        names = [p.strip() for p in args.policies.split(",") if p.strip()]
        cfg.policies = {name: 1.0 for name in names}
    if args.opponents:
        cfg.opponents = [o.strip() for o in args.opponents.split(",") if o.strip()]
    if args.max_ticks is not None:
        cfg.max_ticks_per_episode = args.max_ticks
    if args.max_transitions is not None:
        cfg.max_transitions_per_episode = args.max_transitions
    if args.no_validate:
        cfg.validate_after = False

    run_collection(cfg, resume=args.resume, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
