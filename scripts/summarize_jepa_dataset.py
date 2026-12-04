#!/usr/bin/env python3
"""Summarise a recorded JEPA dataset: coverage, quality, storage, splits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openra_env.jepa.collection.validation import validate_dataset, write_validation_report  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarise a JEPA dataset")
    parser.add_argument("--data", required=True)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    root = Path(args.data).expanduser()
    report = validate_dataset(root, strict=True)
    write_validation_report(root, report)
    stats = report["stats"]

    summary = {
        "root": str(root),
        "episodes": stats["episodes"],
        "transitions": stats["transitions"],
        "ticks": stats["ticks"],
        "bytes": stats["bytes"],
        "policies": stats["policies"],
        "maps": stats["maps"],
        "results": stats["results"],
        "actions": stats["command_actions"],
        "command_effects": stats.get("command_effects", {}),
        "transitions_with_commands": stats["transitions_with_commands"],
        "transitions_without_commands": stats["transitions_without_commands"],
        "episodes_with_vehicle": stats.get("episodes_with_vehicle", 0),
        "episodes_with_war_factory": stats.get("episodes_with_war_factory", 0),
        "episodes_with_unit_spawn": stats.get("episodes_with_unit_spawn", 0),
        "episodes_with_damage": stats.get("episodes_with_damage", 0),
        "unit_spawns": stats.get("unit_spawns", 0),
        "vehicle_spawns": stats.get("vehicle_spawns", 0),
        "damage_transitions": stats.get("damage_transitions", 0),
        "errors": report["errors"],
        "warnings": report["warnings"],
    }
    if args.json:
        print(json.dumps(summary, indent=2))
        return

    print(f"Dataset:      {root}")
    print(f"Episodes:     {stats['episodes']}")
    print(f"Transitions:  {stats['transitions']}")
    print(f"Ticks:        {stats['ticks']}")
    print(f"Size:         {stats['bytes'] / (1024**3):.2f} GiB")
    print(f"Policies:     {stats['policies']}")
    print(f"Maps:         {stats['maps']}")
    print(f"Results:      {stats['results']}")
    print(f"With commands:{stats['transitions_with_commands']}")
    print(f"Waiting:      {stats['transitions_without_commands']}")
    print(f"Actions:      {stats['command_actions']}")
    episodes = max(1, stats["episodes"])
    print(
        "Coverage:     "
        f"vehicles={stats.get('episodes_with_vehicle', 0)}/{episodes} episodes, "
        f"war_factory={stats.get('episodes_with_war_factory', 0)}/{episodes}, "
        f"unit_spawns={stats.get('unit_spawns', 0)} "
        f"(vehicles={stats.get('vehicle_spawns', 0)}), "
        f"terminal_episodes={stats.get('episodes_with_terminal', 0)}/{episodes}, "
        f"damage_transitions={stats.get('damage_transitions', 0)}"
    )
    effects = stats.get("command_effects", {})
    for action, effect in sorted(
        effects.items(), key=lambda item: item[1].get("present", 0), reverse=True
    )[:5]:
        present = max(1, effect.get("present", 0))
        moved = effect.get("moved", 0) / present
        align_n = effect.get("alignment_n", 0)
        align = effect.get("alignment_sum", 0.0) / align_n if align_n else None
        print(
            f"  {action:12s} n={effect.get('present', 0):6d} moved={moved:.1%} "
            f"align={'n/a' if align is None else f'{align:.2f}'}"
        )
    print(f"Errors:       {len(report['errors'])}")
    print(f"Warnings:     {len(report['warnings'])}")
    print(f"Report:       {root / 'validation_report.json'}")


if __name__ == "__main__":
    main()
