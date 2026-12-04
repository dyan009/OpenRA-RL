#!/usr/bin/env python3
"""Validate a recorded JEPA dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openra_env.jepa.collection.validation import (  # noqa: E402
    COVERAGE_PROFILES,
    build_validation_report,
    write_validation_report,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate JEPA recording integrity and coverage")
    parser.add_argument("--data", required=True, help="Dataset root")
    parser.add_argument("--json", action="store_true", help="Print the full report as JSON")
    parser.add_argument("--no-write", action="store_true", help="Do not write validation_report.json")
    parser.add_argument(
        "--coverage-profile",
        default="auto",
        choices=("auto", "none", *COVERAGE_PROFILES),
        help=(
            "Coverage gate. 'auto' follows the profile recorded in "
            "dataset_meta.json; downgrading it requires "
            "--allow-coverage-override and is diagnostic only."
        ),
    )
    parser.add_argument(
        "--allow-coverage-override",
        action="store_true",
        help="Allow a diagnostic report with a different coverage profile",
    )
    args = parser.parse_args()

    report = build_validation_report(
        args.data,
        args.coverage_profile,
        allow_coverage_override=args.allow_coverage_override,
    )
    if not args.no_write:
        write_validation_report(args.data, report)

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        stats = report["stats"]
        print(f"Dataset:    {report['root']}")
        print(f"Episodes:   {stats['episodes']} ({stats['v2_episodes']} v2)")
        print(f"Shards:     {stats['shards']}")
        print(f"Transitions:{stats['transitions']}")
        print(f"Ticks:      {stats['ticks']}")
        print(f"Size:       {stats['bytes'] / (1024**3):.2f} GiB")
        print(f"Policies:   {stats['policies']}")
        print(f"Maps:       {stats['maps']}")
        print(f"Results:    {stats['results']}")
        print(f"Commands:   {stats['transitions_with_commands']} with / "
              f"{stats['transitions_without_commands']} without")
        print(f"Actions:    {stats['command_actions']}")
        episodes = max(1, stats["episodes"])
        print(
            "Coverage:   "
            f"vehicles={stats.get('episodes_with_vehicle', 0)}/{episodes} episodes, "
            f"war_factory={stats.get('episodes_with_war_factory', 0)}/{episodes}, "
            f"unit_spawns={stats.get('unit_spawns', 0)} "
            f"(vehicles={stats.get('vehicle_spawns', 0)}), "
            f"damage_transitions={stats.get('damage_transitions', 0)}"
        )
        effects = stats.get("command_effects", {})
        if effects:
            print("Command effects (actor present in consecutive states):")
            for action, effect in sorted(
                effects.items(),
                key=lambda item: item[1].get("present", 0),
                reverse=True,
            )[:8]:
                present = max(1, effect.get("present", 0))
                moved = effect.get("moved", 0) / present
                align_n = effect.get("alignment_n", 0)
                align = (
                    effect.get("alignment_sum", 0.0) / align_n if align_n else None
                )
                align_text = "n/a" if align is None else f"{align:.2f}"
                print(
                    f"  {action:14s} n={effect.get('present', 0):6d} "
                    f"moved={moved:.1%} align={align_text}"
                )
        print(f"Errors:     {len(report['errors'])}")
        print(f"Warnings:   {len(report['warnings'])}")
        print(
            "Acceptance: "
            f"integrity_ok={report['acceptance']['integrity_ok']} "
            f"coverage_ok={report['acceptance']['coverage_ok']} "
            f"profile={report['coverage_profile']!r} "
            f"training_ready={report['acceptance']['training_ready']}"
        )
        for error in report["errors"][:20]:
            print(f"  ERROR   {error}")
        for warning in report["warnings"][:20]:
            print(f"  WARNING {warning}")

    if report["errors"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
