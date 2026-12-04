#!/usr/bin/env python3
"""Compare JEPA A/B results with ridge and MLP baselines.

JEPA reports may come from several seeds. Raw MSEs are only compared when all
reports share normalization; otherwise the table reports within-model
persistence ratios and action-vs-no-action gains, which remain comparable.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openra_env.jepa.reporting import (
    PROTOCOL_KEYS,
    ProtocolError,
    check_consistent_protocols,
    check_report_protocol,
    source_hash_summary,
)


def load(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else float("nan")


def _episode_cells(rows, label: str) -> dict[str, int]:
    if not isinstance(rows, list) or not rows:
        raise SystemExit(f"{label}: missing per-episode sample cells")
    cells = {}
    for row in rows:
        episode = str(row.get("episode") or "")
        samples = row.get("samples")
        if not episode or episode in cells:
            raise SystemExit(f"{label}: missing or duplicate episode ID")
        if not isinstance(samples, int) or isinstance(samples, bool) or samples <= 0:
            raise SystemExit(
                f"{label}: invalid sample count for {episode}: {samples!r}"
            )
        cells[episode] = samples
    return cells


def _validate_episode_alignment(
    jepa_reports: list[dict],
    ridge: dict | None,
    mlp_reports: list[dict],
    splits: list[str],
) -> None:
    for index, report in enumerate(jepa_reports):
        for split in splits:
            cells = _episode_cells(
                report[split].get("per_episode"),
                f"JEPA[{index}]:{split}",
            )
            if report[split].get("samples") != sum(cells.values()):
                raise SystemExit(
                    f"JEPA[{index}]:{split}: per-episode samples sum to "
                    f"{sum(cells.values())}, expected {report[split].get('samples')}"
                )
            expected = cells
            if ridge is not None:
                for horizon in sorted(
                    key for key in ridge.get("splits", {}).get(split, {})
                    if key.startswith("h")
                ):
                    ridge_cells = _episode_cells(
                        ridge["splits"][split][horizon].get("per_episode"),
                        f"ridge:{split}:{horizon}",
                    )
                    if ridge_cells != expected:
                        raise SystemExit(
                            f"ridge and JEPA use different per-episode cells "
                            f"for {split}/{horizon}"
                        )
            for mlp_index, mlp in enumerate(mlp_reports):
                for horizon in sorted(
                    key for key in mlp.get("splits", {}).get(split, {})
                    if key.startswith("h")
                ):
                    row = mlp["splits"][split][horizon]
                    state_cells = _episode_cells(
                        (row.get("state_dt") or {}).get("per_episode"),
                        f"mlp[{mlp_index}]:{split}:{horizon}:state_dt",
                    )
                    action_cells = _episode_cells(
                        (row.get("state_action_dt") or {}).get("per_episode"),
                        f"mlp[{mlp_index}]:{split}:{horizon}:state_action_dt",
                    )
                    if state_cells != action_cells or state_cells != expected:
                        raise SystemExit(
                            f"MLP[{mlp_index}] and JEPA use different "
                            f"per-episode cells for {split}/{horizon}"
                        )


def main() -> None:
    parser = argparse.ArgumentParser(description="JEPA vs ridge vs MLP")
    parser.add_argument("--jepa-eval", nargs="+", required=True)
    parser.add_argument("--ridge", default="")
    parser.add_argument(
        "--mlp",
        nargs="+",
        default=[],
        help="One or more matched MLP reports; values are averaged by horizon",
    )
    parser.add_argument(
        "--allow-baseline-mismatch",
        action="store_true",
        help="Allow comparing baselines with a different data/normalization protocol",
    )
    parser.add_argument(
        "--allow-invalid-protocol",
        action="store_true",
        help="Emit a clearly diagnostic table even if JEPA reports are invalid",
    )
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    jepa_reports = [load(path) for path in args.jepa_eval]
    ridge = load(args.ridge) if args.ridge else None
    mlp_reports = [load(path) for path in args.mlp]
    protocols = [report.get("protocol") or {} for report in jepa_reports]
    try:
        common = check_consistent_protocols(protocols)
    except ProtocolError as exc:
        if not args.allow_invalid_protocol:
            raise SystemExit(
                f"Refusing to compare invalid JEPA reports: {exc}; pass "
                "--allow-invalid-protocol only for a diagnostic table"
            ) from exc
        print(f"WARNING: invalid JEPA protocol ({exc}); diagnostic table only")
        common = {}
    source = source_hash_summary(protocols)
    if source["drift"] or source["reported_drift"]:
        print(
            "WARNING: JEPA runs have source drift; this is not a frozen-code "
            f"comparison: {source['drift'] or source['reported_drift']}"
        )
    jepa_seeds = []
    for index, protocol in enumerate(protocols):
        action_seed = (protocol or {}).get("action_seed")
        noaction_seed = (protocol or {}).get("noaction_seed")
        if action_seed is None or noaction_seed is None:
            raise SystemExit(
                f"JEPA[{index}] lacks explicit action/no-action seed identity"
            )
        if action_seed != noaction_seed:
            raise SystemExit(
                f"JEPA[{index}] action seed {action_seed!r} != "
                f"no-action seed {noaction_seed!r}"
            )
        jepa_seeds.append(action_seed)
    if len(set(jepa_seeds)) != len(jepa_seeds):
        raise SystemExit(f"duplicate JEPA seed IDs: {jepa_seeds}")
    mlp_seeds = [
        (report.get("protocol") or {}).get("seed") for report in mlp_reports
    ]
    if len(mlp_seeds) != len(mlp_reports) or any(
        not isinstance(seed, int) or isinstance(seed, bool) for seed in mlp_seeds
    ):
        raise SystemExit(f"MLP records must have explicit integer seeds: {mlp_seeds}")
    if len(set(mlp_seeds)) != len(mlp_seeds):
        raise SystemExit(f"duplicate MLP seed IDs: {mlp_seeds}")
    normalization = {
        json.dumps(protocol.get("normalization"), sort_keys=True)
        for protocol in protocols
    }
    normalization_consistent = len(normalization) == 1
    if not normalization_consistent and (
        ridge is not None or mlp_reports
    ):
        message = (
            "Refusing to compare baselines with JEPA seeds that use different "
            "normalization statistics"
        )
        if not args.allow_baseline_mismatch:
            raise SystemExit(message + "; pass --allow-baseline-mismatch only for diagnostics")
        print("WARNING: " + message)

    def baseline_mismatches(kind: str, report: dict | None) -> list[str]:
        if report is None:
            return []
        protocol = report.get("protocol") or {}
        if not protocol:
            return [f"{kind}: baseline report has no protocol metadata"]
        mismatches = []
        try:
            # Baselines do not make an open-loop claim, but they must still
            # carry a known grounding mode, normalization and data fingerprint.
            check_report_protocol(
                protocol, source=kind, require_open_loop=False
            )
        except ProtocolError as exc:
            mismatches.append(str(exc))
        for key in PROTOCOL_KEYS:
            # Baselines do not have a JEPA open-loop claim or action-shuffle
            # axis; compare only fields that define their shared dataset view.
            if key in {"open_loop_valid", "shuffle_seed"}:
                continue
            if protocol.get(key) != protocols[0].get(key):
                mismatches.append(
                    f"{kind}: {key}={protocol.get(key)!r} "
                    f"JEPA={protocols[0].get(key)!r}"
                )
        baseline_norm = json.dumps(protocol.get("normalization"), sort_keys=True)
        jepa_norm = json.dumps(
            protocols[0].get("normalization"), sort_keys=True
        )
        if baseline_norm != jepa_norm:
            mismatches.append(f"{kind}: normalization differs from JEPA")
        jepa_data_block = protocols[0].get("data") or {}
        baseline_data_block = protocol.get("data") or {}
        jepa_data = jepa_data_block.get("files")
        baseline_data = baseline_data_block.get("files")
        if not baseline_data:
            mismatches.append(f"{kind}: missing data/split fingerprint")
        elif baseline_data != jepa_data:
            mismatches.append(f"{kind}: data/split fingerprint differs from JEPA")
        jepa_content = jepa_data_block.get("episode_content_sha256")
        baseline_content = baseline_data_block.get("episode_content_sha256")
        if not jepa_content or not baseline_content:
            mismatches.append(
                f"{kind}: missing complete dataset-content fingerprint "
                "(rerun JEPA and baseline reports with current code)"
            )
        elif baseline_content != jepa_content:
            mismatches.append(
                f"{kind}: episode-content digest differs from JEPA"
            )
        if not protocol.get("baseline_sources"):
            mismatches.append(f"{kind}: missing baseline source hashes")
        if not protocol.get("training_view"):
            mismatches.append(f"{kind}: missing training-view selection digest")
        return mismatches

    mismatches = baseline_mismatches("ridge", ridge)
    for index, report in enumerate(mlp_reports):
        mismatches.extend(baseline_mismatches(f"mlp[{index}]", report))
    baseline_source_sets = [
        json.dumps(
            ((report or {}).get("protocol") or {}).get("baseline_sources"),
            sort_keys=True,
        )
        for report in [ridge, *mlp_reports]
        if report is not None
    ]
    if len(set(baseline_source_sets)) > 1:
        mismatches.append(
            "ridge/MLP reports were produced by different baseline source"
        )
    baseline_views = [
        json.dumps(
            ((report or {}).get("protocol") or {}).get("training_view"),
            sort_keys=True,
        )
        for report in [ridge, *mlp_reports]
        if report is not None
    ]
    if len(set(baseline_views)) > 1:
        mismatches.append(
            "ridge/MLP reports use different training subsets"
        )
    split_sets = [
        {key for key in report if key not in {"protocol"}}
        for report in jepa_reports
    ]
    if not split_sets or any(values != split_sets[0] for values in split_sets):
        raise SystemExit(
            f"JEPA reports have different split sets: {[sorted(s) for s in split_sets]}"
        )
    splits = sorted(split_sets[0])
    for kind, report in [("ridge", ridge), *[
        (f"mlp[{index}]", item) for index, item in enumerate(mlp_reports)
    ]]:
        if report is None:
            continue
        missing = [
            split for split in splits if split not in report.get("splits", {})
        ]
        if missing:
            mismatches.append(f"{kind}: missing splits {missing}")
    if mismatches:
        print("Baseline protocol mismatches:")
        for mismatch in mismatches:
            print(f"  - {mismatch}")
        if not args.allow_baseline_mismatch:
            raise SystemExit(
                "Refusing mixed-protocol comparison; rerun the baseline on the "
                "same checkpoint/data, or pass --allow-baseline-mismatch for a "
                "clearly diagnostic table"
            )
    _validate_episode_alignment(jepa_reports, ridge, mlp_reports, splits)

    output = {
        "jepa_eval": args.jepa_eval,
        "ridge": args.ridge or None,
        "mlp": args.mlp or None,
        "mlp_reports": len(mlp_reports),
        "mlp_seeds": [
            (report.get("protocol") or {}).get("seed")
            for report in mlp_reports
        ],
        "jepa_protocol": common,
        "jepa_provenance": (protocols[0] or {}).get("evaluator_sources"),
        "baseline_provenance": {
            "ridge": ((ridge or {}).get("protocol") or {}).get(
                "baseline_sources"
            ),
            "mlp": [
                (report.get("protocol") or {}).get("baseline_sources")
                for report in mlp_reports
            ],
        },
        "baseline_training_views": {
            "ridge": ((ridge or {}).get("protocol") or {}).get(
                "training_view"
            ),
            "mlp": [
                (report.get("protocol") or {}).get("training_view")
                for report in mlp_reports
            ],
        },
        "jepa_source_drift": source["drift"] or source["reported_drift"],
        "jepa_source_required_missing": source["required_missing"],
        "jepa_source_frozen": source["frozen"],
        "normalization_consistent": normalization_consistent,
        "baseline_protocol_mismatches": mismatches,
        "splits": {},
    }

    for split in splits:
        rows = []
        horizon_count = len(jepa_reports[0][split]["action"]["horizons"]["aux_open_loop"])
        for horizon in range(horizon_count):
            jepa_open_ratio = mean(
                [
                    report[split]["action"]["horizons"]["aux_open_loop"][horizon]
                    / max(
                        report[split]["action"]["horizons"][
                            "structured_initial_persistence"
                        ][horizon],
                        1e-12,
                    )
                    for report in jepa_reports
                ]
            )
            jepa_action_gain = mean(
                [
                    (
                        report[split]["noaction"]["horizons"]["aux_open_loop"][
                            horizon
                        ]
                        - report[split]["action"]["horizons"]["aux_open_loop"][
                            horizon
                        ]
                    )
                    / max(
                        report[split]["noaction"]["horizons"]["aux_open_loop"][
                            horizon
                        ],
                        1e-12,
                    )
                    for report in jepa_reports
                ]
            )
            jepa_direct_ratio = mean(
                [
                    report[split]["action"]["horizons"]["direct"][horizon]
                    / max(
                        report[split]["action"]["horizons"][
                            "structured_initial_persistence"
                        ][horizon],
                        1e-12,
                    )
                    for report in jepa_reports
                ]
            )
            jepa_direct_gain = mean(
                [
                    (
                        report[split]["noaction"]["horizons"]["direct"][horizon]
                        - report[split]["action"]["horizons"]["direct"][horizon]
                    )
                    / max(
                        report[split]["noaction"]["horizons"]["direct"][horizon],
                        1e-12,
                    )
                    for report in jepa_reports
                ]
            )
            row = {
                "horizon": horizon + 1,
                "jepa_open_loop_over_initial": jepa_open_ratio,
                "jepa_open_loop_action_gain": jepa_action_gain,
                "jepa_direct_over_initial": jepa_direct_ratio,
                "jepa_direct_action_gain": jepa_direct_gain,
                "jepa_open_loop_action_mse": mean(
                    [
                        report[split]["action"]["horizons"]["aux_open_loop"][
                            horizon
                        ]
                        for report in jepa_reports
                    ]
                ),
                "jepa_direct_action_mse": mean(
                    [
                        report[split]["action"]["horizons"]["direct"][horizon]
                        for report in jepa_reports
                    ]
                ),
                "jepa_initial_persistence_mse": mean(
                    [
                        report[split]["action"]["horizons"][
                            "structured_initial_persistence"
                        ][horizon]
                        for report in jepa_reports
                    ]
                ),
            }
            key = f"h{horizon + 1}"
            if ridge and key in ridge.get("splits", {}).get(split, {}):
                entry = ridge["splits"][split][key]
                row["ridge_state_dt"] = entry["state_dt"]["model"]
                row["ridge_state_action_dt"] = entry["state_action"]["model"]
                row["ridge_action_gain_dt_matched"] = entry[
                    "action_gain_dt_matched"
                ]
                row["ridge_initial_persistence_mse"] = entry[
                    "state_action"
                ]["persistence"]
            mlp_entries = [
                report["splits"][split][key]
                for report in mlp_reports
                if key in report.get("splits", {}).get(split, {})
            ]
            if mlp_entries:
                gains = [
                    entry["action_gain_dt_matched"] for entry in mlp_entries
                ]
                row["mlp_state_dt"] = mean(
                    [entry["state_dt"]["model"] for entry in mlp_entries]
                )
                row["mlp_state_action_dt"] = mean(
                    [
                        entry["state_action_dt"]["model"]
                        for entry in mlp_entries
                    ]
                )
                row["mlp_action_gain_dt_matched"] = mean(gains)
                row["mlp_action_gain_dt_matched_std"] = (
                    statistics.stdev(gains) if len(gains) > 1 else 0.0
                )
                row["mlp_reports"] = len(mlp_entries)
                row["mlp_initial_persistence_mse"] = mean(
                    [
                        entry["state_action_dt"]["persistence"]
                        for entry in mlp_entries
                    ]
                )
            rows.append(row)
        output["splits"][split] = rows

        print(
            f"\n[{split}] JEPA reports={len(jepa_reports)} "
            f"MLP reports={len(mlp_reports)}"
        )
        print(
            "  h  JEPA open/init  JEPA act gain  JEPA direct/init  "
            "JEPA direct gain  ridge dt gain  MLP dt gain"
        )
        for row in rows:
            print(
                f"  {row['horizon']}  "
                f"{row['jepa_open_loop_over_initial']:>13.3f}  "
                f"{row['jepa_open_loop_action_gain']:>+12.2%}  "
                f"{row['jepa_direct_over_initial']:>16.3f}  "
                f"{row['jepa_direct_action_gain']:>15.2%}  "
                f"{row.get('ridge_action_gain_dt_matched', float('nan')):>+13.2%}  "
                f"{row.get('mlp_action_gain_dt_matched', float('nan')):>+10.2%}"
            )
        print("  absolute structured MSE (lower is better)")
        print(
            "  h  initial     JEPA open   JEPA direct  ridge       MLP"
        )
        for row in rows:
            print(
                f"  {row['horizon']}  "
                f"{row['jepa_initial_persistence_mse']:>9.5f}  "
                f"{row['jepa_open_loop_action_mse']:>10.5f}  "
                f"{row['jepa_direct_action_mse']:>11.5f}  "
                f"{row.get('ridge_state_action_dt', float('nan')):>10.5f}  "
                f"{row.get('mlp_state_action_dt', float('nan')):>9.5f}"
            )

    if not normalization_consistent:
        print(
            "\nNote: JEPA seeds use different normalization. The table reports "
            "ratios and gains, not raw cross-seed MSEs."
        )
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(output, indent=2), encoding="utf-8")
        print(f"\nWrote {args.json_out}")


if __name__ == "__main__":
    main()
