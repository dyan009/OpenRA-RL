#!/usr/bin/env python3
"""Aggregate multiple JEPA A/B evaluation JSON files across seeds."""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openra_env.jepa.reporting import (
    ProtocolError,
    check_consistent_protocols,
    evaluator_source_summary,
    source_hash_summary,
)

METRICS = (
    ("latent_action", ("action", "model")),
    ("latent_noaction", ("noaction", "model")),
    ("teacher_action", ("action", "aux_teacher")),
    ("teacher_noaction", ("noaction", "aux_teacher")),
    ("open_loop_action", ("action", "aux_open_loop")),
    ("open_loop_noaction", ("noaction", "aux_open_loop")),
    ("direct_action", ("action", "direct")),
    ("direct_noaction", ("noaction", "direct")),
    ("structured_persistence", ("action", "structured_persistence")),
    (
        "structured_initial_persistence",
        ("action", "structured_initial_persistence"),
    ),
)
GAINS = (
    "action_vs_noaction_aux_teacher",
    "action_vs_noaction_aux_open_loop",
    "action_vs_noaction_direct",
)
INITIAL_GAINS = (
    ("open_loop_action_gain_vs_initial", ("action", "aux_open_loop_gain_vs_initial")),
    (
        "open_loop_noaction_gain_vs_initial",
        ("noaction", "aux_open_loop_gain_vs_initial"),
    ),
    ("direct_action_gain_vs_initial", ("action", "direct_gain_vs_initial")),
    (
        "direct_noaction_gain_vs_initial",
        ("noaction", "direct_gain_vs_initial"),
    ),
)
EPISODE_METRICS = (
    "aux_open_loop_gain",
    "direct_gain",
    "open_loop_gain_vs_initial",
)
TARGET_GROUPS = (
    "scalars",
    "own_units",
    "own_buildings",
    "enemy_units",
    "enemy_buildings",
    "production",
    "unit_types",
    "combat",
)
RATIOS = (
    (
        "latent_action_ratio",
        ("action", "model"),
        ("action", "persistence"),
    ),
    (
        "latent_noaction_ratio",
        ("noaction", "model"),
        ("noaction", "persistence"),
    ),
    (
        "teacher_action_ratio",
        ("action", "aux_teacher"),
        ("action", "structured_persistence"),
    ),
    (
        "teacher_noaction_ratio",
        ("noaction", "aux_teacher"),
        ("noaction", "structured_persistence"),
    ),
    (
        "open_loop_action_ratio",
        ("action", "aux_open_loop"),
        ("action", "structured_persistence"),
    ),
    (
        "open_loop_noaction_ratio",
        ("noaction", "aux_open_loop"),
        ("noaction", "structured_persistence"),
    ),
    (
        "direct_action_ratio",
        ("action", "direct"),
        ("action", "structured_initial_persistence"),
    ),
    (
        "direct_noaction_ratio",
        ("noaction", "direct"),
        ("noaction", "structured_initial_persistence"),
    ),
)


def get_path(data: dict, path: tuple[str, ...]) -> float | None:
    value = data
    for key in path:
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return float(value)


# Two-sided 95% critical values for Student's t. Beyond 30 degrees of freedom
# the normal approximation is close enough for this reporting helper.
_T95 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    15: 2.131,
    20: 2.086,
    25: 2.060,
    30: 2.042,
}


def _t_critical_95(degrees_of_freedom: int) -> float:
    if degrees_of_freedom <= 0:
        return 0.0
    if degrees_of_freedom in _T95:
        return _T95[degrees_of_freedom]
    candidates = [key for key in _T95 if key >= degrees_of_freedom]
    return _T95[min(candidates)] if candidates else 1.96


def _data_fingerprint(protocol: dict | None) -> dict | None:
    data = (protocol or {}).get("data")
    return data.get("files") if isinstance(data, dict) else None


def summarize(values: list[float]) -> dict:
    average = statistics.fmean(values)
    n = len(values)
    std = statistics.stdev(values) if n > 1 else 0.0
    t_critical = _t_critical_95(n - 1) if n > 1 else 0.0
    ci95 = t_critical * std / math.sqrt(n) if n > 1 else 0.0
    return {
        "mean": average,
        "std": std,
        "sem": std / math.sqrt(n) if n else 0.0,
        "ci95": ci95,
        "ci95_low": average - ci95,
        "ci95_high": average + ci95,
        "ci95_method": "student_t" if n > 1 else "single_sample",
        "ci95_scope": "seed_level_descriptive",
        "t_critical": t_critical,
        "min": min(values),
        "max": max(values),
        "n": n,
    }


def _percentile(sorted_values: list[float], fraction: float) -> float:
    index = min(len(sorted_values) - 1, max(0, int(round(fraction * (len(sorted_values) - 1)))))
    return sorted_values[index]


def paired_bootstrap_interval(
    values_by_episode: dict[str, list[float]],
    *,
    iterations: int,
    seed: int,
    seed_ids: list[int | str] | None = None,
) -> dict:
    """Two-way bootstrap over evaluated episodes and trained seeds.

    Each iteration resamples episodes with replacement and seed runs with
    replacement, then averages all selected episode/seed cells. This retains
    the shared seed effect that per-episode seed resampling averages away. It
    is descriptive: three trained seeds are still three seeds, and resampling
    cannot create new games.
    """
    episodes = sorted(values_by_episode)
    if len(episodes) < 2 or iterations <= 0:
        return {}
    seed_counts = {len(values) for values in values_by_episode.values()}
    if len(seed_counts) != 1:
        return {
            "bootstrap_error": (
                "episodes do not share a common seed axis: "
                f"{sorted(seed_counts)} values per episode"
            ),
            "interval_scope": "unavailable",
        }
    seed_count = seed_counts.pop()
    if seed_count < 1:
        return {
            "bootstrap_error": "no seed values to resample",
            "interval_scope": "unavailable",
        }
    if seed_ids is not None:
        if len(seed_ids) != seed_count or len(set(seed_ids)) != seed_count:
            return {
                "bootstrap_error": (
                    "seed IDs are missing, duplicated, or do not match the "
                    f"cell width: ids={seed_ids!r} width={seed_count}"
                ),
                "interval_scope": "unavailable",
            }
    rng = random.Random(seed)
    samples = []
    for _ in range(iterations):
        picked_episodes = [rng.choice(episodes) for _ in episodes]
        picked_seeds = [
            rng.randrange(seed_count) for _ in range(seed_count)
        ]
        cells = [
            values_by_episode[episode][seed_index]
            for episode in picked_episodes
            for seed_index in picked_seeds
        ]
        samples.append(statistics.fmean(cells))
    samples.sort()
    low = _percentile(samples, 0.025)
    high = _percentile(samples, 0.975)
    result = {
        "bootstrap_95_low": low,
        "bootstrap_95_high": high,
        "bootstrap_iterations": iterations,
        "bootstrap_seed": seed,
        "bootstrap_episodes": len(episodes),
        "bootstrap_seeds": seed_count,
        "bootstrap_weighting": "equal_episode_seed_cells",
        "interval_scope": "crossed_seed_episode_bootstrap_descriptive",
    }
    if seed_ids is not None:
        result["bootstrap_seed_ids"] = list(seed_ids)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate JEPA A/B evals")
    parser.add_argument("--eval", nargs="+", required=True)
    parser.add_argument("--json-out", default="")
    parser.add_argument("--bootstrap-iterations", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    args = parser.parse_args()

    reports = [json.loads(Path(path).read_text(encoding="utf-8")) for path in args.eval]
    protocols = [report.get("protocol") for report in reports]
    try:
        common = check_consistent_protocols(protocols)
    except ProtocolError as exc:
        raise SystemExit(f"Refusing to aggregate invalid reports: {exc}") from exc

    source = source_hash_summary(protocols)
    evaluator = evaluator_source_summary(protocols)
    environments = [
        json.dumps((protocol or {}).get("environment"), sort_keys=True)
        for protocol in protocols
    ]
    environment_consistent = len(set(environments)) == 1
    if not environment_consistent:
        print(
            "WARNING: evaluator environment differs across JEPA reports; "
            "the summary is not an environment-frozen aggregation."
        )
    if evaluator["missing_reports"] or evaluator["inconsistent"]:
        print(
            "WARNING: evaluator source is missing or differs across reports; "
            "the summary is not an evaluator-frozen aggregation."
        )
    if source["drift"] or source["reported_drift"]:
        print(
            "WARNING: source drift across evaluation runs. This is not a "
            f"frozen-code set: {source['drift'] or source['reported_drift']}"
        )
    normalization_fingerprints = [
        json.dumps((protocol or {}).get("normalization"), sort_keys=True)
        for protocol in protocols
    ]
    normalization_consistent = len(set(normalization_fingerprints)) == 1
    if not normalization_consistent:
        print(
            "WARNING: seeds use different normalization statistics. Raw MSE "
            "values are reported per seed but not averaged; ratios and "
            "action-vs-no-action gains remain comparable within each pair."
        )
    split_sets = [
        {key for key in report if key not in {"protocol"}} for report in reports
    ]
    if not split_sets or any(values != split_sets[0] for values in split_sets):
        raise SystemExit(
            "Refusing to aggregate reports with different split sets: "
            f"{[sorted(values) for values in split_sets]}"
        )
    splits = sorted(split_sets[0])
    output = {
        "files": args.eval,
        "protocol": {
            **common,
            "normalization": (
                (protocols[0] or {}).get("normalization")
                if normalization_consistent
                else None
            ),
            "normalization_consistent": normalization_consistent,
            "episode_content_sha256": (
                ((protocols[0] or {}).get("data") or {}).get(
                    "episode_content_sha256"
                )
            ),
            "source_drift": source["drift"] or source["reported_drift"],
            "source_required_missing": source["required_missing"],
            "source_frozen": source["frozen"],
            "evaluator_source_consistent": evaluator["consistent"],
            "evaluator_source_inconsistent": evaluator["inconsistent"],
            "evaluator_source_missing_reports": evaluator[
                "missing_reports"
            ],
            "environment_consistent": environment_consistent,
            "environments": [
                (protocol or {}).get("environment") for protocol in protocols
            ],
            "runs": [
                {
                    "file": path,
                    "action_run": (protocol or {}).get("action_run"),
                    "noaction_run": (protocol or {}).get("noaction_run"),
                    "data_root": ((protocol or {}).get("data") or {}).get(
                        "data_root"
                    ),
                    "action_seed": (protocol or {}).get("action_seed"),
                    "noaction_seed": (protocol or {}).get("noaction_seed"),
                    "source_hashes": (protocol or {}).get("source_hashes"),
                    "noaction_source_hashes": (protocol or {}).get(
                        "noaction_source_hashes"
                    ),
                    "source_drift": (protocol or {}).get("source_drift"),
                }
                for path, protocol in zip(args.eval, protocols)
            ],
        },
        "splits": {},
    }
    for split in splits:
        split_reports = [report[split] for report in reports]
        entry = {"normalization_consistent": normalization_consistent}
        for name, path in METRICS:
            values = [
                value
                for value in (get_path(report, path) for report in split_reports)
                if value is not None
            ]
            if values:
                if normalization_consistent:
                    entry[name] = summarize(values)
                else:
                    # Different per-feature scales make raw MSEs
                    # non-comparable across seeds. Keep the per-seed values
                    # visible without pretending they share a scale.
                    entry[name] = {
                        "values": values,
                        "comparable": False,
                        "n": len(values),
                    }
        for gain in GAINS:
            values = [
                float(report[gain])
                for report in split_reports
                if gain in report
            ]
            if values:
                entry[gain] = summarize(values)
                entry[gain]["positive"] = sum(value > 0 for value in values)
        for name, numerator_path, denominator_path in RATIOS:
            values = []
            for report in split_reports:
                numerator = get_path(report, numerator_path)
                denominator = get_path(report, denominator_path)
                if numerator is not None and denominator is not None:
                    values.append(numerator / max(denominator, 1e-12))
            if values:
                entry[name] = summarize(values)
        for name, path in INITIAL_GAINS:
            values = [
                value
                for value in (get_path(report, path) for report in split_reports)
                if value is not None
            ]
            if values:
                entry[name] = summarize(values)
                entry[name]["positive"] = sum(value > 0 for value in values)
        episode_rows: dict[str, dict[str, list[float]]] = {}
        episode_samples: dict[str, int] = {}
        report_seed_ids: list[int | str] | None = []
        has_episode_rows = [bool(report.get("per_episode")) for report in split_reports]
        if any(has_episode_rows) and not all(has_episode_rows):
            raise SystemExit(
                f"[{split}] some reports have per-episode rows and others do not"
            )
        if all(has_episode_rows):
            expected_cells = None
            for report, protocol in zip(split_reports, protocols):
                rows = report.get("per_episode")
                if not isinstance(rows, list) or not rows:
                    raise SystemExit(f"[{split}] missing per-episode rows")
                seed_values = [row.get("seed") for row in rows]
                if any(value is None for value in seed_values) and any(
                    value is not None for value in seed_values
                ):
                    raise SystemExit(
                        f"[{split}] report mixes missing and present row seeds"
                    )
                row_seeds = {
                    value for value in seed_values if value is not None
                }
                if len(row_seeds) > 1:
                    raise SystemExit(
                        f"[{split}] multiple seed IDs in one report: "
                        f"{sorted(row_seeds)}"
                    )
                protocol_seed = (protocol or {}).get("action_seed")
                if row_seeds:
                    seed_id = next(iter(row_seeds))
                    if protocol_seed is not None and seed_id != protocol_seed:
                        raise SystemExit(
                            f"[{split}] row seed {seed_id!r} != protocol "
                            f"action seed {protocol_seed!r}"
                        )
                else:
                    seed_id = protocol_seed
                if seed_id is None:
                    raise SystemExit(
                        f"[{split}] cannot identify a non-null seed for a report"
                    )
                report_seed_ids.append(seed_id)

                cells = {}
                for row in rows:
                    episode = str(row.get("episode") or "")
                    samples = row.get("samples")
                    if not episode or episode in cells:
                        raise SystemExit(
                            f"[{split}] missing or duplicate episode ID"
                        )
                    if not isinstance(samples, int) or isinstance(samples, bool) or samples <= 0:
                        raise SystemExit(
                            f"[{split}] invalid sample count for {episode}: "
                            f"{samples!r}"
                        )
                    cells[episode] = samples
                if expected_cells is None:
                    expected_cells = cells
                elif cells != expected_cells:
                    raise SystemExit(
                        f"[{split}] reports use different episode/sample cells"
                    )
                split_samples = report.get("samples")
                if split_samples != sum(cells.values()):
                    raise SystemExit(
                        f"[{split}] per-episode samples sum to "
                        f"{sum(cells.values())}, expected {split_samples}"
                    )
                for row in rows:
                    episode = str(row["episode"])
                    episode_samples[episode] = int(row["samples"])
                    bucket = episode_rows.setdefault(episode, {})
                    for metric in EPISODE_METRICS:
                        if metric not in row:
                            raise SystemExit(
                                f"[{split}] {episode} is missing {metric}"
                            )
                        bucket.setdefault(metric, []).append(float(row[metric]))
            if len(set(report_seed_ids)) != len(report_seed_ids):
                raise SystemExit(
                    f"[{split}] duplicate seed IDs: {report_seed_ids}"
                )
            for episode, bucket in episode_rows.items():
                for metric in EPISODE_METRICS:
                    if len(bucket.get(metric, [])) != len(report_seed_ids):
                        raise SystemExit(
                            f"[{split}] incomplete seed cells for {episode}/"
                            f"{metric}: {len(bucket.get(metric, []))} of "
                            f"{len(report_seed_ids)}"
                        )
        else:
            for protocol in protocols:
                seed_id = (protocol or {}).get("action_seed")
                if seed_id is None:
                    raise SystemExit(
                        f"[{split}] reports lack per-episode rows and seed identity"
                    )
                report_seed_ids.append(seed_id)
            if len(set(report_seed_ids)) != len(report_seed_ids):
                raise SystemExit(
                    f"[{split}] duplicate seed IDs: {report_seed_ids}"
                )
        if episode_rows:
            entry["per_episode"] = {
                "episodes": len(episode_rows),
                "seeds": len(split_reports),
                "seed_ids": report_seed_ids,
                "metrics": {},
            }
            for metric in EPISODE_METRICS:
                values = [
                    statistics.fmean(bucket[metric])
                    for bucket in episode_rows.values()
                    if metric in bucket
                ]
                if values:
                    by_episode = {
                        episode: bucket[metric]
                        for episode, bucket in episode_rows.items()
                        if metric in bucket
                    }
                    weighted_pairs = [
                        (
                            statistics.fmean(bucket[metric]),
                            episode_samples[episode],
                        )
                        for episode, bucket in episode_rows.items()
                        if metric in bucket
                    ]
                    weighted_total = sum(weight for _, weight in weighted_pairs)
                    sample_weighted_mean = (
                        sum(value * weight for value, weight in weighted_pairs)
                        / weighted_total
                        if weighted_total
                        else None
                    )
                    entry["per_episode"]["metrics"][metric] = {
                        **summarize(values),
                        **paired_bootstrap_interval(
                            by_episode,
                            iterations=args.bootstrap_iterations,
                            seed=args.bootstrap_seed,
                            seed_ids=report_seed_ids,
                        ),
                        "sample_weighted_mean": sample_weighted_mean,
                        "weighting": "mean_is_episode_equal",
                        "positive": sum(value > 0 for value in values),
                    }
        group_metrics: dict[str, dict[str, dict]] = {}
        for report in split_reports:
            groups = report.get("target_groups", {})
            for group, values in groups.items():
                bucket = group_metrics.setdefault(group, {})
                for metric in (
                    "action_open_loop",
                    "independent_noaction_open_loop",
                    "same_model_zero_open_loop",
                    "action_gain_vs_independent",
                    "action_gain_vs_same_model_zero",
                    "action_over_initial",
                ):
                    if metric in values:
                        bucket.setdefault(metric, []).append(float(values[metric]))
        if group_metrics:
            entry["target_groups"] = {
                group: {
                    metric: {
                        **summarize(values),
                        "positive": sum(value > 0 for value in values),
                    }
                    for metric, values in metrics.items()
                }
                for group, metrics in group_metrics.items()
            }
        entry["seeds"] = len(split_reports)
        output["splits"][split] = entry

        print(f"\n[{split}] seeds={len(split_reports)}")
        for name, _ in METRICS:
            stats = entry.get(name)
            if stats is None:
                continue
            if "mean" not in stats:
                print(
                    f"  {name:30s} per-seed "
                    + " ".join(f"{value:.6f}" for value in stats["values"])
                    + " (not averaged: normalization differs)"
                )
                continue
            print(
                f"  {name:30s} {stats['mean']:.6f} "
                f"± {stats['std']:.6f} [{stats['min']:.6f}, {stats['max']:.6f}]"
            )
        for gain in GAINS:
            stats = entry.get(gain)
            if stats is None:
                continue
            print(
                f"  {gain:30s} {stats['mean']:+.2%} "
                f"± {stats['std']:.2%} "
                f"positive={stats['positive']}/{stats['n']}"
            )
        for name, _numerator, _denominator in RATIOS:
            stats = entry.get(name)
            if stats is None:
                continue
            print(
                f"  {name:30s} {stats['mean']:.3f} "
                f"± {stats['std']:.3f} [{stats['min']:.3f}, {stats['max']:.3f}]"
            )
        for name, _path in INITIAL_GAINS:
            stats = entry.get(name)
            if stats is None:
                continue
            print(
                f"  {name:30s} {stats['mean']:+.2%} "
                f"± {stats['std']:.2%} "
                f"positive={stats['positive']}/{stats['n']}"
            )
        episode = entry.get("per_episode")
        if episode:
            print(
                f"  per-episode ({episode['episodes']} episodes, "
                f"{episode['seeds']} seeds)"
            )
            for metric, stats in episode["metrics"].items():
                interval = ""
                if "bootstrap_95_low" in stats:
                    interval = (
                        f" bootstrap=[{stats['bootstrap_95_low']:+.2%}, "
                        f"{stats['bootstrap_95_high']:+.2%}]"
                    )
                elif "bootstrap_error" in stats:
                    interval = f" bootstrap={stats['bootstrap_error']}"
                weighted = ""
                if stats.get("sample_weighted_mean") is not None:
                    weighted = (
                        f" sample_weighted={stats['sample_weighted_mean']:+.2%}"
                    )
                print(
                    f"    {metric:28s} {stats['mean']:+.2%} "
                    f"± {stats['std']:.2%} "
                    f"positive={stats['positive']}/{stats['n']}"
                    f"{weighted}{interval}"
                )
        target_groups = entry.get("target_groups")
        if target_groups:
            print("  target groups (open-loop):")
            for group, metrics in target_groups.items():
                independent = metrics.get("action_gain_vs_independent")
                same_model = metrics.get("action_gain_vs_same_model_zero")
                over_initial = metrics.get("action_over_initial")
                if not independent or not same_model or not over_initial:
                    continue
                print(
                    f"    {group:16s} independent="
                    f"{independent['mean']:+.2%}±{independent['std']:.2%} "
                    f"same_model_zero={same_model['mean']:+.2%}"
                    f"±{same_model['std']:.2%} "
                    f"over_initial={over_initial['mean']:.3f}"
                )

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(output, indent=2), encoding="utf-8")
        print(f"\nWrote {args.json_out}")


if __name__ == "__main__":
    main()
