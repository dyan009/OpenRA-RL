#!/usr/bin/env python3
"""Aggregate per-seed JEPA budget comparisons.

Each per-seed comparison is recomputed from its evaluation reports, then the
supplied comparison JSON must match that recomputation. This prevents a stale
or hand-edited comparison from entering a multi-seed average.

The episode-level gain is overall (not horizon-specific), because the
evaluator stores that gain per episode rather than per horizon. Absolute
structured-error changes are reported separately from A/B gain changes.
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
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from compare_jepa_budgets import (  # noqa: E402
    HEAD_KEYS,
    HEADS,
    _episode_gain,
    _number,
    build_comparison,
)
from openra_env.jepa.reporting import (  # noqa: E402
    ProtocolError,
    check_consistent_protocols,
    evaluator_source_summary,
)
from summarize_jepa_ab import paired_bootstrap_interval, summarize  # noqa: E402


def _load(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _fail(message: str) -> None:
    raise SystemExit(message)


def _same_path(left: str | None, right: str | None) -> bool:
    if not left or not right:
        return False
    return Path(left).expanduser().resolve() == Path(right).expanduser().resolve()


def _compare_supplied(
    supplied: dict,
    expected: dict,
    *,
    short_path: str,
    long_path: str,
) -> None:
    if supplied.get("schema_version") != expected.get("schema_version"):
        _fail(
            "comparison was produced by an older/incompatible schema; "
            "regenerate it with the current comparator"
        )
    if not _same_path(supplied.get("short_eval"), short_path) or not _same_path(
        supplied.get("long_eval"), long_path
    ):
        _fail(
            "comparison does not reference the supplied short/long eval reports"
        )
    for key in ("short_actual_steps", "long_actual_steps"):
        if supplied.get(key) != expected.get(key):
            _fail(
                f"comparison {key}={supplied.get(key)!r} does not match "
                f"recomputed {expected.get(key)!r}"
            )
    if supplied.get("source_frozen") != expected.get("source_frozen"):
        _fail("comparison source_frozen disagrees with recomputed provenance")
    if supplied.get("splits") != expected.get("splits"):
        _fail(
            "comparison metrics disagree with a fresh recomputation from the "
            "supplied evaluation reports"
        )


def _episode_gain_delta(short: dict, long: dict, head: str) -> dict[str, float]:
    short_rows = {
        str(row["episode"]): row
        for row in short["val"].get("per_episode", [])
    }
    long_rows = {
        str(row["episode"]): row
        for row in long["val"].get("per_episode", [])
    }
    if not short_rows or set(short_rows) != set(long_rows):
        _fail("budget eval reports do not contain the same non-empty episodes")
    result = {}
    for episode in sorted(short_rows):
        if short_rows[episode].get("samples") != long_rows[episode].get(
            "samples"
        ):
            _fail(f"budget eval sample mismatch for episode {episode}")
        result[episode] = _episode_gain(
            long_rows[episode], head
        ) - _episode_gain(short_rows[episode], head)
    return result


def _absolute_error_change(
    short: dict, long: dict, head: str, model: str
) -> dict[str, float]:
    short_rows = {
        str(row["episode"]): row
        for row in short["val"][model].get("episode_rows", [])
    }
    long_rows = {
        str(row["episode"]): row
        for row in long["val"][model].get("episode_rows", [])
    }
    if not short_rows or set(short_rows) != set(long_rows):
        _fail(f"budget {model} reports have different episode cells")
    result = {}
    for episode in sorted(short_rows):
        short_error = _number(
            short_rows[episode].get(HEAD_KEYS[head]),
            f"short:{model}:{episode}:{head}",
        )
        long_error = _number(
            long_rows[episode].get(HEAD_KEYS[head]),
            f"long:{model}:{episode}:{head}",
        )
        result[episode] = long_error / max(short_error, 1e-12) - 1.0
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate budget comparisons")
    parser.add_argument("--comparison", nargs="+", required=True)
    parser.add_argument("--short-eval", nargs="+", required=True)
    parser.add_argument("--long-eval", nargs="+", required=True)
    parser.add_argument("--bootstrap-iterations", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()
    if not (
        len(args.comparison) == len(args.short_eval) == len(args.long_eval)
    ):
        _fail("comparison/eval lists must have equal length")

    comparisons = [_load(path) for path in args.comparison]
    short_reports = [_load(path) for path in args.short_eval]
    long_reports = [_load(path) for path in args.long_eval]

    expected = []
    seeds = []
    for supplied, short, long, short_path, long_path in zip(
        comparisons,
        short_reports,
        long_reports,
        args.short_eval,
        args.long_eval,
    ):
        current = build_comparison(
            short,
            long,
            short_eval_path=short_path,
            long_eval_path=long_path,
            bootstrap_iterations=args.bootstrap_iterations,
            bootstrap_seed=args.bootstrap_seed,
        )
        _compare_supplied(
            supplied,
            current,
            short_path=short_path,
            long_path=long_path,
        )
        if not current.get("source_frozen"):
            _fail("budget comparison is not source-frozen")
        seed = (short.get("protocol") or {}).get("action_seed")
        seeds.append(seed)
        expected.append((current, short, long))

    if len(set(seeds)) != len(seeds):
        _fail(f"duplicate budget seeds: {seeds}")
    if any(seed is None for seed in seeds):
        _fail(f"missing budget seed identity: {seeds}")

    all_protocols = [
        report["protocol"] for _, short, long in expected
        for report in (short, long)
    ]
    try:
        check_consistent_protocols(all_protocols)
    except ProtocolError as exc:
        _fail(f"budget seed reports use different protocols: {exc}")
    evaluator = evaluator_source_summary(all_protocols)
    if not evaluator["consistent"]:
        _fail(
            "budget seed reports have missing or inconsistent evaluator "
            f"provenance: {evaluator}"
        )
    normalizations = {
        json.dumps(report["protocol"].get("normalization"), sort_keys=True)
        for _, short, long in expected
        for report in (short, long)
    }
    if len(normalizations) != 1:
        _fail("budget seed reports use different normalization statistics")
    episode_cells = {
        tuple(
            (str(row["episode"]), int(row["samples"]))
            for row in short["val"].get("per_episode", [])
        )
        for _, short, _ in expected
    }
    if len(episode_cells) != 1:
        _fail("budget seeds use different val episode/sample cells")

    short_steps = {current["short_actual_steps"] for current, _, _ in expected}
    long_steps = {current["long_actual_steps"] for current, _, _ in expected}
    if len(short_steps) != 1 or len(long_steps) != 1:
        _fail(
            "budget seed comparisons do not share one actual step pair: "
            f"short={short_steps} long={long_steps}"
        )
    if next(iter(short_steps)) >= next(iter(long_steps)):
        _fail("short budget is not below the long budget")

    output = {
        "comparisons": args.comparison,
        "short_eval": args.short_eval,
        "long_eval": args.long_eval,
        "seeds": seeds,
        "source_frozen": True,
        "short_actual_steps": next(iter(short_steps)),
        "long_actual_steps": next(iter(long_steps)),
        "normalization": short_reports[0]["protocol"].get("normalization"),
        "episode_content_sha256": (
            (short_reports[0]["protocol"].get("data") or {}).get(
                "episode_content_sha256"
            )
        ),
        "evaluator_source_consistent": True,
        "splits": {"val": {}},
    }

    for horizon in ("h1", "h2", "h3", "h4"):
        entry = {}
        for head in HEADS:
            rows = [
                current["splits"]["val"][horizon][head]
                for current, _, _ in expected
            ]
            action_deltas = [row["short_action_delta"] for row in rows]
            noaction_deltas = [row["short_noaction_delta"] for row in rows]
            gain_deltas = [row["gain_delta"] for row in rows]
            entry[head] = {
                "short_action_mse": summarize(
                    [row["short_action_mse"] for row in rows]
                ),
                "long_action_mse": summarize(
                    [row["long_action_mse"] for row in rows]
                ),
                "action_mse_delta": summarize(action_deltas),
                "action_seeds_improved": sum(
                    value < 0 for value in action_deltas
                ),
                "short_noaction_mse": summarize(
                    [row["short_noaction_mse"] for row in rows]
                ),
                "long_noaction_mse": summarize(
                    [row["long_noaction_mse"] for row in rows]
                ),
                "noaction_mse_delta": summarize(noaction_deltas),
                "noaction_seeds_improved": sum(
                    value < 0 for value in noaction_deltas
                ),
                "short_action_gain": summarize(
                    [row["short_action_gain"] for row in rows]
                ),
                "long_action_gain": summarize(
                    [row["long_action_gain"] for row in rows]
                ),
                "gain_delta": summarize(gain_deltas),
                "gain_seeds_positive": sum(
                    value > 0 for value in gain_deltas
                ),
            }
        output["splits"]["val"][horizon] = entry

    overall = {}
    absolute_error = {}
    for head in HEADS:
        gain_by_episode: dict[str, list[float]] = {}
        error_by_episode: dict[str, dict[str, list[float]]] = {
            "action": {},
            "noaction": {},
        }
        for _, short, long in expected:
            for episode, value in _episode_gain_delta(short, long, head).items():
                gain_by_episode.setdefault(episode, []).append(value)
            for model in ("action", "noaction"):
                for episode, value in _absolute_error_change(
                    short, long, head, model
                ).items():
                    error_by_episode[model].setdefault(episode, []).append(
                        value
                    )
        gain_means = {
            episode: statistics.fmean(values)
            for episode, values in gain_by_episode.items()
        }
        overall[head] = {
            **summarize(list(gain_means.values())),
            "positive_episodes": sum(value > 0 for value in gain_means.values()),
            "scope": "overall_episode_gain_not_horizon_specific",
            **paired_bootstrap_interval(
                gain_by_episode,
                iterations=args.bootstrap_iterations,
                seed=args.bootstrap_seed,
                seed_ids=seeds,
            ),
        }
        absolute_error[head] = {}
        for model in ("action", "noaction"):
            means = {
                episode: statistics.fmean(values)
                for episode, values in error_by_episode[model].items()
            }
            absolute_error[head][model] = {
                **summarize(list(means.values())),
                "improved_episodes": sum(
                    value < 0 for value in means.values()
                ),
                "scope": "overall_episode_absolute_structured_error",
                **paired_bootstrap_interval(
                    error_by_episode[model],
                    iterations=args.bootstrap_iterations,
                    seed=args.bootstrap_seed,
                    seed_ids=seeds,
                ),
            }
    output["splits"]["val"]["per_episode_overall"] = overall
    output["splits"]["val"]["per_episode_absolute_error"] = absolute_error

    for horizon, entry in output["splits"]["val"].items():
        if horizon in {"per_episode_overall", "per_episode_absolute_error"}:
            continue
        print(f"[val] {horizon} seeds={seeds}")
        for head, values in entry.items():
            print(
                f"  {head:9s} action_delta="
                f"{values['action_mse_delta']['mean']:+.2%}"
                f"±{values['action_mse_delta']['std']:.2%} "
                f"improved={values['action_seeds_improved']}/{len(seeds)} | "
                f"noaction_delta="
                f"{values['noaction_mse_delta']['mean']:+.2%}"
                f"±{values['noaction_mse_delta']['std']:.2%} "
                f"improved={values['noaction_seeds_improved']}/{len(seeds)} | "
                f"gain {values['short_action_gain']['mean']:+.2%}"
                f"->{values['long_action_gain']['mean']:+.2%} "
                f"delta={values['gain_delta']['mean'] * 100:+.2f}"
                f"±{values['gain_delta']['std'] * 100:.2f} pp "
                f"positive={values['gain_seeds_positive']}/{len(seeds)}"
            )
    print("[val] overall per-episode structured gain delta")
    for head, values in overall.items():
        print(
            f"  {head:9s} mean={values['mean'] * 100:+.2f} pp "
            f"positive_episodes={values['positive_episodes']}/{values['n']} "
            f"bootstrap=[{values['bootstrap_95_low'] * 100:+.2f}, "
            f"{values['bootstrap_95_high'] * 100:+.2f}] pp"
        )
    print("[val] overall per-episode absolute structured error change")
    for head, models in absolute_error.items():
        for model, values in models.items():
            print(
                f"  {head:9s} {model:8s} mean={values['mean']:+.2%} "
                f"improved_episodes={values['improved_episodes']}/{values['n']} "
                f"bootstrap=[{values['bootstrap_95_low']:+.2%}, "
                f"{values['bootstrap_95_high']:+.2%}]"
            )

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(output, indent=2), encoding="utf-8"
        )
        print(f"Wrote {args.json_out}")


if __name__ == "__main__":
    main()
