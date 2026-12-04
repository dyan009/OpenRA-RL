#!/usr/bin/env python3
"""Compare a JEPA architecture ablation with its matched baseline on val.

This is not a budget comparison: both sides must reach the same actual
optimizer step, and the action/no-action run arguments must differ only in the
predeclared ablation flag. The current use is ``aux_use_latent`` for the
structured aux head.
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
    _absolute_error,
    _episode_gain,
    _number,
    _validate_report,
    verified_training_steps,
)
from openra_env.jepa.reporting import (  # noqa: E402
    ProtocolError,
    check_consistent_protocols,
    source_hash_summary,
)
from summarize_jepa_ab import paired_bootstrap_interval  # noqa: E402

ABLATION_KEY = "aux_use_latent"
FORWARD_SOURCES = (
    "scripts/eval_jepa_ab.py",
    "openra_env/jepa/dataset.py",
    "openra_env/jepa/model.py",
    "openra_env/jepa/reporting.py",
)


def _load(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _fail(message: str) -> None:
    raise SystemExit(message)


def read_run_args(run_path: str) -> dict:
    path = Path(run_path).expanduser() / "run_meta.json"
    if not path.exists():
        _fail(f"missing run metadata: {path}")
    return (json.loads(path.read_text(encoding="utf-8")).get("args") or {})


def _forward_evaluator_sources(protocols: list[dict]) -> dict:
    values = {
        key: []
        for key in FORWARD_SOURCES
    }
    for protocol in protocols:
        sources = (protocol or {}).get("evaluator_sources") or {}
        for key in FORWARD_SOURCES:
            values[key].append(sources.get(key))
    inconsistent = {
        key: hashes
        for key, hashes in values.items()
        if not all(hashes) or len(set(hashes)) != 1
    }
    return {
        "keys": list(FORWARD_SOURCES),
        "hashes": values,
        "inconsistent": inconsistent,
        "consistent": not inconsistent,
    }


def _check_configuration(
    baseline: dict,
    ablation: dict,
    *,
    args_lookup=read_run_args,
) -> dict:
    details = {}
    for kind in ("action", "noaction"):
        baseline_run = baseline["protocol"].get(f"{kind}_run")
        ablation_run = ablation["protocol"].get(f"{kind}_run")
        if not baseline_run or not ablation_run:
            _fail(f"missing {kind} run path")
        base_args = args_lookup(baseline_run)
        ablation_args = args_lookup(ablation_run)
        keys = (set(base_args) | set(ablation_args)) - {"output"}
        differences = {
            key: [base_args.get(key), ablation_args.get(key)]
            for key in sorted(keys)
            if base_args.get(key) != ablation_args.get(key)
        }
        if set(differences) != {ABLATION_KEY}:
            _fail(
                f"{kind} runs differ in more than the declared ablation: "
                f"{differences}"
            )
        if differences[ABLATION_KEY] != [True, False]:
            _fail(
                f"{kind} ablation must be baseline {ABLATION_KEY}=True -> "
                f"ablation False; got {differences[ABLATION_KEY]}"
            )
        details[kind] = differences
    return details


def build_ablation_comparison(
    baseline: dict,
    ablation: dict,
    *,
    baseline_eval_path: str | None = None,
    ablation_eval_path: str | None = None,
    bootstrap_iterations: int = 2000,
    bootstrap_seed: int = 0,
    step_lookup=verified_training_steps,
    args_lookup=read_run_args,
) -> dict:
    baseline_info = _validate_report(baseline, "baseline")
    ablation_info = _validate_report(ablation, "ablation")
    protocols = [baseline_info["protocol"], ablation_info["protocol"]]
    try:
        check_consistent_protocols(protocols)
    except ProtocolError as exc:
        _fail(f"Refusing unmatched ablation comparison: {exc}")
    if baseline_info["protocol"].get("normalization") != ablation_info[
        "protocol"
    ].get("normalization"):
        _fail("baseline/ablation normalization differs")
    if baseline_info["episode_samples"] != ablation_info["episode_samples"]:
        _fail("baseline/ablation episode/sample cells differ")
    if baseline_info["action_seed"] != ablation_info["action_seed"]:
        _fail("baseline/ablation seeds differ")
    if baseline_info["horizon_length"] != ablation_info["horizon_length"]:
        _fail("baseline/ablation horizon counts differ")
    source = source_hash_summary(protocols)
    if source["drift"] or source["reported_drift"]:
        _fail(
            "Refusing ablation comparison with source drift: "
            f"{source['drift'] or source['reported_drift']}"
        )
    evaluator = _forward_evaluator_sources(protocols)
    if not evaluator["consistent"]:
        _fail(f"forward evaluator provenance differs: {evaluator}")
    baseline_steps = int(step_lookup(baseline, "baseline"))
    ablation_steps = int(step_lookup(ablation, "ablation"))
    if baseline_steps != ablation_steps:
        _fail(
            "ablation must match actual optimizer steps: "
            f"{baseline_steps} != {ablation_steps}"
        )
    configuration = _check_configuration(
        baseline, ablation, args_lookup=args_lookup
    )

    output = {
        "schema_version": 1,
        "baseline_eval": baseline_eval_path,
        "ablation_eval": ablation_eval_path,
        "seed": baseline_info["action_seed"],
        "actual_steps": baseline_steps,
        "configuration_difference": configuration,
        "source_frozen": source["frozen"],
        "forward_evaluator_sources": evaluator,
        "evaluator_sources_full": [
            (protocol or {}).get("evaluator_sources") for protocol in protocols
        ],
        "splits": {"val": {}},
    }

    for horizon_index in range(baseline_info["horizon_length"]):
        horizon = f"h{horizon_index + 1}"
        entry = {}
        for head in HEADS:
            key = HEAD_KEYS[head]
            base_action = _number(
                baseline["val"]["action"]["horizons"][key][horizon_index],
                f"baseline:action:{horizon}",
            )
            ablation_action = _number(
                ablation["val"]["action"]["horizons"][key][horizon_index],
                f"ablation:action:{horizon}",
            )
            base_noaction = _number(
                baseline["val"]["noaction"]["horizons"][key][horizon_index],
                f"baseline:noaction:{horizon}",
            )
            ablation_noaction = _number(
                ablation["val"]["noaction"]["horizons"][key][horizon_index],
                f"ablation:noaction:{horizon}",
            )
            base_gain = (base_noaction - base_action) / max(base_noaction, 1e-12)
            ablation_gain = (ablation_noaction - ablation_action) / max(
                ablation_noaction, 1e-12
            )
            entry[head] = {
                "baseline_action_mse": base_action,
                "ablation_action_mse": ablation_action,
                "action_mse_change": ablation_action / max(base_action, 1e-12)
                - 1.0,
                "baseline_noaction_mse": base_noaction,
                "ablation_noaction_mse": ablation_noaction,
                "noaction_mse_change": ablation_noaction
                / max(base_noaction, 1e-12)
                - 1.0,
                "baseline_action_gain": base_gain,
                "ablation_action_gain": ablation_gain,
                "gain_delta": ablation_gain - base_gain,
            }
        output["splits"]["val"][horizon] = entry

    overall = {}
    absolute_error = {}
    target_groups = {}
    for head in HEADS:
        gain_delta = {}
        for episode in sorted(baseline_info["rows"]):
            base_gain = _episode_gain(baseline_info["rows"][episode], head)
            ablation_gain = _episode_gain(
                ablation_info["rows"][episode], head
            )
            gain_delta[episode] = [ablation_gain - base_gain]
        overall[head] = {
            "mean": statistics.fmean(
                values[0] for values in gain_delta.values()
            ),
            "median": statistics.median(
                values[0] for values in gain_delta.values()
            ),
            "positive": sum(value[0] > 0 for value in gain_delta.values()),
            "n": len(gain_delta),
            "scope": "overall_episode_gain_not_horizon_specific",
            **paired_bootstrap_interval(
                gain_delta,
                iterations=bootstrap_iterations,
                seed=bootstrap_seed,
                seed_ids=["delta"],
            ),
        }
        absolute_error[head] = {}
        for model in ("action", "noaction"):
            changes = {}
            for episode in sorted(baseline_info["rows"]):
                base_error = _absolute_error(
                    baseline_info["model_rows"][model][episode], head
                )
                ablation_error = _absolute_error(
                    ablation_info["model_rows"][model][episode], head
                )
                changes[episode] = [
                    ablation_error / max(base_error, 1e-12) - 1.0
                ]
            absolute_error[head][model] = {
                "mean_relative_change": statistics.fmean(
                    value[0] for value in changes.values()
                ),
                "median_relative_change": statistics.median(
                    value[0] for value in changes.values()
                ),
                "improved": sum(value[0] < 0 for value in changes.values()),
                "n": len(changes),
                "scope": "overall_episode_absolute_structured_error",
                **paired_bootstrap_interval(
                    changes,
                    iterations=bootstrap_iterations,
                    seed=bootstrap_seed,
                    seed_ids=["delta"],
                ),
            }
    for group in sorted(
        set(baseline.get("val", {}).get("target_groups", {}))
        | set(ablation.get("val", {}).get("target_groups", {}))
    ):
        base_group = baseline["val"]["target_groups"][group]
        ablation_group = ablation["val"]["target_groups"][group]
        target_groups[group] = {
            "baseline_action_open_loop": base_group["action_open_loop"],
            "ablation_action_open_loop": ablation_group["action_open_loop"],
            "action_change": ablation_group["action_open_loop"]
            / max(base_group["action_open_loop"], 1e-12)
            - 1.0,
            "baseline_independent_gain": base_group[
                "action_gain_vs_independent"
            ],
            "ablation_independent_gain": ablation_group[
                "action_gain_vs_independent"
            ],
            "gain_delta": ablation_group["action_gain_vs_independent"]
            - base_group["action_gain_vs_independent"],
        }
    output["splits"]["val"]["per_episode_overall"] = overall
    output["splits"]["val"]["per_episode_absolute_error"] = absolute_error
    output["splits"]["val"]["target_groups"] = target_groups
    return output


def print_comparison(output: dict) -> None:
    print(
        f"[val] actual steps={output['actual_steps']} seed={output['seed']} "
        f"difference={output['configuration_difference']}"
    )
    for horizon, entry in output["splits"]["val"].items():
        if horizon in {
            "per_episode_overall",
            "per_episode_absolute_error",
            "target_groups",
        }:
            continue
        print(f"[val] {horizon}")
        for head, values in entry.items():
            print(
                f"  {head:9s} action={values['baseline_action_mse']:.5f}"
                f"->{values['ablation_action_mse']:.5f} "
                f"({values['action_mse_change']:+.2%}) "
                f"noaction={values['baseline_noaction_mse']:.5f}"
                f"->{values['ablation_noaction_mse']:.5f} "
                f"({values['noaction_mse_change']:+.2%}) "
                f"gain={values['baseline_action_gain']:+.2%}"
                f"->{values['ablation_action_gain']:+.2%} "
                f"delta={values['gain_delta'] * 100:+.2f} pp"
            )
    print("[val] overall per-episode structured gain delta")
    for head, values in output["splits"]["val"]["per_episode_overall"].items():
        print(
            f"  {head:9s} mean={values['mean'] * 100:+.2f} pp "
            f"median={values['median'] * 100:+.2f} pp "
            f"positive={values['positive']}/{values['n']} "
            f"bootstrap=[{values['bootstrap_95_low'] * 100:+.2f}, "
            f"{values['bootstrap_95_high'] * 100:+.2f}] pp"
        )
    print("[val] overall per-episode absolute structured error change")
    for head, models in output["splits"]["val"][
        "per_episode_absolute_error"
    ].items():
        for model, values in models.items():
            print(
                f"  {head:9s} {model:8s} "
                f"mean={values['mean_relative_change']:+.2%} "
                f"median={values['median_relative_change']:+.2%} "
                f"improved={values['improved']}/{values['n']} "
                f"bootstrap=[{values['bootstrap_95_low']:+.2%}, "
                f"{values['bootstrap_95_high']:+.2%}]"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare a JEPA ablation on val")
    parser.add_argument("--baseline-eval", required=True)
    parser.add_argument("--ablation-eval", required=True)
    parser.add_argument("--bootstrap-iterations", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    output = build_ablation_comparison(
        _load(args.baseline_eval),
        _load(args.ablation_eval),
        baseline_eval_path=args.baseline_eval,
        ablation_eval_path=args.ablation_eval,
        bootstrap_iterations=args.bootstrap_iterations,
        bootstrap_seed=args.bootstrap_seed,
    )
    print_comparison(output)
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(output, indent=2), encoding="utf-8"
        )
        print(f"Wrote {args.json_out}")


if __name__ == "__main__":
    main()
