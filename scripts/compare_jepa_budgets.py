#!/usr/bin/env python3
"""Compare two JEPA step budgets on validation data.

This is a development comparison, not a seed aggregation. It validates that
both pairs share data, normalization, seeds and episode cells, then reports
absolute structured error, action gains and paired per-episode changes.

The evaluator stores latent losses in ``per_episode['action']`` and
``per_episode['noaction']``. Those fields are not used here: structured
open-loop evidence comes from ``aux_open_loop_gain`` and the structured
per-episode errors in ``action.episode_rows`` / ``noaction.episode_rows``.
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

from openra_env.jepa.reporting import (  # noqa: E402
    ProtocolError,
    check_report_protocol,
    check_consistent_protocols,
    source_hash_summary,
)
from summarize_jepa_ab import paired_bootstrap_interval  # noqa: E402

HEADS = ("open_loop", "direct")
HEAD_KEYS = {"open_loop": "aux_open_loop", "direct": "direct"}


def _load(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _fail(message: str) -> None:
    raise SystemExit(message)


def _number(value, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise SystemExit(f"{label} is not numeric: {value!r}") from exc
    if not number == number or number in (float("inf"), float("-inf")):
        raise SystemExit(f"{label} is not finite: {value!r}")
    return number


def _episode_rows(rows, label: str) -> dict[str, dict]:
    if not isinstance(rows, list) or not rows:
        _fail(f"{label}: missing per-episode rows")
    result = {}
    for row in rows:
        if not isinstance(row, dict):
            _fail(f"{label}: malformed per-episode row")
        episode = str(row.get("episode") or "")
        if not episode:
            _fail(f"{label}: per-episode row has no episode ID")
        if episode in result:
            _fail(f"{label}: duplicate episode {episode}")
        samples = row.get("samples")
        if not isinstance(samples, int) or isinstance(samples, bool) or samples <= 0:
            _fail(f"{label}: invalid sample count for {episode}: {samples!r}")
        result[episode] = row
    return result


def _validate_report(report: dict, label: str) -> dict:
    protocol = report.get("protocol")
    try:
        check_report_protocol(protocol, source=label)
    except ProtocolError as exc:
        _fail(str(exc))
    if not isinstance(protocol.get("normalization"), dict) or not protocol[
        "normalization"
    ]:
        _fail(f"{label}: missing normalization fingerprint")
    content_digest = ((protocol.get("data") or {}).get("episode_content_sha256"))
    if not content_digest:
        _fail(f"{label}: missing complete episode-content digest")
    action_seed = protocol.get("action_seed")
    noaction_seed = protocol.get("noaction_seed")
    if action_seed is None or noaction_seed is None:
        _fail(f"{label}: missing action/no-action seed identity")
    if action_seed != noaction_seed:
        _fail(
            f"{label}: action seed {action_seed!r} != no-action seed "
            f"{noaction_seed!r}"
        )
    action_run = protocol.get("action_run")
    noaction_run = protocol.get("noaction_run")
    if not action_run or not noaction_run:
        _fail(f"{label}: missing action/no-action run paths")
    if Path(action_run).expanduser().resolve() == Path(noaction_run).expanduser().resolve():
        _fail(f"{label}: action and no-action run paths are identical")

    split = report.get("val")
    if not isinstance(split, dict):
        _fail(f"{label}: missing val split")
    samples = split.get("samples")
    if not isinstance(samples, int) or isinstance(samples, bool) or samples <= 0:
        _fail(f"{label}: invalid val sample count: {samples!r}")

    model_rows = {}
    horizon_length = None
    for model in ("action", "noaction"):
        model_report = split.get(model)
        if not isinstance(model_report, dict):
            _fail(f"{label}: missing val {model} report")
        rows = _episode_rows(
            model_report.get("episode_rows"), f"{label}:{model}"
        )
        if sum(row["samples"] for row in rows.values()) != samples:
            _fail(
                f"{label}: {model} per-episode samples sum to "
                f"{sum(row['samples'] for row in rows.values())}, expected {samples}"
            )
        for episode, row in rows.items():
            for key in HEAD_KEYS.values():
                _number(row.get(key), f"{label}:{model}:{episode}:{key}")
        horizons = model_report.get("horizons")
        if not isinstance(horizons, dict):
            _fail(f"{label}: missing {model} horizon metrics")
        lengths = {
            key: len(horizons.get(key) or [])
            for key in HEAD_KEYS.values()
        }
        if not all(lengths.values()) or len(set(lengths.values())) != 1:
            _fail(f"{label}: inconsistent {model} horizon arrays: {lengths}")
        if horizon_length is None:
            horizon_length = lengths["aux_open_loop"]
        elif horizon_length != lengths["aux_open_loop"]:
            _fail(
                f"{label}: action and no-action horizon counts differ: "
                f"{horizon_length} != {lengths['aux_open_loop']}"
            )
        model_rows[model] = rows

    top_rows = _episode_rows(
        split.get("per_episode"), f"{label}:per_episode"
    )
    if set(top_rows) != set(model_rows["action"]) or set(top_rows) != set(
        model_rows["noaction"]
    ):
        _fail(f"{label}: per-episode episode sets differ across report sections")
    for episode, row in top_rows.items():
        expected_samples = model_rows["action"][episode]["samples"]
        if row["samples"] != expected_samples:
            _fail(
                f"{label}: sample mismatch for {episode}: "
                f"{row['samples']} != {expected_samples}"
            )
        if model_rows["noaction"][episode]["samples"] != expected_samples:
            _fail(f"{label}: action/no-action sample mismatch for {episode}")
        if row.get("seed") != action_seed:
            _fail(
                f"{label}: per-episode seed {row.get('seed')!r} != "
                f"action seed {action_seed!r} for {episode}"
            )
        for key in ("aux_open_loop_gain", "direct_gain"):
            _number(row.get(key), f"{label}:{episode}:{key}")

    return {
        "protocol": protocol,
        "samples": samples,
        "episode_samples": {
            episode: row["samples"] for episode, row in top_rows.items()
        },
        "horizon_length": horizon_length,
        "rows": top_rows,
        "model_rows": model_rows,
        "action_seed": action_seed,
        "noaction_seed": noaction_seed,
    }


def verified_training_steps(report: dict, label: str) -> int:
    """Read the actual optimizer step from both checkpoints.

    ``run_meta.json``'s configured ``max_steps`` is not proof that training
    reached that budget. Optimizer state is; a missing or inconsistent
    checkpoint is therefore an error, not an unverified warning.
    """
    protocol = report.get("protocol") or {}
    runs = {
        "action": protocol.get("action_run"),
        "noaction": protocol.get("noaction_run"),
    }
    steps = {}
    for kind, run in runs.items():
        if not run:
            _fail(f"{label}: missing {kind} run path for step verification")
        root = Path(run).expanduser()
        meta_path = root / "run_meta.json"
        ckpt_path = root / "last.pt"
        if not meta_path.exists() or not ckpt_path.exists():
            _fail(f"{label}: {kind} run lacks run_meta.json or last.pt: {root}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        configured = (meta.get("args") or {}).get("max_steps")
        import torch

        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        optimizer = checkpoint.get("optimizer") or {}
        values = {
            int(state["step"])
            for state in (optimizer.get("state") or {}).values()
            if isinstance(state, dict) and "step" in state
        }
        if len(values) != 1:
            _fail(
                f"{label}: cannot determine one actual optimizer step for "
                f"{kind} checkpoint: {sorted(values)}"
            )
        actual = values.pop()
        if configured is not None and int(configured) != actual:
            _fail(
                f"{label}: {kind} configured max_steps={configured} but "
                f"checkpoint optimizer step={actual}"
            )
        steps[kind] = actual
    if steps["action"] != steps["noaction"]:
        _fail(
            f"{label}: action and no-action actual steps differ: {steps}"
        )
    return steps["action"]


def _episode_gain(row: dict, head: str) -> float:
    key = "aux_open_loop_gain" if head == "open_loop" else "direct_gain"
    return _number(row.get(key), f"episode {row.get('episode')}:{key}")


def _absolute_error(row: dict, head: str) -> float:
    return _number(row.get(HEAD_KEYS[head]), f"episode {row.get('episode')}:{head}")


def build_comparison(
    short: dict,
    long: dict,
    *,
    short_eval_path: str | None = None,
    long_eval_path: str | None = None,
    bootstrap_iterations: int = 2000,
    bootstrap_seed: int = 0,
    step_lookup=verified_training_steps,
) -> dict:
    """Validate two eval reports and build one budget comparison."""
    short_info = _validate_report(short, "short")
    long_info = _validate_report(long, "long")
    protocols = [short_info["protocol"], long_info["protocol"]]
    try:
        check_consistent_protocols(protocols)
    except ProtocolError as exc:
        _fail(f"Refusing unmatched budget comparison: {exc}")

    if short_info["protocol"].get("normalization") != long_info["protocol"].get(
        "normalization"
    ):
        _fail("short/long reports use different normalization statistics")
    if short_info["samples"] != long_info["samples"]:
        _fail(
            f"short/long val sample counts differ: "
            f"{short_info['samples']} != {long_info['samples']}"
        )
    if short_info["episode_samples"] != long_info["episode_samples"]:
        _fail("short/long reports use different val episode/sample cells")
    if short_info["action_seed"] != long_info["action_seed"]:
        _fail(
            f"short/long action seeds differ: "
            f"{short_info['action_seed']} != {long_info['action_seed']}"
        )
    if short_info["horizon_length"] != long_info["horizon_length"]:
        _fail("short/long reports have different horizon counts")

    source = source_hash_summary(protocols)
    if source["drift"] or source["reported_drift"]:
        _fail(
            "Refusing budget comparison with training source drift: "
            f"{source['drift'] or source['reported_drift']}"
        )
    short_steps = int(step_lookup(short, "short"))
    long_steps = int(step_lookup(long, "long"))
    if short_steps >= long_steps:
        _fail(
            f"budget comparison requires short_steps < long_steps; "
            f"got {short_steps} >= {long_steps}"
        )

    output = {
        "schema_version": 2,
        "short_eval": short_eval_path,
        "long_eval": long_eval_path,
        "protocol": protocols[0],
        "source_frozen": source["frozen"],
        "short_actual_steps": short_steps,
        "long_actual_steps": long_steps,
        "splits": {"val": {}},
    }

    for horizon_index in range(short_info["horizon_length"]):
        horizon = f"h{horizon_index + 1}"
        entry = {}
        for head in HEADS:
            key = HEAD_KEYS[head]
            short_action = _number(
                short["val"]["action"]["horizons"][key][horizon_index],
                f"short:action:{horizon}",
            )
            long_action = _number(
                long["val"]["action"]["horizons"][key][horizon_index],
                f"long:action:{horizon}",
            )
            short_noaction = _number(
                short["val"]["noaction"]["horizons"][key][horizon_index],
                f"short:noaction:{horizon}",
            )
            long_noaction = _number(
                long["val"]["noaction"]["horizons"][key][horizon_index],
                f"long:noaction:{horizon}",
            )
            entry[head] = {
                "short_action_mse": short_action,
                "long_action_mse": long_action,
                "short_action_delta": (long_action - short_action)
                / max(short_action, 1e-12),
                "short_noaction_mse": short_noaction,
                "long_noaction_mse": long_noaction,
                "short_noaction_delta": (long_noaction - short_noaction)
                / max(short_noaction, 1e-12),
                "short_action_gain": (short_noaction - short_action)
                / max(short_noaction, 1e-12),
                "long_action_gain": (long_noaction - long_action)
                / max(long_noaction, 1e-12),
                "gain_delta": (
                    (long_noaction - long_action) / max(long_noaction, 1e-12)
                    - (short_noaction - short_action) / max(short_noaction, 1e-12)
                ),
            }
        output["splits"]["val"][horizon] = entry

    overall_delta = {}
    episode_absolute_error = {}
    for head in HEADS:
        per_episode_delta = {}
        for episode in sorted(short_info["rows"]):
            short_gain = _episode_gain(short_info["rows"][episode], head)
            long_gain = _episode_gain(long_info["rows"][episode], head)
            per_episode_delta[episode] = [long_gain - short_gain]
        overall_delta[head] = {
            "mean": statistics.fmean(
                values[0] for values in per_episode_delta.values()
            ),
            "median": statistics.median(
                values[0] for values in per_episode_delta.values()
            ),
            "positive": sum(
                values[0] > 0 for values in per_episode_delta.values()
            ),
            "n": len(per_episode_delta),
            "scope": "overall_episode_gain_not_horizon_specific",
            **paired_bootstrap_interval(
                per_episode_delta,
                iterations=bootstrap_iterations,
                seed=bootstrap_seed,
                seed_ids=["delta"],
            ),
        }
        episode_absolute_error[head] = {}
        for model in ("action", "noaction"):
            per_episode_change = {}
            for episode in sorted(short_info["rows"]):
                short_error = _absolute_error(
                    short_info["model_rows"][model][episode], head
                )
                long_error = _absolute_error(
                    long_info["model_rows"][model][episode], head
                )
                per_episode_change[episode] = [
                    long_error / max(short_error, 1e-12) - 1.0
                ]
            episode_absolute_error[head][model] = {
                "mean_relative_change": statistics.fmean(
                    values[0] for values in per_episode_change.values()
                ),
                "median_relative_change": statistics.median(
                    values[0] for values in per_episode_change.values()
                ),
                "improved": sum(
                    values[0] < 0 for values in per_episode_change.values()
                ),
                "n": len(per_episode_change),
                "scope": "overall_episode_absolute_structured_error",
                **paired_bootstrap_interval(
                    per_episode_change,
                    iterations=bootstrap_iterations,
                    seed=bootstrap_seed,
                    seed_ids=["delta"],
                ),
            }
    output["splits"]["val"]["per_episode_overall"] = overall_delta
    output["splits"]["val"]["per_episode_absolute_error"] = (
        episode_absolute_error
    )
    return output


def print_comparison(output: dict) -> None:
    print(
        f"[val] actual steps {output['short_actual_steps']} -> "
        f"{output['long_actual_steps']}"
    )
    for horizon, entry in output["splits"]["val"].items():
        if horizon in {"per_episode_overall", "per_episode_absolute_error"}:
            continue
        print(f"[val] {horizon}")
        for head, values in entry.items():
            print(
                f"  {head:9s} action={values['short_action_mse']:.5f}"
                f"->{values['long_action_mse']:.5f} "
                f"({values['short_action_delta']:+.2%}) "
                f"noaction={values['short_noaction_mse']:.5f}"
                f"->{values['long_noaction_mse']:.5f} "
                f"({values['short_noaction_delta']:+.2%}) "
                f"gain={values['short_action_gain']:+.2%}"
                f"->{values['long_action_gain']:+.2%}"
            )
    print("[val] overall per-episode structured gain delta (not horizon-specific)")
    for head, delta in output["splits"]["val"]["per_episode_overall"].items():
        print(
            f"  {head:9s} mean={delta['mean'] * 100:+.2f} pp "
            f"median={delta['median'] * 100:+.2f} pp "
            f"positive={delta['positive']}/{delta['n']} "
            f"bootstrap=[{delta['bootstrap_95_low'] * 100:+.2f}, "
            f"{delta['bootstrap_95_high'] * 100:+.2f}] pp"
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
    parser = argparse.ArgumentParser(description="Compare JEPA budgets on val")
    parser.add_argument("--short-eval", required=True)
    parser.add_argument("--long-eval", required=True)
    parser.add_argument("--bootstrap-iterations", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    short = _load(args.short_eval)
    long = _load(args.long_eval)
    output = build_comparison(
        short,
        long,
        short_eval_path=args.short_eval,
        long_eval_path=args.long_eval,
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
