#!/usr/bin/env python3
"""Summarize matched ridge/MLP baselines across seeds.

The comparator produces the JEPA-vs-baseline table. This script separately
checks that every baseline report used one data/content fingerprint, one
training subset, one baseline source and aligned per-episode cells, then reports
absolute error plus episode-equal and sample-weighted action gains with a
crossed episode/seed bootstrap.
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
)
from summarize_jepa_ab import (  # noqa: E402
    paired_bootstrap_interval,
    summarize,
)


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


def _protocol(report: dict, label: str) -> dict:
    protocol = report.get("protocol") or {}
    try:
        check_report_protocol(protocol, source=label, require_open_loop=False)
    except ProtocolError as exc:
        _fail(str(exc))
    if not ((protocol.get("data") or {}).get("episode_content_sha256")):
        _fail(f"{label}: missing complete episode-content fingerprint")
    view = protocol.get("training_view")
    if not isinstance(view, dict):
        _fail(f"{label}: missing training-view selection")
    if not view.get("index_sha256") or not view.get("selected"):
        _fail(f"{label}: incomplete training-view digest")
    if not view.get("episodes_selected"):
        _fail(f"{label}: training view records no selected episodes")
    if not isinstance(protocol.get("baseline_sources"), dict) or not protocol[
        "baseline_sources"
    ]:
        _fail(f"{label}: missing baseline source inventory")
    if not protocol.get("device"):
        _fail(f"{label}: missing execution device")
    return protocol


def _episode_cells(rows, label: str) -> dict[str, int]:
    if not isinstance(rows, list) or not rows:
        _fail(f"{label}: missing per-episode rows")
    result = {}
    for row in rows:
        episode = str(row.get("episode") or "")
        samples = row.get("samples")
        if not episode or episode in result:
            _fail(f"{label}: missing or duplicate episode ID")
        if not isinstance(samples, int) or isinstance(samples, bool) or samples <= 0:
            _fail(f"{label}: invalid sample count for {episode}: {samples!r}")
        result[episode] = samples
    return result


def _validate_mlp_cells(mlp_reports: list[dict], splits: set[str]) -> None:
    cells_by_horizon: dict[tuple[str, str], dict[str, int]] = {}
    for report_index, report in enumerate(mlp_reports):
        for split in splits:
            for horizon in ("h1", "h2", "h3", "h4"):
                row = report["splits"][split].get(horizon)
                if not isinstance(row, dict):
                    _fail(
                        f"mlp[{report_index}]: missing {split}/{horizon}"
                    )
                state = row.get("state_dt") or {}
                state_action = row.get("state_action_dt") or {}
                state_cells = _episode_cells(state.get("per_episode"), f"mlp[{report_index}]:{split}:{horizon}:state_dt")
                action_cells = _episode_cells(state_action.get("per_episode"), f"mlp[{report_index}]:{split}:{horizon}:state_action_dt")
                if state_cells != action_cells:
                    _fail(
                        f"mlp[{report_index}]: per-episode cells differ between "
                        f"state_dt and state_action_dt for {split}/{horizon}"
                    )
                key = (split, horizon)
                if key in cells_by_horizon and cells_by_horizon[key] != state_cells:
                    _fail(
                        f"MLP reports use different per-episode cells for "
                        f"{split}/{horizon}"
                    )
                cells_by_horizon[key] = state_cells
                _number(
                    row.get("action_gain_dt_matched"),
                    f"mlp[{report_index}]:{split}:{horizon}:gain",
                )


def _validate_ridge_cells(ridge: dict | None, mlp_reports: list[dict], splits: set[str]) -> None:
    if ridge is None or not mlp_reports:
        return
    for split in splits:
        for horizon in ("h1", "h2", "h3", "h4"):
            ridge_row = ridge.get("splits", {}).get(split, {}).get(horizon)
            if not isinstance(ridge_row, dict):
                _fail(f"ridge: missing {split}/{horizon}")
            ridge_cells = _episode_cells(
                ridge_row.get("per_episode"), f"ridge:{split}:{horizon}"
            )
            mlp_cells = _episode_cells(
                mlp_reports[0]["splits"][split][horizon]["state_dt"].get(
                    "per_episode"
                ),
                f"mlp[0]:{split}:{horizon}",
            )
            if ridge_cells != mlp_cells:
                _fail(
                    f"ridge and MLP use different per-episode cells for "
                    f"{split}/{horizon}"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize matched baselines")
    parser.add_argument("--mlp", nargs="+", required=True)
    parser.add_argument("--ridge", default="")
    parser.add_argument("--bootstrap-iterations", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    mlp_reports = [_load(path) for path in args.mlp]
    ridge = _load(args.ridge) if args.ridge else None
    reports = ([ridge] if ridge else []) + mlp_reports
    protocols = [
        _protocol(report, f"baseline[{index}]")
        for index, report in enumerate(reports)
    ]
    first = protocols[0]
    for index, protocol in enumerate(protocols[1:], start=1):
        for key in (
            "min_command_transitions",
            "frame_stride",
            "visibility_mode",
            "seq_len",
            "image_size",
            "require_commands",
            "action_context_mode",
        ):
            if protocol.get(key) != first.get(key):
                _fail(
                    f"baseline[{index}] protocol mismatch: {key}="
                    f"{protocol.get(key)!r} != {first.get(key)!r}"
                )
        if protocol.get("data", {}).get("files") != first.get("data", {}).get(
            "files"
        ):
            _fail(f"baseline[{index}] split fingerprint differs")
        if protocol.get("data", {}).get("episode_content_sha256") != first.get(
            "data", {}
        ).get("episode_content_sha256"):
            _fail(f"baseline[{index}] content fingerprint differs")
        if protocol.get("normalization") != first.get("normalization"):
            _fail(f"baseline[{index}] normalization differs")
        if protocol.get("training_view") != first.get("training_view"):
            _fail(f"baseline[{index}] training view differs")
        if protocol.get("baseline_sources") != first.get("baseline_sources"):
            _fail(f"baseline[{index}] baseline source differs")
        if protocol.get("device") != first.get("device"):
            _fail(f"baseline[{index}] execution device differs")

    seeds = [
        protocol.get("seed")
        for protocol in protocols
        if protocol.get("model") == "mlp"
    ]
    if len(seeds) != len(mlp_reports) or any(
        not isinstance(seed, int) or isinstance(seed, bool) for seed in seeds
    ):
        _fail(f"MLP records must have explicit integer seeds: {seeds}")
    if len(set(seeds)) != len(seeds):
        _fail(f"duplicate MLP seeds: {seeds}")

    split_sets = [set(report.get("splits", {})) for report in mlp_reports]
    if not split_sets or any(splits != split_sets[0] for splits in split_sets):
        _fail("MLP reports have different split sets")
    splits = sorted(split_sets[0])
    _validate_mlp_cells(mlp_reports, set(splits))
    _validate_ridge_cells(ridge, mlp_reports, set(splits))

    output = {
        "files": {"ridge": args.ridge or None, "mlp": args.mlp},
        "protocol": {
            "data": first.get("data"),
            "normalization": first.get("normalization"),
            "seq_len": first.get("seq_len"),
            "image_size": first.get("image_size"),
            "visibility_mode": first.get("visibility_mode"),
            "require_commands": first.get("require_commands"),
            "min_command_transitions": first.get("min_command_transitions"),
            "frame_stride": first.get("frame_stride"),
            "training_view": first.get("training_view"),
            "baseline_sources": first.get("baseline_sources"),
            "device": sorted(
                {str(protocol.get("device")) for protocol in protocols}
            ),
        },
        "mlp_seeds": seeds,
        "splits": {},
    }

    for split in splits:
        entry = {}
        for horizon in ("h1", "h2", "h3", "h4"):
            mlp_entries = [
                report["splits"][split][horizon] for report in mlp_reports
            ]
            gains = [
                row["action_gain_dt_matched"] for row in mlp_entries
            ]
            mses = [row["state_action_dt"]["model"] for row in mlp_entries]
            state_mses = [row["state_dt"]["model"] for row in mlp_entries]
            per_episode: dict[str, list[float]] = {}
            sample_counts: dict[str, int] = {}
            for report, seed in zip(mlp_reports, seeds):
                row = report["splits"][split][horizon]
                state_rows = {
                    item["episode"]: item
                    for item in row["state_dt"]["per_episode"]
                }
                for item in row["state_action_dt"]["per_episode"]:
                    baseline = state_rows.get(item["episode"])
                    if baseline is None:
                        _fail(
                            f"MLP seed {seed}: missing state_dt baseline for "
                            f"{item['episode']}"
                        )
                    if item["samples"] != baseline["samples"]:
                        _fail(
                            f"MLP seed {seed}: sample mismatch for "
                            f"{item['episode']}"
                        )
                    previous = sample_counts.setdefault(
                        item["episode"], int(item["samples"])
                    )
                    if previous != int(item["samples"]):
                        _fail(
                            f"MLP seeds disagree on sample count for "
                            f"{item['episode']}"
                        )
                    gain = (baseline["model"] - item["model"]) / max(
                        baseline["model"], 1e-12
                    )
                    per_episode.setdefault(item["episode"], []).append(gain)
            episode_means = {
                episode: statistics.fmean(values)
                for episode, values in per_episode.items()
            }
            weights = [sample_counts[episode] for episode in episode_means]
            weighted = (
                sum(
                    value * sample_counts[episode]
                    for episode, value in episode_means.items()
                )
                / sum(weights)
                if weights
                else None
            )
            entry[horizon] = {
                "mlp_action_mse": summarize(mses),
                "mlp_state_dt_mse": summarize(state_mses),
                "mlp_action_gain_dt_matched": summarize(gains),
                "mlp_positive_seeds": sum(gain > 0 for gain in gains),
                "per_episode_gain": {
                    **summarize(list(episode_means.values())),
                    "sample_weighted_mean": weighted,
                    "weighting": "mean_is_episode_equal",
                    "positive": sum(
                        value > 0 for value in episode_means.values()
                    ),
                    **paired_bootstrap_interval(
                        per_episode,
                        iterations=args.bootstrap_iterations,
                        seed=args.bootstrap_seed,
                        seed_ids=seeds,
                    ),
                },
                "per_episode_samples": sample_counts,
            }
        output["splits"][split] = entry

    for split, entry in output["splits"].items():
        print(f"[{split}] MLP seeds={seeds}")
        for horizon, values in entry.items():
            gain = values["mlp_action_gain_dt_matched"]
            mse = values["mlp_action_mse"]
            per_episode = values["per_episode_gain"]
            interval = ""
            if "bootstrap_95_low" in per_episode:
                interval = (
                    f" bootstrap=[{per_episode['bootstrap_95_low']:+.2%}, "
                    f"{per_episode['bootstrap_95_high']:+.2%}]"
                )
            print(
                f"  {horizon} MSE={mse['mean']:.5f}±{mse['std']:.5f} "
                f"gain={gain['mean']:+.2%}±{gain['std']:.2%} "
                f"positive_seeds={values['mlp_positive_seeds']}/{len(seeds)} "
                f"episode_mean={per_episode['mean']:+.2%} "
                f"weighted={per_episode['sample_weighted_mean']:+.2%}"
                f"{interval}"
            )

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(output, indent=2), encoding="utf-8"
        )
        print(f"Wrote {args.json_out}")


if __name__ == "__main__":
    main()
