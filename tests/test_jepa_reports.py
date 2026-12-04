"""Regression tests for cross-seed JEPA report aggregation."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load_summary():
    spec = importlib.util.spec_from_file_location(
        "jepa_summary", ROOT / "scripts" / "summarize_jepa_ab.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_compare():
    spec = importlib.util.spec_from_file_location(
        "jepa_compare", ROOT / "scripts" / "compare_jepa_baselines.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_budget_compare():
    spec = importlib.util.spec_from_file_location(
        "jepa_budget_compare", ROOT / "scripts" / "compare_jepa_budgets.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_budget_summary():
    spec = importlib.util.spec_from_file_location(
        "jepa_budget_summary", ROOT / "scripts" / "summarize_jepa_budgets.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_baseline_summary():
    spec = importlib.util.spec_from_file_location(
        "jepa_baseline_summary", ROOT / "scripts" / "summarize_jepa_baselines.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_ablation_compare():
    spec = importlib.util.spec_from_file_location(
        "jepa_ablation_compare", ROOT / "scripts" / "compare_jepa_ablations.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_summary_uses_sample_std_and_student_t():
    summary = _load_summary()
    stats = summary.summarize([1.0, 2.0, 3.0])
    assert stats["mean"] == pytest.approx(2.0)
    assert stats["std"] == pytest.approx(1.0)
    assert stats["t_critical"] == pytest.approx(4.303)
    assert stats["ci95"] == pytest.approx(4.303 / 3**0.5)
    assert stats["ci95_method"] == "student_t"
    assert stats["ci95_scope"] == "seed_level_descriptive"


def test_crossed_bootstrap_is_deterministic_and_paired():
    summary = _load_summary()
    values = {
        "ep-a": [0.01, 0.02, 0.03],
        "ep-b": [0.04, 0.05, 0.06],
        "ep-c": [0.07, 0.08, 0.09],
    }
    first = summary.paired_bootstrap_interval(values, iterations=200, seed=7)
    second = summary.paired_bootstrap_interval(values, iterations=200, seed=7)
    assert first == second
    assert first["bootstrap_95_low"] <= first["bootstrap_95_high"]
    assert first["interval_scope"] == "crossed_seed_episode_bootstrap_descriptive"
    assert first["bootstrap_seeds"] == 3


def test_crossed_bootstrap_uses_explicit_seed_ids():
    summary = _load_summary()
    values = {
        "ep-a": [0.01, 0.02],
        "ep-b": [0.03, 0.04],
    }
    result = summary.paired_bootstrap_interval(
        values, iterations=50, seed=7, seed_ids=[7, 17]
    )
    assert result["bootstrap_seed_ids"] == [7, 17]
    duplicate = summary.paired_bootstrap_interval(
        values, iterations=50, seed=7, seed_ids=[7, 7]
    )
    assert duplicate["interval_scope"] == "unavailable"
    assert "duplicated" in duplicate["bootstrap_error"]


def test_crossed_bootstrap_retains_shared_seed_effect():
    summary = _load_summary()
    # Every episode has the same seed effect. Per-episode seed sampling would
    # average this away; the two-way bootstrap must retain it.
    values = {
        f"ep-{index:03d}": [-0.3, 0.0, 0.3] for index in range(60)
    }
    result = summary.paired_bootstrap_interval(values, iterations=1000, seed=7)
    assert result["bootstrap_95_low"] < -0.1
    assert result["bootstrap_95_high"] > 0.1
    assert result["bootstrap_weighting"] == "equal_episode_seed_cells"


def _protocol(**overrides):
    protocol = {
        "action_context_mode": "initial",
        "open_loop_valid": True,
        "shuffle_seed": 0,
        "seq_len": 4,
        "image_size": 96,
        "visibility_mode": "raw",
        "require_commands": True,
        "min_command_transitions": 1,
        "frame_stride": 1,
        "normalization": {"scalar_mean": {"sha256": "a"}},
        "data": {
            "data_root": "/data",
            "files": {
                "splits/train.json": "t",
                "splits/val.json": "v",
                "splits/test.json": "s",
                "episode_index.jsonl": "i",
                "dataset_meta.json": "m",
            },
        },
    }
    protocol.update(overrides)
    return protocol


def test_report_protocol_rejects_teacher_and_incomplete_data():
    from openra_env.jepa.reporting import ProtocolError, check_report_protocol

    check_report_protocol(_protocol())
    with pytest.raises(ProtocolError):
        check_report_protocol(_protocol(open_loop_valid=False))
    with pytest.raises(ProtocolError):
        check_report_protocol(_protocol(action_context_mode="teacher"))
    with pytest.raises(ProtocolError):
        check_report_protocol(_protocol(action_context_mode="future_truth"))
    missing_mode = _protocol()
    missing_mode.pop("action_context_mode")
    with pytest.raises(ProtocolError):
        check_report_protocol(missing_mode)
    with pytest.raises(ProtocolError):
        check_report_protocol(
            _protocol(data={"files": {"splits/val.json": "v"}})
        )


def test_consistent_protocols_reject_mixed_content_digests():
    from openra_env.jepa.reporting import (
        ProtocolError,
        check_consistent_protocols,
    )

    old = _protocol()
    new = _protocol()
    new["data"] = {**new["data"], "episode_content_sha256": "content"}
    other = _protocol()
    other["data"] = {**other["data"], "episode_content_sha256": "other"}
    with pytest.raises(ProtocolError, match="mix complete"):
        check_consistent_protocols([old, new])
    with pytest.raises(ProtocolError, match="different episode-content"):
        check_consistent_protocols([new, other])
    check_consistent_protocols([new, json.loads(json.dumps(new))])


def test_source_summary_requires_complete_action_and_noaction_hashes():
    from openra_env.jepa.reporting import (
        REQUIRED_SOURCE_KEYS,
        source_hash_summary,
    )

    complete = {key: f"hash-{key}" for key in REQUIRED_SOURCE_KEYS}
    frozen = source_hash_summary(
        [{"source_hashes": complete, "noaction_source_hashes": complete}]
    )
    assert frozen["frozen"] is True

    mismatch = dict(complete)
    mismatch["source_model.py"] = "different"
    drifted = source_hash_summary(
        [
            {
                "source_hashes": complete,
                "noaction_source_hashes": mismatch,
            }
        ]
    )
    assert drifted["frozen"] is False
    assert "source_model.py" in drifted["drift"]

    missing_noaction = source_hash_summary([{"source_hashes": complete}])
    assert missing_noaction["frozen"] is False
    assert missing_noaction["noaction_hashes"]["source_model.py"] == [None]

    partial = {key: "a" for key in ("source_model.py",)}
    incomplete = source_hash_summary(
        [{"source_hashes": partial, "noaction_source_hashes": partial}]
    )
    assert incomplete["frozen"] is False
    assert incomplete["required_missing"]


def test_source_summary_uses_every_run_not_only_the_first():
    from openra_env.jepa.reporting import source_hash_summary

    clean = {"source_hashes": {"source_model.py": "same"}}
    dirty = {
        "source_hashes": {"source_model.py": "different"},
        "source_drift": {"source_model.py": ["different", "same"]},
    }
    summary = source_hash_summary([clean, dirty])
    assert summary["frozen"] is False
    assert "source_model.py" in summary["drift"]
    # A newer summary must not hide the drift by ordering a clean report first.
    assert summary["reported_drift"]


def test_evaluator_source_summary_rejects_missing_or_different_sources():
    from openra_env.jepa.reporting import evaluator_source_summary

    first = {"evaluator_sources": {"scripts/eval_jepa_ab.py": "a"}}
    second = {"evaluator_sources": {"scripts/eval_jepa_ab.py": "b"}}
    assert evaluator_source_summary([first, first])["consistent"] is True
    assert evaluator_source_summary([first, second])["consistent"] is False
    assert evaluator_source_summary([first, {}])["missing_reports"] == [1]


def test_summarizer_cli_rejects_invalid_teacher_report(tmp_path, monkeypatch):
    summary = _load_summary()
    report = {"protocol": _protocol(open_loop_valid=False)}
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["summarize", "--eval", str(path)])
    with pytest.raises(SystemExit, match="invalid reports"):
        summary.main()


def test_compare_cli_rejects_invalid_teacher_report(tmp_path, monkeypatch):
    compare = _load_compare()
    report = {"protocol": _protocol(action_context_mode="teacher")}
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["compare", "--jepa-eval", str(path)])
    with pytest.raises(SystemExit, match="invalid JEPA"):
        compare.main()


def test_compare_rejects_incomplete_or_mismatched_baseline_protocol(
    tmp_path, monkeypatch
):
    compare = _load_compare()
    jepa_path = tmp_path / "jepa.json"
    jepa_path.write_text(
        json.dumps({"protocol": _comparison_protocol()}), encoding="utf-8"
    )

    mutations = {
        "missing_data": lambda p: p.pop("data"),
        "teacher": lambda p: p.update(action_context_mode="teacher"),
        "visibility": lambda p: p.update(visibility_mode="conservative"),
        "command_threshold": lambda p: p.update(min_command_transitions=999),
        "frame_stride": lambda p: p.update(frame_stride=999),
    }
    for name, mutate in mutations.items():
        protocol = _comparison_protocol()
        mutate(protocol)
        baseline_path = tmp_path / f"{name}.json"
        baseline_path.write_text(
            json.dumps({"protocol": protocol}), encoding="utf-8"
        )
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "compare",
                "--jepa-eval",
                str(jepa_path),
                "--ridge",
                str(baseline_path),
            ],
        )
        with pytest.raises(SystemExit, match="mixed-protocol"):
            compare.main()


def _comparison_protocol(**overrides):
    protocol = _protocol()
    protocol["data"] = {
        **protocol["data"],
        "episode_content_sha256": "content",
        "fingerprint_version": 2,
    }
    protocol["baseline_sources"] = {"scripts/eval_jepa_baseline.py": "src"}
    protocol["training_view"] = {
        "index_sha256": "view",
        "selected": 100,
        "episodes_selected": 10,
    }
    protocol["device"] = "cpu"
    protocol["action_seed"] = 7
    protocol["noaction_seed"] = 7
    protocol["action_run"] = "/runs/action"
    protocol["noaction_run"] = "/runs/noaction"
    protocol.update(overrides)
    return protocol


def _jepa_comparison_report(mse=0.02):
    return {
        "protocol": _comparison_protocol(),
        "test": {
            "samples": 10,
            "action": {
                "horizons": {
                    "aux_open_loop": [mse],
                    "structured_initial_persistence": [0.03],
                    "direct": [mse + 0.002],
                }
            },
            "noaction": {
                "horizons": {
                    "aux_open_loop": [mse + 0.004],
                    "direct": [mse + 0.006],
                }
            },
            "per_episode": [
                {"episode": "ep-a", "samples": 10, "seed": 7}
            ],
        },
    }


def _mlp_comparison_report(seed, gain):
    return {
        "protocol": {
            **_comparison_protocol(),
            "model": "mlp",
            "seed": seed,
        },
        "splits": {
            "test": {
                "h1": {
                    "state_dt": {
                        "model": 0.020,
                        "per_episode": [
                            {"episode": "ep-a", "samples": 10, "model": 0.020}
                        ],
                    },
                    "state_action_dt": {
                        "model": 0.020 * (1 - gain),
                        "persistence": 0.030,
                        "per_episode": [
                            {
                                "episode": "ep-a",
                                "samples": 10,
                                "model": 0.020 * (1 - gain),
                            }
                        ],
                    },
                    "action_gain_dt_matched": gain,
                }
            }
        },
    }


def test_compare_averages_multiple_mlp_seeds(tmp_path, monkeypatch):
    compare = _load_compare()
    jepa_path = tmp_path / "jepa.json"
    jepa_path.write_text(json.dumps(_jepa_comparison_report()), encoding="utf-8")
    mlp_paths = []
    for seed, gain in ((0, 0.10), (1, 0.30)):
        path = tmp_path / f"mlp-{seed}.json"
        path.write_text(
            json.dumps(_mlp_comparison_report(seed, gain)), encoding="utf-8"
        )
        mlp_paths.append(str(path))
    output = tmp_path / "comparison.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compare",
            "--jepa-eval",
            str(jepa_path),
            "--mlp",
            *mlp_paths,
            "--json-out",
            str(output),
        ],
    )
    compare.main()
    report = json.loads(output.read_text())
    row = report["splits"]["test"][0]
    assert report["mlp_reports"] == 2
    assert report["mlp_seeds"] == [0, 1]
    assert row["mlp_action_gain_dt_matched"] == pytest.approx(0.20)
    assert row["mlp_action_gain_dt_matched_std"] == pytest.approx(
        2**0.5 * 0.10
    )
    assert row["jepa_open_loop_action_mse"] == pytest.approx(0.02)


def test_compare_rejects_episode_content_mismatch(tmp_path, monkeypatch):
    compare = _load_compare()
    jepa_path = tmp_path / "jepa.json"
    jepa_path.write_text(json.dumps(_jepa_comparison_report()), encoding="utf-8")
    report = _mlp_comparison_report(0, 0.10)
    report["protocol"]["data"]["episode_content_sha256"] = "different"
    baseline_path = tmp_path / "mlp.json"
    baseline_path.write_text(json.dumps(report), encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compare",
            "--jepa-eval",
            str(jepa_path),
            "--mlp",
            str(baseline_path),
        ],
    )
    with pytest.raises(SystemExit, match="mixed-protocol"):
        compare.main()


def test_data_fingerprint_ignores_absolute_root_but_not_files():
    summary = _load_summary()
    left = {
        "data": {
            "data_root": "/old/path",
            "files": {"splits/val.json": "abc"},
        }
    }
    right = {
        "data": {
            "data_root": "/new/path",
            "files": {"splits/val.json": "abc"},
        }
    }
    assert summary._data_fingerprint(left) == summary._data_fingerprint(right)
    right["data"]["files"]["splits/val.json"] = "different"
    assert summary._data_fingerprint(left) != summary._data_fingerprint(right)


def _budget_report(seed, action_errors, noaction_errors):
    from openra_env.jepa.reporting import REQUIRED_SOURCE_KEYS

    action_episodes = sorted(action_errors)
    hashes = {key: f"hash-{key}" for key in REQUIRED_SOURCE_KEYS}
    protocol = _comparison_protocol(
        action_seed=seed,
        noaction_seed=seed,
        action_run=f"/runs/action-{seed}",
        noaction_run=f"/runs/noaction-{seed}",
    )
    protocol["source_hashes"] = hashes
    protocol["noaction_source_hashes"] = hashes
    protocol["evaluator_sources"] = {
        "scripts/eval_jepa_ab.py": "src",
        "openra_env/jepa/dataset.py": "src",
        "openra_env/jepa/model.py": "src",
        "openra_env/jepa/reporting.py": "src",
    }
    action_rows = [
        {
            "episode": episode,
            "samples": 1,
            "aux_open_loop": action_errors[episode],
            "direct": action_errors[episode] * 1.1,
        }
        for episode in action_episodes
    ]
    noaction_rows = [
        {
            "episode": episode,
            "samples": 1,
            "aux_open_loop": noaction_errors[episode],
            "direct": noaction_errors[episode] * 1.1,
        }
        for episode in action_episodes
    ]
    top_rows = []
    for episode in action_episodes:
        gain = (
            noaction_errors[episode] - action_errors[episode]
        ) / noaction_errors[episode]
        top_rows.append(
            {
                "episode": episode,
                "seed": seed,
                "samples": 1,
                "action": 0.001,
                "noaction": 0.9,
                "aux_open_loop_gain": gain,
                "direct_gain": gain,
                "open_loop_gain_vs_initial": gain,
            }
        )
    return {
        "protocol": protocol,
        "val": {
            "samples": len(action_episodes),
            "action": {
                "horizons": {
                    "aux_open_loop": [0.02],
                    "direct": [0.03],
                },
                "episode_rows": action_rows,
            },
            "noaction": {
                "horizons": {
                    "aux_open_loop": [0.03],
                    "direct": [0.04],
                },
                "episode_rows": noaction_rows,
            },
            "per_episode": top_rows,
        },
    }


def test_budget_uses_structured_gain_not_latent_loss():
    budget = _load_budget_compare()
    short = _budget_report(7, {"ep-a": 0.04, "ep-b": 0.04}, {"ep-a": 0.05, "ep-b": 0.05})
    long = _budget_report(7, {"ep-a": 0.03, "ep-b": 0.03}, {"ep-a": 0.045, "ep-b": 0.045})
    output = budget.build_comparison(
        short,
        long,
        bootstrap_iterations=20,
        step_lookup=lambda _report, label: 2500 if label == "short" else 10000,
    )
    expected = (0.045 - 0.03) / 0.045 - (0.05 - 0.04) / 0.05
    assert output["splits"]["val"]["per_episode_overall"]["open_loop"][
        "mean"
    ] == pytest.approx(expected)
    # The deliberately large latent difference must not enter this endpoint.
    assert output["splits"]["val"]["per_episode_overall"]["open_loop"][
        "mean"
    ] < 0.5
    absolute = output["splits"]["val"]["per_episode_absolute_error"][
        "open_loop"
    ]["action"]
    assert absolute["improved"] == 2
    assert absolute["n"] == 2


def test_budget_rejects_inconsistent_normalization_seed_and_cells():
    import copy

    budget = _load_budget_compare()
    short = _budget_report(7, {"ep-a": 0.04}, {"ep-a": 0.05})
    long = _budget_report(7, {"ep-a": 0.03}, {"ep-a": 0.045})
    mutations = {
        "normalization": lambda r: r["protocol"]["normalization"][
            "scalar_mean"
        ].update(sha256="other"),
        "seed": lambda r: (
            r["protocol"].update(action_seed=17, noaction_seed=17),
            r["val"]["per_episode"][0].update(seed=17),
        ),
        "sample": lambda r: r["val"]["per_episode"][0].update(samples=2),
        "episode": lambda r: r["val"]["per_episode"].append(
            copy.deepcopy(r["val"]["per_episode"][0])
        ),
    }
    for name, mutate in mutations.items():
        mutated = copy.deepcopy(long)
        mutate(mutated)
        with pytest.raises(SystemExit):
            budget.build_comparison(
                short,
                mutated,
                bootstrap_iterations=20,
                step_lookup=lambda _report, label: (
                    2500 if label == "short" else 10000
                ),
            )


def test_budget_summary_rejects_reordered_inputs():
    import copy

    budget = _load_budget_compare()
    summary = _load_budget_summary()
    short = _budget_report(7, {"ep-a": 0.04}, {"ep-a": 0.05})
    long = _budget_report(7, {"ep-a": 0.03}, {"ep-a": 0.045})
    expected = budget.build_comparison(
        short,
        long,
        short_eval_path="/tmp/short.json",
        long_eval_path="/tmp/long.json",
        bootstrap_iterations=20,
        step_lookup=lambda _report, label: 2500 if label == "short" else 10000,
    )
    with pytest.raises(SystemExit, match="does not reference"):
        summary._compare_supplied(
            copy.deepcopy(expected),
            expected,
            short_path="/tmp/other.json",
            long_path="/tmp/long.json",
        )


def test_baseline_summary_requires_provenance_and_aligned_cells():
    summary = _load_baseline_summary()
    protocol = _comparison_protocol()
    summary._protocol({"protocol": protocol}, "baseline")
    for mutation in (
        lambda p: p["data"].pop("episode_content_sha256"),
        lambda p: p.pop("training_view"),
        lambda p: p.pop("baseline_sources"),
    ):
        mutated = json.loads(json.dumps(protocol))
        mutation(mutated)
        with pytest.raises(SystemExit):
            summary._protocol({"protocol": mutated}, "baseline")

    def cell_report(samples):
        return {
            "splits": {
                "val": {
                    f"h{horizon}": {
                        "state_dt": {
                            "per_episode": [
                                {"episode": "ep-a", "samples": samples}
                            ]
                        },
                        "state_action_dt": {
                            "per_episode": [
                                {"episode": "ep-a", "samples": samples}
                            ]
                        },
                        "action_gain_dt_matched": 0.1,
                    }
                    for horizon in range(1, 5)
                }
            }
        }

    summary._validate_mlp_cells([cell_report(1), cell_report(1)], {"val"})
    with pytest.raises(SystemExit):
        summary._validate_mlp_cells([cell_report(1), cell_report(2)], {"val"})


def _ab_report(seed, row_seed, samples, action_seed="default"):
    if action_seed == "default":
        action_seed = seed
    protocol = _comparison_protocol(
        action_seed=action_seed,
        noaction_seed=action_seed,
    )
    return {
        "protocol": protocol,
        "val": {
            "samples": samples,
            "action": {"horizons": {"aux_open_loop": [0.02]}},
            "noaction": {"horizons": {"aux_open_loop": [0.03]}},
            "per_episode": [
                {
                    "episode": "ep-a",
                    "seed": row_seed,
                    "samples": samples,
                    "aux_open_loop_gain": 0.1,
                    "direct_gain": 0.1,
                    "open_loop_gain_vs_initial": 0.2,
                }
            ],
        },
    }


def test_ab_summary_rejects_missing_duplicate_and_mismatched_cells(
    tmp_path, monkeypatch
):
    summary = _load_summary()
    missing = _ab_report(7, None, 1, action_seed=None)
    missing_path = tmp_path / "missing.json"
    missing_path.write_text(json.dumps(missing), encoding="utf-8")
    other_path = tmp_path / "other.json"
    other_path.write_text(json.dumps(_ab_report(17, 17, 1)), encoding="utf-8")
    monkeypatch.setattr(
        sys, "argv", ["summary", "--eval", str(missing_path), str(other_path)]
    )
    with pytest.raises(SystemExit, match="cannot identify"):
        summary.main()

    duplicate_path = tmp_path / "duplicate.json"
    duplicate_path.write_text(json.dumps(_ab_report(17, 17, 1)), encoding="utf-8")
    monkeypatch.setattr(
        sys, "argv", ["summary", "--eval", str(other_path), str(duplicate_path)]
    )
    with pytest.raises(SystemExit, match="duplicate seed"):
        summary.main()

    mismatch_path = tmp_path / "mismatch.json"
    mismatch_path.write_text(json.dumps(_ab_report(17, 17, 2)), encoding="utf-8")
    monkeypatch.setattr(
        sys, "argv", ["summary", "--eval", str(other_path), str(mismatch_path)]
    )
    with pytest.raises(SystemExit, match="different episode/sample"):
        summary.main()


def test_ablation_comparator_requires_same_steps_and_one_config_difference():
    import copy

    ablation = _load_ablation_compare()
    baseline = _budget_report(7, {"ep-a": 0.04}, {"ep-a": 0.05})
    baseline["val"]["action"]["horizons"]["aux_open_loop"] = [0.04]
    baseline["val"]["noaction"]["horizons"]["aux_open_loop"] = [0.05]
    treatment = copy.deepcopy(baseline)
    treatment["protocol"]["action_run"] = "/runs/ablation-action-7"
    treatment["protocol"]["noaction_run"] = "/runs/ablation-noaction-7"
    treatment["val"]["action"]["episode_rows"][0]["aux_open_loop"] = 0.03
    treatment["val"]["noaction"]["episode_rows"][0]["aux_open_loop"] = 0.045
    treatment["val"]["action"]["horizons"]["aux_open_loop"] = [0.03]
    treatment["val"]["noaction"]["horizons"]["aux_open_loop"] = [0.045]
    treatment["val"]["per_episode"][0]["aux_open_loop_gain"] = (
        0.045 - 0.03
    ) / 0.045

    def args_lookup(run):
        return {
            "output": run,
            "aux_use_latent": "ablation" not in run,
            "seed": 7,
        }

    output = ablation.build_ablation_comparison(
        baseline,
        treatment,
        bootstrap_iterations=20,
        step_lookup=lambda _report, _label: 10000,
        args_lookup=args_lookup,
    )
    assert output["actual_steps"] == 10000
    assert output["splits"]["val"]["h1"]["open_loop"][
        "action_mse_change"
    ] == pytest.approx(0.03 / 0.04 - 1)
    assert output["configuration_difference"]["action"] == {
        "aux_use_latent": [True, False]
    }

    with pytest.raises(SystemExit, match="more than the declared ablation"):
        ablation.build_ablation_comparison(
            baseline,
            treatment,
            bootstrap_iterations=20,
            step_lookup=lambda _report, _label: 10000,
            args_lookup=lambda run: {
                "output": run,
                "aux_use_latent": "ablation" not in run,
                "direct_weight": 0.0 if "ablation" in run else 1.0,
            },
        )
    with pytest.raises(SystemExit, match="actual optimizer steps"):
        ablation.build_ablation_comparison(
            baseline,
            treatment,
            bootstrap_iterations=20,
            step_lookup=lambda _report, label: (
                10000 if label == "baseline" else 9999
            ),
            args_lookup=args_lookup,
        )
