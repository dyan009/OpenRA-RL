"""Regression tests for the independent JEPA A/B evaluator."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from torch.utils.data import Subset  # noqa: E402

from openra_env.jepa.dataset import JEPATrajectoryDataset  # noqa: E402
from openra_env.jepa.model import JEPA  # noqa: E402


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_training_helpers():
    return _load_module(
        "jepa_training_test_helpers",
        Path(__file__).resolve().parent / "test_jepa_training.py",
    )


def _load_evaluator():
    return _load_module(
        "jepa_ab_evaluator",
        Path(__file__).resolve().parent.parent / "scripts" / "eval_jepa_ab.py",
    )


def test_noaction_shuffle_does_not_leak_commands(tmp_path):
    helpers = _load_training_helpers()
    evaluator = _load_evaluator()
    helpers._make_episode(tmp_path, "ep-a", frames=8)
    dataset = JEPATrajectoryDataset(
        tmp_path,
        seq_len=2,
        image_size=16,
        val_fraction=0.0,
        action_context_mode="initial",
    )
    model = JEPA(embed_dim=32, width=8).eval()
    with torch.no_grad():
        for layer in (model.predictor.net[-1], model.aux_head[-1]):
            torch.nn.init.normal_(layer.weight, std=0.05)
            torch.nn.init.normal_(layer.bias, std=0.05)
    result = evaluator.evaluate(
        model,
        dataset,
        torch.device("cpu"),
        batch_size=4,
        zero_action_model=True,
        shuffle_seed=0,
    )
    assert result["shuffled_actions"] == pytest.approx(
        result["zero_actions"], rel=1e-6, abs=1e-8
    )
    assert result["aux_teacher_shuffled"] == pytest.approx(
        result["aux_teacher_zero"], rel=1e-6, abs=1e-8
    )
    assert result["aux_open_loop_shuffled"] == pytest.approx(
        result["aux_open_loop_zero"], rel=1e-6, abs=1e-8
    )
    assert result["direct_shuffled"] == pytest.approx(
        result["direct_zero"], rel=1e-6, abs=1e-8
    )


def test_baseline_passes_checkpoint_command_threshold(monkeypatch):
    from types import SimpleNamespace

    baseline = _load_module(
        "jepa_baseline_threshold",
        Path(__file__).resolve().parent.parent
        / "scripts"
        / "eval_jepa_baseline.py",
    )
    captured = {}

    def fake_dataset(*_args, **kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(baseline, "JEPATrajectoryDataset", fake_dataset)
    ckpt = {
        "args": {"seq_len": 4, "image_size": 96, "min_command_transitions": 2},
        "scalar_mean": [0.0],
        "scalar_std": [1.0],
        "derived_mean": [0.0],
        "derived_std": [1.0],
    }
    args = SimpleNamespace(
        seq_len=0,
        image_size=0,
        require_commands=True,
        min_command_transitions=None,
    )
    baseline.make_dataset("data", "train", ckpt, args)
    assert captured["min_command_transitions"] == 2
    args.min_command_transitions = 0
    baseline.make_dataset("data", "train", ckpt, args)
    assert captured["min_command_transitions"] == 0


def test_baseline_selection_is_exact_and_covers_all_episodes(tmp_path):
    helpers = _load_training_helpers()
    baseline = _load_module(
        "jepa_baseline_selector",
        Path(__file__).resolve().parent.parent
        / "scripts"
        / "eval_jepa_baseline.py",
    )
    for name in ("ep-a", "ep-b", "ep-c"):
        helpers._make_episode(tmp_path, name, frames=8)
    dataset = JEPATrajectoryDataset(
        tmp_path,
        seq_len=2,
        image_size=16,
        val_fraction=0.0,
        action_context_mode="initial",
    )
    selected, metadata = baseline.select_sequences(dataset, 12, seed=3)
    assert len(selected) == 12
    assert len(set(selected)) == 12
    assert metadata["episodes_selected"] == 3
    assert sum(metadata["phase_counts"].values()) == 12
    repeated, repeated_metadata = baseline.select_sequences(
        dataset, 12, seed=3
    )
    assert selected == repeated
    assert metadata == repeated_metadata
    everything, all_metadata = baseline.select_sequences(
        dataset, 10**6, seed=3
    )
    assert everything == list(range(len(dataset.index)))
    assert all_metadata["method"] == "all"
    assert all_metadata["episodes_selected"] == 3


def test_per_episode_rows_match_full_pass(tmp_path):
    helpers = _load_training_helpers()
    evaluator = _load_evaluator()
    helpers._make_episode(tmp_path, "ep-a", frames=8)
    helpers._make_episode(tmp_path, "ep-b", frames=8)
    dataset = JEPATrajectoryDataset(
        tmp_path,
        seq_len=2,
        image_size=16,
        val_fraction=0.0,
        action_context_mode="initial",
    )
    model = JEPA(embed_dim=32, width=8).eval()
    result = evaluator.evaluate(
        model,
        dataset,
        torch.device("cpu"),
        batch_size=4,
        zero_action_model=False,
        shuffle_seed=0,
    )
    rows = {row["episode"]: row for row in result["episode_rows"]}
    assert set(rows) == set(dataset.episodes)
    assert sum(row["samples"] for row in rows.values()) == result["samples"]
    groups: dict[str, list[int]] = {}
    for index, (shard, _start, _meta) in enumerate(dataset.index):
        groups.setdefault(shard.episode, []).append(index)
    for row in result["episode_rows"]:
        subset = Subset(dataset, groups[row["episode"]])
        separate = evaluator.evaluate(
            model,
            subset,
            torch.device("cpu"),
            batch_size=4,
            zero_action_model=False,
            shuffle_seed=0,
        )
        assert row["model"] == pytest.approx(separate["model"], rel=1e-4)
        assert row["aux_open_loop"] == pytest.approx(
            separate["aux_open_loop"], rel=1e-4
        )


def test_horizon_and_overall_mse_use_same_weighting(tmp_path):
    helpers = _load_training_helpers()
    evaluator = _load_evaluator()
    helpers._make_episode(tmp_path, "ep-a", frames=8)
    dataset = JEPATrajectoryDataset(
        tmp_path,
        seq_len=3,
        image_size=16,
        val_fraction=0.0,
        action_context_mode="initial",
    )
    model = JEPA(embed_dim=32, width=8).eval()
    result = evaluator.evaluate(
        model,
        dataset,
        torch.device("cpu"),
        batch_size=4,
        zero_action_model=False,
        shuffle_seed=0,
    )
    horizon_mean = float(np.mean(result["horizons"]["aux_open_loop"]))
    assert horizon_mean == pytest.approx(result["aux_open_loop"], rel=1e-6)


def test_target_groups_cover_structured_dimensions():
    evaluator = _load_evaluator()
    covered = sorted(
        index
        for indices in evaluator.TARGET_GROUPS.values()
        for index in indices
    )
    assert covered == list(range(61))


def test_target_group_summary_separates_noaction_controls():
    evaluator = _load_evaluator()
    action = evaluator._target_group_summary(
        {
            "production": {
                "action_open_loop": 4.0,
                "same_model_zero_open_loop": 8.0,
                "action_teacher": 2.0,
                "initial_persistence": 10.0,
                "n": 1,
            }
        }
    )
    assert action["production"]["action_gain_vs_same_model_zero"] == pytest.approx(
        0.50
    )
    assert action["production"]["action_over_initial"] == pytest.approx(0.40)
    assert "independent_noaction_open_loop" not in action["production"]

    combined = evaluator.combine_target_groups(
        action,
        {"production": {"action_open_loop": 5.0}},
    )
    assert combined["production"]["independent_noaction_open_loop"] == 5.0
    assert combined["production"]["action_gain_vs_independent"] == pytest.approx(0.20)
    assert combined["production"]["action_gain_vs_same_model_zero"] == pytest.approx(
        0.50
    )


def test_pair_compatibility_rejects_split_manifest_mismatch():
    evaluator = _load_evaluator()
    base = {
        "args": {"seed": 1, "zero_actions": False},
        "scalar_mean": [0.0],
        "scalar_std": [1.0],
        "derived_mean": [0.0],
        "derived_std": [1.0],
        "run_meta": {
            "protocol_hashes": {
                "split_train": "a",
                "split_val": "b",
                "split_test": "c",
            }
        },
    }
    action = copy.deepcopy(base)
    noaction = copy.deepcopy(base)
    noaction["args"]["zero_actions"] = True
    evaluator.check_pair_compatibility(action, noaction)

    noaction["run_meta"]["protocol_hashes"]["split_val"] = "different"
    with pytest.raises(SystemExit):
        evaluator.check_pair_compatibility(action, noaction)


def test_pair_compatibility_rejects_normalization_mismatch():
    evaluator = _load_evaluator()
    base = {
        "args": {"seed": 1, "zero_actions": False},
        "scalar_mean": [0.0, 0.0],
        "scalar_std": [1.0, 1.0],
        "derived_mean": [0.0],
        "derived_std": [1.0],
    }
    action = copy.deepcopy(base)
    noaction = copy.deepcopy(base)
    noaction["args"]["zero_actions"] = True
    evaluator.check_pair_compatibility(action, noaction)

    noaction["scalar_mean"] = [1.0, 0.0]
    with pytest.raises(SystemExit):
        evaluator.check_pair_compatibility(action, noaction)
