"""Smoke tests for the v2 JEPA dataset/model (requires torch)."""

import base64
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from openra_env.jepa.dataset import (  # noqa: E402
    COMMAND_FEATURE_DIM,
    DERIVED_FEATURE_DIM,
    JEPATrajectoryDataset,
    apply_player_view,
    encode_commands,
    entity_context,
    probe_indices,
)
from openra_env.jepa.model import JEPA, vicreg_loss  # noqa: E402
from openra_env.jepa.recording import TrajectoryRecorder  # noqa: E402


def _obs(tick: int, width: int = 8, height: int = 6) -> dict:
    rng = np.random.default_rng(tick)
    data = rng.random((height, width, 9), dtype=np.float32)
    return {
        "tick": tick,
        "economy": {"cash": 1000 + tick, "harvester_count": 1},
        "military": {"units_killed": tick, "active_unit_count": 2},
        "units": [
            {
                "actor_id": 1,
                "type": "e1",
                "cell_x": tick % width,
                "cell_y": 2,
                "hp_percent": 1.0,
            }
        ],
        "buildings": [{"actor_id": 2, "type": "fact"}],
        "visible_enemies": [],
        "visible_enemy_buildings": [],
        "map_info": {"width": width, "height": height, "map_name": "test"},
        "spatial_map": base64.b64encode(data.tobytes()).decode("ascii"),
        "spatial_channels": 9,
        "explored_percent": 10.0,
        "done": False,
        "result": "",
    }


def _make_episode(root, name: str, frames: int = 8) -> None:
    cfg = SimpleNamespace(
        enabled=True,
        output_dir=str(root),
        shard_size=64,
        min_tick_delta=0,
        max_frames_per_episode=0,
        store_spatial=True,
    )
    rec = TrajectoryRecorder(cfg)
    rec.start_episode(name)
    for i in range(frames):
        commands = [{"action": "move", "actor_id": 1, "target_x": i % 8, "target_y": 2}]
        if i % 3 == 0:
            commands.append({"action": "train", "item_type": "e1"})
        rec.record(_obs(i), _obs(i + 1), commands=commands, requested_ticks=1)
    rec.end_episode()


def test_data_validation_errors_block_training(tmp_path):
    import json
    from openra_env.jepa.train import _data_validation_errors

    errors = _data_validation_errors(tmp_path)
    assert errors and "missing validation_report.json" in errors[0]
    (tmp_path / "validation_report.json").write_text(
        json.dumps({"errors": ["coverage: terminals 28/100 < 30"]}),
        encoding="utf-8",
    )
    errors = _data_validation_errors(tmp_path)
    assert "coverage: terminals 28/100 < 30" in errors
    assert any("acceptance block" in error for error in errors)


def test_source_snapshot_is_reproducible(tmp_path):
    from openra_env.jepa.train import freeze_source_snapshot

    manifest = freeze_source_snapshot(tmp_path)
    assert "source_model.py" in manifest
    assert "source_train.py" in manifest
    assert "source_collection/validation.py" in manifest
    assert (tmp_path / "source_snapshot" / "model.py").exists()
    assert (
        tmp_path / "source_snapshot" / "collection" / "validation.py"
    ).exists()
    assert (tmp_path / "source_snapshot" / "manifest.json").exists()


def test_missing_or_malformed_dataset_meta_blocks_training(tmp_path):
    import json

    from openra_env.jepa.collection.manifests import (
        make_splits,
        write_episode_index,
    )
    from openra_env.jepa.collection.validation import (
        build_validation_report,
        write_validation_report,
    )
    from openra_env.jepa.train import _data_validation_errors

    _make_episode(tmp_path, "ep-a", frames=4)
    write_episode_index(tmp_path)
    make_splits(tmp_path, seed=1)

    report = build_validation_report(tmp_path, "auto")
    assert report["acceptance"]["training_ready"] is False
    assert any("dataset_meta.json" in error for error in report["errors"])
    write_validation_report(tmp_path, report)
    assert _data_validation_errors(tmp_path)

    (tmp_path / "dataset_meta.json").write_text("{broken", encoding="utf-8")
    report = build_validation_report(tmp_path, "auto")
    assert any("cannot read dataset_meta.json" in error for error in report["errors"])
    assert report["acceptance"]["training_ready"] is False


def test_fingerprint_detects_changed_shard_and_new_episode(tmp_path):
    import json

    from openra_env.jepa.collection.manifests import (
        make_splits,
        write_episode_index,
    )
    from openra_env.jepa.collection.validation import (
        build_validation_report,
        write_validation_report,
    )
    from openra_env.jepa.train import _data_validation_errors

    _make_episode(tmp_path, "ep-a", frames=4)
    write_episode_index(tmp_path)
    make_splits(tmp_path, seed=1)
    (tmp_path / "dataset_meta.json").write_text(
        json.dumps({"version": 2, "config": {"coverage_profile": "none"}}),
        encoding="utf-8",
    )
    report = build_validation_report(tmp_path)
    assert report["acceptance"]["training_ready"] is True
    write_validation_report(tmp_path, report)
    assert _data_validation_errors(tmp_path) == []

    shard = next(tmp_path.glob("*/shard_*/entities.jsonl"))
    original = shard.read_bytes()
    shard.write_bytes(original + b"\n")
    assert any(
        "stale" in error for error in _data_validation_errors(tmp_path)
    )

    shard.write_bytes(original)
    write_validation_report(tmp_path, build_validation_report(tmp_path))
    assert _data_validation_errors(tmp_path) == []
    _make_episode(tmp_path, "ep-b", frames=4)
    assert any(
        "stale" in error for error in _data_validation_errors(tmp_path)
    )


def test_overwrite_preserves_metrics_when_validation_fails(tmp_path):
    import openra_env.jepa.train as trainer

    output = tmp_path / "existing-run"
    output.mkdir()
    metrics = output / "metrics.jsonl"
    metrics.write_text("previous history\n", encoding="utf-8")
    invalid_data = tmp_path / "invalid-data"
    invalid_data.mkdir()
    args = SimpleNamespace(
        seed=7,
        action_context_mode="initial",
        open_loop_prob=0.0,
        direct_weight=0.0,
        device="cpu",
        output=str(output),
        overwrite=True,
        data=str(invalid_data),
        allow_data_errors=False,
    )
    with patch.object(trainer, "parse_args", return_value=args):
        with pytest.raises(SystemExit, match="validation errors"):
            trainer.main()
    assert metrics.read_text(encoding="utf-8") == "previous history\n"


def test_training_rejects_downgraded_or_stale_validation_report(tmp_path):
    import json

    from openra_env.jepa.collection.manifests import (
        make_splits,
        write_episode_index,
    )
    from openra_env.jepa.collection.validation import (
        build_validation_report,
        write_validation_report,
    )
    from openra_env.jepa.train import _data_validation_errors

    _make_episode(tmp_path, "ep-a", frames=4)
    write_episode_index(tmp_path)
    make_splits(tmp_path, seed=1)
    (tmp_path / "dataset_meta.json").write_text(
        json.dumps(
            {"version": 2, "config": {"coverage_profile": "vehicle-v2"}}
        ),
        encoding="utf-8",
    )

    report = build_validation_report(tmp_path, "auto")
    write_validation_report(tmp_path, report)
    errors = _data_validation_errors(tmp_path)
    assert errors
    assert any("coverage" in error for error in errors)

    report = build_validation_report(
        tmp_path, "none", allow_coverage_override=True
    )
    write_validation_report(tmp_path, report)
    errors = _data_validation_errors(tmp_path)
    assert any("downgrade" in error for error in errors)
    assert any("training_ready=false" in error for error in errors)

    # Rewriting a manifest after validation must invalidate the report.
    (tmp_path / "episode_index.jsonl").write_text("{}\n", encoding="utf-8")
    errors = _data_validation_errors(tmp_path)
    assert any("stale" in error for error in errors)


def test_dataset_model_forward_and_loss(tmp_path):
    _make_episode(tmp_path, "ep-a")
    _make_episode(tmp_path, "ep-b")

    ds = JEPATrajectoryDataset(tmp_path, seq_len=2, image_size=16, val_fraction=0.0)
    assert len(ds) > 0
    item = ds[0]
    assert item["spatial"].shape == (3, 9, 16, 16)
    assert item["actions"].shape[0] == 2
    assert item["action_mask"].shape[0] == 2
    assert item["n_commands"].shape == (2,)
    assert item["scalars"].shape[0] == 3
    assert item["entities"].shape[0] == 3
    assert item["entity_mask"].shape[0] == 3
    assert item["derived"].shape == (3, DERIVED_FEATURE_DIM)
    assert item["command_flags"].shape == (3,)

    batch = {
        "spatial": item["spatial"].unsqueeze(0),
        "action_features": item["actions"].unsqueeze(0),
        "action_mask": item["action_mask"].unsqueeze(0),
        "dt": item["dt"].unsqueeze(0),
        "n_commands": item["n_commands"].unsqueeze(0),
        "scalars": item["scalars"].unsqueeze(0),
        "entities": item["entities"].unsqueeze(0),
        "entity_mask": item["entity_mask"].unsqueeze(0),
        "derived": item["derived"].unsqueeze(0),
    }
    model = JEPA(embed_dim=32, width=8, action_dim=16, action_hidden=16)
    predictions, targets, z0 = model(**batch)
    assert predictions.shape == (1, 2, 32)
    assert targets.shape == (1, 2, 32)
    assert z0.shape == (1, 32)

    predictions, targets, z0, z_all, aux_predictions, aux_targets = model(
        **batch, return_all_states=True, return_aux=True
    )
    assert aux_predictions.shape == aux_targets.shape
    loss, parts = vicreg_loss(predictions, targets)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None for p in model.parameters())


def test_conservative_visibility_masks_fogged_channels():
    x = torch.zeros(2, 9, 4, 4)
    x[:, 2] = 5.0
    x[:, 7:9] = 2.0
    x[:, 4] = 0.0
    masked = apply_player_view(x, "conservative")
    assert masked[:, 2].sum() == 0
    assert masked[:, 7:9].sum() == 0
    assert apply_player_view(x, "raw") is x


def test_initial_action_context_does_not_use_later_entity_positions(tmp_path):
    _make_episode(tmp_path, "ep-a", frames=8)
    teacher = JEPATrajectoryDataset(
        tmp_path,
        seq_len=3,
        image_size=16,
        val_fraction=0.0,
        action_context_mode="teacher",
    )
    initial = JEPATrajectoryDataset(
        tmp_path,
        seq_len=3,
        image_size=16,
        val_fraction=0.0,
        action_context_mode="initial",
    )
    teacher_item = teacher[0]
    initial_item = initial[0]
    assert not torch.equal(teacher_item["actions"], initial_item["actions"])


def test_probe_indices_cover_all_episodes(tmp_path):
    for name in ("ep-a", "ep-b", "ep-c"):
        _make_episode(tmp_path, name)
    ds = JEPATrajectoryDataset(tmp_path, seq_len=2, image_size=16, val_fraction=0.0)
    selected = probe_indices(ds, 12)
    assert selected
    episodes = {ds.index[i][0].episode for i in selected}
    assert episodes == set(ds.episodes)


def test_structured_head_starts_at_persistence(tmp_path):
    _make_episode(tmp_path, "ep-a")
    ds = JEPATrajectoryDataset(tmp_path, seq_len=2, image_size=16, val_fraction=0.0)
    item = ds[0]
    model = JEPA(embed_dim=32, width=8)
    batch = {
        "spatial": item["spatial"].unsqueeze(0),
        "action_features": item["actions"].unsqueeze(0),
        "action_mask": item["action_mask"].unsqueeze(0),
        "dt": item["dt"].unsqueeze(0),
        "n_commands": item["n_commands"].unsqueeze(0),
        "scalars": item["scalars"].unsqueeze(0),
        "entities": item["entities"].unsqueeze(0),
        "entity_mask": item["entity_mask"].unsqueeze(0),
        "derived": item["derived"].unsqueeze(0),
    }
    structured = torch.cat([batch["scalars"], batch["derived"]], dim=-1)
    _, _, _, aux_teacher, _ = model(
        **batch, return_aux=True, open_loop=False
    )
    _, _, _, aux_open_loop, _ = model(
        **batch, return_aux=True, open_loop=True
    )
    assert torch.allclose(aux_teacher, structured[:, :-1], atol=1e-6)
    assert torch.allclose(
        aux_open_loop,
        structured[:, :1].expand_as(aux_open_loop),
        atol=1e-6,
    )


def test_direct_head_starts_at_initial_persistence(tmp_path):
    _make_episode(tmp_path, "ep-a")
    ds = JEPATrajectoryDataset(tmp_path, seq_len=2, image_size=16, val_fraction=0.0)
    item = ds[0]
    model = JEPA(embed_dim=32, width=8)
    batch = {
        "spatial": item["spatial"].unsqueeze(0),
        "action_features": item["actions"].unsqueeze(0),
        "action_mask": item["action_mask"].unsqueeze(0),
        "dt": item["dt"].unsqueeze(0),
        "n_commands": item["n_commands"].unsqueeze(0),
        "scalars": item["scalars"].unsqueeze(0),
        "entities": item["entities"].unsqueeze(0),
        "entity_mask": item["entity_mask"].unsqueeze(0),
        "derived": item["derived"].unsqueeze(0),
    }
    structured = torch.cat([batch["scalars"], batch["derived"]], dim=-1)
    _, _, _, _, _, direct, targets = model(
        **batch, return_aux=True, return_direct=True, open_loop=False
    )
    assert torch.allclose(
        direct, structured[:, :1].expand_as(direct), atol=1e-6
    )
    torch.nn.functional.mse_loss(direct, targets).backward()
    assert model.direct_head[0].weight.grad is not None


def test_aux_without_latent_runs(tmp_path):
    _make_episode(tmp_path, "ep-a")
    ds = JEPATrajectoryDataset(tmp_path, seq_len=2, image_size=16, val_fraction=0.0)
    item = ds[0]
    model = JEPA(embed_dim=32, width=8, aux_use_latent=False)
    batch = {
        "spatial": item["spatial"].unsqueeze(0),
        "action_features": item["actions"].unsqueeze(0),
        "action_mask": item["action_mask"].unsqueeze(0),
        "dt": item["dt"].unsqueeze(0),
        "n_commands": item["n_commands"].unsqueeze(0),
        "scalars": item["scalars"].unsqueeze(0),
        "entities": item["entities"].unsqueeze(0),
        "entity_mask": item["entity_mask"].unsqueeze(0),
        "derived": item["derived"].unsqueeze(0),
    }
    predictions, _, _, aux, targets = model(
        **batch, return_aux=True, open_loop=False
    )
    assert predictions.shape[:2] == (1, 2)
    assert aux.shape == targets.shape


def test_open_loop_rollout_matches_forward_open_loop(tmp_path):
    _make_episode(tmp_path, "ep-a")
    ds = JEPATrajectoryDataset(tmp_path, seq_len=3, image_size=16, val_fraction=0.0)
    item = ds[0]
    batch = {
        "spatial": item["spatial"].unsqueeze(0),
        "action_features": item["actions"].unsqueeze(0),
        "action_mask": item["action_mask"].unsqueeze(0),
        "dt": item["dt"].unsqueeze(0),
        "n_commands": item["n_commands"].unsqueeze(0),
        "scalars": item["scalars"].unsqueeze(0),
        "entities": item["entities"].unsqueeze(0),
        "entity_mask": item["entity_mask"].unsqueeze(0),
        "derived": item["derived"].unsqueeze(0),
    }
    model = JEPA(embed_dim=32, width=8).eval()
    with torch.no_grad():
        for layer in (model.predictor.net[-1], model.aux_head[-1]):
            torch.nn.init.normal_(layer.weight, std=0.05)
            torch.nn.init.normal_(layer.bias, std=0.05)
        predictions, _, _, aux, _ = model(
            **batch, return_aux=True, open_loop=True
        )
        latents, structured = model.open_loop_rollout(
            batch["spatial"][:, 0],
            batch["scalars"][:, 0],
            batch["entities"][:, 0],
            batch["entity_mask"][:, 0],
            batch["derived"][:, 0],
            batch["action_features"],
            batch["action_mask"],
            batch["dt"],
            batch["n_commands"],
        )
    # The two paths encode different batch sizes, so convolution kernels can
    # differ by a few ULPs. Real semantic divergence would be far larger.
    assert torch.allclose(latents, predictions, atol=1e-5, rtol=1e-4)
    assert torch.allclose(structured, aux, atol=1e-5, rtol=1e-4)


def test_open_loop_rollout_without_latent_input(tmp_path):
    _make_episode(tmp_path, "ep-a")
    ds = JEPATrajectoryDataset(tmp_path, seq_len=2, image_size=16, val_fraction=0.0)
    item = ds[0]
    model = JEPA(embed_dim=32, width=8, aux_use_latent=False).eval()
    latents, structured = model.open_loop_rollout(
        item["spatial"][0].unsqueeze(0),
        item["scalars"][0].unsqueeze(0),
        item["entities"][0].unsqueeze(0),
        item["entity_mask"][0].unsqueeze(0),
        item["derived"][0].unsqueeze(0),
        item["actions"].unsqueeze(0),
        item["action_mask"].unsqueeze(0),
        item["dt"].unsqueeze(0),
        item["n_commands"].unsqueeze(0),
    )
    assert latents.shape == (1, 2, 32)
    assert structured.shape == (1, 2, item["scalars"].shape[-1] + item["derived"].shape[-1])
    assert torch.isfinite(structured).all()


def test_open_loop_predictions_ignore_future_observations(tmp_path):
    _make_episode(tmp_path, "ep-a")
    ds = JEPATrajectoryDataset(tmp_path, seq_len=2, image_size=16, val_fraction=0.0)
    item = ds[0]
    batch = {
        "spatial": item["spatial"].unsqueeze(0),
        "action_features": item["actions"].unsqueeze(0),
        "action_mask": item["action_mask"].unsqueeze(0),
        "dt": item["dt"].unsqueeze(0),
        "n_commands": item["n_commands"].unsqueeze(0),
        "scalars": item["scalars"].unsqueeze(0),
        "entities": item["entities"].unsqueeze(0),
        "entity_mask": item["entity_mask"].unsqueeze(0),
        "derived": item["derived"].unsqueeze(0),
    }
    model = JEPA(embed_dim=32, width=8)
    model.eval()
    with torch.no_grad():
        for layer in (
            model.predictor.net[-1],
            model.aux_head[-1],
            model.direct_head[-1],
        ):
            torch.nn.init.normal_(layer.weight, std=0.05)
            torch.nn.init.normal_(layer.bias, std=0.05)
    base_predictions, _, _, base_aux, _, base_direct, _ = model(
        **batch, return_aux=True, return_direct=True, open_loop=True
    )

    changed = dict(batch)
    for key in ("spatial", "scalars", "entities", "derived"):
        changed[key] = batch[key].clone()
        changed[key][:, 1:] += 0.5
    changed["entity_mask"] = batch["entity_mask"].clone()
    predictions, _, _, aux, _, direct, _ = model(
        **changed, return_aux=True, return_direct=True, open_loop=True
    )
    assert torch.allclose(predictions, base_predictions, atol=1e-6)
    assert torch.allclose(aux, base_aux, atol=1e-6)
    assert torch.allclose(direct, base_direct, atol=1e-6)
    # The future-observation perturbation must change targets, otherwise this
    # test would pass even if predictions accidentally read future states.
    assert not torch.allclose(aux, model(
        **changed, return_aux=True, return_direct=True, open_loop=False
    )[3], atol=1e-6)


def test_probe_indices_cover_episode_phases(tmp_path):
    _make_episode(tmp_path, "ep-a", frames=36)
    _make_episode(tmp_path, "ep-b", frames=36)
    ds = JEPATrajectoryDataset(tmp_path, seq_len=2, image_size=16, val_fraction=0.0)
    selected = probe_indices(ds, 3 * 3 * 3)
    fractions = []
    for index in selected:
        shard, start, meta = ds.index[index]
        ticks = np.load(shard.path / "state_ticks.npy")
        numerator = int(ticks[start]) - int(meta["start_tick"])
        denominator = max(1, int(meta["end_tick"]) - int(meta["start_tick"]))
        fractions.append(numerator / denominator)
    assert min(fractions) < 1 / 3
    assert any(1 / 3 <= value < 2 / 3 for value in fractions)
    assert max(fractions) >= 2 / 3


def test_structured_sample_supports_normalization(tmp_path):
    _make_episode(tmp_path, "ep-a")
    ds = JEPATrajectoryDataset(tmp_path, seq_len=2, image_size=16, val_fraction=0.0)
    sample = ds.structured_sample(max_states=16, seed=0)
    assert sample.shape[1] == DERIVED_FEATURE_DIM
    assert np.isfinite(sample).all()


def test_unknown_action_context_mode_is_rejected(tmp_path):
    _make_episode(tmp_path, "ep-a")
    with pytest.raises(ValueError):
        JEPATrajectoryDataset(
            tmp_path,
            seq_len=2,
            image_size=16,
            action_context_mode="invalid",
        )


def test_command_features_include_actor_context():
    commands = [{"action": "move", "actor_id": 7, "target_x": 5, "target_y": 4}]
    state = {
        "units": [
            {
                "actor_id": 7,
                "type": "e1",
                "cell_x": 2,
                "cell_y": 3,
                "hp_percent": 0.5,
            }
        ]
    }
    context = entity_context(state)
    with_context, _ = encode_commands(commands, 10, 10, context)
    without_context, _ = encode_commands(commands, 10, 10, {})
    assert with_context.shape == (64, COMMAND_FEATURE_DIM)
    assert not torch.equal(
        torch.from_numpy(with_context), torch.from_numpy(without_context)
    )


def test_action_encoder_handles_empty_commands(tmp_path):
    _make_episode(tmp_path, "ep-c")
    ds = JEPATrajectoryDataset(tmp_path, seq_len=1, image_size=16)
    item = ds[0]
    model = JEPA(embed_dim=32, width=8, action_dim=16, action_hidden=16)
    empty = torch.zeros(1, 4, item["actions"].shape[-1])
    mask = torch.zeros(1, 4, dtype=torch.bool)
    z = model.action_encoder(empty, mask, torch.zeros(1), torch.zeros(1))
    assert z.shape == (1, 16)
    assert torch.isfinite(z).all()
