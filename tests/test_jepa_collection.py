"""Tests for task generation, splits, and dataset validation."""

import base64
import json
from types import SimpleNamespace

import numpy as np

from openra_env.jepa.collection.config import CollectionConfig
from openra_env.jepa.collection.manifests import make_splits
from openra_env.jepa.collection.policies import ScriptedPolicy
from openra_env.jepa.collection.tasks import CollectionTask, generate_tasks
from openra_env.jepa.collection.validation import (
    build_validation_report,
    coverage_gate_errors,
    validate_dataset,
    write_validation_report,
)
from openra_env.jepa.recording import TrajectoryRecorder
from openra_env.models import ActionType


def _obs(tick: int, width: int = 6, height: int = 4) -> dict:
    data = np.zeros((height, width, 9), dtype=np.float32)
    for c in range(9):
        data[:, :, c] = c + 1
    return {
        "tick": tick,
        "economy": {"cash": 1000 + tick},
        "military": {"units_killed": 0},
        "units": [{"actor_id": 1, "type": "e1"}],
        "buildings": [],
        "visible_enemies": [],
        "visible_enemy_buildings": [],
        "map_info": {"width": width, "height": height, "map_name": "test"},
        "spatial_map": base64.b64encode(data.tobytes()).decode("ascii"),
        "spatial_channels": 9,
        "explored_percent": 1.0,
        "done": False,
        "result": "",
    }


def _episode(root, name: str, *, frames: int = 6, seed: int = 1) -> None:
    cfg = SimpleNamespace(
        enabled=True,
        output_dir=str(root),
        shard_size=8,
        min_tick_delta=0,
        max_frames_per_episode=0,
        store_spatial=True,
    )
    rec = TrajectoryRecorder(cfg)
    rec.start_episode(name, extra={"game_seed": seed, "map_name": "test", "policy": "balanced"})
    for i in range(frames):
        rec.record(
            _obs(i),
            _obs(i + 1),
            commands=[{"action": "move", "actor_id": 1, "target_x": 2, "target_y": 2}],
            requested_ticks=1,
        )
    rec.end_episode(result="lose")


def test_task_generation_is_deterministic():
    cfg = CollectionConfig(
        target_transitions=1000,
        min_episodes=4,
        estimated_transitions_per_episode=200,
        policies={"balanced": 1.0},
    )
    tasks = generate_tasks(cfg)
    assert len(tasks) == 5
    assert [t.task_id for t in tasks] == [f"task_{i:05d}" for i in range(5)]
    assert generate_tasks(cfg) == tasks


def test_opponent_weights_are_explicit_and_deterministic():
    cfg = CollectionConfig(
        target_transitions=100_000,
        min_episodes=20,
        max_episodes=100,
        estimated_transitions_per_episode=1000,
        policies={"balanced": 1.0},
        opponents=["beginner", "rush"],
        opponent_weights={"beginner": 0.25, "rush": 0.75},
    )
    tasks = generate_tasks(cfg)
    assert len(tasks) == 100
    counts = {
        name: sum(task.opponent == name for task in tasks)
        for name in ("beginner", "rush")
    }
    assert counts["beginner"] > 0
    assert counts["rush"] > counts["beginner"]
    assert generate_tasks(cfg) == tasks

    invalid = cfg.model_copy(update={"opponent_weights": {"unknown": 1.0}})
    try:
        generate_tasks(invalid)
    except ValueError as exc:
        assert "not in opponents" in str(exc)
    else:
        raise AssertionError("unknown opponent weight should be rejected")


def test_make_splits_and_validation(tmp_path):
    for i in range(4):
        _episode(tmp_path, f"ep-{i}", seed=i)

    split = make_splits(tmp_path, seed=42)
    assert split["groups"] == 4
    assert split["train"] == 2
    assert split["val"] == 1
    assert split["test"] == 1
    assert not split["insufficient_for_heldout"]
    assert len(json.loads((tmp_path / "splits" / "train.json").read_text())) == 2

    report = validate_dataset(tmp_path, strict=True)
    assert report["errors"] == []
    assert report["stats"]["transitions"] == 24
    assert report["stats"]["v2_episodes"] == 4
    assert report["stats"]["command_effects"]["move"]["present"] > 0
    assert report["stats"]["unit_spawns"] == 0
    assert report["stats"]["damage_transitions"] == 0


def test_validation_reports_vehicle_spawn_and_damage(tmp_path):
    cfg = SimpleNamespace(
        enabled=True,
        output_dir=str(tmp_path),
        shard_size=8,
        min_tick_delta=0,
        max_frames_per_episode=0,
        store_spatial=True,
    )
    rec = TrajectoryRecorder(cfg)
    rec.start_episode("ep-coverage", extra={"game_seed": 1, "map_name": "test"})
    before = _obs(0)
    after = _obs(1)
    before["units"] = [{"actor_id": 1, "type": "e1", "hp_percent": 1.0}]
    after["units"] = [
        {"actor_id": 1, "type": "e1", "hp_percent": 0.5},
        {"actor_id": 2, "type": "1tnk", "hp_percent": 1.0},
    ]
    after["buildings"] = [{"actor_id": 3, "type": "weap"}]
    rec.record(before, after, commands=[], requested_ticks=1)
    rec.end_episode()

    report = validate_dataset(tmp_path, strict=True)
    stats = report["stats"]
    assert report["errors"] == []
    assert stats["episodes_with_vehicle"] == 1
    assert stats["episodes_with_war_factory"] == 1
    assert stats["episodes_with_unit_spawn"] == 1
    assert stats["episodes_with_damage"] == 1
    assert stats["unit_spawns"] == 1
    assert stats["vehicle_spawns"] == 1
    assert stats["damage_transitions"] == 1


def test_vehicle_push_build_uses_cash_and_ore():
    cfg = CollectionConfig()
    task = CollectionTask(
        task_id="task-test",
        map_name="singles.oramap",
        opponent="beginner",
        game_seed=1,
        policy="vehicle_push",
        policy_seed=1,
        max_ticks=24000,
        max_transitions=1000,
    )
    policy = ScriptedPolicy(cfg, task)
    obs = {
        "tick": 8000,
        "available_production": ["powr", "proc", "weap"],
        "buildings": [
            {"type": "fact"},
            {"type": "powr"},
            {"type": "powr"},
            {"type": "proc"},
            {"type": "proc"},
        ],
        "production": [],
        "economy": {"cash": 1600, "ore": 4000},
    }
    command = policy._build(obs)
    assert command is not None
    assert command.action == ActionType.BUILD
    assert command.item_type == "weap"


def test_unit_queue_does_not_block_building_construction():
    task = CollectionTask(
        task_id="task-test",
        map_name="singles.oramap",
        opponent="beginner",
        game_seed=1,
        policy="vehicle_push",
        policy_seed=1,
        max_ticks=24000,
        max_transitions=1000,
    )
    policy = ScriptedPolicy(CollectionConfig(), task)
    obs = {
        "tick": 8000,
        "available_production": ["weap"],
        "buildings": [
            {"type": "fact"},
            {"type": "powr"},
            {"type": "powr"},
            {"type": "proc"},
            {"type": "proc"},
        ],
        "production": [
            {"queue_type": "Infantry", "item": "e1", "progress": 0.5}
        ],
        "economy": {"cash": 5000, "ore": 0},
    }
    command = policy._build(obs)
    assert command is not None
    assert command.item_type == "weap"

    obs["production"] = [
        {"queue_type": "Building", "item": "powr", "progress": 0.5}
    ]
    assert policy._build(obs) is None


def test_build_order_does_not_insert_extra_power_before_factory():
    task = CollectionTask(
        task_id="task-test",
        map_name="singles.oramap",
        opponent="beginner",
        game_seed=1,
        policy="vehicle_push",
        policy_seed=1,
        max_ticks=40000,
        max_transitions=1000,
    )
    policy = ScriptedPolicy(CollectionConfig(), task)
    obs = {
        "tick": 8000,
        "available_production": ["powr", "proc", "weap"],
        "buildings": [
            {"type": "fact"},
            {"type": "powr"},
            {"type": "proc"},
        ],
        "production": [],
        "economy": {"cash": 5000, "ore": 0},
    }
    command = policy._build(obs)
    assert command is not None
    assert command.item_type == "weap"


def test_coverage_gate_cannot_be_cleared_by_default_revalidation(tmp_path):
    from openra_env.jepa.collection.manifests import write_episode_index

    for index in range(3):
        _episode(tmp_path, f"ep-{index}", frames=4, seed=index)
    write_episode_index(tmp_path)
    make_splits(tmp_path, seed=1)
    (tmp_path / "dataset_meta.json").write_text(
        json.dumps(
            {
                "version": 2,
                "config": {"coverage_profile": "vehicle-v2"},
            }
        ),
        encoding="utf-8",
    )

    report = build_validation_report(tmp_path, "auto")
    assert report["coverage_profile"] == "vehicle-v2"
    assert report["errors"]
    assert report["acceptance"]["training_ready"] is False
    write_validation_report(tmp_path, report)

    # Re-running the validator with its default must not downgrade the gate.
    report = build_validation_report(tmp_path, "auto")
    assert report["errors"]
    assert report["acceptance"]["training_ready"] is False
    write_validation_report(tmp_path, report)

    # An explicit downgrade is refused unless it is labelled diagnostic, and
    # even then the report cannot be used for training.
    report = build_validation_report(tmp_path, "none")
    assert any("downgrade" in error for error in report["errors"])
    assert report["acceptance"]["training_ready"] is False
    report = build_validation_report(
        tmp_path, "none", allow_coverage_override=True
    )
    assert report["acceptance"]["overridden"] is True
    assert report["acceptance"]["training_ready"] is False
    write_validation_report(tmp_path, report)


def test_stricter_coverage_profile_is_allowed(tmp_path):
    from openra_env.jepa.collection.validation import resolve_coverage_profile

    (tmp_path / "dataset_meta.json").write_text(
        json.dumps({"version": 2, "config": {"coverage_profile": "none"}}),
        encoding="utf-8",
    )
    declared, checked, downgraded = resolve_coverage_profile(
        tmp_path, "vehicle-v2"
    )
    assert declared == "none"
    assert checked == "vehicle-v2"
    assert downgraded is False


def test_naval_placement_ignores_land_passability():
    from openra_env.server.openra_environment import OpenRAEnvironment

    env = object.__new__(OpenRAEnvironment)
    width = height = 32
    channels = 4
    data = np.zeros((height, width, channels), dtype=np.float32)
    data[:, :, 3] = 0.0  # all water is "impassable" to a land locomotor
    obs = {
        "buildings": [{"type": "fact", "cell_x": 16, "cell_y": 16}],
        "map_info": {"width": width, "height": height},
        "spatial_channels": channels,
        "spatial_map": base64.b64encode(data.tobytes()).decode("ascii"),
    }
    assert len(env._find_placement_candidates("spen", obs)) > 0

    data[:, :, 3] = 1.0
    obs["spatial_map"] = base64.b64encode(data.tobytes()).decode("ascii")
    assert len(env._find_placement_candidates("weap", obs)) > 0

    data[:, :, 3] = 0.0
    obs["spatial_map"] = base64.b64encode(data.tobytes()).decode("ascii")
    assert env._find_placement_candidates("weap", obs) == []


def test_coverage_gate_rejects_small_or_narrow_batches():
    passing = {
        "episodes": 100,
        "episodes_with_vehicle": 20,
        "episodes_with_war_factory": 30,
        "vehicle_spawns": 100,
        "episodes_with_terminal": 30,
    }
    assert coverage_gate_errors(passing, "vehicle-v2") == []
    assert coverage_gate_errors(passing, "none") == []

    failing = dict(
        passing,
        episodes=20,
        episodes_with_vehicle=2,
        vehicle_spawns=5,
        episodes_with_terminal=2,
    )
    errors = coverage_gate_errors(failing, "vehicle-v2")
    assert any("episodes" in error for error in errors)
    assert any("vehicle episodes" in error for error in errors)
    assert any("vehicle spawns" in error for error in errors)
    assert any("natural-terminal" in error for error in errors)


def test_coverage_gate_counts_terminal_episodes_not_transitions():
    stats = {
        "episodes": 100,
        "episodes_with_vehicle": 20,
        "episodes_with_war_factory": 30,
        "vehicle_spawns": 100,
        "terminated": 30,
        "episodes_with_terminal": 2,
    }
    errors = coverage_gate_errors(stats, "vehicle-v2")
    assert any("natural-terminal episodes 2/100" in error for error in errors)


def test_failed_attempt_is_quarantined_from_dataset(tmp_path):
    from openra_env.jepa.collection.runner import _quarantine_incomplete_episodes

    failed = tmp_path / "ep-failed"
    failed.mkdir()
    (failed / "meta.json").write_text(
        json.dumps({"version": 2, "status": "error", "frames": 10})
    )
    record = {
        "task_id": "task-1",
        "status": "error",
        "episode_dir": str(failed),
    }
    (tmp_path / "task_status.jsonl").write_text(json.dumps(record) + "\n")
    moved = _quarantine_incomplete_episodes(tmp_path)
    assert len(moved) == 1
    assert not failed.exists()
    assert (tmp_path / "_failed_episodes" / "ep-failed-error" / "meta.json").exists()
    assert not list(tmp_path.glob("*/meta.json"))


def test_vehicle_config_requires_coverage_gate():
    from openra_env.jepa.collection.config import load_collection_config

    cfg = load_collection_config("examples/config-jepa-collection-vehicle.yaml")
    assert cfg.coverage_profile == "vehicle-v2"


def test_terminal_config_keeps_gate_and_weights_rush():
    from openra_env.jepa.collection.config import load_collection_config

    cfg = load_collection_config(
        "examples/config-jepa-collection-vehicle-terminal.yaml"
    )
    assert cfg.coverage_profile == "vehicle-v2"
    assert cfg.opponent_weights["rush"] > cfg.opponent_weights["beginner"]
    assert cfg.seed == 20261211


def test_collection_refuses_existing_dataset_without_resume(tmp_path):
    from openra_env.jepa.collection.runner import run_collection

    episode = tmp_path / "ep-existing"
    episode.mkdir()
    (episode / "meta.json").write_text(json.dumps({"version": 2}))
    cfg = CollectionConfig(output_dir=str(tmp_path), min_free_gb=0.0)
    try:
        run_collection(cfg, resume=False)
    except RuntimeError as exc:
        assert "already contains" in str(exc)
    else:
        raise AssertionError("existing dataset must require --resume")


def test_make_splits_preserves_existing_assignments(tmp_path):
    for i in range(4):
        _episode(tmp_path, f"ep-{i}", seed=i)
    make_splits(tmp_path, seed=42)
    before = {
        split: set(json.loads((tmp_path / "splits" / f"{split}.json").read_text()))
        for split in ("train", "val", "test")
    }

    _episode(tmp_path, "ep-4", seed=4)
    make_splits(tmp_path, seed=42)
    after = {
        split: set(json.loads((tmp_path / "splits" / f"{split}.json").read_text()))
        for split in ("train", "val", "test")
    }
    for split in before:
        assert before[split] <= after[split], split


def test_validation_detects_tampered_dt(tmp_path):
    _episode(tmp_path, "ep-bad", frames=3)
    shard = next(tmp_path.glob("*/shard_00000"))
    path = shard / "transitions.jsonl"
    lines = path.read_text().splitlines()
    record = json.loads(lines[0])
    record["actual_dt"] = 99
    lines[0] = json.dumps(record)
    path.write_text("\n".join(lines) + "\n")

    report = validate_dataset(tmp_path, strict=True)
    assert any("actual_dt mismatch" in error for error in report["errors"])


class _FakeRunnerAdapter:
    instances = []
    done = False
    result = ""
    tick_step = 11

    def __init__(self, *args, **kwargs):
        self.ticks = 0
        self.transitions = 0
        self.episode_dir = "/tmp/not-written"
        self.flags = []
        self.ends = []
        _FakeRunnerAdapter.instances.append(self)

    def reset(self):
        return {"tick": 0, "done": False, "result": ""}

    def step(self, commands, ticks, phase, *, max_tick=None, last_transition=False):
        self.transitions += 1
        self.ticks += self.tick_step
        truncated = not self.done and (
            last_transition or (max_tick is not None and self.ticks >= max_tick)
        )
        self.flags.append(
            {"max_tick": max_tick, "last_transition": last_transition, "truncated": truncated}
        )
        return {
            "obs": {"tick": self.ticks, "done": self.done, "result": self.result},
            "tick": self.ticks,
            "done": self.done,
            "result": self.result,
            "truncated": truncated,
        }

    def end(self, **kwargs):
        self.ends.append(kwargs)

    def close(self):
        pass


def _run_fake_task(monkeypatch, *, done, result="", max_ticks=100, max_transitions=10):
    from types import SimpleNamespace
    import openra_env.jepa.collection.runner as runner

    _FakeRunnerAdapter.instances = []
    _FakeRunnerAdapter.done = done
    _FakeRunnerAdapter.result = result
    decision = SimpleNamespace(commands=[], ticks=10, phase="idle")
    policy = SimpleNamespace(decide=lambda adapter, obs: decision)
    task = runner.CollectionTask(
        task_id="boundary",
        map_name="test",
        opponent="beginner",
        game_seed=1,
        policy="balanced",
        policy_seed=1,
        max_ticks=max_ticks,
        max_transitions=max_transitions,
    )
    monkeypatch.setattr(runner, "CollectionAdapter", _FakeRunnerAdapter)
    monkeypatch.setattr(runner, "make_policy", lambda cfg, task: policy)
    record = runner._run_task(task, runner.CollectionConfig())
    return record, _FakeRunnerAdapter.instances[-1]


def test_runner_marks_actual_tick_overshoot_truncated(monkeypatch):
    record, adapter = _run_fake_task(monkeypatch, done=False, max_ticks=11)
    assert record["end_reason"] == "tick_limit"
    assert adapter.flags[0]["truncated"] is True
    assert adapter.ends[-1]["status"] == "truncated"


def test_runner_preserves_terminal_result_on_last_allowed_step(monkeypatch):
    record, adapter = _run_fake_task(
        monkeypatch, done=True, result="win", max_ticks=11, max_transitions=1
    )
    assert record["result"] == "win"
    assert record["end_reason"] == ""
    assert adapter.flags[0]["truncated"] is False
    assert adapter.ends[-1]["status"] == "done"


def test_runner_marks_transition_limit(monkeypatch):
    record, adapter = _run_fake_task(
        monkeypatch, done=False, max_ticks=100, max_transitions=1
    )
    assert record["end_reason"] == "transition_limit"
    assert adapter.flags[0]["last_transition"] is True
    assert adapter.ends[-1]["status"] == "truncated"


def test_validation_detects_split_overlap(tmp_path):
    for i in range(4):
        _episode(tmp_path, f"ep-{i}", seed=i)
    make_splits(tmp_path, seed=42)
    train = json.loads((tmp_path / "splits" / "train.json").read_text())
    val = json.loads((tmp_path / "splits" / "val.json").read_text())
    val.append(train[0])
    (tmp_path / "splits" / "val.json").write_text(json.dumps(val), encoding="utf-8")

    report = validate_dataset(tmp_path, strict=True)
    assert any("overlap" in error for error in report["errors"])


class _FakeRecorder:
    def __init__(self):
        self.records = []
        self.ends = []

    def record(self, before, after, **kwargs):
        self.records.append({"before": before, "after": after, **kwargs})
        return True

    def end_episode(self, **kwargs):
        self.ends.append(kwargs)


def _collection_step(monkeypatch, *, after_tick, done, result="", max_tick=105, last_transition=False):
    from types import SimpleNamespace
    from unittest.mock import patch
    from openra_env.server.openra_environment import OpenRAEnvironment

    env = object.__new__(OpenRAEnvironment)
    env._last_obs = {
        "tick": 100,
        "spatial_map": "not-empty",
        "done": False,
        "result": "",
    }
    env._state = SimpleNamespace(game_tick=100, step_count=0)
    env._reward_fn = SimpleNamespace(compute_all=lambda obs: (0.0, {}))
    env._recorder = _FakeRecorder()
    after = {
        "tick": after_tick,
        "spatial_map": "not-empty",
        "done": done,
        "result": result,
        "reward": 0.0,
        "interrupted": False,
    }

    class Bridge:
        def fast_advance_unary(self, ticks, commands=None):
            return object()

    env._bridge = Bridge()
    with patch(
        "openra_env.server.openra_environment.commands_to_proto",
        return_value=SimpleNamespace(commands=[]),
    ), patch(
        "openra_env.server.openra_environment.observation_to_dict",
        return_value=after,
    ):
        step = env.collection_step(
            [],
            requested_ticks=10,
            max_tick=max_tick,
            last_transition=last_transition,
        )
    return step, env._recorder


def test_collection_step_uses_observed_tick_for_truncation(monkeypatch):
    step, recorder = _collection_step(
        monkeypatch, after_tick=111, done=False, max_tick=105
    )
    assert step["truncated"] is True
    assert recorder.records[0]["truncated"] is True
    assert recorder.ends == []


def test_collection_step_terminal_beats_budget_boundary(monkeypatch):
    step, recorder = _collection_step(
        monkeypatch,
        after_tick=110,
        done=True,
        result="win",
        max_tick=105,
        last_transition=True,
    )
    assert step["truncated"] is False
    assert recorder.records[0]["terminated"] is True
    assert recorder.records[0]["truncated"] is False
    assert recorder.ends[-1] == {"result": "win", "status": "done"}


def test_collection_step_marks_last_transition_truncated(monkeypatch):
    step, recorder = _collection_step(
        monkeypatch,
        after_tick=110,
        done=False,
        max_tick=1000,
        last_transition=True,
    )
    assert step["truncated"] is True
    assert recorder.records[0]["truncated"] is True
