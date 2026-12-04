"""Tests for the v2 JEPA trajectory recorder (numpy only)."""

import base64
import json
from types import SimpleNamespace

import numpy as np

from openra_env.jepa.recording import SCALAR_KEYS, TrajectoryRecorder


def make_obs(tick=0, width=4, height=3, channels=9, fill=None):
    data = np.zeros((height, width, channels), dtype=np.float32)
    if fill is not None:
        data[...] = fill
    else:
        for c in range(channels):
            data[:, :, c] = c + 1
    return {
        "tick": tick,
        "economy": {
            "cash": 1000 + tick,
            "ore": 0,
            "power_provided": 100,
            "power_drained": 50,
            "resource_capacity": 2000,
            "harvester_count": 1,
        },
        "military": {
            "units_killed": tick,
            "units_lost": 0,
            "buildings_killed": 0,
            "buildings_lost": 0,
            "army_value": 500,
            "active_unit_count": 3,
            "kills_cost": 0,
            "deaths_cost": 0,
            "assets_value": 1500,
            "experience": 0,
            "order_count": 0,
        },
        "units": [{"actor_id": 1, "type": "e1", "cell_x": 1, "cell_y": 1}],
        "buildings": [],
        "visible_enemies": [],
        "visible_enemy_buildings": [],
        "map_info": {"width": width, "height": height, "map_name": "test"},
        "spatial_map": base64.b64encode(data.tobytes()).decode("ascii"),
        "spatial_channels": channels,
        "explored_percent": 12.5,
        "done": False,
        "result": "",
    }


def test_recorder_writes_v2_shards_and_actions(tmp_path):
    cfg = SimpleNamespace(
        enabled=True,
        output_dir=str(tmp_path),
        shard_size=2,
        min_tick_delta=0,
        max_frames_per_episode=0,
        store_spatial=True,
    )
    rec = TrajectoryRecorder(cfg)
    episode_dir = rec.start_episode("episode-12345678", session_id="s1", map_name="singles")
    assert episode_dir is not None

    for i in range(3):
        ok = rec.record(
            make_obs(tick=i),
            make_obs(tick=i + 1),
            commands=[{"action": "move", "actor_id": 7, "target_x": 2, "target_y": 1}],
            requested_ticks=1,
            engine_reward=0.1,
            shaped_reward=0.2,
        )
        assert ok
    rec.end_episode(result="lose")

    meta = json.loads((episode_dir / "meta.json").read_text())
    assert meta["version"] == 2
    assert meta["frames"] == 3
    assert meta["shards"] == 2
    assert meta["status"] == "finished"
    assert meta["result"] == "lose"
    assert meta["width"] == 4
    assert meta["height"] == 3
    assert meta["scalar_keys"] == SCALAR_KEYS

    shard0 = episode_dir / "shard_00000"
    assert (shard0 / "COMMITTED").exists()
    spatial = np.load(shard0 / "spatial.npy")
    assert spatial.shape == (3, 9, 3, 4)
    # channels-last (H, W, C) must become channels-first (C, H, W)
    assert spatial[0, 0, 0, 0] == 1.0
    assert spatial[0, 8, 0, 0] == 9.0
    assert np.load(shard0 / "state_ticks.npy").tolist() == [0, 1, 2]
    assert np.load(shard0 / "scalars.npy").shape == (3, len(SCALAR_KEYS))
    transitions = [json.loads(line) for line in (shard0 / "transitions.jsonl").read_text().splitlines()]
    assert len(transitions) == 2
    assert transitions[0]["actual_dt"] == 1
    assert transitions[0]["requested_ticks"] == 1
    assert transitions[0]["state_index"] == 0
    assert transitions[0]["commands"][0]["action"] == "move"
    rewards = np.load(shard0 / "rewards.npy")
    assert rewards.shape == (2, 2)
    assert rewards[0, 1] == 0.2

    shard1 = episode_dir / "shard_00001"
    # shard 1 carries the final state from shard 0, so it has 2 states for 1 transition.
    assert np.load(shard1 / "spatial.npy").shape == (2, 9, 3, 4)
    assert np.load(shard1 / "state_ticks.npy").tolist() == [2, 3]


def test_recorder_skips_observations_without_spatial(tmp_path):
    cfg = SimpleNamespace(
        enabled=True,
        output_dir=str(tmp_path),
        shard_size=8,
        min_tick_delta=1,
        max_frames_per_episode=0,
        store_spatial=True,
    )
    rec = TrajectoryRecorder(cfg)
    episode_dir = rec.start_episode("ep-2")
    before = make_obs()
    before["spatial_map"] = ""
    assert rec.record(before, make_obs(), commands=[]) is False
    rec.end_episode()
    meta = json.loads((episode_dir / "meta.json").read_text())
    assert meta["frames"] == 0


def test_recorder_close_flushes_partial_shard(tmp_path):
    cfg = SimpleNamespace(
        enabled=True,
        output_dir=str(tmp_path),
        shard_size=16,
        min_tick_delta=0,
        max_frames_per_episode=0,
        store_spatial=True,
    )
    rec = TrajectoryRecorder(cfg)
    episode_dir = rec.start_episode("ep-close")
    assert rec.record(make_obs(tick=0), make_obs(tick=1), commands=[])
    rec.close()
    assert (episode_dir / "shard_00000" / "COMMITTED").exists()
    meta = json.loads((episode_dir / "meta.json").read_text())
    assert meta["frames"] == 1
    assert meta["status"] == "closed"


def test_recorder_tick_gap_starts_new_shard(tmp_path):
    cfg = SimpleNamespace(
        enabled=True,
        output_dir=str(tmp_path),
        shard_size=16,
        min_tick_delta=0,
        max_frames_per_episode=0,
        store_spatial=True,
    )
    rec = TrajectoryRecorder(cfg)
    episode_dir = rec.start_episode("ep-gap")
    assert rec.record(make_obs(tick=0), make_obs(tick=1), commands=[])
    assert rec.record(make_obs(tick=5), make_obs(tick=6), commands=[])
    rec.end_episode()
    shards = sorted(episode_dir.glob("shard_*"))
    assert len(shards) == 2
    assert np.load(shards[0] / "state_ticks.npy").tolist() == [0, 1]
    assert np.load(shards[1] / "state_ticks.npy").tolist() == [5, 6]
