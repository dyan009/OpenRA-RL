"""Unit tests for the M6 match runner helpers (no game server required)."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from openra_env.multi_agent.config import LLMSettings, MatchConfig, PlayerConfig, load_match_config
from openra_env.multi_agent.llm import LLMPolicy, sanitize_commands
from openra_env.multi_agent.runner import MatchRunner
from openra_env.multi_agent.scripted import ScriptPolicy


def _obs(**overrides):
    obs = {
        "tick": 100,
        "economy": {"cash": 1000, "power_provided": 100, "power_drained": 20},
        "units": [],
        "buildings": [],
        "production": [],
        "available_production": ["powr", "proc", "e1"],
        "visible_enemies": [],
        "visible_enemy_buildings": [],
        "map_info": {"width": 112, "height": 54},
    }
    obs.update(overrides)
    return obs


def test_example_config_has_two_local_qwen_players():
    cfg = load_match_config("examples/config-agent-vs-agent.yaml")
    assert len(cfg.players) == 2
    assert all(p.kind == "llm" for p in cfg.players)
    assert all("qwen3.6-35b-a3b" == p.llm.model for p in cfg.players)
    assert cfg.bots.count("rl-agent") == 2
    assert cfg.fair_observation is True
    assert cfg.reveal_spawns is False
    assert all(p.llm.profile == "pure" for p in cfg.players)


def test_duplicate_player_ids_are_rejected(tmp_path):
    path = tmp_path / "duplicate.yaml"
    path.write_text("players:\n  - player_id: Multi0\n  - player_id: Multi0\n")
    with pytest.raises(ValueError, match="distinct"):
        load_match_config(path)


def test_players_must_match_rl_agent_slots(tmp_path):
    path = tmp_path / "mismatch.yaml"
    path.write_text(
        "match:\n  bots: 'Multi0:rl-agent,Multi1:rl-agent'\n"
        "players:\n  - player_id: Multi0\n  - player_id: Multi2\n"
    )
    with pytest.raises(ValueError, match="rl-agent slots"):
        load_match_config(path)


def test_demo_config_requires_demo_profile_for_nudge():
    cfg = load_match_config("examples/config-agent-vs-agent-demo.yaml")
    assert cfg.players[0].llm.profile == "demo"
    assert cfg.players[0].llm.attack_nudge is True

    with pytest.raises(ValueError, match="attack_nudge"):
        PlayerConfig("Multi0", llm=LLMSettings(attack_nudge=True))


def test_script_settings_load_and_apply(tmp_path):
    path = tmp_path / "script.yaml"
    path.write_text(
        "match:\n  bots: 'Multi0:rl-agent,Multi1:rl-agent'\n"
        "players:\n"
        "  - player_id: Multi0\n    kind: script\n"
        "    script: {attack: false, army_size: 5, attack_interval_ticks: 30}\n"
        "  - player_id: Multi1\n    kind: script\n"
    )
    cfg = load_match_config(path)
    assert cfg.players[0].script.attack is False
    assert cfg.players[0].script.army_size == 5
    policy = ScriptPolicy(
        attack=cfg.players[0].script.attack,
        army_size=cfg.players[0].script.army_size,
        attack_interval_ticks=cfg.players[0].script.attack_interval_ticks,
    )
    assert policy.attack is False
    assert policy.army_size == 5


def test_sanitize_drops_duplicate_and_invalid_builds():
    obs = _obs(
        buildings=[{"type": "fact"}],
        production=[{"item": "powr", "progress": 0.3, "queue_type": "Building"}],
        available_production=["powr", "proc", "e1"],
        economy={"cash": 1000},
    )
    commands = [
        {"action": "build", "item_type": "powr"},  # already queued
        {"action": "build", "item_type": "barr"},  # not available for this faction
        {"action": "build", "item_type": "proc"},
        {"action": "build", "item_type": "proc"},  # duplicate within batch
        {"action": "train", "item_type": "e1"},
    ]
    result = sanitize_commands(commands, obs, profile="pure")
    assert [c.get("item_type") for c in result] == ["proc", "e1"]


def test_sanitize_keeps_attack_and_caps_training_in_demo():
    obs = _obs(
        units=[{"actor_id": 1, "type": "e1", "can_attack": True}],
        production=[{"item": "e1", "progress": 0.0} for _ in range(4)],
        available_production=["e1"],
        economy={"cash": 1000},
    )
    commands = [
        {"action": "train", "item_type": "e1"},
        {"action": "attack_move", "actor_id": 1, "target_x": 50, "target_y": 20},
    ]
    result = sanitize_commands(commands, obs, profile="demo")
    assert any(c["action"] == "attack_move" for c in result)
    assert not any(c["action"] == "train" for c in result)


def test_pure_profile_does_not_apply_strategic_build_caps():
    obs = _obs(
        buildings=[{"type": "weap"}],
        available_production=["weap"],
        economy={"cash": 10000},
    )
    commands = [{"action": "build", "item_type": "weap"}]
    assert sanitize_commands(commands, obs, profile="pure") == commands
    assert sanitize_commands(commands, obs, profile="demo") == []


def test_recommended_next_places_completed_building():
    from collections import Counter

    assert (
        LLMPolicy._recommended_next(Counter({"fact": 1}), Counter(), ["powr"], ["powr"], {"powr"})
        == "place_building powr"
    )


def test_script_policy_deploys_mcv_then_builds_power():
    policy = ScriptPolicy()
    obs = _obs(
        units=[{"actor_id": 7, "type": "mcv", "cell_x": 10, "cell_y": 10}],
        buildings=[],
        available_production=["powr"],
    )

    commands = asyncio.run(policy.decide(obs))
    assert commands == [{"action": "deploy", "actor_id": 7}]

    policy.next_decision_tick = 0
    obs["tick"] = 200
    obs["units"] = []
    obs["buildings"] = [{"type": "fact", "actor_id": 8}]
    obs["available_production"] = ["powr"]
    obs["economy"] = {"cash": 1000, "power_provided": 100, "power_drained": 90}
    commands = asyncio.run(policy.decide(obs))
    assert commands == [{"action": "build", "item_type": "powr"}]


def test_attack_target_uses_compact_coordinate_schema():
    obs = _obs(
        units=[{"actor_id": 1, "type": "e1", "x": 10, "y": 20}],
        buildings=[],
    )
    target = LLMPolicy._attack_target(obs, obs["units"], [])
    assert target == {"x": 102, "y": 34, "actor_id": 0}


def test_pure_compact_state_has_no_strategy_injection():
    policy = LLMPolicy("Multi0", "Qwen", LLMSettings(profile="pure"))
    state = policy._compact_state(
        _obs(units=[{"actor_id": 1, "type": "e1", "cell_x": 10, "cell_y": 20}])
    )
    assert "recommended_next" not in state
    assert "attack_target" not in state
    asyncio.run(policy.close())


def test_runner_requires_exact_engine_players_and_cleans_up(tmp_path):
    class FakeClient:
        destroyed = False
        closed = False

        async def create_match(self, *args, **kwargs):
            return SimpleNamespace(session_id="fake-session", players=[], seed=42)

        async def destroy_match(self, *args):
            self.destroyed = True

        async def close(self):
            self.closed = True

    async def scenario():
        runner = MatchRunner(
            MatchConfig(
                output_dir=str(tmp_path),
                players=[PlayerConfig("Multi0"), PlayerConfig("Multi1")],
            )
        )
        fake = FakeClient()
        runner.client = fake
        with pytest.raises(RuntimeError, match="do not match configured players"):
            await runner.run()
        assert fake.destroyed is True
        assert fake.closed is True

    asyncio.run(scenario())


def test_zero_history_does_not_retain_messages():
    policy = LLMPolicy("Multi0", "Qwen", LLMSettings(max_history_turns=0))
    seen: list[int] = []

    async def fake_complete(messages):
        seen.append(len(messages))
        return '{"commands":[]}'

    async def scenario():
        policy._complete = fake_complete
        obs = _obs()
        for _ in range(3):
            await policy.decide(obs)
        assert seen == [2, 2, 2]
        assert policy._history == []
        await policy.close()

    asyncio.run(scenario())


class _TerminalClient:
    def __init__(self, *, snapshot_done=True, receipt_error=False):
        self.done = False
        self.abort_called = False
        self.destroyed = False
        self.closed = False
        self.snapshot_done = snapshot_done
        self.receipt_error = receipt_error

    async def create_match(self, *args, **kwargs):
        return SimpleNamespace(
            session_id="fake-session",
            players=[
                SimpleNamespace(player_id="Multi0", slot="Multi0", faction="england", team=0,
                                spawn_point=1, spawn_x=1, spawn_y=1),
                SimpleNamespace(player_id="Multi1", slot="Multi1", faction="ukraine", team=0,
                                spawn_point=2, spawn_x=2, spawn_y=2),
            ],
            seed=42,
        )

    async def get_match_state(self, *args, **kwargs):
        technical = self.abort_called
        return SimpleNamespace(
            tick=10,
            done=self.done,
            winner="",
            end_reason="decision_limit" if technical else "",
            truncated=technical,
            technical_failure=technical,
            failure_reason="decision_limit" if technical else "",
        )

    async def get_observation(self, session_id, player_id, **kwargs):
        from openra_env.generated import rl_bridge_pb2 as pb

        return pb.MatchObservationResponse(
            tick=10,
            done=self.done,
            result="",
            technical_failure=self.abort_called,
            observation=pb.GameObservation(
                tick=10,
                done=self.snapshot_done if self.done else False,
                result="",
            ),
        )

    async def submit_actions(self, *args, **kwargs):
        from openra_env.generated import rl_bridge_pb2 as pb

        return pb.SubmitMatchActionsResponse(accepted=True, tick=10)

    async def get_receipts(self, *args, **kwargs):
        if self.receipt_error:
            raise RuntimeError("injected receipt failure")
        from openra_env.generated import rl_bridge_pb2 as pb

        return pb.GetMatchReceiptsResponse()

    async def abort_match(self, *args, **kwargs):
        self.abort_called = True
        self.done = True

    async def destroy_match(self, *args, **kwargs):
        self.destroyed = True

    async def close(self):
        self.closed = True


class _EmptyPolicy:
    name = "empty"

    async def decide(self, obs):
        return []


def _run_fake_runner(tmp_path, client, *, max_decisions=1):
    async def scenario():
        runner = MatchRunner(
            MatchConfig(
                output_dir=str(tmp_path),
                max_decisions=max_decisions,
                max_wall_time_s=2,
                players=[PlayerConfig("Multi0", kind="script"), PlayerConfig("Multi1", kind="script")],
            )
        )
        runner.client = client
        runner._make_policy = lambda cfg: _EmptyPolicy()
        runner._find_replay = lambda *args: None
        return await runner.run()

    return asyncio.run(scenario())


def test_decision_limit_is_technical_and_not_certified_as_complete(tmp_path):
    client = _TerminalClient()
    result = _run_fake_runner(tmp_path, client)

    assert client.abort_called is True
    assert result["done"] is True
    assert result["end_reason"] == "decision_limit"
    assert result["technical_failure"] is True
    assert result["snapshots_complete"] is True
    assert result["artifacts_complete"] is False
    assert result["replay_missing"] is True


def test_inconsistent_terminal_payload_is_not_complete(tmp_path):
    client = _TerminalClient(snapshot_done=False)
    client.done = True
    result = _run_fake_runner(tmp_path, client)

    assert result["done"] is True
    assert result["snapshots_complete"] is False
    assert result["artifacts_complete"] is False
    assert any("done_mismatch" in error for error in result["snapshot_errors"])


def test_receipt_failure_does_not_get_certified_complete(tmp_path):
    client = _TerminalClient(receipt_error=True)
    client.done = True
    result = _run_fake_runner(tmp_path, client)

    assert result["done"] is True
    assert result["receipts_complete"] is False
    assert result["artifacts_complete"] is False
    assert any("injected receipt failure" in error for error in result["receipt_errors"])


def test_script_strategy_options_load_and_apply(tmp_path):
    path = tmp_path / "script-strategy.yaml"
    path.write_text(
        "match:\n  bots: 'Multi0:rl-agent,Multi1:rl-agent'\n"
        "players:\n"
        "  - player_id: Multi0\n    kind: script\n"
        "    script: {attack: true, target_units_first: true, build_army: false}\n"
        "  - player_id: Multi1\n    kind: script\n"
    )
    cfg = load_match_config(path)
    assert cfg.players[0].script.target_units_first is True
    assert cfg.players[0].script.build_army is False
    policy = ScriptPolicy(
        target_units_first=cfg.players[0].script.target_units_first,
        build_army=cfg.players[0].script.build_army,
    )
    assert policy.target_units_first is True
    assert policy.build_army is False


def test_policy_trace_records_injected_command_identities():
    policy = LLMPolicy("Multi0", "Qwen", LLMSettings(profile="demo", attack_nudge=True))
    obs = _obs(
        units=[
            {"actor_id": i + 1, "type": "e1", "can_attack": True, "cell_x": 10, "cell_y": 20}
            for i in range(24)
        ]
    )

    async def fake_complete(messages):
        return '{"commands":[{"action":"stop","actor_id":1}]}'

    async def scenario():
        policy._complete = fake_complete
        commands = await policy.decide(obs)
        trace = policy.last_trace
        assert trace["sanitized_command_list"] == [{"action": "stop", "actor_id": 1}]
        assert len(trace["injected_command_list"]) == len(commands) - 1
        assert all(c["action"] == "attack_move" for c in trace["injected_command_list"])
        await policy.close()

    asyncio.run(scenario())


def test_sync_example_config_uses_advance_match():
    cfg = load_match_config("examples/config-agent-vs-agent-sync.yaml")
    assert cfg.real_time is False
    assert cfg.advance_ticks == 5
    assert cfg.max_ticks > 0


class _FinalClient:
    """Terminal client used to exercise both real-time and sync runners."""

    def __init__(self, *, winner="Multi0", reason="victory", reversed_results=False,
                 unavailable=False):
        self.winner = winner
        self.reason = reason
        self.reversed_results = reversed_results
        self.unavailable = unavailable
        self.done = True
        self.abort_called = False
        self.destroyed = False
        self.closed = False

    async def create_match(self, *args, **kwargs):
        return SimpleNamespace(
            session_id="fake-session",
            seed=42,
            players=[
                SimpleNamespace(player_id="Multi0", slot="Multi0", faction="england",
                                team=0, spawn_point=1, spawn_x=1, spawn_y=1),
                SimpleNamespace(player_id="Multi1", slot="Multi1", faction="ukraine",
                                team=0, spawn_point=2, spawn_x=2, spawn_y=2),
            ],
        )

    def _state(self):
        technical = self.reason in {
            "wall_timeout", "decision_limit", "observation_failed",
            "player_error", "submit_error", "advance_timeout",
        }
        return SimpleNamespace(
            tick=10,
            done=True,
            winner="" if technical or self.reason in {"draw", "tick_limit"} else self.winner,
            end_reason=self.reason,
            truncated=technical or self.reason == "tick_limit",
            technical_failure=technical,
            failure_reason=self.reason if technical else "",
        )

    async def get_match_state(self, *args, **kwargs):
        return self._state()

    async def get_observation(self, session_id, player_id, **kwargs):
        from openra_env.generated import rl_bridge_pb2 as pb

        state = self._state()
        if self.reversed_results:
            result = "lose" if player_id == "Multi0" else "win"
        elif state.technical_failure or state.truncated:
            result = ""
        elif state.end_reason == "draw":
            result = "draw"
        else:
            result = "win" if player_id == self.winner else "lose"
        return pb.MatchObservationResponse(
            tick=10,
            done=True,
            result=result,
            technical_failure=state.technical_failure,
            winner=state.winner,
            end_reason=state.end_reason,
            observation_unavailable=self.unavailable,
            observation_error="observation_failed" if self.unavailable else "",
            observation=pb.GameObservation(
                tick=10,
                done=True,
                result=result,
                unavailable=self.unavailable,
                unavailable_reason="observation_failed" if self.unavailable else "",
            ),
        )

    async def submit_actions(self, *args, **kwargs):
        from openra_env.generated import rl_bridge_pb2 as pb

        return pb.SubmitMatchActionsResponse(accepted=True, tick=0)

    async def get_receipts(self, *args, **kwargs):
        from openra_env.generated import rl_bridge_pb2 as pb

        return pb.GetMatchReceiptsResponse()

    async def abort_match(self, *args, **kwargs):
        self.abort_called = True

    async def destroy_match(self, *args, **kwargs):
        self.destroyed = True

    async def close(self):
        self.closed = True


def _run_terminal_both(tmp_path, client):
    from openra_env.multi_agent.sync_runner import SynchronousMatchRunner

    async def one(cls):
        runner = cls(MatchConfig(
            output_dir=str(tmp_path / cls.__name__),
            real_time=cls is MatchRunner,
            max_wall_time_s=2,
            players=[PlayerConfig("Multi0", kind="script"), PlayerConfig("Multi1", kind="script")],
        ))
        runner.client = client
        runner._make_policy = lambda cfg: _EmptyPolicy()
        runner._find_replay = lambda *args: None
        return await runner.run()

    return asyncio.run(one(MatchRunner)), asyncio.run(one(SynchronousMatchRunner))


@pytest.mark.parametrize("reason,unavailable,complete", [
    ("observation_failed", True, False),
    ("wall_timeout", False, True),
])
def test_both_runners_require_available_terminal_snapshots(
    tmp_path, reason, unavailable, complete
):
    real, sync = _run_terminal_both(
        tmp_path,
        _FinalClient(reason=reason, unavailable=unavailable),
    )
    assert real["snapshots_complete"] is complete
    assert sync["snapshots_complete"] is complete
    if complete:
        assert real["final_summary"]["Multi0"]["units"] == 0
        assert sync["final_summary"]["Multi0"]["units"] == 0
    else:
        assert any("observation_unavailable" in error for error in real["snapshot_errors"])
        assert any("observation_unavailable" in error for error in sync["snapshot_errors"])
        assert real["final_summary"]["Multi0"]["units"] is None
        assert sync["final_summary"]["Multi0"]["units"] is None


def test_both_runners_reject_reversed_win_lose(tmp_path):
    real, sync = _run_terminal_both(
        tmp_path,
        _FinalClient(reason="victory", winner="Multi0", reversed_results=True),
    )
    assert real["snapshots_complete"] is False
    assert sync["snapshots_complete"] is False
    assert real["result_semantics_valid"] is True  # state itself is coherent
    assert any("expected_win" in error or "expected_lose" in error
               for error in real["snapshot_errors"])
    assert any("expected_win" in error or "expected_lose" in error
               for error in sync["snapshot_errors"])


def _terminal_state(winner="", reason="victory", technical=False, truncated=False):
    return SimpleNamespace(
        tick=10, done=True, winner=winner, end_reason=reason,
        technical_failure=technical, truncated=truncated, failure_reason="",
    )


def _obs_for(pid, result, *, available=True, observation_result=None):
    return {
        "done": True, "observation_done": True, "wrapper_tick": 10,
        "observation_tick": 10, "technical_failure": False,
        "result": result,
        "observation_result": result if observation_result is None else observation_result,
        "unavailable": not available,
        "observation_unavailable": not available,
        "observation_error": "" if available else "observation_failed",
    }


def test_result_matrix_rejects_all_inconsistent_outcomes():
    from openra_env.multi_agent.validation import observation_errors

    roster = ["Multi0", "Multi1"]
    victory = _terminal_state(winner="Multi0", reason="victory")
    assert observation_errors(
        victory, roster,
        {"Multi0": _obs_for("Multi0", "win"), "Multi1": _obs_for("Multi1", "lose")},
    ) == []
    for results in [("win", "win"), ("lose", "lose"), ("draw", "draw"), ("", "")]:
        errors = observation_errors(
            victory, roster,
            {"Multi0": _obs_for("Multi0", results[0]), "Multi1": _obs_for("Multi1", results[1])},
        )
        assert errors, results

    draw = _terminal_state(winner="", reason="draw")
    assert observation_errors(
        draw, roster,
        {"Multi0": _obs_for("Multi0", "draw"), "Multi1": _obs_for("Multi1", "draw")},
    ) == []
    assert observation_errors(
        draw, roster,
        {"Multi0": _obs_for("Multi0", "win"), "Multi1": _obs_for("Multi1", "lose")},
    )
    unknown = _terminal_state(winner="Multi3", reason="victory")
    assert any("winner_not_in_roster" in error for error in observation_errors(
        unknown, roster,
        {"Multi0": _obs_for("Multi0", "win"), "Multi1": _obs_for("Multi1", "lose")},
    ))


def test_result_validation_rejects_non_truncated_tick_limit():
    from openra_env.multi_agent.validation import observation_errors, state_errors

    roster = ["Multi0", "Multi1"]
    state = _terminal_state(winner="Multi0", reason="tick_limit")
    observations = {
        "Multi0": _obs_for("Multi0", "win"),
        "Multi1": _obs_for("Multi1", "win"),
    }
    assert "tick_limit_not_truncated" in state_errors(state, roster)
    errors = observation_errors(state, roster, observations)
    assert "tick_limit_not_truncated" in errors


def test_result_validation_rejects_inner_outer_result_mismatch():
    from openra_env.multi_agent.validation import observation_errors

    roster = ["Multi0", "Multi1"]
    state = _terminal_state(winner="Multi0", reason="victory")
    observations = {
        "Multi0": _obs_for("Multi0", "win", observation_result="lose"),
        "Multi1": _obs_for("Multi1", "lose"),
    }
    errors = observation_errors(state, roster, observations)
    assert "Multi0:wrapper_observation_result_mismatch:win!=lose" in errors
    assert "Multi0:observation_result_lose_expected_win" in errors


def test_result_validation_rejects_inner_result_on_technical_exit():
    from openra_env.multi_agent.validation import observation_errors

    roster = ["Multi0", "Multi1"]
    state = _terminal_state(reason="wall_timeout", technical=True, truncated=True)
    observations = {
        "Multi0": _obs_for("Multi0", "", observation_result="win"),
        "Multi1": _obs_for("Multi1", ""),
    }
    errors = observation_errors(state, roster, observations)
    assert "Multi0:technical_or_truncated_observation_result:win" in errors


def test_result_validation_rejects_missing_inner_result_field():
    from openra_env.multi_agent.validation import observation_errors

    roster = ["Multi0", "Multi1"]
    state = _terminal_state(winner="Multi0", reason="victory")
    observations = {
        "Multi0": _obs_for("Multi0", "win"),
        "Multi1": _obs_for("Multi1", "lose"),
    }
    observations["Multi0"].pop("observation_result")
    errors = observation_errors(state, roster, observations)
    assert "Multi0:observation_result_<empty>_expected_win" in errors


def _checkpoint_record(tick: int, version: str = "m6-state-v1") -> dict:
    return {
        "tick": tick,
        "sha256": f"{tick:064x}",
        "canonical_version": version,
        "source": "live",
        "reason": "opening" if tick <= 10 else "periodic",
    }


def test_checkpoint_manifest_rejects_empty_subset_and_wrong_version(tmp_path):
    from openra_env.multi_agent.replay import load_checkpoint_manifest

    path = tmp_path / "checkpoints.jsonl"
    path.write_text("")
    assert not load_checkpoint_manifest(
        path, expected_terminal_tick=25, require_declared=False
    )["ok"]

    path.write_text(
        "\n".join(
            json.dumps(record)
            for record in [
                _checkpoint_record(5),
                _checkpoint_record(25, version="wrong-version"),
            ]
        )
        + "\n"
    )
    result = load_checkpoint_manifest(
        path,
        expected_terminal_tick=25,
        declared_count=2,
        declared_ticks=[5, 25],
        contract_version="m6-checkpoints-v2",
    )
    assert not result["ok"]
    assert any("canonical_version" in error for error in result["errors"])
    assert result["count"] == 2


def test_checkpoint_manifest_rejects_missing_declared_rows_and_terminal(tmp_path):
    from openra_env.multi_agent.replay import load_checkpoint_manifest

    path = tmp_path / "checkpoints.jsonl"
    path.write_text(json.dumps(_checkpoint_record(25)) + "\n")
    result = load_checkpoint_manifest(
        path,
        expected_terminal_tick=25,
        declared_count=5,
        declared_ticks=[5, 10, 15, 20, 25],
        contract_version="m6-checkpoints-v2",
    )
    assert not result["ok"]
    assert "declared_count_5_actual_1" in result["errors"]
    assert "declared_ticks_mismatch" in result["errors"]
    assert "opening_checkpoint_missing:first_tick=25" in result["errors"]


def test_checkpoint_manifest_accepts_complete_v2_and_legacy_contracts(tmp_path):
    from openra_env.multi_agent.replay import load_checkpoint_manifest

    path = tmp_path / "checkpoints.jsonl"
    path.write_text(
        "\n".join(json.dumps(_checkpoint_record(tick)) for tick in [0, 5, 25]) + "\n"
    )
    v2 = load_checkpoint_manifest(
        path,
        expected_terminal_tick=25,
        declared_count=3,
        declared_ticks=[0, 5, 25],
        contract_version="m6-checkpoints-v2",
    )
    assert v2["ok"], v2["errors"]
    legacy = load_checkpoint_manifest(
        path,
        expected_terminal_tick=25,
        declared_count=3,
        declared_ticks=[0, 5, 25],
        contract_version="",
    )
    assert legacy["ok"], legacy["errors"]
    assert legacy["coverage"] == "legacy_unversioned"


def test_verify_replay_overwrites_stale_sidecar_when_replay_is_missing(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "match.json").write_text(
        json.dumps(
            {
                "tick": 25,
                "checkpoint_count": 1,
                "checkpoint_ticks": [25],
                "engine_build": {},
                "provenance": {},
            }
        )
    )
    (run_dir / "checkpoints.jsonl").write_text(json.dumps(_checkpoint_record(25)) + "\n")
    (run_dir / "replay_verification.json").write_text(
        json.dumps({"replay_state_equivalent": True, "checkpoint_count": 5})
    )
    proc = subprocess.run(
        [sys.executable, "scripts/verify_replay.py", str(run_dir)],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=30,
    )
    sidecar = json.loads((run_dir / "replay_verification.json").read_text())
    assert proc.returncode == 1
    assert sidecar["verification_status"] == "fail"
    assert sidecar["replay_state_equivalent"] is None
    assert sidecar["verification_version"] == "m6-replay-verification-v2"
    assert "replay_missing" in sidecar["errors"]


def test_both_runners_reject_missing_receipt_for_accepted_commands(tmp_path):
    from openra_env.generated import rl_bridge_pb2 as pb
    from openra_env.multi_agent.sync_runner import SynchronousMatchRunner

    ack = pb.SubmitMatchActionsResponse(
        accepted=True, tick=0,
        results=[pb.CommandResult(index=0, accepted=True)],
    )

    async def probe(cls):
        runner = cls(MatchConfig(
            output_dir=str(tmp_path / cls.__name__), real_time=cls is MatchRunner,
            players=[PlayerConfig("Multi0", kind="script"), PlayerConfig("Multi1", kind="script")],
        ))
        runner.run_dir = tmp_path / cls.__name__
        (runner.run_dir / "players").mkdir(parents=True, exist_ok=True)
        runner.match = {"players": [{"player_id": "Multi0"}, {"player_id": "Multi1"}]}
        runner.client = _FinalClient()
        runner._record_accepted_request("Multi0", "accepted-command", ack, [{"action": "deploy"}])
        ok = await runner._collect_receipts("fake")
        return ok, list(runner._receipt_errors)

    for cls in (MatchRunner, SynchronousMatchRunner):
        ok, errors = asyncio.run(probe(cls))
        assert ok is False
        assert any("missing_receipt:accepted-command" in error for error in errors)


class _SyncStepClient:
    def __init__(self, *, hang_policy=False):
        self.done = False
        self.aborted = False
        self.destroyed = False
        self.closed = False
        self.hang_policy = hang_policy
        self.submissions = []

    async def create_match(self, *args, **kwargs):
        return SimpleNamespace(
            session_id="sync-fake", seed=7,
            players=[
                SimpleNamespace(player_id="Multi0", slot="Multi0", faction="england",
                                team=0, spawn_point=1, spawn_x=1, spawn_y=1),
                SimpleNamespace(player_id="Multi1", slot="Multi1", faction="ukraine",
                                team=0, spawn_point=2, spawn_x=2, spawn_y=2),
            ],
        )

    async def get_match_state(self, *args, **kwargs):
        technical = self.aborted
        tick = 5 if self.done else 0
        return SimpleNamespace(
            tick=tick, done=self.done or self.aborted,
            winner="", end_reason="wall_timeout" if technical else "tick_limit",
            truncated=True, technical_failure=technical,
            failure_reason="wall_timeout" if technical else "",
        )

    async def get_observation(self, session_id, player_id, **kwargs):
        from openra_env.generated import rl_bridge_pb2 as pb

        final = self.done or self.aborted
        tick = 5 if self.done else 0
        return pb.MatchObservationResponse(
            tick=tick, done=final, result="",
            technical_failure=self.aborted,
            observation=pb.GameObservation(tick=tick, done=final),
        )

    async def submit_actions(self, session_id, player_id, commands, request_id, **kwargs):
        from openra_env.generated import rl_bridge_pb2 as pb

        accepted = not commands
        self.submissions.append({
            "player_id": player_id, "commands": commands, "request_id": request_id,
            "accepted": accepted,
        })
        return pb.SubmitMatchActionsResponse(
            accepted=accepted, reason="queued" if accepted else "invalid_command", tick=0,
            results=[],
        )

    async def advance_match(self, *args, **kwargs):
        from openra_env.generated import rl_bridge_pb2 as pb

        self.done = True
        return pb.AdvanceMatchResponse(
            accepted=True, reason="advanced", tick=5, done=True,
            observations=[
                await self.get_observation("sync-fake", pid) for pid in ("Multi0", "Multi1")
            ],
        )

    async def get_receipts(self, *args, **kwargs):
        from openra_env.generated import rl_bridge_pb2 as pb

        return pb.GetMatchReceiptsResponse()

    async def abort_match(self, *args, **kwargs):
        self.aborted = True

    async def destroy_match(self, *args, **kwargs):
        self.destroyed = True

    async def close(self):
        self.closed = True


class _HonestPolicy:
    name = "honest"

    async def decide(self, obs):
        return [{"action": "deploy", "actor_id": 7}]


class _HungPolicy:
    name = "hung"

    async def decide(self, obs):
        await asyncio.Event().wait()


def test_sync_fallback_logs_actual_accepted_noop_identity(tmp_path):
    from openra_env.multi_agent.sync_runner import SynchronousMatchRunner

    async def scenario():
        client = _SyncStepClient()
        runner = SynchronousMatchRunner(MatchConfig(
            output_dir=str(tmp_path), real_time=False, max_wall_time_s=3,
            players=[PlayerConfig("Multi0", kind="script"), PlayerConfig("Multi1", kind="script")],
        ))
        runner.client = client
        runner._make_policy = lambda cfg: _HonestPolicy()
        runner._find_replay = lambda *args: None
        result = await runner.run()
        return client, runner, result

    client, runner, result = asyncio.run(scenario())
    assert result["snapshots_complete"] is True
    rows = [
        json.loads(line)
        for path in (runner.run_dir / "players").glob("*.steps.jsonl")
        for line in path.read_text().splitlines()
    ]
    assert rows and all(row["fallback_used"] for row in rows)
    for row in rows:
        assert row["request_id"].endswith("-noop")
        assert row["accepted_request_id"] == row["request_id"]
        assert row["commands"] == []
        assert row["proposed_commands"]
    assert any(
        submission["request_id"].endswith("-noop") and submission["accepted"]
        for submission in client.submissions
    )


def test_sync_policy_that_ignores_first_cancel_is_bounded():
    from openra_env.generated import rl_bridge_pb2 as pb
    from openra_env.multi_agent.sync_runner import SynchronousMatchRunner

    class ResistantPolicy:
        def __init__(self):
            self.cancelled = asyncio.Event()
            self.release = asyncio.Event()

        async def decide(self, observation):
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                self.cancelled.set()
                await self.release.wait()
            return []

    async def scenario():
        runner = SynchronousMatchRunner(
            MatchConfig(real_time=False, cancel_grace_s=0.05)
        )
        runner._write_event = lambda *args, **kwargs: None
        policies = {pid: ResistantPolicy() for pid in ("Multi0", "Multi1")}
        assignments = [(None, SimpleNamespace(player_id=pid)) for pid in policies]
        observations = {
            pid: pb.MatchObservationResponse(
                tick=0, observation=pb.GameObservation(tick=0)
            )
            for pid in policies
        }
        task = asyncio.create_task(
            runner._decide_round(
                "isolated", assignments, policies, observations, 0, 0.01
            )
        )
        result = await asyncio.wait_for(task, timeout=1.0)
        assert result == "policy_cleanup_timeout"
        assert all(policy.cancelled.is_set() for policy in policies.values())
        for policy in policies.values():
            policy.release.set()
        await asyncio.sleep(0)

    asyncio.run(scenario())


def test_sync_policy_failure_cancels_peer_without_consuming_full_budget():
    from openra_env.generated import rl_bridge_pb2 as pb
    from openra_env.multi_agent.sync_runner import SynchronousMatchRunner

    class FailingPolicy:
        async def decide(self, observation):
            raise RuntimeError("injected failure")

    class PeerPolicy:
        def __init__(self):
            self.cancelled = asyncio.Event()

        async def decide(self, observation):
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                self.cancelled.set()

    async def scenario():
        runner = SynchronousMatchRunner(
            MatchConfig(real_time=False, cancel_grace_s=0.05)
        )
        runner._write_event = lambda *args, **kwargs: None
        peer = PeerPolicy()
        policies = {"Multi0": FailingPolicy(), "Multi1": peer}
        assignments = [(None, SimpleNamespace(player_id=pid)) for pid in policies]
        observations = {
            pid: pb.MatchObservationResponse(
                tick=0, observation=pb.GameObservation(tick=0)
            )
            for pid in policies
        }
        started = asyncio.get_running_loop().time()
        result = await asyncio.wait_for(
            runner._decide_round(
                "isolated", assignments, policies, observations, 0, 5.0
            ),
            timeout=1.0,
        )
        assert result == "policy_error"
        assert peer.cancelled.is_set()
        assert asyncio.get_running_loop().time() - started < 1.0

    asyncio.run(scenario())


def test_sync_stalled_policy_is_bounded_and_aborted(tmp_path):
    from openra_env.multi_agent.sync_runner import SynchronousMatchRunner

    async def scenario():
        client = _SyncStepClient(hang_policy=True)
        runner = SynchronousMatchRunner(MatchConfig(
            output_dir=str(tmp_path), real_time=False, max_wall_time_s=1,
            players=[PlayerConfig("Multi0", kind="script"), PlayerConfig("Multi1", kind="script")],
        ))
        runner.client = client
        runner._make_policy = lambda cfg: _HungPolicy()
        runner._find_replay = lambda *args: None
        return await asyncio.wait_for(runner.run(), timeout=3.0), client

    result, client = asyncio.run(scenario())
    assert client.aborted is True
    assert result["technical_failure"] is True
    assert result["end_reason"] == "wall_timeout"
    assert result["snapshots_complete"] is True


def test_llm_failure_is_technical_by_default_and_noop_is_explicit():
    from openra_env.multi_agent.llm import LLMPolicyError

    async def failed(_messages):
        return None

    async def scenario(settings):
        policy = LLMPolicy("Multi0", "Qwen", settings)
        policy._complete = failed
        try:
            return await policy.decide(_obs())
        finally:
            await policy.close()

    with pytest.raises(LLMPolicyError):
        asyncio.run(scenario(LLMSettings()))
    policy_result = asyncio.run(scenario(LLMSettings(on_failure="noop")))
    assert policy_result == []
    with pytest.raises(ValueError, match="on_failure"):
        LLMSettings(on_failure="ignore")


def test_real_time_runner_aborts_on_policy_failure(tmp_path):
    class FailingPolicy:
        name = "failing"

        async def decide(self, obs):
            raise RuntimeError("injected policy failure")

    class NotDoneClient(_FinalClient):
        def __init__(self):
            super().__init__()
            self.done = False
            self.aborted = False

        async def get_match_state(self, *args, **kwargs):
            if self.aborted:
                self.reason = "player_error"
                return self._state()
            return SimpleNamespace(
                tick=0, done=False, winner="", end_reason="", truncated=False,
                technical_failure=False, failure_reason="",
            )

        async def get_observation(self, session_id, player_id, **kwargs):
            if not self.aborted:
                from openra_env.generated import rl_bridge_pb2 as pb

                return pb.MatchObservationResponse(
                    tick=0, done=False,
                    observation=pb.GameObservation(tick=0, done=False),
                )
            return await super().get_observation(session_id, player_id, **kwargs)

        async def abort_match(self, *args, **kwargs):
            self.aborted = True

    async def scenario():
        client = NotDoneClient()
        runner = MatchRunner(MatchConfig(
            output_dir=str(tmp_path), real_time=True, max_wall_time_s=5,
            players=[PlayerConfig("Multi0", kind="script"), PlayerConfig("Multi1", kind="script")],
        ))
        runner.client = client
        runner._make_policy = lambda cfg: FailingPolicy()
        runner._find_replay = lambda *args: None
        return await asyncio.wait_for(runner.run(), timeout=4), client

    result, client = asyncio.run(scenario())
    assert client.aborted is True
    assert result["technical_failure"] is True
    assert result["end_reason"] == "player_error"
    assert result["artifacts_complete"] is False


def test_sync_decisions_run_concurrently_on_same_tick(tmp_path):
    from openra_env.generated import rl_bridge_pb2 as pb
    from openra_env.multi_agent.sync_runner import SynchronousMatchRunner

    started = 0
    ready = asyncio.Event()

    class BarrierPolicy:
        name = "barrier"

        async def decide(self, obs):
            nonlocal started
            started += 1
            if started == 2:
                ready.set()
            await asyncio.wait_for(ready.wait(), timeout=1.0)
            return []

    async def scenario():
        runner = SynchronousMatchRunner(MatchConfig(
            output_dir=str(tmp_path), real_time=False,
            players=[PlayerConfig("Multi0", kind="script"), PlayerConfig("Multi1", kind="script")],
        ))
        runner.reveal_spawns = True
        assignments = [
            (PlayerConfig("Multi0"), SimpleNamespace(player_id="Multi0")),
            (PlayerConfig("Multi1"), SimpleNamespace(player_id="Multi1")),
        ]
        policies = {"Multi0": BarrierPolicy(), "Multi1": BarrierPolicy()}
        observations = {
            pid: pb.MatchObservationResponse(
                tick=20, observation=pb.GameObservation(tick=20),
                players=[
                    pb.MatchPlayerInfo(player_id="Multi0", spawn_x=1, spawn_y=2),
                    pb.MatchPlayerInfo(player_id="Multi1", spawn_x=3, spawn_y=4),
                ],
            )
            for pid in ("Multi0", "Multi1")
        }
        failure = await runner._decide_round(
            "fake", assignments, policies, observations, tick=20, remaining_s=2.0
        )
        return failure, started, runner._pending_commands

    failure, started, pending = asyncio.run(scenario())
    assert failure is None
    assert started == 2
    assert set(pending) == {"Multi0", "Multi1"}


def test_sync_advance_timeout_retries_same_request_id(tmp_path):
    from openra_env.multi_agent.sync_runner import SynchronousMatchRunner

    class RetryClient(_SyncStepClient):
        def __init__(self):
            super().__init__()
            self.advance_calls = 0

        async def advance_match(self, *args, **kwargs):
            self.advance_calls += 1
            if self.advance_calls == 1:
                raise TimeoutError("injected first response loss")
            return await super().advance_match(*args, **kwargs)

    async def scenario():
        client = RetryClient()
        runner = SynchronousMatchRunner(MatchConfig(
            output_dir=str(tmp_path), real_time=False, max_wall_time_s=3,
            players=[PlayerConfig("Multi0", kind="script"), PlayerConfig("Multi1", kind="script")],
        ))
        runner.client = client
        runner._make_policy = lambda cfg: _EmptyPolicy()
        runner._find_replay = lambda *args: None
        result = await runner.run()
        return result, client, runner

    result, client, runner = asyncio.run(scenario())
    assert client.advance_calls == 2
    assert result["done"] is True
    errors = [
        json.loads(line)
        for line in (runner.run_dir / "events.jsonl").read_text().splitlines()
    ]
    assert any(row["event"] == "advance_error" for row in errors)


def test_script_surrender_tick_is_explicit_and_one_shot():
    policy = ScriptPolicy(surrender_at_tick=20)
    obs = _obs(tick=19)
    assert not any(
        c.get("action") == "surrender" for c in asyncio.run(policy.decide(obs))
    )
    obs["tick"] = 20
    assert asyncio.run(policy.decide(obs)) == [{"action": "surrender"}]
    obs["tick"] = 30
    assert not any(c.get("action") == "surrender" for c in asyncio.run(policy.decide(obs)))


def test_demo_attack_nudge_is_audited_as_injected():
    policy = LLMPolicy(
        "Multi0", "Qwen", LLMSettings(profile="demo", attack_nudge=True)
    )
    obs = _obs(
        tick=400,
        units=[
            {"actor_id": i, "type": "e1", "cell_x": 10 + i, "cell_y": 20,
             "can_attack": True}
            for i in range(1, 7)
        ],
        buildings=[{"actor_id": 99, "type": "fact", "cell_x": 12, "cell_y": 20}],
        visible_enemies=[],
        enemy_base_estimate={"x": 40, "y": 30},
    )

    async def empty(_messages):
        return '{"commands":[]}'

    async def scenario():
        policy._complete = empty
        commands = await policy.decide(obs)
        await policy.close()
        return commands

    commands = asyncio.run(scenario())
    assert len(commands) == 6
    assert all(c["action"] == "attack_move" for c in commands)
    assert policy.last_trace["injected_commands"] == 6
    assert len(policy.last_trace["injected_command_list"]) == 6
