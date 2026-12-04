"""Synchronous two-agent match runner (the AdvanceMatch baseline)."""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import time
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openra_env.server.bridge_client import observation_to_dict

from .client import MatchClient
from .config import MatchConfig, PlayerConfig
from .llm import LLMPolicy
from .replay import CHECKPOINT_CONTRACT_VERSION, validate_replay, validate_replay_result
from .runner import MatchRunner, _git_provenance, _observation_summary, _summary
from .scripted import ScriptPolicy
from .task_cleanup import cancel_tasks_bounded, close_policy_bounded
from .validation import observation_errors, state_semantics_valid

logger = logging.getLogger(__name__)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class SynchronousMatchRunner:
    """Run a barrier-synchronized two-agent match."""

    def __init__(self, config: MatchConfig):
        self.config = config
        self.client = MatchClient(config.address)
        self.run_dir: Path | None = None
        self.match: dict[str, Any] = {}
        self.steps: dict[str, int] = {}
        self._final_obs: dict[str, dict[str, Any]] = {}
        self._step_files: dict[str, Any] = {}
        self._snapshot_errors: list[str] = []
        self._receipt_errors: list[str] = []
        self._accepted_requests: dict[str, dict[str, list[int]]] = {}
        self._checkpoints: dict[int, dict[str, Any]] = {}
        self._checkpoint_error: str | None = None
        self._destroyed = False

    async def run(self) -> dict[str, Any]:
        cfg = self.config
        if cfg.bots.count(":rl-agent") < 2:
            raise ValueError("synchronous match requires two rl-agent slots in bots")
        if cfg.real_time:
            raise ValueError("SynchronousMatchRunner requires real_time=false")

        self.run_dir = cfg.output_path / f"{_utc_now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "players").mkdir(exist_ok=True)

        started = _utc_now()
        self.match = {
            "run_dir": str(self.run_dir),
            "map": cfg.map_name,
            "requested_seed": cfg.seed,
            "started_utc": started.isoformat(),
            "real_time": False,
            "advance_ticks": cfg.advance_ticks,
            "max_ticks": cfg.max_ticks,
            "fair_observation": cfg.fair_observation,
            "reveal_spawns": cfg.reveal_spawns,
            "players": [],
            "artifacts_complete": False,
            "provenance": _git_provenance(),
        }
        (self.run_dir / "config.json").write_text(
            json.dumps(asdict(cfg), indent=2, default=str), encoding="utf-8"
        )

        session_id: str | None = None
        policies: dict[str, Any] = {}
        error: str | None = None
        final_state = None

        try:
            response = await self.client.create_match(
                cfg.map_name,
                cfg.bots,
                cfg.seed,
                real_time=False,
                ticks_per_second=cfg.ticks_per_second,
                observation_interval=cfg.observation_interval,
                max_ticks=cfg.max_ticks,
                fair_observation=cfg.fair_observation,
                reveal_spawns=cfg.reveal_spawns,
                player_ids=[p.player_id for p in cfg.players],
            )
            session_id = response.session_id
            assignments = self._assign_players(list(response.players))
            self.match.update(
                {
                    "session_id": session_id,
                    "seed": int(response.seed),
                    "engine_build": {
                        "version": getattr(response, "engine_version", ""),
                        "assembly_sha256": getattr(response, "engine_assembly_sha256", ""),
                        "assembly_mvid": getattr(response, "engine_mvid", ""),
                        "assembly_path": getattr(response, "engine_assembly_path", ""),
                        "assembly_stable": bool(getattr(response, "engine_assembly_stable", False)),
                        "assembly_sha256_current": getattr(
                            response, "engine_assembly_sha256_current", ""
                        ),
                        "map_sha256": getattr(response, "map_sha256", ""),
                        "map_source": getattr(response, "map_source", ""),
                    },
                    "engine_players": [
                        {
                            "player_id": p.player_id,
                            "slot": p.slot,
                            "faction": p.faction,
                            "team": p.team,
                            "spawn_point": p.spawn_point,
                            "spawn_x": p.spawn_x,
                            "spawn_y": p.spawn_y,
                        }
                        for p in response.players
                    ],
                }
            )
            self._write_event("match_start", {"session_id": session_id, "seed": int(response.seed)})

            obs_by_player: dict[str, Any] = {}
            for player_cfg, engine_player in assignments:
                policy = self._make_policy(player_cfg)
                policies[engine_player.player_id] = policy
                self.match["players"].append(
                    {
                        "player_id": engine_player.player_id,
                        "slot": engine_player.slot,
                        "name": player_cfg.name or policy.name,
                        "kind": player_cfg.kind,
                        "model": player_cfg.llm.model if player_cfg.kind == "llm" else None,
                        "profile": player_cfg.llm.profile if player_cfg.kind == "llm" else None,
                        "faction": engine_player.faction,
                        "spawn_point": engine_player.spawn_point,
                        "spawn_x": engine_player.spawn_x,
                        "spawn_y": engine_player.spawn_y,
                    }
                )
                path = self.run_dir / "players" / f"{engine_player.player_id}.steps.jsonl"
                self._step_files[engine_player.player_id] = path.open("w", encoding="utf-8")
                self.steps[engine_player.player_id] = 0
                obs_by_player[engine_player.player_id] = await self.client.get_observation(
                    session_id, engine_player.player_id, known_tick=-1, timeout_ms=2000
                )

            await self._capture_checkpoint(session_id, "opening")
            deadline = time.monotonic() + max(1, cfg.max_wall_time_s)
            abort_reason: str | None = None
            while True:
                state = await self.client.get_match_state(session_id, timeout_s=10)
                final_state = state
                if state.done:
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    abort_reason = "wall_timeout"
                    break
                if cfg.max_decisions and any(
                    self.steps[player["player_id"]] >= cfg.max_decisions
                    for player in self.match["players"]
                ):
                    abort_reason = "decision_limit"
                    break

                tick = int(state.tick)
                for player in self.match["players"]:
                    pid = player["player_id"]
                    if int(obs_by_player[pid].tick) != tick:
                        obs_by_player[pid] = await self.client.get_observation(
                            session_id, pid, known_tick=-1, timeout_ms=2000
                        )

                # Freeze every player's opening observation, then decide
                # concurrently. A slow policy cannot consume the other
                # player's decision budget.
                decision_failure = await self._decide_round(
                    session_id, assignments, policies, obs_by_player, tick, remaining
                )
                if decision_failure is not None:
                    abort_reason = decision_failure
                    break

                step_request = f"sync-{session_id[:8]}-{tick}"
                for player_cfg, engine_player in assignments:
                    pid = engine_player.player_id
                    obs_resp = obs_by_player[pid]
                    obs = observation_to_dict(obs_resp.observation)
                    obs["player_id"] = pid
                    enemy = next((p for p in obs_resp.players if p.player_id != pid), None)
                    if cfg.reveal_spawns and enemy is not None and (enemy.spawn_x or enemy.spawn_y):
                        obs["enemy_base_estimate"] = {"x": enemy.spawn_x, "y": enemy.spawn_y}
                    commands = self._pending_commands[pid]
                    latency = self._pending_latencies[pid]
                    request_id = f"{pid}-{tick}-{self.steps[pid]}-{uuid.uuid4().hex[:8]}"
                    try:
                        proposed_ack = await self.client.submit_actions(
                            session_id,
                            pid,
                            commands,
                            request_id,
                            expected_tick=tick,
                            timeout_s=max(0.1, min(30.0, deadline - time.monotonic())),
                        )
                    except Exception as exc:
                        self.match["submit_error"] = f"{pid}:{type(exc).__name__}: {exc}"
                        self._write_event("submit_error", {"player_id": pid,
                            "request_id": request_id, "error": self.match["submit_error"]})
                        abort_reason = "submit_error"
                        break
                    attempted_id = request_id
                    attempted_commands = commands
                    accepted_id = request_id if proposed_ack.accepted else ""
                    ack = proposed_ack
                    if not proposed_ack.accepted:
                        self._write_event(
                            "decision_rejected",
                            {"player_id": pid, "tick": tick, "reason": proposed_ack.reason},
                        )
                        # A synchronous barrier still needs a decision from this
                        # player. Record the actual fallback identity rather than
                        # pretending the rejected proposal was accepted.
                        attempted_id = f"{request_id}-noop"
                        attempted_commands = []
                        try:
                            ack = await self.client.submit_actions(
                                session_id,
                                pid,
                                [],
                                attempted_id,
                                expected_tick=tick,
                                timeout_s=max(0.1, min(30.0, deadline - time.monotonic())),
                            )
                        except Exception as exc:
                            self.match["submit_error"] = (
                                f"{pid}:{type(exc).__name__}: {exc}"
                            )
                            self._write_event("submit_error", {"player_id": pid,
                                "request_id": attempted_id,
                                "error": self.match["submit_error"]})
                            abort_reason = "submit_error"
                            break
                        if ack.accepted:
                            accepted_id = attempted_id
                        else:
                            abort_reason = "submit_failed"
                            break
                    self.steps[pid] += 1
                    if ack.accepted and attempted_commands:
                        self._record_accepted_request(
                            pid, attempted_id, ack, attempted_commands
                        )
                    trace = getattr(policies[pid], "last_trace", {}) or {}
                    step = {
                        "player_id": pid,
                        "decision": self.steps[pid],
                        "proposed_request_id": request_id,
                        "proposed_commands": commands,
                        "proposed_ack": {
                            "accepted": bool(proposed_ack.accepted),
                            "reason": proposed_ack.reason,
                            "tick": int(proposed_ack.tick),
                        },
                        "attempted_request_id": attempted_id,
                        "accepted_request_id": accepted_id,
                        "request_id": attempted_id,
                        "obs_tick": tick,
                        "decide_s": round(latency, 3),
                        "accepted": bool(ack.accepted),
                        "reason": ack.reason,
                        "commands": attempted_commands,
                        "fallback_used": attempted_id != request_id,
                        "policy": trace,
                        "results": [
                            {"index": r.index, "accepted": r.accepted, "reason": r.reason}
                            for r in ack.results
                        ],
                        "obs_summary": _summary(obs),
                    }
                    self._step_files[pid].write(json.dumps(step, default=str) + "\n")
                    self._step_files[pid].flush()
                    self._write_event(
                        "decision",
                        {
                            "player_id": pid,
                            "obs_tick": tick,
                            "commands": len(attempted_commands),
                            "proposed_request_id": request_id,
                            "accepted_request_id": accepted_id,
                            "accepted": bool(ack.accepted),
                            "reason": ack.reason,
                            "fallback_used": attempted_id != request_id,
                            "profile": trace.get("profile"),
                            "injected_commands": trace.get("injected_commands", 0),
                        },
                    )
                if abort_reason is not None:
                    break

                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    abort_reason = "wall_timeout"
                    break
                advance = None
                for attempt in range(2):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    try:
                        advance = await self.client.advance_match(
                            session_id,
                            step_request,
                            cfg.advance_ticks,
                            expected_tick=tick,
                            timeout_s=max(0.1, min(120.0, remaining)),
                        )
                        break
                    except Exception as exc:
                        self.match["advance_error"] = f"{type(exc).__name__}: {exc}"
                        self._write_event(
                            "advance_error",
                            {"tick": tick, "attempt": attempt + 1,
                             "error": self.match["advance_error"]},
                        )
                        # The engine caches a started step by request ID. A
                        # second identical call can retrieve the outcome but
                        # can never execute the step twice.
                        if attempt == 0 and time.monotonic() < deadline - 0.5:
                            await asyncio.sleep(0.05)
                            continue
                        break
                if advance is None:
                    abort_reason = "advance_timeout"
                    break
                if not advance.accepted:
                    if advance.reason == "match_done":
                        break
                    if advance.reason in {"request_cache_full", "stale_tick", "barrier_not_ready"}:
                        raise RuntimeError(f"AdvanceMatch rejected: {advance.reason}")
                    raise RuntimeError(f"AdvanceMatch rejected: {advance.reason}")
                for observation in advance.observations:
                    obs_by_player[observation.player_id] = observation
                if int(advance.tick) > 0:
                    await self._capture_checkpoint(session_id, "advance")
                self._write_event(
                    "advance",
                    {
                        "tick": int(advance.tick),
                        "done": bool(advance.done),
                        "reason": advance.reason,
                    },
                )
                if advance.done:
                    final_state = await self.client.get_match_state(session_id, timeout_s=10)
                    break

            if abort_reason is not None:
                self._write_event("abort_requested", {"reason": abort_reason})
                try:
                    abort_resp = await self.client.abort_match(session_id, abort_reason)
                    self.match["abort_requested"] = bool(
                        getattr(abort_resp, "requested", True)
                    )
                    self.match["abort_stopped"] = bool(getattr(abort_resp, "stopped", False))
                    self._write_event("abort_result", {
                        "requested": self.match["abort_requested"],
                        "stopped": self.match["abort_stopped"],
                    })
                except Exception as exc:
                    self.match["abort_error"] = str(exc)

            if final_state is None or not final_state.done:
                final_state = await self._wait_for_terminal_state(session_id)
            if final_state is None or not final_state.done:
                raise RuntimeError("Synchronous match did not reach a confirmed terminal state")

            await self._capture_checkpoint(session_id, "final")
            snapshots_ok = await self._collect_final_observations(session_id, final_state)
            receipts_ok = await self._collect_receipts(session_id)
            self.match.update(
                {
                    "done": bool(final_state.done),
                    "tick": int(final_state.tick),
                    "winner": str(final_state.winner),
                    "end_reason": str(final_state.end_reason),
                    "truncated": bool(final_state.truncated),
                    "technical_failure": bool(final_state.technical_failure),
                    "failure_reason": str(final_state.failure_reason),
                    "ended_utc": _utc_now().isoformat(),
                    "abort_reason": abort_reason,
                    "steps": dict(self.steps),
                    "final_summary": dict(self._final_obs),
                    "final_snapshot_tick": int(final_state.tick),
                    "snapshots_complete": bool(snapshots_ok),
                    "receipts_complete": bool(receipts_ok),
                    "snapshot_errors": list(self._snapshot_errors),
                    "receipt_errors": list(self._receipt_errors),
                    "result_semantics_valid": self._result_semantics_valid(
                        final_state, [p["player_id"] for p in self.match.get("players", [])]
                    ),
                }
            )

            self._write_checkpoint_status()
            await self.client.destroy_match(session_id)
            self._destroyed = True
            replay_present = False
            replay_structural = False
            replay = MatchRunner._find_replay(session_id, started.timestamp())
            if replay is not None:
                dest = self.run_dir / "game.orarep"
                try:
                    shutil.copy2(replay, dest)
                    self.match["replay"] = str(dest)
                    replay_present = True
                    expected = int(final_state.tick) if int(final_state.tick) > 0 else None
                    validation = validate_replay(dest, expected)
                    self.match["replay_validation"] = validation
                    replay_structural = validate_replay_result(validation, expected)
                except Exception as exc:
                    self.match["replay_error"] = str(exc)
            if not replay_present:
                self.match["replay_missing"] = True
            self.match["replay_present"] = replay_present
            self.match["replay_structural"] = replay_structural
            self.match["replay_validated"] = bool(replay_present and replay_structural)
            self.match["artifacts_complete"] = bool(
                snapshots_ok
                and receipts_ok
                and replay_present
                and replay_structural
                and self.match["result_semantics_valid"]
            )
            self._write_event("match_end", self.match)
            self._write_match()
            return self.match
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            self.match["error"] = error
            self._write_event("match_error", {"error": error})
            raise
        finally:
            for handle in self._step_files.values():
                try:
                    handle.close()
                except Exception:
                    pass
            if policies:
                cleanup_results = await asyncio.gather(
                    *(
                        close_policy_bounded(policy, self.config.cancel_grace_s)
                        for policy in policies.values()
                    )
                )
                self.match["policy_close_cleanup"] = cleanup_results
                if any(not item["completed"] for item in cleanup_results):
                    self.match["cleanup_incomplete"] = True
                    self._write_event(
                        "policy_close_timeout", {"cleanup": cleanup_results}
                    )
            if session_id and not self._destroyed:
                try:
                    await self.client.destroy_match(session_id)
                except Exception as exc:
                    self.match["destroy_error"] = str(exc)
            try:
                await self.client.close()
            except Exception:
                pass
            if self.run_dir is not None:
                if error:
                    self.match["artifacts_complete"] = False
                    self.match["snapshots_complete"] = False
                self._write_match()

    async def _decide_round(
        self,
        session_id: str,
        assignments,
        policies,
        obs_by_player,
        tick: int,
        remaining_s: float,
    ) -> str | None:
        """Decide all players from the same frozen tick with one shared budget."""
        self._pending_commands = {}
        self._pending_latencies = {}
        started = time.monotonic()
        tasks = {}
        for _, engine_player in assignments:
            pid = engine_player.player_id
            obs_resp = obs_by_player[pid]
            obs = observation_to_dict(obs_resp.observation)
            obs["player_id"] = pid
            enemy = next((p for p in obs_resp.players if p.player_id != pid), None)
            if self.config.reveal_spawns and enemy is not None and (
                enemy.spawn_x or enemy.spawn_y
            ):
                obs["enemy_base_estimate"] = {"x": enemy.spawn_x, "y": enemy.spawn_y}
            tasks[asyncio.create_task(policies[pid].decide(obs))] = pid
        done, pending = await asyncio.wait(
            tasks,
            timeout=max(0.0, remaining_s),
            return_when=asyncio.FIRST_EXCEPTION,
        )
        latencies = {tasks[t]: time.monotonic() - started for t in done}
        if pending:
            # One policy may have failed while the other is still thinking.
            # Identify that immediately, cancel the remaining work under the
            # same grace bound, and do not wait for the full decision budget.
            failures = []
            for task in done:
                if task.cancelled():
                    continue
                exc = task.exception()
                if exc is not None:
                    failures.append(
                        {
                            "player_id": tasks[task],
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
            cleanup = await cancel_tasks_bounded(
                pending, self.config.cancel_grace_s
            )
            event = "policy_error" if failures else "policy_timeout"
            self._write_event(
                event,
                {
                    "tick": tick,
                    "players": sorted(tasks[t] for t in pending),
                    "failures": failures,
                    "cleanup": cleanup,
                },
            )
            if failures:
                return "policy_error"
            if not cleanup["completed"]:
                self._write_event(
                    "policy_cleanup_timeout",
                    {"tick": tick, "cleanup": cleanup},
                )
                return "policy_cleanup_timeout"
            return "wall_timeout"
        for task in done:
            pid = tasks[task]
            try:
                commands = task.result()
            except Exception as exc:
                self._write_event(
                    "policy_error",
                    {"tick": tick, "player_id": pid, "error": f"{type(exc).__name__}: {exc}"},
                )
                return "policy_error"
            if not isinstance(commands, list):
                self._write_event(
                    "policy_error",
                    {"tick": tick, "player_id": pid, "error": "policy returned non-list"},
                )
                return "policy_error"
            self._pending_commands[pid] = commands
            self._pending_latencies[pid] = latencies.get(task, 0.0)
        return None

    def _record_accepted_request(self, player_id: str, request_id: str, ack, commands) -> None:
        indexes = [int(r.index) for r in ack.results if r.accepted]
        if not ack.results and commands:
            # Test doubles may omit per-command results; production responses
            # always contain them. With results present, an all-rejected batch
            # is not queued and therefore must not expect an execution receipt.
            indexes = list(range(len(commands)))
        if not indexes:
            return
        self._accepted_requests.setdefault(player_id, {})[request_id] = sorted(indexes)

    async def _capture_checkpoint(self, session_id: str, reason: str) -> None:
        method = getattr(self.client, "get_state_checkpoint", None)
        if method is None:
            return
        try:
            resp = await method(session_id)
        except Exception as exc:
            self._checkpoint_error = f"{type(exc).__name__}: {exc}"
            return
        if getattr(resp, "error", ""):
            self._checkpoint_error = str(resp.error)
            return
        tick = int(resp.tick)
        # Tick 0 is the pre-simulation state and is not emitted by PostTick
        # during replay; start the canonical manifest at the first advanced
        # tick instead.
        if tick <= 0:
            return
        record = {
            "tick": tick,
            "sha256": str(resp.sha256),
            "canonical_version": str(getattr(resp, "canonical_version", "")),
            "source": "live",
            "reason": reason,
        }
        self._checkpoints.setdefault(tick, record)

    def _write_checkpoint_status(self) -> None:
        path = self.run_dir / "checkpoints.jsonl"
        if self._checkpoints:
            with path.open("w", encoding="utf-8") as handle:
                for tick in sorted(self._checkpoints):
                    handle.write(json.dumps(self._checkpoints[tick]) + "\n")
            self.match["checkpoints_path"] = str(path)
            self.match["checkpoint_count"] = len(self._checkpoints)
            self.match["checkpoint_ticks"] = sorted(self._checkpoints)
        if self._checkpoint_error:
            self.match["checkpoint_error"] = self._checkpoint_error
        self.match["checkpoint_contract"] = CHECKPOINT_CONTRACT_VERSION
        self.match["replay_playback"] = None
        self.match["replay_state_equivalent"] = None
        self.match["replay_validation_version"] = None

    async def _wait_for_terminal_state(self, session_id: str, timeout_s: float = 15.0):
        deadline = time.monotonic() + timeout_s
        state = None
        while time.monotonic() < deadline:
            try:
                state = await self.client.get_match_state(session_id, timeout_s=10)
                if state.done:
                    return state
            except Exception:
                pass
            await asyncio.sleep(0.25)
        return state

    def _make_policy(self, cfg: PlayerConfig):
        if cfg.kind == "script":
            return ScriptPolicy(
                name=cfg.name or "script",
                attack=cfg.script.attack,
                army_size=cfg.script.army_size,
                attack_interval_ticks=cfg.script.attack_interval_ticks,
                target_units_first=cfg.script.target_units_first,
                build_army=cfg.script.build_army,
                surrender_at_tick=cfg.script.surrender_at_tick,
            )
        return LLMPolicy(cfg.player_id, cfg.name or cfg.player_id, cfg.llm)

    def _assign_players(self, engine_players) -> list[tuple[PlayerConfig, Any]]:
        by_id = {p.player_id: p for p in engine_players}
        configured = {p.player_id for p in self.config.players}
        if len(by_id) != len(engine_players):
            raise RuntimeError("Engine returned duplicate player IDs")
        if set(by_id) != configured:
            raise RuntimeError(
                f"Engine players {sorted(by_id)} do not match configured players {sorted(configured)}"
            )
        assignments = [(cfg, by_id[cfg.player_id]) for cfg in self.config.players]
        if len(assignments) != 2:
            raise RuntimeError(f"Expected 2 player assignments, got {len(assignments)}")
        return assignments

    @staticmethod
    def _result_semantics_valid(final_state, roster: list[str]) -> bool:
        return state_semantics_valid(final_state, roster)

    async def _collect_final_observations(self, session_id: str, final_state) -> bool:
        roster = [player["player_id"] for player in self.match.get("players", [])]
        for player in self.match.get("players", []):
            pid = player["player_id"]
            try:
                resp = await self.client.get_observation(
                    session_id, pid, known_tick=-1, timeout_ms=2000
                )
                obs = observation_to_dict(resp.observation)
                obs["player_id"] = pid
                summary = _observation_summary(obs, resp)
                summary["result"] = resp.result
                summary["observation_result"] = str(obs.get("result", "") or "")
                summary["done"] = bool(resp.done)
                summary["terminal"] = bool(resp.done)
                summary["technical_failure"] = bool(resp.technical_failure)
                summary["wrapper_tick"] = int(resp.tick)
                summary["observation_tick"] = int(obs.get("tick", -1))
                summary["observation_done"] = bool(obs.get("done"))
                summary["observation_unavailable"] = bool(
                    getattr(resp, "observation_unavailable", False)
                )
                summary["observation_error"] = str(
                    getattr(resp, "observation_error", "") or ""
                )
                self._final_obs[pid] = summary
                (self.run_dir / "players" / f"{pid}.final.json").write_text(
                    json.dumps(obs, indent=2, default=str), encoding="utf-8"
                )
            except Exception as exc:
                self._snapshot_errors.append(f"{pid}:{type(exc).__name__}: {exc}")
        self._snapshot_errors.extend(
            observation_errors(final_state, roster, self._final_obs)
        )
        return (
            len(self._final_obs) == len(roster)
            and bool(roster)
            and not self._snapshot_errors
        )

    async def _collect_receipts(self, session_id: str) -> bool:
        total = 0
        rejected = 0
        ok = True
        expected_total = 0
        for player in self.match.get("players", []):
            pid = player["player_id"]
            expected = self._accepted_requests.get(pid, {})
            expected_total += len(expected)
            try:
                resp = await self.client.get_receipts(session_id, pid, after_sequence=0)
                path = self.run_dir / "players" / f"{pid}.receipts.jsonl"
                seen: dict[str, dict[str, Any]] = {}
                with path.open("w", encoding="utf-8") as handle:
                    for receipt in resp.receipts:
                        line = {
                            "request_id": receipt.request_id,
                            "sequence": receipt.sequence,
                            "queued_tick": receipt.queued_tick,
                            "applied_tick": receipt.applied_tick,
                            "status": receipt.status,
                            "results": [
                                {"index": r.index, "accepted": r.accepted, "reason": r.reason}
                                for r in receipt.results
                            ],
                        }
                        handle.write(json.dumps(line) + "\n")
                        total += 1
                        rejected += sum(1 for r in receipt.results if not r.accepted)
                        if receipt.request_id in seen:
                            self._receipt_errors.append(
                                f"{pid}:duplicate_receipt:{receipt.request_id}"
                            )
                            ok = False
                        seen[receipt.request_id] = line
                player["receipts"] = len(resp.receipts)
                for request_id, accepted_indexes in expected.items():
                    receipt = seen.get(request_id)
                    if receipt is None:
                        self._receipt_errors.append(f"{pid}:missing_receipt:{request_id}")
                        ok = False
                        continue
                    if receipt["status"] not in {
                        "applied", "applied_with_rejections", "error", "cancelled"
                    }:
                        self._receipt_errors.append(
                            f"{pid}:bad_receipt_status:{request_id}:{receipt['status']}"
                        )
                        ok = False
                    observed_indexes = [int(r["index"]) for r in receipt["results"]]
                    if sorted(observed_indexes) != sorted(accepted_indexes):
                        self._receipt_errors.append(
                            f"{pid}:receipt_indexes:{request_id}:{observed_indexes}!={accepted_indexes}"
                        )
                        ok = False
            except Exception as exc:
                self._receipt_errors.append(f"{pid}:{type(exc).__name__}: {exc}")
                ok = False
        self.match["receipt_count"] = total
        self.match["receipt_rejected_commands"] = rejected
        self.match["receipt_expected_count"] = expected_total
        return ok

    def _write_event(self, event: str, data: dict[str, Any]) -> None:
        if self.run_dir is None:
            return
        line = {"ts": _utc_now().isoformat(), "event": event, **data}
        with (self.run_dir / "events.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(line, default=str) + "\n")

    def _write_match(self) -> None:
        if self.run_dir is None:
            return
        (self.run_dir / "match.json").write_text(
            json.dumps(self.match, indent=2, default=str), encoding="utf-8"
        )
