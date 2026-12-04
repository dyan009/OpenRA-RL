"""Run a real-time Agent-vs-Agent match against the local OpenRA daemon."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import shutil
import subprocess
import sys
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
from .scripted import ScriptPolicy
from .task_cleanup import cancel_tasks_bounded, close_policy_bounded
from .validation import observation_errors, state_semantics_valid

logger = logging.getLogger(__name__)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _summary(obs: dict[str, Any]) -> dict[str, Any]:
    return {
        "tick": obs.get("tick", 0),
        "unavailable": bool(obs.get("unavailable", False)),
        "cash": (obs.get("economy") or {}).get("cash", 0),
        "units": len(obs.get("units") or []),
        "buildings": len(obs.get("buildings") or []),
        "visible_enemies": len(obs.get("visible_enemies") or []),
        "military": {
            "units_killed": (obs.get("military") or {}).get("units_killed", 0),
            "units_lost": (obs.get("military") or {}).get("units_lost", 0),
            "buildings_killed": (obs.get("military") or {}).get("buildings_killed", 0),
            "buildings_lost": (obs.get("military") or {}).get("buildings_lost", 0),
        },
        "production": [
            f"{p.get('item')}@{float(p.get('progress', 0) or 0):.0%}"
            for p in (obs.get("production") or [])
        ],
    }


def _observation_summary(obs: dict[str, Any], resp) -> dict[str, Any]:
    """Summarize a terminal observation without inventing zero-valued state."""
    inner_unavailable = bool(obs.get("unavailable", False))
    wrapper_unavailable = bool(getattr(resp, "observation_unavailable", False))
    reason = (
        obs.get("unavailable_reason", "")
        or getattr(resp, "observation_error", "")
        or ("" if not (inner_unavailable or wrapper_unavailable) else "unavailable")
    )
    if inner_unavailable or wrapper_unavailable:
        return {
            "tick": int(obs.get("tick", getattr(resp, "tick", -1))),
            "unavailable": True,
            "unavailable_reason": reason,
            "units": None,
            "buildings": None,
            "visible_enemies": None,
            "military": None,
            "production": None,
        }
    summary = _summary(obs)
    summary["unavailable"] = False
    return summary


def _sha256(path: Path) -> str | None:
    try:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def _manifest_sha256(entries: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for entry in sorted(entries, key=lambda item: item["path"]):
        digest.update(entry["path"].encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(entry.get("sha256", "")).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _source_manifest(repo: Path) -> dict[str, Any]:
    """Hash relevant dirty/untracked source content, not just status names."""
    try:
        raw = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain=v1", "-z", "-uall"],
            capture_output=True, timeout=20, check=False,
        ).stdout
        entries: list[dict[str, Any]] = []
        seen: set[str] = set()
        fields = raw.split(b"\0")
        index = 0
        relevant_suffixes = {".cs", ".py", ".proto", ".yaml", ".yml", ".json", ".sh"}
        while index < len(fields):
            field = fields[index]
            index += 1
            if len(field) < 4:
                continue
            status = field[:2].decode("ascii", "replace")
            path_text = field[3:].decode("utf-8", "surrogateescape")
            if ("R" in status or "C" in status) and index < len(fields):
                path_text = fields[index].decode("utf-8", "surrogateescape")
                index += 1
            if path_text in seen:
                continue
            seen.add(path_text)
            path = repo / path_text
            if not path.is_file() or path.suffix.lower() not in relevant_suffixes:
                continue
            try:
                size = path.stat().st_size
                if size > 8 * 1024 * 1024:
                    entries.append({"path": path_text, "size": size, "sha256": "SKIPPED_LARGE"})
                else:
                    entries.append({
                        "path": path_text,
                        "size": size,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    })
            except OSError as exc:
                entries.append({"path": path_text, "error": str(exc)})
        return {
            "entry_count": len(entries),
            "sha256": _manifest_sha256(entries),
            "entries": entries,
        }
    except Exception as exc:
        return {"error": str(exc)}


def _rules_manifest(engine: Path) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    for base in (engine / "mods" / "ra" / "rules", engine / "mods" / "ra" / "weapons"):
        if not base.exists():
            continue
        for path in sorted(base.rglob("*.yaml")):
            try:
                entries.append({
                    "path": str(path.relative_to(engine)),
                    "size": path.stat().st_size,
                    "sha256": _sha256(path),
                })
            except OSError as exc:
                entries.append({"path": str(path), "error": str(exc)})
    return {
        "entry_count": len(entries),
        "sha256": _manifest_sha256(entries),
        "entries": entries,
    }


def _git_provenance() -> dict[str, Any]:
    def run(args: list[str], cwd: Path) -> dict[str, Any]:
        try:
            commit = subprocess.run(
                args + ["rev-parse", "HEAD"], cwd=cwd, capture_output=True,
                text=True, timeout=5, check=False,
            ).stdout.strip()
            status = subprocess.run(
                args + ["status", "--porcelain=v1", "-uall"], cwd=cwd, capture_output=True,
                text=True, timeout=10, check=False,
            ).stdout.strip().splitlines()
            return {
                "commit": commit,
                "dirty": bool(status),
                "status_count": len(status),
                "status": status,
            }
        except Exception as exc:
            return {"error": str(exc)}

    root = Path(__file__).resolve().parents[2]
    engine = root / "OpenRA"
    return {
        "root": run(["git"], root),
        "engine": run(["git", "-C", str(engine)], root),
        "python": sys.version,
        "source_manifest": _source_manifest(root),
        "engine_source_manifest": _source_manifest(engine),
        "rules_manifest": _rules_manifest(engine),
        "engine_binaries": {
            path.name: _sha256(path)
            for path in sorted((engine / "bin").glob("OpenRA*.dll"))
        },
    }


class MatchRunner:
    def __init__(self, config: MatchConfig):
        self.config = config
        self.client = MatchClient(config.address)
        self.run_dir: Path | None = None
        self.match: dict[str, Any] = {}
        self.steps: dict[str, int] = {}
        self._last_summary: dict[str, dict[str, Any]] = {}
        self._final_obs: dict[str, dict[str, Any]] = {}
        self._step_files: dict[str, Any] = {}
        self._destroyed = False
        self._decision_limit_reached = False
        self._snapshot_errors: list[str] = []
        self._receipt_errors: list[str] = []
        self._accepted_requests: dict[str, dict[str, list[int]]] = {}
        self._checkpoints: dict[int, dict[str, Any]] = {}
        self._checkpoint_error: str | None = None
        self._next_checkpoint_tick: int | None = None
        self._player_errors: list[str] = []

    async def run(self) -> dict[str, Any]:
        cfg = self.config
        if cfg.bots.count(":rl-agent") < 2:
            raise ValueError("M6 requires two rl-agent slots in bots")

        self.run_dir = (
            cfg.output_path
            / f"{_utc_now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        )
        self.run_dir.mkdir(parents=True, exist_ok=True)
        for sub in ("players",):
            (self.run_dir / sub).mkdir(exist_ok=True)

        started = _utc_now()
        self.match = {
            "run_dir": str(self.run_dir),
            "map": cfg.map_name,
            "requested_seed": cfg.seed,
            "started_utc": started.isoformat(),
            "ticks_per_second": cfg.ticks_per_second,
            "observation_interval": cfg.observation_interval,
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
        tasks: list[asyncio.Task] = []
        stop = asyncio.Event()
        final_state = None
        error: str | None = None

        try:
            response = await self.client.create_match(
                cfg.map_name,
                cfg.bots,
                cfg.seed,
                ticks_per_second=cfg.ticks_per_second,
                observation_interval=cfg.observation_interval,
                max_ticks=cfg.max_ticks,
                fair_observation=cfg.fair_observation,
                reveal_spawns=cfg.reveal_spawns,
                player_ids=[p.player_id for p in cfg.players],
            )
            session_id = response.session_id
            engine_players = list(response.players)
            assignments = self._assign_players(engine_players)
            actual_seed = int(response.seed)

            self.match.update(
                {
                    "session_id": session_id,
                    "seed": actual_seed,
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
                        for p in engine_players
                    ],
                }
            )
            self._write_event(
                "match_start",
                {"session_id": session_id, "seed": actual_seed},
            )
            self._checkpoint_interval = max(50, int(cfg.max_ticks or 1000) // 4)
            self._next_checkpoint_tick = self._checkpoint_interval
            await self._capture_checkpoint(session_id, "opening")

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
                tasks.append(
                    asyncio.create_task(
                        self._player_loop(
                            session_id, engine_player.player_id, policy, stop
                        ),
                        name=f"player-{engine_player.player_id}",
                    )
                )

            deadline = time.monotonic() + max(1, cfg.max_wall_time_s)
            abort_reason: str | None = None
            while True:
                if final_state is not None and final_state.done:
                    break
                if self._player_errors:
                    abort_reason = "player_error"
                    self._write_event("player_error_abort", {"errors": list(self._player_errors)})
                    break
                if time.monotonic() >= deadline:
                    abort_reason = "wall_timeout"
                    self._write_event("wall_timeout", {"elapsed_s": cfg.max_wall_time_s})
                    break
                if tasks and all(task.done() for task in tasks):
                    # A player loop may end because it observed the terminal
                    # snapshot. Confirm the match state before treating the
                    # loop shutdown as a technical interruption.
                    try:
                        final_state = await self.client.get_match_state(session_id, timeout_s=10)
                    except Exception as exc:
                        logger.debug("post-player-loop state poll failed: %s", exc)
                    if final_state is not None and final_state.done:
                        break

                    abort_reason = (
                        "decision_limit"
                        if self._decision_limit_reached
                        else "player_error"
                        if self._player_errors
                        else "player_loop_stopped"
                    )
                    self._write_event(
                        "players_stopped",
                        {"reason": abort_reason, "steps": dict(self.steps)},
                    )
                    break

                try:
                    final_state = await self.client.get_match_state(session_id, timeout_s=10)
                    if final_state.done:
                        break
                    if (
                        self._next_checkpoint_tick is not None
                        and int(final_state.tick) >= self._next_checkpoint_tick
                    ):
                        await self._capture_checkpoint(session_id, "periodic")
                        self._next_checkpoint_tick += self._checkpoint_interval
                except Exception as exc:
                    logger.debug("match state poll failed: %s", exc)

                await asyncio.sleep(1.0)

            stop.set()
            if tasks:
                task_cleanup = await cancel_tasks_bounded(
                    tasks, self.config.cancel_grace_s
                )
                self.match["player_task_cleanup"] = task_cleanup
                if not task_cleanup["completed"]:
                    self.match["cleanup_incomplete"] = True
                    self._write_event(
                        "player_task_cleanup_timeout", {"cleanup": task_cleanup}
                    )

            if abort_reason is not None and not (final_state is not None and final_state.done):
                logger.warning("Aborting match as technical: %s", abort_reason)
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
                    logger.warning("Failed to abort match: %s", exc)
                    self.match["abort_error"] = str(exc)

            if final_state is None or not final_state.done:
                final_state = await self._wait_for_terminal_state(session_id)

            if final_state is None or not final_state.done:
                raise RuntimeError("Match did not reach a confirmed terminal state")

            await self._capture_checkpoint(session_id, "final")
            snapshots_ok = await self._collect_final_observations(session_id, final_state)
            receipts_ok = await self._collect_receipts(session_id)

            match_result = {
                "done": bool(final_state.done),
                "tick": int(final_state.tick),
                "winner": str(final_state.winner),
                "end_reason": str(final_state.end_reason),
                "truncated": bool(final_state.truncated),
                "technical_failure": bool(final_state.technical_failure),
                "failure_reason": str(final_state.failure_reason),
            }
            self.match.update(match_result)
            self.match["ended_utc"] = _utc_now().isoformat()
            self.match["wall_timed_out"] = abort_reason == "wall_timeout"
            self.match["abort_reason"] = abort_reason
            self.match["steps"] = dict(self.steps)
            self.match["final_summary"] = dict(self._final_obs)
            self.match["final_snapshot_tick"] = int(final_state.tick)
            self.match["snapshots_complete"] = bool(snapshots_ok)
            self.match["receipts_complete"] = bool(receipts_ok)
            self.match["snapshot_errors"] = list(self._snapshot_errors)
            self.match["receipt_errors"] = list(self._receipt_errors)
            self._write_checkpoint_status(run_dir=self.run_dir)
            self.match["result_semantics_valid"] = self._result_semantics_valid(
                final_state, [p["player_id"] for p in self.match.get("players", [])]
            )

            await self.client.destroy_match(session_id)
            self._destroyed = True

            replay_present = False
            replay_structural = False
            replay = self._find_replay(session_id, started.timestamp())
            if replay is not None:
                dest = self.run_dir / "game.orarep"
                try:
                    shutil.copy2(replay, dest)
                    self.match["replay"] = str(dest)
                    replay_present = True
                    validation = validate_replay(
                        dest,
                        expected_ticks=int(final_state.tick) if int(final_state.tick) > 0 else None,
                    )
                    self.match["replay_validation"] = validation
                    replay_structural = validate_replay_result(
                        validation,
                        expected_ticks=int(final_state.tick) if int(final_state.tick) > 0 else None,
                    )
                except Exception as exc:
                    logger.warning("Failed to copy/validate replay %s: %s", replay, exc)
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

            self._write_event("match_end", match_result)
            self._write_match()
            logger.info(
                "Match finished: tick=%s done=%s winner=%s reason=%s technical=%s steps=%s artifacts=%s dir=%s",
                self.match.get("tick"),
                self.match.get("done"),
                self.match.get("winner"),
                self.match.get("end_reason"),
                self.match.get("technical_failure"),
                self.steps,
                self.match.get("artifacts_complete"),
                self.run_dir,
            )
            return self.match
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            self.match.setdefault("done", False)
            self.match["error"] = error
            self._write_event("match_error", {"error": error})
            raise
        finally:
            stop.set()
            if tasks:
                task_cleanup = await cancel_tasks_bounded(
                    tasks, self.config.cancel_grace_s
                )
                self.match["player_task_cleanup"] = task_cleanup
                if not task_cleanup["completed"]:
                    self.match["cleanup_incomplete"] = True
                    self._write_event(
                        "player_task_cleanup_timeout", {"cleanup": task_cleanup}
                    )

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

    async def _wait_for_terminal_state(self, session_id: str, timeout_s: float = 15.0):
        deadline = time.monotonic() + timeout_s
        state = None
        while time.monotonic() < deadline:
            try:
                state = await self.client.get_match_state(session_id, timeout_s=10)
                if state.done:
                    return state
            except Exception as exc:
                logger.debug("terminal state poll failed: %s", exc)
            await asyncio.sleep(0.25)
        return state

    @staticmethod
    def _result_semantics_valid(final_state, roster: list[str]) -> bool:
        return state_semantics_valid(final_state, roster)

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

    async def _collect_final_observations(self, session_id: str, final_state) -> bool:
        roster = [player["player_id"] for player in self.match.get("players", [])]
        for pid in roster:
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
                logger.warning("[%s] final observation unavailable: %s", pid, exc)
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
                                {
                                    "index": r.index,
                                    "accepted": r.accepted,
                                    "reason": r.reason,
                                }
                                for r in receipt.results
                            ],
                        }
                        handle.write(json.dumps(line) + "\n")
                        total += 1
                        rejected += sum(1 for r in receipt.results if not r.accepted)
                        if receipt.request_id in seen:
                            self._receipt_errors.append(f"{pid}:duplicate_receipt:{receipt.request_id}")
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
                logger.warning("[%s] receipts unavailable: %s", pid, exc)
                self._receipt_errors.append(f"{pid}:{type(exc).__name__}: {exc}")
                ok = False
        self.match["receipt_count"] = total
        self.match["receipt_rejected_commands"] = rejected
        self.match["receipt_expected_count"] = expected_total
        return ok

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
        # Replay PostTick cannot produce tick 0 (it is the pre-simulation
        # state), so do not create a live checkpoint that playback can never
        # reproduce. The first periodic/advance checkpoint is the opening.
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

    def _write_checkpoint_status(self, run_dir: Path) -> None:
        path = run_dir / "checkpoints.jsonl"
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
        """Require an exact 1:1 match; never silently assign a policy to the
        wrong engine player or ignore an unselected rl-agent bridge."""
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

    async def _player_loop(
        self,
        session_id: str,
        player_id: str,
        policy,
        stop: asyncio.Event,
    ) -> None:
        known_tick = -1
        decisions = 0

        while not stop.is_set():
            try:
                obs_resp = await self.client.get_observation(
                    session_id, player_id, known_tick=known_tick, timeout_ms=20000
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if stop.is_set():
                    break
                logger.warning("[%s] observation failed: %s", player_id, exc)
                await asyncio.sleep(0.5)
                continue

            obs = observation_to_dict(obs_resp.observation)
            obs["player_id"] = player_id

            if obs_resp.done:
                summary = _observation_summary(obs, obs_resp)
                summary["result"] = obs_resp.result
                summary["done"] = True
                summary["terminal"] = True
                summary["observation_done"] = bool(obs.get("done"))
                summary["observation_tick"] = int(obs.get("tick", -1))
                summary["wrapper_tick"] = int(obs_resp.tick)
                summary["technical_failure"] = bool(obs_resp.technical_failure)
                summary["observation_unavailable"] = bool(
                    getattr(obs_resp, "observation_unavailable", False)
                )
                summary["observation_error"] = str(
                    getattr(obs_resp, "observation_error", "") or ""
                )
                self._final_obs[player_id] = summary
                self._write_event(
                    "player_done",
                    {
                        "player_id": player_id,
                        "tick": obs_resp.tick,
                        "result": obs_resp.result,
                        "winner": obs_resp.winner,
                        "end_reason": obs_resp.end_reason,
                        "technical_failure": bool(obs_resp.technical_failure),
                    },
                )
                break

            if obs_resp.tick <= known_tick:
                continue
            known_tick = obs_resp.tick

            enemy = next((p for p in obs_resp.players if p.player_id != player_id), None)
            if self.config.reveal_spawns and enemy is not None and (enemy.spawn_x or enemy.spawn_y):
                obs["enemy_base_estimate"] = {"x": enemy.spawn_x, "y": enemy.spawn_y}

            started = time.monotonic()
            try:
                commands = await policy.decide(obs)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("[%s] policy failed: %s", player_id, exc)
                self._player_errors.append(
                    f"{player_id}:{type(exc).__name__}: {exc}"
                )
                self._write_event(
                    "policy_error",
                    {"player_id": player_id, "error": f"{type(exc).__name__}: {exc}"},
                )
                break
            latency = time.monotonic() - started

            if stop.is_set():
                break

            request_id = f"{player_id}-{obs_resp.tick}-{decisions}-{uuid.uuid4().hex[:8]}"
            submitted = time.monotonic()
            try:
                ack = await self.client.submit_actions(
                    session_id,
                    player_id,
                    commands,
                    request_id,
                    expected_tick=obs_resp.tick,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("[%s] submit failed: %s", player_id, exc)
                self._player_errors.append(
                    f"{player_id}:submit:{type(exc).__name__}: {exc}"
                )
                self._write_event(
                    "submit_error",
                    {"player_id": player_id, "error": f"{type(exc).__name__}: {exc}"},
                )
                break

            decisions += 1
            self.steps[player_id] = decisions
            summary = _summary(obs)
            self._last_summary[player_id] = summary
            trace = getattr(policy, "last_trace", {}) or {}
            if ack.accepted and commands:
                self._record_accepted_request(player_id, request_id, ack, commands)
            step = {
                "player_id": player_id,
                "decision": decisions,
                "proposed_request_id": request_id,
                "proposed_commands": commands,
                "proposed_ack": {
                    "accepted": bool(ack.accepted),
                    "reason": ack.reason,
                    "tick": int(ack.tick),
                },
                "attempted_request_id": request_id,
                "accepted_request_id": request_id if ack.accepted else "",
                "request_id": request_id,
                "obs_tick": obs_resp.tick,
                "decide_s": round(latency, 3),
                "submit_s": round(time.monotonic() - submitted, 3),
                "ack_tick": int(ack.tick),
                "staleness_ticks": int(ack.tick) - int(obs_resp.tick),
                "accepted": bool(ack.accepted),
                "reason": ack.reason,
                "commands": commands,
                "policy": trace,
                "results": [
                    {"index": r.index, "accepted": r.accepted, "reason": r.reason}
                    for r in ack.results
                ],
                "obs_summary": summary,
            }
            handle = self._step_files.get(player_id)
            if handle is not None:
                handle.write(json.dumps(step, default=str) + "\n")
                handle.flush()

            self._write_event(
                "decision",
                {
                    "player_id": player_id,
                    "obs_tick": obs_resp.tick,
                    "ack_tick": int(ack.tick),
                    "decide_s": step["decide_s"],
                    "accepted": bool(ack.accepted),
                    "commands": len(commands),
                    "reason": ack.reason,
                    "profile": trace.get("profile"),
                    "injected_commands": trace.get("injected_commands", 0),
                },
            )
            logger.info(
                "[%s] decision %d obs_tick=%d ack_tick=%d decide=%.2fs cmds=%d accepted=%s",
                player_id,
                decisions,
                obs_resp.tick,
                ack.tick,
                latency,
                len(commands),
                ack.accepted,
            )

            if self.config.max_decisions and decisions >= self.config.max_decisions:
                self._decision_limit_reached = True
                self._write_event(
                    "player_decision_limit",
                    {"player_id": player_id, "decisions": decisions},
                )
                break

        if not stop.is_set():
            self._write_event("player_loop_end", {"player_id": player_id, "decisions": decisions})

    def _write_event(self, event: str, data: dict[str, Any]) -> None:
        if self.run_dir is None:
            return
        path = self.run_dir / "events.jsonl"
        line = {
            "ts": _utc_now().isoformat(),
            "event": event,
            **data,
        }
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(line, default=str) + "\n")

    def _write_match(self) -> None:
        if self.run_dir is None:
            return
        (self.run_dir / "match.json").write_text(
            json.dumps(self.match, indent=2, default=str), encoding="utf-8"
        )

    @staticmethod
    def _find_replay(session_id: str, since_ts: float) -> Path | None:
        roots = [
            Path.home() / ".config" / "openra" / "Replays",
            Path.home() / ".openra" / "Replays",
            Path.cwd() / "OpenRA" / "Support" / "Replays",
        ]
        candidates: list[Path] = []
        for root in roots:
            if not root.exists():
                continue
            for path in root.rglob("*.orarep"):
                try:
                    if session_id in path.name and path.stat().st_mtime >= since_ts - 10:
                        candidates.append(path)
                except OSError:
                    continue
        if not candidates:
            return None
        return max(candidates, key=lambda p: p.stat().st_mtime)
