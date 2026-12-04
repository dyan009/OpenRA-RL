"""Shared terminal validation for real-time and synchronous match runners.

The engine and both runners must agree on the same contract:

* a terminal state must name a winner exactly when the outcome is competitive;
* technical/truncated exits have no winner and no per-player win/lose result;
* draws have no winner and every player sees ``draw``;
* a terminal observation is only complete when it is explicitly available.

Keeping this logic in one module prevents the two runners from drifting and
makes the false-positive review probes directly testable.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

COMPETITIVE_REASONS = {"victory", "elimination", "world_game_over"}
DRAW_REASONS = {"draw", "world_game_over"}
KNOWN_REASONS = COMPETITIVE_REASONS | DRAW_REASONS | {"tick_limit"}


def _result_expectations(
    reason: str, winner: str, ids: list[str], technical: bool, truncated: bool
) -> dict[str, str] | None:
    """Return the exact per-player result matrix, or None for technical exits.

    A non-``None`` matrix is a complete truth-table decision, including draws
    and the invalid non-truncated ``tick_limit`` case (which has no valid
    matrix). Keeping this in one place prevents the former branch-order gap
    where ``tick_limit`` with ``truncated=false`` escaped all checks.
    """
    if technical or truncated:
        return None
    if reason == "tick_limit":
        return None
    if reason == "draw" or (reason == "world_game_over" and not winner):
        return {pid: "draw" for pid in ids}
    if reason in COMPETITIVE_REASONS:
        if winner not in ids:
            return None
        return {pid: ("win" if pid == winner else "lose") for pid in ids}
    return None


def state_errors(final_state: Any, roster: Iterable[str]) -> list[str]:
    """Validate state-level winner/result semantics against the exact roster."""
    errors: list[str] = []
    ids = list(roster)
    if len(ids) != 2 or len(set(ids)) != 2:
        errors.append(f"invalid_roster:{ids}")
        return errors

    if not bool(getattr(final_state, "done", False)):
        errors.append("terminal_done_false")
    tick = int(getattr(final_state, "tick", -1))
    if tick < 0:
        errors.append(f"invalid_terminal_tick:{tick}")

    technical = bool(getattr(final_state, "technical_failure", False))
    truncated = bool(getattr(final_state, "truncated", False))
    winner = str(getattr(final_state, "winner", "") or "")
    reason = str(getattr(final_state, "end_reason", "") or "")

    if winner and winner not in ids:
        errors.append(f"winner_not_in_roster:{winner}")
    if not reason:
        errors.append("unknown_terminal_reason:<empty>")
        return errors

    if technical:
        if not truncated:
            errors.append("technical_exit_not_truncated")
        if winner:
            errors.append("technical_exit_has_winner")
        if reason in COMPETITIVE_REASONS | DRAW_REASONS | {"tick_limit"}:
            errors.append(f"technical_exit_competitive_reason:{reason}")
        return errors

    if truncated:
        if winner:
            errors.append("truncated_exit_has_winner")
        if reason != "tick_limit":
            errors.append(f"truncated_reason:{reason}")
        return errors

    if reason not in KNOWN_REASONS:
        errors.append(f"unknown_terminal_reason:{reason}")
        return errors
    if reason == "tick_limit":
        # A tick cap is always a truncation. This was the R11 false-positive:
        # a non-truncated tick_limit escaped the competitive/draw checks below.
        errors.append("tick_limit_not_truncated")
        return errors
    if reason == "draw" and winner:
        errors.append("draw_has_winner")
    if reason in {"victory", "elimination"} and not winner:
        errors.append("competitive_exit_missing_winner")
    return errors


def observation_errors(
    final_state: Any,
    roster: Iterable[str],
    observations: Mapping[str, Mapping[str, Any]],
) -> list[str]:
    """Validate terminal wrappers and the exact two-player result matrix."""
    ids = list(roster)
    errors = state_errors(final_state, ids)
    if errors and any(error.startswith("invalid_roster") for error in errors):
        return errors

    if set(observations) != set(ids):
        errors.append(f"observation_roster:{sorted(observations)}")
        return errors

    tick = int(getattr(final_state, "tick", -1))
    technical = bool(getattr(final_state, "technical_failure", False))
    truncated = bool(getattr(final_state, "truncated", False))
    winner = str(getattr(final_state, "winner", "") or "")
    reason = str(getattr(final_state, "end_reason", "") or "")

    results: dict[str, str] = {}
    observation_results: dict[str, str] = {}
    for pid in ids:
        obs = observations[pid]
        if obs.get("unavailable"):
            detail = obs.get("unavailable_reason") or obs.get("observation_error") or "unavailable"
            errors.append(f"{pid}:observation_unavailable:{detail}")
            continue
        if not bool(obs.get("done")):
            errors.append(f"{pid}:wrapper_done_false")
        if bool(obs.get("done")) != bool(obs.get("observation_done")):
            errors.append(f"{pid}:wrapper_observation_done_mismatch")
        if int(obs.get("wrapper_tick", -1)) != tick:
            errors.append(f"{pid}:wrapper_tick_{obs.get('wrapper_tick')}_expected_{tick}")
        if int(obs.get("observation_tick", -1)) != int(obs.get("wrapper_tick", -1)):
            errors.append(
                f"{pid}:observation_tick_{obs.get('observation_tick')}_expected_{obs.get('wrapper_tick')}"
            )
        if bool(obs.get("technical_failure")) != technical:
            errors.append(f"{pid}:technical_flag_mismatch")
        if bool(obs.get("observation_unavailable")):
            detail = obs.get("observation_error") or "unavailable"
            errors.append(f"{pid}:wrapper_observation_unavailable:{detail}")

        result = str(obs.get("result", "") or "")
        observation_result = str(obs.get("observation_result", "") or "")
        results[pid] = result
        observation_results[pid] = observation_result
        if result != observation_result:
            errors.append(
                f"{pid}:wrapper_observation_result_mismatch:{result or '<empty>'}!={observation_result or '<empty>'}"
            )

    if technical or truncated:
        for pid in ids:
            if results.get(pid, ""):
                errors.append(f"{pid}:technical_or_truncated_has_result:{results[pid]}")
            if observation_results.get(pid, ""):
                errors.append(
                    f"{pid}:technical_or_truncated_observation_result:{observation_results[pid]}"
                )
        return errors

    expected_results = _result_expectations(reason, winner, ids, technical, truncated)
    if expected_results is None:
        # Invalid terminal/index combination: state_errors reports the reason.
        return errors
    for pid in ids:
        expected = expected_results[pid]
        if results.get(pid) != expected:
            errors.append(f"{pid}:result_{results.get(pid) or '<empty>'}_expected_{expected}")
        if observation_results.get(pid) != expected:
            errors.append(
                f"{pid}:observation_result_{observation_results.get(pid) or '<empty>'}_expected_{expected}"
            )
    return errors


def state_semantics_valid(final_state: Any, roster: Iterable[str]) -> bool:
    return not state_errors(final_state, roster)
