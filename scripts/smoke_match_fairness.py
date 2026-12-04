#!/usr/bin/env python3
"""Verify fair spawn visibility and technical-failure semantics.

Usage: conda run -n openra python scripts/smoke_match_fairness.py
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from openra_env.multi_agent.client import MatchClient


def check(condition: bool, label: str) -> None:
    if not condition:
        raise AssertionError(label)
    print(f"{label}_OK")


async def create(client: MatchClient, reveal: bool) -> str:
    created = await client.create_match(
        "singles.oramap",
        "Multi0:rl-agent,Multi1:rl-agent",
        seed=11,
        ticks_per_second=25,
        observation_interval=5,
        max_ticks=1000,
        fair_observation=True,
        reveal_spawns=reveal,
        player_ids=["Multi0", "Multi1"],
    )
    return created.session_id


async def main() -> int:
    client = MatchClient("127.0.0.1:9999")
    sessions: list[str] = []
    try:
        hidden = await create(client, reveal=False)
        sessions.append(hidden)
        state = await client.get_match_state(hidden)
        print("hidden spawns:", [(p.player_id, p.spawn_x, p.spawn_y) for p in state.players])
        check(all(p.spawn_x == 0 and p.spawn_y == 0 for p in state.players), "HIDDEN_SPAWNS")

        shown = await create(client, reveal=True)
        sessions.append(shown)
        state = await client.get_match_state(shown)
        print("revealed spawns:", [(p.player_id, p.spawn_x, p.spawn_y) for p in state.players])
        check(all((p.spawn_x or p.spawn_y) for p in state.players), "REVEALED_SPAWNS")

        await asyncio.sleep(1.0)
        await client.abort_match(shown, "wall_timeout")
        state = await client.get_match_state(shown)
        print(
            f"abort state: done={state.done} reason={state.end_reason!r} "
            f"technical={state.technical_failure} winner={state.winner!r}"
        )
        check(state.done and state.technical_failure, "TECHNICAL_ABORT")
        check(state.winner == "" and state.end_reason == "wall_timeout", "TECHNICAL_RESULT")
        for pid in ("Multi0", "Multi1"):
            resp = await client.get_observation(shown, pid, known_tick=-1, timeout_ms=2000)
            print(
                f"{pid}: done={resp.done} result={resp.result!r} "
                f"technical={resp.technical_failure} tick={resp.observation.tick} "
                f"unavailable={resp.observation_unavailable}"
            )
            check(resp.done and resp.technical_failure and resp.result == "", f"TECHNICAL_{pid}")
            check(
                resp.observation_unavailable and resp.observation.unavailable,
                f"TECHNICAL_SNAPSHOT_UNAVAILABLE_{pid}",
            )
        return 0
    finally:
        for session_id in sessions:
            try:
                await client.destroy_match(session_id)
            except Exception:
                pass
        await client.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
