#!/usr/bin/env python3
"""Verify competitive referee and terminal snapshots.

Usage: conda run -n openra python scripts/smoke_match_surrender.py
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from openra_env.multi_agent.client import MatchClient


async def main() -> int:
    client = MatchClient("127.0.0.1:9999")
    session_id = ""
    try:
        created = await client.create_match(
            "singles.oramap",
            "Multi0:rl-agent,Multi1:rl-agent",
            seed=7,
            ticks_per_second=25,
            observation_interval=2,
            max_ticks=5000,
            fair_observation=True,
            reveal_spawns=False,
            player_ids=["Multi0", "Multi1"],
        )
        session_id = created.session_id
        print(f"match={session_id} seed={created.seed}")

        await asyncio.sleep(1.0)
        ack = await client.submit_actions(
            session_id,
            "Multi1",
            [{"action": "surrender"}],
            "surrender-1",
            expected_tick=0,
        )
        print(f"submit surrender: accepted={ack.accepted} reason={ack.reason} tick={ack.tick}")

        state = None
        for _ in range(100):
            state = await client.get_match_state(session_id)
            if state.done:
                break
            await asyncio.sleep(0.1)
        print(
            f"state: done={state.done} tick={state.tick} winner={state.winner!r} "
            f"reason={state.end_reason!r} truncated={state.truncated} "
            f"technical={state.technical_failure}"
        )

        results = {}
        for pid in ("Multi0", "Multi1"):
            resp = await client.get_observation(session_id, pid, known_tick=-1, timeout_ms=2000)
            results[pid] = (resp.done, resp.result, resp.observation.tick, resp.technical_failure)
            print(
                f"{pid}: done={resp.done} result={resp.result!r} "
                f"tick={resp.observation.tick} technical={resp.technical_failure}"
            )

        ok = (
            state.done
            and not state.technical_failure
            and state.winner == "Multi0"
            and state.end_reason == "victory"
            and results["Multi0"][1] == "win"
            and results["Multi1"][1] == "lose"
            and results["Multi0"][2] == state.tick
            and results["Multi1"][2] == state.tick
            and not results["Multi0"][3]
            and not results["Multi1"][3]
        )
        print("REFEREE_OK" if ok else "REFEREE_FAILED")
        return 0 if ok else 1
    finally:
        if session_id:
            await client.destroy_match(session_id)
        await client.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
