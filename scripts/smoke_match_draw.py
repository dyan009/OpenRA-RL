#!/usr/bin/env python3
"""Live simultaneous-terminal draw smoke (both players resign on one tick)."""

from __future__ import annotations

import asyncio
import sys

from openra_env.multi_agent.client import MatchClient

PLAYERS = ["Multi0", "Multi1"]


async def main() -> int:
    client = MatchClient("127.0.0.1:9999")
    try:
        created = await client.create_match(
            "singles.oramap", "Multi0:rl-agent,Multi1:rl-agent", seed=41,
            real_time=False, max_ticks=100, player_ids=PLAYERS, timeout_s=30,
        )
        sid = created.session_id
        try:
            for player in PLAYERS:
                ack = await client.submit_actions(
                    sid, player, [{"action": "surrender"}], f"draw-{player}",
                    expected_tick=0,
                )
                print(f"{player} surrender accepted={ack.accepted} reason={ack.reason}")
                if not ack.accepted:
                    raise AssertionError(f"DRAW_SUBMIT_REJECTED:{player}:{ack.reason}")
            advanced = await client.advance_match(sid, "draw-step", 5, expected_tick=0)
            state = await client.get_match_state(sid)
            print(
                "draw state:", state.done, state.tick, state.end_reason,
                repr(state.winner), state.technical_failure,
            )
            if not state.done or state.end_reason != "draw" or state.winner:
                raise AssertionError("DRAW_STATE_INVALID")
            results = {}
            for player in PLAYERS:
                resp = await client.get_observation(
                    sid, player, known_tick=-1, timeout_ms=2000
                )
                results[player] = resp.result
                print(player, "result=", repr(resp.result), "tick=", resp.tick,
                      "unavailable=", resp.observation_unavailable)
                if resp.result != "draw" or resp.observation_unavailable:
                    raise AssertionError(f"DRAW_RESULT_INVALID:{player}")
            print("DRAW_SMOKE_OK")
            return 0
        finally:
            await client.destroy_match(sid)
    finally:
        await client.close()


if __name__ == "__main__":
    try:
        raise SystemExit(asyncio.run(main()))
    except AssertionError as exc:
        print("DRAW_SMOKE_FAILED", exc)
        sys.exit(1)
