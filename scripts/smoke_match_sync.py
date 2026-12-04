#!/usr/bin/env python3
"""Synchronous AdvanceMatch barrier, idempotency and mode-isolation smoke."""

from __future__ import annotations

import asyncio
import sys

from openra_env.multi_agent.client import MatchClient


MAP = "singles.oramap"
BOTS = "Multi0:rl-agent,Multi1:rl-agent"
PLAYERS = ["Multi0", "Multi1"]


def check(condition: bool, label: str) -> None:
    if not condition:
        raise AssertionError(label)


async def main() -> int:
    client = MatchClient("127.0.0.1:9999")
    try:
        created = await client.create_match(
            MAP, BOTS, seed=13, real_time=False, max_ticks=50, player_ids=PLAYERS
        )
        session_id = created.session_id
        print("sync match:", session_id, "seed=", created.seed)
        try:
            await client.submit_actions(session_id, "Multi0", [], "sync-one", expected_tick=0)
            first = await client.advance_match(session_id, "sync-step-1", 5, expected_tick=0)
            print("barrier:", first.accepted, first.reason)
            check(not first.accepted and first.reason == "barrier_not_ready", "BARRIER_OK")

            await client.submit_actions(session_id, "Multi1", [], "sync-two", expected_tick=0)
            duplicate = await client.submit_actions(
                session_id, "Multi0", [], "sync-duplicate-same-tick", expected_tick=0
            )
            print("duplicate same-tick decision:", duplicate.accepted, duplicate.reason)
            check(
                not duplicate.accepted and duplicate.reason == "already_submitted_for_tick",
                "SYNC_ONE_DECISION_PER_TICK_OK",
            )
            advanced = await client.advance_match(session_id, "sync-step-1", 5, expected_tick=0)
            print("advance:", advanced.accepted, advanced.reason, "tick=", advanced.tick)
            check(advanced.accepted and advanced.tick == 5, "ADVANCE_OK")
            check(len(advanced.observations) == 2, "ADVANCE_OBSERVATIONS_OK")

            checkpoint = await client.get_state_checkpoint(session_id)
            checkpoint_again = await client.get_state_checkpoint(session_id)
            print(
                "checkpoint:",
                checkpoint.tick,
                checkpoint.canonical_version,
                checkpoint.sha256[:16],
                "stable=",
                checkpoint.sha256 == checkpoint_again.sha256,
            )
            check(
                checkpoint.tick == advanced.tick
                and bool(checkpoint.sha256)
                and checkpoint.sha256 == checkpoint_again.sha256,
                "STATE_CHECKPOINT_OK",
            )

            cached = await client.advance_match(session_id, "sync-step-1", 5, expected_tick=0)
            print("cached step:", cached.accepted, cached.reason, "tick=", cached.tick)
            check(cached.accepted and cached.tick == 5, "SYNC_IDEMPOTENCY_OK")

            conflict = await client.advance_match(session_id, "sync-step-1", 10, expected_tick=0)
            print("step conflict:", conflict.accepted, conflict.reason)
            check(
                not conflict.accepted and conflict.reason == "request_id_conflict",
                "SYNC_CONFLICT_OK",
            )

            # Advance to terminal tick 50. The barrier requires fresh decisions
            # for every synchronous step.
            while True:
                state = await client.get_match_state(session_id)
                if state.done:
                    break
                for player in PLAYERS:
                    await client.submit_actions(
                        session_id,
                        player,
                        [],
                        f"sync-{state.tick}-{player}",
                        expected_tick=state.tick,
                    )
                result = await client.advance_match(
                    session_id,
                    f"sync-step-{state.tick}",
                    min(5, 50 - state.tick),
                    expected_tick=state.tick,
                )
                check(result.accepted, "SYNC_TERMINAL_ADVANCE_OK")
                if result.done:
                    break
            final = await client.get_match_state(session_id)
            print("terminal:", final.tick, final.end_reason, final.done)
            check(final.done and final.tick == 50, "SYNC_TERMINAL_OK")
        finally:
            await client.destroy_match(session_id)

        realtime = await client.create_match(
            MAP, BOTS, seed=17, real_time=True, max_ticks=20, player_ids=PLAYERS
        )
        try:
            rejected = await client.advance_match(
                realtime.session_id, "sync-on-real-time", 1, expected_tick=0
            )
            print("real-time protection:", rejected.accepted, rejected.reason)
            check(
                not rejected.accepted and rejected.reason == "real_time_match",
                "SYNC_MODE_ISOLATION_OK",
            )
        finally:
            await client.destroy_match(realtime.session_id)

        print("SYNC_SMOKE_OK")
        return 0
    finally:
        await client.close()


if __name__ == "__main__":
    try:
        raise SystemExit(asyncio.run(main()))
    except AssertionError as exc:
        print("SYNC_SMOKE_FAILED", exc)
        sys.exit(1)
