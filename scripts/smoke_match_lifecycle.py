#!/usr/bin/env python3
"""Lifecycle smoke: cancellation during create, then a clean synchronous run."""

from __future__ import annotations

import asyncio
import sys
import time

import grpc

from openra_env.multi_agent.client import MatchClient


MAP = "singles.oramap"
BOTS = "Multi0:rl-agent,Multi1:rl-agent"
PLAYERS = ["Multi0", "Multi1"]


async def cancelled_create(client: MatchClient) -> str:
    try:
        await client.create_match(
            MAP,
            BOTS,
            seed=7,
            real_time=False,
            max_ticks=50,
            player_ids=PLAYERS,
            timeout_s=0.05,
        )
        return "completed"
    except grpc.aio.AioRpcError as exc:
        return exc.code().name
    except Exception as exc:  # noqa: BLE001 - diagnostic smoke
        return type(exc).__name__


async def create_sync(client: MatchClient, seed: int):
    return await client.create_match(
        MAP, BOTS, seed=seed, real_time=False, max_ticks=10000,
        player_ids=PLAYERS, timeout_s=30,
    )


async def main() -> int:
    client = MatchClient("127.0.0.1:9999")
    try:
        outcomes = [await cancelled_create(client) for _ in range(5)]
        print("cancelled creates:", outcomes)
        if not any("DEADLINE" in outcome or "CANCEL" in outcome for outcome in outcomes):
            raise AssertionError("CANCELLATION_NOT_OBSERVED")

        # The daemon must still accept and complete a new match after the
        # cancelled initializations. This also checks cleanup did not leave a
        # half-registered World/session.
        response = await client.create_match(
            MAP,
            BOTS,
            seed=11,
            real_time=False,
            max_ticks=50,
            player_ids=PLAYERS,
            timeout_s=30,
        )
        session_id = response.session_id
        print("recovery match:", session_id, "players=", [p.player_id for p in response.players])
        try:
            for player in PLAYERS:
                await client.submit_actions(
                    session_id,
                    player,
                    [],
                    f"lifecycle-{player}",
                    expected_tick=0,
                )
            result = await client.advance_match(
                session_id, "lifecycle-step", ticks=50, expected_tick=0
            )
            print(
                "recovery advance:",
                f"accepted={result.accepted} tick={result.tick} done={result.done}",
            )
            if not result.accepted or not result.done:
                raise AssertionError("RECOVERY_MATCH_FAILED")
            state = await client.get_match_state(session_id)
            if not state.done:
                raise AssertionError("RECOVERY_NOT_TERMINAL")
        finally:
            await client.destroy_match(session_id)
        # Duplicate concurrent destroy must be idempotent and must not
        # dispose the match through the legacy session path.
        duplicate = await create_sync(client, 21)
        results = await asyncio.gather(
            client.destroy_match(duplicate.session_id),
            client.destroy_match(duplicate.session_id),
            return_exceptions=True,
        )
        print("concurrent destroy:", [type(r).__name__ if isinstance(r, Exception) else "ok" for r in results])
        if any(isinstance(r, Exception) for r in results):
            raise AssertionError("CONCURRENT_DESTROY_FAILED")

        # Direct Abort while a read-only observation long-poll is active must
        # reject new mutations, unblock the read, and still drain safely.
        live = await client.create_match(
            MAP, BOTS, seed=24, real_time=True, max_ticks=5000,
            player_ids=PLAYERS, timeout_s=30,
        )
        live_state = await client.get_match_state(live.session_id)
        observe_task = asyncio.create_task(
            client.get_observation(
                live.session_id, "Multi0", known_tick=live_state.tick,
                timeout_ms=30000,
            )
        )
        await asyncio.sleep(0.1)
        abort_started = time.monotonic()
        abort = await client.abort_match(live.session_id, "lifecycle_abort")
        observed = await asyncio.gather(observe_task, return_exceptions=True)
        abort_elapsed = time.monotonic() - abort_started
        print(
            "active abort:",
            f"requested={abort.requested} stopped={abort.stopped} "
            f"elapsed={abort_elapsed:.2f}s observation={type(observed[0]).__name__}",
        )
        if not abort.requested or not abort.stopped:
            raise AssertionError("ACTIVE_ABORT_NOT_STOPPED")
        if abort_elapsed >= 2.0:
            raise AssertionError("ACTIVE_ABORT_NOT_BOUNDED")
        if isinstance(observed[0], Exception) and not isinstance(
            observed[0], grpc.aio.AioRpcError
        ):
            raise AssertionError(f"ACTIVE_ABORT_READ_ERROR:{observed[0]!r}")
        await client.destroy_match(live.session_id)

        # Destroy during a large synchronous step: whichever side wins, the
        # daemon must not dispose a World under the active RPC.
        active = await create_sync(client, 22)
        for player in PLAYERS:
            await client.submit_actions(
                active.session_id, player, [], f"active-{player}", expected_tick=0
            )
        advance_task = asyncio.create_task(
            client.advance_match(active.session_id, "active-step", 5000, expected_tick=0)
        )
        await asyncio.sleep(0.001)
        await client.destroy_match(active.session_id)
        outcome = await asyncio.gather(advance_task, return_exceptions=True)
        advance_outcome = outcome[0]
        print("active advance/destroy outcome:", type(advance_outcome).__name__)
        if isinstance(advance_outcome, Exception):
            if not isinstance(advance_outcome, grpc.aio.AioRpcError):
                raise AssertionError(f"ACTIVE_ADVANCE_UNEXPECTED_ERROR:{advance_outcome!r}")
            if advance_outcome.code() not in {
                grpc.StatusCode.ABORTED,
                grpc.StatusCode.CANCELLED,
                grpc.StatusCode.FAILED_PRECONDITION,
                grpc.StatusCode.NOT_FOUND,
                grpc.StatusCode.DEADLINE_EXCEEDED,
                grpc.StatusCode.UNAVAILABLE,
            }:
                raise AssertionError(f"ACTIVE_ADVANCE_BAD_STATUS:{advance_outcome.code()}")

        recovery = await create_sync(client, 23)
        try:
            for player in PLAYERS:
                await client.submit_actions(
                    recovery.session_id, player, [], f"post-destroy-{player}", expected_tick=0
                )
            result = await client.advance_match(
                recovery.session_id, "post-destroy-step", ticks=5, expected_tick=0
            )
            if not result.accepted:
                raise AssertionError("POST_DESTROY_RECOVERY_FAILED")
        finally:
            await client.destroy_match(recovery.session_id)

        print("LIFECYCLE_OK")
        return 0
    finally:
        await client.close()


if __name__ == "__main__":
    try:
        raise SystemExit(asyncio.run(main()))
    except AssertionError as exc:
        print("LIFECYCLE_FAILED", exc)
        sys.exit(1)
