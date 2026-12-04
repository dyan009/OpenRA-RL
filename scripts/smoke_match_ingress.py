#!/usr/bin/env python3
"""Bounded-ingress smoke for real-time and synchronous matches.

Predeclared gates:
- a sustained real-time malformed/cached load overlaps at least 100 opponent
  probes for 30 seconds; every probe is served in under 2 seconds and at least
  one probe observes clock progress while the load is still running;
- an accepted empty request can be retried but cached retries still consume
  the real-time token bucket;
- synchronous 300-request floods overlap state/observation probes, all shape
  rejections succeed, probes stay under 2 seconds, and the barrier still
  advances after the flood.
"""

from __future__ import annotations

import asyncio
import sys
import time

from openra_env.multi_agent.client import MatchClient

MAP = "singles.oramap"
BOTS = "Multi0:rl-agent,Multi1:rl-agent"
PLAYERS = ["Multi0", "Multi1"]


def check(condition: bool, label: str) -> None:
    if not condition:
        raise AssertionError(label)
    print(f"{label}_OK")


async def realtime_flood(client: MatchClient) -> None:
    created = await client.create_match(
        MAP, BOTS, seed=31, real_time=True, max_ticks=5000,
        player_ids=PLAYERS, timeout_s=30,
    )
    sid = created.session_id
    try:
        await asyncio.sleep(0.5)
        before = await client.get_match_state(sid)
        oversized = [{"action": "deploy", "actor_id": 1} for _ in range(33)]
        accepted = await client.submit_actions(
            sid, "Multi0", [], "cached-retry-source", expected_tick=before.tick
        )
        check(accepted.accepted, "RETRY_SOURCE_ACCEPTED")

        stop = asyncio.Event()
        load_errors: list[str] = []
        reasons: dict[str, int] = {}

        async def malformed(index: int):
            return await client.submit_actions(
                sid, "Multi0", oversized, f"flood-bad-{index}",
                expected_tick=before.tick, timeout_s=10,
            )

        async def retry(index: int):
            return await client.submit_actions(
                sid, "Multi0", [], "cached-retry-source",
                expected_tick=before.tick, timeout_s=10,
            )

        async def sustained_load():
            batch = 0
            while not stop.is_set():
                results = await asyncio.gather(
                    *(malformed(batch * 20 + i) for i in range(20)),
                    return_exceptions=True,
                )
                for result in results:
                    if isinstance(result, Exception):
                        load_errors.append(type(result).__name__)
                    else:
                        reasons[result.reason] = reasons.get(result.reason, 0) + 1
                retry_results = await asyncio.gather(
                    *(retry(batch * 20 + i) for i in range(20)),
                    return_exceptions=True,
                )
                for result in retry_results:
                    if isinstance(result, Exception):
                        load_errors.append(type(result).__name__)
                    else:
                        reasons[result.reason] = reasons.get(result.reason, 0) + 1
                batch += 1

        load_task = asyncio.create_task(sustained_load())
        await asyncio.sleep(0.2)
        check(not load_task.done(), "FLOOD_OVERLAP_ACTIVE")
        started = time.monotonic()
        probe_latencies: list[float] = []
        probe_ticks: list[int] = []
        overlapped = 0
        while len(probe_latencies) < 100 or time.monotonic() - started < 30.0:
            if load_task.done():
                break
            probe_start = time.monotonic()
            opponent = await client.get_observation(
                sid, "Multi1", known_tick=before.tick, timeout_ms=2000
            )
            probe_latencies.append(time.monotonic() - probe_start)
            state = await client.get_match_state(sid)
            probe_ticks.append(int(state.tick))
            overlapped += 1
            if len(probe_latencies) >= 100 and time.monotonic() - started >= 30.0:
                break
            await asyncio.sleep(0.2)
        stop.set()
        await asyncio.gather(load_task, return_exceptions=True)
        after = await client.get_match_state(sid)
        elapsed = time.monotonic() - started
        print(
            f"overlapped flood: probes={overlapped} duration={elapsed:.2f}s "
            f"reasons={reasons} errors={len(load_errors)}"
        )
        check(not load_errors, "FLOOD_NO_TRANSPORT_ERRORS")
        check(reasons.get("too_many_commands", 0) > 0, "FLOOD_SHAPE_REJECTED")
        check(reasons.get("rate_limited", 0) > 0, "CACHED_RETRY_CONSUMES_BUDGET")
        check(overlapped >= 100, "FLOOD_PROBE_COUNT")
        check(max(probe_latencies) < 2.0, "OPPONENT_SERVICE_BOUNDED")
        check(after.tick > before.tick, "CLOCK_PROGRESSED_UNDER_FLOOD")
        check(any(tick > before.tick for tick in probe_ticks), "OPPONENT_PROGRESS_DURING_FLOOD")
    finally:
        await client.destroy_match(sid)


async def sync_flood(client: MatchClient) -> None:
    created = await client.create_match(
        MAP, BOTS, seed=32, real_time=False, max_ticks=50,
        player_ids=PLAYERS, timeout_s=30,
    )
    sid = created.session_id
    try:
        first = await client.submit_actions(sid, "Multi0", [], "sync-first", expected_tick=0)
        check(first.accepted, "SYNC_FIRST_ACCEPTED")
        duplicate = await client.submit_actions(
            sid, "Multi0", [], "sync-second", expected_tick=0
        )
        check(
            not duplicate.accepted and duplicate.reason == "already_submitted_for_tick",
            "SYNC_DUPLICATE_REJECTED",
        )
        oversized = [{"action": "deploy", "actor_id": 1} for _ in range(33)]
        flood_tasks = [
            asyncio.create_task(
                client.submit_actions(
                    sid, "Multi0", oversized, f"sync-bad-{i}",
                    expected_tick=0, timeout_s=10,
                )
            )
            for i in range(300)
        ]
        await asyncio.sleep(0.01)
        check(not all(task.done() for task in flood_tasks), "SYNC_FLOOD_OVERLAP_ACTIVE")
        probe_latencies = []
        for _ in range(20):
            probe_start = time.monotonic()
            await client.get_match_state(sid)
            await client.get_observation(
                sid, "Multi1", known_tick=-1, timeout_ms=2000
            )
            probe_latencies.append(time.monotonic() - probe_start)
        flood_results = await asyncio.gather(*flood_tasks, return_exceptions=True)
        flood_errors = [result for result in flood_results if isinstance(result, Exception)]
        flood_reasons: dict[str, int] = {}
        for result in flood_results:
            if not isinstance(result, Exception):
                flood_reasons[result.reason] = flood_reasons.get(result.reason, 0) + 1
        print("sync flood reasons:", flood_reasons, "errors:", len(flood_errors))
        check(not flood_errors, "SYNC_FLOOD_NO_TRANSPORT_ERRORS")
        check(flood_reasons.get("too_many_commands", 0) == 300, "SYNC_FLOOD_SHAPE_REJECTED")
        check(max(probe_latencies) < 2.0, "SYNC_OPPONENT_SERVICE_BOUNDED")
        second = await client.submit_actions(sid, "Multi1", [], "sync-third", expected_tick=0)
        check(second.accepted, "SYNC_OPPONENT_ACCEPTED")
        advanced = await client.advance_match(sid, "sync-flood-step", 5, expected_tick=0)
        check(advanced.accepted and advanced.tick == 5, "SYNC_ADVANCE_UNDER_FLOOD")
    finally:
        await client.destroy_match(sid)


async def main() -> int:
    client = MatchClient("127.0.0.1:9999")
    try:
        await realtime_flood(client)
        await sync_flood(client)
        print("INGRESS_SMOKE_OK")
        return 0
    finally:
        await client.close()


if __name__ == "__main__":
    try:
        raise SystemExit(asyncio.run(main()))
    except AssertionError as exc:
        print("INGRESS_SMOKE_FAILED", exc)
        sys.exit(1)
