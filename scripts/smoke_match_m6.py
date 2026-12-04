#!/usr/bin/env python3
"""M6 smoke test: clock, ownership, lifetime idempotency, receipts, execution.

Usage (local OpenRA daemon must be running on 127.0.0.1:9999):
    conda run -n openra python scripts/smoke_match_m6.py
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import grpc

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from openra_env.multi_agent.client import MatchClient
from openra_env.server.bridge_client import observation_to_dict


def check(condition: bool, label: str) -> None:
    if not condition:
        raise AssertionError(label)
    print(f"{label}_OK")


async def main() -> int:
    client = MatchClient("127.0.0.1:9999")
    session_id = ""
    try:
        # Invalid selection must fail before a running match is registered.
        try:
            await client.create_match(
                "singles.oramap",
                "Multi0:rl-agent,Multi1:rl-agent",
                seed=42,
                player_ids=["Multi0"],
                timeout_s=20,
            )
        except grpc.RpcError as exc:
            print(f"invalid player selection rejected: {exc.code().name}")
            check(exc.code() == grpc.StatusCode.UNAVAILABLE, "INVALID_SELECTION")
        else:
            raise AssertionError("single-player selection was accepted")

        created = await client.create_match(
            "singles.oramap",
            "Multi0:rl-agent,Multi1:rl-agent",
            seed=42,
            ticks_per_second=25,
            observation_interval=5,
            max_ticks=4000,
            fair_observation=True,
            reveal_spawns=False,
            player_ids=["Multi0", "Multi1"],
        )
        session_id = created.session_id
        players = [p.player_id for p in created.players]
        print(f"created match={session_id} players={players} seed={created.seed}")
        check(sorted(players) == ["Multi0", "Multi1"], "ROSTER")
        check(created.seed != 0, "RESOLVED_SEED")
        check(all(p.spawn_x == 0 and p.spawn_y == 0 for p in created.players), "SPAWN_HIDDEN")

        first = {}
        for pid in players:
            resp = await client.get_observation(session_id, pid, known_tick=-1, timeout_ms=10000)
            first[pid] = observation_to_dict(resp.observation)
            units = first[pid]["units"]
            print(
                f"tick0 {pid}: tick={resp.tick} units={[(u['actor_id'], u['type']) for u in units]} "
                f"buildings={[(b['actor_id'], b['type']) for b in first[pid]['buildings']]}"
            )

        # No action for 3 seconds: the server clock must keep advancing.
        await asyncio.sleep(3.0)
        after_idle = {}
        for pid in players:
            resp = await client.get_observation(
                session_id, pid, known_tick=first[pid]["tick"], timeout_ms=10000
            )
            after_idle[pid] = observation_to_dict(resp.observation)
            print(f"after 3s idle {pid}: tick={resp.tick} (delta={resp.tick - first[pid]['tick']})")
            check(resp.tick > first[pid]["tick"], f"CLOCK_{pid}")

        # Engine-side ownership boundary: Multi0 must not order Multi1's MCV.
        enemy_mcv = next((u for u in first[players[1]]["units"] if u["type"] == "mcv"), None)
        if enemy_mcv is not None:
            denied = await client.submit_actions(
                session_id,
                players[0],
                [{"action": "deploy", "actor_id": enemy_mcv["actor_id"]}],
                "smoke-ownership-denied",
                expected_tick=after_idle[players[0]]["tick"],
            )
            print(f"cross-owner deploy: accepted={denied.accepted} reason={denied.reason}")
            check(not denied.accepted, "OWNERSHIP")

        # Deploy both MCVs through the asynchronous action path.
        requests = {}
        request_commands = {}
        request_ticks = {}
        for pid in players:
            mcv = next((u for u in first[pid]["units"] if u["type"] == "mcv"), None)
            if mcv is None:
                raise AssertionError(f"{pid} has no MCV at tick 0")
            request_id = f"smoke-{pid}-deploy"
            command = [{"action": "deploy", "actor_id": mcv["actor_id"]}]
            requests[pid] = request_id
            request_commands[pid] = command
            request_ticks[pid] = after_idle[pid]["tick"]
            ack = await client.submit_actions(
                session_id,
                pid,
                command,
                request_id,
                expected_tick=after_idle[pid]["tick"],
            )
            print(f"deploy {pid}: accepted={ack.accepted} reason={ack.reason} tick={ack.tick}")
            check(ack.accepted, f"DEPLOY_{pid}")

        # Exceed the old 64-entry cache window, then retry the original payload.
        for index in range(70):
            filler = await client.submit_actions(
                session_id,
                players[0],
                [],
                f"smoke-filler-{index}",
                expected_tick=0,
            )
            if not filler.accepted:
                raise AssertionError(f"filler request {index} rejected: {filler.reason}")

        dup = await client.submit_actions(
            session_id,
            players[0],
            request_commands[players[0]],
            requests[players[0]],
            expected_tick=request_ticks[players[0]],
        )
        print(f"lifetime retry: accepted={dup.accepted} reason={dup.reason} tick={dup.tick}")
        check(dup.accepted and dup.reason == "queued", "IDEMPOTENCY")

        conflict = await client.submit_actions(
            session_id,
            players[0],
            [{"action": "deploy", "actor_id": 999999}],
            requests[players[0]],
            expected_tick=0,
        )
        print(f"request-id conflict: accepted={conflict.accepted} reason={conflict.reason} tick={conflict.tick}")
        check(not conflict.accepted and conflict.reason == "request_id_conflict", "REQUEST_CONFLICT")

        # Wait for the deployments to be applied and observable.
        observed = {}
        for _ in range(50):
            for pid in players:
                resp = await client.get_observation(
                    session_id,
                    pid,
                    known_tick=after_idle[pid]["tick"] if pid not in observed else observed[pid],
                    timeout_ms=1000,
                )
                observed[pid] = resp.tick
            state = await client.get_match_state(session_id)
            if state.tick >= 150:
                break
            await asyncio.sleep(0.1)

        for pid in players:
            resp = await client.get_observation(session_id, pid, known_tick=-1, timeout_ms=2000)
            obs = observation_to_dict(resp.observation)
            types = sorted({b["type"] for b in obs["buildings"]})
            print(f"after deploy {pid}: tick={resp.tick} buildings={types}")
            check("fact" in types, f"FACTORY_{pid}")

        # Execution receipts must be retrievable by request ID.
        found = None
        for _ in range(30):
            receipts = await client.get_receipts(session_id, players[0], after_sequence=0)
            found = next((r for r in receipts.receipts if r.request_id == requests[players[0]]), None)
            if found is not None:
                break
            await asyncio.sleep(0.1)
        check(found is not None, "RECEIPT")
        print(
            f"receipt {found.request_id}: sequence={found.sequence} status={found.status} "
            f"queued={found.queued_tick} applied={found.applied_tick} "
            f"results={[(r.index, r.accepted, r.reason) for r in found.results]}"
        )
        check(found.status in ("applied", "applied_with_rejections"), "RECEIPT_APPLIED")

        # The application-level token bucket must bound a burst of requests.
        limited = 0
        for index in range(80):
            ack = await client.submit_actions(
                session_id,
                players[0],
                [],
                f"smoke-rate-{index}",
                expected_tick=0,
            )
            if ack.reason == "rate_limited":
                limited += 1
        print(f"rate-limited requests: {limited}/80")
        check(limited > 0, "RATE_LIMITED")

        state = await client.get_match_state(session_id)
        print(
            f"match state: tick={state.tick} done={state.done} technical={state.technical_failure} "
            f"players={[p.player_id for p in state.players]}"
        )
        check(not state.technical_failure, "NO_TECHNICAL_FAILURE")
        return 0
    finally:
        if session_id:
            await client.destroy_match(session_id)
            print(f"destroyed match={session_id}")
        await client.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
