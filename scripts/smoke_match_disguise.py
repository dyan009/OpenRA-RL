#!/usr/bin/env python3
"""Live disguise fairness smoke.

The map places a Multi1 spy next to a visible Multi0 rifle infantry. After the
spy disguises as the rifle infantry, Multi0 must not receive the spy as an
enemy with its true actor id/type/owner.
"""

from __future__ import annotations

import asyncio
import base64
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from openra_env.multi_agent.client import MatchClient
from openra_env.server.bridge_client import observation_to_dict

MAP = "m6-disguise-test.oramap"
BOTS = "Multi0:rl-agent,Multi1:rl-agent"
PLAYERS = ["Multi0", "Multi1"]


async def main() -> int:
    client = MatchClient("127.0.0.1:9999")
    try:
        created = await client.create_match(
            MAP,
            BOTS,
            seed=5,
            real_time=False,
            max_ticks=50,
            fair_observation=True,
            reveal_spawns=False,
            player_ids=PLAYERS,
        )
        session_id = created.session_id
        print("disguise match:", session_id)
        try:
            # Let shroud publish the first observation before selecting the
            # disguise target. A target that is not visible is correctly
            # rejected by the ownership boundary.
            for pid in PLAYERS:
                await client.submit_actions(
                    session_id, pid, [], f"disguise-warmup-{pid}", expected_tick=0
                )
            warmup = await client.advance_match(
                session_id, "disguise-warmup", 5, expected_tick=0
            )
            if not warmup.accepted:
                raise AssertionError(f"DISGUISE_WARMUP_REJECTED:{warmup.reason}")
            warm_tick = int(warmup.tick)

            initial = {}
            for pid in PLAYERS:
                resp = await client.get_observation(
                    session_id, pid, known_tick=-1, timeout_ms=3000
                )
                initial[pid] = observation_to_dict(resp.observation)
            own_spy = next(
                (u for u in initial["Multi1"]["units"] if u["type"].lower() == "spy"),
                None,
            )
            target = next(
                (u for u in initial["Multi0"]["units"] if u["type"].lower() == "e1"),
                None,
            )
            if own_spy is None or target is None:
                raise AssertionError("DISGUISE_FIXTURE_ACTORS_MISSING")
            before_enemies = initial["Multi0"].get("visible_enemies") or []
            if not any(u["actor_id"] == own_spy["actor_id"] for u in before_enemies):
                raise AssertionError("DISGUISE_PRE_STATE_NOT_VISIBLE")
            print(
                "spy", own_spy["actor_id"], "target", target["actor_id"],
                "target_cell", target["cell_x"], target["cell_y"],
                "visible_before=true",
            )

            ack = await client.submit_actions(
                session_id,
                "Multi1",
                [{
                    "action": "disguise",
                    "actor_id": own_spy["actor_id"],
                    "target_actor_id": target["actor_id"],
                }],
                "disguise-1",
                expected_tick=warm_tick,
            )
            print("disguise submit:", ack.accepted, ack.reason, ack.results)
            if not ack.accepted:
                raise AssertionError("DISGUISE_SUBMIT_REJECTED")

            for pid in PLAYERS:
                await client.submit_actions(
                    session_id, pid, [], f"disguise-step-{pid}", expected_tick=warm_tick
                )
            advanced = await client.advance_match(
                session_id, "disguise-step", 5, expected_tick=warm_tick
            )
            if not advanced.accepted:
                raise AssertionError(f"DISGUISE_ADVANCE_REJECTED:{advanced.reason}")

            resp = await client.get_observation(
                session_id, "Multi0", known_tick=-1, timeout_ms=3000
            )
            obs = observation_to_dict(resp.observation)
            enemies = obs.get("visible_enemies") or []
            leaked = [u for u in enemies if u["actor_id"] == own_spy["actor_id"]]
            wrong_type = [u for u in enemies if u["type"].lower() == "spy"]
            print("visible enemies:", [(u["actor_id"], u["type"], u["owner"]) for u in enemies])
            if leaked or wrong_type:
                raise AssertionError(
                    f"DISGUISE_LEAKED actor={leaked} type={wrong_type}"
                )

            # If the apparent owner is the viewer, the spy contributes no
            # enemy density at its cell either.
            width = int(obs["map_info"]["width"])
            channels = int(obs["spatial_channels"])
            raw = base64.b64decode(obs["spatial_map"])
            values = struct.unpack(f"<{len(raw) // 4}f", raw)
            x, y = int(own_spy["cell_x"]), int(own_spy["cell_y"])
            density = values[(y * width + x) * channels + 8]
            print("disguise cell enemy density:", density)
            if density != 0.0:
                raise AssertionError("DISGUISE_LEAKED_THROUGH_TENSOR")

            print("DISGUISE_VISIBILITY_OK")
            return 0
        finally:
            await client.destroy_match(session_id)
    finally:
        await client.close()


if __name__ == "__main__":
    try:
        raise SystemExit(asyncio.run(main()))
    except AssertionError as exc:
        print("DISGUISE_VISIBILITY_FAILED", exc)
        sys.exit(1)
