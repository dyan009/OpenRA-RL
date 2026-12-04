#!/usr/bin/env python3
"""Live fairness smoke: an undetected cloaked actor must not leak through the tensor."""

from __future__ import annotations

import asyncio
import base64
import struct
import sys

from openra_env.multi_agent.client import MatchClient
from openra_env.server.bridge_client import observation_to_dict

MAP = "m6-cloak-test.oramap"
BOTS = "Multi0:rl-agent,Multi1:rl-agent"
PLAYERS = ["Multi0", "Multi1"]
CLOAK_CELL = (15, 18)


async def main() -> int:
    client = MatchClient("127.0.0.1:9999")
    try:
        created = await client.create_match(
            MAP,
            BOTS,
            seed=3,
            real_time=False,
            max_ticks=500,
            fair_observation=True,
            reveal_spawns=False,
            player_ids=PLAYERS,
        )
        session_id = created.session_id
        print("cloak match:", session_id)
        try:
            tick = 0
            while tick < 500:
                for player in PLAYERS:
                    await client.submit_actions(
                        session_id,
                        player,
                        [],
                        f"cloak-{tick}-{player}",
                        expected_tick=tick,
                    )
                advance = await client.advance_match(
                    session_id, f"cloak-step-{tick}", 5, expected_tick=tick
                )
                if not advance.accepted:
                    raise AssertionError(f"advance rejected: {advance.reason}")
                tick = int(advance.tick)
                if advance.done:
                    break

            response = await client.get_observation(
                session_id, "Multi0", known_tick=-1, timeout_ms=2000
            )
            obs = observation_to_dict(response.observation)
            width = int(obs["map_info"]["width"])
            channels = int(obs["spatial_channels"])
            raw = base64.b64decode(obs["spatial_map"])
            values = struct.unpack(f"<{len(raw) // 4}f", raw)
            x, y = CLOAK_CELL
            index = (y * width + x) * channels
            fog = values[index + 4]
            enemy_unit_density = values[index + 8]
            visible = [
                (unit["type"], unit["cell_x"], unit["cell_y"])
                for unit in obs["visible_enemies"]
            ]
            print(
                f"cell={CLOAK_CELL} fog={fog} enemy_unit_density={enemy_unit_density} "
                f"visible_enemies={visible}"
            )
            if fog != 1.0:
                raise AssertionError("CLOAK_CELL_NOT_VISIBLE")
            if enemy_unit_density != 0.0:
                raise AssertionError("CLOAK_LEAKED_THROUGH_TENSOR")
            if any(unit[0] == "thf" for unit in visible):
                raise AssertionError("CLOAK_LEAKED_THROUGH_ENTITIES")
            print("CLOAK_VISIBILITY_OK")
            return 0
        finally:
            await client.destroy_match(session_id)
    finally:
        await client.close()


if __name__ == "__main__":
    try:
        raise SystemExit(asyncio.run(main()))
    except AssertionError as exc:
        print("CLOAK_VISIBILITY_FAILED", exc)
        sys.exit(1)
