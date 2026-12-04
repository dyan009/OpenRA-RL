"""Deterministic scripted policy for M6 tests and LLM-vs-script matches."""

from __future__ import annotations

from typing import Any, Optional

COMBAT_TYPES_EXCLUDE = {"harv", "mcv"}
BARRACKS_TYPES = ("barr", "tent")
POWER_TYPES = ("powr", "apwr")


class ScriptPolicy:
    """A small state machine that can deploy, build, train and attack."""

    def __init__(
        self,
        name: str = "script",
        attack: bool = True,
        army_size: int = 16,
        attack_interval_ticks: int = 120,
        target_units_first: bool = False,
        build_army: bool = True,
        surrender_at_tick: int = 0,
    ):
        self.name = name
        self.attack = attack
        self.army_size = army_size
        self.attack_interval_ticks = attack_interval_ticks
        self.target_units_first = target_units_first
        self.build_army = build_army
        self.surrender_at_tick = surrender_at_tick
        self._surrendered = False
        self.next_decision_tick = 0
        self.last_attack_tick = -10_000
        self.last_place_tick: dict[str, int] = {}
        self.last_build_tick: dict[str, int] = {}

    async def decide(self, obs: dict[str, Any]) -> list[dict]:
        tick = int(obs.get("tick", 0) or 0)
        if (
            self.surrender_at_tick > 0
            and not self._surrendered
            and tick >= self.surrender_at_tick
        ):
            self._surrendered = True
            return [{"action": "surrender"}]
        if tick < self.next_decision_tick:
            return []
        self.next_decision_tick = tick + 10

        units = list(obs.get("units") or [])
        buildings = list(obs.get("buildings") or [])
        production = list(obs.get("production") or [])
        available = set(obs.get("available_production") or [])
        economy = obs.get("economy") or {}

        unit_types: dict[str, list[dict]] = {}
        for unit in units:
            unit_types.setdefault(str(unit.get("type", "")), []).append(unit)
        building_types: dict[str, list[dict]] = {}
        for building in buildings:
            building_types.setdefault(str(building.get("type", "")), []).append(building)

        commands: list[dict] = []

        # 1. Deploy the starting MCV.
        if "fact" not in building_types and unit_types.get("mcv"):
            commands.append({"action": "deploy", "actor_id": unit_types["mcv"][0]["actor_id"]})
            return commands

        # 2. Place completed buildings (server auto-finds a valid cell when x/y=0).
        for item in production:
            if item.get("progress", 0) < 0.999:
                continue
            if item.get("queue_type") not in ("Building", "Defense"):
                continue
            item_type = str(item.get("item", ""))
            if not item_type:
                continue
            if tick - self.last_place_tick.get(item_type, -10_000) < 25:
                continue
            self.last_place_tick[item_type] = tick
            commands.append({"action": "place_building", "item_type": item_type})

        if commands:
            return commands

        # 3. Build economy and production. Allied and Soviet factions use
        # different barracks/power actor names, so match both aliases.
        queued_items = {str(p.get("item", "")) for p in production}
        specs = [
            ("power", POWER_TYPES, 2 if tick > 1200 else 1),
            ("refinery", ("proc",), 2 if tick > 1200 else 1),
            ("barracks", BARRACKS_TYPES, 1),
            ("factory", ("weap",), 1),
        ]
        for _, aliases, target in specs:
            count = sum(len(building_types.get(name, [])) for name in aliases)
            if count >= target:
                continue
            candidate = next((name for name in aliases if name in available), None)
            if candidate is None or candidate in queued_items:
                continue
            if tick - self.last_build_tick.get(candidate, -10_000) < 50:
                continue

            power_balance = int(economy.get("power_provided", 0)) - int(economy.get("power_drained", 0))
            if candidate in POWER_TYPES and power_balance > 40:
                continue
            self.last_build_tick[candidate] = tick
            commands.append({"action": "build", "item_type": candidate})
            break

        # 4. Harvesters and army.
        has_barracks = any(name in building_types for name in BARRACKS_TYPES)
        if not commands:
            if not unit_types.get("harv") and "harv" in available and "proc" in building_types:
                commands.append({"action": "train", "item_type": "harv"})
            elif self.build_army and has_barracks and "e1" in available:
                infantry = sum(
                    len(unit_types.get(t, []))
                    for t in ("e1", "e3", "e2", "e4")
                )
                queued_infantry = sum(
                    1 for item in production
                    if str(item.get("item", "")) in ("e1", "e3", "e2", "e4")
                )
                if infantry + queued_infantry < 12 and queued_infantry < 2:
                    commands.append({"action": "train", "item_type": "e1"})
            if self.build_army and not commands and "weap" in building_types:
                vehicles = sum(len(unit_types.get(t, [])) for t in ("1tnk", "2tnk", "3tnk", "4tnk", "jeep"))
                queued_vehicles = sum(
                    1 for item in production
                    if str(item.get("item", "")) in ("1tnk", "2tnk", "3tnk", "4tnk", "jeep")
                )
                if vehicles + queued_vehicles < 8 and queued_vehicles < 2:
                    for candidate in ("2tnk", "1tnk", "3tnk"):
                        if candidate in available:
                            commands.append({"action": "train", "item_type": candidate})
                            break

        # 5. Send idle harvesters to ore.
        if not commands:
            for harv in unit_types.get("harv", []):
                if harv.get("is_idle"):
                    commands.append({"action": "harvest", "actor_id": harv["actor_id"]})
                    break

        # 6. Attack once enough combat units exist. Do not wait for an empty
        # production turn; sustained pressure is what actually ends a match.
        combat = [
            unit
            for unit in units
            if unit.get("can_attack") and str(unit.get("type", "")) not in COMBAT_TYPES_EXCLUDE
        ]
        if (
            self.attack
            and len(combat) >= self.army_size
            and tick - self.last_attack_tick > self.attack_interval_ticks
        ):
            self.last_attack_tick = tick
            target = self._choose_target(obs, buildings, self.target_units_first)
            for unit in combat[:24]:
                if target and target.get("actor_id"):
                    commands.append(
                        {
                            "action": "attack",
                            "actor_id": unit["actor_id"],
                            "target_actor_id": target["actor_id"],
                        }
                    )
                else:
                    # Clear contacts with attack-move, otherwise move directly
                    # to the known enemy base. Visible buildings are attacked on
                    # the next decision once they are in range.
                    action = "attack_move" if obs.get("visible_enemies") else "move"
                    commands.append(
                        {
                            "action": action,
                            "actor_id": unit["actor_id"],
                            "target_x": target["cell_x"],
                            "target_y": target["cell_y"],
                        }
                    )

        return commands[:24]

    @staticmethod
    def _choose_target(
        obs: dict[str, Any], buildings: list[dict], units_first: bool = False
    ) -> Optional[dict]:
        # Prefer actually visible targets. The base estimate is only a fallback
        # for scouting; otherwise units walk past buildings without attacking.
        enemy_buildings = list(obs.get("visible_enemy_buildings") or [])
        enemy_units = list(obs.get("visible_enemies") or [])
        if units_first and enemy_units:
            return enemy_units[0]
        if enemy_buildings:
            return enemy_buildings[0]
        if enemy_units:
            return enemy_units[0]

        base_estimate = obs.get("enemy_base_estimate")
        if base_estimate:
            return {"cell_x": base_estimate["x"], "cell_y": base_estimate["y"]}

        map_info = obs.get("map_info") or {}
        width = int(map_info.get("width", 0) or 0)
        height = int(map_info.get("height", 0) or 0)
        positions = [
            (int(b.get("cell_x", 0)), int(b.get("cell_y", 0)))
            for b in buildings
        ] + [(int(u.get("cell_x", 0)), int(u.get("cell_y", 0))) for u in (obs.get("units") or [])]
        if not positions or width <= 0 or height <= 0:
            return None
        base_x = sum(p[0] for p in positions) // len(positions)
        base_y = sum(p[1] for p in positions) // len(positions)
        return {
            "cell_x": max(2, min(width - 2, width - base_x)),
            "cell_y": max(2, min(height - 2, height - base_y)),
        }
