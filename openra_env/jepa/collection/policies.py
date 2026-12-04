"""Scripted policies for collecting diverse OpenRA trajectories.

The policies are intentionally simple state machines, not competitive bots.
They aim to cover economy, production, placement, movement, scouting, combat,
damage, and terminal states while keeping every action legal enough to make
progress. Each episode gets one policy variant and a seed so the dataset can
report behavioural coverage and reproduce the run.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional

from openra_env.game_data import get_building_stats
from openra_env.jepa.collection.adapter import CollectionAdapter
from openra_env.jepa.collection.config import CollectionConfig
from openra_env.jepa.collection.tasks import CollectionTask
from openra_env.models import ActionType, CommandModel

BARRACKS_TYPES = ("barr", "tent")
COMBAT_EXCLUDE = {"harv", "mcv"}


@dataclass
class Decision:
    commands: list[CommandModel]
    ticks: int
    phase: str


@dataclass(frozen=True)
class Profile:
    build_order: tuple[str, ...]
    desired: dict[str, int]
    attack_at: int
    guard: int
    infantry_target: int
    vehicle_target: int
    scout: bool = False
    random_actions: float = 0.0


PROFILES: dict[str, Profile] = {
    "balanced": Profile(
        build_order=("powr", "proc", "barracks", "weap", "powr", "proc"),
        desired={"powr": 2, "proc": 2, "barracks": 1, "weap": 1},
        attack_at=10, guard=4, infantry_target=10, vehicle_target=4,
    ),
    "infantry_rush": Profile(
        build_order=("powr", "barracks", "proc", "weap", "powr", "barracks"),
        desired={"powr": 2, "barracks": 2, "proc": 1, "weap": 1},
        attack_at=6, guard=2, infantry_target=14, vehicle_target=2,
    ),
    "vehicle_push": Profile(
        build_order=("powr", "proc", "weap", "powr", "proc", "weap"),
        desired={"powr": 2, "proc": 2, "weap": 2},
        attack_at=8, guard=3, infantry_target=4, vehicle_target=8,
    ),
    "defensive": Profile(
        build_order=(
            "powr", "proc", "barracks", "gun", "weap", "powr", "proc", "gun"
        ),
        desired={"powr": 2, "proc": 2, "barracks": 1, "gun": 2, "weap": 1},
        attack_at=12, guard=6, infantry_target=12, vehicle_target=3,
    ),
    "exploration": Profile(
        build_order=("powr", "proc", "barracks", "weap", "powr", "proc"),
        desired={"powr": 2, "proc": 2, "barracks": 1, "weap": 1},
        attack_at=8, guard=3, infantry_target=10, vehicle_target=4, scout=True,
    ),
    "legal_random": Profile(
        build_order=("powr", "proc", "barracks", "weap", "powr"),
        desired={"powr": 2, "proc": 2, "barracks": 1, "weap": 1},
        attack_at=10, guard=4, infantry_target=10, vehicle_target=4,
        random_actions=0.15,
    ),
}


def _profile_build_stages(profile: Profile) -> tuple[tuple[str, int], ...]:
    """Turn the ordered build list into explicit cumulative stage targets.

    ``build_order`` is a sequence, not a set: each occurrence raises the target
    count for that type. ``desired`` caps the count, so a repeated entry cannot
    exceed the profile's final intent.
    """
    occurrences: dict[str, int] = {}
    stages: list[tuple[str, int]] = []
    for raw_type in profile.build_order:
        occurrences[raw_type] = occurrences.get(raw_type, 0) + 1
        target = min(occurrences[raw_type], profile.desired.get(raw_type, 1))
        if stages and stages[-1] == (raw_type, target):
            continue
        # A capped repeat (e.g. balanced's second weapon factory) is already
        # satisfied by the earlier stage and must not become a new target.
        if any(
            existing_type == raw_type and target <= existing_target
            for existing_type, existing_target in stages
        ):
            continue
        stages.append((raw_type, target))
    return tuple(stages)


def _building_aliases(raw_type: str) -> tuple[str, ...]:
    if raw_type == "barracks":
        return BARRACKS_TYPES
    if raw_type in ("gun", "ftur"):
        return ("gun", "ftur", "pbox", "hbox")
    if raw_type == "powr":
        return ("powr", "apwr")
    return (raw_type,)


def _alias_count(counts: dict[str, int], raw_type: str) -> int:
    return sum(counts.get(name, 0) for name in _building_aliases(raw_type))


def _alias_queue_count(queued: dict[str, int], raw_type: str) -> int:
    return sum(queued.get(name, 0) for name in _building_aliases(raw_type))


class ScriptedPolicy:
    def __init__(self, cfg: CollectionConfig, task: CollectionTask):
        self.cfg = cfg
        self.task = task
        self.name = task.policy
        self.profile = PROFILES.get(task.policy, PROFILES["balanced"])
        self._build_stages = _profile_build_stages(self.profile)
        self.rng = random.Random(task.policy_seed)

        self._deploy_tick = -10_000
        self._last_train_tick = -10_000
        self._last_harvest_tick = -10_000
        self._last_attack_tick = -10_000
        self._place_attempt: dict[str, int] = {}
        self._guarded: set[int] = set()
        self._scout_id: Optional[int] = None
        self._last_unit_attack: dict[int, int] = {}
        self._last_unit_move: dict[int, int] = {}
        self._last_maneuver_tick = -10_000
        self._last_attack_move_tick = -10_000

    # ── public ──────────────────────────────────────────────────────

    def decide(self, adapter: CollectionAdapter, obs: dict) -> Decision:
        tick = int(obs.get("tick", 0) or 0)

        ready = self._place_ready(adapter, obs)
        if ready:
            return self._decision(ready, 1, "place", obs)

        deploy = self._deploy(obs, tick)
        if deploy:
            return self._decision([deploy], 25, "deploy", obs)

        build = self._build(obs)
        if build:
            return self._decision([build], 25, "build", obs)

        train = self._train(obs, tick)
        if train:
            return self._decision(train, 25, "train", obs)

        harvest = self._harvest(adapter, obs, tick)
        if harvest:
            return self._decision(harvest, 25, "harvest", obs)

        maneuver = self._maneuver(adapter, obs, tick)
        if maneuver:
            return self._decision(
                maneuver, self.cfg.movement_ticks, "maneuver", obs
            )

        combat, combat_phase = self._combat(adapter, obs, tick)
        if combat:
            ticks = (
                self.cfg.movement_ticks
                if combat_phase == "attack_move"
                else self._combat_ticks(obs)
            )
            return self._decision(combat, ticks, combat_phase, obs)

        if self.profile.random_actions and self.rng.random() < self.profile.random_actions:
            commands = self._random_action(adapter, obs)
            if commands:
                return self._decision(commands, 25, "random", obs)

        return self._decision([], self._idle_ticks(obs), "idle", obs)

    # ── building placement / construction ───────────────────────────

    def _place_ready(self, adapter: CollectionAdapter, obs: dict) -> list[CommandModel]:
        for item in obs.get("production") or []:
            if item.get("queue_type") not in ("Building", "Defense"):
                continue
            if float(item.get("progress", 0.0) or 0.0) < 0.99:
                continue
            building_type = item.get("item", "")
            candidates = adapter.placement_candidates(building_type, obs)
            if not candidates:
                return []
            attempt = self._place_attempt.get(building_type, 0)
            candidate = candidates[attempt % len(candidates)]
            self._place_attempt[building_type] = attempt + 1
            return [
                CommandModel(
                    action=ActionType.PLACE_BUILDING,
                    item_type=building_type,
                    target_x=int(candidate["cell_x"]),
                    target_y=int(candidate["cell_y"]),
                )
            ]
        return []

    def _deploy(self, obs: dict, tick: int) -> Optional[CommandModel]:
        if any(b.get("type") == "fact" for b in (obs.get("buildings") or [])):
            return None
        mcv = next((u for u in (obs.get("units") or []) if u.get("type") == "mcv"), None)
        if not mcv:
            return None
        if tick - self._deploy_tick < 250:
            return None
        self._deploy_tick = tick
        return CommandModel(action=ActionType.DEPLOY, actor_id=int(mcv["actor_id"]))

    def _build(self, obs: dict) -> Optional[CommandModel]:
        available = set(obs.get("available_production") or [])
        buildings = _counts(obs.get("buildings") or [])
        # Only building/defense queues block construction. An infantry or
        # vehicle queue must not prevent the next building from starting.
        queued = _building_queue_counts(obs.get("production") or [])
        if not buildings.get("fact"):
            return None
        if sum(queued.values()) > 0:
            return None

        economy = obs.get("economy") or {}
        # The engine pays from Cash + Resources (ore), not cash alone.
        funds = int(economy.get("cash", 0) or 0) + int(
            economy.get("ore", 0) or 0
        )
        for raw_type, target in self._build_stages:
            if _alias_count(buildings, raw_type) >= target:
                continue
            # Do not skip an unmet stage just because a later building is
            # available. The sequence is the build order; waiting for the
            # current prerequisite is intentional.
            building_type = self._resolve_building(raw_type, available)
            if not building_type:
                return None
            if _alias_queue_count(queued, raw_type) > 0:
                continue
            cost = int((get_building_stats(building_type) or {}).get("cost", 0))
            if cost and funds < cost:
                return None
            return CommandModel(action=ActionType.BUILD, item_type=building_type)
        return None

    @staticmethod
    def _resolve_building(building_type: str, available: set[str]) -> Optional[str]:
        if building_type == "barracks":
            return next((b for b in BARRACKS_TYPES if b in available), None)
        if building_type in ("gun", "ftur"):
            return next((b for b in ("gun", "ftur", "pbox", "hbox") if b in available), None)
        if building_type in available:
            return building_type
        # Some factions use apwr instead of powr.
        if building_type == "powr" and "apwr" in available:
            return "apwr"
        return None

    # ── production ──────────────────────────────────────────────────

    def _train(self, obs: dict, tick: int) -> list[CommandModel]:
        if tick - self._last_train_tick < 40:
            return []
        available = set(obs.get("available_production") or [])
        buildings = _counts(obs.get("buildings") or [])
        if not buildings.get("fact"):
            return []
        if len(obs.get("production") or []) >= 3:
            return []

        unit_counts = _counts(obs.get("units") or [])
        choices: list[str] = []

        has_barracks = any(buildings.get(t, 0) for t in BARRACKS_TYPES)
        if has_barracks and sum(unit_counts.get(t, 0) for t in ("e1", "e2", "e3", "e4")) < self.profile.infantry_target:
            for unit in ("e1", "e2", "e3"):
                if unit in available:
                    choices.append(unit)
                    break

        if buildings.get("weap", 0) and sum(
            unit_counts.get(t, 0) for t in ("1tnk", "2tnk", "3tnk", "jeep", "arty", "apc")
        ) < self.profile.vehicle_target:
            for unit in ("1tnk", "2tnk", "3tnk", "jeep", "arty"):
                if unit in available:
                    choices.append(unit)
                    break

        if not choices:
            return []
        self._last_train_tick = tick
        return [CommandModel(action=ActionType.TRAIN, item_type=unit) for unit in choices]

    # ── economy ─────────────────────────────────────────────────────

    def _harvest(self, adapter: CollectionAdapter, obs: dict, tick: int) -> list[CommandModel]:
        if tick - self._last_harvest_tick < 80:
            return []
        harvesters = [
            u for u in (obs.get("units") or [])
            if u.get("type") == "harv" and u.get("is_idle", True)
        ]
        if not harvesters:
            return []
        target = adapter.resource_target(obs)
        if not target:
            return []
        self._last_harvest_tick = tick
        return [
            CommandModel(
                action=ActionType.HARVEST,
                actor_id=int(u["actor_id"]),
                target_x=target[0],
                target_y=target[1],
            )
            for u in harvesters[:3]
        ]

    # ── combat and movement ─────────────────────────────────────────

    def _maneuver(
        self, adapter: CollectionAdapter, obs: dict, tick: int
    ) -> list[CommandModel]:
        """Move a small group to a waypoint when no enemy is visible.

        This supplies trajectories where a move order has a visible effect,
        instead of only re-issuing attack orders against a stationary target.
        """
        if tick - self._last_maneuver_tick < self.cfg.maneuver_cooldown:
            return []
        combat = [
            u for u in (obs.get("units") or [])
            if u.get("can_attack") and u.get("type") not in COMBAT_EXCLUDE
        ]
        if len(combat) < 3 or obs.get("visible_enemies"):
            return []

        map_info = obs.get("map_info") or {}
        width = int(map_info.get("width", 0) or 0)
        height = int(map_info.get("height", 0) or 0)
        if width <= 0 or height <= 0:
            return []
        base = adapter.base_cell(obs)
        enemy_x, enemy_y = adapter.enemy_estimate(obs)
        if base and tick % 2 == 0:
            target = (width // 2, height // 2)
        else:
            target = (enemy_x, enemy_y)
        if abs(target[0] - (base[0] if base else 0)) + abs(
            target[1] - (base[1] if base else 0)
        ) < 8:
            target = (width // 2, height // 2)

        candidates = [
            u for u in combat
            if tick - self._last_unit_move.get(int(u["actor_id"]), -10_000) >= 120
        ]
        if not candidates:
            return []
        self._last_maneuver_tick = tick
        commands = []
        for i, unit in enumerate(candidates[:8]):
            uid = int(unit["actor_id"])
            self._last_unit_move[uid] = tick
            commands.append(
                CommandModel(
                    action=ActionType.MOVE,
                    actor_id=uid,
                    target_x=max(0, min(width - 1, int(target[0]) + (i % 3) - 1)),
                    target_y=max(0, min(height - 1, int(target[1]) + (i // 3) - 1)),
                )
            )
        return commands

    def _combat(
        self, adapter: CollectionAdapter, obs: dict, tick: int
    ) -> tuple[list[CommandModel], str]:
        combat = [
            u for u in (obs.get("units") or [])
            if u.get("can_attack") and u.get("type") not in COMBAT_EXCLUDE
        ]
        if not combat:
            return [], "attack"

        fact = next((b for b in (obs.get("buildings") or []) if b.get("type") == "fact"), None)
        visible = (obs.get("visible_enemy_buildings") or []) + (obs.get("visible_enemies") or [])

        if visible:
            # Do not re-send the same attack order every few ticks. Units that
            # are already engaging should be allowed to fight; spamming orders
            # makes the recorded action look causal when it is mostly a no-op.
            candidates = [
                u for u in combat
                if tick - self._last_unit_attack.get(int(u["actor_id"]), -10_000)
                >= self.cfg.attack_cooldown
            ]
            target = min(
                visible,
                key=lambda e: (
                    float(e.get("hp_percent", 1.0) or 1.0),
                    0 if e in (obs.get("visible_enemy_buildings") or []) else 1,
                ),
            )
            target_id = int(target.get("actor_id", 0) or 0)
            target_x = int(target.get("cell_x", 0) or 0)
            target_y = int(target.get("cell_y", 0) or 0)
            if candidates and target_id:
                for unit in candidates[:12]:
                    self._last_unit_attack[int(unit["actor_id"])] = tick
                return (
                    [
                        CommandModel(
                            action=ActionType.ATTACK,
                            actor_id=int(u["actor_id"]),
                            target_actor_id=target_id,
                            # Keep the observed target cell in the command so
                            # action features remain grounded even when the
                            # reader only has the initial state context.
                            target_x=target_x,
                            target_y=target_y,
                        )
                        for u in candidates[:12]
                    ],
                    "attack",
                )
            return [], "attack"

        guard = combat[: self.profile.guard] if fact else []
        attackers = combat[self.profile.guard:] if fact else combat
        commands: list[CommandModel] = []

        if fact:
            for unit in guard:
                uid = int(unit["actor_id"])
                if uid not in self._guarded:
                    self._guarded.add(uid)
                    commands.append(
                        CommandModel(
                            action=ActionType.GUARD,
                            actor_id=uid,
                            target_actor_id=int(fact["actor_id"]),
                            target_x=int(fact.get("cell_x", 0) or 0),
                            target_y=int(fact.get("cell_y", 0) or 0),
                        )
                    )
            if commands:
                return commands, "guard"

        if (
            len(attackers) >= max(1, self.profile.attack_at - len(guard))
            and tick - self._last_attack_move_tick >= max(180, self.cfg.attack_cooldown * 3)
        ):
            self._last_attack_move_tick = tick
            enemy_x, enemy_y = adapter.enemy_estimate(obs)
            for unit in attackers[:10]:
                uid = int(unit["actor_id"])
                self._last_unit_attack[uid] = tick
                self._last_unit_move[uid] = tick
                commands.append(
                    CommandModel(
                        action=ActionType.ATTACK_MOVE,
                        actor_id=uid,
                        target_x=enemy_x,
                        target_y=enemy_y,
                    )
                )

        if self.profile.scout and not visible and len(combat) >= 2:
            scout = combat[-1]
            uid = int(scout["actor_id"])
            if self._scout_id != uid:
                self._scout_id = uid
                map_info = obs.get("map_info") or {}
                commands.append(
                    CommandModel(
                        action=ActionType.MOVE,
                        actor_id=uid,
                        target_x=int(map_info.get("width", 0)) // 2,
                        target_y=int(map_info.get("height", 0)) // 2,
                    )
                )

        return commands, "attack_move" if any(
            c.action == ActionType.ATTACK_MOVE for c in commands
        ) else "guard"

    def _random_action(self, adapter: CollectionAdapter, obs: dict) -> list[CommandModel]:
        units = [u for u in (obs.get("units") or []) if u.get("type") not in ("mcv",)]
        map_info = obs.get("map_info") or {}
        width = int(map_info.get("width", 0) or 1)
        height = int(map_info.get("height", 0) or 1)
        if not units:
            return []
        unit = self.rng.choice(units)
        return [
            CommandModel(
                action=ActionType.MOVE,
                actor_id=int(unit["actor_id"]),
                target_x=self.rng.randrange(max(1, width)),
                target_y=self.rng.randrange(max(1, height)),
            )
        ]

    # ── timing ──────────────────────────────────────────────────────

    def _combat_ticks(self, obs: dict) -> int:
        return max(1, min(50, self.cfg.combat_ticks))

    def _idle_ticks(self, obs: dict) -> int:
        if self._enemy_near(obs):
            return max(1, min(50, self.cfg.combat_ticks))
        if obs.get("production"):
            return max(1, min(500, self.cfg.normal_ticks))
        return max(1, min(500, self.cfg.idle_ticks))

    @staticmethod
    def _enemy_near(obs: dict) -> bool:
        enemies = (obs.get("visible_enemies") or []) + (obs.get("visible_enemy_buildings") or [])
        own = (obs.get("units") or []) + (obs.get("buildings") or [])
        if not enemies or not own:
            return False
        for enemy in enemies:
            ex, ey = int(enemy.get("cell_x", 0)), int(enemy.get("cell_y", 0))
            for unit in own:
                if abs(int(unit.get("cell_x", 0)) - ex) + abs(int(unit.get("cell_y", 0)) - ey) <= 20:
                    return True
        return False

    def _decision(self, commands: list[CommandModel], ticks: int, phase: str, obs: dict) -> Decision:
        if self._enemy_near(obs) and phase in ("attack", "guard"):
            ticks = min(ticks, max(1, self.cfg.combat_ticks))
        return Decision(commands=commands[:64], ticks=max(1, int(ticks)), phase=phase)


def _counts(items: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in items:
        key = item.get("type", "")
        counts[key] = counts.get(key, 0) + 1
    return counts


def _building_queue_counts(items: list[dict]) -> dict[str, int]:
    """Count queued placeable structures, ignoring unit production."""
    counts: dict[str, int] = {}
    for item in items:
        if item.get("queue_type") not in ("Building", "Defense"):
            continue
        key = item.get("item", "")
        counts[key] = counts.get(key, 0) + 1
    return counts


def make_policy(cfg: CollectionConfig, task: CollectionTask) -> ScriptedPolicy:
    if task.policy not in PROFILES:
        raise ValueError(f"Unknown policy {task.policy!r}; choose from {sorted(PROFILES)}")
    return ScriptedPolicy(cfg, task)
