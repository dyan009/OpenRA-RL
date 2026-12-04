"""Local Qwen (OpenAI-compatible) policy for real-time Agent-vs-Agent play."""

from __future__ import annotations

import json
import logging
import re
import time
from collections import Counter
from typing import Any

import httpx

from .config import LLMSettings, PROFILE_DEMO, PROFILE_PURE

logger = logging.getLogger(__name__)


class LLMPolicyError(RuntimeError):
    """The model failed and the configured policy is to abort technically."""

_ALLOWED_ACTIONS = {
    "no_op",
    "move",
    "attack_move",
    "attack",
    "stop",
    "harvest",
    "build",
    "train",
    "deploy",
    "sell",
    "repair",
    "place_building",
    "cancel_production",
    "set_rally_point",
    "guard",
    "set_stance",
    "enter_transport",
    "unload",
    "power_down",
    "set_primary",
    "surrender",
}

_SYSTEM_PROMPT = """You are {name}, a commander in Red Alert (OpenRA). You control ONLY the player {player_id}.
The match runs in real time on a server clock. You receive a fresh observation whenever one is available. Return ONE decision now.

Return exactly one JSON object, no markdown and no explanation:
{{"commands":[{{"action":"deploy","actor_id":123}}]}}

Allowed actions and fields:
- deploy: actor_id (your MCV)
- build: item_type (a building from available_production)
- train: item_type (a unit from available_production)
- place_building: item_type (a completed Building/Defense item; server auto-places if x/y omitted)
- move: actor_id, target_x, target_y
- attack_move: actor_id, target_x, target_y
- attack: actor_id, target_actor_id (visible enemy) OR actor_id, target_x, target_y
- harvest: actor_id (optional target_x/target_y)
- stop: actor_id
- set_rally_point: actor_id, target_x, target_y
- sell / repair / power_down / set_primary: actor_id
- guard / enter_transport: actor_id, target_actor_id
- cancel_production: item_type

Rules:
1. NEVER use fast_advance; the server owns the clock.
2. Only use actor_id values from your own units/buildings in the observation.
3. Prefer item_type values present in available_production.
4. `deploy` transforms an MCV into a Construction Yard.
5. `build`/`train` use available_production; `place_building` places a completed building.
6. `attack`, `attack_move`, `move`, `stop`, `harvest` and the other listed actions are available.
7. Maximum 32 commands. If nothing is useful, return {{"commands":[]}}.
8. Use only information present in the observation; no hidden enemy state.
9. Read production_items and queued_items. NEVER queue a building that is already in production.
{profile_rules}
"""


def _strip_json(text: str) -> str:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        return text[start : end + 1]
    return text


def _normalize_commands(raw: Any, max_commands: int = 32) -> list[dict]:
    if isinstance(raw, dict):
        raw = raw.get("commands", [])
    if not isinstance(raw, list):
        return []

    commands: list[dict] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        action = str(item.get("action", "")).strip().lower()
        if action not in _ALLOWED_ACTIONS or action == "no_op":
            continue

        command: dict[str, Any] = {"action": action}
        for key in ("actor_id", "target_actor_id", "target_x", "target_y", "ticks"):
            if key in item and item[key] is not None:
                try:
                    command[key] = int(item[key])
                except (TypeError, ValueError):
                    pass
        if item.get("item_type"):
            command["item_type"] = str(item["item_type"]).strip()
        if item.get("queued"):
            command["queued"] = True

        if action in {"build", "train", "place_building", "cancel_production"} and not command.get("item_type"):
            continue
        if action in {"move", "attack_move"} and ("target_x" not in command or "target_y" not in command):
            continue
        if action in {"deploy", "stop", "harvest", "sell", "repair", "unload", "power_down", "set_primary"}:
            if "actor_id" not in command:
                continue
        if action in {"attack", "guard", "enter_transport"} and "actor_id" not in command:
            continue

        commands.append(command)
        if len(commands) >= max_commands:
            break

    return commands


def sanitize_commands(
    commands: list[dict], obs: dict[str, Any], limit: int = 32, profile: str = PROFILE_PURE
) -> list[dict]:
    """Apply observation-based legality/duplicate checks.

    The pure profile never chooses or drops a command for strategic reasons.
    Guided/demo retain the legacy strategy caps and cash heuristics.
    """
    production = list(obs.get("production") or [])
    queued_items = {str(p.get("item", "")) for p in production if p.get("item")}
    queued_counts = Counter(str(p.get("item", "")) for p in production if p.get("item"))
    completed_items = {
        str(p.get("item", ""))
        for p in production
        if float(p.get("progress", 0) or 0) >= 0.999
        and p.get("queue_type") in ("Building", "Defense")
    }
    available = set(obs.get("available_production") or [])
    building_counts = Counter(str(b.get("type", "")) for b in (obs.get("buildings") or []))
    cash = int((obs.get("economy") or {}).get("cash", 0) or 0)
    caps = {"powr": 2, "apwr": 2, "proc": 2, "barr": 1, "tent": 1, "weap": 1}
    demo = profile == PROFILE_DEMO

    out: list[dict] = []
    seen_build: set[tuple[str, str]] = set()
    for command in commands:
        action = str(command.get("action", ""))
        item = str(command.get("item_type", ""))

        if action in ("build", "train", "place_building", "cancel_production"):
            build_key = (action, item)
            if build_key in seen_build:
                continue
            seen_build.add(build_key)

        # Legality against the observation (not strategy).
        if action in ("build", "train") and available and item not in available:
            continue
        if action == "place_building" and item not in completed_items:
            continue
        if action == "build" and item in queued_items:
            continue

        if demo:
            if action == "build" and building_counts.get(item, 0) >= caps.get(item, 1):
                continue
            if action == "deploy" and building_counts.get("fact", 0) > 0:
                continue
            if action == "train" and queued_counts.get(item, 0) >= 4:
                continue
            if action == "train" and cash < 25:
                continue
            if action == "build" and cash < 50:
                continue

        out.append(command)
        if len(out) >= limit:
            break

    return out


class LLMPolicy:
    """One independent LLM commander with its own conversation history."""

    def __init__(self, player_id: str, name: str, settings: LLMSettings):
        self.player_id = player_id
        self.name = name
        self.settings = settings
        if settings.is_pure:
            profile_rules = "10. Choose your opening, production and combat strategy yourself."
        elif settings.is_guided:
            profile_rules = (
                "10. A typical opening is deploy, power (powr), refinery (proc), barracks (barr/tent), war factory (weap).\n"
                "11. recommended_next is a non-binding suggestion.\n"
                "12. If recommended_next is \"attack\", consider attacking with your army."
            )
        else:
            profile_rules = (
                "10. A typical opening is deploy, power (powr), refinery (proc), barracks (barr/tent), war factory (weap).\n"
                "11. Respect building_counts: at most 2 powr, 2 proc, 1 barracks (barr/tent), 1 weap.\n"
                "12. Follow recommended_next unless you have a concrete reason to do something else.\n"
                "13. If production_items shows a building at 100% (completed_items), place it before anything else.\n"
                "14. If recommended_next is \"attack\", issue attack_move toward attack_target."
            )

        self._system = _SYSTEM_PROMPT.format(
            name=name, player_id=player_id, profile_rules=profile_rules
        )
        self._history: list[dict[str, str]] = []
        self._last_nudge_tick = -10_000
        self.last_trace: dict[str, Any] = {}
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(settings.timeout_s, connect=10.0),
            headers=self._headers(),
        )

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.settings.api_key:
            headers["Authorization"] = f"Bearer {self.settings.api_key}"
        return headers

    @property
    def _endpoint(self) -> str:
        base = self.settings.base_url.rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        if base.endswith("/v1"):
            return base + "/chat/completions"
        return base + "/v1/chat/completions"

    async def close(self) -> None:
        await self._client.aclose()

    async def decide(self, obs: dict[str, Any]) -> list[dict]:
        state = self._compact_state(obs)
        user_message = (
            "Current observation. Decide now and return only the JSON object.\n"
            + json.dumps(state, separators=(",", ":"))
        )

        history_limit = self.settings.max_history_turns * 2
        messages = [{"role": "system", "content": self._system}]
        if history_limit > 0:
            messages.extend(self._history[-history_limit:])
        messages.append({"role": "user", "content": user_message})

        content = await self._complete(messages)
        if content is None:
            return self._handle_failure(messages, "llm_request_failed", None)
        commands = self._parse(content)
        repair_used = False
        repair_content = None
        raw_parsed = list(commands or [])
        raw_count = len(commands or [])

        # One bounded repair attempt if the model returned non-JSON.
        if commands is None and content:
            repair_used = True
            repair = messages + [
                {"role": "assistant", "content": content[:2000]},
                {
                    "role": "user",
                    "content": "Your reply was not valid JSON. Return ONLY a JSON object with a commands array.",
                },
            ]
            repair_content = await self._complete(repair)
            commands = self._parse(repair_content)
            raw_parsed = list(commands or [])
            raw_count = len(commands or [])

        if commands is None:
            return self._handle_failure(messages, "llm_invalid_json", content)

        sanitized = sanitize_commands(
            commands, obs, limit=32, profile=self.settings.profile
        )
        commands = self._maybe_attack_nudge(sanitized, obs)
        injected = commands[len(sanitized) :] if len(commands) > len(sanitized) else []
        self.last_trace = {
            "profile": self.settings.profile,
            "raw_commands": raw_count,
            "raw_command_list": raw_parsed,
            "sanitized_commands": len(sanitized),
            "sanitized_command_list": sanitized,
            "injected_commands": len(injected),
            "injected_command_list": injected,
            "repair_used": repair_used,
            "repair_content": (repair_content or "")[:4000],
            "raw_content": (content or "")[:4000],
        }
        if len(sanitized) != raw_count or len(commands) != len(sanitized):
            logger.info(
                "[%s] command filter profile=%s raw=%d sanitized=%d injected=%d",
                self.player_id,
                self.settings.profile,
                raw_count,
                len(sanitized),
                len(commands) - len(sanitized),
            )

        # Keep a small, independent history per player.
        self._history.append({"role": "user", "content": user_message})
        self._history.append({"role": "assistant", "content": content or "{}"})
        limit = self.settings.max_history_turns * 2
        if limit <= 0:
            self._history = []
        elif len(self._history) > limit:
            self._history = self._history[-limit:]

        logger.info("[%s] decided %d commands", self.player_id, len(commands))
        return commands

    def _handle_failure(
        self, messages: list[dict[str, str]], error: str, content: str | None
    ) -> list[dict]:
        self.last_trace = {
            "profile": self.settings.profile,
            "failure": error,
            "failure_policy": self.settings.on_failure,
            "raw_command_list": [],
            "sanitized_command_list": [],
            "injected_command_list": [],
            "injected_commands": 0,
            "raw_content": (content or "")[:4000],
        }
        logger.warning("[%s] policy failure: %s (%s)", self.player_id, error,
            self.settings.on_failure)
        if self.settings.on_failure == "noop":
            return []
        raise LLMPolicyError(f"{self.player_id}: {error}")

    def _parse(self, content: str | None) -> list[dict] | None:
        if not content:
            return None
        try:
            payload = json.loads(_strip_json(content))
        except Exception:
            logger.warning("[%s] invalid JSON: %s", self.player_id, (content or "")[:300])
            return None
        return _normalize_commands(payload)

    async def _complete(self, messages: list[dict[str, str]]) -> str | None:
        payload: dict[str, Any] = {
            "model": self.settings.model,
            "messages": messages,
            "temperature": self.settings.temperature,
            "top_p": self.settings.top_p,
            "max_tokens": self.settings.max_tokens,
        }
        if self.settings.enable_thinking is False:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        payload.update(self.settings.extra_body or {})

        started = time.monotonic()
        try:
            response = await self._client.post(self._endpoint, json=payload)
            response.raise_for_status()
            data = response.json()
            choice = data["choices"][0]["message"]
            content = choice.get("content")
            if not content:
                content = choice.get("reasoning")
            logger.info(
                "[%s] LLM %.2fs, finish=%s, chars=%d",
                self.player_id,
                time.monotonic() - started,
                data["choices"][0].get("finish_reason"),
                len(content or ""),
            )
            return content
        except Exception as exc:
            logger.warning("[%s] LLM request failed: %s", self.player_id, exc)
            return None

    def _maybe_attack_nudge(self, commands: list[dict], obs: dict[str, Any]) -> list[dict]:
        if not self.settings.is_demo or not self.settings.attack_nudge:
            return commands
        if any(c.get("action") in ("attack", "attack_move") for c in commands):
            return commands

        combat = [
            u for u in (obs.get("units") or [])
            if u.get("can_attack") and str(u.get("type", "")) not in ("harv", "mcv")
        ]
        tick = int(obs.get("tick", 0) or 0)
        if len(combat) < self.settings.attack_nudge_min_units:
            return commands
        if tick - self._last_nudge_tick < 250:
            return commands

        target = self._attack_target(obs, obs.get("buildings") or [], obs.get("units") or [])
        if not target:
            return commands

        self._last_nudge_tick = tick
        nudged = list(commands)
        for unit in combat[:24]:
            nudged.append(
                {
                    "action": "attack_move",
                    "actor_id": unit["actor_id"],
                    "target_x": target["x"],
                    "target_y": target["y"],
                }
            )
        logger.info("[%s] attack nudge at tick %d with %d units", self.player_id, tick, len(combat))
        return nudged[:24]

    @staticmethod
    def _cell(item: dict[str, Any]) -> tuple[Any, Any]:
        return (
            item.get("x", item.get("cell_x")),
            item.get("y", item.get("cell_y")),
        )

    @classmethod
    def _attack_target(cls, obs: dict[str, Any], buildings: list[dict], units: list[dict]) -> dict | None:
        base_estimate = obs.get("enemy_base_estimate")
        if base_estimate:
            return {"x": base_estimate["x"], "y": base_estimate["y"], "actor_id": 0}

        enemy_buildings = list(obs.get("visible_enemy_buildings") or [])
        if enemy_buildings:
            x, y = cls._cell(enemy_buildings[0])
            return {"x": x, "y": y, "actor_id": enemy_buildings[0].get("actor_id")}
        enemy_units = list(obs.get("visible_enemies") or [])
        if enemy_units:
            x, y = cls._cell(enemy_units[0])
            return {"x": x, "y": y, "actor_id": enemy_units[0].get("actor_id")}
        map_info = obs.get("map_info") or {}
        width = int(map_info.get("width", 0) or 0)
        height = int(map_info.get("height", 0) or 0)
        positions = [(int(cls._cell(b)[0] or 0), int(cls._cell(b)[1] or 0)) for b in buildings]
        positions += [(int(cls._cell(u)[0] or 0), int(cls._cell(u)[1] or 0)) for u in units]
        if not positions or width <= 0 or height <= 0:
            return None
        base_x = sum(p[0] for p in positions) // len(positions)
        base_y = sum(p[1] for p in positions) // len(positions)
        return {
            "x": max(2, min(width - 2, width - base_x)),
            "y": max(2, min(height - 2, height - base_y)),
            "actor_id": 0,
        }

    @staticmethod
    def _recommended_next(
        building_counts: Counter,
        unit_counts: Counter,
        production_items: list[str],
        completed_items: list[str],
        available: set[str],
    ) -> str:
        if completed_items:
            return f"place_building {completed_items[0]}"
        if building_counts.get("fact", 0) == 0 and unit_counts.get("mcv", 0) > 0:
            return "deploy"
        if building_counts.get("powr", 0) + building_counts.get("apwr", 0) == 0:
            return "build powr"
        if building_counts.get("proc", 0) == 0:
            return "build proc"
        if building_counts.get("barr", 0) + building_counts.get("tent", 0) == 0:
            for candidate in ("tent", "barr"):
                if candidate in available:
                    return f"build {candidate}"
            return "build barracks"
        if building_counts.get("weap", 0) == 0:
            return "build weap"
        infantry = sum(unit_counts.get(t, 0) for t in ("e1", "e2", "e3", "e4"))
        vehicles = sum(unit_counts.get(t, 0) for t in ("1tnk", "2tnk", "3tnk", "4tnk", "jeep"))
        if infantry < 6:
            return "train e1"
        if vehicles < 3:
            return "train 2tnk or 1tnk"
        if infantry + vehicles >= 8:
            return "attack"
        return "economy"

    def _compact_state(self, obs: dict[str, Any]) -> dict[str, Any]:
        units = [
            {
                "id": u.get("actor_id"),
                "type": u.get("type"),
                "x": u.get("cell_x"),
                "y": u.get("cell_y"),
                "hp": round(float(u.get("hp_percent", 1.0) or 0.0), 2),
                "idle": bool(u.get("is_idle")),
                "can_attack": bool(u.get("can_attack")),
            }
            for u in (obs.get("units") or [])[:60]
        ]
        buildings = [
            {
                "id": b.get("actor_id"),
                "type": b.get("type"),
                "x": b.get("cell_x"),
                "y": b.get("cell_y"),
                "hp": round(float(b.get("hp_percent", 1.0) or 0.0), 2),
                "producing": b.get("producing_item") or "",
                "can_produce": list(b.get("can_produce") or [])[:40],
            }
            for b in (obs.get("buildings") or [])[:40]
        ]
        building_counts = Counter(b["type"] for b in buildings)
        unit_counts = Counter(u["type"] for u in units)
        production = list(obs.get("production") or [])
        production_items = [str(p.get("item", "")) for p in production]
        completed_items = [
            str(p.get("item", ""))
            for p in production
            if float(p.get("progress", 0) or 0) >= 0.999
            and p.get("queue_type") in ("Building", "Defense")
        ]
        recommended = None
        attack_target = None
        if not self.settings.is_pure:
            recommended = self._recommended_next(
                building_counts, unit_counts, production_items, completed_items,
                set(obs.get("available_production") or []),
            )
            attack_target = self._attack_target(obs, buildings, units)
        state = {
            "tick": obs.get("tick", 0),
            "you": self.player_id,
            "map": obs.get("map_info") or {},
            "economy": obs.get("economy") or {},
            "military": obs.get("military") or {},
            "building_counts": dict(building_counts),
            "unit_counts": dict(unit_counts),
            "production_items": production_items,
            "completed_items": completed_items,
            "queued_items": production_items,
            "units": units,
            "buildings": buildings,
            "production": (obs.get("production") or [])[:20],
            "visible_enemies": [
                {
                    "id": u.get("actor_id"),
                    "type": u.get("type"),
                    "x": u.get("cell_x"),
                    "y": u.get("cell_y"),
                    "hp": round(float(u.get("hp_percent", 1.0) or 0.0), 2),
                }
                for u in (obs.get("visible_enemies") or [])[:30]
            ],
            "visible_enemy_buildings": [
                {
                    "id": b.get("actor_id"),
                    "type": b.get("type"),
                    "x": b.get("cell_x"),
                    "y": b.get("cell_y"),
                    "hp": round(float(b.get("hp_percent", 1.0) or 0.0), 2),
                }
                for b in (obs.get("visible_enemy_buildings") or [])[:20]
            ],
            "available_production": sorted(obs.get("available_production") or [])[:80],
        }
        if recommended is not None:
            state["recommended_next"] = recommended
        if attack_target is not None:
            state["attack_target"] = attack_target
        return state
