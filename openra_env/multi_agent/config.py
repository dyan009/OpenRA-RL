"""Configuration for a real-time Agent-vs-Agent match."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROFILE_PURE = "pure"
PROFILE_GUIDED = "guided"
PROFILE_DEMO = "demo"
PROFILES = {PROFILE_PURE, PROFILE_GUIDED, PROFILE_DEMO}


@dataclass
class LLMSettings:
    base_url: str = "http://127.0.0.1:8000/v1/chat/completions"
    model: str = "qwen3.6-35b-a3b"
    api_key: str = ""
    temperature: float = 0.6
    top_p: float = 0.9
    max_tokens: int = 900
    timeout_s: float = 90.0
    max_history_turns: int = 2
    # pure: no strategy injection or removal beyond legality/duplicate checks.
    # guided: prompt/recommended_next assistance, but no automatic attack.
    # demo: guided plus strategy caps and the attack nudge.
    profile: str = PROFILE_PURE
    attack_nudge: bool = False
    attack_nudge_min_units: int = 6
    # Qwen3 hybrid models need thinking disabled for low-latency RTS turns.
    enable_thinking: bool = False
    # Model/network failure is a technical abort by default. "noop" is an
    # explicit, audited degradation mode for experiments, never the default.
    on_failure: str = "technical"
    extra_body: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.profile = str(self.profile).strip().lower()
        if self.profile not in PROFILES:
            raise ValueError(f"Unknown policy profile: {self.profile}")
        if self.max_tokens <= 0:
            raise ValueError("llm.max_tokens must be positive")
        if self.timeout_s <= 0:
            raise ValueError("llm.timeout_s must be positive")
        if self.max_history_turns < 0:
            raise ValueError("llm.max_history_turns must be >= 0")
        self.on_failure = str(self.on_failure).strip().lower()
        if self.on_failure not in {"technical", "noop"}:
            raise ValueError("llm.on_failure must be 'technical' or 'noop'")
        if self.profile == PROFILE_PURE and self.attack_nudge:
            raise ValueError("attack_nudge requires profile 'demo'")

    @property
    def is_pure(self) -> bool:
        return self.profile == PROFILE_PURE

    @property
    def is_guided(self) -> bool:
        return self.profile == PROFILE_GUIDED

    @property
    def is_demo(self) -> bool:
        return self.profile == PROFILE_DEMO


@dataclass
class ScriptSettings:
    attack: bool = True
    army_size: int = 16
    attack_interval_ticks: int = 120
    target_units_first: bool = False
    build_army: bool = True
    surrender_at_tick: int = 0  # 0 = never; used for deterministic draw fixtures

    def __post_init__(self) -> None:
        if self.army_size < 1:
            raise ValueError("script.army_size must be positive")
        if self.attack_interval_ticks < 1:
            raise ValueError("script.attack_interval_ticks must be positive")
        if self.surrender_at_tick < 0:
            raise ValueError("script.surrender_at_tick must be >= 0")


@dataclass
class PlayerConfig:
    player_id: str
    kind: str = "llm"  # "llm" or "script"
    name: str = ""
    llm: LLMSettings = field(default_factory=LLMSettings)
    script: ScriptSettings = field(default_factory=ScriptSettings)


@dataclass
class MatchConfig:
    map_name: str = "singles.oramap"
    bots: str = "Multi0:rl-agent,Multi1:rl-agent"
    seed: int = 42
    real_time: bool = True
    ticks_per_second: int = 25
    observation_interval: int = 5
    advance_ticks: int = 1
    max_ticks: int = 5000
    fair_observation: bool = True
    reveal_spawns: bool = False
    max_wall_time_s: int = 180
    max_decisions: int = 0  # 0 = unlimited
    # Bound for cooperative policy/task cancellation after the decision or
    # wall deadline. A task that ignores cancellation is quarantined and the
    # match still proceeds to a technical abort; this is not a process kill.
    cancel_grace_s: float = 1.0
    output_dir: str = "~/.openra-rl/matches"
    address: str = "127.0.0.1:9999"
    players: list[PlayerConfig] = field(default_factory=list)

    @property
    def output_path(self) -> Path:
        return Path(self.output_dir).expanduser()


def _llm_settings(raw: dict[str, Any] | None) -> LLMSettings:
    raw = dict(raw or {})
    extra = dict(raw.pop("extra_body", {}) or {})
    return LLMSettings(extra_body=extra, **raw)


def _bot_slots(bots: str) -> dict[str, str]:
    slots: dict[str, str] = {}
    for entry in str(bots).split(","):
        entry = entry.strip()
        if not entry:
            continue
        if ":" not in entry:
            raise ValueError(f"Invalid bots entry: {entry!r}")
        slot, kind = (part.strip() for part in entry.split(":", 1))
        if not slot:
            raise ValueError(f"Invalid bots slot: {entry!r}")
        if slot in slots:
            raise ValueError(f"Duplicate bots slot: {slot}")
        slots[slot] = kind
    return slots


def validate_match_config(cfg: MatchConfig) -> MatchConfig:
    ids = [p.player_id for p in cfg.players]
    if len(ids) != 2:
        raise ValueError(f"M6 requires exactly two players, got {len(ids)}")
    if any(not pid for pid in ids):
        raise ValueError("Each player needs a non-empty player_id/slot")
    if len(set(ids)) != 2:
        raise ValueError(f"Player IDs must be distinct, got {ids}")

    slots = _bot_slots(cfg.bots)
    rl_slots = [slot for slot, kind in slots.items() if kind == "rl-agent"]
    if len(rl_slots) != 2:
        raise ValueError(f"M6 requires exactly two rl-agent slots, got {rl_slots}")
    if set(rl_slots) != set(ids):
        raise ValueError(
            f"Configured players {sorted(ids)} must match rl-agent slots {sorted(rl_slots)}"
        )

    if cfg.advance_ticks <= 0 or cfg.advance_ticks > 5000:
        raise ValueError("advance_ticks must be in 1..5000")
    if cfg.ticks_per_second <= 0 or cfg.ticks_per_second > 200:
        raise ValueError("ticks_per_second must be in 1..200")
    if cfg.observation_interval <= 0:
        raise ValueError("observation_interval must be positive")
    if cfg.max_ticks < 0:
        raise ValueError("max_ticks must be >= 0")
    if cfg.max_wall_time_s <= 0:
        raise ValueError("max_wall_time_s must be positive")
    if cfg.max_decisions < 0:
        raise ValueError("max_decisions must be >= 0")
    if cfg.cancel_grace_s <= 0 or cfg.cancel_grace_s > 30:
        raise ValueError("cancel_grace_s must be in (0, 30]")
    return cfg


def load_match_config(path: str | Path) -> MatchConfig:
    path = Path(path).expanduser()
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    match_raw = dict(raw.get("match") or {})
    players_raw = raw.get("players") or []

    players: list[PlayerConfig] = []
    for entry in players_raw:
        entry = dict(entry or {})
        pid = str(entry.pop("player_id", entry.pop("slot", ""))).strip()
        if not pid:
            raise ValueError("Each player needs a player_id/slot")
        kind = str(entry.pop("kind", "llm")).strip().lower()
        if kind not in {"llm", "script"}:
            raise ValueError(f"Unknown player kind: {kind}")
        name = str(entry.pop("name", pid))
        llm_raw = entry.pop("llm", None)
        script_raw = entry.pop("script", None)
        if entry:
            raise ValueError(f"Unknown player keys for {pid}: {sorted(entry)}")
        players.append(
            PlayerConfig(
                player_id=pid,
                kind=kind,
                name=name,
                llm=_llm_settings(llm_raw),
                script=ScriptSettings(**dict(script_raw or {})),
            )
        )

    cfg = MatchConfig(players=players, **match_raw)
    cfg.bots = str(cfg.bots)
    return validate_match_config(cfg)
