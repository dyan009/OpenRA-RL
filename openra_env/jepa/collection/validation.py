"""Dataset integrity and coverage validation for recorded JEPA episodes."""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from openra_env.jepa.recording import SCALAR_KEYS, _sha256_file

REPORT_VERSION = 2
DATASET_FILES = (
    "splits/train.json",
    "splits/val.json",
    "splits/test.json",
    "episode_index.jsonl",
    "dataset_meta.json",
    "tasks.jsonl",
    "collection_config.json",
)
REQUIRED_DATASET_FILES = (
    "splits/train.json",
    "splits/val.json",
    "splits/test.json",
    "episode_index.jsonl",
    "dataset_meta.json",
)

COVERAGE_PROFILES = {
    "vehicle-v2": {
        "min_episodes": 100,
        "min_vehicle_episode_ratio": 0.20,
        "min_war_factory_episode_ratio": 0.30,
        "min_vehicle_spawns_per_episode": 1.0,
        "min_natural_terminal_ratio": 0.30,
    }
}


def coverage_gate_errors(stats: dict, profile: str) -> list[str]:
    """Return acceptance errors for a named coverage profile."""
    if profile in ("", "none"):
        return []
    if profile not in COVERAGE_PROFILES:
        raise ValueError(
            f"Unknown coverage profile {profile!r}; "
            f"choose from {sorted(COVERAGE_PROFILES)}"
        )
    limits = COVERAGE_PROFILES[profile]
    episodes = int(stats.get("episodes", 0) or 0)
    errors = []
    if episodes < limits["min_episodes"]:
        errors.append(
            f"coverage {profile}: {episodes} episodes < "
            f"{limits['min_episodes']} required"
        )
    if episodes <= 0:
        return errors

    def ratio_error(label: str, value: int, minimum: float) -> None:
        ratio = value / episodes
        if ratio < minimum:
            errors.append(
                f"coverage {profile}: {label} {value}/{episodes} "
                f"({ratio:.1%}) < {minimum:.0%}"
            )

    ratio_error(
        "vehicle episodes",
        int(stats.get("episodes_with_vehicle", 0) or 0),
        limits["min_vehicle_episode_ratio"],
    )
    ratio_error(
        "war-factory episodes",
        int(stats.get("episodes_with_war_factory", 0) or 0),
        limits["min_war_factory_episode_ratio"],
    )
    ratio_error(
        "natural-terminal episodes",
        int(
            stats.get(
                "episodes_with_terminal", stats.get("terminated", 0)
            )
            or 0
        ),
        limits["min_natural_terminal_ratio"],
    )
    spawns_required = limits["min_vehicle_spawns_per_episode"] * episodes
    spawns = int(stats.get("vehicle_spawns", 0) or 0)
    if spawns < spawns_required:
        errors.append(
            f"coverage {profile}: {spawns} vehicle spawns < "
            f"{spawns_required:.0f} required"
        )
    return errors


def _dataset_content_digest(root: Path) -> str:
    """Hash every file inside every episode directory.

    Manifest-only fingerprints miss changed shard bytes and newly added
    episodes. This digest is intentionally based on committed episode content,
    not timestamps, so moved-but-identical datasets remain comparable.
    """
    digest = hashlib.sha256()
    for meta_path in sorted(root.glob("*/meta.json")):
        episode_dir = meta_path.parent
        for path in sorted(episode_dir.rglob("*")):
            if not path.is_file():
                continue
            relative = path.relative_to(root).as_posix()
            digest.update(relative.encode("utf-8"))
            digest.update(b"\0")
            digest.update(_sha256_file(path).encode("ascii"))
            digest.update(b"\0")
    return digest.hexdigest()


def dataset_fingerprint(root: str | Path) -> dict:
    """Hash manifests plus the complete episode-file inventory.

    The content digest is expensive for large datasets but closes the gap where
    an edited shard or an added episode left the five manifests unchanged.
    """
    root = Path(root).expanduser().resolve()
    fingerprint = {
        name: _sha256_file(root / name) if (root / name).exists() else None
        for name in DATASET_FILES
    }
    fingerprint["__fingerprint_version__"] = 2
    fingerprint["__episode_content_sha256__"] = _dataset_content_digest(root)
    return fingerprint


def load_dataset_meta(root: str | Path) -> tuple[dict | None, str | None]:
    """Read dataset metadata and return a human-readable failure reason."""
    path = Path(root).expanduser().resolve() / "dataset_meta.json"
    if not path.exists():
        return None, (
            "missing dataset_meta.json; cannot verify the declared coverage "
            "profile or collection configuration"
        )
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return None, f"cannot read dataset_meta.json: {exc}"
    if not isinstance(meta, dict):
        return None, "dataset_meta.json is not a JSON object"
    return meta, None


def declared_coverage_profile(root: str | Path) -> str:
    """Read the coverage profile declared by the collection config snapshot."""
    meta, error = load_dataset_meta(root)
    if error or meta is None:
        return "unknown"
    config = meta.get("config")
    if not isinstance(config, dict):
        config = meta
    profile = config.get("coverage_profile", "none")
    return str(profile or "none")


def resolve_coverage_profile(
    root: str | Path,
    requested: str | None,
) -> tuple[str, str, bool]:
    """Return (declared, checked, downgraded).

    ``auto`` follows the dataset's collection config. A stricter explicit
    profile is allowed; replacing a declared gate with a weaker one is a
    downgrade that makes the report non-training-ready.
    """
    declared = declared_coverage_profile(root)
    if declared == "unknown":
        return "unknown", "unknown", False
    if requested in (None, "", "auto"):
        return declared, declared, False
    requested = str(requested)
    levels = {"none": 0, **{name: index + 1 for index, name in enumerate(COVERAGE_PROFILES)}}
    if requested not in levels:
        raise ValueError(
            f"Unknown coverage profile {requested!r}; "
            f"choose from auto, none, {sorted(COVERAGE_PROFILES)}"
        )
    if declared not in levels:
        # Unknown declared profiles are treated as the strongest gate: never
        # let an unrecognised declaration be silently downgraded.
        return declared, requested, requested != declared
    return declared, requested, levels[requested] < levels[declared]


def build_validation_report(
    root: str | Path,
    requested_profile: str = "auto",
    *,
    allow_coverage_override: bool = False,
) -> dict:
    """Validate integrity and acceptance, preserving both independently."""
    root = Path(root).expanduser().resolve()
    report = validate_dataset(root, strict=True)
    integrity_errors = list(report["errors"])
    _, meta_error = load_dataset_meta(root)
    if meta_error:
        integrity_errors.append(meta_error)
    declared, checked, downgraded = resolve_coverage_profile(
        root, requested_profile
    )
    profile_known = checked in {"none", *COVERAGE_PROFILES}
    if declared not in {"none", "unknown", *COVERAGE_PROFILES}:
        integrity_errors.append(
            f"dataset_meta.json declares unknown coverage profile {declared!r}"
        )
        profile_known = False

    required_missing = [
        name for name in REQUIRED_DATASET_FILES if not (root / name).exists()
    ]
    if required_missing:
        integrity_errors.append(
            "missing required dataset manifest(s): "
            + ", ".join(required_missing)
            + "; run the collector or rebuild episode_index/splits"
        )

    coverage_errors = (
        coverage_gate_errors(report["stats"], checked) if profile_known else []
    )
    if downgraded and not allow_coverage_override:
        coverage_errors.append(
            f"coverage profile downgrade: dataset declares {declared!r} but "
            f"{checked!r} was requested; re-run with the declared profile or "
            "pass --allow-coverage-override for a diagnostic report"
        )
    elif downgraded:
        coverage_errors.append(
            f"coverage profile downgrade was explicitly allowed "
            f"({declared!r} -> {checked!r}); this report is diagnostic only"
        )

    integrity_errors = list(dict.fromkeys(integrity_errors))
    report["version"] = REPORT_VERSION
    report["validated_at"] = time.time()
    report["integrity_errors"] = integrity_errors
    report["coverage_errors"] = coverage_errors
    report["errors"] = integrity_errors + coverage_errors
    report["coverage_profile"] = checked
    report["dataset_coverage_profile"] = declared
    report["acceptance"] = {
        "version": REPORT_VERSION,
        "integrity_ok": not integrity_errors,
        "coverage_profile": checked,
        "dataset_coverage_profile": declared,
        "coverage_ok": not coverage_errors and profile_known,
        "profile_matches_dataset": checked == declared and profile_known,
        "overridden": downgraded,
        "training_ready": (
            not report["errors"] and not downgraded and profile_known
        ),
        "fingerprint": dataset_fingerprint(root),
    }
    return report



def _load_jsonl(path: Path) -> list[dict]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def validate_dataset(root: str | Path, strict: bool = True) -> dict:
    root = Path(root).expanduser()
    errors: list[str] = []
    warnings: list[str] = []

    stats = {
        "episodes": 0,
        "v2_episodes": 0,
        "shards": 0,
        "transitions": 0,
        "states": 0,
        "ticks": 0,
        "bytes": 0,
        "command_actions": Counter(),
        "command_effects": {},
        "policies": Counter(),
        "maps": Counter(),
        "results": Counter(),
        "statuses": Counter(),
        "transitions_with_commands": 0,
        "transitions_without_commands": 0,
        "dt_zero": 0,
        "terminated": 0,
        "truncated": 0,
        "unit_spawns": 0,
        "vehicle_spawns": 0,
        "damage_transitions": 0,
        "episodes_with_vehicle": 0,
        "episodes_with_war_factory": 0,
        "episodes_with_unit_spawn": 0,
        "episodes_with_damage": 0,
        "episodes_with_terminal": 0,
    }
    vehicle_types = {
        "1tnk",
        "2tnk",
        "3tnk",
        "4tnk",
        "jeep",
        "arty",
        "apc",
        "v2rl",
        "ftrk",
        "ttnk",
    }

    episode_names: list[str] = []
    for meta_path in sorted(root.glob("*/meta.json")):
        episode_dir = meta_path.parent
        episode_names.append(episode_dir.name)
        stats["episodes"] += 1
        stats["bytes"] += sum(p.stat().st_size for p in episode_dir.rglob("*") if p.is_file())
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"{episode_dir.name}: cannot read meta.json: {exc}")
            continue

        version = int(meta.get("version", 1))
        status = str(meta.get("status", ""))
        stats["statuses"][status] += 1
        if status in {"error", "aborted"}:
            warnings.append(
                f"{episode_dir.name}: episode status is {status!r}; "
                "it is excluded from train/val/test splits"
            )
        stats["maps"][str(meta.get("map_name", ""))] += 1
        stats["results"][str(meta.get("result", ""))] += 1
        if version != 2:
            errors.append(f"{episode_dir.name}: unsupported recording version {version}")
            continue
        stats["v2_episodes"] += 1

        shard_dirs = sorted(
            p for p in episode_dir.glob("shard_*") if p.is_dir() and (p / "COMMITTED").exists()
        )
        partials = sorted(episode_dir.glob("shard_*.partial"))
        if partials:
            warnings.append(f"{episode_dir.name}: {len(partials)} uncommitted partial shard(s)")

        episode_transitions = 0
        episode_ticks = 0
        episode_flags = {
            "vehicle": False,
            "war_factory": False,
            "unit_spawn": False,
            "damage": False,
            "terminal": False,
        }
        for shard_dir in shard_dirs:
            try:
                n, dt_sum = _validate_shard(
                    shard_dir, errors, stats, episode_flags, vehicle_types
                )
                episode_transitions += n
                episode_ticks += dt_sum
            except Exception as exc:
                errors.append(f"{shard_dir}: validation crashed: {type(exc).__name__}: {exc}")
        for key, counter in (
            ("vehicle", "episodes_with_vehicle"),
            ("war_factory", "episodes_with_war_factory"),
            ("unit_spawn", "episodes_with_unit_spawn"),
            ("damage", "episodes_with_damage"),
            ("terminal", "episodes_with_terminal"),
        ):
            if episode_flags[key]:
                stats[counter] += 1

        stats["shards"] += len(shard_dirs)
        if meta.get("frames") is not None and int(meta.get("frames", 0)) != episode_transitions:
            errors.append(
                f"{episode_dir.name}: meta.frames={meta.get('frames')} but shards contain "
                f"{episode_transitions} transitions"
            )
        if int(meta.get("shards", 0)) != len(shard_dirs):
            warnings.append(
                f"{episode_dir.name}: meta.shards={meta.get('shards')} but found "
                f"{len(shard_dirs)} committed shards"
            )
        if meta.get("ticks") is not None and int(meta.get("ticks", 0)) != episode_ticks:
            warnings.append(
                f"{episode_dir.name}: meta.ticks={meta.get('ticks')} but transitions "
                f"sum to {episode_ticks}"
            )
        if episode_transitions == 0:
            warnings.append(f"{episode_dir.name}: episode contains no transitions")

        stats["policies"][str(meta.get("policy", ""))] += 1

    split_sets: dict[str, set[str]] = {}
    for split in ("train", "val", "test"):
        path = root / "splits" / f"{split}.json"
        if not path.exists():
            continue
        try:
            names = set(json.loads(path.read_text(encoding="utf-8")))
        except Exception as exc:
            errors.append(f"splits/{split}.json: cannot read split manifest: {exc}")
            continue
        split_sets[split] = names
        unknown = names - set(episode_names)
        if unknown:
            errors.append(
                f"splits/{split}.json: {len(unknown)} episode(s) not present on disk"
            )
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = split_sets.get(left, set()) & split_sets.get(right, set())
        if overlap:
            errors.append(
                f"splits/{left}.json and splits/{right}.json overlap on {len(overlap)} episode(s)"
            )
    assigned = set().union(*split_sets.values()) if split_sets else set()
    missing = set(episode_names) - assigned
    if split_sets and missing:
        warnings.append(
            f"{len(missing)} episode(s) are not assigned to any train/val/test split"
        )

    stats["command_actions"] = dict(stats["command_actions"])
    stats["policies"] = dict(stats["policies"])
    stats["maps"] = dict(stats["maps"])
    stats["results"] = dict(stats["results"])
    stats["statuses"] = dict(stats["statuses"])

    return {
        "root": str(root),
        "strict": strict,
        "errors": errors,
        "warnings": warnings,
        "stats": stats,
    }


def _validate_shard(
    shard_dir: Path,
    errors: list[str],
    stats: dict,
    episode_flags: dict,
    vehicle_types: set[str],
) -> tuple[int, int]:
    name = str(shard_dir)
    transitions = _load_jsonl(shard_dir / "transitions.jsonl")
    entities = _load_jsonl(shard_dir / "entities.jsonl")
    n = len(transitions)
    if n == 0:
        errors.append(f"{name}: empty transitions.jsonl")
        return 0, 0

    spatial = np.load(shard_dir / "spatial.npy", mmap_mode="r")
    scalars = np.load(shard_dir / "scalars.npy", mmap_mode="r")
    ticks = np.load(shard_dir / "state_ticks.npy", mmap_mode="r")
    rewards = np.load(shard_dir / "rewards.npy", mmap_mode="r")
    reward_valid = np.load(shard_dir / "reward_valid.npy", mmap_mode="r")
    terminated = np.load(shard_dir / "terminated.npy", mmap_mode="r")
    truncated = np.load(shard_dir / "truncated.npy", mmap_mode="r")

    if spatial.shape[0] != n + 1:
        errors.append(f"{name}: spatial has {spatial.shape[0]} states for {n} transitions")
    if scalars.shape[0] != n + 1:
        errors.append(f"{name}: scalars has {scalars.shape[0]} states for {n} transitions")
    if len(ticks) != n + 1:
        errors.append(f"{name}: state_ticks has {len(ticks)} entries for {n} transitions")
    if len(entities) != n + 1:
        errors.append(f"{name}: entities has {len(entities)} entries for {n} transitions")
    if len(terminated) != n or len(truncated) != n:
        errors.append(f"{name}: terminal arrays have wrong length")
    if scalars.shape[1] != len(SCALAR_KEYS):
        errors.append(f"{name}: scalars has {scalars.shape[1]} columns, expected {len(SCALAR_KEYS)}")
    if rewards.shape != (n, 2) or reward_valid.shape != (n, 2):
        errors.append(f"{name}: reward arrays must have shape ({n}, 2)")

    if not np.isfinite(np.asarray(spatial, dtype=np.float32)).all():
        errors.append(f"{name}: non-finite spatial values")
    if not np.isfinite(np.asarray(scalars, dtype=np.float32)).all():
        errors.append(f"{name}: non-finite scalar values")
    if len(ticks) > 1 and not np.all(np.diff(np.asarray(ticks)) > 0):
        errors.append(f"{name}: state ticks are not strictly increasing")

    positions = []
    hp_values = []
    own_unit_ids = []
    own_unit_types = []
    for state in entities:
        position = {}
        hp_map = {}
        for key in ("units", "buildings", "visible_enemies", "visible_enemy_buildings"):
            for actor in state.get(key) or []:
                actor_id = actor.get("actor_id")
                if actor_id is not None:
                    position[int(actor_id)] = (
                        float(actor.get("cell_x", 0) or 0),
                        float(actor.get("cell_y", 0) or 0),
                    )
                    hp_map[int(actor_id)] = float(actor.get("hp_percent", 1.0) or 0.0)
        positions.append(position)
        hp_values.append(hp_map)
        unit_types = {
            int(unit["actor_id"]): str(unit.get("type", ""))
            for unit in state.get("units") or []
            if unit.get("actor_id") is not None
        }
        own_unit_types.append(unit_types)
        own_unit_ids.append(set(unit_types))
        if any(name in vehicle_types for name in unit_types.values()):
            episode_flags["vehicle"] = True
        if any(
            str(building.get("type", "")) == "weap"
            for building in state.get("buildings") or []
        ):
            episode_flags["war_factory"] = True

    for i, transition in enumerate(transitions):
        if int(transition.get("state_index", -1)) != i:
            errors.append(f"{name}: transition {i} has state_index={transition.get('state_index')}")
        if int(transition.get("next_state_index", -1)) != i + 1:
            errors.append(f"{name}: transition {i} has next_state_index={transition.get('next_state_index')}")
        if i + 1 < len(ticks):
            if int(transition.get("tick_before", -1)) != int(ticks[i]):
                errors.append(f"{name}: transition {i} tick_before does not match state_ticks")
            if int(transition.get("tick_after", -1)) != int(ticks[i + 1]):
                errors.append(f"{name}: transition {i} tick_after does not match state_ticks")
            dt = int(ticks[i + 1]) - int(ticks[i])
            if int(transition.get("actual_dt", -1)) != dt:
                errors.append(f"{name}: transition {i} actual_dt mismatch")
            if dt == 0:
                stats["dt_zero"] += 1
                errors.append(f"{name}: transition {i} has actual_dt=0")
        commands = transition.get("commands") or []
        if commands:
            stats["transitions_with_commands"] += 1
        else:
            stats["transitions_without_commands"] += 1
        if i + 1 < len(positions):
            new_unit_ids = own_unit_ids[i + 1] - own_unit_ids[i]
            if new_unit_ids:
                episode_flags["unit_spawn"] = True
                stats["unit_spawns"] += len(new_unit_ids)
                stats["vehicle_spawns"] += sum(
                    own_unit_types[i + 1].get(unit_id) in vehicle_types
                    for unit_id in new_unit_ids
                )
            common = hp_values[i].keys() & hp_values[i + 1].keys()
            if any(
                hp_values[i + 1][unit_id] < hp_values[i][unit_id] - 1e-6
                for unit_id in common
            ):
                stats["damage_transitions"] += 1
                episode_flags["damage"] = True
            for command in commands:
                action = str(command.get("action", ""))
                stats["command_actions"][action] += 1
                actor_id = int(command.get("actor_id", 0) or 0)
                if not actor_id or actor_id not in positions[i] or actor_id not in positions[i + 1]:
                    continue
                x0, y0 = positions[i][actor_id]
                x1, y1 = positions[i + 1][actor_id]
                dx, dy = x1 - x0, y1 - y0
                displacement = (dx * dx + dy * dy) ** 0.5
                effect = stats["command_effects"].setdefault(
                    action,
                    {
                        "commands": 0,
                        "present": 0,
                        "moved": 0,
                        "displacement_sum": 0.0,
                        "alignment_sum": 0.0,
                        "alignment_n": 0,
                    },
                )
                effect["present"] += 1
                effect["displacement_sum"] += displacement
                if displacement > 0.5:
                    effect["moved"] += 1
                if action in {"move", "attack_move", "patrol"}:
                    tx = float(command.get("target_x", 0) or 0) - x0
                    ty = float(command.get("target_y", 0) or 0) - y0
                    target_norm = (tx * tx + ty * ty) ** 0.5
                    if target_norm > 0 and displacement > 0:
                        effect["alignment_sum"] += (dx * tx + dy * ty) / (
                            displacement * target_norm
                        )
                        effect["alignment_n"] += 1
        else:
            for command in commands:
                stats["command_actions"][str(command.get("action", ""))] += 1
        if bool(transition.get("terminated")) and i != n - 1:
            errors.append(f"{name}: terminated transition {i} is not the last transition")
        if bool(transition.get("truncated")) and i != n - 1:
            errors.append(f"{name}: truncated transition {i} is not the last transition")
        if bool(transition.get("terminated")):
            episode_flags["terminal"] = True

    dt_sum = sum(int(t.get("actual_dt", 0)) for t in transitions)
    stats["transitions"] += n
    stats["states"] += len(ticks)
    stats["terminated"] += int(np.asarray(terminated).sum())
    stats["truncated"] += int(np.asarray(truncated).sum())
    stats["ticks"] += dt_sum

    checksum_path = shard_dir / "checksums.json"
    if not checksum_path.exists():
        errors.append(f"{name}: missing checksums.json")
    else:
        checksums = json.loads(checksum_path.read_text(encoding="utf-8"))
        for filename, expected in checksums.items():
            path = shard_dir / filename
            if not path.exists():
                errors.append(f"{name}: missing checksummed file {filename}")
                continue
            if _sha256_file(path) != expected:
                errors.append(f"{name}: checksum mismatch for {filename}")

    return n, dt_sum


def write_validation_report(root: str | Path, report: dict) -> Path:
    path = Path(root).expanduser() / "validation_report.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    tmp.replace(path)
    return path
