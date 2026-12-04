"""Structural and canonical-checkpoint validation for OpenRA replays."""

from __future__ import annotations

import json
import re
import struct
from pathlib import Path

CHECKPOINT_CANONICAL_VERSION = "m6-state-v1"
CHECKPOINT_CONTRACT_VERSION = "m6-checkpoints-v2"
CHECKPOINT_OPENING_MAX_TICK = 10
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def load_checkpoint_manifest(
    path: Path,
    *,
    expected_terminal_tick: int | None = None,
    declared_count: int | None = None,
    declared_ticks: list[int] | None = None,
    contract_version: str | None = None,
    require_declared: bool = True,
) -> dict:
    """Parse checkpoint JSONL and return a fail-closed completeness result.

    This is deliberately stricter than the playback comparator. Comparing only
    the rows that happen to remain cannot detect deletion of most evidence;
    this parser validates the canonical version, uniqueness, declared coverage
    and terminal tick before any row is trusted.
    """
    errors: list[str] = []
    records: list[dict] = []
    seen: set[int] = set()
    path = Path(path).expanduser()
    if not path.exists():
        return {
            "ok": False,
            "path": str(path),
            "errors": ["checkpoint_file_missing"],
            "records": [],
            "ticks": [],
            "count": 0,
            "terminal_present": False,
            "contract_version": contract_version or "",
            "coverage": "missing",
        }

    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        return {
            "ok": False,
            "path": str(path),
            "errors": [f"checkpoint_read_error:{type(exc).__name__}:{exc}"],
            "records": [],
            "ticks": [],
            "count": 0,
            "terminal_present": False,
            "contract_version": contract_version or "",
            "coverage": "unreadable",
        }

    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"line_{line_number}_invalid_json:{exc.msg}")
            continue
        if not isinstance(record, dict):
            errors.append(f"line_{line_number}_not_object")
            continue
        tick = record.get("tick")
        if isinstance(tick, bool) or not isinstance(tick, int) or tick < 0:
            errors.append(f"line_{line_number}_invalid_tick:{tick!r}")
            continue
        if tick in seen:
            errors.append(f"duplicate_tick:{tick}")
            continue
        digest = record.get("sha256")
        if not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest):
            errors.append(f"tick_{tick}_invalid_sha256")
            digest = str(digest or "")
        canonical = record.get("canonical_version")
        if canonical != CHECKPOINT_CANONICAL_VERSION:
            errors.append(
                f"tick_{tick}_canonical_version:{canonical!r}_expected_{CHECKPOINT_CANONICAL_VERSION!r}"
            )
        seen.add(tick)
        records.append(
            {
                **record,
                "tick": tick,
                "sha256": digest.lower(),
            }
        )

    records.sort(key=lambda item: item["tick"])
    ticks = [int(record["tick"]) for record in records]
    if not records:
        errors.append("checkpoint_manifest_empty")

    if require_declared:
        if declared_count is None:
            errors.append("match_checkpoint_count_missing")
        elif declared_count != len(records):
            errors.append(f"declared_count_{declared_count}_actual_{len(records)}")
        if declared_ticks is None:
            errors.append("match_checkpoint_ticks_missing")
        elif [int(tick) for tick in declared_ticks] != ticks:
            errors.append("declared_ticks_mismatch")

    if expected_terminal_tick is not None and int(expected_terminal_tick) > 0:
        if int(expected_terminal_tick) not in seen:
            errors.append(f"terminal_checkpoint_missing:{expected_terminal_tick}")

    contract = str(contract_version or "")
    if contract == CHECKPOINT_CONTRACT_VERSION:
        if ticks and expected_terminal_tick is not None and int(expected_terminal_tick) > CHECKPOINT_OPENING_MAX_TICK:
            if ticks[0] > CHECKPOINT_OPENING_MAX_TICK:
                errors.append(f"opening_checkpoint_missing:first_tick={ticks[0]}")
        coverage = "opening+periodic+terminal" if ticks else "missing"
    elif contract:
        coverage = "legacy_sparse"
    else:
        coverage = "legacy_unversioned"

    return {
        "ok": not errors,
        "path": str(path),
        "errors": errors,
        "records": records,
        "ticks": ticks,
        "count": len(records),
        "terminal_present": (
            expected_terminal_tick is not None
            and int(expected_terminal_tick) in seen
        ),
        "contract_version": contract,
        "coverage": coverage,
        "declared_count": declared_count,
        "declared_ticks": declared_ticks,
    }



def validate_replay(path: Path, expected_ticks: int | None = None) -> dict:
    data = path.read_bytes()
    pos = 0
    frames: list[int] = []
    start_game = False
    sync_info = False
    metadata_marker = False
    while pos + 8 <= len(data):
        client, packet_len = struct.unpack_from("<ii", data, pos)
        pos += 8
        if client == -1:
            metadata_marker = True
            break
        if packet_len < 4 or pos + packet_len > len(data):
            raise ValueError(f"invalid packet length {packet_len} at offset {pos - 8}")
        packet = data[pos : pos + packet_len]
        frame = struct.unpack_from("<i", packet, 0)[0]
        frames.append(frame)
        if frame == 0:
            start_game = start_game or b"StartGame" in packet
            sync_info = sync_info or b"SyncInfo" in packet
        pos += packet_len

    final_tick = None
    match = re.search(rb"FinalGameTick:\s*(\d+)", data)
    if match:
        final_tick = int(match.group(1))

    result = {
        "path": str(path),
        "size": len(data),
        "valid_header": start_game and sync_info,
        "metadata_marker": metadata_marker,
        "final_game_tick": final_tick,
        "max_frame": max(frames) if frames else -1,
        "packet_count": len(frames),
        "start_game": start_game,
        "sync_info": sync_info,
    }
    if expected_ticks is not None:
        result["expected_ticks"] = expected_ticks
        observed = final_tick if final_tick is not None else result["max_frame"]
        result["tick_match"] = observed == expected_ticks
    return result


def validate_replay_result(result: dict, expected_ticks: int | None = None) -> bool:
    ok = (
        bool(result.get("valid_header"))
        and bool(result.get("metadata_marker"))
        and int(result.get("max_frame", -1)) >= 0
        and (result.get("final_game_tick") is None or int(result["final_game_tick"]) > 0)
    )
    if expected_ticks is not None:
        ok = ok and bool(result.get("tick_match"))
    return ok
