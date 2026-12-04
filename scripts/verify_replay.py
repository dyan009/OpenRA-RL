#!/usr/bin/env python3
"""Verify replay playback and exact-tick state checkpoints for one match run.

Writes a versioned, atomically replaced ``replay_verification.json`` beside
match.json. Every attempt overwrites the sidecar, including missing/tampered
inputs, so an old successful result can never represent the current inputs.
The original match evidence is never rewritten.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OPENRA = ROOT / "OpenRA"
sys.path.insert(0, str(ROOT))

from openra_env.multi_agent.replay import (
    load_checkpoint_manifest,
    validate_replay,
    validate_replay_result,
)

VERIFICATION_VERSION = "m6-replay-verification-v2"


def _sha256(path: Path | None) -> str | None:
    if path is None or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest_sha256(entries: list[dict]) -> str:
    digest = hashlib.sha256()
    for entry in sorted(entries, key=lambda item: item["path"]):
        digest.update(entry["path"].encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(entry.get("sha256", "")).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _rules_manifest(engine: Path) -> dict:
    entries: list[dict] = []
    for base in (engine / "mods" / "ra" / "rules", engine / "mods" / "ra" / "weapons"):
        if not base.exists():
            continue
        for path in sorted(base.rglob("*.yaml")):
            entries.append(
                {
                    "path": str(path.relative_to(engine)),
                    "size": path.stat().st_size,
                    "sha256": _sha256(path),
                }
            )
    return {"entry_count": len(entries), "sha256": _manifest_sha256(entries), "entries": entries}


def _atomic_write(path: Path, payload: dict) -> None:
    temporary = path.with_name(path.name + f".tmp-{uuid.uuid4().hex[:8]}")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def _provenance(match: dict) -> dict:
    engine_expected = str((match.get("engine_build") or {}).get("assembly_sha256", "") or "")
    map_expected = str((match.get("engine_build") or {}).get("map_sha256", "") or "")
    map_source = str((match.get("engine_build") or {}).get("map_source", "") or "")
    rules_expected = str(
        (((match.get("provenance") or {}).get("rules_manifest") or {}).get("sha256", "")) or ""
    )
    engine_path = OPENRA / "bin" / "OpenRA.Mods.Common.dll"
    engine_current = _sha256(engine_path)
    map_path = Path(map_source) if map_source else None
    map_current = _sha256(map_path) if map_path is not None else None
    rules_current = _rules_manifest(OPENRA)
    errors: list[str] = []
    if not engine_expected:
        errors.append("match_engine_hash_missing")
    if not engine_current:
        errors.append("current_engine_hash_missing")
    if engine_expected and engine_current and engine_expected.lower() != engine_current.lower():
        errors.append("engine_hash_mismatch")
    if not map_expected:
        errors.append("match_map_hash_missing")
    if not map_current:
        errors.append("current_map_hash_missing")
    if map_expected and map_current and map_expected.lower() != map_current.lower():
        errors.append("map_hash_mismatch")
    if not rules_expected:
        errors.append("match_rules_hash_missing")
    if rules_expected and rules_expected.lower() != rules_current["sha256"].lower():
        errors.append("rules_hash_mismatch")
    return {
        "ok": not errors,
        "errors": errors,
        "engine_expected": engine_expected or None,
        "engine_current": engine_current,
        "engine_path": str(engine_path),
        "map_expected": map_expected or None,
        "map_current": map_current,
        "map_path": map_source or None,
        "rules_expected": rules_expected or None,
        "rules_current": rules_current["sha256"],
        "rules_entry_count": rules_current["entry_count"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()

    run_dir = args.run_dir.expanduser().resolve()
    sidecar: dict = {
        "verification_version": VERIFICATION_VERSION,
        "attempt_id": uuid.uuid4().hex,
        "verified_utc": datetime.now(timezone.utc).isoformat(),
        "run_dir": str(run_dir),
        "replay": str(run_dir / "game.orarep"),
        "expected_tick": None,
        "replay_structural": None,
        "replay_playback": None,
        "replay_state_equivalent": None,
        "verification_status": "unvalidated",
        "checkpoint_manifest_ok": None,
        "checkpoint_count": None,
        "declared_checkpoint_count": None,
        "checkpoint_ticks": [],
        "declared_checkpoint_ticks": [],
        "checkpoint_errors": [],
        "input_sha256": {},
        "provenance": None,
        "errors": [],
        "command": None,
        "exit_code": 1,
        "output_tail": "",
    }
    exit_code = 1
    try:
        match_path = run_dir / "match.json"
        match = json.loads(match_path.read_text(encoding="utf-8"))
        tick = int(match.get("tick", 0))
        sidecar["expected_tick"] = tick
        sidecar["declared_checkpoint_count"] = match.get("checkpoint_count")
        sidecar["declared_checkpoint_ticks"] = list(match.get("checkpoint_ticks") or [])
        sidecar["input_sha256"]["match"] = _sha256(match_path)
        sidecar["provenance"] = _provenance(match)

        replay = run_dir / "game.orarep"
        sidecar["input_sha256"]["replay"] = _sha256(replay)
        if not replay.exists():
            sidecar["errors"].append("replay_missing")
            sidecar["verification_status"] = "fail"
            print("REPLAY_VERIFICATION_NO_REPLAY")
            exit_code = 1
            return exit_code

        try:
            structural = validate_replay(replay, tick or None)
            structural_ok = validate_replay_result(structural, tick or None)
        except Exception as exc:
            structural = {"error": f"{type(exc).__name__}: {exc}"}
            structural_ok = False
        sidecar["replay_structural"] = structural_ok
        sidecar["replay_structural_details"] = structural
        if not structural_ok:
            sidecar["errors"].append("replay_structural_failure")
            exit_code = 1

        checkpoint_path = run_dir / "checkpoints.jsonl"
        checkpoint_output = run_dir / "replay-checkpoints.jsonl"
        sidecar["input_sha256"]["checkpoints"] = _sha256(checkpoint_path)
        checkpoint_exists = checkpoint_path.exists()
        # Technical exits are aborted before a normal opening checkpoint can
        # exist. Their forensic contract is terminal-only; competitive/draw
        # runs must satisfy the v2 opening+periodic+terminal policy.
        checkpoint_contract = match.get("checkpoint_contract") or ""
        if match.get("technical_failure") or match.get("truncated"):
            checkpoint_contract = ""
        manifest = load_checkpoint_manifest(
            checkpoint_path,
            expected_terminal_tick=tick,
            declared_count=match.get("checkpoint_count"),
            declared_ticks=list(match.get("checkpoint_ticks") or []),
            contract_version=checkpoint_contract,
            require_declared=True,
        )
        sidecar["checkpoint_manifest_ok"] = manifest["ok"]
        sidecar["checkpoint_count"] = manifest["count"]
        sidecar["checkpoint_ticks"] = manifest["ticks"]
        sidecar["checkpoint_coverage"] = manifest["coverage"]
        sidecar["checkpoint_contract"] = manifest["contract_version"]
        sidecar["checkpoint_errors"] = list(manifest["errors"])
        if checkpoint_exists and not manifest["ok"]:
            sidecar["errors"].extend(manifest["errors"])

        cmd = [
            sys.executable,
            str(ROOT / "scripts" / "play_replay.py"),
            str(replay),
            "--expected-ticks",
            str(tick),
            "--timeout",
            str(args.timeout),
        ]
        # Only pass a manifest that passed completeness validation; otherwise
        # playback can still be checked, but state equivalence must be false.
        if manifest["ok"]:
            cmd += [
                "--checkpoints",
                str(checkpoint_path),
                "--checkpoint-output",
                str(checkpoint_output),
            ]
        sidecar["command"] = cmd
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=args.timeout + 30
            )
            output = (proc.stdout or "") + (proc.stderr or "")
            playback_ok = proc.returncode == 0 and "REPLAY_PLAYBACK_OK" in output
            state_ok = (
                manifest["ok"]
                and checkpoint_exists
                and "REPLAY_STATE_OK" in output
                and proc.returncode == 0
            )
            sidecar["exit_code"] = proc.returncode
        except subprocess.TimeoutExpired as exc:
            output = (exc.stdout or "") + (exc.stderr or "")
            playback_ok = False
            state_ok = False
            sidecar["errors"].append("replay_playback_timeout")
            sidecar["exit_code"] = 124
        sidecar["replay_playback"] = playback_ok
        sidecar["replay_state_equivalent"] = state_ok if checkpoint_exists else None
        sidecar["output_tail"] = output[-4000:]
        if not playback_ok:
            sidecar["errors"].append("replay_playback_failure")
        if checkpoint_exists and not state_ok:
            sidecar["errors"].append("replay_state_not_equivalent")

        provenance_ok = bool((sidecar["provenance"] or {}).get("ok"))
        if not provenance_ok:
            sidecar["errors"].extend((sidecar["provenance"] or {}).get("errors") or [])

        if structural_ok and playback_ok and state_ok and provenance_ok:
            sidecar["verification_status"] = "pass"
            exit_code = 0
        elif not checkpoint_exists:
            sidecar["verification_status"] = "unvalidated"
            exit_code = 2
        else:
            sidecar["verification_status"] = "fail"
            exit_code = 1
    except Exception as exc:
        sidecar["errors"].append(f"{type(exc).__name__}: {exc}")
        sidecar["verification_status"] = "fail"
        sidecar["exit_code"] = 1
        exit_code = 1
    finally:
        sidecar["exit_code"] = int(sidecar.get("exit_code", exit_code) or exit_code)
        _atomic_write(run_dir / "replay_verification.json", sidecar)
        print(
            json.dumps(
                {
                    "verification_status": sidecar["verification_status"],
                    "replay_structural": sidecar["replay_structural"],
                    "replay_playback": sidecar["replay_playback"],
                    "replay_state_equivalent": sidecar["replay_state_equivalent"],
                    "checkpoint_count": sidecar["checkpoint_count"],
                    "declared_checkpoint_count": sidecar["declared_checkpoint_count"],
                    "provenance_ok": (sidecar.get("provenance") or {}).get("ok"),
                    "errors": sidecar["errors"][:10],
                    "attempt_id": sidecar["attempt_id"],
                }
            )
        )
    if exit_code == 2:
        print("REPLAY_STATE_UNVALIDATED_MISSING_CHECKPOINTS")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
