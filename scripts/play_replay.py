#!/usr/bin/env python3
"""Run a replay headlessly until its FinalGameTick and report success."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OPENRA = ROOT / "OpenRA"
sys.path.insert(0, str(ROOT))

from openra_env.multi_agent.replay import load_checkpoint_manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("replay")
    parser.add_argument("--expected-ticks", type=int, default=None)
    parser.add_argument("--checkpoints", type=Path, default=None)
    parser.add_argument("--checkpoint-output", type=Path, default=None)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()

    replay = Path(args.replay).expanduser().resolve()
    if not replay.exists():
        print(f"missing replay: {replay}")
        return 1

    dotnet = os.environ.get("DOTNET", "dotnet")
    env = os.environ.copy()
    env["DOTNET_ROLL_FORWARD"] = "LatestMajor"
    env["PATH"] = f"{Path.home() / '.dotnet'}:{env.get('PATH', '')}"
    checkpoint_output = args.checkpoint_output
    if args.checkpoints is not None and checkpoint_output is None:
        checkpoint_output = replay.with_name(replay.stem + ".replay-checkpoints.jsonl")
    cmd = [
        dotnet,
        "bin/OpenRA.dll",
        f"Engine.EngineDir={OPENRA}",
        "Game.Mod=ra",
        "Game.Platform=Null",
        f"Launch.Replay={replay}",
        "Launch.ReplayAutoExit=True",
        "Launch.ReplayFastForward=True",
    ]
    if args.checkpoints is not None:
        cmd.append(f"Launch.ReplayCheckpoints={args.checkpoints.expanduser().resolve()}")
        cmd.append(f"Launch.ReplayCheckpointOutput={checkpoint_output.expanduser().resolve()}")
    try:
        proc = subprocess.run(
            cmd,
            cwd=OPENRA,
            env=env,
            capture_output=True,
            text=True,
            timeout=args.timeout,
        )
    except subprocess.TimeoutExpired as exc:
        print(f"replay playback timed out after {args.timeout}s")
        print((exc.stdout or "")[-2000:])
        return 1

    output = (proc.stdout or "") + (proc.stderr or "")
    print(output[-4000:])
    marker = "REPLAY_REACHED_FINAL_TICK="
    if proc.returncode != 0 or marker not in output:
        print(f"REPLAY_PLAYBACK_FAILED exit={proc.returncode}")
        return 1

    reached = int(output.split(marker, 1)[1].splitlines()[0].strip())
    if args.expected_ticks is not None and reached != args.expected_ticks:
        print(f"REPLAY_TICK_MISMATCH reached={reached} expected={args.expected_ticks}")
        return 1

    if args.checkpoints is not None:
        checkpoints_path = args.checkpoints.expanduser()
        manifest = load_checkpoint_manifest(
            checkpoints_path,
            expected_terminal_tick=args.expected_ticks,
            require_declared=False,
        )
        if not manifest["ok"]:
            print(
                "REPLAY_CHECKPOINT_MANIFEST_INVALID "
                + json.dumps(manifest["errors"][:10], ensure_ascii=False)
            )
            return 1
        if checkpoint_output is None or not checkpoint_output.exists():
            print("REPLAY_STATE_CHECKPOINTS_MISSING")
            return 1
        observed_manifest = load_checkpoint_manifest(
            checkpoint_output,
            expected_terminal_tick=reached,
            require_declared=False,
        )
        if not observed_manifest["ok"]:
            print(
                "REPLAY_OBSERVED_CHECKPOINTS_INVALID "
                + json.dumps(observed_manifest["errors"][:10], ensure_ascii=False)
            )
            return 1
        expected = {int(record["tick"]): record["sha256"] for record in manifest["records"]}
        observed = {int(record["tick"]): record for record in observed_manifest["records"]}
        if set(observed) != set(expected):
            print(
                "REPLAY_CHECKPOINT_SET_MISMATCH "
                + json.dumps(
                    {
                        "expected": sorted(expected),
                        "observed": sorted(observed),
                    },
                    ensure_ascii=False,
                )
            )
            return 1
        mismatches = [
            {
                "tick": tick,
                "expected": sha,
                "observed": observed[tick].get("sha256"),
            }
            for tick, sha in expected.items()
            if observed[tick].get("sha256") != sha
        ]
        if mismatches:
            print(
                "REPLAY_STATE_MISMATCH "
                + json.dumps(mismatches[:5], ensure_ascii=False)
            )
            return 1
        print(f"REPLAY_STATE_OK checkpoints={len(expected)}")

    print(f"REPLAY_PLAYBACK_OK tick={reached}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
