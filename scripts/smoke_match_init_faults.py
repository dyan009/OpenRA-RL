#!/usr/bin/env python3
"""Deterministic initialization-fault smoke.

Starts an ephemeral daemon for each injection point. The first match creation
must fail, then the same daemon must create/advance a clean recovery match.
"""

from __future__ import annotations

import asyncio
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import grpc

ROOT = Path(__file__).resolve().parents[1]
OPENRA = ROOT / "OpenRA"
LOG_DIR = Path("/tmp/opencode/openra-m6-signoff-review-20261202")
STAGES = [
    "after_map_resolve",
    "after_map_load",
    "after_world",
    "before_match_start",
    "after_match_register",
]
PLAYERS = ["Multi0", "Multi1"]


def wait_port(port: int, timeout_s: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return True
        except OSError:
            time.sleep(0.25)
    return False


async def exercise(port: int, stage: str) -> None:
    from openra_env.multi_agent.client import MatchClient

    client = MatchClient(f"127.0.0.1:{port}")
    try:
        failed = False
        try:
            await client.create_match(
                "singles.oramap", "Multi0:rl-agent,Multi1:rl-agent", seed=51,
                real_time=False, max_ticks=50, player_ids=PLAYERS, timeout_s=20,
            )
        except grpc.RpcError as exc:
            failed = True
            print(f"{stage}: expected creation failure: {exc.code().name}")

        if not failed:
            raise AssertionError(f"INIT_FAULT_NOT_INJECTED:{stage}")

        recovered = await client.create_match(
            "singles.oramap", "Multi0:rl-agent,Multi1:rl-agent", seed=52,
            real_time=False, max_ticks=50, player_ids=PLAYERS, timeout_s=30,
        )
        sid = recovered.session_id
        try:
            for player in PLAYERS:
                await client.submit_actions(
                    sid, player, [], f"init-recovery-{player}", expected_tick=0
                )
            advanced = await client.advance_match(
                sid, "init-recovery-step", 5, expected_tick=0
            )
            if not advanced.accepted:
                raise AssertionError(f"INIT_RECOVERY_FAILED:{stage}:{advanced.reason}")
            print(f"{stage}: recovered match {sid} tick={advanced.tick}")
        finally:
            await client.destroy_match(sid)
    finally:
        await client.close()


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    for index, stage in enumerate(STAGES):
        port = 10030 + index
        log_path = LOG_DIR / f"init_fault_{stage}.log"
        env = os.environ.copy()
        env["PATH"] = f"{Path.home() / '.dotnet'}:{env.get('PATH', '')}"
        env["RL_TEST_INIT_FAULT"] = stage
        with log_path.open("w") as log:
            proc = subprocess.Popen(
                [
                    "dotnet", "bin/OpenRA.dll",
                    f"Engine.EngineDir={OPENRA}",
                    "Game.Mod=ra",
                    "Game.Platform=Null",
                    f"Launch.MultiSession={port}",
                    "Server.RecordReplays=True",
                ],
                cwd=OPENRA,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            try:
                if not wait_port(port):
                    print(f"{stage}: daemon port did not open")
                    return 1
                asyncio.run(exercise(port, stage))
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=10)
        print(f"{stage}: daemon exit={proc.returncode} log={log_path}")

    print("INIT_FAULT_SMOKE_OK")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except AssertionError as exc:
        print("INIT_FAULT_SMOKE_FAILED", exc)
        sys.exit(1)
