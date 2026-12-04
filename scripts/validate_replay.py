#!/usr/bin/env python3
"""Structural validation for an OpenRA .orarep file (no rendering required)."""

from __future__ import annotations

import argparse
import struct
from pathlib import Path


def validate(path: Path, expected_ticks: int | None = None) -> dict:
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

    import re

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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("replay")
    parser.add_argument("--expected-ticks", type=int, default=None)
    args = parser.parse_args()
    result = validate(Path(args.replay), args.expected_ticks)
    print(result)
    ok = (
        result["valid_header"]
        and result["metadata_marker"]
        and result["max_frame"] >= 0
        and (result["final_game_tick"] is None or result["final_game_tick"] > 0)
    )
    if args.expected_ticks is not None:
        ok = ok and result["tick_match"]
    print("REPLAY_OK" if ok else "REPLAY_FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
