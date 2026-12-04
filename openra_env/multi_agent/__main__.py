"""CLI entrypoint for real-time Agent-vs-Agent matches."""

from __future__ import annotations

import argparse
import asyncio
import logging

from .config import load_match_config
from .runner import MatchRunner
from .sync_runner import SynchronousMatchRunner


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a real-time OpenRA Agent-vs-Agent match")
    parser.add_argument(
        "--config",
        default="examples/config-agent-vs-agent.yaml",
        help="Path to the match YAML config",
    )
    parser.add_argument("--duration", type=int, default=0, help="Override max wall time (seconds)")
    parser.add_argument("--ticks", type=int, default=0, help="Override max game ticks")
    parser.add_argument("--address", default="", help="Override gRPC daemon address")
    parser.add_argument("--output-dir", default="", help="Override match output directory")
    parser.add_argument("--sync", action="store_true", help="Use the synchronous AdvanceMatch baseline")
    parser.add_argument("--advance-ticks", type=int, default=0, help="Shared tick budget per synchronous step")
    parser.add_argument("--decisions", type=int, default=0, help="Override max decisions per player")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    config = load_match_config(args.config)
    if args.duration > 0:
        config.max_wall_time_s = args.duration
    if args.ticks > 0:
        config.max_ticks = args.ticks
    if args.address:
        config.address = args.address
    if args.output_dir:
        config.output_dir = args.output_dir
    if args.sync:
        config.real_time = False
    if args.advance_ticks > 0:
        config.advance_ticks = args.advance_ticks
    if args.decisions > 0:
        config.max_decisions = args.decisions

    runner = SynchronousMatchRunner(config) if not config.real_time else MatchRunner(config)
    result = asyncio.run(runner.run())
    print(
        f"match complete: tick={result.get('tick')} winner={result.get('winner')!r} "
        f"reason={result.get('end_reason')} steps={result.get('steps')} "
        f"dir={result.get('run_dir')}"
    )


if __name__ == "__main__":
    main()
