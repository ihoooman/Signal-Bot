"""CI entry point for scheduled workflows."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time

import listen_start
from subscriptions import save_summary
from trigger_xrp_bot import generate_snapshot_payload, run_optimize
from trigger_xrp_bot import run as run_broadcast

LOGGER = logging.getLogger(__name__)


def _mode_prehandle() -> None:
    listen_start.process_updates(duration_seconds=35.0, poll_timeout=10.0)


def _mode_emergency() -> None:
    run_broadcast("emergency")


def _mode_summary() -> None:
    run_broadcast("summary")


def _mode_snapshot() -> None:
    payload = generate_snapshot_payload()
    save_summary(payload, scope="global")
    LOGGER.info("Saved latest summary snapshot to the configured database")


def _mode_optimize() -> None:
    started_at = time.perf_counter()
    results = run_optimize()
    for symbol, path in results.items():
        LOGGER.info("optimized params %s -> %s", symbol, path)
    payload = {
        "job": "optimize",
        "total": len(results),
        "actionable": 0,
        "watch": 0,
        "experimental": 0,
        "avg_conf": 0.0,
        "market": {"risk": "neutral"},
        "duration_ms": int(max(0.0, (time.perf_counter() - started_at) * 1000.0)),
    }
    LOGGER.info(json.dumps(payload, sort_keys=True))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CI entry point for Signal Bot")
    parser.add_argument(
        "--mode",
        required=True,
        choices=["prehandle", "emergency", "summary", "snapshot", "optimize"],
        help="Select pipeline stage to run",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args(argv)

    if args.mode == "prehandle":
        _mode_prehandle()
    elif args.mode == "emergency":
        _mode_emergency()
    elif args.mode == "summary":
        _mode_summary()
    elif args.mode == "snapshot":
        _mode_snapshot()
    elif args.mode == "optimize":
        _mode_optimize()
    else:  # pragma: no cover - argparse prevents
        raise SystemExit(f"Unknown mode: {args.mode}")


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    main(sys.argv[1:])
