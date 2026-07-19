"""Production entry point for health checks, polling, and scheduled jobs."""

from __future__ import annotations

import logging
import threading

from apscheduler.schedulers.background import BackgroundScheduler

import listen_updates
from health import run as run_health
from schedule_jobs import _timezone, configure_jobs

LOGGER = logging.getLogger(__name__)


def _start_scheduler() -> BackgroundScheduler:
    scheduler = BackgroundScheduler(timezone=_timezone())
    configure_jobs(scheduler)
    scheduler.start()
    LOGGER.info("Background scheduler started with %s jobs", len(scheduler.get_jobs()))
    return scheduler


def _start_health_thread() -> threading.Thread:
    thread = threading.Thread(target=run_health, name="health-server", daemon=True)
    thread.start()
    return thread


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    scheduler = _start_scheduler()
    _start_health_thread()
    try:
        listen_updates.run_polling_main()
    finally:
        scheduler.shutdown(wait=False)
        LOGGER.info("Background scheduler stopped")


if __name__ == "__main__":  # pragma: no cover - manual execution
    main()
