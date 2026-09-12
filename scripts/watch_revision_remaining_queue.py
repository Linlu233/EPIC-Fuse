from __future__ import annotations

from pathlib import Path

import watch_revision_work_queue as watchdog


PROJECT_ROOT = Path(__file__).resolve().parents[1]
QUEUE_ROOT = PROJECT_ROOT / "results" / "revision_2026" / "remaining_queue"

watchdog.QUEUE_ROOT = QUEUE_ROOT
watchdog.STATUS_PATH = QUEUE_ROOT / "status.json"
watchdog.HEARTBEAT_PATH = QUEUE_ROOT / "watchdog_heartbeat.json"
watchdog.LOCK_PATH = QUEUE_ROOT / "watchdog.lock"
watchdog.LOG_PATH = QUEUE_ROOT / "watchdog.log"
watchdog.WORKER_LOG_PATH = QUEUE_ROOT / "worker.log"
watchdog.WORKER = PROJECT_ROOT / "scripts" / "run_revision_remaining_queue.py"


if __name__ == "__main__":
    raise SystemExit(watchdog.main())
