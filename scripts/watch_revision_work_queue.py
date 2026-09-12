from __future__ import annotations

import json
import msvcrt
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
QUEUE_ROOT = PROJECT_ROOT / "results" / "revision_2026" / "work_queue"
STATUS_PATH = QUEUE_ROOT / "status.json"
HEARTBEAT_PATH = QUEUE_ROOT / "watchdog_heartbeat.json"
LOCK_PATH = QUEUE_ROOT / "watchdog.lock"
LOG_PATH = QUEUE_ROOT / "watchdog.log"
WORKER_LOG_PATH = QUEUE_ROOT / "worker.log"
PYTHON = Path(sys.executable).resolve()
WORKER = PROJECT_ROOT / "scripts" / "run_revision_work_queue.py"
CHECK_SECONDS = 30


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def load_status() -> dict[str, Any] | None:
    try:
        payload = json.loads(STATUS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def write_heartbeat(worker_pid: int | None, restarts: int, state: str) -> None:
    status = load_status()
    atomic_write_json(
        HEARTBEAT_PATH,
        {
            "watchdog_pid": os.getpid(),
            "worker_pid": worker_pid,
            "timestamp": utc_now(),
            "state": state,
            "restarts": restarts,
            "queue_state": status.get("state") if status else None,
            "current_task": status.get("current_task") if status else None,
        },
    )


def append_log(message: str) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as stream:
        stream.write(f"{utc_now()} {message}\n")


def acquire_lock() -> Any:
    QUEUE_ROOT.mkdir(parents=True, exist_ok=True)
    lock_stream = LOCK_PATH.open("a+b")
    if lock_stream.tell() == 0:
        lock_stream.write(b"0")
        lock_stream.flush()
    lock_stream.seek(0)
    try:
        msvcrt.locking(lock_stream.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError as exc:
        lock_stream.close()
        raise RuntimeError("Another revision queue watchdog is already running") from exc
    return lock_stream


def terminal_queue_state() -> str | None:
    status = load_status()
    if status is None:
        return None
    state = status.get("state")
    return state if state in {"completed", "blocked"} else None


def main() -> int:
    lock_stream = acquire_lock()
    restarts = 0
    try:
        while True:
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            with WORKER_LOG_PATH.open("a", encoding="utf-8") as worker_log:
                worker_log.write(f"\n=== worker launch {utc_now()} ===\n")
                worker_log.flush()
                worker = subprocess.Popen(
                    [str(PYTHON), str(WORKER)],
                    cwd=PROJECT_ROOT,
                    stdout=worker_log,
                    stderr=subprocess.STDOUT,
                    text=True,
                    creationflags=creationflags,
                )
                append_log(f"launched worker pid={worker.pid} restart={restarts}")
                while worker.poll() is None:
                    write_heartbeat(worker.pid, restarts, "monitoring")
                    time.sleep(CHECK_SECONDS)
                return_code = int(worker.returncode)
            terminal_state = terminal_queue_state()
            append_log(
                f"worker exited pid={worker.pid} rc={return_code} queue_state={terminal_state}"
            )
            if terminal_state == "completed":
                write_heartbeat(None, restarts, "completed")
                return 0
            if terminal_state == "blocked":
                write_heartbeat(None, restarts, "blocked")
                return 1
            restarts += 1
            write_heartbeat(None, restarts, "restart_wait")
            time.sleep(CHECK_SECONDS)
    finally:
        lock_stream.seek(0)
        msvcrt.locking(lock_stream.fileno(), msvcrt.LK_UNLCK, 1)
        lock_stream.close()


if __name__ == "__main__":
    raise SystemExit(main())
