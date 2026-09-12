from __future__ import annotations

import hashlib
import json
import msvcrt
import os
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = PROJECT_ROOT / "results" / "revision_2026"
QUEUE_ROOT = RESULTS_ROOT / "work_queue"
STATUS_PATH = QUEUE_ROOT / "status.json"
HEARTBEAT_PATH = QUEUE_ROOT / "heartbeat.json"
LOCK_PATH = QUEUE_ROOT / "queue.lock"
LOG_ROOT = QUEUE_ROOT / "logs"
PYTHON = Path(sys.executable).resolve()
FROZEN_CORE_SHA256 = "8117927C0327D4E2E3191ED2366214ED2D771E7221BF4B7B1850DDB07E682153"
HEARTBEAT_SECONDS = 30
RETRY_DELAY_SECONDS = 30
MODEL_NAMES = ("aslam", "aslam_ssmattn")
SEEDS = tuple(range(2, 12))


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def load_json(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def load_checkpoint(path: Path) -> dict[str, Any] | None:
    try:
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            payload = torch.load(path, map_location="cpu")
    except Exception:
        return None
    return payload if isinstance(payload, dict) else None


def checkpoint_complete(path: Path, dataset: str, model: str, seed: int) -> bool:
    if not path.is_file():
        return False
    payload = load_checkpoint(path)
    if payload is None:
        return False
    return (
        payload.get("dataset") == dataset
        and payload.get("model") == model
        and int(payload.get("seed", -1)) == seed
        and str(payload.get("core_model_sha256", "")).upper() == FROZEN_CORE_SHA256
        and isinstance(payload.get("split_hashes"), dict)
        and isinstance(payload.get("test_metrics"), dict)
    )


def suite_complete(path: Path) -> bool:
    payload = load_json(path)
    if payload is None or int(payload.get("failures", 1)) != 0:
        return False
    tasks = payload.get("tasks")
    if not isinstance(tasks, list) or len(tasks) != 20:
        return False
    return all(task.get("state") in {"completed", "skipped_existing"} for task in tasks)


def audit_complete(path: Path, manifest_path: Path) -> bool:
    payload = load_json(path)
    return (
        payload is not None
        and payload.get("status") == "pass"
        and path.stat().st_mtime >= manifest_path.stat().st_mtime
    ) if path.is_file() and manifest_path.is_file() else False


def manifest_complete(path: Path, checkpoint_root: Path) -> bool:
    if not path.is_file():
        return False
    checkpoints = list(checkpoint_root.rglob("*.pt"))
    if len(checkpoints) != 20:
        return False
    return path.stat().st_mtime >= max(checkpoint.stat().st_mtime for checkpoint in checkpoints)


@dataclass
class Task:
    task_id: str
    command: list[str]
    category: str
    completion_check: Callable[[], bool]
    max_attempts: int
    failure_signature: Callable[[], str | None] | None = None
    dependencies: tuple[str, ...] = ()
    state: str = "pending"
    attempts: int = 0
    return_codes: list[int] = field(default_factory=list)
    failure_counts: dict[str, int] = field(default_factory=dict)
    started_at: str | None = None
    finished_at: str | None = None
    child_pid: int | None = None
    note: str | None = None

    def public(self) -> dict[str, Any]:
        return {
            "id": self.task_id,
            "category": self.category,
            "state": self.state,
            "attempts": self.attempts,
            "max_attempts": self.max_attempts,
            "return_codes": self.return_codes,
            "failure_counts": self.failure_counts,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "child_pid": self.child_pid,
            "dependencies": list(self.dependencies),
            "note": self.note,
            "command": self.command,
            "log": str((LOG_ROOT / f"{self.task_id}.log").relative_to(PROJECT_ROOT)),
        }


def train_task(dataset: str, slug: str, model: str, seed: int, batch_size: int) -> Task:
    checkpoint = RESULTS_ROOT / "formal_checkpoints_paired" / slug / model / f"seed_{seed}.pt"
    summary_dir = RESULTS_ROOT / "formal_training" / "seed_runs" / slug / model
    summary_name = f"seed_{seed}.json"
    command = [
        str(PYTHON),
        str(PROJECT_ROOT / "train.py"),
        "--datasets",
        dataset,
        "--model",
        model,
        "--runs",
        "1",
        "--epochs",
        "401",
        "--patience",
        "20",
        "--seed",
        str(seed),
        "--hidden_channels",
        "64",
        "--num_layers",
        "3",
        "--batch_size",
        str(batch_size),
        "--device",
        "cuda:0",
        "--results_dir",
        str(summary_dir),
        "--summary_name",
        summary_name,
        "--save_best_checkpoints",
        "--checkpoint_dir",
        str(RESULTS_ROOT / "formal_checkpoints_paired"),
    ]
    return Task(
        task_id=f"train_{slug}_{model}_seed_{seed}",
        command=command,
        category="training",
        completion_check=lambda: checkpoint_complete(checkpoint, dataset, model, seed),
        max_attempts=5,
    )


def external_task(dataset_slug: str, batch_size: int, dependency: str | None = None) -> Task:
    checkpoint_root = RESULTS_ROOT / "formal_checkpoints_paired" / dataset_slug
    output_dir = RESULTS_ROOT / f"external_eval_{dataset_slug}_mixed_n1000_cached"
    status_path = output_dir / "suite_status.json"

    def failed_checkpoint_signature() -> str | None:
        payload = load_json(status_path)
        if payload is None or not isinstance(payload.get("tasks"), list):
            return None
        failed_ids = sorted(
            str(item.get("id")) for item in payload["tasks"] if item.get("state") == "failed"
        )
        return "|".join(failed_ids) if failed_ids else None

    command = [
        str(PYTHON),
        str(PROJECT_ROOT / "scripts" / "run_external_evaluation_suite.py"),
        str(checkpoint_root),
        "--output-dir",
        str(output_dir),
        "--device",
        "cuda:0",
        "--strategies",
        "mixed",
        "--batch-size",
        str(batch_size),
        "--ranking-negatives",
        "1000",
        "--corruption-direction",
        "target",
        "--ks",
        "10,50,100",
        "--scoring-mode",
        "cached",
        "--cache-parity-edges",
        "256",
        "--cache-parity-atol",
        "1e-5",
        "--cache-parity-rtol",
        "1e-5",
        "--profile-mode",
        "none",
        "--fail-fast",
    ]
    return Task(
        task_id=f"external_{dataset_slug}_mixed_n1000_cached",
        command=command,
        category="scientific_gate",
        completion_check=lambda: suite_complete(status_path),
        max_attempts=100,
        failure_signature=failed_checkpoint_signature,
        dependencies=(dependency,) if dependency else (),
    )


def manifest_task(dataset: str, slug: str, dependencies: tuple[str, ...]) -> tuple[Task, Path]:
    checkpoint_root = RESULTS_ROOT / "formal_checkpoints_paired" / slug
    output = RESULTS_ROOT / "formal_training" / f"formal_{slug}_paired_checkpoint_manifest.json"
    command = [
        str(PYTHON),
        str(PROJECT_ROOT / "scripts" / "build_paired_summary_from_checkpoints.py"),
        str(checkpoint_root),
        "--dataset",
        dataset,
        "--expected-seeds",
        "2-11",
        "--expected-core-sha256",
        FROZEN_CORE_SHA256,
        "--output",
        str(output),
    ]
    return (
        Task(
            task_id=f"manifest_{slug}",
            command=command,
            category="scientific_gate",
            completion_check=lambda: manifest_complete(output, checkpoint_root),
            max_attempts=3,
            dependencies=dependencies,
        ),
        output,
    )


def audit_task(dataset_slug: str, manifest: Path, dependency: str) -> Task:
    output = RESULTS_ROOT / f"audit_{dataset_slug}_paired_run.json"
    command = [
        str(PYTHON),
        str(PROJECT_ROOT / "scripts" / "audit_paired_run.py"),
        str(manifest),
        "--expected-seeds",
        "2-11",
        "--expected-core-sha256",
        FROZEN_CORE_SHA256,
        "--output",
        str(output),
    ]
    return Task(
        task_id=f"audit_{dataset_slug}",
        command=command,
        category="scientific_gate",
        completion_check=lambda: audit_complete(output, manifest),
        max_attempts=3,
        dependencies=(dependency,),
    )


def build_queue() -> list[Task]:
    tasks = [external_task("dblp", 16384)]
    datasets = (
        ("CoRA", "cora", 4096),
        ("PubMed", "pubmed", 16384),
        ("Coauthor_CS", "coauthor_cs", 16384),
        ("Twitch_EN", "twitch_en", 8192),
    )
    for dataset, slug, batch_size in datasets:
        training_ids: list[str] = []
        for model in MODEL_NAMES:
            for seed in SEEDS:
                task = train_task(dataset, slug, model, seed, batch_size)
                tasks.append(task)
                training_ids.append(task.task_id)
        manifest, manifest_path = manifest_task(dataset, slug, tuple(training_ids))
        tasks.append(manifest)
        audit = audit_task(slug, manifest_path, manifest.task_id)
        tasks.append(audit)
        tasks.append(external_task(slug, batch_size, audit.task_id))
    return tasks


class WorkQueue:
    def __init__(self, tasks: list[Task]) -> None:
        self.tasks = tasks
        self.run_id = str(uuid.uuid4())
        self.started_at = utc_now()
        self.finished_at: str | None = None
        self.state = "running"
        self.current_task: str | None = None
        self.child_pid: int | None = None
        self.resume_count = 0
        previous = load_json(STATUS_PATH)
        if previous is not None:
            self.resume_count = int(previous.get("resume_count", 0)) + 1

    def write_state(self) -> None:
        completed = sum(task.state in {"completed", "skipped_existing"} for task in self.tasks)
        payload = {
            "version": 1,
            "run_id": self.run_id,
            "supervisor_pid": os.getpid(),
            "python": str(PYTHON),
            "state": self.state,
            "started_at": self.started_at,
            "updated_at": utc_now(),
            "finished_at": self.finished_at,
            "resume_count": self.resume_count,
            "heartbeat_seconds": HEARTBEAT_SECONDS,
            "current_task": self.current_task,
            "child_pid": self.child_pid,
            "progress": {"completed": completed, "total": len(self.tasks)},
            "frozen_core_sha256": FROZEN_CORE_SHA256,
            "tasks": [task.public() for task in self.tasks],
        }
        atomic_write_json(STATUS_PATH, payload)
        atomic_write_json(
            HEARTBEAT_PATH,
            {
                "run_id": self.run_id,
                "supervisor_pid": os.getpid(),
                "state": self.state,
                "timestamp": utc_now(),
                "current_task": self.current_task,
                "child_pid": self.child_pid,
                "completed": completed,
                "total": len(self.tasks),
            },
        )

    def core_gate_passes(self) -> bool:
        return sha256(PROJECT_ROOT / "models" / "aslam.py") == FROZEN_CORE_SHA256

    def dependencies_complete(self, task: Task) -> bool:
        states = {item.task_id: item.state for item in self.tasks}
        return all(states.get(dependency) in {"completed", "skipped_existing"} for dependency in task.dependencies)

    def run_task(self, task: Task) -> bool:
        if task.completion_check():
            task.state = "skipped_existing"
            task.finished_at = utc_now()
            task.note = "Validated existing artifact; no overwrite performed."
            self.write_state()
            return True
        if not self.dependencies_complete(task):
            task.state = "blocked"
            task.note = "A required predecessor did not complete."
            return False

        log_path = LOG_ROOT / f"{task.task_id}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        while task.attempts < task.max_attempts:
            if not self.core_gate_passes():
                task.state = "blocked"
                task.note = "Frozen models/aslam.py SHA256 gate failed."
                return False
            task.attempts += 1
            task.state = "running"
            task.started_at = task.started_at or utc_now()
            task.note = f"Attempt {task.attempts}/{task.max_attempts}"
            self.current_task = task.task_id
            self.write_state()
            with log_path.open("a", encoding="utf-8") as log_stream:
                log_stream.write(
                    f"\n=== attempt {task.attempts} started {utc_now()} ===\n"
                    + json.dumps(task.command, ensure_ascii=False)
                    + "\n"
                )
                log_stream.flush()
                creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                process = subprocess.Popen(
                    task.command,
                    cwd=PROJECT_ROOT,
                    stdout=log_stream,
                    stderr=subprocess.STDOUT,
                    text=True,
                    creationflags=creationflags,
                )
                task.child_pid = process.pid
                self.child_pid = process.pid
                self.write_state()
                next_heartbeat = time.monotonic() + HEARTBEAT_SECONDS
                while process.poll() is None:
                    time.sleep(1)
                    if time.monotonic() >= next_heartbeat:
                        self.write_state()
                        next_heartbeat = time.monotonic() + HEARTBEAT_SECONDS
                return_code = int(process.returncode)
                log_stream.write(f"=== attempt {task.attempts} finished {utc_now()} rc={return_code} ===\n")
                log_stream.flush()
            task.return_codes.append(return_code)
            task.child_pid = None
            self.child_pid = None
            if return_code == 0 and task.completion_check():
                task.state = "completed"
                task.finished_at = utc_now()
                task.note = "Command and artifact validation passed."
                self.write_state()
                return True
            if task.completion_check():
                task.state = "completed"
                task.finished_at = utc_now()
                task.note = "Artifact validation passed despite a nonzero wrapper exit."
                self.write_state()
                return True
            signature = task.failure_signature() if task.failure_signature is not None else None
            if signature is not None:
                task.failure_counts[signature] = task.failure_counts.get(signature, 0) + 1
                if task.failure_counts[signature] >= 3:
                    task.state = "blocked"
                    task.finished_at = utc_now()
                    task.note = (
                        f"Scientific gate {signature} failed three times with identical parameters; "
                        "thresholds and protocol were not changed."
                    )
                    self.write_state()
                    return False
            task.state = "retry_wait"
            task.note = (
                f"Exit {return_code}; retrying unchanged after {RETRY_DELAY_SECONDS}s"
                + (f" (gate {signature}: {task.failure_counts[signature]}/3)." if signature else ".")
            )
            self.write_state()
            if task.attempts < task.max_attempts:
                wait_until = time.monotonic() + RETRY_DELAY_SECONDS
                while time.monotonic() < wait_until:
                    time.sleep(1)
                    if int(wait_until - time.monotonic()) % HEARTBEAT_SECONDS == 0:
                        self.write_state()

        task.state = "blocked"
        task.finished_at = utc_now()
        task.note = (
            "Retry limit reached with identical parameters; protocol and scientific thresholds "
            "were not changed."
        )
        self.write_state()
        return False

    def run(self) -> int:
        self.write_state()
        for task in self.tasks:
            self.current_task = task.task_id
            if not self.run_task(task):
                self.state = "blocked"
                self.finished_at = utc_now()
                self.child_pid = None
                self.write_state()
                return 1
        self.state = "completed"
        self.current_task = None
        self.finished_at = utc_now()
        self.child_pid = None
        self.write_state()
        return 0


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
        raise RuntimeError("Another revision work queue supervisor is already running") from exc
    return lock_stream


def main() -> int:
    lock_stream = acquire_lock()
    try:
        return WorkQueue(build_queue()).run()
    finally:
        lock_stream.seek(0)
        msvcrt.locking(lock_stream.fileno(), msvcrt.LK_UNLCK, 1)
        lock_stream.close()


if __name__ == "__main__":
    raise SystemExit(main())
