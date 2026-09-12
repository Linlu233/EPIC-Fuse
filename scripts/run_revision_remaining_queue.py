from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import run_revision_work_queue as queue


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = PROJECT_ROOT / "results" / "revision_2026"
QUEUE_ROOT = RESULTS_ROOT / "remaining_queue"
PYTHON = Path(sys.executable).resolve()
CORE_SHA256 = queue.FROZEN_CORE_SHA256
SEEDS = tuple(range(2, 12))
MODELS = ("aslam", "aslam_ssmattn")
DATASETS = (
    ("DBLP", "dblp", 16384),
    ("PubMed", "pubmed", 16384),
    ("Amazon_Photo", "amazon_photo", 16384),
    ("CoRA", "cora", 4096),
    ("Twitch_EN", "twitch_en", 8192),
    ("Coauthor_CS", "coauthor_cs", 16384),
)


queue.QUEUE_ROOT = QUEUE_ROOT
queue.STATUS_PATH = QUEUE_ROOT / "status.json"
queue.HEARTBEAT_PATH = QUEUE_ROOT / "heartbeat.json"
queue.LOCK_PATH = QUEUE_ROOT / "queue.lock"
queue.LOG_ROOT = QUEUE_ROOT / "logs"


def _load(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def nf_complete() -> bool:
    root = RESULTS_ROOT / "nf_bot_iot_model_suite_formal_b16384"
    status = _load(root / "suite_status.json")
    if status is None or int(status.get("failures", 1)) != 0:
        return False
    tasks = status.get("tasks")
    if not isinstance(tasks, list) or len(tasks) != 20:
        return False
    if not all(task.get("state") in {"completed", "skipped_existing"} for task in tasks):
        return False
    reports = sorted(root.glob("*/seed_*/target_fixed_hard.json"))
    if len(reports) != 20:
        return False
    for path in reports:
        report = _load(path)
        if report is None:
            return False
        protocol = report.get("protocol", {})
        integrity = report.get("integrity", {})
        efficiency = report.get("efficiency", {})
        diagnostics = report.get("negative_sampling", {}).get("ranking_diagnostics", {})
        if (
            str(protocol.get("core_model_sha256", "")).upper() != CORE_SHA256
            or protocol.get("endpoint_symmetry") != "average logits for (u,v) and (v,u)"
            or integrity.get("ranking_complete") is not True
            or diagnostics.get("provisional") is not False
            or efficiency.get("timing_valid") is not True
            or efficiency.get("training", {}).get("timing_valid") is not True
        ):
            return False
    return True


def factorial_complete(dataset: str, slug: str) -> bool:
    path = (
        RESULTS_ROOT
        / "factorial_ablation"
        / f"factorial_{slug}_runs10_epochs401_pat20_seed2_h64.json"
    )
    payload = _load(path)
    if payload is None:
        return False
    if (
        payload.get("status") != "completed"
        or int(payload.get("completed_cells", -1)) != 80
        or int(payload.get("total_cells", -1)) != 80
        or str(payload.get("core_model_sha256", "")).upper() != CORE_SHA256
    ):
        return False
    dataset_payload = payload.get("datasets", {}).get(dataset)
    if not isinstance(dataset_payload, dict) or len(dataset_payload) != 8:
        return False
    split_by_seed: dict[int, dict[str, str]] = {}
    for cell in dataset_payload.values():
        runs = cell.get("runs") if isinstance(cell, dict) else None
        if not isinstance(runs, list) or sorted(int(run["seed"]) for run in runs) != list(SEEDS):
            return False
        for run in runs:
            seed = int(run["seed"])
            hashes = run.get("split_hashes")
            if not isinstance(hashes, dict):
                return False
            if seed in split_by_seed and split_by_seed[seed] != hashes:
                return False
            split_by_seed[seed] = hashes
    return True


def efficiency_training_complete(dataset: str, model: str, seed: int, slug: str) -> bool:
    path = RESULTS_ROOT / "efficiency_training" / slug / model / f"seed_{seed}.json"
    payload = _load(path)
    if payload is None:
        return False
    dataset_payload = payload.get("datasets", {}).get(dataset, {})
    model_payload = dataset_payload.get(model, {}) if isinstance(dataset_payload, dict) else {}
    runs = model_payload.get("runs") if isinstance(model_payload, dict) else None
    if not isinstance(runs, list) or len(runs) != 1:
        return False
    run = runs[0]
    efficiency = run.get("efficiency", {})
    return (
        int(run.get("seed", -1)) == seed
        and isinstance(run.get("split_hashes"), dict)
        and _finite(efficiency.get("parameters"))
        and _finite(efficiency.get("train_seconds"))
        and _finite(efficiency.get("peak_memory_bytes"))
    )


def efficiency_profile_complete(slug: str) -> bool:
    root = RESULTS_ROOT / f"efficiency_profile_{slug}_uncached"
    status = _load(root / "suite_status.json")
    if status is None:
        return False
    tasks = status.get("tasks")
    if not isinstance(tasks, list) or len(tasks) != 20:
        return False
    reports = [Path(task["output"]) for task in tasks if task.get("output")]
    if len(reports) != 20:
        return False
    for path in reports:
        report = _load(path)
        if report is None:
            return False
        protocol = report.get("protocol", {})
        integrity = report.get("integrity", {})
        efficiency = report.get("efficiency", {})
        parity = integrity.get("cache_equivalence", {})
        if (
            str(protocol.get("core_model_sha256", "")).upper() != CORE_SHA256
            or protocol.get("scoring_mode") != "cached"
            or efficiency.get("profile_mode") != "uncached"
            or efficiency.get("timing_valid") is not True
            or parity.get("status") != "pass"
        ):
            return False
    return True


def json_status_complete(path: Path, expected_status: str = "pass") -> bool:
    payload = _load(path)
    return payload is not None and payload.get("status") == expected_status


def oom_signature(task_id: str) -> str | None:
    path = queue.LOG_ROOT / f"{task_id}.log"
    try:
        tail = path.read_text(encoding="utf-8", errors="replace")[-20000:].lower()
    except OSError:
        return None
    return "cuda_oom" if "out of memory" in tail and "cuda" in tail else None


def make_task(
    task_id: str,
    command: list[str],
    category: str,
    completion_check: Any,
    dependencies: tuple[str, ...] = (),
    max_attempts: int = 100,
) -> queue.Task:
    return queue.Task(
        task_id=task_id,
        command=command,
        category=category,
        completion_check=completion_check,
        max_attempts=max_attempts,
        dependencies=dependencies,
        failure_signature=lambda: oom_signature(task_id),
    )


def build_queue() -> list[queue.Task]:
    tasks: list[queue.Task] = []
    nf_id = "nf_bot_iot_formal_models"
    tasks.append(
        make_task(
            nf_id,
            [
                str(PYTHON),
                str(PROJECT_ROOT / "scripts" / "run_nf_bot_iot_model_suite.py"),
                "--device",
                "cuda:0",
                "--models",
                "aslam,aslam_ssmattn",
                "--seeds",
                "2,3,4,5,6,7,8,9,10,11",
                "--epochs",
                "401",
                "--patience",
                "20",
                "--batch-size",
                "8192",
                "--score-batch-size",
                "16384",
                "--ranking-query-batch",
                "32",
                "--ks",
                "10,50,100",
                "--profile-edges",
                "4096",
                "--warmup",
                "3",
                "--repeats",
                "20",
                "--timing-valid",
                "--resume",
                "--fail-fast",
                "--output-dir",
                str(RESULTS_ROOT / "nf_bot_iot_model_suite_formal_b16384"),
                "--checkpoint-dir",
                str(RESULTS_ROOT / "nf_bot_iot_model_checkpoints"),
            ],
            "nf_bot_iot",
            nf_complete,
        )
    )

    previous = nf_id
    factorial_ids: list[str] = []
    for dataset, slug, batch_size in DATASETS:
        task_id = f"factorial_{slug}"
        factorial_ids.append(task_id)
        tasks.append(
            make_task(
                task_id,
                [
                    str(PYTHON),
                    str(PROJECT_ROOT / "scripts" / "run_factorial_formal_dataset.py"),
                    "--dataset",
                    dataset,
                    "--dataset-slug",
                    slug,
                    "--batch-size",
                    str(batch_size),
                    "--device",
                    "cuda:0",
                ],
                "factorial",
                lambda dataset=dataset, slug=slug: factorial_complete(dataset, slug),
                (previous,),
            )
        )
        previous = task_id

    training_ids: list[str] = []
    for dataset, slug, batch_size in DATASETS:
        for model in MODELS:
            for seed in SEEDS:
                task_id = f"efficiency_train_{slug}_{model}_seed_{seed}"
                training_ids.append(task_id)
                output_dir = RESULTS_ROOT / "efficiency_training" / slug / model
                tasks.append(
                    make_task(
                        task_id,
                        [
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
                            str(output_dir),
                            "--summary_name",
                            f"seed_{seed}.json",
                        ],
                        "efficiency_training",
                        lambda dataset=dataset, model=model, seed=seed, slug=slug: efficiency_training_complete(
                            dataset, model, seed, slug
                        ),
                        (previous,),
                        max_attempts=5,
                    )
                )
                previous = task_id

    profile_ids: list[str] = []
    for dataset, slug, batch_size in DATASETS:
        task_id = f"efficiency_profile_{slug}"
        profile_ids.append(task_id)
        tasks.append(
            make_task(
                task_id,
                [
                    str(PYTHON),
                    str(PROJECT_ROOT / "scripts" / "run_external_evaluation_suite.py"),
                    str(RESULTS_ROOT / "formal_checkpoints_paired" / slug),
                    "--output-dir",
                    str(RESULTS_ROOT / f"efficiency_profile_{slug}_uncached"),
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
                    "uncached",
                    "--profile-edges",
                    "4096",
                    "--warmup",
                    "3",
                    "--repeats",
                    "20",
                    "--timing-valid",
                    "--fail-fast",
                ],
                "efficiency_inference",
                lambda slug=slug: efficiency_profile_complete(slug),
                (previous,),
            )
        )
        previous = task_id

    analysis_specs = (
        (
            "analyze_external_statistics",
            "analyze_revision_formal_results.py",
            RESULTS_ROOT / "formal_external_statistics.json",
        ),
        (
            "analyze_factorial_statistics",
            "analyze_factorial_results.py",
            RESULTS_ROOT / "factorial_statistics.json",
        ),
        (
            "analyze_efficiency_statistics",
            "analyze_efficiency_results.py",
            RESULTS_ROOT / "efficiency_statistics.json",
        ),
    )
    for task_id, script, output in analysis_specs:
        tasks.append(
            make_task(
                task_id,
                [str(PYTHON), str(PROJECT_ROOT / "scripts" / script)],
                "statistics",
                lambda output=output: json_status_complete(output),
                (previous,),
                max_attempts=3,
            )
        )
        previous = task_id
    return tasks


def main() -> int:
    lock_stream = queue.acquire_lock()
    try:
        return queue.WorkQueue(build_queue()).run()
    finally:
        lock_stream.seek(0)
        queue.msvcrt.locking(lock_stream.fileno(), queue.msvcrt.LK_UNLCK, 1)
        lock_stream.close()


if __name__ == "__main__":
    raise SystemExit(main())
