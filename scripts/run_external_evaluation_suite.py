from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVALUATOR = PROJECT_ROOT / "scripts" / "evaluate_checkpoint_external.py"
STRATEGIES = ("uniform", "two_hop", "degree_matched", "mixed")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run external checkpoint evaluation sequentially over four negative strategies."
    )
    parser.add_argument(
        "checkpoint_roots",
        type=Path,
        nargs="+",
        help="Checkpoint .pt files or directories searched recursively for .pt files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/external_evaluation_suite"),
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--strategies",
        nargs="+",
        choices=STRATEGIES,
        default=list(STRATEGIES),
        help="Negative strategies to evaluate (default: all four).",
    )
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--ranking-negatives", type=int, default=100)
    parser.add_argument(
        "--corruption-direction", choices=["target", "source"], default="target"
    )
    parser.add_argument("--ks", default="10,50,100")
    parser.add_argument(
        "--scoring-mode", choices=["cached", "uncached"], default="cached"
    )
    parser.add_argument("--cache-parity-edges", type=int, default=256)
    parser.add_argument("--cache-parity-atol", type=float, default=1e-5)
    parser.add_argument("--cache-parity-rtol", type=float, default=1e-5)
    parser.add_argument(
        "--profile-mode", choices=["none", "cached", "uncached"], default="none"
    )
    parser.add_argument("--timing-valid", action="store_true")
    parser.add_argument("--profile-edges", type=int, default=4096)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--allow-missing-provenance", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _discover_checkpoints(roots: Sequence[Path]) -> list[Path]:
    checkpoints: set[Path] = set()
    for raw_root in roots:
        root = raw_root.resolve()
        if root.is_file():
            if root.suffix.lower() != ".pt":
                raise ValueError(f"Checkpoint file must use .pt: {root}")
            checkpoints.add(root)
        elif root.is_dir():
            checkpoints.update(path.resolve() for path in root.rglob("*.pt") if path.is_file())
        else:
            raise FileNotFoundError(root)
    return sorted(checkpoints, key=lambda path: str(path).casefold())


def _checkpoint_id(path: Path) -> str:
    path_hash = hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:12]
    safe_stem = "".join(character if character.isalnum() else "_" for character in path.stem)
    return f"{safe_stem}_{path_hash}"


def _write_status(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def _build_command(
    args: argparse.Namespace,
    checkpoint: Path,
    strategy: str,
    output_path: Path,
) -> list[str]:
    command = [
        sys.executable,
        str(EVALUATOR),
        str(checkpoint),
        "--device",
        args.device,
        "--batch-size",
        str(args.batch_size),
        "--ranking-negatives",
        str(args.ranking_negatives),
        "--negative-strategy",
        strategy,
        "--corruption-direction",
        args.corruption_direction,
        "--ks",
        args.ks,
        "--scoring-mode",
        args.scoring_mode,
        "--cache-parity-edges",
        str(args.cache_parity_edges),
        "--cache-parity-atol",
        str(args.cache_parity_atol),
        "--cache-parity-rtol",
        str(args.cache_parity_rtol),
        "--profile-mode",
        args.profile_mode,
        "--profile-edges",
        str(args.profile_edges),
        "--warmup",
        str(args.warmup),
        "--repeats",
        str(args.repeats),
        "--output",
        str(output_path),
    ]
    if args.allow_missing_provenance:
        command.append("--allow-missing-provenance")
    if args.timing_valid:
        command.append("--timing-valid")
    return command


def main() -> int:
    args = _parse_args()
    checkpoints = _discover_checkpoints(args.checkpoint_roots)
    if not checkpoints:
        raise RuntimeError("No .pt checkpoints were found.")

    output_dir = args.output_dir.resolve()
    tasks: list[dict[str, Any]] = []
    for checkpoint in checkpoints:
        checkpoint_id = _checkpoint_id(checkpoint)
        checkpoint_dir = output_dir / checkpoint_id
        for strategy in dict.fromkeys(args.strategies):
            task_id = f"{checkpoint_id}:{args.corruption_direction}:{strategy}"
            output_path = checkpoint_dir / f"{args.corruption_direction}_{strategy}.json"
            log_path = checkpoint_dir / f"{args.corruption_direction}_{strategy}.log"
            command = _build_command(args, checkpoint, strategy, output_path)
            tasks.append(
                {
                    "id": task_id,
                    "checkpoint": str(checkpoint),
                    "strategy": strategy,
                    "corruption_direction": args.corruption_direction,
                    "output": str(output_path),
                    "log": str(log_path),
                    "command": command,
                    "state": "planned",
                    "returncode": None,
                }
            )

    if args.dry_run:
        print(json.dumps({"dry_run": True, "tasks": tasks}, indent=2, ensure_ascii=False))
        return 0

    status_path = output_dir / "suite_status.json"
    status: dict[str, Any] = {
        "version": 1,
        "started_at": _timestamp(),
        "updated_at": _timestamp(),
        "completed_at": None,
        "checkpoint_roots": [str(path.resolve()) for path in args.checkpoint_roots],
        "output_dir": str(output_dir),
        "tasks": tasks,
    }
    _write_status(status_path, status)

    failures = 0
    for task in tasks:
        output_path = Path(task["output"])
        log_path = Path(task["log"])
        if output_path.exists() and not args.overwrite:
            task["state"] = "skipped_existing"
            task["finished_at"] = _timestamp()
            status["updated_at"] = _timestamp()
            _write_status(status_path, status)
            continue

        output_path.parent.mkdir(parents=True, exist_ok=True)
        task["state"] = "running"
        task["started_at"] = _timestamp()
        status["updated_at"] = _timestamp()
        _write_status(status_path, status)
        try:
            with log_path.open("w", encoding="utf-8") as log_stream:
                completed = subprocess.run(
                    task["command"],
                    cwd=PROJECT_ROOT,
                    stdout=log_stream,
                    stderr=subprocess.STDOUT,
                    check=False,
                    text=True,
                )
            task["returncode"] = int(completed.returncode)
            task["state"] = "completed" if completed.returncode == 0 else "failed"
            if completed.returncode != 0:
                failures += 1
        except KeyboardInterrupt:
            task["state"] = "interrupted"
            task["finished_at"] = _timestamp()
            status["updated_at"] = _timestamp()
            _write_status(status_path, status)
            return 130
        task["finished_at"] = _timestamp()
        status["updated_at"] = _timestamp()
        _write_status(status_path, status)
        if failures and args.fail_fast:
            break

    status["completed_at"] = _timestamp()
    status["updated_at"] = status["completed_at"]
    status["failures"] = failures
    _write_status(status_path, status)
    print(f"Suite status: {status_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
