from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_NAMES = ("aslam", "aslam_ssmattn")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build an auditable paired-run summary from saved checkpoint metadata."
    )
    parser.add_argument("checkpoint_root", type=Path)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--expected-seeds", default="2-11")
    parser.add_argument("--expected-core-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def parse_seeds(specification: str) -> list[int]:
    seeds: set[int] = set()
    for item in specification.split(","):
        token = item.strip()
        if not token:
            continue
        if "-" in token:
            start_text, end_text = token.split("-", 1)
            start, end = int(start_text), int(end_text)
            if end < start:
                raise ValueError(f"Invalid seed range: {token}")
            seeds.update(range(start, end + 1))
        else:
            seeds.add(int(token))
    if not seeds:
        raise ValueError("At least one expected seed is required")
    return sorted(seeds)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def load_checkpoint(path: Path) -> dict[str, Any]:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict):
        raise TypeError(f"Checkpoint is not an object: {path}")
    return payload


def summarize(values: list[float]) -> dict[str, float]:
    return {
        "mean": float(mean(values)),
        "std": float(pstdev(values)) if len(values) > 1 else 0.0,
    }


def relative_display(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def checkpoint_to_run(
    checkpoint_path: Path,
    payload: dict[str, Any],
    dataset: str,
    model: str,
    seed: int,
    expected_core_sha256: str,
) -> dict[str, Any]:
    required = {
        "dataset",
        "model",
        "seed",
        "core_model_sha256",
        "best_epoch",
        "split_hashes",
        "validation_metrics",
        "test_metrics",
    }
    missing = sorted(required - payload.keys())
    if missing:
        raise ValueError(f"{checkpoint_path} lacks metadata fields: {missing}")
    checks = {
        "dataset": payload["dataset"] == dataset,
        "model": payload["model"] == model,
        "seed": int(payload["seed"]) == seed,
        "core_model_sha256": str(payload["core_model_sha256"]).upper()
        == expected_core_sha256,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError(f"{checkpoint_path} failed metadata checks: {failed}")
    split_hashes = payload["split_hashes"]
    if not isinstance(split_hashes, dict) or set(split_hashes) != {"train", "val", "test"}:
        raise ValueError(f"{checkpoint_path} has invalid split hashes")
    return {
        "dataset": dataset,
        "model": model,
        "seed": seed,
        "best_epoch": int(payload["best_epoch"]),
        "val": payload["validation_metrics"],
        "test": payload["test_metrics"],
        "history": [],
        "history_status": "not_stored_in_checkpoint",
        "split_hashes": split_hashes,
        "checkpoint": relative_display(checkpoint_path),
        "provenance": "reconstructed_verbatim_from_checkpoint_metadata",
    }


def model_summary(runs: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "runs": runs,
        "test_auc": summarize([float(run["test"]["AUC"]) for run in runs]),
        "test_ap": summarize([float(run["test"]["AP"]) for run in runs]),
        "best_epoch": summarize([float(run["best_epoch"]) for run in runs]),
    }


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> int:
    args = parse_args()
    checkpoint_root = resolve_path(args.checkpoint_root)
    output_path = resolve_path(args.output)
    expected_seeds = parse_seeds(args.expected_seeds)
    expected_core_sha256 = args.expected_core_sha256.strip().upper()
    current_core_sha256 = sha256(PROJECT_ROOT / "models" / "aslam.py")
    if current_core_sha256 != expected_core_sha256:
        raise RuntimeError(
            f"Frozen core hash mismatch: expected {expected_core_sha256}, got {current_core_sha256}"
        )

    expected_paths = {
        (model, seed): (checkpoint_root / model / f"seed_{seed}.pt").resolve()
        for model in MODEL_NAMES
        for seed in expected_seeds
    }
    missing_paths = [str(path) for path in expected_paths.values() if not path.is_file()]
    if missing_paths:
        raise FileNotFoundError(f"Missing {len(missing_paths)} checkpoint(s): {missing_paths}")
    actual_paths = {path.resolve() for path in checkpoint_root.rglob("*.pt")}
    extra_paths = sorted(str(path) for path in actual_paths - set(expected_paths.values()))
    if extra_paths:
        raise RuntimeError(f"Unexpected checkpoint(s) under paired scope: {extra_paths}")

    per_model: dict[str, Any] = {}
    first_training_args: dict[str, Any] | None = None
    for model in MODEL_NAMES:
        runs: list[dict[str, Any]] = []
        for seed in expected_seeds:
            path = expected_paths[(model, seed)]
            checkpoint = load_checkpoint(path)
            if first_training_args is None and isinstance(checkpoint.get("training_args"), dict):
                first_training_args = dict(checkpoint["training_args"])
            runs.append(
                checkpoint_to_run(
                    path,
                    checkpoint,
                    args.dataset,
                    model,
                    seed,
                    expected_core_sha256,
                )
            )
        per_model[model] = model_summary(runs)

    baseline = per_model["aslam"]
    proposed = per_model["aslam_ssmattn"]
    per_model["delta_aslam_ssmattn"] = {
        "auc_mean_gain": proposed["test_auc"]["mean"] - baseline["test_auc"]["mean"],
        "ap_mean_gain": proposed["test_ap"]["mean"] - baseline["test_ap"]["mean"],
    }
    training_args = first_training_args or {}
    training_args.update(
        {
            "datasets": args.dataset,
            "model": "compare",
            "runs": len(expected_seeds),
            "seed": expected_seeds[0],
            "checkpoint_manifest": True,
        }
    )
    output = {
        "schema_version": 1,
        "summary_type": "paired_checkpoint_manifest",
        "args": training_args,
        "datasets": {args.dataset: per_model},
        "provenance": {
            "source": "saved_checkpoint_metadata",
            "history_reconstructed": False,
            "metrics_reconstructed": False,
            "expected_core_sha256": expected_core_sha256,
            "checkpoint_root": relative_display(checkpoint_root),
        },
    }
    atomic_write_json(output_path, output)
    print(f"Checkpoint manifest written: {relative_display(output_path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
