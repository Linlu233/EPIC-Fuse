from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.buddy_fixed_artifacts import load_buddy_fixed_artifact


MODEL_NAMES = ("aslam", "aslam_ssmattn")
DEFAULT_SUMMARY_DATASETS = {
    "dblp": "DBLP",
    "pubmed": "PubMed",
    "amazon_photo": "Amazon_Photo",
    "cora": "CoRA",
    "twitch_en": "Twitch_EN",
    "coauthor_cs": "Coauthor_CS",
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit fixed strong-baseline artifacts against a completed paired-training "
            "summary. Every artifact is hash-validated and every split hash must match "
            "both paired models at the same seed."
        )
    )
    parser.add_argument("dataset", choices=tuple(DEFAULT_SUMMARY_DATASETS))
    parser.add_argument("summary", type=Path)
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=Path("results/revision_2026/strong_baseline_artifacts"),
    )
    parser.add_argument("--summary-dataset", default=None)
    parser.add_argument("--expected-seeds", default="2,3,4,5,6,7,8,9,10,11")
    parser.add_argument("--expected-core-sha256", default=None)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _parse_seeds(specification: str) -> list[int]:
    seeds = sorted({int(token.strip()) for token in specification.split(",") if token.strip()})
    if not seeds or any(seed < 0 for seed in seeds):
        raise ValueError("--expected-seeds must contain non-negative integers")
    return seeds


def _run_map(dataset_payload: dict[str, Any], model_name: str) -> dict[int, dict[str, Any]]:
    model_payload = dataset_payload.get(model_name)
    runs = model_payload.get("runs") if isinstance(model_payload, dict) else None
    if not isinstance(runs, list):
        raise RuntimeError(f"Missing {model_name}.runs in paired summary")
    mapped: dict[int, dict[str, Any]] = {}
    for run in runs:
        seed = int(run["seed"])
        if seed in mapped:
            raise RuntimeError(f"Duplicate {model_name} seed {seed}")
        mapped[seed] = run
    return mapped


def _normalized_split_hashes(payload: Any) -> dict[str, str]:
    if not isinstance(payload, dict):
        raise RuntimeError("Split hashes must be an object")
    names = ("train", "val", "test")
    if any(not isinstance(payload.get(name), str) for name in names):
        raise RuntimeError("Split hashes must contain train, val, and test")
    return {name: payload[name].upper() for name in names}


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def run_audit(args: argparse.Namespace) -> dict[str, Any]:
    artifact_root = _resolve(args.artifact_root)
    summary_path = _resolve(args.summary)
    manifest_path = artifact_root / args.dataset / "manifest.json"
    expected_seeds = _parse_seeds(args.expected_seeds)
    core_path = PROJECT_ROOT / "models" / "aslam.py"
    current_core_sha256 = _sha256(core_path)
    expected_core_sha256 = (
        args.expected_core_sha256.upper()
        if args.expected_core_sha256 is not None
        else current_core_sha256
    )
    report: dict[str, Any] = {
        "schema_version": 1,
        "audit_type": "strong_baseline_fixed_artifact_pairing",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "fail",
        "dataset": args.dataset,
        "summary": str(summary_path),
        "manifest": str(manifest_path),
        "expected_seeds": expected_seeds,
        "core_model": {
            "path": str(core_path),
            "expected_sha256": expected_core_sha256,
            "current_sha256": current_core_sha256,
            "match": current_core_sha256 == expected_core_sha256,
        },
        "seeds": [],
        "errors": [],
    }
    if current_core_sha256 != expected_core_sha256:
        report["errors"].append("Current core-model hash differs from the expected hash")
    if not manifest_path.is_file():
        report["errors"].append("Artifact manifest is missing")
        return report
    if not summary_path.is_file():
        report["errors"].append("Paired-training summary is missing")
        return report

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary_dataset = args.summary_dataset or DEFAULT_SUMMARY_DATASETS[args.dataset]
    dataset_payload = summary.get("datasets", {}).get(summary_dataset)
    if not isinstance(dataset_payload, dict):
        report["errors"].append(
            f"Paired summary does not contain dataset key {summary_dataset!r}"
        )
        return report

    manifest_seeds = sorted(int(seed) for seed in manifest.get("seeds", []))
    if manifest_seeds != expected_seeds:
        report["errors"].append(
            f"Manifest seeds {manifest_seeds} do not match {expected_seeds}"
        )
    split_entries = {
        int(entry["seed"]): entry for entry in manifest.get("split_artifacts", [])
    }
    if sorted(split_entries) != expected_seeds:
        report["errors"].append("Manifest split-artifact seeds are incomplete or duplicated")

    run_maps: dict[str, dict[int, dict[str, Any]]] = {}
    for model_name in MODEL_NAMES:
        try:
            run_maps[model_name] = _run_map(dataset_payload, model_name)
        except Exception as error:
            report["errors"].append(f"{type(error).__name__}: {error}")
            run_maps[model_name] = {}
        if sorted(run_maps[model_name]) != expected_seeds:
            report["errors"].append(
                f"{model_name} seeds {sorted(run_maps[model_name])} do not match {expected_seeds}"
            )

    for seed in expected_seeds:
        seed_report: dict[str, Any] = {
            "seed": seed,
            "artifact_valid": False,
            "split_hashes_match": False,
            "ranking_negatives_per_positive": None,
            "train_graph_hash": None,
            "errors": [],
        }
        try:
            artifact = load_buddy_fixed_artifact(artifact_root, args.dataset, seed)
            seed_report["artifact_valid"] = True
            seed_report["ranking_negatives_per_positive"] = (
                artifact.ranking.negatives_per_positive
            )
            seed_report["train_graph_hash"] = artifact.train_graph_hash
            entry = split_entries[seed]
            artifact_hashes = _normalized_split_hashes(
                entry.get("tensor_hashes", {}).get("splits")
            )
            model_hashes = {
                model_name: _normalized_split_hashes(
                    run_maps[model_name][seed].get("split_hashes")
                )
                for model_name in MODEL_NAMES
            }
            seed_report["split_hashes_match"] = all(
                hashes == artifact_hashes for hashes in model_hashes.values()
            )
            seed_report["split_hashes"] = {
                "artifact": artifact_hashes,
                **model_hashes,
            }
            if not seed_report["split_hashes_match"]:
                seed_report["errors"].append(
                    "Artifact split hashes differ from one or both paired models"
                )
            if artifact.ranking.negatives_per_positive != int(
                manifest.get("protocol", {}).get("ranking_negatives", -1)
            ):
                seed_report["errors"].append(
                    "Ranking-negative count differs from the manifest protocol"
                )
            del artifact
            gc.collect()
        except Exception as error:
            seed_report["errors"].append(f"{type(error).__name__}: {error}")
        if seed_report["errors"]:
            report["errors"].append(
                f"seed {seed}: {'; '.join(seed_report['errors'])}"
            )
        report["seeds"].append(seed_report)

    report["status"] = "pass" if not report["errors"] else "fail"
    return report


def main() -> int:
    args = _parse_args()
    try:
        report = run_audit(args)
    except Exception as error:
        report = {
            "schema_version": 1,
            "audit_type": "strong_baseline_fixed_artifact_pairing",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": "fail",
            "errors": [f"{type(error).__name__}: {error}"],
            "seeds": [],
        }
    output_path = _resolve(args.output)
    _write_json(output_path, report)
    print(f"strong-baseline artifact audit {report['status'].upper()}: {output_path}")
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
