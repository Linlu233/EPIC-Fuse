from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path


os.environ["CUDA_VISIBLE_DEVICES"] = ""


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.lpformer_fixed_artifacts import (
    LPFORMER_PINNED_COMMIT,
    LPFormerPreprocessConfig,
    load_lpformer_fixed_artifact,
    materialize_official_lpformer_data,
    verify_pinned_lpformer_checkout,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit fixed ASLAM artifacts for the pinned official LPFormer source. "
            "Optional CPU materialization computes train-graph-only PPR; this command "
            "never trains or scores a model."
        )
    )
    parser.add_argument("dataset")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=Path("results/revision_2026/strong_baseline_artifacts"),
    )
    parser.add_argument(
        "--lpformer-root",
        type=Path,
        default=Path("external/official_baselines/LPFormer"),
    )
    parser.add_argument(
        "--cache-root",
        type=Path,
        default=Path("results/revision_2026/lpformer_cache"),
    )
    parser.add_argument("--kind", choices=("binary", "ranking"), default="binary")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--alpha", type=float, default=0.15)
    parser.add_argument("--eps", type=float, default=1e-4)
    parser.add_argument("--materialize-official", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    lpformer_root = verify_pinned_lpformer_checkout(args.lpformer_root)
    artifact = load_lpformer_fixed_artifact(
        args.artifact_root,
        dataset=args.dataset,
        seed=args.seed,
    )
    layout = artifact.candidate_layout(kind=args.kind, split=args.split)
    config = LPFormerPreprocessConfig(alpha=args.alpha, eps=args.eps)
    summary: dict[str, object] = {
        "status": "validated",
        "training_or_scoring_started": False,
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "official_lpformer_root": str(lpformer_root),
        "official_lpformer_commit": LPFORMER_PINNED_COMMIT,
        "dataset": artifact.dataset,
        "seed": artifact.seed,
        "artifact_cache_key": artifact.cache_key,
        "train_graph_hash": artifact.train_graph_hash,
        "message_edge_count": int(artifact.train_message_edge_index.size(1)),
        "candidate_kind": args.kind,
        "candidate_split": args.split,
        "candidate_fingerprint": layout.fingerprint,
        "positive_count": layout.positive_count,
        "negative_count": layout.negative_count,
        "negatives_per_positive": layout.negatives_per_positive,
        "known_positive_exclusion": artifact.metadata["known_positive_exclusion"],
        "endpoint_symmetry": artifact.metadata["endpoint_symmetry"],
        "preprocess_config": asdict(config),
        "preprocess_config_hash": config.fingerprint,
        "official_data_materialized": False,
    }
    if args.materialize_official:
        materialized = materialize_official_lpformer_data(
            artifact,
            lpformer_root=lpformer_root,
            cache_root=args.cache_root,
            config=config,
            device="cpu",
        )
        summary.update(
            {
                "status": "validated_and_materialized",
                "official_data_materialized": True,
                "cache_directory": str(materialized.cache_directory),
                "cache_manifest": str(materialized.cache_manifest),
                "ppr_nonzero_count": int(materialized.data["ppr"]._nnz()),
            }
        )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
