from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


os.environ["CUDA_VISIBLE_DEVICES"] = ""


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.nbfnet_fixed_artifacts import (
    NBFNET_PINNED_COMMIT,
    load_nbfnet_fixed_artifact,
    probe_official_nbfnet_runtime,
    verify_pinned_nbfnet_checkout,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit fixed ASLAM artifacts for the pinned official NBFNet source. "
            "This CPU-only command never trains or scores a model."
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
        "--nbfnet-root",
        type=Path,
        default=Path("external/official_baselines/NBFNet"),
    )
    parser.add_argument("--kind", choices=("binary", "ranking"), default="binary")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    nbfnet_root = verify_pinned_nbfnet_checkout(args.nbfnet_root)
    artifact = load_nbfnet_fixed_artifact(
        args.artifact_root,
        dataset=args.dataset,
        seed=args.seed,
    )
    layout = artifact.candidate_layout(kind=args.kind, split=args.split)
    pair = artifact.endpoint_pair(kind=args.kind, split=args.split)
    summary = {
        "status": "input_gate_passed",
        "training_or_scoring_started": False,
        "performance_metrics_produced": False,
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "official_nbfnet_root": str(nbfnet_root),
        "official_nbfnet_commit": NBFNET_PINNED_COMMIT,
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
        "endpoint_pair_count": pair.candidate_count,
        "message_graph_audit": artifact.metadata["message_graph_audit"],
        "known_positive_exclusion": artifact.metadata["known_positive_exclusion"],
        "internal_negative_sampling": artifact.metadata["internal_negative_sampling"],
        "endpoint_symmetry": artifact.metadata["endpoint_symmetry"],
        "training_target_policy": artifact.metadata["training_target_policy"],
        "node_feature_policy": artifact.metadata["node_feature_policy"],
        "official_runtime": probe_official_nbfnet_runtime(nbfnet_root),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
