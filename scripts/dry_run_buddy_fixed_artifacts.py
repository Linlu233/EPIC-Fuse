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

from utils.buddy_fixed_artifacts import (
    BUDDY_PINNED_COMMIT,
    BuddyPreprocessConfig,
    build_official_buddy_dataset_pair,
    load_buddy_fixed_artifact,
    verify_pinned_buddy_checkout,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate a fixed strong-baseline artifact for the pinned official BUDDY "
            "source. Optionally materialize official HashDataset preprocessing on CPU; "
            "this command never trains or scores a model."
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
        "--buddy-root",
        type=Path,
        default=Path("external/official_baselines/BUDDY"),
    )
    parser.add_argument(
        "--cache-root",
        type=Path,
        default=Path("results/revision_2026/buddy_cache"),
    )
    parser.add_argument("--kind", choices=("binary", "ranking"), default="binary")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--materialize-official", action="store_true")
    parser.add_argument("--max-hash-hops", type=int, default=2)
    parser.add_argument("--hll-p", type=int, default=8)
    parser.add_argument("--minhash-num-perm", type=int, default=128)
    parser.add_argument("--sign-k", type=int, default=0)
    parser.add_argument("--subgraph-feature-batch-size", type=int, default=1_000_000)
    parser.add_argument("--cache-subgraph-features", action="store_true")
    parser.add_argument("--load-features", action="store_true")
    parser.add_argument("--load-hashes", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    buddy_root = verify_pinned_buddy_checkout(args.buddy_root)
    artifact = load_buddy_fixed_artifact(
        args.artifact_root,
        dataset=args.dataset,
        seed=args.seed,
    )
    layout = artifact.candidate_layout(kind=args.kind, split=args.split)
    config = BuddyPreprocessConfig(
        max_hash_hops=args.max_hash_hops,
        hll_p=args.hll_p,
        minhash_num_perm=args.minhash_num_perm,
        sign_k=args.sign_k,
        load_features=args.load_features,
        load_hashes=args.load_hashes,
        cache_subgraph_features=args.cache_subgraph_features,
        subgraph_feature_batch_size=args.subgraph_feature_batch_size,
    )
    summary: dict[str, object] = {
        "status": "validated",
        "training_or_scoring_started": False,
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "official_buddy_root": str(buddy_root),
        "official_buddy_commit": BUDDY_PINNED_COMMIT,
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
        "endpoint_symmetry": artifact.metadata["endpoint_symmetry"],
        "preprocess_config_hash": config.fingerprint,
        "official_dataset_materialized": False,
    }
    if args.materialize_official:
        pair = build_official_buddy_dataset_pair(
            artifact,
            buddy_root=buddy_root,
            cache_root=args.cache_root,
            kind=args.kind,
            split=args.split,
            config=config,
        )
        summary.update(
            {
                "status": "validated_and_materialized",
                "official_dataset_materialized": True,
                "forward_link_count": int(len(pair.forward.links)),
                "reverse_link_count": int(len(pair.reverse.links)),
                "cache_directory": str(pair.cache_directory),
            }
        )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
