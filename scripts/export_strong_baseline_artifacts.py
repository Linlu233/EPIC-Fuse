from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch_geometric.data import Data


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.data_utils import create_link_splits, load_data
from utils.external_eval_utils import (
    grouped_negative_diagnostics,
    sample_grouped_negatives,
)
from utils.train_utils import seed_everything


SCHEMA_VERSION = "aslam-strong-baseline-artifact-v1"
FORMAL_DATASETS = (
    "dblp",
    "pubmed",
    "amazon_photo",
    "cora",
    "twitch_en",
    "coauthor_cs",
)
SPLIT_NAMES = ("train", "val", "test")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export immutable graph/split/negative artifacts for official strong-baseline "
            "adapters. This script never trains or scores a model."
        )
    )
    parser.add_argument("datasets", nargs="+", choices=FORMAL_DATASETS)
    parser.add_argument("--root", type=Path, default=Path("datasets"))
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("results/revision_2026/strong_baseline_artifacts"),
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(2, 12)))
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--test-ratio", type=float, default=0.10)
    parser.add_argument("--neg-sampling-ratio", type=float, default=1.0)
    parser.add_argument("--ranking-negatives", type=int, default=1000)
    parser.add_argument(
        "--negative-strategy",
        choices=("uniform", "two_hop", "degree_matched", "mixed"),
        default="mixed",
    )
    parser.add_argument(
        "--corruption-direction", choices=("target", "source"), default="target"
    )
    parser.add_argument("--normalize-features", action="store_true")
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Validate loaders/splits and estimate ranking tensor size without writing files.",
    )
    return parser.parse_args()


def tensor_fingerprint(*tensors: torch.Tensor) -> str:
    digest = hashlib.sha256()
    for tensor in tensors:
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(str(array.dtype).encode("utf-8"))
        digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
        digest.update(array.tobytes())
    return digest.hexdigest().upper()


def file_fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _split_payload(split_data: Data) -> dict[str, torch.Tensor]:
    edge_label_index = split_data.edge_label_index.detach().cpu().contiguous()
    edge_label = split_data.edge_label.detach().cpu().contiguous()
    if edge_label.ndim != 1 or edge_label_index.shape != (2, edge_label.numel()):
        raise RuntimeError("Unexpected RandomLinkSplit supervision shape.")
    positive_mask = edge_label > 0.5
    positive_edges = edge_label_index[:, positive_mask].contiguous()
    negative_edges = edge_label_index[:, ~positive_mask].contiguous()
    if positive_edges.size(1) != negative_edges.size(1):
        raise RuntimeError(
            "The fixed binary split is not 1:1; refusing to export an unmatched artifact."
        )
    return {
        "edge_label_index": edge_label_index,
        "edge_label": edge_label,
        "positive_edge_index": positive_edges,
        "negative_edge_index": negative_edges,
    }


def build_seed_payload(
    data: Data,
    dataset: str,
    seed: int,
    val_ratio: float,
    test_ratio: float,
    neg_sampling_ratio: float,
    ranking_negatives: int,
    negative_strategy: str,
    corruption_direction: str,
) -> dict[str, Any]:
    seed_everything(seed)
    split_bundle = create_link_splits(
        data=data,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        neg_sampling_ratio=neg_sampling_ratio,
        seed=seed,
    )
    split_objects = {
        "train": split_bundle.train_data,
        "val": split_bundle.val_data,
        "test": split_bundle.test_data,
    }
    splits = {name: _split_payload(split_objects[name]) for name in SPLIT_NAMES}
    split_hashes = {
        name: tensor_fingerprint(
            splits[name]["edge_label_index"], splits[name]["edge_label"]
        )
        for name in SPLIT_NAMES
    }
    train_message_edge_index = (
        split_bundle.train_data.edge_index.detach().cpu().contiguous()
    )
    ranking_positive_edges = splits["test"]["positive_edge_index"]
    ranking_grouped_negatives = sample_grouped_negatives(
        positive_edges=ranking_positive_edges,
        train_edge_index=train_message_edge_index,
        full_edge_index=data.edge_index,
        num_nodes=int(data.num_nodes),
        negatives_per_positive=ranking_negatives,
        strategy=negative_strategy,
        seed=seed + 1000003,
        corruption_direction=corruption_direction,
    ).contiguous()
    diagnostics = grouped_negative_diagnostics(
        grouped_edges=ranking_grouped_negatives,
        positive_edges=ranking_positive_edges,
        full_edge_index=data.edge_index,
        num_nodes=int(data.num_nodes),
        corruption_direction=corruption_direction,
    )
    if not diagnostics["valid"]:
        raise RuntimeError(f"Invalid grouped ranking negatives: {diagnostics}")

    return {
        "schema_version": SCHEMA_VERSION,
        "artifact_kind": "fixed_split_and_negatives",
        "dataset": dataset,
        "seed": seed,
        "message_passing_policy": "train_edges_only_for_all_splits",
        "train_message_edge_index": train_message_edge_index,
        "splits": splits,
        "ranking": {
            "positive_edge_index": ranking_positive_edges,
            "grouped_negative_edge_index": ranking_grouped_negatives,
            "negative_strategy": negative_strategy,
            "corruption_direction": corruption_direction,
            "negatives_per_positive": ranking_negatives,
            "sampling_seed": seed + 1000003,
            "known_positive_exclusion": "complete_loaded_graph",
            "diagnostics": diagnostics,
        },
        "hashes": {
            "full_graph": tensor_fingerprint(data.edge_index),
            "node_features": tensor_fingerprint(data.x),
            "node_labels": tensor_fingerprint(data.y),
            "train_message_edge_index": tensor_fingerprint(train_message_edge_index),
            "splits": split_hashes,
            "ranking_positive_edge_index": tensor_fingerprint(ranking_positive_edges),
            "ranking_grouped_negative_edge_index": tensor_fingerprint(
                ranking_grouped_negatives
            ),
        },
        "protocol": {
            "val_ratio": val_ratio,
            "test_ratio": test_ratio,
            "binary_negative_ratio": neg_sampling_ratio,
            "endpoint_symmetry": "adapter_must_average_logits_for_(u,v)_and_(v,u)",
            "adapter_must_not": [
                "resplit_edges",
                "resample_binary_negatives",
                "resample_grouped_ranking_negatives",
                "add_validation_or_test_edges_to_message_passing_graph",
            ],
        },
    }


def _graph_payload(data: Data, dataset: str, normalize_features: bool) -> dict[str, Any]:
    x = data.x.detach().cpu().contiguous()
    y = data.y.detach().cpu().contiguous()
    edge_index = data.edge_index.detach().cpu().contiguous()
    return {
        "schema_version": SCHEMA_VERSION,
        "artifact_kind": "loaded_full_graph",
        "dataset": dataset,
        "is_undirected": True,
        "features_normalized": normalize_features,
        "num_nodes": int(data.num_nodes),
        "num_features": int(data.num_features),
        "x": x,
        "y": y,
        "full_edge_index": edge_index,
        "hashes": {
            "node_features": tensor_fingerprint(x),
            "node_labels": tensor_fingerprint(y),
            "full_graph": tensor_fingerprint(edge_index),
        },
    }


def _save_new_torch(payload: dict[str, Any], path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _save_new_json(payload: dict[str, Any], path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing manifest: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _estimated_grouped_bytes(positive_count: int, negatives: int) -> int:
    return 2 * positive_count * negatives * np.dtype(np.int64).itemsize


def _iter_unique(values: Iterable[int]) -> list[int]:
    unique = sorted(set(values))
    if not unique or any(value < 0 for value in unique):
        raise ValueError("Seeds must be unique non-negative integers.")
    return unique


def main() -> int:
    args = _parse_args()
    seeds = _iter_unique(args.seeds)
    generated_at = datetime.now(timezone.utc).isoformat()

    for dataset in args.datasets:
        data = load_data(
            dataset,
            root=str(args.root),
            normalize_features=args.normalize_features,
        )
        dataset_root = args.output_root / dataset
        manifest: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "artifact_kind": "dataset_manifest",
            "generated_at_utc": generated_at,
            "dataset": dataset,
            "source_root": str(args.root.resolve()),
            "features_normalized": args.normalize_features,
            "seeds": seeds,
            "protocol": {
                "val_ratio": args.val_ratio,
                "test_ratio": args.test_ratio,
                "binary_negative_ratio": args.neg_sampling_ratio,
                "ranking_negatives": args.ranking_negatives,
                "negative_strategy": args.negative_strategy,
                "corruption_direction": args.corruption_direction,
            },
            "graph": {},
            "split_artifacts": [],
        }

        graph_payload = _graph_payload(data, dataset, args.normalize_features)
        if args.preflight_only:
            split_payload = build_seed_payload(
                data=data,
                dataset=dataset,
                seed=seeds[0],
                val_ratio=args.val_ratio,
                test_ratio=args.test_ratio,
                neg_sampling_ratio=args.neg_sampling_ratio,
                ranking_negatives=min(args.ranking_negatives, 10),
                negative_strategy=args.negative_strategy,
                corruption_direction=args.corruption_direction,
            )
            positive_count = split_payload["splits"]["test"][
                "positive_edge_index"
            ].size(1)
            estimate = _estimated_grouped_bytes(
                positive_count, args.ranking_negatives
            ) * len(seeds)
            print(
                f"[preflight] dataset={dataset} nodes={data.num_nodes} "
                f"test_positive_queries={positive_count} seeds={len(seeds)} "
                f"estimated_grouped_negative_bytes={estimate}"
            )
            continue

        graph_path = dataset_root / "graph.pt"
        _save_new_torch(graph_payload, graph_path)
        manifest["graph"] = {
            "path": graph_path.name,
            "sha256": file_fingerprint(graph_path),
            "tensor_hashes": graph_payload["hashes"],
        }

        for seed in seeds:
            seed_payload = build_seed_payload(
                data=data,
                dataset=dataset,
                seed=seed,
                val_ratio=args.val_ratio,
                test_ratio=args.test_ratio,
                neg_sampling_ratio=args.neg_sampling_ratio,
                ranking_negatives=args.ranking_negatives,
                negative_strategy=args.negative_strategy,
                corruption_direction=args.corruption_direction,
            )
            seed_path = dataset_root / f"seed_{seed}.pt"
            _save_new_torch(seed_payload, seed_path)
            manifest["split_artifacts"].append(
                {
                    "seed": seed,
                    "path": seed_path.name,
                    "sha256": file_fingerprint(seed_path),
                    "tensor_hashes": seed_payload["hashes"],
                }
            )
            print(f"[exported] dataset={dataset} seed={seed} path={seed_path}")

        manifest_path = dataset_root / "manifest.json"
        _save_new_json(manifest, manifest_path)
        print(f"[manifest] dataset={dataset} path={manifest_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
