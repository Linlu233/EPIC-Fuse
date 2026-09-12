from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np


SCHEMA_VERSION = "nf-bot-iot-hard-negatives-v1"
SPLIT_LEVELS = {"train": 0, "validation": 1, "test": 2}
TIER_NAMES = {
    0: "exact_degree_port_protocol",
    1: "exact_port_protocol",
    2: "exact_degree_port",
    3: "exact_port",
    4: "exact_degree",
    5: "same_ip_split_uniform",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build immutable degree/port/protocol-matched negatives for the fixed "
            "NF-BoT-IoT unseen-IP protocol."
        )
    )
    parser.add_argument(
        "--protocol-dir",
        type=Path,
        default=Path("results/revision_2026/nf_bot_iot_static_protocol"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/revision_2026/nf_bot_iot_hard_negatives"),
    )
    parser.add_argument("--seeds", default="2,3,4,5,6,7,8,9,10,11")
    parser.add_argument("--train-negatives", type=int, default=1)
    parser.add_argument("--validation-negatives", type=int, default=100)
    parser.add_argument("--test-negatives", type=int, default=1000)
    parser.add_argument(
        "--match-view",
        choices=("full_graph_audit", "train_visible"),
        default="train_visible",
        help=(
            "full_graph_audit matches degree/protocol signatures from the complete graph "
            "for negative construction only; train_visible uses training edges only."
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from a hash-verified manifest.partial.json in the output directory.",
    )
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def array_sha256(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(contiguous.dtype).encode("ascii"))
    digest.update(str(tuple(contiguous.shape)).encode("ascii"))
    digest.update(contiguous.tobytes())
    return digest.hexdigest().upper()


def parse_seeds(value: str) -> list[int]:
    seeds = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        raise ValueError("Seeds must be unique non-negative integers.")
    return seeds


def port_class(ports: np.ndarray) -> np.ndarray:
    classes = np.full(ports.shape, 4, dtype=np.uint8)
    classes[ports == 0] = 0
    classes[(ports > 0) & (ports <= 1023)] = 1
    classes[(ports >= 1024) & (ports <= 49151)] = 2
    classes[(ports >= 49152) & (ports <= 65535)] = 3
    return classes


def canonical_edge_keys(edge_index: np.ndarray, num_nodes: int) -> np.ndarray:
    left = np.minimum(edge_index[0], edge_index[1]).astype(np.int64, copy=False)
    right = np.maximum(edge_index[0], edge_index[1]).astype(np.int64, copy=False)
    return left * np.int64(num_nodes) + right


def node_signatures(
    num_nodes: int,
    edge_index: np.ndarray,
    edge_protocol_masks: np.ndarray,
    ports: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    degree = np.zeros(num_nodes, dtype=np.int64)
    np.add.at(degree, edge_index[0], 1)
    np.add.at(degree, edge_index[1], 1)
    degree_bucket = np.floor(np.log2(degree + 1)).astype(np.uint8)
    protocol_mask = np.zeros(num_nodes, dtype=np.uint32)
    np.bitwise_or.at(protocol_mask, edge_index[0], edge_protocol_masks)
    np.bitwise_or.at(protocol_mask, edge_index[1], edge_protocol_masks)
    return degree_bucket, port_class(ports), protocol_mask


def orient_queries(
    positive_edges: np.ndarray,
    endpoint_groups: np.ndarray,
    split_level: int,
    seed: int,
) -> np.ndarray:
    oriented = positive_edges.astype(np.uint32, copy=True)
    left_groups = endpoint_groups[positive_edges[0]]
    right_groups = endpoint_groups[positive_edges[1]]
    if np.any(np.maximum(left_groups, right_groups) != split_level):
        raise RuntimeError("Positive edge does not belong to the requested IP split.")
    if split_level == 0:
        return oriented

    left_is_held_out = left_groups == split_level
    right_is_held_out = right_groups == split_level
    if np.any(~left_is_held_out & ~right_is_held_out):
        raise RuntimeError("Held-out split edge has no held-out endpoint.")
    both = left_is_held_out & right_is_held_out
    swap = left_is_held_out & ~right_is_held_out
    both_indices = np.flatnonzero(both)
    swap[both_indices] = ((both_indices + seed) & 1) == 0
    oriented[:, swap] = oriented[::-1, swap]
    if np.any(endpoint_groups[oriented[1]] != split_level):
        raise RuntimeError("The corrupted endpoint is not in the requested held-out group.")
    return oriented


def append_pool(mapping: dict[Any, list[int]], key: Any, node: int) -> None:
    mapping.setdefault(key, []).append(node)


def build_candidate_pools(
    candidate_nodes: np.ndarray,
    degree_bucket: np.ndarray,
    node_port_class: np.ndarray,
    protocol_mask: np.ndarray,
) -> tuple[list[dict[Any, np.ndarray]], np.ndarray]:
    raw_pools: list[dict[Any, list[int]]] = [{} for _ in range(5)]
    for node_value in candidate_nodes.tolist():
        node = int(node_value)
        degree = int(degree_bucket[node])
        port = int(node_port_class[node])
        protocol = int(protocol_mask[node])
        append_pool(raw_pools[0], (degree, port, protocol), node)
        append_pool(raw_pools[1], (port, protocol), node)
        append_pool(raw_pools[2], (degree, port), node)
        append_pool(raw_pools[3], port, node)
        append_pool(raw_pools[4], degree, node)
    pools = [
        {key: np.asarray(values, dtype=np.uint32) for key, values in mapping.items()}
        for mapping in raw_pools
    ]
    return pools, candidate_nodes.astype(np.uint32, copy=False)


def matching_keys(
    node: int,
    degree_bucket: np.ndarray,
    node_port_class: np.ndarray,
    protocol_mask: np.ndarray,
) -> tuple[Any, ...]:
    degree = int(degree_bucket[node])
    port = int(node_port_class[node])
    protocol = int(protocol_mask[node])
    return (
        (degree, port, protocol),
        (port, protocol),
        (degree, port),
        port,
        degree,
    )


def sample_from_pool(
    pool: np.ndarray,
    anchor: int,
    selected: set[int],
    known_edges: set[int],
    num_nodes: int,
    needed: int,
    tier: int,
    random: np.random.Generator,
    output_nodes: list[int],
    output_tiers: list[int],
) -> None:
    if needed <= 0 or pool.size == 0:
        return
    start = int(random.integers(0, pool.size))
    for offset in range(int(pool.size)):
        candidate = int(pool[(start + offset) % pool.size])
        if candidate == anchor or candidate in selected:
            continue
        left, right = (anchor, candidate) if anchor < candidate else (candidate, anchor)
        if left * num_nodes + right in known_edges:
            continue
        selected.add(candidate)
        output_nodes.append(candidate)
        output_tiers.append(tier)
        if len(output_nodes) >= needed:
            return


def sample_split_negatives(
    oriented_positive_edges: np.ndarray,
    candidate_nodes: np.ndarray,
    degree_bucket: np.ndarray,
    node_port_class: np.ndarray,
    protocol_mask: np.ndarray,
    known_edges: set[int],
    num_nodes: int,
    negatives_per_query: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    pools, uniform_pool = build_candidate_pools(
        candidate_nodes, degree_bucket, node_port_class, protocol_mask
    )
    random = np.random.default_rng(seed)
    negative_targets = np.empty(
        (oriented_positive_edges.shape[1], negatives_per_query), dtype=np.uint32
    )
    fallback_tiers = np.empty_like(negative_targets, dtype=np.uint8)

    for query, (anchor_value, true_target_value) in enumerate(
        zip(oriented_positive_edges[0], oriented_positive_edges[1])
    ):
        anchor = int(anchor_value)
        true_target = int(true_target_value)
        keys = matching_keys(
            true_target, degree_bucket, node_port_class, protocol_mask
        )
        selected: set[int] = set()
        output_nodes: list[int] = []
        output_tiers: list[int] = []
        for tier, key in enumerate(keys):
            sample_from_pool(
                pools[tier].get(key, np.empty(0, dtype=np.uint32)),
                anchor,
                selected,
                known_edges,
                num_nodes,
                negatives_per_query,
                tier,
                random,
                output_nodes,
                output_tiers,
            )
            if len(output_nodes) == negatives_per_query:
                break
        if len(output_nodes) < negatives_per_query:
            sample_from_pool(
                uniform_pool,
                anchor,
                selected,
                known_edges,
                num_nodes,
                negatives_per_query,
                5,
                random,
                output_nodes,
                output_tiers,
            )
        if len(output_nodes) != negatives_per_query:
            raise RuntimeError(
                f"Could not sample {negatives_per_query} negatives for query {query}."
            )
        negative_targets[query] = np.asarray(output_nodes, dtype=np.uint32)
        fallback_tiers[query] = np.asarray(output_tiers, dtype=np.uint8)
    return negative_targets, fallback_tiers


def iter_chunks(size: int, chunk_size: int = 100_000) -> Iterable[slice]:
    for start in range(0, size, chunk_size):
        yield slice(start, min(start + chunk_size, size))


def validate_negatives(
    oriented_positive_edges: np.ndarray,
    negative_targets: np.ndarray,
    candidate_group: np.ndarray,
    expected_group: int,
    sorted_known_keys: np.ndarray,
    num_nodes: int,
) -> dict[str, int | bool]:
    overlap_count = 0
    duplicate_queries = 0
    group_mismatches = 0
    self_loops = 0
    for chunk in iter_chunks(negative_targets.shape[0]):
        anchors = oriented_positive_edges[0, chunk].astype(np.int64, copy=False)[:, None]
        targets = negative_targets[chunk].astype(np.int64, copy=False)
        left = np.minimum(anchors, targets)
        right = np.maximum(anchors, targets)
        keys = (left * np.int64(num_nodes) + right).reshape(-1)
        locations = np.searchsorted(sorted_known_keys, keys)
        valid_location = locations < sorted_known_keys.size
        overlap_count += int(
            np.sum(valid_location & (sorted_known_keys[np.minimum(locations, sorted_known_keys.size - 1)] == keys))
        )
        self_loops += int(np.sum(anchors == targets))
        group_mismatches += int(np.sum(candidate_group[targets] != expected_group))
        duplicate_queries += int(
            np.sum(np.any(np.diff(np.sort(targets, axis=1), axis=1) == 0, axis=1))
        )
    return {
        "known_positive_overlaps": overlap_count,
        "self_loops": self_loops,
        "candidate_group_mismatches": group_mismatches,
        "queries_with_duplicate_negatives": duplicate_queries,
        "valid": not any(
            (overlap_count, self_loops, group_mismatches, duplicate_queries)
        ),
    }


def save_npz_new(path: Path, arrays: dict[str, np.ndarray]) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    temporary_path.replace(path)


def build_seed_artifact(
    graph: dict[str, np.ndarray],
    split: dict[str, np.ndarray],
    seed: int,
    negatives_by_split: dict[str, int],
    match_view: str,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    full_edges = graph["full_positive_edge_index"].astype(np.int64, copy=False)
    num_nodes = int(graph["node_features"].shape[0])
    full_keys = canonical_edge_keys(full_edges, num_nodes)
    if np.unique(full_keys).size != full_keys.size:
        raise RuntimeError("Full positive graph contains duplicate undirected edges.")
    known_edges = set(int(value) for value in full_keys.tolist())
    sorted_known_keys = np.sort(full_keys)

    if match_view == "full_graph_audit":
        signature_edges = full_edges
        signature_masks = graph["edge_protocol_mask_audit_only"].astype(
            np.uint32, copy=False
        )
    else:
        signature_edges = split["train_positive_edge_index"].astype(
            np.int64, copy=False
        )
        signature_masks = graph["edge_protocol_mask_audit_only"][
            split["train_edge_indices"]
        ].astype(np.uint32, copy=False)
    degree_bucket, node_port_class, protocol_mask = node_signatures(
        num_nodes,
        signature_edges,
        signature_masks,
        graph["endpoint_port"].astype(np.int64, copy=False),
    )
    endpoint_groups = split["ip_group"][graph["endpoint_ip_id"]].astype(
        np.uint8, copy=False
    )

    arrays: dict[str, np.ndarray] = {}
    split_summaries: dict[str, Any] = {}
    for split_offset, (split_name, split_level) in enumerate(SPLIT_LEVELS.items()):
        positive_key = f"{split_name}_positive_edge_index"
        positive_edges = split[positive_key].astype(np.int64, copy=False)
        oriented = orient_queries(positive_edges, endpoint_groups, split_level, seed)
        candidate_nodes = np.flatnonzero(endpoint_groups == split_level).astype(np.uint32)
        negative_targets, fallback_tiers = sample_split_negatives(
            oriented,
            candidate_nodes,
            degree_bucket,
            node_port_class,
            protocol_mask,
            known_edges,
            num_nodes,
            negatives_by_split[split_name],
            seed * 10_000 + split_offset,
        )
        diagnostics = validate_negatives(
            oriented,
            negative_targets,
            endpoint_groups,
            split_level,
            sorted_known_keys,
            num_nodes,
        )
        if not diagnostics["valid"]:
            raise RuntimeError(f"Invalid {split_name} negatives: {diagnostics}")
        arrays[f"{split_name}_oriented_positive_edge_index"] = oriented
        arrays[f"{split_name}_negative_target"] = negative_targets
        arrays[f"{split_name}_fallback_tier"] = fallback_tiers
        tier_counts = Counter(int(value) for value in fallback_tiers.reshape(-1))
        split_summaries[split_name] = {
            "queries": int(oriented.shape[1]),
            "negatives_per_query": int(negative_targets.shape[1]),
            "candidate_nodes": int(candidate_nodes.size),
            "candidate_ip_group": split_level,
            "corruption_direction": "target after deterministic query orientation",
            "fallback_tier_counts": {
                TIER_NAMES[tier]: int(tier_counts.get(tier, 0))
                for tier in TIER_NAMES
            },
            "diagnostics": diagnostics,
            "hashes": {
                "oriented_positive_edge_index": array_sha256(oriented),
                "negative_target": array_sha256(negative_targets),
                "fallback_tier": array_sha256(fallback_tiers),
            },
        }
    return arrays, split_summaries


def main() -> int:
    args = parse_args()
    seeds = parse_seeds(args.seeds)
    negatives_by_split = {
        "train": args.train_negatives,
        "validation": args.validation_negatives,
        "test": args.test_negatives,
    }
    if min(negatives_by_split.values()) <= 0:
        raise ValueError("All negatives-per-query values must be positive.")

    graph_path = args.protocol_dir / "graph.npz"
    source_manifest_path = args.protocol_dir / "manifest.json"
    with np.load(graph_path, allow_pickle=False) as loaded_graph:
        graph = {key: loaded_graph[key] for key in loaded_graph.files}
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    output_manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "dataset": "NF-BoT-IoT",
        "release": source_manifest.get("release"),
        "source_protocol_schema": source_manifest.get("schema_version"),
        "source_artifacts": {
            "graph": {"path": str(graph_path), "sha256": file_sha256(graph_path)},
            "manifest": {
                "path": str(source_manifest_path),
                "sha256": file_sha256(source_manifest_path),
            },
        },
        "negative_protocol": {
            "match_view": args.match_view,
            "match_features": [
                "log2 degree bucket",
                "endpoint port class",
                "incident L4 protocol bitmask",
            ],
            "model_access": (
                "Matching signatures and fallback tiers are audit-only and are never "
                "provided to the model."
            ),
            "known_positive_exclusion": "complete official v1 positive graph",
            "candidate_policy": (
                "The corrupted endpoint is sampled from the same fixed IP split as the "
                "true endpoint; validation/test queries are oriented so the held-out "
                "endpoint is always corrupted."
            ),
            "tier_order": TIER_NAMES,
            "binary_ratios_supported_by_prefix": {
                split_name: list(range(1, count + 1))
                for split_name, count in negatives_by_split.items()
            },
            "ranking": "MRR and Hits@K over grouped query-specific negatives",
        },
        "seeds": [],
    }

    manifest_path = args.output_dir / "manifest.json"
    partial_manifest_path = args.output_dir / "manifest.partial.json"
    if manifest_path.exists():
        raise FileExistsError(f"Completed manifest already exists: {manifest_path}")
    if partial_manifest_path.exists():
        if not args.resume:
            raise FileExistsError(
                f"Partial manifest exists; pass --resume after inspection: {partial_manifest_path}"
            )
        resumed_manifest = json.loads(
            partial_manifest_path.read_text(encoding="utf-8")
        )
        for key in ("schema_version", "dataset", "source_artifacts", "negative_protocol"):
            if resumed_manifest.get(key) != output_manifest.get(key):
                raise RuntimeError(f"Resume manifest configuration mismatch: {key}")
        output_manifest = resumed_manifest

    completed_seeds = {int(entry["seed"]): entry for entry in output_manifest["seeds"]}

    for seed in seeds:
        if seed in completed_seeds:
            artifact_path = Path(completed_seeds[seed]["artifact"]["path"])
            expected_hash = completed_seeds[seed]["artifact"]["sha256"]
            if not artifact_path.is_file() or file_sha256(artifact_path) != expected_hash:
                raise RuntimeError(f"Cannot resume seed {seed}: artifact hash mismatch.")
            print(f"[resume-skip] seed={seed} path={artifact_path}")
            continue
        split_path = args.protocol_dir / f"split_seed_{seed}.npz"
        with np.load(split_path, allow_pickle=False) as loaded_split:
            split = {key: loaded_split[key] for key in loaded_split.files}
        arrays, split_summaries = build_seed_artifact(
            graph, split, seed, negatives_by_split, args.match_view
        )
        artifact_path = args.output_dir / f"hard_negatives_seed_{seed}.npz"
        save_npz_new(artifact_path, arrays)
        output_manifest["seeds"].append(
            {
                "seed": seed,
                "source_split": {
                    "path": str(split_path),
                    "sha256": file_sha256(split_path),
                },
                "artifact": {
                    "path": str(artifact_path),
                    "bytes": artifact_path.stat().st_size,
                    "sha256": file_sha256(artifact_path),
                },
                "splits": split_summaries,
            }
        )
        output_manifest["seeds"].sort(key=lambda entry: int(entry["seed"]))
        write_json_atomic(partial_manifest_path, output_manifest)
        print(f"[built] seed={seed} path={artifact_path}")

    partial_manifest_path.replace(manifest_path)
    print(json.dumps(output_manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
