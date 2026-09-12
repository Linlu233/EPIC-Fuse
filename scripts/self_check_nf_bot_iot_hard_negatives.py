from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

try:
    from scripts.build_nf_bot_iot_hard_negatives import (
        SCHEMA_VERSION,
        SPLIT_LEVELS,
        TIER_NAMES,
        array_sha256,
        build_seed_artifact,
        canonical_edge_keys,
        file_sha256,
        validate_negatives,
    )
except ModuleNotFoundError:
    from build_nf_bot_iot_hard_negatives import (
        SCHEMA_VERSION,
        SPLIT_LEVELS,
        TIER_NAMES,
        array_sha256,
        build_seed_artifact,
        canonical_edge_keys,
        file_sha256,
        validate_negatives,
    )


EXPECTED_SEEDS = tuple(range(2, 12))
EXPECTED_NEGATIVES = {"train": 1, "validation": 100, "test": 1000}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify NF-BoT-IoT hard-negative generation and artifacts."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        help="Completed hard-negative manifest; omit for the synthetic unit check.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        help="Optional JSON report path for a formal artifact check.",
    )
    return parser.parse_args()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def resolve_artifact(manifest_path: Path, recorded_path: str) -> Path:
    candidate = Path(recorded_path)
    if candidate.is_absolute():
        return candidate
    project_root = Path(__file__).resolve().parents[1]
    return project_root / candidate


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def verify_source_artifact(
    manifest_path: Path, record: dict[str, Any]
) -> Path:
    path = resolve_artifact(manifest_path, record["path"])
    require(path.is_file(), f"Missing source artifact: {path}")
    require(
        file_sha256(path) == str(record["sha256"]).upper(),
        f"Source artifact SHA256 mismatch: {path}",
    )
    return path


def verify_formal_seed(
    manifest_path: Path,
    manifest_seed: dict[str, Any],
    graph: dict[str, np.ndarray],
) -> dict[str, Any]:
    seed = int(manifest_seed["seed"])
    split_path = verify_source_artifact(manifest_path, manifest_seed["source_split"])
    artifact_record = manifest_seed["artifact"]
    artifact_path = verify_source_artifact(manifest_path, artifact_record)
    require(
        artifact_path.stat().st_size == int(artifact_record["bytes"]),
        f"Artifact byte count mismatch for seed {seed}.",
    )
    split = load_npz(split_path)
    hard = load_npz(artifact_path)
    expected_arrays = {
        f"{split_name}_{suffix}"
        for split_name in SPLIT_LEVELS
        for suffix in (
            "oriented_positive_edge_index",
            "negative_target",
            "fallback_tier",
        )
    }
    require(
        set(hard) == expected_arrays,
        f"Unexpected hard-negative arrays for seed {seed}: {sorted(set(hard) ^ expected_arrays)}",
    )

    num_nodes = int(graph["node_features"].shape[0])
    full_edges = graph["full_positive_edge_index"].astype(np.int64, copy=False)
    full_keys = canonical_edge_keys(full_edges, num_nodes)
    require(
        np.unique(full_keys).size == full_keys.size,
        "Full positive graph contains duplicate undirected edges.",
    )
    sorted_known_keys = np.sort(full_keys)
    endpoint_groups = split["ip_group"][graph["endpoint_ip_id"]].astype(
        np.uint8, copy=False
    )
    split_results: dict[str, Any] = {}
    for split_name, split_level in SPLIT_LEVELS.items():
        summary = manifest_seed["splits"][split_name]
        oriented_raw = hard[f"{split_name}_oriented_positive_edge_index"]
        negative_targets_raw = hard[f"{split_name}_negative_target"]
        fallback_tiers_raw = hard[f"{split_name}_fallback_tier"]
        oriented = oriented_raw.astype(np.int64, copy=False)
        negative_targets = negative_targets_raw.astype(np.int64, copy=False)
        fallback_tiers = fallback_tiers_raw.astype(np.uint8, copy=False)
        original = split[f"{split_name}_positive_edge_index"].astype(
            np.int64, copy=False
        )
        require(
            np.array_equal(
                np.sort(canonical_edge_keys(oriented, num_nodes)),
                np.sort(canonical_edge_keys(original, num_nodes)),
            ),
            f"Oriented positives differ from the fixed split for seed {seed}: {split_name}",
        )
        require(
            negative_targets.shape
            == (oriented.shape[1], EXPECTED_NEGATIVES[split_name]),
            f"Negative shape mismatch for seed {seed}: {split_name}",
        )
        require(
            fallback_tiers.shape == negative_targets.shape,
            f"Fallback-tier shape mismatch for seed {seed}: {split_name}",
        )
        require(
            np.all(endpoint_groups[oriented[1]] == split_level),
            f"Positive query orientation mismatch for seed {seed}: {split_name}",
        )
        require(
            np.all(fallback_tiers < len(TIER_NAMES)),
            f"Unknown fallback tier for seed {seed}: {split_name}",
        )
        diagnostics = validate_negatives(
            oriented,
            negative_targets,
            endpoint_groups,
            split_level,
            sorted_known_keys,
            num_nodes,
        )
        require(
            diagnostics["valid"],
            f"Invalid negatives for seed {seed}: {split_name}: {diagnostics}",
        )
        require(
            diagnostics == summary["diagnostics"],
            f"Diagnostics differ from manifest for seed {seed}: {split_name}",
        )
        require(
            int(summary["queries"]) == oriented.shape[1]
            and int(summary["negatives_per_query"])
            == EXPECTED_NEGATIVES[split_name],
            f"Count metadata mismatch for seed {seed}: {split_name}",
        )
        require(
            int(summary["candidate_nodes"])
            == int(np.sum(endpoint_groups == split_level)),
            f"Candidate-node count mismatch for seed {seed}: {split_name}",
        )
        require(
            int(summary["candidate_ip_group"]) == split_level,
            f"Candidate group metadata mismatch for seed {seed}: {split_name}",
        )
        arrays = {
            "oriented_positive_edge_index": oriented_raw,
            "negative_target": negative_targets_raw,
            "fallback_tier": fallback_tiers_raw,
        }
        for name, array in arrays.items():
            require(
                array_sha256(array) == str(summary["hashes"][name]).upper(),
                f"Array hash mismatch for seed {seed}: {split_name}.{name}",
            )
        tier_counts = Counter(int(value) for value in fallback_tiers.reshape(-1))
        recorded_tiers = {
            TIER_NAMES[tier]: int(tier_counts.get(tier, 0)) for tier in TIER_NAMES
        }
        require(
            recorded_tiers == summary["fallback_tier_counts"],
            f"Fallback-tier counts differ for seed {seed}: {split_name}",
        )
        split_results[split_name] = {
            "queries": int(oriented.shape[1]),
            "negatives_per_query": int(negative_targets.shape[1]),
            "fallback_tier_counts": recorded_tiers,
            "diagnostics": diagnostics,
        }
    return {
        "seed": seed,
        "artifact_sha256": file_sha256(artifact_path),
        "artifact_bytes": artifact_path.stat().st_size,
        "splits": split_results,
    }


def run_formal_check(manifest_path: Path, report_path: Path | None = None) -> int:
    require(manifest_path.name == "manifest.json", "Expected completed manifest.json.")
    require(manifest_path.is_file(), f"Missing manifest: {manifest_path}")
    require(
        not manifest_path.with_name("manifest.partial.json").exists(),
        "Partial manifest remains beside the completed manifest.",
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    require(manifest.get("schema_version") == SCHEMA_VERSION, "Unexpected schema.")
    require(manifest.get("dataset") == "NF-BoT-IoT", "Unexpected dataset.")
    graph_path = verify_source_artifact(
        manifest_path, manifest["source_artifacts"]["graph"]
    )
    verify_source_artifact(manifest_path, manifest["source_artifacts"]["manifest"])
    graph = load_npz(graph_path)
    seeds = tuple(int(entry["seed"]) for entry in manifest.get("seeds", []))
    require(seeds == EXPECTED_SEEDS, f"Unexpected seed sequence: {seeds}")
    seed_results = [
        verify_formal_seed(manifest_path, entry, graph)
        for entry in manifest["seeds"]
    ]
    report = {
        "valid": True,
        "schema_version": SCHEMA_VERSION,
        "manifest_sha256": file_sha256(manifest_path),
        "seed_count": len(seed_results),
        "seeds": seed_results,
    }
    rendered = json.dumps(report, indent=2)
    if report_path is None:
        print(rendered)
    else:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = report_path.with_suffix(report_path.suffix + ".tmp")
        temporary_path.write_text(rendered + "\n", encoding="utf-8")
        temporary_path.replace(report_path)
        print(
            "NF-BoT-IoT formal hard-negative artifact check: PASS "
            f"({len(seed_results)} seeds; report={report_path})"
        )
    return 0


def run_synthetic_check() -> int:
    full_edges = np.asarray(
        [
            [0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            [1, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        ],
        dtype=np.int64,
    )
    graph = {
        "node_features": np.ones((15, 2), dtype=np.float32),
        "endpoint_ip_id": np.arange(15, dtype=np.int32),
        "endpoint_port": np.asarray(
            [80, 443, 53, 22, 8080, 3306, 50000, 50001, 25, 110, 143, 993, 995, 67, 68],
            dtype=np.int32,
        ),
        "full_positive_edge_index": full_edges,
        "edge_protocol_mask_audit_only": np.asarray(
            [1, 1, 1, 1, 2, 2, 4, 4, 1, 1, 1], dtype=np.uint32
        ),
    }
    split = {
        "ip_group": np.asarray([0] * 6 + [1] * 4 + [2] * 5, dtype=np.uint8),
        "train_positive_edge_index": full_edges[:, :6],
        "validation_positive_edge_index": full_edges[:, 6:10],
        "test_positive_edge_index": full_edges[:, 10:],
        "train_edge_indices": np.arange(6, dtype=np.int64),
    }
    known = set(canonical_edge_keys(full_edges, 15).tolist())
    endpoint_groups = split["ip_group"][graph["endpoint_ip_id"]]
    for match_view in ("train_visible", "full_graph_audit"):
        arrays, summary = build_seed_artifact(
            graph,
            split,
            seed=2,
            negatives_by_split={"train": 1, "validation": 1, "test": 1},
            match_view=match_view,
        )
        for split_name, split_level in (("train", 0), ("validation", 1), ("test", 2)):
            positives = arrays[f"{split_name}_oriented_positive_edge_index"]
            targets = arrays[f"{split_name}_negative_target"]
            assert targets.shape == (positives.shape[1], 1)
            assert np.all(endpoint_groups[targets] == split_level)
            for anchor, target in zip(positives[0].tolist(), targets[:, 0].tolist()):
                left, right = min(anchor, target), max(anchor, target)
                assert left != right
                assert left * 15 + right not in known
            assert summary[split_name]["diagnostics"]["valid"]
    print("NF-BoT-IoT hard-negative self-check: PASS")
    return 0


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.manifest is None:
        if arguments.report is not None:
            raise SystemExit("--report requires --manifest.")
        raise SystemExit(run_synthetic_check())
    raise SystemExit(run_formal_check(arguments.manifest, arguments.report))
