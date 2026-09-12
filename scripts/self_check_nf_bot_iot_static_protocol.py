from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


EXPECTED_SCHEMA = "nf-bot-iot-static-unseen-ip-v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify NF-BoT-IoT static unseen-IP protocol artifacts."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def array_sha256(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        contiguous = np.ascontiguousarray(array)
        digest.update(str(contiguous.dtype).encode("utf-8"))
        digest.update(np.asarray(contiguous.shape, dtype=np.int64).tobytes())
        digest.update(contiguous.tobytes())
    return digest.hexdigest().upper()


def edge_keys(edge_index: np.ndarray) -> np.ndarray:
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError(f"Invalid edge-index shape: {edge_index.shape}")
    return (edge_index[0].astype(np.uint64) << np.uint64(32)) | edge_index[
        1
    ].astype(np.uint64)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def resolve_artifact(manifest_path: Path, recorded_path: str) -> Path:
    candidate = Path(recorded_path)
    if candidate.is_absolute():
        return candidate
    project_root = manifest_path.resolve().parents[3]
    return project_root / candidate


def verify_graph(
    manifest_path: Path, manifest: dict[str, Any]
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    graph_record = manifest["graph_artifact"]
    graph_path = resolve_artifact(manifest_path, graph_record["path"])
    require(graph_path.is_file(), f"Missing graph artifact: {graph_path}")
    require(
        file_sha256(graph_path) == graph_record["sha256"],
        "Graph artifact SHA256 mismatch.",
    )
    with np.load(graph_path, allow_pickle=False) as archive:
        graph = {name: archive[name] for name in archive.files}
    require(
        set(graph) == set(manifest["graph_hashes"]),
        "Graph array names differ from the manifest.",
    )
    for name, expected_hash in manifest["graph_hashes"].items():
        require(
            array_sha256(graph[name]) == expected_hash,
            f"Graph array hash mismatch: {name}",
        )

    full_edges = graph["full_positive_edge_index"]
    full_keys = edge_keys(full_edges)
    require(np.all(full_edges[0] < full_edges[1]), "Edges are not canonical.")
    require(np.unique(full_keys).size == full_keys.size, "Full edges duplicate.")
    require(
        full_edges.shape[1]
        == manifest["graph_counts"]["unique_undirected_positive_edges"],
        "Full-edge count differs from the manifest.",
    )
    return graph, full_keys


def verify_seed(
    manifest_path: Path,
    graph: dict[str, np.ndarray],
    full_keys: np.ndarray,
    seed_record: dict[str, Any],
) -> dict[str, int]:
    artifact_record = seed_record["artifact"]
    split_path = resolve_artifact(manifest_path, artifact_record["path"])
    require(split_path.is_file(), f"Missing split artifact: {split_path}")
    require(
        file_sha256(split_path) == artifact_record["sha256"],
        f"Split artifact SHA256 mismatch for seed {seed_record['seed']}.",
    )
    with np.load(split_path, allow_pickle=False) as archive:
        split = {name: archive[name] for name in archive.files}

    hash_names = {
        "ip_group": "ip_group",
        "train_positive_edge_index": "train_positive_edge_index",
        "validation_positive_edge_index": "validation_positive_edge_index",
        "test_positive_edge_index": "test_positive_edge_index",
    }
    for manifest_name, array_name in hash_names.items():
        require(
            array_sha256(split[array_name])
            == seed_record["hashes"][manifest_name],
            f"Array hash mismatch for seed {seed_record['seed']}: {array_name}",
        )

    split_names = ("train", "validation", "test")
    split_keys = {
        name: edge_keys(split[f"{name}_positive_edge_index"])
        for name in split_names
    }
    concatenated = np.concatenate([split_keys[name] for name in split_names])
    require(
        concatenated.size == np.unique(concatenated).size,
        f"Split overlap or duplicate for seed {seed_record['seed']}.",
    )
    require(
        np.array_equal(np.sort(concatenated), np.sort(full_keys)),
        f"Splits do not exactly cover the full graph for seed {seed_record['seed']}.",
    )

    full_edges = graph["full_positive_edge_index"]
    for name in split_names:
        indices = split[f"{name}_edge_indices"]
        require(
            np.array_equal(
                full_edges[:, indices], split[f"{name}_positive_edge_index"]
            ),
            f"Edge-index lookup mismatch for seed {seed_record['seed']}: {name}",
        )
        require(
            indices.size == seed_record["positive_edge_counts"][name],
            f"Edge count mismatch for seed {seed_record['seed']}: {name}",
        )

    ip_group = split["ip_group"]
    endpoint_ip = graph["endpoint_ip_id"]
    train_edges = split["train_positive_edge_index"]
    validation_edges = split["validation_positive_edge_index"]
    test_edges = split["test_positive_edge_index"]
    train_groups = ip_group[endpoint_ip[train_edges]]
    validation_groups = ip_group[endpoint_ip[validation_edges]]
    test_groups = ip_group[endpoint_ip[test_edges]]
    require(
        np.all(train_groups == 0),
        f"Held-out IP leaked into training for seed {seed_record['seed']}.",
    )
    require(
        np.all(validation_groups != 2)
        and np.all(np.any(validation_groups == 1, axis=0)),
        f"Invalid validation IP assignment for seed {seed_record['seed']}.",
    )
    require(
        np.all(np.any(test_groups == 2, axis=0)),
        f"Test edge lacks a held-out test IP for seed {seed_record['seed']}.",
    )
    return {
        "seed": int(seed_record["seed"]),
        "train_edges": int(train_edges.shape[1]),
        "validation_edges": int(validation_edges.shape[1]),
        "test_edges": int(test_edges.shape[1]),
    }


def main() -> None:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    require(
        manifest.get("schema_version") == EXPECTED_SCHEMA,
        "Unexpected protocol schema.",
    )
    require(manifest.get("artifacts_written") is True, "Artifacts not written.")
    require(
        manifest["input"]["timestamp_columns"] == [],
        "Static protocol unexpectedly contains a timestamp.",
    )
    graph, full_keys = verify_graph(args.manifest, manifest)
    seed_results = [
        verify_seed(args.manifest, graph, full_keys, seed_record)
        for seed_record in manifest["seeds"]
    ]
    print(
        json.dumps(
            {
                "valid": True,
                "schema_version": EXPECTED_SCHEMA,
                "manifest_sha256": file_sha256(args.manifest),
                "graph_sha256": manifest["graph_artifact"]["sha256"],
                "seed_count": len(seed_results),
                "seeds": seed_results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
