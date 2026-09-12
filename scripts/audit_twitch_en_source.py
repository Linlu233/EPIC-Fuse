from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit the official SNAP Twitch ENGB files against the local JSON."
    )
    parser.add_argument(
        "--local-json",
        type=Path,
        default=Path("datasets/Twitch_EN/musae_Twitch_EN.json"),
    )
    parser.add_argument(
        "--official-dir",
        type=Path,
        default=Path("datasets/Twitch_EN/source/snap_twitch/twitch/ENGB"),
    )
    parser.add_argument("--report", type=Path)
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def canonical_edges(sources: list[Any], targets: list[Any]) -> set[tuple[int, int]]:
    edges: set[tuple[int, int]] = set()
    for source, target in zip(sources, targets):
        left, right = sorted((int(source), int(target)))
        if left != right:
            edges.add((left, right))
    return edges


def main() -> int:
    args = parse_args()
    edges_path = args.official_dir / "musae_ENGB_edges.csv"
    features_path = args.official_dir / "musae_ENGB_features.json"
    target_path = args.official_dir / "musae_ENGB_target.csv"
    for path in (args.local_json, edges_path, features_path, target_path):
        require(path.is_file(), f"Missing input: {path}")

    local = json.loads(args.local_json.read_text(encoding="utf-8"))
    local_sources, local_targets = local["edge_index"]
    local_edges = canonical_edges(local_sources, local_targets)

    with edges_path.open("r", encoding="utf-8", newline="") as stream:
        official_edge_rows = list(csv.DictReader(stream))
    official_edges = canonical_edges(
        [row["from"] for row in official_edge_rows],
        [row["to"] for row in official_edge_rows],
    )

    with target_path.open("r", encoding="utf-8", newline="") as stream:
        target_rows = list(csv.DictReader(stream))
    official_labels: list[int | None] = [None] * len(target_rows)
    for row in target_rows:
        node_id = int(row["new_id"])
        require(0 <= node_id < len(target_rows), f"Invalid new_id: {node_id}")
        require(official_labels[node_id] is None, f"Duplicate new_id: {node_id}")
        official_labels[node_id] = int(row["mature"].lower() == "true")
    require(all(value is not None for value in official_labels), "Incomplete new_id range.")
    local_labels = [int(value) for value in local["y"]]

    official_features = json.loads(features_path.read_text(encoding="utf-8"))
    feature_ids = {
        int(feature_id)
        for node_features in official_features.values()
        for feature_id in node_features
    }
    local_nodes = len(local["x"])
    local_dimensions = len(local["x"][0]) if local["x"] else 0
    official_dimensions = max(feature_ids) + 1 if feature_ids else 0
    report = {
        "valid": True,
        "provenance_status": "partial",
        "files": {
            str(path): file_sha256(path)
            for path in (args.local_json, edges_path, features_path, target_path)
        },
        "nodes": {
            "local": local_nodes,
            "official_targets": len(official_labels),
            "official_feature_rows": len(official_features),
        },
        "undirected_edges": {
            "local": len(local_edges),
            "official": len(official_edges),
            "sets_equal": local_edges == official_edges,
        },
        "labels": {
            "count": len(local_labels),
            "ordered_by_new_id_equal": local_labels == official_labels,
        },
        "features": {
            "local_dense_dimensions": local_dimensions,
            "official_sparse_dimensions": official_dimensions,
            "official_observed_feature_ids": len(feature_ids),
            "dimensions_equal": local_dimensions == official_dimensions,
            "transformation_record": "unresolved",
        },
    }
    require(report["undirected_edges"]["sets_equal"], "Official edge set differs.")
    require(report["labels"]["ordered_by_new_id_equal"], "Official labels differ.")
    require(
        local_nodes == len(official_labels) == len(official_features),
        "Official and local node counts differ.",
    )
    rendered = json.dumps(report, indent=2)
    if args.report is None:
        print(rendered)
    else:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.report.with_suffix(args.report.suffix + ".tmp")
        temporary.write_text(rendered + "\n", encoding="utf-8")
        temporary.replace(args.report)
        print(f"Twitch-EN source audit: PASS (report={args.report})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
