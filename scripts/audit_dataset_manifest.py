from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.data_utils import load_data


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _graph_stats(data: Any) -> dict[str, int]:
    sources, targets = data.edge_index
    canonical_edges = torch.stack(
        (torch.minimum(sources, targets), torch.maximum(sources, targets)), dim=1
    )
    undirected_edges = int(torch.unique(canonical_edges, dim=0).size(0))
    classes = int(torch.unique(data.y).numel()) if getattr(data, "y", None) is not None else 0
    return {
        "nodes": int(data.num_nodes),
        "undirected_edges": undirected_edges,
        "features": int(data.num_features),
        "classes": classes,
    }


def _sparse_npz_stats(path: Path) -> dict[str, int]:
    with np.load(path, allow_pickle=False) as payload:
        adjacency = sp.csr_matrix(
            (payload["adj_data"], payload["adj_indices"], payload["adj_indptr"]),
            shape=tuple(payload["adj_shape"]),
        )
        adjacency = adjacency.maximum(adjacency.T)
        upper = sp.triu(adjacency, k=1)
        labels = payload["labels"]
        stats = {
            "nodes": int(adjacency.shape[0]),
            "undirected_edges": int(upper.nnz),
            "features": int(payload["attr_shape"][1]),
            "classes": int(np.unique(labels).size),
        }
    return stats


def _dblp_stats(root: Path) -> dict[str, int]:
    adjacency = np.load(root / "DBLP" / "dblp_adj.npy", mmap_mode="r")
    labels = np.load(root / "DBLP" / "dblp_label.npy", mmap_mode="r")
    features = np.load(root / "DBLP" / "dblp_feat.npy", mmap_mode="r")
    undirected_edges = sum(
        int(np.count_nonzero(adjacency[source, source + 1 :]))
        for source in range(int(adjacency.shape[0]))
    )
    return {
        "nodes": int(features.shape[0]),
        "undirected_edges": undirected_edges,
        "features": int(features.shape[1]),
        "classes": int(np.unique(labels).size),
    }


def _pubmed_stats(root: Path) -> dict[str, int]:
    node_path = root / "PubMed" / "Pubmed-Diabetes.NODE.paper.tab"
    edge_path = root / "PubMed" / "Pubmed-Diabetes.DIRECTED.cites.tab"
    node_ids = set()
    labels = set()
    with node_path.open("r", encoding="utf-8") as stream:
        next(stream)
        feature_count = max(len(next(stream).rstrip("\n").split("\t")) - 2, 0)
        for line in stream:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3:
                node_ids.add(parts[0])
                labels.add(parts[1].split("=")[-1])
    edges = set()
    with edge_path.open("r", encoding="utf-8") as stream:
        next(stream)
        next(stream)
        for line in stream:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 4:
                source = parts[1].split(":")[-1]
                target = parts[3].split(":")[-1]
                if source in node_ids and target in node_ids and source != target:
                    edges.add(tuple(sorted((source, target))))
    return {
        "nodes": len(node_ids),
        "undirected_edges": len(edges),
        "features": feature_count,
        "classes": len(labels),
    }


def _citeseer_stats(root: Path) -> dict[str, int]:
    content_path = root / "Citeseer" / "citeseer.content"
    cites_path = root / "Citeseer" / "citeseer.cites"
    node_ids = set()
    labels = set()
    feature_count = 0
    with content_path.open("r", encoding="utf-8") as stream:
        for line in stream:
            parts = line.strip().split()
            if not parts:
                continue
            node_ids.add(parts[0])
            feature_count = max(feature_count, len(parts[1:-1]))
            labels.add(parts[-1])
    edges = set()
    with cites_path.open("r", encoding="utf-8") as stream:
        for line in stream:
            parts = line.strip().split()
            if len(parts) == 2 and parts[0] in node_ids and parts[1] in node_ids:
                source, target = sorted((parts[0], parts[1]))
                if source != target:
                    edges.add((source, target))
    return {
        "nodes": len(node_ids),
        "undirected_edges": len(edges),
        "features": feature_count,
        "classes": len(labels),
    }


def _cora_stats(root: Path) -> dict[str, int]:
    cora_root = root / "CoRA" / "CoRA_Raw"
    paper_path = cora_root / "papers_dataset.txt"
    words_path = cora_root / "words_dictionary.txt"
    topics_path = cora_root / "topics.txt"
    citations_path = cora_root / "citations.txt"
    node_ids = []
    with paper_path.open("r", encoding="utf-8") as stream:
        for line in stream:
            parts = line.rstrip("\n").split(";", 2)
            if len(parts) >= 2:
                node_ids.append(parts[0])
    node_set = set(node_ids)
    feature_names = set()
    with words_path.open("r", encoding="utf-8") as stream:
        for line in stream:
            parts = line.rstrip("\n").split("\t")
            if len(parts) == 2:
                feature_names.add(parts[1])
    topic_labels: dict[str, list[str]] = {}
    with topics_path.open("r", encoding="utf-8") as stream:
        for line in stream:
            text = line.strip()
            if "(" in text and ")" in text:
                topic = text[: text.index("(")]
                paper_id = text[text.index("(") + 1 : text.index(")")]
                if paper_id in node_set:
                    topic_labels.setdefault(paper_id, []).append(topic)
    labels = {
        sorted(set(topic_labels.get(paper_id, ["__unlabeled__"]))) [0]
        for paper_id in node_ids
    }
    edges = set()
    for line in citations_path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if text.startswith("Cite(") and ")" in text:
            source, target = text[text.index("(") + 1 : text.index(")")].split(",", 1)
            if source in node_set and target in node_set and source != target:
                edges.add(tuple(sorted((source, target))))
    return {
        "nodes": len(node_ids),
        "undirected_edges": len(edges),
        "features": len(feature_names),
        "classes": len(labels),
    }


def _twitch_stats(root: Path) -> dict[str, int]:
    payload = json.loads((root / "Twitch_EN" / "musae_Twitch_EN.json").read_text(encoding="utf-8"))
    edge_index = payload["edge_index"]
    sources, targets = edge_index[0], edge_index[1]
    edges = {
        (min(int(source), int(target)), max(int(source), int(target)))
        for source, target in zip(sources, targets)
        if source != target
    }
    return {
        "nodes": len(payload["x"]),
        "undirected_edges": len(edges),
        "features": len(payload["x"][0]) if payload["x"] else 0,
        "classes": len(set(payload["y"])),
    }


def _lightweight_stats(entry: dict[str, Any], root: Path) -> dict[str, int] | None:
    key = str(entry.get("load_key") or "").lower()
    if key == "dblp":
        return _dblp_stats(root)
    if key == "pubmed":
        return _pubmed_stats(root)
    if key == "citeseer":
        return _citeseer_stats(root)
    if key in {"amazon_photo", "photo", "amz_photo", "coauthor", "coauthor_cs", "ms_academic_cs"}:
        return _sparse_npz_stats(root / entry["files"][0]["path"])
    if key in {"cora", "co_ra"}:
        return _cora_stats(root)
    if key in {"twitch_en", "twitch"}:
        return _twitch_stats(root)
    return None


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify dataset files and processed statistics.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "dataset_manifest.json",
    )
    parser.add_argument("--dataset", action="append", dest="datasets")
    parser.add_argument("--require-all", action="store_true")
    parser.add_argument(
        "--full-load",
        action="store_true",
        help="Also instantiate each dataset through the training loader after lightweight checks.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    data_root = PROJECT_ROOT / manifest["data_root"]
    selected = set(args.datasets or [])
    known_ids = {entry["id"] for entry in manifest["datasets"]}
    unknown_ids = sorted(selected - known_ids)
    if unknown_ids:
        print(f"Unknown dataset ids: {', '.join(unknown_ids)}", file=sys.stderr)
        return 2

    model_path = PROJECT_ROOT / "models" / "aslam.py"
    actual_model_hash = _sha256(model_path)
    expected_model_hash = manifest["core_model_sha256"]
    model_check = {
        "path": str(model_path.relative_to(PROJECT_ROOT)),
        "expected_sha256": expected_model_hash,
        "actual_sha256": actual_model_hash,
        "sha256_match": actual_model_hash == expected_model_hash,
    }
    reports: list[dict[str, Any]] = []
    failed = not model_check["sha256_match"]

    for entry in manifest["datasets"]:
        if selected and entry["id"] not in selected:
            continue

        file_checks = []
        for file_entry in entry["files"]:
            path = data_root / file_entry["path"]
            actual_hash = _sha256(path) if path.is_file() else None
            file_checks.append(
                {
                    "path": file_entry["path"],
                    "present": path.is_file(),
                    "sha256_match": actual_hash == file_entry["sha256"],
                    "actual_sha256": actual_hash,
                }
            )

        report: dict[str, Any] = {
            "id": entry["id"],
            "availability": entry["availability"],
            "provenance_status": entry["provenance_status"],
            "files": file_checks,
        }

        if entry.get("load_key") is None:
            report["status"] = "pending_input"
            failed = failed or args.require_all
        elif not all(item["present"] and item["sha256_match"] for item in file_checks):
            report["status"] = "file_mismatch"
            failed = True
        else:
            try:
                observed = _lightweight_stats(entry, data_root)
            except Exception as exc:
                report["status"] = "stats_error"
                report["error"] = f"{type(exc).__name__}: {exc}"
                failed = True
                reports.append(report)
                continue
            if observed is None:
                report["status"] = "stats_unavailable"
                report["error"] = f"No low-memory reader for load key {entry['load_key']!r}"
                failed = True
                reports.append(report)
                continue
            report["observed_stats"] = observed
            report["expected_stats"] = entry["processed_stats"]
            report["status"] = "verified" if observed == entry["processed_stats"] else "stats_mismatch"
            failed = failed or report["status"] != "verified"
            if args.full_load:
                data = load_data(entry["load_key"], root=str(data_root))
                loaded = _graph_stats(data)
                report["full_load_stats"] = loaded
                report["full_load_match"] = loaded == entry["processed_stats"]
                failed = failed or not report["full_load_match"]
                del data
                gc.collect()

        reports.append(report)

    print(
        json.dumps(
            {"manifest": str(args.manifest), "core_model": model_check, "datasets": reports},
            indent=2,
        )
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
