from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path


os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.export_strong_baseline_artifacts import (
    SCHEMA_VERSION,
    _graph_payload,
    _save_new_torch,
    build_seed_payload,
    file_fingerprint,
)
from utils.buddy_fixed_artifacts import (
    BuddyPreprocessConfig,
    build_official_buddy_dataset_pair,
    load_buddy_fixed_artifact,
)


def _toy_graph() -> Data:
    num_nodes = 32
    pairs = [(node, (node + 1) % num_nodes) for node in range(num_nodes)]
    pairs.extend((node, (node + 5) % num_nodes) for node in range(num_nodes))
    edge_index = torch.tensor(pairs, dtype=torch.long).t().contiguous()
    edge_index = to_undirected(edge_index, num_nodes=num_nodes)
    x = torch.arange(num_nodes * 4, dtype=torch.float32).reshape(num_nodes, 4)
    y = torch.arange(num_nodes, dtype=torch.long) % 3
    return Data(x=x, y=y, edge_index=edge_index)


def _write_toy_artifacts(root: Path) -> None:
    dataset = "synthetic_buddy_check"
    seed = 7
    dataset_root = root / dataset
    graph = _graph_payload(_toy_graph(), dataset, False)
    split = build_seed_payload(
        data=_toy_graph(),
        dataset=dataset,
        seed=seed,
        val_ratio=0.10,
        test_ratio=0.20,
        neg_sampling_ratio=1.0,
        ranking_negatives=5,
        negative_strategy="mixed",
        corruption_direction="target",
    )
    graph_path = dataset_root / "graph.pt"
    split_path = dataset_root / f"seed_{seed}.pt"
    _save_new_torch(graph, graph_path)
    _save_new_torch(split, split_path)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "artifact_kind": "dataset_manifest",
        "dataset": dataset,
        "seeds": [seed],
        "graph": {
            "path": graph_path.name,
            "sha256": file_fingerprint(graph_path),
            "tensor_hashes": graph["hashes"],
        },
        "split_artifacts": [
            {
                "seed": seed,
                "path": split_path.name,
                "sha256": file_fingerprint(split_path),
                "tensor_hashes": split["hashes"],
            }
        ],
    }
    (dataset_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def main() -> int:
    buddy_root = PROJECT_ROOT / "external" / "official_baselines" / "BUDDY"
    with tempfile.TemporaryDirectory(prefix="aslam_buddy_artifact_") as temp_dir:
        temp_root = Path(temp_dir)
        artifact_root = temp_root / "artifacts"
        _write_toy_artifacts(artifact_root)
        artifact = load_buddy_fixed_artifact(
            artifact_root,
            dataset="synthetic_buddy_check",
            seed=7,
        )
        assert artifact.num_nodes == 32
        assert artifact.num_features == 4
        assert "synthetic_buddy_check__seed-7__train-" in artifact.cache_key
        assert artifact.ranking.negatives_per_positive == 5
        assert artifact.ranking.negative_count == artifact.ranking.positive_count * 5
        for split_name in ("train", "val", "test"):
            layout = artifact.binary_splits[split_name]
            assert layout.positive_count == layout.negative_count
        for split_name in ("train", "val", "test"):
            message_data = artifact.message_data()
            assert torch.equal(message_data.edge_index, artifact.train_message_edge_index)

        config = BuddyPreprocessConfig(
            max_hash_hops=1,
            hll_p=8,
            minhash_num_perm=16,
            sign_k=0,
            load_features=False,
            load_hashes=False,
            cache_subgraph_features=False,
            subgraph_feature_batch_size=1024,
        )
        binary_pair = build_official_buddy_dataset_pair(
            artifact,
            buddy_root=buddy_root,
            cache_root=temp_root / "cache",
            kind="binary",
            split="test",
            config=config,
        )
        ranking_pair = build_official_buddy_dataset_pair(
            artifact,
            buddy_root=buddy_root,
            cache_root=temp_root / "cache",
            kind="ranking",
            split="test",
            config=config,
        )
        assert len(binary_pair.forward.links) == (
            binary_pair.layout.positive_count + binary_pair.layout.negative_count
        )
        assert len(ranking_pair.forward.links) == (
            ranking_pair.layout.positive_count + ranking_pair.layout.negative_count
        )
        forward_logits = torch.arange(len(ranking_pair.forward.links), dtype=torch.float32)
        reverse_logits = forward_logits + 2
        symmetric = ranking_pair.average_logits(forward_logits, reverse_logits)
        positive_scores, negative_scores = ranking_pair.layout.split_logits(symmetric)
        assert positive_scores.shape == (ranking_pair.layout.positive_count,)
        assert negative_scores.shape == (ranking_pair.layout.positive_count, 5)
        assert torch.equal(symmetric, forward_logits + 1)
        cache_text = str(ranking_pair.cache_directory)
        assert "synthetic_buddy_check" in cache_text
        assert "seed_7" in cache_text
        assert artifact.train_graph_hash in cache_text

    print("BUDDY fixed-artifact adapter self-check: PASS (CPU only)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
