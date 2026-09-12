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
from utils.lpformer_fixed_artifacts import (
    LPFormerPreprocessConfig,
    load_official_link_transformer_class,
    load_lpformer_fixed_artifact,
    materialize_official_lpformer_data,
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
    dataset = "synthetic_lpformer_check"
    seed = 7
    data = _toy_graph()
    graph = _graph_payload(data, dataset, False)
    split = build_seed_payload(
        data=data,
        dataset=dataset,
        seed=seed,
        val_ratio=0.10,
        test_ratio=0.20,
        neg_sampling_ratio=1.0,
        ranking_negatives=5,
        negative_strategy="mixed",
        corruption_direction="target",
    )
    dataset_root = root / dataset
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
    lpformer_root = PROJECT_ROOT / "external" / "official_baselines" / "LPFormer"
    with tempfile.TemporaryDirectory(prefix="aslam_lpformer_artifact_") as temp_dir:
        temp_root = Path(temp_dir)
        artifact_root = temp_root / "artifacts"
        _write_toy_artifacts(artifact_root)
        artifact = load_lpformer_fixed_artifact(
            artifact_root,
            dataset="synthetic_lpformer_check",
            seed=7,
        )
        assert artifact.num_nodes == 32
        assert artifact.num_features == 4
        assert artifact.ranking.negatives_per_positive == 5
        assert artifact.metadata["known_positive_exclusion"].startswith("independently")
        for split_name in ("train", "val", "test"):
            layout = artifact.binary_splits[split_name]
            assert layout.positive_count == layout.negative_count

        config = LPFormerPreprocessConfig(alpha=0.15, eps=0.1)
        materialized = materialize_official_lpformer_data(
            artifact,
            lpformer_root=lpformer_root,
            cache_root=temp_root / "cache",
            config=config,
            device="cpu",
        )
        data = materialized.data
        assert torch.equal(data["edge_index"], artifact.train_message_edge_index)
        assert torch.equal(data["full_edge_index"], artifact.train_message_edge_index)
        assert data["ppr"] is data["ppr_test"]
        assert data["adj_t"] is data["full_adj_t"]
        assert data["ranking_test_neg"].shape == (
            artifact.ranking.positive_count,
            5,
            2,
        )
        cache_text = str(materialized.cache_directory)
        assert "synthetic_lpformer_check" in cache_text
        assert "seed_7" in cache_text
        assert artifact.train_graph_hash in cache_text
        cached = materialize_official_lpformer_data(
            artifact,
            lpformer_root=lpformer_root,
            cache_root=temp_root / "cache",
            config=config,
            device="cpu",
        )
        assert cached.cache_manifest == materialized.cache_manifest

        pair = artifact.endpoint_pair(kind="ranking", split="test")
        assert torch.equal(pair.reverse_edge_index, pair.forward_edge_index.flip(0))
        train_args = {
            "dim": 8,
            "num_heads": 1,
            "gnn_layers": 1,
            "trans_layers": 1,
            "residual": False,
            "layer_norm": True,
            "relu": True,
            "mask_input": False,
            "thresh_cn": 0.0,
            "thresh_1hop": 0.0,
            "thresh_non1hop": 1.0,
            "gcn_cache": False,
        }
        link_transformer = load_official_link_transformer_class(lpformer_root)
        model = link_transformer(train_args, data, device=torch.device("cpu"))
        model.eval()
        with torch.no_grad():
            forward = model(pair.forward_edge_index[:, :4])
            reverse = model(pair.reverse_edge_index[:, :4])
        symmetric = pair.average_logits(forward, reverse)
        assert symmetric.shape == (4, model.out_dim)

    print("LPFormer fixed-artifact adapter self-check: PASS (CPU only)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
