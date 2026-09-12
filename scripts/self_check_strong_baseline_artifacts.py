from __future__ import annotations

import sys
import tempfile
from pathlib import Path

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
    tensor_fingerprint,
)
from utils.external_eval_utils import grouped_negative_diagnostics


def _toy_graph() -> Data:
    num_nodes = 32
    undirected_pairs = [(node, (node + 1) % num_nodes) for node in range(num_nodes)]
    undirected_pairs.extend((node, (node + 5) % num_nodes) for node in range(num_nodes))
    edge_index = torch.tensor(undirected_pairs, dtype=torch.long).t().contiguous()
    edge_index = to_undirected(edge_index, num_nodes=num_nodes)
    x = torch.arange(num_nodes * 4, dtype=torch.float32).reshape(num_nodes, 4)
    y = torch.arange(num_nodes, dtype=torch.long) % 3
    return Data(x=x, y=y, edge_index=edge_index)


def main() -> int:
    data = _toy_graph()
    payload = build_seed_payload(
        data=data,
        dataset="synthetic_self_check",
        seed=7,
        val_ratio=0.10,
        test_ratio=0.20,
        neg_sampling_ratio=1.0,
        ranking_negatives=5,
        negative_strategy="mixed",
        corruption_direction="target",
    )
    assert payload["schema_version"] == SCHEMA_VERSION
    assert payload["hashes"]["full_graph"] == tensor_fingerprint(data.edge_index)
    assert payload["ranking"]["grouped_negative_edge_index"].shape[0] == 2
    assert payload["ranking"]["grouped_negative_edge_index"].shape[2] == 5
    for split_name in ("train", "val", "test"):
        split = payload["splits"][split_name]
        assert split["positive_edge_index"].size(1) == split["negative_edge_index"].size(1)

    diagnostics = grouped_negative_diagnostics(
        payload["ranking"]["grouped_negative_edge_index"],
        payload["ranking"]["positive_edge_index"],
        data.edge_index,
        num_nodes=int(data.num_nodes),
        corruption_direction="target",
    )
    assert diagnostics["valid"], diagnostics

    with tempfile.TemporaryDirectory(prefix="aslam_baseline_artifact_") as temp_dir:
        output = Path(temp_dir) / "seed_7.pt"
        _save_new_torch(payload, output)
        restored = torch.load(output, map_location="cpu", weights_only=False)
        assert restored["hashes"] == payload["hashes"]
        assert len(file_fingerprint(output)) == 64
        graph = _graph_payload(data, "synthetic_self_check", False)
        assert graph["hashes"]["full_graph"] == payload["hashes"]["full_graph"]

    print("strong baseline artifact self-check: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
