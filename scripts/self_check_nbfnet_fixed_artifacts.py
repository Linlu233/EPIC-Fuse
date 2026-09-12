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
from utils.nbfnet_fixed_artifacts import (
    NBFNetModelConfig,
    build_official_nbfnet_model,
    load_nbfnet_fixed_artifact,
    materialize_official_nbfnet_graph,
    probe_official_nbfnet_runtime,
    score_endpoint_pair,
    verify_pinned_nbfnet_checkout,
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
    dataset = "synthetic_nbfnet_check"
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


class _ToyOrderedScorer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.remove_calls = 0

    def forward(
        self,
        graph: object,
        h_index: torch.Tensor,
        t_index: torch.Tensor,
        all_loss: torch.Tensor | None = None,
        metric: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        del graph, metric
        if all_loss is not None:
            self.remove_calls += 1
        return 10.0 * h_index.float() + t_index.float() + self.anchor


def main() -> int:
    nbfnet_root = PROJECT_ROOT / "external" / "official_baselines" / "NBFNet"
    verify_pinned_nbfnet_checkout(nbfnet_root)
    runtime = probe_official_nbfnet_runtime(nbfnet_root)
    official_forward_checked = False
    with tempfile.TemporaryDirectory(prefix="aslam_nbfnet_artifact_") as temp_dir:
        artifact_root = Path(temp_dir) / "artifacts"
        _write_toy_artifacts(artifact_root)
        artifact = load_nbfnet_fixed_artifact(
            artifact_root,
            dataset="synthetic_nbfnet_check",
            seed=7,
        )
        assert artifact.num_nodes == 32
        assert artifact.num_features == 4
        assert artifact.ranking.negatives_per_positive == 5
        assert artifact.metadata["internal_negative_sampling"].startswith("disabled")
        assert artifact.metadata["message_graph_audit"].startswith("exactly")
        for split_name in ("train", "val", "test"):
            layout = artifact.binary_splits[split_name]
            assert layout.positive_count == layout.negative_count

        pair = artifact.endpoint_pair(kind="ranking", split="test")
        assert torch.equal(pair.reverse_edge_index, pair.forward_edge_index.flip(0))
        assert pair.labels.numel() == pair.candidate_count
        scorer = _ToyOrderedScorer()
        symmetric_logits = score_endpoint_pair(
            scorer,
            graph=object(),
            pair=pair,
            batch_size=7,
            remove_training_targets=True,
        )
        expected = 5.5 * (
            pair.forward_edge_index[0].float() + pair.forward_edge_index[1].float()
        )
        assert torch.equal(symmetric_logits, expected)
        assert scorer.remove_calls > 0
        positive_logits, negative_logits = pair.split_logits(symmetric_logits)
        assert positive_logits.shape == (artifact.ranking.positive_count,)
        assert negative_logits.shape == (
            artifact.ranking.positive_count,
            artifact.ranking.negatives_per_positive,
        )

        if runtime["status"] == "import_ready":
            graph = materialize_official_nbfnet_graph(
                artifact,
                nbfnet_root=nbfnet_root,
                device="cpu",
                force_generic_message_passing=True,
            )
            model = build_official_nbfnet_model(
                nbfnet_root=nbfnet_root,
                config=NBFNetModelConfig(input_dim=4, hidden_dims=(4, 4)),
                device="cpu",
            )
            model.eval()
            official_pair = artifact.endpoint_pair(kind="binary", split="train")
            official_logits = score_endpoint_pair(
                model,
                graph,
                official_pair,
                batch_size=8,
                remove_training_targets=True,
                detach_output=True,
            )
            assert official_logits.shape == (official_pair.candidate_count,)
            assert torch.all(torch.isfinite(official_logits))
            official_forward_checked = True

    print("NBFNet fixed-artifact protocol self-check: PASS (CPU only)")
    print(
        json.dumps(
            {
                "official_runtime": runtime,
                "official_cpu_forward_checked": official_forward_checked,
                "official_cpu_forward_path": (
                    "official generic message-passing branch"
                    if official_forward_checked
                    else None
                ),
                "optimized_torchdrug_kernel_checked": False,
                "optimized_kernel_blocker": (
                    "MSVC cl.exe is unavailable for TorchDrug JIT compilation on Windows"
                ),
                "training_or_performance_evaluation_started": False,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
