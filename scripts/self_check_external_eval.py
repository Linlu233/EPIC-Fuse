from __future__ import annotations

import math
import sys
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.eval_utils import evaluate_auc_ap
from models.aslam import ASLAM, ASLAMPlus, ASLAMSSMAttn
from utils.external_eval_utils import (
    CachedASLAMScorer,
    flatten_grouped_edges,
    grouped_binary_inputs,
    grouped_negative_diagnostics,
    profile_callable,
    predict_logits,
    ranking_metrics,
    reshape_grouped_scores,
    reverse_edge_inputs,
    sample_grouped_negatives,
)


def _check_reverse_normalization() -> None:
    raw = torch.tensor(
        [
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 70.0, 8.0],
            [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 140.0, 16.0],
        ]
    )
    mean = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0, 50.0, -20.0, 7.0])
    std = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 0.5, 10.0, 8.0])
    normalized = (raw - mean) / std
    edges = torch.tensor([[1, 3], [2, 4]], dtype=torch.long)
    reversed_edges, reversed_normalized = reverse_edge_inputs(
        edges, normalized, heuristic_mean=mean, heuristic_std=std
    )
    recovered = reversed_normalized * std + mean
    expected = raw.clone()
    expected[:, 5] = raw[:, 6]
    expected[:, 6] = raw[:, 5]
    assert torch.equal(reversed_edges, edges.flip(0))
    assert torch.allclose(recovered, expected)


def _undirected_edge_index(pairs: list[tuple[int, int]]) -> torch.Tensor:
    directed = pairs + [(target, source) for source, target in pairs]
    return torch.tensor(directed, dtype=torch.long).t().contiguous()


def _check_grouped_sampling() -> None:
    train_edges = _undirected_edge_index(
        [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7)]
    )
    full_edges = _undirected_edge_index(
        [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 4),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 8),
        ]
    )
    positive_edges = torch.tensor([[0, 2, 5], [1, 3, 6]], dtype=torch.long)
    for strategy in ("uniform", "two_hop", "degree_matched", "mixed"):
        for direction in ("target", "source"):
            grouped = sample_grouped_negatives(
                positive_edges=positive_edges,
                train_edge_index=train_edges,
                full_edge_index=full_edges,
                num_nodes=10,
                negatives_per_positive=3,
                strategy=strategy,
                seed=42,
                corruption_direction=direction,
            )
            diagnostics = grouped_negative_diagnostics(
                grouped,
                positive_edges,
                full_edges,
                num_nodes=10,
                corruption_direction=direction,
            )
            assert grouped.shape == (2, 3, 3)
            assert diagnostics["valid"], diagnostics

    grouped = torch.tensor(
        [[[0, 0], [1, 1]], [[2, 3], [4, 5]]], dtype=torch.long
    )
    flattened = flatten_grouped_edges(grouped)
    expected = torch.tensor([[0, 0, 1, 1], [2, 3, 4, 5]], dtype=torch.long)
    assert torch.equal(flattened, expected)
    flat_scores = torch.tensor([0.1, 0.2, 0.3, 0.4])
    assert torch.equal(reshape_grouped_scores(flat_scores, 2, 2), flat_scores.reshape(2, 2))


def _check_metrics() -> None:
    positives = torch.tensor([1.0, 2.0])
    negatives = torch.tensor([[1.0, 0.0], [3.0, 2.0]])
    metrics = ranking_metrics(positives, negatives, ks=(1, 2, 3))
    assert math.isclose(float(metrics["MRR"]), (1.0 / 1.5 + 1.0 / 2.5) / 2.0)
    assert math.isclose(float(metrics["mean_rank"]), 2.0)
    assert math.isclose(float(metrics["Hits@1"]), 0.0)
    assert math.isclose(float(metrics["Hits@2"]), 0.5)
    assert int(metrics["queries_with_ties"]) == 2

    scores, labels = grouped_binary_inputs(positives, negatives)
    auc_ap = evaluate_auc_ap(scores, labels)
    assert scores.numel() == 6
    assert int(labels.sum()) == 2
    assert 0.0 <= auc_ap["AUC"] <= 1.0
    assert 0.0 <= auc_ap["AP"] <= 1.0


def _check_cpu_profile() -> None:
    profile = profile_callable(
        lambda: torch.arange(128, dtype=torch.float32).square(),
        num_edges=8,
        device=torch.device("cpu"),
        warmup=1,
        repeats=2,
    )
    required = {
        "cpu_rss_before_bytes",
        "cpu_rss_after_bytes",
        "cpu_rss_delta_bytes",
        "cpu_lifetime_peak_rss_bytes",
        "python_tracemalloc_peak_bytes",
        "cuda_allocated_before_bytes",
        "cuda_allocated_peak_bytes",
        "cuda_allocated_increment_bytes",
        "cuda_reserved_before_bytes",
        "cuda_reserved_peak_bytes",
        "cuda_reserved_increment_bytes",
    }
    assert required.issubset(profile)
    assert profile["python_tracemalloc_peak_bytes"] is not None
    assert profile["peak_memory_bytes"] is None


def _check_cached_scorer_parity() -> None:
    torch.manual_seed(20260817)
    node_features = torch.randn(10, 6)
    graph_edge_index = _undirected_edge_index(
        [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 9)]
    )
    candidate_edges = torch.tensor(
        [[0, 2, 4, 7, 9], [3, 5, 8, 1, 6]], dtype=torch.long
    )
    heuristics = torch.randn(candidate_edges.size(1), 8)
    reversed_edges, reversed_heuristics = reverse_edge_inputs(
        candidate_edges, heuristics
    )

    for model_class in (ASLAM, ASLAMPlus, ASLAMSSMAttn):
        model = model_class(
            in_channels=node_features.size(1),
            hidden_channels=8,
            num_layers=2,
            heuristic_dim=heuristics.size(1),
            dropout=0.2,
        ).eval()
        cached = CachedASLAMScorer(model, node_features, graph_edge_index)
        uncached_forward = predict_logits(
            model,
            node_features,
            graph_edge_index,
            candidate_edges,
            heuristics,
            batch_size=3,
        )
        cached_forward = cached.predict_logits(
            candidate_edges, heuristics, batch_size=3
        )
        uncached_reverse = predict_logits(
            model,
            node_features,
            graph_edge_index,
            reversed_edges,
            reversed_heuristics,
            batch_size=3,
        )
        cached_reverse = cached.predict_logits(
            reversed_edges, reversed_heuristics, batch_size=3
        )
        torch.testing.assert_close(
            cached_forward, uncached_forward, atol=1e-7, rtol=1e-6
        )
        torch.testing.assert_close(
            cached_reverse, uncached_reverse, atol=1e-7, rtol=1e-6
        )
        torch.testing.assert_close(
            (cached_forward + cached_reverse) / 2.0,
            (uncached_forward + uncached_reverse) / 2.0,
            atol=1e-7,
            rtol=1e-6,
        )


def main() -> int:
    _check_reverse_normalization()
    _check_grouped_sampling()
    _check_metrics()
    _check_cpu_profile()
    _check_cached_scorer_parity()
    print("external evaluation self-check: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
