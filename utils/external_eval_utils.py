from __future__ import annotations

import math
import os
import time
import tracemalloc
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
import torch

from models.aslam import ASLAM, ASLAMPlus, ASLAMSSMAttn, pairwise_compose


class CachedASLAMScorer:
    """Reuse candidate-independent node representations during evaluation."""

    def __init__(
        self,
        model: torch.nn.Module,
        node_features: torch.Tensor,
        graph_edge_index: torch.Tensor,
    ) -> None:
        model.eval()
        self.model = model
        self.model_class = type(model).__name__

        with torch.no_grad():
            if isinstance(model, ASLAM):
                self.attribute_repr = model.attribute_encoder(node_features)
                self.structure_repr = model.structure_encoder(node_features, graph_edge_index)
                self.variant = "aslam"
            elif isinstance(model, (ASLAMPlus, ASLAMSSMAttn)):
                self.attribute_repr = model.attribute_encoder(node_features)
                base_structure_repr = model.base_structure_encoder(
                    node_features, graph_edge_index
                )
                local_global_repr, multi_scale = model.local_global_encoder(
                    node_features, graph_edge_index
                )
                scale_repr = model.selective_mixer(multi_scale)
                self.structure_repr = model.node_fusion(
                    torch.cat(
                        [base_structure_repr, local_global_repr, scale_repr], dim=-1
                    )
                ) + base_structure_repr
                self.variant = (
                    "aslam_plus" if isinstance(model, ASLAMPlus) else "aslam_ssmattn"
                )
            else:
                raise TypeError(
                    "CachedASLAMScorer supports only ASLAM, ASLAMPlus, and "
                    f"ASLAMSSMAttn; received {type(model).__name__}."
                )

    @property
    def metadata(self) -> Dict[str, object]:
        return {
            "adapter": type(self).__name__,
            "model_class": self.model_class,
            "variant": self.variant,
            "cached_tensors": {
                "attribute_repr": list(self.attribute_repr.shape),
                "structure_repr": list(self.structure_repr.shape),
            },
            "equivalence_scope": (
                "Only candidate-independent node representations are cached; all pair "
                "composition, heuristic inputs, attention, gates, and logits are recomputed "
                "for every candidate edge."
            ),
        }

    def _score_batch(
        self,
        edge_label_index: torch.Tensor,
        heuristics: torch.Tensor,
    ) -> torch.Tensor:
        model = self.model
        attribute_pair = torch.cat(
            [pairwise_compose(self.attribute_repr, edge_label_index), heuristics], dim=-1
        )
        structure_pair = torch.cat(
            [pairwise_compose(self.structure_repr, edge_label_index), heuristics], dim=-1
        )

        if self.variant == "aslam":
            gate = torch.sigmoid(
                model.fusion_gate(torch.cat([attribute_pair, structure_pair], dim=-1))
            )
            fused = gate * structure_pair[:, : gate.size(-1)] + (
                1.0 - gate
            ) * attribute_pair[:, : gate.size(-1)]
            return model.fusion_scorer(fused).view(-1)

        base_gate = torch.sigmoid(
            model.base_fusion_gate(
                torch.cat([attribute_pair, structure_pair], dim=-1)
            )
        )
        base_fused = base_gate * structure_pair[:, : base_gate.size(-1)] + (
            1.0 - base_gate
        ) * attribute_pair[:, : base_gate.size(-1)]
        base_logits = model.base_fusion_scorer(base_fused).view(-1)
        attention_logits, attention_pooled = model.pair_attention(
            self.attribute_repr + self.structure_repr,
            edge_label_index,
            heuristics,
        )

        if self.variant == "aslam_plus":
            fused_context = model.residual_fusion(
                torch.cat([base_fused, attention_pooled], dim=-1)
            ) + base_fused
            fusion_gain = model.base_fusion_scorer(fused_context).view(-1)
            alpha = torch.sigmoid(model.attn_alpha)
            return (1.0 - alpha) * base_logits + alpha * 0.5 * (
                attention_logits + fusion_gain
            )

        expert_logits, pair_context, edge_alpha = model.ssm_pair_fusion(
            attr_repr=self.attribute_repr,
            struct_repr=self.structure_repr,
            edge_label_index=edge_label_index,
            heuristics=heuristics,
            base_fused=base_fused,
        )
        fused_context = model.residual_fusion(
            torch.cat([base_fused, pair_context, attention_pooled], dim=-1)
        ) + base_fused
        fusion_logits = model.fusion_scorer(fused_context).view(-1)
        expert_mix = (attention_logits + expert_logits + fusion_logits) / 3.0
        return (1.0 - edge_alpha) * base_logits + edge_alpha * expert_mix

    @torch.no_grad()
    def predict_logits(
        self,
        edge_index: torch.Tensor,
        heuristics: torch.Tensor,
        batch_size: int,
    ) -> torch.Tensor:
        self.model.eval()
        outputs: List[torch.Tensor] = []
        for start in range(0, edge_index.size(1), batch_size):
            stop = min(start + batch_size, edge_index.size(1))
            logits = self._score_batch(
                edge_index[:, start:stop], heuristics[start:stop]
            )
            outputs.append(logits.detach().cpu())
        if not outputs:
            return torch.empty(0, dtype=torch.float32)
        return torch.cat(outputs, dim=0)


def reverse_edge_inputs(
    edge_index: torch.Tensor,
    heuristics: torch.Tensor,
    heuristic_mean: torch.Tensor | None = None,
    heuristic_std: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if edge_index.ndim != 2 or edge_index.size(0) != 2:
        raise ValueError("edge_index must have shape [2, E].")
    if heuristics.ndim != 2 or heuristics.size(0) != edge_index.size(1):
        raise ValueError("heuristics must have shape [E, H].")
    if (heuristic_mean is None) != (heuristic_std is None):
        raise ValueError("heuristic_mean and heuristic_std must be provided together.")

    reversed_edges = edge_index.flip(0)
    reversed_heuristics = heuristics.clone()
    if reversed_heuristics.ndim == 2 and reversed_heuristics.size(1) >= 7:
        if heuristic_mean is None:
            reversed_heuristics[:, 5] = heuristics[:, 6]
            reversed_heuristics[:, 6] = heuristics[:, 5]
        else:
            mean = torch.as_tensor(
                heuristic_mean, dtype=heuristics.dtype, device=heuristics.device
            ).reshape(-1)
            std = torch.as_tensor(
                heuristic_std, dtype=heuristics.dtype, device=heuristics.device
            ).reshape(-1)
            if mean.numel() != heuristics.size(1) or std.numel() != heuristics.size(1):
                raise ValueError("Heuristic normalization vectors do not match H.")
            std = std.clamp_min(1e-6)
            raw_heuristics = heuristics * std + mean
            reversed_raw = raw_heuristics.clone()
            reversed_raw[:, 5] = raw_heuristics[:, 6]
            reversed_raw[:, 6] = raw_heuristics[:, 5]
            reversed_heuristics = (reversed_raw - mean) / std
    return reversed_edges, reversed_heuristics


@torch.no_grad()
def predict_logits(
    model: torch.nn.Module,
    x: torch.Tensor,
    graph_edge_index: torch.Tensor,
    edge_index: torch.Tensor,
    heuristics: torch.Tensor,
    batch_size: int,
) -> torch.Tensor:
    model.eval()
    outputs: List[torch.Tensor] = []
    for start in range(0, edge_index.size(1), batch_size):
        stop = min(start + batch_size, edge_index.size(1))
        _, _, logits = model(
            x,
            graph_edge_index,
            edge_index[:, start:stop],
            heuristics[start:stop],
        )
        outputs.append(logits.detach().cpu())
    if not outputs:
        return torch.empty(0, dtype=torch.float32)
    return torch.cat(outputs, dim=0)


@torch.no_grad()
def predict_probabilities(
    model: torch.nn.Module,
    x: torch.Tensor,
    graph_edge_index: torch.Tensor,
    edge_index: torch.Tensor,
    heuristics: torch.Tensor,
    batch_size: int,
) -> torch.Tensor:
    return torch.sigmoid(
        predict_logits(model, x, graph_edge_index, edge_index, heuristics, batch_size)
    )


@torch.no_grad()
def predict_symmetric_logits(
    model: torch.nn.Module,
    x: torch.Tensor,
    graph_edge_index: torch.Tensor,
    edge_index: torch.Tensor,
    heuristics: torch.Tensor,
    batch_size: int,
    heuristic_mean: torch.Tensor | None = None,
    heuristic_std: torch.Tensor | None = None,
) -> torch.Tensor:
    forward_scores = predict_logits(model, x, graph_edge_index, edge_index, heuristics, batch_size)
    reversed_edges, reversed_heuristics = reverse_edge_inputs(
        edge_index,
        heuristics,
        heuristic_mean=heuristic_mean,
        heuristic_std=heuristic_std,
    )
    reverse_scores = predict_logits(
        model, x, graph_edge_index, reversed_edges, reversed_heuristics, batch_size
    )
    return (forward_scores + reverse_scores) / 2.0


@torch.no_grad()
def predict_symmetric_probabilities(
    model: torch.nn.Module,
    x: torch.Tensor,
    graph_edge_index: torch.Tensor,
    edge_index: torch.Tensor,
    heuristics: torch.Tensor,
    batch_size: int,
    heuristic_mean: torch.Tensor | None = None,
    heuristic_std: torch.Tensor | None = None,
) -> torch.Tensor:
    return torch.sigmoid(
        predict_symmetric_logits(
            model,
            x,
            graph_edge_index,
            edge_index,
            heuristics,
            batch_size,
            heuristic_mean=heuristic_mean,
            heuristic_std=heuristic_std,
        )
    )


def endpoint_symmetry_summary(forward: torch.Tensor, reverse: torch.Tensor) -> Dict[str, float]:
    differences = (forward - reverse).abs().double()
    if differences.numel() == 0:
        return {"mean_abs": 0.0, "median_abs": 0.0, "p95_abs": 0.0, "max_abs": 0.0}
    return {
        "mean_abs": float(differences.mean()),
        "median_abs": float(differences.median()),
        "p95_abs": float(torch.quantile(differences, 0.95)),
        "max_abs": float(differences.max()),
        "fraction_gt_1e-6": float((differences > 1e-6).double().mean()),
        "fraction_gt_1e-3": float((differences > 1e-3).double().mean()),
    }


def ranking_metrics(
    positive_scores: torch.Tensor,
    negative_scores: torch.Tensor,
    ks: Sequence[int] = (10, 50, 100),
) -> Dict[str, float | int | str]:
    if positive_scores.ndim != 1 or negative_scores.ndim != 2:
        raise ValueError("Expected positive scores [P] and negative scores [P, K].")
    if positive_scores.numel() != negative_scores.size(0):
        raise ValueError("Positive and grouped negative scores have incompatible sizes.")
    if positive_scores.numel() == 0 or negative_scores.size(1) == 0:
        raise ValueError("Ranking metrics require at least one positive and one negative.")
    if not torch.isfinite(positive_scores).all() or not torch.isfinite(negative_scores).all():
        raise ValueError("Ranking scores must contain only finite values.")
    positive = positive_scores.double().view(-1, 1)
    negatives = negative_scores.double()
    strictly_greater = (negatives > positive).sum(dim=1).double()
    ties = (negatives == positive).sum(dim=1).double()
    ranks = 1.0 + strictly_greater + 0.5 * ties
    reciprocal_rank = 1.0 / ranks
    result = {
        "MRR": float(reciprocal_rank.mean()),
        "mean_rank": float(ranks.mean()),
        "num_queries": int(positive_scores.numel()),
        "num_negatives_per_query": int(negative_scores.size(1)),
        "tie_policy": "average rank: 1 + count(greater) + 0.5 * count(equal)",
        "queries_with_ties": int((ties > 0).sum()),
        "fraction_queries_with_ties": float((ties > 0).double().mean()),
    }
    for k in ks:
        if k <= 0:
            raise ValueError("Hits@K requires positive K values.")
        result[f"Hits@{k}"] = float((ranks <= k).double().mean())
    return result


def grouped_binary_inputs(
    positive_scores: torch.Tensor, negative_scores: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    if positive_scores.ndim != 1 or negative_scores.ndim != 2:
        raise ValueError("Expected positive scores [P] and negative scores [P, K].")
    if positive_scores.numel() != negative_scores.size(0):
        raise ValueError("Positive and grouped negative scores have incompatible sizes.")
    if positive_scores.numel() == 0 or negative_scores.size(1) == 0:
        raise ValueError("Grouped binary metrics require positives and negatives.")
    if not torch.isfinite(positive_scores).all() or not torch.isfinite(negative_scores).all():
        raise ValueError("Grouped binary scores must contain only finite values.")
    scores = torch.cat([positive_scores.reshape(-1), negative_scores.reshape(-1)])
    labels = torch.cat(
        [
            torch.ones(positive_scores.numel(), dtype=torch.float32),
            torch.zeros(negative_scores.numel(), dtype=torch.float32),
        ]
    )
    return scores, labels


def _neighbor_sets(edge_index: torch.Tensor, num_nodes: int) -> List[set[int]]:
    neighbors = [set() for _ in range(num_nodes)]
    sources, targets = edge_index.detach().cpu().tolist()
    for source, target in zip(sources, targets):
        if source == target:
            continue
        neighbors[source].add(target)
        neighbors[target].add(source)
    return neighbors


def _canonical_edges(edge_index: torch.Tensor) -> set[Tuple[int, int]]:
    sources, targets = edge_index.detach().cpu().tolist()
    return {(min(source, target), max(source, target)) for source, target in zip(sources, targets)}


def flatten_grouped_edges(grouped_edges: torch.Tensor) -> torch.Tensor:
    if grouped_edges.ndim != 3 or grouped_edges.size(0) != 2:
        raise ValueError("grouped_edges must have shape [2, P, K].")
    return grouped_edges.permute(1, 2, 0).reshape(-1, 2).t().contiguous()


def reshape_grouped_scores(
    flat_scores: torch.Tensor, num_queries: int, negatives_per_query: int
) -> torch.Tensor:
    expected = num_queries * negatives_per_query
    if flat_scores.ndim != 1 or flat_scores.numel() != expected:
        raise ValueError(f"Expected {expected} flat scores, got {tuple(flat_scores.shape)}.")
    return flat_scores.reshape(num_queries, negatives_per_query)


def grouped_negative_diagnostics(
    grouped_edges: torch.Tensor,
    positive_edges: torch.Tensor,
    full_edge_index: torch.Tensor,
    num_nodes: int,
    corruption_direction: str,
) -> Dict[str, int | bool | str | list[int]]:
    if grouped_edges.ndim != 3 or grouped_edges.size(0) != 2:
        raise ValueError("grouped_edges must have shape [2, P, K].")
    if positive_edges.ndim != 2 or positive_edges.size(0) != 2:
        raise ValueError("positive_edges must have shape [2, P].")
    if grouped_edges.size(1) != positive_edges.size(1):
        raise ValueError("Grouped negatives and positives have different query counts.")
    if corruption_direction not in {"target", "source"}:
        raise ValueError("corruption_direction must be 'target' or 'source'.")

    grouped_cpu = grouped_edges.detach().cpu()
    positive_cpu = positive_edges.detach().cpu()
    flat_edges = flatten_grouped_edges(grouped_cpu)
    sources, targets = flat_edges.tolist()
    known_edges = _canonical_edges(full_edge_index)
    out_of_range = sum(
        source < 0 or source >= num_nodes or target < 0 or target >= num_nodes
        for source, target in zip(sources, targets)
    )
    self_loops = sum(source == target for source, target in zip(sources, targets))
    known_positive_overlaps = sum(
        (min(source, target), max(source, target)) in known_edges
        for source, target in zip(sources, targets)
    )

    variable_axis = 1 if corruption_direction == "target" else 0
    anchor_axis = 0 if corruption_direction == "target" else 1
    expected_anchors = positive_cpu[anchor_axis].view(-1, 1).expand_as(
        grouped_cpu[anchor_axis]
    )
    anchor_mismatches = int((grouped_cpu[anchor_axis] != expected_anchors).sum())
    duplicate_queries = 0
    duplicate_items = 0
    for values in grouped_cpu[variable_axis]:
        unique_count = int(torch.unique(values).numel())
        duplicates = int(values.numel()) - unique_count
        if duplicates:
            duplicate_queries += 1
            duplicate_items += duplicates

    valid = not any(
        [
            out_of_range,
            self_loops,
            known_positive_overlaps,
            anchor_mismatches,
            duplicate_items,
        ]
    )
    return {
        "shape": [int(value) for value in grouped_cpu.shape],
        "flatten_order": "query-major, then negative-within-query",
        "corruption_direction": corruption_direction,
        "anchor_mismatches": anchor_mismatches,
        "out_of_range": int(out_of_range),
        "self_loops": int(self_loops),
        "known_positive_overlaps": int(known_positive_overlaps),
        "queries_with_duplicates": duplicate_queries,
        "duplicate_items": duplicate_items,
        "valid": valid,
    }


def _degree_buckets(neighbors: List[set[int]]) -> Dict[int, List[int]]:
    buckets: Dict[int, List[int]] = {}
    for node, node_neighbors in enumerate(neighbors):
        degree = len(node_neighbors)
        bucket = int(math.log2(degree + 1))
        buckets.setdefault(bucket, []).append(node)
    return buckets


def sample_grouped_negatives(
    positive_edges: torch.Tensor,
    train_edge_index: torch.Tensor,
    full_edge_index: torch.Tensor,
    num_nodes: int,
    negatives_per_positive: int,
    strategy: str = "mixed",
    seed: int = 0,
    corruption_direction: str = "target",
) -> torch.Tensor:
    if positive_edges.ndim != 2 or positive_edges.size(0) != 2:
        raise ValueError("positive_edges must have shape [2, P].")
    if negatives_per_positive <= 0:
        raise ValueError("negatives_per_positive must be positive.")
    if strategy not in {"uniform", "two_hop", "degree_matched", "mixed"}:
        raise ValueError(f"Unknown negative sampling strategy: {strategy}")
    if corruption_direction not in {"target", "source"}:
        raise ValueError("corruption_direction must be 'target' or 'source'.")

    neighbors = _neighbor_sets(train_edge_index, num_nodes)
    known_edges = _canonical_edges(full_edge_index)
    degree_buckets = _degree_buckets(neighbors)
    all_nodes = np.arange(num_nodes, dtype=np.int64)
    random = np.random.default_rng(seed)
    sampled = np.empty(
        (2, positive_edges.size(1), negatives_per_positive), dtype=np.int64
    )

    def is_valid(anchor: int, candidate: int, selected: set[int]) -> bool:
        return (
            candidate != anchor
            and candidate not in selected
            and (min(anchor, candidate), max(anchor, candidate)) not in known_edges
        )

    def two_hop_candidates(source: int) -> set[int]:
        candidates: set[int] = set()
        for middle in neighbors[source]:
            candidates.update(neighbors[middle])
        candidates.difference_update(neighbors[source])
        candidates.discard(source)
        return candidates

    def degree_candidates(target: int) -> List[int]:
        target_bucket = int(math.log2(len(neighbors[target]) + 1))
        candidates: List[int] = []
        for distance in range(0, max(degree_buckets.keys(), default=0) + 1):
            for bucket in (target_bucket - distance, target_bucket + distance):
                if bucket in degree_buckets:
                    candidates.extend(degree_buckets[bucket])
            if len(candidates) >= negatives_per_positive * 2:
                break
        return candidates

    for query, (source_value, target_value) in enumerate(
        zip(*positive_edges.detach().cpu().tolist())
    ):
        source = int(source_value)
        target = int(target_value)
        anchor = source if corruption_direction == "target" else target
        true_corrupted_endpoint = target if corruption_direction == "target" else source
        selected: set[int] = set()
        candidates: List[int] = []
        if strategy in {"two_hop", "mixed"}:
            candidates.extend(two_hop_candidates(anchor))
        if strategy in {"degree_matched", "mixed"}:
            candidates.extend(degree_candidates(true_corrupted_endpoint))
        if strategy == "uniform":
            candidates.extend(all_nodes.tolist())
        random.shuffle(candidates)
        for candidate in candidates:
            candidate_int = int(candidate)
            if is_valid(anchor, candidate_int, selected):
                selected.add(candidate_int)
                if len(selected) == negatives_per_positive:
                    break

        attempts = 0
        while len(selected) < negatives_per_positive and attempts < max(1000, num_nodes):
            candidate_int = int(random.integers(0, num_nodes))
            if is_valid(anchor, candidate_int, selected):
                selected.add(candidate_int)
            attempts += 1

        if len(selected) < negatives_per_positive:
            start = int(random.integers(0, num_nodes))
            for offset in range(num_nodes):
                candidate_int = (start + offset) % num_nodes
                if is_valid(anchor, candidate_int, selected):
                    selected.add(candidate_int)
                    if len(selected) == negatives_per_positive:
                        break

        if len(selected) < negatives_per_positive:
            raise RuntimeError(
                f"Could not sample {negatives_per_positive} valid negatives for query {query}."
            )
        selected_values = np.asarray(sorted(selected), dtype=np.int64)
        if corruption_direction == "target":
            sampled[0, query, :] = source
            sampled[1, query, :] = selected_values
        else:
            sampled[0, query, :] = selected_values
            sampled[1, query, :] = target

    return torch.from_numpy(sampled)


def profile_callable(
    callable_fn: Callable[[], torch.Tensor],
    num_edges: int,
    device: torch.device,
    warmup: int = 3,
    repeats: int = 20,
) -> Dict[str, float | int | None]:
    if num_edges <= 0:
        raise ValueError("num_edges must be positive.")
    if warmup < 0 or repeats <= 0:
        raise ValueError("warmup must be non-negative and repeats must be positive.")
    for _ in range(warmup):
        warmup_output = callable_fn()
        del warmup_output
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        cuda_allocated_before = int(torch.cuda.memory_allocated(device))
        cuda_reserved_before = int(torch.cuda.memory_reserved(device))
        torch.cuda.reset_peak_memory_stats(device)
    else:
        cuda_allocated_before = None
        cuda_reserved_before = None
    process = None
    try:
        import psutil

        process = psutil.Process(os.getpid())
    except (ImportError, OSError):
        pass
    rss_before = int(process.memory_info().rss) if process is not None else None
    tracemalloc.start()
    durations: List[float] = []
    for _ in range(repeats):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        output = callable_fn()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        durations.append(time.perf_counter() - started)
        del output
    _, traced_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_after = int(process.memory_info().rss) if process is not None else None
    lifetime_peak_rss = None
    if process is not None:
        memory_info = process.memory_info()
        lifetime_peak_rss = getattr(memory_info, "peak_wset", None)
        if lifetime_peak_rss is not None:
            lifetime_peak_rss = int(lifetime_peak_rss)
    values = np.asarray(durations, dtype=np.float64)
    median_seconds = float(np.median(values))
    cuda_allocated_peak = (
        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
    )
    cuda_reserved_peak = (
        int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else None
    )
    return {
        "repeats": repeats,
        "edges": num_edges,
        "p50_seconds": median_seconds,
        "p95_seconds": float(np.quantile(values, 0.95)),
        "edges_per_second_p50": float(num_edges / max(median_seconds, 1e-12)),
        "peak_memory_bytes": cuda_allocated_peak,
        "cpu_rss_before_bytes": rss_before,
        "cpu_rss_after_bytes": rss_after,
        "cpu_rss_delta_bytes": (
            rss_after - rss_before if rss_before is not None and rss_after is not None else None
        ),
        "cpu_lifetime_peak_rss_bytes": lifetime_peak_rss,
        "python_tracemalloc_peak_bytes": int(traced_peak),
        "cuda_allocated_before_bytes": cuda_allocated_before,
        "cuda_allocated_peak_bytes": cuda_allocated_peak,
        "cuda_allocated_increment_bytes": (
            cuda_allocated_peak - cuda_allocated_before
            if cuda_allocated_peak is not None and cuda_allocated_before is not None
            else None
        ),
        "cuda_reserved_before_bytes": cuda_reserved_before,
        "cuda_reserved_peak_bytes": cuda_reserved_peak,
        "cuda_reserved_increment_bytes": (
            cuda_reserved_peak - cuda_reserved_before
            if cuda_reserved_peak is not None and cuda_reserved_before is not None
            else None
        ),
    }
