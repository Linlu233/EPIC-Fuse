from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Sequence

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from train import (
    build_neighbor_sets,
    compute_edge_heuristics,
    create_link_splits,
    instantiate_model,
    tensor_fingerprint,
)
from utils.data_utils import load_data
from utils.eval_utils import evaluate_auc_ap
from utils.external_eval_utils import (
    CachedASLAMScorer,
    endpoint_symmetry_summary,
    flatten_grouped_edges,
    grouped_binary_inputs,
    grouped_negative_diagnostics,
    predict_logits,
    predict_probabilities,
    predict_symmetric_logits,
    predict_symmetric_probabilities,
    profile_callable,
    ranking_metrics,
    reshape_grouped_scores,
    reverse_edge_inputs,
    sample_grouped_negatives,
)
from utils.train_utils import resolve_device, seed_everything


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run symmetry, ranking, hard-negative, and efficiency evaluation externally."
    )
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--ranking-negatives", type=int, default=100)
    parser.add_argument(
        "--negative-strategy",
        choices=["uniform", "two_hop", "degree_matched", "mixed"],
        default="mixed",
    )
    parser.add_argument(
        "--corruption-direction",
        choices=["target", "source"],
        default="target",
        help="Corrupt the target or source endpoint for each grouped ranking query.",
    )
    parser.add_argument("--ks", default="10,50,100")
    parser.add_argument("--profile-edges", type=int, default=4096)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument(
        "--scoring-mode",
        choices=["cached", "uncached"],
        default="cached",
        help="Cache candidate-independent node representations or use the legacy path.",
    )
    parser.add_argument(
        "--cache-parity-edges",
        type=int,
        default=256,
        help="Candidate count used to verify cached logits against the uncached scorer.",
    )
    parser.add_argument("--cache-parity-atol", type=float, default=1e-5)
    parser.add_argument("--cache-parity-rtol", type=float, default=1e-5)
    parser.add_argument(
        "--profile-mode",
        choices=["none", "cached", "uncached"],
        default="none",
        help="Timing is disabled by default and must be rerun on an idle GPU.",
    )
    parser.add_argument(
        "--timing-valid",
        action="store_true",
        help="Mark timing as publication-eligible only for an isolated idle-GPU run.",
    )
    parser.add_argument(
        "--allow-missing-provenance",
        action="store_true",
        help="Allow legacy checkpoints without split/core-model hashes; mismatches still fail.",
    )
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def _load_checkpoint(path: Path) -> Dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _parity_summary(
    uncached: torch.Tensor,
    cached: torch.Tensor,
    *,
    atol: float,
    rtol: float,
) -> Dict[str, Any]:
    differences = (uncached.double() - cached.double()).abs()
    max_abs = float(differences.max()) if differences.numel() else 0.0
    allclose_passed = bool(torch.allclose(uncached, cached, atol=atol, rtol=rtol))
    passed = allclose_passed and max_abs <= atol
    return {
        "passed": passed,
        "criterion": "allclose_and_max_abs_lte_atol",
        "allclose_passed": allclose_passed,
        "atol": float(atol),
        "rtol": float(rtol),
        "max_abs": max_abs,
        "mean_abs": float(differences.mean()) if differences.numel() else 0.0,
        "exact_fraction": (
            float((uncached == cached).double().mean()) if differences.numel() else 1.0
        ),
    }


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _tensor_sha256(*tensors: torch.Tensor) -> str:
    digest = hashlib.sha256()
    for tensor in tensors:
        cpu_tensor = tensor.detach().cpu().contiguous()
        digest.update(str(cpu_tensor.dtype).encode("ascii"))
        digest.update(str(tuple(cpu_tensor.shape)).encode("ascii"))
        digest.update(cpu_tensor.numpy().tobytes())
    return digest.hexdigest().upper()


def _checkpoint_normalization(
    checkpoint: Dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor]:
    stored = checkpoint["heuristic_normalization"]
    mean = torch.as_tensor(stored["mean"], dtype=torch.float32).detach().cpu()
    std = torch.as_tensor(stored["std"], dtype=torch.float32).detach().cpu().clamp_min_(1e-6)
    return mean, std


def _normalise(
    tensors: Sequence[torch.Tensor], mean: torch.Tensor, std: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    return tuple((tensor - mean) / std for tensor in tensors)


def _metric_pair(probabilities: torch.Tensor, labels: torch.Tensor) -> Dict[str, float]:
    return evaluate_auc_ap(probabilities, labels)


def _parse_ks(value: str) -> tuple[int, ...]:
    values = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not values:
        raise ValueError("At least one ranking K is required.")
    return values


def _require_provenance(
    value: Any, name: str, allow_missing: bool
) -> Any:
    if value:
        return value
    if allow_missing:
        return value
    raise RuntimeError(
        f"Checkpoint does not contain {name}; rerun with --allow-missing-provenance "
        "only for explicitly documented legacy evaluation."
    )


def main() -> int:
    args = _parse_args()
    if args.cache_parity_edges <= 0:
        raise ValueError("--cache-parity-edges must be positive.")
    if args.timing_valid and args.profile_mode == "none":
        raise ValueError("--timing-valid requires --profile-mode cached or uncached.")
    checkpoint_path = args.checkpoint.resolve()
    device = resolve_device(args.device)
    checkpoint = _load_checkpoint(checkpoint_path)
    core_model_path = PROJECT_ROOT / "models" / "aslam.py"
    current_core_model_hash = _file_sha256(core_model_path)
    checkpoint_core_model_hash = _require_provenance(
        checkpoint.get("core_model_sha256"),
        "core_model_sha256",
        args.allow_missing_provenance,
    )
    if checkpoint_core_model_hash and checkpoint_core_model_hash != current_core_model_hash:
        raise RuntimeError("The core model file differs from the version used by this checkpoint.")

    training_args = checkpoint["training_args"]
    dataset_name = checkpoint["dataset"]
    run_seed = int(checkpoint["seed"])
    model_name = checkpoint["model"]
    model_args = SimpleNamespace(**checkpoint["model_args"])
    model_state_dict = checkpoint.pop("model_state_dict")
    heuristic_mean, heuristic_std = _checkpoint_normalization(checkpoint)
    seed_everything(run_seed)

    data = load_data(
        dataset_name,
        root=training_args.get("root", "datasets"),
        normalize_features=bool(training_args.get("normalize_features", False)),
    )
    splits = create_link_splits(
        data=data,
        val_ratio=float(training_args.get("val_ratio", 0.05)),
        test_ratio=float(training_args.get("test_ratio", 0.10)),
        neg_sampling_ratio=float(training_args.get("neg_sampling_ratio", 1.0)),
        seed=run_seed,
    )
    split_hashes = {
        "train": tensor_fingerprint(
            splits.train_data.edge_label_index, splits.train_data.edge_label
        ),
        "val": tensor_fingerprint(splits.val_data.edge_label_index, splits.val_data.edge_label),
        "test": tensor_fingerprint(splits.test_data.edge_label_index, splits.test_data.edge_label),
    }
    expected_split_hashes = _require_provenance(
        checkpoint.get("split_hashes"),
        "split_hashes",
        args.allow_missing_provenance,
    )
    if expected_split_hashes and split_hashes != expected_split_hashes:
        raise RuntimeError(
            "Reconstructed split hashes differ from the checkpoint; external evaluation would "
            "not be paired with the training run."
        )

    neighbors = build_neighbor_sets(splits.train_data.edge_index, num_nodes=data.num_nodes)
    raw_train = compute_edge_heuristics(neighbors, splits.train_data.edge_label_index)
    raw_val = compute_edge_heuristics(neighbors, splits.val_data.edge_label_index)
    raw_test = compute_edge_heuristics(neighbors, splits.test_data.edge_label_index)
    train_heuristics, val_heuristics, test_heuristics = _normalise(
        (raw_train, raw_val, raw_test), heuristic_mean, heuristic_std
    )
    del train_heuristics, val_heuristics

    model = instantiate_model(
        model_args,
        model_name,
        in_channels=int(data.num_features),
        heuristic_dim=int(test_heuristics.size(1)),
    ).to(device)
    model.load_state_dict(model_state_dict, strict=True)
    del model_state_dict
    model.eval()

    graph_edge_index = splits.train_data.edge_index.to(device)
    x = data.x.to(device)
    test_edges = splits.test_data.edge_label_index
    test_labels = splits.test_data.edge_label.float()
    test_edges_device = test_edges.to(device)
    test_heuristics_device = test_heuristics.to(device)
    heuristic_mean_device = heuristic_mean.to(device)
    heuristic_std_device = heuristic_std.to(device)

    cached_scorer = None
    if args.scoring_mode == "cached" or args.profile_mode == "cached":
        cached_scorer = CachedASLAMScorer(model, x, graph_edge_index)

    def score_edges(
        edge_index: torch.Tensor,
        heuristics: torch.Tensor,
        scoring_mode: str,
    ) -> torch.Tensor:
        if scoring_mode == "cached":
            if cached_scorer is None:
                raise RuntimeError("Cached scoring was requested without a cached scorer.")
            return cached_scorer.predict_logits(edge_index, heuristics, args.batch_size)
        return predict_logits(
            model,
            x,
            graph_edge_index,
            edge_index,
            heuristics,
            args.batch_size,
        )

    def score_symmetric_edges(
        edge_index: torch.Tensor,
        heuristics: torch.Tensor,
        scoring_mode: str,
    ) -> torch.Tensor:
        forward_logits = score_edges(edge_index, heuristics, scoring_mode)
        reversed_edge_index, reversed_edge_heuristics = reverse_edge_inputs(
            edge_index,
            heuristics,
            heuristic_mean=heuristic_mean_device,
            heuristic_std=heuristic_std_device,
        )
        reverse_logits_local = score_edges(
            reversed_edge_index, reversed_edge_heuristics, scoring_mode
        )
        return (forward_logits + reverse_logits_local) / 2.0

    cache_equivalence: Dict[str, Any] = {
        "required": cached_scorer is not None,
        "status": "not_applicable",
    }
    if cached_scorer is not None:
        parity_count = min(args.cache_parity_edges, test_edges.size(1))
        if parity_count <= 0:
            raise RuntimeError("The test split contains no candidates for cache parity.")
        parity_edges = test_edges_device[:, :parity_count]
        parity_heuristics = test_heuristics_device[:parity_count]
        parity_reversed_edges, parity_reversed_heuristics = reverse_edge_inputs(
            parity_edges,
            parity_heuristics,
            heuristic_mean=heuristic_mean_device,
            heuristic_std=heuristic_std_device,
        )
        uncached_forward = score_edges(parity_edges, parity_heuristics, "uncached")
        cached_forward = score_edges(parity_edges, parity_heuristics, "cached")
        uncached_reverse = score_edges(
            parity_reversed_edges, parity_reversed_heuristics, "uncached"
        )
        cached_reverse = score_edges(
            parity_reversed_edges, parity_reversed_heuristics, "cached"
        )
        forward_parity = _parity_summary(
            uncached_forward,
            cached_forward,
            atol=args.cache_parity_atol,
            rtol=args.cache_parity_rtol,
        )
        reverse_parity = _parity_summary(
            uncached_reverse,
            cached_reverse,
            atol=args.cache_parity_atol,
            rtol=args.cache_parity_rtol,
        )
        symmetric_parity = _parity_summary(
            (uncached_forward + uncached_reverse) / 2.0,
            (cached_forward + cached_reverse) / 2.0,
            atol=args.cache_parity_atol,
            rtol=args.cache_parity_rtol,
        )
        parity_passed = bool(
            forward_parity["passed"]
            and reverse_parity["passed"]
            and symmetric_parity["passed"]
        )
        cache_equivalence = {
            "required": True,
            "status": "pass" if parity_passed else "fail",
            "candidates": parity_count,
            "candidate_inputs_sha256": _tensor_sha256(
                parity_edges.detach().cpu(), parity_heuristics.detach().cpu()
            ),
            "forward_logits": forward_parity,
            "reverse_logits": reverse_parity,
            "symmetric_logits": symmetric_parity,
            "cached_scorer": cached_scorer.metadata,
        }
        if not parity_passed:
            raise RuntimeError(
                "Cached scoring failed the forward/reverse/symmetric logit parity gate: "
                f"{cache_equivalence}"
            )

    ordered_profile = None
    symmetric_profile = None
    profile_count = 0
    if args.profile_mode != "none":
        profile_count = min(args.profile_edges, test_edges.size(1))
        if profile_count <= 0:
            raise RuntimeError("The test split contains no candidates to profile.")
        profile_edges = test_edges_device[:, :profile_count]
        profile_heuristics = test_heuristics_device[:profile_count]
        ordered_profile = profile_callable(
            lambda: torch.sigmoid(
                score_edges(profile_edges, profile_heuristics, args.profile_mode)
            ),
            profile_count,
            device,
            warmup=args.warmup,
            repeats=args.repeats,
        )
        symmetric_profile = profile_callable(
            lambda: torch.sigmoid(
                score_symmetric_edges(
                    profile_edges, profile_heuristics, args.profile_mode
                )
            ),
            profile_count,
            device,
            warmup=args.warmup,
            repeats=args.repeats,
        )

    ordered_logits = score_edges(
        test_edges_device, test_heuristics_device, args.scoring_mode
    )
    reversed_edges, reversed_heuristics = reverse_edge_inputs(
        test_edges_device,
        test_heuristics_device,
        heuristic_mean=heuristic_mean_device,
        heuristic_std=heuristic_std_device,
    )
    reverse_logits = score_edges(
        reversed_edges, reversed_heuristics, args.scoring_mode
    )
    symmetric_logits = (ordered_logits + reverse_logits) / 2.0
    ordered_probabilities = torch.sigmoid(ordered_logits)
    reverse_probabilities = torch.sigmoid(reverse_logits)
    symmetric_probabilities = torch.sigmoid(symmetric_logits)
    positive_mask = test_labels > 0.5
    positive_edges = test_edges[:, positive_mask]
    positive_heuristics = test_heuristics[positive_mask]
    negative_edges = sample_grouped_negatives(
        positive_edges=positive_edges,
        train_edge_index=splits.train_data.edge_index,
        full_edge_index=data.edge_index,
        num_nodes=int(data.num_nodes),
        negatives_per_positive=args.ranking_negatives,
        strategy=args.negative_strategy,
        seed=run_seed + 1000003,
        corruption_direction=args.corruption_direction,
    )
    sampling_diagnostics = grouped_negative_diagnostics(
        grouped_edges=negative_edges,
        positive_edges=positive_edges,
        full_edge_index=data.edge_index,
        num_nodes=int(data.num_nodes),
        corruption_direction=args.corruption_direction,
    )
    if not sampling_diagnostics["valid"]:
        raise RuntimeError(f"Invalid grouped negatives: {sampling_diagnostics}")
    flat_negative_edges_cpu = flatten_grouped_edges(negative_edges)
    flat_negative_edges = flat_negative_edges_cpu.to(device)
    raw_negative_heuristics = compute_edge_heuristics(neighbors, flat_negative_edges.cpu())
    negative_heuristics = _normalise(
        (raw_negative_heuristics,), heuristic_mean, heuristic_std
    )[0]
    negative_heuristics = negative_heuristics.to(device)
    negative_ordered = reshape_grouped_scores(
        score_edges(flat_negative_edges, negative_heuristics, args.scoring_mode),
        positive_edges.size(1),
        args.ranking_negatives,
    )
    negative_symmetric = reshape_grouped_scores(
        score_symmetric_edges(
            flat_negative_edges,
            negative_heuristics,
            args.scoring_mode,
        ),
        positive_edges.size(1),
        args.ranking_negatives,
    )
    positive_ordered = ordered_logits[positive_mask]
    positive_symmetric = symmetric_logits[positive_mask]
    ordered_grouped_scores, grouped_labels = grouped_binary_inputs(
        positive_ordered, negative_ordered
    )
    symmetric_grouped_scores, symmetric_grouped_labels = grouped_binary_inputs(
        positive_symmetric, negative_symmetric
    )
    ranking_ks = _parse_ks(args.ks)

    del checkpoint

    report = {
        "protocol": {
            "checkpoint": str(checkpoint_path),
            "dataset": dataset_name,
            "model": model_name,
            "seed": run_seed,
            "device": str(device),
            "negative_strategy": args.negative_strategy,
            "corruption_direction": args.corruption_direction,
            "ranking_negatives": args.ranking_negatives,
            "ranking_ks": ranking_ks,
            "ranking_score_domain": "logits",
            "scoring_mode": args.scoring_mode,
            "profile_mode": args.profile_mode,
            "split_hashes": split_hashes,
            "core_model_sha256": current_core_model_hash,
            "allow_missing_provenance": bool(args.allow_missing_provenance),
        },
        "integrity": {
            "message_passing_edge_index_sha256": _tensor_sha256(
                splits.train_data.edge_index
            ),
            "full_graph_edge_index_sha256": _tensor_sha256(data.edge_index),
            "ranking_positive_queries_sha256": _tensor_sha256(positive_edges),
            "ranking_grouped_negatives_sha256": _tensor_sha256(negative_edges),
            "cache_equivalence": cache_equivalence,
        },
        "graph": {
            "nodes": int(data.num_nodes),
            "undirected_edges": int(data.edge_index.size(1) // 2),
            "features": int(data.num_features),
            "test_candidates": int(test_edges.size(1)),
            "ranking_queries": int(positive_edges.size(1)),
        },
        "ordered": _metric_pair(ordered_probabilities, test_labels),
        "symmetric": _metric_pair(symmetric_probabilities, test_labels),
        "endpoint_symmetry": {
            "logit_gap": endpoint_symmetry_summary(ordered_logits, reverse_logits),
            "probability_gap": endpoint_symmetry_summary(
                ordered_probabilities, reverse_probabilities
            ),
        },
        "ranking": {
            "ordered": ranking_metrics(positive_ordered, negative_ordered, ranking_ks),
            "symmetric": ranking_metrics(positive_symmetric, negative_symmetric, ranking_ks),
        },
        "grouped_auc_ap": {
            "ordered": _metric_pair(ordered_grouped_scores, grouped_labels),
            "symmetric": _metric_pair(
                symmetric_grouped_scores, symmetric_grouped_labels
            ),
            "negative_to_positive_ratio": float(args.ranking_negatives),
            "positive_prevalence": float(1.0 / (1.0 + args.ranking_negatives)),
            "note": (
                "AUC and AP use the same grouped negatives as ranking. AP depends on the "
                "reported class ratio; do not compare it with 1:1 AP without matching the ratio."
            ),
        },
        "negative_sampling": sampling_diagnostics,
        "efficiency": {
            "parameters": int(sum(parameter.numel() for parameter in model.parameters())),
            "checkpoint_bytes": int(checkpoint_path.stat().st_size),
            "profile_mode": args.profile_mode,
            "profile_scope": (
                "none"
                if args.profile_mode == "none"
                else (
                    "cached_edge_scoring_with_precomputed_node_representations"
                    if args.profile_mode == "cached"
                    else "end_to_end_node_encoding_and_edge_scoring"
                )
            ),
            "timing_valid": bool(args.timing_valid),
            "profile_candidates": profile_count,
            "ordered_candidate_forward": ordered_profile,
            "symmetric_candidate_forward": symmetric_profile,
            "note": (
                "Cached scoring metrics are admissible only after the recorded logit-parity gate. "
                "Timing is publication-eligible only when timing_valid=true and profile scopes "
                "match across compared models. Cached timing excludes node-representation "
                "construction; uncached timing includes node encoding and edge scoring."
            ),
        },
    }
    output_path = args.output or checkpoint_path.with_suffix(".external_eval.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved external evaluation to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
