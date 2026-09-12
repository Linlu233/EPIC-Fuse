from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from scipy import sparse
from torch import nn


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.aslam import ASLAM, ASLAMSSMAttn, pairwise_compose
from train import build_neighbor_sets, compute_edge_heuristics, instantiate_model
from utils.eval_utils import evaluate_auc_ap
from utils.external_eval_utils import (
    endpoint_symmetry_summary,
    predict_logits,
    predict_symmetric_logits,
    profile_callable,
    ranking_metrics,
    reverse_edge_inputs,
)
from utils.nf_bot_iot_artifacts import (
    NFBoTIoTFixedArtifact,
    load_nf_bot_iot_fixed_artifact,
)
from utils.train_utils import resolve_device, seed_everything


EXPECTED_CORE_SHA256 = "8117927C0327D4E2E3191ED2366214ED2D771E7221BF4B7B1850DDB07E682153"
DATASET_NAME = "NF-BoT-IoT"
NEGATIVE_STRATEGY = "fixed_degree_port_protocol_hard"
CORRUPTION_DIRECTION = "target"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train and evaluate frozen-core ASLAM models on the fixed NF-BoT-IoT "
            "unseen-IP protocol with grouped hard negatives."
        )
    )
    parser.add_argument(
        "--protocol-dir",
        type=Path,
        default=Path("results/revision_2026/nf_bot_iot_static_protocol"),
    )
    parser.add_argument(
        "--hard-negative-dir",
        type=Path,
        default=Path("results/revision_2026/nf_bot_iot_hard_negatives"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/revision_2026/nf_bot_iot_model_suite"),
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("results/revision_2026/nf_bot_iot_model_checkpoints"),
    )
    parser.add_argument("--models", default="aslam,aslam_ssmattn")
    parser.add_argument("--seeds", default="2,3,4,5,6,7,8,9,10,11")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=401)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--wd", type=float, default=5e-4)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--hidden-channels", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--score-batch-size", type=int, default=65536)
    parser.add_argument("--ranking-query-batch", type=int, default=32)
    parser.add_argument("--binary-metric-negatives", type=int, default=1)
    parser.add_argument("--ks", default="10,50,100")
    parser.add_argument("--profile-edges", type=int, default=4096)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--max-ranking-queries", type=int, default=0)
    parser.add_argument("--timing-valid", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--expected-core-sha256", default=EXPECTED_CORE_SHA256)
    return parser


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_csv(value: str) -> tuple[str, ...]:
    values = tuple(item.strip() for item in value.split(",") if item.strip())
    if not values:
        raise ValueError("Expected at least one comma-separated value.")
    return values


def _parse_int_csv(value: str) -> tuple[int, ...]:
    values = tuple(int(item) for item in _parse_csv(value))
    if len(values) != len(set(values)):
        raise ValueError("Duplicate integer values are not allowed.")
    return values


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _tensor_sha256(*tensors: torch.Tensor) -> str:
    digest = hashlib.sha256()
    for tensor in tensors:
        value = tensor.detach().cpu().contiguous()
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest().upper()


def _signature_sha256(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest().upper()


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def _atomic_checkpoint(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(dict(payload), temporary)
    temporary.replace(path)


def _load_checkpoint(path: Path) -> dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _normalise_profile(profile: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(profile)
    if result.get("peak_memory_bytes") is None:
        candidates = (
            result.get("cpu_lifetime_peak_rss_bytes"),
            result.get("python_tracemalloc_peak_bytes"),
            0,
        )
        result["peak_memory_bytes"] = int(next(value for value in candidates if value is not None))
    return result


class SparseHeuristicEngine:
    def __init__(self, train_edge_index: torch.Tensor, num_nodes: int) -> None:
        edge_index = train_edge_index.detach().cpu().numpy().astype(np.int64, copy=False)
        adjacency = sparse.csr_matrix(
            (
                np.ones(edge_index.shape[1], dtype=np.float32),
                (edge_index[0], edge_index[1]),
            ),
            shape=(num_nodes, num_nodes),
            dtype=np.float32,
        )
        adjacency.sum_duplicates()
        adjacency.data.fill(1.0)
        adjacency.eliminate_zeros()
        self.adjacency = adjacency
        self.degrees = np.diff(adjacency.indptr).astype(np.float32)
        safe_degrees = np.maximum(self.degrees, 2.0)
        aa_weights = (1.0 / np.log(safe_degrees)).astype(np.float32)
        ra_weights = (1.0 / safe_degrees).astype(np.float32)
        self.aa_adjacency = adjacency.multiply(aa_weights.reshape(1, -1)).tocsr()
        self.ra_adjacency = adjacency.multiply(ra_weights.reshape(1, -1)).tocsr()

    def compute(self, edge_index: torch.Tensor, chunk_size: int = 131072) -> torch.Tensor:
        if edge_index.ndim != 2 or edge_index.size(0) != 2:
            raise ValueError("edge_index must have shape [2, E].")
        edge_array = edge_index.detach().cpu().numpy().astype(np.int64, copy=False)
        edge_count = edge_array.shape[1]
        if edge_count == 0:
            return torch.empty((0, 8), dtype=torch.float32)
        sources_all = edge_array[0]
        targets_all = edge_array[1]
        source_degrees_all = self.degrees[sources_all]
        target_degrees_all = self.degrees[targets_all]
        output = np.zeros((edge_count, 8), dtype=np.float32)
        output[:, 5] = source_degrees_all
        output[:, 6] = target_degrees_all
        active = np.flatnonzero(
            (source_degrees_all > 0.0) & (target_degrees_all > 0.0)
        )
        for start in range(0, active.size, chunk_size):
            indices = active[start : start + chunk_size]
            sources = sources_all[indices]
            targets = targets_all[indices]
            source_rows = self.adjacency[sources]
            target_rows = self.adjacency[targets]
            common = np.asarray(source_rows.multiply(target_rows).sum(axis=1)).reshape(-1)
            aa = np.asarray(
                source_rows.multiply(self.aa_adjacency[targets]).sum(axis=1)
            ).reshape(-1)
            ra = np.asarray(
                source_rows.multiply(self.ra_adjacency[targets]).sum(axis=1)
            ).reshape(-1)
            source_degrees = self.degrees[sources]
            target_degrees = self.degrees[targets]
            union = source_degrees + target_degrees - common
            jaccard = common / np.maximum(union, 1.0)
            preferential_attachment = source_degrees * target_degrees
            cosine = common / np.maximum(
                np.sqrt(np.maximum(source_degrees, 1.0) * np.maximum(target_degrees, 1.0)),
                1.0,
            )
            output[indices] = np.column_stack(
                (
                    common,
                    jaccard,
                    aa,
                    ra,
                    preferential_attachment,
                    source_degrees,
                    target_degrees,
                    cosine,
                )
            ).astype(np.float32, copy=False)
        return torch.from_numpy(output)


@dataclass(frozen=True)
class ModelCache:
    attr_repr: torch.Tensor
    struct_repr: torch.Tensor


@torch.no_grad()
def _encode_model_cache(
    model: nn.Module, x: torch.Tensor, graph_edge_index: torch.Tensor
) -> ModelCache:
    model.eval()
    if isinstance(model, ASLAMSSMAttn):
        attr_repr = model.attribute_encoder(x)
        base_struct_repr = model.base_structure_encoder(x, graph_edge_index)
        local_global_repr, multi_scale = model.local_global_encoder(x, graph_edge_index)
        scale_repr = model.selective_mixer(multi_scale)
        struct_repr = model.node_fusion(
            torch.cat((base_struct_repr, local_global_repr, scale_repr), dim=-1)
        ) + base_struct_repr
        return ModelCache(attr_repr=attr_repr, struct_repr=struct_repr)
    if type(model) is ASLAM:
        return ModelCache(
            attr_repr=model.attribute_encoder(x),
            struct_repr=model.structure_encoder(x, graph_edge_index),
        )
    raise TypeError(f"Unsupported cached model type: {type(model).__name__}")


def _score_cached(
    model: nn.Module,
    cache: ModelCache,
    edge_label_index: torch.Tensor,
    heuristics: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    attr_pair = torch.cat(
        (pairwise_compose(cache.attr_repr, edge_label_index), heuristics), dim=-1
    )
    struct_pair = torch.cat(
        (pairwise_compose(cache.struct_repr, edge_label_index), heuristics), dim=-1
    )
    attr_logits = model.attribute_scorer(attr_pair).view(-1)
    struct_logits = model.structure_scorer(struct_pair).view(-1)
    if type(model) is ASLAM:
        gate = torch.sigmoid(model.fusion_gate(torch.cat((attr_pair, struct_pair), dim=-1)))
        fused = gate * struct_pair[:, : gate.size(-1)] + (1.0 - gate) * attr_pair[
            :, : gate.size(-1)
        ]
        return attr_logits, struct_logits, model.fusion_scorer(fused).view(-1)
    if isinstance(model, ASLAMSSMAttn):
        base_gate = torch.sigmoid(
            model.base_fusion_gate(torch.cat((attr_pair, struct_pair), dim=-1))
        )
        base_fused = base_gate * struct_pair[:, : base_gate.size(-1)] + (
            1.0 - base_gate
        ) * attr_pair[:, : base_gate.size(-1)]
        base_logits = model.base_fusion_scorer(base_fused).view(-1)
        attention_logits, attention_pooled = model.pair_attention(
            cache.attr_repr + cache.struct_repr, edge_label_index, heuristics
        )
        expert_logits, pair_context, edge_alpha = model.ssm_pair_fusion(
            attr_repr=cache.attr_repr,
            struct_repr=cache.struct_repr,
            edge_label_index=edge_label_index,
            heuristics=heuristics,
            base_fused=base_fused,
        )
        fused_context = model.residual_fusion(
            torch.cat((base_fused, pair_context, attention_pooled), dim=-1)
        ) + base_fused
        fusion_logits = model.fusion_scorer(fused_context).view(-1)
        expert_mix = (attention_logits + expert_logits + fusion_logits) / 3.0
        fused_logits = (1.0 - edge_alpha) * base_logits + edge_alpha * expert_mix
        return attr_logits, struct_logits, fused_logits
    raise TypeError(f"Unsupported cached model type: {type(model).__name__}")


def _reverse_inputs(
    edge_index: torch.Tensor,
    heuristics: torch.Tensor,
    heuristic_mean: torch.Tensor,
    heuristic_std: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return reverse_edge_inputs(
        edge_index,
        heuristics,
        heuristic_mean=heuristic_mean,
        heuristic_std=heuristic_std,
    )


def _symmetric_training_outputs(
    model: nn.Module,
    x: torch.Tensor,
    graph_edge_index: torch.Tensor,
    edge_index: torch.Tensor,
    heuristics: torch.Tensor,
    heuristic_mean: torch.Tensor,
    heuristic_std: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    reverse_edges, reverse_heuristics = _reverse_inputs(
        edge_index, heuristics, heuristic_mean, heuristic_std
    )
    edge_count = edge_index.size(1)
    combined_outputs = model(
        x,
        graph_edge_index,
        torch.cat((edge_index, reverse_edges), dim=1),
        torch.cat((heuristics, reverse_heuristics), dim=0),
    )
    return tuple(
        (output[:edge_count] + output[edge_count:]) / 2.0
        for output in combined_outputs
    )


@torch.no_grad()
def _predict_cached_triplet(
    model: nn.Module,
    cache: ModelCache,
    edge_index: torch.Tensor,
    heuristics: torch.Tensor,
    heuristic_mean: torch.Tensor,
    heuristic_std: torch.Tensor,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    model.eval()
    device = cache.attr_repr.device
    forward_outputs: list[torch.Tensor] = []
    reverse_outputs: list[torch.Tensor] = []
    for start in range(0, edge_index.size(1), batch_size):
        stop = min(start + batch_size, edge_index.size(1))
        batch_edges = edge_index[:, start:stop].to(device)
        batch_heuristics = heuristics[start:stop].to(device)
        reverse_edges, reverse_heuristics = _reverse_inputs(
            batch_edges, batch_heuristics, heuristic_mean, heuristic_std
        )
        edge_count = batch_edges.size(1)
        _, _, combined = _score_cached(
            model,
            cache,
            torch.cat((batch_edges, reverse_edges), dim=1),
            torch.cat((batch_heuristics, reverse_heuristics), dim=0),
        )
        forward_outputs.append(combined[:edge_count].detach().cpu())
        reverse_outputs.append(combined[edge_count:].detach().cpu())
    forward = torch.cat(forward_outputs) if forward_outputs else torch.empty(0)
    reverse = torch.cat(reverse_outputs) if reverse_outputs else torch.empty(0)
    return forward, reverse, (forward + reverse) / 2.0


def _train_epoch(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    x: torch.Tensor,
    graph_edge_index: torch.Tensor,
    edge_index: torch.Tensor,
    labels: torch.Tensor,
    heuristics: torch.Tensor,
    heuristic_mean: torch.Tensor,
    heuristic_std: torch.Tensor,
    batch_size: int,
) -> float:
    model.train()
    criterion = nn.BCEWithLogitsLoss()
    permutation = torch.randperm(labels.numel(), device=labels.device)
    total_loss = 0.0
    total_edges = 0
    for start in range(0, labels.numel(), batch_size):
        indices = permutation[start : start + batch_size]
        batch_edges = edge_index[:, indices]
        batch_labels = labels[indices]
        batch_heuristics = heuristics[indices]
        optimizer.zero_grad()
        outputs = _symmetric_training_outputs(
            model,
            x,
            graph_edge_index,
            batch_edges,
            batch_heuristics,
            heuristic_mean,
            heuristic_std,
        )
        loss = sum(criterion(output, batch_labels) for output in outputs) / len(outputs)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.detach()) * batch_labels.numel()
        total_edges += batch_labels.numel()
    return total_loss / max(total_edges, 1)


@dataclass
class RankingAccumulator:
    ks: tuple[int, ...]
    queries: int = 0
    negatives_per_query: int | None = None
    reciprocal_rank_sum: float = 0.0
    rank_sum: float = 0.0
    tied_queries: int = 0
    hits: dict[int, int] | None = None

    def __post_init__(self) -> None:
        self.hits = {value: 0 for value in self.ks}

    def update(self, positive: torch.Tensor, negative: torch.Tensor) -> None:
        if positive.ndim != 1 or negative.ndim != 2:
            raise ValueError("Ranking scores must have shapes [P] and [P, K].")
        if positive.numel() != negative.size(0):
            raise ValueError("Ranking positive and negative query counts differ.")
        if not torch.isfinite(positive).all() or not torch.isfinite(negative).all():
            raise ValueError("Ranking scores must be finite.")
        if self.negatives_per_query is None:
            self.negatives_per_query = int(negative.size(1))
        elif self.negatives_per_query != int(negative.size(1)):
            raise ValueError("Ranking negative count changed between batches.")
        positive = positive.double().view(-1, 1)
        negative = negative.double()
        greater = (negative > positive).sum(dim=1).double()
        ties = (negative == positive).sum(dim=1).double()
        ranks = 1.0 + greater + 0.5 * ties
        self.queries += positive.size(0)
        self.reciprocal_rank_sum += float((1.0 / ranks).sum())
        self.rank_sum += float(ranks.sum())
        self.tied_queries += int((ties > 0).sum())
        assert self.hits is not None
        for value in self.ks:
            self.hits[value] += int((ranks <= value).sum())

    def result(self) -> dict[str, float | int | str]:
        if self.queries <= 0 or self.negatives_per_query is None:
            raise RuntimeError("No ranking queries were accumulated.")
        assert self.hits is not None
        result: dict[str, float | int | str] = {
            "MRR": self.reciprocal_rank_sum / self.queries,
            "mean_rank": self.rank_sum / self.queries,
            "num_queries": self.queries,
            "num_negatives_per_query": self.negatives_per_query,
            "tie_policy": "average rank: 1 + count(greater) + 0.5 * count(equal)",
            "queries_with_ties": self.tied_queries,
            "fraction_queries_with_ties": self.tied_queries / self.queries,
        }
        for value in self.ks:
            result[f"Hits@{value}"] = self.hits[value] / self.queries
        return result


@dataclass(frozen=True)
class PreparedSeed:
    artifact: NFBoTIoTFixedArtifact
    heuristic_engine: SparseHeuristicEngine
    train_edges: torch.Tensor
    train_labels: torch.Tensor
    train_heuristics: torch.Tensor
    validation_edges: torch.Tensor
    validation_labels: torch.Tensor
    validation_heuristics: torch.Tensor
    heuristic_mean: torch.Tensor
    heuristic_std: torch.Tensor
    split_hashes: dict[str, str]
    negative_metadata: dict[str, Any]


def _seed_metadata(hard_negative_dir: Path, seed: int) -> tuple[dict[str, str], dict[str, Any]]:
    manifest_path = hard_negative_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != "nf-bot-iot-hard-negatives-v1":
        raise RuntimeError("Unsupported hard-negative manifest schema.")
    entry = next(
        (item for item in manifest.get("seeds", []) if int(item["seed"]) == seed),
        None,
    )
    if entry is None:
        raise RuntimeError(f"Seed {seed} is absent from {manifest_path}.")
    split_hashes: dict[str, str] = {
        "graph_artifact": str(manifest["source_artifacts"]["graph"]["sha256"]).upper(),
        "source_split_artifact": str(entry["source_split"]["sha256"]).upper(),
        "hard_negative_artifact": str(entry["artifact"]["sha256"]).upper(),
    }
    for split_name, split_entry in entry["splits"].items():
        for name, value in split_entry["hashes"].items():
            split_hashes[f"{split_name}.{name}"] = str(value).upper()
    return split_hashes, {
        "negative_protocol": manifest["negative_protocol"],
        "seed_entry": entry,
        "manifest_sha256": _file_sha256(manifest_path),
    }


def _prepare_seed(args: argparse.Namespace, seed: int) -> PreparedSeed:
    artifact = load_nf_bot_iot_fixed_artifact(
        args.protocol_dir, args.hard_negative_dir, seed
    )
    engine = SparseHeuristicEngine(artifact.train_message_edge_index, artifact.num_nodes)
    train_edges, train_labels = artifact.splits["train"].binary_inputs(1)
    validation_edges, validation_labels = artifact.splits["validation"].binary_inputs(1)
    train_raw = engine.compute(train_edges)
    validation_raw = engine.compute(validation_edges)
    heuristic_mean = train_raw.mean(dim=0, keepdim=True)
    heuristic_std = train_raw.std(dim=0, keepdim=True).clamp_min_(1e-6)
    split_hashes, negative_metadata = _seed_metadata(args.hard_negative_dir, seed)
    return PreparedSeed(
        artifact=artifact,
        heuristic_engine=engine,
        train_edges=train_edges,
        train_labels=train_labels,
        train_heuristics=(train_raw - heuristic_mean) / heuristic_std,
        validation_edges=validation_edges,
        validation_labels=validation_labels,
        validation_heuristics=(validation_raw - heuristic_mean) / heuristic_std,
        heuristic_mean=heuristic_mean,
        heuristic_std=heuristic_std,
        split_hashes=split_hashes,
        negative_metadata=negative_metadata,
    )


def _execution_signature(
    args: argparse.Namespace,
    model_name: str,
    seed: int,
    split_hashes: Mapping[str, str],
    core_hash: str,
) -> dict[str, Any]:
    return {
        "dataset": DATASET_NAME,
        "model": model_name,
        "seed": seed,
        "core_model_sha256": core_hash,
        "split_hashes": dict(split_hashes),
        "epochs": args.epochs,
        "patience": args.patience,
        "lr": args.lr,
        "wd": args.wd,
        "dropout": args.dropout,
        "hidden_channels": args.hidden_channels,
        "num_layers": args.num_layers,
        "batch_size": args.batch_size,
        "endpoint_symmetry": "average logits for (u,v) and (v,u)",
        "message_passing": "training positive edges only",
    }


def _instantiate(args: argparse.Namespace, model_name: str, in_channels: int) -> nn.Module:
    model_args = SimpleNamespace(
        hidden_channels=args.hidden_channels,
        num_layers=args.num_layers,
        dropout=args.dropout,
    )
    return instantiate_model(model_args, model_name, in_channels, heuristic_dim=8)


def _train_model(
    args: argparse.Namespace,
    prepared: PreparedSeed,
    model_name: str,
    seed: int,
    device: torch.device,
    checkpoint_path: Path,
    core_hash: str,
) -> tuple[nn.Module, dict[str, Any]]:
    seed_everything(seed)
    artifact = prepared.artifact
    x = artifact.x.to(device)
    graph_edge_index = artifact.train_message_edge_index.to(device)
    train_edges = prepared.train_edges.to(device)
    train_labels = prepared.train_labels.to(device)
    train_heuristics = prepared.train_heuristics.to(device)
    model = _instantiate(args, model_name, artifact.num_features).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    best_auc = -math.inf
    best_validation: dict[str, float] | None = None
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []
    patience = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        loss = _train_epoch(
            model,
            optimizer,
            x,
            graph_edge_index,
            train_edges,
            train_labels,
            train_heuristics,
            prepared.heuristic_mean,
            prepared.heuristic_std,
            args.batch_size,
        )
        cache = _encode_model_cache(model, x, graph_edge_index)
        _, _, validation_logits = _predict_cached_triplet(
            model,
            cache,
            prepared.validation_edges,
            prepared.validation_heuristics,
            prepared.heuristic_mean,
            prepared.heuristic_std,
            args.score_batch_size,
        )
        validation = evaluate_auc_ap(validation_logits, prepared.validation_labels)
        history.append({"epoch": epoch, "loss": loss, "validation": validation})
        print(
            f"[{DATASET_NAME}][{model_name}][seed={seed}] epoch={epoch:03d} "
            f"loss={loss:.6f} val_auc={validation['AUC']:.6f} val_ap={validation['AP']:.6f}",
            flush=True,
        )
        if validation["AUC"] > best_auc:
            best_auc = validation["AUC"]
            best_validation = validation
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            patience = 0
        else:
            patience += 1
        del cache
        if patience >= args.patience:
            break
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_seconds = time.perf_counter() - started
    peak_memory = (
        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
    )
    if best_state is None or best_validation is None:
        raise RuntimeError("Training produced no validation-selected state.")
    model.load_state_dict(best_state)
    signature = _execution_signature(
        args, model_name, seed, prepared.split_hashes, core_hash
    )
    checkpoint = {
        "checkpoint_version": 1,
        "dataset": DATASET_NAME,
        "model": model_name,
        "seed": seed,
        "core_model_sha256": core_hash,
        "split_hashes": prepared.split_hashes,
        "execution_signature": signature,
        "execution_signature_sha256": _signature_sha256(signature),
        "model_args": {
            "in_channels": artifact.num_features,
            "hidden_channels": args.hidden_channels,
            "num_layers": args.num_layers,
            "heuristic_dim": 8,
            "dropout": args.dropout,
        },
        "heuristic_normalization": {
            "mean": prepared.heuristic_mean,
            "std": prepared.heuristic_std,
        },
        "best_epoch": best_epoch,
        "validation_metrics": best_validation,
        "history": history,
        "efficiency": {
            "parameters": int(sum(parameter.numel() for parameter in model.parameters())),
            "train_seconds": train_seconds,
            "peak_memory_bytes": peak_memory,
            "timing_valid": bool(args.timing_valid),
        },
        "model_state_dict": best_state,
    }
    _atomic_checkpoint(checkpoint_path, checkpoint)
    return model, checkpoint


def _resume_model(
    args: argparse.Namespace,
    prepared: PreparedSeed,
    model_name: str,
    seed: int,
    device: torch.device,
    checkpoint_path: Path,
    core_hash: str,
) -> tuple[nn.Module, dict[str, Any]]:
    checkpoint = _load_checkpoint(checkpoint_path)
    expected_signature = _execution_signature(
        args, model_name, seed, prepared.split_hashes, core_hash
    )
    if checkpoint.get("execution_signature") != expected_signature:
        raise RuntimeError(f"Checkpoint execution signature mismatch: {checkpoint_path}")
    if checkpoint.get("execution_signature_sha256") != _signature_sha256(expected_signature):
        raise RuntimeError(f"Checkpoint signature hash mismatch: {checkpoint_path}")
    model = _instantiate(args, model_name, prepared.artifact.num_features).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model, checkpoint


def _ranking_report(
    args: argparse.Namespace,
    prepared: PreparedSeed,
    model: nn.Module,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    artifact = prepared.artifact
    test_split = artifact.splits["test"]
    total_queries = test_split.positive_edge_index.size(1)
    query_limit = total_queries
    if args.max_ranking_queries > 0:
        query_limit = min(args.max_ranking_queries, total_queries)
    x = artifact.x.to(device)
    graph_edge_index = artifact.train_message_edge_index.to(device)
    cache = _encode_model_cache(model, x, graph_edge_index)
    ordered_accumulator = RankingAccumulator(_parse_int_csv(args.ks))
    symmetric_accumulator = RankingAccumulator(_parse_int_csv(args.ks))
    processed = 0
    fallback_counts: dict[int, int] = {}
    for positives, grouped_negatives, tiers in test_split.iter_ranking_batches(
        args.ranking_query_batch
    ):
        if processed >= query_limit:
            break
        keep = min(positives.size(1), query_limit - processed)
        positives = positives[:, :keep]
        grouped_negatives = grouped_negatives[:, :keep]
        tiers = tiers[:keep]
        negative_edges = grouped_negatives.permute(1, 2, 0).reshape(-1, 2).t().contiguous()
        positive_raw = prepared.heuristic_engine.compute(positives)
        negative_raw = prepared.heuristic_engine.compute(negative_edges)
        positive_heuristics = (
            positive_raw - prepared.heuristic_mean
        ) / prepared.heuristic_std
        negative_heuristics = (
            negative_raw - prepared.heuristic_mean
        ) / prepared.heuristic_std
        positive_ordered, _, positive_symmetric = _predict_cached_triplet(
            model,
            cache,
            positives,
            positive_heuristics,
            prepared.heuristic_mean,
            prepared.heuristic_std,
            args.score_batch_size,
        )
        negative_ordered, _, negative_symmetric = _predict_cached_triplet(
            model,
            cache,
            negative_edges,
            negative_heuristics,
            prepared.heuristic_mean,
            prepared.heuristic_std,
            args.score_batch_size,
        )
        negative_count = grouped_negatives.size(2)
        ordered_accumulator.update(
            positive_ordered, negative_ordered.reshape(keep, negative_count)
        )
        symmetric_accumulator.update(
            positive_symmetric, negative_symmetric.reshape(keep, negative_count)
        )
        unique_tiers, counts = torch.unique(tiers, return_counts=True)
        for tier, count in zip(unique_tiers.tolist(), counts.tolist()):
            fallback_counts[int(tier)] = fallback_counts.get(int(tier), 0) + int(count)
        processed += keep
        print(
            f"[{DATASET_NAME}] ranking queries {processed}/{query_limit}", flush=True
        )
    del cache
    return (
        {
            "ordered": ordered_accumulator.result(),
            "symmetric": symmetric_accumulator.result(),
        },
        {
            "queries_total": total_queries,
            "queries_evaluated": processed,
            "query_limit": args.max_ranking_queries,
            "fallback_tier_value_counts": {
                str(key): value for key, value in sorted(fallback_counts.items())
            },
            "provisional": processed != total_queries,
        },
    )


def _evaluate_model(
    args: argparse.Namespace,
    prepared: PreparedSeed,
    model: nn.Module,
    checkpoint: Mapping[str, Any],
    checkpoint_path: Path,
    model_name: str,
    seed: int,
    device: torch.device,
    core_hash: str,
) -> dict[str, Any]:
    artifact = prepared.artifact
    test_split = artifact.splits["test"]
    if args.binary_metric_negatives <= 0:
        raise ValueError("binary-metric-negatives must be positive.")
    test_edges, test_labels = test_split.binary_inputs(args.binary_metric_negatives)
    test_raw = prepared.heuristic_engine.compute(test_edges)
    test_heuristics = (test_raw - prepared.heuristic_mean) / prepared.heuristic_std
    x = artifact.x.to(device)
    graph_edge_index = artifact.train_message_edge_index.to(device)
    cache = _encode_model_cache(model, x, graph_edge_index)
    ordered_logits, reverse_logits, symmetric_logits = _predict_cached_triplet(
        model,
        cache,
        test_edges,
        test_heuristics,
        prepared.heuristic_mean,
        prepared.heuristic_std,
        args.score_batch_size,
    )
    del cache
    ordered_probabilities = torch.sigmoid(ordered_logits)
    reverse_probabilities = torch.sigmoid(reverse_logits)
    symmetric_probabilities = torch.sigmoid(symmetric_logits)
    ordered_metrics = evaluate_auc_ap(ordered_probabilities, test_labels)
    symmetric_metrics = evaluate_auc_ap(symmetric_probabilities, test_labels)
    ranking, ranking_diagnostics = _ranking_report(
        args, prepared, model, device
    )
    profile_count = min(args.profile_edges, test_edges.size(1))
    profile_edges = test_edges[:, :profile_count].to(device)
    profile_heuristics = test_heuristics[:profile_count].to(device)
    ordered_profile = _normalise_profile(
        profile_callable(
            lambda: predict_logits(
                model,
                x,
                graph_edge_index,
                profile_edges,
                profile_heuristics,
                args.score_batch_size,
            ),
            profile_count,
            device,
            warmup=args.warmup,
            repeats=args.repeats,
        )
    )
    symmetric_profile = _normalise_profile(
        profile_callable(
            lambda: predict_symmetric_logits(
                model,
                x,
                graph_edge_index,
                profile_edges,
                profile_heuristics,
                args.score_batch_size,
                heuristic_mean=prepared.heuristic_mean,
                heuristic_std=prepared.heuristic_std,
            ),
            profile_count,
            device,
            warmup=args.warmup,
            repeats=args.repeats,
        )
    )
    test_entry = prepared.negative_metadata["seed_entry"]["splits"]["test"]
    ranking_negatives = int(test_split.negatives_per_positive)
    report = {
        "protocol": {
            "checkpoint": str(checkpoint_path.resolve()),
            "dataset": DATASET_NAME,
            "model": model_name,
            "seed": seed,
            "device": str(device),
            "negative_strategy": NEGATIVE_STRATEGY,
            "corruption_direction": CORRUPTION_DIRECTION,
            "ranking_negatives": ranking_negatives,
            "ranking_ks": list(_parse_int_csv(args.ks)),
            "ranking_score_domain": "logits",
            "split_hashes": prepared.split_hashes,
            "core_model_sha256": core_hash,
            "message_passing_policy": "training positive edges only",
            "endpoint_symmetry": "average logits for (u,v) and (v,u)",
            "unseen_endpoint_unit": "IP address",
            "timing_valid": bool(args.timing_valid),
        },
        "integrity": {
            "message_passing_edge_index_sha256": _tensor_sha256(
                artifact.train_message_edge_index
            ),
            "full_graph_edge_index_sha256": _tensor_sha256(artifact.full_edge_index),
            "ranking_positive_queries_sha256": str(
                test_entry["hashes"]["oriented_positive_edge_index"]
            ).upper(),
            "ranking_grouped_negatives_sha256": str(
                test_entry["hashes"]["negative_target"]
            ).upper(),
            "hard_negative_manifest_sha256": prepared.negative_metadata[
                "manifest_sha256"
            ],
            "core_hash_matches_expected": core_hash == args.expected_core_sha256.upper(),
            "ranking_complete": not ranking_diagnostics["provisional"],
            "heuristic_engine": "sparse_csr_with_exact_zero_degree_shortcut",
            "zero_degree_shortcut_semantics": (
                "If either endpoint has zero degree in the training graph, CN, Jaccard, "
                "AA, RA, preferential attachment, and cosine are exactly zero; only the "
                "two endpoint-degree fields are populated."
            ),
        },
        "graph": {
            "nodes": artifact.num_nodes,
            "undirected_edges": int(artifact.full_edge_index.size(1) // 2),
            "training_undirected_edges": int(
                artifact.train_message_edge_index.size(1) // 2
            ),
            "features": artifact.num_features,
            "binary_test_candidates": int(test_edges.size(1)),
            "ranking_queries": int(ranking["symmetric"]["num_queries"]),
        },
        "ordered": ordered_metrics,
        "symmetric": symmetric_metrics,
        "endpoint_symmetry": {
            "logit_gap": endpoint_symmetry_summary(ordered_logits, reverse_logits),
            "probability_gap": endpoint_symmetry_summary(
                ordered_probabilities, reverse_probabilities
            ),
        },
        "ranking": ranking,
        "grouped_auc_ap": {
            "ordered": ordered_metrics,
            "symmetric": symmetric_metrics,
            "negative_to_positive_ratio": float(args.binary_metric_negatives),
            "positive_prevalence": float(1.0 / (1.0 + args.binary_metric_negatives)),
            "evaluated_negatives_per_query": args.binary_metric_negatives,
            "ranking_negatives_per_query": ranking_negatives,
            "note": (
                "AUC/AP use the first fixed hard negatives requested by "
                "--binary-metric-negatives; MRR/Hits use every grouped test negative."
            ),
        },
        "negative_sampling": {
            "protocol": prepared.negative_metadata["negative_protocol"],
            "test_manifest_entry": test_entry,
            "ranking_diagnostics": ranking_diagnostics,
        },
        "efficiency": {
            "parameters": int(sum(parameter.numel() for parameter in model.parameters())),
            "checkpoint_bytes": int(checkpoint_path.stat().st_size),
            "ordered_end_to_end_candidate_forward": ordered_profile,
            "symmetric_end_to_end_candidate_forward": symmetric_profile,
            "training": checkpoint["efficiency"],
            "timing_valid": bool(args.timing_valid),
            "note": (
                "Timing is valid only when --timing-valid is explicitly set after an idle, "
                "single-process GPU check. Ranking uses cached node representations, while "
                "the two reported candidate profiles include full node encoding."
            ),
        },
    }
    return report


def _valid_existing_report(
    path: Path,
    model_name: str,
    seed: int,
    core_hash: str,
    expected_split_hashes: Mapping[str, str],
) -> bool:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        protocol = payload["protocol"]
        integrity = payload["integrity"]
        return (
            protocol["dataset"] == DATASET_NAME
            and protocol["model"] == model_name
            and int(protocol["seed"]) == seed
            and protocol["core_model_sha256"] == core_hash
            and dict(protocol["split_hashes"]) == dict(expected_split_hashes)
            and integrity["ranking_grouped_negatives_sha256"]
            == expected_split_hashes["test.negative_target"]
            and bool(integrity["ranking_complete"])
        )
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return False


def _validate_args(args: argparse.Namespace) -> tuple[tuple[str, ...], tuple[int, ...]]:
    models = _parse_csv(args.models)
    unsupported = set(models) - {"aslam", "aslam_ssmattn"}
    if unsupported:
        raise ValueError(f"Unsupported models: {sorted(unsupported)}")
    seeds = _parse_int_csv(args.seeds)
    positive_names = (
        "epochs",
        "patience",
        "batch_size",
        "score_batch_size",
        "ranking_query_batch",
        "binary_metric_negatives",
        "profile_edges",
        "repeats",
    )
    for name in positive_names:
        if int(getattr(args, name)) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive.")
    if args.warmup < 0 or args.max_ranking_queries < 0:
        raise ValueError("warmup and max-ranking-queries must be non-negative.")
    if args.resume and args.overwrite:
        raise ValueError("--resume and --overwrite are mutually exclusive.")
    _parse_int_csv(args.ks)
    return models, seeds


def _self_check(args: argparse.Namespace) -> int:
    core_hash = _file_sha256(PROJECT_ROOT / "models" / "aslam.py")
    if core_hash != args.expected_core_sha256.upper():
        raise RuntimeError(f"Core hash mismatch: {core_hash}")
    seed_everything(7)
    x = torch.randn(6, 6)
    graph_edge_index = torch.tensor(
        [[0, 1, 1, 2, 2, 3, 3, 4, 4, 5], [1, 0, 2, 1, 3, 2, 4, 3, 5, 4]],
        dtype=torch.long,
    )
    candidate_edges = torch.tensor([[0, 1, 2, 5], [2, 4, 5, 0]], dtype=torch.long)
    engine = SparseHeuristicEngine(graph_edge_index, num_nodes=6)
    sparse_features = engine.compute(candidate_edges)
    reference_features = compute_edge_heuristics(
        build_neighbor_sets(graph_edge_index, 6), candidate_edges
    )
    if not torch.allclose(sparse_features, reference_features, atol=1e-6, rtol=1e-6):
        raise AssertionError("Sparse heuristic engine differs from the reference implementation.")
    isolated_edge_index = torch.tensor(
        [[0, 6, 1, 6], [6, 0, 2, 6]], dtype=torch.long
    )
    isolated_engine = SparseHeuristicEngine(graph_edge_index, num_nodes=7)
    isolated_sparse = isolated_engine.compute(isolated_edge_index)
    isolated_reference = compute_edge_heuristics(
        build_neighbor_sets(graph_edge_index, 7), isolated_edge_index
    )
    if not torch.equal(isolated_sparse, isolated_reference):
        maximum = float((isolated_sparse - isolated_reference).abs().max().item())
        raise AssertionError(f"Zero-degree heuristic fast path mismatch: max_abs={maximum}")
    mean = sparse_features.mean(dim=0, keepdim=True)
    std = sparse_features.std(dim=0, keepdim=True).clamp_min_(1e-6)
    heuristics = (sparse_features - mean) / std
    labels = torch.tensor([1.0, 0.0, 1.0, 0.0])
    model_args = argparse.Namespace(
        hidden_channels=8,
        num_layers=2,
        dropout=0.0,
    )
    for model_name in ("aslam", "aslam_ssmattn"):
        model = _instantiate(model_args, model_name, in_channels=6)
        model.eval()
        with torch.no_grad():
            direct_forward = model(x, graph_edge_index, candidate_edges, heuristics)[2]
            reverse_edges, reverse_heuristics = _reverse_inputs(
                candidate_edges, heuristics, mean, std
            )
            direct_reverse = model(x, graph_edge_index, reverse_edges, reverse_heuristics)[2]
            cache = _encode_model_cache(model, x, graph_edge_index)
            cached_forward, cached_reverse, cached_symmetric = _predict_cached_triplet(
                model,
                cache,
                candidate_edges,
                heuristics,
                mean,
                std,
                batch_size=2,
            )
        if not torch.allclose(cached_forward, direct_forward, atol=1e-6, rtol=1e-5):
            raise AssertionError(f"Cached forward mismatch for {model_name}.")
        if not torch.allclose(cached_reverse, direct_reverse, atol=1e-6, rtol=1e-5):
            raise AssertionError(f"Cached reverse mismatch for {model_name}.")
        expected_symmetric = (direct_forward + direct_reverse) / 2.0
        if not torch.allclose(cached_symmetric, expected_symmetric, atol=1e-6, rtol=1e-5):
            raise AssertionError(f"Cached symmetric mismatch for {model_name}.")
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        loss = _train_epoch(
            model,
            optimizer,
            x,
            graph_edge_index,
            candidate_edges,
            labels,
            heuristics,
            mean,
            std,
            batch_size=4,
        )
        if not math.isfinite(loss):
            raise AssertionError(f"Non-finite self-check loss for {model_name}.")
    positive = torch.tensor([0.8, 0.2, 0.5])
    negative = torch.tensor([[0.1, 0.3], [0.4, 0.1], [0.5, 0.2]])
    accumulator = RankingAccumulator((1, 2))
    accumulator.update(positive[:2], negative[:2])
    accumulator.update(positive[2:], negative[2:])
    streamed = accumulator.result()
    reference = ranking_metrics(positive, negative, (1, 2))
    for key in ("MRR", "mean_rank", "Hits@1", "Hits@2"):
        if not math.isclose(float(streamed[key]), float(reference[key]), rel_tol=1e-12):
            raise AssertionError(f"Ranking accumulator mismatch for {key}.")
    print("NF-BoT-IoT model-suite CPU self-check: PASS")
    return 0


def main() -> int:
    args = build_parser().parse_args()
    models, seeds = _validate_args(args)
    if args.self_check:
        return _self_check(args)
    core_path = PROJECT_ROOT / "models" / "aslam.py"
    core_hash = _file_sha256(core_path)
    if core_hash != args.expected_core_sha256.upper():
        raise RuntimeError(
            f"Frozen core hash mismatch: {core_hash} != {args.expected_core_sha256.upper()}"
        )
    tasks: list[dict[str, Any]] = []
    for seed in seeds:
        for model_name in models:
            report_path = args.output_dir / model_name / f"seed_{seed}" / "target_fixed_hard.json"
            checkpoint_path = args.checkpoint_dir / model_name / f"seed_{seed}.pt"
            tasks.append(
                {
                    "id": f"{model_name}:seed_{seed}:target_fixed_hard",
                    "model": model_name,
                    "seed": seed,
                    "report": str(report_path),
                    "checkpoint": str(checkpoint_path),
                    "state": "planned",
                    "returncode": None,
                }
            )
    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "core_model_sha256": core_hash,
                    "tasks": tasks,
                },
                indent=2,
            )
        )
        return 0
    status_path = args.output_dir / "suite_status.json"
    status: dict[str, Any] = {
        "version": 1,
        "started_at": _timestamp(),
        "updated_at": _timestamp(),
        "completed_at": None,
        "core_model_sha256": core_hash,
        "protocol_dir": str(args.protocol_dir.resolve()),
        "hard_negative_dir": str(args.hard_negative_dir.resolve()),
        "tasks": tasks,
    }
    _atomic_json(status_path, status)
    device = resolve_device(args.device)
    failures = 0
    for seed in seeds:
        seed_tasks = [task for task in tasks if int(task["seed"]) == seed]
        expected_split_hashes, _ = _seed_metadata(args.hard_negative_dir, seed)
        if all(
            Path(task["report"]).is_file()
            and Path(task["checkpoint"]).is_file()
            and args.resume
            and _valid_existing_report(
                Path(task["report"]),
                str(task["model"]),
                seed,
                core_hash,
                expected_split_hashes,
            )
            for task in seed_tasks
        ):
            for task in seed_tasks:
                task["state"] = "skipped_existing"
                task["finished_at"] = _timestamp()
            status["updated_at"] = _timestamp()
            _atomic_json(status_path, status)
            continue
        prepared = _prepare_seed(args, seed)
        for task in seed_tasks:
            model_name = str(task["model"])
            report_path = Path(task["report"])
            checkpoint_path = Path(task["checkpoint"])
            if report_path.exists() and args.resume:
                if not checkpoint_path.is_file() or not _valid_existing_report(
                    report_path,
                    model_name,
                    seed,
                    core_hash,
                    expected_split_hashes,
                ):
                    raise RuntimeError(f"Existing report failed resume validation: {report_path}")
                task["state"] = "skipped_existing"
                task["finished_at"] = _timestamp()
                status["updated_at"] = _timestamp()
                _atomic_json(status_path, status)
                continue
            if (report_path.exists() or checkpoint_path.exists()) and not (
                args.resume or args.overwrite
            ):
                raise FileExistsError(
                    f"Task artifacts already exist for {task['id']}; use --resume or --overwrite."
                )
            task["state"] = "running"
            task["started_at"] = _timestamp()
            status["updated_at"] = _timestamp()
            _atomic_json(status_path, status)
            try:
                if checkpoint_path.exists() and args.resume:
                    model, checkpoint = _resume_model(
                        args,
                        prepared,
                        model_name,
                        seed,
                        device,
                        checkpoint_path,
                        core_hash,
                    )
                    task["resumed_from_checkpoint"] = True
                else:
                    model, checkpoint = _train_model(
                        args,
                        prepared,
                        model_name,
                        seed,
                        device,
                        checkpoint_path,
                        core_hash,
                    )
                    task["resumed_from_checkpoint"] = False
                report = _evaluate_model(
                    args,
                    prepared,
                    model,
                    checkpoint,
                    checkpoint_path,
                    model_name,
                    seed,
                    device,
                    core_hash,
                )
                _atomic_json(report_path, report)
                task["state"] = "completed"
                task["returncode"] = 0
            except Exception as exc:
                traceback.print_exc()
                task["state"] = "failed"
                task["returncode"] = 1
                task["error"] = f"{type(exc).__name__}: {exc}"
                failures += 1
            task["finished_at"] = _timestamp()
            status["updated_at"] = _timestamp()
            _atomic_json(status_path, status)
            if task["state"] == "failed":
                if args.fail_fast:
                    status["completed_at"] = _timestamp()
                    status["failures"] = failures
                    _atomic_json(status_path, status)
                    return 1
                continue
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        del prepared
    status["completed_at"] = _timestamp()
    status["updated_at"] = status["completed_at"]
    status["failures"] = failures
    _atomic_json(status_path, status)
    print(f"Suite status: {status_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
