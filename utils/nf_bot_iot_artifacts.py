from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import torch


SPLIT_NAMES = ("train", "validation", "test")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as loaded:
        return {key: loaded[key] for key in loaded.files}


def _directed_edges(edge_index: np.ndarray) -> torch.Tensor:
    forward = torch.from_numpy(edge_index.astype(np.int64, copy=False))
    return torch.cat((forward, forward.flip(0)), dim=1).contiguous()


def _canonical_keys(edge_index: np.ndarray, num_nodes: int) -> np.ndarray:
    left = np.minimum(edge_index[0], edge_index[1]).astype(np.int64, copy=False)
    right = np.maximum(edge_index[0], edge_index[1]).astype(np.int64, copy=False)
    return left * np.int64(num_nodes) + right


@dataclass(frozen=True)
class FixedSplit:
    positive_edge_index: torch.Tensor
    negative_target: torch.Tensor
    fallback_tier: torch.Tensor

    @property
    def negatives_per_positive(self) -> int:
        return int(self.negative_target.size(1))

    def binary_inputs(
        self, negatives_per_positive: int = 1
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if negatives_per_positive <= 0:
            raise ValueError("negatives_per_positive must be positive.")
        if negatives_per_positive > self.negatives_per_positive:
            raise ValueError(
                f"Requested {negatives_per_positive} negatives, artifact contains "
                f"{self.negatives_per_positive}."
            )
        selected_targets = self.negative_target[:, :negatives_per_positive]
        negative_sources = self.positive_edge_index[0].view(-1, 1).expand_as(
            selected_targets
        )
        negative_edges = torch.stack(
            (negative_sources, selected_targets), dim=0
        ).reshape(2, -1)
        edge_index = torch.cat((self.positive_edge_index, negative_edges), dim=1)
        labels = torch.cat(
            (
                torch.ones(self.positive_edge_index.size(1), dtype=torch.float32),
                torch.zeros(negative_edges.size(1), dtype=torch.float32),
            )
        )
        return edge_index.contiguous(), labels

    def iter_ranking_batches(
        self, batch_queries: int
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        if batch_queries <= 0:
            raise ValueError("batch_queries must be positive.")
        for start in range(0, self.positive_edge_index.size(1), batch_queries):
            stop = min(start + batch_queries, self.positive_edge_index.size(1))
            positives = self.positive_edge_index[:, start:stop]
            targets = self.negative_target[start:stop]
            sources = positives[0].view(-1, 1).expand_as(targets)
            grouped_negatives = torch.stack((sources, targets), dim=0)
            tiers = self.fallback_tier[start:stop]
            yield positives, grouped_negatives, tiers


@dataclass(frozen=True)
class NFBoTIoTFixedArtifact:
    seed: int
    x: torch.Tensor
    full_edge_index: torch.Tensor
    train_message_edge_index: torch.Tensor
    splits: dict[str, FixedSplit]
    metadata: dict[str, object]

    @property
    def num_nodes(self) -> int:
        return int(self.x.size(0))

    @property
    def num_features(self) -> int:
        return int(self.x.size(1))


def load_nf_bot_iot_fixed_artifact(
    protocol_dir: str | Path,
    hard_negative_dir: str | Path,
    seed: int,
) -> NFBoTIoTFixedArtifact:
    protocol_root = Path(protocol_dir)
    hard_root = Path(hard_negative_dir)
    graph_path = protocol_root / "graph.npz"
    split_path = protocol_root / f"split_seed_{seed}.npz"
    hard_path = hard_root / f"hard_negatives_seed_{seed}.npz"
    hard_manifest_path = hard_root / "manifest.json"
    for path in (graph_path, split_path, hard_path, hard_manifest_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    manifest = json.loads(hard_manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != "nf-bot-iot-hard-negatives-v1":
        raise RuntimeError("Unsupported NF-BoT-IoT hard-negative schema.")
    seed_entry = next(
        (entry for entry in manifest.get("seeds", []) if int(entry["seed"]) == seed),
        None,
    )
    if seed_entry is None:
        raise RuntimeError(f"Seed {seed} is absent from {hard_manifest_path}.")
    expected_hashes = {
        graph_path: manifest["source_artifacts"]["graph"]["sha256"],
        split_path: seed_entry["source_split"]["sha256"],
        hard_path: seed_entry["artifact"]["sha256"],
    }
    for path, expected in expected_hashes.items():
        actual = _file_sha256(path)
        if actual != str(expected).upper():
            raise RuntimeError(f"Artifact hash mismatch for {path}: {actual} != {expected}")

    graph = _load_npz(graph_path)
    split = _load_npz(split_path)
    hard = _load_npz(hard_path)
    num_nodes = int(graph["node_features"].shape[0])
    full_positive_edges = graph["full_positive_edge_index"].astype(
        np.int64, copy=False
    )
    train_positive_edges = split["train_positive_edge_index"].astype(
        np.int64, copy=False
    )
    fixed_splits: dict[str, FixedSplit] = {}
    for split_name in SPLIT_NAMES:
        positive_key = f"{split_name}_oriented_positive_edge_index"
        negative_key = f"{split_name}_negative_target"
        tier_key = f"{split_name}_fallback_tier"
        if not all(key in hard for key in (positive_key, negative_key, tier_key)):
            raise RuntimeError(f"Incomplete {split_name} arrays in {hard_path}.")
        positive = hard[positive_key].astype(np.int64, copy=False)
        negative_target = hard[negative_key].astype(np.int64, copy=False)
        fallback_tier = hard[tier_key].astype(np.uint8, copy=False)
        if positive.ndim != 2 or positive.shape[0] != 2:
            raise RuntimeError(f"Invalid {split_name} positive edge shape.")
        if negative_target.ndim != 2 or negative_target.shape != fallback_tier.shape:
            raise RuntimeError(f"Invalid {split_name} negative/tier shapes.")
        if negative_target.shape[0] != positive.shape[1]:
            raise RuntimeError(f"Mismatched {split_name} query counts.")
        original_keys = np.sort(
            _canonical_keys(split[f"{split_name}_positive_edge_index"], num_nodes)
        )
        oriented_keys = np.sort(_canonical_keys(positive, num_nodes))
        if not np.array_equal(original_keys, oriented_keys):
            raise RuntimeError(f"Oriented {split_name} positives differ from fixed split.")
        split_diagnostics = seed_entry["splits"][split_name]["diagnostics"]
        if not split_diagnostics.get("valid"):
            raise RuntimeError(f"Manifest marks {split_name} negatives invalid.")
        fixed_splits[split_name] = FixedSplit(
            positive_edge_index=torch.from_numpy(positive.copy()).long(),
            negative_target=torch.from_numpy(negative_target.copy()).long(),
            fallback_tier=torch.from_numpy(fallback_tier.copy()),
        )

    metadata: dict[str, object] = {
        "schema_version": "aslam-fixed-artifact-adapter-v1",
        "dataset": "NF-BoT-IoT",
        "seed": seed,
        "message_passing_policy": "training positive edges only",
        "endpoint_symmetry": "average logits for (u,v) and (v,u)",
        "negative_protocol": manifest["negative_protocol"],
        "source_hashes": {str(path): expected for path, expected in expected_hashes.items()},
        "audit_only_arrays_excluded": [
            "endpoint_ip_id",
            "endpoint_role_mask_audit_only",
            "edge_protocol_mask_audit_only",
            "edge_attack_mask_audit_only",
            "edge_label_mask_audit_only",
            "edge_flow_count_audit_only",
        ],
    }
    return NFBoTIoTFixedArtifact(
        seed=seed,
        x=torch.from_numpy(graph["node_features"].copy()).float(),
        full_edge_index=_directed_edges(full_positive_edges),
        train_message_edge_index=_directed_edges(train_positive_edges),
        splits=fixed_splits,
        metadata=metadata,
    )
