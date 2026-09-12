from __future__ import annotations

import hashlib
import importlib
import json
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from torch_geometric.data import Data


ARTIFACT_SCHEMA_VERSION = "aslam-strong-baseline-artifact-v1"
BUDDY_PINNED_COMMIT = "3562d94a07d1166faa0949030824bf75ad9bb2c4"
SPLIT_NAMES = ("train", "val", "test")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _tensor_fingerprint(*tensors: torch.Tensor) -> str:
    digest = hashlib.sha256()
    for tensor in tensors:
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(str(array.dtype).encode("utf-8"))
        digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
        digest.update(array.tobytes())
    return digest.hexdigest().upper()


def _torch_load(path: Path) -> dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _resolve_child(root: Path, relative_path: str) -> Path:
    path = (root / relative_path).resolve()
    if not path.is_relative_to(root.resolve()):
        raise RuntimeError(f"Artifact path escapes dataset directory: {relative_path}")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _safe_component(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    if not safe:
        raise ValueError(f"Cannot form a cache component from {value!r}.")
    return safe


def _validate_edge_index(
    edge_index: torch.Tensor,
    *,
    name: str,
    num_nodes: int,
) -> torch.Tensor:
    edge_index = edge_index.detach().cpu().contiguous()
    if edge_index.dtype != torch.long or edge_index.ndim != 2 or edge_index.size(0) != 2:
        raise RuntimeError(f"{name} must be a [2, E] torch.long tensor.")
    if edge_index.numel() and (
        int(edge_index.min()) < 0 or int(edge_index.max()) >= num_nodes
    ):
        raise RuntimeError(f"{name} contains an out-of-range endpoint.")
    return edge_index


def _verify_hash(actual: str, expected: object, label: str) -> None:
    expected_text = str(expected).upper()
    if actual != expected_text:
        raise RuntimeError(f"Hash mismatch for {label}: {actual} != {expected_text}")


@dataclass(frozen=True)
class BuddyCandidateLayout:
    name: str
    positive_edge_index: torch.Tensor
    negative_edge_index: torch.Tensor
    negatives_per_positive: int

    def __post_init__(self) -> None:
        if self.negatives_per_positive <= 0:
            raise ValueError("negatives_per_positive must be positive.")
        if self.positive_edge_index.ndim != 2 or self.positive_edge_index.size(0) != 2:
            raise ValueError("positive_edge_index must have shape [2, P].")
        if self.negative_edge_index.ndim != 2 or self.negative_edge_index.size(0) != 2:
            raise ValueError("negative_edge_index must have shape [2, N].")
        expected_negatives = self.positive_count * self.negatives_per_positive
        if self.negative_count != expected_negatives:
            raise ValueError(
                f"Expected {expected_negatives} negatives, got {self.negative_count}."
            )

    @property
    def positive_count(self) -> int:
        return int(self.positive_edge_index.size(1))

    @property
    def negative_count(self) -> int:
        return int(self.negative_edge_index.size(1))

    @property
    def fingerprint(self) -> str:
        return _tensor_fingerprint(
            self.positive_edge_index,
            self.negative_edge_index,
        )

    def official_edges(self, reverse: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        positives = self.positive_edge_index
        negatives = self.negative_edge_index
        if reverse:
            positives = positives.flip(0)
            negatives = negatives.flip(0)
        return positives.t().contiguous(), negatives.t().contiguous()

    def split_logits(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        flat = logits.reshape(-1)
        expected = self.positive_count + self.negative_count
        if flat.numel() != expected:
            raise ValueError(f"Expected {expected} logits for {self.name}, got {flat.numel()}.")
        positives = flat[: self.positive_count]
        negatives = flat[self.positive_count :].reshape(
            self.positive_count, self.negatives_per_positive
        )
        return positives, negatives


@dataclass(frozen=True)
class BuddyFixedArtifact:
    dataset: str
    seed: int
    x: torch.Tensor
    y: torch.Tensor
    full_edge_index: torch.Tensor
    train_message_edge_index: torch.Tensor
    binary_splits: dict[str, BuddyCandidateLayout]
    ranking: BuddyCandidateLayout
    train_graph_hash: str
    metadata: dict[str, Any]

    @property
    def num_nodes(self) -> int:
        return int(self.x.size(0))

    @property
    def num_features(self) -> int:
        return int(self.x.size(1))

    @property
    def cache_key(self) -> str:
        return (
            f"{_safe_component(self.dataset)}__seed-{self.seed}__"
            f"train-{self.train_graph_hash}"
        )

    def message_data(self) -> Data:
        return Data(
            x=self.x,
            y=self.y,
            edge_index=self.train_message_edge_index.clone(),
            edge_weight=torch.ones(
                self.train_message_edge_index.size(1), dtype=torch.float32
            ),
            num_nodes=self.num_nodes,
        )

    def candidate_layout(
        self,
        *,
        kind: str,
        split: str = "test",
    ) -> BuddyCandidateLayout:
        if kind == "ranking":
            if split != "test":
                raise ValueError("The exported grouped ranking candidates are test-only.")
            return self.ranking
        if kind != "binary":
            raise ValueError("kind must be 'binary' or 'ranking'.")
        try:
            return self.binary_splits[split]
        except KeyError as error:
            raise ValueError(f"Unknown binary split: {split}") from error


@dataclass(frozen=True)
class BuddyPreprocessConfig:
    max_hash_hops: int = 2
    hll_p: int = 8
    minhash_num_perm: int = 128
    floor_sf: bool = True
    use_zero_one: bool = True
    sign_k: int = 0
    use_feature: bool = True
    use_struct_feature: bool = True
    use_RA: bool = False
    load_features: bool = True
    load_hashes: bool = True
    cache_subgraph_features: bool = True
    subgraph_feature_batch_size: int = 1_000_000

    def __post_init__(self) -> None:
        if self.max_hash_hops not in (1, 2, 3):
            raise ValueError("max_hash_hops must be 1, 2, or 3.")
        if not 4 <= self.hll_p <= 16:
            raise ValueError("hll_p must be between 4 and 16.")
        if self.minhash_num_perm <= 0 or self.subgraph_feature_batch_size <= 0:
            raise ValueError("MinHash and preprocessing batch sizes must be positive.")

    @property
    def fingerprint(self) -> str:
        encoded = json.dumps(asdict(self), sort_keys=True).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest().upper()

    def official_args(
        self,
        *,
        dataset_name: str,
        negatives_per_positive: int,
    ) -> SimpleNamespace:
        values = asdict(self)
        values.update(
            {
                "model": "BUDDY",
                "dataset_name": dataset_name,
                "num_negs": negatives_per_positive,
                "year": 0,
            }
        )
        return SimpleNamespace(**values)


@dataclass(frozen=True)
class BuddyHashDatasetPair:
    layout: BuddyCandidateLayout
    forward: Any
    reverse: Any
    cache_directory: Path

    def average_logits(
        self,
        forward_logits: torch.Tensor,
        reverse_logits: torch.Tensor,
    ) -> torch.Tensor:
        if forward_logits.shape != reverse_logits.shape:
            raise ValueError("Forward and reverse logit shapes differ.")
        return 0.5 * (forward_logits + reverse_logits)


def load_buddy_fixed_artifact(
    artifact_root: str | Path,
    dataset: str,
    seed: int,
) -> BuddyFixedArtifact:
    dataset_root = (Path(artifact_root) / dataset).resolve()
    manifest_path = dataset_root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != ARTIFACT_SCHEMA_VERSION:
        raise RuntimeError("Unsupported strong-baseline artifact schema.")
    if manifest.get("artifact_kind") != "dataset_manifest":
        raise RuntimeError("Expected a dataset manifest.")
    if manifest.get("dataset") != dataset:
        raise RuntimeError("Manifest dataset identity does not match the requested dataset.")

    graph_entry = manifest.get("graph", {})
    graph_path = _resolve_child(dataset_root, str(graph_entry.get("path", "")))
    split_entries = [
        entry
        for entry in manifest.get("split_artifacts", [])
        if int(entry.get("seed", -1)) == seed
    ]
    if len(split_entries) != 1:
        raise RuntimeError(f"Expected exactly one split artifact for seed {seed}.")
    split_entry = split_entries[0]
    split_path = _resolve_child(dataset_root, str(split_entry.get("path", "")))
    _verify_hash(_file_sha256(graph_path), graph_entry.get("sha256"), graph_path.name)
    _verify_hash(_file_sha256(split_path), split_entry.get("sha256"), split_path.name)

    graph = _torch_load(graph_path)
    split_payload = _torch_load(split_path)
    for payload, expected_kind in (
        (graph, "loaded_full_graph"),
        (split_payload, "fixed_split_and_negatives"),
    ):
        if payload.get("schema_version") != ARTIFACT_SCHEMA_VERSION:
            raise RuntimeError("Payload schema does not match the manifest schema.")
        if payload.get("artifact_kind") != expected_kind:
            raise RuntimeError(f"Expected payload kind {expected_kind}.")
        if payload.get("dataset") != dataset:
            raise RuntimeError("Payload dataset identity mismatch.")
    if int(split_payload.get("seed", -1)) != seed:
        raise RuntimeError("Split payload seed mismatch.")
    if split_payload.get("message_passing_policy") != "train_edges_only_for_all_splits":
        raise RuntimeError("BUDDY adapter requires a train-only message graph.")

    x = graph["x"].detach().cpu().contiguous()
    y = graph["y"].detach().cpu().contiguous()
    num_nodes = int(graph["num_nodes"])
    if x.ndim != 2 or x.size(0) != num_nodes or y.size(0) != num_nodes:
        raise RuntimeError("Invalid graph feature or label dimensions.")
    full_edge_index = _validate_edge_index(
        graph["full_edge_index"], name="full_edge_index", num_nodes=num_nodes
    )
    train_message_edge_index = _validate_edge_index(
        split_payload["train_message_edge_index"],
        name="train_message_edge_index",
        num_nodes=num_nodes,
    )

    graph_hashes = {
        "node_features": _tensor_fingerprint(x),
        "node_labels": _tensor_fingerprint(y),
        "full_graph": _tensor_fingerprint(full_edge_index),
    }
    for name, actual in graph_hashes.items():
        _verify_hash(actual, graph["hashes"][name], f"graph.{name}")
        _verify_hash(actual, graph_entry["tensor_hashes"][name], f"manifest.graph.{name}")
        _verify_hash(actual, split_payload["hashes"][name], f"split.{name}")
        _verify_hash(actual, split_entry["tensor_hashes"][name], f"manifest.split.{name}")
    train_graph_hash = _tensor_fingerprint(train_message_edge_index)
    _verify_hash(
        train_graph_hash,
        split_payload["hashes"]["train_message_edge_index"],
        "split.train_message_edge_index",
    )
    _verify_hash(
        train_graph_hash,
        split_entry["tensor_hashes"]["train_message_edge_index"],
        "manifest.split.train_message_edge_index",
    )

    binary_splits: dict[str, BuddyCandidateLayout] = {}
    for split_name in SPLIT_NAMES:
        split = split_payload["splits"][split_name]
        positives = _validate_edge_index(
            split["positive_edge_index"],
            name=f"{split_name}.positive_edge_index",
            num_nodes=num_nodes,
        )
        negatives = _validate_edge_index(
            split["negative_edge_index"],
            name=f"{split_name}.negative_edge_index",
            num_nodes=num_nodes,
        )
        edge_label_index = _validate_edge_index(
            split["edge_label_index"],
            name=f"{split_name}.edge_label_index",
            num_nodes=num_nodes,
        )
        labels = split["edge_label"].detach().cpu().contiguous()
        positive_mask = labels > 0.5
        if labels.ndim != 1 or labels.numel() != edge_label_index.size(1):
            raise RuntimeError(f"Invalid {split_name} edge labels.")
        if positives.size(1) != negatives.size(1):
            raise RuntimeError(f"The {split_name} binary candidates are not 1:1.")
        if not torch.equal(edge_label_index[:, positive_mask], positives):
            raise RuntimeError(f"{split_name} positive candidates changed ordering.")
        if not torch.equal(edge_label_index[:, ~positive_mask], negatives):
            raise RuntimeError(f"{split_name} negative candidates changed ordering.")
        split_hash = _tensor_fingerprint(edge_label_index, labels)
        _verify_hash(
            split_hash,
            split_payload["hashes"]["splits"][split_name],
            f"split.{split_name}",
        )
        _verify_hash(
            split_hash,
            split_entry["tensor_hashes"]["splits"][split_name],
            f"manifest.split.{split_name}",
        )
        binary_splits[split_name] = BuddyCandidateLayout(
            name=f"binary_{split_name}",
            positive_edge_index=positives,
            negative_edge_index=negatives,
            negatives_per_positive=1,
        )

    ranking_payload = split_payload["ranking"]
    ranking_positives = _validate_edge_index(
        ranking_payload["positive_edge_index"],
        name="ranking.positive_edge_index",
        num_nodes=num_nodes,
    )
    grouped_negatives = ranking_payload["grouped_negative_edge_index"].detach().cpu().contiguous()
    if (
        grouped_negatives.dtype != torch.long
        or grouped_negatives.ndim != 3
        or grouped_negatives.size(0) != 2
        or grouped_negatives.size(1) != ranking_positives.size(1)
    ):
        raise RuntimeError("Invalid grouped ranking-negative shape.")
    if grouped_negatives.numel() and (
        int(grouped_negatives.min()) < 0 or int(grouped_negatives.max()) >= num_nodes
    ):
        raise RuntimeError("Grouped ranking negatives contain an out-of-range endpoint.")
    negatives_per_positive = int(ranking_payload["negatives_per_positive"])
    if grouped_negatives.size(2) != negatives_per_positive:
        raise RuntimeError("Grouped ranking-negative count differs from metadata.")
    if not ranking_payload.get("diagnostics", {}).get("valid"):
        raise RuntimeError("The exporter diagnostics mark ranking negatives invalid.")
    if not torch.equal(ranking_positives, binary_splits["test"].positive_edge_index):
        raise RuntimeError("Ranking positives differ from fixed test positives.")
    flattened_negatives = grouped_negatives.permute(1, 2, 0).reshape(-1, 2).t().contiguous()
    ranking = BuddyCandidateLayout(
        name="ranking_test",
        positive_edge_index=ranking_positives,
        negative_edge_index=flattened_negatives,
        negatives_per_positive=negatives_per_positive,
    )
    _verify_hash(
        _tensor_fingerprint(ranking_positives),
        split_payload["hashes"]["ranking_positive_edge_index"],
        "ranking.positive_edge_index",
    )
    _verify_hash(
        _tensor_fingerprint(ranking_positives),
        split_entry["tensor_hashes"]["ranking_positive_edge_index"],
        "manifest.ranking.positive_edge_index",
    )
    _verify_hash(
        _tensor_fingerprint(grouped_negatives),
        split_payload["hashes"]["ranking_grouped_negative_edge_index"],
        "ranking.grouped_negative_edge_index",
    )
    _verify_hash(
        _tensor_fingerprint(grouped_negatives),
        split_entry["tensor_hashes"]["ranking_grouped_negative_edge_index"],
        "manifest.ranking.grouped_negative_edge_index",
    )

    metadata = {
        "schema_version": "buddy-fixed-artifact-adapter-v1",
        "manifest": str(manifest_path),
        "graph_artifact": str(graph_path),
        "split_artifact": str(split_path),
        "message_passing_policy": "train_edges_only_for_all_splits",
        "endpoint_symmetry": "average logits for (u,v) and (v,u)",
        "ranking_negative_strategy": ranking_payload["negative_strategy"],
        "ranking_corruption_direction": ranking_payload["corruption_direction"],
    }
    return BuddyFixedArtifact(
        dataset=dataset,
        seed=seed,
        x=x,
        y=y,
        full_edge_index=full_edge_index,
        train_message_edge_index=train_message_edge_index,
        binary_splits=binary_splits,
        ranking=ranking,
        train_graph_hash=train_graph_hash,
        metadata=metadata,
    )


def verify_pinned_buddy_checkout(buddy_root: str | Path) -> Path:
    root = Path(buddy_root).resolve()
    required = root / "src" / "datasets" / "elph.py"
    if not required.is_file():
        raise FileNotFoundError(required)
    result = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Cannot verify BUDDY checkout: {result.stderr.strip()}")
    actual_commit = result.stdout.strip().lower()
    if actual_commit != BUDDY_PINNED_COMMIT:
        raise RuntimeError(
            f"BUDDY checkout is {actual_commit}, expected {BUDDY_PINNED_COMMIT}."
        )
    return root


def _official_hash_dataset_class(buddy_root: Path) -> type[Any]:
    existing_src = sys.modules.get("src")
    if existing_src is not None:
        existing_file = getattr(existing_src, "__file__", None)
        existing_paths = list(getattr(existing_src, "__path__", []))
        locations = [Path(existing_file).resolve()] if existing_file else []
        locations.extend(Path(path).resolve() for path in existing_paths)
        if locations and not any(location.is_relative_to(buddy_root) for location in locations):
            raise RuntimeError(
                "A different top-level 'src' package is already imported; run the BUDDY "
                "adapter in an isolated Python process."
            )
    root_text = str(buddy_root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    module = importlib.import_module("src.datasets.elph")
    module_path = Path(module.__file__).resolve()
    if not module_path.is_relative_to(buddy_root):
        raise RuntimeError(f"Imported BUDDY module from unexpected path: {module_path}")
    return module.HashDataset


def build_official_buddy_dataset_pair(
    artifact: BuddyFixedArtifact,
    *,
    buddy_root: str | Path,
    cache_root: str | Path,
    kind: str,
    split: str = "test",
    config: BuddyPreprocessConfig | None = None,
) -> BuddyHashDatasetPair:
    config = config or BuddyPreprocessConfig()
    layout = artifact.candidate_layout(kind=kind, split=split)
    official_root = verify_pinned_buddy_checkout(buddy_root)
    hash_dataset_class = _official_hash_dataset_class(official_root)
    cache_directory = (
        Path(cache_root)
        / _safe_component(artifact.dataset)
        / f"seed_{artifact.seed}"
        / f"train_{artifact.train_graph_hash}"
        / f"config_{config.fingerprint}"
        / f"candidates_{layout.fingerprint}"
    )
    cache_directory.mkdir(parents=True, exist_ok=True)
    cache_prefix = str(cache_directory / "buddy_")
    args = config.official_args(
        dataset_name=artifact.dataset,
        negatives_per_positive=layout.negatives_per_positive,
    )
    forward_positive, forward_negative = layout.official_edges(reverse=False)
    reverse_positive, reverse_negative = layout.official_edges(reverse=True)
    split_component = _safe_component(layout.name)
    forward = hash_dataset_class(
        cache_prefix,
        f"{split_component}_forward",
        artifact.message_data(),
        forward_positive,
        forward_negative,
        args,
        use_coalesce=False,
        directed=False,
    )
    reverse = hash_dataset_class(
        cache_prefix,
        f"{split_component}_reverse",
        artifact.message_data(),
        reverse_positive,
        reverse_negative,
        args,
        use_coalesce=False,
        directed=False,
    )
    expected_forward = torch.cat((forward_positive, forward_negative), dim=0)
    expected_reverse = torch.cat((reverse_positive, reverse_negative), dim=0)
    if not torch.equal(forward.links.cpu(), expected_forward):
        raise RuntimeError("Official BUDDY forward candidates changed ordering.")
    if not torch.equal(reverse.links.cpu(), expected_reverse):
        raise RuntimeError("Official BUDDY reverse candidates changed ordering.")
    if not torch.equal(forward.edge_index.cpu(), artifact.train_message_edge_index):
        raise RuntimeError("Official BUDDY forward dataset changed the message graph.")
    if not torch.equal(reverse.edge_index.cpu(), artifact.train_message_edge_index):
        raise RuntimeError("Official BUDDY reverse dataset changed the message graph.")
    return BuddyHashDatasetPair(
        layout=layout,
        forward=forward,
        reverse=reverse,
        cache_directory=cache_directory,
    )
