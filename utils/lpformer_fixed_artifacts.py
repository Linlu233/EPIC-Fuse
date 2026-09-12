from __future__ import annotations

import hashlib
import importlib
import json
import os
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch_geometric.utils import degree
from torch_sparse import SparseTensor

from utils.buddy_fixed_artifacts import (
    BuddyCandidateLayout as FixedCandidateLayout,
    load_buddy_fixed_artifact as _load_fixed_artifact,
)


LPFORMER_PINNED_COMMIT = "3ca80aba3bd1ba4903ec5c042608e4a034110c9f"


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _atomic_torch_save(payload: Any, path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing cache: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_json_save(payload: dict[str, Any], path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing cache manifest: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _torch_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _canonical_edge_keys(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    left = torch.minimum(edge_index[0], edge_index[1])
    right = torch.maximum(edge_index[0], edge_index[1])
    return left * num_nodes + right


def _membership_mask(sorted_keys: torch.Tensor, query_keys: torch.Tensor) -> torch.Tensor:
    if sorted_keys.numel() == 0:
        return torch.zeros(query_keys.shape, dtype=torch.bool)
    positions = torch.searchsorted(sorted_keys, query_keys)
    valid = positions < sorted_keys.numel()
    clamped = positions.clamp(max=sorted_keys.numel() - 1)
    return valid & (sorted_keys[clamped] == query_keys)


def _assert_no_known_positive(
    edge_index: torch.Tensor,
    *,
    sorted_positive_keys: torch.Tensor,
    num_nodes: int,
    label: str,
    chunk_size: int = 1_000_000,
) -> None:
    for start in range(0, edge_index.size(1), chunk_size):
        chunk = edge_index[:, start : start + chunk_size]
        if torch.any(chunk[0] == chunk[1]):
            raise RuntimeError(f"{label} contains a self-loop.")
        keys = _canonical_edge_keys(chunk, num_nodes)
        if torch.any(_membership_mask(sorted_positive_keys, keys)):
            raise RuntimeError(f"{label} overlaps a known positive edge.")


@dataclass(frozen=True)
class LPFormerEndpointPair:
    layout: FixedCandidateLayout
    forward_edge_index: torch.Tensor
    reverse_edge_index: torch.Tensor

    def average_logits(
        self,
        forward_logits: torch.Tensor,
        reverse_logits: torch.Tensor,
    ) -> torch.Tensor:
        if forward_logits.shape != reverse_logits.shape:
            raise ValueError("Forward and reverse logit shapes differ.")
        return 0.5 * (forward_logits + reverse_logits)

    def split_logits(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.layout.split_logits(logits)


@dataclass(frozen=True)
class LPFormerFixedArtifact:
    dataset: str
    seed: int
    x: torch.Tensor
    y: torch.Tensor
    train_message_edge_index: torch.Tensor
    binary_splits: dict[str, FixedCandidateLayout]
    ranking: FixedCandidateLayout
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
            f"{self.dataset}__seed-{self.seed}__"
            f"train-{self.train_graph_hash}"
        )

    def candidate_layout(
        self,
        *,
        kind: str,
        split: str = "test",
    ) -> FixedCandidateLayout:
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

    def endpoint_pair(
        self,
        *,
        kind: str,
        split: str = "test",
    ) -> LPFormerEndpointPair:
        layout = self.candidate_layout(kind=kind, split=split)
        forward = torch.cat(
            (layout.positive_edge_index, layout.negative_edge_index), dim=1
        ).contiguous()
        return LPFormerEndpointPair(
            layout=layout,
            forward_edge_index=forward,
            reverse_edge_index=forward.flip(0).contiguous(),
        )


@dataclass(frozen=True)
class LPFormerPreprocessConfig:
    alpha: float = 0.15
    eps: float = 1e-4

    def __post_init__(self) -> None:
        if not 0 < self.alpha < 1:
            raise ValueError("alpha must lie strictly between zero and one.")
        if self.eps <= 0:
            raise ValueError("eps must be positive.")

    @property
    def fingerprint(self) -> str:
        payload = {**asdict(self), "official_commit": LPFORMER_PINNED_COMMIT}
        encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest().upper()


@dataclass(frozen=True)
class LPFormerMaterializedData:
    artifact: LPFormerFixedArtifact
    config: LPFormerPreprocessConfig
    data: dict[str, Any]
    cache_directory: Path
    cache_manifest: Path


def load_lpformer_fixed_artifact(
    artifact_root: str | Path,
    dataset: str,
    seed: int,
) -> LPFormerFixedArtifact:
    fixed = _load_fixed_artifact(artifact_root, dataset, seed)
    num_nodes = fixed.num_nodes
    full_positive_keys = torch.unique(
        _canonical_edge_keys(fixed.full_edge_index, num_nodes)
    ).sort().values
    message_keys = torch.unique(
        _canonical_edge_keys(fixed.train_message_edge_index, num_nodes)
    ).sort().values
    train_positive_keys = torch.unique(
        _canonical_edge_keys(
            fixed.binary_splits["train"].positive_edge_index, num_nodes
        )
    )
    if not torch.all(_membership_mask(message_keys, train_positive_keys)):
        raise RuntimeError("The LPFormer message graph omits a fixed training positive.")
    held_out_edges = torch.cat(
        (
            fixed.binary_splits["val"].positive_edge_index,
            fixed.binary_splits["test"].positive_edge_index,
        ),
        dim=1,
    )
    held_out_keys = _canonical_edge_keys(held_out_edges, num_nodes)
    if torch.any(_membership_mask(message_keys, held_out_keys)):
        raise RuntimeError("The LPFormer message graph contains validation/test positives.")

    for split_name, layout in fixed.binary_splits.items():
        _assert_no_known_positive(
            layout.negative_edge_index,
            sorted_positive_keys=full_positive_keys,
            num_nodes=num_nodes,
            label=f"binary {split_name} negatives",
        )
    _assert_no_known_positive(
        fixed.ranking.negative_edge_index,
        sorted_positive_keys=full_positive_keys,
        num_nodes=num_nodes,
        label="grouped ranking negatives",
    )

    grouped = fixed.ranking.negative_edge_index.t().reshape(
        fixed.ranking.positive_count,
        fixed.ranking.negatives_per_positive,
        2,
    )
    ranking_positives = fixed.ranking.positive_edge_index.t()
    corruption_direction = fixed.metadata["ranking_corruption_direction"]
    if corruption_direction == "target":
        matches_query = grouped[:, :, 0] == ranking_positives[:, 0].unsqueeze(1)
    elif corruption_direction == "source":
        matches_query = grouped[:, :, 1] == ranking_positives[:, 1].unsqueeze(1)
    else:
        raise RuntimeError(f"Unsupported corruption direction: {corruption_direction}")
    if not torch.all(matches_query):
        raise RuntimeError("Grouped ranking negatives do not preserve their query endpoint.")

    metadata = dict(fixed.metadata)
    metadata.update(
        {
            "schema_version": "lpformer-fixed-artifact-adapter-v1",
            "known_positive_exclusion": "independently verified against complete loaded graph",
            "message_graph_audit": "training positives present; validation/test positives absent",
            "endpoint_symmetry": "average logits for (u,v) and (v,u)",
        }
    )
    return LPFormerFixedArtifact(
        dataset=fixed.dataset,
        seed=fixed.seed,
        x=fixed.x,
        y=fixed.y,
        train_message_edge_index=fixed.train_message_edge_index,
        binary_splits=fixed.binary_splits,
        ranking=fixed.ranking,
        train_graph_hash=fixed.train_graph_hash,
        metadata=metadata,
    )


def verify_pinned_lpformer_checkout(lpformer_root: str | Path) -> Path:
    root = Path(lpformer_root).resolve()
    required = root / "src" / "models" / "link_transformer.py"
    if not required.is_file():
        raise FileNotFoundError(required)
    result = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Cannot verify LPFormer checkout: {result.stderr.strip()}")
    actual_commit = result.stdout.strip().lower()
    if actual_commit != LPFORMER_PINNED_COMMIT:
        raise RuntimeError(
            f"LPFormer checkout is {actual_commit}, expected {LPFORMER_PINNED_COMMIT}."
        )
    return root


def _official_module(lpformer_root: Path, module_name: str) -> Any:
    top_level = module_name.split(".", 1)[0]
    existing = sys.modules.get(top_level)
    source_root = lpformer_root / "src"
    if existing is not None:
        existing_file = getattr(existing, "__file__", None)
        existing_paths = list(getattr(existing, "__path__", []))
        locations = [Path(existing_file).resolve()] if existing_file else []
        locations.extend(Path(path).resolve() for path in existing_paths)
        if locations and not any(location.is_relative_to(source_root) for location in locations):
            raise RuntimeError(
                f"A different top-level '{top_level}' package is already imported; "
                "run the LPFormer adapter in an isolated Python process."
            )
    source_text = str(source_root)
    if source_text not in sys.path:
        sys.path.insert(0, source_text)
    module = importlib.import_module(module_name)
    module_path = Path(module.__file__).resolve()
    if not module_path.is_relative_to(source_root):
        raise RuntimeError(f"Imported LPFormer module from unexpected path: {module_path}")
    return module


def load_official_link_transformer_class(lpformer_root: str | Path) -> type[Any]:
    root = verify_pinned_lpformer_checkout(lpformer_root)
    return _official_module(root, "models.link_transformer").LinkTransformer


def _load_or_build_ppr(
    artifact: LPFormerFixedArtifact,
    *,
    lpformer_root: Path,
    cache_directory: Path,
    config: LPFormerPreprocessConfig,
) -> tuple[Any, Path]:
    cache_path = cache_directory / "ppr_sparse_tensor.pt"
    manifest_path = cache_directory / "ppr_manifest.json"
    expected_manifest = {
        "schema_version": "lpformer-fixed-ppr-cache-v1",
        "dataset": artifact.dataset,
        "seed": artifact.seed,
        "train_graph_hash": artifact.train_graph_hash,
        "official_commit": LPFORMER_PINNED_COMMIT,
        "config": asdict(config),
        "config_hash": config.fingerprint,
    }
    if cache_path.exists() or manifest_path.exists():
        if not cache_path.is_file() or not manifest_path.is_file():
            raise RuntimeError("Incomplete LPFormer PPR cache; remove the isolated cache directory.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key, value in expected_manifest.items():
            if manifest.get(key) != value:
                raise RuntimeError(f"LPFormer PPR cache metadata mismatch for {key}.")
        actual_hash = _file_sha256(cache_path)
        if actual_hash != manifest.get("ppr_file_sha256"):
            raise RuntimeError("LPFormer PPR cache file hash mismatch.")
        return _torch_load(cache_path), manifest_path

    module = _official_module(lpformer_root, "util.calc_ppr_scores")
    neighbors, weights = module.get_ppr_matrix(
        artifact.train_message_edge_index,
        artifact.num_nodes,
        alpha=config.alpha,
        eps=config.eps,
    )
    sparse_ppr = module.create_sparse_ppr_matrix(neighbors, weights)
    _atomic_torch_save(sparse_ppr, cache_path)
    manifest = dict(expected_manifest)
    manifest["ppr_file_sha256"] = _file_sha256(cache_path)
    _atomic_json_save(manifest, manifest_path)
    return sparse_ppr, manifest_path


def materialize_official_lpformer_data(
    artifact: LPFormerFixedArtifact,
    *,
    lpformer_root: str | Path,
    cache_root: str | Path,
    config: LPFormerPreprocessConfig | None = None,
    device: str | torch.device = "cpu",
) -> LPFormerMaterializedData:
    config = config or LPFormerPreprocessConfig()
    official_root = verify_pinned_lpformer_checkout(lpformer_root)
    cache_directory = (
        Path(cache_root)
        / artifact.dataset
        / f"seed_{artifact.seed}"
        / f"train_{artifact.train_graph_hash}"
        / f"config_{config.fingerprint}"
    )
    cache_directory.mkdir(parents=True, exist_ok=True)
    sparse_ppr, cache_manifest = _load_or_build_ppr(
        artifact,
        lpformer_root=official_root,
        cache_directory=cache_directory,
        config=config,
    )

    target_device = torch.device(device)
    edge_index = artifact.train_message_edge_index.to(target_device)
    edge_weight = torch.ones(edge_index.size(1), dtype=torch.float32, device=target_device)
    adjacency = SparseTensor.from_edge_index(
        edge_index,
        edge_weight,
        [artifact.num_nodes, artifact.num_nodes],
    ).to(target_device)
    adjacency_mask = (
        adjacency.to_symmetric()
        .to_torch_sparse_coo_tensor()
        .coalesce()
        .bool()
        .int()
    )
    ppr = sparse_ppr.to_torch_sparse_coo_tensor().coalesce().to(target_device)
    node_degree = degree(
        edge_index[0], num_nodes=artifact.num_nodes, dtype=torch.float32
    )

    data: dict[str, Any] = {
        "dataset": artifact.dataset,
        "num_nodes": artifact.num_nodes,
        "x": artifact.x.to(target_device).float(),
        "y": artifact.y.to(target_device),
        "edge_index": edge_index,
        "full_edge_index": edge_index,
        "adj_t": adjacency,
        "full_adj_t": adjacency,
        "adj_mask": adjacency_mask,
        "full_adj_mask": adjacency_mask,
        "degree": node_degree,
        "degree_test": node_degree,
        "ppr": ppr,
        "ppr_test": ppr,
        "message_passing_policy": "train_edges_only_for_all_splits",
        "endpoint_symmetry": artifact.metadata["endpoint_symmetry"],
    }
    for split_name, layout in artifact.binary_splits.items():
        official_name = "valid" if split_name == "val" else split_name
        data[f"{official_name}_pos"] = layout.positive_edge_index.t().to(target_device)
        data[f"{official_name}_neg"] = layout.negative_edge_index.t().to(target_device)
    train_eval_count = min(data["train_pos"].size(0), data["valid_pos"].size(0))
    data["train_pos_val"] = data["train_pos"][:train_eval_count]
    data["ranking_test_pos"] = artifact.ranking.positive_edge_index.t().to(target_device)
    data["ranking_test_neg"] = artifact.ranking.negative_edge_index.t().reshape(
        artifact.ranking.positive_count,
        artifact.ranking.negatives_per_positive,
        2,
    ).to(target_device)
    data["fixed_candidate_fingerprints"] = {
        split_name: layout.fingerprint
        for split_name, layout in artifact.binary_splits.items()
    }
    data["fixed_candidate_fingerprints"]["ranking_test"] = artifact.ranking.fingerprint
    return LPFormerMaterializedData(
        artifact=artifact,
        config=config,
        data=data,
        cache_directory=cache_directory,
        cache_manifest=cache_manifest,
    )
