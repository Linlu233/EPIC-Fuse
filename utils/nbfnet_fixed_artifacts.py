from __future__ import annotations

import importlib
import importlib.metadata
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from utils.buddy_fixed_artifacts import (
    BuddyCandidateLayout as FixedCandidateLayout,
    load_buddy_fixed_artifact as _load_fixed_artifact,
)


NBFNET_PINNED_COMMIT = "eb49ff2770d1629edb04e96c9a6d7fee809097f2"


def _canonical_edge_keys(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    left = torch.minimum(edge_index[0], edge_index[1])
    right = torch.maximum(edge_index[0], edge_index[1])
    return left * num_nodes + right


def _directed_edge_keys(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    return edge_index[0] * num_nodes + edge_index[1]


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


def _assert_undirected_message_graph(edge_index: torch.Tensor, num_nodes: int) -> None:
    if torch.any(edge_index[0] == edge_index[1]):
        raise RuntimeError("The NBFNet message graph contains a self-loop.")
    directed = _directed_edge_keys(edge_index, num_nodes).sort().values
    reversed_directed = _directed_edge_keys(edge_index.flip(0), num_nodes).sort().values
    if not torch.equal(directed, reversed_directed):
        raise RuntimeError("The NBFNet message graph is not directionally symmetric.")


@dataclass(frozen=True)
class NBFNetEndpointPair:
    layout: FixedCandidateLayout
    forward_edge_index: torch.Tensor
    reverse_edge_index: torch.Tensor

    @property
    def candidate_count(self) -> int:
        return int(self.forward_edge_index.size(1))

    @property
    def labels(self) -> torch.Tensor:
        return torch.cat(
            (
                torch.ones(self.layout.positive_count, dtype=torch.float32),
                torch.zeros(self.layout.negative_count, dtype=torch.float32),
            )
        )

    def average_logits(
        self,
        forward_logits: torch.Tensor,
        reverse_logits: torch.Tensor,
    ) -> torch.Tensor:
        if forward_logits.shape != reverse_logits.shape:
            raise ValueError("Forward and reverse logit shapes differ.")
        if forward_logits.reshape(-1).numel() != self.candidate_count:
            raise ValueError("Logit count differs from the fixed candidate count.")
        return 0.5 * (forward_logits + reverse_logits)

    def split_logits(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.layout.split_logits(logits)


@dataclass(frozen=True)
class NBFNetFixedArtifact:
    dataset: str
    seed: int
    x: torch.Tensor
    y: torch.Tensor
    full_edge_index: torch.Tensor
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
        return f"{self.dataset}__seed-{self.seed}__train-{self.train_graph_hash}"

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
    ) -> NBFNetEndpointPair:
        layout = self.candidate_layout(kind=kind, split=split)
        forward = torch.cat(
            (layout.positive_edge_index, layout.negative_edge_index), dim=1
        ).contiguous()
        return NBFNetEndpointPair(
            layout=layout,
            forward_edge_index=forward,
            reverse_edge_index=forward.flip(0).contiguous(),
        )


@dataclass(frozen=True)
class NBFNetModelConfig:
    input_dim: int = 32
    hidden_dims: tuple[int, ...] = (32, 32, 32, 32, 32, 32)
    message_func: str = "distmult"
    aggregate_func: str = "pna"
    short_cut: bool = True
    layer_norm: bool = True
    dependent: bool = False
    remove_one_hop: bool = True
    num_mlp_layer: int = 2

    def __post_init__(self) -> None:
        if self.input_dim <= 0:
            raise ValueError("input_dim must be positive.")
        if not self.hidden_dims or any(dimension <= 0 for dimension in self.hidden_dims):
            raise ValueError("hidden_dims must contain positive dimensions.")

    def official_kwargs(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["hidden_dims"] = list(self.hidden_dims)
        payload["symmetric"] = False
        return payload


def load_nbfnet_fixed_artifact(
    artifact_root: str | Path,
    dataset: str,
    seed: int,
) -> NBFNetFixedArtifact:
    fixed = _load_fixed_artifact(artifact_root, dataset, seed)
    num_nodes = fixed.num_nodes
    _assert_undirected_message_graph(fixed.train_message_edge_index, num_nodes)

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
    ).sort().values
    if not torch.equal(message_keys, train_positive_keys):
        raise RuntimeError(
            "The NBFNet message graph is not exactly the fixed training-positive graph."
        )

    held_out_edges = torch.cat(
        (
            fixed.binary_splits["val"].positive_edge_index,
            fixed.binary_splits["test"].positive_edge_index,
        ),
        dim=1,
    )
    held_out_keys = _canonical_edge_keys(held_out_edges, num_nodes)
    if torch.any(_membership_mask(message_keys, held_out_keys)):
        raise RuntimeError("The NBFNet message graph contains validation/test positives.")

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
            "schema_version": "nbfnet-fixed-artifact-adapter-v1",
            "known_positive_exclusion": (
                "independently verified against complete loaded graph"
            ),
            "message_graph_audit": (
                "exactly the undirected training-positive graph; validation/test positives absent"
            ),
            "internal_negative_sampling": "disabled; fixed candidates only",
            "endpoint_symmetry": "average logits for (u,v) and (v,u)",
            "training_target_policy": (
                "official remove_easy_edges receives every fixed training candidate batch"
            ),
            "node_feature_policy": (
                "official homogeneous NBFNet path is structure-only and does not consume x"
            ),
        }
    )
    return NBFNetFixedArtifact(
        dataset=fixed.dataset,
        seed=fixed.seed,
        x=fixed.x,
        y=fixed.y,
        full_edge_index=fixed.full_edge_index,
        train_message_edge_index=fixed.train_message_edge_index,
        binary_splits=fixed.binary_splits,
        ranking=fixed.ranking,
        train_graph_hash=fixed.train_graph_hash,
        metadata=metadata,
    )


def verify_pinned_nbfnet_checkout(nbfnet_root: str | Path) -> Path:
    root = Path(nbfnet_root).resolve()
    for required in (root / "nbfnet" / "model.py", root / "nbfnet" / "layer.py"):
        if not required.is_file():
            raise FileNotFoundError(required)
    result = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Cannot verify NBFNet checkout: {result.stderr.strip()}")
    actual_commit = result.stdout.strip().lower()
    if actual_commit != NBFNET_PINNED_COMMIT:
        raise RuntimeError(
            f"NBFNet checkout is {actual_commit}, expected {NBFNET_PINNED_COMMIT}."
        )
    tracked_status = subprocess.run(
        ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
        check=False,
        capture_output=True,
        text=True,
    )
    if tracked_status.returncode != 0:
        raise RuntimeError(
            f"Cannot inspect NBFNet checkout status: {tracked_status.stderr.strip()}"
        )
    if tracked_status.stdout.strip():
        raise RuntimeError("The pinned NBFNet checkout has tracked modifications.")
    return root


def _official_module(nbfnet_root: Path, module_name: str) -> Any:
    existing = sys.modules.get("nbfnet")
    if existing is not None:
        existing_file = getattr(existing, "__file__", None)
        existing_paths = list(getattr(existing, "__path__", []))
        locations = [Path(existing_file).resolve()] if existing_file else []
        locations.extend(Path(path).resolve() for path in existing_paths)
        if locations and not any(location.is_relative_to(nbfnet_root) for location in locations):
            raise RuntimeError(
                "A different 'nbfnet' package is already imported; run the adapter "
                "in an isolated Python process."
            )
    root_text = str(nbfnet_root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    module = importlib.import_module(module_name)
    module_path = Path(module.__file__).resolve()
    if not module_path.is_relative_to(nbfnet_root):
        raise RuntimeError(f"Imported NBFNet module from unexpected path: {module_path}")
    return module


def load_official_nbfnet_class(nbfnet_root: str | Path) -> type[Any]:
    root = verify_pinned_nbfnet_checkout(nbfnet_root)
    return _official_module(root, "nbfnet.model").NeuralBellmanFordNetwork


def probe_official_nbfnet_runtime(nbfnet_root: str | Path) -> dict[str, Any]:
    root = verify_pinned_nbfnet_checkout(nbfnet_root)
    report: dict[str, Any] = {
        "status": "blocked_import",
        "python": sys.executable,
        "official_root": str(root),
        "official_commit": NBFNET_PINNED_COMMIT,
        "torch": torch.__version__,
        "torchdrug": None,
        "torch_scatter": None,
        "official_model_imported": False,
        "blocker": None,
    }
    missing_packages = []
    for report_key, package_name in (
        ("torchdrug", "torchdrug"),
        ("torch_scatter", "torch-scatter"),
    ):
        try:
            report[report_key] = importlib.metadata.version(package_name)
        except importlib.metadata.PackageNotFoundError:
            missing_packages.append(package_name)
    if missing_packages:
        report["blocker"] = (
            "required package(s) are not installed in this Python environment: "
            + ", ".join(missing_packages)
        )
        return report
    try:
        load_official_nbfnet_class(root)
    except Exception as error:
        report["blocker"] = f"official model import failed: {type(error).__name__}: {error}"
        return report
    report.update(
        {
            "status": "import_ready",
            "official_model_imported": True,
            "blocker": None,
        }
    )
    return report


def materialize_official_nbfnet_graph(
    artifact: NBFNetFixedArtifact,
    *,
    nbfnet_root: str | Path,
    device: str | torch.device = "cpu",
    force_generic_message_passing: bool = False,
) -> Any:
    verify_pinned_nbfnet_checkout(nbfnet_root)
    try:
        torchdrug_data = importlib.import_module("torchdrug.data")
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "TorchDrug is required to materialize the official NBFNet graph."
        ) from error
    edge_list = artifact.train_message_edge_index.t().contiguous()
    graph = torchdrug_data.Graph(
        edge_list,
        edge_weight=torch.ones(edge_list.size(0), dtype=torch.float32),
        num_node=artifact.num_nodes,
    )
    graph = graph.to(torch.device(device))
    if force_generic_message_passing:
        graph = graph.requires_grad_()
    if int(graph.num_node) != artifact.num_nodes:
        raise RuntimeError("Official NBFNet graph changed the node count.")
    if int(graph.num_edge) != artifact.train_message_edge_index.size(1):
        raise RuntimeError("Official NBFNet graph changed the message-edge count.")
    return graph


def build_official_nbfnet_model(
    *,
    nbfnet_root: str | Path,
    config: NBFNetModelConfig | None = None,
    device: str | torch.device = "cpu",
) -> torch.nn.Module:
    model_class = load_official_nbfnet_class(nbfnet_root)
    model = model_class(**(config or NBFNetModelConfig()).official_kwargs())
    return model.to(torch.device(device))


def score_endpoint_pair(
    model: torch.nn.Module,
    graph: Any,
    pair: NBFNetEndpointPair,
    *,
    batch_size: int,
    remove_training_targets: bool,
    detach_output: bool = False,
) -> torch.Tensor:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")

    def score_direction(edge_index: torch.Tensor) -> torch.Tensor:
        chunks = []
        for start in range(0, edge_index.size(1), batch_size):
            batch = edge_index[:, start : start + batch_size].to(device)
            kwargs: dict[str, Any] = {}
            if remove_training_targets:
                kwargs = {
                    "all_loss": torch.zeros((), dtype=torch.float32, device=device),
                    "metric": {},
                }
            logits = model(graph, batch[0], batch[1], **kwargs)
            flat_logits = logits.reshape(-1)
            chunks.append(flat_logits.detach() if detach_output else flat_logits)
        return torch.cat(chunks) if chunks else torch.empty(0, device=device)

    forward_logits = score_direction(pair.forward_edge_index)
    reverse_logits = score_direction(pair.reverse_edge_index)
    return pair.average_logits(forward_logits, reverse_logits)
