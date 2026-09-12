from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_ROOT = Path(__file__).resolve().parent
for import_root in (PROJECT_ROOT, SCRIPT_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

import train as training
from config import build_parser
from factorial_ablation import FactorConfiguration, FactorialAblationWrapper
from models.aslam import ASLAMSSMAttn


def build_factorial_parser() -> argparse.ArgumentParser:
    parser = build_parser()
    parser.description = "Train or dry-run the external ASLAM-SSAF 2x2x2 factorial ablation."
    parser.set_defaults(
        model="aslam_ssmattn",
        results_dir="results/factorial_ablation",
        summary_name="factorial_ablation_summary.json",
        checkpoint_dir="results/factorial_checkpoints",
    )
    parser.add_argument(
        "--combinations",
        default="all",
        help=(
            "Factor codes in enhanced-backbone/SSAF-head/adaptive-gate order. "
            "Use 'all' or a comma-separated subset such as 000,111."
        ),
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--execute",
        action="store_true",
        help="Run from-scratch training. Without this flag the command performs only a dry-run.",
    )
    mode.add_argument("--dry-run", action="store_true", help="Run the lightweight wrapper self-check.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume a matching run from its incremental partial-state JSON.",
    )
    parser.add_argument(
        "--state-path",
        default=None,
        help="Optional partial-state JSON path. Defaults beside --summary_name.",
    )
    return parser


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _project_path(raw_path: str) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _atomic_save_json(payload: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f".{output_path.name}.tmp")
    temporary_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    temporary_path.replace(output_path)


def all_configurations() -> list[FactorConfiguration]:
    return [
        FactorConfiguration(*values)
        for values in itertools.product((False, True), repeat=3)
    ]


def parse_configurations(specification: str) -> list[FactorConfiguration]:
    if specification.strip().lower() == "all":
        return all_configurations()
    configurations: list[FactorConfiguration] = []
    seen: set[str] = set()
    for token in specification.split(","):
        configuration = FactorConfiguration.from_code(token)
        if configuration.code in seen:
            raise ValueError(f"Duplicate factor code: {configuration.code}")
        seen.add(configuration.code)
        configurations.append(configuration)
    if not configurations:
        raise ValueError("At least one factor combination is required")
    return configurations


def _execution_signature(
    args: argparse.Namespace,
    configurations: list[FactorConfiguration],
    datasets: list[str],
    seeds: list[int],
) -> dict[str, Any]:
    excluded = {
        "dry_run",
        "execute",
        "resume",
        "state_path",
        "summary_name",
    }
    return {
        "core_model_sha256": _sha256(PROJECT_ROOT / "models" / "aslam.py"),
        "configurations": [configuration.code for configuration in configurations],
        "datasets": datasets,
        "seeds": seeds,
        "arguments": {
            key: value for key, value in vars(args).items() if key not in excluded
        },
    }


def _configuration_summary(
    configuration: FactorConfiguration, runs: list[dict[str, Any]]
) -> dict[str, Any]:
    ordered_runs = sorted(runs, key=lambda item: item["seed"])
    summary: dict[str, Any] = {
        "factors": configuration.as_dict(),
        "runs": ordered_runs,
    }
    if ordered_runs:
        summary.update(
            {
                "test_auc": training.summarize_results(
                    [item["test"]["AUC"] for item in ordered_runs]
                ),
                "test_ap": training.summarize_results(
                    [item["test"]["AP"] for item in ordered_runs]
                ),
                "best_epoch": training.summarize_results(
                    [item["best_epoch"] for item in ordered_runs]
                ),
            }
        )
    return summary


def _load_resume_state(
    state_path: Path, execution_signature: dict[str, Any]
) -> dict[str, Any]:
    if not state_path.exists():
        raise FileNotFoundError(f"Resume state does not exist: {state_path}")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if state.get("schema_version") != 2:
        raise RuntimeError("Resume state has an unsupported schema version")
    if state.get("execution_signature") != execution_signature:
        raise RuntimeError(
            "Resume state does not match the requested datasets, seeds, factors, or arguments"
        )
    return state


def instantiate_wrapper(
    args: argparse.Namespace,
    configuration: FactorConfiguration,
    in_channels: int,
    heuristic_dim: int,
) -> FactorialAblationWrapper:
    core_model = ASLAMSSMAttn(
        in_channels=in_channels,
        hidden_channels=args.hidden_channels,
        num_layers=args.num_layers,
        heuristic_dim=heuristic_dim,
        dropout=args.dropout,
    )
    return FactorialAblationWrapper(
        core_model=core_model,
        configuration=configuration,
        hidden_channels=args.hidden_channels,
        dropout=args.dropout,
    )


def _tiny_inputs(
    in_channels: int, heuristic_dim: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    node_features = torch.randn(6, in_channels)
    edge_index = torch.tensor(
        [
            [0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 0],
            [1, 0, 2, 1, 3, 2, 4, 3, 5, 4, 0, 5],
        ],
        dtype=torch.long,
    )
    edge_label_index = torch.tensor(
        [[0, 1, 2, 4], [2, 3, 5, 0]],
        dtype=torch.long,
    )
    heuristics = torch.randn(edge_label_index.size(1), heuristic_dim)
    return node_features, edge_index, edge_label_index, heuristics


def run_dry_check() -> dict[str, Any]:
    in_channels = 8
    hidden_channels = 8
    heuristic_dim = 8
    num_layers = 2
    dropout = 0.0
    torch.manual_seed(20260816)
    inputs = _tiny_inputs(in_channels=in_channels, heuristic_dim=heuristic_dim)

    default_core = ASLAMSSMAttn(
        in_channels=in_channels,
        hidden_channels=hidden_channels,
        num_layers=num_layers,
        heuristic_dim=heuristic_dim,
        dropout=dropout,
    )
    default_wrapper = FactorialAblationWrapper(
        core_model=default_core,
        configuration=FactorConfiguration(True, True, True),
        hidden_channels=hidden_channels,
        dropout=dropout,
    )
    default_core.eval()
    default_wrapper.eval()
    with torch.no_grad():
        direct_outputs = default_core(*inputs)
        wrapped_outputs = default_wrapper(*inputs)
    exact_default_match = all(
        torch.equal(direct, wrapped) for direct, wrapped in zip(direct_outputs, wrapped_outputs)
    )
    default_parameter_match = (
        default_wrapper.total_parameter_count()
        == default_wrapper.active_parameter_count()
        == sum(parameter.numel() for parameter in default_core.parameters())
    )

    cell_reports = []
    all_cells_pass = True
    for cell_index, configuration in enumerate(all_configurations()):
        torch.manual_seed(20260900 + cell_index)
        core_model = ASLAMSSMAttn(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            num_layers=num_layers,
            heuristic_dim=heuristic_dim,
            dropout=dropout,
        )
        wrapper = FactorialAblationWrapper(
            core_model=core_model,
            configuration=configuration,
            hidden_channels=hidden_channels,
            dropout=dropout,
        )
        wrapper.train()
        outputs = wrapper(*inputs)
        shape_match = all(output.shape == (inputs[2].size(1),) for output in outputs)
        finite = all(torch.isfinite(output).all().item() for output in outputs)
        loss = sum(output.square().mean() for output in outputs)
        loss.backward()
        active_without_gradient = [
            name
            for name, parameter in wrapper.named_parameters()
            if parameter.requires_grad and parameter.grad is None
        ]
        inactive_with_gradient = [
            name
            for name, parameter in wrapper.named_parameters()
            if not parameter.requires_grad and parameter.grad is not None
        ]
        cell_pass = (
            shape_match
            and finite
            and not active_without_gradient
            and not inactive_with_gradient
        )
        all_cells_pass = all_cells_pass and cell_pass
        cell_reports.append(
            {
                **configuration.as_dict(),
                "status": "pass" if cell_pass else "fail",
                "shape_match": shape_match,
                "finite": finite,
                "total_parameters": wrapper.total_parameter_count(),
                "active_parameters": wrapper.active_parameter_count(),
                "active_without_gradient": active_without_gradient,
                "inactive_with_gradient": inactive_with_gradient,
            }
        )

    status = "pass" if exact_default_match and default_parameter_match and all_cells_pass else "fail"
    return {
        "status": status,
        "default_configuration": "111",
        "default_delegation_exact_match": exact_default_match,
        "default_parameter_count_match": default_parameter_match,
        "factor_semantics": FactorialAblationWrapper.FACTOR_SEMANTICS,
        "cells": cell_reports,
    }


def _run_training_cell(
    args: argparse.Namespace,
    dataset_name: str,
    configuration: FactorConfiguration,
    run_seed: int,
    device: torch.device,
) -> dict[str, Any]:
    cell_arguments = argparse.Namespace(**vars(args))
    cell_arguments.model = configuration.variant_name
    cell_arguments.factor_enhanced_backbone = configuration.enhanced_backbone
    cell_arguments.factor_ssaf_head = configuration.ssaf_head
    cell_arguments.factor_adaptive_gate = configuration.adaptive_gate
    created_models: list[FactorialAblationWrapper] = []
    original_factory = training.instantiate_model

    def factorial_factory(
        args: argparse.Namespace,
        model_name: str,
        in_channels: int,
        heuristic_dim: int,
    ) -> FactorialAblationWrapper:
        if model_name != configuration.variant_name:
            raise RuntimeError(
                f"Unexpected model name {model_name!r}; expected {configuration.variant_name!r}"
            )
        wrapper = instantiate_wrapper(
            args=args,
            configuration=configuration,
            in_channels=in_channels,
            heuristic_dim=heuristic_dim,
        )
        created_models.append(wrapper)
        return wrapper

    training.instantiate_model = factorial_factory
    try:
        run = training.run_single_dataset(
            args=cell_arguments,
            dataset_name=dataset_name,
            model_name=configuration.variant_name,
            run_seed=run_seed,
            device=device,
        )
    finally:
        training.instantiate_model = original_factory
    if len(created_models) != 1:
        raise RuntimeError(f"Expected one wrapper instance, found {len(created_models)}")
    wrapper = created_models[0]
    run["factorial"] = wrapper.factor_metadata()
    run["efficiency"]["active_parameters"] = wrapper.active_parameter_count()
    run["efficiency"]["inactive_parameters"] = (
        wrapper.total_parameter_count() - wrapper.active_parameter_count()
    )
    return run


def run_factorial_training(
    args: argparse.Namespace,
    configurations: list[FactorConfiguration],
    state_path: Path,
) -> dict[str, Any]:
    device = training.resolve_device(args.device)
    training.seed_everything(args.seed)
    datasets = [item.strip() for item in args.datasets.split(",") if item.strip()]
    if not datasets:
        raise ValueError("--datasets must contain at least one dataset")
    seeds = [args.seed + run_index for run_index in range(args.runs)]
    execution_signature = _execution_signature(args, configurations, datasets, seeds)
    if args.resume:
        results = _load_resume_state(state_path, execution_signature)
    else:
        if state_path.exists():
            raise FileExistsError(
                f"Partial state already exists: {state_path}. Use --resume or choose a new path."
            )
        results = {
            "schema_version": 2,
            "experiment": "aslam_ssaf_factorial_2x2x2",
            "status": "running",
            "core_model_path": "models/aslam.py",
            "core_model_sha256": execution_signature["core_model_sha256"],
            "factor_semantics": FactorialAblationWrapper.FACTOR_SEMANTICS,
            "execution_signature": execution_signature,
            "args": vars(args),
            "device": str(device),
            "completed_cells": 0,
            "total_cells": len(datasets) * len(configurations) * len(seeds),
            "elapsed_seconds": 0.0,
            "datasets": {},
        }
        _atomic_save_json(results, state_path)

    previous_elapsed = float(results.get("elapsed_seconds", 0.0))
    started = time.time()
    for dataset_name in datasets:
        print(f"\n=== Factorial dataset: {dataset_name} ===")
        dataset_results = results["datasets"].setdefault(dataset_name, {})
        split_references: dict[int, dict[str, str]] = {}
        for saved_configuration in dataset_results.values():
            for saved_run in saved_configuration.get("runs", []):
                saved_seed = int(saved_run["seed"])
                reference = split_references.setdefault(
                    saved_seed, saved_run["split_hashes"]
                )
                if saved_run["split_hashes"] != reference:
                    raise RuntimeError(
                        f"Saved factorial split mismatch for dataset={dataset_name}, "
                        f"seed={saved_seed}"
                    )
        for configuration in configurations:
            saved_summary = dataset_results.get(configuration.variant_name, {})
            runs = list(saved_summary.get("runs", []))
            runs_by_seed = {int(run["seed"]): run for run in runs}
            if len(runs_by_seed) != len(runs):
                raise RuntimeError(
                    f"Duplicate saved seed for dataset={dataset_name}, "
                    f"variant={configuration.variant_name}"
                )
            unexpected_seeds = sorted(set(runs_by_seed) - set(seeds))
            if unexpected_seeds:
                raise RuntimeError(
                    f"Unexpected saved seeds for dataset={dataset_name}, "
                    f"variant={configuration.variant_name}: {unexpected_seeds}"
                )
            for run_seed in seeds:
                if run_seed in runs_by_seed:
                    print(
                        f"Skipping completed dataset={dataset_name}, "
                        f"variant={configuration.variant_name}, seed={run_seed}"
                    )
                    continue
                print(
                    f"Running dataset={dataset_name}, variant={configuration.variant_name}, "
                    f"seed={run_seed}"
                )
                run = _run_training_cell(
                    args=args,
                    dataset_name=dataset_name,
                    configuration=configuration,
                    run_seed=run_seed,
                    device=device,
                )
                reference = split_references.setdefault(run_seed, run["split_hashes"])
                if run["split_hashes"] != reference:
                    raise RuntimeError(
                        f"Factorial split mismatch for dataset={dataset_name}, seed={run_seed}"
                    )
                runs.append(run)
                dataset_results[configuration.variant_name] = _configuration_summary(
                    configuration, runs
                )
                results["completed_cells"] = sum(
                    len(cell.get("runs", []))
                    for saved_dataset in results["datasets"].values()
                    for cell in saved_dataset.values()
                )
                results["elapsed_seconds"] = previous_elapsed + (time.time() - started)
                _atomic_save_json(results, state_path)
            dataset_results[configuration.variant_name] = _configuration_summary(
                configuration, runs
            )
    results["completed_cells"] = sum(
        len(cell.get("runs", []))
        for saved_dataset in results["datasets"].values()
        for cell in saved_dataset.values()
    )
    results["elapsed_seconds"] = previous_elapsed + (time.time() - started)
    if results["completed_cells"] != results["total_cells"]:
        raise RuntimeError(
            f"Factorial run ended with {results['completed_cells']}/"
            f"{results['total_cells']} completed cells"
        )
    results["status"] = "completed"
    _atomic_save_json(results, state_path)
    return results


def main() -> int:
    parser = build_factorial_parser()
    args = parser.parse_args()
    if args.model != "aslam_ssmattn":
        parser.error("This entry always wraps ASLAMSSMAttn; do not override --model.")
    try:
        configurations = parse_configurations(args.combinations)
    except ValueError as exc:
        parser.error(str(exc))

    if not args.execute:
        report = run_dry_check()
        print(json.dumps(report, indent=2))
        return 0 if report["status"] == "pass" else 1

    args.root = str(_project_path(args.root).resolve())
    args.results_dir = str(_project_path(args.results_dir).resolve())
    args.checkpoint_dir = str(_project_path(args.checkpoint_dir).resolve())
    output_path = Path(args.results_dir) / args.summary_name
    state_path = (
        _project_path(args.state_path).resolve()
        if args.state_path
        else output_path.with_name(f"{output_path.stem}.partial{output_path.suffix}")
    )
    results = run_factorial_training(
        args=args,
        configurations=configurations,
        state_path=state_path,
    )
    _atomic_save_json(results, output_path)
    print(f"\nSaved factorial summary to {output_path}")
    print(f"Incremental state retained at {state_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
