from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS = (
    {
        "display_name": "DBLP",
        "source_key": "DBLP",
        "filename": "revision_2026/formal_training/formal_dblp_compare_checkpointed.json",
    },
    {
        "display_name": "PubMed",
        "source_key": "PubMed",
        "filename": "revision_2026/formal_training/formal_pubmed_compare_checkpointed.json",
    },
    {
        "display_name": "Coauthor CS",
        "source_key": "Coauthor_CS",
        "filename": "revision_2026/formal_training/formal_coauthor_cs_compare_checkpointed.json",
    },
    {
        "display_name": "Amazon Photo",
        "source_key": "Amazon_Photo",
        "filename": "revision_2026/formal_amazon_photo_paired_compare_runs10_epochs401_pat20_seed2_h64_b16384.json",
    },
    {
        "display_name": "CoRA",
        "source_key": "CoRA",
        "filename": "revision_2026/formal_training/formal_cora_raw_compare_checkpointed.json",
    },
    {
        "display_name": "Twitch-EN",
        "source_key": "Twitch_EN",
        "filename": "revision_2026/formal_training/formal_twitch_en_compare_checkpointed.json",
    },
)
METRICS = ("AUC", "AP")
EFFICIENCY_FIELDS = ("parameters", "train_seconds", "peak_memory_bytes")
MODEL_LABELS = {
    "aslam": "ASLAM",
    "aslam_ssmattn": "ASLAM-SSAF",
}
MIB_BYTES = 1024**2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Recompute paired ASLAM seed-wise statistics.")
    parser.add_argument("--results-root", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument(
        "--output-json",
        type=Path,
        default=PROJECT_ROOT / "results" / "revision_2026" / "paired_statistics.json",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=PROJECT_ROOT / "results" / "revision_2026" / "paired_statistics.md",
    )
    return parser


def holm_adjust(p_values: list[float]) -> list[float]:
    count = len(p_values)
    order = np.argsort(np.asarray(p_values, dtype=np.float64))
    adjusted = np.empty(count, dtype=np.float64)
    running_max = 0.0
    for rank, original_index in enumerate(order):
        candidate = (count - rank) * p_values[int(original_index)]
        running_max = max(running_max, candidate)
        adjusted[int(original_index)] = min(running_max, 1.0)
    return adjusted.tolist()


def load_pairs(results_root: Path, dataset_spec: dict[str, str], metric: str) -> dict[str, Any]:
    from scipy import stats

    source_path = results_root / dataset_spec["filename"]
    payload = json.loads(source_path.read_text(encoding="utf-8"))
    dataset_payload = payload["datasets"][dataset_spec["source_key"]]
    baseline_runs = dataset_payload["aslam"]["runs"]
    proposed_runs = dataset_payload["aslam_ssmattn"]["runs"]
    base_seed = int(payload["args"]["seed"])
    declared_runs = int(payload["args"]["runs"])

    if len(baseline_runs) != len(proposed_runs):
        raise ValueError(f"Run-count mismatch in {source_path}")
    if len(baseline_runs) != declared_runs:
        raise ValueError(
            f"Expected {declared_runs} runs but found {len(baseline_runs)} in {source_path}"
        )

    paired_values = []
    for run_index, (baseline_run, proposed_run) in enumerate(zip(baseline_runs, proposed_runs)):
        inferred_seed = base_seed + run_index
        baseline_seed = baseline_run.get("seed")
        proposed_seed = proposed_run.get("seed")
        if baseline_seed is None or proposed_seed is None:
            raise ValueError(f"Missing explicit paired seed at run {run_index} in {source_path}")
        if int(baseline_seed) != int(proposed_seed):
            raise ValueError(
                f"Paired seed mismatch at run {run_index} in {source_path}: "
                f"{baseline_seed} != {proposed_seed}"
            )
        seed = int(baseline_seed)
        if seed != inferred_seed:
            raise ValueError(
                f"Unexpected seed order at run {run_index} in {source_path}: "
                f"expected {inferred_seed}, found {seed}"
            )
        baseline_hashes = baseline_run.get("split_hashes")
        proposed_hashes = proposed_run.get("split_hashes")
        if not baseline_hashes or not proposed_hashes:
            raise ValueError(f"Missing split fingerprints at seed {seed} in {source_path}")
        if baseline_hashes != proposed_hashes:
            raise ValueError(f"Paired split mismatch at seed {seed} in {source_path}")
        baseline_value = float(baseline_run["test"][metric])
        proposed_value = float(proposed_run["test"][metric])
        paired_values.append(
            {
                "run_index": run_index,
                "inferred_seed": seed,
                "baseline": baseline_value,
                "proposed": proposed_value,
                "delta": proposed_value - baseline_value,
            }
        )

    baseline = np.asarray([item["baseline"] for item in paired_values], dtype=np.float64)
    proposed = np.asarray([item["proposed"] for item in paired_values], dtype=np.float64)
    deltas = proposed - baseline
    sample_size = deltas.size
    delta_mean = float(deltas.mean())
    delta_sd = float(deltas.std(ddof=1))
    standard_error = delta_sd / math.sqrt(sample_size)
    critical_value = float(stats.t.ppf(0.975, df=sample_size - 1))
    ci_low = delta_mean - critical_value * standard_error
    ci_high = delta_mean + critical_value * standard_error
    cohens_dz = delta_mean / delta_sd if delta_sd > 0.0 else math.inf
    paired_t = stats.ttest_rel(proposed, baseline)
    wilcoxon = stats.wilcoxon(
        proposed,
        baseline,
        alternative="two-sided",
        zero_method="wilcox",
    )
    positive_seeds = [item["inferred_seed"] for item in paired_values if item["delta"] > 0.0]

    return {
        "dataset": dataset_spec["display_name"],
        "source_dataset_key": dataset_spec["source_key"],
        "source_file": str(source_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "metric": metric,
        "seed_source": "explicit",
        "seeds": [item["inferred_seed"] for item in paired_values],
        "n": int(sample_size),
        "baseline_mean": float(baseline.mean()),
        "proposed_mean": float(proposed.mean()),
        "delta_mean": delta_mean,
        "delta_sd": delta_sd,
        "delta_95_ci": [float(ci_low), float(ci_high)],
        "cohens_dz": float(cohens_dz),
        "paired_t": {
            "statistic": float(paired_t.statistic),
            "p_raw": float(paired_t.pvalue),
        },
        "wilcoxon": {
            "statistic": float(wilcoxon.statistic),
            "p_raw": float(wilcoxon.pvalue),
        },
        "positive_seed_count": len(positive_seeds),
        "positive_seeds": positive_seeds,
        "paired_values": paired_values,
    }


def bytes_to_mib(value: float) -> float:
    return float(value) / MIB_BYTES


def _source_label(source_path: Path) -> str:
    try:
        source_label = source_path.resolve().relative_to(PROJECT_ROOT.resolve())
    except ValueError:
        source_label = source_path.resolve()
    return str(source_label).replace("\\", "/")


def _require_efficiency_value(
    run: dict[str, Any],
    field: str,
    *,
    model_label: str,
    seed: int,
    source_path: Path,
) -> int | float:
    efficiency = run.get("efficiency")
    if not isinstance(efficiency, dict):
        raise ValueError(
            f"Missing efficiency block for {model_label} at seed {seed} in {source_path}"
        )
    if field not in efficiency:
        raise ValueError(
            f"Missing efficiency.{field} for {model_label} at seed {seed} in {source_path}"
        )
    value = efficiency[field]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"Invalid efficiency.{field} for {model_label} at seed {seed} in {source_path}"
        )
    numeric_value = float(value)
    if not math.isfinite(numeric_value) or numeric_value <= 0.0:
        raise ValueError(
            f"Non-positive efficiency.{field} for {model_label} at seed {seed} in {source_path}"
        )
    if field in {"parameters", "peak_memory_bytes"}:
        if not numeric_value.is_integer():
            raise ValueError(
                f"Non-integer efficiency.{field} for {model_label} at seed {seed} in {source_path}"
            )
        return int(numeric_value)
    return numeric_value


def _summarize_values(
    seeds: list[int],
    values: list[int | float],
    unit: str,
) -> dict[str, Any]:
    numeric_values = np.asarray(values, dtype=np.float64)
    sample_std = float(numeric_values.std(ddof=1)) if numeric_values.size > 1 else 0.0
    return {
        "unit": unit,
        "per_seed": [
            {"seed": int(seed), "value": value}
            for seed, value in zip(seeds, values)
        ],
        "mean": float(numeric_values.mean()),
        "std": sample_std,
    }


def _add_mib_values(summary: dict[str, Any]) -> None:
    summary["display_unit"] = "MiB"
    summary["mean_mib"] = bytes_to_mib(summary["mean"])
    summary["std_mib"] = bytes_to_mib(summary["std"])
    for item in summary["per_seed"]:
        item["value_mib"] = bytes_to_mib(item["value"])


def summarize_efficiency_runs(
    dataset_spec: dict[str, str],
    source_path: Path,
    baseline_runs: list[dict[str, Any]],
    proposed_runs: list[dict[str, Any]],
    *,
    base_seed: int,
    declared_runs: int,
) -> dict[str, Any]:
    if len(baseline_runs) != len(proposed_runs):
        raise ValueError(f"Run-count mismatch in {source_path}")
    if len(baseline_runs) != declared_runs:
        raise ValueError(
            f"Expected {declared_runs} runs but found {len(baseline_runs)} in {source_path}"
        )

    seeds: list[int] = []
    model_values: dict[str, dict[str, list[int | float]]] = {
        model_key: {field: [] for field in EFFICIENCY_FIELDS}
        for model_key in MODEL_LABELS
    }
    for run_index, (baseline_run, proposed_run) in enumerate(zip(baseline_runs, proposed_runs)):
        inferred_seed = base_seed + run_index
        baseline_seed = baseline_run.get("seed")
        proposed_seed = proposed_run.get("seed")
        if baseline_seed is None or proposed_seed is None:
            raise ValueError(f"Missing explicit paired seed at run {run_index} in {source_path}")
        if int(baseline_seed) != int(proposed_seed):
            raise ValueError(
                f"Paired seed mismatch at run {run_index} in {source_path}: "
                f"{baseline_seed} != {proposed_seed}"
            )
        seed = int(baseline_seed)
        if seed != inferred_seed:
            raise ValueError(
                f"Unexpected seed order at run {run_index} in {source_path}: "
                f"expected {inferred_seed}, found {seed}"
            )
        baseline_hashes = baseline_run.get("split_hashes")
        proposed_hashes = proposed_run.get("split_hashes")
        if not baseline_hashes or not proposed_hashes:
            raise ValueError(f"Missing split fingerprints at seed {seed} in {source_path}")
        if baseline_hashes != proposed_hashes:
            raise ValueError(f"Paired split mismatch at seed {seed} in {source_path}")

        seeds.append(seed)
        for model_key, run in (
            ("aslam", baseline_run),
            ("aslam_ssmattn", proposed_run),
        ):
            for field in EFFICIENCY_FIELDS:
                model_values[model_key][field].append(
                    _require_efficiency_value(
                        run,
                        field,
                        model_label=MODEL_LABELS[model_key],
                        seed=seed,
                        source_path=source_path,
                    )
                )

    for model_key, label in MODEL_LABELS.items():
        parameter_values = model_values[model_key]["parameters"]
        if len(set(parameter_values)) != 1:
            raise ValueError(
                f"Parameter count must be constant across seeds for {label} in {source_path}: "
                f"{parameter_values}"
            )

    models: dict[str, dict[str, Any]] = {}
    for model_key in MODEL_LABELS:
        parameters = _summarize_values(
            seeds,
            model_values[model_key]["parameters"],
            "count",
        )
        parameters["constant_value"] = model_values[model_key]["parameters"][0]
        train_seconds = _summarize_values(
            seeds,
            model_values[model_key]["train_seconds"],
            "seconds",
        )
        peak_memory = _summarize_values(
            seeds,
            model_values[model_key]["peak_memory_bytes"],
            "bytes",
        )
        _add_mib_values(peak_memory)
        models[model_key] = {
            "label": MODEL_LABELS[model_key],
            "parameters": parameters,
            "train_seconds": train_seconds,
            "peak_memory_bytes": peak_memory,
        }

    comparisons: dict[str, Any] = {}
    for field in EFFICIENCY_FIELDS:
        baseline_values = model_values["aslam"][field]
        proposed_values = model_values["aslam_ssmattn"][field]
        differences = [
            proposed - baseline
            for baseline, proposed in zip(baseline_values, proposed_values)
        ]
        ratios = [
            proposed / baseline
            for baseline, proposed in zip(baseline_values, proposed_values)
        ]
        unit = {
            "parameters": "count",
            "train_seconds": "seconds",
            "peak_memory_bytes": "bytes",
        }[field]
        paired_difference = _summarize_values(seeds, differences, unit)
        relative_multiplier = _summarize_values(seeds, ratios, "x")
        if field == "peak_memory_bytes":
            _add_mib_values(paired_difference)
        comparisons[field] = {
            "direction": "ASLAM-SSAF minus/divided-by ASLAM",
            "paired_difference": paired_difference,
            "relative_multiplier": relative_multiplier,
        }

    return {
        "dataset": dataset_spec["display_name"],
        "source_dataset_key": dataset_spec["source_key"],
        "source_file": _source_label(source_path),
        "seeds": seeds,
        "n": len(seeds),
        "models": models,
        "comparisons": comparisons,
    }


def load_efficiency(results_root: Path, dataset_spec: dict[str, str]) -> dict[str, Any]:
    source_path = results_root / dataset_spec["filename"]
    payload = json.loads(source_path.read_text(encoding="utf-8"))
    dataset_payload = payload["datasets"][dataset_spec["source_key"]]
    return summarize_efficiency_runs(
        dataset_spec,
        source_path,
        dataset_payload["aslam"]["runs"],
        dataset_payload["aslam_ssmattn"]["runs"],
        base_seed=int(payload["args"]["seed"]),
        declared_runs=int(payload["args"]["runs"]),
    )


def format_number(value: float, digits: int = 6) -> str:
    return f"{value:.{digits}f}"


def format_p(value: float) -> str:
    if value < 0.0001:
        return f"{value:.2e}"
    return f"{value:.4f}"


def format_mean_std(summary: dict[str, Any], digits: int = 3) -> str:
    return f"{summary['mean']:.{digits}f} +/- {summary['std']:.{digits}f}"


def format_mib_mean_std(summary: dict[str, Any], digits: int = 2) -> str:
    return f"{summary['mean_mib']:.{digits}f} +/- {summary['std_mib']:.{digits}f}"


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Paired Seed-wise Statistics",
        "",
        "- Delta direction: ASLAM-SSAF minus ASLAM.",
        "- Every corrected run must store an explicit seed and matching ASLAM/ASLAM-SSAF split fingerprints.",
        "- The legacy `amz_Photo` result is excluded; **Coauthor CS** is rerun under its corrected identity.",
        "- **Amazon Photo** denotes the genuine 7,650-node dataset and is reported only from the corrected rerun.",
        "- The 95% confidence interval is the two-sided t interval of the paired seed-wise deltas.",
        f"- Holm adjustment is applied jointly to {report['multiple_comparison_correction']['test_count']} paired t-test p-values ({report['multiple_comparison_correction']['family']}).",
        "- Wilcoxon p-values are reported as an unadjusted nonparametric sensitivity analysis.",
        "",
        "| Dataset | Metric | ASLAM | ASLAM-SSAF | Mean delta | Delta 95% CI | Cohen dz | Paired t | Raw p | Holm p | Wilcoxon W | Wilcoxon p | Positive seeds |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in report["results"]:
        ci_low, ci_high = item["delta_95_ci"]
        positive = ", ".join(str(seed) for seed in item["positive_seeds"])
        lines.append(
            "| {dataset} | {metric} | {baseline} | {proposed} | {delta} | [{ci_low}, {ci_high}] | "
            "{dz} | {t_stat} | {p_raw} | {p_holm} | {w_stat} | {w_p} | {count}/{n} ({seeds}) |".format(
                dataset=item["dataset"],
                metric=item["metric"],
                baseline=format_number(item["baseline_mean"]),
                proposed=format_number(item["proposed_mean"]),
                delta=format_number(item["delta_mean"]),
                ci_low=format_number(ci_low),
                ci_high=format_number(ci_high),
                dz=format_number(item["cohens_dz"], digits=3),
                t_stat=format_number(item["paired_t"]["statistic"], digits=3),
                p_raw=format_p(item["paired_t"]["p_raw"]),
                p_holm=format_p(item["paired_t"]["p_holm"]),
                w_stat=format_number(item["wilcoxon"]["statistic"], digits=1),
                w_p=format_p(item["wilcoxon"]["p_raw"]),
                count=item["positive_seed_count"],
                n=item["n"],
                seeds=positive or "none",
            )
        )
    lines.extend(
        [
            "",
            "## Efficiency Descriptives",
            "",
            "- Training efficiency is summarized over the same paired seeds as AUC/AP.",
            "- Values are descriptive only: no efficiency hypothesis tests or significance claims are made.",
            "- Paired differences are ASLAM-SSAF minus ASLAM; relative multipliers are ASLAM-SSAF divided by ASLAM.",
            "- Peak training memory is stored in bytes and displayed below in MiB (1 MiB = 1,048,576 bytes).",
            "",
            "| Dataset | ASLAM parameters | ASLAM-SSAF parameters | Parameter delta | Parameter multiplier |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for item in report["efficiency"]["results"]:
        baseline_parameters = item["models"]["aslam"]["parameters"]["constant_value"]
        proposed_parameters = item["models"]["aslam_ssmattn"]["parameters"]["constant_value"]
        parameter_comparison = item["comparisons"]["parameters"]
        lines.append(
            "| {dataset} | {baseline:,} | {proposed:,} | {difference:+.0f} | {ratio:.3f}x |".format(
                dataset=item["dataset"],
                baseline=baseline_parameters,
                proposed=proposed_parameters,
                difference=parameter_comparison["paired_difference"]["mean"],
                ratio=parameter_comparison["relative_multiplier"]["mean"],
            )
        )
    lines.extend(
        [
            "",
            "| Dataset | Measure | ASLAM mean +/- SD | ASLAM-SSAF mean +/- SD | Paired delta mean +/- SD | Relative multiplier mean +/- SD |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for item in report["efficiency"]["results"]:
        baseline = item["models"]["aslam"]
        proposed = item["models"]["aslam_ssmattn"]
        comparisons = item["comparisons"]
        lines.append(
            "| {dataset} | Train seconds | {baseline} | {proposed} | {difference} | {ratio}x |".format(
                dataset=item["dataset"],
                baseline=format_mean_std(baseline["train_seconds"]),
                proposed=format_mean_std(proposed["train_seconds"]),
                difference=format_mean_std(
                    comparisons["train_seconds"]["paired_difference"]
                ),
                ratio=format_mean_std(
                    comparisons["train_seconds"]["relative_multiplier"]
                ),
            )
        )
        lines.append(
            "| {dataset} | Peak training memory (MiB) | {baseline} | {proposed} | {difference} | {ratio}x |".format(
                dataset=item["dataset"],
                baseline=format_mib_mean_std(baseline["peak_memory_bytes"]),
                proposed=format_mib_mean_std(proposed["peak_memory_bytes"]),
                difference=format_mib_mean_std(
                    comparisons["peak_memory_bytes"]["paired_difference"]
                ),
                ratio=format_mean_std(
                    comparisons["peak_memory_bytes"]["relative_multiplier"]
                ),
            )
        )
    lines.extend(
        [
            "",
            "## Audit Notes",
            "",
            "Only corrected reruns with explicit run-level seeds and matching split fingerprints are included. Legacy files are excluded from inferential statistics.",
            "",
            "Relabeling `amz_Photo` as Coauthor CS corrects dataset identity only. It does not rerun or otherwise alter the underlying experiment values.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = build_parser().parse_args()
    args.results_root = args.results_root.resolve()
    results = [
        load_pairs(args.results_root, dataset_spec, metric)
        for dataset_spec in DATASETS
        for metric in METRICS
    ]
    holm_p_values = holm_adjust([item["paired_t"]["p_raw"] for item in results])
    for item, adjusted_p in zip(results, holm_p_values):
        item["paired_t"]["p_holm"] = adjusted_p
    efficiency_results = [
        load_efficiency(args.results_root, dataset_spec)
        for dataset_spec in DATASETS
    ]

    report = {
        "comparison": "ASLAM-SSAF minus ASLAM",
        "seed_handling": {
            "preferred": "explicit run-level seed",
            "validation": "paired seeds and split fingerprints must match and follow the declared run order",
        },
        "dataset_relabel": {
            "source_key": "Coauthor_CS",
            "legacy_key": "amz_Photo",
            "display_name": "Coauthor CS",
            "scope": "Legacy values are excluded; Coauthor CS is rerun under the corrected identity.",
        },
        "multiple_comparison_correction": {
            "method": "Holm",
            "family": f"{len(DATASETS)} datasets x {len(METRICS)} metrics",
            "test_count": len(results),
        },
        "results": results,
        "efficiency": {
            "comparison": "ASLAM-SSAF minus/divided-by ASLAM",
            "scope": "Training only",
            "statistics": "Descriptive mean and sample standard deviation over paired seeds",
            "statistical_tests": "none",
            "results": efficiency_results,
        },
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    args.output_md.write_text(render_markdown(report), encoding="utf-8")
    print(f"Wrote {args.output_json}")
    print(f"Wrote {args.output_md}")


if __name__ == "__main__":
    main()
