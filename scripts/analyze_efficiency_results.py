from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy import stats

from analyze_external_evaluation import discover_reports


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = PROJECT_ROOT / "results" / "revision_2026"
OUTPUT_JSON = RESULTS_ROOT / "efficiency_statistics.json"
OUTPUT_MD = RESULTS_ROOT / "efficiency_statistics.md"
MODELS = ("aslam", "aslam_ssmattn")
SEEDS = tuple(range(2, 12))
DATASETS = (
    ("DBLP", "dblp"),
    ("PubMed", "pubmed"),
    ("Amazon_Photo", "amazon_photo"),
    ("CoRA", "cora"),
    ("Twitch_EN", "twitch_en"),
    ("Coauthor_CS", "coauthor_cs"),
)


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def holm(values: Iterable[float]) -> list[float]:
    raw = [float(value) for value in values]
    order = sorted(range(len(raw)), key=raw.__getitem__)
    adjusted = [1.0] * len(raw)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(raw) - rank) * raw[index])
        adjusted[index] = min(running, 1.0)
    return adjusted


def paired_summary(baseline_values: list[float], proposed_values: list[float]) -> dict[str, Any]:
    baseline = np.asarray(baseline_values, dtype=np.float64)
    proposed = np.asarray(proposed_values, dtype=np.float64)
    delta = proposed - baseline
    count = int(delta.size)
    mean = float(delta.mean())
    std = float(delta.std(ddof=1)) if count > 1 else 0.0
    sem = std / math.sqrt(count) if count > 1 else 0.0
    critical = float(stats.t.ppf(0.975, count - 1)) if count > 1 else 0.0
    if np.allclose(delta, 0.0, atol=0.0, rtol=0.0):
        t_statistic, p_value = 0.0, 1.0
    else:
        result = stats.ttest_rel(proposed, baseline)
        t_statistic, p_value = float(result.statistic), float(result.pvalue)
    return {
        "n": count,
        "baseline_mean": float(baseline.mean()),
        "proposed_mean": float(proposed.mean()),
        "mean_delta": mean,
        "delta_ci95": [mean - critical * sem, mean + critical * sem],
        "cohen_dz": mean / std if std > 0.0 else 0.0,
        "paired_t": {"statistic": t_statistic, "p_raw": p_value, "p_holm": None},
        "baseline_values": baseline.tolist(),
        "proposed_values": proposed.tolist(),
    }


def static_training_records() -> dict[tuple[str, str, int], dict[str, float]]:
    records: dict[tuple[str, str, int], dict[str, float]] = {}
    split_hashes: dict[tuple[str, int], dict[str, str]] = {}
    for dataset, slug in DATASETS:
        for model in MODELS:
            for seed in SEEDS:
                path = RESULTS_ROOT / "efficiency_training" / slug / model / f"seed_{seed}.json"
                payload = load_json(path)
                run = payload["datasets"][dataset][model]["runs"][0]
                if int(run["seed"]) != seed:
                    raise RuntimeError(f"Seed mismatch: {path}")
                key = (dataset, seed)
                hashes = run.get("split_hashes")
                if key in split_hashes and split_hashes[key] != hashes:
                    raise RuntimeError(f"Efficiency split mismatch for {dataset}/seed_{seed}")
                split_hashes[key] = hashes
                efficiency = run["efficiency"]
                records[(dataset, model, seed)] = {
                    "parameters": float(efficiency["parameters"]),
                    "train_seconds": float(efficiency["train_seconds"]),
                    "peak_memory_bytes": float(efficiency["peak_memory_bytes"]),
                }
    return records


def inference_and_nf_records() -> tuple[
    dict[tuple[str, str, int], dict[str, float]],
    dict[tuple[str, str, int], dict[str, float]],
]:
    inference: dict[tuple[str, str, int], dict[str, float]] = {}
    nf_training: dict[tuple[str, str, int], dict[str, float]] = {}
    roots = [RESULTS_ROOT / f"efficiency_profile_{slug}_uncached" for _, slug in DATASETS]
    roots.append(RESULTS_ROOT / "nf_bot_iot_model_suite_formal_b16384")
    for root in roots:
        reports, _ = discover_reports(root)
        if len(reports) != 20:
            raise RuntimeError(f"Expected 20 efficiency reports under {root}")
        for report in reports:
            protocol = report["protocol"]
            efficiency = report["payload"]["efficiency"]
            if efficiency.get("timing_valid") is not True:
                raise RuntimeError(f"Invalid timing report: {report['source']}")
            dataset = str(protocol["dataset"])
            model = str(protocol["model"])
            seed = int(protocol["seed"])
            profile_name = (
                "symmetric_candidate_forward"
                if "symmetric_candidate_forward" in efficiency
                else "symmetric_end_to_end_candidate_forward"
            )
            profile = efficiency[profile_name]
            inference[(dataset, model, seed)] = {
                "p50_seconds": float(profile["p50_seconds"]),
                "p95_seconds": float(profile["p95_seconds"]),
                "edges_per_second_p50": float(profile["edges_per_second_p50"]),
                "peak_memory_bytes": float(profile["peak_memory_bytes"]),
                "parameters": float(efficiency["parameters"]),
            }
            if dataset == "NF-BoT-IoT":
                training = efficiency["training"]
                nf_training[(dataset, model, seed)] = {
                    "parameters": float(training["parameters"]),
                    "train_seconds": float(training["train_seconds"]),
                    "peak_memory_bytes": float(training["peak_memory_bytes"]),
                }
    return inference, nf_training


def aggregate(records: dict[tuple[str, str, int], dict[str, float]], scope: str) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], dict[str, dict[int, float]]] = defaultdict(
        lambda: {model: {} for model in MODELS}
    )
    for (dataset, model, seed), metrics in records.items():
        for metric, value in metrics.items():
            grouped[(dataset, metric)][model][seed] = value
    rows: list[dict[str, Any]] = []
    for (dataset, metric), models in sorted(grouped.items(), key=lambda item: item[0]):
        if tuple(sorted(models[MODELS[0]])) != SEEDS or tuple(sorted(models[MODELS[1]])) != SEEDS:
            raise RuntimeError(f"Efficiency seed coverage mismatch: {scope}/{dataset}/{metric}")
        row = {
            "scope": scope,
            "dataset": dataset,
            "metric": metric,
            **paired_summary(
                [models[MODELS[0]][seed] for seed in SEEDS],
                [models[MODELS[1]][seed] for seed in SEEDS],
            ),
        }
        rows.append(row)
    for metric in sorted({row["metric"] for row in rows}):
        family = [row for row in rows if row["metric"] == metric]
        adjusted = holm(row["paired_t"]["p_raw"] for row in family)
        for row, value in zip(family, adjusted):
            row["paired_t"]["p_holm"] = value
    return rows


def main() -> int:
    training = static_training_records()
    inference, nf_training = inference_and_nf_records()
    training.update(nf_training)
    if len(training) != 140 or len(inference) != 140:
        raise RuntimeError(
            f"Expected 140 paired-model records per scope, found training={len(training)}, inference={len(inference)}"
        )
    training_rows = aggregate(training, "training")
    inference_rows = aggregate(inference, "symmetric_end_to_end_inference")
    report = {
        "status": "pass",
        "schema_version": 1,
        "comparison": "aslam_ssmattn minus aslam",
        "seeds": list(SEEDS),
        "timing_policy": (
            "single CUDA process; identical dataset/model protocol; symmetric endpoint scoring; "
            "training and inference are aggregated only from timing_valid formal runs"
        ),
        "training": training_rows,
        "inference": inference_rows,
        "multiple_comparison_correction": {
            "method": "Holm",
            "family": "separate scope-and-metric diagnostic families across seven datasets",
        },
        "audit": {
            "dataset_count": 7,
            "models": list(MODELS),
            "training_record_count": len(training),
            "inference_record_count": len(inference),
        },
    }
    temporary = OUTPUT_JSON.with_name(f".{OUTPUT_JSON.name}.tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(OUTPUT_JSON)
    lines = [
        "# Formal Efficiency Statistics",
        "",
        "- Comparison: ASLAM-SSAF minus ASLAM over paired seeds 2–11.",
        "- Timing is retained only from isolated single-process runs marked timing_valid.",
        "",
        "| Scope | Dataset | Metric | ASLAM | ASLAM-SSAF | Delta | 95% CI | Holm p |",
        "| --- | --- | --- | ---: | ---: | ---: | --- | ---: |",
    ]
    for row in [*training_rows, *inference_rows]:
        low, high = row["delta_ci95"]
        lines.append(
            f"| {row['scope']} | {row['dataset']} | {row['metric']} | "
            f"{row['baseline_mean']:.6g} | {row['proposed_mean']:.6g} | "
            f"{row['mean_delta']:.6g} | [{low:.6g}, {high:.6g}] | "
            f"{row['paired_t']['p_holm']:.4g} |"
        )
    OUTPUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT_JSON}")
    print(f"Wrote {OUTPUT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
