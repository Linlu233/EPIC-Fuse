from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy import stats


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = PROJECT_ROOT / "results" / "revision_2026"
FACTORIAL_ROOT = RESULTS_ROOT / "factorial_ablation"
OUTPUT_JSON = RESULTS_ROOT / "factorial_statistics.json"
OUTPUT_MD = RESULTS_ROOT / "factorial_statistics.md"
CORE_SHA256 = "8117927C0327D4E2E3191ED2366214ED2D771E7221BF4B7B1850DDB07E682153"
DATASETS = (
    ("DBLP", "dblp"),
    ("PubMed", "pubmed"),
    ("Amazon_Photo", "amazon_photo"),
    ("CoRA", "cora"),
    ("Twitch_EN", "twitch_en"),
    ("Coauthor_CS", "coauthor_cs"),
)
FACTORS = ("enhanced_backbone", "ssaf_head", "adaptive_gate")
METRICS = ("AUC", "AP")
SEEDS = tuple(range(2, 12))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected object: {path}")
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


def paired_summary(off_values: list[float], on_values: list[float]) -> dict[str, Any]:
    off = np.asarray(off_values, dtype=np.float64)
    on = np.asarray(on_values, dtype=np.float64)
    delta = on - off
    count = int(delta.size)
    mean = float(delta.mean())
    std = float(delta.std(ddof=1)) if count > 1 else 0.0
    sem = std / math.sqrt(count) if count > 1 else 0.0
    critical = float(stats.t.ppf(0.975, count - 1)) if count > 1 else 0.0
    if np.allclose(delta, 0.0, atol=0.0, rtol=0.0):
        t_statistic, p_value = 0.0, 1.0
        wilcoxon_statistic, wilcoxon_p = 0.0, 1.0
    else:
        paired_t = stats.ttest_rel(on, off)
        t_statistic, p_value = float(paired_t.statistic), float(paired_t.pvalue)
        try:
            wilcoxon = stats.wilcoxon(on, off, zero_method="wilcox")
            wilcoxon_statistic, wilcoxon_p = float(wilcoxon.statistic), float(wilcoxon.pvalue)
        except ValueError:
            wilcoxon_statistic, wilcoxon_p = 0.0, 1.0
    return {
        "n": count,
        "off_mean": float(off.mean()),
        "on_mean": float(on.mean()),
        "mean_delta": mean,
        "delta_std": std,
        "delta_ci95": [mean - critical * sem, mean + critical * sem],
        "cohen_dz": mean / std if std > 0.0 else 0.0,
        "paired_t": {"statistic": t_statistic, "p_raw": p_value, "p_holm": None},
        "wilcoxon": {"statistic": wilcoxon_statistic, "p_raw": wilcoxon_p},
        "positive_seeds": int(np.count_nonzero(delta > 0.0)),
        "deltas": delta.tolist(),
    }


def code_from_cell(cell: dict[str, Any]) -> str:
    factors = cell.get("factors", {})
    code = str(factors.get("code", ""))
    if len(code) != 3 or any(character not in "01" for character in code):
        raise ValueError(f"Invalid factorial code: {code}")
    return code


def main() -> int:
    if sha256(PROJECT_ROOT / "models" / "aslam.py") != CORE_SHA256:
        raise RuntimeError("Frozen core hash mismatch")
    datasets_output: dict[str, Any] = {}
    main_effect_rows: list[dict[str, Any]] = []
    simple_effect_rows: list[dict[str, Any]] = []
    total_runs = 0
    source_hashes: dict[str, str] = {}
    for dataset, slug in DATASETS:
        source = FACTORIAL_ROOT / f"factorial_{slug}_runs10_epochs401_pat20_seed2_h64.json"
        payload = load_json(source)
        source_hashes[str(source.relative_to(PROJECT_ROOT))] = sha256(source)
        if (
            payload.get("status") != "completed"
            or int(payload.get("completed_cells", -1)) != 80
            or str(payload.get("core_model_sha256", "")).upper() != CORE_SHA256
        ):
            raise RuntimeError(f"Incomplete factorial source: {source}")
        cells_raw = payload.get("datasets", {}).get(dataset)
        if not isinstance(cells_raw, dict) or len(cells_raw) != 8:
            raise RuntimeError(f"Expected eight cells for {dataset}")
        cells: dict[str, dict[int, dict[str, Any]]] = {}
        split_by_seed: dict[int, dict[str, str]] = {}
        for cell in cells_raw.values():
            code = code_from_cell(cell)
            runs = {int(run["seed"]): run for run in cell.get("runs", [])}
            if tuple(sorted(runs)) != SEEDS:
                raise RuntimeError(f"Seed coverage mismatch for {dataset}/{code}")
            cells[code] = runs
            total_runs += len(runs)
            for seed, run in runs.items():
                hashes = run.get("split_hashes")
                if not isinstance(hashes, dict):
                    raise RuntimeError(f"Missing split hashes for {dataset}/{code}/{seed}")
                if seed in split_by_seed and split_by_seed[seed] != hashes:
                    raise RuntimeError(f"Split mismatch for {dataset}/seed_{seed}")
                split_by_seed[seed] = hashes
        if sorted(cells) != [f"{value:03b}" for value in range(8)]:
            raise RuntimeError(f"Factorial cell coverage mismatch for {dataset}")
        dataset_output: dict[str, Any] = {"cells": {}, "main_effects": [], "simple_effects": []}
        for code, runs in sorted(cells.items()):
            dataset_output["cells"][code] = {}
            for metric in METRICS:
                values = [float(runs[seed]["test"][metric]) for seed in SEEDS]
                dataset_output["cells"][code][metric] = {
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values, ddof=1)),
                    "values": values,
                }
        for factor_index, factor_name in enumerate(FACTORS):
            for metric in METRICS:
                off_values: list[float] = []
                on_values: list[float] = []
                for seed in SEEDS:
                    off_values.append(
                        float(np.mean([cells[code][seed]["test"][metric] for code in cells if code[factor_index] == "0"]))
                    )
                    on_values.append(
                        float(np.mean([cells[code][seed]["test"][metric] for code in cells if code[factor_index] == "1"]))
                    )
                row = {
                    "dataset": dataset,
                    "factor": factor_name,
                    "metric": metric,
                    **paired_summary(off_values, on_values),
                }
                dataset_output["main_effects"].append(row)
                main_effect_rows.append(row)
            other_indices = [index for index in range(3) if index != factor_index]
            for other_value in range(4):
                other_bits = f"{other_value:02b}"
                off_code = ["0", "0", "0"]
                on_code = ["0", "0", "0"]
                for index, bit in zip(other_indices, other_bits):
                    off_code[index] = bit
                    on_code[index] = bit
                on_code[factor_index] = "1"
                off_code_value, on_code_value = "".join(off_code), "".join(on_code)
                for metric in METRICS:
                    row = {
                        "dataset": dataset,
                        "factor": factor_name,
                        "held_factors": {
                            FACTORS[index]: bool(int(bit))
                            for index, bit in zip(other_indices, other_bits)
                        },
                        "off_code": off_code_value,
                        "on_code": on_code_value,
                        "metric": metric,
                        **paired_summary(
                            [float(cells[off_code_value][seed]["test"][metric]) for seed in SEEDS],
                            [float(cells[on_code_value][seed]["test"][metric]) for seed in SEEDS],
                        ),
                    }
                    dataset_output["simple_effects"].append(row)
                    simple_effect_rows.append(row)
        datasets_output[dataset] = dataset_output
    if total_runs != 480:
        raise RuntimeError(f"Expected 480 factorial runs, found {total_runs}")
    for rows in (main_effect_rows, simple_effect_rows):
        adjusted = holm(row["paired_t"]["p_raw"] for row in rows)
        for row, value in zip(rows, adjusted):
            row["paired_t"]["p_holm"] = value
    report = {
        "status": "pass",
        "schema_version": 1,
        "experiment": "aslam_ssaf_factorial_2x2x2",
        "core_model_sha256": CORE_SHA256,
        "datasets": datasets_output,
        "audit": {
            "dataset_count": len(DATASETS),
            "cell_count_per_dataset": 8,
            "seeds": list(SEEDS),
            "total_cell_runs": total_runs,
            "source_sha256": source_hashes,
            "pairing": "all cells share identical split hashes within dataset and seed",
        },
        "multiple_comparison_correction": {
            "method": "Holm",
            "main_effect_family_size": len(main_effect_rows),
            "simple_effect_family_size": len(simple_effect_rows),
        },
        "main_effects": main_effect_rows,
        "simple_effects": simple_effect_rows,
    }
    temporary = OUTPUT_JSON.with_name(f".{OUTPUT_JSON.name}.tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(OUTPUT_JSON)
    lines = [
        "# Formal 2×2×2 Factorial Ablation",
        "",
        f"- Status: PASS; {total_runs} paired cell-runs; seeds 2–11.",
        "- Delta is factor-on minus factor-off, paired within seed.",
        "- Holm correction is applied separately to all main-effect and simple-effect tests.",
        "",
        "| Dataset | Factor | Metric | Off mean | On mean | Delta | 95% CI | dz | Raw p | Holm p |",
        "| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |",
    ]
    for row in main_effect_rows:
        low, high = row["delta_ci95"]
        lines.append(
            f"| {row['dataset']} | {row['factor']} | {row['metric']} | "
            f"{row['off_mean']:.6f} | {row['on_mean']:.6f} | {row['mean_delta']:.6f} | "
            f"[{low:.6f}, {high:.6f}] | {row['cohen_dz']:.3f} | "
            f"{row['paired_t']['p_raw']:.4g} | {row['paired_t']['p_holm']:.4g} |"
        )
    OUTPUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT_JSON}")
    print(f"Wrote {OUTPUT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
