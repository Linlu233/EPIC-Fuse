"""Aggregate external checkpoint-evaluation reports.

The evaluator writes one self-contained JSON report per checkpoint, negative
sampling strategy, and corruption direction.  This script deliberately keeps
the aggregation layer independent from the model implementation: it validates
the evaluator contract, pairs the two models by dataset/seed/protocol, and
computes descriptive and paired statistics.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from scipy import stats


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = PROJECT_ROOT / "results" / "external_evaluation_suite"
DEFAULT_OUTPUT_JSON = PROJECT_ROOT / "results" / "revision_2026" / "external_evaluation_statistics.json"
DEFAULT_OUTPUT_MD = PROJECT_ROOT / "results" / "revision_2026" / "external_evaluation_statistics.md"
DEFAULT_BASELINE_MODEL = "aslam"
DEFAULT_PROPOSED_MODEL = "aslam_ssmattn"
MIN_SEEDS = 10
CONFIRMATORY_FAMILY_ID = "primary_mixed_target_1000_symmetric_mrr"
CONFIRMATORY_METRIC = "ranking.symmetric.MRR"
CONFIRMATORY_STRATEGY = "mixed"
CONFIRMATORY_DIRECTION = "target"
CONFIRMATORY_RANKING_NEGATIVES = 1000
EXPLORATORY_FAMILY_ID = "exploratory_predictive"
DIAGNOSTIC_FAMILY_ID = "diagnostic_resource_or_symmetry"
IOT_EXPLORATORY_FAMILY_ID = "exploratory_nfbotiot_static"

REQUIRED_REPORT_KEYS = (
    "protocol",
    "ordered",
    "symmetric",
    "endpoint_symmetry",
    "ranking",
    "grouped_auc_ap",
    "efficiency",
)
PROFILE_NAMES = (
    "ordered_candidate_forward",
    "symmetric_candidate_forward",
)
LEGACY_PROFILE_NAMES = (
    "ordered_end_to_end_candidate_forward",
    "symmetric_end_to_end_candidate_forward",
)
PROFILE_FIELDS = ("p50_seconds", "p95_seconds", "edges_per_second_p50")


class ReportSchemaError(ValueError):
    """Raised when a candidate JSON is not an evaluator report."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Aggregate paired external evaluation JSON reports."
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=DEFAULT_ROOT,
        help="Directory (or JSON file) searched recursively for evaluator reports.",
    )
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--output-md", type=Path, default=DEFAULT_OUTPUT_MD)
    parser.add_argument("--baseline-model", default=DEFAULT_BASELINE_MODEL)
    parser.add_argument("--proposed-model", default=DEFAULT_PROPOSED_MODEL)
    parser.add_argument(
        "--min-seeds",
        type=int,
        default=MIN_SEEDS,
        help="Seed count at or above this value is considered non-provisional.",
    )
    return parser


def _canonical_model(value: Any) -> str:
    return str(value).strip().lower().replace("-", "_")


def _display_dataset(value: str) -> str:
    names = {
        "amazon_photo": "Amazon Photo",
        "coauthor_cs": "Coauthor CS",
        "twitch_en": "Twitch-EN",
        "pubmed": "PubMed",
        "dblp": "DBLP",
        "cora": "CoRA",
    }
    return names.get(value.lower(), value.replace("_", " "))


def _finite_float(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ReportSchemaError(f"{name} must be numeric") from exc
    if not math.isfinite(number):
        raise ReportSchemaError(f"{name} must be finite")
    return number


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ReportSchemaError(f"{name} must be an object")
    return value


def _metric_value(mapping: Mapping[str, Any], key: str, name: str) -> float:
    if key not in mapping:
        raise ReportSchemaError(f"missing {name}.{key}")
    return _finite_float(mapping[key], f"{name}.{key}")


def _validate_report(payload: Any, source: Path) -> dict[str, Any] | None:
    """Validate and normalize one evaluator JSON.

    Non-report JSON files are ignored by returning ``None``.  Once the
    evaluator signature is present, malformed reports fail loudly so a partial
    or corrupted external evaluation cannot silently enter paired statistics.
    """

    if not isinstance(payload, Mapping):
        return None
    if any(key not in payload for key in REQUIRED_REPORT_KEYS):
        return None
    protocol = _require_mapping(payload["protocol"], "protocol")
    required_protocol = (
        "dataset",
        "model",
        "seed",
        "negative_strategy",
        "corruption_direction",
        "ranking_negatives",
    )
    missing = [key for key in required_protocol if key not in protocol]
    if missing:
        raise ReportSchemaError(f"{source}: protocol missing {', '.join(missing)}")
    try:
        seed = int(protocol["seed"])
        ranking_negatives = int(protocol["ranking_negatives"])
    except (TypeError, ValueError) as exc:
        raise ReportSchemaError(
            f"{source}: protocol.seed and protocol.ranking_negatives must be integers"
        ) from exc
    if not isinstance(protocol.get("split_hashes"), Mapping):
        raise ReportSchemaError(f"{source}: protocol.split_hashes must be an object")
    split_hashes = {str(key): str(value) for key, value in protocol["split_hashes"].items()}
    if not split_hashes:
        raise ReportSchemaError(f"{source}: protocol.split_hashes is empty")
    integrity = _require_mapping(payload.get("integrity"), "integrity")
    ranking_hash = integrity.get("ranking_grouped_negatives_sha256")
    if not ranking_hash:
        raise ReportSchemaError(
            f"{source}: integrity.ranking_grouped_negatives_sha256 is required"
        )

    # Validate the fixed evaluator metric blocks.  Ranking Hits@K is dynamic,
    # so all numeric keys are retained and checked below.
    for branch_name in ("ordered", "symmetric"):
        branch = _require_mapping(payload[branch_name], branch_name)
        _metric_value(branch, "AUC", branch_name)
        _metric_value(branch, "AP", branch_name)
    grouped = _require_mapping(payload["grouped_auc_ap"], "grouped_auc_ap")
    for branch_name in ("ordered", "symmetric"):
        branch = _require_mapping(grouped.get(branch_name), f"grouped_auc_ap.{branch_name}")
        _metric_value(branch, "AUC", f"grouped_auc_ap.{branch_name}")
        _metric_value(branch, "AP", f"grouped_auc_ap.{branch_name}")
    ranking = _require_mapping(payload["ranking"], "ranking")
    for branch_name in ("ordered", "symmetric"):
        branch = _require_mapping(ranking.get(branch_name), f"ranking.{branch_name}")
        _metric_value(branch, "MRR", f"ranking.{branch_name}")
        if not any(str(key).lower().startswith("hits@") for key in branch):
            raise ReportSchemaError(f"{source}: ranking.{branch_name} has no Hits@K metric")
        for key, value in branch.items():
            if str(key).lower().startswith("hits@"):
                _finite_float(value, f"ranking.{branch_name}.{key}")

    endpoint = _require_mapping(payload["endpoint_symmetry"], "endpoint_symmetry")
    for gap_name in ("logit_gap", "probability_gap"):
        gap = _require_mapping(endpoint.get(gap_name), f"endpoint_symmetry.{gap_name}")
        for key, value in gap.items():
            _finite_float(value, f"endpoint_symmetry.{gap_name}.{key}")

    efficiency = _require_mapping(payload["efficiency"], "efficiency")
    _finite_float(efficiency.get("parameters"), "efficiency.parameters")
    scoring_mode = str(protocol.get("scoring_mode", "uncached"))
    if scoring_mode not in {"cached", "uncached"}:
        raise ReportSchemaError(f"{source}: unsupported protocol.scoring_mode={scoring_mode}")

    uses_current_profile_schema = (
        "profile_mode" in efficiency or any(name in efficiency for name in PROFILE_NAMES)
    )
    normalized_efficiency = dict(efficiency)
    if uses_current_profile_schema:
        profile_mode = str(efficiency.get("profile_mode", protocol.get("profile_mode", "none")))
        if profile_mode not in {"none", "cached", "uncached"}:
            raise ReportSchemaError(f"{source}: unsupported efficiency.profile_mode={profile_mode}")
        timing_valid = efficiency.get("timing_valid", False)
        if not isinstance(timing_valid, bool):
            raise ReportSchemaError(f"{source}: efficiency.timing_valid must be boolean")
        if profile_mode == "none" and timing_valid:
            raise ReportSchemaError(
                f"{source}: timing_valid cannot be true when profile_mode is none"
            )
        if profile_mode != "none":
            for profile_name in PROFILE_NAMES:
                profile = _require_mapping(
                    efficiency.get(profile_name), f"efficiency.{profile_name}"
                )
                for key in PROFILE_FIELDS:
                    _finite_float(profile.get(key), f"efficiency.{profile_name}.{key}")
                if profile.get("peak_memory_bytes") is not None:
                    _finite_float(
                        profile["peak_memory_bytes"],
                        f"efficiency.{profile_name}.peak_memory_bytes",
                    )
        profile_scope = str(efficiency.get("profile_scope", profile_mode))
    else:
        profile_mode = "uncached"
        profile_scope = "legacy_end_to_end_node_encoding_and_edge_scoring"
        timing_valid = efficiency.get("timing_valid", False)
        if not isinstance(timing_valid, bool):
            raise ReportSchemaError(f"{source}: efficiency.timing_valid must be boolean")
        for profile_name in LEGACY_PROFILE_NAMES:
            profile = _require_mapping(
                efficiency.get(profile_name), f"efficiency.{profile_name}"
            )
            for key in PROFILE_FIELDS:
                _finite_float(profile.get(key), f"efficiency.{profile_name}.{key}")
            if profile.get("peak_memory_bytes") is not None:
                _finite_float(
                    profile["peak_memory_bytes"],
                    f"efficiency.{profile_name}.peak_memory_bytes",
                )
        normalized_efficiency.update(
            {
                "profile_mode": profile_mode,
                "profile_scope": profile_scope,
                "timing_valid": timing_valid,
            }
        )

    cache_used = scoring_mode == "cached" or profile_mode == "cached"
    if cache_used:
        cache_equivalence = _require_mapping(
            integrity.get("cache_equivalence"), "integrity.cache_equivalence"
        )
        if cache_equivalence.get("status") != "pass":
            raise ReportSchemaError(f"{source}: cached report lacks a PASS parity gate")
        for comparison in ("forward_logits", "reverse_logits", "symmetric_logits"):
            summary = _require_mapping(
                cache_equivalence.get(comparison),
                f"integrity.cache_equivalence.{comparison}",
            )
            if summary.get("passed") is not True:
                raise ReportSchemaError(
                    f"{source}: integrity.cache_equivalence.{comparison}.passed must be true"
                )

    normalized_protocol = dict(protocol)
    normalized_protocol["dataset"] = str(protocol["dataset"])
    normalized_protocol["model"] = _canonical_model(protocol["model"])
    normalized_protocol["seed"] = seed
    normalized_protocol["ranking_negatives"] = ranking_negatives
    normalized_protocol["negative_strategy"] = str(protocol["negative_strategy"])
    normalized_protocol["corruption_direction"] = str(protocol["corruption_direction"])
    normalized_protocol["split_hashes"] = split_hashes
    normalized_protocol["scoring_mode"] = scoring_mode
    normalized_protocol["profile_mode"] = profile_mode
    normalized_payload = dict(payload)
    normalized_payload["protocol"] = normalized_protocol
    normalized_payload["integrity"] = dict(integrity)
    normalized_payload["efficiency"] = normalized_efficiency
    return {
        "source": str(source),
        "protocol": normalized_protocol,
        "integrity": dict(integrity),
        "payload": normalized_payload,
    }


def discover_reports(results_root: Path) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Recursively discover evaluator reports, ignoring suite status JSON."""

    root = results_root.resolve()
    if root.is_file():
        candidates = [root] if root.suffix.lower() == ".json" else []
    elif root.is_dir():
        candidates = sorted(root.rglob("*.json"), key=lambda path: str(path).casefold())
    else:
        raise FileNotFoundError(root)

    reports: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    for path in candidates:
        if path.name.lower() == "suite_status.json" or "suite_status" in path.stem.lower():
            skipped.append({"path": str(path), "reason": "suite_status"})
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            skipped.append({"path": str(path), "reason": f"unreadable_json: {exc}"})
            continue
        try:
            report = _validate_report(payload, path)
        except ReportSchemaError:
            # A JSON with the evaluator signature is an intended report; do
            # not hide schema errors behind the unrelated-file filter.
            raise
        if report is None:
            skipped.append({"path": str(path), "reason": "not_external_report"})
            continue
        reports.append(report)
    return reports, skipped


def _path_get(payload: Mapping[str, Any], path: str) -> float | None:
    current: Any = payload
    for component in path.split("."):
        if not isinstance(current, Mapping) or component not in current:
            return None
        current = current[component]
    try:
        value = float(current)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _metric_paths(reports: Sequence[dict[str, Any]]) -> list[str]:
    """Return the evaluator scalar paths present in every report."""

    fixed = [
        "ordered.AUC",
        "ordered.AP",
        "symmetric.AUC",
        "symmetric.AP",
        "grouped_auc_ap.ordered.AUC",
        "grouped_auc_ap.ordered.AP",
        "grouped_auc_ap.symmetric.AUC",
        "grouped_auc_ap.symmetric.AP",
        "ranking.ordered.MRR",
        "ranking.symmetric.MRR",
        "endpoint_symmetry.logit_gap.mean_abs",
        "endpoint_symmetry.logit_gap.median_abs",
        "endpoint_symmetry.logit_gap.p95_abs",
        "endpoint_symmetry.logit_gap.max_abs",
        "endpoint_symmetry.logit_gap.fraction_gt_1e-6",
        "endpoint_symmetry.logit_gap.fraction_gt_1e-3",
        "endpoint_symmetry.probability_gap.mean_abs",
        "endpoint_symmetry.probability_gap.median_abs",
        "endpoint_symmetry.probability_gap.p95_abs",
        "endpoint_symmetry.probability_gap.max_abs",
        "endpoint_symmetry.probability_gap.fraction_gt_1e-6",
        "endpoint_symmetry.probability_gap.fraction_gt_1e-3",
        "efficiency.parameters",
    ]
    ranking_hits: set[str] = set()
    for report in reports:
        payload = report["payload"]
        for branch_name in ("ordered", "symmetric"):
            branch = payload["ranking"][branch_name]
            for key in branch:
                if str(key).lower().startswith("hits@"):
                    ranking_hits.add(f"ranking.{branch_name}.{key}")
    candidates = fixed + sorted(ranking_hits, key=str.casefold)
    return [path for path in candidates if all(_path_get(report["payload"], path) is not None for report in reports)]


def _timing_metric_paths_for_group(
    items: Sequence[dict[str, Any]],
) -> tuple[list[str], str | None]:
    reports: list[dict[str, Any]] = []
    scopes: set[str] = set()
    for item in items:
        for model_name in (item["baseline_model"], item["proposed_model"]):
            report = item["reports"][model_name]
            efficiency = report["payload"]["efficiency"]
            if efficiency.get("timing_valid") is not True:
                return [], None
            scope = str(efficiency.get("profile_scope", ""))
            if not scope or scope == "none":
                return [], None
            scopes.add(scope)
            reports.append(report)
    if len(scopes) != 1:
        return [], None
    profile_names = next(
        (
            names
            for names in (PROFILE_NAMES, LEGACY_PROFILE_NAMES)
            if all(
                all(name in report["payload"]["efficiency"] for name in names)
                for report in reports
            )
        ),
        (),
    )
    candidates = [
        f"efficiency.{profile_name}.{field}"
        for profile_name in profile_names
        for field in (*PROFILE_FIELDS, "peak_memory_bytes")
    ]
    paths = [
        path
        for path in candidates
        if all(_path_get(report["payload"], path) is not None for report in reports)
    ]
    return paths, next(iter(scopes))


def _analysis_classification(
    *,
    dataset: str,
    strategy: str,
    direction: str,
    ranking_negatives: int,
    metric: str,
) -> tuple[str, str]:
    if metric.startswith(("endpoint_symmetry.", "efficiency.")):
        return "diagnostic", DIAGNOSTIC_FAMILY_ID
    dataset_id = re.sub(r"[^a-z0-9]", "", dataset.lower())
    if dataset_id == "nfbotiot":
        return "exploratory", IOT_EXPLORATORY_FAMILY_ID
    if (
        strategy == CONFIRMATORY_STRATEGY
        and direction == CONFIRMATORY_DIRECTION
        and ranking_negatives == CONFIRMATORY_RANKING_NEGATIVES
        and metric == CONFIRMATORY_METRIC
    ):
        return "confirmatory", CONFIRMATORY_FAMILY_ID
    return "exploratory", EXPLORATORY_FAMILY_ID


def _holm_adjust(p_values: Sequence[float | None]) -> list[float | None]:
    valid = [(index, float(value)) for index, value in enumerate(p_values) if value is not None]
    if not valid:
        return [None] * len(p_values)
    order = sorted(valid, key=lambda item: item[1])
    adjusted: list[float | None] = [None] * len(p_values)
    running_max = 0.0
    count = len(order)
    for rank, (original_index, value) in enumerate(order):
        running_max = max(running_max, (count - rank) * value)
        adjusted[original_index] = min(running_max, 1.0)
    return adjusted


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Public Holm-Bonferroni helper matching ``analyze_seed_results.py``."""

    adjusted = _holm_adjust([float(value) for value in p_values])
    return [float(value) for value in adjusted if value is not None]


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _paired_statistics(
    baseline_values: Sequence[float],
    proposed_values: Sequence[float],
    seeds: Sequence[int],
    min_seeds: int,
) -> dict[str, Any]:
    baseline = np.asarray(baseline_values, dtype=np.float64)
    proposed = np.asarray(proposed_values, dtype=np.float64)
    deltas = proposed - baseline
    sample_size = int(deltas.size)
    delta_mean = float(deltas.mean()) if sample_size else None
    delta_sd = float(deltas.std(ddof=1)) if sample_size > 1 else None
    ci: list[float | None] = [None, None]
    t_result: dict[str, float | None] = {
        "statistic": None,
        "p_raw": None,
        "p_holm_confirmatory": None,
    }
    wilcoxon_result: dict[str, float | None] = {"statistic": None, "p_raw": None}
    dz: float | None = None
    if sample_size > 1 and delta_mean is not None and delta_sd is not None:
        critical = float(stats.t.ppf(0.975, df=sample_size - 1))
        standard_error = delta_sd / math.sqrt(sample_size)
        ci = [
            float(delta_mean - critical * standard_error),
            float(delta_mean + critical * standard_error),
        ]
        if delta_sd > 0.0:
            dz = float(delta_mean / delta_sd)
        else:
            dz = 0.0 if delta_mean == 0.0 else None
        paired_t = stats.ttest_rel(proposed, baseline)
        t_result["statistic"] = _safe_float(paired_t.statistic)
        t_result["p_raw"] = _safe_float(paired_t.pvalue)
        try:
            wilcoxon = stats.wilcoxon(
                proposed,
                baseline,
                alternative="two-sided",
                zero_method="wilcox",
            )
            wilcoxon_result["statistic"] = _safe_float(wilcoxon.statistic)
            wilcoxon_result["p_raw"] = _safe_float(wilcoxon.pvalue)
        except ValueError:
            # All paired differences can be zero; SciPy has no finite-rank
            # statistic in that case, so retain an explicit unavailable value.
            wilcoxon_result["statistic"] = 0.0
            wilcoxon_result["p_raw"] = 1.0
    return {
        "n": sample_size,
        "seeds": [int(seed) for seed in seeds],
        "provisional": sample_size < min_seeds,
        "baseline_mean": _safe_float(baseline.mean()) if sample_size else None,
        "proposed_mean": _safe_float(proposed.mean()) if sample_size else None,
        "delta_mean": delta_mean,
        "delta_sd": delta_sd,
        "delta_95_ci": ci,
        "cohens_dz": dz,
        "paired_t": t_result,
        "wilcoxon": wilcoxon_result,
        "baseline_values": [float(value) for value in baseline_values],
        "proposed_values": [float(value) for value in proposed_values],
        "deltas": [float(value) for value in deltas.tolist()],
    }


def _model_summary(values: Sequence[float], seeds: Sequence[int], min_seeds: int) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "n": int(array.size),
        "seeds": [int(seed) for seed in seeds],
        "provisional": len(values) < min_seeds,
        "mean": _safe_float(array.mean()) if array.size else None,
        "sd": _safe_float(array.std(ddof=1)) if array.size > 1 else None,
        "values": [float(value) for value in values],
    }


def _pair_reports(
    reports: Sequence[dict[str, Any]],
    baseline_model: str,
    proposed_model: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    baseline_model = _canonical_model(baseline_model)
    proposed_model = _canonical_model(proposed_model)
    groups: dict[tuple[str, int, str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for report in reports:
        protocol = report["protocol"]
        key = (
            str(protocol["dataset"]),
            int(protocol["seed"]),
            str(protocol["negative_strategy"]),
            str(protocol["corruption_direction"]),
        )
        model = _canonical_model(protocol["model"])
        if model in groups[key]:
            raise ValueError(f"Duplicate report for {key} model={model}: {report['source']}")
        groups[key][model] = report

    paired: list[dict[str, Any]] = []
    unmatched: list[dict[str, Any]] = []
    for key in sorted(groups, key=lambda item: tuple(str(part).casefold() for part in item)):
        models = groups[key]
        baseline = models.get(baseline_model)
        proposed = models.get(proposed_model)
        if baseline is None or proposed is None:
            unmatched.append(
                {
                    "dataset": key[0],
                    "seed": key[1],
                    "strategy": key[2],
                    "direction": key[3],
                    "present_models": sorted(models),
                    "missing_models": [
                        model for model, report in ((baseline_model, baseline), (proposed_model, proposed)) if report is None
                    ],
                }
            )
            continue
        baseline_protocol = baseline["protocol"]
        proposed_protocol = proposed["protocol"]
        if baseline_protocol["split_hashes"] != proposed_protocol["split_hashes"]:
            raise ValueError(
                f"Paired split_hashes mismatch for dataset={key[0]}, seed={key[1]}, "
                f"strategy={key[2]}, direction={key[3]}"
            )
        baseline_hash = str(baseline["integrity"]["ranking_grouped_negatives_sha256"])
        proposed_hash = str(proposed["integrity"]["ranking_grouped_negatives_sha256"])
        if baseline_hash != proposed_hash:
            raise ValueError(
                f"Paired ranking_grouped_negatives_sha256 mismatch for dataset={key[0]}, seed={key[1]}, "
                f"strategy={key[2]}, direction={key[3]}"
            )
        # Pairing the protocol itself prevents accidentally comparing different
        # ranking ratios or K lists hidden behind the same strategy label.
        for field in ("ranking_negatives", "ranking_ks"):
            if baseline_protocol.get(field) != proposed_protocol.get(field):
                raise ValueError(
                    f"Paired protocol.{field} mismatch for dataset={key[0]}, seed={key[1]}, "
                    f"strategy={key[2]}, direction={key[3]}"
                )
        paired.append(
            {
                "dataset": key[0],
                "dataset_display": _display_dataset(key[0]),
                "seed": key[1],
                "strategy": key[2],
                "direction": key[3],
                "ranking_negatives": int(baseline_protocol["ranking_negatives"]),
                "baseline_model": baseline_model,
                "proposed_model": proposed_model,
                "split_hashes": baseline_protocol["split_hashes"],
                "ranking_grouped_negatives_sha256": baseline_hash,
                "reports": {baseline_model: baseline, proposed_model: proposed},
            }
        )
    return paired, unmatched


def aggregate_reports(
    reports: Sequence[dict[str, Any]],
    skipped: Sequence[dict[str, str]] | None = None,
    *,
    baseline_model: str = DEFAULT_BASELINE_MODEL,
    proposed_model: str = DEFAULT_PROPOSED_MODEL,
    min_seeds: int = MIN_SEEDS,
    results_root: Path | None = None,
) -> dict[str, Any]:
    if min_seeds < 1:
        raise ValueError("min_seeds must be positive")
    paired, unmatched = _pair_reports(reports, baseline_model, proposed_model)
    if not paired:
        raise ValueError("No paired reports were found for the requested models.")

    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for item in paired:
        grouped[(item["dataset"], item["strategy"], item["direction"])].append(item)
    metric_paths = _metric_paths([item["reports"][item["baseline_model"]] for item in paired])
    aggregated_metric_paths = list(metric_paths)
    paired_results: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for group_key in sorted(grouped, key=lambda item: tuple(part.casefold() for part in item)):
        items = sorted(grouped[group_key], key=lambda item: item["seed"])
        seeds = [int(item["seed"]) for item in items]
        ranking_negative_counts = {int(item["ranking_negatives"]) for item in items}
        if len(ranking_negative_counts) != 1:
            raise ValueError(
                f"Mixed ranking_negatives within dataset={group_key[0]}, "
                f"strategy={group_key[1]}, direction={group_key[2]}"
            )
        ranking_negatives = ranking_negative_counts.pop()
        group_summary: dict[str, Any] = {
            "dataset": group_key[0],
            "dataset_display": _display_dataset(group_key[0]),
            "strategy": group_key[1],
            "direction": group_key[2],
            "ranking_negatives": ranking_negatives,
            "n_seeds": len(seeds),
            "seeds": seeds,
            "provisional": len(seeds) < min_seeds,
            "metrics": {},
        }
        timing_metric_paths, timing_scope = _timing_metric_paths_for_group(items)
        group_summary["timing_aggregation"] = {
            "included": bool(timing_metric_paths),
            "profile_scope": timing_scope,
            "requirement": "all paired reports must set timing_valid=true with one matching scope",
        }
        for path in timing_metric_paths:
            if path not in aggregated_metric_paths:
                aggregated_metric_paths.append(path)
        for metric_path in [*metric_paths, *timing_metric_paths]:
            baseline_values = [
                _path_get(item["reports"][item["baseline_model"]]["payload"], metric_path)
                for item in items
            ]
            proposed_values = [
                _path_get(item["reports"][item["proposed_model"]]["payload"], metric_path)
                for item in items
            ]
            if any(value is None for value in baseline_values + proposed_values):
                continue
            baseline_numeric = [float(value) for value in baseline_values if value is not None]
            proposed_numeric = [float(value) for value in proposed_values if value is not None]
            model_stats = {
                item["baseline_model"]: _model_summary(baseline_numeric, seeds, min_seeds),
                item["proposed_model"]: _model_summary(proposed_numeric, seeds, min_seeds),
            }
            paired_stats = _paired_statistics(
                baseline_numeric,
                proposed_numeric,
                seeds,
                min_seeds,
            )
            analysis_role, family_id = _analysis_classification(
                dataset=group_key[0],
                strategy=group_key[1],
                direction=group_key[2],
                ranking_negatives=ranking_negatives,
                metric=metric_path,
            )
            result = {
                "dataset": group_key[0],
                "dataset_display": _display_dataset(group_key[0]),
                "strategy": group_key[1],
                "direction": group_key[2],
                "ranking_negatives": ranking_negatives,
                "metric": metric_path,
                "analysis_role": analysis_role,
                "family_id": family_id,
                "p_holm_confirmatory": None,
                "provisional": len(seeds) < min_seeds,
                "models": model_stats,
                **paired_stats,
            }
            paired_results.append(result)
            group_summary["metrics"][metric_path] = result
        summaries.append(group_summary)

    confirmatory_results = [
        item
        for item in paired_results
        if item["analysis_role"] == "confirmatory"
        and item["paired_t"]["p_raw"] is not None
    ]
    adjusted = _holm_adjust(
        [item["paired_t"]["p_raw"] for item in confirmatory_results]
    )
    for item, p_holm in zip(confirmatory_results, adjusted):
        item["p_holm_confirmatory"] = p_holm
        item["paired_t"]["p_holm_confirmatory"] = p_holm
        metric = summaries[
            next(
                index
                for index, summary in enumerate(summaries)
                if summary["dataset"] == item["dataset"]
                and summary["strategy"] == item["strategy"]
                and summary["direction"] == item["direction"]
            )
        ]["metrics"][item["metric"]]
        metric["p_holm_confirmatory"] = p_holm
        metric["paired_t"]["p_holm_confirmatory"] = p_holm

    provisional = any(item["provisional"] for item in paired_results)
    return {
        "schema_version": 1,
        "comparison": f"{_canonical_model(proposed_model)} minus {_canonical_model(baseline_model)}",
        "models": {
            "baseline": _canonical_model(baseline_model),
            "proposed": _canonical_model(proposed_model),
        },
        "pairing": {
            "dimensions": ["dataset", "seed", "strategy", "direction"],
            "paired_report_count": len(paired),
            "unmatched_report_keys": unmatched,
            "integrity_requirements": [
                "same-seed split_hashes must match",
                "same-seed ranking_grouped_negatives_sha256 must match",
            ],
        },
        "provisional": provisional,
        "minimum_seeds": int(min_seeds),
        "discovery": {
            "results_root": str(results_root.resolve()) if results_root else None,
            "report_count": len(reports),
            "skipped_count": len(skipped or []),
            "skipped": list(skipped or []),
        },
        "multiple_comparison_correction": {
            "method": "Holm",
            "family_id": CONFIRMATORY_FAMILY_ID,
            "family": (
                "dataset-level ASLAM-SSAF minus ASLAM tests for symmetric MRR under "
                "mixed target-corruption ranking with 1000 negatives per query"
            ),
            "test_count": len(confirmatory_results),
            "selection_rule": {
                "metric": CONFIRMATORY_METRIC,
                "strategy": CONFIRMATORY_STRATEGY,
                "direction": CONFIRMATORY_DIRECTION,
                "ranking_negatives": CONFIRMATORY_RANKING_NEGATIVES,
                "excluded_datasets": ["NF-BoT-IoT"],
            },
        },
        "metric_paths": aggregated_metric_paths,
        "summaries": summaries,
        "paired_results": paired_results,
    }


def _format_number(value: Any, digits: int = 6) -> str:
    if value is None:
        return "NA"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return "NA"
    return f"{number:.{digits}f}"


def _format_p(value: Any) -> str:
    if value is None:
        return "NA"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "NA"
    if number < 0.0001:
        return f"{number:.2e}"
    return f"{number:.4f}"


def _append_result_table(
    lines: list[str],
    title: str,
    items: Sequence[Mapping[str, Any]],
    models: Mapping[str, str],
) -> None:
    lines.extend(
        [
            "",
            f"## {title}",
            "",
            "| Dataset | Strategy | Direction | Negatives | Role | Family | Metric | n | Baseline mean | Proposed mean | Delta | Delta 95% CI | dz | t | p raw | Confirmatory Holm p | Wilcoxon p |",
            "|---|---|---|---:|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|",
        ]
    )
    if not items:
        lines.append("| none | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |")
        return
    for item in items:
        baseline = item["models"][models["baseline"]]["mean"]
        proposed = item["models"][models["proposed"]]["mean"]
        ci_low, ci_high = item["delta_95_ci"]
        lines.append(
            "| {dataset} | {strategy} | {direction} | {negatives} | {role} | `{family}` | `{metric}` | {n} | {baseline} | {proposed} | {delta} | [{low}, {high}] | {dz} | {t} | {p_raw} | {p_holm} | {w_p} |".format(
                dataset=item["dataset_display"],
                strategy=item["strategy"],
                direction=item["direction"],
                negatives=item["ranking_negatives"],
                role=item["analysis_role"],
                family=item["family_id"],
                metric=item["metric"],
                n=item["n"],
                baseline=_format_number(baseline),
                proposed=_format_number(proposed),
                delta=_format_number(item["delta_mean"]),
                low=_format_number(ci_low),
                high=_format_number(ci_high),
                dz=_format_number(item["cohens_dz"], 3),
                t=_format_number(item["paired_t"]["statistic"], 3),
                p_raw=_format_p(item["paired_t"]["p_raw"]),
                p_holm=_format_p(item["p_holm_confirmatory"]),
                w_p=_format_p(item["wilcoxon"]["p_raw"]),
            )
        )


def render_markdown(report: Mapping[str, Any]) -> str:
    models = report["models"]
    correction = report["multiple_comparison_correction"]
    confirmatory = [
        item for item in report["paired_results"] if item["analysis_role"] == "confirmatory"
    ]
    exploratory = [
        item for item in report["paired_results"] if item["analysis_role"] != "confirmatory"
    ]
    lines = [
        "# External Evaluation Statistics",
        "",
        f"- Comparison: `{models['proposed']}` minus `{models['baseline']}`.",
        f"- Reports are paired by dataset/seed/strategy/direction; split hashes and grouped-negative hashes are required to match.",
        f"- Confirmatory family: `{correction['family_id']}`; Holm covers only its {correction['test_count']} dataset-level tests.",
        "- Exploratory and diagnostic rows retain descriptive summaries and raw paired tests, but their confirmatory Holm p-value is `NA`.",
    ]
    if report["provisional"]:
        lines.extend(
            [
                "- **PROVISIONAL:** at least one entry has fewer than "
                f"{report['minimum_seeds']} paired seeds; do not present it as a ten-seed result.",
            ]
        )
    _append_result_table(lines, "Confirmatory Primary Results", confirmatory, models)
    _append_result_table(lines, "Exploratory / Diagnostic Results", exploratory, models)
    lines.extend(
        [
            "",
            "## Pairing Audit",
            "",
            "| Dataset | Strategy | Direction | Paired reports | Seeds | Provisional |",
            "|---|---|---|---:|---|---|",
        ]
    )
    for summary in report["summaries"]:
        lines.append(
            f"| {summary['dataset_display']} | {summary['strategy']} | {summary['direction']} | "
            f"{summary['n_seeds']} | {', '.join(str(seed) for seed in summary['seeds'])} | "
            f"{'yes' if summary['provisional'] else 'no'} |"
        )
    if report["pairing"]["unmatched_report_keys"]:
        lines.extend(["", "Unmatched report keys were excluded from paired inference."])
    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    reports, skipped = discover_reports(args.results_root)
    report = aggregate_reports(
        reports,
        skipped,
        baseline_model=args.baseline_model,
        proposed_model=args.proposed_model,
        min_seeds=args.min_seeds,
        results_root=args.results_root,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    args.output_md.write_text(render_markdown(report), encoding="utf-8")
    print(f"Wrote {args.output_json}")
    print(f"Wrote {args.output_md}")
    if report["provisional"]:
        print(
            f"WARNING: provisional aggregation; at least one entry has fewer than {args.min_seeds} seeds.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
