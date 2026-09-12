"""Small, non-training self-check for analyze_external_evaluation.py."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_external_evaluation import (
    aggregate_reports,
    discover_reports,
    render_markdown,
)


def _report(
    model: str,
    seed: int,
    *,
    dataset: str = "Synthetic",
    ranking_hash: str = "neg-hash",
) -> dict:
    offset = 0.01 if model == "aslam_ssmattn" else 0.0
    return {
        "protocol": {
            "dataset": dataset,
            "model": model,
            "seed": seed,
            "negative_strategy": "mixed",
            "corruption_direction": "target",
            "ranking_negatives": 1000,
            "ranking_ks": [10, 50],
            "split_hashes": {"train": "train-hash", "val": "val-hash", "test": "test-hash"},
        },
        "integrity": {"ranking_grouped_negatives_sha256": ranking_hash},
        "ordered": {"AUC": 0.80 + offset + seed * 0.001, "AP": 0.70 + offset},
        "symmetric": {"AUC": 0.81 + offset + seed * 0.001, "AP": 0.71 + offset},
        "endpoint_symmetry": {
            "logit_gap": {
                "mean_abs": 0.10 + offset,
                "median_abs": 0.08 + offset,
                "p95_abs": 0.20 + offset,
                "max_abs": 0.30 + offset,
                "fraction_gt_1e-6": 0.9,
                "fraction_gt_1e-3": 0.8,
            },
            "probability_gap": {
                "mean_abs": 0.05 + offset,
                "median_abs": 0.04 + offset,
                "p95_abs": 0.10 + offset,
                "max_abs": 0.15 + offset,
                "fraction_gt_1e-6": 0.7,
                "fraction_gt_1e-3": 0.6,
            },
        },
        "ranking": {
            "ordered": {"MRR": 0.50 + offset, "Hits@10": 0.60 + offset, "Hits@50": 0.90 + offset},
            "symmetric": {"MRR": 0.51 + offset, "Hits@10": 0.61 + offset, "Hits@50": 0.91 + offset},
        },
        "grouped_auc_ap": {
            "ordered": {"AUC": 0.75 + offset, "AP": 0.65 + offset},
            "symmetric": {"AUC": 0.76 + offset, "AP": 0.66 + offset},
        },
        "efficiency": {
            "parameters": 1000 + (100 if model == "aslam_ssmattn" else 0),
            "ordered_end_to_end_candidate_forward": {
                "p50_seconds": 0.01 + offset,
                "p95_seconds": 0.02 + offset,
                "edges_per_second_p50": 1000 - (100 if model == "aslam_ssmattn" else 0),
                "peak_memory_bytes": 100000 + (1000 if model == "aslam_ssmattn" else 0),
            },
            "symmetric_end_to_end_candidate_forward": {
                "p50_seconds": 0.02 + offset,
                "p95_seconds": 0.03 + offset,
                "edges_per_second_p50": 900 - (100 if model == "aslam_ssmattn" else 0),
                "peak_memory_bytes": 110000 + (1000 if model == "aslam_ssmattn" else 0),
            },
        },
    }


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="aslam_external_analysis_") as temporary:
        root = Path(temporary)
        nested = root / "nested" / "reports"
        nested.mkdir(parents=True)
        for seed in (2, 3, 4):
            for model in ("aslam", "aslam_ssmattn"):
                path = nested / f"{model}_{seed}.json"
                path.write_text(json.dumps(_report(model, seed)), encoding="utf-8")
        for model in ("aslam", "aslam_ssmattn"):
            path = nested / f"nfbotiot_{model}_2.json"
            path.write_text(
                json.dumps(
                    _report(
                        model,
                        2,
                        dataset="NF-BoT-IoT",
                        ranking_hash="nfbotiot-neg-hash",
                    )
                ),
                encoding="utf-8",
            )
        (root / "suite_status.json").write_text(json.dumps({"tasks": []}), encoding="utf-8")
        (root / "unrelated.json").write_text(json.dumps({"ok": True}), encoding="utf-8")

        reports, skipped = discover_reports(root)
        assert len(reports) == 8, len(reports)
        assert any(item["reason"] == "suite_status" for item in skipped)
        aggregate = aggregate_reports(reports, skipped, results_root=root)
        assert aggregate["pairing"]["paired_report_count"] == 4
        assert aggregate["provisional"] is True
        assert aggregate["multiple_comparison_correction"]["test_count"] == 1
        summaries = {item["dataset"]: item for item in aggregate["summaries"]}
        metrics = summaries["Synthetic"]["metrics"]
        assert "ordered.AUC" in metrics
        primary = metrics["ranking.symmetric.MRR"]
        assert primary["analysis_role"] == "confirmatory"
        assert primary["family_id"] == "primary_mixed_target_1000_symmetric_mrr"
        assert primary["p_holm_confirmatory"] is not None
        exploratory = metrics["ranking.ordered.Hits@10"]
        assert exploratory["analysis_role"] == "exploratory"
        assert exploratory["p_holm_confirmatory"] is None
        diagnostic = metrics["efficiency.parameters"]
        assert diagnostic["analysis_role"] == "diagnostic"
        assert diagnostic["p_holm_confirmatory"] is None
        iot_primary = summaries["NF-BoT-IoT"]["metrics"]["ranking.symmetric.MRR"]
        assert iot_primary["analysis_role"] == "exploratory"
        assert iot_primary["family_id"] == "exploratory_nfbotiot_static"
        assert iot_primary["p_holm_confirmatory"] is None
        markdown = render_markdown(aggregate)
        assert "PROVISIONAL" in markdown
        assert "Hits@10" in markdown
        assert "Confirmatory Primary Results" in markdown
        assert "Exploratory / Diagnostic Results" in markdown

        broken = _report("aslam_ssmattn", 2, ranking_hash="different")
        broken_reports = [
            report
            for report in reports
            if not (
                report["protocol"]["dataset"] == "Synthetic"
                and
                report["protocol"]["seed"] == 2
                and report["protocol"]["model"] == "aslam_ssmattn"
            )
        ]
        broken_path = root / "broken.json"
        broken_path.write_text(json.dumps(broken), encoding="utf-8")
        broken_report, _ = discover_reports(broken_path)
        broken_reports.extend(broken_report)
        try:
            aggregate_reports(broken_reports, results_root=root)
        except ValueError as exc:
            assert "ranking_grouped_negatives_sha256 mismatch" in str(exc)
        else:
            raise AssertionError("hash mismatch was not rejected")
    print("external analysis self-check: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
