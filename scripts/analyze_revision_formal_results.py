from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from analyze_external_evaluation import aggregate_reports, discover_reports, render_markdown


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = PROJECT_ROOT / "results" / "revision_2026"
OUTPUT_JSON = RESULTS_ROOT / "formal_external_statistics.json"
OUTPUT_MD = RESULTS_ROOT / "formal_external_statistics.md"
CORE_SHA256 = "8117927C0327D4E2E3191ED2366214ED2D771E7221BF4B7B1850DDB07E682153"
STATIC_SLUGS = (
    "dblp",
    "pubmed",
    "amazon_photo",
    "cora",
    "twitch_en",
    "coauthor_cs",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    if sha256(PROJECT_ROOT / "models" / "aslam.py") != CORE_SHA256:
        raise RuntimeError("Frozen core hash mismatch")
    roots = [RESULTS_ROOT / f"efficiency_profile_{slug}_uncached" for slug in STATIC_SLUGS]
    roots.append(RESULTS_ROOT / "nf_bot_iot_model_suite_formal_b16384")
    reports: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    counts: dict[str, int] = {}
    for root in roots:
        discovered, ignored = discover_reports(root)
        counts[root.name] = len(discovered)
        if len(discovered) != 20:
            raise RuntimeError(f"Expected 20 formal reports under {root}, found {len(discovered)}")
        reports.extend(discovered)
        skipped.extend(ignored)
    if len(reports) != 140:
        raise RuntimeError(f"Expected 140 reports, found {len(reports)}")
    report = aggregate_reports(
        reports,
        skipped,
        baseline_model="aslam",
        proposed_model="aslam_ssmattn",
        min_seeds=10,
        results_root=RESULTS_ROOT,
    )
    datasets = sorted({item["dataset"] for item in report["summaries"]}, key=str.casefold)
    expected = sorted(
        ["DBLP", "PubMed", "Amazon_Photo", "CoRA", "Twitch_EN", "Coauthor_CS", "NF-BoT-IoT"],
        key=str.casefold,
    )
    if datasets != expected:
        raise RuntimeError(f"Dataset coverage mismatch: {datasets}")
    if report["pairing"]["paired_report_count"] != 70:
        raise RuntimeError("Expected 70 paired seed/protocol entries")
    if report["provisional"]:
        raise RuntimeError("Formal aggregate unexpectedly contains provisional results")
    report["status"] = "pass"
    report["audit"] = {
        "core_model_sha256": CORE_SHA256,
        "report_count": len(reports),
        "paired_report_count": report["pairing"]["paired_report_count"],
        "per_root_report_counts": counts,
        "datasets": datasets,
        "seeds": list(range(2, 12)),
        "endpoint_scoring": "average logits for (u,v) and (v,u)",
    }
    atomic_json(OUTPUT_JSON, report)
    OUTPUT_MD.write_text(render_markdown(report), encoding="utf-8")
    print(f"Wrote {OUTPUT_JSON}")
    print(f"Wrote {OUTPUT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
