from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any


def _rewrite_runs(value: Any) -> Any:
    if isinstance(value, list):
        return [_rewrite_runs(item) for item in value]
    if isinstance(value, dict):
        rewritten = {key: _rewrite_runs(item) for key, item in value.items()}
        if rewritten.get("dataset") == "amz_Photo":
            rewritten["dataset"] = "coauthor_cs"
        if rewritten.get("datasets") == "amz_Photo":
            rewritten["datasets"] = "coauthor_cs"
        return rewritten
    return value


def relabel(source: Path, target: Path) -> None:
    payload = json.loads(source.read_text(encoding="utf-8"))
    old_block = payload.get("datasets", {}).get("amz_Photo")
    if old_block is None:
        raise ValueError(f"{source} does not contain the legacy amz_Photo result block")
    rewritten = copy.deepcopy(payload)
    rewritten["args"] = _rewrite_runs(rewritten.get("args", {}))
    rewritten["datasets"] = {"coauthor_cs": _rewrite_runs(old_block)}
    rewritten["dataset_identity"] = {
        "display_name": "Coauthor CS",
        "canonical_key": "coauthor_cs",
        "legacy_key": "amz_Photo",
        "source_file": str(source.as_posix()),
        "status": "relabelled_without_rerunning",
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(rewritten, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Create canonical Coauthor CS copies of legacy amz_Photo results.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/revision_2026/canonical_results"))
    args = parser.parse_args()
    pairs = (
        (
            "formal_amz_photo_compare_runs10_epochs401_pat20_seed2_h64_b16384.json",
            "formal_coauthor_cs_compare_runs10_epochs401_pat20_seed2_h64_b16384.json",
        ),
        (
            "formal_amz_photo_aslam_plus_runs10_epochs401_pat20_seed2_h64_b16384.json",
            "formal_coauthor_cs_aslam_plus_runs10_epochs401_pat20_seed2_h64_b16384.json",
        ),
    )
    for source_name, target_name in pairs:
        relabel(args.results_dir / source_name, args.output_dir / target_name)
        print(f"wrote {args.output_dir / target_name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
