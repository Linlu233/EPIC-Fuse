from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNNER = PROJECT_ROOT / "scripts" / "run_factorial_ablation.py"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run one formal factorial dataset, resuming its atomic state when present."
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--dataset-slug", required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    results_dir = PROJECT_ROOT / "results" / "revision_2026" / "factorial_ablation"
    summary_name = (
        f"factorial_{args.dataset_slug}_runs10_epochs401_pat20_seed2_h64.json"
    )
    output_path = results_dir / summary_name
    state_path = output_path.with_name(f"{output_path.stem}.partial{output_path.suffix}")
    command = [
        sys.executable,
        str(RUNNER),
        "--execute",
        "--datasets",
        args.dataset,
        "--combinations",
        "all",
        "--runs",
        "10",
        "--epochs",
        "401",
        "--patience",
        "20",
        "--seed",
        "2",
        "--hidden_channels",
        "64",
        "--num_layers",
        "3",
        "--batch_size",
        str(args.batch_size),
        "--device",
        args.device,
        "--results_dir",
        str(results_dir),
        "--summary_name",
        summary_name,
        "--state-path",
        str(state_path),
    ]
    if state_path.is_file() and not output_path.is_file():
        command.append("--resume")
    return subprocess.run(command, cwd=PROJECT_ROOT, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
