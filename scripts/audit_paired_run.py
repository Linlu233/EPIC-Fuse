from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickletools
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zipfile import ZipFile, is_zipfile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_NAMES = ("aslam", "aslam_ssmattn")
SPLIT_NAMES = ("train", "val", "test")
HEX_SHA256 = re.compile(r"^[0-9A-F]{64}$")
PICKLE_STRING_OPS = {"BINUNICODE", "SHORT_BINUNICODE", "UNICODE"}
PICKLE_INTEGER_OPS = {"BININT", "BININT1", "BININT2", "INT", "LONG", "LONG1", "LONG4"}
PICKLE_MEMO_OPS = {"BINPUT", "LONG_BINPUT", "PUT", "MEMOIZE"}


class AuditInputError(ValueError):
    pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit paired ASLAM compare summaries and their checkpoint provenance."
    )
    parser.add_argument("summary_path", nargs="?", type=Path, help="Training summary JSON.")
    parser.add_argument("--summary", dest="summary_option", type=Path, help="Training summary JSON.")
    parser.add_argument(
        "--expected-seeds",
        help="Expected seeds as comma-separated integers/ranges, for example 2-11 or 2,3,5-7.",
    )
    parser.add_argument(
        "--expected-core-sha256",
        help="Expected SHA256 for models/aslam.py. Defaults to the current file hash.",
    )
    parser.add_argument("--output", type=Path, help="Audit JSON path. Written on pass or fail.")
    return parser


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def _resolve_project_path(path: Path) -> Path:
    if path.is_absolute():
        return path.resolve()
    return (PROJECT_ROOT / path).resolve()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _parse_expected_seeds(specification: str) -> list[int]:
    seeds: list[int] = []
    seen: set[int] = set()
    for raw_part in specification.split(","):
        part = raw_part.strip()
        match = re.fullmatch(r"(\d+)(?:\s*-\s*(\d+))?", part)
        if match is None:
            raise AuditInputError(f"Invalid seed token: {part!r}")
        start = int(match.group(1))
        end = int(match.group(2)) if match.group(2) is not None else start
        if end < start:
            raise AuditInputError(f"Seed range must be ascending: {part!r}")
        for seed in range(start, end + 1):
            if seed in seen:
                raise AuditInputError(f"Duplicate expected seed: {seed}")
            seen.add(seed)
            seeds.append(seed)
    if not seeds:
        raise AuditInputError("--expected-seeds must not be empty")
    return seeds


def _normalize_sha256(value: str, label: str) -> str:
    normalized = value.strip().upper()
    if HEX_SHA256.fullmatch(normalized) is None:
        raise AuditInputError(f"{label} must be a 64-character hexadecimal SHA256")
    return normalized


def _find_pickle_key_index(
    operations: list[tuple[str, Any, int]], key: str, start_index: int = 0
) -> int:
    key_index = next(
        (
            index
            for index in range(start_index, len(operations))
            if operations[index][0] in PICKLE_STRING_OPS and operations[index][1] == key
        ),
        None,
    )
    if key_index is None:
        raise AuditInputError(f"Checkpoint metadata is missing {key!r}")
    return key_index


def _find_pickle_scalar(
    operations: list[tuple[str, Any, int]], key: str, start_index: int = 0
) -> tuple[Any, int]:
    key_index = _find_pickle_key_index(operations, key, start_index)
    for index in range(key_index + 1, len(operations)):
        opcode, argument, _ = operations[index]
        if opcode in PICKLE_MEMO_OPS:
            continue
        if opcode in PICKLE_STRING_OPS or opcode in PICKLE_INTEGER_OPS:
            return argument, index
        raise AuditInputError(
            f"Checkpoint metadata field {key!r} has unsupported opcode {opcode!r}"
        )
    raise AuditInputError(f"Checkpoint metadata field {key!r} has no value")


def _read_checkpoint_metadata(path: Path) -> dict[str, Any]:
    if not is_zipfile(path):
        raise AuditInputError("Checkpoint is not a torch.save ZIP archive")
    with ZipFile(path) as archive:
        pickle_members = [
            name for name in archive.namelist() if name == "data.pkl" or name.endswith("/data.pkl")
        ]
        if len(pickle_members) != 1:
            raise AuditInputError(
                f"Expected one checkpoint data.pkl member, found {len(pickle_members)}"
            )
        pickle_payload = archive.read(pickle_members[0])
    operations = [
        (opcode.name, argument, position)
        for opcode, argument, position in pickletools.genops(pickle_payload)
    ]
    dataset, _ = _find_pickle_scalar(operations, "dataset")
    model, _ = _find_pickle_scalar(operations, "model")
    seed, _ = _find_pickle_scalar(operations, "seed")
    core_sha256, _ = _find_pickle_scalar(operations, "core_model_sha256")
    split_anchor = _find_pickle_key_index(operations, "split_hashes")
    split_hashes: dict[str, str] = {}
    search_index = split_anchor + 1
    for split_name in SPLIT_NAMES:
        split_hash, value_index = _find_pickle_scalar(operations, split_name, search_index)
        split_hashes[split_name] = str(split_hash)
        search_index = value_index + 1
    return {
        "dataset": str(dataset),
        "model": str(model),
        "seed": int(seed),
        "core_model_sha256": str(core_sha256).upper(),
        "split_hashes": split_hashes,
    }


def _summary_split_hashes(run: dict[str, Any]) -> dict[str, str] | None:
    split_hashes = run.get("split_hashes")
    if not isinstance(split_hashes, dict):
        return None
    if not all(isinstance(split_hashes.get(name), str) and split_hashes[name] for name in SPLIT_NAMES):
        return None
    return {name: split_hashes[name] for name in SPLIT_NAMES}


def _resolve_checkpoint_path(raw_path: Any) -> Path | None:
    if not isinstance(raw_path, str) or not raw_path.strip():
        return None
    normalized = raw_path.replace("\\", os.sep).replace("/", os.sep)
    return _resolve_project_path(Path(normalized))


def _append_error(report: dict[str, Any], code: str, message: str) -> None:
    report.setdefault("errors", []).append({"code": code, "message": message})


def _common_checkpoint_root(paths: set[Path]) -> Path | None:
    if not paths:
        return None
    parent_strings = [str(path.parent) for path in paths]
    return Path(os.path.commonpath(parent_strings)).resolve()


def _checkpoint_scope_is_safe(path: Path) -> bool:
    if path.parent == path:
        return False
    if path == PROJECT_ROOT:
        return False
    return True


def _audit_dataset(
    dataset_name: str,
    payload: Any,
    expected_seeds: list[int] | None,
    expected_core_sha256: str,
    current_core_sha256: str | None,
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "dataset": dataset_name,
        "status": "fail",
        "models": {},
        "paired_splits": [],
        "checkpoints": [],
        "errors": [],
    }
    if not isinstance(payload, dict):
        _append_error(report, "dataset_payload_invalid", "Dataset payload must be an object")
        return report

    run_maps: dict[str, dict[int, dict[str, Any]]] = {}
    seed_sets: dict[str, set[int]] = {}
    referenced_paths: set[Path] = set()

    for model_name in MODEL_NAMES:
        model_payload = payload.get(model_name)
        runs = model_payload.get("runs") if isinstance(model_payload, dict) else None
        model_report: dict[str, Any] = {"run_count": 0, "seeds": [], "duplicate_seeds": []}
        report["models"][model_name] = model_report
        if not isinstance(runs, list):
            _append_error(
                report,
                "model_runs_missing",
                f"{dataset_name}.{model_name}.runs must be an array",
            )
            run_maps[model_name] = {}
            seed_sets[model_name] = set()
            continue

        run_map: dict[int, dict[str, Any]] = {}
        duplicate_seeds: list[int] = []
        for run_index, run in enumerate(runs):
            if not isinstance(run, dict):
                _append_error(
                    report,
                    "run_invalid",
                    f"{model_name} run index {run_index} must be an object",
                )
                continue
            try:
                seed = int(run["seed"])
            except (KeyError, TypeError, ValueError):
                _append_error(
                    report,
                    "run_seed_invalid",
                    f"{model_name} run index {run_index} has no valid seed",
                )
                continue
            if seed in run_map:
                duplicate_seeds.append(seed)
            else:
                run_map[seed] = run
            if run.get("dataset") != dataset_name:
                _append_error(
                    report,
                    "summary_dataset_mismatch",
                    f"{model_name} seed {seed} reports dataset={run.get('dataset')!r}",
                )
            if run.get("model") != model_name:
                _append_error(
                    report,
                    "summary_model_mismatch",
                    f"{model_name} seed {seed} reports model={run.get('model')!r}",
                )

        seeds = sorted(run_map)
        model_report.update(
            {
                "run_count": len(runs),
                "seeds": seeds,
                "duplicate_seeds": sorted(duplicate_seeds),
            }
        )
        if duplicate_seeds:
            _append_error(
                report,
                "duplicate_seeds",
                f"{model_name} has duplicate seeds: {sorted(duplicate_seeds)}",
            )
        run_maps[model_name] = run_map
        seed_sets[model_name] = set(seeds)

    baseline_seeds = seed_sets.get(MODEL_NAMES[0], set())
    proposed_seeds = seed_sets.get(MODEL_NAMES[1], set())
    if baseline_seeds != proposed_seeds:
        _append_error(report, "paired_seed_mismatch", "The two model seed sets differ")
    effective_expected = set(expected_seeds) if expected_seeds is not None else baseline_seeds
    report["expected_seeds"] = sorted(effective_expected)
    for model_name in MODEL_NAMES:
        matches = seed_sets.get(model_name, set()) == effective_expected
        report["models"][model_name]["expected_seeds_match"] = matches
        if not matches:
            _append_error(
                report,
                "expected_seeds_mismatch",
                f"{model_name} seeds do not match {sorted(effective_expected)}",
            )

    audited_seeds = sorted(effective_expected | baseline_seeds | proposed_seeds)
    for seed in audited_seeds:
        paired_report: dict[str, Any] = {"seed": seed, "match": False, "split_hashes": {}}
        split_values: list[dict[str, str]] = []
        for model_name in MODEL_NAMES:
            run = run_maps.get(model_name, {}).get(seed)
            hashes = _summary_split_hashes(run) if run is not None else None
            paired_report["split_hashes"][model_name] = hashes
            if hashes is not None:
                split_values.append(hashes)
        paired_report["match"] = len(split_values) == 2 and split_values[0] == split_values[1]
        if not paired_report["match"]:
            _append_error(report, "paired_split_mismatch", f"Split hashes differ at seed {seed}")
        report["paired_splits"].append(paired_report)

    for model_name in MODEL_NAMES:
        for seed, run in sorted(run_maps.get(model_name, {}).items()):
            checkpoint_path = _resolve_checkpoint_path(run.get("checkpoint"))
            summary_hashes = _summary_split_hashes(run)
            checkpoint_report: dict[str, Any] = {
                "model": model_name,
                "seed": seed,
                "path": _display_path(checkpoint_path) if checkpoint_path is not None else None,
                "exists": checkpoint_path is not None and checkpoint_path.is_file(),
                "metadata": None,
                "matches": {},
            }
            report["checkpoints"].append(checkpoint_report)
            if checkpoint_path is None:
                _append_error(
                    report, "checkpoint_path_missing", f"{model_name} seed {seed} has no checkpoint path"
                )
                continue
            if checkpoint_path in referenced_paths:
                _append_error(
                    report,
                    "checkpoint_path_duplicate",
                    f"Checkpoint path is referenced more than once: {_display_path(checkpoint_path)}",
                )
            referenced_paths.add(checkpoint_path)
            if not checkpoint_path.is_file():
                _append_error(
                    report,
                    "checkpoint_missing",
                    f"Checkpoint does not exist: {_display_path(checkpoint_path)}",
                )
                continue
            try:
                metadata = _read_checkpoint_metadata(checkpoint_path)
            except Exception as exc:
                _append_error(
                    report,
                    "checkpoint_metadata_error",
                    f"{_display_path(checkpoint_path)}: {type(exc).__name__}: {exc}",
                )
                continue

            checkpoint_report["metadata"] = metadata
            matches = {
                "dataset": metadata["dataset"] == run.get("dataset") == dataset_name,
                "model": metadata["model"] == run.get("model") == model_name,
                "seed": metadata["seed"] == int(run["seed"]) == seed,
                "split_hashes": summary_hashes is not None
                and metadata["split_hashes"] == summary_hashes,
                "expected_core_sha256": metadata["core_model_sha256"] == expected_core_sha256,
                "current_core_sha256": current_core_sha256 is not None
                and metadata["core_model_sha256"] == current_core_sha256,
            }
            checkpoint_report["matches"] = matches
            for field, matched in matches.items():
                if not matched:
                    _append_error(
                        report,
                        "checkpoint_metadata_mismatch",
                        f"{model_name} seed {seed} checkpoint {field} does not match",
                    )

    checkpoint_root = _common_checkpoint_root(referenced_paths)
    report["checkpoint_scope"] = _display_path(checkpoint_root) if checkpoint_root else None
    if checkpoint_root is None or not _checkpoint_scope_is_safe(checkpoint_root):
        report["extra_checkpoint_check"] = {
            "status": "fail",
            "actual_count": None,
            "referenced_count": len(referenced_paths),
            "extra": [],
            "missing": [],
        }
        _append_error(report, "checkpoint_scope_unsafe", "Cannot derive a safe checkpoint scope")
    else:
        actual_paths = {path.resolve() for path in checkpoint_root.rglob("*.pt")}
        extra_paths = actual_paths - referenced_paths
        missing_paths = referenced_paths - actual_paths
        report["extra_checkpoint_check"] = {
            "status": "pass" if not extra_paths and not missing_paths else "fail",
            "actual_count": len(actual_paths),
            "referenced_count": len(referenced_paths),
            "extra": sorted(_display_path(path) for path in extra_paths),
            "missing": sorted(_display_path(path) for path in missing_paths),
        }
        if extra_paths:
            _append_error(
                report,
                "extra_checkpoints",
                f"Found {len(extra_paths)} unreferenced checkpoint(s) under {_display_path(checkpoint_root)}",
            )
        if missing_paths:
            _append_error(
                report,
                "missing_checkpoints",
                f"Missing {len(missing_paths)} referenced checkpoint(s)",
            )

    report["status"] = "pass" if not report["errors"] else "fail"
    return report


def _infer_expected_seeds(payload: dict[str, Any]) -> tuple[list[int] | None, str]:
    arguments = payload.get("args")
    if not isinstance(arguments, dict):
        return None, "baseline_model"
    try:
        first_seed = int(arguments["seed"])
        run_count = int(arguments["runs"])
    except (KeyError, TypeError, ValueError):
        return None, "baseline_model"
    if run_count <= 0:
        return None, "baseline_model"
    return list(range(first_seed, first_seed + run_count)), "summary_args"


def run_audit(
    summary_path: Path,
    expected_seeds_specification: str | None,
    expected_core_specification: str | None,
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "schema_version": 1,
        "audit_type": "paired_compare_run",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "summary": _display_path(summary_path),
        "status": "fail",
        "models": list(MODEL_NAMES),
        "errors": [],
        "datasets": [],
    }
    if not summary_path.is_file():
        raise AuditInputError(f"Summary JSON does not exist: {_display_path(summary_path)}")
    try:
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AuditInputError(f"Cannot read summary JSON: {type(exc).__name__}: {exc}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("datasets"), dict):
        raise AuditInputError("Summary JSON must contain a datasets object")

    if expected_seeds_specification is not None:
        expected_seeds = _parse_expected_seeds(expected_seeds_specification)
        expected_seed_source = "command_line"
    else:
        expected_seeds, expected_seed_source = _infer_expected_seeds(payload)
    report["expected_seeds"] = expected_seeds
    report["expected_seed_source"] = expected_seed_source

    core_model_path = PROJECT_ROOT / "models" / "aslam.py"
    current_core_sha256 = _sha256(core_model_path) if core_model_path.is_file() else None
    if expected_core_specification is not None:
        expected_core_sha256 = _normalize_sha256(
            expected_core_specification, "--expected-core-sha256"
        )
        expected_core_source = "command_line"
    elif current_core_sha256 is not None:
        expected_core_sha256 = current_core_sha256
        expected_core_source = "current_core_model"
    else:
        raise AuditInputError("models/aslam.py is missing and no expected core SHA256 was supplied")
    report["core_model"] = {
        "path": _display_path(core_model_path),
        "expected_sha256": expected_core_sha256,
        "expected_source": expected_core_source,
        "current_sha256": current_core_sha256,
        "match": current_core_sha256 == expected_core_sha256,
    }
    if current_core_sha256 != expected_core_sha256:
        _append_error(report, "current_core_sha256_mismatch", "Current models/aslam.py hash differs")

    for dataset_name, dataset_payload in payload["datasets"].items():
        dataset_report = _audit_dataset(
            dataset_name=str(dataset_name),
            payload=dataset_payload,
            expected_seeds=expected_seeds,
            expected_core_sha256=expected_core_sha256,
            current_core_sha256=current_core_sha256,
        )
        report["datasets"].append(dataset_report)
    if not report["datasets"]:
        _append_error(report, "datasets_empty", "Summary datasets object is empty")
    if any(dataset["status"] != "pass" for dataset in report["datasets"]):
        _append_error(report, "dataset_audit_failed", "One or more dataset audits failed")
    report["status"] = "pass" if not report["errors"] else "fail"
    return report


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary_path, path)


def main() -> int:
    args = build_parser().parse_args()
    output_path = _resolve_project_path(args.output) if args.output is not None else None
    summary_error = None
    if args.summary_path is not None and args.summary_option is not None:
        summary_error = "Provide the summary either positionally or with --summary, not both."
    raw_summary_path = args.summary_option or args.summary_path
    if raw_summary_path is None:
        summary_error = "A summary JSON path is required."
    summary_path = _resolve_project_path(raw_summary_path) if raw_summary_path is not None else None
    if summary_error is not None:
        report = {
            "schema_version": 1,
            "audit_type": "paired_compare_run",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "summary": _display_path(summary_path) if summary_path is not None else None,
            "status": "fail",
            "errors": [{"code": "summary_argument_error", "message": summary_error}],
            "datasets": [],
        }
    else:
        try:
            report = run_audit(
                summary_path=summary_path,
                expected_seeds_specification=args.expected_seeds,
                expected_core_specification=args.expected_core_sha256,
            )
        except Exception as exc:
            report = {
                "schema_version": 1,
                "audit_type": "paired_compare_run",
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "summary": _display_path(summary_path),
                "status": "fail",
                "errors": [
                    {"code": "fatal_audit_error", "message": f"{type(exc).__name__}: {exc}"}
                ],
                "datasets": [],
            }

    if output_path is not None:
        try:
            _write_json(output_path, report)
        except OSError as exc:
            print(f"Failed to write audit JSON: {exc}", file=sys.stderr)
            return 2
        print(f"paired-run audit {report['status'].upper()}: {_display_path(output_path)}")
    else:
        print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
