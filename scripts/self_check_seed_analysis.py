from __future__ import annotations

import copy
import json
import math
import tempfile
from pathlib import Path

from analyze_seed_results import bytes_to_mib, load_efficiency


MIB_BYTES = 1024**2


def make_run(
    seed: int,
    *,
    parameters: int,
    train_seconds: float,
    peak_memory_bytes: int,
) -> dict[str, object]:
    return {
        "seed": seed,
        "split_hashes": {"train_pos": "same", "test_neg": "same"},
        "efficiency": {
            "parameters": parameters,
            "train_seconds": train_seconds,
            "peak_memory_bytes": peak_memory_bytes,
        },
    }


def make_payload() -> dict[str, object]:
    return {
        "args": {"seed": 7, "runs": 2},
        "datasets": {
            "Synthetic": {
                "aslam": {
                    "runs": [
                        make_run(
                            7,
                            parameters=100,
                            train_seconds=2.0,
                            peak_memory_bytes=MIB_BYTES,
                        ),
                        make_run(
                            8,
                            parameters=100,
                            train_seconds=4.0,
                            peak_memory_bytes=2 * MIB_BYTES,
                        ),
                    ]
                },
                "aslam_ssmattn": {
                    "runs": [
                        make_run(
                            7,
                            parameters=150,
                            train_seconds=4.0,
                            peak_memory_bytes=2 * MIB_BYTES,
                        ),
                        make_run(
                            8,
                            parameters=150,
                            train_seconds=8.0,
                            peak_memory_bytes=4 * MIB_BYTES,
                        ),
                    ]
                },
            }
        },
    }


def write_fixture(root: Path, payload: dict[str, object], filename: str) -> dict[str, str]:
    fixture_path = root / filename
    fixture_path.write_text(json.dumps(payload), encoding="utf-8")
    return {
        "display_name": "Synthetic",
        "source_key": "Synthetic",
        "filename": filename,
    }


def expect_value_error(action: object, expected_text: str) -> None:
    try:
        action()
    except ValueError as error:
        assert expected_text in str(error), str(error)
    else:
        raise AssertionError(f"Expected ValueError containing {expected_text!r}")


def main() -> None:
    assert math.isclose(bytes_to_mib(MIB_BYTES), 1.0)

    with tempfile.TemporaryDirectory() as temporary_directory:
        root = Path(temporary_directory)
        payload = make_payload()
        dataset_spec = write_fixture(root, payload, "valid.json")
        summary = load_efficiency(root, dataset_spec)

        baseline = summary["models"]["aslam"]
        comparisons = summary["comparisons"]
        assert baseline["parameters"]["constant_value"] == 100
        assert math.isclose(baseline["parameters"]["std"], 0.0)
        assert math.isclose(baseline["peak_memory_bytes"]["mean_mib"], 1.5)
        assert math.isclose(comparisons["parameters"]["paired_difference"]["mean"], 50.0)
        assert math.isclose(comparisons["parameters"]["relative_multiplier"]["mean"], 1.5)
        assert math.isclose(comparisons["train_seconds"]["paired_difference"]["mean"], 3.0)
        assert math.isclose(comparisons["train_seconds"]["relative_multiplier"]["mean"], 2.0)
        assert math.isclose(
            comparisons["peak_memory_bytes"]["paired_difference"]["mean_mib"],
            1.5,
        )
        assert math.isclose(
            comparisons["peak_memory_bytes"]["relative_multiplier"]["mean"],
            2.0,
        )

        missing_field_payload = copy.deepcopy(payload)
        del missing_field_payload["datasets"]["Synthetic"]["aslam_ssmattn"]["runs"][1][
            "efficiency"
        ]["peak_memory_bytes"]
        missing_spec = write_fixture(root, missing_field_payload, "missing.json")
        expect_value_error(
            lambda: load_efficiency(root, missing_spec),
            "efficiency.peak_memory_bytes",
        )

        inconsistent_parameters_payload = copy.deepcopy(payload)
        inconsistent_parameters_payload["datasets"]["Synthetic"]["aslam"]["runs"][1][
            "efficiency"
        ]["parameters"] = 101
        inconsistent_spec = write_fixture(
            root,
            inconsistent_parameters_payload,
            "inconsistent.json",
        )
        expect_value_error(
            lambda: load_efficiency(root, inconsistent_spec),
            "Parameter count must be constant across seeds",
        )

    print("seed analysis self-check passed")


if __name__ == "__main__":
    main()
