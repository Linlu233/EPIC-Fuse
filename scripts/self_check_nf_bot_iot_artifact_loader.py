from __future__ import annotations

from pathlib import Path

import torch

try:
    from utils.nf_bot_iot_artifacts import load_nf_bot_iot_fixed_artifact
except ModuleNotFoundError:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from utils.nf_bot_iot_artifacts import load_nf_bot_iot_fixed_artifact


def main() -> int:
    artifact = load_nf_bot_iot_fixed_artifact(
        "results/revision_2026/nf_bot_iot_static_protocol",
        "tmp/nf_hard_negative_smoke_seed2",
        seed=2,
    )
    assert artifact.num_nodes == 77_177
    assert artifact.num_features == 6
    assert artifact.full_edge_index.size(1) == 2 * 493_513
    assert artifact.train_message_edge_index.size(1) == 2 * 258_618
    for split_name in ("train", "validation", "test"):
        fixed_split = artifact.splits[split_name]
        edge_index, labels = fixed_split.binary_inputs(1)
        positive_count = fixed_split.positive_edge_index.size(1)
        assert edge_index.shape == (2, positive_count * 2)
        assert labels.shape == (positive_count * 2,)
        assert torch.all(labels[:positive_count] == 1)
        assert torch.all(labels[positive_count:] == 0)
        first_batch = next(fixed_split.iter_ranking_batches(32))
        assert first_batch[0].shape == (2, 32)
        assert first_batch[1].shape == (2, 32, 1)
        assert first_batch[2].shape == (32, 1)
    print("NF-BoT-IoT fixed-artifact loader self-check: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
