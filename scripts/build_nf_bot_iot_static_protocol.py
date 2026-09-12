from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


SCHEMA_VERSION = "nf-bot-iot-static-unseen-ip-v1"
PROTOCOL_BITS = 32
ATTACK_SHIFT = 32
LABEL_SHIFT = 48
COUNT_SHIFT = 56
ATTACK_MASK = (1 << 16) - 1
LABEL_MASK = (1 << 8) - 1
PROTOCOL_MASK = (1 << PROTOCOL_BITS) - 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build static unseen-IP protocol artifacts from the official "
            "NF-BoT-IoT v1 CSV."
        )
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/revision_2026/nf_bot_iot_static_protocol"),
    )
    parser.add_argument("--seeds", default="2,3,4,5,6,7,8,9,10,11")
    parser.add_argument("--validation-ip-ratio", type=float, default=0.15)
    parser.add_argument("--test-ip-ratio", type=float, default=0.15)
    parser.add_argument("--write-artifacts", action="store_true")
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def array_sha256(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        contiguous = np.ascontiguousarray(array)
        digest.update(str(contiguous.dtype).encode("utf-8"))
        digest.update(np.asarray(contiguous.shape, dtype=np.int64).tobytes())
        digest.update(contiguous.tobytes())
    return digest.hexdigest().upper()


def packed_pair(left: int, right: int) -> int:
    return (left << 32) | right


def pack_metadata(
    protocol_mask: int,
    attack_mask: int,
    label_mask: int,
    flow_count: int,
) -> int:
    return (
        protocol_mask
        | (attack_mask << ATTACK_SHIFT)
        | (label_mask << LABEL_SHIFT)
        | (flow_count << COUNT_SHIFT)
    )


def unpack_metadata(metadata: int) -> tuple[int, int, int, int]:
    protocol_mask = metadata & PROTOCOL_MASK
    attack_mask = (metadata >> ATTACK_SHIFT) & ATTACK_MASK
    label_mask = (metadata >> LABEL_SHIFT) & LABEL_MASK
    flow_count = metadata >> COUNT_SHIFT
    return protocol_mask, attack_mask, label_mask, flow_count


def pseudonymize_ip(address: str) -> str:
    return hashlib.sha256(
        f"nf-bot-iot-v1-ip:{address}".encode("utf-8")
    ).hexdigest()[:16]


def load_graph(path: Path) -> dict[str, Any]:
    ip_ids: dict[str, int] = {}
    endpoint_ids: dict[tuple[int, int], int] = {}
    ip_addresses: list[str] = []
    ip_role_masks: list[int] = []
    endpoint_ip_ids: list[int] = []
    endpoint_ports: list[int] = []
    endpoint_role_masks: list[int] = []
    edge_metadata: dict[int, int] = {}
    attack_codes: dict[str, int] = {}
    label_codes: dict[str, int] = {}
    malformed_rows = 0
    self_loop_flows = 0
    flow_count = 0

    def get_ip_id(address: str) -> int:
        if address not in ip_ids:
            ip_ids[address] = len(ip_addresses)
            ip_addresses.append(address)
            ip_role_masks.append(0)
        return ip_ids[address]

    def get_endpoint_id(ip_id: int, port: int) -> int:
        key = (ip_id, port)
        if key not in endpoint_ids:
            endpoint_ids[key] = len(endpoint_ip_ids)
            endpoint_ip_ids.append(ip_id)
            endpoint_ports.append(port)
            endpoint_role_masks.append(0)
        return endpoint_ids[key]

    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        if "Label" not in header or "Attack" not in header:
            raise ValueError("The official Label and Attack columns are required.")
        if any("TIMESTAMP" in column.upper() for column in header):
            raise ValueError(
                "This builder is registered for the timestamp-free static protocol."
            )

        for row in reader:
            flow_count += 1
            try:
                source_ip = row["IPV4_SRC_ADDR"].strip()
                destination_ip = row["IPV4_DST_ADDR"].strip()
                source_port = int(row["L4_SRC_PORT"])
                destination_port = int(row["L4_DST_PORT"])
                protocol = int(row["PROTOCOL"])
                attack = row["Attack"].strip()
                label = row["Label"].strip()
            except (KeyError, TypeError, ValueError):
                malformed_rows += 1
                continue

            if not 0 <= protocol < PROTOCOL_BITS:
                raise ValueError(f"Protocol {protocol} exceeds the mask range.")
            if attack not in attack_codes:
                if len(attack_codes) >= 16:
                    raise ValueError("More than 16 attack categories are unsupported.")
                attack_codes[attack] = len(attack_codes)
            if label not in label_codes:
                if len(label_codes) >= 8:
                    raise ValueError("More than 8 labels are unsupported.")
                label_codes[label] = len(label_codes)

            source_ip_id = get_ip_id(source_ip)
            destination_ip_id = get_ip_id(destination_ip)
            source_endpoint_id = get_endpoint_id(source_ip_id, source_port)
            destination_endpoint_id = get_endpoint_id(
                destination_ip_id, destination_port
            )
            ip_role_masks[source_ip_id] |= 1
            ip_role_masks[destination_ip_id] |= 2
            endpoint_role_masks[source_endpoint_id] |= 1
            endpoint_role_masks[destination_endpoint_id] |= 2

            if source_endpoint_id == destination_endpoint_id:
                self_loop_flows += 1
                continue

            left = min(source_endpoint_id, destination_endpoint_id)
            right = max(source_endpoint_id, destination_endpoint_id)
            edge_key = packed_pair(left, right)
            old_protocols, old_attacks, old_labels, old_count = unpack_metadata(
                edge_metadata.get(edge_key, 0)
            )
            edge_metadata[edge_key] = pack_metadata(
                old_protocols | (1 << protocol),
                old_attacks | (1 << attack_codes[attack]),
                old_labels | (1 << label_codes[label]),
                old_count + 1,
            )

    sorted_edge_keys = sorted(edge_metadata)
    left_nodes = np.fromiter(
        (edge_key >> 32 for edge_key in sorted_edge_keys), dtype=np.int64
    )
    right_nodes = np.fromiter(
        (edge_key & 0xFFFFFFFF for edge_key in sorted_edge_keys),
        dtype=np.int64,
    )
    metadata_values = [edge_metadata[edge_key] for edge_key in sorted_edge_keys]
    unpacked = [unpack_metadata(metadata) for metadata in metadata_values]
    edge_protocol_masks = np.fromiter(
        (item[0] for item in unpacked), dtype=np.uint32
    )
    edge_attack_masks = np.fromiter(
        (item[1] for item in unpacked), dtype=np.uint16
    )
    edge_label_masks = np.fromiter(
        (item[2] for item in unpacked), dtype=np.uint8
    )
    edge_flow_counts = np.fromiter(
        (item[3] for item in unpacked), dtype=np.uint32
    )
    full_positive_edges = np.stack((left_nodes, right_nodes), axis=0)

    endpoint_ports_array = np.asarray(endpoint_ports, dtype=np.int32)
    node_features = build_intrinsic_node_features(endpoint_ports_array)
    conflicted_labels = int(
        np.count_nonzero(
            np.bitwise_and(edge_label_masks, edge_label_masks - 1)
        )
    )

    return {
        "header": header,
        "flow_count": flow_count,
        "malformed_rows": malformed_rows,
        "self_loop_flows": self_loop_flows,
        "ip_addresses": ip_addresses,
        "ip_role_masks": np.asarray(ip_role_masks, dtype=np.uint8),
        "endpoint_ip_ids": np.asarray(endpoint_ip_ids, dtype=np.int32),
        "endpoint_ports": endpoint_ports_array,
        "endpoint_role_masks": np.asarray(endpoint_role_masks, dtype=np.uint8),
        "node_features": node_features,
        "full_positive_edges": full_positive_edges,
        "edge_protocol_masks": edge_protocol_masks,
        "edge_attack_masks": edge_attack_masks,
        "edge_label_masks": edge_label_masks,
        "edge_flow_counts": edge_flow_counts,
        "attack_codes": attack_codes,
        "label_codes": label_codes,
        "conflicted_labels": conflicted_labels,
    }


def build_intrinsic_node_features(ports: np.ndarray) -> np.ndarray:
    features = np.zeros((ports.size, 6), dtype=np.float32)
    features[:, 0] = 1.0
    features[:, 1] = np.log1p(ports) / math.log1p(65535)
    features[:, 2] = ports == 0
    features[:, 3] = (ports >= 1) & (ports <= 1023)
    features[:, 4] = (ports >= 1024) & (ports <= 49151)
    features[:, 5] = ports >= 49152
    return features


def split_counts(size: int, validation_ratio: float, test_ratio: float) -> tuple[int, int, int]:
    if size <= 0:
        return 0, 0, 0
    if size == 1:
        return 1, 0, 0
    if size == 2:
        return 1, 0, 1

    validation_count = max(1, round(size * validation_ratio))
    test_count = max(1, round(size * test_ratio))
    train_count = size - validation_count - test_count
    while train_count < 1:
        if validation_count >= test_count and validation_count > 1:
            validation_count -= 1
        elif test_count > 1:
            test_count -= 1
        train_count = size - validation_count - test_count
    return train_count, validation_count, test_count


def assign_ip_groups(
    ip_addresses: list[str],
    role_masks: np.ndarray,
    edge_weights: np.ndarray,
    seed: int,
    validation_ratio: float,
    test_ratio: float,
) -> np.ndarray:
    groups = np.zeros(len(ip_addresses), dtype=np.uint8)
    target_fractions = np.asarray(
        [1.0 - validation_ratio - test_ratio, validation_ratio, test_ratio],
        dtype=np.float64,
    )
    for role_mask in sorted(set(int(value) for value in role_masks)):
        members = [
            index
            for index, value in enumerate(role_masks)
            if int(value) == role_mask
        ]
        members.sort(
            key=lambda index: (
                -int(edge_weights[index]),
                hashlib.sha256(
                    f"{seed}:{ip_addresses[index]}".encode("utf-8")
                ).digest(),
            )
        )
        train_count, validation_count, test_count = split_counts(
            len(members), validation_ratio, test_ratio
        )
        remaining_capacity = [train_count, validation_count, test_count]
        assigned_weight = np.zeros(3, dtype=np.float64)
        total_weight = float(np.sum(edge_weights[members]))
        target_weight = np.maximum(target_fractions * total_weight, 1.0)

        for member in members:
            candidates = [
                group
                for group, capacity in enumerate(remaining_capacity)
                if capacity > 0
            ]
            group = min(
                candidates,
                key=lambda candidate: (
                    (
                        assigned_weight[candidate]
                        + float(edge_weights[member])
                    )
                    / target_weight[candidate],
                    hashlib.sha256(
                        f"{seed}:{ip_addresses[member]}:{candidate}".encode(
                            "utf-8"
                        )
                    ).digest(),
                ),
            )
            groups[member] = group
            remaining_capacity[group] -= 1
            assigned_weight[group] += float(edge_weights[member])
    return groups


def edge_attack_counts(
    edge_attack_masks: np.ndarray,
    edge_selection: np.ndarray,
    attack_codes: dict[str, int],
) -> dict[str, int]:
    selected_masks = edge_attack_masks[edge_selection]
    return {
        attack: int(np.count_nonzero(selected_masks & (1 << code)))
        for attack, code in sorted(attack_codes.items())
    }


def build_seed_split(
    graph: dict[str, Any],
    seed: int,
    validation_ratio: float,
    test_ratio: float,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    edge_index = graph["full_positive_edges"]
    endpoint_ip_ids = graph["endpoint_ip_ids"]
    left_ip_ids = endpoint_ip_ids[edge_index[0]]
    right_ip_ids = endpoint_ip_ids[edge_index[1]]
    ip_edge_weights = np.zeros(len(graph["ip_addresses"]), dtype=np.int64)
    np.add.at(ip_edge_weights, left_ip_ids, 1)
    distinct_ip_edge = left_ip_ids != right_ip_ids
    np.add.at(ip_edge_weights, right_ip_ids[distinct_ip_edge], 1)
    ip_groups = assign_ip_groups(
        graph["ip_addresses"],
        graph["ip_role_masks"],
        ip_edge_weights,
        seed,
        validation_ratio,
        test_ratio,
    )
    left_groups = ip_groups[endpoint_ip_ids[edge_index[0]]]
    right_groups = ip_groups[endpoint_ip_ids[edge_index[1]]]
    edge_groups = np.maximum(left_groups, right_groups)
    train_selection = edge_groups == 0
    validation_selection = edge_groups == 1
    test_selection = edge_groups == 2
    both_test_ips = (left_groups == 2) & (right_groups == 2)
    both_validation_ips = (left_groups == 1) & (right_groups == 1)
    if not np.all(train_selection | validation_selection | test_selection):
        raise RuntimeError("Every positive edge must belong to exactly one split.")
    if np.any((train_selection.astype(np.uint8) + validation_selection + test_selection) != 1):
        raise RuntimeError("Positive-edge split masks overlap.")
    if np.any(left_groups[train_selection] != 0) or np.any(
        right_groups[train_selection] != 0
    ):
        raise RuntimeError("Held-out IP leaked into the training graph.")
    if np.any(left_groups[validation_selection] == 2) or np.any(
        right_groups[validation_selection] == 2
    ):
        raise RuntimeError("Test IP leaked into the validation split.")
    if not np.all(
        (left_groups[validation_selection] == 1)
        | (right_groups[validation_selection] == 1)
    ):
        raise RuntimeError("Validation edge lacks a validation-held-out IP.")
    if not np.all(
        (left_groups[test_selection] == 2)
        | (right_groups[test_selection] == 2)
    ):
        raise RuntimeError("Test edge lacks a test-held-out IP.")

    arrays = {
        "ip_group": ip_groups,
        "train_positive_edge_index": edge_index[:, train_selection],
        "validation_positive_edge_index": edge_index[:, validation_selection],
        "test_positive_edge_index": edge_index[:, test_selection],
        "train_edge_indices": np.flatnonzero(train_selection).astype(np.int64),
        "validation_edge_indices": np.flatnonzero(validation_selection).astype(
            np.int64
        ),
        "test_edge_indices": np.flatnonzero(test_selection).astype(np.int64),
    }
    group_counts = {
        "train": int(np.count_nonzero(ip_groups == 0)),
        "validation": int(np.count_nonzero(ip_groups == 1)),
        "test": int(np.count_nonzero(ip_groups == 2)),
    }
    role_group_counts = {}
    for role_name, role_mask in (
        ("source_only", 1),
        ("destination_only", 2),
        ("both_roles", 3),
    ):
        role_selection = graph["ip_role_masks"] == role_mask
        role_group_counts[role_name] = {
            "train": int(np.count_nonzero(role_selection & (ip_groups == 0))),
            "validation": int(
                np.count_nonzero(role_selection & (ip_groups == 1))
            ),
            "test": int(np.count_nonzero(role_selection & (ip_groups == 2))),
        }

    summary = {
        "seed": seed,
        "ip_group_counts": group_counts,
        "ip_role_group_counts": role_group_counts,
        "positive_edge_counts": {
            "train": int(np.count_nonzero(train_selection)),
            "validation": int(np.count_nonzero(validation_selection)),
            "test": int(np.count_nonzero(test_selection)),
        },
        "strictly_both_endpoint_ips_held_out": {
            "validation": int(np.count_nonzero(both_validation_ips)),
            "test": int(np.count_nonzero(both_test_ips)),
        },
        "edge_attack_counts": {
            "train": edge_attack_counts(
                graph["edge_attack_masks"],
                train_selection,
                graph["attack_codes"],
            ),
            "validation": edge_attack_counts(
                graph["edge_attack_masks"],
                validation_selection,
                graph["attack_codes"],
            ),
            "test": edge_attack_counts(
                graph["edge_attack_masks"],
                test_selection,
                graph["attack_codes"],
            ),
        },
        "hashes": {
            "ip_group": array_sha256(ip_groups),
            "train_positive_edge_index": array_sha256(
                arrays["train_positive_edge_index"]
            ),
            "validation_positive_edge_index": array_sha256(
                arrays["validation_positive_edge_index"]
            ),
            "test_positive_edge_index": array_sha256(
                arrays["test_positive_edge_index"]
            ),
        },
    }
    return arrays, summary


def save_npz_new(path: Path, arrays: dict[str, np.ndarray]) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def save_json_new(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    if args.validation_ip_ratio < 0 or args.test_ip_ratio < 0:
        raise ValueError("IP split ratios must be non-negative.")
    if args.validation_ip_ratio + args.test_ip_ratio >= 1:
        raise ValueError("Validation and test IP ratios must sum to less than 1.")
    seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Seeds must be a non-empty unique comma-separated list.")

    graph = load_graph(args.input)
    ip_hashes = np.asarray(
        [pseudonymize_ip(address) for address in graph["ip_addresses"]],
        dtype="U16",
    )
    graph_arrays = {
        "node_features": graph["node_features"],
        "endpoint_ip_id": graph["endpoint_ip_ids"],
        "endpoint_port": graph["endpoint_ports"],
        "endpoint_role_mask_audit_only": graph["endpoint_role_masks"],
        "ip_hash": ip_hashes,
        "ip_role_mask_audit_only": graph["ip_role_masks"],
        "full_positive_edge_index": graph["full_positive_edges"],
        "edge_protocol_mask_audit_only": graph["edge_protocol_masks"],
        "edge_attack_mask_audit_only": graph["edge_attack_masks"],
        "edge_label_mask_audit_only": graph["edge_label_masks"],
        "edge_flow_count_audit_only": graph["edge_flow_counts"],
    }
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "dataset": "NF-BoT-IoT",
        "release": "version 1",
        "doi": "10.48610/62e6d80",
        "input": {
            "path": str(args.input.resolve()),
            "bytes": args.input.stat().st_size,
            "sha256": file_sha256(args.input),
            "header": graph["header"],
            "timestamp_columns": [],
        },
        "protocol": {
            "task": "static unseen-IP endpoint link prediction",
            "node": "IP:port endpoint",
            "positive_edge": "unique undirected endpoint pair observed in at least one flow",
            "ip_grouping": "role-stratified deterministic IP-edge-mass-balanced assignment with SHA256 tie breaking",
            "message_passing": "training positive edges only",
            "node_features": [
                "bias",
                "log_normalized_port",
                "port_is_zero",
                "port_is_well_known",
                "port_is_registered",
                "port_is_dynamic",
            ],
            "excluded_model_inputs": [
                "IP address",
                "Label",
                "Attack",
                "flow aggregates derived from validation/test flows",
            ],
            "endpoint_symmetry": "average logits for (u,v) and (v,u)",
            "known_positive_exclusion": "complete official v1 CSV graph",
            "temporal_claim": "prohibited because no timestamp column exists",
        },
        "graph_counts": {
            "flows": graph["flow_count"],
            "malformed_rows": graph["malformed_rows"],
            "self_loop_flows_excluded": graph["self_loop_flows"],
            "ip_addresses": len(graph["ip_addresses"]),
            "ip_port_endpoints": graph["endpoint_ip_ids"].size,
            "unique_undirected_positive_edges": graph[
                "full_positive_edges"
            ].shape[1],
            "edges_with_conflicting_binary_labels": graph["conflicted_labels"],
        },
        "codebooks": {
            "ip_role_mask": {"source": 1, "destination": 2, "both": 3},
            "attack": graph["attack_codes"],
            "label": graph["label_codes"],
        },
        "graph_hashes": {
            name: array_sha256(array) for name, array in graph_arrays.items()
        },
        "validation_ip_ratio": args.validation_ip_ratio,
        "test_ip_ratio": args.test_ip_ratio,
        "seeds": [],
        "artifacts_written": args.write_artifacts,
    }

    if args.write_artifacts:
        graph_path = args.output_dir / "graph.npz"
        save_npz_new(graph_path, graph_arrays)
        manifest["graph_artifact"] = {
            "path": str(graph_path),
            "sha256": file_sha256(graph_path),
        }

    for seed in seeds:
        split_arrays, split_summary = build_seed_split(
            graph,
            seed,
            args.validation_ip_ratio,
            args.test_ip_ratio,
        )
        if args.write_artifacts:
            split_path = args.output_dir / f"split_seed_{seed}.npz"
            save_npz_new(split_path, split_arrays)
            split_summary["artifact"] = {
                "path": str(split_path),
                "sha256": file_sha256(split_path),
            }
        manifest["seeds"].append(split_summary)

    if args.write_artifacts:
        manifest_path = args.output_dir / "manifest.json"
        save_json_new(manifest_path, manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
