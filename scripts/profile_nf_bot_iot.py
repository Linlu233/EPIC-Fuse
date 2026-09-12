from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


PROFILE_VERSION = "nf-bot-iot-profile-v1"
REQUIRED_COLUMNS = (
    "IPV4_SRC_ADDR",
    "L4_SRC_PORT",
    "IPV4_DST_ADDR",
    "L4_DST_PORT",
    "PROTOCOL",
    "L7_PROTO",
    "IN_BYTES",
    "OUT_BYTES",
    "IN_PKTS",
    "OUT_PKTS",
    "TCP_FLAGS",
    "FLOW_DURATION_MILLISECONDS",
    "Label",
    "Attack",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Profile the official NF-BoT-IoT v1 CSV without loading it into memory."
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def packed_pair(left: int, right: int) -> int:
    return (left << 32) | right


def timestamp_columns(columns: list[str]) -> list[str]:
    candidates = []
    for column in columns:
        normalized = column.upper()
        if "DURATION" in normalized:
            continue
        if any(
            token in normalized
            for token in (
                "TIMESTAMP",
                "FLOW_START",
                "FLOW_END",
                "START_TIME",
                "END_TIME",
                "FIRST_SEEN",
                "LAST_SEEN",
                "DATETIME",
            )
        ):
            candidates.append(column)
    return candidates


def profile_csv(path: Path) -> dict[str, Any]:
    ip_ids: dict[str, int] = {}
    endpoint_ids: dict[tuple[int, int], int] = {}
    source_ip_ids: set[int] = set()
    destination_ip_ids: set[int] = set()
    source_endpoint_ids: set[int] = set()
    destination_endpoint_ids: set[int] = set()
    directed_ip_edges: set[int] = set()
    undirected_ip_edges: set[int] = set()
    directed_endpoint_label_masks: dict[int, int] = {}
    undirected_endpoint_label_masks: dict[int, int] = {}
    self_loop_endpoint_edges: set[int] = set()
    labels: Counter[str] = Counter()
    attacks: Counter[str] = Counter()
    protocols: Counter[str] = Counter()
    source_ports: Counter[int] = Counter()
    destination_ports: Counter[int] = Counter()
    malformed_rows = 0
    self_loop_flows = 0
    row_count = 0
    label_codes: dict[str, int] = {}

    def get_ip_id(address: str) -> int:
        if address not in ip_ids:
            ip_ids[address] = len(ip_ids)
        return ip_ids[address]

    def get_endpoint_id(ip_id: int, port: int) -> int:
        key = (ip_id, port)
        if key not in endpoint_ids:
            endpoint_ids[key] = len(endpoint_ids)
        return endpoint_ids[key]

    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        missing_columns = sorted(set(REQUIRED_COLUMNS) - set(header))
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")

        for row in reader:
            row_count += 1
            try:
                source_ip = row["IPV4_SRC_ADDR"].strip()
                destination_ip = row["IPV4_DST_ADDR"].strip()
                source_port = int(row["L4_SRC_PORT"])
                destination_port = int(row["L4_DST_PORT"])
                label = row["Label"].strip()
                attack = row["Attack"].strip()
                protocol = row["PROTOCOL"].strip()
            except (KeyError, TypeError, ValueError):
                malformed_rows += 1
                continue

            source_ip_id = get_ip_id(source_ip)
            destination_ip_id = get_ip_id(destination_ip)
            source_endpoint_id = get_endpoint_id(source_ip_id, source_port)
            destination_endpoint_id = get_endpoint_id(
                destination_ip_id, destination_port
            )

            source_ip_ids.add(source_ip_id)
            destination_ip_ids.add(destination_ip_id)
            source_endpoint_ids.add(source_endpoint_id)
            destination_endpoint_ids.add(destination_endpoint_id)
            directed_ip_edges.add(packed_pair(source_ip_id, destination_ip_id))
            undirected_ip_edges.add(
                packed_pair(
                    min(source_ip_id, destination_ip_id),
                    max(source_ip_id, destination_ip_id),
                )
            )
            directed_endpoint_edge = packed_pair(
                source_endpoint_id, destination_endpoint_id
            )
            undirected_endpoint_edge = packed_pair(
                min(source_endpoint_id, destination_endpoint_id),
                max(source_endpoint_id, destination_endpoint_id),
            )

            if label not in label_codes:
                label_codes[label] = len(label_codes)
            label_mask = 1 << label_codes[label]
            directed_endpoint_label_masks[directed_endpoint_edge] = (
                directed_endpoint_label_masks.get(directed_endpoint_edge, 0)
                | label_mask
            )
            undirected_endpoint_label_masks[undirected_endpoint_edge] = (
                undirected_endpoint_label_masks.get(undirected_endpoint_edge, 0)
                | label_mask
            )

            labels[label] += 1
            attacks[attack] += 1
            protocols[protocol] += 1
            source_ports[source_port] += 1
            destination_ports[destination_port] += 1
            if source_endpoint_id == destination_endpoint_id:
                self_loop_flows += 1
                self_loop_endpoint_edges.add(undirected_endpoint_edge)

    conflicted_edges = sum(
        1
        for mask in directed_endpoint_label_masks.values()
        if mask & (mask - 1)
    )
    conflicted_undirected_edges = sum(
        1
        for edge, mask in undirected_endpoint_label_masks.items()
        if edge not in self_loop_endpoint_edges and mask & (mask - 1)
    )
    header_timestamps = timestamp_columns(header)
    valid_rows = row_count - malformed_rows

    return {
        "profile_version": PROFILE_VERSION,
        "dataset": "NF-BoT-IoT",
        "release": "version 1",
        "doi": "10.48610/62e6d80",
        "input_path": str(path.resolve()),
        "input_bytes": path.stat().st_size,
        "input_sha256": file_sha256(path),
        "header": header,
        "timestamp_columns": header_timestamps,
        "timestamp_available": bool(header_timestamps),
        "label_columns_retained_for_audit_only": ["Label", "Attack"],
        "rows": {
            "total": row_count,
            "valid": valid_rows,
            "malformed": malformed_rows,
            "self_loop_flows": self_loop_flows,
        },
        "counts": {
            "unique_ip_addresses": len(ip_ids),
            "unique_source_ip_addresses": len(source_ip_ids),
            "unique_destination_ip_addresses": len(destination_ip_ids),
            "ip_addresses_in_both_roles": len(
                source_ip_ids & destination_ip_ids
            ),
            "unique_ip_port_endpoints": len(endpoint_ids),
            "unique_source_endpoints": len(source_endpoint_ids),
            "unique_destination_endpoints": len(destination_endpoint_ids),
            "endpoints_in_both_roles": len(
                source_endpoint_ids & destination_endpoint_ids
            ),
            "unique_directed_ip_edges": len(directed_ip_edges),
            "unique_undirected_ip_edges": len(undirected_ip_edges),
            "unique_directed_endpoint_edges": len(
                directed_endpoint_label_masks
            ),
            "unique_undirected_endpoint_edges": len(
                undirected_endpoint_label_masks
            ),
            "model_eligible_undirected_endpoint_edges": len(
                undirected_endpoint_label_masks
            )
            - len(self_loop_endpoint_edges),
            "repeated_directed_endpoint_flows": valid_rows
            - len(directed_endpoint_label_masks),
            "directed_endpoint_edges_with_conflicting_labels": conflicted_edges,
            "undirected_endpoint_edges_with_conflicting_labels": (
                conflicted_undirected_edges
            ),
        },
        "label_counts": dict(sorted(labels.items())),
        "attack_counts": dict(sorted(attacks.items())),
        "protocol_counts": dict(sorted(protocols.items())),
        "top_source_ports": [
            {"port": port, "flows": count}
            for port, count in source_ports.most_common(20)
        ],
        "top_destination_ports": [
            {"port": port, "flows": count}
            for port, count in destination_ports.most_common(20)
        ],
        "protocol_decision": (
            "No temporal split is valid for this release because the official "
            "CSV has no timestamp column. Preserve Label and Attack for audit, "
            "stratified reporting, and cross-scenario splits only; never expose "
            "them as model inputs."
        ),
    }


def main() -> None:
    args = parse_args()
    result = profile_csv(args.input)
    serialized = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
    print(serialized, end="")


if __name__ == "__main__":
    main()
