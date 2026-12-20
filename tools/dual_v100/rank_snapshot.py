"""Extract a numeric VRAM evidence sheet from a saved NInfer server JSON report.

Report layouts: /monitor/info or a server startup record, with resources.ranks.
Does not contact a server or substitute post-load readings for pre-load headroom.
"""

import argparse
import json
from pathlib import Path

from tools.dual_v100.rank_budget import U64_MAX, unique_pairs

ALLOCATIONS = (
    "device_weights_bytes", "persistent_device_bytes", "context_device_bytes",
    "workspace_device_bytes", "ple_device_bytes", "expert_device_bytes", "device_bytes",
)
BUDGET = (
    "limit_bytes", "available_after_weights_bytes", "available_after_startup_bytes",
    "runtime_reservation_bytes", "context_capacity_bytes", "headroom_bytes",
    "planned_slack_bytes",
)
GRAPH = ("rebuild_estimate_bytes", "preparation_peak_bytes", "calibration_peak_bytes")
PHYSICAL = ("cuda_total_bytes", "cuda_free_bytes", "sampled_ns")


def pick(obj, fields):
    if obj is None:
        return dict.fromkeys(fields)
    if not isinstance(obj, dict):
        raise ValueError("expected an object or null for a telemetry section")
    values = {}
    for key in fields:
        value = obj.get(key)
        if value is not None and (type(value) is not int or not 0 <= value <= U64_MAX):
            raise ValueError(f"{key}: expected nonnegative uint64 reporting value")
        values[key] = value
    return values


def section(obj, key):
    value = obj.get(key)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{key}: expected an object")
    return value


def extract(document):
    if not isinstance(document, dict):
        raise ValueError("expected a server report object")
    ranks = section(document, "resources").get("ranks")
    if not isinstance(ranks, list) or len(ranks) != 2:
        raise ValueError("expected exactly two entries under resources.ranks")
    out = {}
    for row in ranks:
        if not isinstance(row, dict):
            raise ValueError("invalid rank entry")
        rank = row.get("rank")
        if type(rank) is not int or rank not in (0, 1) or rank in out:
            raise ValueError("expected distinct ranks 0 and 1")
        budget = section(row, "budget")
        resources = section(row, "resources")
        if resources and (type(resources.get("rank")) is not int or resources["rank"] != rank):
            raise ValueError(f"rank {rank}: embedded snapshot identity mismatch")
        physical = section(resources, "physical_memory")
        if row.get("shared_physical_memory") is True or physical.get("shared_physical_memory") is True:
            raise ValueError("expected discrete VRAM, not shared physical memory")
        out[rank] = {
            "rank": rank,
            "reported_allocations": pick(resources.get("allocations"), ALLOCATIONS),
            "reported_startup_budget": pick(budget, BUDGET),
            "reported_graph_calibration": pick(budget.get("graph_calibration"), GRAPH),
            "post_load_physical_sample": pick(physical, PHYSICAL),
        }
    return {
        "evidence": "selected_ninfer_report_fields_not_fit_or_peak_validation",
        "ranks": [out[0], out[1]],
        "not_inferred": ["preload_free_vram", "disjoint_startup_peak", "disjoint_serving_peak",
                         "per_rank_ple_table_allocation", "communication_scratch",
                         "host_ram_or_pinning_gate"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    limit = 4 * 1024 * 1024
    try:
        with args.report.open("rb") as stream:
            raw = stream.read(limit + 1)
        if len(raw) > limit:
            raise ValueError("report exceeds 4 MiB")
        result = extract(json.loads(raw, object_pairs_hook=unique_pairs))
    except (OSError, ValueError, RecursionError) as exc:
        parser.exit(2, f"rank snapshot: {exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
