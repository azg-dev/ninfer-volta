"""Review a manually supplied two-rank VRAM ledger. No GPU or model access.

Numbers are user-supplied and are never a hardware fit claim. Startup and
serving are alternative phases: count each phase's simultaneous peaks only.
"""

import argparse
import json
from pathlib import Path

FIELDS = {
    "shared": ("weights_and_metadata", "ple_resident"),
    "startup": ("materialization_scratch", "initialization_workspace", "graph_build_peak"),
    "serving": ("persistent_runtime", "kv_and_context_metadata", "gdn_state", "workspace",
                "ple_windows", "collectives", "graph_replay_pool"),
}
U64_MAX = 2**64 - 1


def _fields(obj, expected, name):
    if not isinstance(obj, dict) or set(obj) != set(expected):
        raise ValueError(f"{name}: expected exactly {', '.join(expected)}")


def _bytes(value, name, *, nullable=True):
    if value is None and nullable:
        return None
    if type(value) is not int or not 0 <= value <= U64_MAX:
        raise ValueError(f"{name}: expected nonnegative uint64 byte count or null if allowed")
    return value


def _evaluate_rank(row):
    _fields(row, ("rank", "cuda_free_before_model", "reserve", *FIELDS), "rank ledger")
    rank = row["rank"]
    if type(rank) is not int or rank not in (0, 1):
        raise ValueError("rank must be 0 or 1")
    free = _bytes(row["cuda_free_before_model"], "cuda_free_before_model")
    if free == 0:
        raise ValueError("cuda_free_before_model must be positive when known")
    reserve = _bytes(row["reserve"], "reserve", nullable=False)
    if reserve == 0:
        raise ValueError("reserve must be positive")
    for section, fields in FIELDS.items():
        _fields(row[section], fields, section)
        for name in fields:
            _bytes(row[section][name], f"{section}.{name}")
    phases = {}
    for phase in ("startup", "serving"):
        entries = [(f"{section}.{k}", row[section][k])
                   for section in ("shared", phase) for k in FIELDS[section]]
        missing = [name for name, value in entries if value is None]
        lower = reserve + sum(value for _, value in entries if value is not None)
        if lower > U64_MAX:
            raise ValueError(f"rank {rank} {phase}: byte sum exceeds uint64")
        if free is not None and lower > free:
            verdict = "over_budget_on_supplied_inputs"
        elif free is None or missing:
            verdict = "insufficient_inputs"
        else:
            verdict = "within_supplied_estimate_only"
        phases[phase] = {
            "known_lower_bound_including_reserve": lower,
            "missing": (["cuda_free_before_model"] if free is None else []) + missing,
            "slack_bytes": free - lower if free is not None and not missing else None,
            "minimum_shortfall_bytes": max(0, lower - free) if free is not None else None,
            "verdict": verdict,
        }
    return {"rank": rank, "phases": phases}


def evaluate(document):
    _fields(document, ("ranks",), "ledger")
    rows = document["ranks"]
    if not isinstance(rows, list) or len(rows) != 2:
        raise ValueError("expected two rank ledgers")
    results = sorted((_evaluate_rank(row) for row in rows), key=lambda row: row["rank"])
    if [row["rank"] for row in results] != [0, 1]:
        raise ValueError("both distinct ranks are required")
    verdicts = {phase["verdict"] for row in results for phase in row["phases"].values()}
    verdict = next(key for key in ("over_budget_on_supplied_inputs", "insufficient_inputs",
                                   "within_supplied_estimate_only") if key in verdicts)
    return {"evidence": "manual_per_rank_vram_arithmetic_not_hardware_validation",
            "verdict": verdict, "ranks": results}


def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key: {key}")
        result[key] = value
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    args = parser.parse_args()
    try:
        with args.ledger.open("rb") as stream:
            raw = stream.read(65537)
        if len(raw) > 65536:
            raise ValueError("ledger exceeds 64 KiB")
        result = evaluate(json.loads(raw, object_pairs_hook=unique_pairs))
    except (ValueError, OSError, RecursionError) as exc:
        parser.exit(2, f"rank budget: {exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
