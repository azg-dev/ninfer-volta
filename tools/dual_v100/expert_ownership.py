"""Per-rank MoE expert and intermediate ownership for Qwen4 TP2, from v3 metadata.

Mirrors the two rules in src/models/qwen4/parallel/plan.cpp:35-51:

* expert ids are interleaved across EP ranks (rank r takes indices r, r+ep, r+2*ep, ...), then
  remapped through the layer's priority order when one exists, then sorted;
* the intermediate width is a contiguous equal partition of the global width, by
  ``size / ep_size`` parts for the rank's own bank.

Coverage is checked per regime: with EP2 every expert id is owned exactly once across the ranks
and each rank keeps the full intermediate width for its own experts; with EP1 every expert is
replicated on both ranks and the intermediate ranges tile the global width with no gap or
overlap. This is arithmetic on
metadata. It does not read weights, place banks, or prove what the loader does with them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tools.dual_v100.ple_inventory import TEXT_TYPES, read_metadata


def _dimension(cfg, key):
    value = cfg.get(key)
    if type(value) is not int or not 0 < value < 2**31:
        raise ValueError(f"{key}: expected a positive int32 dimension")
    return value


def _partition(total, parts, index):
    """Equal contiguous partition, or an error when it does not divide."""
    if not total or not parts or index >= parts or total % parts:
        raise ValueError(f"{total} does not split into {parts} equal nonempty ranges")
    width = total // parts
    return index * width, width


def ownership(cfg, ep=2, tp=2, experts_per_layer=None, priority=None):
    """Expert ids and intermediate ranges per rank, with coverage checks."""
    if type(ep) is not int or ep not in (1, 2):
        raise ValueError("EP must be 1 or 2")
    if type(tp) is not int or tp not in (2,):
        raise ValueError("this plan is TP2 only")
    if cfg.get("model_type") not in TEXT_TYPES:
        raise ValueError("expected Qwen4 text")
    experts = _dimension(cfg, "num_experts")
    intermediate = _dimension(cfg, "moe_intermediate_size")
    layers = _dimension(cfg, "num_hidden_layers")
    if experts_per_layer is not None and (type(experts_per_layer) is not int
                                          or not 0 < experts_per_layer < 2**31):
        raise ValueError("experts_per_layer: expected a positive int")
    if priority is not None and (len(priority) != experts
                                 or sorted(priority) != list(range(experts))):
        raise ValueError("priority must be a permutation of the expert ids")

    # The two ranks are the TP ranks. With EP1 the width is the split axis and every rank keeps
    # every expert; with EP2 the expert ids are the split axis and each rank keeps the full width
    # for its own experts.
    ranks = []
    for rank in range(tp):
        if ep == 1:
            ids = list(range(experts))
            begin, width = _partition(intermediate, tp, rank)
        else:
            ids = []
            for index in range(rank, experts, ep):
                ids.append(priority[index] if priority else index)
            ids.sort()
            begin, width = 0, intermediate
        ranks.append({"rank": rank, "experts": ids, "intermediate": {"begin": begin,
                                                                    "size": width}})

    gaps = []
    if ep == 1:
        # EP1 replicates every expert on both ranks; the width is what gets split.
        for rank in ranks:
            if rank["experts"] != list(range(experts)):
                gaps.append("EP1 ranks must each hold every expert")
    else:
        owned = sorted(i for r in ranks for i in r["experts"])
        if owned != list(range(experts)):
            gaps.append("expert ids do not cover every expert exactly once")
    # Under EP1 the intermediate width is the split axis, so the ranges must tile it exactly.
    # Under EP2 the expert ids are the split axis and every rank keeps the full width for its
    # own experts, so each range must simply be the whole interval.
    if ep == 1:
        cursor = 0
        for rank in ranks:
            if rank["intermediate"]["begin"] != cursor:
                gaps.append("intermediate ranges leave a gap or overlap")
                break
            cursor += rank["intermediate"]["size"]
        if cursor != intermediate:
            gaps.append("intermediate ranges do not reach the global width")
    else:
        for rank in ranks:
            span = rank["intermediate"]
            if span["begin"] != 0 or span["size"] != intermediate:
                gaps.append("EP2 ranks must each keep the full intermediate width")

    return {
        "evidence": "metadata_arithmetic_only_not_bank_placement_or_loader_result",
        "ep": ep, "tp": tp, "experts": experts, "intermediate": intermediate,
        "layers": layers,
        "experts_per_rank": [len(r["experts"]) for r in ranks],
        "intermediate_per_rank": [r["intermediate"]["size"] for r in ranks],
        "ranks": ranks,
        "coverage_gaps": gaps,
        "priority_applied": priority is not None,
        "unmodelled": ["expert bank placement and any offload decision",
                       "the priority table's contents from the artifact",
                       "shared expert and router ownership"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path, help="local .ninfer v3 entry")
    parser.add_argument("--ep", type=int, default=2, choices=(1, 2))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    directory, _ = read_metadata(args.artifact)
    config = directory.components["text"]["config"]
    if config.get("model_type") not in TEXT_TYPES:
        raise SystemExit("expected a Qwen4 text component")
    report = ownership(config, ep=args.ep)
    if args.json:
        print(json.dumps(report, indent=2))
        return
    print(f"EP{report['ep']} TP{report['tp']}: {report['experts']} experts, "
          f"{report['intermediate']} intermediate, {report['layers']} layers")
    for rank in report["ranks"]:
        ids = rank["experts"]
        shown = ids if len(ids) <= 12 else ids[:12] + ["..."]
        print(f"  rank {rank['rank']}: {len(ids)} experts {shown}, "
              f"intermediate [{rank['intermediate']['begin']}, "
              f"+{rank['intermediate']['size']})")
    print("coverage:", "ok" if not report["coverage_gaps"] else report["coverage_gaps"])


if __name__ == "__main__":
    main()
