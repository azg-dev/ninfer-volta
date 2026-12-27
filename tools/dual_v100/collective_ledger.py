"""Per-rank Qwen4 collective shapes and bytes from v3 metadata.

Declared ranges are transcribed from RankPreparation::communication_requirements
(src/models/qwen4/parallel/preparation.cpp:76-116). Call counts are transcribed from the
sites that enqueue them (execution/text.cpp, execution/mtp.cpp, program/ple_driver.cpp,
program/scoring.cpp, program/vision.cpp, models/common/vocabulary.cpp). Containment uses the
engine's own rule (src/distributed/communication.cpp:70-74).

This reads only the bounded v3 directory, never tensor payloads. It does not run CUDA, prove a
backend route, or measure a transfer. Counts are elements, as CollectiveCall::count is.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tools.dual_v100.ple_inventory import TEXT_TYPES, read_metadata

CANDIDATES = 20          # models/common/vocabulary.h:14
CANDIDATES_WITH_LSE = 21  # candidates + 1
GREEDY_WITH_LSE = 2      # greedy_candidates + 1
DTYPE_BYTES = {"BF16": 2, "FP32": 4, "U32": 4, "I64": 8, "U64": 8}
# qwen4/execution/workspace.cpp:19-22. Sequence parallel exists only on the Spark target.
SP_MINIMUM_COLUMNS = {"spark": 129, "v100": 0, "rtx5090": 0}
PHASES = ("decode", "prefill")


def _dimension(cfg, key, *, optional=False):
    value = cfg.get(key)
    if value is None and optional:
        return None
    if type(value) is not int or not 0 < value < 2**31:
        raise ValueError(f"{key}: expected a positive int32 dimension")
    return value


def sequence_parallel_columns(target):
    """Minimum column count that engages sequence parallel on this build target."""
    if target not in SP_MINIMUM_COLUMNS:
        raise ValueError(f"unknown target {target!r}")
    return SP_MINIMUM_COLUMNS[target]


def _contains(requirement, call):
    """The engine's acceptance rule, including its step arithmetic."""
    return (requirement["operation"] == call["operation"]
            and requirement["dtype"] == call["dtype"]
            and requirement["reduction"] == call["reduction"]
            and requirement["root"] == call["root"]
            and requirement["min"] <= call["count"] <= requirement["max"]
            and (call["count"] - requirement["min"]) % requirement["step"] == 0)


def _reject_reason(requirement, call):
    if (requirement["operation"] != call["operation"]
            or requirement["dtype"] != call["dtype"]
            or requirement["reduction"] != call["reduction"]):
        return "operation, dtype or reduction differs"
    if requirement["root"] != call["root"]:
        return "root differs"
    if not requirement["min"] <= call["count"] <= requirement["max"]:
        return "count outside the declared range"
    return "count is off the declared step"


def ledger(cfg, *, ep=1, batch=1, draft_tokens=0, prefill_chunk=2048, phase="decode",
           target="v100", vision_output_bytes=0, score_targets=None, mtp=False,
           step_columns=None):
    """Declared collective ranges, actual call counts, containment and payload bytes.

    ``prefill_chunk`` is the declared maximum column count the requirement list is built from.
    ``step_columns`` overrides the actual columns of the step being checked, for a step smaller
    than that maximum.
    """
    if type(ep) is not int or ep not in (1, 2):
        raise ValueError("EP must be 1 or 2")
    if phase not in PHASES:
        raise ValueError(f"phase must be one of {PHASES}")
    for name, value, minimum in (("batch", batch, 1), ("draft_tokens", draft_tokens, 0),
                                 ("prefill_chunk", prefill_chunk, 1)):
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name}: expected an int >= {minimum}")
    hidden = _dimension(cfg, "hidden_size")
    layers = _dimension(cfg, "num_hidden_layers")
    ple_embedding = _dimension(cfg, "ple_embed_dim", optional=True)
    streams = _dimension(cfg, "hc_count", optional=True)
    if mtp and streams is None:
        raise ValueError("hc_count: required when MTP is in scope")
    if vision_output_bytes:
        if type(vision_output_bytes) is not int or vision_output_bytes < 1:
            raise ValueError("vision_output_bytes: expected a positive byte count")
        if vision_output_bytes % DTYPE_BYTES["BF16"]:
            raise ValueError("vision_output_bytes: not a whole BF16 word count")
    if score_targets is not None and (type(score_targets) is not int or score_targets < 1):
        raise ValueError("score_targets: expected a positive int")

    local_ranks = 2
    minimum = sequence_parallel_columns(target) if local_ranks == 2 else 0
    decode = batch * (draft_tokens + 1)
    columns = max(batch, decode, prefill_chunk)
    if step_columns is None:
        step_columns = decode if phase == "decode" else prefill_chunk
    elif type(step_columns) is not int or step_columns < 1:
        raise ValueError("step_columns: expected a positive int")
    conditioning = hidden * (streams or 1)
    ple_words = None
    if ple_embedding is not None:
        if ple_embedding % 2:
            raise ValueError("ple_embed_dim: an odd BF16 width has no whole U32 word count")
        ple_words = ple_embedding * DTYPE_BYTES["BF16"] // DTYPE_BYTES["U32"]

    declared = [{"operation": "AllReduce", "dtype": "BF16", "min": hidden,
                 "max": hidden * columns, "step": hidden, "root": 0, "reduction": "Sum",
                 "source": "preparation.cpp:76"}]
    if minimum and prefill_chunk >= minimum:
        segment = -(-prefill_chunk // local_ranks)
        declared.append({"operation": "ReduceScatter", "dtype": "BF16", "min": hidden,
                         "max": hidden * segment, "step": hidden, "root": 0,
                         "reduction": "Sum", "source": "preparation.cpp:81"})
        declared.append({"operation": "AllGather", "dtype": "BF16", "min": hidden,
                         "max": hidden * segment, "step": hidden, "root": 0,
                         "reduction": "Sum", "source": "preparation.cpp:82"})
        for owner in range(local_ranks):
            declared.append({"operation": "Broadcast", "dtype": "BF16", "min": hidden,
                             "max": hidden, "step": 1, "root": owner, "reduction": "Sum",
                             "source": "preparation.cpp:85"})
            if mtp:
                declared.append({"operation": "Broadcast", "dtype": "BF16",
                                 "min": conditioning, "max": conditioning * batch, "step": 1,
                                 "root": owner, "reduction": "Sum",
                                 "source": "preparation.cpp:89"})
    if ple_words is not None:
        declared.append({"operation": "AllReduce", "dtype": "U32", "min": ple_words,
                         "max": ple_words * columns, "step": ple_words, "root": 0,
                         "reduction": "Sum", "source": "preparation.cpp:96"})
    if phase == "decode":
        declared.append({"operation": "AllGather", "dtype": "I64", "min": CANDIDATES,
                         "max": CANDIDATES * decode, "step": CANDIDATES, "root": 0,
                         "reduction": "Sum", "source": "preparation.cpp:101"})
        if mtp:
            declared.append({"operation": "AllGather", "dtype": "U64",
                             "min": CANDIDATES_WITH_LSE,
                             "max": CANDIDATES_WITH_LSE * batch,
                             "step": CANDIDATES_WITH_LSE, "root": 0, "reduction": "Sum",
                             "source": "preparation.cpp:104"})
            declared.append({"operation": "AllGather", "dtype": "U64",
                             "min": GREEDY_WITH_LSE, "max": GREEDY_WITH_LSE * batch,
                             "step": GREEDY_WITH_LSE, "root": 0, "reduction": "Sum",
                             "source": "preparation.cpp:105"})
    else:
        declared.append({"operation": "AllGather", "dtype": "FP32", "min": 3,
                         "max": 3 * min(prefill_chunk, 1024), "step": 3, "root": 0,
                         "reduction": "Sum", "source": "preparation.cpp:109"})
    if vision_output_bytes:
        for root in range(local_ranks):
            declared.append({"operation": "Broadcast", "dtype": "BF16", "min": hidden,
                             "max": vision_output_bytes // DTYPE_BYTES["BF16"], "step": hidden,
                             "root": root, "reduction": "Sum",
                             "source": "preparation.cpp:114"})

    calls = [{"operation": "AllReduce", "dtype": "BF16", "count": hidden * step_columns,
              "root": 0, "reduction": "Sum", "per_layer": True,
              "buffer": "step", "source": "execution/text.cpp:74; execution/mtp.cpp:68,79"}]
    if minimum and step_columns >= minimum:
        segment = -(-step_columns // local_ranks)
        calls.append({"operation": "AllGather", "dtype": "BF16", "count": hidden * segment,
                      "root": 0, "reduction": "Sum", "per_layer": True,
                      "buffer": "step", "source": "execution/text.cpp:48,64; execution/mtp.cpp:120"})
        calls.append({"operation": "ReduceScatter", "dtype": "BF16", "count": hidden * segment,
                      "root": 0, "reduction": "Sum", "per_layer": True,
                      "buffer": "step", "source": "execution/text.cpp:71"})
        for owner in range(local_ranks):
            calls.append({"operation": "Broadcast", "dtype": "BF16", "count": hidden,
                          "root": owner, "reduction": "Sum", "per_layer": True,
                          "buffer": "step", "source": "execution/text.cpp:238"})
        if mtp:
            for owner in range(local_ranks):
                calls.append({"operation": "Broadcast", "dtype": "BF16",
                              "count": conditioning, "root": owner, "reduction": "Sum",
                              "per_layer": False,
                              "buffer": "step", "source": "program/mtp.cpp:201"})
                calls.append({"operation": "Broadcast", "dtype": "BF16",
                              "count": conditioning * batch, "root": owner,
                              "reduction": "Sum", "per_layer": False,
                              "buffer": "step", "source": "program/mtp.cpp:240,350"})
    if ple_words is not None:
        calls.append({"operation": "AllReduce", "dtype": "U32",
                      "count": ple_words * step_columns, "root": 0, "reduction": "Sum",
                      "per_layer": False, "buffer": "persistent", "source": "program/ple_driver.cpp:120"})
    if phase == "decode":
        calls.append({"operation": "AllGather", "dtype": "I64",
                      "count": CANDIDATES * step_columns, "root": 0, "reduction": "Sum",
                      "per_layer": False, "buffer": "persistent", "source": "models/common/vocabulary.cpp:41"})
        if mtp:
            calls.append({"operation": "AllGather", "dtype": "U64",
                          "count": CANDIDATES_WITH_LSE * batch, "root": 0,
                          "reduction": "Sum", "per_layer": False,
                          "buffer": "persistent", "source": "models/common/vocabulary.cpp:39 (sample with top-1)"})
            calls.append({"operation": "AllGather", "dtype": "U64",
                          "count": GREEDY_WITH_LSE * batch, "root": 0, "reduction": "Sum",
                          "per_layer": False,
                          "buffer": "persistent", "source": "program/mtp.cpp:125; models/common/vocabulary.cpp:39"})
    else:
        targets = prefill_chunk if score_targets is None else score_targets
        calls.append({"operation": "AllGather", "dtype": "FP32",
                      "count": 3 * min(1024, targets), "root": 0, "reduction": "Sum",
                      "per_layer": False, "buffer": "step", "source": "program/scoring.cpp:45"})
    if vision_output_bytes:
        for root in range(local_ranks):
            calls.append({"operation": "Broadcast", "dtype": "BF16",
                          "count": vision_output_bytes // DTYPE_BYTES["BF16"], "root": root,
                          "reduction": "Sum", "per_layer": False,
                          "buffer": "step", "source": "program/vision.cpp:45"})

    gaps = []
    for call in calls:
        matched = [r for r in declared if _contains(r, call)]
        call["payload_bytes"] = call["count"] * DTYPE_BYTES[call["dtype"]]
        call["ok"] = bool(matched)
        if not matched:
            near = [r for r in declared if r["operation"] == call["operation"]]
            call["reason"] = (_reject_reason(near[0], call) if near
                              else "no declared requirement for this operation")
            gaps.append({"call": call["source"], "operation": call["operation"],
                         "dtype": call["dtype"], "count": call["count"],
                         "reason": call["reason"]})

    layer_calls = [c for c in calls if c["per_layer"]]
    step_calls = [c for c in calls if not c["per_layer"]]
    per_step = sum(c["payload_bytes"] for c in step_calls)
    per_layer = sum(c["payload_bytes"] for c in layer_calls)
    return {
        "evidence": "metadata_and_source_shapes_only_not_a_transfer_or_cuda_result",
        "parameters": {"target": target, "ep": ep, "phase": phase, "batch": batch,
                       "draft_tokens": draft_tokens, "prefill_chunk": prefill_chunk,
                       "decode_columns": decode, "columns": columns,
                       "step_columns": step_columns, "hidden": hidden, "layers": layers,
                       "local_ranks": local_ranks, "sequence_parallel_minimum": minimum,
                       "ple_words": ple_words, "conditioning": conditioning},
        "declared": declared,
        "calls": calls,
        "gaps": gaps,
        "lifecycle": {
            "contract": "include/ninfer/ops/collective.h:13-15: calls enqueue on "
                        "execution.stream(); buffers and groups outlive all consumers and Graphs",
            "persistent": "vocabulary candidate spans and the device PLE embedding buffer live "
                          "for the Program lifetime; a step overwrites them in place",
            "streams": "the PLE lookup and its merge run on the producer stream while compute "
                       "collectives run on the caller's stream; the only cross-stream guards are "
                       "inputs.wait and ready.record (program/ple_driver.cpp:112-121)",
            "unmodelled": "no completion ticket is tracked here; reuse is safe only through "
                          "stream order plus those recorded events",
        },
        "bytes": {"per_layer_payload": per_layer, "per_step_payload": per_step,
                  "per_chunk_or_step_total": per_layer * layers + per_step,
                  "allreduce_wire_estimate": 2 * (local_ranks - 1) * (per_layer * layers
                                                                     + per_step)
                  // local_ranks},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path, help="local .ninfer v3 entry")
    parser.add_argument("--ep", type=int, default=1, choices=(1, 2))
    parser.add_argument("--phase", default="decode", choices=PHASES)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--draft-tokens", type=int, default=0)
    parser.add_argument("--prefill-chunk", type=int, default=2048)
    parser.add_argument("--target", default="v100", choices=tuple(SP_MINIMUM_COLUMNS))
    parser.add_argument("--mtp", action="store_true")
    parser.add_argument("--vision-output-bytes", type=int, default=0)
    parser.add_argument("--score-targets", type=int)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    directory, _ = read_metadata(args.artifact)
    config = directory.components["text"]["config"]
    if config.get("model_type") not in TEXT_TYPES:
        raise SystemExit("expected a Qwen4 text component")
    report = ledger(config, ep=args.ep, batch=args.batch, draft_tokens=args.draft_tokens,
                    prefill_chunk=args.prefill_chunk, phase=args.phase, target=args.target,
                    vision_output_bytes=args.vision_output_bytes, mtp=args.mtp,
                    score_targets=args.score_targets)
    if args.json:
        print(json.dumps(report, indent=2))
        return
    p = report["parameters"]
    print(f"{p['target']} TP{p['local_ranks']}/EP{p['ep']} {p['phase']} "
          f"columns={p['step_columns']} hidden={p['hidden']}")
    print(f"{'operation':<14}{'dtype':<6}{'count':>12}{'bytes':>12}  containment")
    for call in report["calls"]:
        verdict = "ok" if call["ok"] else f"OUTSIDE: {call['reason']}"
        print(f"{call['operation']:<14}{call['dtype']:<6}{call['count']:>12}"
              f"{call['payload_bytes']:>12}  {verdict}")
    b = report["bytes"]
    print(f"per-layer payload {b['per_layer_payload']} B, per-step {b['per_step_payload']} B, "
          f"one step across {p['layers']} layers {b['per_chunk_or_step_total']} B")
    print(f"ring all-reduce wire estimate for the whole step {b['allreduce_wire_estimate']} B")
    if report["gaps"]:
        print(f"{len(report['gaps'])} shape gap(s): the runtime gate would reject these calls")


if __name__ == "__main__":
    main()
