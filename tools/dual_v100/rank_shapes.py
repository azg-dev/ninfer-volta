"""Offline Qwen4 TP2/EP partition screen from existing v3 artifact metadata."""
import argparse
import json
from pathlib import Path

from tools.dual_v100.ple_inventory import TEXT_TYPES, read_metadata


def shape_screen(cfg, ep):
    if type(ep) is not int or ep not in (1, 2):
        raise ValueError("EP must be 1 or 2")
    if cfg.get("model_type") not in TEXT_TYPES:
        raise ValueError("expected Qwen4 text")
    if cfg["model_type"] in ("qwen4_text", "qwen4"):
        raise ValueError("only the Qwen4 MoE target is in scope")
    def count(name):
        n = cfg.get(name)
        if type(n) is not int or not 0 < n < 2**31:
            raise ValueError(f"{name}: expected a positive int32 dimension")
        return n
    specs = {
        "gdn_key_heads": ("linear_num_key_heads", 2),
        "gdn_value_heads": ("linear_num_value_heads", 2),
        "qsa_query_heads": ("num_attention_heads", 2),
        "qsa_kv_heads": ("num_key_value_heads", 2),
        "vocabulary": ("vocab_size", 2),
        "shared_intermediate": ("shared_expert_intermediate_size", 2),
        "experts": ("num_experts", ep),
        "expert_intermediate": ("moe_intermediate_size", 2 // ep),
    }
    values = {}
    problems = []
    for label, (key, parts) in specs.items():
        n = count(key)
        if n % parts:
            problems.append(f"{key}: {n} cannot be divided into {parts} equal nonempty parts")
            local = None
        else:
            local = n // parts
        values[label] = {"global": n, "local_count": local}
    for prefix, numerator, divisor in (("GDN", "gdn_value_heads", "gdn_key_heads"),
                                       ("QSA", "qsa_query_heads", "qsa_kv_heads")):
        if values[numerator]["global"] % values[divisor]["global"]:
            problems.append(f"{prefix}: incompatible head counts")
    if count("num_experts_per_tok") > values["experts"]["global"]:
        problems.append("selected experts exceed global expert count")
    device_ple_split = None
    if cfg.get("ple_layer_ids"):
        shards = count("split_ngram_parts")
        device_ple_split = shards % 2 == 0
    return {
        "evidence": "metadata_dimensions_only_not_weight_or_kernel_qualification",
        "tp": 2, "ep": ep, "dimensions": values, "partition_problems": problems,
        "current_device_ple_equal_shards": device_ple_split,
        "excluded": ["encoded tensor slices, row packing and scale layout", "expert ID order",
                     "draft and vision modes", "communication, memory fit and CUDA dispatch"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--ep", choices=(1, 2), type=int, default=1)
    args = parser.parse_args()
    try:
        directory, aid = read_metadata(args.artifact)
        result = shape_screen(directory.components["text"]["config"], args.ep)
    except (ValueError, OSError, RecursionError) as exc:
        parser.exit(2, f"rank shapes: {exc}\n")
    print(json.dumps({"artifact_id_from_header": aid, **result}, indent=2))
    return int(bool(result["partition_problems"]))


if __name__ == "__main__":
    raise SystemExit(main())
