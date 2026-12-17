"""Inventory embedded Qwen4 NF4 PLE storage from a local .ninfer v3 entry.

This reads only the bounded header/directory, never the tensor payload or CUDA.
Run from the repository root with python3 -m tools.dual_v100.ple_inventory.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import stat

from tools.artifact.framing import HEADER, MAGIC, PAYLOAD_ALIGNMENT
from tools.artifact.layouts import align_up, row_paged_geometry
from tools.artifact.schema import (
    ArtifactError,
    Directory,
    binding_parts,
    decode_directory,
    integer,
    validate_encoding,
)

MAX_DIRECTORY_BYTES = 64 * 1024 * 1024
# Nf4Bf16Lut in src/core/nf4.h; no allocation padding in this estimate.
LUT_BYTES = 128 * 16 * 2
TEXT_TYPES = ("qwen4_text", "qwen4_moe_text", "qwen4_exp_text",
              "qwen4", "qwen4_moe", "qwen4_exp")


def read_metadata(path: Path) -> tuple[Directory, str]:
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    with os.fdopen(fd, "rb", buffering=0) as entry:
        info = os.fstat(entry.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ArtifactError("entry must be a regular file")
        raw = entry.read(HEADER.size)
        if len(raw) != HEADER.size:
            raise ArtifactError("truncated NInfer v3 header")
        magic, nbytes, artifact_id = HEADER.unpack(raw)
        if magic != MAGIC:
            raise ArtifactError("expected NInfer v3 entry magic")
        if not 0 < nbytes <= min(MAX_DIRECTORY_BYTES, info.st_size - HEADER.size):
            raise ArtifactError("entry directory is truncated or exceeds the 64 MiB limit")
        metadata = entry.read(nbytes)
        if len(metadata) != nbytes:
            raise ArtifactError("truncated NInfer v3 directory")
        directory = decode_directory(metadata, entry_name=path.name)
        expected = align_up(HEADER.size + nbytes, PAYLOAD_ALIGNMENT)
        expected += directory.files[0].payload_bytes
        if info.st_size != expected:
            raise ArtifactError("entry length differs from its directory")
    return directory, artifact_id.hex()


def inventory(directory: Directory, positions: int) -> dict:
    positions = integer(positions, "positions", positive=True)
    if positions > 0xFFFFFFFF:
        raise ArtifactError("positions exceed uint32")
    config = directory.components["text"]["config"]
    if config.get("model_type") not in TEXT_TYPES:
        raise ArtifactError("expected Qwen4 text component")
    layers = config.get("ple_layer_ids")
    shape = config.get("ple_shard_shape")
    if not isinstance(layers, list) or len(layers) != 1 or not isinstance(shape, list) or len(shape) != 2:
        raise ArtifactError("expected one embedded PLE layer with [rows, width] geometry")
    layer = integer(layers[0], "PLE layer")
    if layer >= integer(config.get("num_hidden_layers"), "layers", positive=True):
        raise ArtifactError("PLE layer outside text model")
    rows = integer(shape[0], "PLE shard rows", positive=True)
    width = integer(shape[1], "PLE row width", positive=True)
    shard_count = integer(config.get("split_ngram_parts"), "PLE shards", positive=True)
    if (width not in (128, 160) or config.get("ngram_size") != 3
            or config.get("heads_per_ngram") != 8 or config.get("ple_embed_dim") != 16 * width):
        raise ArtifactError("unsupported embedded Qwen4 NF4 PLE geometry")
    key = f"text/layers/{layer}/ple/table"
    objects = {obj.id: obj for obj in directory.objects}
    parts = binding_parts(directory.bindings.get(key), objects, key)
    if len(parts) != shard_count or len({obj for obj, _, _ in parts}) != shard_count:
        raise ArtifactError("PLE expects distinct shards matching config")
    if rows * shard_count > 0xFFFFFFFF:
        raise ArtifactError("PLE row count exceeds uint32")
    shards = []
    for obj_id, first, last in parts:
        obj = objects[obj_id]
        if (obj.shape != (rows, width) or (first, last) != (0, rows * width)
                or obj.format != "nf4_g16_e4m3fn" or obj.layout != "row_paged_g16_4k_v1"):
            raise ArtifactError("PLE requires whole uniform row-paged NF4 shards")
        validate_encoding(obj)
        geometry = row_paged_geometry(obj.format, obj.shape)
        shards.append({"stored_bytes": obj.bytes,
                       "device_page_bytes": geometry.page_count * PAYLOAD_ALIGNMENT,
                       "compact_host_row_bytes": rows * geometry.row_bytes})
    per_rank = None
    if shard_count % 2 == 0:
        half = shard_count // 2
        per_rank = []
        for rank in range(2):
            first = rank * half
            assigned = shards[first:first + half]
            per_rank.append({
                "rank": rank, "first_shard": first, "shards": half,
                "page_payload_bytes": sum(x["device_page_bytes"] for x in assigned),
                "selected_object_bytes": sum(x["stored_bytes"] for x in assigned),
                "lookup_table_bytes": half * LUT_BYTES,
            })
    window_bytes = positions * 16 * width * 2
    return {
        "evidence": "metadata_only_ple_scope_no_gpu_fit_or_payload_validation",
        "embedded_nf4": {
            "layer": layer, "shards": shard_count, "rows_per_shard": rows, "row_width": width,
            "artifact_object_bytes": sum(x["stored_bytes"] for x in shards),
            "compact_host_rows_bytes": sum(x["compact_host_row_bytes"] for x in shards),
            "host_lookup_tables_payload_bytes": shard_count * LUT_BYTES,
            "upstream_device_tp2_table_by_rank": per_rank,
            "upstream_device_tp2_partition_error": None if per_rank else "unequal shard partition",
        },
        "candidate_decoded_bf16_window": {
            "positions": positions, "bytes_per_replica": window_bytes,
            "two_slots_device_bytes_per_rank_payload_only": 2 * window_bytes,
            "replicated_upload_bytes_per_window": {"host_to_device": 2 * window_bytes, "peer": 0},
            "upload_then_peer_bytes_per_window": {"host_to_device": window_bytes, "peer": window_bytes},
        },
        "excluded": ["runtime allocator alignment and metadata", "non-PLE weights and reload scratch",
                     "KV/GDN, communication scratch and graph pools", "host worker/staging buffers",
                     "payload, collective, placement, and end-to-end validation"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--positions", type=int, default=256,
                        help="reserved token positions in one full candidate upload window")
    args = parser.parse_args()
    try:
        directory, artifact_id = read_metadata(args.artifact)
        result = inventory(directory, args.positions)
    except (OSError, ValueError, RecursionError) as exc:
        parser.exit(2, f"PLE inventory: {exc}\n")
    print(json.dumps({"artifact_id_from_header": artifact_id, **result}, indent=2))


if __name__ == "__main__":
    main()
