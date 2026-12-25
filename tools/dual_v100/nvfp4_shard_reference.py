"""Small CPU oracle for NVFP4 row/column sharding, not engine materialization."""
from tools.artifact.layouts import block_scale_geometry


def scale_byte(g, row, group):
    tile_row, intra_row = divmod(row, 128)
    tile_k, intra_k = divmod(group, 4)
    return (g.scale_plane_offset + (tile_row * g.k_tiles + tile_k) * 512
            + (intra_row % 32) * 16 + (intra_row // 32) * 4 + intra_k)


def reference_shard(payload, source_shape, *, axis, rank):
    if type(rank) is not int or rank not in (0, 1) or axis not in ("row", "column"):
        raise ValueError("expected rank 0 or 1 and row or column axis")
    if len(source_shape) != 2:
        raise ValueError("oracle supports one complete source matrix")
    src = block_scale_geometry("nvfp4", source_shape)
    if len(payload) != src.payload_bytes:
        raise ValueError("expected one complete encoded payload")
    shape = (src.n // 2, src.k) if axis == "row" else (src.n, src.k // 2)
    dst = block_scale_geometry("nvfp4", shape)
    r0 = rank * dst.n if axis == "row" else 0
    c0 = rank * dst.k if axis == "column" else 0
    output = bytearray(dst.payload_bytes)
    for row in range(dst.n):
        src_code = ((r0 + row) * src.k + c0) // 2
        dst_code = row * dst.k // 2
        output[dst_code:dst_code + dst.k // 2] = payload[src_code:src_code + dst.k // 2]
        for group in range(dst.groups_per_row):
            output[scale_byte(dst, row, group)] = payload[scale_byte(src, r0 + row, c0 // 16 + group)]
    output[dst.matrix_scale_offset:] = payload[src.matrix_scale_offset:]
    return bytes(output), shape
