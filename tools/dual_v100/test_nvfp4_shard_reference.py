import unittest

from tools.artifact.layouts import block_scale_geometry
from tools.dual_v100.nvfp4_shard_reference import reference_shard


def independently_pack(natural, scalar):
    n, k = len(natural), len(natural[0]) * 16
    g = block_scale_geometry("nvfp4", (n, k))
    packed = bytearray(g.payload_bytes)
    packed[:g.code_plane_bytes] = bytes((r * 13 + c * 7) % 256 for r in range(n) for c in range(k // 2))
    # Walk the storage axes, not the reference's natural-to-storage index formula.
    cursor = g.scale_plane_offset
    for first_row in range(0, n, 128):
        for first_group in range(0, k // 16, 4):
            for lane in range(32):
                for quadrant in range(4):
                    for group in range(first_group, first_group + 4):
                        packed[cursor] = natural[first_row + quadrant * 32 + lane][group]
                        cursor += 1
    packed[g.matrix_scale_offset:] = scalar
    return bytes(packed)


class Nvfp4ShardTest(unittest.TestCase):
    def test_both_axes_and_ranks_match_separate_pack_oracle(self):
        n, k = 256, 256
        scales = [[(r * 17 + g * 19 + r // 128) % 127 for g in range(k // 16)] for r in range(n)]
        scalar = bytes.fromhex("0000c03f")
        encoded = independently_pack(scales, scalar)
        for axis in ("row", "column"):
            for rank in (0, 1):
                with self.subTest(axis=axis, rank=rank):
                    data, (dn, dk) = reference_shard(encoded, (n, k), axis=axis, rank=rank)
                    r0 = rank * dn if axis == "row" else 0
                    c0 = rank * dk if axis == "column" else 0
                    natural = [row[c0 // 16:(c0 + dk) // 16] for row in scales[r0:r0 + dn]]
                    expected = bytearray(independently_pack(natural, scalar))
                    expected[:dn * dk // 2] = bytes(((r0 + r) * 13 + (c0 // 2 + c) * 7) % 256
                                                    for r in range(dn) for c in range(dk // 2))
                    self.assertEqual(data, expected)

    def test_rejects_local_shape_that_cannot_be_encoded(self):
        for dims, axis in [((128, 128), "row"), ((256, 64), "column")]:
            n, k = dims
            encoded = independently_pack([[0] * (k // 16)] * n, bytes.fromhex("0000803f"))
            with self.subTest(dims=dims), self.assertRaises(ValueError):
                reference_shard(encoded, dims, axis=axis, rank=0)

    def test_rejects_incomplete_payload_and_wrong_rank(self):
        with self.assertRaises(ValueError):
            reference_shard(b"", (256, 128), axis="row", rank=0)
        with self.assertRaises(ValueError):
            reference_shard(b"", (256, 128), axis="row", rank=True)


if __name__ == "__main__":
    unittest.main()
