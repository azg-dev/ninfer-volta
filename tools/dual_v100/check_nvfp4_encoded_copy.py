"""Compare the native C++ copy descriptions with independently packed synthetic v3 bytes."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from tools.artifact.schema import TensorSpec
from tools.artifact.writer import ArtifactWriter
from tools.dual_v100.nvfp4_shard_reference import reference_shard
from tools.dual_v100.test_nvfp4_shard_reference import independently_pack


def main(binary):
    n = k = 256
    natural = [[(r * 17 + g * 19 + r // 128) % 127 for g in range(k // 16)] for r in range(n)]
    scalar = bytes.fromhex("0000c03f")
    encoded = independently_pack(natural, scalar)
    with TemporaryDirectory() as directory:
        fixture = Path(directory) / "fixture.ninfer"
        out = Path(directory) / "selection.bin"
        spec = TensorSpec("source", (n, k), "nvfp4", "block_scale_k16_m128x4_v1")
        with ArtifactWriter(fixture, [spec], components={"text": {"config": {}}},
                            bindings={"weight": {"object": "source"}}, max_file_bytes=20480) as w:
            w.write_object(spec.id, encoded)
        if len(list(fixture.parent.glob("*.part-*"))) < 1:
            raise RuntimeError("fixture does not cover continuation reads")

        def check(expected, mode, dn, dk, *slices):
            args = [mode, dn, dk, *(v for selection in slices for v in selection)]
            out.unlink(missing_ok=True)
            subprocess.run([binary, str(fixture), str(out), *map(str, args)], check=True)
            if out.read_bytes() != expected:
                raise RuntimeError(f"copy planner differs from oracle: {args}")

        check(encoded, "whole", n, k)
        for axis in ("row", "column"):
            for rank in (0, 1):
                expected, (dn, dk) = reference_shard(encoded, (n, k), axis=axis, rank=rank)
                r0 = dn * rank if axis == "row" else 0
                c0 = dk * rank if axis == "column" else 0
                check(expected, "slices", dn, dk, (r0, c0, dn, dk, 0, 0))
        # Two 64-row halves from different source tiles, swapped within one destination tile.
        permutation = list(range(192, 256)) + list(range(64, 128))
        expected = bytearray(independently_pack([natural[r] for r in permutation], scalar))
        expected[:len(permutation) * k // 2] = b"".join(
            encoded[r * k // 2:(r + 1) * k // 2] for r in permutation)
        check(expected, "slices", 128, k, (192, 0, 64, k, 0, 0), (64, 0, 64, k, 64, 0))
        rejected = subprocess.run([binary, str(fixture), str(out), "slices", "128", "256",
                                   "0", "0", "64", "256", "0", "0"],
                                  capture_output=True, text=True)
        if rejected.returncode != 1 or "does not cover destination" not in rejected.stderr:
            raise RuntimeError("incomplete-plan rejection failed")
    print("NVFP4 encoded copies: whole, TP2 row/column ranks, 64-row recomposition, missing coverage OK")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python3 -m tools.dual_v100.check_nvfp4_encoded_copy BINARY")
    main(str(Path(sys.argv[1]).resolve()))
