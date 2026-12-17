"""CPU-only tests with generated entry files; no model download required."""

from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools.artifact.framing import HEADER, MAGIC
from tools.artifact.schema import ArtifactError, TensorSpec
from tools.artifact.writer import ArtifactWriter
from tools.dual_v100.ple_inventory import inventory, MAX_DIRECTORY_BYTES, read_metadata

KEY = "text/layers/1/ple/table"


class InventoryTests(unittest.TestCase):
    def setUp(self):
        self.work = TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.entry = Path(self.work.name) / "fixture.ninfer"

    def artifact(self, count=2, rows=60, width=128, *, first_partial=False):
        config = {"model_type": "qwen4_moe_text", "num_hidden_layers": 2,
                  "ple_layer_ids": [1], "ple_shard_shape": [rows, width],
                  "split_ngram_parts": count, "ngram_size": 3, "heads_per_ngram": 8,
                  "ple_embed_dim": 16 * width}
        specs = [TensorSpec(f"shard-{i}", (rows, width), "nf4_g16_e4m3fn",
                            "row_paged_g16_4k_v1") for i in range(count)]
        parts = [{"object": spec.id, "range": [int(first_partial and i == 0), rows * width]}
                 for i, spec in enumerate(specs)]
        with ArtifactWriter(self.entry, specs, components={"text": {"config": config}},
                            bindings={KEY: {"parts": parts}}, max_file_bytes=16384) as writer:
            for obj in writer.objects:
                writer.write_zeros(obj.id, 0, obj.bytes)
        return read_metadata(self.entry)[0]

    def test_padded_device_and_compact_host_accounting(self):
        directory = self.artifact()
        report = inventory(directory, 7)
        nf4 = report["embedded_nf4"]
        self.assertEqual(nf4["artifact_object_bytes"], 16_392)
        self.assertEqual(nf4["compact_host_rows_bytes"], 8_640)
        self.assertEqual(nf4["host_lookup_tables_payload_bytes"], 8_192)
        self.assertEqual(nf4["upstream_device_tp2_table_by_rank"], [
            {"rank": 0, "first_shard": 0, "shards": 1, "page_payload_bytes": 8192,
             "selected_object_bytes": 8196, "lookup_table_bytes": 4096},
            {"rank": 1, "first_shard": 1, "shards": 1, "page_payload_bytes": 8192,
             "selected_object_bytes": 8196, "lookup_table_bytes": 4096},
        ])
        candidate = report["candidate_decoded_bf16_window"]
        self.assertEqual(candidate["bytes_per_replica"], 28_672)
        self.assertEqual(candidate["replicated_upload_bytes_per_window"],
                         {"host_to_device": 57_344, "peer": 0})
        self.assertEqual(candidate["upload_then_peer_bytes_per_window"],
                         {"host_to_device": 28_672, "peer": 28_672})

    def test_odd_shards_are_not_silently_split(self):
        report = inventory(self.artifact(count=3, width=160), 1)
        nf4 = report["embedded_nf4"]
        self.assertEqual(nf4["compact_host_rows_bytes"], 16_200)
        self.assertIsNone(nf4["upstream_device_tp2_table_by_rank"])
        self.assertEqual(nf4["upstream_device_tp2_partition_error"], "unequal shard partition")

    def test_reject_partial_or_duplicate_shards(self):
        directory = self.artifact(first_partial=True)
        with self.assertRaisesRegex(ArtifactError, "whole uniform"):
            inventory(directory, 1)
        p = {"object": "shard-0", "range": [0, 60 * 128]}
        with self.assertRaisesRegex(ArtifactError, "distinct shards"):
            inventory(replace(directory, bindings={KEY: {"parts": [p, p]}}), 1)

    def test_reject_bad_positions(self):
        directory = self.artifact()
        for value in (0, -1, True, 2**32):
            with self.subTest(value=value), self.assertRaises(ArtifactError):
                inventory(directory, value)

    def test_cli_never_opens_continuation_or_reads_payload(self):
        directory = self.artifact(count=3)
        parts = sorted(self.entry.parent.glob("*.part-*"))
        self.assertGreater(len(parts), 0)
        for part in parts:
            part.unlink()
        real_open = os.fdopen
        reads = []

        class Tracked:
            def __init__(self, fd, *args, **kwargs):
                self.file = real_open(fd, *args, **kwargs)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.file.close()

            def fileno(self):
                return self.file.fileno()

            def read(self, size):
                reads.append(size)
                return self.file.read(size)

        with self.entry.open("rb") as stream:
            _, metadata_size, _ = HEADER.unpack(stream.read(HEADER.size))
        with patch("tools.dual_v100.ple_inventory.os.fdopen", Tracked):
            reparsed, _ = read_metadata(self.entry)
        self.assertEqual(reads, [HEADER.size, metadata_size])
        self.assertEqual(reparsed, directory)
        result = subprocess.run([sys.executable, "-m", "tools.dual_v100.ple_inventory",
                                 str(self.entry)], capture_output=True, text=True, check=True)
        self.assertIn('"evidence": "metadata_only', result.stdout)
        self.assertNotIn(str(self.entry), result.stdout)

    def test_reject_bad_header_directory_bound_and_wrong_entry_length(self):
        self.entry.write_bytes(b"broken")
        with self.assertRaisesRegex(ArtifactError, "truncated"):
            read_metadata(self.entry)
        with self.entry.open("wb") as stream:
            stream.write(HEADER.pack(MAGIC, MAX_DIRECTORY_BYTES + 1, bytes(16)))
            stream.truncate(HEADER.size + MAX_DIRECTORY_BYTES + 1)
        with self.assertRaisesRegex(ArtifactError, "64 MiB"):
            read_metadata(self.entry)
        self.entry.unlink()
        self.artifact()
        with self.entry.open("ab") as stream:
            stream.write(b"trailing")
        with self.assertRaisesRegex(ArtifactError, "entry length"):
            read_metadata(self.entry)


if __name__ == "__main__":
    unittest.main()
