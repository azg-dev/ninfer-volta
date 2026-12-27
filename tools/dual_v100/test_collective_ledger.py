import unittest

from tools.dual_v100.collective_ledger import (
    CANDIDATES,
    ledger,
    sequence_parallel_columns,
)

CFG = dict(model_type="qwen4_moe_text", hidden_size=2048, num_hidden_layers=40,
           ple_embed_dim=2048, split_ngram_parts=2, vocab_size=151936, hc_count=4,
           num_experts=16, moe_intermediate_size=512, num_experts_per_tok=4,
           num_attention_heads=16, num_key_value_heads=2, linear_num_key_heads=16,
           linear_num_value_heads=32)


def find(report, operation, dtype, root=0):
    return [c for c in report["calls"]
            if c["operation"] == operation and c["dtype"] == dtype and c["root"] == root]


class CollectiveLedgerTest(unittest.TestCase):
    def test_v100_has_no_sequence_parallel_collectives(self):
        self.assertEqual(sequence_parallel_columns("v100"), 0)
        report = ledger(CFG, phase="prefill", prefill_chunk=2048)
        self.assertEqual(report["gaps"], [])
        kinds = {(d["operation"], d["dtype"]) for d in report["declared"]}
        self.assertNotIn(("ReduceScatter", "BF16"), kinds)
        self.assertNotIn(("Broadcast", "BF16"), kinds)
        (sum_call,) = find(report, "AllReduce", "BF16")
        self.assertEqual(sum_call["count"], 2048 * 2048)
        self.assertTrue(sum_call["ok"])

    def test_spark_sequence_parallel_shapes_and_smaller_steps(self):
        self.assertEqual(sequence_parallel_columns("spark"), 129)
        full = ledger(CFG, phase="prefill", prefill_chunk=2048, target="spark")
        self.assertEqual(full["gaps"], [])
        (scatter,) = find(full, "ReduceScatter", "BF16")
        self.assertEqual(scatter["count"], 2048 * 1024)
        small = ledger(CFG, phase="prefill", prefill_chunk=2048, target="spark",
                       step_columns=600)
        self.assertEqual(small["gaps"], [])
        (scatter,) = find(small, "ReduceScatter", "BF16")
        self.assertEqual(scatter["count"], 2048 * 300)
        too_wide = ledger(CFG, phase="prefill", prefill_chunk=1024, target="spark",
                          step_columns=2048)
        self.assertTrue(too_wide["gaps"])
        self.assertIn("range", too_wide["gaps"][0]["reason"])

    def test_below_the_sequence_parallel_threshold_stays_undeclared(self):
        report = ledger(CFG, phase="prefill", prefill_chunk=128, target="spark",
                        step_columns=64)
        self.assertEqual(report["gaps"], [])
        kinds = {d["operation"] for d in report["declared"]}
        self.assertEqual(kinds, {"AllReduce", "AllGather"})

    def test_score_gather_bounded_by_chunk_and_1024(self):
        inside = ledger(CFG, phase="prefill", prefill_chunk=2048, score_targets=4096)
        (stats,) = find(inside, "AllGather", "FP32")
        self.assertEqual(stats["count"], 3 * 1024)
        self.assertTrue(stats["ok"])
        outside = ledger(CFG, phase="prefill", prefill_chunk=512, score_targets=2048)
        (stats,) = find(outside, "AllGather", "FP32")
        self.assertEqual(stats["count"], 3 * 1024)
        self.assertFalse(stats["ok"])
        self.assertIn("range", outside["gaps"][0]["reason"])

    def test_mtp_conditioning_and_candidate_gathers(self):
        decode = ledger(CFG, phase="decode", batch=2, draft_tokens=2, prefill_chunk=256,
                        target="spark", mtp=True)
        self.assertEqual(decode["gaps"], [])
        (i64,) = find(decode, "AllGather", "I64")
        self.assertEqual(i64["count"], CANDIDATES * 6)
        u64 = sorted(c["count"] for c in find(decode, "AllGather", "U64"))
        self.assertEqual(u64, [2 * 2, 21 * 2])
        history = ledger(CFG, phase="prefill", batch=2, prefill_chunk=256, target="spark",
                         mtp=True)
        self.assertEqual(history["gaps"], [])
        conditioning = [c for c in history["calls"]
                        if c["operation"] == "Broadcast" and c["count"] == 2048 * 4 * 2]
        self.assertEqual(len(conditioning), 2)

    def test_ple_words_and_odd_width(self):
        report = ledger(dict(CFG, ple_embed_dim=2560), phase="decode", batch=4)
        (merge,) = find(report, "AllReduce", "U32")
        self.assertEqual(merge["count"], 1280 * 4)
        self.assertTrue(merge["ok"])
        with self.assertRaises(ValueError):
            ledger(dict(CFG, ple_embed_dim=2049))

    def test_ep_does_not_change_collectives(self):
        ep1 = ledger(CFG, ep=1, phase="decode", batch=1)
        ep2 = ledger(CFG, ep=2, phase="decode", batch=1)
        self.assertEqual(ep1["declared"], ep2["declared"])
        self.assertEqual(ep1["calls"], ep2["calls"])

    def test_vision_broadcast_must_land_on_the_hidden_step(self):
        aligned = ledger(CFG, phase="decode", vision_output_bytes=2048 * 2 * 3)
        self.assertEqual(aligned["gaps"], [])
        ragged = ledger(CFG, phase="decode", vision_output_bytes=2048 * 2 * 3 + 2)
        self.assertTrue(ragged["gaps"])
        self.assertIn("step", ragged["gaps"][0]["reason"])

    def test_buffer_classes_and_lifecycle_are_recorded(self):
        report = ledger(CFG, phase="decode", batch=1)
        self.assertTrue(report["lifecycle"]["contract"].startswith(
            "include/ninfer/ops/collective.h"))
        for call in report["calls"]:
            self.assertIn(call["buffer"], ("persistent", "step"))
        persistent = sorted({(c["operation"], c["dtype"])
                             for c in report["calls"] if c["buffer"] == "persistent"})
        self.assertEqual(persistent, [("AllGather", "I64"), ("AllReduce", "U32")])

    def test_decode_byte_ledger(self):
        report = ledger(CFG, phase="decode", batch=1)
        b = report["bytes"]
        per_layer = 2048 * 2
        per_step = 1024 * 4 + CANDIDATES * 8
        self.assertEqual(b["per_layer_payload"], per_layer)
        self.assertEqual(b["per_step_payload"], per_step)
        self.assertEqual(b["per_chunk_or_step_total"], per_layer * 40 + per_step)
        self.assertEqual(b["allreduce_wire_estimate"], per_layer * 40 + per_step)

    def test_malformed_inputs_rejected(self):
        for kwargs in ({"ep": 3}, {"phase": "verify"}, {"batch": 0}, {"draft_tokens": -1},
                       {"prefill_chunk": 0}, {"target": "h100"}, {"step_columns": 0},
                       {"score_targets": 0}, {"vision_output_bytes": -2}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ledger(CFG, **kwargs)
        with self.assertRaises(ValueError):
            ledger({k: v for k, v in CFG.items() if k != "hc_count"}, mtp=True)
        with self.assertRaises(ValueError):
            ledger(dict(CFG, hidden_size=True))


if __name__ == "__main__":
    unittest.main()
