import unittest

from tools.dual_v100.rank_shapes import shape_screen

CFG = dict(model_type="qwen4_moe_text", linear_num_key_heads=16, linear_num_value_heads=32,
           num_attention_heads=16, num_key_value_heads=2, vocab_size=20, num_experts=16,
           shared_expert_intermediate_size=10, moe_intermediate_size=12, num_experts_per_tok=4,
           ple_layer_ids=[1], split_ngram_parts=3)


class RankShapesTest(unittest.TestCase):
    def test_tp2_ep1_expert_axis_vs_ep2(self):
        ep1 = shape_screen(CFG, 1)
        ep2 = shape_screen(CFG, 2)
        self.assertEqual(ep1["partition_problems"], [])
        for out, experts, intermediate in [(ep1, 16, 6), (ep2, 8, 12)]:
            self.assertEqual(out["dimensions"]["experts"]["local_count"], experts)
            self.assertEqual(out["dimensions"]["expert_intermediate"]["local_count"], intermediate)
            self.assertEqual(out["dimensions"]["qsa_kv_heads"]["local_count"], 1)
            self.assertFalse(out["current_device_ple_equal_shards"])

    def test_odd_width_and_odd_experts_fail_different_plans(self):
        ep1 = shape_screen(dict(CFG, moe_intermediate_size=13), 1)
        ep2 = shape_screen(dict(CFG, num_experts=17), 2)
        self.assertIn("moe_intermediate_size", ep1["partition_problems"][0])
        self.assertIn("num_experts", ep2["partition_problems"][0])
        self.assertEqual(shape_screen(dict(CFG, moe_intermediate_size=13), 2)["partition_problems"], [])

    def test_head_grouping_is_separate_from_parity(self):
        report = shape_screen(dict(CFG, linear_num_value_heads=30), 1)
        self.assertEqual(report["partition_problems"], ["GDN: incompatible head counts"])

    def test_malformed_and_dense_configs_rejected(self):
        for changes in ({"num_attention_heads": True}, {"model_type": "qwen4_text"},
                        {"vocab_size": 2**31}, {"num_experts": 0}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                shape_screen(dict(CFG, **changes), 1)
        with self.assertRaises(ValueError):
            shape_screen(CFG, True)


if __name__ == "__main__":
    unittest.main()
