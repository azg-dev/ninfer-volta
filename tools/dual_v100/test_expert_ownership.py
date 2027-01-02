import unittest

from tools.dual_v100.expert_ownership import ownership

CFG = dict(model_type="qwen4_moe_text", hidden_size=2048, num_hidden_layers=40,
           num_experts=16, moe_intermediate_size=512, num_experts_per_tok=4,
           shared_expert_intermediate_size=256, vocab_size=151936, hc_count=4,
           num_attention_heads=16, num_key_value_heads=2, linear_num_key_heads=16,
           linear_num_value_heads=32, ple_embed_dim=2048, split_ngram_parts=2)


class ExpertOwnershipTest(unittest.TestCase):
    def test_ep2_interleaves_ids_and_keeps_full_intermediate(self):
        report = ownership(CFG, ep=2)
        self.assertEqual(report["coverage_gaps"], [])
        self.assertEqual(report["experts_per_rank"], [8, 8])
        self.assertEqual(report["ranks"][0]["experts"], [0, 2, 4, 6, 8, 10, 12, 14])
        self.assertEqual(report["ranks"][1]["experts"], [1, 3, 5, 7, 9, 11, 13, 15])
        self.assertEqual(report["intermediate_per_rank"], [512, 512])

    def test_ep1_keeps_every_expert_and_halves_intermediate(self):
        report = ownership(CFG, ep=1)
        self.assertEqual(report["coverage_gaps"], [])
        self.assertEqual(report["experts_per_rank"], [16, 16])
        self.assertEqual(report["ranks"][0]["experts"], list(range(16)))
        self.assertEqual(report["intermediate_per_rank"], [256, 256])
        self.assertEqual([r["intermediate"]["begin"] for r in report["ranks"]], [0, 256])

    def test_priority_remaps_ids_without_changing_coverage(self):
        priority = list(reversed(range(16)))
        report = ownership(CFG, ep=2, priority=priority)
        self.assertTrue(report["priority_applied"])
        self.assertEqual(report["coverage_gaps"], [])
        # rank 0 takes priority[0], priority[2], ... and sorts the result
        self.assertEqual(report["ranks"][0]["experts"], [1, 3, 5, 7, 9, 11, 13, 15])
        self.assertEqual(report["ranks"][1]["experts"], [0, 2, 4, 6, 8, 10, 12, 14])

    def test_odd_expert_count_still_covers_every_expert(self):
        report = ownership(dict(CFG, num_experts=15), ep=2)
        self.assertEqual(report["coverage_gaps"], [])
        self.assertEqual(report["experts_per_rank"], [8, 7])

    def test_uneven_intermediate_is_rejected(self):
        with self.assertRaises(ValueError):
            ownership(dict(CFG, moe_intermediate_size=511), ep=1)
        self.assertEqual(ownership(dict(CFG, moe_intermediate_size=511), ep=2)["ep"], 2)

    def test_malformed_inputs_rejected(self):
        for kwargs in ({"ep": 3}, {"tp": 4}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ownership(CFG, **kwargs)
        with self.assertRaises(ValueError):
            ownership(dict(CFG, num_experts=0))
        with self.assertRaises(ValueError):
            ownership(CFG, ep=2, priority=[0, 1, 2])
        with self.assertRaises(ValueError):
            ownership(dict(CFG, model_type="qwen3_text"))


if __name__ == "__main__":
    unittest.main()
