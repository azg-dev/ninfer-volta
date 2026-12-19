import json
import unittest

from tools.dual_v100.rank_budget import FIELDS, U64_MAX, evaluate, unique_pairs


def rank(index, free=100, weight=40):
    out = {key: dict.fromkeys(fields, 0) for key, fields in FIELDS.items()}
    out.update(rank=index, cuda_free_before_model=free, reserve=5)
    out["shared"]["weights_and_metadata"] = weight
    out["startup"]["materialization_scratch"] = 20
    out["serving"]["kv_and_context_metadata"] = 30
    return out


class RankBudgetTest(unittest.TestCase):
    def test_phase_peaks_not_summed(self):
        result = evaluate({"ranks": [rank(1), rank(0, free=75)]})
        self.assertEqual(result["verdict"], "within_supplied_estimate_only")
        self.assertEqual(result["ranks"][0]["phases"]["startup"]["slack_bytes"], 10)
        self.assertEqual(result["ranks"][0]["phases"]["serving"]["slack_bytes"], 0)

    def test_other_cards_slack_cannot_rescue_tighter_card(self):
        result = evaluate({"ranks": [rank(0, free=74), rank(1, free=1000)]})
        self.assertEqual(result["verdict"], "over_budget_on_supplied_inputs")
        self.assertEqual(result["ranks"][0]["phases"]["serving"]["minimum_shortfall_bytes"], 1)

    def test_missing_is_not_zero_but_known_bytes_can_already_fail(self):
        first = rank(0)
        first["serving"]["workspace"] = None
        result = evaluate({"ranks": [first, rank(1, free=None)]})
        self.assertEqual(result["verdict"], "insufficient_inputs")
        self.assertEqual(result["ranks"][0]["phases"]["serving"]["missing"], ["serving.workspace"])
        self.assertIsNone(result["ranks"][0]["phases"]["serving"]["slack_bytes"])
        first["cuda_free_before_model"] = 70
        self.assertEqual(evaluate({"ranks": [first, rank(1)]})["verdict"],
                         "over_budget_on_supplied_inputs")

    def test_reject_duplicate_rank_and_field(self):
        with self.assertRaisesRegex(ValueError, "distinct"):
            evaluate({"ranks": [rank(0), rank(0)]})
        with self.assertRaisesRegex(ValueError, "duplicate key"):
            json.loads('{"ranks":[],"ranks":[]}', object_pairs_hook=unique_pairs)

    def test_reject_coercions_and_corrupt_accounting(self):
        for field, bad in [("reserve", 0), ("reserve", True), ("reserve", 1.5),
                           ("cuda_free_before_model", -1), ("reserve", U64_MAX)]:
            row = rank(0)
            row[field] = bad
            with self.subTest(field=field, bad=bad), self.assertRaises(ValueError):
                evaluate({"ranks": [row, rank(1)]})
        row = rank(0)
        del row["startup"]["graph_build_peak"]
        with self.assertRaisesRegex(ValueError, "expected exactly"):
            evaluate({"ranks": [row, rank(1)]})


if __name__ == "__main__":
    unittest.main()
