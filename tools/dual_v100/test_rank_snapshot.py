import json
import unittest

from tools.dual_v100.rank_snapshot import extract


def row(rank):
    return {"rank": rank, "node": "omit-local-node-name", "shared_physical_memory": False,
            "budget": {"available_after_weights_bytes": 50, "planned_slack_bytes": 2,
                       "retained_bytes": -1, "graph_calibration": {"preparation_peak_bytes": 7}},
            "resources": {"rank": rank, "allocations": {"device_weights_bytes": 30,
                                                         "device_bytes": 50},
                          "physical_memory": {"cuda_free_bytes": 20, "cuda_total_bytes": 100,
                                              "sampled_ns": 10, "shared_physical_memory": False},
                          "communication": [{"device_bytes": 5}]}}


class RankSnapshotTest(unittest.TestCase):
    def test_reports_disjoint_evidence_types_without_adding_them(self):
        doc = {"resources": {"ranks": [row(1), row(0)], "total_allocations": {"device_bytes": 100},
                             "ple": {"table_bytes": 26, "external_path": "/do-not-export"}}}
        result = extract(doc)
        rank = result["ranks"][0]
        self.assertEqual(rank["rank"], 0)
        self.assertEqual(rank["reported_allocations"]["device_weights_bytes"], 30)
        self.assertEqual(rank["reported_allocations"]["device_bytes"], 50)
        self.assertEqual(rank["reported_graph_calibration"]["preparation_peak_bytes"], 7)
        self.assertEqual(rank["reported_startup_budget"]["available_after_weights_bytes"], 50)
        self.assertEqual(rank["post_load_physical_sample"]["cuda_free_bytes"], 20)
        self.assertNotIn("omit-local-node-name", json.dumps(result))
        self.assertNotIn("/do-not-export", json.dumps(result))

    def test_preserves_explicit_zero_and_missing(self):
        result = extract({"resources": {"ranks": [{"rank": 0},
                          {"rank": 1, "budget": {"planned_slack_bytes": 0}}]}})
        self.assertIsNone(result["ranks"][0]["reported_startup_budget"]["planned_slack_bytes"])
        self.assertEqual(result["ranks"][1]["reported_startup_budget"]["planned_slack_bytes"], 0)
        self.assertIsNone(result["ranks"][1]["post_load_physical_sample"]["cuda_free_bytes"])

    def test_rejects_duplicate_and_mismatched_rank(self):
        with self.assertRaisesRegex(ValueError, "distinct"):
            extract({"resources": {"ranks": [row(1), row(1)]}})
        bad = row(0)
        bad["resources"]["rank"] = 1
        with self.assertRaisesRegex(ValueError, "identity"):
            extract({"resources": {"ranks": [bad, row(1)]}})

    def test_rejects_invalid_telemetry_or_shared_memory(self):
        bad = row(0)
        bad["budget"]["context_capacity_bytes"] = True
        with self.assertRaisesRegex(ValueError, "uint64"):
            extract({"resources": {"ranks": [bad, row(1)]}})
        bad["resources"]["physical_memory"]["shared_physical_memory"] = True
        with self.assertRaisesRegex(ValueError, "shared physical memory"):
            extract({"resources": {"ranks": [bad, row(1)]}})


if __name__ == "__main__":
    unittest.main()
