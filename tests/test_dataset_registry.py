"""Tests for VastCare Dataset Registry, Licence Gate, Temperature Balancer, Contamination & Token Compaction."""

from __future__ import annotations

import unittest
from fastapi.testclient import TestClient

from serving.app import app
from serving.dataset_registry import (
    check_benchmark_contamination,
    compact_prompt_budget,
    compute_temperature_sampling,
    discover_datasets,
    load_registry,
    verify_source_and_licence,
)


class TestDatasetRegistry(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_registry_loads_all_18_datasets(self) -> None:
        self.assertEqual(len(load_registry()), 18)

    def test_licence_gate_blocks_quarantined_and_eval_only(self) -> None:
        # Samanantar is CC-BY-NC-4.0 (quarantined non-commercial)
        self.assertFalse(verify_source_and_licence("samanantar", commercial_use=True)["allowed_for_training"])
        # MIMIC-IV is credentialed/restricted
        self.assertFalse(verify_source_and_licence("mimic_iv")["allowed_for_training"])
        # Held-out evaluation sets must never be used for training
        for eval_id in ("in22_gen", "in22_conv", "flores_200", "belebele", "fleurs"):
            res = verify_source_and_licence(eval_id)
            self.assertFalse(res["allowed_for_training"])
            self.assertEqual(res["reason"], "EVALUATION_ONLY_BENCHMARK")
        # Aya Dataset is Apache-2.0 approved
        self.assertTrue(verify_source_and_licence("aya_dataset", commercial_use=True)["allowed_for_training"])

    def test_temperature_balancing_boosts_low_resource_ratio(self) -> None:
        counts = {"en": 100000, "te": 1000}
        probs_uniform = compute_temperature_sampling(counts, alpha=1.0)
        probs_balanced = compute_temperature_sampling(counts, alpha=0.5)
        self.assertGreater(probs_balanced["te"], probs_uniform["te"])
        self.assertAlmostEqual(sum(probs_balanced.values()), 1.0, places=3)

    def test_contamination_and_token_compaction(self) -> None:
        res = check_benchmark_contamination(["Hello   world", "Unique row"], ["hello world"])
        self.assertFalse(res["clean"])
        self.assertEqual(res["contaminated_count"], 1)

        comp = compact_prompt_budget("word " * 500, max_approx_tokens=65)
        self.assertTrue(comp["truncated"])
        self.assertLessEqual(comp["approx_tokens_after"], 65)

    def test_dataset_registry_api_routes(self) -> None:
        disc = self.client.post("/api/v1/datasets/discover", json={"commercial_only": True, "exclude_eval_only": True})
        self.assertEqual(disc.status_code, 200)
        ids = {d["id"] for d in disc.json()["datasets"]}
        self.assertIn("aya_dataset", ids)
        self.assertNotIn("samanantar", ids)
        self.assertNotIn("in22_gen", ids)

        ver = self.client.post("/api/v1/datasets/verify", json={"dataset_id": "samanantar", "commercial_use": True})
        self.assertEqual(ver.status_code, 200)
        self.assertFalse(ver.json()["allowed_for_training"])

        bal = self.client.post("/api/v1/datasets/balance", json={"language_counts": {"en": 10000, "te": 1000}, "alpha": 0.5})
        self.assertEqual(bal.status_code, 200)

        det = self.client.get("/api/v1/datasets/aya_dataset")
        self.assertEqual(det.status_code, 200)


if __name__ == "__main__":
    unittest.main()
