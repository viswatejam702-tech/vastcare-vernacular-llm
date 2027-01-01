"""Offline tests for VastCare V2: academic search connectors, hardware-aware jobs, registry & health."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import yaml
from fastapi.testclient import TestClient

from serving.academic_research import run_academic_search
from serving.app import app


class TestVastCareV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_integrations_yaml_covers_all_30_repos(self) -> None:
        cfg_path = Path(__file__).resolve().parent.parent / "configs" / "integrations.yaml"
        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(len(data["repositories"]), 30)

    def test_academic_search_mocked_and_error_isolated(self) -> None:
        fake_openalex = json.dumps({
            "results": [{"id": "https://openalex.org/W1", "title": "QLoRA Paper", "publication_date": "2023-05-23", "doi": "10.1234/qlora", "authorships": []}]
        }).encode("utf-8")
        mock_resp = MagicMock()
        mock_resp.read.return_value = fake_openalex
        mock_resp.__enter__.return_value = mock_resp

        with patch("serving.academic_research.urllib.request.urlopen", side_effect=[mock_resp, RuntimeError("offline")]):
            res = run_academic_search("qlora", providers=["openalex", "arxiv"], max_per_provider=1)
        self.assertEqual(len(res["results"]), 1)
        self.assertEqual(res["results"][0]["title"], "QLoRA Paper")
        self.assertIn("arxiv", res["errors"])

    def test_training_job_honest_cpu_refusal_and_cancel(self) -> None:
        with patch("serving.training_jobs.hardware_profile", return_value={"cuda_available": False, "cpu_count": 2, "ram_total_gb": 4.0, "python_version": "3.10", "platform": "test", "gpu_name": None}):
            sub = self.client.post("/api/v1/training/jobs", json={"model_id": "Qwen/Qwen2.5-3B-Instruct", "dataset_id": "ds_1"})
        self.assertEqual(sub.status_code, 200)
        job = sub.json()
        self.assertFalse(job["can_run"])
        self.assertEqual(job["status"], "blocked_insufficient_hardware")

        fetched = self.client.get(f"/api/v1/training/jobs/{job['job_id']}")
        self.assertEqual(fetched.status_code, 200)

        cancelled = self.client.post(f"/api/v1/training/jobs/{job['job_id']}/cancel")
        self.assertEqual(cancelled.status_code, 200)
        self.assertEqual(cancelled.json()["status"], "cancelled")

    def test_integrations_health_endpoint(self) -> None:
        res = self.client.get("/api/v1/integrations/health")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertIn("hardware", data)
        self.assertIn("integrations", data)
        self.assertEqual(set(data["academic_apis"]), {"openalex", "crossref", "arxiv"})


if __name__ == "__main__":
    unittest.main()
