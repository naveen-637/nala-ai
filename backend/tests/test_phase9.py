"""Phase 9 deployment readiness and end-to-end smoke tests."""
import unittest
from pathlib import Path
from fastapi.testclient import TestClient
from app.main import app

class Phase9DeploymentReadinessTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_readme_exists_and_documents_endpoints(self):
        readme = Path(__file__).resolve().parents[2] / "README.md"
        self.assertTrue(readme.exists())
        text = readme.read_text(encoding="utf-8")
        for needle in ("/health", "/api/schemes", "/api/chat", "/api/assess", "NALA_ENABLE_GEMINI=0"):
            self.assertIn(needle, text)

    def test_frontend_utf8_and_phase9_label(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("PHASE 10", resp.text)
        self.assertIn("\u0ba4\u0bae\u0bbf\u0bb4\u0bcd", resp.text)

    def test_end_to_end_offline_health_and_schemes(self):
        h = self.client.get("/health")
        self.assertEqual(h.status_code, 200)
        self.assertEqual(h.json()["status"], "ok")
        s = self.client.get("/api/schemes")
        self.assertEqual(s.status_code, 200)
        self.assertEqual(len(s.json()), 15)

if __name__ == "__main__":
    unittest.main()
