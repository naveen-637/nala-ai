"""Phase 10 final polish and release sign-off tests."""
import unittest
from fastapi.testclient import TestClient
from app.main import app

class Phase10ReleaseSignOffTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_openapi_version_and_phase10_ui(self):
        spec = self.client.get("/openapi.json")
        self.assertEqual(spec.status_code, 200)
        self.assertEqual(spec.json().get("info", {}).get("version"), "1.0.0")
        home = self.client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn("PHASE 10", home.text)

    def test_chat_and_assess_offline_endpoints(self):
        chat = self.client.post("/api/chat", json={"question": "What scholarships are available for students?", "language": "en", "use_online": False})
        self.assertEqual(chat.status_code, 200)
        self.assertIn("answer", chat.json())
        assess = self.client.post("/api/assess", json={"question": "Am I eligible for Pudhumai Penn?", "language": "en", "use_online": False, "profile": {"age": 20, "gender": "female", "is_student": True}})
        self.assertEqual(assess.status_code, 200)
        self.assertIn("eligibility", assess.json())

if __name__ == "__main__":
    unittest.main()
