import unittest

from fastapi.testclient import TestClient

from app.main import app


class FoundationTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_health_is_honest(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["retrieval_ready"])
        self.assertFalse(response.json()["external_api_calls"])

    def test_home_and_assets(self):
        self.assertIn("Nala AI", self.client.get("/").text)
        for asset in ("style.css", "app.js"):
            self.assertEqual(self.client.get("/static/" + asset).status_code, 200)

    def test_api_docs(self):
        self.assertEqual(self.client.get("/docs").status_code, 200)
        self.assertIn("/api/chat", self.client.get("/openapi.json").json()["paths"])

    def test_english_refusal(self):
        r = self.client.post("/api/chat", json={"question": "What is my deadline?", "language": "en"})
        self.assertEqual(r.status_code, 200)
        self.assertIn("cannot verify", r.json()["answer"])
        self.assertEqual(r.json()["citations"], [])
        self.assertEqual(r.json()["status"], "insufficient_evidence")

    def test_tamil_refusal(self):
        r = self.client.post("/api/chat", json={"question": "எனது கடைசி நாள் என்ன?", "language": "ta"})
        self.assertEqual(r.status_code, 200)
        self.assertIn("சரிபார்க்கப்பட்ட", r.json()["answer"])
        self.assertEqual(r.json()["language"], "ta")

    def test_default_language(self):
        r = self.client.post("/api/chat", json={"question": "Hello"})
        self.assertEqual(r.json()["language"], "en")

    def test_invalid_requests(self):
        for body in ({"question": ""}, {"question": "   "}, {"question": "a" * 1001}, {"question": "Hello", "language": "fr"}, {}):
            with self.subTest(body=body):
                self.assertEqual(self.client.post("/api/chat", json=body).status_code, 422)


if __name__ == "__main__":
    unittest.main()
