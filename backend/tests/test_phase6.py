"""Phase 6 unit tests for eligibility assessment, privacy guardrails, and agent workflow."""
import unittest
from fastapi.testclient import TestClient

from app.agent import discover_schemes, retrieve_scheme_evidence, run_agent
from app.eligibility import (
    STATUS_INSUFFICIENT_INFO,
    STATUS_POTENTIALLY_ELIGIBLE,
    STATUS_POTENTIALLY_INELIGIBLE,
    STATUS_REQUIRES_VERIFICATION,
    assess_eligibility,
    sanitize_profile,
)
from app.main import app


class Phase6EligibilityAndAgentTests(unittest.TestCase):
    def test_sanitize_profile_strips_sensitive_fields(self):
        cleaned = sanitize_profile({
            "age": 20,
            "aadhaar_number": "1234-5678-9012",
            "bank_account": "9876543210123",
            "pan": "ABCDE1234F",
            "otp": "123456",
        })
        self.assertEqual(cleaned, {"age": 20})

    def test_eligibility_states(self):
        self.assertEqual(
            assess_eligibility("in-pmsby", {"age": 25, "has_bank_or_post_account": True})["eligibility_status"],
            STATUS_POTENTIALLY_ELIGIBLE,
        )
        self.assertEqual(
            assess_eligibility("in-pmsby", {"age": 12, "has_bank_or_post_account": True})["eligibility_status"],
            STATUS_POTENTIALLY_INELIGIBLE,
        )
        self.assertEqual(
            assess_eligibility("in-pmsby", {"age": 25})["eligibility_status"],
            STATUS_INSUFFICIENT_INFO,
        )
        self.assertEqual(
            assess_eligibility("in-pmkisan", {})["eligibility_status"],
            STATUS_REQUIRES_VERIFICATION if False else STATUS_INSUFFICIENT_INFO,
        )
        self.assertEqual(
            assess_eligibility("unknown-scheme-id", {})["eligibility_status"],
            STATUS_REQUIRES_VERIFICATION,
        )

    def test_discover_retrieve_and_run_agent(self):
        schemes = discover_schemes("What insurance coverage does PMSBY provide?", top_k=2)
        self.assertGreaterEqual(len(schemes), 1)
        self.assertEqual(schemes[0]["scheme_id"], "in-pmsby")

        ev = retrieve_scheme_evidence("What insurance coverage does PMSBY provide?", scheme_id="in-pmsby", k=2)
        self.assertGreaterEqual(len(ev), 1)

        out = run_agent(
            "What insurance coverage does PMSBY provide?",
            language="en",
            use_online=False,
            profile={"age": 22, "has_bank_or_post_account": True, "aadhaar": "000011112222"},
        )
        self.assertEqual(out["status"], "retrieved_evidence")
        self.assertEqual(out["eligibility"]["eligibility_status"], STATUS_POTENTIALLY_ELIGIBLE)
        self.assertNotIn("000011112222", out["answer"])

    def test_api_assess_endpoint(self):
        client = TestClient(app)
        resp = client.post(
            "/api/assess",
            json={
                "question": "How much monthly support does Pudhumai Penn give?",
                "language": "en",
                "use_online": False,
                "profile": {"gender": "female", "higher_education_student": True},
            },
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["eligibility"]["eligibility_status"], STATUS_POTENTIALLY_ELIGIBLE)


if __name__ == "__main__":
    unittest.main()
