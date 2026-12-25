"""Phase 8 unit tests for edge-case hardening, missing-field prompts, and bilingual safety."""
import unittest
from fastapi.testclient import TestClient

from app.agent import run_agent
from app.eligibility import (
    STATUS_INSUFFICIENT_INFO,
    STATUS_POTENTIALLY_INELIGIBLE,
    STATUS_REQUIRES_VERIFICATION,
    assess_eligibility,
)
from app.main import app


class Phase8HardeningTests(unittest.TestCase):
    def test_missing_fields_prompt_in_english(self):
        out = run_agent(
            "What insurance coverage does PMSBY provide?",
            language="en",
            use_online=False,
            profile={"age": 25},
        )
        self.assertEqual(out["eligibility"]["eligibility_status"], STATUS_INSUFFICIENT_INFO)
        self.assertIn("has_bank_or_post_account", out["answer"])
        self.assertIn("non-sensitive details", out["answer"])

    def test_missing_fields_prompt_in_tamil(self):
        out = run_agent(
            "PMSBY ???????? ???? ????????????",
            language="ta",
            use_online=False,
            profile={"age": 25},
        )
        self.assertEqual(out["language"], "ta")
        self.assertEqual(out["eligibility"]["eligibility_status"], STATUS_INSUFFICIENT_INFO)
        self.assertIn("????? ????", out["answer"])

    def test_pmkisan_exclusion_and_privacy_safety(self):
        res = assess_eligibility(
            "in-pmkisan",
            {"landholding_farmer": True, "income_taxpayer": True, "pan": "ABCDE1234F", "otp": "654321"},
        )
        self.assertEqual(res["eligibility_status"], STATUS_POTENTIALLY_INELIGIBLE)
        self.assertNotIn("ABCDE1234F", " ".join(res["reasons"]))
        self.assertNotIn("654321", " ".join(res["reasons"]))

    def test_expanded_rules_require_official_verification_safely(self):
        for sid in ("tn-tamil-pudhalvan", "tn-magalir", "in-pmjjby"):
            res = assess_eligibility(sid, {})
            self.assertIn(
                res["eligibility_status"],
                (STATUS_REQUIRES_VERIFICATION, STATUS_INSUFFICIENT_INFO, "potentially_eligible"),
            )
            self.assertTrue(res["evidence_ids"])

    def test_api_assess_rejects_blank_question(self):
        client = TestClient(app)
        resp = client.post("/api/assess", json={"question": "   ", "language": "en"})
        self.assertEqual(resp.status_code, 422)


if __name__ == "__main__":
    unittest.main()
