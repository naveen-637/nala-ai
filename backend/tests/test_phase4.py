import json
import os
import unittest
from unittest.mock import patch, MagicMock
import httpx
from fastapi.testclient import TestClient
from app import gemini
from app.assistant import answer, plan, validate_claims
from app.main import app

Q="What is PM-KISAN?"

class Phase4Tests(unittest.TestCase):
    def setUp(self):
        self.env=patch.dict(os.environ,{"NALA_ENABLE_GEMINI":"0","NALA_CONFIRM_UNBILLED_PROJECT":"0","GEMINI_API_KEY":""})
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_intro_fix(self):
        r=answer(Q)
        self.assertEqual(r["evidence_ids"],["in-pmkisan-benefit"])
        self.assertIn("₹6,000",r["answer"])
        self.assertNotIn("institutional landholders",r["answer"])

    def test_automatic_tamil(self):
        r=answer("புதுமைப் பெண் திட்டம் என்றால் என்ன?")
        self.assertEqual(r["language"],"ta")
        self.assertEqual(r["evidence_ids"],["tn-pudhumai-penn-benefit"])

    def test_explicit_english(self):
        self.assertEqual(answer("புதுமைப் பெண் திட்டம் என்றால் என்ன?","en")["language"],"en")

    def test_unsupported(self):
        self.assertEqual(answer("Who won the FIFA World Cup in 2022?")["mode"],"refusal")

    def test_sensitive_no_provider_call(self):
        with patch("app.gemini.generate") as mock:
            result=answer("PM-KISAN 1234 5678 9012",use_online=True)
            self.assertEqual(result["mode"],"refusal")
            mock.assert_not_called()

    def test_multi_scheme_refusal(self):
        self.assertEqual(answer("Compare PM-KISAN and PM Vishwakarma")["mode"],"refusal")

    def test_explicit_online_opt_in(self):
        with patch("app.gemini.generate") as mock:
            self.assertEqual(answer(Q)["mode"],"offline")
            mock.assert_not_called()

    def test_no_key_fallback(self):
        self.assertEqual(answer(Q,use_online=True)["mode"],"offline_fallback")

    def test_provider_valid(self):
        rows,_=plan(Q)
        payload={"claims":[{"evidence_id":rows[0]["evidence_id"],"text":rows[0]["text_en"]}]}
        with patch("app.gemini.generate",return_value=(payload,"ok")),patch("app.gemini.mark_verified"):
            r=answer(Q,use_online=True)
        self.assertEqual(r["mode"],"gemini_grounded")
        self.assertEqual(r["citations"],[rows[0]["source_url"]])

    def test_fabricated_numbers_rejected(self):
        rows,_=plan(Q)
        payload={"claims":[{"evidence_id":rows[0]["evidence_id"],"text":"Everyone receives ₹99,999."}]}
        with patch("app.gemini.generate",return_value=(payload,"ok")):
            self.assertEqual(answer(Q,use_online=True)["mode"],"offline_fallback")

    def test_unknown_id_rejected(self):
        rows,_=plan(Q)
        self.assertIsNone(validate_claims({"claims":[{"evidence_id":"fake","text":rows[0]["text_en"]}]},rows,"en"))

    def test_fabricated_link_rejected(self):
        rows,_=plan(Q)
        p={"claims":[{"evidence_id":rows[0]["evidence_id"],"text":rows[0]["text_en"],"url":"https://example.org"}]}
        self.assertIsNone(validate_claims(p,rows,"en"))

    def test_removed_qualifier_rejected(self):
        rows,_=plan(Q)
        self.assertIsNone(validate_claims({"claims":[{"evidence_id":rows[0]["evidence_id"],"text":rows[0]["text_en"].replace("Eligible ","")}]},rows,"en"))

    def test_malformed_rejected(self):
        rows,_=plan(Q)
        for p in [None,[],{"claims":[]},{"claims":[{"evidence_id":[],"text":"bad"}]}]:
            self.assertIsNone(validate_claims(p,rows,"en"))

    def test_health_and_default_auto(self):
        c=TestClient(app)
        h=c.get("/health").json()
        self.assertEqual(h["phase"],4)
        self.assertFalse(h["generation_ready"])
        self.assertEqual(c.post("/api/chat",json={"question":"புதுமைப் பெண் திட்டம் என்றால் என்ன?"}).json()["language"],"ta")


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.env=patch.dict(os.environ,{"NALA_ENABLE_GEMINI":"1","NALA_CONFIRM_UNBILLED_PROJECT":"1","GEMINI_API_KEY":"fake-test-secret"})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.state=patch.multiple(gemini,_attempts=0,_paused=False)
        self.state.start()
        self.addCleanup(self.state.stop)

    def test_requires_unbilled_confirmation(self):
        with patch.dict(os.environ,{"NALA_CONFIRM_UNBILLED_PROJECT":"0"}), patch("app.gemini.httpx.Client") as mock:
            self.assertEqual(gemini.generate(Q,"en",[],"x")[1],"not_configured")
            mock.assert_not_called()

    def test_rest_contract(self):
        fake=MagicMock()
        fake.json.return_value={"candidates":[{"finishReason":"STOP","content":{"parts":[{"text":json.dumps({"claims":[]})}]}}]}
        with patch("app.gemini.httpx.Client") as factory:
            post=factory.return_value.__enter__.return_value.post
            post.return_value=fake
            result,reason=gemini.generate(Q,"en",[],"x")
            url=post.call_args.args[0]
            kwargs=post.call_args.kwargs
        self.assertEqual(reason,"ok")
        self.assertEqual(result,{"claims":[]})
        self.assertIn("gemini-3.1-flash-lite:generateContent",url)
        self.assertNotIn("fake-test-secret",url)
        self.assertEqual(kwargs["headers"]["x-goog-api-key"],"fake-test-secret")
        self.assertNotIn("tools",kwargs["json"])

    def test_timeout_pauses_without_retry(self):
        with patch("app.gemini.httpx.Client") as factory:
            post=factory.return_value.__enter__.return_value.post
            post.side_effect=httpx.ReadTimeout("timeout")
            self.assertEqual(gemini.generate(Q,"en",[],"x")[1],"provider_unavailable")
            self.assertEqual(gemini.generate(Q,"en",[],"x")[1],"session_limit_or_paused")
            self.assertEqual(post.call_count,1)

    def test_session_cap(self):
        with patch.object(gemini,"_attempts",10),patch("app.gemini.httpx.Client") as mock:
            self.assertEqual(gemini.generate(Q,"en",[],"x")[1],"session_limit_or_paused")
            mock.assert_not_called()

    def test_429_pauses(self):
        request=httpx.Request("POST","https://generativelanguage.googleapis.com")
        response=httpx.Response(429,request=request)
        with patch("app.gemini.httpx.Client") as factory:
            factory.return_value.__enter__.return_value.post.return_value=response
            self.assertEqual(gemini.generate(Q,"en",[],"x")[1],"provider_unavailable")
            self.assertTrue(gemini.service_status()["paused_after_error"])
