import unittest
from fastapi.testclient import TestClient
from app.main import app
from app.dataset import ROOT, load_corpus, validate_questions, read_jsonl, official_url

class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_counts(self):
        schemes, sources, evidence = load_corpus()
        self.assertEqual((len(schemes), len(sources), len(evidence)), (15,15,30))
        self.assertEqual(sum(s["scope"]=="state" for s in schemes),5)

    def test_question_integrity(self):
        _, _, evidence = load_corpus()
        q = read_jsonl(ROOT/"evaluation/dataset/questions.jsonl")
        summary = validate_questions(q,evidence)
        self.assertEqual((summary["questions"],summary["answerable"],summary["refusal"]),(50,40,10))
        self.assertEqual(summary["languages"], {"en":25,"ta":25})
        self.assertEqual(summary["splits"], {"dev":20,"test":30})

    def test_corpus_separation(self):
        en = read_jsonl(ROOT/"data/processed/corpus_en.jsonl")
        ta = read_jsonl(ROOT/"data/processed/corpus_ta.jsonl")
        self.assertEqual(len(en),30)
        self.assertEqual(len(ta),30)
        self.assertEqual({r["evidence_id"] for r in en},{r["evidence_id"] for r in ta})
        self.assertTrue(all(r["language"]=="en" and "question" not in r for r in en))
        self.assertTrue(all(r["content_type"]=="project_translation" for r in ta))

    def test_source_url_policy(self):
        self.assertTrue(official_url("https://www.pmkisan.gov.in/"))
        self.assertTrue(official_url("https://pfrda.org.in/"))
        self.assertFalse(official_url("https://gov.in.example.com"))
        self.assertFalse(official_url("http://tn.gov.in"))

    def test_api_list_and_details(self):
        r = self.client.get("/api/schemes")
        self.assertEqual(r.status_code,200)
        self.assertEqual(len(r.json()),15)
        for s in r.json():
            d = self.client.get("/api/schemes/"+s["scheme_id"])
            self.assertEqual(d.status_code,200)
            self.assertEqual(len(d.json()["evidence"]),2)
            self.assertTrue(d.json()["sources"])

    def test_unknown_scheme(self):
        self.assertEqual(self.client.get("/api/schemes/not-found").status_code,404)

    def test_health_and_summary(self):
        h=self.client.get("/health").json()
        self.assertEqual(h["phase"],4)
        self.assertTrue(h["dataset_ready"])
        self.assertTrue(h["retrieval_ready"])
        self.assertEqual(self.client.get("/api/dataset").json()["schemes"],15)

    def test_evaluation_not_exposed(self):
        self.assertEqual(self.client.get("/evaluation/dataset/test.jsonl").status_code,404)
