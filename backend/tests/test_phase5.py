"""Phase 5 unit tests for hybrid retrieval, RRF, reranking, and held-out dataset."""
import unittest
from pathlib import Path
from app.dataset import read_jsonl
from app.hybrid_retrieval import dense_optional_rank, hybrid_retrieve, reciprocal_rank_fusion

ROOT = Path(__file__).resolve().parents[2]


class Phase5HybridTests(unittest.TestCase):
    def test_dense_disabled_by_default(self):
        self.assertEqual(dense_optional_rank("What is PM-KISAN?", k=3), [])

    def test_modes_return_ranked_tuples(self):
        for mode in ("baseline", "sparse", "rrf", "hybrid"):
            hits = hybrid_retrieve("What is PM-KISAN?", k=3, mode=mode)
            self.assertGreater(len(hits), 0)
            score, row = hits[0]
            self.assertIsInstance(score, float)
            self.assertIn("evidence_id", row)

    def test_rrf_combines_lists(self):
        r1 = [(0.9, {"evidence_id": "e1"}), (0.5, {"evidence_id": "e2"})]
        r2 = [(0.8, {"evidence_id": "e2"}), (0.4, {"evidence_id": "e3"})]
        fused = reciprocal_rank_fusion([r1, r2], rrf_k=60)
        ids = [row["evidence_id"] for _sc, row in fused]
        self.assertIn("e2", ids)
        self.assertEqual(len(fused), 3)

    def test_heldout_dataset_schema(self):
        rows = read_jsonl(ROOT / "evaluation/dataset/heldout.jsonl")
        self.assertGreaterEqual(len(rows), 5)
        for row in rows:
            self.assertIn("question_id", row)
            self.assertIn("language", row)
            self.assertIn("question", row)
            self.assertIn("expected_refusal", row)
            self.assertIn("relevant_evidence_ids", row)


if __name__ == "__main__":
    unittest.main()
