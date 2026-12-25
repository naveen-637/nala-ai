"""Phase 5 retrieval and response benchmark across baseline, sparse, rrf, and hybrid modes."""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.assistant import answer
from app.dataset import read_jsonl
from app.hybrid_retrieval import dense_optional_rank, hybrid_retrieve

MODES = ("baseline", "sparse", "rrf", "hybrid")


def eval_retrieval_mode(rows, mode: str):
    t0 = time.perf_counter()
    rec1 = rec3 = rec5 = mrr_sum = 0.0
    n_ans = 0
    for q in rows:
        rel = set(q.get("relevant_evidence_ids", []))
        if not rel:
            continue
        n_ans += 1
        hits = [row["evidence_id"] for _sc, row in hybrid_retrieve(q["question"], k=5, mode=mode)]
        if hits[:1] and hits[0] in rel:
            rec1 += 1.0
        if any(eid in rel for eid in hits[:3]):
            rec3 += 1.0
        if any(eid in rel for eid in hits[:5]):
            rec5 += 1.0
        for rank_idx, eid in enumerate(hits, start=1):
            if eid in rel:
                mrr_sum += 1.0 / rank_idx
                break
    elapsed = time.perf_counter() - t0
    return {
        "mode": mode,
        "answerable_questions": n_ans,
        "recall_at_1": round(rec1 / n_ans, 4) if n_ans else None,
        "recall_at_3": round(rec3 / n_ans, 4) if n_ans else None,
        "recall_at_5": round(rec5 / n_ans, 4) if n_ans else None,
        "mrr_at_5": round(mrr_sum / n_ans, 4) if n_ans else None,
        "elapsed_seconds": round(elapsed, 4),
    }


def eval_end_to_end_offline(rows):
    t0 = time.perf_counter()
    correct_eids = correct_refusals = n_ans = 0
    for q in rows:
        resp = answer(q["question"], preference="auto", use_online=False)
        refused = resp["mode"] == "refusal"
        if refused == bool(q["expected_refusal"]):
            correct_refusals += 1
        rel = set(q.get("relevant_evidence_ids", []))
        if rel:
            n_ans += 1
            if bool(rel.intersection(resp["evidence_ids"])):
                correct_eids += 1
    return {
        "total_questions": len(rows),
        "answerable_top1_rate": round(correct_eids / n_ans, 4) if n_ans else None,
        "refusal_classification_accuracy": round(correct_refusals / len(rows), 4) if rows else None,
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test", "heldout"], default="heldout")
    args = parser.parse_args()
    rows = read_jsonl(ROOT / f"evaluation/dataset/{args.split}.jsonl")
    dense_active = bool(dense_optional_rank("PM-KISAN", k=1))
    report = {
        "phase": 5,
        "split": args.split,
        "dense_optional_runtime": {
            "status": "executed" if dense_active else "pending_optional_dependency",
            "note": "Dense retrieval is optional and remains unexecuted until fastembed/onnxruntime/numpy are installed and enabled.",
        },
        "retrieval_variants": {m: eval_retrieval_mode(rows, m) for m in MODES},
        "offline_assistant_summary": eval_end_to_end_offline(rows),
    }
    out_dir = ROOT / "evaluation/results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"phase5_{args.split}.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
