"""Evaluate offline Phase 4 response selection without using any API key."""
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"backend"))
from app.assistant import answer
from app.dataset import read_jsonl

def evaluate(rows):
    start=time.perf_counter()
    n=correct=classification=0
    failures=[]
    for q in rows:
        r=answer(q["question"])
        refused=r["mode"]=="refusal"
        classification+=refused==q["expected_refusal"]
        refs=set(q["relevant_evidence_ids"])
        hit=bool(refs.intersection(r["evidence_ids"]))
        if refs:
            n+=1
            correct+=hit
        if refused!=q["expected_refusal"] or (refs and not hit):
            failures.append({"question_id":q["question_id"],"returned_ids":r["evidence_ids"],"expected_ids":list(refs),"refused":refused,"expected_refusal":q["expected_refusal"]})
    return {"questions":len(rows),"answerable":n,"correct_evidence_at_1":correct,"answerable_top1_rate":round(correct/n,4) if n else None,"refusal_classification_accuracy":round(classification/len(rows),4),"elapsed_seconds":round(time.perf_counter()-start,4),"failures":failures}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--split",choices=["dev","test"],default="dev");a=p.parse_args()
    rows=read_jsonl(ROOT/f"evaluation/dataset/{a.split}.jsonl")
    report={"method":"Phase 4 offline intent-aware response selection; no live generation","split":a.split,"overall":evaluate(rows),"by_language":{lang:evaluate([q for q in rows if q["language"]==lang]) for lang in ("en","ta")}}
    out=ROOT/f"evaluation/results/phase4_{a.split}.json";out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report["overall"],indent=2));print("Saved:",out)
