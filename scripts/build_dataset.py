"""Validate source records and create deterministic UTF-8 offline ingestion files."""
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from app.dataset import load_corpus, read_jsonl, validate_questions, corpus_summary

def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True)+"\n" for r in rows), encoding="utf-8")

def main():
    schemes, sources, evidence = load_corpus()
    questions = read_jsonl(ROOT / "evaluation/dataset/questions.jsonl")
    counts = validate_questions(questions, evidence)
    assert len(schemes) == 15 and len(evidence) == 30
    assert counts["questions"] == 50 and counts["answerable"] == 40 and counts["refusal"] == 10
    sm = {s["scheme_id"]:s for s in schemes}
    so = {s["source_id"]:s for s in sources}
    # Research default: index only English evidence; keep the derived Tamil version separate.
    for lang in ("en", "ta"):
        rows = []
        for e in evidence:
            s, source = sm[e["scheme_id"]], so[e["source_id"]]
            rows.append({"document_id":e["evidence_id"]+"-"+lang, "evidence_id":e["evidence_id"],
                "scheme_id":s["scheme_id"], "title":s["name_"+lang], "language":lang,
                "text":e["text_"+lang], "section":e["section"], "source_id":source["source_id"],
                "source_url":source["url"], "source_title":source["title"], "publisher":source["publisher"],
                "pdf_page":source["pdf_page"], "document_date":source["document_date"], "last_updated":source["last_updated"],
                "observed_on":source["observed_on"], "scope":s["scope"], "category":s["category"],
                "content_type":"editorial_paraphrase" if lang=="en" else "project_translation"})
        write_jsonl(ROOT/f"data/processed/corpus_{lang}.jsonl",rows)
    for split in ("dev","test"):
        write_jsonl(ROOT/f"evaluation/dataset/{split}.jsonl",[q for q in questions if q["split"]==split])
    with (ROOT/"evaluation/dataset/questions.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(questions[0]))
        w.writeheader()
        for q in questions:
            w.writerow({**q,"relevant_evidence_ids":";".join(q["relevant_evidence_ids"])})
    paths=["data/metadata/sources.json","data/metadata/schemes.json","data/processed/evidence.json","data/processed/corpus_en.jsonl","data/processed/corpus_ta.jsonl","evaluation/dataset/questions.jsonl","evaluation/dataset/dev.jsonl","evaluation/dataset/test.jsonl","evaluation/dataset/questions.csv"]
    manifest={"version":"0.2.0","corpus":corpus_summary(),"benchmark":counts,"sha256":{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths}}
    (ROOT/"data/metadata/dataset_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"corpus":manifest["corpus"], "benchmark":counts},ensure_ascii=False,indent=2))
    print("PASS: local validation and export. No model, API or network calls.")

if __name__ == "__main__":
    main()
