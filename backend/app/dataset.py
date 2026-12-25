"""Local source-backed corpus. No network or model dependencies."""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[2]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def index(rows, key):
    result = {}
    for row in rows:
        value = row[key]
        require(value and value not in result, f"Invalid or duplicate {key}: {value}")
        result[value] = row
    return result


def official_url(url):
    parsed = urlparse(url)
    host = parsed.hostname or ""
    return parsed.scheme == "https" and (host.endswith(".gov.in") or host in {"pfrda.org.in", "www.pfrda.org.in"})


def tamil(text):
    return any("\u0b80" <= c <= "\u0bff" for c in text)


def validate_corpus(schemes, sources, evidence):
    sm = index(schemes, "scheme_id")
    so = index(sources, "source_id")
    ev = index(evidence, "evidence_id")
    for source in sources:
        require(source["scheme_id"] in sm, "Source scheme missing")
        require(official_url(source["url"]), f"Invalid official URL: {source['url']}")
        require(source["observed_on"] and source["publisher"], "Source provenance missing")
    for scheme in schemes:
        require(scheme["scope"] in {"state", "central"}, "Invalid scope")
        require(scheme["source_ids"] and all(s in so and so[s]["scheme_id"] == scheme["scheme_id"] for s in scheme["source_ids"]), "Unlinked scheme source")
        require(tamil(scheme["name_ta"]), "Tamil scheme name missing")
        require(any(e["scheme_id"] == scheme["scheme_id"] for e in evidence), "Scheme without evidence")
    for row in evidence:
        require(row["scheme_id"] in sm and row["source_id"] in so, "Evidence missing parent")
        source = so[row["source_id"]]
        require(source["scheme_id"] == row["scheme_id"] and source["url"] == row["source_url"], "Evidence source mismatch")
        require(row["text_en"].strip() and tamil(row["text_ta"]), "Missing bilingual evidence")
        require(row["translation_type"] == "project_translation_not_official", "Translation origin must be labelled")
    return sm, so, ev


@lru_cache(maxsize=1)
def load_corpus():
    schemes = read_json(ROOT / "data/metadata/schemes.json")
    sources = read_json(ROOT / "data/metadata/sources.json")
    evidence = read_json(ROOT / "data/processed/evidence.json")
    validate_corpus(schemes, sources, evidence)
    return schemes, sources, evidence


def validate_questions(questions, evidence):
    ev = index(evidence, "evidence_id")
    index(questions, "question_id")
    groups = {}
    scheme_splits = {}
    seen = set()
    for q in questions:
        lang = q["language"]
        require(lang in {"en", "ta"} and q["split"] in {"dev", "test"}, "Invalid query metadata")
        require(q["question"].strip() and q["reference_answer"].strip(), "Missing query/answer")
        require(lang != "ta" or tamil(q["question"]), "Missing Tamil script")
        key = (lang, q["question"].strip().casefold())
        require(key not in seen, "Duplicate question")
        seen.add(key)
        refs = q["relevant_evidence_ids"]
        require(bool(refs) != q["expected_refusal"], "Refusal/evidence contradiction")
        require(all(r in ev for r in refs), "Unknown reference evidence")
        require(all(ev[r]["scheme_id"] == q["scheme_id"] for r in refs), "Wrong scheme reference")
        if q["scheme_id"]:
            scheme_splits.setdefault(q["scheme_id"], set()).add(q["split"])
        groups.setdefault(q["pair_id"], []).append(q)
    require(all(len(v) == 1 for v in scheme_splits.values()), "Scheme leaked across dev/test")
    for pair in groups.values():
        require(len(pair) == 2 and {q["language"] for q in pair} == {"en", "ta"}, "Broken bilingual pair")
        for key in ("split", "expected_refusal", "relevant_evidence_ids", "scheme_id"):
            require(pair[0][key] == pair[1][key], f"Pair mismatch in {key}")
    return {
        "questions": len(questions), "pairs": len(groups),
        "answerable": sum(not q["expected_refusal"] for q in questions),
        "refusal": sum(q["expected_refusal"] for q in questions),
        "languages": dict(Counter(q["language"] for q in questions)),
        "splits": dict(Counter(q["split"] for q in questions)),
    }


def corpus_summary():
    schemes, sources, evidence = load_corpus()
    return {"schemes": len(schemes), "sources": len(sources), "evidence_sections": len(evidence),
            "scopes": dict(Counter(s["scope"] for s in schemes)),
            "content_type": "curated_official_source_summaries",
            "translations": "project_translations_not_official"}
