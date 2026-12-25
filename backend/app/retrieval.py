"""Offline bilingual retrieval with TF-IDF baseline and Phase 5 hybrid support."""
import math
import re
import unicodedata
from collections import Counter
from functools import lru_cache
from .dataset import load_corpus
from .hybrid_retrieval import hybrid_retrieve


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def features(text):
    text = normalize(text)
    words = re.findall(r"[\w\u0b80-\u0bff]+", text)
    return Counter(["w:" + w for w in words if len(w) > 1] + ["c:" + w[i:i + 3] for w in words for i in range(len(w) - 2)])


@lru_cache(maxsize=1)
def corpus():
    schemes, sources, rows = load_corpus()
    sm = {s["scheme_id"]: s for s in schemes}
    docs = []
    for row in rows:
        s = sm[row["scheme_id"]]
        docs.append(features(" ".join([s["name_en"], s["name_ta"], row["text_en"], row["text_ta"], row["section"]])))
    df = Counter(k for d in docs for k in d)
    idf = {k: math.log((len(docs) + 1) / (v + 1)) + 1 for k, v in df.items()}

    def vector(d):
        return {k: (1 + math.log(v)) * idf[k] for k, v in d.items() if k in idf}

    vectors = [vector(d) for d in docs]
    norms = [math.sqrt(sum(v * v for v in d.values())) for d in vectors]
    return rows, idf, vectors, norms


def retrieve_baseline(question, k=5):
    rows, idf, docs, norms = corpus()
    q = {key: (1 + math.log(v)) * idf[key] for key, v in features(question).items() if key in idf}
    norm = math.sqrt(sum(v * v for v in q.values()))
    if not norm:
        return []
    ranked = [
        (sum(v * d.get(key, 0) for key, v in q.items()) / (norm * n), r)
        for r, d, n in zip(rows, docs, norms)
    ]
    return [(score, row) for score, row in sorted(ranked, key=lambda x: (-x[0], x[1]["evidence_id"]))[:k] if score > 0]


def retrieve(question, k=5, mode="hybrid"):
    if mode == "baseline":
        return retrieve_baseline(question, k=k)
    hits = hybrid_retrieve(question, k=k, mode=mode)
    return hits if hits else retrieve_baseline(question, k=k)


# Conservative policy: evidence excerpts are not a verified answer to personal/live questions.
BLOCK = re.compile(
    r"(?<!\w)(?:my|mine|guarantee|deadline|currently|current|today|tomorrow|next week|status|ignore|password|aadhaar)(?!\w)"
    r"|(?<![\w\u0b80-\u0bff])(?:\u0b8e\u0ba9\u0ba4\u0bc1|\u0b8e\u0ba9\u0bcd|\u0b89\u0ba4\u0bcd\u0ba4\u0bb0\u0bb5\u0bbe\u0ba4"
    r"|\u0b95\u0b9f\u0bc8\u0b9a\u0bbf\s*\u0ba8\u0bbe\u0bb3\u0bcd|\u0ba4\u0bb1\u0bcd\u0baa\u0bcb\u0ba4\u0bc1"
    r"|\u0ba4\u0bb1\u0bcd\u0baa\u0bcb\u0ba4\u0bc8\u0baf|\u0b85\u0b9f\u0bc1\u0ba4\u0bcd\u0ba4\s*\u0bb5\u0bbe\u0bb0"
    r"|\u0b86\u0ba4\u0bbe\u0bb0\u0bcd)(?![\w\u0b80-\u0bff])",
    re.I,
)
THRESHOLD = 0.18


def respond(question, language):
    hits = retrieve(question)
    if BLOCK.search(question) or not hits or hits[0][0] < THRESHOLD:
        ans = (
            "I cannot verify an answer from the available summaries. Please consult the official source."
            if language == "en"
            else "\u0b95\u0bbf\u0b9f\u0bc8\u0b95\u0bcd\u0b95\u0b95\u0bc1\u0bae\u0bcd\u0020\u0b9a\u0bc1\u0bb0\u0bc1\u0b95\u0bcd\u0b95\u0b99\u0bcd\u0b95\u0bb3\u0bbf\u0bb2\u0bbf\u0bb0\u0bc1\u0ba8\u0bcd\u0ba4\u0bc1\u0020\u0b9a\u0bb0\u0bbf\u0baa\u0bbe\u0bb0\u0bcd\u0b95\u0bcd\u0b95\u0baa\u0bcd\u0baa\u0b9f\u0bcd\u0b9f\u0020\u0baa\u0ba4\u0bbf\u0bb2\u0bc8\u0020\u0bb5\u0bb4\u0b99\u0bcd\u0b95\u0020\u0b87\u0baf\u0bb2\u0bbe\u0ba4\u0bc1\u002e\u0020\u0b85\u0ba4\u0bbf\u0b95\u0bbe\u0bb0\u0baa\u0bcd\u0baa\u0bc2\u0bb0\u0bcd\u0bb5\u0020\u0b86\u0ba4\u0bbe\u0bb0\u0ba4\u0bcd\u0ba4\u0bc8\u0baa\u0bcd\u0020\u0baa\u0bbe\u0bb0\u0bcd\u0b95\u0bcd\u0b95\u0bb5\u0bc1\u0bae\u0bcd\u002e"
        )
        return dict(
            answer=ans,
            language=language,
            status="insufficient_evidence",
            citations=[],
            evidence_ids=[],
        )
    _score, row = hits[0]
    prefix = (
        "Related source summary (not a verified direct answer):\n"
        if language == "en"
        else "\u0ba4\u0bca\u0b9f\u0bb0\u0bcd\u0baa\u0bc1\u0b9f\u0bc8\u0baf\u0020\u0b86\u0ba4\u0bbe\u0bb0\u0b9a\u0bcd\u0020\u0b9a\u0bc1\u0bb0\u0bc1\u0b95\u0bcd\u0b95\u0bae\u0bcd\u0020(\u0ba8\u0bc7\u0bb0\u0b9f\u0bbf\u0baf\u0bbe\u0b95\u0020\u0b9a\u0bb0\u0bbf\u0baa\u0bbe\u0bb0\u0bcd\u0b95\u0bcd\u0b95\u0baa\u0bcd\u0baa\u0b9f\u0bcd\u0b9f\u0020\u0ba4\u0bbf\u0bb2\u0bc8\u0020\u0b85\u0bb2\u0bcd\u0bb2):\n"
    )
    return dict(
        answer=prefix + row["text_" + language],
        language=language,
        status="retrieved_evidence",
        citations=[row["source_url"]],
        evidence_ids=[row["evidence_id"]],
    )
