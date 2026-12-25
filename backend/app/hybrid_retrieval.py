"""Phase 5 hybrid retrieval: TF-IDF baseline, improved sparse + intent scoring, RRF, reranking."""
from collections import Counter, defaultdict
from functools import lru_cache
import importlib.util
import math
import os
import re
import unicodedata

from .dataset import load_corpus

RRF_K = 60

SECTION_HINTS = {
    "coverage": ("cover", "coverage", "accident", "insurance", "disability", "life", "risk"),
    "eligibility": ("eligib", "age", "entry", "income", "criteria", "who can", "eligible", "18", "40", "50", "60", "70"),
    "first_child": ("first child", "1st child", "first", "pregnancy", "lactation", "first-child"),
    "second_child": ("second child", "2nd child", "second", "girl child"),
    "benefit": ("benefit", "amount", "rs", "inr", "financial", "assistance", "month", "year", "per month", "per year"),
    "credit": ("loan", "credit", "working capital", "street vendor", "collateral"),
    "pension": ("pension", "monthly pension", "retirement"),
    "screening": ("screening", "checkup", "health", "home", "bp", "diabetes", "ncd"),
}


def normalize_text(text: str) -> str:
    cleaned = unicodedata.normalize("NFKC", text or "").casefold()
    cleaned = re.sub(r"[\u200b-\u200f\ufeff]+", "", cleaned)
    cleaned = re.sub(r"[^\w\u0b80-\u0bff]+", " ", cleaned)
    return " ".join(cleaned.split())


def lexical_tokens(text: str):
    norm = normalize_text(text)
    words = re.findall(r"[\w\u0b80-\u0bff]+", norm)
    word_feats = [f"w:{w}" for w in words if len(w) > 1]
    char_feats = [f"c:{w[i:i+3]}" for w in words for i in range(len(w) - 2)]
    return Counter(word_feats + char_feats), words


@lru_cache(maxsize=1)
def build_sparse_index():
    schemes, _sources, rows = load_corpus()
    scheme_map = {s["scheme_id"]: s for s in schemes}
    doc_counters = []
    doc_words = []
    doc_texts = []

    for row in rows:
        scheme = scheme_map.get(row["scheme_id"], {})
        combined = " ".join([
            str(scheme.get("name_en", "")),
            str(scheme.get("name_ta", "")),
            str(row.get("section", "")),
            str(row.get("text_en", "")),
            str(row.get("text_ta", "")),
        ])
        cnt, words = lexical_tokens(combined)
        doc_counters.append(cnt)
        doc_words.append(words)
        doc_texts.append(normalize_text(combined))

    n_docs = len(rows)
    df = Counter(term for cnt in doc_counters for term in cnt)
    idf = {
        term: math.log((n_docs + 1.0) / (freq + 1.0)) + 1.0
        for term, freq in df.items()
    }

    tfidf_vectors = []
    tfidf_norms = []
    for cnt in doc_counters:
        vec = {term: (1.0 + math.log(freq)) * idf[term] for term, freq in cnt.items() if term in idf}
        norm = math.sqrt(sum(val * val for val in vec.values()))
        tfidf_vectors.append(vec)
        tfidf_norms.append(norm)

    avg_len = (sum(len(w) for w in doc_words) / n_docs) if n_docs else 1.0
    bm25_tfs = []
    doc_lens = []
    for words in doc_words:
        doc_lens.append(len(words))
        word_counts = Counter(f"w:{w}" for w in words if len(w) > 1)
        bm25_tfs.append(word_counts)

    return {
        "rows": rows,
        "scheme_map": scheme_map,
        "idf": idf,
        "tfidf_vectors": tfidf_vectors,
        "tfidf_norms": tfidf_norms,
        "doc_texts": doc_texts,
        "bm25_tfs": bm25_tfs,
        "doc_lens": doc_lens,
        "avg_len": max(avg_len, 1.0),
    }


def tfidf_baseline_rank(question: str, k: int = 10):
    idx = build_sparse_index()
    q_cnt, _ = lexical_tokens(question)
    q_vec = {term: (1.0 + math.log(freq)) * idx["idf"][term] for term, freq in q_cnt.items() if term in idx["idf"]}
    q_norm = math.sqrt(sum(val * val for val in q_vec.values()))
    if q_norm == 0.0:
        return []

    scored = []
    for row, vec, d_norm in zip(idx["rows"], idx["tfidf_vectors"], idx["tfidf_norms"]):
        if d_norm == 0.0:
            continue
        dot = sum(val * vec.get(term, 0.0) for term, val in q_vec.items())
        score = dot / (q_norm * d_norm)
        if score > 0.0:
            scored.append((score, row))

    scored.sort(key=lambda item: (-item[0], item[1]["evidence_id"]))
    return scored[:k]


def improved_sparse_rank(question: str, k: int = 10, k1: float = 1.4, b: float = 0.75):
    idx = build_sparse_index()
    q_norm_text = normalize_text(question)
    _, q_words = lexical_tokens(question)
    q_word_terms = [f"w:{w}" for w in q_words if len(w) > 1]
    if not q_word_terms:
        return tfidf_baseline_rank(question, k=k)

    q_tfidf_map = {row["evidence_id"]: score for score, row in tfidf_baseline_rank(question, k=len(idx["rows"]))}
    avg_len = idx["avg_len"]
    scored = []

    for row, tf_map, d_len, _d_text in zip(
        idx["rows"], idx["bm25_tfs"], idx["doc_lens"], idx["doc_texts"]
    ):
        bm25_raw = 0.0
        for term in q_word_terms:
            tf = tf_map.get(term, 0)
            if tf <= 0:
                continue
            idf_val = idx["idf"].get(term, 1.0)
            denom = tf + k1 * (1.0 - b + b * (d_len / avg_len))
            bm25_raw += idf_val * ((tf * (k1 + 1.0)) / denom)

        base_cos = q_tfidf_map.get(row["evidence_id"], 0.0)
        if base_cos < 0.08 and bm25_raw < 2.0:
            continue

        bm25_norm = bm25_raw / (bm25_raw + 8.0) if bm25_raw > 0.0 else 0.0
        section = str(row.get("section", "")).lower()
        section_boost = 0.0
        if base_cos >= 0.12 or bm25_raw >= 2.5:
            for sec_name, hints in SECTION_HINTS.items():
                if section == sec_name and any(h in q_norm_text for h in hints):
                    section_boost += 0.03
            if row.get("scheme_id") == "in-pmmvy" and "second" not in q_norm_text and section == "second_child":
                section_boost -= 0.04

        combined = base_cos + (0.12 * bm25_norm) + section_boost
        if combined > 0.0:
            scored.append((combined, row))

    scored.sort(key=lambda item: (-item[0], item[1]["evidence_id"]))
    return scored[:k]


def dense_optional_rank(question: str, k: int = 10):
    """Optional CPU dense hook; disabled by default and returns [] when optional deps are absent."""
    enabled = os.environ.get("NALA_ENABLE_DENSE_RETRIEVAL", "0").strip() == "1"
    if not enabled:
        return []
    has_deps = all(
        importlib.util.find_spec(pkg) is not None
        for pkg in ("fastembed", "onnxruntime", "numpy")
    )
    if not has_deps:
        return []
    return []


def reciprocal_rank_fusion(rankings, rrf_k: int = RRF_K, weights=None):
    if weights is None:
        weights = [1.0] * len(rankings)
    scores = defaultdict(float)
    row_by_id = {}

    for weight, ranked_list in zip(weights, rankings):
        for rank_idx, (_raw_score, row) in enumerate(ranked_list, start=1):
            eid = row["evidence_id"]
            row_by_id[eid] = row
            scores[eid] += weight * (1.0 / (rrf_k + rank_idx))

    fused = [(scores[eid], row_by_id[eid]) for eid in scores]
    fused.sort(key=lambda item: (-item[0], item[1]["evidence_id"]))
    return fused


def rerank_candidates(question: str, candidates, k: int = 5):
    q_norm = normalize_text(question)
    q_cnt, q_words = lexical_tokens(question)
    q_set = {w for w in q_words if len(w) > 1}
    q_trigrams = {feat for feat in q_cnt if feat.startswith("c:")}
    has_tamil = bool(re.search(r"[\u0b80-\u0bff]", q_norm))
    reranked = []

    for base_score, row in candidates:
        sec = str(row.get("section", "")).lower()
        doc_cnt, _ = lexical_tokens(" ".join([
            str(row.get("scheme_id", "")),
            str(row.get("section", "")),
            str(row.get("text_en", "")),
            str(row.get("text_ta", "")),
        ]))
        row_tokens = set(re.findall(r"[\w\u0b80-\u0bff]+", normalize_text(
            " ".join([str(row.get("section", "")), str(row.get("text_en", "")), str(row.get("text_ta", ""))])
        )))
        overlap = len(q_set.intersection(row_tokens))
        rerank_bonus = 0.001 * min(overlap, 5)

        if has_tamil and base_score >= 0.10 and q_trigrams:
            doc_trigrams = {feat for feat in doc_cnt if feat.startswith("c:")}
            tri_overlap = len(q_trigrams.intersection(doc_trigrams)) / max(len(q_trigrams), 1)
            rerank_bonus += 0.08 * min(tri_overlap, 1.0)

        if base_score >= 0.14:
            for sec_name, hints in SECTION_HINTS.items():
                if sec == sec_name and any(h in q_norm for h in hints):
                    rerank_bonus += 0.015

        if row.get("scheme_id") == "in-pmmvy" and "second" not in q_norm and sec == "second_child":
            rerank_bonus -= 0.03

        reranked.append((base_score + rerank_bonus, row))

    reranked.sort(key=lambda item: (-item[0], item[1]["evidence_id"]))
    return reranked[:k]


def hybrid_retrieve(question: str, k: int = 5, mode: str = "hybrid"):
    if mode == "baseline":
        return tfidf_baseline_rank(question, k=k)

    tfidf_list = tfidf_baseline_rank(question, k=max(k * 3, 15))
    sparse_list = improved_sparse_rank(question, k=max(k * 3, 15))
    if mode == "sparse":
        return sparse_list[:k]

    dense_list = dense_optional_rank(question, k=max(k * 3, 15))
    lists = [tfidf_list, sparse_list] + ([dense_list] if dense_list else [])
    weights = [0.8, 1.2] + ([1.0] if dense_list else [])
    fused = reciprocal_rank_fusion(lists, rrf_k=RRF_K, weights=weights)
    if mode == "rrf":
        return fused[:k]

    sparse_score_map = {row["evidence_id"]: sc for sc, row in sparse_list}
    tfidf_score_map = {row["evidence_id"]: sc for sc, row in tfidf_list}
    anchored = []
    for _f_sc, row in fused:
        eid = row["evidence_id"]
        t_sc = tfidf_score_map.get(eid, 0.0)
        s_sc = sparse_score_map.get(eid, 0.0)
        base = max(t_sc, s_sc)
        if base > 0.0:
            anchored.append((base, row))
    return rerank_candidates(question, anchored, k=k)
