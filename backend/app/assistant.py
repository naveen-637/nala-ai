"""Phase 4/5 intent-aware retrieval and constrained grounded composition."""
import re
import unicodedata
from functools import lru_cache

from .dataset import load_corpus, official_url
from .retrieval import retrieve, BLOCK, THRESHOLD
from . import gemini

ALIASES = {
    "tn-pudhumai-penn": [
        "pudhumai penn",
        "pudhumai pen",
        'புதுமைப் பெண்', 'புதுமைப் பெண் திட்டம்',
        "\u0baa\u0bc1\u0ba4\u0bc1\u0bae\u0bc8\u0baa\u0bcd \u0baa\u0bc6\u0ba3\u0bcd",
        "\u0baa\u0bc1\u0ba4\u0bc1\u0bae\u0bc8\u0baa\u0bcd \u0baa\u0bc6\u0ba3\u0bcd \u0ba4\u0bbf\u0b9f\u0bcd\u0b9f\u0bae\u0bcd",
    ],
    "tn-tamil-pudhalvan": [
        "tamil pudhalvan",
        "tamil pudhalvan scheme",
        "\u0ba4\u0bae\u0bbf\u0bb4\u0bcd\u0baa\u0bcd \u0baa\u0bc1\u0ba4\u0bb2\u0bcd\u0bb5\u0ba9\u0bcd",
        "\u0ba4\u0bae\u0bbf\u0bb4\u0bcd \u0baa\u0bc1\u0ba4\u0bb2\u0bcd\u0bb5\u0ba9\u0bcd \u0ba4\u0bbf\u0b9f\u0bcd\u0b9f\u0bae\u0bcd",
    ],
    "tn-breakfast": [
        "breakfast scheme",
        "\u0b95\u0bbe\u0bb2\u0bc8 \u0b89\u0ba3\u0bb5\u0bc1",
        "\u0b95\u0bbe\u0bb2\u0bc8 \u0b89\u0ba3\u0bb5\u0bc1\u0ba4\u0bcd \u0ba4\u0bbf\u0b9f\u0bcd\u0b9f\u0bae\u0bcd",
    ],
    "tn-magalir": [
        "kalaignar women",
        "magalir urimai",
        "\u0bae\u0b95\u0bb3\u0bbf\u0bb0\u0bcd \u0b89\u0bb0\u0bbf\u0bae\u0bc8",
        "\u0b95\u0bb2\u0bc8\u0b9e\u0bcd\u0b9e\u0bb0\u0bcd \u0bae\u0b95\u0bb3\u0bbf\u0bb0\u0bcd \u0b89\u0bb0\u0bbf\u0bae\u0bc8\u0ba4\u0bcd \u0ba4\u0bbf\u0b9f\u0bcd\u0b9f\u0bae\u0bcd",
    ],
    "tn-mtm": [
        "makkalai thedi maruthuvam",
        "\u0bae\u0b95\u0bcd\u0b95\u0bb3\u0bc8\u0ba4\u0bcd \u0ba4\u0bc7\u0b9f\u0bbf \u0bae\u0bb0\u0bc1\u0ba4\u0bcd\u0ba4\u0bc1\u0bb5\u0bae\u0bcd",
    ],
    "in-pmkisan": [
        "pm kisan",
        "pmkisan",
        "\u0baa\u0bbf\u0b8e\u0bae\u0bcd \u0b95\u0bbf\u0b9a\u0bbe\u0ba9\u0bcd",
        "\u0baa\u0bbf\u0b8e\u0bae\u0bcd\u0b95\u0bbf\u0b9a\u0bbe\u0ba9\u0bcd",
    ],
    "in-pmjay": [
        "pm jay",
        "pmjay",
        "\u0baa\u0bbf\u0b8e\u0bae\u0bcd \u0b9c\u0bc7\u0b8f\u0bb5\u0bc8",
    ],
    "in-pmay-u2": [
        "pmay urban",
        "pmay u",
        "\u0baa\u0bbf\u0b8e\u0bae\u0bcd\u0b8f\u0bb5\u0bc8 \u0ba8\u0b95\u0bb0\u0bcd\u0baa\u0bcd\u0baa\u0bc1\u0bb1\u0bae\u0bcd",
    ],
    "in-pmuy": [
        "ujjwala",
        "pmuy",
        "\u0b89\u0b9c\u0bcd\u0bb5\u0bbe\u0bb2\u0bbe",
        "\u0baa\u0bbf\u0b8e\u0bae\u0bcd\u0baf\u0bc1\u0b85\u0bc8",
    ],
    "in-vishwakarma": [
        "pm vishwakarma",
        "\u0bb5\u0bbf\u0bb8\u0bcd\u0bb5\u0b95\u0bb0\u0bcd\u0bae\u0bbe",
    ],
    "in-pmsby": [
        "pmsby",
        "\u0baa\u0bbf\u0b8e\u0bae\u0bcd\u0b8e\u0bb8\u0bcd\u0baa\u0bbf\u0bb5\u0bc8",
    ],
    "in-pmjjby": [
        "pmjjby",
        "\u0baa\u0bbf\u0b8e\u0bae\u0bcd\u0b9c\u0bc7\u0b9c\u0bc7\u0baa\u0bbf\u0bb5\u0bc8",
    ],
    "in-apy": [
        "apy",
        "atal pension",
        "\u0b8f\u0baa\u0bbf\u0bb5\u0bc8",
        "\u0b85\u0b9f\u0bb2\u0bcd \u0b93\u0baf\u0bcd\u0bb5\u0bc2\u0ba4\u0bbf\u0baf\u0ba4\u0bcd \u0ba4\u0bbf\u0b9f\u0bcd\u0b9f\u0bae\u0bcd",
    ],
    "in-svanidhi": [
        "pm svanidhi",
        "\u0bb8\u0bc1\u0bb5\u0ba8\u0bbf\u0ba4\u0bbf",
    ],
    "in-pmmvy": [
        "pmmvy",
        "\u0baa\u0bbf\u0b8e\u0bae\u0bcd\u0b8e\u0bae\u0bcd\u0bb5\u0bbf\u0bb5\u0bc8",
    ],
}

OVERVIEW = {
    "tn-pudhumai-penn": "benefit",
    "tn-tamil-pudhalvan": "benefit",
    "tn-breakfast": "original_scope",
    "tn-magalir": "benefit",
    "tn-mtm": "screening",
    "in-pmkisan": "benefit",
    "in-pmjay": "base_cover",
    "in-pmay-u2": "eligibility_scope",
    "in-pmuy": "eligibility",
    "in-vishwakarma": "trades",
    "in-pmsby": "coverage",
    "in-pmjjby": "coverage",
    "in-apy": "pension",
    "in-svanidhi": "credit",
    "in-pmmvy": "first_child",
}

INTRO = {
    "what is",
    "what are",
    "tell me about",
    "explain",
    "about",
    "overview",
    "describe",
    "scheme",
    "what is scheme",
    'என்றால் என்ன', 'திட்டம் என்றால் என்ன',
    "\u0b8e\u0ba9\u0bcd\u0bb1\u0bbe\u0bb2\u0bcd \u0b8e\u0ba9\u0bcd\u0ba9",
    "\u0ba4\u0bbf\u0b9f\u0bcd\u0b9f\u0bae\u0bcd \u0b8e\u0ba9\u0bcd\u0bb1\u0bbe\u0bb2\u0bcd \u0b8e\u0ba9\u0bcd\u0ba9",
    "\u0b8e\u0ba9\u0bcd\u0ba9",
    "\u0ba4\u0bbf\u0b9f\u0bcd\u0b9f\u0bae\u0bcd",
    "\u0baa\u0bb1\u0bcd\u0bb1\u0bbf \u0b95\u0bc2\u0bb1\u0bc1\u0b99\u0bcd\u0b95\u0bb3\u0bcd",
    "\u0baa\u0bb1\u0bcd\u0bb1\u0bbf \u0b9a\u0bca\u0bb2\u0bcd\u0bb2\u0bc1\u0b99\u0bcd\u0b95\u0bb3\u0bcd",
    "\u0baa\u0bb1\u0bcd\u0bb1\u0bbf",
}

PRIVATE = re.compile(
    r"\b(?:\d[\s-]?){9,}\b|[\w.+-]+@[\w.-]+\.[a-z]{2,}|\b(?:otp|pan number|bank account number|phone number|mobile number)\b|\b[a-z]{5}\d{4}[a-z]\b",
    re.I,
)


def normalized(text):
    cleaned = unicodedata.normalize("NFKC", text or "").casefold()
    cleaned = re.sub(r"[\u200b-\u200f\ufeff]+", "", cleaned)
    return " ".join(re.sub(r"[^\w\u0b80-\u0bff]+", " ", cleaned).split())


def detect_language(question, preference="auto"):
    return preference if preference in ("en", "ta") else ("ta" if re.search(r"[\u0b80-\u0bff]", question) else "en")


@lru_cache(maxsize=1)
def scheme_names():
    return {s["scheme_id"]: s for s in load_corpus()[0]}


def identify(question):
    q = normalized(question)
    q_padded = f" {q} "
    matches = []
    for sid, s in scheme_names().items():
        raw_names = [s.get("name_en", ""), s.get("name_ta", ""), *ALIASES.get(sid, [])]
        names = {normalized(n) for n in raw_names if n}
        hits = [n for n in names if n and (f" {n} " in q_padded or n in q)]
        if hits:
            matches.append((sid, max(hits, key=len)))
    return matches


def plan(question):
    if BLOCK.search(question) or PRIVATE.search(question):
        return [], "blocked"
    matches = identify(question)
    if len(matches) > 1:
        return [], "ambiguous"
    hits = retrieve(question, 30)
    if not hits:
        return [], "unknown"
    if matches:
        sid, alias = matches[0]
        rest = normalized(question).replace(alias, "", 1).strip()
        intro_markers = {
            "what is", "what are", "tell me about", "explain", "about", "overview", "describe", "scheme",
            "\u0b8e\u0ba9\u0bcd\u0bb1\u0bbe\u0bb2\u0bcd \u0b8e\u0ba9\u0bcd\u0ba9",
            "\u0ba4\u0bbf\u0b9f\u0bcd\u0b9f\u0bae\u0bcd \u0b8e\u0ba9\u0bcd\u0bb1\u0bbe\u0bb2\u0bcd \u0b8e\u0ba9\u0bcd\u0ba9",
            "\u0b95\u0bbf\u0b9f\u0b9f\u0bcd\u0b9f\u0bae\u0bcd \u0b8e\u0ba9\u0bcd\u0bb1\u0bbe\u0bb2\u0bcd \u0b8e\u0ba9\u0bcd\u0ba9",
        }
        if not rest or rest in INTRO or any(m in rest for m in intro_markers):
            chosen = [e for e in load_corpus()[2] if e["scheme_id"] == sid and e["section"] == OVERVIEW[sid]]
            return chosen, "overview"
        hits = [(score, e) for score, e in hits if e["scheme_id"] == sid]
        if hits:
            return [e for _sc, e in hits[:2]], "specific"
    if not hits or hits[0][0] < THRESHOLD:
        return [], "unknown"
    primary = hits[0][1]
    if not matches and hits[0][0] < 0.28:
        return [], "unknown"
    return [e for score, e in hits if e["scheme_id"] == primary["scheme_id"] and score >= THRESHOLD][:2], "specific"


def refusal(language):
    ans = (
        "I cannot verify an answer from the available summaries. Please consult the official source."
        if language == "en"
        else "\u0b95\u0bbf\u0b9f\u0bc8\u0b95\u0bcd\u0b95\u0bc1\u0bae\u0bcd \u0b9a\u0bc1\u0bb0\u0bc1\u0b95\u0bcd\u0b95\u0b99\u0bcd\u0b95\u0bb3\u0bbf\u0bb2\u0bbf\u0bb0\u0bc1\u0ba8\u0bcd\u0ba4\u0bc1 \u0b9a\u0bb0\u0bbf\u0baa\u0bbe\u0bb0\u0bcd\u0b95\u0bcd\u0b95\u0baa\u0bcd\u0baa\u0b9f\u0bcd\u0b9f \u0baa\u0ba4\u0bbf\u0bb2\u0bc8 \u0bb5\u0bb4\u0b99\u0b95 \u0b87\u0baf\u0bb2\u0bbe\u0ba4\u0bc1. \u0b85\u0ba4\u0bbf\u0b95\u0bbe\u0bb0\u0baa\u0bcd\u0baa\u0bc2\u0bb0\u0bcd\u0bb5 \u0b86\u0ba4\u0bbe\u0bb0\u0ba4\u0bcd\u0ba4\u0bc8\u0baa\u0bcd \u0baa\u0bbe\u0bb0\u0bcd\u0b95\u0bcd\u0b95\u0bb5\u0bc1\u0bae\u0bcd."
    )
    return {
        "answer": ans,
        "language": language,
        "status": "insufficient_evidence",
        "citations": [],
        "evidence_ids": [],
        "mode": "refusal",
        "fallback_reason": None,
    }


def validate_claims(result, rows, language):
    if not isinstance(result, dict) or set(result) != {"claims"} or not isinstance(result["claims"], list) or not 1 <= len(result["claims"]) <= 2:
        return None
    pool = {r["evidence_id"]: r for r in rows}
    used = []
    for claim in result["claims"]:
        if not isinstance(claim, dict) or set(claim) != {"evidence_id", "text"} or not isinstance(claim["evidence_id"], str) or not isinstance(claim["text"], str):
            return None
        row = pool.get(claim["evidence_id"])
        if not row or row in used or claim["text"].strip() != row["text_" + language].strip() or not official_url(row["source_url"]):
            return None
        used.append(row)
    if used[0]["evidence_id"] != rows[0]["evidence_id"]:
        return None
    return used


def render(rows, language, mode, reason=None):
    name = scheme_names()[rows[0]["scheme_id"]]["name_" + language]
    label = (
        "Based on the available source summaries"
        if language == "en"
        else "\u0b95\u0bbf\u0b9f\u0bc8\u0b95\u0bcd\u0b95\u0bc1\u0bae\u0bcd \u0b86\u0ba4\u0bbe\u0bb0\u0b9a\u0bcd \u0b9a\u0bc1\u0bb0\u0bc1\u0b95\u0bcd\u0b95\u0b99\u0bcd\u0b95\u0bb3\u0bbf\u0ba9\u0bcd \u0b85\u0b9f\u0bbf\u0baa\u0bcd\u0baa\u0b9f\u0bc8\u0baf\u0bbf\u0bb2\u0bcd"
    )
    qualifier = (
        "This is not a complete eligibility assessment. Check the official source for current rules."
        if language == "en"
        else "\u0b87\u0ba4\u0bc1 \u0bae\u0bc1\u0bb4\u0bc1\u0bae\u0bc8\u0baf\u0bbe\u0ba9 \u0ba4\u0b95\u0bc1\u0ba4\u0bbf \u0bae\u0ba4\u0bbf\u0baa\u0bcd\u0baa\u0bc0\u0b9f\u0bc1 \u0b85\u0bb2\u0bcd\u0bb2. \u0ba4\u0bb1\u0bcd\u0baa\u0bcb\u0ba4\u0bc8\u0baf \u0bb5\u0bbf\u0ba4\u0bbf\u0b95\u0bb3\u0bc1\u0b95\u0bcd\u0b95\u0bc1 \u0b85\u0ba4\u0bbf\u0b95\u0bbe\u0bb0\u0baa\u0bcd\u0baa\u0bc2\u0bb0\u0bcd\u0bb5 \u0b86\u0ba4\u0bbe\u0bb0\u0ba4\u0bcd\u0ba4\u0bc8\u0baa\u0bcd \u0baa\u0bbe\u0bb0\u0bcd\u0b95\u0bcd\u0b95\u0bb5\u0bc1\u0bae\u0bcd."
    )
    answer_text = f"{name}\n{label}:\n" + "\n\n".join(r["text_" + language] for r in rows) + "\n\n" + qualifier
    return dict(
        answer=answer_text,
        language=language,
        status="retrieved_evidence",
        mode=mode,
        fallback_reason=reason,
        citations=list(dict.fromkeys(r["source_url"] for r in rows)),
        evidence_ids=[r["evidence_id"] for r in rows],
    )


def answer(question, preference="auto", use_online=False):
    language = detect_language(question, preference)
    rows, intent = plan(question)
    if not rows:
        return refusal(language)
    if not use_online:
        return render(rows[:1], language, "offline")
    context = [{"evidence_id": r["evidence_id"], "text": r["text_" + language]} for r in rows]
    result, reason = gemini.generate(question, language, context, rows[0]["evidence_id"])
    chosen = validate_claims(result, rows, language)
    if chosen:
        gemini.mark_verified()
        return render(chosen, language, "gemini_grounded")
    return render(rows[:1], language, "offline_fallback", reason if reason != "ok" else "invalid_or_unsupported_output")
