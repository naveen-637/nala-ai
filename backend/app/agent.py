"""Phase 6 modular agentic orchestrator for scheme discovery, retrieval, and eligibility."""
from .assistant import answer, identify
from .dataset import load_corpus
from .eligibility import assess_eligibility, sanitize_profile
from .retrieval import retrieve, THRESHOLD


def discover_schemes(question: str, top_k: int = 3) -> list[dict]:
    """Step 1: Identify candidate schemes from explicit aliases/names or retrieval hits."""
    schemes_map = {s['scheme_id']: s for s in load_corpus()[0]}
    found: list[dict] = []
    seen: set[str] = set()

    for sid, _alias in identify(question):
        if sid in schemes_map and sid not in seen:
            seen.add(sid)
            found.append(schemes_map[sid])

    for _score, row in retrieve(question, max(top_k * 5, 15)):
        sid = row.get('scheme_id')
        if sid in schemes_map and sid not in seen:
            seen.add(sid)
            found.append(schemes_map[sid])
        if len(found) >= top_k:
            break

    return found


def retrieve_scheme_evidence(question: str, scheme_id: str | None = None, k: int = 2) -> list[dict]:
    """Step 2: Retrieve grounded evidence rows, optionally filtered to a target scheme."""
    hits = retrieve(question, 30)
    if scheme_id:
        filtered = [row for score, row in hits if row.get('scheme_id') == scheme_id and score >= THRESHOLD]
        if filtered:
            return filtered[:k]
        _schemes, _sources, evidence = load_corpus()
        return [row for row in evidence if row.get('scheme_id') == scheme_id][:k]
    return [row for score, row in hits if score >= THRESHOLD][:k]


def run_agent(
    question: str,
    language: str = 'auto',
    use_online: bool = False,
    profile: dict | None = None,
) -> dict:
    """Execute discovery -> retrieval -> eligibility assessment -> grounded response."""
    base_resp = dict(answer(question, preference=language, use_online=use_online))
    candidates = discover_schemes(question, top_k=3)
    primary_sid = candidates[0]['scheme_id'] if candidates else None

    safe_profile = sanitize_profile(profile)
    eligibility = assess_eligibility(primary_sid, safe_profile) if primary_sid else None

    if eligibility and base_resp.get('status') == 'retrieved_evidence':
        status_label = eligibility['eligibility_status']
        note_en = f'Eligibility check ({status_label}): ' + ' '.join(eligibility['reasons'])
        note_ta = f'????? ???? ({status_label}): ' + ' '.join(eligibility['reasons'])
        note = note_ta if base_resp.get('language') == 'ta' else note_en
        missing = eligibility.get('missing_fields') or []
        if status_label == 'insufficient_information' and missing:
            fields_str = ', '.join(missing)
            if base_resp.get('language') == 'ta':
                note += f' ?????? ?????????? ??????????? ?????? ????????: {fields_str}.'
            else:
                note += f' To check further, provide these non-sensitive details: {fields_str}.'
        if note not in base_resp['answer']:
            base_resp['answer'] = base_resp['answer'] + '\n\n' + note

    return {
        **base_resp,
        'candidate_schemes': [s['scheme_id'] for s in candidates],
        'eligibility': eligibility,
    }
