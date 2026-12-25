"""Phase 6 conservative eligibility assessment over grounded scheme rules."""
import json
import re
from functools import lru_cache
from pathlib import Path

STATUS_POTENTIALLY_ELIGIBLE = "potentially_eligible"
STATUS_POTENTIALLY_INELIGIBLE = "potentially_ineligible"
STATUS_INSUFFICIENT_INFO = "insufficient_information"
STATUS_REQUIRES_VERIFICATION = "requires_official_verification"

SENSITIVE_PATTERN = re.compile(
    r"\b(?:\d[\s-]?){9,}\b|[\w.+-]+@[\w.-]+\.[a-z]{2,}|\b(?:aadhaar|aadhar|pan|bank account|account number|otp|password)\b|\b[a-z]{5}\d{4}[a-z]\b",
    re.I,
)

RULES_PATH = Path(__file__).resolve().parents[2] / "data" / "eligibility_rules" / "rules.json"


@lru_cache(maxsize=1)
def load_rules() -> dict:
    if not RULES_PATH.exists():
        return {}
    return json.loads(RULES_PATH.read_text(encoding="utf-8"))


def sanitize_profile(profile: dict | None) -> dict:
    """Drop any sensitive or raw identifier fields before rule evaluation."""
    if not isinstance(profile, dict):
        return {}
    safe = {}
    for k, v in profile.items():
        key_l = str(k).lower()
        if key_l != "has_bank_or_post_account" and any(tok in key_l for tok in ("aadhaar", "aadhar", "pan", "account", "bank", "otp", "password", "phone", "mobile", "email")):
            continue
        if isinstance(v, str) and SENSITIVE_PATTERN.search(v):
            continue
        safe[k] = v
    return safe


def assess_eligibility(scheme_id: str, profile: dict | None = None) -> dict:
    rules = load_rules().get(scheme_id)
    if not rules:
        return {
            "scheme_id": scheme_id,
            "eligibility_status": STATUS_REQUIRES_VERIFICATION,
            "reasons": ["No structured eligibility rule is defined for this scheme yet; official verification is required."],
            "missing_fields": [],
            "evidence_ids": [],
        }

    p = sanitize_profile(profile)
    reasons: list[str] = []
    missing: list[str] = []
    ineligible = False

    if scheme_id == "tn-pudhumai-penn":
        gender = str(p.get("gender", "")).strip().lower()
        student = p.get("higher_education_student")
        if gender in ("male", "m"):
            ineligible = True
            reasons.append("Documented evidence indicates Pudhumai Penn supports eligible female students.")
        elif gender not in ("female", "f"):
            missing.append("gender")
        if student is False:
            ineligible = True
            reasons.append("Documented evidence indicates higher-education student status is part of the scheme benefit.")
        elif student is not True:
            missing.append("higher_education_student")

    elif scheme_id == "in-pmkisan":
        farmer = p.get("landholding_farmer")
        taxpayer = p.get("income_taxpayer")
        institutional = p.get("institutional_landholder")
        if taxpayer is True:
            ineligible = True
            reasons.append("Documented exclusion notes income taxpayers in the previous assessment year are excluded.")
        if institutional is True:
            ineligible = True
            reasons.append("Documented exclusion notes institutional landholders are excluded.")
        if farmer is False:
            ineligible = True
            reasons.append("Documented evidence applies to landholding farmer families.")
        elif farmer is not True:
            missing.append("landholding_farmer")
        if taxpayer is None:
            missing.append("income_taxpayer")

    elif scheme_id == "in-pmsby":
        age = p.get("age")
        has_acct = p.get("has_bank_or_post_account")
        if isinstance(age, (int, float)):
            if age < rules["min_age"] or age > rules["max_age"]:
                ineligible = True
                reasons.append(f"Age {age} falls outside the documented {rules['min_age']}-{rules['max_age']} age range.")
        else:
            missing.append("age")
        if has_acct is False:
            ineligible = True
            reasons.append("Documented FAQ notes an active participating bank or post office account is required.")
        elif has_acct is not True:
            missing.append("has_bank_or_post_account")

    if ineligible:
        status = STATUS_POTENTIALLY_INELIGIBLE
    elif missing:
        status = STATUS_INSUFFICIENT_INFO
    else:
        status = STATUS_POTENTIALLY_ELIGIBLE

    if not reasons:
        reasons.append(rules["official_verification_note"])

    return {
        "scheme_id": scheme_id,
        "eligibility_status": status,
        "reasons": reasons,
        "missing_fields": missing,
        "evidence_ids": list(rules.get("evidence_ids", [])),
    }
