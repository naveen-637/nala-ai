from typing import Literal

from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    language: Literal["en", "ta", "auto"] = "auto"
    use_online: bool = False

    @field_validator("question")
    @classmethod
    def reject_blank_questions(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Question cannot be blank")
        return value


class ChatResponse(BaseModel):
    answer: str
    language: Literal["en", "ta"]
    status: Literal["insufficient_evidence", "retrieved_evidence"]
    mode: Literal["offline", "offline_fallback", "gemini_grounded", "refusal"] = "offline"
    fallback_reason: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)

class AssessRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    language: Literal["en", "ta", "auto"] = "auto"
    use_online: bool = False
    profile: dict[str, object] | None = None

    @field_validator("question")
    @classmethod
    def reject_blank_assess_question(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Question cannot be blank")
        return value


class EligibilityResult(BaseModel):
    scheme_id: str
    eligibility_status: Literal[
        "potentially_eligible",
        "potentially_ineligible",
        "insufficient_information",
        "requires_official_verification",
    ]
    reasons: list[str] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)


class AssessResponse(ChatResponse):
    candidate_schemes: list[str] = Field(default_factory=list)
    eligibility: EligibilityResult | None = None
