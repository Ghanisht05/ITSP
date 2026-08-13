"""Personality profile, questionnaire and writing-sample contracts."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field

from app.schemas.common import ORMModel


class BigFive(BaseModel):
    openness: float = Field(50.0, ge=0, le=100)
    conscientiousness: float = Field(50.0, ge=0, le=100)
    extraversion: float = Field(50.0, ge=0, le=100)
    agreeableness: float = Field(50.0, ge=0, le=100)
    neuroticism: float = Field(50.0, ge=0, le=100)


class StyleMetrics(BaseModel):
    """The measured writing fingerprint. All rates are per-100-words unless noted."""

    avg_sentence_length: float = 0.0
    avg_word_length: float = 0.0
    vocabulary_richness: float = 0.0
    formality: float = Field(0.5, ge=0, le=1)
    emoji_rate: float = 0.0
    exclamation_rate: float = 0.0
    question_rate: float = 0.0
    ellipsis_rate: float = 0.0
    contraction_rate: float = 0.0
    filler_rate: float = 0.0
    lowercase_ratio: float = Field(0.0, ge=0, le=1)
    first_person_rate: float = 0.0
    hedging_rate: float = 0.0
    profanity_rate: float = 0.0
    sample_word_count: int = 0


class ProfileResponse(ORMModel):
    id: int
    user_id: int
    display_name: str
    bio: str
    big_five: BigFive
    style_metrics: StyleMetrics
    style_rules: list[str]
    signature_phrases: list[str]
    values: list[str]
    interests: list[str]
    communication_dos: list[str]
    communication_donts: list[str]
    sample_word_count: int
    updated_at: datetime


class ProfileUpdateRequest(BaseModel):
    display_name: str | None = Field(None, max_length=120)
    bio: str | None = Field(None, max_length=2000)
    big_five: BigFive | None = None
    values: list[str] | None = None
    interests: list[str] | None = None
    communication_dos: list[str] | None = None
    communication_donts: list[str] | None = None


class QuestionOption(BaseModel):
    value: int
    label: str


class QuestionnaireItem(BaseModel):
    id: str
    trait: str
    text: str
    reverse_scored: bool = False


class QuestionnaireResponse(BaseModel):
    items: list[QuestionnaireItem]
    scale: list[QuestionOption]


class QuestionnaireSubmission(BaseModel):
    #: item id → 1..5 Likert answer
    answers: dict[str, int]


class WritingSampleCreate(BaseModel):
    label: str = Field("sample", max_length=120)
    content: str = Field(min_length=20, max_length=20000)


class WritingSampleResponse(ORMModel):
    id: int
    label: str
    content: str
    word_count: int
    created_at: datetime


class OnboardingRequest(BaseModel):
    """One-shot onboarding: questionnaire + samples + seed facts."""

    display_name: str = Field(max_length=120)
    bio: str = Field("", max_length=2000)
    answers: dict[str, int] = Field(default_factory=dict)
    writing_samples: list[WritingSampleCreate] = Field(default_factory=list)
    values: list[str] = Field(default_factory=list)
    interests: list[str] = Field(default_factory=list)
    seed_memories: list[str] = Field(default_factory=list)


class OnboardingResult(BaseModel):
    profile: ProfileResponse
    memories_created: int
