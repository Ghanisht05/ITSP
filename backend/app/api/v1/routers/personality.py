"""Personality profile, questionnaire, writing samples and onboarding."""

from __future__ import annotations

from fastapi import APIRouter, status

from app.api.deps import CurrentUser, DbSession
from app.schemas.common import MessageResponse
from app.schemas.personality import (
    OnboardingRequest,
    OnboardingResult,
    ProfileResponse,
    ProfileUpdateRequest,
    QuestionnaireItem,
    QuestionnaireResponse,
    QuestionnaireSubmission,
    QuestionOption,
    WritingSampleCreate,
    WritingSampleResponse,
)
from app.services import questionnaire as questionnaire_bank
from app.services.personality_service import PersonalityService

router = APIRouter(prefix="/personality", tags=["personality"])


def _to_response(profile) -> ProfileResponse:  # type: ignore[no-untyped-def]
    return ProfileResponse.model_validate(
        {
            "id": profile.id,
            "user_id": profile.user_id,
            "display_name": profile.display_name,
            "bio": profile.bio,
            "big_five": profile.big_five,
            "style_metrics": profile.style_metrics or {},
            "style_rules": profile.style_rules or [],
            "signature_phrases": profile.signature_phrases or [],
            "values": profile.values or [],
            "interests": profile.interests or [],
            "communication_dos": profile.communication_dos or [],
            "communication_donts": profile.communication_donts or [],
            "sample_word_count": profile.sample_word_count,
            "updated_at": profile.updated_at,
        }
    )


@router.get("/profile", response_model=ProfileResponse)
def get_profile(user: CurrentUser, session: DbSession) -> ProfileResponse:
    return _to_response(PersonalityService(session).get_profile(user))


@router.patch("/profile", response_model=ProfileResponse)
def update_profile(
    payload: ProfileUpdateRequest, user: CurrentUser, session: DbSession
) -> ProfileResponse:
    fields = payload.model_dump(exclude_unset=True)
    if fields.get("big_five"):
        fields["big_five"] = payload.big_five.model_dump() if payload.big_five else None
    return _to_response(PersonalityService(session).update_profile(user, **fields))


@router.get("/questionnaire", response_model=QuestionnaireResponse)
def get_questionnaire() -> QuestionnaireResponse:
    return QuestionnaireResponse(
        items=[
            QuestionnaireItem(
                id=item.id,
                trait=item.trait,
                text=item.text,
                reverse_scored=item.reverse_scored,
            )
            for item in questionnaire_bank.ITEMS
        ],
        scale=[QuestionOption(value=value, label=label) for value, label in questionnaire_bank.LIKERT_SCALE],
    )


@router.post("/questionnaire", response_model=ProfileResponse)
def submit_questionnaire(
    payload: QuestionnaireSubmission, user: CurrentUser, session: DbSession
) -> ProfileResponse:
    return _to_response(PersonalityService(session).submit_questionnaire(user, payload.answers))


@router.get("/samples", response_model=list[WritingSampleResponse])
def list_samples(user: CurrentUser, session: DbSession) -> list[WritingSampleResponse]:
    return [
        WritingSampleResponse.model_validate(sample)
        for sample in PersonalityService(session).list_writing_samples(user)
    ]


@router.post("/samples", response_model=WritingSampleResponse, status_code=status.HTTP_201_CREATED)
def add_sample(
    payload: WritingSampleCreate, user: CurrentUser, session: DbSession
) -> WritingSampleResponse:
    sample = PersonalityService(session).add_writing_sample(
        user, label=payload.label, content=payload.content
    )
    return WritingSampleResponse.model_validate(sample)


@router.delete("/samples/{sample_id}", response_model=MessageResponse)
def delete_sample(sample_id: int, user: CurrentUser, session: DbSession) -> MessageResponse:
    PersonalityService(session).delete_writing_sample(user, sample_id)
    return MessageResponse(detail="Writing sample deleted.")


@router.post("/onboarding", response_model=OnboardingResult)
def complete_onboarding(
    payload: OnboardingRequest, user: CurrentUser, session: DbSession
) -> OnboardingResult:
    profile, created = PersonalityService(session).complete_onboarding(
        user,
        display_name=payload.display_name,
        bio=payload.bio,
        answers=payload.answers,
        writing_samples=[(sample.label, sample.content) for sample in payload.writing_samples],
        values=payload.values,
        interests=payload.interests,
        seed_memories=payload.seed_memories,
    )
    return OnboardingResult(profile=_to_response(profile), memories_created=created)
