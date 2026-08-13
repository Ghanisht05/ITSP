"""Owns the twin's identity: traits, voice, values, onboarding."""

from __future__ import annotations

from sqlalchemy.orm import Session

from app.ai.prompts.persona import PersonaContext
from app.core.exceptions import NotFoundError
from app.models.enums import MemoryKind, MemorySource
from app.models.user import PersonalityProfile, User, WritingSample
from app.repositories.user_repository import (
    ProfileRepository,
    UserRepository,
    WritingSampleRepository,
)
from app.services import questionnaire
from app.services.style_analyzer import StyleAnalyzer, StyleRuleGenerator
from app.utils.text import word_count
from app.utils.time import utcnow


class PersonalityService:
    def __init__(self, session: Session) -> None:
        self.session = session
        self.users = UserRepository(session)
        self.profiles = ProfileRepository(session)
        self.samples = WritingSampleRepository(session)
        self.analyzer = StyleAnalyzer()
        self.rules = StyleRuleGenerator()

    # -- profile -------------------------------------------------------------
    def get_profile(self, user: User) -> PersonalityProfile:
        return self.profiles.get_or_create(user.id, display_name=user.full_name)

    def update_profile(self, user: User, **fields) -> PersonalityProfile:  # type: ignore[no-untyped-def]
        profile = self.get_profile(user)
        big_five = fields.pop("big_five", None)
        if big_five:
            for trait, value in big_five.items():
                if hasattr(profile, trait):
                    setattr(profile, trait, float(value))
        for key, value in fields.items():
            if value is not None and hasattr(profile, key):
                setattr(profile, key, value)
        # Traits feed the voice rules, so any trait edit invalidates them.
        self._recompute_style(profile)
        self.session.flush()
        return profile

    # -- questionnaire -------------------------------------------------------
    def submit_questionnaire(self, user: User, answers: dict[str, int]) -> PersonalityProfile:
        profile = self.get_profile(user)
        scores = questionnaire.score(answers)
        for trait, value in scores.items():
            setattr(profile, trait, value)
        profile.questionnaire_answers = dict(answers)
        self._recompute_style(profile)
        self.session.flush()
        return profile

    # -- writing samples -----------------------------------------------------
    def add_writing_sample(self, user: User, *, label: str, content: str) -> WritingSample:
        sample = self.samples.add(
            WritingSample(
                user_id=user.id,
                label=label.strip() or "sample",
                content=content.strip(),
                word_count=word_count(content),
            )
        )
        self._recompute_style(self.get_profile(user))
        self.session.flush()
        return sample

    def list_writing_samples(self, user: User) -> list[WritingSample]:
        return self.samples.list_for_user(user.id)

    def delete_writing_sample(self, user: User, sample_id: int) -> None:
        sample = self.samples.get(sample_id)
        if sample is None or sample.user_id != user.id:
            raise NotFoundError("Writing sample not found.")
        self.samples.delete(sample)
        self._recompute_style(self.get_profile(user))
        self.session.flush()

    # -- onboarding ----------------------------------------------------------
    def complete_onboarding(
        self,
        user: User,
        *,
        display_name: str,
        bio: str,
        answers: dict[str, int],
        writing_samples: list[tuple[str, str]],
        values: list[str],
        interests: list[str],
        seed_memories: list[str],
    ) -> tuple[PersonalityProfile, int]:
        """Single transaction that takes a blank account to a usable twin."""
        profile = self.get_profile(user)
        profile.display_name = display_name.strip() or user.full_name
        profile.bio = bio.strip()
        profile.values = [value.strip() for value in values if value.strip()][:12]
        profile.interests = [interest.strip() for interest in interests if interest.strip()][:15]

        if answers:
            for trait, value in questionnaire.score(answers).items():
                setattr(profile, trait, value)
            profile.questionnaire_answers = dict(answers)

        for label, content in writing_samples:
            if not content or not content.strip():
                continue
            self.samples.add(
                WritingSample(
                    user_id=user.id,
                    label=(label or "sample").strip(),
                    content=content.strip(),
                    word_count=word_count(content),
                )
            )

        self._recompute_style(profile)

        # Imported here to avoid a circular import: MemoryService needs the
        # persona for embedding context, PersonalityService seeds memories.
        from app.services.memory_service import MemoryService

        memory_service = MemoryService(self.session)
        created = 0
        for text in seed_memories:
            if not text.strip():
                continue
            memory_service.create_memory(
                user,
                content=text.strip(),
                kind=MemoryKind.SEMANTIC,
                source=MemorySource.ONBOARDING,
            )
            created += 1

        for interest in profile.interests:
            memory_service.create_memory(
                user,
                content=f"I'm interested in {interest}.",
                kind=MemoryKind.PREFERENCE,
                source=MemorySource.ONBOARDING,
                importance=4.0,
                tags=["interest"],
            )
            created += 1

        user.onboarded_at = utcnow()
        self.session.flush()
        return profile, created

    # -- persona -------------------------------------------------------------
    def build_persona_context(self, user: User) -> PersonaContext:
        profile = self.get_profile(user)
        return PersonaContext(
            display_name=profile.display_name or user.full_name,
            bio=profile.bio,
            big_five=profile.big_five,
            style_rules=list(profile.style_rules or []),
            signature_phrases=list(profile.signature_phrases or []),
            values=list(profile.values or []),
            interests=list(profile.interests or []),
            communication_dos=list(profile.communication_dos or []),
            communication_donts=list(profile.communication_donts or []),
        )

    def readiness(self, user: User) -> tuple[float, list[str]]:
        """How complete the twin is, 0-1, plus what is still missing.

        Shown on the dashboard so the user knows what to feed it next — a twin
        with no samples and no memories is a chatbot, and the UI should say so.
        """
        from app.repositories.memory_repository import MemoryRepository

        profile = self.get_profile(user)
        memory_count = MemoryRepository(self.session).count_for_user(user.id)
        samples = self.samples.list_for_user(user.id)
        sample_words = sum(sample.word_count for sample in samples)

        checks: list[tuple[float, bool, str]] = [
            (0.15, bool(profile.questionnaire_answers), "Complete the personality questionnaire."),
            (0.25, sample_words >= 300, "Add at least 300 words of your own writing."),
            (0.20, memory_count >= 10, "Record at least 10 memories."),
            (0.15, bool(profile.bio.strip()), "Write a short bio."),
            (0.10, bool(profile.interests), "List a few interests."),
            (0.15, memory_count >= 40, "Keep chatting — the twin needs 40+ memories to feel real."),
        ]
        score = sum(weight for weight, passed, _ in checks if passed)
        notes = [note for _, passed, note in checks if not passed]
        return round(min(1.0, score), 2), notes

    # -- internals -----------------------------------------------------------
    def _recompute_style(self, profile: PersonalityProfile) -> None:
        texts = [sample.content for sample in self.samples.list_for_user(profile.user_id)]
        metrics = self.analyzer.analyze(texts)
        profile.style_metrics = metrics
        profile.sample_word_count = int(metrics.get("sample_word_count", 0))
        profile.signature_phrases = self.analyzer.signature_phrases(texts)
        profile.style_rules = self.rules.generate(metrics, profile.big_five)
