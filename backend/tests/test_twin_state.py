"""The twin's own inner life: state, behaviour and voice exemplars."""

from __future__ import annotations

from datetime import timedelta

import pytest
from sqlalchemy.orm import Session

from app.ai.sentiment.analyzer import analyze_emotion
from app.models.enums import Emotion
from app.models.user import User, WritingSample
from app.services.behaviour_service import BehaviourService
from app.services.personality_service import PersonalityService
from app.services.twin_service import TwinService
from app.services.twin_state_service import TwinStateService
from app.services.voice_service import VoiceService
from app.utils.time import utcnow


@pytest.fixture
def states(session: Session) -> TwinStateService:
    return TwinStateService(session)


class TestTwinState:
    def test_starts_at_its_baseline(self, states: TwinStateService, user: User):
        feeling = states.current(user)
        assert -1.0 <= feeling.mood <= 1.0
        assert 0.0 <= feeling.energy <= 1.0
        assert feeling.rapport < 0.4  # a stranger

    def test_absorbs_the_user_mood_partially(self, states: TwinStateService, user: User):
        """Contagion, not mirroring — the twin must not just echo the reading."""
        reading = analyze_emotion("I am absolutely devastated and hopeless")
        feeling = states.observe_turn(user, user_reading=reading)
        assert feeling.mood < 0
        assert feeling.mood > reading.valence  # moved toward, not onto

    def test_repeated_positive_turns_lift_mood(self, states: TwinStateService, user: User):
        reading = analyze_emotion("This is wonderful, I'm so happy and grateful!")
        first = states.observe_turn(user, user_reading=reading).mood
        for _ in range(4):
            latest = states.observe_turn(user, user_reading=reading).mood
        assert latest > first

    def test_rapport_grows_with_contact(self, states: TwinStateService, user: User):
        reading = analyze_emotion("hey, how's it going")
        before = states.observe_turn(user, user_reading=reading).rapport
        for _ in range(10):
            after = states.observe_turn(user, user_reading=reading).rapport
        assert after > before

    def test_mood_decays_toward_baseline_over_time(
        self, states: TwinStateService, session: Session, user: User
    ):
        reading = analyze_emotion("everything is terrible and I hate all of it")
        states.observe_turn(user, user_reading=reading)
        state = states.get_or_create(user)
        depressed = state.mood

        # Simulate four days of silence.
        state.last_interaction_at = utcnow() - timedelta(days=4)
        session.flush()

        assert states.current(user).mood > depressed

    def test_silence_produces_restlessness(
        self, states: TwinStateService, session: Session, user: User
    ):
        states.observe_turn(user, user_reading=analyze_emotion("hello"))
        state = states.get_or_create(user)
        state.last_interaction_at = utcnow() - timedelta(days=10)
        session.flush()

        feeling = states.current(user)
        assert feeling.restlessness > 0.9
        assert "while" in feeling.note.lower()

    def test_neuroticism_lowers_the_baseline(self, session: Session, user: User):
        personality = PersonalityService(session)
        personality.update_profile(user, big_five={"neuroticism": 95.0, "extraversion": 50.0})
        states = TwinStateService(session)
        calm_baseline = states.get_or_create(user).baseline_mood

        personality.update_profile(user, big_five={"neuroticism": 5.0, "extraversion": 50.0})
        state = states.get_or_create(user)
        states._apply_baseline(state, personality.get_profile(user))
        assert state.baseline_mood > calm_baseline

    def test_recalled_memories_colour_the_mood(self, states: TwinStateService, user: User):
        neutral = analyze_emotion("what do you think")
        dark = states.observe_turn(user, user_reading=neutral, recalled_valence=-0.9).mood
        bright = states.observe_turn(user, user_reading=neutral, recalled_valence=0.9).mood
        assert bright > dark

    def test_consecutive_bad_news_keeps_pushing_mood_down(
        self, states: TwinStateService, user: User
    ):
        """Regression: cheerful recalled memories used to outweigh the live signal.

        Three miserable messages in a row produced mood -0.09 → -0.15 → -0.12 →
        -0.10 — the twin cheering up while being told everything was going wrong,
        because the flat memory-tint term exceeded the intensity-scaled
        contagion term.
        """
        trajectory = []
        for text in (
            "Everything is going wrong and I feel awful.",
            "I can't stop worrying about all of it.",
            "It's genuinely bleak right now.",
        ):
            trajectory.append(
                states.observe_turn(
                    user,
                    user_reading=analyze_emotion(text),
                    # strongly positive recalled memories, fighting the signal
                    recalled_valence=0.8,
                ).mood
            )
        assert trajectory == sorted(trajectory, reverse=True), trajectory
        assert trajectory[-1] < 0

    def test_memory_tint_cannot_exceed_the_live_signal(
        self, states: TwinStateService, user: User
    ):
        reading = analyze_emotion("I am miserable")
        with_positive_memories = states.observe_turn(
            user, user_reading=reading, recalled_valence=1.0
        ).mood
        assert with_positive_memories < 0

    def test_note_is_always_usable_prose(self, states: TwinStateService, user: User):
        for text in ("I'm thrilled!", "I'm devastated", "ok"):
            feeling = states.observe_turn(user, user_reading=analyze_emotion(text))
            assert feeling.note and feeling.note[0].isupper()
            assert isinstance(feeling.dominant_feeling, Emotion)


class TestSelfStateRendering:
    """Regression: the twin's internal state leaked out as the reply text.

    Asked "I'm feeling pretty low about the deadline", llama3.2:1b replied with
    exactly "i'm level" — it read the first-person feeling note sitting in the
    prompt as a line to deliver. The section is now second-person stage
    direction with an explicit prohibition.
    """

    def _render(self, **kwargs) -> str:  # type: ignore[no-untyped-def]
        from app.ai.prompts.persona import SelfContext

        defaults = {"mood": 0.0, "energy": 0.5, "rapport": 0.5, "restlessness": 0.0, "note": "I'm level"}
        defaults.update(kwargs)
        return SelfContext(**defaults).render()

    def test_never_emits_a_first_person_line_to_copy(self):
        for mood in (-0.8, -0.2, 0.0, 0.3, 0.9):
            rendered = self._render(mood=mood)
            assert not rendered.lstrip().lower().startswith("i'm")
            assert not rendered.lstrip().lower().startswith("i ")

    def test_explicitly_forbids_speaking_the_state(self):
        rendered = self._render()
        assert "never state" in rendered.lower()
        assert "stage direction" in rendered.lower()

    def test_still_conveys_the_mood_band(self):
        assert "low and heavy" in self._render(mood=-0.7)
        assert "genuinely good" in self._render(mood=0.7)
        assert "level" in self._render(mood=0.0)

    def test_energy_and_rapport_guidance_survives(self):
        assert "Low energy" in self._render(energy=0.1)
        assert "High energy" in self._render(energy=0.9)
        assert "over-claim closeness" in self._render(rapport=0.05)


class TestBehaviour:
    def _chat(self, session: Session, user: User, messages: list[str]) -> None:
        twin = TwinService(session)
        conversation = twin.create_conversation(user)
        for text in messages:
            twin.chat(user, message=text, conversation_id=conversation.id)

    def test_too_little_data_produces_no_rules(self, session: Session, user: User):
        self._chat(session, user, ["hey there"])
        profile = BehaviourService(session).analyse(user)
        assert BehaviourService(session).rules(profile) == []

    def test_short_turns_produce_a_brevity_rule(self, session: Session, user: User):
        self._chat(session, user, ["yeah ok", "sure thing", "nah not really", "sounds good", "cool", "maybe later"])
        service = BehaviourService(session)
        rules = " ".join(service.rules(service.analyse(user))).lower()
        assert "short" in rules or "words" in rules

    def test_question_habit_is_detected(self, session: Session, user: User):
        self._chat(
            session,
            user,
            [
                "what do you think about this?",
                "why does that happen?",
                "how should I handle it?",
                "when is the best time?",
                "who else knows about it?",
                "where should we start?",
            ],
        )
        service = BehaviourService(session)
        profile = service.analyse(user)
        assert profile.question_ratio > 0.8
        assert any("ask" in rule.lower() for rule in service.rules(profile))

    def test_confidence_grows_with_evidence(self, session: Session, user: User):
        self._chat(session, user, [f"message number {index} about work" for index in range(8)])
        profile = BehaviourService(session).analyse(user)
        assert 0 < profile.confidence <= 1
        assert profile.turns_observed >= 8


class TestVoiceExemplars:
    def _sample(self, session: Session, user: User, text: str) -> None:
        session.add(
            WritingSample(user_id=user.id, label="s", content=text, word_count=len(text.split()))
        )
        session.flush()

    def test_no_samples_yields_nothing(self, session: Session, user: User):
        assert VoiceService(session).exemplars(user, query="anything") == []

    def test_exemplars_are_context_matched(self, session: Session, user: User):
        self._sample(
            session,
            user,
            "I spent the whole morning fighting the parser and got nowhere at all. "
            "The trek up Rajmachi in the monsoon is the best thing I know about. "
            "My sister called in the evening and it made everything feel smaller.",
        )
        picks = VoiceService(session).exemplars(user, query="debugging code all day", limit=1)
        assert picks
        assert "parser" in picks[0].text.lower()

    def test_exemplars_are_not_near_duplicates(self, session: Session, user: User):
        self._sample(
            session,
            user,
            "I went to the shop today and bought some things. "
            "I went to the shop today and bought some stuff. "
            "The weather has been genuinely miserable for a whole week now.",
        )
        picks = VoiceService(session).exemplars(user, query="shopping", limit=3)
        texts = [pick.text for pick in picks]
        assert len(texts) == len(set(texts))


class TestReplyCleaning:
    def test_strips_model_preamble(self):
        assert TwinService._clean_reply("Here's my response: hey, all good?", "Sam") == (
            "hey, all good?"
        )

    def test_strips_stage_directions(self):
        assert TwinService._clean_reply("*sighs* yeah that's rough", "Sam") == "yeah that's rough"

    def test_strips_inline_stage_directions(self):
        """Regression: llama3.2:1b emits them mid-sentence, not just line-start."""
        cleaned = TwinService._clean_reply(
            "it was limbo, you know? *pauses* anyway it passed *shrugs*", "Sam"
        )
        assert "*" not in cleaned
        assert "it was limbo" in cleaned
        assert "anyway it passed" in cleaned

    def test_keeps_genuine_markdown_emphasis(self):
        """The bounded pattern must not eat real emphasis."""
        assert "*really*" in TwinService._clean_reply("that was *really* good", "Sam")

    def test_strips_self_labelling(self):
        assert TwinService._clean_reply("Sam: I'm fine honestly", "Sam") == "I'm fine honestly"

    def test_strips_wrapping_quotes(self):
        assert TwinService._clean_reply('"just tired is all"', "Sam") == "just tired is all"

    def test_keeps_internal_quotes(self):
        text = 'she said "no" and left'
        assert TwinService._clean_reply(text, "Sam") == text

    def test_strips_leaked_prompt_scaffolding(self):
        """Regression: llama3.2:1b continued the prompt instead of answering it.

        It produced a real answer, then a fabricated 'SENTENCES I ACTUALLY
        WROTE' block with invented exemplars underneath. Everything from the
        first scaffolding marker is bleed, not reply.
        """
        raw = (
            "basically it's like a dictionary in python, but faster.\n\n"
            "sentences I ACTUALLY WROTE\n"
            '- style only: "everyone reaches for a vector db and i don\'t get it."'
        )
        cleaned = TwinService._clean_reply(raw, "Arjun")
        assert cleaned == "basically it's like a dictionary in python, but faster."
        assert "style only" not in cleaned.lower()

    def test_strips_inline_style_only_markers(self):
        raw = 'Circular imports happen when two modules import each other.\n- (style only) "python is full of them."'
        cleaned = TwinService._clean_reply(raw, "Arjun")
        assert cleaned.startswith("Circular imports happen")
        assert "(style only)" not in cleaned

    def test_strips_leaked_section_headings(self):
        raw = "yeah that tracks.\n\n## WHAT YOU REMEMBER\n- (semantic, 1y ago) I live in Pune."
        cleaned = TwinService._clean_reply(raw, "Arjun")
        assert cleaned == "yeah that tracks."

    def test_ordinary_replies_are_untouched(self):
        for text in (
            "yeah, that one's rough. what's the actual deadline?",
            "a hash map is an array of key-value pairs -- O(1) average lookup.",
        ):
            assert TwinService._clean_reply(text, "Arjun") == text

    def test_empty_output_becomes_a_recoverable_line(self):
        assert TwinService._clean_reply("   ", "Sam").startswith("…")
