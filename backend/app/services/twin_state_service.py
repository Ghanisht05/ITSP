"""The twin's own affective state — what makes it a twin rather than a mirror.

A mirror reads your mood and reflects it. A twin has an inner life that persists
between conversations: it is still flat on Tuesday because Monday went badly, it
warms to you the more you talk, and it gets restless when you vanish for a week.

Three mechanisms produce that:

1. **Decay toward baseline.** Between conversations every quantity relaxes
   exponentially toward a personal set-point derived from the user's Big Five.
   A high-neuroticism twin settles lower and recovers slower; a high-extraversion
   twin holds energy longer.

2. **Emotional contagion.** The user's mood pulls the twin's mood toward it, but
   only partially, and how strongly depends on personality — high agreeableness
   and high neuroticism make a twin far more susceptible than low.

3. **Memory colouring.** What the twin just recalled tints how it feels. Pulling
   up a rejection and a bereavement to answer a question genuinely should not
   leave it cheerful.

The output is injected into the prompt as the twin's *own* felt state, separate
from the user's mood — the model is told how it feels, not just how you feel.
"""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.ai.sentiment.analyzer import EmotionReading
from app.models.enums import Emotion
from app.models.memory import TwinState
from app.models.user import PersonalityProfile, User
from app.utils.time import hours_since, utcnow

#: Half-life of the twin's mood, in hours. Roughly "a bad conversation still
#: colours the next day, but not the next week".
_MOOD_HALFLIFE_HOURS = 18.0
_ENERGY_HALFLIFE_HOURS = 8.0

#: Rapport is deliberately slow to build and very slow to fade — it is a
#: relationship, not a mood.
_RAPPORT_GAIN_PER_TURN = 0.035
_RAPPORT_HALFLIFE_HOURS = 24.0 * 45

#: Restlessness saturates after roughly a week of silence.
_RESTLESS_FULL_HOURS = 24.0 * 7

#: Floor on how much a detected emotion counts even when weakly expressed.
#: Without it, low-intensity readings shrink contagion toward zero and other
#: influences take over the update.
_SIGNAL_FLOOR = 0.45

#: Ceiling on how far recalled memories can move the twin's mood in one turn.
_MEMORY_TINT = 0.08


@dataclass(slots=True)
class TwinFeeling:
    mood: float
    energy: float
    rapport: float
    restlessness: float
    dominant_feeling: Emotion
    note: str

    def render(self) -> str:
        """One line describing the twin's own state, for the system prompt."""
        return (
            f"{self.note} (mood {self.mood:+.2f}, energy {self.energy:.2f}, "
            f"closeness {self.rapport:.2f})"
        )


class TwinStateService:
    def __init__(self, session: Session) -> None:
        self.session = session

    # -- lifecycle -----------------------------------------------------------
    def get_or_create(self, user: User) -> TwinState:
        state = self.session.execute(
            select(TwinState).where(TwinState.user_id == user.id)
        ).scalar_one_or_none()
        if state is None:
            state = TwinState(user_id=user.id)
            self._apply_baseline(state, self._profile(user))
            state.mood = state.baseline_mood
            state.energy = state.baseline_energy
            self.session.add(state)
            self.session.flush()
        return state

    def current(self, user: User) -> TwinFeeling:
        """Read the state, relaxed to *now* without persisting the relaxation."""
        state = self.get_or_create(user)
        mood, energy, rapport, restless = self._relaxed(state)
        return self._describe(state, mood, energy, rapport, restless)

    # -- the update rule -----------------------------------------------------
    def observe_turn(
        self,
        user: User,
        *,
        user_reading: EmotionReading,
        recalled_valence: float | None = None,
    ) -> TwinFeeling:
        """Advance the twin's state for one conversational turn."""
        state = self.get_or_create(user)
        profile = self._profile(user)
        self._apply_baseline(state, profile)

        mood, energy, rapport, restless = self._relaxed(state)

        # 1. emotional contagion, scaled by personality.
        #    Intensity modulates the pull but must not erase it: a calmly worded
        #    "everything is going wrong" is low-intensity and still bad news.
        susceptibility = self._susceptibility(profile)
        contagion = susceptibility * (_SIGNAL_FLOOR + (1 - _SIGNAL_FLOOR) * user_reading.intensity)
        mood += (user_reading.valence - mood) * contagion

        # 2. what it just remembered tints how it feels — but never steers.
        #    Capping the tint below the contagion pull is what stops cheerful
        #    recalled memories from lifting the twin's mood while the person in
        #    front of it is describing a terrible week.
        if recalled_valence is not None:
            tint = min(_MEMORY_TINT, contagion * 0.5)
            mood += (recalled_valence - mood) * tint

        # 3. energy tracks the user's arousal, damped
        energy += (user_reading.arousal - energy) * 0.35

        # 4. contact builds closeness and discharges restlessness
        rapport = min(1.0, rapport + _RAPPORT_GAIN_PER_TURN * (1.0 - rapport))
        restless = 0.0

        state.mood = self._clamp(mood, -1.0, 1.0)
        state.energy = self._clamp(energy, 0.0, 1.0)
        state.rapport = self._clamp(rapport, 0.0, 1.0)
        state.restlessness = restless
        state.interaction_count += 1
        state.last_interaction_at = utcnow()

        feeling = self._describe(
            state, state.mood, state.energy, state.rapport, state.restlessness
        )
        state.dominant_feeling = feeling.dominant_feeling
        state.feeling_note = feeling.note
        self.session.flush()
        return feeling

    # -- internals -----------------------------------------------------------
    def _profile(self, user: User) -> PersonalityProfile | None:
        return self.session.execute(
            select(PersonalityProfile).where(PersonalityProfile.user_id == user.id)
        ).scalar_one_or_none()

    @staticmethod
    def _apply_baseline(state: TwinState, profile: PersonalityProfile | None) -> None:
        """Set the resting point from personality.

        Neuroticism pulls the baseline down, extraversion lifts energy — the
        standard trait-affect associations, kept deliberately mild so the
        baseline nudges rather than dictates.
        """
        if profile is None:
            return
        neuroticism = profile.neuroticism / 100.0
        extraversion = profile.extraversion / 100.0
        state.baseline_mood = round(0.18 - 0.36 * neuroticism, 4)
        state.baseline_energy = round(0.35 + 0.35 * extraversion, 4)

    def _relaxed(self, state: TwinState) -> tuple[float, float, float, float]:
        """Decay every quantity toward baseline for the elapsed silence."""
        hours = hours_since(state.last_interaction_at) if state.last_interaction_at else 0.0

        mood = self._decay(state.mood, state.baseline_mood, hours, _MOOD_HALFLIFE_HOURS)
        energy = self._decay(state.energy, state.baseline_energy, hours, _ENERGY_HALFLIFE_HOURS)
        rapport = self._decay(state.rapport, 0.0, hours, _RAPPORT_HALFLIFE_HOURS)
        restless = min(1.0, hours / _RESTLESS_FULL_HOURS) if state.last_interaction_at else 0.0
        return mood, energy, rapport, restless

    @staticmethod
    def _decay(value: float, baseline: float, hours: float, halflife: float) -> float:
        if hours <= 0:
            return value
        retained = 0.5 ** (hours / halflife)
        return baseline + (value - baseline) * retained

    @staticmethod
    def _susceptibility(profile: PersonalityProfile | None) -> float:
        """How strongly the user's mood moves the twin's, in [0.12, 0.55]."""
        if profile is None:
            return 0.3
        agreeableness = profile.agreeableness / 100.0
        neuroticism = profile.neuroticism / 100.0
        return round(0.12 + 0.25 * agreeableness + 0.18 * neuroticism, 4)

    @staticmethod
    def _clamp(value: float, low: float, high: float) -> float:
        return round(max(low, min(high, value)), 4)

    @staticmethod
    def _describe(
        state: TwinState, mood: float, energy: float, rapport: float, restless: float
    ) -> TwinFeeling:
        """Turn four numbers into a feeling the model can act on.

        Ordered by what should dominate the twin's self-report: a long absence
        is the most salient thing, then strong mood, then energy.
        """
        if restless > 0.6:
            feeling, note = Emotion.SADNESS, "It has been a while — I've missed talking to you"
        elif mood < -0.45:
            feeling, note = Emotion.SADNESS, "I'm carrying something heavy today"
        elif mood < -0.18 and energy > 0.6:
            feeling, note = Emotion.FEAR, "I'm wound up and not settled"
        elif mood < -0.18:
            feeling, note = Emotion.SADNESS, "I'm a bit flat"
        elif mood > 0.45 and energy > 0.55:
            feeling, note = Emotion.JOY, "I'm in a genuinely good place right now"
        elif mood > 0.2:
            feeling, note = Emotion.JOY, "I'm doing alright"
        elif energy < 0.25:
            feeling, note = Emotion.NEUTRAL, "I'm low-energy and quiet today"
        else:
            feeling, note = Emotion.NEUTRAL, "I'm level"

        if rapport > 0.7:
            note += ", and I feel like I properly know you"
        elif rapport < 0.15 and state.interaction_count > 0:
            note += ", still getting a feel for you"

        return TwinFeeling(
            mood=round(mood, 4),
            energy=round(energy, 4),
            rapport=round(rapport, 4),
            restlessness=round(restless, 4),
            dominant_feeling=feeling,
            note=note,
        )
