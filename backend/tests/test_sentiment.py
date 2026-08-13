"""Emotion analysis — the rule layer is the part worth testing."""

from __future__ import annotations

from app.ai.sentiment.analyzer import analyze_emotion
from app.models.enums import Emotion


def test_positive_text_reads_positive():
    reading = analyze_emotion("I'm so happy, today was absolutely wonderful!")
    assert reading.valence > 0.4
    assert reading.dominant_emotion == Emotion.JOY


def test_negative_text_reads_negative():
    reading = analyze_emotion("I feel completely hopeless and exhausted.")
    assert reading.valence < -0.3
    assert reading.dominant_emotion == Emotion.SADNESS


def test_negation_flips_valence():
    positive = analyze_emotion("I am happy about this")
    negated = analyze_emotion("I am not happy about this")
    assert positive.valence > 0
    assert negated.valence < positive.valence


class TestMorphology:
    """Inflected words must still reach the base-form lexicon.

    Regression: "I can't stop worrying about it" returned *no* affect at all —
    "worrying" was absent while "worry" was present, so the message read as
    emotionless rather than distressed.
    """

    def test_ing_forms_resolve(self):
        assert analyze_emotion("I keep worrying").dominant_emotion == Emotion.FEAR
        assert analyze_emotion("we were laughing").valence > 0

    def test_ed_forms_resolve(self):
        assert analyze_emotion("I was excited").valence > 0
        assert analyze_emotion("I felt hated").valence < 0

    def test_plural_and_adverb_forms_resolve(self):
        assert analyze_emotion("so many worries").valence < 0
        assert analyze_emotion("she smiled sadly").valence < 0

    def test_unknown_words_stay_unmatched(self):
        """A bad guess must cost nothing — only real entries are accepted."""
        reading = analyze_emotion("the flonking grindles were quibbling")
        assert reading.dominant_emotion == Emotion.NEUTRAL
        assert reading.matched_terms == []

    def test_stemming_does_not_corrupt_exact_matches(self):
        assert analyze_emotion("I am happy").valence > 0.4


def test_cant_stop_is_an_intensifier_not_a_negation():
    """Regression: "I can't stop worrying" scored as *positive*.

    The negation rule saw "can't" before "worrying" and flipped it, inverting
    the meaning of a very common way of describing distress.
    """
    reading = analyze_emotion("I can't stop worrying about it")
    assert reading.valence < 0
    assert reading.dominant_emotion == Emotion.FEAR


def test_couldnt_help_keeps_its_polarity():
    assert analyze_emotion("I couldn't help laughing").valence > 0


def test_genuine_negation_still_flips():
    """The idiom fix must not disable negation generally."""
    assert analyze_emotion("I am not worried at all").valence >= analyze_emotion(
        "I am worried"
    ).valence


def test_intensifier_increases_magnitude():
    plain = analyze_emotion("I am sad")
    intense = analyze_emotion("I am extremely sad")
    assert abs(intense.valence) > abs(plain.valence)


def test_downtoner_reduces_magnitude():
    plain = analyze_emotion("I am angry")
    softened = analyze_emotion("I am slightly angry")
    assert abs(softened.valence) < abs(plain.valence)


def test_contrastive_clause_weights_the_second_half():
    """'Exhausted but it worked' is a positive message, not a negative one."""
    reading = analyze_emotion("I'm exhausted but the demo worked and I'm thrilled")
    assert reading.valence > 0


def test_shouting_raises_arousal():
    quiet = analyze_emotion("i am angry about this")
    loud = analyze_emotion("I AM ANGRY ABOUT THIS")
    assert loud.arousal >= quiet.arousal


def test_emoji_carry_affect():
    reading = analyze_emotion("well that happened 😭")
    assert reading.valence < 0
    assert reading.dominant_emotion == Emotion.SADNESS


def test_neutral_text_stays_neutral():
    reading = analyze_emotion("The meeting is scheduled for the third floor at four.")
    assert reading.dominant_emotion == Emotion.NEUTRAL
    assert abs(reading.valence) < 0.35


def test_empty_text_is_safe():
    reading = analyze_emotion("")
    assert reading.dominant_emotion == Emotion.NEUTRAL
    assert reading.valence == 0.0


def test_fear_is_distinguished_from_sadness():
    assert analyze_emotion("I'm anxious about the deadline").dominant_emotion == Emotion.FEAR
    assert analyze_emotion("I miss home and feel lonely").dominant_emotion in {
        Emotion.SADNESS,
        Emotion.LOVE,
    }
