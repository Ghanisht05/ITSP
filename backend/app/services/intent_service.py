"""Classifies what a turn is *asking for*, so the twin can answer it properly.

Without this the twin is memory-locked. The persona prompt tells it to ground
every claim in retrieved memories and to say "I don't remember" otherwise —
which is exactly right for "what happened with the internship?" and exactly
wrong for "how do I fix a circular import?". A twin that can only recite its own
history is a search box with a personality, not a person.

Three intents, because they need three different contracts with the model:

``PERSONAL``  About the user's own life, history, feelings or preferences.
              Memory is the only legitimate source. Inventing is the cardinal sin.

``GENERAL``   About the world — facts, how-to, explanations, opinions on external
              things. The model's own knowledge is the source, and refusing to
              use it is the failure. Memory only tints the *angle*.

``BLENDED``   Advice or judgement about the user's situation. Needs both: their
              history for the specifics, world knowledge for the substance.

Classification is heuristic and runs in microseconds. An LLM call per turn would
double latency on local hardware to decide something a dozen regexes get right.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum


class Intent(StrEnum):
    PERSONAL = "personal"
    GENERAL = "general"
    BLENDED = "blended"


#: Asking the twin to recall the user's own history.
_RECALL_RE = re.compile(
    r"\b(do you remember|remember when|what did i|when did i|where did i|who did i|"
    r"did i ever|have i ever|what happened (with|to)|tell me about my|"
    r"how did i|why did i|what was my|who is my|what's my|what is my)\b",
    re.IGNORECASE,
)

#: Asking about the twin/user themselves — their preferences, feelings, traits.
_SELF_RE = re.compile(
    r"\b(how (are|do|r) (you|u) (feel|feeling|doing|holding up)|how you doing|"
    r"what do you (enjoy|like|think about your)|"
    r"how am i|how do i seem|what am i like|am i |my (sister|brother|mum|mom|dad|"
    r"father|mother|family|friend|job|course|project|thesis|degree|week|day))\b",
    re.IGNORECASE,
)

#: Requests for world knowledge or instruction.
_GENERAL_RE = re.compile(
    # `what\s+(\w+\s+)?is` so an adverb does not break it: people write
    # "what actually is a hash map" and "what exactly are coroutines".
    r"\b(what\s+(?:\w+\s+)?(?:is|are)\b(?!\s+(?:my|i)\b)|"
    r"what's the (difference|best|point|meaning)|who was|who is (?!my)|"
    r"how (do|does|can|would) (i|you|we|one) (?!feel|seem)|how to|explain|define|"
    r"why (is|are|does|do) (?!i )|when (was|did) the|where is (?!my)|"
    r"give me|show me|write (me )?a|help me (write|build|fix|debug|understand)|"
    r"what would happen|is it (true|possible|better)|which (is|one)|"
    r"can you (explain|write|help|suggest|recommend|summarise|summarize))\b",
    re.IGNORECASE,
)

#: Technical / factual vocabulary that signals an external topic.
_TOPIC_RE = re.compile(
    r"\b(python|javascript|java|sql|api|algorithm|function|error|bug|code|library|"
    r"framework|database|server|recipe|history|science|physics|maths|math|equation|"
    r"country|capital|language|grammar|meaning|definition|formula|theory|law|"
    r"election|economy|market|stock|weather|movie|film|book|author)\b",
    re.IGNORECASE,
)

#: Seeking judgement on the user's own situation — needs memory *and* knowledge.
#: Bare "would you" is deliberately absent: "when would you reach for a hash map?"
#: is a general question, not a request for advice about their life. Only the
#: full advice-seeking forms count.
_ADVICE_RE = re.compile(
    r"\b(should i|what should i|do you think i|any advice|what would you do|"
    r"how should i|help me decide|is it worth|am i (right|wrong)|what do i do|"
    r"would you (quit|stay|take|accept|tell|talk|go|do it))\b",
    re.IGNORECASE,
)

_FIRST_PERSON_RE = re.compile(r"\b(i|i'm|im|my|me|mine|myself|we|our)\b", re.IGNORECASE)

#: First person that actually refers to the user's *life*, as opposed to the
#: idiomatic "I" in a how-to question. "how do I reverse a linked list" contains
#: "I" but is not about them at all; treating any pronoun as personal made every
#: technical question blended and starved it of world knowledge.
#: Bare "me" is deliberately excluded: "help me debug this query" and "show me
#: an example" are request idioms, not references to the user's life.
_PERSONAL_REF_RE = re.compile(
    r"\b(my\s+\w+|i\s+(did|was|were|have|had|has|feel|felt|am|got|went|keep|kept|"
    r"used to|always|never|really|just)|i'm|im\s+\w+)",
    re.IGNORECASE,
)


@dataclass(slots=True)
class IntentResult:
    intent: Intent
    confidence: float
    reason: str

    @property
    def memory_budget(self) -> int:
        """How many memories to retrieve for this kind of question.

        Retrieved memories are prompt tokens the model must read before it can
        answer, and on local hardware that is the dominant cost. A general
        question does not need eight autobiographical facts to answer well — it
        needs two or three for voice and angle.
        """
        return {Intent.PERSONAL: 8, Intent.BLENDED: 6, Intent.GENERAL: 3}[self.intent]


class IntentClassifier:
    """Stateless; safe to share."""

    def classify(self, message: str) -> IntentResult:
        text = message.strip()
        if not text:
            return IntentResult(Intent.PERSONAL, 0.3, "empty message")

        recall = bool(_RECALL_RE.search(text))
        selfish = bool(_SELF_RE.search(text))
        general = bool(_GENERAL_RE.search(text))
        topical = bool(_TOPIC_RE.search(text))
        advice = bool(_ADVICE_RE.search(text))
        first_person = bool(_FIRST_PERSON_RE.search(text))
        personal_ref = bool(_PERSONAL_REF_RE.search(text))

        # Explicit recall wins outright — "do you remember X" is never a request
        # for world knowledge, whatever else the sentence contains.
        if recall:
            return IntentResult(Intent.PERSONAL, 0.95, "explicit recall request")

        # Advice about their own situation needs both sources.
        if advice:
            return IntentResult(Intent.BLENDED, 0.85, "seeking advice on their situation")

        # Asking about them directly outranks an incidental topic word.
        if selfish:
            return IntentResult(Intent.PERSONAL, 0.8, "asking about them")

        # A knowledge request that genuinely references their life is blended —
        # but only for real references ("my supervisor"), not the idiomatic "I"
        # in "how do I reverse a list".
        if general and personal_ref:
            return IntentResult(Intent.BLENDED, 0.7, "knowledge request touching their life")

        if general or topical:
            return IntentResult(Intent.GENERAL, 0.85 if general else 0.65, "world-knowledge request")

        # Statements about their day are personal; the twin should respond from
        # history, not lecture.
        if first_person:
            return IntentResult(Intent.PERSONAL, 0.6, "first-person statement")

        return IntentResult(Intent.BLENDED, 0.4, "unclassified — allow both sources")


_classifier = IntentClassifier()


def classify(message: str) -> IntentResult:
    return _classifier.classify(message)
