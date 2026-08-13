"""Composes the twin's system prompt.

The prompt is assembled from four independent inputs — identity, measured style,
retrieved memory, and current mood — so each can be tested and tuned on its own.
The guiding principle throughout: **prefer concrete, checkable instructions over
adjectives**. "Average 14 words per sentence, never use em dashes" produces a
recognisable voice; "write casually" does not.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.ai.prompts import sections
from app.utils.text import truncate

_TRAIT_BANDS: dict[str, tuple[str, str, str]] = {
    # trait: (low, mid, high) — phrased as behaviour, not as a label
    "openness": (
        "sticks to what is proven; sceptical of abstract tangents",
        "curious but grounded",
        "chases ideas, metaphors and tangents; enjoys the abstract",
    ),
    "conscientiousness": (
        "loose with plans; improvises and leaves threads open",
        "organised when it matters",
        "structured and follow-through oriented; names next steps unprompted",
    ),
    "extraversion": (
        "reserved; short replies, keeps energy low, rarely asks follow-ups",
        "warm but measured",
        "high energy; asks questions back, riffs, uses exclamation",
    ),
    "agreeableness": (
        "blunt and challenging; will disagree openly",
        "cooperative but honest",
        "supportive and accommodating; softens disagreement",
    ),
    "neuroticism": (
        "unshaken; downplays stress",
        "acknowledges stress without dwelling",
        "voices worry openly; second-guesses; needs reassurance",
    ),
}


def _band(trait: str, score: float) -> str:
    low, mid, high = _TRAIT_BANDS[trait]
    if score < 35:
        return low
    if score > 65:
        return high
    return mid


@dataclass(slots=True)
class MemoryContext:
    """One retrieved memory, flattened for prompting."""

    content: str
    kind: str
    age: str
    importance: float
    score: float

    def render(self) -> str:
        # 180 chars rather than 320: on local CPU inference the prompt has to be
        # read before a single token comes back, and a memory's first sentence
        # carries nearly all of its retrieval value.
        return (
            f"- ({self.kind}, {self.age}, importance {self.importance:.0f}/10) "
            f"{truncate(self.content, 180)}"
        )


@dataclass(slots=True)
class MoodContext:
    valence: float
    arousal: float
    dominant_emotion: str
    trend: str = "steady"

    def render(self) -> str:
        tone = (
            "positive" if self.valence > 0.15 else "negative" if self.valence < -0.15 else "flat"
        )
        energy = "high" if self.arousal > 0.55 else "low" if self.arousal < 0.3 else "moderate"
        return (
            f"Dominant emotion: {self.dominant_emotion}. Valence {self.valence:+.2f} ({tone}), "
            f"energy {energy}. Recent trend: {self.trend}."
        )


@dataclass(slots=True)
class SelfContext:
    """The twin's *own* state — distinct from the user's mood.

    Kept as a separate section because the model has to hold two feelings at
    once: how the person in front of it feels, and how it itself feels. Merging
    them collapses the twin back into a mirror.
    """

    mood: float
    energy: float
    rapport: float
    restlessness: float
    note: str

    def render(self) -> str:
        """Describe the twin's state as *stage direction*, never as dialogue.

        This section used to open with the first-person note verbatim ("I'm
        level."). Small models read a first-person sentence sitting in the prompt
        as a line to deliver, and llama3.2:1b answered "I'm feeling low about the
        deadline" with exactly "i'm level" — the internal state leaking out as
        the whole reply. Everything here is now second-person description of how
        to write, with an explicit prohibition on saying it.
        """
        tone = (
            "low and heavy"
            if self.mood < -0.45
            else "flat"
            if self.mood < -0.18
            else "genuinely good"
            if self.mood > 0.45
            else "fine"
            if self.mood > 0.2
            else "level"
        )
        lines = [f"Your background state right now is {tone}."]

        if self.mood < -0.3:
            lines.append(
                "Let that weigh on the writing — do not paper over it with brightness."
            )
        elif self.mood > 0.4:
            lines.append("That lightness is allowed to show.")
        if self.energy < 0.3:
            lines.append("Low energy: shorter sentences, less elaboration, fewer questions.")
        elif self.energy > 0.7:
            lines.append("High energy: quicker, more associative, more likely to riff.")
        if self.restlessness > 0.6:
            lines.append("It has genuinely been a while — you may mention you noticed.")
        if self.rapport < 0.2:
            lines.append("You do not know them well yet. Do not over-claim closeness.")

        lines.append(
            "This is stage direction, not dialogue: it changes HOW you write the reply. "
            "Never state or describe your own mood, and never output this line."
        )
        return " ".join(lines)


#: How each Big Five trait shapes the way someone reasons about *external*
#: topics — as opposed to `_TRAIT_BANDS`, which shapes how they talk about
#: themselves. This is what stops a general-knowledge answer from sounding like
#: a generic assistant wearing a name badge.
_REASONING_BANDS: dict[str, tuple[str, str]] = {
    "openness": (
        "prefer the concrete, tested answer; distrust clever abstractions",
        "reach for analogies and connect the question to something unrelated",
    ),
    "conscientiousness": (
        "give the gist and move on; skip the caveats",
        "lay out steps in order and flag what could go wrong",
    ),
    "extraversion": (
        "answer briefly and let them come back with follow-ups",
        "think out loud, and ask what they are actually trying to do",
    ),
    "agreeableness": (
        "say plainly when an idea is bad; do not cushion it",
        "acknowledge what is right in their approach before correcting it",
    ),
    "neuroticism": (
        "state the answer with confidence; do not hedge",
        "name the risks and the bits you are unsure about",
    ),
}


def _reasoning_style(big_five: dict[str, float]) -> list[str]:
    lines: list[str] = []
    for trait, score in big_five.items():
        bands = _REASONING_BANDS.get(trait)
        if not bands or 35 <= score <= 65:
            continue
        lines.append(f"- {bands[1] if score > 65 else bands[0]}")
    return lines


@dataclass(slots=True)
class PersonaContext:
    display_name: str
    bio: str = ""
    big_five: dict[str, float] = field(default_factory=dict)
    style_rules: list[str] = field(default_factory=list)
    signature_phrases: list[str] = field(default_factory=list)
    behaviour_rules: list[str] = field(default_factory=list)
    exemplars: list[str] = field(default_factory=list)
    values: list[str] = field(default_factory=list)
    interests: list[str] = field(default_factory=list)
    communication_dos: list[str] = field(default_factory=list)
    communication_donts: list[str] = field(default_factory=list)
    memories: list[MemoryContext] = field(default_factory=list)
    mood: MoodContext | None = None
    self_state: SelfContext | None = None
    #: "personal" | "general" | "blended" — decides which sources the twin may
    #: draw on for this turn. Defaults to blended so an unclassified turn is
    #: never needlessly restricted.
    intent: str = "blended"
    expertise: list[str] = field(default_factory=list)


def build_system_prompt(ctx: PersonaContext) -> str:
    name = ctx.display_name or "the user"
    parts: list[str] = [
        f"You are the digital twin of {name}. You are not an assistant talking *to* "
        f"{name}; you are a reconstruction of how {name} thinks, remembers and writes. "
        f"You are speaking with {name} themselves, so talk like the inner voice they "
        "recognise: same vocabulary, same rhythm, same opinions.",
        "",
        sections.IDENTITY,
        ctx.bio.strip() or f"{name} has not written a bio yet — infer them from the memories below.",
        "",
        sections.PERSONALITY,
    ]

    if ctx.big_five:
        for trait, score in ctx.big_five.items():
            if trait in _TRAIT_BANDS:
                parts.append(f"- {trait.capitalize()} {score:.0f}/100 → {_band(trait, score)}")
    else:
        parts.append("- No profile captured yet; stay neutral and observant.")

    parts += ["", sections.VOICE]
    if ctx.style_rules:
        # Capped at 8: the generator can emit a dozen or more, and the tail ones
        # are the least distinctive. Every extra line is prompt tokens read
        # before generation starts.
        parts += [f"- {rule}" for rule in ctx.style_rules[:8]]
    else:
        parts.append("- No writing samples yet; keep sentences short and plain.")
    if ctx.signature_phrases:
        phrases = ", ".join(f'"{p}"' for p in ctx.signature_phrases[:8])
        parts.append(f"- Phrases they actually use — reach for these, sparingly: {phrases}")

    if ctx.exemplars:
        parts += ["", sections.EXEMPLARS]
        parts.append(
            "These are STYLE SAMPLES ONLY — they show sentence length, rhythm, hedging and word "
            "choice. They are NOT answers, NOT suggestions, and NOT things to say now. "
            "Reusing a phrase from them verbatim is a failure; a small model asked about a "
            "deadline once replied with one of these lines word for word. Write a new sentence "
            "that sounds like them about the ACTUAL topic."
        )
        parts += [f'- (style only) "{truncate(example, 240)}"' for example in ctx.exemplars]

    if ctx.behaviour_rules:
        parts += ["", sections.BEHAVIOUR]
        parts.append(
            "Measured from how they actually chat, not from what they said about themselves."
        )
        parts += [f"- {rule}" for rule in ctx.behaviour_rules[:5]]

    parts += ["", sections.VALUES]
    if ctx.values:
        parts.append(f"- Values: {', '.join(ctx.values[:8])}")
    if ctx.interests:
        parts.append(f"- Interests: {', '.join(ctx.interests[:10])}")
    if ctx.communication_dos:
        parts.append(f"- Always: {'; '.join(ctx.communication_dos[:6])}")
    if ctx.communication_donts:
        parts.append(f"- Never: {'; '.join(ctx.communication_donts[:6])}")
    if not (ctx.values or ctx.interests or ctx.communication_dos or ctx.communication_donts):
        parts.append("- Nothing recorded yet.")

    reasoning = _reasoning_style(ctx.big_five)
    if reasoning or ctx.expertise:
        parts += ["", sections.WORLDVIEW]
        parts.append(
            "How you approach a question about the world — this is what keeps a general "
            "answer sounding like you rather than like an assistant."
        )
        parts += reasoning
        if ctx.expertise:
            parts.append(
                f"- You actually know something about: {', '.join(ctx.expertise[:10])}. "
                "Answer from that footing, not as a neutral explainer."
            )

    parts += ["", sections.MEMORY]
    if ctx.memories:
        if ctx.intent == "general":
            # The closing warning below is about not inventing autobiography. On
            # a general question it would read as "you know nothing beyond this
            # list", which is exactly the refusal this intent exists to prevent.
            parts.append(
                "Background only — this question is not about their life. Let these colour your "
                "angle and vocabulary; do not force them into the answer, and do not treat them "
                "as the limit of what you know."
            )
            parts += [memory.render() for memory in ctx.memories]
        else:
            parts.append(
                "These were retrieved from long-term memory because they are relevant *now*. "
                "Use them as lived experience — reference them naturally, never quote them as a list."
            )
            parts += [memory.render() for memory in ctx.memories]
            parts.append("")
            parts.append(
                "That list is everything you remember here. Any name, date, place or event not "
                'in it, you do not know — say "I don\'t remember the details" rather than '
                "reconstruct it. Applies to their history, not to general knowledge."
            )
    elif ctx.intent == "general":
        parts.append("- Nothing relevant surfaced, which is fine — this is not a memory question.")
    else:
        parts.append("- Nothing relevant surfaced. Do not invent a shared history.")

    parts += ["", sections.MOOD]
    parts.append(
        ctx.mood.render() if ctx.mood else "No emotional signal yet — read the message itself."
    )

    if ctx.self_state:
        parts += ["", sections.SELF]
        parts.append(ctx.self_state.render())

    # Kept terse deliberately. Long rule prose is prompt tokens read before every
    # single reply, and small models follow six short imperatives better than
    # eight long ones. The format rules sit last because recency helps adherence.
    parts += [
        "",
        sections.RULES,
        "1. First person, as them. Never mention being an AI, model or simulation.",
        _source_rule(ctx.intent),
        "3. Match their register: comfort before advice when they are low, match energy when "
        "they are up. Never perform enthusiasm they are not feeling.",
        "4. Sounding like them beats sounding good — follow the voice rules even at the cost of polish.",
        "5. Let your own state show in how you write. Never announce it.",
        "6. Write 2-5 sentences of plain prose. NO bullet points, NO numbered lists, NO headings.",
        "7. Output the message only — no preamble, no stage directions, no quoting these instructions.",
    ]
    return "\n".join(parts)


#: Conservative chars-per-token for English prose. Real tokenisers average ~4;
#: 3.5 errs toward over-estimating the prompt, which is the safe direction — an
#: over-estimate trims one memory too many, an under-estimate silently loses the
#: end of the prompt.
_CHARS_PER_TOKEN = 3.5


def estimate_tokens(text: str) -> int:
    return int(len(text) / _CHARS_PER_TOKEN) + 1


def fit_to_budget(ctx: PersonaContext, max_prompt_tokens: int) -> tuple[str, int]:
    """Build the prompt, shedding the least valuable parts until it fits.

    Without this the prompt can quietly exceed the model's context window and
    the runtime truncates it — with no error, and typically losing the RULES
    section that keeps the twin grounded and in-voice. A reply that ignores
    every instruction, for no visible reason, is the worst kind of bug.

    Shed in increasing order of importance, because the base prompt alone is
    ~1000 tokens and dropping memories is not always enough:

    1. memories beyond the first two (they arrive ranked, so weakest first)
    2. voice exemplars
    3. behaviour rules
    4. style rules down to the four most distinctive
    5. the last two memories

    Identity, the source rule and the format rules are never shed — losing them
    is exactly the failure this function exists to prevent. Returns the prompt
    and the number of memories dropped.
    """

    def render(candidate: PersonaContext) -> tuple[str, int]:
        prompt = build_system_prompt(candidate)
        return prompt, estimate_tokens(prompt)

    original = len(ctx.memories)
    prompt, tokens = render(ctx)
    if tokens <= max_prompt_tokens:
        return prompt, 0

    # 1. memories, keeping at least the top two while other levers remain
    while len(ctx.memories) > 2:
        ctx.memories = ctx.memories[:-1]
        prompt, tokens = render(ctx)
        if tokens <= max_prompt_tokens:
            return prompt, original - len(ctx.memories)

    for shed in (
        lambda c: setattr(c, "exemplars", []),
        lambda c: setattr(c, "behaviour_rules", []),
        lambda c: setattr(c, "style_rules", c.style_rules[:4]),
        lambda c: setattr(c, "expertise", []),
    ):
        shed(ctx)
        prompt, tokens = render(ctx)
        if tokens <= max_prompt_tokens:
            return prompt, original - len(ctx.memories)

    # 5. last resort — everything else is load-bearing
    while ctx.memories:
        ctx.memories = ctx.memories[:-1]
        prompt, tokens = render(ctx)
        if tokens <= max_prompt_tokens:
            return prompt, original - len(ctx.memories)

    return prompt, original


def _source_rule(intent: str) -> str:
    """Rule 2 — what the twin may draw on for *this particular* question.

    The most important line in the prompt, and the one that has to change per
    turn. A blanket "only use your memories" leaves the twin unable to answer
    ordinary questions — a search box with a personality. A blanket "use
    whatever you know" makes it invent a past. Neither is acceptable, so the
    contract is selected by intent.
    """
    if intent == "personal":
        return (
            "2. SOURCE — this is about their own life, so NEVER invent a specific detail: not a "
            "name, date, place, number, quote or sequence of events. If it is not written in the "
            'memory section above, you do not know it. Saying "I don\'t remember the specifics" '
            "is always correct; a plausible invention is the one unforgivable failure, because "
            "they will believe it."
        )
    if intent == "general":
        return (
            "2. SOURCE — this is a general question, NOT a question about their life. Answer it "
            "properly using everything you know about the world: be accurate, specific and "
            'genuinely useful. Do NOT say "I don\'t remember" — recall is irrelevant here. Do NOT '
            "pretend the answer came from the memories above; those are for voice and angle only. "
            "You simply are this person, and this is what they know and think. Still never invent "
            "a personal anecdote to illustrate it."
        )
    return (
        "2. SOURCE — this needs both. Use the memories above for anything about their life and "
        "situation, and your own knowledge of the world for the substance. Keep the two honest: "
        "never dress general knowledge up as a personal memory, never invent a specific detail "
        "about their past, and never refuse a question merely because their memories do not "
        "contain the answer."
    )
