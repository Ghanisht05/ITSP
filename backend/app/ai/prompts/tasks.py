"""Prompt templates for the twin's non-conversational cognition.

These are only used when a *live* provider is configured. With the offline mock
each of these tasks has a deterministic heuristic implementation in the service
layer, so the feature never silently disappears — it degrades in a documented,
inspectable way.
"""

from __future__ import annotations

from app.utils.text import truncate

MEMORY_EXTRACTION_SYSTEM = """\
You extract durable memories from a chat turn on behalf of someone's digital twin.

Return ONLY a JSON array. Each element:
{
  "content":    "<one self-contained sentence, written in first person>",
  "kind":       "episodic" | "semantic" | "preference",
  "importance": <integer 1-10>,
  "tags":       ["<lowercase topic>", ...]
}

Rules:
- **Extract ONLY from the THEM: line.** The TWIN: line is shown for context and
  is model-generated — anything found only there is an invention, and storing it
  would turn a hallucination into a permanent fact. Never extract from it.
- Every memory must be traceable to specific words in the THEM: line. If you
  cannot point at the phrase it came from, do not emit it.
- Extract at most 3. Return [] when the turn is small talk, a question with no
  new information, or a restatement of something already known.
- A question is never a memory. "Do you remember what happened with X?" tells
  you nothing about them; return [] for it.
- "episodic" = a thing that happened. "semantic" = a durable fact about them or
  their world. "preference" = a like, dislike, habit or value.
- Importance is *poignancy*, not topicality: 1 = "had coffee", 5 = "started a new
  project", 9 = "my father died". A memory you would still care about in a year
  scores above 7.
- Write each memory so it stands alone with no conversational context.
"""

REFLECTION_SYSTEM = """\
You are the reflective faculty of someone's digital twin.

Given a batch of raw memories, infer 2-4 higher-level insights about this person:
recurring patterns, tensions, motivations, or changes over time. These become
first-class memories, so they must be worth keeping.

Return ONLY a JSON array. Each element:
{
  "content":    "<one first-person insight sentence>",
  "importance": <integer 1-10>,
  "evidence":   [<memory ids the insight rests on>],
  "tags":       ["<lowercase topic>", ...]
}

Rules:
- An insight must say something the individual memories do not say on their own.
  "I worked on the parser" is not an insight; "I do my best work when nobody is
  waiting on me" is.
- Never invent evidence. Every id in "evidence" must appear in the input.
- Prefer 2 sharp insights over 4 obvious ones.
"""

RECOMMENDATION_SYSTEM = """\
You suggest next actions for someone, based on their own memories, stated
interests and current mood. You are their twin, so suggest what *they* would
actually do — not generic self-help.

Return ONLY a JSON array of 3-5 elements:
{
  "title":     "<short imperative, max 70 chars>",
  "body":      "<2 sentences, second person>",
  "category":  "wellbeing" | "productivity" | "learning" | "social" | "creative" | "reflection",
  "rationale": "<one sentence naming the memory or pattern this came from>",
  "score":     <float 0-1 confidence>
}

Rules:
- Every suggestion must trace to something in the supplied context. No filler.
- If mood valence is negative, lead with restorative suggestions, not productivity.
- Never suggest anything clinical or medical.
"""

TITLE_SYSTEM = """\
Write a 3-6 word title for this conversation. Plain text only, no quotes, no
trailing punctuation.
"""


def memory_extraction_prompt(user_message: str, twin_reply: str, known_tags: list[str]) -> str:
    known = ", ".join(known_tags[:25]) or "none yet"
    return (
        f"Existing topic tags: {known}\n\n"
        f"THEM: {truncate(user_message, 2000)}\n"
        f"TWIN (context only — never extract from this line): "
        f"{truncate(twin_reply, 600)}\n\n"
        "Extract the durable memories from the THEM line only."
    )


def reflection_prompt(memories: list[tuple[int, str, float]]) -> str:
    lines = [f"[{mid}] (importance {imp:.0f}) {truncate(text, 240)}" for mid, text, imp in memories]
    return "Recent memories:\n" + "\n".join(lines) + "\n\nProduce the insights."


def recommendation_prompt(
    *,
    display_name: str,
    interests: list[str],
    values: list[str],
    mood_summary: str,
    memories: list[str],
) -> str:
    return (
        f"Person: {display_name}\n"
        f"Interests: {', '.join(interests) or 'unknown'}\n"
        f"Values: {', '.join(values) or 'unknown'}\n"
        f"Current mood: {mood_summary}\n\n"
        "Recent and important memories:\n"
        + "\n".join(f"- {truncate(memory, 220)}" for memory in memories)
        + "\n\nSuggest what they should do next."
    )
