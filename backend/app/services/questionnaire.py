"""A 25-item Big Five inventory (5 items per trait, IPIP-style).

Half the items are reverse-scored, which is what stops a user from producing a
flat profile by agreeing with everything. Answers are 1-5 Likert; a trait score
is the mean of its (possibly reversed) items rescaled to 0-100.
"""

from __future__ import annotations

from dataclasses import dataclass

LIKERT_SCALE: list[tuple[int, str]] = [
    (1, "Strongly disagree"),
    (2, "Disagree"),
    (3, "Neutral"),
    (4, "Agree"),
    (5, "Strongly agree"),
]

TRAITS: tuple[str, ...] = (
    "openness",
    "conscientiousness",
    "extraversion",
    "agreeableness",
    "neuroticism",
)


@dataclass(frozen=True, slots=True)
class Item:
    id: str
    trait: str
    text: str
    reverse_scored: bool = False


ITEMS: tuple[Item, ...] = (
    # -- openness ------------------------------------------------------------
    Item("o1", "openness", "I enjoy ideas and conversations that have no practical use."),
    Item("o2", "openness", "I notice patterns and connections other people miss."),
    Item("o3", "openness", "I would rather stick to what already works than experiment.", True),
    Item("o4", "openness", "Art, music or writing genuinely moves me."),
    Item("o5", "openness", "Abstract or philosophical topics bore me.", True),
    # -- conscientiousness ---------------------------------------------------
    Item("c1", "conscientiousness", "I finish what I start, even when it stops being interesting."),
    Item("c2", "conscientiousness", "My space and my files are organised."),
    Item("c3", "conscientiousness", "I often leave things until the last minute.", True),
    Item("c4", "conscientiousness", "I plan ahead rather than improvise."),
    Item("c5", "conscientiousness", "I lose track of details.", True),
    # -- extraversion --------------------------------------------------------
    Item("e1", "extraversion", "Being around people energises me."),
    Item("e2", "extraversion", "I start conversations with strangers easily."),
    Item("e3", "extraversion", "I need a lot of quiet time alone to recharge.", True),
    Item("e4", "extraversion", "I am comfortable being the centre of attention."),
    Item("e5", "extraversion", "I stay quiet in group settings.", True),
    # -- agreeableness -------------------------------------------------------
    Item("a1", "agreeableness", "I go out of my way to make other people comfortable."),
    Item("a2", "agreeableness", "I assume people mean well until shown otherwise."),
    Item("a3", "agreeableness", "I say what I think even when it will upset someone.", True),
    Item("a4", "agreeableness", "I find it easy to forgive."),
    Item("a5", "agreeableness", "I am competitive and I like winning.", True),
    # -- neuroticism ---------------------------------------------------------
    Item("n1", "neuroticism", "I worry about things that have not happened yet."),
    Item("n2", "neuroticism", "My mood can shift quickly."),
    Item("n3", "neuroticism", "I stay calm under pressure.", True),
    Item("n4", "neuroticism", "I replay conversations afterwards, looking for mistakes."),
    Item("n5", "neuroticism", "Criticism rolls off me.", True),
)

ITEMS_BY_ID: dict[str, Item] = {item.id: item for item in ITEMS}


def score(answers: dict[str, int]) -> dict[str, float]:
    """Score answers into 0-100 trait values.

    Unanswered traits default to 50 (no evidence, no claim) rather than 0, so a
    partially-completed questionnaire degrades gracefully.
    """
    totals: dict[str, list[float]] = {trait: [] for trait in TRAITS}

    for item_id, raw in answers.items():
        item = ITEMS_BY_ID.get(item_id)
        if item is None:
            continue
        value = max(1, min(5, int(raw)))
        if item.reverse_scored:
            value = 6 - value
        totals[item.trait].append(float(value))

    scores: dict[str, float] = {}
    for trait, values in totals.items():
        if not values:
            scores[trait] = 50.0
            continue
        mean = sum(values) / len(values)
        scores[trait] = round((mean - 1.0) / 4.0 * 100.0, 1)
    return scores
