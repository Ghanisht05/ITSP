"""Style fingerprinting, questionnaire scoring and prompt composition."""

from __future__ import annotations

from app.ai.prompts import sections
from app.ai.prompts.persona import MemoryContext, MoodContext, PersonaContext, build_system_prompt
from app.services import questionnaire
from app.services.style_analyzer import StyleAnalyzer, StyleRuleGenerator

CASUAL = (
    "ok so basically i think it's fine? like i'm not gonna stress about it lol. "
    "we'll figure it out tomorrow, it's honestly not that deep 🙂 kinda tired tho, "
    "gonna crash early. text me if anything blows up!"
)
FORMAL = (
    "Following our discussion earlier this week, I have now reviewed the revised "
    "proposal in considerable detail and compared it against the original scope. "
    "However, several substantive considerations regarding the delivery model "
    "remain unresolved and will require further clarification from the vendor. "
    "Furthermore, the proposed timeline appears optimistic given the current "
    "allocation of engineering resources across the two parallel workstreams. "
    "I would therefore recommend that we revisit the underlying estimates before "
    "committing to any of the dates communicated to the steering committee."
)


class TestStyleAnalyzer:
    analyzer = StyleAnalyzer()

    def test_formality_separates_registers(self):
        casual = self.analyzer.analyze([CASUAL])
        formal = self.analyzer.analyze([FORMAL])
        assert casual["formality"] < formal["formality"]

    def test_emoji_and_lowercase_are_detected(self):
        metrics = self.analyzer.analyze([CASUAL])
        assert metrics["emoji_rate"] > 0
        assert metrics["lowercase_ratio"] > 0.9

    def test_sentence_length_differs_between_registers(self):
        assert (
            self.analyzer.analyze([CASUAL])["avg_sentence_length"]
            < self.analyzer.analyze([FORMAL])["avg_sentence_length"]
        )

    def test_sentence_split_keeps_the_terminator(self):
        from app.utils.text import sentences

        parts = sentences("Is this working? It is. Good!")
        assert parts == ["Is this working?", "It is.", "Good!"]

    def test_tiny_input_degrades_gracefully(self):
        assert self.analyzer.analyze(["hi"]) == {"sample_word_count": 1}

    def test_signature_phrases_skip_pure_stopword_grams(self):
        phrases = self.analyzer.signature_phrases([CASUAL * 3])
        assert all(phrase.strip() for phrase in phrases)
        assert "of the" not in phrases


class TestStyleRules:
    generator = StyleRuleGenerator()
    analyzer = StyleAnalyzer()

    def test_casual_sample_produces_emoji_rule(self):
        rules = self.generator.generate(self.analyzer.analyze([CASUAL * 2]), {})
        assert any("emoji" in rule.lower() for rule in rules)

    def test_no_samples_produces_a_safe_default(self):
        rules = self.generator.generate({}, {})
        assert rules and any("No writing samples" in rule for rule in rules)

    def test_traits_add_behavioural_rules(self):
        rules = self.generator.generate(
            self.analyzer.analyze([FORMAL]), {"conscientiousness": 85.0, "extraversion": 20.0}
        )
        joined = " ".join(rules).lower()
        assert "next step" in joined
        assert "short" in joined


class TestQuestionnaire:
    def test_agreeing_with_everything_cannot_max_a_trait(self):
        """Reverse-scored items are what stop 'agree with everything' from maxing out."""
        scores = questionnaire.score({item.id: 5 for item in questionnaire.ITEMS})
        assert all(45.0 <= value <= 70.0 for value in scores.values()), scores

    def test_every_trait_has_reverse_scored_items(self):
        for trait in questionnaire.TRAITS:
            items = [item for item in questionnaire.ITEMS if item.trait == trait]
            assert len(items) == 5
            assert any(item.reverse_scored for item in items)

    def test_directional_answers_move_the_trait(self):
        answers = {
            item.id: (1 if item.reverse_scored else 5)
            for item in questionnaire.ITEMS
            if item.trait == "openness"
        }
        assert questionnaire.score(answers)["openness"] == 100.0

    def test_unanswered_traits_default_to_neutral(self):
        assert questionnaire.score({})["neuroticism"] == 50.0

    def test_unknown_ids_are_ignored(self):
        assert questionnaire.score({"nonsense": 5})["openness"] == 50.0


class TestPromptComposition:
    def test_prompt_contains_every_section(self):
        prompt = build_system_prompt(
            PersonaContext(
                display_name="Arjun",
                bio="Student in Pune.",
                big_five={"openness": 80.0, "extraversion": 20.0},
                style_rules=["Never use emoji."],
                memories=[
                    MemoryContext("I moved to Pune in 2023.", "semantic", "1y ago", 8.0, 0.9)
                ],
                mood=MoodContext(-0.4, 0.7, "fear", "dipping"),
            )
        )
        for heading in (
            sections.IDENTITY,
            sections.PERSONALITY,
            sections.VOICE,
            sections.MEMORY,
            sections.MOOD,
            sections.RULES,
        ):
            assert heading in prompt
        assert "I moved to Pune in 2023." in prompt
        assert "fear" in prompt

    def test_exemplars_are_labelled_as_style_only(self):
        """Regression: a small model replied with an exemplar verbatim.

        Asked about a deadline, llama3.2:1b returned a whole line lifted from a
        writing sample. The section now says explicitly that these are style
        samples and that verbatim reuse is a failure.
        """
        prompt = build_system_prompt(
            PersonaContext(
                display_name="Sam",
                exemplars=["the fix is probably to make the boring part social"],
            )
        )
        assert "STYLE SAMPLES ONLY" in prompt
        assert "verbatim is a failure" in prompt
        assert "(style only)" in prompt

    def test_empty_memory_section_forbids_invention(self):
        prompt = build_system_prompt(PersonaContext(display_name="Sam"))
        assert "Do not invent a shared history." in prompt

    def test_trait_scores_become_behaviour_not_labels(self):
        prompt = build_system_prompt(
            PersonaContext(display_name="Sam", big_five={"extraversion": 10.0})
        )
        assert "Reserved" in prompt or "reserved" in prompt
