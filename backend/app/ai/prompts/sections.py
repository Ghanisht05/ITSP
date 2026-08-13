"""Canonical section headings for the composed system prompt.

They live in their own module because two very different consumers need to agree
on them: :mod:`app.ai.prompts.persona`, which writes the prompt, and
:class:`app.ai.llm.mock.MockLLMProvider`, which reads it back to fake a reply.
"""

from __future__ import annotations

IDENTITY = "## WHO YOU ARE"
PERSONALITY = "## PERSONALITY PROFILE"
VOICE = "## HOW YOU WRITE"
EXEMPLARS = "## SENTENCES YOU ACTUALLY WROTE"
BEHAVIOUR = "## HOW YOU BEHAVE IN CONVERSATION"
VALUES = "## WHAT MATTERS TO YOU"
WORLDVIEW = "## HOW YOU THINK ABOUT THINGS"
MEMORY = "## WHAT YOU REMEMBER"
MOOD = "## HOW THEY FEEL RIGHT NOW"
SELF = "## HOW *YOU* FEEL RIGHT NOW"
RULES = "## RULES"
