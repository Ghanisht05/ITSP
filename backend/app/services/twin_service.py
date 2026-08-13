"""The conversation orchestrator — one chat turn, end to end.

A single call to :meth:`TwinService.chat` runs the whole cognitive loop:

1. **Perceive**  — analyse the user's message for affect, record a mood point.
2. **Recall**    — retrieve memories scored against the message *and* the recent
                   conversation window, so pronouns and follow-ups still resolve.
3. **Compose**   — build the persona system prompt from identity + style +
                   memories + mood.
4. **Generate**  — call the configured LLM with the last N turns verbatim.
5. **Consolidate** — extract new memories from the turn, and reflect if the
                   accumulated batch has crossed the threshold.

Everything the twin "knows" at generation time is in the system prompt, and the
whole prompt is returned in the debug payload — the system is meant to be
inspectable, not magical.
"""

from __future__ import annotations

import re
import time
from collections.abc import Iterator
from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from app.ai import registry
from app.ai.llm.base import ChatTurn
from app.ai.prompts.persona import (
    MemoryContext,
    PersonaContext,
    SelfContext,
    fit_to_budget,
)
from app.ai.prompts.tasks import TITLE_SYSTEM
from app.ai.sentiment.analyzer import EmotionReading
from app.core.config import get_settings
from app.core.exceptions import NotFoundError
from app.core.logging import get_logger
from app.models.conversation import Conversation, Message
from app.models.enums import MessageRole
from app.models.user import User
from app.repositories.conversation_repository import (
    ConversationRepository,
    MessageRepository,
)
from app.services.behaviour_service import BehaviourService
from app.services.emotion_service import EmotionService
from app.services.intent_service import classify
from app.services.memory_service import MemoryService, RetrievedMemory
from app.services.personality_service import PersonalityService
from app.services.reflection_service import ReflectionService
from app.services.twin_state_service import TwinFeeling, TwinStateService
from app.services.voice_service import VoiceService
from app.utils.text import truncate
from app.utils.time import humanize_age, utcnow

logger = get_logger(__name__)


@dataclass(slots=True)
class ChatOutcome:
    conversation: Conversation
    user_message: Message
    twin_message: Message
    emotion: EmotionReading
    retrieved: list[RetrievedMemory] = field(default_factory=list)
    system_prompt: str = ""
    provider: str = ""
    model: str = ""
    live: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    memories_created: int = 0
    reflection_triggered: bool = False
    twin_feeling: TwinFeeling | None = None
    behaviour_rules: list[str] = field(default_factory=list)
    intent: str = "blended"
    intent_reason: str = ""


class TwinService:
    def __init__(self, session: Session) -> None:
        self.session = session
        self.settings = get_settings()
        self.conversations = ConversationRepository(session)
        self.messages = MessageRepository(session)
        self.memories = MemoryService(session)
        self.emotions = EmotionService(session)
        self.personality = PersonalityService(session)
        self.reflection = ReflectionService(session)
        self.twin_state = TwinStateService(session)
        self.behaviour = BehaviourService(session)
        self.voice = VoiceService(session)

    # -- conversations -------------------------------------------------------
    def create_conversation(self, user: User, title: str | None = None) -> Conversation:
        return self.conversations.add(
            Conversation(user_id=user.id, title=(title or "New conversation")[:200])
        )

    def get_conversation(self, user: User, conversation_id: int) -> Conversation:
        conversation = self.conversations.get_owned(conversation_id, user.id)
        if conversation is None:
            raise NotFoundError("Conversation not found.")
        return conversation

    def list_conversations(self, user: User, **kwargs):  # type: ignore[no-untyped-def]
        return self.conversations.list_for_user(user.id, **kwargs)

    def list_messages(self, user: User, conversation_id: int, **kwargs):  # type: ignore[no-untyped-def]
        self.get_conversation(user, conversation_id)
        return self.messages.list_for_conversation(conversation_id, **kwargs)

    def delete_conversation(self, user: User, conversation_id: int) -> None:
        conversation = self.get_conversation(user, conversation_id)
        self.conversations.delete(conversation)

    # -- the loop ------------------------------------------------------------
    def chat(self, user: User, *, message: str, conversation_id: int | None = None) -> ChatOutcome:
        started = time.perf_counter()
        message = message.strip()

        conversation = (
            self.get_conversation(user, conversation_id)
            if conversation_id is not None
            else self.create_conversation(user)
        )

        # 1. perceive
        reading = self.emotions.analyze(message)
        self.emotions.record(user, reading, source="chat", note=truncate(message, 200))

        user_message = self.messages.add(
            Message(
                conversation_id=conversation.id,
                user_id=user.id,
                role=MessageRole.USER,
                content=message,
                valence=reading.valence,
                arousal=reading.arousal,
                dominant_emotion=reading.dominant_emotion,
                emotion_scores=reading.emotion_scores,
            )
        )

        # 2. recall — the query is the new message plus the tail of the
        #    conversation, so "what did she say about it?" still retrieves.
        history = self.messages.recent_turns(conversation.id, self.settings.chat_history_turns)
        intent, retrieved = self._retrieve_for(user, message, history)

        # 3. compose — identity, voice, behaviour, memory, both moods
        system_prompt, feeling, persona = self._compose(
            user, message, reading, retrieved, intent=str(intent.intent)
        )

        # 4. generate
        provider = registry.llm()
        response = provider.complete(
            system=system_prompt,
            messages=self._history_turns(history, user_message.id, message),
            max_tokens=self.settings.llm_max_tokens,
            temperature=self.settings.llm_temperature,
        )
        reply_text = self._clean_reply(response.text, self._display_name(user))
        twin_message = self._persist_reply(
            user,
            conversation,
            reply_text,
            retrieved,
            response.provider,
            model=response.model,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            first_message=message,
        )

        # 5. consolidate
        created = self.memories.extract_from_turn(
            user,
            user_message=message,
            twin_reply=reply_text,
            source_message_id=user_message.id,
        )
        reflection = self.reflection.maybe_reflect(user)

        self.session.flush()
        return ChatOutcome(
            conversation=conversation,
            user_message=user_message,
            twin_message=twin_message,
            emotion=reading,
            retrieved=retrieved,
            system_prompt=system_prompt,
            provider=response.provider,
            model=response.model,
            live=provider.is_live,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            latency_ms=int((time.perf_counter() - started) * 1000),
            memories_created=len(created),
            reflection_triggered=reflection.triggered,
            twin_feeling=feeling,
            behaviour_rules=persona.behaviour_rules,
            intent=str(intent.intent),
            intent_reason=intent.reason,
        )

    def chat_stream(
        self, user: User, *, message: str, conversation_id: int | None = None
    ) -> Iterator[dict]:
        """Same loop as :meth:`chat`, emitting events as they happen.

        Local models generate at reading speed, so a 20-second wait for a wall
        of text feels broken where the same text arriving progressively feels
        alive. Events: ``start`` → ``delta``* → ``done`` (or ``error``).

        The turn is only persisted once generation finishes — a half-written
        reply is not a memory, and committing one would corrupt the history the
        twin reasons over.
        """
        started = time.perf_counter()
        message = message.strip()

        conversation = (
            self.get_conversation(user, conversation_id)
            if conversation_id is not None
            else self.create_conversation(user)
        )

        reading = self.emotions.analyze(message)
        self.emotions.record(user, reading, source="chat", note=truncate(message, 200))
        user_message = self.messages.add(
            Message(
                conversation_id=conversation.id,
                user_id=user.id,
                role=MessageRole.USER,
                content=message,
                valence=reading.valence,
                arousal=reading.arousal,
                dominant_emotion=reading.dominant_emotion,
                emotion_scores=reading.emotion_scores,
            )
        )

        history = self.messages.recent_turns(conversation.id, self.settings.chat_history_turns)
        intent, retrieved = self._retrieve_for(user, message, history)
        system_prompt, feeling, _persona = self._compose(
            user, message, reading, retrieved, intent=str(intent.intent)
        )

        yield {
            "type": "start",
            "conversation_id": conversation.id,
            "user_message_id": user_message.id,
            "emotion": {
                "valence": reading.valence,
                "arousal": reading.arousal,
                "dominant_emotion": str(reading.dominant_emotion),
            },
            "retrieved": len(retrieved),
        }

        provider = registry.llm()
        turns = self._history_turns(history, user_message.id, message)

        chunks: list[str] = []
        try:
            for piece in provider.stream(
                system=system_prompt,
                messages=turns,
                max_tokens=self.settings.llm_max_tokens,
                temperature=self.settings.llm_temperature,
            ):
                chunks.append(piece)
                yield {"type": "delta", "text": piece}
        except Exception as exc:
            logger.error("Streaming generation failed: %s", exc)
            yield {"type": "error", "detail": "The twin could not finish that reply."}
            return

        reply_text = self._clean_reply("".join(chunks), self._display_name(user))
        twin_message = self._persist_reply(
            user,
            conversation,
            reply_text,
            retrieved,
            provider.name,
            model=getattr(provider, "model", ""),
            first_message=message,
        )

        created = self.memories.extract_from_turn(
            user,
            user_message=message,
            twin_reply=reply_text,
            source_message_id=user_message.id,
        )
        reflection = self.reflection.maybe_reflect(user)
        self.session.flush()

        yield {
            "type": "done",
            "conversation_id": conversation.id,
            "twin_message_id": twin_message.id,
            "text": reply_text,
            "title": conversation.title,
            "latency_ms": int((time.perf_counter() - started) * 1000),
            "memories_created": len(created),
            "reflection_triggered": reflection.triggered,
            "twin_feeling": {
                "mood": feeling.mood,
                "energy": feeling.energy,
                "rapport": feeling.rapport,
                "note": feeling.note,
                "dominant_feeling": str(feeling.dominant_feeling),
            },
        }

    # -- shared stages -------------------------------------------------------
    def _display_name(self, user: User) -> str:
        return self.personality.get_profile(user).display_name or user.full_name

    def _retrieve_for(self, user: User, message: str, history: list[Message]):  # type: ignore[no-untyped-def]
        """Classify the turn, then retrieve a memory budget that fits it.

        A general question does not need eight autobiographical facts to answer
        well, and on local hardware every extra memory is prompt tokens the model
        must read before it can start. Returns (intent, memories).
        """
        result = classify(message)
        memories = self.memories.retrieve(
            user, self._retrieval_query(message, history), limit=result.memory_budget
        )
        return result, memories

    def _compose(
        self,
        user: User,
        message: str,
        reading: EmotionReading,
        retrieved: list[RetrievedMemory],
        intent: str = "blended",
    ) -> tuple[str, TwinFeeling, PersonaContext]:
        """Build the system prompt and advance the twin's own state.

        Returns the persona too, so callers can report what actually went into
        the prompt without recomputing any of it.
        """
        recalled_valence = (
            sum(item.memory.valence for item in retrieved) / len(retrieved)
            if retrieved
            else None
        )
        feeling = self.twin_state.observe_turn(
            user, user_reading=reading, recalled_valence=recalled_valence
        )

        persona = self.personality.build_persona_context(user)
        persona.intent = intent
        # Interests double as the topics this person can speak about with some
        # authority, which is what keeps a general answer from reading neutral.
        persona.expertise = list(persona.interests or [])
        persona.mood = self.emotions.current_state(user).to_context()
        persona.self_state = SelfContext(
            mood=feeling.mood,
            energy=feeling.energy,
            rapport=feeling.rapport,
            restlessness=feeling.restlessness,
            note=feeling.note,
        )
        persona.behaviour_rules = self.behaviour.rules(self.behaviour.analyse(user))
        # Two exemplars rather than three: the third adds little beyond the
        # first two and costs prompt tokens on every turn.
        persona.exemplars = [
            item.text
            for item in self.voice.exemplars(
                user, query=message, limit=2, target_valence=reading.valence
            )
        ]
        persona.memories = [
            MemoryContext(
                content=item.memory.content,
                kind=str(item.memory.kind),
                age=humanize_age(item.memory.occurred_at),
                importance=item.memory.importance,
                score=item.score,
            )
            for item in retrieved
        ]
        # Reserve room for the reply and the replayed conversation history, then
        # build a prompt guaranteed to fit. Overflowing num_ctx makes the runtime
        # truncate silently, usually taking the RULES section with it.
        history_reserve = self.settings.chat_history_turns * 60
        budget = max(
            512,
            self.settings.ollama_context_tokens
            - self.settings.llm_max_tokens
            - history_reserve,
        )
        prompt, dropped = fit_to_budget(persona, budget)
        if dropped:
            logger.info(
                "Prompt budget: dropped %d lowest-ranked memories to fit %d tokens.",
                dropped,
                budget,
            )
        return prompt, feeling, persona

    def _history_turns(
        self, history: list[Message], exclude_id: int, message: str
    ) -> list[ChatTurn]:
        turns = [
            ChatTurn(
                role="user" if entry.role == MessageRole.USER else "assistant",
                content=entry.content,
            )
            for entry in history
            if entry.id != exclude_id
        ]
        turns.append(ChatTurn(role="user", content=message))
        return self._collapse(turns)

    def _persist_reply(
        self,
        user: User,
        conversation: Conversation,
        reply_text: str,
        retrieved: list[RetrievedMemory],
        provider_name: str,
        *,
        model: str = "",
        input_tokens: int = 0,
        output_tokens: int = 0,
        first_message: str | None = None,
    ) -> Message:
        reply_reading = self.emotions.analyze(reply_text)
        twin_message = self.messages.add(
            Message(
                conversation_id=conversation.id,
                user_id=user.id,
                role=MessageRole.TWIN,
                content=reply_text,
                valence=reply_reading.valence,
                arousal=reply_reading.arousal,
                dominant_emotion=reply_reading.dominant_emotion,
                emotion_scores=reply_reading.emotion_scores,
                retrieved_memory_ids=[item.memory.id for item in retrieved],
                meta={
                    "provider": provider_name,
                    "model": model,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                },
            )
        )
        conversation.message_count += 2
        conversation.last_message_at = utcnow()
        if conversation.message_count <= 2 and first_message is not None:
            conversation.title = self._title_for(first_message)
        return twin_message

    # -- helpers -------------------------------------------------------------
    #: Openers that smaller local models emit despite being told not to.
    _PREAMBLE_RE = re.compile(
        r"^\s*(?:(?:here'?s|here is)\s+(?:my|the|a)\s+\w+\s*:|"
        r"as\s+your\s+(?:digital\s+)?twin\s*[,:]|"
        r"sure(?:\s+thing)?\s*[,!:]|okay\s*,\s*here\s*:|response\s*:|reply\s*:|twin\s*:)\s*",
        re.IGNORECASE,
    )
    #: Roleplay stage directions, matched anywhere rather than only at line start —
    #: llama3.2:1b emits them mid-sentence ("what's the point?" *shrugs*), which a
    #: line-anchored pattern misses entirely.
    #:
    #: Two cases, kept separate so genuine emphasis survives:
    #:   *leans back slowly*  -> multi-word span, always a stage direction
    #:   *shrugs*             -> single word, only if it is a known action verb
    #: A bare `*really*` is emphasis and must be left alone.
    _STAGE_MULTI_RE = re.compile(r"\*[A-Za-z][A-Za-z']*(?:[ ,][A-Za-z']+){1,5}\*")
    _STAGE_VERBS = (
        "sighs sigh shrugs shrug pauses pause laughs laugh chuckles chuckle smiles smile "
        "grins grin nods nod winks wink blinks blink coughs cough groans groan gasps gasp "
        "hesitates hesitate exhales exhale inhales inhale breathes breathe stares stare "
        "frowns frown smirks smirk thinking thinks considers"
    ).split()
    _STAGE_SINGLE_RE = re.compile(
        r"\*(?:" + "|".join(_STAGE_VERBS) + r")\*", re.IGNORECASE
    )

    #: Fragments of the system prompt's own scaffolding. A weak model asked to
    #: imitate style sometimes continues the *prompt* instead of answering it —
    #: llama3.2:1b emitted a fabricated "SENTENCES I ACTUALLY WROTE" block with
    #: invented exemplars underneath a real answer. Everything from the first
    #: such marker onward is prompt bleed, not reply, so the text is truncated
    #: there rather than scrubbed line by line.
    _LEAK_MARKERS = (
        "(style only)",
        "style only:",
        "sentences i actually wrote",
        "sentences you actually wrote",
        "how you write",
        "what you remember",
        "how they feel right now",
        "how you behave in conversation",
        "how you think about things",
        "personality profile",
        "what matters to you",
        "## ",
    )

    @classmethod
    def _strip_prompt_leak(cls, text: str) -> str:
        lowered = text.lower()
        cut = len(text)
        for marker in cls._LEAK_MARKERS:
            found = lowered.find(marker)
            # Ignore a marker at position 0: that would leave nothing at all,
            # and a reply that *starts* as bleed is better handled as empty.
            if 0 < found < cut:
                cut = found
        return text[:cut].rstrip() if cut < len(text) else text

    @classmethod
    def _clean_reply(cls, raw: str, display_name: str) -> str:
        """Strip the scaffolding smaller models add around the actual message.

        Prompting alone does not reliably suppress "Here's my response:" or
        `*sighs*` on 7-8B local models, and either one instantly breaks the
        illusion that you are talking to a person. Cheap to remove, so remove it.
        """
        text = (raw or "").strip()
        if not text:
            return "…lost my train of thought there. Say that again?"

        text = cls._strip_prompt_leak(text)
        text = cls._STAGE_MULTI_RE.sub("", text)
        text = cls._STAGE_SINGLE_RE.sub("", text)
        text = re.sub(r"[ \t]{2,}", " ", text).strip()
        for _ in range(3):
            cleaned = cls._PREAMBLE_RE.sub("", text, count=1).strip()
            if cleaned == text:
                break
            text = cleaned

        # "Arjun: hey" — the model labelling its own turn.
        name = (display_name or "").strip()
        if name and text.lower().startswith(f"{name.lower()}:"):
            text = text[len(name) + 1 :].strip()

        # A reply wrapped in quotes reads as a quotation, not a message.
        if len(text) > 2 and text[0] in '"“' and text[-1] in '"”':
            inner = text[1:-1]
            if '"' not in inner and '"' not in inner:
                text = inner.strip()

        return text.strip() or "…lost my train of thought there. Say that again?"

    @staticmethod
    def _retrieval_query(message: str, history: list[Message]) -> str:
        """Blend the new message with recent user turns for context.

        Weighted by repetition rather than a real weighting scheme: the current
        message appears twice so it dominates the embedding, while the previous
        turns keep referents alive.
        """
        previous = [
            entry.content
            for entry in history[-4:]
            if entry.role == MessageRole.USER and entry.content != message
        ]
        return " ".join([message, message, *previous])[:2000]

    @staticmethod
    def _collapse(turns: list[ChatTurn]) -> list[ChatTurn]:
        """Merge consecutive same-role turns.

        Anthropic (and most chat APIs) reject two user messages in a row, which
        happens naturally whenever a generation failed on a previous turn.
        """
        collapsed: list[ChatTurn] = []
        for turn in turns:
            if collapsed and collapsed[-1].role == turn.role:
                collapsed[-1] = ChatTurn(
                    role=turn.role, content=f"{collapsed[-1].content}\n\n{turn.content}"
                )
            else:
                collapsed.append(turn)
        if collapsed and collapsed[0].role != "user":
            collapsed.pop(0)
        return collapsed

    def _title_for(self, message: str) -> str:
        provider = registry.llm()
        if registry.use_llm_for_auxiliary():
            try:
                response = provider.complete(
                    system=TITLE_SYSTEM,
                    messages=[ChatTurn(role="user", content=truncate(message, 500))],
                    max_tokens=24,
                    temperature=0.3,
                )
                title = response.text.strip().strip('"').splitlines()[0]
                if 3 <= len(title) <= 80:
                    return title
            except Exception as exc:
                logger.debug("Title generation failed (%s); falling back.", exc)
        return truncate(message, 60)
