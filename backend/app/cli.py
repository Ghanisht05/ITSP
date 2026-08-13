"""Operational CLI.

    python -m app.cli init      # create tables
    python -m app.cli seed      # demo user with a realistic memory history
    python -m app.cli reindex   # re-embed all memories (after provider change)
    python -m app.cli reset     # drop and recreate every table

Everything here goes through the same services the API uses — the CLI is a
second driver of the domain, not a parallel implementation of it.
"""

from __future__ import annotations

import argparse
import sys
from datetime import timedelta

from app.core.logging import configure_logging, get_logger
from app.db.session import get_engine, init_db, session_scope
from app.models.enums import MemoryKind, MemorySource
from app.utils.time import utcnow

logger = get_logger(__name__)

DEMO_EMAIL = "demo@twin.ai"
DEMO_PASSWORD = "demo1234"

_DEMO_SAMPLES: list[tuple[str, str]] = [
    (
        "journal",
        "okay so today was… a lot. spent basically the whole morning fighting the "
        "retrieval code and honestly i think i was just tired, not stuck. went for a "
        "walk around 4 and the fix was obvious in like ten minutes. classic. i keep "
        "learning the same lesson about stepping away and i keep not learning it. "
        "aditi called in the evening which helped, she always makes the thing feel "
        "smaller than it is. gonna try to sleep before 1am for once.",
    ),
    (
        "messages",
        "hey! yeah i'm around this weekend. saturday's better for me tbh, sunday i've "
        "got that thing with my parents. what were you thinking? if it's the trek i'm "
        "in but i need to leave by 6 lol i cannot do another 11pm return. also did you "
        "see the thing i sent about the memory paper? kinda blew my mind, the whole "
        "importance-weighted retrieval idea is so simple and i've never seen it done "
        "properly in a product.",
    ),
    (
        "reflection",
        "i've been thinking about why i keep starting projects and not finishing them. "
        "it's not motivation, i think it's that the interesting part is the first 30%. "
        "once the shape is clear my brain files it as solved and moves on. the fix is "
        "probably to make the boring part social — tell someone the deadline. anyway. "
        "worth trying.",
    ),
    (
        "technical",
        "ok so the retrieval thing. everyone reaches for a vector db immediately and i "
        "genuinely don't get it. you've got maybe fifty thousand rows. that's a matmul. "
        "numpy does it in under a millisecond and you don't have another service to keep "
        "alive at 2am. the interesting part isn't the index anyway, it's the scoring — "
        "cosine alone ranks badly because a long document and a short query just don't "
        "sit close together. you need recency and importance in there or the thing "
        "surfaces whatever happens to be lexically nearest. anyway that's my rant.",
    ),
    (
        "explaining",
        "think of it like packing for a trek. you don't pack for the average weather, you "
        "pack for the worst hour you might hit. same with error handling — the happy path "
        "writes itself, the whole job is the hour where it rains. i find if i can't come "
        "up with an analogy like that i probably don't understand the thing properly yet, "
        "so i'll go back and read the source until i can.",
    ),
]

_DEMO_MEMORIES: list[tuple[str, MemoryKind, float, int, list[str]]] = [
    # (content, kind, importance, days_ago, tags)
    ("My name is Arjun and I'm a final-year computer engineering student in Pune.", MemoryKind.SEMANTIC, 9.0, 120, ["identity"]),
    ("Aditi is my younger sister; she's studying design in Bangalore and we call most Sundays.", MemoryKind.SEMANTIC, 8.5, 110, ["family", "aditi"]),
    ("I do my best work between 10pm and 2am, which I know is a problem.", MemoryKind.SEMANTIC, 7.0, 95, ["habits", "work"]),
    ("I get anxious the week before any deadline, even when the work is basically done.", MemoryKind.SEMANTIC, 8.0, 90, ["anxiety", "deadline"]),
    ("I love long treks in the Sahyadris — Rajmachi in the monsoon is the best thing I know.", MemoryKind.PREFERENCE, 7.5, 85, ["trekking", "outdoors"]),
    ("I can't stand meetings that could have been a message.", MemoryKind.PREFERENCE, 5.0, 80, ["work", "dislike"]),
    ("I started learning guitar in January and stopped by March, like everything else.", MemoryKind.EPISODIC, 6.0, 70, ["guitar", "hobby"]),
    ("Dad had a minor cardiac scare in April. He's fine now but it rearranged how I think about time.", MemoryKind.EPISODIC, 9.5, 60, ["family", "health"]),
    ("I moved into a flat with two friends near college and it's the happiest I've been in a while.", MemoryKind.EPISODIC, 8.0, 55, ["home", "friends"]),
    ("I got rejected from the internship I actually wanted and took it much harder than I let on.", MemoryKind.EPISODIC, 8.5, 45, ["career", "rejection"]),
    ("I shipped the vector retrieval module on a Friday night and it worked first try. Rare.", MemoryKind.EPISODIC, 7.0, 30, ["project", "win"]),
    ("Coffee after 6pm ruins my sleep, and I do it anyway roughly twice a week.", MemoryKind.PREFERENCE, 4.0, 28, ["habits", "sleep"]),
    ("I want to submit a paper to a workshop before I graduate.", MemoryKind.SEMANTIC, 8.0, 25, ["goal", "research"]),
    ("Reading fiction before bed is the only thing that reliably slows my brain down.", MemoryKind.PREFERENCE, 6.0, 20, ["reading", "sleep"]),
    ("Presented the project midway review and completely blanked on the second question.", MemoryKind.EPISODIC, 7.5, 14, ["college", "anxiety"]),
    ("Aditi visited for a weekend and we didn't do anything and it was perfect.", MemoryKind.EPISODIC, 8.0, 10, ["family", "aditi"]),
    ("I've been skipping the gym for three weeks and I can feel it in my mood.", MemoryKind.EPISODIC, 6.5, 7, ["health", "gym"]),
    ("Stayed up until 4am debugging a memory leak that turned out to be a typo.", MemoryKind.EPISODIC, 5.5, 5, ["work", "frustration"]),
    ("I keep telling people I'll start writing regularly and then I don't.", MemoryKind.SEMANTIC, 6.5, 3, ["writing", "habits"]),
    ("Genuinely excited about the digital twin project — first thing in months that has held my attention.", MemoryKind.EPISODIC, 8.5, 1, ["project", "excitement"]),
    # --- opinions and expertise: what lets the twin answer general questions
    #     with a point of view instead of a neutral summary ---
    ("I think most software is over-engineered. Almost every problem I've had was simpler than the abstraction built for it.", MemoryKind.PREFERENCE, 7.0, 75, ["opinion", "engineering"]),
    ("I'd rather read the source than the documentation. Docs lie, code doesn't.", MemoryKind.PREFERENCE, 6.5, 72, ["opinion", "engineering"]),
    ("Python is the language I actually think in. C++ I can read but never enjoy.", MemoryKind.SEMANTIC, 6.5, 68, ["skills", "python"]),
    ("I've built things with FastAPI, SQLite and numpy; I avoid heavyweight frameworks when I can.", MemoryKind.SEMANTIC, 6.0, 65, ["skills", "engineering"]),
    ("I believe you only understand something once you've had to explain it to someone who disagrees.", MemoryKind.PREFERENCE, 7.0, 62, ["opinion", "learning"]),
    ("Deadlines make me anxious but they're the only reason anything ships. I hate that this is true.", MemoryKind.PREFERENCE, 7.0, 58, ["opinion", "work"]),
    ("I distrust productivity advice from people who've never had a bad week.", MemoryKind.PREFERENCE, 6.0, 52, ["opinion", "wellbeing"]),
    ("Sci-fi that takes its own premise seriously is the only sci-fi I like — Ted Chiang over space opera.", MemoryKind.PREFERENCE, 6.5, 48, ["reading", "opinion"]),
    ("I learned guitar theory properly for about three weeks and it ruined playing by ear for a while.", MemoryKind.EPISODIC, 5.5, 44, ["guitar", "learning"]),
    ("I think in analogies. If I can't find one for an idea, I probably don't understand it yet.", MemoryKind.SEMANTIC, 7.5, 40, ["thinking", "habits"]),
    ("Monsoon treks taught me more about planning than any course did — you pack for the worst hour, not the average one.", MemoryKind.PREFERENCE, 6.5, 36, ["trekking", "opinion"]),
    ("I'd take a small team that argues over a big team that agrees.", MemoryKind.PREFERENCE, 6.0, 33, ["opinion", "work"]),
    ("I'm suspicious of anything that claims to be effortless. Effort is usually the point.", MemoryKind.PREFERENCE, 6.5, 29, ["opinion", "values"]),
    ("Reading papers is slow for me. I get through them by reimplementing the core idea badly first.", MemoryKind.SEMANTIC, 6.5, 24, ["learning", "research"]),
    ("I prefer explaining things with a concrete example first and the general rule second.", MemoryKind.PREFERENCE, 7.0, 18, ["teaching", "habits"]),
]

_DEMO_ANSWERS: dict[str, int] = {
    "o1": 5, "o2": 4, "o3": 2, "o4": 5, "o5": 1,
    "c1": 2, "c2": 3, "c3": 5, "c4": 2, "c5": 4,
    "e1": 3, "e2": 2, "e3": 4, "e4": 2, "e5": 4,
    "a1": 4, "a2": 4, "a3": 3, "a4": 4, "a5": 3,
    "n1": 5, "n2": 4, "n3": 2, "n4": 5, "n5": 4,
}


def cmd_init() -> None:
    init_db()
    print("Tables created.")


def cmd_reset() -> None:
    from app.db.base import Base
    from app import models  # noqa: F401

    Base.metadata.drop_all(bind=get_engine())
    Base.metadata.create_all(bind=get_engine())
    print("Database reset.")


def cmd_seed() -> None:
    from app.services.auth_service import AuthService
    from app.services.memory_service import MemoryService
    from app.services.personality_service import PersonalityService
    from app.services.reflection_service import ReflectionService
    from app.services.twin_service import TwinService

    init_db()

    with session_scope() as session:
        auth = AuthService(session)
        existing = auth.users.get_by_email(DEMO_EMAIL)
        if existing is not None:
            print(f"Demo user already exists ({DEMO_EMAIL}). Run `reset` first to rebuild.")
            return

        user = auth.register(email=DEMO_EMAIL, full_name="Arjun Mehta", password=DEMO_PASSWORD)
        personality = PersonalityService(session)
        personality.complete_onboarding(
            user,
            display_name="Arjun",
            bio=(
                "Final-year computer engineering student in Pune. Builds things at night, "
                "over-thinks deadlines, treks when the monsoon allows it."
            ),
            answers=_DEMO_ANSWERS,
            writing_samples=_DEMO_SAMPLES,
            values=["honesty", "curiosity", "loyalty to a few people", "doing the work properly"],
            interests=[
                "machine learning",
                "backend engineering",
                "Python",
                "trekking",
                "guitar",
                "science fiction",
                "coffee",
            ],
            seed_memories=[],
        )

        memories = MemoryService(session)
        now = utcnow()
        for content, kind, importance, days_ago, tags in _DEMO_MEMORIES:
            memory = memories.create_memory(
                user,
                content=content,
                kind=kind,
                source=MemorySource.IMPORT,
                importance=importance,
                tags=tags,
                occurred_at=now - timedelta(days=days_ago),
            )
            # Backdate creation too, so recency scoring and the activity chart
            # see a realistic history rather than twenty rows from this second.
            memory.created_at = now - timedelta(days=days_ago)

        session.flush()

        # Seed conversations run on the offline mock even when a real provider
        # is configured. The demo value here is the *data* — memories, mood
        # history, the dashboard — not three canned replies, and generating them
        # on a local CPU model would add 10-20 minutes to `seed` for no benefit.
        # Live chat still uses whatever provider is configured.
        from app.ai import registry
        from app.ai.llm.mock import MockLLMProvider

        registry.set_overrides(llm=MockLLMProvider())
        try:
            twin = TwinService(session)
            for prompt in (
                "I've been feeling pretty flat this week, not sure why.",
                "Do you remember what happened with the internship?",
                "What should I actually do about the writing thing?",
            ):
                twin.chat(user, message=prompt)
        finally:
            registry.clear_overrides()

        insights = ReflectionService(session).reflect(user)

        conversations, conversation_count = twin.list_conversations(user)
        print("Seed complete.")
        print(f"  email         : {DEMO_EMAIL}")
        print(f"  password      : {DEMO_PASSWORD}")
        print(f"  memories      : {memories.repo.count_for_user(user.id)}")
        print(f"  reflections   : {len(insights)}")
        print(f"  conversations : {conversation_count}")
        print(f"  messages      : {sum(c.message_count for c in conversations)}")


def cmd_reindex() -> None:
    from sqlalchemy import select

    from app.models.user import User
    from app.services.memory_service import MemoryService

    with session_scope() as session:
        users = list(session.execute(select(User)).scalars())
        service = MemoryService(session)
        total = sum(service.reindex(user) for user in users)
    print(f"Re-embedded {total} memories across {len(users)} users.")


def cmd_doctor() -> None:
    """Report what the twin is actually running on, and how to improve it."""
    from app.ai import registry
    from app.ai.llm.ollama_provider import DEFAULT_HOST, probe
    from app.ai.sentiment.analyzer import lexicon_size
    from app.ai.sentiment.datasets import LEXICON_DIR, discover
    from app.core.config import get_settings

    settings = get_settings()
    providers = registry.describe()

    print("\n=== Digital twin environment ===\n")
    print(f"  LLM        : {providers['llm_provider']}  ({providers['llm_model']})")
    print(f"  streaming  : {providers['llm_streaming']}")
    print(f"  embeddings : {providers['embedding_provider']}  dim={providers['embedding_dim']}")
    print(f"  semantic   : {providers['embedding_semantic']}")

    curated, total = lexicon_size()
    print(f"  lexicon    : {total} terms ({curated} curated)")
    for path, fmt in discover():
        print(f"               + {path.name} ({fmt})")

    print("\n=== Ollama ===\n")
    models = probe(settings.ollama_host or DEFAULT_HOST)
    if models:
        print(f"  running at {settings.ollama_host} with {len(models)} model(s):")
        for model in models:
            print(f"    - {model}")
    else:
        print(f"  not reachable at {settings.ollama_host}")

    print("\n=== Suggestions ===\n")
    suggestions: list[str] = []
    if not providers["llm_live"]:
        suggestions.append(
            "Install Ollama (https://ollama.com), then:\n"
            "      ollama pull llama3.1:8b        # real conversational replies"
        )
    if not providers["embedding_semantic"]:
        suggestions.append(
            "Get real semantic recall ('dad' matching 'father'):\n"
            "      ollama pull nomic-embed-text\n"
            "      python -m app.cli reindex"
        )
    if total <= curated:
        suggestions.append(
            f"Expand the emotion lexicon by dropping a public lexicon into\n"
            f"      {LEXICON_DIR}\n"
            "      (NRC-VAD, NRC EmoLex or vader_lexicon.txt — see `lexicon` command)"
        )
    if not suggestions:
        print("  Nothing to improve — you are running the full stack.")
    for index, suggestion in enumerate(suggestions, 1):
        print(f"  {index}. {suggestion}\n")


def cmd_lexicon() -> None:
    """Explain how to install the optional public affect lexicons."""
    from app.ai.sentiment.analyzer import lexicon_size
    from app.ai.sentiment.datasets import KNOWN_FILES, LEXICON_DIR, discover

    LEXICON_DIR.mkdir(parents=True, exist_ok=True)
    curated, total = lexicon_size()

    print(f"\nLexicon directory: {LEXICON_DIR}")
    print(f"Active terms     : {total}  ({curated} curated, {total - curated} from datasets)\n")

    installed = {path.name for path, _ in discover()}
    print("Recognised files (drop one in the directory above):\n")
    for name, fmt in KNOWN_FILES.items():
        mark = "[installed]" if name in installed else "[  missing]"
        print(f"  {mark}  {name:<46} format={fmt}")

    print(
        "\nWhere to get them (all free for research use):\n"
        "  NRC VAD Lexicon    https://saifmohammad.com/WebPages/nrc-vad.html\n"
        "  NRC Emotion Lexicon https://saifmohammad.com/WebPages/NRC-Emotion-Lexicon.htm\n"
        "  VADER (MIT)        https://github.com/cjhutto/vaderSentiment\n"
        "                     -> vaderSentiment/vader_lexicon.txt\n"
        "\nNothing is downloaded automatically — check each licence before use.\n"
        "Curated entries always override dataset values, so domain tuning is preserved.\n"
    )


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    parser = argparse.ArgumentParser(prog="app.cli", description="Digital twin maintenance CLI")
    parser.add_argument(
        "command",
        choices=["init", "seed", "reset", "reindex", "doctor", "lexicon"],
        help=(
            "init/reset/seed manage the database; reindex re-embeds after an "
            "embedding-provider change; doctor reports the running stack; "
            "lexicon explains optional emotion datasets"
        ),
    )
    args = parser.parse_args(argv)

    {
        "init": cmd_init,
        "seed": cmd_seed,
        "reset": cmd_reset,
        "reindex": cmd_reindex,
        "doctor": cmd_doctor,
        "lexicon": cmd_lexicon,
    }[args.command]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
