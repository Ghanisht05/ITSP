"""Affect lexicon: word → (emotion, valence, arousal).

A compact, hand-curated VAD-style lexicon in the spirit of NRC-VAD and VADER,
trimmed to the vocabulary that actually shows up in personal journalling and
chat. Valence runs -1…+1, arousal 0…1.

Keeping it in-repo (rather than pulling NLTK/VADER and a download step) means the
emotion component is inspectable, extendable by the user, and works offline.
"""

from __future__ import annotations

from app.models.enums import Emotion

# fmt: off
EMOTION_LEXICON: dict[str, tuple[Emotion, float, float]] = {
    # --- joy ----------------------------------------------------------------
    "happy": (Emotion.JOY, 0.80, 0.60), "glad": (Emotion.JOY, 0.65, 0.45),
    "joy": (Emotion.JOY, 0.85, 0.65), "joyful": (Emotion.JOY, 0.85, 0.65),
    "delighted": (Emotion.JOY, 0.85, 0.70), "excited": (Emotion.JOY, 0.75, 0.90),
    "thrilled": (Emotion.JOY, 0.88, 0.92), "great": (Emotion.JOY, 0.70, 0.55),
    "awesome": (Emotion.JOY, 0.82, 0.75), "amazing": (Emotion.JOY, 0.85, 0.78),
    "fantastic": (Emotion.JOY, 0.85, 0.75), "wonderful": (Emotion.JOY, 0.82, 0.62),
    "good": (Emotion.JOY, 0.55, 0.40), "nice": (Emotion.JOY, 0.55, 0.35),
    "fun": (Emotion.JOY, 0.68, 0.68), "celebrate": (Emotion.JOY, 0.80, 0.78),
    "win": (Emotion.JOY, 0.72, 0.72), "won": (Emotion.JOY, 0.72, 0.72),
    "success": (Emotion.JOY, 0.75, 0.62), "succeeded": (Emotion.JOY, 0.75, 0.60),
    "proud": (Emotion.JOY, 0.75, 0.60), "relieved": (Emotion.JOY, 0.60, 0.30),
    "grateful": (Emotion.JOY, 0.78, 0.42), "thankful": (Emotion.JOY, 0.75, 0.40),
    "smile": (Emotion.JOY, 0.65, 0.45), "laugh": (Emotion.JOY, 0.72, 0.68),
    "lol": (Emotion.JOY, 0.60, 0.60), "haha": (Emotion.JOY, 0.62, 0.62),
    "yay": (Emotion.JOY, 0.78, 0.82), "shipped": (Emotion.JOY, 0.55, 0.60),
    "finally": (Emotion.JOY, 0.35, 0.55), "energised": (Emotion.JOY, 0.70, 0.80),
    "energized": (Emotion.JOY, 0.70, 0.80), "optimistic": (Emotion.JOY, 0.68, 0.50),
    "hopeful": (Emotion.JOY, 0.60, 0.45), "confident": (Emotion.JOY, 0.62, 0.55),
    "peaceful": (Emotion.JOY, 0.60, 0.15), "calm": (Emotion.JOY, 0.50, 0.12),
    "content": (Emotion.JOY, 0.55, 0.25), "satisfied": (Emotion.JOY, 0.62, 0.35),

    # --- sadness ------------------------------------------------------------
    "sad": (Emotion.SADNESS, -0.72, 0.30), "unhappy": (Emotion.SADNESS, -0.68, 0.32),
    "depressed": (Emotion.SADNESS, -0.85, 0.25), "down": (Emotion.SADNESS, -0.55, 0.25),
    "low": (Emotion.SADNESS, -0.45, 0.22), "cry": (Emotion.SADNESS, -0.72, 0.55),
    "crying": (Emotion.SADNESS, -0.75, 0.58), "tears": (Emotion.SADNESS, -0.65, 0.50),
    "lonely": (Emotion.SADNESS, -0.75, 0.30), "alone": (Emotion.SADNESS, -0.45, 0.28),
    "empty": (Emotion.SADNESS, -0.62, 0.22), "hopeless": (Emotion.SADNESS, -0.85, 0.30),
    "miserable": (Emotion.SADNESS, -0.82, 0.38), "grief": (Emotion.SADNESS, -0.85, 0.42),
    "loss": (Emotion.SADNESS, -0.65, 0.38), "lost": (Emotion.SADNESS, -0.50, 0.38),
    "disappointed": (Emotion.SADNESS, -0.62, 0.35), "regret": (Emotion.SADNESS, -0.60, 0.38),
    "sorry": (Emotion.SADNESS, -0.35, 0.32), "hurt": (Emotion.SADNESS, -0.68, 0.48),
    "broken": (Emotion.SADNESS, -0.72, 0.40), "tired": (Emotion.SADNESS, -0.45, 0.18),
    "exhausted": (Emotion.SADNESS, -0.60, 0.20), "drained": (Emotion.SADNESS, -0.62, 0.20),
    "burnout": (Emotion.SADNESS, -0.75, 0.25), "burnt": (Emotion.SADNESS, -0.55, 0.30),
    "failed": (Emotion.SADNESS, -0.72, 0.45), "failure": (Emotion.SADNESS, -0.75, 0.45),
    "rejected": (Emotion.SADNESS, -0.78, 0.48), "missing": (Emotion.SADNESS, -0.45, 0.35),
    "homesick": (Emotion.SADNESS, -0.62, 0.35), "guilt": (Emotion.SADNESS, -0.65, 0.42),
    "ashamed": (Emotion.SADNESS, -0.70, 0.45),
    "bleak": (Emotion.SADNESS, -0.72, 0.25), "grim": (Emotion.SADNESS, -0.65, 0.35),
    "numb": (Emotion.SADNESS, -0.55, 0.12), "defeated": (Emotion.SADNESS, -0.72, 0.30),
    "pointless": (Emotion.SADNESS, -0.65, 0.28), "worthless": (Emotion.SADNESS, -0.82, 0.35),
    "isolated": (Emotion.SADNESS, -0.68, 0.28), "stuck": (Emotion.SADNESS, -0.50, 0.40),
    "flat": (Emotion.SADNESS, -0.40, 0.15), "heavy": (Emotion.SADNESS, -0.48, 0.25),

    # --- anger --------------------------------------------------------------
    "angry": (Emotion.ANGER, -0.75, 0.85), "mad": (Emotion.ANGER, -0.70, 0.80),
    "furious": (Emotion.ANGER, -0.88, 0.95), "rage": (Emotion.ANGER, -0.90, 0.95),
    "annoyed": (Emotion.ANGER, -0.55, 0.62), "irritated": (Emotion.ANGER, -0.58, 0.65),
    "frustrated": (Emotion.ANGER, -0.68, 0.72), "frustrating": (Emotion.ANGER, -0.68, 0.72),
    "hate": (Emotion.ANGER, -0.85, 0.80), "hated": (Emotion.ANGER, -0.85, 0.78),
    "disgusted": (Emotion.ANGER, -0.75, 0.62), "resent": (Emotion.ANGER, -0.70, 0.60),
    "unfair": (Emotion.ANGER, -0.62, 0.62), "betrayed": (Emotion.ANGER, -0.82, 0.72),
    "argument": (Emotion.ANGER, -0.55, 0.68), "fight": (Emotion.ANGER, -0.60, 0.78),
    "fought": (Emotion.ANGER, -0.58, 0.72), "yelled": (Emotion.ANGER, -0.65, 0.82),
    "ridiculous": (Emotion.ANGER, -0.55, 0.65), "stupid": (Emotion.ANGER, -0.62, 0.62),
    "terrible": (Emotion.ANGER, -0.72, 0.62), "awful": (Emotion.ANGER, -0.75, 0.62),
    "worst": (Emotion.ANGER, -0.80, 0.65), "sick": (Emotion.ANGER, -0.55, 0.48),
    "horrible": (Emotion.ANGER, -0.75, 0.60), "dreadful": (Emotion.ANGER, -0.72, 0.55),
    "fed": (Emotion.ANGER, -0.45, 0.55),

    # --- fear ---------------------------------------------------------------
    "afraid": (Emotion.FEAR, -0.70, 0.72), "scared": (Emotion.FEAR, -0.72, 0.78),
    "fear": (Emotion.FEAR, -0.75, 0.75), "terrified": (Emotion.FEAR, -0.88, 0.92),
    "anxious": (Emotion.FEAR, -0.65, 0.75), "anxiety": (Emotion.FEAR, -0.70, 0.75),
    "nervous": (Emotion.FEAR, -0.50, 0.72), "worried": (Emotion.FEAR, -0.60, 0.65),
    "worry": (Emotion.FEAR, -0.58, 0.65), "stressed": (Emotion.FEAR, -0.68, 0.78),
    "stress": (Emotion.FEAR, -0.65, 0.75), "panic": (Emotion.FEAR, -0.82, 0.92),
    "overwhelmed": (Emotion.FEAR, -0.72, 0.78), "pressure": (Emotion.FEAR, -0.50, 0.68),
    "deadline": (Emotion.FEAR, -0.35, 0.68), "uncertain": (Emotion.FEAR, -0.42, 0.52),
    "doubt": (Emotion.FEAR, -0.48, 0.48), "insecure": (Emotion.FEAR, -0.62, 0.58),
    "dread": (Emotion.FEAR, -0.78, 0.70), "risky": (Emotion.FEAR, -0.40, 0.62),
    "anxiously": (Emotion.FEAR, -0.62, 0.75),

    # --- surprise -----------------------------------------------------------
    "surprised": (Emotion.SURPRISE, 0.25, 0.78), "shocked": (Emotion.SURPRISE, -0.20, 0.88),
    "unexpected": (Emotion.SURPRISE, 0.10, 0.65), "sudden": (Emotion.SURPRISE, -0.05, 0.68),
    "wow": (Emotion.SURPRISE, 0.45, 0.80), "whoa": (Emotion.SURPRISE, 0.30, 0.80),
    "unbelievable": (Emotion.SURPRISE, 0.20, 0.78), "astonished": (Emotion.SURPRISE, 0.35, 0.82),
    "random": (Emotion.SURPRISE, 0.05, 0.50),

    # --- love / affection ---------------------------------------------------
    "love": (Emotion.LOVE, 0.88, 0.62), "loved": (Emotion.LOVE, 0.85, 0.55),
    "adore": (Emotion.LOVE, 0.85, 0.60), "care": (Emotion.LOVE, 0.62, 0.35),
    "friend": (Emotion.LOVE, 0.55, 0.35), "friends": (Emotion.LOVE, 0.58, 0.40),
    "family": (Emotion.LOVE, 0.60, 0.35), "mom": (Emotion.LOVE, 0.50, 0.35),
    "dad": (Emotion.LOVE, 0.50, 0.35), "sister": (Emotion.LOVE, 0.48, 0.32),
    "brother": (Emotion.LOVE, 0.48, 0.32), "together": (Emotion.LOVE, 0.55, 0.42),
    "hug": (Emotion.LOVE, 0.72, 0.48), "miss": (Emotion.LOVE, -0.25, 0.45),
    "support": (Emotion.LOVE, 0.58, 0.38), "kind": (Emotion.LOVE, 0.62, 0.32),
    "trust": (Emotion.LOVE, 0.65, 0.35), "appreciate": (Emotion.LOVE, 0.70, 0.40),
}
# fmt: on

INTENSIFIERS: dict[str, float] = {
    "very": 1.35, "really": 1.30, "so": 1.25, "extremely": 1.55, "incredibly": 1.50,
    "insanely": 1.55, "super": 1.35, "totally": 1.30, "absolutely": 1.45,
    "completely": 1.40, "utterly": 1.45, "deeply": 1.40, "quite": 1.15, "pretty": 1.12,
    "kinda": 0.70, "sorta": 0.70, "slightly": 0.60, "somewhat": 0.70, "barely": 0.45,
    "hardly": 0.45, "a bit": 0.70, "little": 0.70,
}

NEGATIONS: frozenset[str] = frozenset(
    """not no never none nobody nothing neither nowhere cannot cant can't dont don't
    doesnt doesn't didnt didn't wont won't wouldnt wouldn't shouldnt shouldn't isnt
    isn't arent aren't wasnt wasn't werent weren't aint ain't without hardly barely
    scarcely""".split()
)

CONTRASTIVES: frozenset[str] = frozenset({"but", "however", "though", "although", "yet"})

EMOJI_AFFECT: dict[str, tuple[Emotion, float, float]] = {
    "😀": (Emotion.JOY, 0.75, 0.65), "😃": (Emotion.JOY, 0.78, 0.70),
    "😄": (Emotion.JOY, 0.80, 0.72), "😁": (Emotion.JOY, 0.78, 0.72),
    "😊": (Emotion.JOY, 0.72, 0.45), "🙂": (Emotion.JOY, 0.55, 0.35),
    "😂": (Emotion.JOY, 0.80, 0.85), "🤣": (Emotion.JOY, 0.82, 0.88),
    "🥳": (Emotion.JOY, 0.85, 0.88), "🎉": (Emotion.JOY, 0.82, 0.85),
    "✨": (Emotion.JOY, 0.60, 0.55), "🔥": (Emotion.JOY, 0.62, 0.80),
    "❤️": (Emotion.LOVE, 0.88, 0.62), "😍": (Emotion.LOVE, 0.85, 0.75),
    "🥰": (Emotion.LOVE, 0.85, 0.60), "🤗": (Emotion.LOVE, 0.72, 0.55),
    "😢": (Emotion.SADNESS, -0.72, 0.42), "😭": (Emotion.SADNESS, -0.80, 0.65),
    "😞": (Emotion.SADNESS, -0.68, 0.32), "😔": (Emotion.SADNESS, -0.62, 0.28),
    "💔": (Emotion.SADNESS, -0.85, 0.55), "😴": (Emotion.SADNESS, -0.25, 0.10),
    "😡": (Emotion.ANGER, -0.85, 0.90), "😠": (Emotion.ANGER, -0.75, 0.80),
    "🤬": (Emotion.ANGER, -0.90, 0.95), "🙄": (Emotion.ANGER, -0.45, 0.50),
    "😰": (Emotion.FEAR, -0.72, 0.80), "😨": (Emotion.FEAR, -0.75, 0.82),
    "😱": (Emotion.FEAR, -0.70, 0.92), "😬": (Emotion.FEAR, -0.40, 0.62),
    "😳": (Emotion.SURPRISE, 0.05, 0.75), "😮": (Emotion.SURPRISE, 0.15, 0.75),
}
