"""Optional dataset-backed expansion of the affect lexicon.

The built-in lexicon is ~150 hand-curated entries chosen for the vocabulary of
personal journalling. That covers conversational text well and costs nothing,
but it has a hard ceiling: any word not in it is invisible. NRC-VAD adds ~20k.

This module loads much larger public lexicons *if present on disk* and merges
them underneath the curated entries. Curated values always win on conflict —
they were tuned for this domain, and a general-purpose norm for "sick" or
"deadline" is often wrong in a chat context.

    python -m app.cli lexicon --help

Nothing here runs at import time and nothing downloads automatically; a missing
file is a silent no-op, so the analyzer behaves identically on a clean clone.

Supported formats
-----------------
``nrc_vad``   NRC VAD Lexicon — TSV: ``word\\tvalence\\tarousal\\tdominance``,
              values in [0,1]. Free for research use (Saif M. Mohammad, NRC).
``nrc_emotion`` NRC Emotion Lexicon (EmoLex) — TSV: ``word\\temotion\\t0|1``.
``vader``     VADER lexicon — TSV: ``token\\tmean\\tstd\\t[ratings]``, mean in
              [-4,4]. MIT licensed.
``simple``    ``word,valence,arousal,emotion`` CSV, for your own additions.
"""

from __future__ import annotations

import csv
from pathlib import Path

from app.core.config import BACKEND_ROOT
from app.core.logging import get_logger
from app.models.enums import Emotion

logger = get_logger(__name__)

LEXICON_DIR = BACKEND_ROOT / "data" / "lexicons"

#: EmoLex's eight Plutchik categories mapped onto the seven this project models.
#: anticipation/trust have no direct slot; trust reads closest to affection and
#: anticipation to arousal without valence, so it is dropped rather than forced.
_EMOLEX_MAP: dict[str, Emotion] = {
    "joy": Emotion.JOY,
    "sadness": Emotion.SADNESS,
    "anger": Emotion.ANGER,
    "fear": Emotion.FEAR,
    "surprise": Emotion.SURPRISE,
    "trust": Emotion.LOVE,
    "disgust": Emotion.ANGER,
}

#: Below this |valence| a word carries no usable affect signal; including it
#: only dilutes the weighted mean with near-zero votes.
_MIN_ABS_VALENCE = 0.18


def _emotion_for(valence: float, arousal: float) -> Emotion:
    """Assign a category from VAD coordinates.

    A crude but defensible quadrant split: VAD lexicons give no category, and
    the alternative — leaving everything neutral — would waste the valence
    signal the lexicon does provide.
    """
    if valence >= 0.18:
        return Emotion.LOVE if arousal < 0.4 else Emotion.JOY
    if valence <= -0.18:
        if arousal > 0.66:
            return Emotion.ANGER
        if arousal > 0.42:
            return Emotion.FEAR
        return Emotion.SADNESS
    return Emotion.NEUTRAL


def load_nrc_vad(path: Path) -> dict[str, tuple[Emotion, float, float]]:
    """NRC VAD: word \\t valence \\t arousal \\t dominance, all in [0, 1]."""
    entries: dict[str, tuple[Emotion, float, float]] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.reader(handle, delimiter="\t"):
            if len(row) < 3:
                continue
            word = row[0].strip().lower()
            if not word.isalpha():
                continue
            try:
                # [0,1] → [-1,1]; arousal stays [0,1].
                valence = float(row[1]) * 2.0 - 1.0
                arousal = float(row[2])
            except ValueError:
                continue
            if abs(valence) < _MIN_ABS_VALENCE:
                continue
            entries[word] = (_emotion_for(valence, arousal), round(valence, 3), round(arousal, 3))
    return entries


def load_nrc_emotion(path: Path) -> dict[str, tuple[Emotion, float, float]]:
    """NRC EmoLex: word \\t emotion \\t 0|1 (one row per word/emotion pair)."""
    associations: dict[str, list[str]] = {}
    polarity: dict[str, int] = {}

    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.reader(handle, delimiter="\t"):
            if len(row) < 3:
                continue
            word, label, flag = row[0].strip().lower(), row[1].strip().lower(), row[2].strip()
            if flag != "1" or not word.isalpha():
                continue
            if label == "positive":
                polarity[word] = polarity.get(word, 0) + 1
            elif label == "negative":
                polarity[word] = polarity.get(word, 0) - 1
            elif label in _EMOLEX_MAP:
                associations.setdefault(word, []).append(label)

    entries: dict[str, tuple[Emotion, float, float]] = {}
    for word, labels in associations.items():
        emotion = _EMOLEX_MAP[labels[0]]
        sign = polarity.get(word, 0)
        # EmoLex is binary, so magnitudes are conservative — a flag says "this
        # word relates to anger", not "how angry".
        valence = 0.55 * (1 if sign > 0 else -1 if sign < 0 else 0)
        if valence == 0:
            valence = 0.45 if emotion in {Emotion.JOY, Emotion.LOVE} else -0.45
        arousal = {
            Emotion.ANGER: 0.78,
            Emotion.FEAR: 0.72,
            Emotion.SURPRISE: 0.75,
            Emotion.JOY: 0.6,
            Emotion.LOVE: 0.5,
            Emotion.SADNESS: 0.32,
        }.get(emotion, 0.4)
        entries[word] = (emotion, round(valence, 3), arousal)
    return entries


def load_vader(path: Path) -> dict[str, tuple[Emotion, float, float]]:
    """VADER: token \\t mean-sentiment \\t stddev \\t [raw ratings]."""
    entries: dict[str, tuple[Emotion, float, float]] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.reader(handle, delimiter="\t"):
            if len(row) < 2:
                continue
            word = row[0].strip().lower()
            if not word.isalpha():
                continue
            try:
                valence = float(row[1]) / 4.0  # [-4,4] → [-1,1]
            except ValueError:
                continue
            if abs(valence) < _MIN_ABS_VALENCE:
                continue
            arousal = min(1.0, 0.3 + abs(valence) * 0.5)
            entries[word] = (_emotion_for(valence, arousal), round(valence, 3), round(arousal, 3))
    return entries


def load_simple(path: Path) -> dict[str, tuple[Emotion, float, float]]:
    """Your own additions: word,valence,arousal,emotion."""
    entries: dict[str, tuple[Emotion, float, float]] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            word = (row.get("word") or "").strip().lower()
            if not word:
                continue
            try:
                valence = float(row.get("valence", 0))
                arousal = float(row.get("arousal", 0.4))
            except ValueError:
                continue
            try:
                emotion = Emotion(str(row.get("emotion", "")).strip().lower())
            except ValueError:
                emotion = _emotion_for(valence, arousal)
            entries[word] = (emotion, valence, arousal)
    return entries


LOADERS = {
    "nrc_vad": load_nrc_vad,
    "nrc_emotion": load_nrc_emotion,
    "vader": load_vader,
    "simple": load_simple,
}

#: Filename → format. Drop a file with one of these names into
#: `backend/data/lexicons/` and it is picked up on next start.
KNOWN_FILES = {
    "nrc-vad.tsv": "nrc_vad",
    "NRC-VAD-Lexicon.txt": "nrc_vad",
    "nrc-emotion.tsv": "nrc_emotion",
    "NRC-Emotion-Lexicon-Wordlevel-v0.92.txt": "nrc_emotion",
    "vader_lexicon.txt": "vader",
    "custom.csv": "simple",
}


def discover(directory: Path | None = None) -> list[tuple[Path, str]]:
    directory = directory or LEXICON_DIR
    if not directory.exists():
        return []
    return [
        (directory / name, fmt)
        for name, fmt in KNOWN_FILES.items()
        if (directory / name).is_file()
    ]


def load_all(directory: Path | None = None) -> dict[str, tuple[Emotion, float, float]]:
    """Merge every recognised lexicon found on disk.

    Returns an empty dict when nothing is installed — the caller keeps its
    curated entries and the analyzer is unchanged.
    """
    merged: dict[str, tuple[Emotion, float, float]] = {}
    for path, fmt in discover(directory):
        try:
            entries = LOADERS[fmt](path)
        except Exception as exc:
            logger.warning("Could not read lexicon %s (%s): %s", path.name, fmt, exc)
            continue
        # Earlier files win, so ordering in KNOWN_FILES is the precedence order.
        for word, value in entries.items():
            merged.setdefault(word, value)
        logger.info("Loaded %d entries from %s (%s).", len(entries), path.name, fmt)
    return merged
