"""Time helpers.

SQLite drops tzinfo on round-trip, so anything read back from the database has
to be re-attached to UTC before it is compared with `datetime.now(timezone.utc)`.
Every service goes through :func:`as_utc` instead of doing this ad hoc.
"""

from __future__ import annotations

from datetime import datetime, timezone


def utcnow() -> datetime:
    return datetime.now(tz=timezone.utc)


def as_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def hours_since(value: datetime | None, *, now: datetime | None = None) -> float:
    reference = now or utcnow()
    moment = as_utc(value)
    if moment is None:
        return 0.0
    return max(0.0, (reference - moment).total_seconds() / 3600.0)


def humanize_age(value: datetime | None, *, now: datetime | None = None) -> str:
    """Render an age the way a person would say it — used inside prompts."""
    hours = hours_since(value, now=now)
    if hours < 1:
        return "just now"
    if hours < 24:
        return f"{int(hours)}h ago"
    days = hours / 24
    if days < 7:
        return f"{int(days)}d ago"
    if days < 30:
        return f"{int(days / 7)}w ago"
    if days < 365:
        return f"{int(days / 30)}mo ago"
    return f"{days / 365:.1f}y ago"
