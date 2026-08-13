"""Shared FastAPI dependencies."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Header
from sqlalchemy.orm import Session

from app.core.exceptions import AuthenticationError
from app.core.security import decode_access_token
from app.db.session import get_db
from app.models.user import User
from app.repositories.user_repository import UserRepository

DbSession = Annotated[Session, Depends(get_db)]


def get_current_user(
    session: DbSession,
    authorization: Annotated[str | None, Header()] = None,
) -> User:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise AuthenticationError("Missing bearer token.")

    payload = decode_access_token(authorization.split(" ", 1)[1].strip())
    if payload is None:
        raise AuthenticationError("Invalid or expired token.")

    try:
        user_id = int(payload["sub"])
    except (KeyError, TypeError, ValueError):
        raise AuthenticationError("Malformed token.") from None

    user = UserRepository(session).get(user_id)
    if user is None or not user.is_active:
        raise AuthenticationError("Account no longer exists or is inactive.")
    return user


CurrentUser = Annotated[User, Depends(get_current_user)]
