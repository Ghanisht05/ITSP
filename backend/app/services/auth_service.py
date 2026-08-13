"""Registration, login and current-user resolution."""

from __future__ import annotations

from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.exceptions import AuthenticationError, ConflictError
from app.core.security import create_access_token, hash_password, verify_password
from app.models.user import User
from app.repositories.user_repository import ProfileRepository, UserRepository


class AuthService:
    def __init__(self, session: Session) -> None:
        self.session = session
        self.users = UserRepository(session)
        self.profiles = ProfileRepository(session)

    def register(self, *, email: str, full_name: str, password: str) -> User:
        email = email.lower().strip()
        if self.users.email_exists(email):
            raise ConflictError("An account with that email already exists.")

        user = self.users.add(
            User(
                email=email,
                full_name=full_name.strip(),
                hashed_password=hash_password(password),
            )
        )
        # Every user has a profile from the moment they exist, so nothing
        # downstream has to branch on "profile might be None".
        self.profiles.get_or_create(user.id, display_name=user.full_name)
        return user

    def authenticate(self, *, email: str, password: str) -> User:
        user = self.users.get_by_email(email)
        if user is None or not verify_password(password, user.hashed_password):
            # Deliberately identical message for both cases — do not leak which
            # emails are registered.
            raise AuthenticationError("Incorrect email or password.")
        if not user.is_active:
            raise AuthenticationError("This account has been deactivated.")
        return user

    def issue_token(self, user: User) -> tuple[str, int]:
        settings = get_settings()
        token = create_access_token(user.id, extra_claims={"email": user.email})
        return token, settings.access_token_expire_minutes * 60
