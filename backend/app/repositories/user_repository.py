"""User, profile and writing-sample persistence."""

from __future__ import annotations

from sqlalchemy import select

from app.models.user import PersonalityProfile, User, WritingSample
from app.repositories.base import BaseRepository


class UserRepository(BaseRepository[User]):
    model = User

    def get_by_email(self, email: str) -> User | None:
        return self.session.execute(
            select(User).where(User.email == email.lower().strip())
        ).scalar_one_or_none()

    def email_exists(self, email: str) -> bool:
        return self.get_by_email(email) is not None


class ProfileRepository(BaseRepository[PersonalityProfile]):
    model = PersonalityProfile

    def get_for_user(self, user_id: int) -> PersonalityProfile | None:
        return self.session.execute(
            select(PersonalityProfile).where(PersonalityProfile.user_id == user_id)
        ).scalar_one_or_none()

    def get_or_create(self, user_id: int, display_name: str = "") -> PersonalityProfile:
        profile = self.get_for_user(user_id)
        if profile is None:
            profile = PersonalityProfile(user_id=user_id, display_name=display_name)
            self.add(profile)
        return profile


class WritingSampleRepository(BaseRepository[WritingSample]):
    model = WritingSample

    def list_for_user(self, user_id: int) -> list[WritingSample]:
        return list(
            self.session.execute(
                select(WritingSample)
                .where(WritingSample.user_id == user_id)
                .order_by(WritingSample.id.desc())
            ).scalars()
        )
