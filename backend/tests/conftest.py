"""Test fixtures.

Each test module gets a throwaway SQLite file and a fresh provider registry, so
no test can be affected by another's memories, embeddings or cached indexes.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest

# Must be set before app.core.config is imported anywhere.
_TMP_DIR = Path(tempfile.mkdtemp(prefix="twin-tests-"))
os.environ["DATABASE_URL"] = f"sqlite:///{(_TMP_DIR / 'test.db').as_posix()}"
os.environ["ENVIRONMENT"] = "test"
os.environ["SECRET_KEY"] = "test-secret-key"
os.environ["LLM_PROVIDER"] = "mock"
os.environ["EMBEDDING_PROVIDER"] = "hashing"
os.environ["REFLECTION_MIN_MEMORIES"] = "6"

from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from app.ai import registry  # noqa: E402
from app.db.base import Base  # noqa: E402
from app.db.session import get_engine, session_scope  # noqa: E402
from app.main import create_app  # noqa: E402
from app.models.user import User  # noqa: E402
from app.services.auth_service import AuthService  # noqa: E402


@pytest.fixture(autouse=True)
def clean_database() -> Iterator[None]:
    import app.models  # noqa: F401  (register mappers)

    Base.metadata.drop_all(bind=get_engine())
    Base.metadata.create_all(bind=get_engine())
    registry.get_vector_store().invalidate_all()  # type: ignore[attr-defined]
    yield


@pytest.fixture
def session() -> Iterator[Session]:
    with session_scope() as db:
        yield db


@pytest.fixture
def user(session: Session) -> User:
    return AuthService(session).register(
        email="test@example.com", full_name="Test User", password="password123"
    )


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(create_app()) as test_client:
        yield test_client


@pytest.fixture
def auth_client(client: TestClient) -> TestClient:
    response = client.post(
        "/api/v1/auth/register",
        json={
            "email": "api@example.com",
            "full_name": "API User",
            "password": "password123",
        },
    )
    assert response.status_code == 201, response.text
    token = response.json()["access_token"]
    client.headers.update({"Authorization": f"Bearer {token}"})
    return client
