"""Registration, login and session identity."""

from __future__ import annotations

from fastapi import APIRouter, status

from app.api.deps import CurrentUser, DbSession
from app.schemas.auth import (
    LoginRequest,
    RegisterRequest,
    TokenResponse,
    UserResponse,
)
from app.services.auth_service import AuthService

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
def register(payload: RegisterRequest, session: DbSession) -> TokenResponse:
    service = AuthService(session)
    user = service.register(
        email=payload.email, full_name=payload.full_name, password=payload.password
    )
    token, expires_in = service.issue_token(user)
    return TokenResponse(
        access_token=token, expires_in=expires_in, user=UserResponse.model_validate(user)
    )


@router.post("/login", response_model=TokenResponse)
def login(payload: LoginRequest, session: DbSession) -> TokenResponse:
    service = AuthService(session)
    user = service.authenticate(email=payload.email, password=payload.password)
    token, expires_in = service.issue_token(user)
    return TokenResponse(
        access_token=token, expires_in=expires_in, user=UserResponse.model_validate(user)
    )


@router.get("/me", response_model=UserResponse)
def me(user: CurrentUser) -> UserResponse:
    return UserResponse.model_validate(user)
