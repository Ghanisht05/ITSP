"""Domain-level exceptions.

Services raise these; the API layer translates them into HTTP responses in a
single exception handler (`app.main`). Keeping HTTP out of the service layer is
what lets the same services be driven from the CLI and from tests.
"""

from __future__ import annotations


class DomainError(Exception):
    """Base class for all expected, user-facing failures."""

    status_code: int = 400
    code: str = "domain_error"

    def __init__(self, message: str, *, details: dict | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class NotFoundError(DomainError):
    status_code = 404
    code = "not_found"


class ConflictError(DomainError):
    status_code = 409
    code = "conflict"


class ValidationError(DomainError):
    status_code = 422
    code = "validation_error"


class AuthenticationError(DomainError):
    status_code = 401
    code = "authentication_error"


class PermissionDeniedError(DomainError):
    status_code = 403
    code = "permission_denied"


class ProviderError(DomainError):
    """An upstream AI provider failed or is misconfigured."""

    status_code = 502
    code = "provider_error"
