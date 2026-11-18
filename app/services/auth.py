"""Authentication service: email/password and registered OAuth 2 identity providers.

This module is deliberately backend-only. It owns credential hashing, session
tokens, and provider-aware user provisioning. It does not render UI or make
HTTP decisions about redirects; it exposes deterministic API shapes for the
Flask blueprint that owns the HTTP routes.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import time
from typing import Iterable

from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import check_password_hash, generate_password_hash

db = SQLAlchemy()


# ---------------------------------------------------------------------------
# Provider model
#
# A registered OAuth 2 provider is identified by a stable key and carries the
# metadata needed to create a *backend-only* user identity without ever storing
# raw provider tokens. The identity returned by the provider is bridged to a
# local session only after a successful exchange and optional linkage with a
# local account.
# ---------------------------------------------------------------------------

PROVIDER_MODEL = {
    "google": {
        "client_id_env": "OAUTH_GOOGLE_CLIENT_ID",
        "client_secret_env": "OAUTH_GOOGLE_CLIENT_SECRET",
        "auth_endpoint": "https://accounts.google.com/o/oauth2/auth",
        "token_endpoint": "https://oauth2.googleapis.com/token",
        "userinfo_endpoint": "https://www.googleapis.com/oauth2/v2/userinfo",
        "email_scope": "https://www.googleapis.com/auth/userinfo.email",
        "profile_scope": "https://www.googleapis.com/auth/userinfo.profile",
    },
    "github": {
        "client_id_env": "OAUTH_GITHUB_CLIENT_ID",
        "client_secret_env": "OAUTH_GITHUB_CLIENT_SECRET",
        "auth_endpoint": "https://github.com/login/oauth/authorize",
        "token_endpoint": "https://github.com/login/oauth/access_token",
        "userinfo_endpoint": "https://api.github.com/user",
        "email_scope": "user:email",
        "profile_scope": "",
    },
}

# Default allowed upstream scopes per provider. Host applications may override
# these by providing their own provider mapping; this module only consumes the
# final, resolved provider definition.
DEFAULT_PROVIDER_SCOPES = {
    "google": ["openid", "profile", "email"],
    "github": ["user:email"],
}


def _sha256_hex(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _hmac_hex(value: str, key: str) -> str:
    return hmac.new(
        key.encode("utf-8"), value.encode("utf-8"), hashlib.sha256
    ).hexdigest()


class AuthServiceError(ValueError):
    """Base class for authentication-service failures."""


class UnknownProviderError(AuthServiceError):
    def __init__(self, provider: str) -> None:
        super().__init__(f"unknown OAuth provider: {provider}")
        self.provider = provider


class MissingProviderCredentialsError(AuthServiceError):
    def __init__(self, provider: str, keys: Iterable[str]) -> None:
        super().__init__(
            f"missing OAuth credentials for {provider}: {', '.join(keys)}"
        )
        self.provider = provider
        self.missing_keys = list(keys)


class UserExistsError(AuthServiceError):
    def __init__(self, identifier: str) -> None:
        super().__init__(f"user already exists: {identifier}")
        self.identifier = identifier


class InvalidCredentialsError(AuthServiceError):
    def __init__(self) -> None:
        super().__init__("invalid email or password")


class InvalidOauthStateError(AuthServiceError):
    def __init__(self) -> None:
        super().__init__("invalid or expired OAuth state")


class InvalidOauthCodeError(AuthServiceError):
    def __init__(self) -> None:
        super().__init__("invalid OAuth authorization code")


class OauthExchangeError(AuthServiceError):
    def __init__(self, provider: str, reason: str) -> None:
        super().__init__(f"OAuth exchange failed for {provider}: {reason}")
        self.provider = provider
        self.reason = reason


# ---------------------------------------------------------------------------
# Credential helpers
# ---------------------------------------------------------------------------

def hash_password(password: str) -> str:
    if not password:
        raise AuthServiceError("password is required")
    return generate_password_hash(password)


def verify_password(password: str, stored: str) -> bool:
    if not password or not stored:
        return False
    return check_password_hash(stored, password)


# ---------------------------------------------------------------------------
# Session/token helpers
# ---------------------------------------------------------------------------

SESSION_TTL_SECONDS = 60 * 60 * 24 * 7


def _session_signing_key() -> str:
    """Return the stable key used to sign/verify session tokens."""
    try:
        from flask import current_app

        secret = current_app.config.get("SECRET_KEY")
    except RuntimeError:  # outside an app context
        secret = None
    return secret or "serpent-snap-session-fallback-key"


def create_session_token(
    email: str,
    provider: str | None = None,
    user_id: str | int | None = None,
) -> str:
    issued_at = int(_utc_now_seconds())
    expires_at = issued_at + SESSION_TTL_SECONDS
    user_part = "" if user_id is None else str(user_id)
    parts = [email, provider or "", user_part, str(issued_at), str(expires_at)]
    payload = "|".join(parts)
    signature = _hmac_hex(payload, _session_signing_key())
    return f"{payload}.{signature}"


def parse_session_token(token: str) -> dict[str, str | None]:
    try:
        payload, signature = token.rsplit(".", 1)
    except ValueError as exc:
        raise AuthServiceError("invalid session token") from exc

    expected = _hmac_hex(payload, _session_signing_key())
    if not hmac.compare_digest(signature, expected):
        raise AuthServiceError("invalid session token")

    parts = payload.split("|")
    email = parts[0] if len(parts) > 0 and parts[0] else None
    provider = parts[1] if len(parts) > 1 and parts[1] else None
    user_id = parts[2] if len(parts) > 2 and parts[2] else None
    expires_at = parts[4] if len(parts) > 4 and parts[4] else None

    if expires_at is not None and is_token_expired(float(expires_at)):
        raise AuthServiceError("expired session token")

    return {"email": email, "provider": provider, "user_id": user_id, "expires_at": expires_at}


def create_code_challenge(verifier: str, challenge_method: str = "S256") -> str:
    if challenge_method != "S256":
        raise AuthServiceError("unsupported PKCE challenge method")
    digest = hashlib.sha256(verifier.encode("utf-8")).digest()
    return secrets.token_urlsafe(len(digest))


def create_oauth_state() -> str:
    return secrets.token_urlsafe(32)


def _utc_now_seconds() -> float:
    return time.time()


def is_token_expired(expires_at: float) -> bool:
    return _utc_now_seconds() >= expires_at


class User(db.Model):  # type: ignore[no-redef]
    __tablename__ = "user"

    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(254), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    provider = db.Column(db.String(32), nullable=False, default="local")
    provider_id = db.Column(db.String(255), nullable=False, default="")
    display_name = db.Column(db.String(128), nullable=False, default="")
    created_at = db.Column(db.Float, nullable=False)
    updated_at = db.Column(db.Float, nullable=False)

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return f"<User {self.email}>"


class OAuthState(db.Model):  # type: ignore[no-redef]
    __tablename__ = "oauth_state"

    id = db.Column(db.Integer, primary_key=True)
    provider = db.Column(db.String(32), nullable=False)
    state = db.Column(db.String(255), unique=True, nullable=False)
    verifier = db.Column(db.String(255), nullable=False)
    challenge = db.Column(db.String(255), nullable=False, default="")
    created_at = db.Column(db.Float, nullable=False)


class OAuthAccessToken(db.Model):  # type: ignore[no-redef]
    __tablename__ = "oauth_access_token"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    provider = db.Column(db.String(32), nullable=False)
    token_hash = db.Column(db.String(255), unique=True, nullable=False)
    refresh_at = db.Column(db.Float, nullable=False)
    created_at = db.Column(db.Float, nullable=False)

    user = db.relationship("User", backref=db.backref("oauth_tokens", lazy="select"))


def session_db() -> SQLAlchemy:
    from flask import current_app

    return current_app.extensions["sqlalchemy"]


def _db() -> SQLAlchemy:
    return session_db()
