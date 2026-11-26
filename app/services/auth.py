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

# Short-lived signed access credential. The effective TTL comes from the
# application config (`JWT_EXPIRATION_SECONDS`) so the value is centrally
# managed; this constant is only the fallback outside an app context.
ACCESS_TOKEN_TTL_SECONDS = 60 * 60

# Absolute lifetime of a refresh-token family. Rotation never extends it.
REFRESH_TOKEN_TTL_SECONDS = 60 * 60 * 24 * 30

ACCESS_TOKEN_KIND = "access"


def _config_int(key: str, default: int) -> int:
    try:
        from flask import current_app

        value = current_app.config.get(key)
    except RuntimeError:  # outside an app context
        value = None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default


def access_ttl_seconds() -> int:
    return _config_int("JWT_EXPIRATION_SECONDS", ACCESS_TOKEN_TTL_SECONDS)


def refresh_ttl_seconds() -> int:
    return _config_int("REFRESH_TOKEN_TTL_SECONDS", REFRESH_TOKEN_TTL_SECONDS)


def _signing_key() -> str:
    """Return the stable key used to sign/verify access tokens."""
    try:
        from flask import current_app

        secret = current_app.config.get("SECRET_KEY")
    except RuntimeError:  # outside an app context
        secret = None
    return secret or "serpent-snap-session-fallback-key"


# Backwards-compatible alias for code that still imports the old name.
def _session_signing_key() -> str:
    return _signing_key()


def create_access_token(
    email: str,
    provider: str | None = None,
    user_id: str | int | None = None,
    session_id: str | None = None,
    ttl_seconds: int | None = None,
) -> str:
    """Create a short-lived, stateless signed access token."""
    issued_at = int(_utc_now_seconds())
    expires_at = issued_at + (ttl_seconds or access_ttl_seconds())
    user_part = "" if user_id is None else str(user_id)
    parts = [
        ACCESS_TOKEN_KIND,
        email,
        provider or "",
        user_part,
        str(issued_at),
        str(expires_at),
        session_id or "",
        secrets.token_hex(8),
    ]
    payload = "|".join(parts)
    signature = _hmac_hex(payload, _signing_key())
    return f"{payload}.{signature}"


def parse_access_token(token: str) -> dict[str, str | None]:
    """Validate signature, kind and expiry of an access token."""
    try:
        payload, signature = token.rsplit(".", 1)
    except (AttributeError, ValueError) as exc:
        raise AuthServiceError("invalid access token") from exc

    expected = _hmac_hex(payload, _signing_key())
    if not hmac.compare_digest(signature, expected):
        raise AuthServiceError("invalid access token")

    parts = payload.split("|")
    if len(parts) != 8 or parts[0] != ACCESS_TOKEN_KIND:
        raise AuthServiceError("invalid access token")

    email = parts[1] or None
    provider = parts[2] or None
    user_id = parts[3] or None
    expires_at = parts[5] or None
    session_id = parts[6] or None

    try:
        expired = expires_at is None or is_token_expired(float(expires_at))
    except ValueError as exc:
        raise AuthServiceError("invalid access token") from exc
    if expired:
        raise AuthServiceError("expired access token")

    return {
        "kind": ACCESS_TOKEN_KIND,
        "email": email,
        "provider": provider,
        "user_id": user_id,
        "session_id": session_id,
        "jti": parts[7] or None,
        "expires_at": expires_at,
    }


# Deprecated aliases. Session tokens are now access tokens; refresh credentials
# are opaque random values managed by the functions below.
def create_session_token(
    email: str,
    provider: str | None = None,
    user_id: str | int | None = None,
    session_id: str | None = None,
) -> str:
    return create_access_token(email, provider, user_id, session_id)


def parse_session_token(token: str) -> dict[str, str | None]:
    return parse_access_token(token)


# ---------------------------------------------------------------------------
# Refresh-token storage and rotation
# ---------------------------------------------------------------------------

def _hash_refresh_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def create_refresh_token(user, session_id: str | None = None):
    """Mint an opaque refresh token and persist only its hash.

    Returns ``(raw_token, session_id, expires_at)``. The absolute expiry is
    fixed at creation time and is never extended by rotation.
    """
    raw_token = secrets.token_urlsafe(32)
    family = session_id or secrets.token_urlsafe(16)
    now = _utc_now_seconds()
    expires_at = now + refresh_ttl_seconds()
    row = AuthRefreshToken(
        user_id=user.id,
        session_id=family,
        token_hash=_hash_refresh_token(raw_token),
        created_at=now,
        expires_at=expires_at,
        rotated_at=None,
        revoked_at=None,
    )
    sqlalchemy = _db()
    sqlalchemy.session.add(row)
    sqlalchemy.session.commit()
    return raw_token, family, expires_at


def issue_token_pair(user, session_id: str | None = None) -> dict[str, object]:
    """Issue an access token plus a new refresh-token family credential."""
    raw_refresh, family, refresh_expires_at = create_refresh_token(user, session_id)
    access_expires_in = access_ttl_seconds()
    access_token = create_access_token(user.email, user.provider, user.id, family)
    return {
        "access_token": access_token,
        "access_expires_at": _utc_now_seconds() + access_expires_in,
        "access_expires_in": access_expires_in,
        "refresh_token": raw_refresh,
        "refresh_expires_at": refresh_expires_at,
        "refresh_expires_in": int(refresh_expires_at - _utc_now_seconds()),
        "session_id": family,
    }


def rotate_refresh_token(raw_token: str):
    """Consume a refresh token and return ``(raw_token, session_id, expires_at)``.

    Raises ``AuthServiceError`` for unknown, expired, rotated or revoked
    credentials. Reuse of an already-rotated token revokes the whole family.
    """
    if not isinstance(raw_token, str) or not raw_token:
        raise AuthServiceError("invalid refresh token")

    sqlalchemy = _db()
    session = sqlalchemy.session
    row = (
        session.query(AuthRefreshToken)
        .filter(AuthRefreshToken.token_hash == _hash_refresh_token(raw_token))
        .one_or_none()
    )
    now = _utc_now_seconds()
    if row is None:
        raise AuthServiceError("invalid refresh token")
    if row.revoked_at is not None:
        raise AuthServiceError("revoked refresh token")
    if row.rotated_at is not None:
        # A consumed credential was presented again: assume theft and kill
        # every credential in the family, including the legitimate one.
        _revoke_family(session, row.session_id, now)
        session.commit()
        raise AuthServiceError("refresh token reuse detected")
    if now >= row.expires_at:
        raise AuthServiceError("expired refresh token")

    user = session.get(User, row.user_id)
    if user is None:
        _revoke_family(session, row.session_id, now)
        session.commit()
        raise AuthServiceError("invalid refresh token")

    row.rotated_at = now
    new_raw = secrets.token_urlsafe(32)
    new_row = AuthRefreshToken(
        user_id=row.user_id,
        session_id=row.session_id,
        token_hash=_hash_refresh_token(new_raw),
        created_at=now,
        expires_at=row.expires_at,
        rotated_at=None,
        revoked_at=None,
    )
    session.add(new_row)
    session.commit()
    return new_raw, row.session_id, row.expires_at


def _revoke_family(session, session_id: str, now: float) -> int:
    return int(
        session.query(AuthRefreshToken)
        .filter(
            AuthRefreshToken.session_id == session_id,
            AuthRefreshToken.revoked_at.is_(None),
        )
        .update({"revoked_at": now}, synchronize_session=False)
    )


def revoke_refresh_token(raw_token: str) -> bool:
    """Revoke the family that owns this refresh token. Returns True if found."""
    if not isinstance(raw_token, str) or not raw_token:
        return False
    sqlalchemy = _db()
    session = sqlalchemy.session
    row = (
        session.query(AuthRefreshToken)
        .filter(AuthRefreshToken.token_hash == _hash_refresh_token(raw_token))
        .one_or_none()
    )
    if row is None:
        return False
    _revoke_family(session, row.session_id, _utc_now_seconds())
    session.commit()
    return True


def revoke_user_refresh_tokens(user_id: int) -> int:
    """Revoke every refresh family owned by a user (e.g. logout-all)."""
    sqlalchemy = _db()
    session = sqlalchemy.session
    count = (
        session.query(AuthRefreshToken)
        .filter(
            AuthRefreshToken.user_id == user_id,
            AuthRefreshToken.revoked_at.is_(None),
        )
        .update({"revoked_at": _utc_now_seconds()}, synchronize_session=False)
    )
    session.commit()
    return int(count)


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


class AuthRefreshToken(db.Model):  # type: ignore[no-redef]
    __tablename__ = "auth_refresh_token"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    session_id = db.Column(db.String(64), nullable=False)
    token_hash = db.Column(db.String(64), unique=True, nullable=False)
    created_at = db.Column(db.Float, nullable=False)
    expires_at = db.Column(db.Float, nullable=False)
    rotated_at = db.Column(db.Float, nullable=True)
    revoked_at = db.Column(db.Float, nullable=True)


def session_db() -> SQLAlchemy:
    from flask import current_app

    return current_app.extensions["sqlalchemy"]


def _db() -> SQLAlchemy:
    return session_db()
