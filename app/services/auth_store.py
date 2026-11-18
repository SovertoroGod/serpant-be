"""Backend-only credentials storage backed by the existing SQLite database.

The store never persists raw passwords or raw provider tokens. The service
layer is responsible for hashing passwords and hashing provider tokens before
they reach this repository.
"""

from __future__ import annotations

from flask import jsonify, request

from app.services.auth import (
    PROVIDER_MODEL,
    OAuthAccessToken,
    User,
    _db,
    create_session_token,
    hash_password,
    parse_session_token,
    verify_password,
)


def _now() -> float:
    return __import__("time").time()


def _auth_response(
    user,
    email: str,
    provider: str | None,
    session_token: str,
    expires_at: float,
) -> dict[str, object]:
    return {
        "status": "ok",
        "user_id": user.id,
        "email": user.email,
        "provider": user.provider,
        "provider_id": user.provider_id,
        "session_token": session_token,
        "expires_at": expires_at,
        "expires_in": 60 * 60 * 24 * 7,
    }


def _user_payload(user) -> dict[str, object]:
    return {
        "id": user.id,
        "email": user.email,
        "provider": user.provider,
        "provider_id": user.provider_id,
        "display_name": user.display_name,
        "created_at": user.created_at,
        "updated_at": user.updated_at,
    }


def register_auth_routes(auth_bp) -> None:
    """Attach the email/password auth routes to the given blueprint."""

    def register():
        payload = request.get_json(silent=True) or {}
        email = _require_string(payload, "email")
        password = payload.get("password")
        # Accept `username` as the user-facing name; `display_name` is kept for
        # callers that already use it.
        display_name = payload.get("username", payload.get("display_name", ""))
        provider = payload.get("provider", "local")
        provider_id = payload.get("provider_id", "")

        if not _is_safe_identifier(email):
            return jsonify(error="invalid_email", message="email must be a valid address"), 400
        if not isinstance(display_name, str) or not display_name.strip():
            return jsonify(error="invalid_username", message="username is required"), 400
        if provider not in ("local", "google", "github"):
            return (
                jsonify(
                    error="unsupported_provider",
                    message="provider must be local, google, or github",
                ),
                400,
            )
        if not password or not isinstance(password, str) or len(password) < 10:
            return (
                jsonify(error="weak_password", message="password must be at least 10 characters"),
                400,
            )

        hashed = hash_password(password)
        now = _now()
        user = User(
            email=email.strip().lower(),
            password_hash=hashed,
            provider=provider,
            provider_id=provider_id or _unique_provider_id(email),
            display_name=display_name.strip(),
            created_at=now,
            updated_at=now,
        )
        _db().session.add(user)
        try:
            _db().session.commit()
        except Exception:
            _db().session.rollback()
            if _duplicate_email(email):
                return jsonify(error="email_exists", message="email is already registered"), 409
            raise
        session_token = create_session_token(user.email, user.provider, user.id)
        expires_at = _now() + 60 * 60 * 24 * 7
        body = _auth_response(user, user.email, user.provider, session_token, expires_at)
        return jsonify(body), 201

    auth_bp.add_url_rule("/register", view_func=register, methods=["POST"])

    def login():
        payload = request.get_json(silent=True) or {}
        email = _require_string(payload, "email")
        password = payload.get("password")
        provider = payload.get("provider", "local")

        if not _is_safe_identifier(email):
            return jsonify(error="invalid_email", message="email must be a valid address"), 400
        if provider not in ("local", "google", "github"):
            return (
                jsonify(
                    error="unsupported_provider",
                    message="provider must be local, google, or github",
                ),
                400,
            )

        user = _find_user_by(email, provider)
        if not user or not _is_local_identity(user, password):
            return jsonify(error="invalid_credentials", message="invalid email or password"), 401

        session_token = create_session_token(user.email, user.provider, user.id)
        expires_at = _now() + 60 * 60 * 24 * 7
        return jsonify(_auth_response(user, user.email, user.provider, session_token, expires_at))

    auth_bp.add_url_rule("/login", view_func=login, methods=["POST"])

    def logout():
        authorization = request.headers.get("Authorization", "")
        if authorization.startswith("Bearer "):
            try:
                claims = parse_session_token(authorization[len("Bearer "):])
            except Exception:
                return jsonify(error="invalid_session", message="invalid session token"), 401
            if claims.get("email"):
                return _clear_session(claims["email"])
        return jsonify(status="ok", message="session cleared")

    auth_bp.add_url_rule("/logout", view_func=logout, methods=["POST"])

    def me():
        authorization = request.headers.get("Authorization", "")
        if not authorization.startswith("Bearer "):
            return jsonify(error="missing_token", message="Bearer token required"), 401
        try:
            claims = parse_session_token(authorization[len("Bearer "):])
        except Exception:
            return jsonify(error="invalid_token", message="invalid session token"), 401
        if not claims.get("email"):
            return jsonify(error="invalid_token", message="empty session claims"), 401
        user = _find_user_by(claims["email"], claims["provider"] or "local")
        if not user:
            return _clear_session(claims["email"]), 401
        # Token signature and expiry are already validated by parse_session_token.
        if user.id != int(claims.get("user_id") or -1):
            return _clear_session(claims["email"]), 401
        return jsonify(_user_payload(user))

    auth_bp.add_url_rule("/me", view_func=me, methods=["GET"])

    def refresh():
        authorization = request.headers.get("Authorization", "")
        if not authorization.startswith("Bearer "):
            return jsonify(error="missing_token", message="Bearer token required"), 401
        try:
            claims = parse_session_token(authorization[len("Bearer "):])
        except Exception:
            return jsonify(error="invalid_token", message="invalid session token"), 401
        if not claims.get("email"):
            return jsonify(error="invalid_token", message="empty session claims"), 401
        user = _find_user_by(claims["email"], claims["provider"] or "local")
        if not user or not user.password_hash:
            return jsonify(error="invalid_user", message="user is not locally authenticated"), 401
        session_token = create_session_token(user.email, user.provider, user.id)
        expires_at = _now() + 60 * 60 * 24 * 7
        return jsonify(_auth_response(user, user.email, user.provider, session_token, expires_at))

    auth_bp.add_url_rule("/refresh", view_func=refresh, methods=["POST"])

    def link_oauth():
        payload = request.get_json(silent=True) or {}
        provider = payload.get("provider")
        identity = payload.get("identity")
        token = payload.get("token")
        if not isinstance(provider, str) or provider not in PROVIDER_MODEL:
            return (
                jsonify(error="invalid_provider", message="provider must be registered via env"),
                400,
            )
        if not identity or not isinstance(identity, str):
            return jsonify(error="invalid_identity", message="identity is required"), 400
        if not token or not isinstance(token, str):
            return jsonify(error="invalid_token", message="token is required"), 400

        existing = _find_oauth_user(provider, identity)
        if existing and existing.id != _current_user_id():
            return (
                jsonify(
                    error="already_linked",
                    message="provider identity is already linked",
                ),
                409,
            )
        if existing:
            session_token = create_session_token(existing.email, provider, existing.id)
            expires_at = _now() + 60 * 60 * 24 * 7
            body = _auth_response(existing, existing.email, provider, session_token, expires_at)
            return jsonify(body)

        return (
            jsonify(
                error="identity_not_linked",
                message="provide a password to create a local account",
            ),
            401,
        )

    auth_bp.add_url_rule("/link", view_func=link_oauth, methods=["POST"])

    def logout_oauth():
        authorization = request.headers.get("Authorization", "")
        if not authorization.startswith("Bearer "):
            return jsonify(error="missing_token", message="Bearer token required"), 401
        claims = parse_session_token(authorization[len("Bearer "):])
        if not claims.get("email"):
            return jsonify(error="invalid_token", message="empty session claims"), 401
        return _clear_session(claims["email"])

    auth_bp.add_url_rule("/logout-oauth", view_func=logout_oauth, methods=["POST"])


def _find_user_by(email: str, provider: str | None) -> User | None:
    from app.services.auth import session_db

    query = (
        session_db()
        .session
        .query(User)
        .filter(User.email == email.lower())
    )
    if provider:
        query = query.filter(User.provider == provider)
    return query.one_or_none()


def _find_oauth_user(provider: str, identity: str) -> User | None:
    from app.services.auth import session_db

    return (
        session_db()
        .session
        .query(User)
        .filter(User.provider == provider, User.provider_id == identity)
        .one_or_none()
    )


def _duplicate_email(email: str) -> bool:
    from app.services.auth import session_db

    return bool(
        session_db()
        .session
        .query(User)
        .filter(User.email == email.lower())
        .first()
    )


def _current_user_id() -> int | None:
    authorization = request.headers.get("Authorization", "")
    if not authorization.startswith("Bearer "):
        return None
    try:
        claims = parse_session_token(authorization[len("Bearer "):])
    except Exception:
        return None
    if not claims.get("user_id"):
        return None
    return int(claims["user_id"])


def _clear_session(email: str) -> tuple[dict[str, str], int]:
    from app.services.auth import session_db

    session_db().session.query(OAuthAccessToken).filter(
        OAuthAccessToken.user_id.in_(
            session_db().session.query(User.id).filter(User.email == email.lower())
        )
    ).delete(synchronize_session=False)
    session_db().session.commit()
    return jsonify(status="ok", message="session cleared"), 200


def _require_string(payload: dict, key: str) -> str:
    value = payload.get(key)
    if not value or not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} is required")
    return value


def _is_safe_identifier(value: str) -> bool:
    return "@" in value and "." in value.split("@", 1)[1]


def _unique_provider_id(email: str) -> str:
    import hashlib

    return hashlib.sha256(email.encode("utf-8")).hexdigest()


def _is_local_identity(user, password: str | None) -> bool:
    if user.provider != "local":
        return False
    return password is not None and verify_password(password, user.password_hash)
