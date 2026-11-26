"""Backend-only credentials storage backed by the existing SQLite database.

The store never persists raw passwords or raw provider tokens. The service
layer is responsible for hashing passwords and hashing provider tokens before
they reach this repository.
"""

from __future__ import annotations

from flask import jsonify, request

from app.services.auth import (
    PROVIDER_MODEL,
    AuthRefreshToken,
    OAuthAccessToken,
    User,
    _db,
    access_ttl_seconds,
    create_access_token,
    hash_password,
    issue_token_pair,
    parse_access_token,
    revoke_refresh_token,
    revoke_user_refresh_tokens,
    rotate_refresh_token,
    verify_password,
)


def _now() -> float:
    return __import__("time").time()


def _auth_response(user, tokens: dict[str, object]) -> dict[str, object]:
    """Build the token-pair response shared by every sign-in route.

    ``session_token``/``expires_at``/``expires_in`` remain as aliases for the
    access credential until all callers have migrated to the explicit fields.
    """
    return {
        "status": "ok",
        "token_type": "Bearer",
        "user_id": user.id,
        "email": user.email,
        "provider": user.provider,
        "provider_id": user.provider_id,
        "access_token": tokens["access_token"],
        "access_expires_at": tokens["access_expires_at"],
        "access_expires_in": tokens["access_expires_in"],
        "refresh_token": tokens["refresh_token"],
        "refresh_expires_at": tokens["refresh_expires_at"],
        "refresh_expires_in": tokens["refresh_expires_in"],
        "session_token": tokens["access_token"],
        "expires_at": tokens["access_expires_at"],
        "expires_in": tokens["access_expires_in"],
    }


def _bearer_access_claims(token: str) -> dict[str, str | None]:
    return parse_access_token(token)


def _refresh_token_from_request(payload: dict) -> str | None:
    value = payload.get("refresh_token") if isinstance(payload, dict) else None
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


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
        if provider != "local":
            return (
                jsonify(
                    error="unsupported_provider",
                    message="Use OAuth to sign in with an external provider",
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
        tokens = issue_token_pair(user)
        return jsonify(_auth_response(user, tokens)), 201

    auth_bp.add_url_rule("/register", view_func=register, methods=["POST"])

    def login():
        payload = request.get_json(silent=True) or {}
        email = _require_string(payload, "email")
        password = payload.get("password")
        provider = payload.get("provider", "local")

        if not _is_safe_identifier(email):
            return jsonify(error="invalid_email", message="email must be a valid address"), 400
        if provider != "local":
            return (
                jsonify(
                    error="unsupported_provider",
                    message="Use OAuth to sign in with an external provider",
                ),
                400,
            )

        user = _find_user_by(email, provider)
        if not user or not _is_local_identity(user, password):
            return jsonify(error="invalid_credentials", message="invalid email or password"), 401

        return jsonify(_auth_response(user, issue_token_pair(user)))

    auth_bp.add_url_rule("/login", view_func=login, methods=["POST"])

    def logout():
        payload = request.get_json(silent=True) or {}
        refresh_token = _refresh_token_from_request(payload)
        if refresh_token and revoke_refresh_token(refresh_token):
            return jsonify(status="ok", message="session cleared")

        authorization = request.headers.get("Authorization", "")
        if authorization.startswith("Bearer "):
            try:
                claims = _bearer_access_claims(authorization[len("Bearer "):])
            except Exception:
                return jsonify(error="invalid_token", message="invalid access token"), 401
            user_id = claims.get("user_id")
            if user_id:
                revoke_user_refresh_tokens(int(user_id))
            if claims.get("email"):
                return _clear_session(claims["email"])
        return jsonify(status="ok", message="session cleared")

    auth_bp.add_url_rule("/logout", view_func=logout, methods=["POST"])

    def me():
        authorization = request.headers.get("Authorization", "")
        if not authorization.startswith("Bearer "):
            return jsonify(error="missing_token", message="Bearer token required"), 401
        try:
            claims = _bearer_access_claims(authorization[len("Bearer "):])
        except Exception:
            return jsonify(error="invalid_token", message="invalid access token"), 401
        if not claims.get("email"):
            return jsonify(error="invalid_token", message="empty session claims"), 401
        user = _find_user_by(claims["email"], claims["provider"] or "local")
        if not user:
            return _clear_session(claims["email"]), 401
        # Token signature and expiry are already validated by parse_access_token.
        if user.id != int(claims.get("user_id") or -1):
            return _clear_session(claims["email"]), 401
        return jsonify(_user_payload(user))

    auth_bp.add_url_rule("/me", view_func=me, methods=["GET"])

    def refresh():
        payload = request.get_json(silent=True) or {}
        raw_refresh = _refresh_token_from_request(payload)
        if not raw_refresh:
            return (
                jsonify(error="missing_token", message="refresh_token is required"),
                401,
            )
        try:
            new_refresh, session_id, _expires_at = rotate_refresh_token(raw_refresh)
        except Exception:
            return (
                jsonify(
                    error="invalid_refresh_token",
                    message="refresh token is invalid, expired, or already used",
                ),
                401,
            )

        user = _find_user_by_session_id(session_id)
        if not user:
            revoke_refresh_token(new_refresh)
            return jsonify(error="invalid_user", message="session owner no longer exists"), 401

        access_expires_in = access_ttl_seconds()
        access_token = create_access_token(user.email, user.provider, user.id, session_id)
        tokens = {
            "access_token": access_token,
            "access_expires_at": _now() + access_expires_in,
            "access_expires_in": access_expires_in,
            "refresh_token": new_refresh,
            "refresh_expires_at": _expires_at,
            "refresh_expires_in": int(_expires_at - _now()),
            "session_id": session_id,
        }
        return jsonify(_auth_response(user, tokens))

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
            return jsonify(_auth_response(existing, issue_token_pair(existing)))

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
        try:
            claims = _bearer_access_claims(authorization[len("Bearer "):])
        except Exception:
            return jsonify(error="invalid_token", message="invalid access token"), 401
        if not claims.get("email"):
            return jsonify(error="invalid_token", message="empty session claims"), 401
        if claims.get("user_id"):
            revoke_user_refresh_tokens(int(claims["user_id"]))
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


def _find_user_by_session_id(session_id: str) -> User | None:
    from app.services.auth import session_db

    row = (
        session_db()
        .session
        .query(AuthRefreshToken)
        .filter(AuthRefreshToken.session_id == session_id)
        .first()
    )
    if row is None:
        return None
    return session_db().session.get(User, row.user_id)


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
        claims = _bearer_access_claims(authorization[len("Bearer "):])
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
