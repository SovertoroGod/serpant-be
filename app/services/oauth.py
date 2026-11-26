"""OAuth 2 authorization-code flow for login and registration.

Two provider families are pre-configured (Google and GitHub). The flow is the
standard confidential-client authorization code flow with PKCE:

1. ``GET /oauth/<provider>/login`` stores a one-time state row (with the PKCE
   verifier) and redirects to the provider's authorization endpoint.
2. ``POST /oauth/<provider>/callback`` receives ``state`` and ``code``, looks up
   and consumes the state row, exchanges the code for an access token, fetches
   the provider profile, then finds or creates the local user and returns a
   session token — i.e. the same shape as the email/password login.

Provider credentials come from the environment (see ``PROVIDER_MODEL``); the
redirect URI defaults to ``OAUTH_REDIRECT_URI`` or a localhost callback.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import time
from typing import Any, Dict
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from flask import Blueprint, current_app, jsonify, redirect, request
from werkzeug.datastructures import MultiDict

from app.services.auth import (
    InvalidOauthStateError,
    MissingProviderCredentialsError,
    OauthExchangeError,
    OAuthState,
    UnknownProviderError,
    create_oauth_state,
    issue_token_pair,
    session_db,
)

# Default upstream scopes per provider.
DEFAULT_PROVIDER_SCOPES = {
    "google": ["openid", "profile", "email"],
    "github": ["user:email"],
}

_STATE_TTL_SECONDS = 60 * 5


def register_oauth_routes(auth_bp: Blueprint) -> None:
    """Attach the OAuth 2 login and callback routes to the auth blueprint."""

    @auth_bp.after_request
    def prevent_auth_caching(response):
        response.headers["Cache-Control"] = "no-store"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    def oauth_login(provider: str):
        error = _provider_error(provider)
        if error is not None:
            return error

        browser_challenge = None
        if request.method == "POST":
            payload = request.get_json(silent=True)
            browser_challenge = payload.get("browser_challenge") if isinstance(payload, dict) else None
            if provider != "google" or not isinstance(browser_challenge, str) or not re.fullmatch(r"[0-9a-f]{64}", browser_challenge):
                return jsonify(error="invalid_flow", message="Invalid browser challenge"), 400
            if not os.getenv("OAUTH_GOOGLE_REDIRECT_URI"):
                return jsonify(error="missing_redirect", message="Google callback URL is not configured"), 503

        verifier = secrets.token_urlsafe(64)
        challenge = create_code_challenge(verifier)
        state = ""
        for _ in range(5):
            state = create_oauth_state()
            if browser_challenge is not None:
                state = f"browser.{browser_challenge}.{state}"
            try:
                _store_oauth_state(provider, state, verifier, challenge)
                break
            except Exception:  # noqa: BLE001 - state collision, retry
                session_db().session.rollback()
                state = ""
        if not state:
            return jsonify(error="state_error", message="Could not start OAuth flow"), 500

        params = {
            "client_id": _client_id(provider),
            "redirect_uri": _redirect_uri(provider),
            "response_type": "code",
            "scope": " ".join(DEFAULT_PROVIDER_SCOPES.get(provider, [])),
            "state": state,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        }
        authorization_url = _provider_config(provider)["auth_endpoint"] + "?" + _urlencode(params)
        if browser_challenge is not None:
            return jsonify(authorization_url=authorization_url, state=state)
        return redirect(authorization_url)

    def oauth_callback(provider: str):
        error = _provider_error(provider)
        if error is not None:
            return error

        payload = request.get_json(silent=True) if request.method == "POST" else request.args
        if not isinstance(payload, (dict, MultiDict)):
            return jsonify(error="invalid_flow", message="Missing OAuth state or code"), 400
        state = payload.get("state", "")
        code = payload.get("code", "")
        if not isinstance(state, str) or not isinstance(code, str) or not state or not code or len(state) > 255 or len(code) > 4096:
            return jsonify(error="invalid_flow", message="Missing or invalid OAuth state or code"), 400
        if state.startswith("browser."):
            browser_verifier = payload.get("browser_verifier", "")
            parts = state.split(".")
            if request.method != "POST" or len(parts) != 3 or not isinstance(browser_verifier, str) or not re.fullmatch(r"[0-9a-f]{64}", browser_verifier):
                return jsonify(error="invalid_state", message="Invalid browser verification"), 400
            digest = hashlib.sha256(browser_verifier.encode("ascii")).hexdigest()
            if not re.fullmatch(r"[0-9a-f]{64}", parts[1]) or not hmac.compare_digest(parts[1], digest):
                return jsonify(error="invalid_state", message="Invalid browser verification"), 400

        try:
            state_row = _consume_oauth_state(provider, state)
        except InvalidOauthStateError:
            return jsonify(error="invalid_state", message="OAuth state is expired or reused"), 400

        try:
            identity = _exchange_code(provider, state_row.verifier, code)
        except OauthExchangeError:
            return (
                jsonify(
                    error="oauth_exchange_failed",
                    message="Could not verify provider identity",
                ),
                401,
            )

        email = (identity.get("email") or "").strip().lower()
        if not email:
            return jsonify(error="missing_email", message="Provider did not return an email"), 401

        display_name = (
            identity.get("name")
            or identity.get("display_name")
            or identity.get("login")
            or email.split("@", 1)[0]
        )
        try:
            user = _upsert_oauth_user(provider, identity.get("id"), email, display_name)
        except ValueError:
            return jsonify(error="account_exists", message="Sign in using your existing account method; automatic account linking is disabled"), 409
        tokens = issue_token_pair(user)
        return (
            jsonify(
                status="ok",
                token_type="Bearer",
                user_id=user.id,
                email=user.email,
                provider=user.provider,
                provider_id=user.provider_id,
                display_name=user.display_name,
                access_token=tokens["access_token"],
                access_expires_at=tokens["access_expires_at"],
                access_expires_in=tokens["access_expires_in"],
                refresh_token=tokens["refresh_token"],
                refresh_expires_at=tokens["refresh_expires_at"],
                refresh_expires_in=tokens["refresh_expires_in"],
                session_token=tokens["access_token"],
                expires_at=tokens["access_expires_at"],
                expires_in=tokens["access_expires_in"],
            ),
            200,
        )

    auth_bp.add_url_rule(
        "/oauth/<provider>/login", view_func=oauth_login, methods=["GET", "POST"]
    )
    auth_bp.add_url_rule(
        "/oauth/<provider>/callback", view_func=oauth_callback, methods=["GET", "POST"]
    )


# ---------------------------------------------------------------------------
# Provider configuration
# ---------------------------------------------------------------------------

def _provider_error(provider: str):
    """Return a JSON error response if the provider is unusable, else None."""
    try:
        config = _resolve_provider(provider)
        _requires_oauth_config(config["client_id_env"], config["client_secret_env"])
    except UnknownProviderError:
        return jsonify(error="invalid_provider", message="Unknown OAuth provider"), 400
    except MissingProviderCredentialsError as exc:
        return (
            jsonify(
                error="missing_credentials",
                message="OAuth client_id/client_secret are not configured",
                missing=list(exc.missing_keys),
            ),
            503,
        )
    return None


def _requires_oauth_config(*keys: str) -> None:
    missing = [key for key in keys if not os.getenv(key)]
    if missing:
        raise MissingProviderCredentialsError(provider="unknown", keys=missing)


def _resolve_provider(provider: str) -> Dict[str, Any]:
    from app.services.auth import PROVIDER_MODEL

    if provider not in PROVIDER_MODEL:
        raise UnknownProviderError(provider)
    return PROVIDER_MODEL[provider]


def _provider_config(provider: str) -> Dict[str, Any]:
    return _resolve_provider(provider)


def _client_id(provider: str) -> str:
    return os.environ[_provider_config(provider)["client_id_env"]]


def _client_secret(provider: str) -> str:
    return os.environ[_provider_config(provider)["client_secret_env"]]


def _redirect_uri(provider: str) -> str:
    """Resolve the callback URL registered with the provider.

    Order: `OAUTH_<PROVIDER>_REDIRECT_URI`, then `OAUTH_REDIRECT_URI`, then a
    localhost default. Values may contain ``{provider}`` as a placeholder.
    """
    per_provider = os.getenv(f"OAUTH_{provider.upper()}_REDIRECT_URI")
    if per_provider:
        return per_provider
    configured = current_app.config.get("OAUTH_REDIRECT_URI") or os.getenv("OAUTH_REDIRECT_URI")
    if configured:
        return configured.replace("{provider}", provider)
    return "http://127.0.0.1:5000/oauth/{}/callback".format(provider)


# ---------------------------------------------------------------------------
# PKCE / state storage
# ---------------------------------------------------------------------------

def _base64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def create_code_challenge(verifier: str, challenge_method: str = "S256") -> str:
    """Derive the PKCE code challenge from the verifier."""
    if challenge_method != "S256":
        raise ValueError("unsupported PKCE challenge method")
    return _base64url(hashlib.sha256(verifier.encode("ascii")).digest())


def _store_oauth_state(provider: str, state: str, verifier: str, challenge: str) -> None:
    session_db().session.add(
        OAuthState(
            provider=provider,
            state=state,
            verifier=verifier,
            challenge=challenge,
            created_at=time.time(),
        )
    )
    session_db().session.commit()


class _ConsumedState:
    __slots__ = ("provider", "state", "verifier", "challenge")

    def __init__(self, provider: str, state: str, verifier: str, challenge: str) -> None:
        self.provider = provider
        self.state = state
        self.verifier = verifier
        self.challenge = challenge


def _consume_oauth_state(provider: str, state: str) -> _ConsumedState:
    """Look up and delete a state row, enforcing a short TTL."""
    db = session_db()
    row = (
        db.session.query(OAuthState)
        .filter(OAuthState.provider == provider, OAuthState.state == state)
        .one_or_none()
    )
    if row is None:
        raise InvalidOauthStateError()

    consumed = _ConsumedState(row.provider, row.state, row.verifier, row.challenge)
    expired = time.time() - row.created_at > _STATE_TTL_SECONDS
    deleted = db.session.query(OAuthState).filter(OAuthState.id == row.id).delete(synchronize_session=False)
    db.session.commit()
    if expired or deleted != 1:
        raise InvalidOauthStateError()
    return consumed


# ---------------------------------------------------------------------------
# Token exchange + profile
# ---------------------------------------------------------------------------

def _exchange_code(provider: str, verifier: str, code: str) -> Dict[str, Any]:
    """Exchange an authorization code for a profile (email/id/name)."""
    config = _provider_config(provider)
    if not code or not verifier:
        raise OauthExchangeError(provider, "missing authorization code or PKCE verifier")

    token_payload = MultiDict()
    token_payload["grant_type"] = "authorization_code"
    token_payload["client_id"] = _client_id(provider)
    token_payload["client_secret"] = _client_secret(provider)
    token_payload["code"] = code
    token_payload["redirect_uri"] = _redirect_uri(provider)
    token_payload["code_verifier"] = verifier

    token_response = _post_form(config["token_endpoint"], token_payload)
    tokens = _parse_json(token_response, provider)
    access_token = tokens.get("access_token") if isinstance(tokens, dict) else None
    if not isinstance(access_token, str) or not access_token:
        raise OauthExchangeError(provider, "token response missing access_token")

    headers = {
        "Authorization": f"Bearer {access_token}",
        "Accept": "application/json",
        "User-Agent": "serpent-snap-auth",
    }
    profile = _parse_json(_get_json(config["userinfo_endpoint"], headers), provider)
    if not isinstance(profile, dict):
        raise OauthExchangeError(provider, "invalid profile response")
    profile.setdefault("id", profile.get("sub") or profile.get("login") or "")

    if not profile.get("email"):
        profile["email"] = _fetch_primary_email(provider, config, headers)

    if not profile.get("email") or not profile.get("id"):
        raise OauthExchangeError(provider, "profile response missing email or identity")
    if provider == "google" and profile.get("verified_email") is not True:
        raise OauthExchangeError(provider, "Google email is not verified")
    return profile


def _fetch_primary_email(provider: str, config: Dict[str, Any], headers: Dict[str, str]) -> str:
    """GitHub hides email on /user when private; fall back to /user/emails."""
    if provider != "github":
        return ""
    try:
        emails = _parse_json(_get_json("https://api.github.com/user/emails", headers), provider)
    except OauthExchangeError:
        return ""
    if not isinstance(emails, list):
        return ""
    for entry in emails:
        if entry.get("primary") and entry.get("email"):
            return entry["email"]
    for entry in emails:
        if entry.get("email"):
            return entry["email"]
    return ""


def _post_form(url: str, payload: MultiDict) -> Any:
    data = _urlencode(payload).encode("utf-8")
    req = Request(
        url,
        data=data,
        headers={
            "Accept": "application/json",
            "Content-Type": "application/x-www-form-urlencoded",
        },
        method="POST",
    )
    try:
        with urlopen(req, timeout=15) as response:
            return _parse_json(response, "upstream")
    except Exception as exc:  # noqa: BLE001 - network layer
        raise OauthExchangeError(None, f"network failure: {exc}") from exc


def _get_json(url: str, headers: Dict[str, str]) -> Any:
    req = Request(url, headers=headers, method="GET")
    try:
        with urlopen(req, timeout=15) as response:
            return _parse_json(response, "upstream")
    except Exception as exc:  # noqa: BLE001 - network layer
        raise OauthExchangeError(None, f"network failure: {exc}") from exc


def _parse_json(response: Any, provider: str) -> Any:
    if isinstance(response, (dict, list)):
        return response
    if getattr(response, "status", 200) != 200:
        body = response.read().decode("utf-8", "replace")[:200]
        raise OauthExchangeError(provider, f"HTTP {response.status}: {body}")
    try:
        return json.loads(response.read().decode("utf-8"))
    except Exception as exc:  # noqa: BLE001 - malformed upstream payload
        raise OauthExchangeError(provider, f"invalid JSON: {exc}") from exc


def _urlencode(params) -> str:
    return urlencode(params, doseq=True)


# ---------------------------------------------------------------------------
# Local user provisioning
# ---------------------------------------------------------------------------

def _upsert_oauth_user(provider: str, provider_id: Any, email: str, display_name: str):
    from app.services.auth import User

    db = session_db()
    provider_id = "" if provider_id is None else str(provider_id)

    user = None
    if provider_id:
        user = (
            db.session.query(User)
            .filter(User.provider == provider, User.provider_id == provider_id)
            .one_or_none()
        )
    if user is not None and user.password_hash:
        raise ValueError("Explicit account linking is required")
    if user is None:
        existing = db.session.query(User).filter(User.email == email).one_or_none()
        if existing is not None:
            raise ValueError("Explicit account linking is required")
    if user is None:
        now = time.time()
        user = User(
            email=email,
            password_hash="",
            provider=provider,
            provider_id=provider_id,
            display_name=display_name.strip()[:128],
            created_at=now,
            updated_at=now,
        )
        db.session.add(user)
    else:
        user.display_name = user.display_name or display_name.strip()[:128]
        user.updated_at = time.time()

    db.session.commit()
    return user
