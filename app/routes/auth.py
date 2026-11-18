"""Authentication Blueprint for backend-only registration, login, and OAuth 2.

Routes are exposed only under the auth blueprint. There is no web UI or
frontend dependency here: each endpoint returns a JSON shape and a strict HTTP
status code. The OAuth 2 code flow is handled through the pre-configured
provider callbacks registered by `app.services.oauth`.
"""

from __future__ import annotations

from flask import Blueprint

# Default blueprint kept for backwards compatibility. The app factory creates a
# fresh blueprint via ``create_auth_blueprint`` so that repeated ``create_app``
# calls (notably in tests) never reuse a blueprint Flask already registered.
bp = Blueprint("auth", __name__)


def create_auth_blueprint() -> Blueprint:
    """Return a fresh auth blueprint with an empty rule set."""
    return Blueprint("auth", __name__)
