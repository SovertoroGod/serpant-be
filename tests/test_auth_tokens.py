"""Access/refresh token behavior: issuance, rotation, expiry and revocation."""

import hashlib
import time

import pytest

from app.services.auth import (
    AuthRefreshToken,
    User,
    create_access_token,
    create_refresh_token,
    session_db,
)

REGISTER = {
    "email": "token-user@example.com",
    "username": "Token User",
    "password": "long-password-123",
}


def _register(client, **overrides):
    payload = {**REGISTER, **overrides}
    response = client.post("/register", json=payload)
    assert response.status_code == 201, response.get_json()
    return response.get_json()


def _login(client, email=REGISTER["email"], password=REGISTER["password"]):
    response = client.post("/login", json={"email": email, "password": password})
    assert response.status_code == 200, response.get_json()
    return response.get_json()


def _me(client, token):
    return client.get("/me", headers={"Authorization": f"Bearer {token}"})


def _refresh(client, refresh_token):
    return client.post("/refresh", json={"refresh_token": refresh_token})


def _rows(app):
    with app.app_context():
        return session_db().session.query(AuthRefreshToken).all()


def test_register_and_login_issue_a_distinct_token_pair(client):
    session = _register(client)

    assert session["token_type"] == "Bearer"
    assert session["access_token"] != session["refresh_token"]
    assert session["access_expires_at"] < session["refresh_expires_at"]
    assert session["expires_at"] == session["access_expires_at"]
    assert session["session_token"] == session["access_token"]
    assert _me(client, session["access_token"]).status_code == 200

    login = _login(client)
    assert login["refresh_token"] != session["refresh_token"]


def test_refresh_tokens_are_stored_only_as_hashes(client, app):
    session = _register(client)
    rows = _rows(app)

    assert len(rows) == 1
    assert rows[0].token_hash == hashlib.sha256(session["refresh_token"].encode()).hexdigest()
    assert rows[0].token_hash != session["refresh_token"]


def test_me_rejects_a_refresh_token(client):
    session = _register(client)
    assert _me(client, session["refresh_token"]).status_code == 401


def test_refresh_rejects_an_access_token(client):
    session = _register(client)
    response = _refresh(client, session["access_token"])
    assert response.status_code == 401
    assert response.get_json()["error"] == "invalid_refresh_token"


def test_refresh_rotates_and_preserves_the_absolute_deadline(client):
    session = _register(client)
    original_deadline = session["refresh_expires_at"]

    response = _refresh(client, session["refresh_token"])
    assert response.status_code == 200
    refreshed = response.get_json()

    assert refreshed["refresh_token"] != session["refresh_token"]
    assert refreshed["access_token"] != session["access_token"]
    assert refreshed["refresh_expires_at"] == pytest.approx(original_deadline, abs=1)
    assert _me(client, refreshed["access_token"]).status_code == 200


def test_reusing_a_rotated_refresh_token_revokes_the_family(client):
    session = _register(client)
    first = _refresh(client, session["refresh_token"]).get_json()
    second = _refresh(client, first["refresh_token"]).get_json()

    # Replaying the already-consumed original must fail and kill every child.
    assert _refresh(client, session["refresh_token"]).status_code == 401
    assert _refresh(client, first["refresh_token"]).status_code == 401
    assert _refresh(client, second["refresh_token"]).status_code == 401


def test_rotated_refresh_token_is_consumed_exactly_once(client):
    session = _register(client)
    first = _refresh(client, session["refresh_token"]).get_json()

    # The credential used for a successful rotation cannot be reused; the
    # replay is treated as theft and revokes the replacement as well.
    assert _refresh(client, session["refresh_token"]).status_code == 401
    assert _refresh(client, first["refresh_token"]).status_code == 401

    # A fresh sign-in still works after the family was burned.
    assert _refresh(client, _login(client)["refresh_token"]).status_code == 200


@pytest.mark.parametrize(
    "body",
    [None, {}, {"refresh_token": ""}, {"refresh_token": 7}],
)
def test_refresh_requires_a_refresh_token(client, body):
    _register(client)
    response = client.post("/refresh", json=body)
    assert response.status_code == 401
    assert response.get_json()["error"] == "missing_token"


def test_expired_access_token_is_rejected_but_refresh_still_works(client, app):
    session = _register(client)
    with app.app_context():
        user = session_db().session.query(User).filter_by(email=REGISTER["email"]).one()
        expired = create_access_token(user.email, user.provider, user.id, ttl_seconds=-10)

    assert _me(client, expired).status_code == 401
    assert _refresh(client, session["refresh_token"]).status_code == 200


def test_expired_refresh_token_is_rejected(client, app):
    session = _register(client)
    with app.app_context():
        row = session_db().session.query(AuthRefreshToken).one()
        row.expires_at = time.time() - 1
        session_db().session.commit()

    response = _refresh(client, session["refresh_token"])
    assert response.status_code == 401
    assert response.get_json()["error"] == "invalid_refresh_token"


def test_logout_revokes_the_refresh_family(client):
    session = _register(client)
    response = client.post(
        "/logout",
        json={"refresh_token": session["refresh_token"]},
        headers={"Authorization": f"Bearer {session['access_token']}"},
    )
    assert response.status_code == 200
    assert _refresh(client, session["refresh_token"]).status_code == 401


def test_logout_with_only_an_access_token_revokes_all_families(client):
    first = _register(client)
    second = _login(client)

    response = client.post(
        "/logout", headers={"Authorization": f"Bearer {first['access_token']}"}
    )
    assert response.status_code == 200

    assert _refresh(client, first["refresh_token"]).status_code == 401
    assert _refresh(client, second["refresh_token"]).status_code == 401


def test_refresh_for_deleted_user_is_rejected(client, app):
    session = _register(client)
    with app.app_context():
        db_session = session_db().session
        user = db_session.query(User).filter_by(email=REGISTER["email"]).one()
        # Refresh rows hold the user foreign key, so clear them before the user.
        db_session.query(AuthRefreshToken).filter_by(user_id=user.id).delete()
        db_session.delete(user)
        db_session.commit()

    assert _refresh(client, session["refresh_token"]).status_code == 401


def test_create_refresh_token_returns_opaque_credentials(client, app):
    with app.app_context():
        user = User(
            email="opaque@example.com",
            password_hash="x",
            provider="local",
            provider_id="opaque",
            display_name="Opaque",
            created_at=time.time(),
            updated_at=time.time(),
        )
        session_db().session.add(user)
        session_db().session.commit()

        raw, family, expires_at = create_refresh_token(user)

    assert len(raw) >= 32
    assert "|" not in raw and "." not in raw
    assert expires_at > time.time()
    assert family
