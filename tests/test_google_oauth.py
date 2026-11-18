import hashlib
import io
import json
import time
from urllib.parse import parse_qs, urlsplit

import pytest

from app.services import oauth
from app.services.auth import OAuthState, User, session_db


@pytest.fixture(autouse=True)
def google_config(monkeypatch):
    monkeypatch.setenv("OAUTH_GOOGLE_CLIENT_ID", "test-client")
    monkeypatch.setenv("OAUTH_GOOGLE_CLIENT_SECRET", "test-secret")
    monkeypatch.setenv("OAUTH_GOOGLE_REDIRECT_URI", "http://localhost:5173/oauth/google/callback")


def start(client):
    verifier = "ab" * 32
    challenge = hashlib.sha256(verifier.encode("ascii")).hexdigest()
    response = client.post("/oauth/google/login", json={"browser_challenge": challenge})
    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"
    data = response.get_json()
    params = parse_qs(urlsplit(data["authorization_url"]).query)
    assert params["state"] == [data["state"]]
    assert params["code_challenge_method"] == ["S256"]
    assert params["redirect_uri"] == ["http://localhost:5173/oauth/google/callback"]
    return {"state": data["state"], "code": "test-code", "browser_verifier": verifier}


def test_google_session_and_replay(client, monkeypatch):
    monkeypatch.setattr(oauth, "_exchange_code", lambda *args: {
        "id": "google-123", "email": "google@example.com", "name": "Google User",
    })
    payload = start(client)
    response = client.post("/oauth/google/callback", json=payload)
    assert response.status_code == 200
    token = response.get_json()["session_token"]
    assert client.get("/me", headers={"Authorization": f"Bearer {token}"}).status_code == 200
    assert client.post("/oauth/google/callback", json=payload).status_code == 400


def test_browser_proof_required_before_exchange(client, monkeypatch):
    def unexpected_exchange(*args):
        pytest.fail("Must reject invalid proof before contacting Google")
    monkeypatch.setattr(oauth, "_exchange_code", unexpected_exchange)
    payload = start(client)
    assert client.get("/oauth/google/callback", query_string=payload).status_code == 400
    payload["browser_verifier"] = "cd" * 32
    assert client.post("/oauth/google/callback", json=payload).status_code == 400


def test_malformed_state_returns_client_error(client):
    response = client.post("/oauth/google/callback", json={
        "state": "browser.é.x", "code": "code", "browser_verifier": "ab" * 32,
    })
    assert response.status_code == 400


def test_expired_state(client, app):
    payload = start(client)
    with app.app_context():
        session_db().session.query(OAuthState).update({"created_at": time.time() - 301})
        session_db().session.commit()
    assert client.post("/oauth/google/callback", json=payload).status_code == 400


@pytest.mark.parametrize("payload", [None, [], {}, {"browser_challenge": "bad"}])
def test_invalid_start(client, payload):
    assert client.post("/oauth/google/login", json=payload).status_code == 400


def test_missing_credentials(client, monkeypatch):
    monkeypatch.delenv("OAUTH_GOOGLE_CLIENT_SECRET")
    assert client.post("/oauth/google/login", json={}).status_code == 503


def test_password_registration_cannot_claim_google_identity(client):
    response = client.post("/register", json={
        "email": "fake@example.com", "username": "Fake", "password": "long-password-123",
        "provider": "google", "provider_id": "google-123",
    })
    assert response.status_code == 400


def test_existing_account_is_not_silently_linked(client, app, monkeypatch):
    client.post("/register", json={
        "email": "existing@example.com", "username": "Existing", "password": "long-password-123",
    })
    monkeypatch.setattr(oauth, "_exchange_code", lambda *args: {
        "id": "google-other", "email": "existing@example.com", "name": "Existing",
    })
    assert client.post("/oauth/google/callback", json=start(client)).status_code == 409
    with app.app_context():
        user = session_db().session.query(User).filter_by(email="existing@example.com").one()
        assert user.provider == "local"


def test_google_requires_verified_email(monkeypatch):
    monkeypatch.setattr(oauth, "_post_form", lambda *args: {"access_token": "test"})
    monkeypatch.setattr(oauth, "_get_json", lambda *args: {
        "id": "123", "email": "unverified@example.com", "verified_email": False,
    })
    with pytest.raises(oauth.OauthExchangeError):
        oauth._exchange_code("google", "verifier", "code")


def test_upstream_response_read_before_close(monkeypatch):
    response = io.BytesIO(json.dumps({"access_token": "test"}).encode())
    monkeypatch.setattr(oauth, "urlopen", lambda *args, **kwargs: response)
    assert oauth._post_form("https://oauth2.googleapis.com/token", {}) == {"access_token": "test"}
    assert response.closed
