"""Tests for admin provisioning, authentication, sessions, throttling, and snake cards."""

from __future__ import annotations

import hashlib
import time

import pytest
from sqlalchemy.exc import IntegrityError

from app.db import get_db
from app.models.admin import ALLOWED_LABELS, Admin, AdminSession, SnakeCard
from app.services import db
from app.services.admin import (
    ADMIN_SESSION_TTL_SECONDS,
    LOGIN_THROTTLE_MAX_ATTEMPTS,
    init_admin_db,
)
from app.services.auth import User, create_session_token, hash_password


def _make_local_user(email: str = "admin@example.com", password: str = "StrongPass!123") -> User:
    now = time.time()
    user = User(
        email=email,
        password_hash=hash_password(password),
        provider="local",
        provider_id=hashlib.sha256(email.encode("utf-8")).hexdigest(),
        display_name="Admin User",
        created_at=now,
        updated_at=now,
    )
    db.session.add(user)
    db.session.commit()
    return user


def _make_admin(
    email: str = "admin@example.com", password: str = "StrongPass!123"
) -> tuple[User, Admin]:
    user = _make_local_user(email=email, password=password)
    admin = Admin(user_id=user.id, is_active=True, created_at=time.time())
    db.session.add(admin)
    db.session.commit()
    return user, admin


def _login_admin(
    client, email: str = "admin@example.com", password: str = "StrongPass!123"
) -> dict:
    response = client.post("/admin/auth/login", json={"email": email, "password": password})
    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"
    return response.get_json()


def test_sqlalchemy_enforces_foreign_keys(app):
    with app.app_context():
        init_admin_db()
        pragma_row = db.session.execute(db.text("PRAGMA foreign_keys")).fetchone()
        assert pragma_row is not None and pragma_row[0] == 1

        bad_admin = Admin(user_id=999999, is_active=True, created_at=time.time())
        db.session.add(bad_admin)
        with pytest.raises(IntegrityError):
            db.session.commit()
        db.session.rollback()


def test_admin_init_is_repeatable_and_preserves_legacy_and_edits(app):
    with app.app_context():
        conn = get_db()
        conn.execute(
            "INSERT INTO cards (title, content, image_url) VALUES (?, ?, ?)",
            ("Legacy card", "Preserve me", None),
        )
        conn.execute(
            "INSERT INTO snakes (common_name_en, scientific_name, is_venomous) VALUES (?, ?, ?)",
            ("Legacy snake", "Legacy spp.", 0),
        )
        conn.commit()
        existing_user_id = _make_local_user("existing@example.com").id

    runner = app.test_cli_runner()
    first = runner.invoke(args=["admin-init"])
    assert first.exit_code == 0
    assert "Seeded 6 missing card(s)" in first.output

    with app.app_context():
        cobra = db.session.get(SnakeCard, "cobra")
        assert cobra is not None
        cobra.common_name = "Edited Cobra"
        db.session.commit()

    second = runner.invoke(args=["admin-init"])
    assert second.exit_code == 0
    assert "Seeded 0 missing card(s)" in second.output

    with app.app_context():
        assert db.session.get(SnakeCard, "cobra").common_name == "Edited Cobra"
        assert db.session.get(User, existing_user_id).email == "existing@example.com"
        conn = get_db()
        assert conn.execute("SELECT title FROM cards").fetchone()[0] == "Legacy card"
        assert conn.execute("SELECT common_name_en FROM snakes").fetchone()[0] == "Legacy snake"


def test_admin_create_and_disable_cli(app):
    runner = app.test_cli_runner()
    runner.invoke(args=["admin-init"])

    # Create a new local admin interactively
    res = runner.invoke(
        args=["admin-create"],
        input="ops@example.com\nVeryStrongPass123\nVeryStrongPass123\n",
    )
    assert res.exit_code == 0
    assert "Created admin account for ops@example.com" in res.output
    assert "VeryStrongPass123" not in res.output

    # Repeated provisioning does not duplicate
    res_dup = runner.invoke(args=["admin-create"], input="ops@example.com\n")
    assert res_dup.exit_code == 0
    assert "already active" in res_dup.output

    # Rejects OAuth-only account collision
    with app.app_context():
        now = time.time()
        oauth_user = User(
            email="oauth@example.com",
            password_hash="",
            provider="google",
            provider_id="google-sub-123",
            display_name="Google User",
            created_at=now,
            updated_at=now,
        )
        db.session.add(oauth_user)
        db.session.commit()

    res_oauth = runner.invoke(args=["admin-create"], input="oauth@example.com\n")
    assert res_oauth.exit_code != 0
    assert "OAuth-only" in res_oauth.output

    # Existing local user requires confirmation and preserves password
    with app.app_context():
        local_user = _make_local_user("member@example.com", "OriginalPass!123")
        original_hash = local_user.password_hash

    res_grant = runner.invoke(args=["admin-create"], input="member@example.com\ny\n")
    assert res_grant.exit_code == 0
    assert "granted" in res_grant.output

    with app.app_context():
        refreshed = db.session.query(User).filter(User.email == "member@example.com").one()
        assert refreshed.password_hash == original_hash

    # Disable revokes sessions and deactivates membership without deleting user
    login_data = _login_admin(app.test_client(), "member@example.com", "OriginalPass!123")
    res_disable = runner.invoke(args=["admin-disable"], input="member@example.com\ny\n")
    assert res_disable.exit_code == 0
    assert "revoked 1 active admin session(s)" in res_disable.output

    me_res = app.test_client().get(
        "/admin/auth/me",
        headers={"Authorization": f"Bearer {login_data['session_token']}"},
    )
    assert me_res.status_code == 401


def test_admin_login_failures_and_throttling(app, client):
    with app.app_context():
        init_admin_db()
        _make_local_user("normal@example.com", "NormalPass!123")
        _user, inactive_admin = _make_admin("inactive@example.com", "InactivePass!123")
        inactive_admin.is_active = False
        db.session.commit()
        _make_admin("valid@example.com", "ValidAdminPass!123")

    # Generic 401 for unknown email, wrong password, ordinary user, inactive admin
    for email, pw in (
        ("missing@example.com", "SomePassword123"),
        ("valid@example.com", "WrongPassword123"),
        ("normal@example.com", "NormalPass!123"),
        ("inactive@example.com", "InactivePass!123"),
    ):
        resp = client.post("/admin/auth/login", json={"email": email, "password": pw})
        assert resp.status_code == 401
        assert resp.get_json() == {
            "error": "invalid_credentials",
            "message": "Invalid email or password.",
        }
        assert resp.headers["Cache-Control"] == "no-store"

    # Throttling returns 429 after max failed attempts
    for _ in range(LOGIN_THROTTLE_MAX_ATTEMPTS):
        client.post(
            "/admin/auth/login",
            json={"email": "valid@example.com", "password": "WrongPassword123"},
        )
    throttled = client.post(
        "/admin/auth/login",
        json={"email": "valid@example.com", "password": "ValidAdminPass!123"},
    )
    assert throttled.status_code == 429
    assert throttled.get_json()["error"] == "too_many_requests"


def test_admin_authorization_rejects_ordinary_forged_expired_revoked_and_deactivated(app, client):
    with app.app_context():
        init_admin_db()
        normal_user = _make_local_user("user@example.com", "UserPass!12345")
        admin_user, admin = _make_admin("admin@example.com", "AdminPass!12345")
        ordinary_token = create_session_token(normal_user.email, "local", normal_user.id)
        admin_ordinary_token = create_session_token(admin_user.email, "local", admin_user.id)

    login_data = _login_admin(client, "admin@example.com", "AdminPass!12345")
    admin_token = login_data["session_token"]
    assert login_data["admin"] == {
        "id": 1,
        "email": "admin@example.com",
        "role": "admin",
    }

    # Token hash is stored, never raw token
    with app.app_context():
        stored = db.session.query(AdminSession).one()
        assert stored.token_hash == hashlib.sha256(admin_token.encode("utf-8")).hexdigest()
        assert stored.token_hash != admin_token

    # Ordinary user token, admin's ordinary token, forged token -> 401
    for bad_token in (ordinary_token, admin_ordinary_token, "forged-token-123"):
        for method, path in (
            ("GET", "/admin/auth/me"),
            ("GET", "/admin/species-cards"),
            ("PUT", "/admin/species-cards/cobra"),
        ):
            res = client.open(
                path,
                method=method,
                headers={"Authorization": f"Bearer {bad_token}"},
                json={"common_name": "X"} if method == "PUT" else None,
            )
            assert res.status_code == 401

    # Deactivating membership immediately yields 403 for an otherwise valid session
    with app.app_context():
        row = db.session.get(Admin, 1)
        row.is_active = False
        db.session.commit()

    deactivated_res = client.get(
        "/admin/species-cards",
        headers={"Authorization": f"Bearer {admin_token}"},
    )
    assert deactivated_res.status_code == 403

    # Reactivate and test expiration -> 401
    with app.app_context():
        row = db.session.get(Admin, 1)
        row.is_active = True
        sess = db.session.query(AdminSession).one()
        sess.expires_at = time.time() - 10
        db.session.commit()

    expired_res = client.get(
        "/admin/auth/me",
        headers={"Authorization": f"Bearer {admin_token}"},
    )
    assert expired_res.status_code == 401

    # Fresh login + logout immediately revokes token
    fresh = _login_admin(client, "admin@example.com", "AdminPass!12345")
    fresh_token = fresh["session_token"]
    logout_res = client.post(
        "/admin/auth/logout",
        headers={"Authorization": f"Bearer {fresh_token}"},
    )
    assert logout_res.status_code == 200
    after_logout = client.get(
        "/admin/auth/me",
        headers={"Authorization": f"Bearer {fresh_token}"},
    )
    assert after_logout.status_code == 401
    assert fresh["expires_at"] >= int(time.time()) + ADMIN_SESSION_TTL_SECONDS - 5


def test_public_and_admin_species_cards_crud_and_validation(app, client):
    with app.app_context():
        init_admin_db()
        # Delete one slot to verify missing-content handling and filling a missing slot
        db.session.delete(db.session.get(SnakeCard, "cobra"))
        db.session.commit()
        _make_admin("editor@example.com", "EditorPass!123")

    token = _login_admin(client, "editor@example.com", "EditorPass!123")["session_token"]

    # Public read needs no token and returns saved cards in fixed order
    public_before = client.get("/species-cards")
    assert public_before.status_code == 200
    public_labels = [c["label"] for c in public_before.get_json()["cards"]]
    assert public_labels == [lbl for lbl in ALLOWED_LABELS if lbl != "cobra"]

    # Admin list shows all 6 slots with content: null for missing cobra
    admin_list = client.get("/admin/species-cards", headers={"Authorization": f"Bearer {token}"})
    assert admin_list.status_code == 200
    slots = admin_list.get_json()["cards"]
    assert [s["label"] for s in slots] == list(ALLOWED_LABELS)
    cobra_slot = next(s for s in slots if s["label"] == "cobra")
    assert cobra_slot["content"] is None
    assert cobra_slot["venomous"] is True
    assert cobra_slot["art_index"] == 2

    # Fill missing cobra slot with HTML-like inert text and line breaks
    payload = {
        "common_name": "  King & Monocled Cobra  ",
        "scientific_name": "Naja spp.",
        "description": "Line one.\r\n<script>alert(1)</script> stays plain text.",
        "habitat": "Forests and agricultural edges.",
        "coexistence": "Keep a safe distance.",
    }
    put_res = client.put(
        "/admin/species-cards/cobra",
        headers={"Authorization": f"Bearer {token}"},
        json=payload,
    )
    assert put_res.status_code == 200
    saved = put_res.get_json()
    assert saved["content"]["common_name"] == "King & Monocled Cobra"
    assert (
        saved["content"]["description"] == "Line one.\n<script>alert(1)</script> stays plain text."
    )

    # Public endpoint now returns all 6 cards including the newly filled cobra
    public_after = client.get("/species-cards")
    assert public_after.status_code == 200
    assert [c["label"] for c in public_after.get_json()["cards"]] == list(ALLOWED_LABELS)

    # Rejects 7th label, unknown fields (e.g. venomous/role), blank fields, oversized fields
    bad_cases = [
        ("/admin/species-cards/green_mamba", payload),
        ("/admin/species-cards/cobra", {**payload, "venomous": False}),
        ("/admin/species-cards/cobra", {**payload, "role": "admin"}),
        ("/admin/species-cards/cobra", {**payload, "common_name": "   "}),
        ("/admin/species-cards/cobra", {**payload, "common_name": "x" * 101}),
        ("/admin/species-cards/cobra", {**payload, "common_name": 123}),
    ]
    for url, bad_body in bad_cases:
        res = client.put(
            url,
            headers={"Authorization": f"Bearer {token}"},
            json=bad_body,
        )
        assert res.status_code == 400

    # Ensure previous valid save was not corrupted by failed writes
    public_final = client.get("/species-cards")
    cobra_public = next(c for c in public_final.get_json()["cards"] if c["label"] == "cobra")
    assert cobra_public["common_name"] == "King & Monocled Cobra"


def test_seed_admin_script_is_idempotent(app, monkeypatch):
    from scripts.seed_admin import seed_admin

    monkeypatch.setenv("ADMIN_SEED_EMAIL", "seeder@example.com")
    monkeypatch.setenv("ADMIN_SEED_PASSWORD", "SeederStrongPass!1")

    assert seed_admin(app) == 0
    # Re-running is idempotent and does not fail or duplicate
    assert seed_admin(app) == 0

    login_data = _login_admin(app.test_client(), "seeder@example.com", "SeederStrongPass!1")
    assert login_data["admin"]["email"] == "seeder@example.com"


def test_species_cards_search_venom_filter_and_pagination(app, client):
    with app.app_context():
        init_admin_db()
        _make_admin("filter@example.com", "FilterPass!123")

    token = _login_admin(client, "filter@example.com", "FilterPass!123")["session_token"]

    # Venomous filter on public and admin endpoints
    pub_venom = client.get("/species-cards?venomous=venomous")
    assert pub_venom.status_code == 200
    pub_venom_json = pub_venom.get_json()
    assert pub_venom_json["total"] == 3
    assert all(card["venomous"] is True for card in pub_venom_json["cards"])

    adm_non_venom = client.get(
        "/admin/species-cards?venomous=non-venomous",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert adm_non_venom.status_code == 200
    adm_non_venom_json = adm_non_venom.get_json()
    assert adm_non_venom_json["total"] == 3
    assert all(slot["venomous"] is False for slot in adm_non_venom_json["cards"])

    # Search filter
    pub_search = client.get("/species-cards?q=python")
    assert pub_search.status_code == 200
    assert pub_search.get_json()["total"] == 2

    # Pagination
    page1 = client.get(
        "/admin/species-cards?page=1&per_page=2",
        headers={"Authorization": f"Bearer {token}"},
    )
    page2 = client.get(
        "/admin/species-cards?page=2&per_page=2",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert page1.status_code == 200 and page2.status_code == 200
    j1, j2 = page1.get_json(), page2.get_json()
    assert j1["total"] == 6 and j1["total_pages"] == 3 and len(j1["cards"]) == 2
    assert j2["page"] == 2 and len(j2["cards"]) == 2
    assert j1["cards"][0]["label"] != j2["cards"][0]["label"]

    # Invalid filter or pagination returns 400
    assert client.get("/species-cards?venomous=invalid").status_code == 400
    assert client.get("/species-cards?page=0").status_code == 400
    assert client.get("/species-cards?per_page=99").status_code == 400
