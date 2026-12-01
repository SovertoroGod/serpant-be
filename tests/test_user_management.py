"""Tests for the admin-only user account management endpoints."""

from __future__ import annotations

from app.services import db
from app.services.admin import create_local_admin_user, init_admin_db
from app.services.auth import User


def _seed_root_admin(
    app, email: str = "root@example.com", password: str = "StrongPass!123"
) -> None:
    with app.app_context():
        init_admin_db()
        create_local_admin_user(email, password)


def _seed_oauth_user(
    app, email: str = "oauth@example.com", provider: str = "google", provider_id: str = "google-1"
) -> None:
    with app.app_context():
        user = User(
            email=email,
            password_hash="",
            provider=provider,
            provider_id=provider_id,
            display_name="OAuth User",
            created_at=1.0,
            updated_at=1.0,
        )
        db.session.add(user)
        db.session.commit()


def _login(client, email: str = "root@example.com", password: str = "StrongPass!123") -> str:
    response = client.post("/admin/auth/login", json={"email": email, "password": password})
    assert response.status_code == 200
    return response.get_json()["session_token"]


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_user_management_requires_authentication(client):
    assert client.get("/admin/users").status_code == 401
    assert client.post("/admin/users", json={}).status_code == 401
    assert client.patch("/admin/users/1", json={}).status_code == 401
    assert client.delete("/admin/users/1").status_code == 401


def test_user_create_list_update_delete(app, client):
    _seed_root_admin(app)
    token = _login(client)

    listed = client.get("/admin/users", headers=_auth(token))
    assert listed.status_code == 200
    # Admin accounts are managed on the admins page and excluded from this list.
    assert listed.get_json()["users"] == []
    assert listed.get_json()["total"] == 0

    created = client.post(
        "/admin/users",
        headers=_auth(token),
        json={
            "email": "alice@example.com",
            "password": "AnotherPass!123",
            "display_name": "Alice",
        },
    )
    assert created.status_code == 201
    alice = created.get_json()
    assert alice["display_name"] == "Alice"
    assert alice["is_admin"] is False

    assert client.post(
        "/login", json={"email": "alice@example.com", "password": "AnotherPass!123"}
    ).status_code == 200

    updated = client.patch(
        f"/admin/users/{alice['id']}",
        headers=_auth(token),
        json={"email": "alice2@example.com", "display_name": "Alice Two"},
    )
    assert updated.status_code == 200
    assert updated.get_json()["email"] == "alice2@example.com"
    assert updated.get_json()["display_name"] == "Alice Two"

    removed = client.delete(f"/admin/users/{alice['id']}", headers=_auth(token))
    assert removed.status_code == 200
    remaining = client.get("/admin/users", headers=_auth(token)).get_json()
    assert remaining["users"] == []
    assert remaining["total"] == 0


def test_deleting_a_user_removes_admin_membership(app, client):
    _seed_root_admin(app)
    token = _login(client)
    created = client.post(
        "/admin/admins",
        headers=_auth(token),
        json={"email": "ops@example.com", "password": "AnotherPass!123"},
    )
    assert created.status_code == 201

    listed = client.get("/admin/users?q=ops", headers=_auth(token)).get_json()
    assert listed["users"] == []
    assert listed["total"] == 0

    with app.app_context():
        ops_user_id = db.session.query(User).filter(User.email == "ops@example.com").one().id

    assert client.delete(f"/admin/users/{ops_user_id}", headers=_auth(token)).status_code == 200
    admins = client.get("/admin/admins", headers=_auth(token)).get_json()
    assert [admin["email"] for admin in admins["admins"]] == ["root@example.com"]


def test_user_list_supports_search_and_sorting(app, client):
    _seed_root_admin(app)
    token = _login(client)
    for email, name in (
        ("zeta@example.com", "Zara"),
        ("alpha@other.org", "Abe"),
    ):
        created = client.post(
            "/admin/users",
            headers=_auth(token),
            json={"email": email, "password": "AnotherPass!123", "display_name": name},
        )
        assert created.status_code == 201

    by_name = client.get("/admin/users?q=zara", headers=_auth(token)).get_json()
    assert [user["email"] for user in by_name["users"]] == ["zeta@example.com"]

    by_email = client.get("/admin/users?q=other.org", headers=_auth(token)).get_json()
    assert [user["email"] for user in by_email["users"]] == ["alpha@other.org"]

    sorted_desc = client.get(
        "/admin/users?sort=display_name&order=desc", headers=_auth(token)
    ).get_json()
    assert [user["display_name"] for user in sorted_desc["users"]] == ["Zara", "Abe"]

    combined = client.get(
        "/admin/users?q=example.com&sort=email&order=desc", headers=_auth(token)
    ).get_json()
    assert [user["email"] for user in combined["users"]] == ["zeta@example.com"]

    empty = client.get("/admin/users?q=nobody", headers=_auth(token)).get_json()
    assert empty["users"] == []
    assert empty["total"] == 0

    invalid_sort = client.get("/admin/users?sort=password", headers=_auth(token))
    assert invalid_sort.status_code == 400
    assert invalid_sort.get_json()["error"] == "invalid_sort"

    too_long = client.get(f"/admin/users?q={'a' * 101}", headers=_auth(token))
    assert too_long.status_code == 400
    assert too_long.get_json()["error"] == "invalid_search"


def test_user_list_filters_by_provider(app, client):
    _seed_root_admin(app)
    _seed_oauth_user(app, email="g@example.com", provider="google", provider_id="google-1")
    _seed_oauth_user(app, email="h@example.com", provider="github", provider_id="github-1")
    token = _login(client)
    created = client.post(
        "/admin/users",
        headers=_auth(token),
        json={"email": "local@example.com", "password": "AnotherPass!123"},
    )
    assert created.status_code == 201

    google = client.get("/admin/users?provider=google", headers=_auth(token)).get_json()
    assert [user["email"] for user in google["users"]] == ["g@example.com"]

    github = client.get("/admin/users?provider=github", headers=_auth(token)).get_json()
    assert [user["email"] for user in github["users"]] == ["h@example.com"]

    local = client.get("/admin/users?provider=local", headers=_auth(token)).get_json()
    assert [user["email"] for user in local["users"]] == ["local@example.com"]

    everything = client.get("/admin/users?provider=all", headers=_auth(token)).get_json()
    assert everything["total"] == 3

    combined = client.get("/admin/users?provider=google&q=nobody", headers=_auth(token)).get_json()
    assert combined["users"] == []

    invalid = client.get("/admin/users?provider=facebook", headers=_auth(token))
    assert invalid.status_code == 400
    assert invalid.get_json()["error"] == "invalid_filter"


def test_user_list_supports_pagination(app, client):
    _seed_root_admin(app)
    token = _login(client)
    for email in (
        "a@example.com",
        "b@example.com",
        "c@example.com",
        "d@example.com",
        "e@example.com",
    ):
        created = client.post(
            "/admin/users",
            headers=_auth(token),
            json={"email": email, "password": "AnotherPass!123"},
        )
        assert created.status_code == 201

    first = client.get("/admin/users?sort=email&per_page=2&page=1", headers=_auth(token))
    assert first.status_code == 200
    body = first.get_json()
    assert [user["email"] for user in body["users"]] == [
        "a@example.com",
        "b@example.com",
    ]
    assert body["total"] == 5
    assert body["page"] == 1
    assert body["per_page"] == 2
    assert body["total_pages"] == 3

    last = client.get("/admin/users?sort=email&per_page=2&page=3", headers=_auth(token))
    assert [user["email"] for user in last.get_json()["users"]] == ["e@example.com"]

    filtered = client.get(
        "/admin/users?provider=google&per_page=1&page=1", headers=_auth(token)
    ).get_json()
    assert filtered["total"] == 0
    assert filtered["total_pages"] == 0

    invalid_page = client.get("/admin/users?page=0", headers=_auth(token))
    assert invalid_page.status_code == 400
    assert invalid_page.get_json()["error"] == "invalid_pagination"


def test_user_management_validates_payloads(app, client):
    _seed_root_admin(app)
    token = _login(client)

    weak = client.post(
        "/admin/users",
        headers=_auth(token),
        json={"email": "weak@example.com", "password": "short"},
    )
    assert weak.status_code == 400
    assert weak.get_json()["error"] == "weak_password"

    invalid_email = client.post(
        "/admin/users",
        headers=_auth(token),
        json={"email": "not-an-email", "password": "AnotherPass!123"},
    )
    assert invalid_email.status_code == 400

    duplicate = client.post(
        "/admin/users",
        headers=_auth(token),
        json={"email": "root@example.com", "password": "AnotherPass!123"},
    )
    assert duplicate.status_code == 409

    unknown_field = client.post(
        "/admin/users",
        headers=_auth(token),
        json={"email": "x@example.com", "password": "AnotherPass!123", "is_admin": True},
    )
    assert unknown_field.status_code == 400

    blank_name = client.patch(
        "/admin/users/1", headers=_auth(token), json={"display_name": "   "}
    )
    assert blank_name.status_code == 400

    missing_body = client.patch("/admin/users/1", headers=_auth(token), json={})
    assert missing_body.status_code == 400

    not_found = client.delete("/admin/users/999", headers=_auth(token))
    assert not_found.status_code == 404


def test_oauth_user_password_is_read_only(app, client):
    _seed_root_admin(app)
    _seed_oauth_user(app)
    token = _login(client)
    oauth = client.get("/admin/users?q=oauth", headers=_auth(token)).get_json()["users"][0]
    assert oauth["provider"] == "google"
    assert oauth["is_admin"] is False

    password_change = client.patch(
        f"/admin/users/{oauth['id']}",
        headers=_auth(token),
        json={"password": "AnotherPass!123"},
    )
    assert password_change.status_code == 409
    assert password_change.get_json()["error"] == "oauth_account"

    renamed = client.patch(
        f"/admin/users/{oauth['id']}",
        headers=_auth(token),
        json={"display_name": "Renamed OAuth"},
    )
    assert renamed.status_code == 200
    assert renamed.get_json()["display_name"] == "Renamed OAuth"


def test_cannot_delete_own_user_account(app, client):
    _seed_root_admin(app)
    token = _login(client)
    me = client.get("/admin/auth/me", headers=_auth(token)).get_json()
    with app.app_context():
        user_id = db.session.query(User).filter(User.email == me["email"]).one().id

    removed = client.delete(f"/admin/users/{user_id}", headers=_auth(token))
    assert removed.status_code == 409
    assert removed.get_json()["error"] == "cannot_delete_self"
