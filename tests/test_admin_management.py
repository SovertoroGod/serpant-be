"""Tests for admin account management endpoints."""

from __future__ import annotations

from app.services.admin import create_local_admin_user, init_admin_db


def _seed_root_admin(
    app, email: str = "root@example.com", password: str = "StrongPass!123"
) -> None:
    with app.app_context():
        init_admin_db()
        create_local_admin_user(email, password)


def _login(client, email: str = "root@example.com", password: str = "StrongPass!123") -> str:
    response = client.post("/admin/auth/login", json={"email": email, "password": password})
    assert response.status_code == 200
    return response.get_json()["session_token"]


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_admin_management_requires_authentication(client):
    assert client.get("/admin/admins").status_code == 401
    assert client.post("/admin/admins", json={}).status_code == 401


def test_admin_create_list_update_delete(app, client):
    _seed_root_admin(app)
    token = _login(client)

    listed = client.get("/admin/admins", headers=_auth(token))
    assert listed.status_code == 200
    assert listed.headers["Cache-Control"] == "no-store"
    body = listed.get_json()
    assert body["total"] == 1
    assert body["admins"][0]["email"] == "root@example.com"
    assert body["admins"][0]["is_active"] is True

    created = client.post(
        "/admin/admins",
        headers=_auth(token),
        json={"email": "ops@example.com", "password": "AnotherPass!123"},
    )
    assert created.status_code == 201
    ops = created.get_json()
    assert ops["email"] == "ops@example.com"
    assert ops["is_active"] is True

    assert client.post("/admin/auth/login", json={
        "email": "ops@example.com",
        "password": "AnotherPass!123",
    }).status_code == 200

    updated = client.patch(
        f"/admin/admins/{ops['id']}",
        headers=_auth(token),
        json={"email": "ops2@example.com", "is_active": False},
    )
    assert updated.status_code == 200
    assert updated.get_json()["email"] == "ops2@example.com"
    assert updated.get_json()["is_active"] is False
    assert client.post("/admin/auth/login", json={
        "email": "ops2@example.com",
        "password": "AnotherPass!123",
    }).status_code == 401

    reactivated = client.patch(
        f"/admin/admins/{ops['id']}",
        headers=_auth(token),
        json={"is_active": True, "password": "ChangedPass!123"},
    )
    assert reactivated.status_code == 200
    assert reactivated.get_json()["is_active"] is True
    assert client.post("/admin/auth/login", json={
        "email": "ops2@example.com",
        "password": "ChangedPass!123",
    }).status_code == 200

    removed = client.delete(f"/admin/admins/{ops['id']}", headers=_auth(token))
    assert removed.status_code == 200
    body = client.get("/admin/admins", headers=_auth(token)).get_json()
    assert body["total"] == 1
    assert [admin["email"] for admin in body["admins"]] == ["root@example.com"]


def test_admin_list_supports_sorting(app, client):
    _seed_root_admin(app)
    token = _login(client)
    for email in ("zeta@example.com", "alpha@example.com"):
        created = client.post(
            "/admin/admins",
            headers=_auth(token),
            json={"email": email, "password": "AnotherPass!123"},
        )
        assert created.status_code == 201

    ascending = client.get("/admin/admins?sort=email&order=asc", headers=_auth(token))
    assert ascending.status_code == 200
    assert [admin["email"] for admin in ascending.get_json()["admins"]] == [
        "alpha@example.com",
        "root@example.com",
        "zeta@example.com",
    ]

    descending = client.get("/admin/admins?sort=email&order=desc", headers=_auth(token))
    assert descending.status_code == 200
    assert [admin["email"] for admin in descending.get_json()["admins"]] == [
        "zeta@example.com",
        "root@example.com",
        "alpha@example.com",
    ]

    invalid_sort = client.get("/admin/admins?sort=password", headers=_auth(token))
    assert invalid_sort.status_code == 400
    assert invalid_sort.get_json()["error"] == "invalid_sort"

    invalid_order = client.get("/admin/admins?sort=email&order=sideways", headers=_auth(token))
    assert invalid_order.status_code == 400
    assert invalid_order.get_json()["error"] == "invalid_sort"


def test_admin_list_supports_search(app, client):
    _seed_root_admin(app)
    token = _login(client)
    for email in ("ops@example.com", "alice@other.org"):
        created = client.post(
            "/admin/admins",
            headers=_auth(token),
            json={"email": email, "password": "AnotherPass!123"},
        )
        assert created.status_code == 201

    by_domain = client.get("/admin/admins?q=EXAMPLE", headers=_auth(token))
    assert by_domain.status_code == 200
    body = by_domain.get_json()
    assert [admin["email"] for admin in body["admins"]] == [
        "root@example.com",
        "ops@example.com",
    ]
    assert body["total"] == 2

    combined = client.get("/admin/admins?q=example&sort=email&order=desc", headers=_auth(token))
    assert combined.status_code == 200
    assert [admin["email"] for admin in combined.get_json()["admins"]] == [
        "root@example.com",
        "ops@example.com",
    ]

    no_match = client.get("/admin/admins?q=nobody", headers=_auth(token))
    assert no_match.status_code == 200
    assert no_match.get_json()["admins"] == []
    assert no_match.get_json()["total"] == 0

    too_long = client.get(f"/admin/admins?q={'a' * 101}", headers=_auth(token))
    assert too_long.status_code == 400
    assert too_long.get_json()["error"] == "invalid_search"


def test_admin_list_supports_pagination(app, client):
    _seed_root_admin(app)
    token = _login(client)
    for email in ("a@example.com", "b@example.com", "c@example.com"):
        created = client.post(
            "/admin/admins",
            headers=_auth(token),
            json={"email": email, "password": "AnotherPass!123"},
        )
        assert created.status_code == 201

    first = client.get("/admin/admins?sort=email&per_page=2&page=1", headers=_auth(token))
    assert first.status_code == 200
    body = first.get_json()
    assert [admin["email"] for admin in body["admins"]] == [
        "a@example.com",
        "b@example.com",
    ]
    assert body["total"] == 4
    assert body["page"] == 1
    assert body["per_page"] == 2
    assert body["total_pages"] == 2

    second = client.get("/admin/admins?sort=email&per_page=2&page=2", headers=_auth(token))
    assert [admin["email"] for admin in second.get_json()["admins"]] == [
        "c@example.com",
        "root@example.com",
    ]

    beyond = client.get("/admin/admins?sort=email&per_page=2&page=3", headers=_auth(token))
    assert beyond.get_json()["admins"] == []
    assert beyond.get_json()["total"] == 4

    invalid_page = client.get("/admin/admins?page=0", headers=_auth(token))
    assert invalid_page.status_code == 400
    assert invalid_page.get_json()["error"] == "invalid_pagination"

    invalid_per_page = client.get("/admin/admins?per_page=51", headers=_auth(token))
    assert invalid_per_page.status_code == 400
    assert invalid_per_page.get_json()["error"] == "invalid_pagination"


def test_admin_management_validates_payloads(app, client):
    _seed_root_admin(app)
    token = _login(client)

    weak = client.post(
        "/admin/admins",
        headers=_auth(token),
        json={"email": "weak@example.com", "password": "short"},
    )
    assert weak.status_code == 400
    assert weak.get_json()["error"] == "weak_password"

    invalid_email = client.post(
        "/admin/admins",
        headers=_auth(token),
        json={"email": "not-an-email", "password": "AnotherPass!123"},
    )
    assert invalid_email.status_code == 400

    duplicate = client.post(
        "/admin/admins",
        headers=_auth(token),
        json={"email": "root@example.com", "password": "AnotherPass!123"},
    )
    assert duplicate.status_code == 409

    unknown_field = client.post(
        "/admin/admins",
        headers=_auth(token),
        json={"email": "x@example.com", "password": "AnotherPass!123", "role": "admin"},
    )
    assert unknown_field.status_code == 400

    missing_body = client.patch("/admin/admins/1", headers=_auth(token), json={})
    assert missing_body.status_code == 400


def test_admin_cannot_deactivate_or_remove_self(app, client):
    _seed_root_admin(app)
    token = _login(client)
    me = client.get("/admin/auth/me", headers=_auth(token)).get_json()

    deactivate = client.patch(
        f"/admin/admins/{me['id']}",
        headers=_auth(token),
        json={"is_active": False},
    )
    assert deactivate.status_code == 409
    assert deactivate.get_json()["error"] == "cannot_deactivate_self"

    remove = client.delete(f"/admin/admins/{me['id']}", headers=_auth(token))
    assert remove.status_code == 409
    assert remove.get_json()["error"] == "cannot_delete_self"

    assert client.get("/admin/auth/me", headers=_auth(token)).status_code == 200
