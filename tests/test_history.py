"""Signed-in prediction history: persistence, ownership, and image serving."""

from __future__ import annotations

import io

import pytest
from PIL import Image

from app.services.classifier import PredictionResult
from app.services.history import MAX_HISTORY_ITEMS

EXPORT_THRESHOLD = 0.4586234390735627

REGISTER = {
    "email": "history-user@example.com",
    "username": "History User",
    "password": "long-password-123",
}


def image_bytes(
    size: tuple[int, int] = (32, 24),
    color: tuple[int, int, int] = (120, 140, 90),
    fmt: str = "PNG",
) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format=fmt)
    return buffer.getvalue()


def accepted_result() -> PredictionResult:
    return PredictionResult(
        model_id="mobilenetv2-clean",
        status="accepted",
        predicted_class="cobra",
        confidence=0.91,
        threshold=EXPORT_THRESHOLD,
    )


class FakeService:
    def __init__(self, result: PredictionResult | None = None):
        self.result = result or accepted_result()

    def classify(self, _raw):
        return self.result


def register(client, **overrides):
    response = client.post("/register", json={**REGISTER, **overrides})
    assert response.status_code == 201, response.get_json()
    return response.get_json()


def auth_headers(session) -> dict[str, str]:
    return {"Authorization": f"Bearer {session['access_token']}"}


def predict(client, session=None, raw=None):
    headers = auth_headers(session) if session else {}
    return client.post(
        "/predict",
        data={"image": (io.BytesIO(raw if raw is not None else image_bytes()), "snake.png")},
        content_type="multipart/form-data",
        headers=headers,
    )


def history(client, session):
    return client.get("/history", headers=auth_headers(session))


def test_signed_in_prediction_is_saved_with_its_image(app, client):
    session = register(client)
    app.extensions["snake_classifier"] = FakeService()
    raw = image_bytes()

    response = predict(client, session, raw)
    assert response.status_code == 200
    assert isinstance(response.json["history_id"], int)

    listing = history(client, session)
    assert listing.status_code == 200
    items = listing.json["items"]
    assert len(items) == 1
    item = items[0]
    assert item["id"] == response.json["history_id"]
    assert item["predicted_class"] == "cobra"
    assert item["status"] == "accepted"
    assert item["image_url"] == f"/history/{item['id']}/image"

    image = client.get(item["image_url"], headers=auth_headers(session))
    assert image.status_code == 200
    assert image.mimetype == "image/png"
    assert image.data == raw
    assert image.headers["Cache-Control"] == "private, no-store"
    assert image.headers["X-Content-Type-Options"] == "nosniff"


def test_anonymous_prediction_is_still_allowed_but_not_saved(app, client):
    app.extensions["snake_classifier"] = FakeService()

    response = predict(client)
    assert response.status_code == 200
    assert "history_id" not in response.json

    assert client.get("/history").status_code == 401


def test_history_requires_a_valid_bearer_token(client):
    missing = client.get("/history")
    assert missing.status_code == 401
    assert missing.json["error"] == "missing_token"

    invalid = client.get("/history", headers={"Authorization": "Bearer not-a-token"})
    assert invalid.status_code == 401
    assert invalid.json["error"] == "invalid_token"


def test_an_invalid_token_rejects_the_prediction_before_inference(app, client):
    class ExplodingService(FakeService):
        def classify(self, _raw):
            raise AssertionError("classification must not run")

    app.extensions["snake_classifier"] = ExplodingService()
    response = predict(client, {"access_token": "tampered"})
    assert response.status_code == 401
    assert response.json["error"] == "invalid_token"


def test_rejected_outcomes_are_stored_without_a_named_class(app, client):
    session = register(client)
    app.extensions["snake_classifier"] = FakeService(
        PredictionResult(
            model_id="mobilenetv2-clean",
            status="rejected",
            predicted_class=None,
            confidence=0.12,
            threshold=EXPORT_THRESHOLD,
        )
    )

    assert predict(client, session).status_code == 200
    item = history(client, session).json["items"][0]
    assert item["status"] == "rejected"
    assert item["predicted_class"] is None


def test_history_and_images_are_scoped_to_the_owner(app, client):
    owner = register(client)
    other = register(client, email="other-user@example.com")
    app.extensions["snake_classifier"] = FakeService()

    response = predict(client, owner)
    item = history(client, owner).json["items"][0]

    assert history(client, other).json["items"] == []
    assert client.get(item["image_url"], headers=auth_headers(other)).status_code == 404
    assert response.status_code == 200


def test_history_is_returned_newest_first(app, client):
    session = register(client)
    app.extensions["snake_classifier"] = FakeService()

    ids = []
    for _ in range(3):
        ids.append(predict(client, session).json["history_id"])

    listed = [item["id"] for item in history(client, session).json["items"]]
    assert listed == list(reversed(ids))


def test_history_list_is_capped(app, client):
    session = register(client)
    app.extensions["snake_classifier"] = FakeService()

    for _ in range(MAX_HISTORY_ITEMS + 2):
        predict(client, session)

    assert len(history(client, session).json["items"]) == MAX_HISTORY_ITEMS


def test_an_expired_access_token_cannot_read_history(app, client):
    from app.services.auth import User, create_access_token, session_db

    register(client)
    with app.app_context():
        user = session_db().session.query(User).filter_by(email=REGISTER["email"]).one()
        expired = create_access_token(user.email, user.provider, user.id, ttl_seconds=-10)

    response = client.get("/history", headers={"Authorization": f"Bearer {expired}"})
    assert response.status_code == 401


def test_missing_stored_image_returns_404(app, client, tmp_path):
    session = register(client)
    app.extensions["snake_classifier"] = FakeService()
    predict(client, session)
    item = history(client, session).json["items"][0]

    from pathlib import Path

    files = list(Path(app.config["PREDICTION_UPLOAD_DIR"]).iterdir())
    assert len(files) == 1
    files[0].unlink()

    response = client.get(item["image_url"], headers=auth_headers(session))
    assert response.status_code == 404


@pytest.mark.parametrize("fmt", ["JPEG"])
def test_jpeg_images_are_served_with_the_detected_type(app, client, fmt):
    session = register(client)
    app.extensions["snake_classifier"] = FakeService()
    raw = image_bytes(fmt=fmt)

    response = predict(client, session, raw)
    assert response.status_code == 200
    item = history(client, session).json["items"][0]
    image = client.get(item["image_url"], headers=auth_headers(session))
    assert image.mimetype == "image/jpeg"
    assert image.data == raw
