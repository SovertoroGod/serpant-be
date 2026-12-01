"""Tests for the admin dataset preprocessing endpoints."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from app import create_app
from app.services.admin import create_local_admin_user, init_admin_db


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _make_image(path: Path, size: tuple[int, int], color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)


def _build_app(tmp_path, dataset_path: str) -> object:
    model_dir = tmp_path / "models" / "test-run"
    _write_json(model_dir / "class_names.json", ["cobra", "unknown"])
    _write_json(
        model_dir / "preprocessing.json",
        {"image_size": [32, 32], "color_mode": "RGB", "rescaling": "x / 127.5 - 1"},
    )
    _write_json(
        model_dir / "metadata.json",
        {
            "run_id": "test-run",
            "class_names": ["cobra", "unknown"],
            "augmentation": {
                "rotation_range": 20.0,
                "width_shift_range": 0.1,
                "height_shift_range": 0.1,
                "horizontal_flip": True,
            },
        },
    )
    app = create_app(
        {
            "TESTING": True,
            "SECRET_KEY": "test-only-secret-not-for-deployment-123456789",
            "DATABASE": str(tmp_path / "test.db"),
            "PREDICTION_UPLOAD_DIR": str(tmp_path / "prediction-images"),
            "CORS_ORIGINS": ["http://localhost:5173"],
            "MODEL_DIR": str(model_dir),
            "RESULTS_PATH": str(tmp_path / "results"),
            "DATASET_SAMPLE_PATH": dataset_path,
        }
    )
    with app.app_context():
        init_admin_db()
        create_local_admin_user("root@example.com", "StrongPass!123")
    return app


@pytest.fixture
def preprocessing_app(tmp_path):
    dataset = tmp_path / "dataset-clean"
    _make_image(dataset / "valid" / "cobra" / "a.jpg", (64, 48), (200, 30, 30))
    _make_image(dataset / "valid" / "cobra" / "b.png", (40, 40), (30, 200, 30))
    _make_image(dataset / "train" / "cobra" / "c.jpg", (50, 50), (30, 30, 200))
    _make_image(dataset / "train" / "unknown" / "d.jpg", (50, 50), (120, 120, 120))
    (dataset / "valid" / "cobra" / "notes.txt").write_text("ignored", encoding="utf-8")
    return _build_app(tmp_path, str(dataset))


def _token(client) -> str:
    response = client.post(
        "/admin/auth/login",
        json={"email": "root@example.com", "password": "StrongPass!123"},
    )
    assert response.status_code == 200
    return response.get_json()["session_token"]


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_preprocessing_requires_admin_authentication(preprocessing_app):
    client = preprocessing_app.test_client()
    assert client.get("/admin/model/preprocessing-options").status_code == 401
    assert (
        client.get(
            "/admin/model/preprocessing-sample?split=valid&class=cobra&index=0"
        ).status_code
        == 401
    )


def test_preprocessing_options_lists_splits_and_counts(preprocessing_app):
    client = preprocessing_app.test_client()
    response = client.get(
        "/admin/model/preprocessing-options", headers=_auth(_token(client))
    )
    assert response.status_code == 200
    body = response.get_json()
    assert body["dataset_available"] is True
    assert body["dataset_label"] == "dataset-clean"
    assert [split["id"] for split in body["splits"]] == ["train", "valid"]
    valid = body["splits"][1]
    assert valid["classes"] == [{"name": "cobra", "count": 2}]


def test_preprocessing_sample_walks_the_served_pipeline(preprocessing_app):
    client = preprocessing_app.test_client()
    response = client.get(
        "/admin/model/preprocessing-sample?split=valid&class=cobra&index=1",
        headers=_auth(_token(client)),
    )
    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"

    body = response.get_json()
    assert body["class_name"] == "cobra"
    assert body["index"] == 1
    assert body["available_count"] == 2
    assert body["file_name"] == "b.png"
    assert body["image_size"] == [32, 32]
    assert body["rescaling"] == "x / 127.5 - 1"
    assert body["source"]["format"] == "PNG"
    assert body["source"]["width"] == 40

    assert [stage["id"] for stage in body["stages"]] == [
        "source",
        "exif_rgb",
        "resize",
        "model_input",
        "model_rescaling",
    ]
    for stage in body["stages"]:
        assert stage["image"].startswith("data:image/jpeg;base64,")

    assert body["pixel_stats"]["model_input"]["min"] >= 0
    assert body["pixel_stats"]["model_input"]["max"] <= 255
    assert -1 <= body["pixel_stats"]["rescaled"]["min"] <= 1
    assert -1 <= body["pixel_stats"]["rescaled"]["max"] <= 1

    augmentation = body["augmentation"]
    assert augmentation["training_only"] is True
    assert augmentation["parameters"]["rotation_range"] == 20.0
    assert [sample["id"] for sample in augmentation["samples"]] == ["rotate", "shift", "flip"]


def test_preprocessing_rejects_bad_selections(preprocessing_app):
    client = preprocessing_app.test_client()
    headers = _auth(_token(client))

    missing = client.get(
        "/admin/model/preprocessing-sample?split=valid&class=cobra&index=9", headers=headers
    )
    assert missing.status_code == 400
    assert missing.get_json()["error"] == "invalid_sample"

    traversal = client.get(
        "/admin/model/preprocessing-sample?split=valid&class=..%2F..%2Fetc&index=0",
        headers=headers,
    )
    assert traversal.status_code == 400

    bad_index = client.get(
        "/admin/model/preprocessing-sample?split=valid&class=cobra&index=abc", headers=headers
    )
    assert bad_index.status_code == 400


def test_preprocessing_reports_missing_dataset(tmp_path):
    app = _build_app(tmp_path, str(tmp_path / "absent-dataset"))
    client = app.test_client()
    headers = _auth(_token(client))

    options = client.get("/admin/model/preprocessing-options", headers=headers)
    assert options.status_code == 404
    assert options.get_json()["error"] == "dataset_unavailable"

    sample = client.get(
        "/admin/model/preprocessing-sample?split=valid&class=cobra&index=0", headers=headers
    )
    assert sample.status_code == 404
    assert sample.get_json()["error"] == "dataset_unavailable"
