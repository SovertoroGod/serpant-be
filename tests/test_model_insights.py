"""Tests for the admin model-insights endpoint."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app import create_app
from app.services.admin import create_local_admin_user, init_admin_db


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.fixture
def insights_app(tmp_path):
    model_dir = tmp_path / "models" / "test-run"
    results_dir = tmp_path / "results"
    _write_json(
        model_dir / "metadata.json",
        {
            "run_id": "test-run",
            "model": "mobilenetv2",
            "seed": 42,
            "class_names": ["cobra", "unknown"],
            "counts": {"train": {"cobra": 6, "unknown": 3}, "valid": {"cobra": 2, "unknown": 1}},
            "class_weights": {"0": 0.75, "1": 1.5},
            "threshold": {"value": 0.5, "source": "valid"},
            "preprocessing": {"image_size": [224, 224], "color_mode": "RGB"},
        },
    )
    _write_json(model_dir / "class_names.json", ["cobra", "unknown"])
    _write_json(
        results_dir / "test-run" / "validation.json",
        {
            "split": "valid",
            "samples": 3,
            "accuracy": 0.6667,
            "macro_f1": 0.6,
            "per_class": {
                "cobra": {
                    "precision": 1.0,
                    "recall": 0.5,
                    "f1": 0.6667,
                    "support": 2,
                    "rejected": 1,
                },
            },
            "confusion_matrix": [[1, 1], [0, 1]],
            "confusion_matrix_axes": ["cobra", "unknown"],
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
            "RESULTS_PATH": str(results_dir),
        }
    )
    with app.app_context():
        init_admin_db()
        create_local_admin_user("root@example.com", "StrongPass!123")
    return app


def _token(client) -> str:
    response = client.post(
        "/admin/auth/login",
        json={"email": "root@example.com", "password": "StrongPass!123"},
    )
    assert response.status_code == 200
    return response.get_json()["session_token"]


def test_model_insights_requires_admin_authentication(insights_app):
    client = insights_app.test_client()
    assert client.get("/admin/model/insights").status_code == 401


def test_model_insights_projects_bundle_and_validation(insights_app):
    client = insights_app.test_client()
    response = client.get(
        "/admin/model/insights",
        headers={"Authorization": f"Bearer {_token(client)}"},
    )
    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"

    body = response.get_json()
    assert body["bundle"]["run_id"] == "test-run"
    assert body["bundle"]["model"] == "mobilenetv2"
    assert body["dataset"] == {
        "train_total": 9,
        "valid_total": 3,
        "counts": {"train": {"cobra": 6, "unknown": 3}, "valid": {"cobra": 2, "unknown": 1}},
    }
    assert body["threshold"]["value"] == 0.5
    assert body["preprocessing"]["image_size"] == [224, 224]
    assert body["evaluation"]["accuracy"] == 0.6667
    assert body["evaluation"]["confusion_matrix"] == [[1, 1], [0, 1]]

    cobra = body["classes"][0]
    assert cobra["name"] == "cobra"
    assert cobra["train_count"] == 6
    assert cobra["class_weight"] == 0.75
    assert cobra["recall"] == 0.5

    unknown = body["classes"][1]
    assert unknown["precision"] is None
    assert unknown["class_weight"] == 1.5
