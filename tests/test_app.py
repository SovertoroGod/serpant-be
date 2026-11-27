import os
import shutil
import subprocess
import sys

from flask import request

from app.config import BACKEND_DIR


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json == {"status": "ok", "service": "serpent-snap-api"}


def test_all_blueprints_are_registered(app):
    assert set(app.blueprints) == {
        "health",
        "auth",
        "users",
        "cards",
        "snakes",
        "predict",
        "reports",
        "admin",
        "history",
    }


def test_unimplemented_endpoints_are_not_fake_successes(client):
    # "/login", "/register", and "POST /predict" are real endpoints; the
    # unimplemented base routes still return 404 for everything else.
    for path in ("/users", "/snakes", "/cards"):
        assert client.get(path).status_code == 404


def test_missing_route_returns_json(client):
    response = client.get("/missing")
    assert response.status_code == 404
    assert response.is_json
    assert response.json["error"] == "Not Found"


def test_method_error_preserves_allow_header(client):
    response = client.post("/health")
    assert response.status_code == 405
    assert response.json["error"] == "Method Not Allowed"
    assert "GET" in response.headers["Allow"]


def test_allowed_cors_origin(client):
    response = client.get("/health", headers={"Origin": "http://localhost:5173"})
    assert response.headers["Access-Control-Allow-Origin"] == "http://localhost:5173"


def test_other_cors_origin_is_not_allowed(client):
    response = client.get("/health", headers={"Origin": "https://untrusted.example"})
    assert "Access-Control-Allow-Origin" not in response.headers


def test_oversized_request_returns_json(app):
    app.config["MAX_CONTENT_LENGTH"] = 16

    @app.post("/test-upload")
    def upload():
        return {"bytes": len(request.get_data())}

    response = app.test_client().post("/test-upload", data=b"a" * 32)
    assert response.status_code == 413
    assert response.json["error"] == "Request Entity Too Large"


def test_unexpected_error_does_not_leak_details(app, caplog):
    @app.get("/test-error")
    def fail():
        raise RuntimeError("private diagnostic detail")

    response = app.test_client().get("/test-error")
    assert response.status_code == 500
    assert "private diagnostic detail" not in response.get_data(as_text=True)
    assert "private diagnostic detail" in caplog.text


def test_factory_starts_without_dataset_or_tensorflow(tmp_path):
    environment = os.environ.copy()
    environment.update(
        PYTHONPATH=str(BACKEND_DIR),
        SECRET_KEY="test-only-secret-not-for-deployment-123456789",
        DATABASE=str(tmp_path / "isolated.db"),
        DATASET_PATH=str(tmp_path / "missing-dataset"),
        MODEL_PATH=str(tmp_path / "missing.keras"),
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from app import create_app; "
            "app = create_app(); "
            "assert app.test_client().get('/health').status_code == 200; "
            "assert 'tensorflow' not in sys.modules",
        ],
        env=environment,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_wsgi_runs_in_standalone_checkout_without_workspace(tmp_path):
    checkout = tmp_path / "independent-backend"
    shutil.copytree(
        BACKEND_DIR / "app", checkout / "app", ignore=shutil.ignore_patterns("__pycache__")
    )
    shutil.copy2(BACKEND_DIR / "wsgi.py", checkout / "wsgi.py")
    environment = os.environ.copy()
    for key in ("DATABASE", "MODEL_PATH", "CLASS_NAMES_PATH", "DATASET_PATH", "RESULTS_PATH"):
        environment.pop(key, None)
    environment.update(
        PYTHONPATH=str(checkout),
        SECRET_KEY="test-only-secret-not-for-deployment-123456789",
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from pathlib import Path; from wsgi import app; "
            "root = Path(app.root_path).parent; "
            "assert Path(app.config['DATABASE']) == root / 'instance/database.db'; "
            "assert Path(app.config['MODEL_PATH']) == root / 'models/snake_classifier.keras'; "
            "assert not Path(app.config['DATASET_PATH']).exists(); "
            "assert app.test_client().get('/health').status_code == 200",
        ],
        env=environment,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == 0, result.stderr
