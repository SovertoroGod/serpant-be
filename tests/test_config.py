from pathlib import Path

import pytest

from app import config, create_app


def test_relative_paths_do_not_depend_on_cwd(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATABASE", "instance/database.db")
    monkeypatch.setenv("MODEL_PATH", "models/snake_classifier.keras")
    monkeypatch.setenv("DATASET_PATH", "../dataset")
    loaded = config.load_config()
    assert Path(loaded["DATABASE"]) == config.BACKEND_DIR / "instance/database.db"
    assert Path(loaded["MODEL_PATH"]) == config.BACKEND_DIR / "models/snake_classifier.keras"
    assert Path(loaded["DATASET_PATH"]) == config.BACKEND_DIR.parent / "dataset"


def test_absolute_path_is_preserved(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABASE", str(tmp_path / "custom.db"))
    assert config.load_config()["DATABASE"] == str(tmp_path / "custom.db")


def test_environment_wins_over_dotenv(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "BACKEND_DIR", tmp_path)
    (tmp_path / ".env").write_text("SECRET_KEY=from-file\n", encoding="utf-8")
    monkeypatch.setenv("SECRET_KEY", "from-environment")
    assert config.load_config()["SECRET_KEY"] == "from-environment"


def test_config_is_read_for_each_factory_call(monkeypatch, tmp_path):
    overrides = {"SECRET_KEY": "test-only-secret-not-for-deployment-123456789"}
    monkeypatch.setenv("DATABASE", str(tmp_path / "first.db"))
    first = create_app(overrides)
    monkeypatch.setenv("DATABASE", str(tmp_path / "second.db"))
    second = create_app(overrides)
    assert first.config["DATABASE"] != second.config["DATABASE"]


def test_factory_rejects_missing_secret_before_creating_database(tmp_path):
    database = tmp_path / "not-created.db"
    with pytest.raises(ValueError, match="SECRET_KEY"):
        create_app({"SECRET_KEY": "", "DATABASE": str(database)})
    assert not database.exists()


def test_no_cors_origins_means_no_cross_origin_access(tmp_path):
    app = create_app(
        {
            "SECRET_KEY": "test-only-secret-not-for-deployment-123456789",
            "DATABASE": str(tmp_path / "cors.db"),
            "CORS_ORIGINS": [],
        }
    )
    response = app.test_client().get("/health", headers={"Origin": "http://localhost:5173"})
    assert "Access-Control-Allow-Origin" not in response.headers


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("SECRET_KEY", ""),
        ("SECRET_KEY", "short"),
        ("MAX_CONTENT_LENGTH", 0),
        ("MAX_CONTENT_LENGTH", True),
        ("JWT_EXPIRATION_SECONDS", -1),
        ("CONFIDENCE_THRESHOLD", 1.1),
        ("CONFIDENCE_THRESHOLD", float("nan")),
        ("CORS_ORIGINS", ["*"]),
        ("CORS_ORIGINS", ["https://*.example.com"]),
        ("CORS_ORIGINS", ["http://localhost:5173/path"]),
        ("CORS_ORIGINS", "http://localhost:5173"),
    ],
)
def test_rejects_invalid_config(app, key, value):
    settings = dict(app.config)
    settings[key] = value
    with pytest.raises(ValueError, match=key):
        config.validate_config(settings)
