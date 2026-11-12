import pytest

from app import create_app


@pytest.fixture
def app(tmp_path):
    return create_app(
        {
            "TESTING": True,
            "SECRET_KEY": "test-only-secret-not-for-deployment-123456789",
            "DATABASE": str(tmp_path / "test.db"),
            "CORS_ORIGINS": ["http://localhost:5173"],
        }
    )


@pytest.fixture
def client(app):
    return app.test_client()
