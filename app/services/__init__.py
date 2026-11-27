"""Persistence helpers for the authentication module.

The app currently ships with a SQLite database plus a minimal Flask-SQLAlchemy
extension. The service layer below preserves that structure instead of
replacing it with ad-hoc SQL. The repository functions are intentionally small
and deterministic so they can be covered by a service-focused test suite under
`serpant-be/tests/test_services_auth.py`.
"""

from __future__ import annotations

import sqlite3

from flask import current_app
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import event
from sqlalchemy.engine import Engine

db = SQLAlchemy()


@event.listens_for(Engine, "connect")
def _set_sqlite_foreign_keys(dbapi_connection, _connection_record) -> None:
    if isinstance(dbapi_connection, sqlite3.Connection):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys = ON")
        cursor.close()


_BASE_USER_MODEL = """
CREATE TABLE IF NOT EXISTS user (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    email         TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    provider      TEXT NOT NULL DEFAULT 'local',
    provider_id   TEXT NOT NULL DEFAULT '',
    display_name  TEXT NOT NULL DEFAULT '',
    created_at    REAL NOT NULL,
    updated_at    REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS ix_user_email ON user (email);
CREATE INDEX IF NOT EXISTS ix_user_provider_provider_id
    ON user (provider, provider_id);
"""

_OAUTH_STATE_TABLE = """
CREATE TABLE IF NOT EXISTS oauth_state (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    provider   TEXT NOT NULL,
    state      TEXT NOT NULL UNIQUE,
    verifier   TEXT NOT NULL,
    challenge  TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS ix_oauth_state_provider_state
    ON oauth_state (provider, state);
"""

_ACCESS_TOKEN_TABLE = """
CREATE TABLE IF NOT EXISTS oauth_access_token (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id    INTEGER NOT NULL,
    provider   TEXT NOT NULL,
    token_hash TEXT NOT NULL UNIQUE,
    refresh_at REAL NOT NULL,
    created_at REAL NOT NULL,
    FOREIGN KEY (user_id) REFERENCES user (id)
);

CREATE INDEX IF NOT EXISTS ix_oauth_access_token_provider_user_id
    ON oauth_access_token (provider, user_id);
"""


_REFRESH_TOKEN_TABLE = """
CREATE TABLE IF NOT EXISTS auth_refresh_token (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id    INTEGER NOT NULL,
    session_id TEXT NOT NULL,
    token_hash TEXT NOT NULL UNIQUE,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    rotated_at REAL,
    revoked_at REAL,
    FOREIGN KEY (user_id) REFERENCES user (id)
);

CREATE INDEX IF NOT EXISTS ix_auth_refresh_token_session_id
    ON auth_refresh_token (session_id);
CREATE INDEX IF NOT EXISTS ix_auth_refresh_token_user_id
    ON auth_refresh_token (user_id);
"""


_PREDICTION_HISTORY_TABLE = """
CREATE TABLE IF NOT EXISTS prediction_history (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id         INTEGER NOT NULL,
    model_id        TEXT NOT NULL,
    status          TEXT NOT NULL CHECK (status IN ('accepted', 'rejected')),
    predicted_class TEXT,
    confidence      REAL NOT NULL,
    threshold       REAL NOT NULL,
    image_filename  TEXT NOT NULL,
    image_mime      TEXT NOT NULL,
    image_bytes     INTEGER NOT NULL,
    created_at      REAL NOT NULL,
    FOREIGN KEY (user_id) REFERENCES user (id)
);

CREATE INDEX IF NOT EXISTS ix_prediction_history_user_created
    ON prediction_history (user_id, created_at);
"""


def init_db(app) -> None:
    # Flask-SQLAlchemy reads the database URI from SQLALCHEMY_DATABASE_URI.
    # The app config keeps DATABASE as the source of truth, so mirror it
    # before initializing the shared extension.
    if "SQLALCHEMY_DATABASE_URI" not in app.config and "DATABASE" in app.config:
        app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///" + app.config["DATABASE"]
    db.init_app(app)
    with app.app_context():
        for statement in (
            _BASE_USER_MODEL,
            _OAUTH_STATE_TABLE,
            _ACCESS_TOKEN_TABLE,
            _REFRESH_TOKEN_TABLE,
            _PREDICTION_HISTORY_TABLE,
        ):
            for stmt in statement.split(";"):
                if stmt.strip():
                    db.session.execute(db.text(stmt))
        db.session.commit()


def session_db() -> "db":
    return current_app.extensions["sqlalchemy"]


class User(db.Model):  # type: ignore[no-redef]
    __tablename__ = "user"

    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(254), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    provider = db.Column(db.String(32), nullable=False, default="local")
    provider_id = db.Column(db.String(255), nullable=False, default="")
    display_name = db.Column(db.String(128), nullable=False, default="")
    created_at = db.Column(db.Float, nullable=False)
    updated_at = db.Column(db.Float, nullable=False)

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return f"<User {self.email}>"


class OAuthState(db.Model):  # type: ignore[no-redef]
    __tablename__ = "oauth_state"

    id = db.Column(db.Integer, primary_key=True)
    provider = db.Column(db.String(32), nullable=False)
    state = db.Column(db.String(255), unique=True, nullable=False)
    verifier = db.Column(db.String(255), nullable=False)
    challenge = db.Column(db.String(255), nullable=False, default="")
    created_at = db.Column(db.Float, nullable=False)


class OAuthAccessToken(db.Model):  # type: ignore[no-redef]
    __tablename__ = "oauth_access_token"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    provider = db.Column(db.String(32), nullable=False)
    token_hash = db.Column(db.String(255), unique=True, nullable=False)
    refresh_at = db.Column(db.Float, nullable=False)
    created_at = db.Column(db.Float, nullable=False)

    user = db.relationship("User", backref=db.backref("oauth_tokens", lazy="select"))


class AuthRefreshToken(db.Model):  # type: ignore[no-redef]
    __tablename__ = "auth_refresh_token"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    session_id = db.Column(db.String(64), nullable=False)
    token_hash = db.Column(db.String(64), unique=True, nullable=False)
    created_at = db.Column(db.Float, nullable=False)
    expires_at = db.Column(db.Float, nullable=False)
    rotated_at = db.Column(db.Float, nullable=True)
    revoked_at = db.Column(db.Float, nullable=True)
