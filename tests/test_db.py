import sqlite3

import pytest

from app.db import get_db, init_db


def test_schema_is_created_without_seed_credentials(app):
    with app.app_context():
        db = get_db()
        tables = {
            row["name"] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        assert {"users", "cards", "snakes", "snake_cards"} <= tables
        assert db.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0
        assert db.execute("PRAGMA foreign_keys").fetchone()[0] == 1


def test_reinitialization_keeps_records(app):
    with app.app_context():
        with get_db() as db:
            db.execute(
                "INSERT INTO users (name, email, password_hash) VALUES (?, ?, ?)",
                ("Test", "test@example.com", "test-hash"),
            )
        init_db()
        assert db.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 1


def test_connections_are_reused_and_closed(app):
    with app.app_context():
        connection = get_db()
        assert connection is get_db()
    with pytest.raises(sqlite3.ProgrammingError):
        connection.execute("SELECT 1")


def test_transaction_rolls_back_on_error(app):
    with app.app_context():
        with pytest.raises(RuntimeError), get_db() as db:
            db.execute("INSERT INTO cards (title, content) VALUES ('test', 'content')")
            raise RuntimeError("rollback")
        assert get_db().execute("SELECT COUNT(*) FROM cards").fetchone()[0] == 0


def test_user_email_is_case_insensitively_unique(app):
    with app.app_context(), get_db() as db:
        db.execute(
            "INSERT INTO users (name, email, password_hash) VALUES ('A', 'a@example.com', 'hash')"
        )
        with pytest.raises(sqlite3.IntegrityError):
            db.execute(
                "INSERT INTO users (name, email, password_hash) VALUES (?, ?, ?)",
                ("B", "A@example.com", "hash"),
            )


def test_init_db_cli(app):
    result = app.test_cli_runner().invoke(args=["init-db"])
    assert result.exit_code == 0, result.output
    assert "existing records preserved" in result.output
