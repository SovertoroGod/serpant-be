import stat

from scripts.setup_env import setup_environment


def test_setup_creates_private_env_with_random_secret(tmp_path):
    (tmp_path / ".env.example").write_text("SECRET_KEY=\nDATABASE=test.db\n", encoding="utf-8")
    assert setup_environment(tmp_path) is True
    target = tmp_path / ".env"
    contents = target.read_text(encoding="utf-8")
    secret = contents.splitlines()[0].split("=", 1)[1]
    assert len(secret) == 64
    assert "DATABASE=test.db" in contents
    assert stat.S_IMODE(target.stat().st_mode) == 0o600


def test_setup_does_not_replace_existing_env(tmp_path):
    (tmp_path / ".env.example").write_text("SECRET_KEY=\n", encoding="utf-8")
    (tmp_path / ".env").write_text("SECRET_KEY=existing-value\n", encoding="utf-8")
    assert setup_environment(tmp_path) is False
    assert (tmp_path / ".env").read_text(encoding="utf-8") == "SECRET_KEY=existing-value\n"
