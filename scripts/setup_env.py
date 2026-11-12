import os
import secrets
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]


def setup_environment(backend_dir=BACKEND_DIR):
    target = backend_dir / ".env"
    template = (backend_dir / ".env.example").read_text(encoding="utf-8")
    content = template.replace("SECRET_KEY=\n", f"SECRET_KEY={secrets.token_hex(32)}\n", 1)
    try:
        descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return False
    with os.fdopen(descriptor, "w", encoding="utf-8") as env_file:
        env_file.write(content)
    return True


if __name__ == "__main__":
    created = setup_environment()
    print("Created .env." if created else "Existing .env preserved.")
