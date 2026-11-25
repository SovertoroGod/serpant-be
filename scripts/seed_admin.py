"""Idempotent operator seeder for admin tables, canonical snake cards, and an admin account.

Reads optional ``ADMIN_SEED_EMAIL`` and ``ADMIN_SEED_PASSWORD`` environment variables for
non-interactive setups, or prompts interactively with hidden password input. Never embeds
a default password or accepts passwords as CLI arguments.
"""

from __future__ import annotations

import getpass
import os
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import create_app  # noqa: E402
from app.models.admin import Admin  # noqa: E402
from app.services import db  # noqa: E402
from app.services.admin import (  # noqa: E402
    MIN_PASSWORD_LENGTH,
    AdminServiceError,
    create_local_admin_user,
    init_admin_db,
    is_valid_email,
    normalize_email,
    provision_existing_local_admin,
)
from app.services.auth import User  # noqa: E402


def seed_admin(app=None) -> int:
    """Initialize admin tables/cards and seed one local administrator account."""
    flask_app = app or create_app()
    with flask_app.app_context():
        card_result = init_admin_db()
        print(
            f"Admin tables ready. Seeded {card_result['inserted']} missing card(s); "
            f"{card_result['existing']} existing card(s) preserved."
        )

        raw_email = os.getenv("ADMIN_SEED_EMAIL") or input("Admin email: ")
        email = normalize_email(raw_email)
        if not is_valid_email(email):
            print("Error: A valid email address is required.", file=sys.stderr)
            return 1

        existing_user = db.session.query(User).filter(User.email == email).one_or_none()
        if existing_user is not None:
            if existing_user.provider != "local" or not existing_user.password_hash:
                print(
                    "Error: This email belongs to an OAuth-only account and cannot be used for "
                    "local admin authentication.",
                    file=sys.stderr,
                )
                return 1

            existing_admin = (
                db.session.query(Admin).filter(Admin.user_id == existing_user.id).one_or_none()
            )
            if existing_admin is not None and existing_admin.is_active:
                print(f"Admin membership is already active for {email}.")
                return 0

            confirm = input(
                f"Local account {email} already exists. Grant/reactivate admin membership "
                "without changing its password? [y/N]: "
            )
            if confirm.strip().lower() not in {"y", "yes"}:
                print("Admin seeding cancelled.")
                return 1

            try:
                admin, action = provision_existing_local_admin(existing_user)
            except AdminServiceError as exc:
                print(f"Error: {exc.message}", file=sys.stderr)
                return 1
            print(f"Admin membership {action} for {email} (admin id: {admin.id}).")
            return 0

        env_password = os.getenv("ADMIN_SEED_PASSWORD")
        if env_password is not None:
            password = env_password
        else:
            password = getpass.getpass(f"Password (minimum {MIN_PASSWORD_LENGTH} characters): ")
            confirm_pw = getpass.getpass("Repeat for confirmation: ")
            if password != confirm_pw:
                print("Error: Passwords do not match.", file=sys.stderr)
                return 1

        try:
            user, admin = create_local_admin_user(email, password)
        except AdminServiceError as exc:
            print(f"Error: {exc.message}", file=sys.stderr)
            return 1

        print(f"Seeded admin account for {user.email} (admin id: {admin.id}).")
        return 0


if __name__ == "__main__":
    raise SystemExit(seed_admin())
