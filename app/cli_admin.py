"""Operator-only Flask CLI commands for admin table setup and provisioning."""

from __future__ import annotations

import click
from flask.cli import with_appcontext

from app.models.admin import Admin
from app.services import db
from app.services.admin import (
    MIN_PASSWORD_LENGTH,
    AdminServiceError,
    create_local_admin_user,
    disable_admin_by_email,
    init_admin_db,
    is_valid_email,
    normalize_email,
    provision_existing_local_admin,
)
from app.services.auth import User


@click.command("admin-init")
@with_appcontext
def admin_init_command() -> None:
    """Create admin/snake_cards tables and seed missing canonical species cards."""
    result = init_admin_db()
    click.echo(
        f"Admin tables ready. Seeded {result['inserted']} missing card(s); "
        f"{result['existing']} existing card(s) preserved."
    )


@click.command("admin-create")
@with_appcontext
def admin_create_command() -> None:
    """Provision an administrator interactively without accepting passwords via arguments."""
    init_admin_db()
    raw_email = click.prompt("Admin email", type=str)
    email = normalize_email(raw_email)
    if not is_valid_email(email):
        raise click.ClickException("A valid email address is required.")

    existing_user = db.session.query(User).filter(User.email == email).one_or_none()
    if existing_user is not None:
        if existing_user.provider != "local" or not existing_user.password_hash:
            raise click.ClickException(
                "This email is already owned by an OAuth-only account and cannot be used for "
                "local admin authentication."
            )
        existing_admin = (
            db.session.query(Admin).filter(Admin.user_id == existing_user.id).one_or_none()
        )
        if existing_admin is not None and existing_admin.is_active:
            click.echo(f"Admin membership is already active for {email}.")
            return
        if not click.confirm(
            f"Local account {email} already exists. Grant/reactivate admin membership without "
            "changing its password?",
            default=False,
        ):
            raise click.ClickException("Admin provisioning cancelled.")
        try:
            admin, action = provision_existing_local_admin(existing_user)
        except AdminServiceError as exc:
            raise click.ClickException(exc.message) from exc
        click.echo(f"Admin membership {action} for {email} (admin id: {admin.id}).")
        return

    password = click.prompt(
        f"Password (minimum {MIN_PASSWORD_LENGTH} characters)",
        hide_input=True,
        confirmation_prompt=True,
        type=str,
    )
    try:
        user, admin = create_local_admin_user(email, password)
    except AdminServiceError as exc:
        raise click.ClickException(exc.message) from exc
    click.echo(f"Created admin account for {user.email} (admin id: {admin.id}).")


@click.command("admin-disable")
@with_appcontext
def admin_disable_command() -> None:
    """Deactivate an administrator membership and revoke its active admin sessions."""
    raw_email = click.prompt("Admin email to disable", type=str)
    email = normalize_email(raw_email)
    if not is_valid_email(email):
        raise click.ClickException("A valid email address is required.")

    if not click.confirm(
        f"Disable admin access and revoke all active admin sessions for {email}?",
        default=False,
    ):
        raise click.ClickException("Operation cancelled.")

    try:
        admin, revoked = disable_admin_by_email(email)
    except AdminServiceError as exc:
        raise click.ClickException(exc.message) from exc

    click.echo(
        f"Disabled admin id {admin.id} ({email}); revoked {revoked} active admin session(s)."
    )


def register_admin_cli(app) -> None:
    app.cli.add_command(admin_init_command)
    app.cli.add_command(admin_create_command)
    app.cli.add_command(admin_disable_command)
