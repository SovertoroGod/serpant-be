"""Admin-only user account management: listing, creation, updates, and deletion."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Mapping

from app.models.admin import Admin, AdminSession
from app.services import db
from app.services.admin import (
    ADMIN_SEARCH_MAX_LENGTH,
    MIN_PASSWORD_LENGTH,
    AdminServiceError,
    _paginate_items,
    is_valid_email,
    normalize_email,
    parse_pagination_params,
)
from app.services.auth import AuthRefreshToken, OAuthAccessToken, User, hash_password

USER_SORT_FIELDS = ("id", "email", "display_name", "provider", "created_at")
USER_SORT_ORDERS = ("asc", "desc")
USER_PROVIDER_FILTERS = ("all", "local", "google", "github")
MAX_DISPLAY_NAME_LENGTH = 128


def _now() -> float:
    return time.time()


def _unique_provider_id(email: str) -> str:
    return hashlib.sha256(email.encode("utf-8")).hexdigest()


def _user_account_dict(user: User, is_admin: bool) -> dict[str, object]:
    return {
        "id": user.id,
        "email": user.email,
        "display_name": user.display_name,
        "provider": user.provider,
        "is_admin": is_admin,
        "created_at": user.created_at,
    }


def _admin_user_ids() -> set[int]:
    return {row[0] for row in db.session.query(Admin.user_id).all()}


def _active_admin_count() -> int:
    return int(db.session.query(Admin).filter(Admin.is_active.is_(True)).count())


def parse_user_list_params(
    args: Mapping[str, str],
) -> tuple[str, str | None, str, str, int, int]:
    """Validate search, provider, sort, order, and pagination parameters for the user list."""
    raw_q = args.get("q", "")
    q = raw_q.strip() if isinstance(raw_q, str) else ""
    if len(q) > ADMIN_SEARCH_MAX_LENGTH:
        raise AdminServiceError(
            "invalid_search",
            f"q must be at most {ADMIN_SEARCH_MAX_LENGTH} characters.",
            400,
        )

    raw_provider = args.get("provider", "all")
    provider = raw_provider.strip().lower() if isinstance(raw_provider, str) else "all"
    if provider not in USER_PROVIDER_FILTERS:
        raise AdminServiceError(
            "invalid_filter",
            f"provider must be one of: {', '.join(USER_PROVIDER_FILTERS)}.",
            400,
        )

    raw_sort = args.get("sort", "id")
    sort = raw_sort.strip().lower() if isinstance(raw_sort, str) else "id"
    raw_order = args.get("order", "asc")
    order = raw_order.strip().lower() if isinstance(raw_order, str) else "asc"

    if sort not in USER_SORT_FIELDS:
        raise AdminServiceError(
            "invalid_sort",
            f"sort must be one of: {', '.join(USER_SORT_FIELDS)}.",
            400,
        )
    if order not in USER_SORT_ORDERS:
        raise AdminServiceError("invalid_sort", "order must be one of: asc, desc.", 400)
    page, per_page = parse_pagination_params(args)
    return q, (None if provider == "all" else provider), sort, order, page, per_page


def list_user_accounts(
    *,
    q: str = "",
    provider: str | None = None,
    sort: str = "id",
    order: str = "asc",
    page: int = 1,
    per_page: int = 10,
) -> dict[str, object]:
    """Return non-admin user accounts; admin memberships are managed separately."""
    admin_user_ids = _admin_user_ids()
    users = [user for user in db.session.query(User).all() if user.id not in admin_user_ids]
    if provider:
        users = [user for user in users if user.provider == provider]
    needle = q.lower()
    if needle:
        users = [
            user
            for user in users
            if needle in user.email.lower() or needle in (user.display_name or "").lower()
        ]

    sort_keys = {
        "id": lambda user: user.id,
        "email": lambda user: user.email,
        "display_name": lambda user: user.display_name,
        "provider": lambda user: user.provider,
        "created_at": lambda user: user.created_at,
    }
    if sort not in sort_keys:
        raise AdminServiceError(
            "invalid_sort",
            f"sort must be one of: {', '.join(USER_SORT_FIELDS)}.",
            400,
        )
    # Python's sort is stable, so equal keys keep their ascending-id order as a tiebreak.
    users.sort(key=sort_keys[sort], reverse=order == "desc")

    accounts = [_user_account_dict(user, False) for user in users]
    return _paginate_items(accounts, page, per_page, key="users")


def _clean_display_name(value: object) -> str:
    if not isinstance(value, str):
        raise AdminServiceError("invalid_type", "display_name must be a string.", 400)
    cleaned = value.strip()
    if not cleaned:
        raise AdminServiceError("blank_field", "display_name must not be blank.", 400)
    if len(cleaned) > MAX_DISPLAY_NAME_LENGTH:
        raise AdminServiceError(
            "field_too_long",
            f"display_name must be at most {MAX_DISPLAY_NAME_LENGTH} characters.",
            400,
        )
    return cleaned


def validate_user_create_payload(payload: object) -> dict[str, str]:
    if not isinstance(payload, dict):
        raise AdminServiceError("invalid_payload", "Request body must be a JSON object.", 400)
    unknown_keys = set(payload.keys()) - {"email", "password", "display_name"}
    if unknown_keys:
        raise AdminServiceError(
            "unknown_fields",
            f"Unsupported fields: {', '.join(sorted(unknown_keys))}.",
            400,
        )
    email = payload.get("email")
    password = payload.get("password")
    if not isinstance(email, str) or not is_valid_email(email):
        raise AdminServiceError("invalid_email", "A valid email address is required.", 400)
    if not isinstance(password, str) or len(password) < MIN_PASSWORD_LENGTH:
        raise AdminServiceError(
            "weak_password",
            f"Password must be at least {MIN_PASSWORD_LENGTH} characters.",
            400,
        )
    cleaned: dict[str, str] = {"email": normalize_email(email), "password": password}
    if "display_name" in payload:
        cleaned["display_name"] = _clean_display_name(payload["display_name"])
    return cleaned


def validate_user_update_payload(payload: object) -> dict[str, str]:
    if not isinstance(payload, dict):
        raise AdminServiceError("invalid_payload", "Request body must be a JSON object.", 400)
    unknown_keys = set(payload.keys()) - {"email", "password", "display_name"}
    if unknown_keys:
        raise AdminServiceError(
            "unknown_fields",
            f"Unsupported fields: {', '.join(sorted(unknown_keys))}.",
            400,
        )
    if not payload:
        raise AdminServiceError(
            "missing_field",
            "Provide at least one of: email, password, display_name.",
            400,
        )

    cleaned: dict[str, str] = {}
    if "email" in payload:
        email = payload["email"]
        if not isinstance(email, str) or not is_valid_email(email):
            raise AdminServiceError("invalid_email", "A valid email address is required.", 400)
        cleaned["email"] = normalize_email(email)
    if "password" in payload:
        password = payload["password"]
        if not isinstance(password, str) or len(password) < MIN_PASSWORD_LENGTH:
            raise AdminServiceError(
                "weak_password",
                f"Password must be at least {MIN_PASSWORD_LENGTH} characters.",
                400,
            )
        cleaned["password"] = password
    if "display_name" in payload:
        cleaned["display_name"] = _clean_display_name(payload["display_name"])
    return cleaned


def create_user_account(payload: object) -> dict[str, object]:
    """Create a new local user account without granting admin access."""
    validated = validate_user_create_payload(payload)
    normalized = validated["email"]
    existing = db.session.query(User).filter(User.email == normalized).one_or_none()
    if existing is not None:
        raise AdminServiceError("user_exists", "A user with that email already exists.", 409)

    now = _now()
    display_name = validated.get("display_name") or normalized.split("@", 1)[0][:128] or "User"
    user = User(
        email=normalized,
        password_hash=hash_password(validated["password"]),
        provider="local",
        provider_id=_unique_provider_id(normalized),
        display_name=display_name,
        created_at=now,
        updated_at=now,
    )
    db.session.add(user)
    db.session.commit()
    return _user_account_dict(user, False)


def update_user_account(user_id: int, payload: object) -> dict[str, object]:
    """Update a user's email, display name, or local password."""
    changes = validate_user_update_payload(payload)
    user = db.session.get(User, user_id)
    if user is None:
        raise AdminServiceError("not_found", "No user found with that id.", 404)

    if "password" in changes and user.provider != "local":
        raise AdminServiceError(
            "oauth_account",
            "Password can only be set for local accounts.",
            409,
        )

    now = _now()
    if "email" in changes:
        normalized = changes["email"]
        if normalized != user.email:
            clash = db.session.query(User).filter(User.email == normalized).one_or_none()
            if clash is not None:
                raise AdminServiceError(
                    "user_exists", "A user with that email already exists.", 409
                )
            user.email = normalized
            user.updated_at = now

    if "display_name" in changes:
        user.display_name = changes["display_name"]
        user.updated_at = now

    if "password" in changes:
        user.password_hash = hash_password(changes["password"])
        user.updated_at = now

    db.session.commit()
    admin = db.session.query(Admin).filter(Admin.user_id == user.id).one_or_none()
    return _user_account_dict(user, admin is not None)


def delete_user_account(user_id: int, actor_user_id: int) -> dict[str, object]:
    """Delete a user account plus its admin membership, sessions, and tokens."""
    user = db.session.get(User, user_id)
    if user is None:
        raise AdminServiceError("not_found", "No user found with that id.", 404)
    if user.id == actor_user_id:
        raise AdminServiceError(
            "cannot_delete_self",
            "You cannot delete your own user account.",
            409,
        )

    admin = db.session.query(Admin).filter(Admin.user_id == user.id).one_or_none()
    if admin is not None:
        if admin.is_active and _active_admin_count() <= 1:
            raise AdminServiceError(
                "last_admin",
                "At least one active admin account is required.",
                409,
            )
        db.session.query(AdminSession).filter(AdminSession.admin_id == admin.id).delete(
            synchronize_session=False
        )
        db.session.delete(admin)

    db.session.query(AuthRefreshToken).filter(AuthRefreshToken.user_id == user.id).delete(
        synchronize_session=False
    )
    db.session.query(OAuthAccessToken).filter(OAuthAccessToken.user_id == user.id).delete(
        synchronize_session=False
    )
    removed_id = user.id
    db.session.delete(user)
    db.session.commit()
    return {"status": "ok", "id": removed_id}
