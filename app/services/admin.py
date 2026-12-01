"""Admin authentication, session management, throttling, provisioning, and card services."""

from __future__ import annotations

import hashlib
import math
import secrets
import time
from collections.abc import Mapping

from app.models.admin import (
    ALLOWED_LABELS,
    CANONICAL_SPECIES,
    CANONICAL_SPECIES_BY_LABEL,
    Admin,
    AdminLoginAttempt,
    AdminSession,
    SnakeCard,
)
from app.services import db
from app.services.auth import User, hash_password, verify_password

ADMIN_SESSION_TTL_SECONDS = 30 * 60
LOGIN_THROTTLE_WINDOW_SECONDS = 15 * 60
LOGIN_THROTTLE_MAX_ATTEMPTS = 5
MAX_ADMIN_BODY_BYTES = 16 * 1024
MIN_PASSWORD_LENGTH = 10
ADMIN_SORT_FIELDS = ("id", "email", "is_active", "created_at")
ADMIN_SORT_ORDERS = ("asc", "desc")
ADMIN_SEARCH_MAX_LENGTH = 100

CARD_FIELD_LIMITS: dict[str, int] = {
    "common_name": 100,
    "scientific_name": 160,
    "description": 2000,
    "habitat": 1000,
    "coexistence": 1500,
}


class AdminServiceError(Exception):
    """Structured error raised by admin service operations."""

    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def _now() -> float:
    return time.time()


def hash_admin_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def normalize_email(email: str) -> str:
    return email.strip().lower()


def is_valid_email(value: str) -> bool:
    if not isinstance(value, str):
        return False
    cleaned = value.strip()
    if not cleaned or "@" not in cleaned:
        return False
    local, domain = cleaned.split("@", 1)
    return bool(local) and "." in domain and not any(ch.isspace() for ch in cleaned)


def _unique_provider_id(email: str) -> str:
    return hashlib.sha256(email.encode("utf-8")).hexdigest()


def init_admin_db() -> dict[str, int]:
    """Create admin and snake_cards tables if missing and insert missing canonical seeds."""
    tables = [
        Admin.__table__,
        AdminSession.__table__,
        SnakeCard.__table__,
        AdminLoginAttempt.__table__,
    ]
    db.metadata.create_all(db.engine, tables=tables)

    existing_labels = {row[0] for row in db.session.query(SnakeCard.label).all()}
    now = _now()
    inserted = 0
    for item in CANONICAL_SPECIES:
        label = str(item["label"])
        if label in existing_labels:
            continue
        card = SnakeCard(
            label=label,
            common_name=str(item["common_name"]),
            scientific_name=str(item["scientific_name"]),
            description=str(item["description"]),
            habitat=str(item["habitat"]),
            coexistence=str(item["coexistence"]),
            updated_by_admin_id=None,
            created_at=now,
            updated_at=now,
        )
        db.session.add(card)
        inserted += 1

    db.session.commit()
    return {"inserted": inserted, "existing": len(existing_labels)}


def _throttle_keys(email: str, client_ip: str) -> tuple[str, str]:
    normalized_ip = (client_ip or "unknown").strip() or "unknown"
    return (f"email:{normalize_email(email)}", f"ip:{normalized_ip}")


def _prune_old_attempts(cutoff: float) -> None:
    db.session.query(AdminLoginAttempt).filter(AdminLoginAttempt.attempted_at < cutoff).delete(
        synchronize_session=False
    )


def _is_throttled(email: str, client_ip: str, now: float) -> bool:
    cutoff = now - LOGIN_THROTTLE_WINDOW_SECONDS
    _prune_old_attempts(cutoff)
    keys = _throttle_keys(email, client_ip)
    for key in keys:
        count = (
            db.session.query(AdminLoginAttempt)
            .filter(
                AdminLoginAttempt.scope_key == key,
                AdminLoginAttempt.attempted_at >= cutoff,
            )
            .count()
        )
        if count >= LOGIN_THROTTLE_MAX_ATTEMPTS:
            db.session.commit()
            return True
    db.session.commit()
    return False


def _record_failed_attempt(email: str, client_ip: str, now: float) -> None:
    for key in _throttle_keys(email, client_ip):
        db.session.add(AdminLoginAttempt(scope_key=key, attempted_at=now))
    db.session.commit()


def _clear_email_attempts(email: str) -> None:
    email_key, _ = _throttle_keys(email, "")
    db.session.query(AdminLoginAttempt).filter(AdminLoginAttempt.scope_key == email_key).delete(
        synchronize_session=False
    )


def authenticate_admin_login(email: str, password: str, client_ip: str) -> dict[str, object]:
    """Verify local admin credentials, enforce throttling, and mint an opaque admin session."""
    now = _now()
    normalized = normalize_email(email)

    if _is_throttled(normalized, client_ip, now):
        raise AdminServiceError(
            "too_many_requests",
            "Too many login attempts. Please try again later.",
            429,
        )

    user = db.session.query(User).filter(User.email == normalized).one_or_none()
    if user is None or user.provider != "local" or not user.password_hash:
        _record_failed_attempt(normalized, client_ip, now)
        raise AdminServiceError("invalid_credentials", "Invalid email or password.", 401)

    if not verify_password(password, user.password_hash):
        _record_failed_attempt(normalized, client_ip, now)
        raise AdminServiceError("invalid_credentials", "Invalid email or password.", 401)

    admin = db.session.query(Admin).filter(Admin.user_id == user.id).one_or_none()
    if admin is None or not admin.is_active:
        _record_failed_attempt(normalized, client_ip, now)
        raise AdminServiceError("invalid_credentials", "Invalid email or password.", 401)

    raw_token = secrets.token_urlsafe(32)
    expires_at = int(now) + ADMIN_SESSION_TTL_SECONDS
    session = AdminSession(
        admin_id=admin.id,
        token_hash=hash_admin_token(raw_token),
        created_at=now,
        expires_at=float(expires_at),
        revoked_at=None,
    )
    db.session.add(session)
    _clear_email_attempts(normalized)
    db.session.commit()

    return {
        "session_token": raw_token,
        "expires_at": expires_at,
        "admin": {
            "id": admin.id,
            "email": user.email,
            "role": "admin",
        },
    }


def verify_admin_bearer(authorization_header: str) -> tuple[Admin, User, AdminSession]:
    """Validate an Authorization: Bearer <token> header for protected admin routes."""
    if not authorization_header.startswith("Bearer "):
        raise AdminServiceError("missing_token", "Admin bearer token required.", 401)

    raw_token = authorization_header[len("Bearer ") :].strip()
    if not raw_token:
        raise AdminServiceError("missing_token", "Admin bearer token required.", 401)

    token_hash = hash_admin_token(raw_token)
    session = (
        db.session.query(AdminSession).filter(AdminSession.token_hash == token_hash).one_or_none()
    )
    if session is None or session.revoked_at is not None or _now() >= session.expires_at:
        raise AdminServiceError("invalid_token", "Invalid or expired admin session.", 401)

    admin = db.session.get(Admin, session.admin_id)
    if admin is None or not admin.is_active:
        raise AdminServiceError("forbidden", "Admin access is inactive.", 403)

    user = db.session.get(User, admin.user_id)
    if user is None or user.provider != "local" or not user.password_hash:
        raise AdminServiceError("forbidden", "Admin identity is no longer valid.", 403)

    return admin, user, session


def revoke_admin_session(session: AdminSession) -> None:
    session.revoked_at = _now()
    db.session.commit()


def _normalize_text_field(value: str) -> str:
    # Preserve meaningful line breaks while trimming leading/trailing whitespace.
    return value.replace("\r\n", "\n").replace("\r", "\n").strip()


def validate_card_payload(payload: object) -> dict[str, str]:
    """Strictly validate PUT /admin/species-cards/<label> JSON input."""
    if not isinstance(payload, dict):
        raise AdminServiceError("invalid_payload", "Request body must be a JSON object.", 400)

    expected_keys = set(CARD_FIELD_LIMITS.keys())
    unknown_keys = set(payload.keys()) - expected_keys
    if unknown_keys:
        raise AdminServiceError(
            "unknown_fields",
            f"Unsupported fields: {', '.join(sorted(unknown_keys))}.",
            400,
        )

    cleaned: dict[str, str] = {}
    for field, max_length in CARD_FIELD_LIMITS.items():
        if field not in payload:
            raise AdminServiceError("missing_field", f"{field} is required.", 400)
        raw = payload[field]
        if not isinstance(raw, str):
            raise AdminServiceError("invalid_type", f"{field} must be a string.", 400)
        normalized = _normalize_text_field(raw)
        if not normalized:
            raise AdminServiceError("blank_field", f"{field} must not be blank.", 400)
        if len(normalized) > max_length:
            raise AdminServiceError(
                "field_too_long",
                f"{field} must be at most {max_length} characters.",
                400,
            )
        cleaned[field] = normalized

    return cleaned


def _public_card_dict(card: SnakeCard) -> dict[str, object]:
    meta = CANONICAL_SPECIES_BY_LABEL[card.label]
    return {
        "label": card.label,
        "common_name": card.common_name,
        "scientific_name": card.scientific_name,
        "description": card.description,
        "habitat": card.habitat,
        "coexistence": card.coexistence,
        "venomous": bool(meta["venomous"]),
        "art_index": int(meta["art_index"]),
        "updated_at": card.updated_at,
    }


def _admin_slot_dict(label: str, card: SnakeCard | None) -> dict[str, object]:
    meta = CANONICAL_SPECIES_BY_LABEL[label]
    if card is None:
        return {
            "label": label,
            "venomous": bool(meta["venomous"]),
            "art_index": int(meta["art_index"]),
            "updated_at": None,
            "content": None,
        }
    return {
        "label": label,
        "venomous": bool(meta["venomous"]),
        "art_index": int(meta["art_index"]),
        "updated_at": card.updated_at,
        "content": {
            "common_name": card.common_name,
            "scientific_name": card.scientific_name,
            "description": card.description,
            "habitat": card.habitat,
            "coexistence": card.coexistence,
        },
    }


def parse_species_query_params(args: Mapping[str, str]) -> dict[str, object]:
    """Validate optional search, venom filter, and pagination query parameters."""
    raw_q = args.get("q", "")
    q = raw_q.strip() if isinstance(raw_q, str) else ""
    raw_name = args.get("name", "")
    name = raw_name.strip() if isinstance(raw_name, str) else ""

    raw_venom = args.get("venomous", "").strip().lower()
    venomous: bool | None
    if raw_venom in ("", "all"):
        venomous = None
    elif raw_venom in ("true", "1", "venomous"):
        venomous = True
    elif raw_venom in ("false", "0", "non-venomous", "non_venomous"):
        venomous = False
    else:
        raise AdminServiceError(
            "invalid_filter",
            "venomous must be one of: all, venomous, non-venomous.",
            400,
        )

    raw_page = args.get("page", "1").strip()
    raw_per_page = args.get("per_page", "6").strip()
    try:
        page = int(raw_page)
        per_page = int(raw_per_page)
    except ValueError as exc:
        raise AdminServiceError(
            "invalid_pagination",
            "page and per_page must be positive integers.",
            400,
        ) from exc

    if page < 1 or per_page < 1 or per_page > 50:
        raise AdminServiceError(
            "invalid_pagination",
            "page must be >= 1 and per_page must be between 1 and 50.",
            400,
        )

    return {"q": q, "name": name, "venomous": venomous, "page": page, "per_page": per_page}


def _matches_species_query(
    label: str,
    venomous_flag: bool,
    common_name: str | None,
    scientific_name: str | None,
    q: str,
    venomous: bool | None,
    name: str = "",
) -> bool:
    if venomous is not None and venomous_flag is not venomous:
        return False
    haystack = " ".join(
        part
        for part in (label, label.replace("_", " "), common_name or "", scientific_name or "")
        if part
    )
    normalized = haystack.lower().replace("\u2019", "").replace("'", "")
    if q:
        needle = q.lower().replace("\u2019", "").replace("'", "")
        if needle not in normalized:
            return False
    if name:
        needle = name.lower().replace("\u2019", "").replace("'", "")
        if needle not in normalized:
            return False
    return True


def _paginate_items(
    items: list[dict[str, object]], page: int, per_page: int, key: str = "cards"
) -> dict[str, object]:
    total = len(items)
    total_pages = math.ceil(total / per_page) if total > 0 else 0
    start = (page - 1) * per_page
    end = start + per_page
    return {
        key: items[start:end],
        "total": total,
        "page": page,
        "per_page": per_page,
        "total_pages": total_pages,
    }


def parse_pagination_params(
    args: Mapping[str, str], *, default_per_page: int = 10
) -> tuple[int, int]:
    """Validate page/per_page query parameters shared by the list endpoints."""
    raw_page = args.get("page", "1")
    raw_per_page = args.get("per_page", str(default_per_page))
    try:
        page = int(raw_page.strip() if isinstance(raw_page, str) else raw_page)
        per_page = int(raw_per_page.strip() if isinstance(raw_per_page, str) else raw_per_page)
    except (TypeError, ValueError) as exc:
        raise AdminServiceError(
            "invalid_pagination",
            "page and per_page must be positive integers.",
            400,
        ) from exc

    if page < 1 or per_page < 1 or per_page > 50:
        raise AdminServiceError(
            "invalid_pagination",
            "page must be >= 1 and per_page must be between 1 and 50.",
            400,
        )
    return page, per_page


def list_public_species_cards(
    *,
    q: str = "",
    name: str = "",
    venomous: bool | None = None,
    page: int = 1,
    per_page: int = 6,
) -> dict[str, object]:
    cards_by_label = {card.label: card for card in db.session.query(SnakeCard).all()}
    filtered: list[dict[str, object]] = []
    for label in ALLOWED_LABELS:
        card = cards_by_label.get(label)
        if card is None:
            continue
        meta = CANONICAL_SPECIES_BY_LABEL[label]
        if _matches_species_query(
            label,
            bool(meta["venomous"]),
            card.common_name,
            card.scientific_name,
            q,
            venomous,
            name,
        ):
            filtered.append(_public_card_dict(card))
    return _paginate_items(filtered, page, per_page)


def list_admin_species_cards(
    *,
    q: str = "",
    name: str = "",
    venomous: bool | None = None,
    page: int = 1,
    per_page: int = 6,
) -> dict[str, object]:
    cards_by_label = {card.label: card for card in db.session.query(SnakeCard).all()}
    filtered: list[dict[str, object]] = []
    for label in ALLOWED_LABELS:
        card = cards_by_label.get(label)
        meta = CANONICAL_SPECIES_BY_LABEL[label]
        if _matches_species_query(
            label,
            bool(meta["venomous"]),
            card.common_name if card else None,
            card.scientific_name if card else None,
            q,
            venomous,
            name,
        ):
            filtered.append(_admin_slot_dict(label, card))
    return _paginate_items(filtered, page, per_page)


def upsert_species_card(label: str, validated: dict[str, str], admin: Admin) -> dict[str, object]:
    if label not in CANONICAL_SPECIES_BY_LABEL:
        raise AdminServiceError("invalid_label", "Unsupported species label.", 400)

    now = _now()
    card = db.session.get(SnakeCard, label)
    if card is None:
        card = SnakeCard(
            label=label,
            common_name=validated["common_name"],
            scientific_name=validated["scientific_name"],
            description=validated["description"],
            habitat=validated["habitat"],
            coexistence=validated["coexistence"],
            updated_by_admin_id=admin.id,
            created_at=now,
            updated_at=now,
        )
        db.session.add(card)
    else:
        card.common_name = validated["common_name"]
        card.scientific_name = validated["scientific_name"]
        card.description = validated["description"]
        card.habitat = validated["habitat"]
        card.coexistence = validated["coexistence"]
        card.updated_by_admin_id = admin.id
        card.updated_at = now

    db.session.commit()
    return _admin_slot_dict(label, card)


def provision_existing_local_admin(user: User) -> tuple[Admin, str]:
    """Grant or reactivate admin membership for an existing local user without altering password."""
    if user.provider != "local" or not user.password_hash:
        raise AdminServiceError(
            "oauth_account",
            "Cannot grant admin access to an OAuth-only account.",
            409,
        )

    existing = db.session.query(Admin).filter(Admin.user_id == user.id).one_or_none()
    if existing is not None:
        if existing.is_active:
            return existing, "already_active"
        existing.is_active = True
        db.session.commit()
        return existing, "reactivated"

    admin = Admin(user_id=user.id, is_active=True, created_at=_now())
    db.session.add(admin)
    db.session.commit()
    return admin, "granted"


def create_local_admin_user(email: str, password: str) -> tuple[User, Admin]:
    """Create a new local user and active admin membership."""
    normalized = normalize_email(email)
    if not is_valid_email(normalized):
        raise AdminServiceError("invalid_email", "A valid email address is required.", 400)
    if not isinstance(password, str) or len(password) < MIN_PASSWORD_LENGTH:
        raise AdminServiceError(
            "weak_password",
            f"Password must be at least {MIN_PASSWORD_LENGTH} characters.",
            400,
        )

    existing = db.session.query(User).filter(User.email == normalized).one_or_none()
    if existing is not None:
        raise AdminServiceError("user_exists", "A user with that email already exists.", 409)

    now = _now()
    user = User(
        email=normalized,
        password_hash=hash_password(password),
        provider="local",
        provider_id=_unique_provider_id(normalized),
        display_name=normalized.split("@", 1)[0][:128] or "Admin",
        created_at=now,
        updated_at=now,
    )
    db.session.add(user)
    db.session.flush()

    admin = Admin(user_id=user.id, is_active=True, created_at=now)
    db.session.add(admin)
    db.session.commit()
    return user, admin


def _admin_account_dict(admin: Admin, user: User) -> dict[str, object]:
    return {
        "id": admin.id,
        "email": user.email,
        "is_active": bool(admin.is_active),
        "created_at": admin.created_at,
    }


def parse_admin_list_params(args: Mapping[str, str]) -> tuple[str, str, str, int, int]:
    """Validate optional search, sort, order, and pagination parameters for the admin list."""
    raw_q = args.get("q", "")
    q = raw_q.strip() if isinstance(raw_q, str) else ""
    if len(q) > ADMIN_SEARCH_MAX_LENGTH:
        raise AdminServiceError(
            "invalid_search",
            f"q must be at most {ADMIN_SEARCH_MAX_LENGTH} characters.",
            400,
        )

    raw_sort = args.get("sort", "id")
    sort = raw_sort.strip().lower() if isinstance(raw_sort, str) else "id"
    raw_order = args.get("order", "asc")
    order = raw_order.strip().lower() if isinstance(raw_order, str) else "asc"

    if sort not in ADMIN_SORT_FIELDS:
        raise AdminServiceError(
            "invalid_sort",
            f"sort must be one of: {', '.join(ADMIN_SORT_FIELDS)}.",
            400,
        )
    if order not in ADMIN_SORT_ORDERS:
        raise AdminServiceError("invalid_sort", "order must be one of: asc, desc.", 400)
    page, per_page = parse_pagination_params(args)
    return q, sort, order, page, per_page


def list_admin_accounts(
    *, q: str = "", sort: str = "id", order: str = "asc", page: int = 1, per_page: int = 10
) -> dict[str, object]:
    """Return admin memberships with login email and active flag, optionally filtered."""
    rows = db.session.query(Admin, User).join(User, Admin.user_id == User.id).all()
    needle = q.lower()
    if needle:
        rows = [(admin, user) for admin, user in rows if needle in user.email.lower()]
    sort_keys = {
        "id": lambda pair: pair[0].id,
        "email": lambda pair: pair[1].email,
        "is_active": lambda pair: bool(pair[0].is_active),
        "created_at": lambda pair: pair[0].created_at,
    }
    if sort not in sort_keys:
        raise AdminServiceError(
            "invalid_sort",
            f"sort must be one of: {', '.join(ADMIN_SORT_FIELDS)}.",
            400,
        )
    # Python's sort is stable, so equal keys keep their ascending-id order as a tiebreak.
    rows.sort(key=sort_keys[sort], reverse=order == "desc")
    admins = [_admin_account_dict(admin, user) for admin, user in rows]
    return _paginate_items(admins, page, per_page, key="admins")


def _active_admin_count() -> int:
    return int(db.session.query(Admin).filter(Admin.is_active.is_(True)).count())


def _revoke_admin_sessions(admin_id: int) -> int:
    return int(
        db.session.query(AdminSession)
        .filter(
            AdminSession.admin_id == admin_id,
            AdminSession.revoked_at.is_(None),
        )
        .update({"revoked_at": _now()}, synchronize_session=False)
    )


def validate_admin_create_payload(payload: object) -> dict[str, str]:
    if not isinstance(payload, dict):
        raise AdminServiceError("invalid_payload", "Request body must be a JSON object.", 400)
    unknown_keys = set(payload.keys()) - {"email", "password"}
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
    return {"email": normalize_email(email), "password": password}


def validate_admin_update_payload(payload: object) -> dict[str, object]:
    if not isinstance(payload, dict):
        raise AdminServiceError("invalid_payload", "Request body must be a JSON object.", 400)
    unknown_keys = set(payload.keys()) - {"email", "password", "is_active"}
    if unknown_keys:
        raise AdminServiceError(
            "unknown_fields",
            f"Unsupported fields: {', '.join(sorted(unknown_keys))}.",
            400,
        )
    if not payload:
        raise AdminServiceError(
            "missing_field",
            "Provide at least one of: email, password, is_active.",
            400,
        )

    cleaned: dict[str, object] = {}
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
    if "is_active" in payload:
        is_active = payload["is_active"]
        if not isinstance(is_active, bool):
            raise AdminServiceError("invalid_type", "is_active must be a boolean.", 400)
        cleaned["is_active"] = is_active
    return cleaned


def create_admin_account(payload: object) -> dict[str, object]:
    """Create a new local user and active admin membership."""
    validated = validate_admin_create_payload(payload)
    user, admin = create_local_admin_user(validated["email"], validated["password"])
    return _admin_account_dict(admin, user)


def update_admin_account(
    admin_id: int, actor_admin_id: int, payload: object
) -> dict[str, object]:
    """Update an admin's email, password, or active flag with self/last-admin guards."""
    changes = validate_admin_update_payload(payload)
    admin = db.session.get(Admin, admin_id)
    if admin is None:
        raise AdminServiceError("not_found", "No admin found with that id.", 404)
    user = db.session.get(User, admin.user_id)
    if user is None:
        raise AdminServiceError("not_found", "Admin login identity is missing.", 404)

    deactivating = "is_active" in changes and changes["is_active"] is False and admin.is_active
    if deactivating:
        if admin.id == actor_admin_id:
            raise AdminServiceError(
                "cannot_deactivate_self",
                "You cannot deactivate your own admin account.",
                409,
            )
        if _active_admin_count() <= 1:
            raise AdminServiceError(
                "last_admin",
                "At least one active admin account is required.",
                409,
            )

    now = _now()
    if "email" in changes:
        normalized = str(changes["email"])
        if normalized != user.email:
            clash = db.session.query(User).filter(User.email == normalized).one_or_none()
            if clash is not None:
                raise AdminServiceError(
                    "user_exists", "A user with that email already exists.", 409
                )
            user.email = normalized
            user.updated_at = now

    if "password" in changes:
        user.password_hash = hash_password(str(changes["password"]))
        user.updated_at = now
        if admin.id != actor_admin_id:
            _revoke_admin_sessions(admin.id)

    if "is_active" in changes:
        is_active = bool(changes["is_active"])
        if deactivating:
            _revoke_admin_sessions(admin.id)
        admin.is_active = is_active

    db.session.commit()
    return _admin_account_dict(admin, user)


def delete_admin_account(admin_id: int, actor_admin_id: int) -> dict[str, object]:
    """Remove an admin membership and revoke its sessions; the user login remains."""
    admin = db.session.get(Admin, admin_id)
    if admin is None:
        raise AdminServiceError("not_found", "No admin found with that id.", 404)
    if admin.id == actor_admin_id:
        raise AdminServiceError(
            "cannot_delete_self",
            "You cannot remove your own admin access.",
            409,
        )
    if admin.is_active and _active_admin_count() <= 1:
        raise AdminServiceError(
            "last_admin",
            "At least one active admin account is required.",
            409,
        )

    _revoke_admin_sessions(admin.id)
    removed_id = admin.id
    db.session.delete(admin)
    db.session.commit()
    return {"status": "ok", "id": removed_id}


def disable_admin_by_email(email: str) -> tuple[Admin, int]:
    """Deactivate admin membership and revoke all active admin sessions."""
    normalized = normalize_email(email)
    user = db.session.query(User).filter(User.email == normalized).one_or_none()
    if user is None:
        raise AdminServiceError("not_found", "No user found with that email.", 404)

    admin = db.session.query(Admin).filter(Admin.user_id == user.id).one_or_none()
    if admin is None:
        raise AdminServiceError("not_found", "User does not have an admin membership.", 404)

    now = _now()
    admin.is_active = False
    revoked_count = (
        db.session.query(AdminSession)
        .filter(
            AdminSession.admin_id == admin.id,
            AdminSession.revoked_at.is_(None),
        )
        .update({"revoked_at": now}, synchronize_session=False)
    )
    db.session.commit()
    return admin, int(revoked_count)
