"""Admin authentication and six-slot species-card management routes."""

from __future__ import annotations

from flask import Blueprint, Response, current_app, jsonify, request

from app.models.admin import CANONICAL_SPECIES_BY_LABEL
from app.services.admin import (
    MAX_ADMIN_BODY_BYTES,
    AdminServiceError,
    authenticate_admin_login,
    create_admin_account,
    delete_admin_account,
    is_valid_email,
    list_admin_accounts,
    list_admin_species_cards,
    parse_admin_list_params,
    parse_species_query_params,
    revoke_admin_session,
    update_admin_account,
    upsert_species_card,
    validate_card_payload,
    verify_admin_bearer,
)
from app.services.dataset_samples import (
    list_preprocessing_options,
    load_preprocessing_sample,
)
from app.services.model_insights import load_model_insights
from app.services.user_accounts import (
    create_user_account,
    delete_user_account,
    list_user_accounts,
    parse_user_list_params,
    update_user_account,
)

bp = Blueprint("admin", __name__, url_prefix="/admin")


@bp.after_request
def _add_no_store_header(response: Response) -> Response:
    response.headers["Cache-Control"] = "no-store"
    return response


def _error_response(error: AdminServiceError):
    return jsonify(error=error.code, message=error.message), error.status_code


def _parse_json_object() -> dict:
    raw = request.get_data()
    if len(raw) > MAX_ADMIN_BODY_BYTES:
        raise AdminServiceError("payload_too_large", "Request body is too large.", 400)
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        raise AdminServiceError("invalid_json", "Request body must be a valid JSON object.", 400)
    return payload


@bp.post("/auth/login")
def admin_login():
    try:
        payload = _parse_json_object()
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
        if not isinstance(password, str) or not password:
            raise AdminServiceError("invalid_password", "Password is required.", 400)

        client_ip = request.remote_addr or "unknown"
        result = authenticate_admin_login(email, password, client_ip)
        return jsonify(result), 200
    except AdminServiceError as exc:
        return _error_response(exc)


@bp.get("/auth/me")
def admin_me():
    try:
        admin, user, _session = verify_admin_bearer(request.headers.get("Authorization", ""))
        return jsonify({"id": admin.id, "email": user.email, "role": "admin"}), 200
    except AdminServiceError as exc:
        return _error_response(exc)


@bp.post("/auth/logout")
def admin_logout():
    try:
        _admin, _user, session = verify_admin_bearer(request.headers.get("Authorization", ""))
        revoke_admin_session(session)
        return jsonify({"status": "ok", "message": "Admin session revoked."}), 200
    except AdminServiceError as exc:
        return _error_response(exc)


@bp.get("/admins")
def admin_list_admins():
    try:
        verify_admin_bearer(request.headers.get("Authorization", ""))
        q, sort, order, page, per_page = parse_admin_list_params(request.args)
        return jsonify(
            list_admin_accounts(q=q, sort=sort, order=order, page=page, per_page=per_page)
        ), 200
    except AdminServiceError as exc:
        return _error_response(exc)


@bp.post("/admins")
def admin_create_admin():
    try:
        verify_admin_bearer(request.headers.get("Authorization", ""))
        created = create_admin_account(_parse_json_object())
        return jsonify(created), 201
    except AdminServiceError as exc:
        return _error_response(exc)


@bp.patch("/admins/<int:admin_id>")
def admin_update_admin(admin_id: int):
    try:
        actor, _user, _session = verify_admin_bearer(request.headers.get("Authorization", ""))
        updated = update_admin_account(admin_id, actor.id, _parse_json_object())
        return jsonify(updated), 200
    except AdminServiceError as exc:
        return _error_response(exc)


@bp.delete("/admins/<int:admin_id>")
def admin_delete_admin(admin_id: int):
    try:
        actor, _user, _session = verify_admin_bearer(request.headers.get("Authorization", ""))
        return jsonify(delete_admin_account(admin_id, actor.id)), 200
    except AdminServiceError as exc:
        return _error_response(exc)


@bp.get("/users")
def admin_list_users():
    try:
        verify_admin_bearer(request.headers.get("Authorization", ""))
        q, provider, sort, order, page, per_page = parse_user_list_params(request.args)
        return jsonify(
            list_user_accounts(
                q=q, provider=provider, sort=sort, order=order, page=page, per_page=per_page
            )
        ), 200
    except AdminServiceError as exc:
        return _error_response(exc)


@bp.post("/users")
def admin_create_user():
    try:
        verify_admin_bearer(request.headers.get("Authorization", ""))
        created = create_user_account(_parse_json_object())
        return jsonify(created), 201
    except AdminServiceError as exc:
        return _error_response(exc)


@bp.patch("/users/<int:user_id>")
def admin_update_user(user_id: int):
    try:
        verify_admin_bearer(request.headers.get("Authorization", ""))
        updated = update_user_account(user_id, _parse_json_object())
        return jsonify(updated), 200
    except AdminServiceError as exc:
        return _error_response(exc)


@bp.delete("/users/<int:user_id>")
def admin_delete_user(user_id: int):
    try:
        _admin, actor, _session = verify_admin_bearer(request.headers.get("Authorization", ""))
        return jsonify(delete_user_account(user_id, actor.id)), 200
    except AdminServiceError as exc:
        return _error_response(exc)


@bp.get("/species-cards")
def admin_list_species_cards():
    try:
        verify_admin_bearer(request.headers.get("Authorization", ""))
        params = parse_species_query_params(request.args)
        result = list_admin_species_cards(
            q=str(params["q"]),
            name=str(params["name"]),
            venomous=params["venomous"],  # type: ignore[arg-type]
            page=int(params["page"]),  # type: ignore[arg-type]
            per_page=int(params["per_page"]),  # type: ignore[arg-type]
        )
        return jsonify(result), 200
    except AdminServiceError as exc:
        return _error_response(exc)


@bp.get("/model/insights")
def admin_model_insights():
    """Deep-learning bundle and validation results used by the dashboard."""
    try:
        verify_admin_bearer(request.headers.get("Authorization", ""))
        insights = load_model_insights(
            current_app.config["MODEL_DIR"],
            current_app.config["RESULTS_PATH"],
        )
        return jsonify(insights), 200
    except AdminServiceError as exc:
        return _error_response(exc)


@bp.get("/model/preprocessing-options")
def admin_preprocessing_options():
    """Dataset splits and class counts available for the preprocessing view."""
    try:
        verify_admin_bearer(request.headers.get("Authorization", ""))
        options = list_preprocessing_options(
            current_app.config["DATASET_SAMPLE_PATH"],
            current_app.config["MODEL_DIR"],
        )
        return jsonify(options), 200
    except AdminServiceError as exc:
        return _error_response(exc)


@bp.get("/model/preprocessing-sample")
def admin_preprocessing_sample():
    """One dataset image walked through the served preprocessing pipeline."""
    try:
        verify_admin_bearer(request.headers.get("Authorization", ""))
        split = request.args.get("split", "")
        class_name = request.args.get("class", "")
        raw_index = request.args.get("index", "0")
        try:
            index = int(raw_index)
        except (TypeError, ValueError):
            raise AdminServiceError("invalid_sample", "Sample index must be a number.", 400)
        sample = load_preprocessing_sample(
            current_app.config["DATASET_SAMPLE_PATH"],
            current_app.config["MODEL_DIR"],
            split,
            class_name,
            index,
        )
        return jsonify(sample), 200
    except AdminServiceError as exc:
        return _error_response(exc)


@bp.put("/species-cards/<string:label>")
def admin_update_species_card(label: str):
    try:
        admin, _user, _session = verify_admin_bearer(request.headers.get("Authorization", ""))
        if label not in CANONICAL_SPECIES_BY_LABEL:
            raise AdminServiceError("invalid_label", "Unsupported species label.", 400)
        payload = _parse_json_object()
        validated = validate_card_payload(payload)
        updated = upsert_species_card(label, validated, admin)
        return jsonify(updated), 200
    except AdminServiceError as exc:
        return _error_response(exc)
