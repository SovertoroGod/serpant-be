"""Authenticated prediction-history list and stored-image routes."""

from __future__ import annotations

from flask import Blueprint, Response, jsonify, request, send_file

from app.services.history import (
    HistoryAuthError,
    HistoryStorageError,
    get_prediction,
    list_predictions,
    prediction_image_path,
    prediction_to_dict,
    user_from_authorization,
)

bp = Blueprint("history", __name__)


@bp.after_request
def _add_no_store_header(response: Response) -> Response:
    response.headers["Cache-Control"] = "private, no-store"
    return response


def _error(code: str, message: str, status: int):
    return jsonify(error=code, message=message), status


def _require_user():
    """Return ``(user, None)`` or ``(None, error_response)``."""
    try:
        user = user_from_authorization(request.headers.get("Authorization"))
    except HistoryAuthError as exc:
        return None, _error("invalid_token", str(exc), exc.status_code)
    if user is None:
        return None, _error(
            "missing_token",
            "Sign in to view your prediction history.",
            401,
        )
    return user, None


@bp.get("/history")
def history_list():
    user, error = _require_user()
    if error is not None:
        return error
    items = list_predictions(user.id)
    return jsonify(items=[prediction_to_dict(item) for item in items]), 200


@bp.get("/history/<int:prediction_id>/image")
def history_image(prediction_id: int):
    user, error = _require_user()
    if error is not None:
        return error

    record = get_prediction(user.id, prediction_id)
    if record is None:
        return _error("not_found", "Prediction not found.", 404)

    try:
        path = prediction_image_path(record)
    except HistoryStorageError:
        return _error("not_found", "Prediction image not found.", 404)
    if not path.is_file():
        return _error("not_found", "Prediction image not found.", 404)

    response = send_file(
        path,
        mimetype=record.image_mime,
        as_attachment=False,
        download_name=f"prediction-{record.id}{path.suffix}",
        max_age=0,
    )
    response.headers["Cache-Control"] = "private, no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response
