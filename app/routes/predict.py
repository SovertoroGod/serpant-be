"""Public snake-photo prediction endpoint."""

from __future__ import annotations

from flask import Blueprint, current_app, jsonify, request
from werkzeug.exceptions import RequestEntityTooLarge

from app.services.classifier import BundleError
from app.services.history import (
    HistoryAuthError,
    save_prediction,
    user_from_authorization,
)
from app.services.images import MAX_UPLOAD_BYTES, ImageUploadError

bp = Blueprint("predict", __name__)

NO_STORE_HEADERS = {"Cache-Control": "no-store"}


def _error(code: str, message: str, status: int):
    response = jsonify(error=code, message=message)
    response.status_code = status
    response.headers.update(NO_STORE_HEADERS)
    return response


def _service():
    return current_app.extensions.get("snake_classifier")


@bp.errorhandler(RequestEntityTooLarge)
def handle_too_large(_error_response):
    """Keep framework-level upload rejections on the documented JSON contract."""
    return _error("upload_too_large", "The upload is too large.", 413)


@bp.post("/predict")
def predict():
    service = _service()
    if service is None:
        return _error("model_unavailable", "The prediction model is not available right now.", 503)

    try:
        user = user_from_authorization(request.headers.get("Authorization"))
    except HistoryAuthError as exc:
        return _error("invalid_token", str(exc), exc.status_code)

    content_length = request.content_length
    if content_length is not None and content_length > current_app.config["MAX_CONTENT_LENGTH"]:
        return _error("upload_too_large", "The upload is too large.", 413)

    if request.form:
        return _error(
            "invalid_upload",
            "Send only one image file in the 'image' field.",
            400,
        )

    files = request.files.getlist("image")
    if len(files) != 1:
        return _error("invalid_upload", "Choose one image file to identify.", 400)
    upload = files[0]
    if not upload.filename:
        return _error("invalid_upload", "Choose one image file to identify.", 400)

    raw = upload.read(MAX_UPLOAD_BYTES + 1)
    if not raw:
        return _error("invalid_upload", "Choose one image file to identify.", 400)
    if len(raw) > MAX_UPLOAD_BYTES:
        return _error(
            "upload_too_large",
            f"Image files must be {MAX_UPLOAD_BYTES // (1024 * 1024)} MiB or smaller.",
            413,
        )

    try:
        result = service.classify(raw)
    except ImageUploadError as exc:
        return _error(exc.code, exc.message, exc.status_code)
    except BundleError as exc:
        current_app.logger.warning("Prediction unavailable: %s", type(exc).__name__)
        return _error(exc.code, exc.message, exc.status_code)
    except Exception:
        current_app.logger.exception("Prediction failed")
        return _error("prediction_failed", "The prediction could not be completed.", 500)

    payload = result.to_dict()
    if user is not None:
        # History is a convenience: a storage failure must not throw away the
        # prediction the user already waited for. The response simply omits
        # `history_id`, and the client reports that it was not saved.
        try:
            record = save_prediction(user.id, result, bytes(raw))
        except Exception:
            current_app.logger.exception("Could not save prediction history")
        else:
            payload["history_id"] = record.id

    response = jsonify(payload)
    response.headers.update(NO_STORE_HEADERS)
    return response, 200
