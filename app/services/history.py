"""Persistence and ownership checks for signed-in users' prediction history.

Uploaded images are written to a configured directory under the backend's
instance folder, one random filename per stored prediction. The database stores
only that filename, never a user-supplied path.
"""

from __future__ import annotations

import io
import secrets
import time
from pathlib import Path
from typing import TYPE_CHECKING

from flask import current_app
from PIL import Image

from app.models.prediction import PredictionHistory
from app.services.auth import AuthServiceError, User, parse_access_token, session_db

if TYPE_CHECKING:  # pragma: no cover - typing only
    from app.services.classifier import PredictionResult

MAX_HISTORY_ITEMS = 100
MISSING_TOKEN_MESSAGE = "Sign in to view your prediction history."
INVALID_TOKEN_MESSAGE = "Your session is invalid or has expired. Sign in again."

_IMAGE_MEDIA_TYPES = {
    "JPEG": (".jpg", "image/jpeg"),
    "PNG": (".png", "image/png"),
}


class HistoryAuthError(Exception):
    """A bearer credential that cannot identify a current user."""

    status_code = 401
    code = "invalid_token"


class HistoryStorageError(Exception):
    """The stored image could not be written or read."""


def user_from_authorization(authorization: str | None) -> User | None:
    """Resolve an optional ``Authorization: Bearer`` header to a user.

    Returns ``None`` when no header was sent. Raises ``HistoryAuthError`` when a
    header was sent but does not identify an existing user.
    """
    if not authorization:
        return None
    if not authorization.startswith("Bearer "):
        raise HistoryAuthError(INVALID_TOKEN_MESSAGE)

    try:
        claims = parse_access_token(authorization[len("Bearer ") :].strip())
    except AuthServiceError as exc:
        raise HistoryAuthError(INVALID_TOKEN_MESSAGE) from exc

    user_id = claims.get("user_id")
    try:
        parsed_user_id = int(user_id) if user_id is not None else 0
    except (TypeError, ValueError) as exc:
        raise HistoryAuthError(INVALID_TOKEN_MESSAGE) from exc
    if parsed_user_id <= 0:
        raise HistoryAuthError(INVALID_TOKEN_MESSAGE)

    user = session_db().session.get(User, parsed_user_id)
    if user is None or user.email != claims.get("email"):
        raise HistoryAuthError(INVALID_TOKEN_MESSAGE)
    return user


def _upload_directory() -> Path:
    directory = Path(current_app.config["PREDICTION_UPLOAD_DIR"])
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _image_media_type(raw: bytes) -> tuple[str, str]:
    try:
        with Image.open(io.BytesIO(raw)) as opened:
            media = _IMAGE_MEDIA_TYPES.get(str(opened.format))
    except Exception as exc:
        raise HistoryStorageError("The uploaded image cannot be stored.") from exc
    if media is None:
        raise HistoryStorageError("The uploaded image cannot be stored.")
    return media


def save_prediction(
    user_id: int,
    result: "PredictionResult",
    raw: bytes,
) -> PredictionHistory:
    """Write the image, then the history row. The file is removed on DB failure."""
    extension, mime = _image_media_type(raw)
    directory = _upload_directory()
    filename = f"{secrets.token_hex(16)}{extension}"
    path = directory / filename
    try:
        path.write_bytes(raw)
    except OSError as exc:
        raise HistoryStorageError("The prediction image could not be saved.") from exc

    record = PredictionHistory(
        user_id=user_id,
        model_id=result.model_id,
        status=result.status,
        predicted_class=result.predicted_class,
        confidence=result.confidence,
        threshold=result.threshold,
        image_filename=filename,
        image_mime=mime,
        image_bytes=len(raw),
        created_at=time.time(),
    )
    session = session_db().session
    session.add(record)
    try:
        session.commit()
    except Exception:
        session.rollback()
        path.unlink(missing_ok=True)
        raise
    return record


def list_predictions(user_id: int, limit: int = MAX_HISTORY_ITEMS) -> list[PredictionHistory]:
    return (
        session_db()
        .session.query(PredictionHistory)
        .filter(PredictionHistory.user_id == user_id)
        .order_by(PredictionHistory.created_at.desc(), PredictionHistory.id.desc())
        .limit(limit)
        .all()
    )


def get_prediction(user_id: int, prediction_id: int) -> PredictionHistory | None:
    return (
        session_db()
        .session.query(PredictionHistory)
        .filter(
            PredictionHistory.id == prediction_id,
            PredictionHistory.user_id == user_id,
        )
        .one_or_none()
    )


def prediction_image_path(record: PredictionHistory) -> Path:
    """Return the on-disk image path, refusing paths that escape the upload dir."""
    directory = Path(current_app.config["PREDICTION_UPLOAD_DIR"]).resolve()
    path = (directory / Path(record.image_filename).name).resolve()
    if path.parent != directory:
        raise HistoryStorageError("The stored image path is invalid.")
    return path


def prediction_to_dict(record: PredictionHistory) -> dict[str, object]:
    return {
        "id": record.id,
        "model_id": record.model_id,
        "status": record.status,
        "predicted_class": record.predicted_class,
        "confidence": record.confidence,
        "threshold": record.threshold,
        "image_url": f"/history/{record.id}/image",
        "created_at": record.created_at,
    }
