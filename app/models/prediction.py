"""Stored prediction history for signed-in users.

Each row points at one uploaded image on local disk. Rows are always scoped by
``user_id``: the API never exposes another user's prediction or image.
"""

from __future__ import annotations

from sqlalchemy import CheckConstraint

from app.services import db


class PredictionHistory(db.Model):
    __tablename__ = "prediction_history"
    __table_args__ = (
        CheckConstraint(
            "status IN ('accepted', 'rejected')",
            name="ck_prediction_history_status",
        ),
    )

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False, index=True)
    model_id = db.Column(db.String(64), nullable=False)
    status = db.Column(db.String(16), nullable=False)
    predicted_class = db.Column(db.String(32), nullable=True)
    confidence = db.Column(db.Float, nullable=False)
    threshold = db.Column(db.Float, nullable=False)
    image_filename = db.Column(db.String(80), nullable=False)
    image_mime = db.Column(db.String(32), nullable=False)
    image_bytes = db.Column(db.Integer, nullable=False)
    created_at = db.Column(db.Float, nullable=False, index=True)
