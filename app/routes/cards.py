"""Public species-card endpoints."""

from __future__ import annotations

from flask import Blueprint, jsonify
from sqlalchemy.exc import OperationalError

from app.services.admin import list_public_species_cards

bp = Blueprint("cards", __name__)


@bp.get("/species-cards")
def get_species_cards():
    try:
        cards = list_public_species_cards()
    except OperationalError:
        return (
            jsonify(
                error="cards_unavailable",
                message="Species cards are not initialized yet.",
            ),
            503,
        )
    return jsonify({"cards": cards}), 200
