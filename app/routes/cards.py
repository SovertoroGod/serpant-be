"""Public species-card endpoints."""

from __future__ import annotations

from flask import Blueprint, jsonify, request
from sqlalchemy.exc import OperationalError

from app.services.admin import (
    AdminServiceError,
    list_public_species_cards,
    parse_species_query_params,
)

bp = Blueprint("cards", __name__)


@bp.get("/species-cards")
def get_species_cards():
    try:
        params = parse_species_query_params(request.args)
        result = list_public_species_cards(
            q=str(params["q"]),
            name=str(params["name"]),
            venomous=params["venomous"],  # type: ignore[arg-type]
            page=int(params["page"]),  # type: ignore[arg-type]
            per_page=int(params["per_page"]),  # type: ignore[arg-type]
        )
    except AdminServiceError as exc:
        return jsonify(error=exc.code, message=exc.message), exc.status_code
    except OperationalError:
        return (
            jsonify(
                error="cards_unavailable",
                message="Species cards are not initialized yet.",
            ),
            503,
        )
    return jsonify(result), 200
