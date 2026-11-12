from flask import current_app, jsonify
from werkzeug.exceptions import HTTPException


def handle_http_error(error):
    response = error.get_response()
    response.data = current_app.json.dumps({"error": error.name, "message": error.description})
    response.content_type = "application/json"
    return response


def handle_unexpected_error(error):
    current_app.logger.exception("Unhandled request error")
    return jsonify(error="Internal Server Error", message="An unexpected error occurred."), 500


def register_error_handlers(app):
    app.register_error_handler(HTTPException, handle_http_error)
    app.register_error_handler(Exception, handle_unexpected_error)
