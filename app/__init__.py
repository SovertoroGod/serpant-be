from flask import Flask

from app.config import BACKEND_DIR, load_config, validate_config
from app.extensions import cors
from app.routes import register_blueprints
from app.utils.errors import register_error_handlers


def create_app(test_config=None):
    app = Flask(__name__, instance_path=str(BACKEND_DIR / "instance"))
    app.config.from_mapping(load_config())
    if test_config is not None:
        app.config.from_mapping(test_config)
    validate_config(app.config)
    cors.init_app(app, origins=app.config["CORS_ORIGINS"], supports_credentials=False)

    # Original sqlite3 layer: creates the SQLite parent directory and the
    # base schema (users, cards, snakes), and registers the `init-db` CLI.
    from app.db import init_app as init_db_app

    init_db_app(app)

    # Flask-SQLAlchemy layer used by the auth service. Maps DATABASE ->
    # SQLALCHEMY_DATABASE_URI and creates the auth tables.
    from app.services import init_db

    init_db(app)

    # Auth endpoints, built on a fresh blueprint per app instance (Flask
    # forbids further setup once a blueprint has been registered).
    from app.routes.auth import create_auth_blueprint
    from app.services.auth_store import register_auth_routes
    from app.services.oauth import register_oauth_routes

    auth_bp = create_auth_blueprint()
    register_auth_routes(auth_bp)
    register_oauth_routes(auth_bp)

    from app.cli_admin import register_admin_cli

    register_admin_cli(app)

    # Prediction artifacts load lazily on the first request, so a missing model
    # or ML runtime never blocks health, auth, or card routes at startup.
    from app.services.classifier import ClassifierService

    app.extensions["snake_classifier"] = ClassifierService(app.config["MODEL_DIR"])

    register_blueprints(app)
    app.register_blueprint(auth_bp)
    register_error_handlers(app)
    return app
