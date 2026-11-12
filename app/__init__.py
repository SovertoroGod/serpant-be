from flask import Flask

from app import db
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
    db.init_app(app)
    register_blueprints(app)
    register_error_handlers(app)
    return app
