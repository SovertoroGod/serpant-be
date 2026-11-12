from app.routes import auth, cards, health, predict, reports, snakes, users


def register_blueprints(app):
    for module in (health, auth, users, cards, snakes, predict, reports):
        app.register_blueprint(module.bp)
