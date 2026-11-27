from app.routes import admin, cards, health, history, predict, reports, snakes, users


def register_blueprints(app):
    # The auth blueprint is created and registered by the app factory (it owns
    # the deferred auth/OAuth route wiring).
    for module in (health, users, cards, snakes, predict, reports, admin, history):
        app.register_blueprint(module.bp)
    return app
