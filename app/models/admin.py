"""Admin, session, throttling, and snake-card models backed by the runtime SQLAlchemy extension."""

from __future__ import annotations

from sqlalchemy import CheckConstraint

from app.services import db

CANONICAL_SPECIES: tuple[dict[str, object], ...] = (
    {
        "label": "banded_krait",
        "art_index": 0,
        "venomous": True,
        "common_name": "Banded krait",
        "scientific_name": "Bungarus fasciatus",
        "description": (
            "A boldly banded snake that is mainly active at night and feeds largely on other "
            "snakes."
        ),
        "habitat": "Woodlands, grasslands and agricultural habitats, including areas near water.",
        "coexistence": (
            "Use a light when walking after dark and avoid reaching into concealed spaces. Give "
            "any snake room to move away; never approach or handle it."
        ),
    },
    {
        "label": "burmese_python",
        "art_index": 1,
        "venomous": False,
        "common_name": "Burmese python",
        "scientific_name": "Python bivittatus",
        "description": (
            "A large, powerful constrictor and capable swimmer that feeds on mammals and birds."
        ),
        "habitat": (
            "Forests, marshes and grasslands, often with access to water and sheltered resting "
            "places."
        ),
        "coexistence": (
            "Non-venomous does not mean safe to handle: large pythons can cause serious injury. "
            "Keep people and pets back and contact trained wildlife responders if help is needed."
        ),
    },
    {
        "label": "cobra",
        "art_index": 2,
        "venomous": True,
        "common_name": "Cobra",
        "scientific_name": "Naja spp.",
        "description": (
            "Cobra is a model category covering multiple species. These venomous snakes can "
            "spread a hood when threatened."
        ),
        "habitat": (
            "Varies by species, from forests and grasslands to drier scrub and cultivated "
            "landscapes."
        ),
        "coexistence": (
            "Do not approach, corner or provoke a cobra. Some species can spray venom toward the "
            "eyes; keep away and seek urgent medical care after a bite or eye exposure."
        ),
    },
    {
        "label": "oriental_rat_snake",
        "art_index": 3,
        "venomous": False,
        "common_name": "Oriental rat snake",
        "scientific_name": "Ptyas mucosa",
        "description": (
            "An agile, mainly daytime hunter that eats rodents, frogs and other small animals."
        ),
        "habitat": (
            "Grasslands, forest edges, wetlands and agricultural landscapes with shelter and prey."
        ),
        "coexistence": (
            "Observe without chasing or picking it up. Although non-venomous, it can bite "
            "defensively. Secure food waste to discourage rodents without disturbing snakes."
        ),
    },
    {
        "label": "reticulated_python",
        "art_index": 4,
        "venomous": False,
        "common_name": "Reticulated python",
        "scientific_name": "Malayopython reticulatus",
        "description": (
            "A net-patterned constrictor and one of the longest snakes, with strength matched by "
            "swimming ability."
        ),
        "habitat": ("Tropical forests, wetlands and habitats near rivers or other water sources."),
        "coexistence": (
            "Never attempt to capture or move a python. Non-venomous snakes can still cause "
            "serious injury; keep pets away and leave relocation to trained wildlife responders."
        ),
    },
    {
        "label": "russell_viper",
        "art_index": 5,
        "venomous": True,
        "common_name": "Russell\u2019s viper",
        "scientific_name": "Daboia russelii / D. siamensis",
        "description": (
            "Heavy-bodied venomous vipers with oval markings. The model label does not "
            "distinguish Russell\u2019s viper from the eastern Russell\u2019s viper."
        ),
        "habitat": (
            "Open grasslands, scrub and agricultural habitats with ground cover and available prey."
        ),
        "coexistence": (
            "Watch where you step and never put bare hands into vegetation or debris. Stay back "
            "from a resting snake; stillness does not indicate safety."
        ),
    },
)

CANONICAL_SPECIES_BY_LABEL: dict[str, dict[str, object]] = {
    str(item["label"]): item for item in CANONICAL_SPECIES
}

ALLOWED_LABELS: tuple[str, ...] = tuple(str(item["label"]) for item in CANONICAL_SPECIES)

_LABEL_CHECK_SQL = "label IN ('" + "', '".join(ALLOWED_LABELS) + "')"


class Admin(db.Model):
    __tablename__ = "admins"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), unique=True, nullable=False)
    is_active = db.Column(db.Boolean, nullable=False, default=True)
    created_at = db.Column(db.Float, nullable=False)

    user = db.relationship("User", backref=db.backref("admin_membership", uselist=False))


class AdminSession(db.Model):
    __tablename__ = "admin_sessions"

    id = db.Column(db.Integer, primary_key=True)
    admin_id = db.Column(db.Integer, db.ForeignKey("admins.id"), nullable=False, index=True)
    token_hash = db.Column(db.String(64), unique=True, nullable=False, index=True)
    created_at = db.Column(db.Float, nullable=False)
    expires_at = db.Column(db.Float, nullable=False)
    revoked_at = db.Column(db.Float, nullable=True)

    admin = db.relationship(
        "Admin", backref=db.backref("sessions", lazy="select", cascade="all, delete-orphan")
    )


class SnakeCard(db.Model):
    __tablename__ = "snake_cards"
    __table_args__ = (CheckConstraint(_LABEL_CHECK_SQL, name="ck_snake_cards_allowed_label"),)

    label = db.Column(db.String(32), primary_key=True)
    common_name = db.Column(db.String(100), nullable=False)
    scientific_name = db.Column(db.String(160), nullable=False)
    description = db.Column(db.String(2000), nullable=False)
    habitat = db.Column(db.String(1000), nullable=False)
    coexistence = db.Column(db.String(1500), nullable=False)
    updated_by_admin_id = db.Column(db.Integer, db.ForeignKey("admins.id"), nullable=True)
    created_at = db.Column(db.Float, nullable=False)
    updated_at = db.Column(db.Float, nullable=False)

    updated_by_admin = db.relationship("Admin", foreign_keys=[updated_by_admin_id])


class AdminLoginAttempt(db.Model):
    __tablename__ = "admin_login_attempts"

    id = db.Column(db.Integer, primary_key=True)
    scope_key = db.Column(db.String(320), nullable=False, index=True)
    attempted_at = db.Column(db.Float, nullable=False, index=True)
