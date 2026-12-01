import os
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parents[1]


def backend_path(value):
    path = Path(value).expanduser()
    return str((path if path.is_absolute() else BACKEND_DIR / path).resolve())


def load_config():
    load_dotenv(BACKEND_DIR / ".env", override=False)
    return {
        "SECRET_KEY": os.getenv("SECRET_KEY", ""),
        "DATABASE": backend_path(os.getenv("DATABASE", "instance/database.db")),
        "MODEL_DIR": backend_path(os.getenv("MODEL_DIR", "models/mobilenetv2-clean")),
        "MODEL_PATH": backend_path(os.getenv("MODEL_PATH", "models/snake_classifier.keras")),
        "CLASS_NAMES_PATH": backend_path(os.getenv("CLASS_NAMES_PATH", "models/class_names.json")),
        "DATASET_PATH": backend_path(os.getenv("DATASET_PATH", "../dataset")),
        # Dataset used only for admin preprocessing previews; set this to the
        # split folder the exported model was trained on (dataset-clean by default).
        "DATASET_SAMPLE_PATH": backend_path(
            os.getenv("DATASET_SAMPLE_PATH", "../dataset-clean")
        ),
        "RESULTS_PATH": backend_path(os.getenv("RESULTS_PATH", "results")),
        "PREDICTION_UPLOAD_DIR": backend_path(
            os.getenv("PREDICTION_UPLOAD_DIR", "instance/prediction-images")
        ),
        "CORS_ORIGINS": [
            origin.strip() for origin in os.getenv("CORS_ORIGINS", "").split(",") if origin.strip()
        ],
        "MAX_CONTENT_LENGTH": int(os.getenv("MAX_CONTENT_LENGTH", "8388608")),
        "CONFIDENCE_THRESHOLD": float(os.getenv("CONFIDENCE_THRESHOLD", "0.6")),
        "JWT_EXPIRATION_SECONDS": int(os.getenv("JWT_EXPIRATION_SECONDS", "3600")),
        "REFRESH_TOKEN_TTL_SECONDS": int(os.getenv("REFRESH_TOKEN_TTL_SECONDS", "2592000")),
    }


def validate_config(config):
    secret = config["SECRET_KEY"]
    if not isinstance(secret, str) or len(secret) < 32:
        raise ValueError(
            "SECRET_KEY must contain at least 32 characters. Run make env to generate it."
        )
    for key in ("MAX_CONTENT_LENGTH", "JWT_EXPIRATION_SECONDS", "REFRESH_TOKEN_TTL_SECONDS"):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer.")
    model_dir = config["MODEL_DIR"]
    if not isinstance(model_dir, str) or not model_dir.strip():
        raise ValueError("MODEL_DIR must be a non-empty path.")
    upload_dir = config["PREDICTION_UPLOAD_DIR"]
    if not isinstance(upload_dir, str) or not upload_dir.strip():
        raise ValueError("PREDICTION_UPLOAD_DIR must be a non-empty path.")
    threshold = config["CONFIDENCE_THRESHOLD"]
    if type(threshold) not in (int, float) or not 0 <= threshold <= 1:
        raise ValueError("CONFIDENCE_THRESHOLD must be between 0 and 1.")
    origins = config["CORS_ORIGINS"]
    if not isinstance(origins, list):
        raise ValueError("CORS_ORIGINS must be a list of explicit HTTP origins.")
    for origin in origins:
        if not isinstance(origin, str):
            raise ValueError("CORS_ORIGINS must contain only explicit HTTP origins.")
        parsed = urlsplit(origin)
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or "*" in origin
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("CORS_ORIGINS must contain only explicit HTTP origins.")
