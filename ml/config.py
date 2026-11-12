import math
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().with_name("config.yaml")


@dataclass(frozen=True)
class AugmentationConfig:
    rotation_range: float
    width_shift_range: float
    height_shift_range: float
    horizontal_flip: bool


@dataclass(frozen=True)
class MLConfig:
    dataset_path: Path
    models_dir: Path
    runs_dir: Path
    results_dir: Path
    model: str
    image_size: tuple[int, int]
    batch_size: int
    epochs: int
    seed: int
    learning_rate: float
    confidence_threshold: float
    augmentation: AugmentationConfig
    early_stopping_patience: int


def _mapping(value: Any, name: str, expected: set[str]) -> dict[str, Any]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{name} must be a mapping with string keys")
    missing = expected - value.keys()
    extra = value.keys() - expected
    if missing:
        raise ValueError(f"{name} is missing fields: {', '.join(sorted(missing))}")
    if extra:
        raise ValueError(f"{name} has unknown fields: {', '.join(sorted(extra))}")
    return value


def _integer(value: Any, name: str, minimum: int) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _number(value: Any, name: str, minimum: float, maximum: float | None = None) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(number) or number < minimum:
        raise ValueError(f"{name} must be a finite number >= {minimum}")
    if maximum is not None and number > maximum:
        raise ValueError(f"{name} must be <= {maximum}")
    return number


def _path(value: Any, name: str, base: Path) -> Path:
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ValueError(f"{name} must be a non-empty path string")
    try:
        return (base / Path(value).expanduser()).resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f"Invalid path for {name}: {exc}") from exc


def load_config(config_path: str | Path | None = None) -> MLConfig:
    path = DEFAULT_CONFIG_PATH if config_path is None else Path(config_path).expanduser().resolve()
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ValueError(f"Cannot read configuration {path}: {exc}") from exc
    data = _mapping(raw, "config", {field.name for field in fields(MLConfig)})
    augmentation = _mapping(
        data["augmentation"],
        "augmentation",
        {field.name for field in fields(AugmentationConfig)},
    )
    if not isinstance(data["model"], str) or data["model"] not in ("custom", "mobilenetv2"):
        raise ValueError("model must be 'custom' or 'mobilenetv2'")
    image_size = data["image_size"]
    if not isinstance(image_size, list) or len(image_size) != 2:
        raise ValueError("image_size must contain exactly two positive integers")
    height = _integer(image_size[0], "image_size[0]", 1)
    width = _integer(image_size[1], "image_size[1]", 1)
    learning_rate = _number(data["learning_rate"], "learning_rate", 0)
    if learning_rate == 0:
        raise ValueError("learning_rate must be > 0")
    if type(augmentation["horizontal_flip"]) is not bool:
        raise ValueError("augmentation.horizontal_flip must be a boolean")
    return MLConfig(
        dataset_path=_path(data["dataset_path"], "dataset_path", path.parent),
        models_dir=_path(data["models_dir"], "models_dir", path.parent),
        runs_dir=_path(data["runs_dir"], "runs_dir", path.parent),
        results_dir=_path(data["results_dir"], "results_dir", path.parent),
        model=data["model"],
        image_size=(height, width),
        batch_size=_integer(data["batch_size"], "batch_size", 1),
        epochs=_integer(data["epochs"], "epochs", 1),
        seed=_integer(data["seed"], "seed", 0),
        learning_rate=learning_rate,
        confidence_threshold=_number(data["confidence_threshold"], "confidence_threshold", 0, 1),
        augmentation=AugmentationConfig(
            rotation_range=_number(
                augmentation["rotation_range"], "augmentation.rotation_range", 0, 360
            ),
            width_shift_range=_number(
                augmentation["width_shift_range"], "augmentation.width_shift_range", 0, 1
            ),
            height_shift_range=_number(
                augmentation["height_shift_range"], "augmentation.height_shift_range", 0, 1
            ),
            horizontal_flip=augmentation["horizontal_flip"],
        ),
        early_stopping_patience=_integer(
            data["early_stopping_patience"], "early_stopping_patience", 0
        ),
    )
