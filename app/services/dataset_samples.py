"""Bounded, admin-only dataset samples for the preprocessing visualization.

Every transformation here mirrors the serving path in ``app.services.images``
so the dashboard cannot display a pipeline that differs from inference. Images
are returned as small base64 JPEG previews because browser <img> requests
cannot carry the admin bearer token.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from app.services.admin import AdminServiceError
from app.services.images import ALLOWED_FORMATS, MAX_DECODED_PIXELS, MAX_UPLOAD_BYTES

DATASET_SPLITS = ("train", "valid", "test")
PREVIEW_MAX_SIZE = 224
PREVIEW_QUALITY = 80
IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png"})
EXIF_ORIENTATION_TAG = 0x0112
DEFAULT_IMAGE_SIZE = (224, 224)
AUGMENTATION_DEFAULTS = {
    "rotation_range": 20.0,
    "width_shift_range": 0.1,
    "height_shift_range": 0.1,
    "horizontal_flip": True,
}


def _read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _bundle_labels(model_dir: Path) -> list[str]:
    names = _read_json(model_dir / "class_names.json", [])
    if not isinstance(names, list):
        names = []
    cleaned = [name for name in names if isinstance(name, str)]
    if cleaned:
        return cleaned
    metadata = _read_json(model_dir / "metadata.json", {})
    if isinstance(metadata, dict) and isinstance(metadata.get("class_names"), list):
        return [name for name in metadata["class_names"] if isinstance(name, str)]
    return []


def _bundle_preprocessing(model_dir: Path) -> dict[str, Any]:
    value = _read_json(model_dir / "preprocessing.json", {})
    return value if isinstance(value, dict) else {}


def _bundle_augmentation(model_dir: Path) -> dict[str, Any]:
    metadata = _read_json(model_dir / "metadata.json", {})
    exported = metadata.get("augmentation") if isinstance(metadata, dict) else None
    parameters = dict(AUGMENTATION_DEFAULTS)
    if isinstance(exported, dict):
        for key in parameters:
            if key in exported:
                parameters[key] = exported[key]
    return parameters


def _image_size(preprocessing: dict[str, Any]) -> tuple[int, int]:
    value = preprocessing.get("image_size")
    if (
        isinstance(value, list)
        and len(value) == 2
        and all(isinstance(item, int) and item > 0 for item in value)
    ):
        return (value[0], value[1])
    return DEFAULT_IMAGE_SIZE


def _rescaling_formula(preprocessing: dict[str, Any]) -> str:
    value = preprocessing.get("rescaling")
    return value if isinstance(value, str) and value else "x / 127.5 - 1"


def _rescale(pixels: np.ndarray, formula: str) -> np.ndarray:
    if "/ 255" in formula and "127.5" not in formula:
        return pixels / 255.0
    return pixels / 127.5 - 1.0


def _dataset_root(dataset_path: str) -> Path:
    root = Path(dataset_path).expanduser()
    if not root.is_dir():
        raise AdminServiceError(
            "dataset_unavailable",
            "The dataset is not available on this deployment.",
            404,
        )
    return root.resolve()


def _class_dir(root: Path, split: str, class_name: str) -> Path:
    candidate = (root / split / class_name).resolve()
    if not candidate.is_relative_to(root):
        raise AdminServiceError("invalid_sample", "Invalid dataset selection.", 400)
    if not candidate.is_dir():
        raise AdminServiceError(
            "invalid_sample",
            "No dataset images exist for that split and class.",
            400,
        )
    return candidate


def _class_files(
    root: Path, split: str, class_name: str, labels: list[str]
) -> list[Path]:
    if split not in DATASET_SPLITS or class_name not in labels:
        raise AdminServiceError("invalid_sample", "Invalid dataset selection.", 400)
    directory = _class_dir(root, split, class_name)
    files = [
        path
        for path in sorted(directory.iterdir(), key=lambda item: item.name)
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    ]
    return files


def list_preprocessing_options(dataset_path: str, model_dir: str) -> dict[str, Any]:
    """Split/class counts offered by the preprocessing controls."""
    root = _dataset_root(dataset_path)
    labels = _bundle_labels(Path(model_dir))
    splits = []
    for split in DATASET_SPLITS:
        split_dir = root / split
        if not split_dir.is_dir():
            continue
        classes = []
        for label in labels:
            class_dir = split_dir / label
            if not class_dir.is_dir():
                continue
            count = sum(
                1
                for path in class_dir.iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            )
            if count:
                classes.append({"name": label, "count": count})
        if classes:
            splits.append({"id": split, "classes": classes})
    return {
        "dataset_available": bool(splits),
        "dataset_label": root.name,
        "splits": splits,
    }


def _preview(image: Image.Image) -> tuple[str, int, int]:
    preview = image.copy()
    preview.thumbnail((PREVIEW_MAX_SIZE, PREVIEW_MAX_SIZE), Image.Resampling.BILINEAR)
    buffer = io.BytesIO()
    preview.convert("RGB").save(buffer, format="JPEG", quality=PREVIEW_QUALITY)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}", preview.width, preview.height


def _stats(values: np.ndarray) -> dict[str, float]:
    return {
        "min": round(float(values.min()), 4),
        "max": round(float(values.max()), 4),
        "mean": round(float(values.mean()), 4),
        "std": round(float(values.std()), 4),
    }


def _stage(stage_id: str, image: Image.Image, note: str) -> dict[str, Any]:
    uri, width, height = _preview(image)
    return {"id": stage_id, "image": uri, "width": width, "height": height, "note": note}


def _translate(image: Image.Image, fraction: float) -> Image.Image:
    width, height = image.size
    return image.transform(
        image.size,
        Image.Transform.AFFINE,
        (1, 0, width * fraction, 0, 1, height * fraction),
        resample=Image.Resampling.BILINEAR,
    )


def _augmentation_previews(
    image: Image.Image, parameters: dict[str, Any]
) -> list[dict[str, Any]]:
    rotation = parameters.get("rotation_range")
    rotation = float(rotation) * 0.75 if isinstance(rotation, (int, float)) else 15.0
    shift = parameters.get("width_shift_range")
    shift = float(shift) if isinstance(shift, (int, float)) else 0.1

    variants = [
        ("rotate", image.rotate(rotation, resample=Image.Resampling.BILINEAR)),
        ("shift", _translate(image, shift)),
    ]
    if parameters.get("horizontal_flip"):
        variants.append(("flip", ImageOps.mirror(image)))

    previews = []
    for variant_id, variant in variants:
        uri, width, height = _preview(variant)
        previews.append(
            {
                "id": variant_id,
                "image": uri,
                "width": width,
                "height": height,
                "label": variant_id,
            }
        )
    return previews


def load_preprocessing_sample(
    dataset_path: str,
    model_dir: str,
    split: str,
    class_name: str,
    index: int,
) -> dict[str, Any]:
    """Walk one dataset image through the served preprocessing pipeline."""
    root = _dataset_root(dataset_path)
    bundle_dir = Path(model_dir)
    labels = _bundle_labels(bundle_dir)
    preprocessing = _bundle_preprocessing(bundle_dir)
    image_size = _image_size(preprocessing)
    rescaling = _rescaling_formula(preprocessing)

    files = _class_files(root, split, class_name, labels)
    if not files:
        raise AdminServiceError(
            "invalid_sample", "No dataset images exist for that selection.", 400
        )
    if index < 0 or index >= len(files):
        raise AdminServiceError(
            "invalid_sample",
            f"Sample index must be between 0 and {len(files) - 1}.",
            400,
        )

    path = files[index]
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise AdminServiceError(
            "invalid_sample", "The sample image could not be read.", 400
        ) from exc
    if not raw or len(raw) > MAX_UPLOAD_BYTES:
        raise AdminServiceError("invalid_sample", "The sample image is not readable.", 400)

    try:
        with Image.open(io.BytesIO(raw)) as opened:
            image_format = opened.format
            width, height = opened.size
            orientation = opened.getexif().get(EXIF_ORIENTATION_TAG, 1)
            if image_format not in ALLOWED_FORMATS:
                raise AdminServiceError(
                    "invalid_sample", "The sample must be a JPEG or PNG image.", 400
                )
            if width <= 0 or height <= 0 or width * height > MAX_DECODED_PIXELS:
                raise AdminServiceError("invalid_sample", "The sample image is too large.", 400)
            source_rgb = opened.convert("RGB")
        with Image.open(io.BytesIO(raw)) as opened:
            oriented = ImageOps.exif_transpose(opened).convert("RGB")
    except AdminServiceError:
        raise
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise AdminServiceError(
            "invalid_sample", "The sample image could not be decoded.", 400
        ) from exc

    resized = oriented.resize(
        (int(image_size[1]), int(image_size[0])), Image.Resampling.BILINEAR
    )
    pixels = np.asarray(resized, dtype=np.float32)
    rescaled = _rescale(pixels, rescaling)

    value_map = ((rescaled.mean(axis=2) + 1.0) / 2.0 * 255.0).clip(0, 255).astype(np.uint8)

    augmentation = _bundle_augmentation(bundle_dir)
    return {
        "run_id": bundle_dir.name,
        "split": split,
        "class_name": class_name,
        "index": index,
        "available_count": len(files),
        "file_name": path.name,
        "dataset_label": root.name,
        "source": {
            "format": image_format,
            "bytes": len(raw),
            "width": width,
            "height": height,
            "exif_orientation": int(orientation) if isinstance(orientation, int) else 1,
            "exif_transposed": bool(orientation and orientation != 1),
        },
        "image_size": [int(image_size[0]), int(image_size[1])],
        "rescaling": rescaling,
        "stages": [
            _stage("source", source_rgb, "as stored"),
            _stage("exif_rgb", oriented, "EXIF transpose + RGB"),
            _stage("resize", resized, "Pillow bilinear, no crop"),
            _stage("model_input", resized, "float32 [0, 255]"),
            _stage("model_rescaling", Image.fromarray(value_map, mode="L"), "[-1, 1] value map"),
        ],
        "pixel_stats": {
            "model_input": _stats(pixels),
            "rescaled": _stats(rescaled),
        },
        "augmentation": {
            "training_only": True,
            "approximate": True,
            "parameters": augmentation,
            "samples": _augmentation_previews(resized, augmentation),
        },
    }
