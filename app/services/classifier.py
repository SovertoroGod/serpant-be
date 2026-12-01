"""Lazy loading and inference for the exported MobileNetV2 snake classifier.

The bundle directory is trusted, backend-relative configuration. Labels,
preprocessing, threshold, and run ID are always read from that directory; the
serving code never substitutes an environment threshold or a sorted label list.

Two artifact formats are supported. ``model.tflite`` is preferred because the
LiteRT runtime fits PythonAnywhere's free tier, where TensorFlow cannot run
inside website code. ``model.keras`` remains a fallback for environments that
have TensorFlow but no LiteRT wheel.
"""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.services.images import DEFAULT_IMAGE_SIZE, decode_upload

KERAS_MODEL_FILENAME = "model.keras"
TFLITE_MODEL_FILENAME = "model.tflite"
CLASS_NAMES_FILENAME = "class_names.json"
METADATA_FILENAME = "metadata.json"
PREPROCESSING_FILENAME = "preprocessing.json"
SCHEMA_VERSION = 1

# Exact export order. Never sort this at runtime.
EXPECTED_CLASSES: tuple[str, ...] = (
    "banded_krait",
    "burmese_python",
    "cobra",
    "oriental_rat_snake",
    "reticulated_python",
    "russell_viper",
    "unknown",
)

UNAVAILABLE_MESSAGE = "The prediction model is not available right now."
BUSY_MESSAGE = "The prediction service is busy. Try again in a moment."
OUTPUT_MESSAGE = "The prediction model returned an unusable result."


class BundleError(Exception):
    """The artifact directory cannot serve predictions."""

    status_code = 503
    code = "model_unavailable"

    def __init__(self, message: str = UNAVAILABLE_MESSAGE):
        super().__init__(message)
        self.message = message


class PredictionBusyError(BundleError):
    status_code = 503
    code = "prediction_busy"

    def __init__(self):
        super().__init__(BUSY_MESSAGE)


class ModelOutputError(Exception):
    """The model produced scores that cannot be turned into a result."""

    status_code = 500
    code = "prediction_failed"

    def __init__(self, message: str = OUTPUT_MESSAGE):
        super().__init__(message)
        self.message = message


@dataclass(frozen=True)
class ModelBundle:
    directory: Path
    model: Any
    labels: tuple[str, ...]
    threshold: float
    model_id: str
    image_size: tuple[int, int]
    model_format: str = "keras"

    @property
    def label_count(self) -> int:
        return len(self.labels)


@dataclass(frozen=True)
class PredictionResult:
    model_id: str
    status: str
    predicted_class: str | None
    confidence: float
    threshold: float

    def to_dict(self) -> dict[str, object]:
        return {
            "model_id": self.model_id,
            "status": self.status,
            "predicted_class": self.predicted_class,
            "confidence": self.confidence,
            "threshold": self.threshold,
        }


class LiteRTRuntimeMissing(Exception):
    """The LiteRT package is not installed in this environment."""


class LiteRTPredictor:
    """Adapt a LiteRT interpreter to the call surface ``classify`` uses.

    A LiteRT interpreter is not reentrant, which is why ``ClassifierService``
    serializes inference with its lock: one interpreter per process, one
    request in flight at a time.
    """

    def __init__(self, interpreter: Any):
        inputs = interpreter.get_input_details()
        outputs = interpreter.get_output_details()
        if len(inputs) != 1 or len(outputs) != 1:
            raise BundleError("The prediction model expects unsupported inputs.")
        self._interpreter = interpreter
        self._input = inputs[0]
        self._output = outputs[0]

    @property
    def input_shape(self) -> tuple[int, ...]:
        return tuple(int(value) for value in self._input["shape"])

    @property
    def output_shape(self) -> tuple[int, ...]:
        return tuple(int(value) for value in self._output["shape"])

    @property
    def input_dtype(self) -> np.dtype:
        return np.dtype(self._input["dtype"])

    def __call__(self, pixels: np.ndarray, training: bool = False) -> np.ndarray:
        batch = np.asarray(pixels, dtype=self.input_dtype)
        if batch.shape != self.input_shape:
            raise ModelOutputError()
        self._interpreter.set_tensor(self._input["index"], batch)
        self._interpreter.invoke()
        return self._interpreter.get_tensor(self._output["index"])


def _load_litert(path: Path) -> LiteRTPredictor:
    try:
        from ai_edge_litert.interpreter import Interpreter
    except Exception as exc:  # pragma: no cover - depends on the environment
        raise LiteRTRuntimeMissing() from exc
    try:
        # One thread keeps the interpreter inside PythonAnywhere's web worker
        # model, which dislikes framework-created thread pools.
        interpreter = Interpreter(model_path=str(path), num_threads=1)
        interpreter.allocate_tensors()
    except Exception as exc:
        raise BundleError("The prediction model could not be loaded.") from exc
    return LiteRTPredictor(interpreter)


def _load_keras(path: Path) -> Any:
    try:
        import tensorflow as tf
    except Exception as exc:  # pragma: no cover - depends on the environment
        raise BundleError("The prediction model runtime is not installed.") from exc
    try:
        return tf.keras.models.load_model(str(path), compile=False, safe_mode=True)
    except Exception as exc:
        raise BundleError("The prediction model could not be loaded.") from exc


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise BundleError(f"The model bundle is incomplete: {path.name}.") from exc


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise BundleError(f"The model bundle is incomplete: {path.name}.") from exc
    return digest.hexdigest()


def validate_bundle(directory: str | Path) -> dict[str, object]:
    """Validate a bundle directory without importing an inference runtime.

    Returns the parsed labels, threshold, model ID, and image size. Any
    disagreement between files is a hard failure: serving must not run under an
    ID or policy the artifact does not actually have. At least one model
    artifact must exist; every artifact that is present must match its recorded
    checksum.
    """
    root = Path(directory)
    if not root.is_dir():
        raise BundleError("The prediction model directory is missing.")

    required = (CLASS_NAMES_FILENAME, METADATA_FILENAME, PREPROCESSING_FILENAME)
    for name in required:
        if not (root / name).is_file():
            raise BundleError(f"The model bundle is incomplete: {name}.")

    keras_path = root / KERAS_MODEL_FILENAME
    tflite_path = root / TFLITE_MODEL_FILENAME
    if not keras_path.is_file() and not tflite_path.is_file():
        raise BundleError("The model bundle is incomplete: no model artifact.")

    labels_raw = _read_json(root / CLASS_NAMES_FILENAME)
    metadata = _read_json(root / METADATA_FILENAME)
    preprocessing = _read_json(root / PREPROCESSING_FILENAME)
    if not isinstance(metadata, dict) or not isinstance(preprocessing, dict):
        raise BundleError("The model bundle metadata is malformed.")
    if metadata.get("schema_version") != SCHEMA_VERSION:
        raise BundleError("The model bundle schema version is not supported.")
    if not isinstance(labels_raw, list) or tuple(labels_raw) != EXPECTED_CLASSES:
        raise BundleError("The model bundle class order does not match this service.")
    if tuple(metadata.get("class_names") or ()) != EXPECTED_CLASSES:
        raise BundleError("The model bundle metadata class order does not match this service.")
    class_to_index = metadata.get("class_to_index")
    if not isinstance(class_to_index, dict) or len(class_to_index) != len(EXPECTED_CLASSES):
        raise BundleError("The model bundle class index map is malformed.")
    for index, label in enumerate(EXPECTED_CLASSES):
        if class_to_index.get(label) != index:
            raise BundleError("The model bundle class index map is malformed.")

    model_id = metadata.get("run_id")
    if not isinstance(model_id, str) or not model_id.strip():
        raise BundleError("The model bundle run ID is missing.")

    threshold_block = metadata.get("threshold")
    threshold = threshold_block.get("value") if isinstance(threshold_block, dict) else None
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not 0.0 <= float(threshold) <= 1.0
    ):
        raise BundleError("The model bundle decision threshold is malformed.")

    image_size = preprocessing.get("image_size")
    if (
        not isinstance(image_size, list)
        or len(image_size) != 2
        or tuple(int(value) for value in image_size) != DEFAULT_IMAGE_SIZE
    ):
        raise BundleError("The model bundle preprocessing size is not supported.")
    if preprocessing.get("color_mode") != "RGB":
        raise BundleError("The model bundle preprocessing color mode is not supported.")
    if preprocessing.get("rescaling_embedded") is not True:
        raise BundleError("The model bundle preprocessing contract is not supported.")

    for path, checksum_key in (
        (keras_path, "model_sha256"),
        (tflite_path, "model_tflite_sha256"),
    ):
        if not path.is_file():
            continue
        expected_checksum = metadata.get(checksum_key)
        if not isinstance(expected_checksum, str) or not expected_checksum:
            raise BundleError("The model bundle checksum is missing.")
        if _sha256(path) != expected_checksum:
            raise BundleError("The model bundle checksum does not match its metadata.")

    return {
        "labels": EXPECTED_CLASSES,
        "threshold": float(threshold),
        "model_id": model_id.strip(),
        "image_size": DEFAULT_IMAGE_SIZE,
    }


def interpret_scores(
    scores: np.ndarray,
    labels: tuple[str, ...],
    threshold: float,
) -> tuple[str, str | None, float]:
    """Turn one score vector into ``(status, predicted_class, confidence)``."""
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1 or values.shape[0] != len(labels):
        raise ModelOutputError()
    if not np.all(np.isfinite(values)):
        raise ModelOutputError()
    if np.any(values < 0.0) or np.any(values > 1.0):
        raise ModelOutputError()

    index = int(np.argmax(values))  # first index wins on an exact tie
    confidence = float(values[index])
    if confidence >= threshold:
        return "accepted", labels[index], confidence
    return "rejected", None, confidence


class ClassifierService:
    """One lazily loaded bundle per process, with bounded inference concurrency."""

    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir)
        self._bundle: ModelBundle | None = None
        self._load_error: BundleError | None = None
        self._load_lock = threading.Lock()
        self._inference_lock = threading.Lock()

    @property
    def bundle(self) -> ModelBundle | None:
        return self._bundle

    def _load(self) -> ModelBundle:
        validated = validate_bundle(self.model_dir)
        tflite_path = self.model_dir / TFLITE_MODEL_FILENAME
        keras_path = self.model_dir / KERAS_MODEL_FILENAME

        if tflite_path.is_file():
            try:
                model = _load_litert(tflite_path)
                model_format = "tflite"
            except LiteRTRuntimeMissing:
                if not keras_path.is_file():
                    raise BundleError("The prediction model runtime is not installed.") from None
                model = _load_keras(keras_path)
                model_format = "keras"
        else:
            model = _load_keras(keras_path)
            model_format = "keras"

        input_shape = getattr(model, "input_shape", None)
        output_shape = getattr(model, "output_shape", None)
        if isinstance(input_shape, list) or isinstance(output_shape, list):
            raise BundleError("The prediction model expects unsupported inputs.")
        if input_shape is None or tuple(input_shape[-3:]) != (*DEFAULT_IMAGE_SIZE, 3):
            raise BundleError("The prediction model input shape is not supported.")
        if output_shape is None or int(output_shape[-1]) != len(EXPECTED_CLASSES):
            raise BundleError("The prediction model output shape is not supported.")
        if np.dtype(getattr(model, "input_dtype", np.float32)) != np.dtype(np.float32):
            raise BundleError("The prediction model input type is not supported.")

        return ModelBundle(
            directory=self.model_dir,
            model=model,
            labels=validated["labels"],  # type: ignore[arg-type]
            threshold=validated["threshold"],  # type: ignore[arg-type]
            model_id=validated["model_id"],  # type: ignore[arg-type]
            image_size=validated["image_size"],  # type: ignore[arg-type]
            model_format=model_format,
        )

    def _ensure_bundle(self) -> ModelBundle:
        if self._bundle is not None:
            return self._bundle
        if self._load_error is not None:
            raise self._load_error
        with self._load_lock:
            if self._bundle is not None:
                return self._bundle
            if self._load_error is not None:
                raise self._load_error
            try:
                self._bundle = self._load()
            except BundleError as exc:
                # Cache the failure: a broken artifact is not retried per request.
                self._load_error = exc
                raise
            return self._bundle

    def classify(self, raw: bytes | bytearray) -> PredictionResult:
        """Decode one upload and run a single inference."""
        bundle = self._ensure_bundle()
        pixels = decode_upload(raw, bundle.image_size)
        if not self._inference_lock.acquire(blocking=False):
            raise PredictionBusyError()
        try:
            outputs = bundle.model(pixels[np.newaxis, ...], training=False)
        finally:
            self._inference_lock.release()

        try:
            values = outputs.numpy() if hasattr(outputs, "numpy") else outputs
            scores = np.asarray(values, dtype=np.float64)
        except (TypeError, ValueError, RuntimeError) as exc:
            raise ModelOutputError() from exc
        scores = np.squeeze(scores)
        status, label, confidence = interpret_scores(scores, bundle.labels, bundle.threshold)
        return PredictionResult(
            model_id=bundle.model_id,
            status=status,
            predicted_class=label,
            confidence=confidence,
            threshold=bundle.threshold,
        )
