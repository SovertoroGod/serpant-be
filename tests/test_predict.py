"""Contract, preprocessing, and artifact tests for POST /predict."""

from __future__ import annotations

import hashlib
import io
import json
import shutil

import numpy as np
import pytest
from PIL import Image, ImageOps

from app.config import BACKEND_DIR
from app.services import classifier as classifier_module
from app.services.classifier import (
    EXPECTED_CLASSES,
    BundleError,
    ClassifierService,
    ModelBundle,
    ModelOutputError,
    PredictionBusyError,
    PredictionResult,
    interpret_scores,
    validate_bundle,
)
from app.services.images import (
    MAX_UPLOAD_BYTES,
    ImageUploadError,
    decode_upload,
)

BUNDLE_DIR = BACKEND_DIR / "models" / "mobilenetv2-clean"
EXPORT_THRESHOLD = 0.4586234390735627


def image_bytes(
    size: tuple[int, int] = (48, 48),
    color: tuple[int, int, int] = (120, 140, 90),
    fmt: str = "PNG",
    mode: str = "RGB",
) -> bytes:
    buffer = io.BytesIO()
    Image.new(mode, size, color if mode == "RGB" else color[0]).save(buffer, format=fmt)
    return buffer.getvalue()


class FakeService:
    """Stands in for the loaded model so HTTP tests never import TensorFlow."""

    def __init__(self, result=None, error: Exception | None = None):
        self.result = result
        self.error = error
        self.calls: list[bytes] = []

    def classify(self, raw):
        self.calls.append(raw)
        if self.error is not None:
            raise self.error
        return self.result


class DecodingService(FakeService):
    """Runs the real decoder before returning a fixed result."""

    def classify(self, raw):
        decode_upload(raw)
        return PredictionResult(
            model_id="mobilenetv2-clean",
            status="accepted",
            predicted_class="cobra",
            confidence=0.99,
            threshold=EXPORT_THRESHOLD,
        )


def accepted_result() -> PredictionResult:
    return PredictionResult(
        model_id="mobilenetv2-clean",
        status="accepted",
        predicted_class="banded_krait",
        confidence=0.91,
        threshold=EXPORT_THRESHOLD,
    )


def upload(client, data, **kwargs):
    return client.post("/predict", data=data, content_type="multipart/form-data", **kwargs)


# --- HTTP contract -----------------------------------------------------------


def test_predict_requires_an_image_field(app, client):
    app.extensions["snake_classifier"] = DecodingService()
    response = client.post("/predict")
    assert response.status_code == 400
    assert response.json["error"] == "invalid_upload"


def test_predict_rejects_duplicate_image_fields(app, client):
    app.extensions["snake_classifier"] = DecodingService()
    response = upload(
        client,
        {"image": [(io.BytesIO(image_bytes()), "a.png"), (io.BytesIO(image_bytes()), "b.png")]},
    )
    assert response.status_code == 400
    assert response.json["error"] == "invalid_upload"


def test_predict_rejects_extra_form_fields(app, client):
    app.extensions["snake_classifier"] = DecodingService()
    response = upload(
        client,
        {"image": (io.BytesIO(image_bytes()), "a.png"), "threshold": "0.1"},
    )
    assert response.status_code == 400
    assert response.json["error"] == "invalid_upload"


def test_predict_rejects_oversized_upload(app, client):
    app.extensions["snake_classifier"] = DecodingService()
    app.config["MAX_CONTENT_LENGTH"] = 2048
    response = upload(client, {"image": (io.BytesIO(b"x" * 4096), "big.png")})
    assert response.status_code == 413
    assert response.json["error"] == "upload_too_large"


def test_predict_rejects_corrupt_image(app, client):
    app.extensions["snake_classifier"] = DecodingService()
    response = upload(client, {"image": (io.BytesIO(b"not-an-image"), "photo.png")})
    assert response.status_code == 400
    assert response.json["error"] == "invalid_image"


def test_predict_rejects_unsupported_format(app, client):
    app.extensions["snake_classifier"] = DecodingService()
    response = upload(client, {"image": (io.BytesIO(image_bytes(fmt="GIF")), "photo.gif")})
    assert response.status_code == 415
    assert response.json["error"] == "unsupported_image_type"


def test_predict_returns_the_accepted_contract(app, client):
    app.extensions["snake_classifier"] = FakeService(result=accepted_result())
    response = upload(client, {"image": (io.BytesIO(image_bytes()), "photo.png")})
    assert response.status_code == 200
    assert response.json == {
        "model_id": "mobilenetv2-clean",
        "status": "accepted",
        "predicted_class": "banded_krait",
        "confidence": 0.91,
        "threshold": EXPORT_THRESHOLD,
    }
    assert response.headers["Cache-Control"] == "no-store"


def test_predict_rejected_has_no_named_class(app, client):
    app.extensions["snake_classifier"] = FakeService(
        result=PredictionResult(
            model_id="mobilenetv2-clean",
            status="rejected",
            predicted_class=None,
            confidence=0.12,
            threshold=EXPORT_THRESHOLD,
        )
    )
    response = upload(client, {"image": (io.BytesIO(image_bytes()), "photo.png")})
    assert response.status_code == 200
    assert response.json["status"] == "rejected"
    assert response.json["predicted_class"] is None


def test_predict_reports_unavailable_model(app, client):
    app.extensions["snake_classifier"] = FakeService(error=BundleError())
    response = upload(client, {"image": (io.BytesIO(image_bytes()), "photo.png")})
    assert response.status_code == 503
    assert response.json["error"] == "model_unavailable"


def test_predict_reports_busy_service(app, client):
    app.extensions["snake_classifier"] = FakeService(error=PredictionBusyError())
    response = upload(client, {"image": (io.BytesIO(image_bytes()), "photo.png")})
    assert response.status_code == 503
    assert response.json["error"] == "prediction_busy"


def test_predict_hides_unexpected_failures(app, client):
    app.extensions["snake_classifier"] = FakeService(error=RuntimeError("boom"))
    response = upload(client, {"image": (io.BytesIO(image_bytes()), "photo.png")})
    assert response.status_code == 500
    assert response.json["error"] == "prediction_failed"


# --- Decoding and preprocessing ---------------------------------------------


def test_decode_returns_float32_pixels_in_model_range():
    pixels = decode_upload(image_bytes())
    assert pixels.shape == (224, 224, 3)
    assert pixels.dtype == np.float32
    assert pixels.min() >= 0 and pixels.max() <= 255


def test_decode_converts_grayscale_and_alpha_to_rgb():
    grayscale = decode_upload(image_bytes(mode="L"))
    alpha = decode_upload(image_bytes(mode="RGBA", fmt="PNG"))
    assert grayscale.shape == (224, 224, 3)
    assert alpha.shape == (224, 224, 3)


def test_decode_applies_exif_orientation():
    # Orientation 6 rotates the photo 90 degrees clockwise: a left/right split
    # becomes a top/bottom split once transposed.
    source = Image.new("RGB", (10, 20))
    source.paste((220, 30, 30), (0, 0, 5, 20))
    source.paste((30, 30, 220), (5, 0, 10, 20))
    exif = Image.Exif()
    exif[274] = 6
    buffer = io.BytesIO()
    source.save(buffer, format="JPEG", exif=exif)

    pixels = decode_upload(buffer.getvalue())
    top = pixels[10].mean(axis=0)
    bottom = pixels[-10].mean(axis=0)
    assert top[0] > top[2] and bottom[2] > bottom[0]


def test_decode_ignores_the_declared_extension():
    assert decode_upload(image_bytes(fmt="PNG")).shape == (224, 224, 3)


def test_decode_rejects_empty_and_oversized_payloads():
    with pytest.raises(ImageUploadError) as empty:
        decode_upload(b"")
    assert empty.value.status_code == 400

    with pytest.raises(ImageUploadError) as huge:
        decode_upload(b"x" * (MAX_UPLOAD_BYTES + 1))
    assert huge.value.code == "upload_too_large"


@pytest.mark.parametrize("fmt", ["GIF", "WEBP", "BMP"])
def test_decode_rejects_unsupported_formats(fmt):
    with pytest.raises(ImageUploadError) as rejected:
        decode_upload(image_bytes(fmt=fmt))
    assert rejected.value.status_code == 415


def test_decode_rejects_too_many_pixels(monkeypatch):
    monkeypatch.setattr("app.services.images.MAX_DECODED_PIXELS", 100)
    with pytest.raises(ImageUploadError) as rejected:
        decode_upload(image_bytes(size=(20, 20)))
    assert rejected.value.code == "image_too_large"


# --- Score interpretation ----------------------------------------------------


def test_scores_at_the_threshold_are_accepted():
    scores = np.array([0.0, 0.5, 0.1, 0.0, 0.0, 0.0, 0.4])
    status, label, confidence = interpret_scores(scores, EXPECTED_CLASSES, 0.5)
    assert (status, label, confidence) == ("accepted", "burmese_python", 0.5)


def test_scores_below_the_threshold_are_rejected():
    scores = np.array([0.1, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0])
    status, label, confidence = interpret_scores(scores, EXPECTED_CLASSES, 0.5)
    assert (status, label) == ("rejected", None)
    assert confidence == pytest.approx(0.2)


def test_accepted_unknown_stays_unknown():
    scores = np.array([0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.9])
    assert interpret_scores(scores, EXPECTED_CLASSES, 0.5)[:2] == ("accepted", "unknown")


def test_exact_ties_pick_the_first_index():
    scores = np.array([0.0, 0.4, 0.4, 0.0, 0.0, 0.0, 0.2])
    assert interpret_scores(scores, EXPECTED_CLASSES, 0.3)[:2] == ("accepted", "burmese_python")


@pytest.mark.parametrize(
    "scores",
    [
        np.zeros(5),
        np.array([np.nan, 0, 0, 0, 0, 0, 0.5]),
        np.array([np.inf, 0, 0, 0, 0, 0, 0.5]),
        np.array([1.5, 0, 0, 0, 0, 0, 0]),
        np.array([-0.2, 0, 0, 0, 0, 0, 0]),
    ],
)
def test_invalid_scores_fail_loudly(scores):
    with pytest.raises(ModelOutputError):
        interpret_scores(scores, EXPECTED_CLASSES, 0.5)


# --- Bundle validation -------------------------------------------------------


@pytest.fixture
def bundle_copy(tmp_path):
    target = tmp_path / "bundle"
    shutil.copytree(BUNDLE_DIR, target)
    return target


def edit_json(path, mutate):
    data = json.loads(path.read_text(encoding="utf-8"))
    mutate(data)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_the_exported_bundle_validates():
    validated = validate_bundle(BUNDLE_DIR)
    assert validated["labels"] == EXPECTED_CLASSES
    assert validated["threshold"] == pytest.approx(EXPORT_THRESHOLD)
    assert validated["model_id"] == "mobilenetv2-clean"


def test_missing_bundle_file_is_unavailable(bundle_copy):
    (bundle_copy / "preprocessing.json").unlink()
    with pytest.raises(BundleError):
        validate_bundle(bundle_copy)


def test_class_order_mismatch_is_rejected(bundle_copy):
    edit_json(bundle_copy / "class_names.json", lambda data: data.reverse())
    with pytest.raises(BundleError):
        validate_bundle(bundle_copy)


def test_threshold_mismatch_is_rejected(bundle_copy):
    edit_json(bundle_copy / "metadata.json", lambda data: data["threshold"].update(value=1.5))
    with pytest.raises(BundleError):
        validate_bundle(bundle_copy)


def test_class_index_mismatch_is_rejected(bundle_copy):
    edit_json(
        bundle_copy / "metadata.json",
        lambda data: data["class_to_index"].update(cobra=0),
    )
    with pytest.raises(BundleError):
        validate_bundle(bundle_copy)


def test_checksum_mismatch_is_rejected(bundle_copy):
    with (bundle_copy / "model.keras").open("ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(BundleError):
        validate_bundle(bundle_copy)


def test_tflite_checksum_mismatch_is_rejected(bundle_copy):
    with (bundle_copy / "model.tflite").open("ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(BundleError):
        validate_bundle(bundle_copy)


def test_bundle_without_a_model_artifact_is_unavailable(bundle_copy):
    (bundle_copy / "model.keras").unlink()
    (bundle_copy / "model.tflite").unlink()
    with pytest.raises(BundleError):
        validate_bundle(bundle_copy)


def test_the_bundle_records_a_verified_tflite_artifact():
    metadata = json.loads((BUNDLE_DIR / "metadata.json").read_text(encoding="utf-8"))
    artifact = BUNDLE_DIR / "model.tflite"
    assert artifact.is_file()
    assert metadata["model_tflite_bytes"] == artifact.stat().st_size
    assert metadata["model_tflite_sha256"] == hashlib.sha256(artifact.read_bytes()).hexdigest()
    assert metadata["tflite"]["input_shape"] == [1, 224, 224, 3]
    assert metadata["tflite"]["output_shape"] == [1, 7]
    assert metadata["tflite"]["parity"]["verified"] is True


# --- Service behavior --------------------------------------------------------


def test_load_failure_is_cached(monkeypatch, tmp_path):
    calls = {"count": 0}

    def failing_validation(directory):
        calls["count"] += 1
        raise BundleError("missing")

    monkeypatch.setattr(classifier_module, "validate_bundle", failing_validation)
    service = ClassifierService(tmp_path / "missing")

    for _ in range(2):
        with pytest.raises(BundleError):
            service.classify(image_bytes())
    assert calls["count"] == 1


def stub_service(model, scores) -> ClassifierService:
    service = ClassifierService(BUNDLE_DIR)
    service._bundle = ModelBundle(
        directory=BUNDLE_DIR,
        model=model,
        labels=EXPECTED_CLASSES,
        threshold=0.5,
        model_id="mobilenetv2-clean",
        image_size=(224, 224),
    )
    return service


def test_busy_inference_is_rejected():
    service = stub_service(lambda pixels, training: np.zeros((1, 7)), None)
    acquired = service._inference_lock.acquire()
    assert acquired
    try:
        with pytest.raises(PredictionBusyError):
            service.classify(image_bytes())
    finally:
        service._inference_lock.release()


def test_malformed_model_output_fails():
    service = stub_service(lambda pixels, training: np.zeros((1, 3)), None)
    with pytest.raises(ModelOutputError):
        service.classify(image_bytes())


def test_real_bundle_produces_a_contract_result():
    result = ClassifierService(BUNDLE_DIR).classify(image_bytes(size=(320, 240)))
    assert result.model_id == "mobilenetv2-clean"
    assert result.threshold == pytest.approx(EXPORT_THRESHOLD)
    assert result.status in {"accepted", "rejected"}
    assert 0.0 <= result.confidence <= 1.0
    if result.status == "accepted":
        assert result.predicted_class in EXPECTED_CLASSES
    else:
        assert result.predicted_class is None


def test_tflite_only_bundle_serves_predictions(bundle_copy):
    """The PythonAnywhere deployment ships model.tflite and no model.keras."""
    pytest.importorskip("ai_edge_litert")
    (bundle_copy / "model.keras").unlink()

    service = ClassifierService(bundle_copy)
    result = service.classify(image_bytes(size=(320, 240)))

    assert service._bundle is not None
    assert service._bundle.model_format == "tflite"
    assert result.model_id == "mobilenetv2-clean"
    assert result.status in {"accepted", "rejected"}


def test_keras_only_bundle_serves_predictions(bundle_copy):
    pytest.importorskip("tensorflow")
    (bundle_copy / "model.tflite").unlink()

    service = ClassifierService(bundle_copy)
    result = service.classify(image_bytes(size=(320, 240)))

    assert service._bundle is not None
    assert service._bundle.model_format == "keras"
    assert result.model_id == "mobilenetv2-clean"
    assert result.status in {"accepted", "rejected"}


def test_tflite_predictions_match_keras():
    tf = pytest.importorskip("tensorflow")
    litert = pytest.importorskip("ai_edge_litert.interpreter")

    pixels = np.random.default_rng(7).uniform(0, 255, (1, 224, 224, 3)).astype(np.float32)
    keras_model = tf.keras.models.load_model(str(BUNDLE_DIR / "model.keras"), compile=False)
    expected = np.asarray(keras_model(pixels, training=False))

    interpreter = litert.Interpreter(model_path=str(BUNDLE_DIR / "model.tflite"))
    interpreter.allocate_tensors()
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]
    interpreter.set_tensor(input_detail["index"], pixels)
    interpreter.invoke()
    actual = interpreter.get_tensor(output_detail["index"])

    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)


def test_serving_pixels_match_the_exported_preprocessing():
    raw = image_bytes(size=(300, 180))
    with Image.open(io.BytesIO(raw)) as opened:
        expected = np.asarray(
            ImageOps.exif_transpose(opened).convert("RGB").resize(
                (224, 224), Image.Resampling.BILINEAR
            ),
            dtype=np.float32,
        )
    assert np.array_equal(decode_upload(raw), expected)
