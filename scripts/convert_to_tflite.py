"""Publish a LiteRT artifact for a bundle that was exported as Keras.

PythonAnywhere's free tier cannot run TensorFlow inside website code, so the
serving layer prefers ``model.tflite`` when it exists and falls back to
``model.keras`` only where TensorFlow is installed. This script converts an
already-published bundle, checks inference parity against Keras on seeded
inputs, and records the artifact checksum in ``metadata.json``.

Run it with the ML environment because TensorFlow is required:

    .venv/bin/python scripts/convert_to_tflite.py

The Keras artifact is read-only here; only ``model.tflite`` and the TFLite
fields in ``metadata.json`` are written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[1]
DEFAULT_BUNDLE = BACKEND_DIR / "models" / "mobilenetv2-clean"
KERAS_FILENAME = "model.keras"
TFLITE_FILENAME = "model.tflite"
METADATA_FILENAME = "metadata.json"
RTOL = 1e-5
ATOL = 1e-6
DEFAULT_SAMPLES = 3
DEFAULT_SEED = 42


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_atomic(path: Path, payload: bytes) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(payload)
    os.replace(temporary, path)


def _write_json_atomic(path: Path, value: Any) -> None:
    text = json.dumps(value, indent=2, allow_nan=False) + "\n"
    _write_atomic(path, text.encode("utf-8"))


def convert_bundle(
    bundle_dir: str | Path,
    *,
    samples: int = DEFAULT_SAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Convert ``model.keras`` to ``model.tflite`` and verify parity.

    Returns a summary dictionary; raises on any shape or parity disagreement so
    a broken artifact is never published.
    """
    # Imported lazily: only conversion needs TensorFlow, and --help must stay fast.
    import tensorflow as tf

    bundle = Path(bundle_dir).resolve()
    keras_path = bundle / KERAS_FILENAME
    metadata_path = bundle / METADATA_FILENAME
    if not keras_path.is_file():
        raise FileNotFoundError(f"missing {keras_path}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"missing {metadata_path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    recorded_checksum = metadata.get("model_sha256")
    if isinstance(recorded_checksum, str) and recorded_checksum:
        if _sha256(keras_path) != recorded_checksum:
            raise ValueError(f"{KERAS_FILENAME} does not match metadata.json's model_sha256")

    model = tf.keras.models.load_model(keras_path, compile=False)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    payload = converter.convert()
    tflite_path = bundle / TFLITE_FILENAME
    _write_atomic(tflite_path, payload)

    # tf.lite.Interpreter is deprecated in TF 2.20 but remains the only parity
    # checker available in the training environment, which has no LiteRT wheel.
    interpreter = tf.lite.Interpreter(model_content=payload)
    interpreter.allocate_tensors()
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]

    keras_input_shape = tuple(int(value) for value in model.input_shape[1:])
    tflite_input_shape = tuple(int(value) for value in input_detail["shape"][1:])
    if tflite_input_shape != keras_input_shape:
        raise ValueError(f"converted input shape {tflite_input_shape} != keras {keras_input_shape}")
    keras_output_shape = tuple(int(value) for value in model.output_shape[1:])
    tflite_output_shape = tuple(int(value) for value in output_detail["shape"][1:])
    if tflite_output_shape != keras_output_shape:
        raise ValueError(
            f"converted output shape {tflite_output_shape} != keras {keras_output_shape}"
        )
    if np.dtype(input_detail["dtype"]) != np.dtype(np.float32):
        raise ValueError(f"converted input dtype {input_detail['dtype']} is not float32")

    rng = np.random.default_rng(seed)
    max_absolute_error = 0.0
    for _ in range(samples):
        pixels = rng.uniform(0, 255, size=(1, *keras_input_shape)).astype(np.float32)
        expected = np.asarray(model(pixels, training=False))
        interpreter.set_tensor(input_detail["index"], pixels)
        interpreter.invoke()
        actual = interpreter.get_tensor(output_detail["index"])
        np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL)
        max_absolute_error = max(max_absolute_error, float(np.max(np.abs(actual - expected))))

    metadata["model_tflite_sha256"] = _sha256(tflite_path)
    metadata["model_tflite_bytes"] = len(payload)
    metadata["tflite"] = {
        "converter": "tf.lite.TFLiteConverter.from_keras_model",
        "tensorflow": tf.__version__,
        "input_shape": [int(value) for value in input_detail["shape"]],
        "input_dtype": np.dtype(input_detail["dtype"]).name,
        "output_shape": [int(value) for value in output_detail["shape"]],
        "output_dtype": np.dtype(output_detail["dtype"]).name,
        "parity": {
            "verified": True,
            "samples": samples,
            "seed": seed,
            "rtol": RTOL,
            "atol": ATOL,
            "max_absolute_error": max_absolute_error,
        },
    }
    _write_json_atomic(metadata_path, metadata)

    return {
        "path": str(tflite_path),
        "bytes": len(payload),
        "sha256": metadata["model_tflite_sha256"],
        "max_absolute_error": max_absolute_error,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    if args.samples < 1:
        parser.error("--samples must be at least 1")
    try:
        summary = convert_bundle(args.bundle, samples=args.samples, seed=args.seed)
    except (OSError, ValueError, KeyError, AssertionError) as exc:
        parser.exit(1, f"error: {exc}\n")
    print(f"wrote {summary['path']} ({summary['bytes']} bytes)")
    print(f"sha256 {summary['sha256']}")
    print(f"parity max absolute error {summary['max_absolute_error']:.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
