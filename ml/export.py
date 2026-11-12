"""Publish an immutable per-run Keras model and verify inference reload parity."""

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

import numpy as np
from tensorflow import keras

from ml.config import load_config
from ml.pipeline import check_labels, write_json


def validate_run_id(run_id: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,99}", run_id):
        raise ValueError("run-id must be 1-100 alphanumeric, underscore or hyphen characters")
    return run_id


def export_run(run_dir: Path, models_dir: Path | None = None) -> Path:
    run_dir = Path(run_dir).resolve()
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    run_id = validate_run_id(metadata["run_id"])
    config = load_config(run_dir / "config.yaml")
    names = check_labels(json.loads((run_dir / "class_names.json").read_text(encoding="utf-8")))
    if list(names) != metadata["class_names"]:
        raise ValueError("Run label metadata does not agree")
    destination = Path(models_dir or config.models_dir).resolve() / run_id
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.mkdir(exist_ok=False)
    # A failed export remains reserved, rather than silently replacing a partial run.
    model = keras.models.load_model(run_dir / "best.keras", compile=False)
    if model.output_shape[-1] != len(names) or tuple(model.input_shape[1:]) != (
        *config.image_size,
        3,
    ):
        raise ValueError("Model shapes do not agree with run metadata")
    pixels = (
        np.random.default_rng(config.seed)
        .uniform(0, 255, (2, *config.image_size, 3))
        .astype(np.float32)
    )
    expected = np.asarray(model(pixels, training=False))
    target = destination / "model.keras"
    model.save(target)
    reloaded = keras.models.load_model(target, compile=False)
    actual = np.asarray(reloaded(pixels, training=False))
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
    parity = {
        "verified": True,
        "samples": 2,
        "input": "seeded RGB float32 uniform [0,255]",
        "rtol": 1e-5,
        "atol": 1e-6,
        "max_absolute_error": float(np.max(np.abs(actual - expected))),
    }
    metadata = {
        **metadata,
        "reload_parity": parity,
        "model_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
    }
    write_json(destination / "metadata.json", metadata)
    write_json(destination / "class_names.json", list(names))
    write_json(destination / "preprocessing.json", metadata["preprocessing"])
    shutil.copyfile(run_dir / "config.yaml", destination / "config.yaml")
    write_json(destination / "reload_parity.json", parity)
    return destination


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, help="Defaults to the run's saved configuration")
    args = parser.parse_args(argv)
    try:
        destination = export_run(args.run_dir, args.models_dir)
    except (ValueError, OSError, KeyError, AssertionError) as exc:
        parser.exit(1, f"error: {exc}\n")
    print(destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
