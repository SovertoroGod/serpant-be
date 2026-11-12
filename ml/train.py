"""Reproducible train/validation fitting; test images are never opened here."""

import argparse
import hashlib
import math
import platform
import shutil
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import PIL
import tensorflow as tf
import yaml
from tensorflow import keras

from ml.config import MLConfig, load_config
from ml.evaluate import classification_report, predict_dataset, select_threshold
from ml.export import export_run, validate_run_id
from ml.model import build_model, enable_fine_tuning
from ml.pipeline import (
    index_split,
    make_dataset,
    preprocessing_metadata,
    seed_everything,
    write_json,
)


def callbacks(run_dir: Path, stage: str, patience: int):
    return [
        keras.callbacks.ModelCheckpoint(
            run_dir / f"{stage}.best.keras", monitor="val_loss", save_best_only=True, mode="min"
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=patience, restore_best_weights=True, mode="min"
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", patience=max(1, patience // 2), factor=0.5, min_lr=1e-8, mode="min"
        ),
        keras.callbacks.CSVLogger(run_dir / f"{stage}.csv"),
        keras.callbacks.TerminateOnNaN(),
    ]


def train(
    config: MLConfig,
    *,
    data_reviewed: bool = False,
    run_id: str | None = None,
    fine_tune_epochs: int = 0,
    fine_tune_layers: int = 20,
    fine_tune_lr: float = 1e-5,
    tune_threshold: bool = False,
    weights: str | None = "imagenet",
    verbose: int = 1,
) -> Path:
    """All datasets, including synthetic API callers, must explicitly acknowledge review."""
    if not data_reviewed:
        raise ValueError("Dataset review acknowledgement required: --data-reviewed")
    if (
        fine_tune_epochs < 0
        or fine_tune_layers < 1
        or not math.isfinite(fine_tune_lr)
        or fine_tune_lr <= 0
    ):
        raise ValueError("Invalid fine-tune epochs/layers/lr")
    if fine_tune_epochs and config.model != "mobilenetv2":
        raise ValueError("Fine-tuning requires MobileNetV2")
    run_id = validate_run_id(
        run_id
        or (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:12])
    )
    run_dir = config.runs_dir / run_id
    results_dir = config.results_dir / run_id
    model_dir = config.models_dir / run_id
    if len({p.resolve() for p in (run_dir, results_dir, model_dir)}) != 3:
        raise ValueError("Run, model and results directories must be distinct")
    for directory in (run_dir, results_dir, model_dir):
        if directory.exists():
            raise FileExistsError(f"Run already exists: {directory}")
    seed_everything(config.seed)
    train_index = index_split(config.dataset_path, "train")
    valid_index = index_split(config.dataset_path, "valid", train_index.class_names)
    training = make_dataset(train_index, config, training=True)
    validation = make_dataset(valid_index, config)
    model = build_model(config, len(train_index.class_names), weights=weights)
    for directory in (run_dir, results_dir):
        directory.parent.mkdir(parents=True, exist_ok=True)
        directory.mkdir(exist_ok=False)
    snapshot = asdict(config)
    for key, value in snapshot.items():
        if isinstance(value, Path):
            snapshot[key] = str(value.resolve())
    snapshot["image_size"] = list(config.image_size)
    with (run_dir / "config.yaml").open("x", encoding="utf-8") as stream:
        yaml.safe_dump(snapshot, stream, sort_keys=True)
    write_json(run_dir / "class_names.json", list(train_index.class_names))
    manifest = {}
    for index in (train_index, valid_index):
        manifest[index.split] = [
            {
                "path": str(Path(path).relative_to(config.dataset_path.resolve())),
                "label": label,
                "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            }
            for path, label in zip(index.paths, index.labels, strict=True)
        ]
    write_json(run_dir / "manifest.json", manifest)
    histories, stage_losses = {}, {}

    def fit(stage, epochs):
        history = model.fit(
            training,
            validation_data=validation,
            epochs=epochs,
            class_weight=train_index.class_weights,
            shuffle=False,  # tf.data owns seeded, per-epoch shuffling.
            callbacks=callbacks(run_dir, stage, config.early_stopping_patience),
            verbose=verbose,
        )
        values = {key: [float(v) for v in vals] for key, vals in history.history.items()}
        if not all(np.isfinite(v) for vals in values.values() for v in vals):
            raise ValueError("Non-finite training history; run will not be published")
        histories[stage] = values
        stage_losses[stage] = min(values["val_loss"])
        write_json(run_dir / f"{stage}.history.json", values)

    fit("head", config.epochs)
    selected_layers = []
    if fine_tune_epochs:
        model = keras.models.load_model(run_dir / "head.best.keras", compile=False)
        selected_layers = enable_fine_tuning(model, fine_tune_layers, fine_tune_lr)
        fit("fine_tune", fine_tune_epochs)
    best_stage = min(stage_losses, key=stage_losses.get)
    shutil.copyfile(run_dir / f"{best_stage}.best.keras", run_dir / "best.keras")
    model = keras.models.load_model(run_dir / "best.keras", compile=False)
    labels, probabilities = predict_dataset(model, validation)
    threshold = (
        select_threshold(labels, probabilities, split="valid")
        if tune_threshold
        else {
            "value": config.confidence_threshold,
            "source": "config",
            "objective": "fixed; not tuned",
        }
    )
    metadata = {
        "schema_version": 1,
        "run_id": run_id,
        "model": config.model,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": config.seed,
        "data_reviewed": True,
        "test_used": False,
        "selection_split": "valid",
        "class_names": list(train_index.class_names),
        "class_to_index": {name: i for i, name in enumerate(train_index.class_names)},
        "counts": {"train": train_index.counts, "valid": valid_index.counts},
        "class_weights": train_index.class_weights,
        "threshold": threshold,
        "preprocessing": preprocessing_metadata(config),
        "best_stage": best_stage,
        "best_validation_loss": stage_losses[best_stage],
        "stage_validation_losses": stage_losses,
        "fine_tuning": {
            "epochs": fine_tune_epochs,
            "requested_layers": fine_tune_layers,
            "selected_layers": selected_layers,
            "learning_rate": fine_tune_lr,
            "batch_normalization_frozen": True,
        },
        "initial_weights": weights if config.model == "mobilenetv2" else "random",
        "versions": {
            "python": platform.python_version(),
            "tensorflow": tf.__version__,
            "keras": keras.__version__,
            "numpy": np.__version__,
            "pillow": PIL.__version__,
        },
        "platform": platform.platform(),
        "results_dir": str(results_dir.resolve()),
        "determinism": "seeded RNGs and deterministic TF ops; same hardware/software required",
    }
    write_json(run_dir / "metadata.json", metadata)
    write_json(run_dir / "histories.json", histories)
    report = classification_report(
        labels, probabilities, train_index.class_names, threshold["value"]
    )
    report.update(split="valid", run_id=run_id, threshold_policy=threshold)
    write_json(results_dir / "validation.json", report)
    write_json(results_dir / "threshold.json", threshold)
    return export_run(run_dir)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--data-reviewed",
        action="store_true",
        required=True,
        help="Acknowledge separate dataset audit/review before any fitting",
    )
    parser.add_argument("--run-id")
    parser.add_argument("--fine-tune-epochs", type=int, default=0)
    parser.add_argument(
        "--fine-tune-layers",
        type=int,
        default=20,
        help="Last N weighted non-BatchNorm backbone layers",
    )
    parser.add_argument("--fine-tune-lr", type=float, default=1e-5)
    parser.add_argument(
        "--select-threshold",
        action="store_true",
        help="Select on validation using correct +1, incorrect -1, rejected 0 utility",
    )
    parser.add_argument(
        "--weights",
        choices=("imagenet", "none"),
        default="imagenet",
        help="MobileNetV2 initialization; none supports offline experiments",
    )
    args = parser.parse_args(argv)
    try:
        destination = train(
            load_config(args.config),
            data_reviewed=args.data_reviewed,
            run_id=args.run_id,
            fine_tune_epochs=args.fine_tune_epochs,
            fine_tune_layers=args.fine_tune_layers,
            fine_tune_lr=args.fine_tune_lr,
            tune_threshold=args.select_threshold,
            weights=None if args.weights == "none" else args.weights,
        )
    except (ValueError, OSError) as exc:
        parser.exit(1, f"error: {exc}\n")
    print(destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
