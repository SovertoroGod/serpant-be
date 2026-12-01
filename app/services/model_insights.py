"""Read-only model insights assembled from the exported bundle and run results.

The admin dashboard visualizes the deep-learning model from the artifacts the
training pipeline writes: ``models/<run>/metadata.json`` for the bundle and
training configuration, ``preprocessing.json`` for the served input contract,
and ``results/<run>/validation.json`` / ``threshold.json`` for evaluation.

Nothing here loads TensorFlow; this is a pure JSON projection so the dashboard
stays available even when the ML runtime is absent.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.services.admin import AdminServiceError

METADATA_FILENAME = "metadata.json"
CLASS_NAMES_FILENAME = "class_names.json"
PREPROCESSING_FILENAME = "preprocessing.json"
VALIDATION_FILENAME = "validation.json"
THRESHOLD_FILENAME = "threshold.json"


def _read_json(path: Path, *, optional: bool = False) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        if optional:
            return None
        raise AdminServiceError(
            "model_insights_unavailable",
            f"Model artifact is missing or unreadable: {path.name}.",
            503,
        ) from exc


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _percent(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) else None


def _matrix_labels(value: Any, fallback: list[str]) -> list[str]:
    """Normalize axis metadata, which mixes plain strings and small records."""
    labels = []
    for item in _as_list(value):
        if isinstance(item, str):
            labels.append(item)
        elif isinstance(item, dict):
            label = item.get("class_name") or item.get("status")
            if isinstance(label, str):
                labels.append(label)
    return labels or fallback


def _build_classes(
    class_names: list[str],
    counts: dict[str, Any],
    class_weights: dict[str, Any],
    per_class: dict[str, Any],
) -> list[dict[str, Any]]:
    train_counts = _as_dict(counts.get("train"))
    valid_counts = _as_dict(counts.get("valid"))
    classes: list[dict[str, Any]] = []
    for index, name in enumerate(class_names):
        metrics = _as_dict(per_class.get(name))
        classes.append(
            {
                "name": name,
                "index": index,
                "train_count": int(train_counts.get(name) or 0),
                "valid_count": int(valid_counts.get(name) or 0),
                "class_weight": _percent(class_weights.get(str(index))),
                "precision": _percent(metrics.get("precision")),
                "recall": _percent(metrics.get("recall")),
                "f1": _percent(metrics.get("f1")),
                "support": int(metrics.get("support") or 0),
                "rejected": int(metrics.get("rejected") or 0),
            }
        )
    return classes


def load_model_insights(model_dir: str, results_dir: str) -> dict[str, Any]:
    """Project the exported bundle + evaluation results into dashboard JSON."""
    bundle_dir = Path(model_dir)
    metadata = _as_dict(_read_json(bundle_dir / METADATA_FILENAME))

    class_names = [
        name
        for name in _as_list(_read_json(bundle_dir / CLASS_NAMES_FILENAME, optional=True))
        or _as_list(metadata.get("class_names"))
        if isinstance(name, str)
    ]
    preprocessing = _as_dict(
        _read_json(bundle_dir / PREPROCESSING_FILENAME, optional=True)
        or metadata.get("preprocessing")
    )

    run_id = str(metadata.get("run_id") or bundle_dir.name)
    run_results = Path(results_dir) / run_id
    validation = _as_dict(_read_json(run_results / VALIDATION_FILENAME, optional=True))
    threshold_record = _as_dict(_read_json(run_results / THRESHOLD_FILENAME, optional=True))
    threshold = threshold_record or _as_dict(metadata.get("threshold"))

    counts = _as_dict(metadata.get("counts"))
    class_weights = _as_dict(metadata.get("class_weights"))
    per_class = _as_dict(validation.get("per_class"))
    train_counts = _as_dict(counts.get("train"))
    valid_counts = _as_dict(counts.get("valid"))

    evaluation: dict[str, Any] | None = None
    if validation:
        confusion_matrix = _as_list(validation.get("confusion_matrix"))
        evaluation = {
            "split": validation.get("split"),
            "samples": int(validation.get("samples") or 0),
            "accuracy": _percent(validation.get("accuracy")),
            "macro_f1": _percent(validation.get("macro_f1")),
            "accepted": int(validation.get("accepted") or 0),
            "rejected": int(validation.get("rejected") or 0),
            "coverage": _percent(validation.get("coverage")),
            "accepted_accuracy": _percent(validation.get("accepted_accuracy")),
            "metric_scope": validation.get("metric_scope"),
            "rejection_semantics": validation.get("rejection_semantics"),
            "confusion_matrix": confusion_matrix,
            "confusion_matrix_axes": _matrix_labels(
                validation.get("confusion_matrix_axes"), class_names
            ),
            "selective_confusion_matrix": _as_list(
                validation.get("selective_confusion_matrix")
            ),
            "selective_columns": _matrix_labels(
                validation.get("selective_columns"), [*class_names, "rejected"]
            ),
        }

    return {
        "bundle": {
            "run_id": run_id,
            "model": metadata.get("model"),
            "created_at": metadata.get("created_at"),
            "seed": metadata.get("seed"),
            "class_names": class_names,
            "best_stage": metadata.get("best_stage"),
            "best_validation_loss": _percent(metadata.get("best_validation_loss")),
            "stage_validation_losses": _as_dict(metadata.get("stage_validation_losses")),
            "initial_weights": metadata.get("initial_weights"),
            "fine_tuning": metadata.get("fine_tuning"),
            "versions": _as_dict(metadata.get("versions")),
            "platform": metadata.get("platform"),
            "model_sha256": metadata.get("model_sha256"),
            "data_reviewed": metadata.get("data_reviewed"),
            "test_used": metadata.get("test_used"),
            "selection_split": metadata.get("selection_split"),
            "reload_parity": metadata.get("reload_parity"),
        },
        "preprocessing": preprocessing,
        "dataset": {
            "train_total": sum(int(value or 0) for value in train_counts.values()),
            "valid_total": sum(int(value or 0) for value in valid_counts.values()),
            "counts": {"train": train_counts, "valid": valid_counts},
        },
        "threshold": {
            "value": _percent(threshold.get("value")),
            "source": threshold.get("source"),
            "objective": threshold.get("objective"),
            "utility": _percent(threshold.get("utility")),
        },
        "classes": _build_classes(class_names, counts, class_weights, per_class),
        "evaluation": evaluation,
    }
