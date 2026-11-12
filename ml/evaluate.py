"""Validation-only threshold selection and explicitly gated final-test reporting."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from tensorflow import keras

from ml.config import load_config
from ml.pipeline import check_labels, index_split, make_dataset, write_json

THRESHOLD_OBJECTIVE = (
    "maximize (accepted correct - accepted incorrect) / all samples; "
    "rejection utility 0; ties choose lowest threshold (maximum coverage); validation only"
)


def _arrays(labels, probabilities):
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if (
        probabilities.ndim != 2
        or len(probabilities) == 0
        or probabilities.shape[1] < 2
        or labels.shape != (len(probabilities),)
        or not np.issubdtype(labels.dtype, np.integer)
        or np.any(labels < 0)
        or np.any(labels >= probabilities.shape[1])
        or not np.all(np.isfinite(probabilities))
        or np.any(probabilities < 0)
        or np.any(probabilities > 1)
        or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5)
    ):
        raise ValueError("Expected nonempty aligned integer labels and normalized probabilities")
    return labels, probabilities


def select_threshold(labels, probabilities, *, split: str) -> dict:
    if split != "valid":
        raise ValueError("Threshold selection is allowed only on validation, never test")
    labels, probabilities = _arrays(labels, probabilities)
    confidence = probabilities.max(axis=1)
    reward = np.where(probabilities.argmax(axis=1) == labels, 1, -1)
    order = np.argsort(confidence, kind="stable")
    unique, starts = np.unique(confidence[order], return_index=True)
    group_rewards = np.add.reduceat(reward[order], starts)
    # Scan every acceptance set in O(N log N), rejecting equal-confidence groups together.
    # A confidence of exactly 1 cannot be rejected by a threshold restricted to [0,1].
    threshold = 0.0
    score = running = int(reward.sum())
    for value, removed_reward in zip(unique, group_rewards, strict=True):
        if value == 1:
            break
        running -= int(removed_reward)
        if running > score:
            threshold, score = float(np.nextafter(value, np.inf)), running
    return {
        "value": threshold,
        "source": "valid",
        "objective": THRESHOLD_OBJECTIVE,
        "utility": score / len(labels),
    }


def classification_report(labels, probabilities, class_names, threshold: float) -> dict:
    labels, probabilities = _arrays(labels, probabilities)
    names = check_labels(class_names)
    if (
        len(names) != probabilities.shape[1]
        or not np.isfinite(threshold)
        or not 0 <= threshold <= 1
    ):
        raise ValueError("Invalid class names or confidence threshold")
    predicted = probabilities.argmax(axis=1)
    accepted = probabilities.max(axis=1) >= threshold
    n = len(names)
    matrix = np.zeros((n, n), dtype=int)
    np.add.at(matrix, (labels, predicted), 1)
    selective = np.zeros((n, n + 1), dtype=int)
    np.add.at(selective, (labels, np.where(accepted, predicted, n)), 1)
    per_class = {}
    for i, name in enumerate(names):
        tp, support, predicted_count = (
            int(matrix[i, i]),
            int(matrix[i].sum()),
            int(matrix[:, i].sum()),
        )
        precision = tp / predicted_count if predicted_count else 0.0
        recall = tp / support if support else 0.0
        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "support": support,
            "rejected": int(selective[i, n]),
        }
    count = int(accepted.sum())
    return {
        "class_names": list(names),
        "samples": len(labels),
        "threshold": threshold,
        "accuracy": float(np.mean(labels == predicted)),
        "per_class": per_class,
        "macro_f1": float(np.mean([row["f1"] for row in per_class.values()])),
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_axes": "rows=true, columns=predicted",
        "selective_confusion_matrix": selective.tolist(),
        "selective_columns": [{"class_name": name} for name in names] + [{"status": "rejected"}],
        "accepted": count,
        "rejected": len(labels) - count,
        "coverage": count / len(labels),
        "accepted_accuracy": float(np.mean(labels[accepted] == predicted[accepted]))
        if count
        else None,
        "metric_scope": "per-class metrics and accuracy use argmax predictions before rejection",
        "rejection_semantics": "low confidence; not an unknown class or unknown-species evidence",
    }


def predict_dataset(model, dataset):
    labels, probabilities = [], []
    for images, batch_labels in dataset:
        labels.extend(batch_labels.numpy().tolist())
        probabilities.append(np.asarray(model(images, training=False)))
    if not probabilities:
        raise ValueError("Cannot evaluate an empty dataset")
    return np.asarray(labels, dtype=np.int32), np.concatenate(probabilities)


def evaluate_artifact(
    model_dir: Path,
    *,
    split: str = "valid",
    final_test: bool = False,
    select: bool = False,
    dataset_path: Path | None = None,
    output: Path | None = None,
) -> dict:
    if split not in ("valid", "test"):
        raise ValueError("Evaluation supports only valid and test")
    if (split == "test") != final_test:
        raise ValueError("Test evaluation requires --split test --final-test together")
    if select and split != "valid":
        raise ValueError("Threshold selection is allowed only on validation, never test")
    model_dir = Path(model_dir)
    metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    names = check_labels(json.loads((model_dir / "class_names.json").read_text(encoding="utf-8")))
    if list(names) != metadata["class_names"]:
        raise ValueError("Artifact label metadata does not agree")
    destination = output or Path(metadata["results_dir"]) / (
        "final_test.json" if final_test else "standalone_validation.json"
    )
    if Path(destination).exists():
        raise FileExistsError(f"Evaluation report already exists: {destination}")
    config = load_config(model_dir / "config.yaml")
    if dataset_path is not None:
        config = replace(config, dataset_path=Path(dataset_path).resolve())
    index = index_split(config.dataset_path, split, names)
    model = keras.models.load_model(model_dir / "model.keras", compile=False)
    labels, probabilities = predict_dataset(model, make_dataset(index, config))
    threshold = (
        select_threshold(labels, probabilities, split=split) if select else metadata["threshold"]
    )
    report = classification_report(labels, probabilities, names, threshold["value"])
    report.update(split=split, threshold_policy=threshold, run_id=metadata["run_id"])
    # A validation re-selection is report-only: never mutates the published model policy.
    report["threshold_selection_report_only"] = select
    write_json(destination, report)
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--dataset-path", type=Path)
    parser.add_argument("--split", choices=("valid", "test"), default="valid")
    parser.add_argument("--final-test", action="store_true")
    parser.add_argument("--select-threshold", action="store_true", help="Validation report only")
    parser.add_argument(
        "--output", type=Path, help="New JSON file; existing files are never overwritten"
    )
    args = parser.parse_args(argv)
    try:
        report = evaluate_artifact(
            args.model_dir,
            split=args.split,
            final_test=args.final_test,
            select=args.select_threshold,
            dataset_path=args.dataset_path,
            output=args.output,
        )
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"error: {exc}\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
