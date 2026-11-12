import json

import numpy as np
import pytest
import yaml
from PIL import Image
from tensorflow import keras

from ml.config import DEFAULT_CONFIG_PATH
from ml.evaluate import classification_report, evaluate_artifact, main, select_threshold


def test_validation_utility_threshold_and_tie_break():
    probabilities = np.array([[0.9, 0.1], [0.45, 0.55], [0.6, 0.4]])
    labels = np.array([0, 0, 1])
    result = select_threshold(labels, probabilities, split="valid")
    assert 0.6 < result["value"] < 0.9
    assert result["utility"] == 1 / 3
    assert result["source"] == "valid"
    tied = select_threshold(np.array([0, 1]), [[0.8, 0.2], [0.8, 0.2]], split="valid")
    assert tied["value"] == 0
    all_wrong = select_threshold(np.array([1]), [[0.8, 0.2]], split="valid")
    assert all_wrong["value"] > 0.8 and all_wrong["utility"] == 0


@pytest.mark.parametrize("split", ["test", "train", "validation"])
def test_never_select_threshold_on_other_splits(split):
    with pytest.raises(ValueError, match="only on validation"):
        select_threshold(np.array([0]), [[0.9, 0.1]], split=split)


def test_unknown_class_is_not_rejection():
    report = classification_report(
        np.array([0, 1, 1]),
        [[0.9, 0.1], [0.2, 0.8], [0.6, 0.4]],
        ["unknown", "snake"],
        0.7,
    )
    assert report["confusion_matrix"] == [[1, 0], [1, 1]]
    assert report["selective_confusion_matrix"] == [[1, 0, 0], [0, 1, 1]]
    assert report["selective_columns"] == [
        {"class_name": "unknown"},
        {"class_name": "snake"},
        {"status": "rejected"},
    ]
    assert report["accepted_accuracy"] == 1 and report["rejected"] == 1
    assert report["per_class"]["snake"]["recall"] == 0.5
    rejected = classification_report(np.array([0]), [[0.6, 0.4]], ["a", "b"], 0.9)
    assert rejected["accepted_accuracy"] is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"split": "test"},
        {"split": "valid", "final_test": True},
        {"split": "test", "final_test": True, "select": True},
        {"split": "train"},
    ],
)
def test_final_test_gates_before_artifact_or_image_access(tmp_path, kwargs):
    with pytest.raises(ValueError):
        evaluate_artifact(tmp_path / "missing", **kwargs)


def test_evaluate_cli_rejects_test_tuning(tmp_path, capsys):
    with pytest.raises(SystemExit) as error:
        main(
            ["--model-dir", str(tmp_path), "--split", "test", "--final-test", "--select-threshold"]
        )
    assert error.value.code == 1
    assert "only on validation" in capsys.readouterr().err


@pytest.mark.parametrize("probabilities", [[[float("nan"), 0]], [[0.2, 0.2]], [[-1, 2]]])
def test_invalid_probabilities_fail(probabilities):
    with pytest.raises(ValueError, match="normalized"):
        select_threshold(np.array([0]), probabilities, split="valid")


def test_artifact_label_order_and_validation_reselection_is_report_only(tmp_path):
    # Deliberately nonalphabetic labels: evaluation must follow the model, not disk order.
    names = ["zeta", "alpha"]
    data = tmp_path / "data"
    for name, count in (("alpha", 1), ("zeta", 2)):
        directory = data / "valid" / name
        directory.mkdir(parents=True)
        for i in range(count):
            Image.new("RGB", (8, 8), "red").save(directory / f"{i}.png")
    config = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text())
    config.update(dataset_path=str(data), image_size=[8, 8])
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config))
    (tmp_path / "class_names.json").write_text(json.dumps(names))
    metadata = {
        "run_id": "reversed",
        "class_names": names,
        "results_dir": str(tmp_path),
        "threshold": {"value": 0.99, "source": "config"},
    }
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    inputs = keras.Input((8, 8, 3))
    pooled = keras.layers.GlobalAveragePooling2D()(inputs)
    outputs = keras.layers.Dense(
        2,
        activation="softmax",
        kernel_initializer="zeros",
        bias_initializer=keras.initializers.Constant([5, 0]),
    )(pooled)
    keras.Model(inputs, outputs).save(tmp_path / "model.keras")
    report = evaluate_artifact(tmp_path, select=True)
    assert report["class_names"] == names
    assert report["confusion_matrix"] == [[2, 0], [1, 0]]
    assert report["threshold_policy"]["source"] == "valid"
    assert report["threshold_selection_report_only"] is True
    assert json.loads((tmp_path / "metadata.json").read_text()) == metadata
