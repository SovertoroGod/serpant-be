import json
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image
from tensorflow import keras

from ml.config import load_config
from ml.evaluate import evaluate_artifact
from ml.export import export_run
from ml.train import callbacks, main, train


@pytest.fixture
def tiny_config(tmp_path):
    config = replace(
        load_config(),
        model="custom",
        dataset_path=tmp_path / "data",
        models_dir=tmp_path / "models",
        runs_dir=tmp_path / "runs",
        results_dir=tmp_path / "results",
        image_size=(16, 16),
        epochs=1,
        batch_size=3,
    )
    for split in ("train", "valid", "test"):
        for name, color in (("zeta", "red"), ("alpha", "green")):
            directory = config.dataset_path / split / name
            directory.mkdir(parents=True)
            for i in range(2 if name == "zeta" else 3):
                path = directory / f"{i}.png"
                if split == "test":
                    path.write_bytes(b"Do not read test pixels during fitting")
                else:
                    Image.new("RGB", (16, 16), color).save(path)
    return config


def test_train_export_reload_and_final_test_are_separate(tiny_config, monkeypatch):
    original_open = Image.open
    opened = []

    def guarded_open(path, *args, **kwargs):
        assert "/test/" not in str(path), "Fitting must not open test images"
        opened.append(str(path))
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Image, "open", guarded_open)
    artifact = train(
        tiny_config,
        data_reviewed=True,
        run_id="smoke",
        tune_threshold=True,
        weights=None,
        verbose=0,
    )
    assert opened and artifact == tiny_config.models_dir / "smoke"
    run_dir = tiny_config.runs_dir / "smoke"
    metadata = json.loads((artifact / "metadata.json").read_text())
    assert metadata["class_names"] == ["alpha", "zeta"]
    assert metadata["test_used"] is False and metadata["threshold"]["source"] == "valid"
    assert metadata["reload_parity"]["verified"]
    assert metadata["preprocessing"]["input_range"] == [0, 255]
    assert set(json.loads((run_dir / "manifest.json").read_text())) == {"train", "valid"}
    for filename in ("best.keras", "head.best.keras", "head.csv", "histories.json", "config.yaml"):
        assert (run_dir / filename).is_file()
    report = json.loads((tiny_config.results_dir / "smoke" / "validation.json").read_text())
    assert report["samples"] == 5
    assert not (tiny_config.results_dir / "smoke" / "final_test.json").exists()
    pixels = np.zeros((2, 16, 16, 3), dtype=np.float32)
    np.testing.assert_allclose(
        keras.models.load_model(artifact / "model.keras", compile=False)(pixels),
        keras.models.load_model(run_dir / "best.keras", compile=False)(pixels),
        atol=1e-6,
    )
    before = (artifact / "model.keras").read_bytes()
    with pytest.raises(FileExistsError):
        train(tiny_config, data_reviewed=True, run_id="smoke", verbose=0)
    with pytest.raises(FileExistsError):
        export_run(run_dir)
    assert (artifact / "model.keras").read_bytes() == before
    monkeypatch.setattr(Image, "open", original_open)
    for path in (tiny_config.dataset_path / "test").rglob("*.png"):
        Image.new("RGB", (16, 16), "blue").save(path)
    import ml.evaluate as evaluation

    def no_tuning(*args, **kwargs):
        pytest.fail("Final test must use frozen metadata policy, not select a threshold")

    monkeypatch.setattr(evaluation, "select_threshold", no_tuning)
    final = evaluate_artifact(artifact, split="test", final_test=True)
    assert final["threshold_policy"] == metadata["threshold"]
    assert final["samples"] == 5 and final["split"] == "test"
    monkeypatch.setattr(Image, "open", guarded_open)
    with pytest.raises(FileExistsError):
        evaluate_artifact(artifact, split="test", final_test=True)


def test_acknowledgement_required_before_reading_data(tmp_path, capsys):
    with pytest.raises(SystemExit) as error:
        main(["--config", str(tmp_path / "missing.yaml")])
    assert error.value.code == 2
    assert "--data-reviewed" in capsys.readouterr().err
    with pytest.raises(ValueError, match="acknowledgement"):
        train(load_config())


def test_callbacks_and_argument_validation(tiny_config):
    configured = callbacks(tiny_config.runs_dir, "head", 5)
    assert isinstance(configured[0], keras.callbacks.ModelCheckpoint)
    assert configured[0].monitor == "val_loss" and configured[0].save_best_only
    assert isinstance(configured[1], keras.callbacks.EarlyStopping)
    assert configured[1].restore_best_weights
    assert isinstance(configured[2], keras.callbacks.ReduceLROnPlateau)
    with pytest.raises(ValueError, match="requires MobileNetV2"):
        train(tiny_config, data_reviewed=True, fine_tune_epochs=1)
    with pytest.raises(ValueError, match="run-id"):
        train(tiny_config, data_reviewed=True, run_id="../escape")
    with pytest.raises(ValueError, match="Invalid fine-tune"):
        train(tiny_config, data_reviewed=True, fine_tune_lr=float("nan"))


def test_offline_two_stage_training_selects_global_best(tiny_config):
    config = replace(tiny_config, model="mobilenetv2", image_size=(32, 32))
    artifact = train(
        config,
        data_reviewed=True,
        run_id="mobile-smoke",
        fine_tune_epochs=1,
        fine_tune_layers=2,
        fine_tune_lr=1e-5,
        weights=None,
        verbose=0,
    )
    metadata = json.loads((artifact / "metadata.json").read_text())
    assert len(metadata["fine_tuning"]["selected_layers"]) == 2
    assert metadata["initial_weights"] is None
    assert metadata["threshold"]["source"] == "config"
    losses = metadata["stage_validation_losses"]
    assert set(losses) == {"head", "fine_tune"}
    assert metadata["best_validation_loss"] == min(losses.values())
    run_dir = config.runs_dir / "mobile-smoke"
    assert (run_dir / "best.keras").read_bytes() == (
        run_dir / f"{metadata['best_stage']}.best.keras"
    ).read_bytes()
    assert set(json.loads((run_dir / "histories.json").read_text())) == {"head", "fine_tune"}


def test_repeated_seeded_training_matches(tiny_config):
    first = train(tiny_config, data_reviewed=True, run_id="first", weights=None, verbose=0)
    second = train(tiny_config, data_reviewed=True, run_id="second", weights=None, verbose=0)
    pixels = np.random.default_rng(19).uniform(0, 255, (2, 16, 16, 3)).astype(np.float32)
    np.testing.assert_array_equal(
        keras.models.load_model(first / "model.keras", compile=False)(pixels),
        keras.models.load_model(second / "model.keras", compile=False)(pixels),
    )
    assert json.loads((tiny_config.runs_dir / "first" / "histories.json").read_text()) == (
        json.loads((tiny_config.runs_dir / "second" / "histories.json").read_text())
    )
