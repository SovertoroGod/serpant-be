from dataclasses import replace

import numpy as np
import pytest
import tensorflow as tf
from tensorflow import keras

from ml.config import load_config
from ml.model import build_model, enable_fine_tuning
from ml.pipeline import seed_everything


def test_custom_preprocessing_augmentation_and_reload(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Custom model must never construct pretrained applications")

    monkeypatch.setattr(keras.applications, "MobileNetV2", forbidden)
    config = replace(load_config(), model="custom", image_size=(16, 16))
    seed_everything(config.seed)
    model = build_model(config, 2)
    rng = np.random.default_rng(7)
    pixels = rng.uniform(0, 255, (3, 16, 16, 3)).astype(np.float32)
    augmentation = model.get_layer("augmentation")
    np.testing.assert_array_equal(augmentation(pixels, training=False), pixels)
    assert not np.allclose(augmentation(pixels, training=True), pixels)
    np.testing.assert_allclose(model.get_layer("rescaling")([0.0, 255.0]), [0, 1])
    assert augmentation.layers[0].factor == (-20 / 360, 20 / 360)
    expected = model(pixels, training=False).numpy()
    seed_everything(config.seed)
    twin = build_model(config, 2)
    np.testing.assert_array_equal(twin(pixels, training=False), expected)
    path = tmp_path / "model.keras"
    model.save(path)
    restored = keras.models.load_model(path)
    np.testing.assert_allclose(restored(pixels, training=False), expected, atol=1e-6)
    np.testing.assert_array_equal(
        restored.get_layer("augmentation")(pixels, training=False), pixels
    )
    assert not np.allclose(restored.get_layer("augmentation")(pixels, training=True), pixels)


def test_mobilenet_offline_head_and_selected_fine_tuning(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Offline MobileNet must not download weights")

    monkeypatch.setattr(keras.utils, "get_file", forbidden)
    config = replace(load_config(), model="mobilenetv2", image_size=(32, 32))
    seed_everything(config.seed)
    model = build_model(config, 2, weights=None)
    base = model.get_layer("mobilenetv2_backbone")
    assert not base.trainable and not base.trainable_weights
    np.testing.assert_allclose(model.get_layer("rescaling")([0.0, 127.5, 255.0]), [-1, 0, 1])
    pixels = np.random.default_rng(3).uniform(0, 255, (2, 32, 32, 3)).astype(np.float32)
    bn = [layer for layer in base.layers if isinstance(layer, keras.layers.BatchNormalization)]
    before = [[v.numpy().copy() for v in layer.weights] for layer in bn]
    model.train_on_batch(pixels, np.array([0, 1]))
    selected = enable_fine_tuning(model, 3, 1e-5)
    assert len(selected) == 3
    assert all(not layer.trainable for layer in bn)
    assert [layer.name for layer in base.layers if layer.trainable] == selected
    model.train_on_batch(pixels, np.array([0, 1]))
    for layer, values in zip(bn, before, strict=True):
        for variable, value in zip(layer.weights, values, strict=True):
            np.testing.assert_array_equal(variable, value)
    model.save(tmp_path / "mobile.keras")
    restored = keras.models.load_model(tmp_path / "mobile.keras", compile=False)
    np.testing.assert_allclose(restored(pixels), model(pixels), atol=1e-6)
    assert all(
        not layer.trainable
        for layer in restored.get_layer("mobilenetv2_backbone").layers
        if isinstance(layer, keras.layers.BatchNormalization)
    )
    with pytest.raises(ValueError, match="between"):
        enable_fine_tuning(model, 1000, 1e-5)
    with pytest.raises(ValueError, match="requires MobileNetV2"):
        enable_fine_tuning(build_model(replace(config, model="custom"), 2), 1, 1e-5)
    tf.keras.backend.clear_session()
