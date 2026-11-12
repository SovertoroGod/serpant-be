"""Serializable classifiers accepting resized RGB float pixels in [0, 255]."""

import math

import tensorflow as tf
from tensorflow import keras

from ml.config import MLConfig


def compile_model(model: keras.Model, learning_rate: float) -> None:
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )


def build_model(config: MLConfig, num_classes: int, *, weights: str | None = "imagenet"):
    if num_classes < 2:
        raise ValueError("Classification requires at least two classes")
    if config.model not in ("custom", "mobilenetv2"):
        raise ValueError("Unsupported model")
    if config.model == "mobilenetv2" and min(config.image_size) < 32:
        raise ValueError("MobileNetV2 requires image dimensions >= 32")
    aug = config.augmentation
    layers = [keras.layers.RandomRotation(aug.rotation_range / 360, seed=config.seed)]
    layers.append(
        keras.layers.RandomTranslation(
            height_factor=aug.height_shift_range,
            width_factor=aug.width_shift_range,
            seed=config.seed + 1,
        )
    )
    if aug.horizontal_flip:
        layers.append(keras.layers.RandomFlip("horizontal", seed=config.seed + 2))
    inputs = keras.Input(shape=(*config.image_size, 3), dtype=tf.float32, name="rgb_pixels")
    x = keras.Sequential(layers, name="augmentation")(inputs)
    if config.model == "custom":
        x = keras.layers.Rescaling(1 / 255, name="rescaling")(x)
        for filters in (16, 32, 64):
            x = keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
            x = keras.layers.MaxPooling2D(padding="same")(x)
        x = keras.layers.GlobalAveragePooling2D()(x)
    else:
        x = keras.layers.Rescaling(1 / 127.5, offset=-1, name="rescaling")(x)
        # No application construction or network access on the custom path.
        backbone = keras.applications.MobileNetV2(
            include_top=False,
            weights=weights,
            input_shape=(*config.image_size, 3),
            name="mobilenetv2_backbone",
        )
        backbone.trainable = False
        # Keep BatchNorm moving statistics fixed even after selected layers are unfrozen.
        x = backbone(x, training=False)
        x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(0.2, seed=config.seed + 3)(x)
    outputs = keras.layers.Dense(num_classes, activation="softmax", name="probabilities")(x)
    model = keras.Model(inputs, outputs, name=f"serpent_snap_{config.model}")
    compile_model(model, config.learning_rate)
    return model


def enable_fine_tuning(model: keras.Model, layers: int, learning_rate: float) -> list[str]:
    """Unfreeze exactly the last N weighted non-BN backbone layers, then recompile."""
    try:
        backbone = model.get_layer("mobilenetv2_backbone")
    except ValueError as exc:
        raise ValueError("Fine-tuning requires MobileNetV2") from exc
    eligible = [
        layer
        for layer in backbone.layers
        if layer.weights and not isinstance(layer, keras.layers.BatchNormalization)
    ]
    if not 1 <= layers <= len(eligible):
        raise ValueError(f"fine-tune layers must be between 1 and {len(eligible)}")
    selected = eligible[-layers:]
    backbone.trainable = True
    for layer in backbone.layers:
        layer.trainable = layer in selected
    compile_model(model, learning_rate)
    return [layer.name for layer in selected]
