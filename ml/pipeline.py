"""Deterministic file indexing and Pillow-backed RGB input pipelines."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

from ml.config import MLConfig
from ml.data import IMAGE_EXTENSIONS, SPLITS


@dataclass(frozen=True)
class SplitIndex:
    split: str
    class_names: tuple[str, ...]
    paths: tuple[str, ...]
    labels: tuple[int, ...]

    @property
    def counts(self) -> dict[str, int]:
        return {name: self.labels.count(i) for i, name in enumerate(self.class_names)}

    @property
    def class_weights(self) -> dict[int, float]:
        return {
            i: len(self.labels) / (len(self.class_names) * self.labels.count(i))
            for i in range(len(self.class_names))
        }


def check_labels(class_names) -> tuple[str, ...]:
    names = tuple(class_names)
    if (
        not names
        or any(
            not isinstance(name, str)
            or not name
            or name in (".", "..")
            or "/" in name
            or "\\" in name
            for name in names
        )
        or len(set(names)) != len(names)
    ):
        raise ValueError("class_names must contain unique, nonempty directory names")
    return names


def index_split(root: Path, split: str, class_names: tuple[str, ...] | None = None) -> SplitIndex:
    """Touch only the requested split; supplied labels retain their serialized order."""
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")
    directory = Path(root) / split
    if not directory.is_dir():
        raise ValueError(f"Missing split directory: {directory}")
    discovered = tuple(sorted(p.name for p in directory.iterdir() if p.is_dir()))
    names = check_labels(discovered if class_names is None else class_names)
    if set(discovered) != set(names):
        raise ValueError(f"Class mismatch in {split}: expected {names}, found {discovered}")
    paths, labels = [], []
    for label, name in enumerate(names):
        images = sorted(
            p
            for p in (directory / name).rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not images:
            raise ValueError(f"Class directory contains no supported images: {directory / name}")
        paths.extend(str(p.resolve()) for p in images)
        labels.extend([label] * len(images))
    return SplitIndex(split, names, tuple(paths), tuple(labels))


def decode_rgb(path, image_size: tuple[int, int]) -> np.ndarray:
    """First animation frame, EXIF transpose, RGB, Pillow bilinear resize; no scaling."""
    if hasattr(path, "item"):
        path = path.item()
    if isinstance(path, bytes):
        path = path.decode("utf-8")
    with Image.open(path) as image:
        image.seek(0)
        image = ImageOps.exif_transpose(image).convert("RGB")
        image = image.resize((image_size[1], image_size[0]), Image.Resampling.BILINEAR)
        return np.asarray(image, dtype=np.float32)


def make_dataset(index: SplitIndex, config: MLConfig, *, training: bool = False):
    if training and index.split != "train":
        raise ValueError("Only the train split may be shuffled for fitting")
    dataset = tf.data.Dataset.from_tensor_slices(
        (list(index.paths), np.asarray(index.labels, dtype=np.int32))
    )
    if training:
        dataset = dataset.shuffle(len(index.paths), seed=config.seed, reshuffle_each_iteration=True)

    def decode(path, label):
        image = tf.numpy_function(lambda p: decode_rgb(p, config.image_size), [path], tf.float32)
        image.set_shape((*config.image_size, 3))
        return image, label

    options = tf.data.Options()
    options.experimental_deterministic = True
    # A bounded worker pool also makes small CPU-only runs reproducible and inexpensive.
    options.threading.private_threadpool_size = 1
    options.threading.max_intra_op_parallelism = 1
    return (
        dataset.with_options(options)
        .map(decode, num_parallel_calls=1, deterministic=True)
        .batch(config.batch_size, drop_remainder=False)
        .prefetch(1)
    )


def seed_everything(seed: int) -> None:
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()


def write_json(path: Path, value) -> None:
    """Exclusive writes prevent accidental replacement of published run artifacts."""
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def preprocessing_metadata(config: MLConfig) -> dict:
    return {
        "image_size": list(config.image_size),
        "color_mode": "RGB",
        "dtype": "float32",
        "input_range": [0, 255],
        "exif_transpose": True,
        "animation_frame": 0,
        "resize": "Pillow bilinear",
        "resize_embedded": False,
        "rescaling_embedded": True,
        "augmentation": "embedded; training only",
        "rescaling": "x / 255" if config.model == "custom" else "x / 127.5 - 1",
    }
