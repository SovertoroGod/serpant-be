from dataclasses import replace

import numpy as np
import pytest
from PIL import Image, ImageOps

from ml.config import load_config
from ml.data import IMAGE_EXTENSIONS
from ml.pipeline import decode_rgb, index_split, make_dataset, seed_everything


@pytest.fixture
def indexed_data(tmp_path):
    config = replace(load_config(), dataset_path=tmp_path, image_size=(8, 10), batch_size=3)
    for split in ("train", "valid"):
        for name, count in (("zeta", 2), ("alpha", 3)):
            directory = tmp_path / split / name
            directory.mkdir(parents=True)
            for i in reversed(range(count)):
                Image.new("RGB", (12, 9), (i * 60, 20, 220)).save(directory / f"{i}.PNG")
            (directory / "ignored.txt").write_text("ignored", encoding="utf-8")
    return config


def test_stable_labels_paths_and_class_weights(indexed_data):
    index = index_split(indexed_data.dataset_path, "train")
    assert index.class_names == ("alpha", "zeta")
    assert index.labels == (0, 0, 0, 1, 1)
    assert list(index.paths) == sorted(index.paths)
    assert index.class_weights == {0: 5 / 6, 1: 5 / 4}
    reversed_index = index_split(indexed_data.dataset_path, "valid", ("zeta", "alpha"))
    assert reversed_index.labels == (0, 0, 1, 1, 1)
    assert "/zeta/" in reversed_index.paths[0]
    with pytest.raises(ValueError, match="Class mismatch"):
        index_split(indexed_data.dataset_path, "valid", ("alpha", "other"))


def test_remainder_deterministic_validation_and_seeded_training(indexed_data):
    valid = index_split(indexed_data.dataset_path, "valid")
    dataset = make_dataset(valid, indexed_data)
    first, second = list(dataset.as_numpy_iterator()), list(dataset.as_numpy_iterator())
    assert [len(y) for _, y in first] == [3, 2]
    for (x1, y1), (x2, y2) in zip(first, second, strict=True):
        np.testing.assert_array_equal(x1, x2)
        np.testing.assert_array_equal(y1, y2)
        assert x1.shape[1:] == (8, 10, 3) and x1.dtype == np.float32
        assert x1.max() > 1 and x1.min() >= 0 and x1.max() <= 255
    train = index_split(indexed_data.dataset_path, "train")

    def epochs():
        seed_everything(indexed_data.seed)
        ds = make_dataset(train, indexed_data, training=True)
        return [
            np.concatenate([x[:, 0, 0, 0] for x, _ in ds.as_numpy_iterator()]) for _ in range(2)
        ]

    a, b = epochs(), epochs()
    for left, right in zip(a, b, strict=True):
        np.testing.assert_array_equal(left, right)
        assert len(left) == 5
    assert not np.array_equal(a[0], a[1])
    with pytest.raises(ValueError, match="Only the train"):
        make_dataset(valid, indexed_data, training=True)


@pytest.mark.parametrize("extension", sorted(IMAGE_EXTENSIONS))
def test_pillow_decodes_every_supported_extension(tmp_path, extension):
    path = tmp_path / f"sample{extension}"
    Image.new("RGB", (8, 4), (80, 140, 210)).save(path)
    pixels = decode_rgb(str(path), (5, 7))
    assert pixels.shape == (5, 7, 3) and pixels.dtype == np.float32
    assert pixels.max() > 1


def test_exif_rgb_conversion_and_animation_first_frame(tmp_path):
    path = tmp_path / "oriented.jpg"
    image = Image.fromarray(np.arange(6 * 4 * 3, dtype=np.uint8).reshape(6, 4, 3))
    exif = image.getexif()
    exif[274] = 6
    image.save(path, exif=exif)
    with Image.open(path) as original:
        expected = np.asarray(ImageOps.exif_transpose(original).convert("RGB"), dtype=np.float32)
    np.testing.assert_array_equal(decode_rgb(str(path), (4, 6)), expected)
    for mode in ("L", "RGBA", "P"):
        path = tmp_path / f"{mode}.png"
        Image.new(mode, (4, 4)).save(path)
        assert decode_rgb(str(path), (4, 4)).shape == (4, 4, 3)
    gif = tmp_path / "animated.gif"
    Image.new("RGB", (4, 4), "red").save(
        gif, save_all=True, append_images=[Image.new("RGB", (4, 4), "blue")]
    )
    np.testing.assert_array_equal(decode_rgb(str(gif), (4, 4))[0, 0], [255, 0, 0])
