import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from PIL import Image

from ml.config import DEFAULT_CONFIG_PATH
from ml.data import SPLITS, validate_dataset


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "dataset"
    for split in SPLITS:
        for class_name in ("alpha", "beta"):
            directory = root / split / class_name
            directory.mkdir(parents=True)
            Image.new("RGB", (8, 8), "green").save(directory / "sample.jpg")
            (directory / "ignored.txt").write_text("not an image", encoding="utf-8")
        Image.new("RGB", (8, 8), "blue").save(root / split / "beta" / "extra.PNG")
    return root


@pytest.fixture
def run_cli(tmp_path, dataset):
    config = tmp_path / "configuration" / "config.yaml"
    config.parent.mkdir()
    data = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    data["dataset_path"] = "../dataset"
    config.write_text(yaml.safe_dump(data), encoding="utf-8")
    root = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(root), env.get("PYTHONPATH"))))
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    def run(*args):
        return subprocess.run(
            [sys.executable, "-m", "ml.data", "--config", "configuration/config.yaml", *args],
            cwd=tmp_path,
            env=env,
            text=True,
            capture_output=True,
            timeout=15,
            check=False,
        )

    return run


@pytest.mark.parametrize("verify_images", [False, True])
def test_counts_two_classes_without_modifying_images(dataset, verify_images):
    before = {path: path.read_bytes() for path in dataset.rglob("*") if path.is_file()}
    counts = validate_dataset(dataset, verify_images=verify_images)
    assert counts == {split: {"alpha": 1, "beta": 2} for split in SPLITS}
    after = {path: path.read_bytes() for path in dataset.rglob("*") if path.is_file()}
    assert after == before


def test_counts_supported_images_in_nested_directories(dataset):
    nested = dataset / "train" / "alpha" / "nested"
    nested.mkdir()
    for extension in ("jpeg", "jfif", "bmp", "gif", "tif", "tiff", "webp"):
        Image.new("RGB", (8, 8), "red").save(nested / f"image.{extension}")
    assert validate_dataset(dataset, verify_images=True)["train"]["alpha"] == 8


@pytest.mark.parametrize("split", SPLITS)
def test_rejects_missing_split(dataset, split):
    (dataset / split).rename(dataset / f"old-{split}")
    with pytest.raises(ValueError, match=f"Missing split directory: .*{split}"):
        validate_dataset(dataset)


@pytest.mark.parametrize("split", ["valid", "test"])
def test_rejects_class_mismatch(dataset, split):
    (dataset / split / "beta").rename(dataset / split / "gamma")
    with pytest.raises(ValueError, match=f"Class mismatch in {split}.*beta.*gamma"):
        validate_dataset(dataset)


def test_rejects_extra_class(dataset):
    (dataset / "valid" / "extra").mkdir()
    with pytest.raises(ValueError, match="Class mismatch in valid.*extra"):
        validate_dataset(dataset)


def test_rejects_empty_dataset(tmp_path):
    for split in SPLITS:
        (tmp_path / split).mkdir()
    with pytest.raises(ValueError, match="no class directories"):
        validate_dataset(tmp_path)


def test_rejects_empty_root(tmp_path):
    with pytest.raises(ValueError, match="Missing split directory"):
        validate_dataset(tmp_path)


@pytest.mark.parametrize("split", SPLITS)
def test_rejects_classes_without_images(dataset, split):
    (dataset / split / "alpha" / "sample.jpg").unlink()
    with pytest.raises(ValueError, match="contains no supported images"):
        validate_dataset(dataset)


@pytest.mark.parametrize("is_file", [False, True])
def test_rejects_invalid_dataset_path(tmp_path, is_file):
    path = tmp_path / "not-a-directory"
    if is_file:
        path.write_text("file", encoding="utf-8")
    with pytest.raises(ValueError, match="Dataset directory does not exist"):
        validate_dataset(path)


def test_corrupt_images_are_counted_unless_verification_is_requested(dataset):
    bad_paths = [
        dataset / "train" / "alpha" / "broken.JPG",
        dataset / "test" / "beta" / "empty.png",
    ]
    for path in bad_paths:
        path.write_bytes(b"not an image")
    counts = validate_dataset(dataset)
    assert counts["train"]["alpha"] == 2
    assert counts["test"]["beta"] == 3
    with pytest.raises(ValueError, match="Invalid images") as error:
        validate_dataset(dataset, verify_images=True)
    for path in bad_paths:
        assert str(path) in str(error.value)
        assert path.read_bytes() == b"not an image"


def test_verification_decodes_pixels_to_detect_truncated_jpeg(dataset):
    path = dataset / "train" / "alpha" / "truncated.jpg"
    Image.new("RGB", (64, 64), "red").save(path)
    path.write_bytes(path.read_bytes()[:-16])
    with pytest.raises(ValueError, match="truncated.jpg"):
        validate_dataset(dataset, verify_images=True)


@pytest.mark.parametrize("verify_images", [False, True])
def test_cli_emits_json_from_an_unrelated_working_directory(run_cli, verify_images):
    result = run_cli(*(["--verify-images"] if verify_images else []))
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert json.loads(result.stdout) == {split: {"alpha": 1, "beta": 2} for split in SPLITS}


def test_cli_reports_corrupt_images_and_exits_nonzero(run_cli, dataset):
    path = dataset / "valid" / "alpha" / "broken.jpg"
    path.write_bytes(b"broken")
    unverified = run_cli()
    assert unverified.returncode == 0
    assert json.loads(unverified.stdout)["valid"]["alpha"] == 2
    verified = run_cli("--verify-images")
    assert verified.returncode == 1
    assert verified.stdout == ""
    assert "Invalid images" in verified.stderr
    assert str(path) in verified.stderr
    assert "Traceback" not in verified.stderr
    assert path.read_bytes() == b"broken"


def test_cli_reports_bad_config(run_cli, tmp_path):
    (tmp_path / "configuration" / "config.yaml").write_text("[]", encoding="utf-8")
    result = run_cli()
    assert result.returncode == 1
    assert result.stdout == ""
    assert "config must be a mapping" in result.stderr
    assert "Traceback" not in result.stderr


def test_cli_reports_split_mismatch(run_cli, dataset):
    (dataset / "test" / "beta").rename(dataset / "test" / "gamma")
    result = run_cli()
    assert result.returncode == 1
    assert result.stdout == ""
    assert "Class mismatch in test" in result.stderr


def test_cli_help(run_cli):
    result = run_cli("--help")
    assert result.returncode == 0
    assert "--config" in result.stdout
    assert "--verify-images" in result.stdout


def test_cli_rejects_unknown_arguments(run_cli):
    result = run_cli("--unknown-option")
    assert result.returncode == 2
    assert "unrecognized arguments" in result.stderr
