import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageEnhance, ImageOps

from ml.audit import audit_dataset, main
from ml.data import SPLITS


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "dataset"
    rng = np.random.default_rng(12)
    for split in SPLITS:
        for label in ("alpha", "beta"):
            directory = root / split / label
            directory.mkdir(parents=True)
            image = Image.fromarray(rng.integers(0, 256, (80, 96, 3), dtype=np.uint8))
            image.save(directory / "sample.png")
    (root / "ignored.txt").write_text("leave me alone", encoding="utf-8")
    return root


def snapshot(root):
    return {
        path.relative_to(root).as_posix(): (
            hashlib.sha256(path.read_bytes()).hexdigest(),
            path.stat().st_mtime_ns,
        )
        for path in root.rglob("*")
        if path.is_file()
    }


def run_audit(dataset, **kwargs):
    path = audit_dataset(dataset, dataset.parent / "results", **kwargs)
    return path, json.loads(path.read_text(encoding="utf-8"))


def test_exact_cross_split_cross_label_and_pixel_normalization(dataset):
    source = dataset / "train/alpha/sample.png"
    shutil.copyfile(source, dataset / "test/beta/copied.png")
    shutil.copyfile(source, dataset / "train/alpha/copied.png")
    with Image.open(source) as image:
        image.save(dataset / "valid/alpha/same-pixels.bmp")
    before = snapshot(dataset)
    _, report = run_audit(dataset)
    assert snapshot(dataset) == before
    files = report["exact_duplicates"]["file_sha256"]
    pixels = report["exact_duplicates"]["normalized_pixel_sha256"]
    assert len(files) == len(pixels) == 1
    assert len(files[0]["members"]) == 3
    assert len(pixels[0]["members"]) == 4
    assert files[0]["cross_split"] and files[0]["cross_label"] and files[0]["within_split"]
    assert pixels[0]["cross_split"] and pixels[0]["cross_label"]
    for candidate in report["heuristic_near_duplicate_candidates"]:
        assert not set(candidate["members"]).issubset(pixels[0]["members"])
    assert report["summary"]["images"] == 9
    assert report["dimensions"] == {"96x80": 9}
    assert report["counts"]["train"]["alpha"] == 2


@pytest.mark.parametrize("transform", ["mirror", "rotate", "resize", "brightness", "jpeg"])
def test_transformed_images_are_heuristic_not_exact(dataset, transform):
    source = dataset / "train/alpha/sample.png"
    target = dataset / "valid/beta/transformed.png"
    with Image.open(source) as image:
        if transform == "mirror":
            image = ImageOps.mirror(image)
        elif transform == "rotate":
            image = image.transpose(Image.Transpose.ROTATE_90)
        elif transform == "resize":
            image = image.resize((192, 160), Image.Resampling.LANCZOS)
        elif transform == "brightness":
            image = ImageEnhance.Brightness(image).enhance(0.8)
        elif transform == "jpeg":
            target = target.with_suffix(".jpg")
        image.save(target)
    _, report = run_audit(dataset, threshold=10, samples_per_class=0, review_pairs=0)
    expected = sorted(
        [source.relative_to(dataset).as_posix(), target.relative_to(dataset).as_posix()]
    )
    matches = [
        item
        for item in report["heuristic_near_duplicate_candidates"]
        if item["members"] == expected
    ]
    assert len(matches) == 1
    assert matches[0]["cross_split"] and matches[0]["cross_label"]
    assert not matches[0]["within_split"]
    assert not report["exact_duplicates"]["file_sha256"]
    assert not report["exact_duplicates"]["normalized_pixel_sha256"]


def test_within_split_candidate_and_unrelated_negative(dataset):
    with Image.open(dataset / "train/alpha/sample.png") as image:
        ImageOps.mirror(image).save(dataset / "train/beta/mirror.png")
    _, report = run_audit(dataset, threshold=0, samples_per_class=0, review_pairs=0)
    candidates = report["heuristic_near_duplicate_candidates"]
    assert len(candidates) == 1
    assert candidates[0]["within_split"] and candidates[0]["cross_label"]
    assert not candidates[0]["cross_split"]


def test_exif_orientation_and_mode_normalization(dataset):
    with Image.open(dataset / "train/alpha/sample.png") as source:
        rotated = source.transpose(Image.Transpose.ROTATE_90)
        exif = Image.Exif()
        exif[274] = 6  # Rotate stored pixels clockwise back to original orientation.
        rotated.save(dataset / "valid/alpha/oriented.png", exif=exif)
        source.convert("RGBA").save(dataset / "test/alpha/rgba.png")
    _, report = run_audit(dataset, samples_per_class=0, review_pairs=0)
    group = report["exact_duplicates"]["normalized_pixel_sha256"][0]
    assert len(group["members"]) == 3
    assert not report["exact_duplicates"]["file_sha256"]


def test_reproducible_report_sheets_fingerprint_and_unique_outputs(dataset):
    before = snapshot(dataset)
    first_path, first = run_audit(dataset, samples_per_class=1)
    second_path, second = run_audit(dataset, samples_per_class=1)
    assert first_path.parent != second_path.parent
    assert first == second
    assert len(first["contact_sheets"]) == 6
    for sheet in first["contact_sheets"]:
        assert (first_path.parent / sheet["file"]).read_bytes() == (
            second_path.parent / sheet["file"]
        ).read_bytes()
    assert snapshot(dataset) == before
    Image.new("RGB", (20, 30), "red").save(dataset / "train/alpha/sample.png")
    _, changed = run_audit(dataset, samples_per_class=0, review_pairs=0)
    assert changed["dataset_fingerprint_sha256"] != first["dataset_fingerprint_sha256"]
    source = dataset / "train/alpha/sample.png"
    source.rename(source.with_name("renamed.png"))
    _, renamed = run_audit(dataset, samples_per_class=0, review_pairs=0)
    assert renamed["dataset_fingerprint_sha256"] != changed["dataset_fingerprint_sha256"]


def test_corrupt_image_reported_without_mutation(dataset):
    (dataset / "valid/beta/broken.png").write_bytes(b"broken")
    before = snapshot(dataset)
    _, report = run_audit(dataset)
    assert report["summary"]["decode_errors"] == 1
    assert report["summary"]["decoded_images"] == 6
    assert report["summary"]["images"] == 7
    assert len([record for record in report["images"] if "error" in record]) == 1
    assert snapshot(dataset) == before


@pytest.mark.parametrize(
    "kwargs",
    [
        {"threshold": -1},
        {"threshold": 64},
        {"samples_per_class": -1},
        {"review_pairs": 1001},
    ],
)
def test_invalid_parameters_do_not_write(dataset, kwargs):
    with pytest.raises(ValueError):
        run_audit(dataset, **kwargs)
    assert not (dataset.parent / "results").exists()


def test_output_in_dataset_rejected_including_symlink(dataset):
    link = dataset.parent / "alias"
    link.symlink_to(dataset, target_is_directory=True)
    before = snapshot(dataset)
    for output in (dataset, dataset / "results", link / "results"):
        with pytest.raises(ValueError, match="outside the dataset"):
            audit_dataset(dataset, output)
    assert snapshot(dataset) == before


def test_invalid_structure_does_not_create_results(dataset):
    shutil.rmtree(dataset / "test/beta")
    with pytest.raises(ValueError, match="Class mismatch"):
        run_audit(dataset)
    assert not (dataset.parent / "results").exists()


def test_cli(dataset, capsys):
    assert (
        main(
            [
                "--dataset",
                str(dataset),
                "--results-dir",
                str(dataset.parent / "results"),
                "--samples-per-class",
                "0",
                "--review-pairs",
                "0",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert Path(result["report"]).is_file()
    with pytest.raises(SystemExit) as error:
        main(["--dataset", str(dataset), "--threshold", "64"])
    assert error.value.code == 1
    assert "threshold" in capsys.readouterr().err
