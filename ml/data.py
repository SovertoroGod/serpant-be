import argparse
import json
from pathlib import Path

from ml.config import load_config

SPLITS = ("train", "valid", "test")
IMAGE_EXTENSIONS = frozenset(
    {".jpg", ".jpeg", ".jfif", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}
)


def validate_dataset(
    dataset_path: str | Path, verify_images: bool = False
) -> dict[str, dict[str, int]]:
    root = Path(dataset_path).resolve()
    if not root.is_dir():
        raise ValueError(f"Dataset directory does not exist: {root}")
    classes_by_split: dict[str, list[str]] = {}
    for split in SPLITS:
        split_dir = root / split
        if not split_dir.is_dir():
            raise ValueError(f"Missing split directory: {split_dir}")
        classes = sorted(entry.name for entry in split_dir.iterdir() if entry.is_dir())
        if not classes:
            raise ValueError(f"Split has no class directories: {split_dir}")
        classes_by_split[split] = classes
    expected = set(classes_by_split["train"])
    for split in SPLITS[1:]:
        actual = set(classes_by_split[split])
        if actual != expected:
            raise ValueError(
                f"Class mismatch in {split}: missing={sorted(expected - actual)}, "
                f"extra={sorted(actual - expected)}"
            )
    counts: dict[str, dict[str, int]] = {}
    invalid_images: list[str] = []
    for split in SPLITS:
        counts[split] = {}
        for class_name in classes_by_split[split]:
            class_dir = root / split / class_name
            images = sorted(
                path
                for path in class_dir.rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            )
            if not images:
                raise ValueError(f"Class directory contains no supported images: {class_dir}")
            counts[split][class_name] = len(images)
            if verify_images:
                for path in images:
                    error = _image_error(path)
                    if error is not None:
                        invalid_images.append(f"{path}: {error}")
    if invalid_images:
        raise ValueError("Invalid images:\n" + "\n".join(invalid_images))
    return counts


def _image_error(path: Path) -> str | None:
    from PIL import Image

    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image.load()
    except (OSError, SyntaxError, ValueError, EOFError, Image.DecompressionBombError) as exc:
        return str(exc)
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate dataset splits and report image counts by class."
    )
    parser.add_argument(
        "--config", type=Path, default=None, help="YAML config path (default: ml/config.yaml)."
    )
    parser.add_argument(
        "--verify-images",
        action="store_true",
        help="Check image integrity with Pillow without modifying files.",
    )
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        counts = validate_dataset(config.dataset_path, verify_images=args.verify_images)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"error: {exc}\n")
    print(json.dumps(counts, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
