"""Read-only dataset audit; perceptual matches require human review."""

import argparse
import hashlib
import json
import platform
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import PIL
import scipy
from PIL import Image, ImageDraw, ImageOps
from scipy.fft import dctn

from ml.config import load_config
from ml.data import IMAGE_EXTENSIONS, SPLITS, validate_dataset

TRANSFORMS = (None, *tuple(Image.Transpose))


def _phash(image: Image.Image) -> int:
    gray = image.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    coefficients = dctn(np.asarray(gray, dtype=float), type=2, norm="ortho")[:8, :8]
    # Exclude DC (mean brightness) from both threshold and hash: 63 bits.
    values = coefficients.ravel()[1:]
    return sum(int(bit) << i for i, bit in enumerate(values > np.median(values)))


def _flags(members: list[dict]) -> dict:
    return {
        "cross_split": len({item["split"] for item in members}) > 1,
        "within_split": len({item["split"] for item in members}) < len(members),
        "cross_label": len({item["label"] for item in members}) > 1,
    }


def _groups(records: list[dict], key: str) -> list[dict]:
    buckets = defaultdict(list)
    for record in records:
        if key in record:
            buckets[record[key]].append(record)
    return [
        {"sha256": digest, "members": [r["path"] for r in members], **_flags(members)}
        for digest, members in sorted(buckets.items())
        if len(members) > 1
    ]


def _sheet(root: Path, output: Path, paths: list[str]) -> None:
    width, height, columns = 240, 210, 4
    canvas = Image.new("RGB", (width * columns, height * ((len(paths) + 3) // 4)), "white")
    draw = ImageDraw.Draw(canvas)
    for index, relative in enumerate(paths):
        x, y = index % columns * width, index // columns * height
        with Image.open(root / relative) as source:
            image = ImageOps.exif_transpose(source).convert("RGBA")
            image.thumbnail((230, 150))
            canvas.paste(image, (x + 5, y + 5), image)
        # ASCII fallback supports arbitrary filenames with Pillow's default font.
        caption = relative.encode("ascii", "replace").decode("ascii")
        lines = [caption[start : start + 36] for start in range(0, len(caption), 36)]
        draw.text((x + 5, y + 158), "\n".join(lines[:3]), fill="black")
    canvas.save(output)


def audit_dataset(
    dataset_path: str | Path,
    results_dir: str | Path = Path(__file__).resolve().parents[1] / "results",
    *,
    threshold: int = 6,
    seed: int = 42,
    samples_per_class: int = 8,
    review_pairs: int = 60,
) -> Path:
    """Write an audit outside the dataset, fingerprinting supported images only."""
    if not 0 <= threshold <= 63:
        raise ValueError("threshold must be between 0 and 63")
    if not 0 <= samples_per_class <= 100 or not 0 <= review_pairs <= 1000:
        raise ValueError("samples_per_class must be 0..100 and review_pairs 0..1000")
    root, results = Path(dataset_path).resolve(), Path(results_dir).resolve()
    if results == root or root in results.parents:
        raise ValueError("results_dir must be outside the dataset")
    counts = validate_dataset(root)
    records, hashes = [], {}
    for split in SPLITS:
        for label in sorted(counts[split]):
            for path in sorted((root / split / label).rglob("*")):
                if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                relative = path.relative_to(root).as_posix()
                with path.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                record = {"path": relative, "split": split, "label": label, "sha256": digest}
                records.append(record)
                try:
                    with Image.open(path) as source:
                        source.verify()
                    with Image.open(path) as source:
                        record["stored_dimensions"] = list(source.size)
                        record["mode"] = source.mode
                        record["frames"] = getattr(source, "n_frames", 1)
                        image = ImageOps.exif_transpose(source).convert("RGBA")
                        record["dimensions"] = list(image.size)
                        pixels = hashlib.sha256(f"RGBA:{image.width}:{image.height}:".encode())
                        pixels.update(image.tobytes())
                        record["pixel_sha256"] = pixels.hexdigest()
                        hashes[relative] = [
                            _phash(image if transform is None else image.transpose(transform))
                            for transform in TRANSFORMS
                        ]
                except (
                    OSError,
                    SyntaxError,
                    ValueError,
                    EOFError,
                    Image.DecompressionBombError,
                ) as exc:
                    record.pop("pixel_sha256", None)
                    record["error"] = str(exc)
    records.sort(key=lambda record: record["path"])
    fingerprint = hashlib.sha256(
        json.dumps(
            [[r["path"], r["sha256"]] for r in records], ensure_ascii=True, separators=(",", ":")
        ).encode()
    ).hexdigest()
    valid = [record for record in records if record["path"] in hashes]
    candidates = []
    for i, left in enumerate(valid):
        left_hash = hashes[left["path"]][0]
        for right in valid[i + 1 :]:
            if left["sha256"] == right["sha256"] or (left["pixel_sha256"] == right["pixel_sha256"]):
                continue
            distances = [(left_hash ^ value).bit_count() for value in hashes[right["path"]]]
            distance = min(distances)
            if distance <= threshold:
                transform = TRANSFORMS[distances.index(distance)]
                candidates.append(
                    {
                        "members": [left["path"], right["path"]],
                        "hamming_distance": distance,
                        "right_transform": "identity" if transform is None else transform.name,
                        **_flags([left, right]),
                    }
                )
    candidates.sort(key=lambda item: (item["hamming_distance"], item["members"]))
    exact = {
        "file_sha256": _groups(records, "sha256"),
        "normalized_pixel_sha256": _groups(records, "pixel_sha256"),
    }
    dimensions = Counter(f"{r['dimensions'][0]}x{r['dimensions'][1]}" for r in valid)
    summary = {
        "images": len(records),
        "decoded_images": len(valid),
        "decode_errors": len(records) - len(valid),
    }
    for name, findings in {**exact, "near_duplicate_candidates": candidates}.items():
        summary[name] = {
            "groups" if name != "near_duplicate_candidates" else "pairs": len(findings),
            "cross_split": sum(item["cross_split"] for item in findings),
            "within_split": sum(item["within_split"] for item in findings),
            "cross_label": sum(item["cross_label"] for item in findings),
        }
    results.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="audit-", dir=results))
    sheets = []
    for split in SPLITS:
        for label in sorted(counts[split]):
            pool = [r["path"] for r in valid if r["split"] == split and r["label"] == label]
            pool.sort(key=lambda path: (hashlib.sha256(f"{seed}:{path}".encode()).digest(), path))
            selected = pool[:samples_per_class]
            for start in range(0, len(selected), 12):
                paths = selected[start : start + 12]
                filename = f"sample-{len(sheets):03d}.png"
                _sheet(root, output / filename, paths)
                sheets.append({"file": filename, "kind": "label_sample", "members": paths})
    # Prioritize label conflicts and leakage for bounded evidence sheets.
    findings = list(exact["normalized_pixel_sha256"]) + candidates
    findings.sort(
        key=lambda item: (not item["cross_label"], not item["cross_split"], item["members"])
    )
    for start in range(0, min(review_pairs, len(findings)), 6):
        batch = findings[start : min(start + 6, review_pairs)]
        paths = [path for item in batch for path in item["members"][:2]]
        filename = f"matches-{start // 6:03d}.png"
        _sheet(root, output / filename, paths)
        sheets.append({"file": filename, "kind": "match_review", "members": paths})
    report = {
        "schema_version": 1,
        "dataset_path": str(root),
        "dataset_fingerprint_sha256": fingerprint,
        "fingerprint_method": "SHA256 of compact ASCII JSON sorted [relative_path, file_sha256]",
        "parameters": {
            "threshold": threshold,
            "seed": seed,
            "samples_per_class": samples_per_class,
            "review_pairs": review_pairs,
        },
        "versions": {
            "python": platform.python_version(),
            "pillow": PIL.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "methods": {
            "normalized_pixels": "First frame; EXIF transpose; RGBA dimensions + raw pixels SHA256",
            "near_duplicates": "63-bit grayscale DCT pHash; minimum Hamming distance over "
            "identity and all seven Pillow transpose transforms; exact pairs excluded",
        },
        "limitations": [
            "Candidates need human review; flat images can collide and crops can be missed.",
            "Exact file and pixel groups overlap; do not add their counts.",
            "First frames only; no ICC color management or alpha compositing for hashes.",
            "Supported images only; non-image files are excluded from counts and fingerprint.",
            "Quadratic pair search; sheets are bounded samples, not exhaustive label validation.",
            "Match sheets show first two members per group; JSON contains all members.",
            "Use a quiescent dataset; concurrent input changes are not snapshot-isolated.",
        ],
        "counts": counts,
        "dimensions": dict(sorted(dimensions.items())),
        "summary": summary,
        "exact_duplicates": exact,
        "heuristic_near_duplicate_candidates": candidates,
        "images": records,
        "contact_sheets": sheets,
    }
    report_path = output / "audit.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return report_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument(
        "--dataset", type=Path, help="Override configured dataset without changing config"
    )
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--threshold", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples-per-class", type=int, default=8)
    parser.add_argument("--review-pairs", type=int, default=60)
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        path = audit_dataset(
            args.dataset or config.dataset_path,
            args.results_dir or config.results_dir,
            threshold=args.threshold,
            seed=args.seed,
            samples_per_class=args.samples_per_class,
            review_pairs=args.review_pairs,
        )
    except (ValueError, OSError) as exc:
        parser.exit(1, f"error: {exc}\n")
    print(json.dumps({"report": str(path)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
