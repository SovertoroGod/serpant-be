"""Reviewed, non-destructive source-family cleanup (never infers an original)."""

import argparse
import hashlib
import io
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageOps

from ml.data import IMAGE_EXTENSIONS, SPLITS

DECISIONS = {"same_source", "different_source", "uncertain"}
POLICY = "One representative per family: largest decoded pixel area, then relative path."


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=True, separators=(",", ":")).encode()
    ).hexdigest()


def _safe_path(value):
    path = Path(value)
    if ".." in path.parts:
        raise ValueError(f"Path traversal is not allowed: {path}")
    path = path.absolute()
    for component in (path, *path.parents):
        if component.is_symlink():
            raise ValueError(f"Symlinks are not allowed: {component}")
    return path


def _overlap(left, right):
    return left == right or left in right.parents or right in left.parents


def _load(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    with _safe_path(path).open(encoding="utf-8") as stream:
        return json.load(stream, object_pairs_hook=unique)


def _write(path, value):
    with _safe_path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=True, sort_keys=True)
        stream.write("\n")


def _fingerprint(records):
    return _digest([[p, records[p]["sha256"]] for p in sorted(records)])


def _snapshot(root):
    root = _safe_path(root)
    if not root.is_dir():
        raise ValueError("Source dataset is not a directory")
    records = {}
    for path in sorted(root.rglob("*")):
        _safe_path(path)
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError(f"Non-regular source entry: {path}")
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        relative = path.relative_to(root).as_posix()
        parts = Path(relative).parts
        if len(parts) < 3 or parts[0] not in SPLITS:
            raise ValueError(f"Unsupported source image location: {relative}")
        before = path.stat()
        data = path.read_bytes()
        after = path.stat()
        if (before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
            after.st_ctime_ns,
        ):
            raise ValueError(f"Source changed while reading: {relative}")
        with Image.open(io.BytesIO(data)) as image:
            image.verify()
        with Image.open(io.BytesIO(data)) as image:
            image = ImageOps.exif_transpose(image).convert("RGBA")
            pixels = hashlib.sha256(f"RGBA:{image.width}:{image.height}:".encode())
            pixels.update(image.tobytes())
            dimensions = list(image.size)
        records[relative] = {
            "path": relative,
            "split": parts[0],
            "label": parts[1],
            "sha256": hashlib.sha256(data).hexdigest(),
            "byte_size": len(data),
            "dimensions": dimensions,
            "pixel_sha256": pixels.hexdigest(),
        }
    if not records:
        raise ValueError("Source contains no supported images")
    return records


def _exact(records, key):
    buckets = defaultdict(list)
    for path, record in sorted(records.items()):
        buckets[record[key]].append(path)
    return {digest: members for digest, members in buckets.items() if len(members) > 1}


def _verify(audit):
    root = _safe_path(audit["dataset_path"])
    records = _snapshot(root)
    audited = {}
    for item in audit["images"]:
        path = item["path"]
        if path in audited or path not in records:
            raise ValueError("Stale audit: duplicate, unsafe, or missing image path")
        if any(item[key] != records[path][key] for key in ("path", "sha256", "split", "label")):
            raise ValueError(f"Stale audit: source mismatch for {path}")
        audited[path] = item
    if set(audited) != set(records) or _fingerprint(records) != audit["dataset_fingerprint_sha256"]:
        raise ValueError("Stale audit: dataset fingerprint or image inventory mismatch")
    for category, key in (("file_sha256", "sha256"), ("normalized_pixel_sha256", "pixel_sha256")):
        reported = {}
        for group in audit["exact_duplicates"][category]:
            digest, members = group["sha256"], group["members"]
            if digest in reported or len(set(members)) != len(members):
                raise ValueError("Invalid exact duplicate groups")
            reported[digest] = sorted(members)
        if reported != _exact(records, key):
            raise ValueError("Exact duplicate hashes do not match the source")
    return root, records


def _edges(audit, records):
    edges = {}
    for pair in audit["heuristic_near_duplicate_candidates"]:
        members = sorted(pair["members"])
        if len(members) != 2 or members[0] == members[1] or not set(members) <= records.keys():
            raise ValueError("Invalid heuristic pair members")
        key = _digest(members)
        if key in edges:
            raise ValueError("Duplicate heuristic pair")
        edges[key] = members
    return edges


def prepare(audit, output):
    """Create an exclusive, fingerprint-bound review template; do not copy images."""
    report = _load(audit)
    root, records = _verify(report)
    output = _safe_path(output)
    if _overlap(root, output) or output.exists():
        raise ValueError("Review output must be new and outside the source")
    edges = _edges(report, records)
    review = {
        "schema_version": 1,
        "dataset_fingerprint_sha256": _fingerprint(records),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "additional_edges": {},
        "edges": {
            key: {
                "members": members,
                "decision": "uncertain",
                "reviewer": "",
                "rationale": "",
                "evidence": "",
            }
            for key, members in sorted(edges.items())
        },
    }
    _write(output, review)
    # A failed recheck leaves evidence, but build will reject its stale fingerprint.
    _verify(report)
    return output


def _groups(audit, review, records):
    if review.get("schema_version") != 1:
        raise ValueError("Unsupported review schema")
    if review.get("dataset_fingerprint_sha256") != _fingerprint(records):
        raise ValueError("Stale review fingerprint")
    expected = _edges(audit, records)
    edges = dict(review["edges"])
    if edges.keys() != expected.keys():
        raise ValueError("Missing or extra review edges")
    for key, edge in review.get("additional_edges", {}).items():
        members = edge["members"]
        if (
            len(members) != 2
            or members != sorted(set(members))
            or not set(members) <= records.keys()
            or key != _digest(members)
            or key in edges
        ):
            raise ValueError("Invalid additional review edge")
        edges[key] = edge
        expected[key] = members
    parent = {path: path for path in records}

    def find(path):
        while parent[path] != path:
            parent[path] = parent[parent[path]]
            path = parent[path]
        return path

    def union(members):
        first = find(members[0])
        for path in members[1:]:
            parent[find(path)] = first

    for key in ("sha256", "pixel_sha256"):
        for members in _exact(records, key).values():
            union(members)
    for key, edge in edges.items():
        if edge["members"] != expected[key]:
            raise ValueError("Review edge members do not match stable key")
        if edge["decision"] not in DECISIONS or edge["decision"] == "uncertain":
            raise ValueError("Unresolved uncertain or invalid review decision")
        if any(
            not isinstance(edge.get(k), str) or not edge[k].strip()
            for k in ("reviewer", "rationale", "evidence")
        ):
            raise ValueError("Resolved decisions require reviewer, rationale, and evidence")
        if edge["decision"] == "same_source":
            union(edge["members"])
    for edge in edges.values():
        if edge["decision"] == "different_source" and len({find(p) for p in edge["members"]}) == 1:
            raise ValueError("Contradictory different_source edge inside same-source component")
    buckets = defaultdict(list)
    for path in sorted(records):
        buckets[find(path)].append(path)
    groups = []
    for members in buckets.values():
        labels = {records[path]["label"] for path in members}
        if len(labels) != 1:
            raise ValueError("Cross-label source group requires separate resolution")
        canonical = min(
            members, key=lambda p: (-records[p]["dimensions"][0] * records[p]["dimensions"][1], p)
        )
        groups.append(
            {
                "group_id": _digest(members),
                "members": members,
                "canonical": canonical,
                "label": labels.pop(),
            }
        )
    return sorted(groups, key=lambda g: g["group_id"])


def _assign(groups, seed):
    classes = defaultdict(list)
    for group in groups:
        classes[group["label"]].append(group)
    for label, pool in sorted(classes.items()):
        if len(pool) < 3:
            raise ValueError(f"Class {label!r} has fewer than 3 independent groups")
        pool.sort(key=lambda g: (_digest([seed, g["group_id"]]), g["group_id"]))
        held_out = max(1, round(len(pool) * 0.1))
        for index, group in enumerate(pool):
            group["assigned_split"] = (
                "valid" if index < held_out else "test" if index < 2 * held_out else "train"
            )


def _copy(source, target):
    """Exclusive independent copy; hash verification is performed by the caller."""
    with _safe_path(source).open("rb") as incoming, _safe_path(target).open("xb") as outgoing:
        while chunk := incoming.read(1024 * 1024):
            outgoing.write(chunk)


def build(audit, review, destination, results_dir, *, seed=42, policy_reviewed=False):
    """Build into two new, nonoverlapping directories. Failures retain incomplete evidence."""
    if not policy_reviewed:
        raise ValueError("Explicit --policy-reviewed approval is required")
    report, decisions = _load(audit), _load(review)
    root, records = _verify(report)
    destination, results = _safe_path(destination), _safe_path(results_dir)
    targets = (root, destination, results)
    if any(_overlap(a, b) for i, a in enumerate(targets) for b in targets[i + 1 :]):
        raise ValueError("Source, destination, and results paths must not overlap")
    if destination.exists() or results.exists():
        raise ValueError("Destination and results directory must both be new (not existing)")
    groups = _groups(report, decisions, records)
    _assign(groups, seed)
    common = {
        "schema_version": 1,
        "dataset_fingerprint_sha256": _fingerprint(records),
        "policy": POLICY,
        "seed": seed,
        "policy_reviewed": True,
    }
    # All validation above precedes creation; exclusive writes never replace artifacts.
    results.mkdir(parents=True, exist_ok=False)
    try:
        _write(
            results / "incomplete.json",
            {
                **common,
                "status": "incomplete",
                "note": "Only verification.json can certify completion.",
            },
        )
        destination.mkdir(parents=True, exist_ok=False)
        _write(
            results / "source_manifest.json",
            {
                **common,
                "dataset_path": str(root),
                "images": list(records.values()),
                "audit": report,
            },
        )
        _write(results / "review_decisions.json", decisions)
        _write(results / "source_groups.json", {**common, "groups": groups})
        manifest = []
        for group in groups:
            canonical = group["canonical"]
            split = group["assigned_split"]
            relative = (
                Path(split) / group["label"] / (group["group_id"] + Path(canonical).suffix.lower())
            )
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            _copy(root / canonical, target)
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            if digest != records[canonical]["sha256"]:
                raise ValueError("Copy hash mismatch; source may have changed during copy")
            if target.stat().st_ino == (root / canonical).stat().st_ino and (
                target.stat().st_dev == (root / canonical).stat().st_dev
            ):
                raise ValueError("Output must be an independent copy")
            for path in group["members"]:
                retained = path == canonical
                manifest.append(
                    {
                        **records[path],
                        "group_id": group["group_id"],
                        "canonical": canonical,
                        "assigned_split": split,
                        "status": "retained" if retained else "omitted",
                        "reason": "deterministic representative; original unknown"
                        if retained
                        else "same source family; represented by canonical (source preserved)",
                        "destination": relative.as_posix(),
                        "destination_sha256": digest,
                        "review_edges": sorted(
                            k
                            for k, e in {
                                **decisions["edges"],
                                **decisions.get("additional_edges", {}),
                            }.items()
                            if path in e["members"]
                        ),
                    }
                )
        manifest.sort(key=lambda item: item["path"])
        copied = _snapshot(destination)
        expected = {row["destination"]: row["destination_sha256"] for row in manifest}
        if {p: r["sha256"] for p, r in copied.items()} != expected:
            raise ValueError("Output inventory/hash verification failed")
        _write(results / "clean_manifest.json", {**common, "images": manifest})
        counts = {
            split: dict(
                sorted(Counter(g["label"] for g in groups if g["assigned_split"] == split).items())
            )
            for split in SPLITS
        }
        _write(
            results / "split_summary.json",
            {
                **common,
                "target_proportions": [0.8, 0.1, 0.1],
                "image_and_group_counts": counts,
                "source_image_counts": dict(
                    sorted(Counter(r["label"] for r in records.values()).items())
                ),
                "retained": len(groups),
                "omitted": len(records) - len(groups),
            },
        )
        # Recheck every source, including omitted members, after all copy/manifest operations.
        _, final = _verify(report)
        if final != records:
            raise ValueError("Source changed during build")
        _write(
            results / "verification.json",
            {
                **common,
                "status": "complete",
                "source_unchanged": True,
                "copies_verified": True,
                "clean_fingerprint_sha256": _fingerprint(copied),
                "limitations": [
                    "Known reviewed families only; undetected leakage may remain.",
                    "Labels and training readiness are not certified; re-audit required.",
                ],
            },
        )
    except Exception as exc:
        verification = results / "verification.json"
        if not verification.exists():
            _write(verification, {**common, "status": "incomplete", "error": str(exc)})
        raise
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser(
        "prepare",
        description=(
            "Create review JSON: edges keyed by SHA256 of compact JSON sorted member paths. "
            "Each edge has members, decision, reviewer, rationale, evidence. Decision: "
            "same_source = same photograph/family including transformations; different_source = "
            "distinct source photographs; uncertain = unresolved (default, blocks build). "
            "Resolved edges require nonempty reviewer, rationale, evidence strings. "
            "Exact byte and normalized-pixel hashes are verified automatically. "
            "Record visually discovered pairs missed by the audit in additional_edges, "
            "using the same stable-key and evidence schema; never alter the audited edges. "
        ),
    )
    prepare_parser.add_argument("--audit", type=Path, required=True)
    prepare_parser.add_argument("--output", type=Path, required=True, help="New review JSON file")
    build_parser = commands.add_parser("build", description=POLICY)
    for flag in ("audit", "review", "destination", "results-dir"):
        build_parser.add_argument(
            f"--{flag}",
            type=Path,
            required=True,
            help="Must be a new directory" if flag in ("destination", "results-dir") else None,
        )
    build_parser.add_argument("--seed", type=int, default=42)
    build_parser.add_argument(
        "--policy-reviewed",
        action="store_true",
        help=(
            "Explicit approval of one representative per family, no uncertain edges, "
            "no relabeling, and approximate 80/10/10 group-stratified splits"
        ),
    )
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    try:
        result = prepare(**args) if command == "prepare" else build(**args)
    except (ValueError, OSError, KeyError, TypeError, SyntaxError) as exc:
        parser.exit(1, f"error: {exc}\n")
    print(json.dumps({"output": str(result)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
