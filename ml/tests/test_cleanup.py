"""Cleanup tests use temporary synthetic images only; never the real dataset."""

import hashlib
import json

import pytest
from PIL import Image

from ml import cleanup
from ml.audit import audit_dataset


def write_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def image(path, number, size=(12, 9)):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size)
    img.putdata(
        [
            ((i * 17 + number * 21) % 256, (i * number + 13) % 256, (i * 7 + number) % 256)
            for i in range(size[0] * size[1])
        ]
    )
    img.save(path)


@pytest.fixture
def sample(tmp_path):
    root = tmp_path / "source"
    for label_index, label in enumerate(("cobra", "unknown")):
        for index, split in enumerate(cleanup.SPLITS):
            # Identical basenames across both splits and classes must never collide.
            image(root / split / label / "1.png", index + 1 + label_index * 20)
            image(root / split / label / "nested" / "1.png", index + 6 + label_index * 20)
    original = root / "train/cobra/1.png"
    (root / "test/cobra/exact.png").write_bytes(original.read_bytes())
    with Image.open(original) as img:
        img.save(root / "valid/cobra/pixels.bmp")
        img.transpose(Image.Transpose.ROTATE_90).resize((18, 24)).save(
            root / "valid/cobra/transformed.png"
        )
    audit = audit_dataset(root, tmp_path / "audits", samples_per_class=0, review_pairs=0)
    report = read_json(audit)
    # A controlled pair list isolates reviewer semantics from pHash thresholds.
    report["heuristic_near_duplicate_candidates"] = [
        {"members": ["train/cobra/1.png", "valid/cobra/transformed.png"]},
        {"members": ["train/cobra/nested/1.png", "valid/cobra/nested/1.png"]},
    ]
    write_json(audit, report)
    review = tmp_path / "review.json"
    cleanup.prepare(audit, review)
    return root, audit, review


def resolve(review, same=True):
    decisions = read_json(review)
    for edge in decisions["edges"].values():
        edge.update(
            decision="same_source"
            if same and any("transformed" in p for p in edge["members"])
            else "different_source",
            reviewer="synthetic tester",
            rationale="fixture relationship",
            evidence="synthetic generated images",
        )
    write_json(review, decisions)


def run_build(sample, tmp_path, suffix="", **kwargs):
    _, audit, review = sample
    return cleanup.build(
        audit,
        review,
        tmp_path / f"clean{suffix}",
        tmp_path / f"results{suffix}",
        policy_reviewed=True,
        **kwargs,
    )


def source_bytes(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_additional_reviewed_pair_is_grouped_and_recorded(sample, tmp_path):
    _, _, review = sample
    resolve(review)
    data = read_json(review)
    members = ["test/unknown/1.png", "train/unknown/1.png"]
    key = cleanup._digest(members)
    data["additional_edges"][key] = {
        "members": members,
        "decision": "same_source",
        "reviewer": "synthetic tester",
        "rationale": "simulated manual source-family confirmation",
        "evidence": "synthetic review fixture",
    }
    write_json(review, data)
    results = run_build(sample, tmp_path)
    groups = read_json(results / "source_groups.json")["groups"]
    assert any(set(members) <= set(group["members"]) for group in groups)
    manifest = read_json(results / "clean_manifest.json")["images"]
    assert all(key in row["review_edges"] for row in manifest if row["path"] in members)


@pytest.mark.parametrize("case", ["unknown_path", "wrong_key", "duplicate", "uncertain"])
def test_invalid_additional_review_pair_blocks_copy(sample, tmp_path, case):
    _, _, review = sample
    resolve(review)
    data = read_json(review)
    members = ["test/unknown/1.png", "train/unknown/1.png"]
    if case == "unknown_path":
        members[0] = "test/unknown/missing.png"
    if case == "duplicate":
        members = next(iter(data["edges"].values()))["members"]
    key = "invalid" if case == "wrong_key" else cleanup._digest(members)
    data["additional_edges"][key] = {
        "members": members,
        "decision": "uncertain" if case == "uncertain" else "same_source",
        "reviewer": "synthetic tester",
        "rationale": "test",
        "evidence": "test",
    }
    write_json(review, data)
    with pytest.raises(ValueError):
        run_build(sample, tmp_path)
    assert not (tmp_path / "clean").exists()


def test_prepare_schema_and_exclusive(sample):
    _, audit, review = sample
    data = read_json(review)
    assert data["dataset_fingerprint_sha256"] == read_json(audit)["dataset_fingerprint_sha256"]
    assert len(data["edges"]) == 2
    for key, edge in data["edges"].items():
        assert edge["decision"] == "uncertain"
        assert (
            key
            == hashlib.sha256(
                json.dumps(sorted(edge["members"]), separators=(",", ":")).encode()
            ).hexdigest()
        )
    before = review.read_bytes()
    with pytest.raises(ValueError, match="new"):
        cleanup.prepare(audit, review)
    assert review.read_bytes() == before


def test_build_grouping_collisions_provenance_and_determinism(sample, tmp_path):
    root, _, review = sample
    before = source_bytes(root)
    resolve(review)
    results = run_build(sample, tmp_path)
    repeated = run_build(sample, tmp_path, "-repeat")
    assert source_bytes(root) == before
    for filename in ("source_groups.json", "clean_manifest.json", "split_summary.json"):
        assert (results / filename).read_bytes() == (repeated / filename).read_bytes()
    manifest = read_json(results / "clean_manifest.json")["images"]
    assert len(manifest) == len(before)
    grouped = [
        r
        for r in manifest
        if r["path"]
        in {
            "train/cobra/1.png",
            "test/cobra/exact.png",
            "valid/cobra/pixels.bmp",
            "valid/cobra/transformed.png",
        }
    ]
    assert len({r["group_id"] for r in grouped}) == 1
    assert {r["canonical"] for r in grouped} == {"valid/cobra/transformed.png"}
    assert len({r["assigned_split"] for r in grouped}) == 1
    retained = [r for r in manifest if r["status"] == "retained"]
    assert len({r["destination"] for r in retained}) == len(retained)
    for row in retained:
        target = tmp_path / "clean" / row["destination"]
        assert target.read_bytes() == before[row["path"]]
        assert target.stat().st_ino != (root / row["path"]).stat().st_ino
    assert all(r["reason"] and r["canonical"] for r in manifest)
    counts = read_json(results / "split_summary.json")["image_and_group_counts"]
    assert all(counts[s][c] >= 1 for s in cleanup.SPLITS for c in ("cobra", "unknown"))
    assert read_json(results / "verification.json")["status"] == "complete"


def test_different_source_does_not_merge_and_exact_tie_is_lexical(sample, tmp_path):
    _, _, review = sample
    resolve(review, same=False)
    groups = read_json(run_build(sample, tmp_path) / "source_groups.json")["groups"]
    exact = next(g for g in groups if "test/cobra/exact.png" in g["members"])
    assert exact["canonical"] == "test/cobra/exact.png"
    assert "valid/cobra/transformed.png" not in exact["members"]


@pytest.mark.parametrize("change", ["changed", "added", "missing", "review", "audit"])
def test_stale_snapshot(sample, tmp_path, change):
    root, audit, review = sample
    resolve(review)
    if change == "changed":
        image(root / "train/cobra/1.png", 99)
    elif change == "added":
        image(root / "train/cobra/added.png", 99)
    elif change == "missing":
        (root / "train/cobra/1.png").unlink()
    else:
        target = review if change == "review" else audit
        data = read_json(target)
        data["dataset_fingerprint_sha256"] = "0" * 64
        write_json(target, data)
    with pytest.raises(ValueError, match="[Ss]tale"):
        run_build(sample, tmp_path)
    assert not (tmp_path / "clean").exists()


def test_uncertainty_and_policy_gate(sample, tmp_path):
    with pytest.raises(ValueError, match="uncertain"):
        run_build(sample, tmp_path)
    _, audit, review = sample
    with pytest.raises(ValueError, match="policy-reviewed"):
        cleanup.build(audit, review, tmp_path / "clean", tmp_path / "results")


@pytest.mark.parametrize("change", ["missing", "extra", "members", "evidence"])
def test_invalid_review_edges(sample, tmp_path, change):
    _, _, review = sample
    resolve(review)
    data = read_json(review)
    key = next(iter(data["edges"]))
    if change == "missing":
        del data["edges"][key]
    elif change == "extra":
        data["edges"]["not-a-pair"] = data["edges"][key]
    elif change == "members":
        data["edges"][key]["members"].reverse()
    else:
        data["edges"][key]["evidence"] = ""
    write_json(review, data)
    with pytest.raises(ValueError):
        run_build(sample, tmp_path)


def test_contradictory_transitive_edges(sample, tmp_path):
    _, audit, review = sample
    report = read_json(audit)
    a, b, c = "train/cobra/1.png", "valid/cobra/transformed.png", "train/cobra/nested/1.png"
    report["heuristic_near_duplicate_candidates"] = [
        {"members": pair} for pair in ([a, b], [b, c], [a, c])
    ]
    write_json(audit, report)
    second = tmp_path / "second-review.json"
    cleanup.prepare(audit, second)
    resolve(second)
    with pytest.raises(ValueError, match="Contradictory"):
        cleanup.build(audit, second, tmp_path / "clean", tmp_path / "results", policy_reviewed=True)


def test_cross_label_rejected(sample, tmp_path):
    _, audit, _ = sample
    report = read_json(audit)
    report["heuristic_near_duplicate_candidates"] = [
        {"members": ["train/unknown/1.png", "valid/cobra/transformed.png"]}
    ]
    write_json(audit, report)
    review = tmp_path / "cross-review.json"
    cleanup.prepare(audit, review)
    resolve(review)
    with pytest.raises(ValueError, match="Cross-label"):
        cleanup.build(audit, review, tmp_path / "clean", tmp_path / "results", policy_reviewed=True)


def test_too_few_groups(sample, tmp_path):
    _, audit, _ = sample
    report = read_json(audit)
    paths = [r["path"] for r in report["images"] if r["label"] == "cobra"]
    report["heuristic_near_duplicate_candidates"] = [{"members": [paths[0], p]} for p in paths[1:]]
    write_json(audit, report)
    review = tmp_path / "few-review.json"
    cleanup.prepare(audit, review)
    decisions = read_json(review)
    for edge in decisions["edges"].values():
        edge.update(decision="same_source", reviewer="test", rationale="test", evidence="test")
    write_json(review, decisions)
    with pytest.raises(ValueError, match="fewer than 3"):
        cleanup.build(audit, review, tmp_path / "clean", tmp_path / "results", policy_reviewed=True)


@pytest.mark.parametrize(
    "case",
    [
        "existing-destination",
        "existing-results",
        "inside-source",
        "source-inside",
        "overlap",
        "symlink",
        "traversal",
    ],
)
def test_target_safety(sample, tmp_path, case):
    root, audit, review = sample
    resolve(review)
    destination, results = tmp_path / "clean", tmp_path / "results"
    if case == "existing-destination":
        destination.mkdir()
    elif case == "existing-results":
        results.mkdir()
    elif case == "inside-source":
        destination = root / "clean"
    elif case == "source-inside":
        destination = tmp_path
    elif case == "overlap":
        results = destination / "results"
    elif case == "symlink":
        destination.symlink_to(root, target_is_directory=True)
    else:
        destination = tmp_path / "missing" / ".." / "clean"
    before = source_bytes(root)
    with pytest.raises(ValueError):
        cleanup.build(audit, review, destination, results, policy_reviewed=True)
    assert source_bytes(root) == before


def test_source_symlink_rejected(sample, tmp_path):
    root, audit, _ = sample
    (root / "train/cobra/link.png").symlink_to(root / "train/cobra/1.png")
    with pytest.raises(ValueError, match="Symlink"):
        cleanup.prepare(audit, tmp_path / "new-review.json")


def test_forged_exact_groups_rejected(sample, tmp_path):
    _, audit, _ = sample
    report = read_json(audit)
    report["exact_duplicates"]["normalized_pixel_sha256"] = []
    write_json(audit, report)
    with pytest.raises(ValueError, match="Exact duplicate"):
        cleanup.prepare(audit, tmp_path / "new-review.json")


@pytest.mark.parametrize("mutation", ["retained", "omitted", "added"])
def test_changed_during_copy_marks_incomplete(sample, tmp_path, monkeypatch, mutation):
    root, _, review = sample
    resolve(review)
    original_copy = cleanup._copy
    changed = False

    def changing_copy(source, target):
        nonlocal changed
        original_copy(source, target)
        if not changed:
            changed = True
            path = source if mutation == "retained" else root / "test/cobra/exact.png"
            if mutation == "added":
                path = root / "train/cobra/new.png"
            image(path, 103)

    monkeypatch.setattr(cleanup, "_copy", changing_copy)
    with pytest.raises(ValueError):
        run_build(sample, tmp_path)
    assert (tmp_path / "clean").exists()
    assert (tmp_path / "results/incomplete.json").exists()
    assert read_json(tmp_path / "results/verification.json")["status"] == "incomplete"
    assert root.exists()


def test_cli_help_and_prepare(sample, tmp_path, capsys):
    _, audit, _ = sample
    with pytest.raises(SystemExit) as exc:
        cleanup.main(["prepare", "--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    assert all(word in help_text for word in cleanup.DECISIONS)
    output = tmp_path / "cli-review.json"
    assert cleanup.main(["prepare", "--audit", str(audit), "--output", str(output)]) == 0
    assert output.exists()


def test_duplicate_json_keys_rejected(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"edges": {}, "edges": {}}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        cleanup._load(path)


def test_assignment_proportions_seed_and_order_independence():
    groups = [
        {"group_id": str(i), "label": label} for label in ("cobra", "unknown") for i in range(30)
    ]
    forward = [dict(g) for g in groups]
    reverse = [dict(g) for g in reversed(groups)]
    different_seed = [dict(g) for g in groups]
    cleanup._assign(forward, 42)
    cleanup._assign(reverse, 42)
    cleanup._assign(different_seed, 43)

    def assignments(items):
        return {(g["label"], g["group_id"]): g["assigned_split"] for g in items}

    assert assignments(forward) == assignments(reverse)
    assert assignments(forward) != assignments(different_seed)
    for label in ("cobra", "unknown"):
        assert [
            sum(g["label"] == label and g["assigned_split"] == split for g in forward)
            for split in cleanup.SPLITS
        ] == [24, 3, 3]


def test_different_source_cannot_override_exact_hash(sample, tmp_path):
    _, audit, _ = sample
    report = read_json(audit)
    report["heuristic_near_duplicate_candidates"] = [
        {"members": ["train/cobra/1.png", "test/cobra/exact.png"]}
    ]
    write_json(audit, report)
    review = tmp_path / "exact-review.json"
    cleanup.prepare(audit, review)
    resolve(review, same=False)
    with pytest.raises(ValueError, match="Contradictory"):
        cleanup.build(audit, review, tmp_path / "clean", tmp_path / "results", policy_reviewed=True)


def test_audit_path_traversal_rejected(sample, tmp_path):
    _, audit, _ = sample
    report = read_json(audit)
    report["images"][0]["path"] = "../outside.png"
    write_json(audit, report)
    with pytest.raises(ValueError, match="unsafe"):
        cleanup.prepare(audit, tmp_path / "unsafe-review.json")


def test_corrupted_copy_is_not_certified(sample, tmp_path, monkeypatch):
    _, _, review = sample
    resolve(review)
    original_copy = cleanup._copy

    def corrupt_copy(source, target):
        original_copy(source, target)
        target.write_bytes(b"not the original image")

    monkeypatch.setattr(cleanup, "_copy", corrupt_copy)
    with pytest.raises(ValueError, match="Copy hash mismatch"):
        run_build(sample, tmp_path)
    assert read_json(tmp_path / "results/verification.json")["status"] == "incomplete"
