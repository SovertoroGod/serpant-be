"""Merge visual review decisions into a cleanup review file.

Read-only with respect to images: reads review JSON files and writes one new
review file plus a merge report. Refuses to overwrite either output.
"""

import argparse
import hashlib
import itertools
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

REVIEWED = "AI visual review; not taxonomic verification"


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(members):
    payload = json.dumps(sorted(members), separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def split_of(path):
    return path.split("/", 1)[0]


def label_of(path):
    return path.split("/", 2)[1]


def write_new(path, data):
    path = Path(path)
    if path.exists():
        raise ValueError(f"Output already exists: {path}")
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)
        handle.write("\n")


def apply_edge(edge, decision, reviewer, rationale, evidence):
    current = edge["decision"]
    if current != "uncertain" and current != decision:
        raise ValueError(f"Contradictory decision for {edge['members']}")
    if current != "uncertain":
        return False
    edge.update(
        decision=decision,
        reviewer=reviewer,
        rationale=rationale,
        evidence=evidence,
    )
    return True


def component_decisions(paths):
    entries = []
    for path in paths:
        data = load(path)
        found = data.get("decisions") or data.get("reviews")
        if not found:
            raise ValueError(f"No decisions in {path}")
        entries.extend(found)
    return entries


def merge(
    review_path,
    candidate_groups_path,
    component_review_paths,
    provenance_review_path,
    output_path,
    report_path,
    group_unreviewed_within_split,
    policy_note,
):
    review = load(review_path)
    groups = load(candidate_groups_path)
    if review.get("dataset_fingerprint_sha256") != groups.get("dataset_fingerprint_sha256"):
        raise ValueError("Review and candidate groups have different dataset fingerprints")
    edges = review["edges"]
    additional = review.get("additional_edges", {})
    components = {c["id"]: set(c["members"]) for c in groups["components"]}
    component_of = {member: cid for cid, members in components.items() for member in members}
    cross_ids = set(groups["cross_split_component_ids"])

    decisions = component_decisions(component_review_paths)
    seen_ids = {d["id"] for d in decisions}
    missing = cross_ids - seen_ids
    extra = seen_ids - set(components)
    if missing or extra:
        raise ValueError(
            f"Component review coverage mismatch: missing={sorted(missing)} extra={sorted(extra)}"
        )

    component_resolved = 0
    for decision in decisions:
        members = components[decision["id"]]
        if decision.get("members") and set(decision["members"]) != members:
            raise ValueError(f"Reviewed members differ from component {decision['id']}")
        for edge in edges.values():
            if set(edge["members"]) <= members:
                component_resolved += apply_edge(
                    edge,
                    decision["decision"],
                    decision.get("reviewer", REVIEWED),
                    decision["reason"],
                    f"{decision['id']}.png candidate-family visual review",
                )

    provenance = load(provenance_review_path)
    provenance_existing = 0
    provenance_added = 0
    provenance_skipped = 0
    for entry in provenance["reviews"]:
        if entry["decision"] == "same_source":
            subgroups = [entry["members"]]
        elif entry.get("confirmed_subgroups"):
            index = entry["members"]
            subgroups = [[index[i] for i in subgroup] for subgroup in entry["confirmed_subgroups"]]
            for first, second in itertools.combinations(subgroups, 2):
                for left in first:
                    for right in second:
                        same_component = component_of[left] == component_of[right]
                        if same_component or digest([left, right]) in edges:
                            raise ValueError(
                                f"{entry['sheet']} subgroup split conflicts with audit component "
                                f"linking {left} and {right}"
                            )
        else:
            continue
        reviewer = entry.get("attribution", REVIEWED)
        for subgroup in subgroups:
            labels = {label_of(path) for path in subgroup}
            if len(labels) != 1:
                raise ValueError(f"Cross-label provenance subgroup in {entry['sheet']}")
            for left, right in itertools.combinations(sorted(subgroup), 2):
                pair = [left, right]
                key = digest(pair)
                evidence = f"{entry['sheet']} provenance visual review"
                if key in edges:
                    provenance_existing += apply_edge(
                        edges[key], "same_source", reviewer, entry["reason"], evidence
                    )
                    continue
                if split_of(left) == split_of(right):
                    continue
                if key in additional:
                    provenance_skipped += 1
                    continue
                additional[key] = {
                    "members": pair,
                    "decision": "same_source",
                    "reviewer": reviewer,
                    "rationale": entry["reason"],
                    "evidence": evidence,
                }
                provenance_added += 1

    unresolved = [edge for edge in edges.values() if edge["decision"] == "uncertain"]
    if group_unreviewed_within_split:
        if not policy_note:
            raise ValueError("A written --policy-note is required for the within-split policy")
        for edge in unresolved:
            if split_of(edge["members"][0]) == split_of(edge["members"][1]):
                edge.update(
                    decision="same_source",
                    reviewer="conservative grouping policy; user-approved",
                    rationale=(
                        "Unreviewed within-split pHash candidate grouped to prevent leakage after "
                        "re-splitting. Not a visual source-identity claim."
                    ),
                    evidence=policy_note,
                )
        unresolved = [edge for edge in edges.values() if edge["decision"] == "uncertain"]

    def boundary(edge):
        left, right = edge["members"]
        return "cross_split" if split_of(left) != split_of(right) else "within_split"

    report = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_fingerprint_sha256": review["dataset_fingerprint_sha256"],
        "inputs": {
            "review": str(review_path),
            "candidate_groups": str(candidate_groups_path),
            "component_reviews": [str(path) for path in component_review_paths],
            "provenance_review": str(provenance_review_path),
        },
        "component_decisions": len(decisions),
        "component_edges_resolved": component_resolved,
        "provenance_existing_edges_confirmed": provenance_existing,
        "provenance_additional_edges_added": provenance_added,
        "provenance_duplicate_pairs_skipped": provenance_skipped,
        "additional_edges_total": len(additional),
        "within_split_policy_applied": bool(group_unreviewed_within_split),
        "policy_note": policy_note,
        "remaining_uncertain": len(unresolved),
        "remaining_uncertain_by_boundary": dict(
            sorted(Counter(boundary(edge) for edge in unresolved).items())
        ),
        "remaining_uncertain_by_class": dict(
            sorted(Counter(label_of(e["members"][0]) for e in unresolved).items())
        ),
    }
    review["additional_edges"] = additional
    review["merge_log"] = report
    write_new(output_path, review)
    write_new(report_path, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, required=True, help="Prepared review template")
    parser.add_argument("--candidate-groups", type=Path, required=True)
    parser.add_argument("--component-review", type=Path, nargs="+", required=True)
    parser.add_argument("--provenance-review", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New merged review file")
    parser.add_argument("--report", type=Path, required=True, help="New merge report file")
    parser.add_argument(
        "--group-unreviewed-within-split",
        action="store_true",
        help="Group remaining within-split candidates under an explicit written policy",
    )
    parser.add_argument("--policy-note", default="")
    args = parser.parse_args(argv)
    try:
        report = merge(
            args.review,
            args.candidate_groups,
            args.component_review,
            args.provenance_review,
            args.output,
            args.report,
            args.group_unreviewed_within_split,
            args.policy_note,
        )
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"error: {exc}\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
