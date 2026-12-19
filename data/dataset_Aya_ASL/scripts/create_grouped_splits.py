#!/usr/bin/env python3
"""Create deterministic, leakage-aware splits for dataset_Aya_ASL.

Run from any directory with:
    python scripts/create_grouped_splits.py

The script writes sidecar split manifests and leaves samples.csv unchanged.
Rows linked by a source video, local asset, or known source-scoped signer stay
in the same split. A shared source signer across the MS-ASL subset and full
MS-ASL records is treated as one signer group.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

SPLITS = ("train", "validation", "test")
DEFAULT_RATIOS = {"train": 0.70, "validation": 0.15, "test": 0.15}


class UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        left, right = self.find(left), self.find(right)
        if left == right:
            return
        if self.rank[left] < self.rank[right]:
            left, right = right, left
        self.parent[right] = left
        if self.rank[left] == self.rank[right]:
            self.rank[left] += 1


def read_csv(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return list(reader), list(reader.fieldnames or [])


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def signer_key(row: dict[str, str]) -> str:
    signer = row.get("signer_id", "").strip()
    if not signer or signer.lower() == "unknown":
        return ""
    source = row.get("source_dataset", "")
    if source in {"MS-ASL", "ASL_medical_subset_of_MS-ASL"}:
        source = "MS-ASL"
    return f"{source}:{signer}"


def assign_eligibility(rows: list[dict[str, str]]) -> tuple[list[bool], list[str]]:
    labels_by_asset: dict[str, set[str]] = defaultdict(set)
    rows_by_asset: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        asset = row.get("asset_id", "").strip()
        if asset:
            rows_by_asset[asset].append(index)
            labels_by_asset[asset].add(row.get("canonical_label", "").strip())

    conflicting_assets = {
        asset for asset, labels in labels_by_asset.items() if len(labels) > 1
    }
    keep_asset_row: dict[str, int] = {}
    for asset, indexes in rows_by_asset.items():
        candidates = [
            index
            for index in indexes
            if rows[index].get("media_status") == "present"
            and not rows[index].get("duplicate_of_sample_id", "").strip()
        ]
        if asset not in conflicting_assets and candidates:
            keep_asset_row[asset] = min(
                candidates, key=lambda i: rows[i].get("sample_id", "")
            )

    eligible: list[bool] = []
    reasons: list[str] = []
    for index, row in enumerate(rows):
        asset = row.get("asset_id", "").strip()
        if row.get("duplicate_of_sample_id", "").strip():
            eligible.append(False)
            reasons.append("exact_duplicate")
        elif row.get("quality_status") == "frame_count_mismatch":
            eligible.append(False)
            reasons.append("review_frame_count_mismatch")
        elif asset in conflicting_assets:
            eligible.append(False)
            reasons.append("asset_has_multiple_labels")
        elif row.get("media_status") != "present":
            eligible.append(False)
            reasons.append("media_not_present")
        elif asset and keep_asset_row.get(asset) != index:
            eligible.append(False)
            reasons.append("same_asset_already_kept")
        else:
            eligible.append(True)
            reasons.append("")
    return eligible, reasons


def build_groups(rows: list[dict[str, str]]) -> tuple[list[list[int]], dict[int, set[str]]]:
    union_find = UnionFind(len(rows))
    first_for_key: dict[tuple[str, str], int] = {}
    for index, row in enumerate(rows):
        keys = [
            ("video", row.get("source_video_key", "").strip()),
            ("asset", row.get("asset_id", "").strip()),
            ("signer", signer_key(row)),
        ]
        for kind, value in keys:
            if not value:
                continue
            key = (kind, value)
            if key in first_for_key:
                union_find.union(index, first_for_key[key])
            else:
                first_for_key[key] = index

    members: dict[int, list[int]] = defaultdict(list)
    for index in range(len(rows)):
        members[union_find.find(index)].append(index)
    groups = list(members.values())
    groups.sort(key=lambda indexes: min(rows[i].get("sample_id", "") for i in indexes))
    basis_by_group: dict[int, set[str]] = {}
    for group_number, indexes in enumerate(groups):
        bases: set[str] = set()
        for index in indexes:
            row = rows[index]
            if row.get("source_video_key", "").strip():
                bases.add("source_video_key")
            if row.get("asset_id", "").strip():
                bases.add("asset_id")
            if signer_key(row):
                bases.add("source_scoped_signer")
        basis_by_group[group_number] = bases
    return groups, basis_by_group


def group_id(rows: list[dict[str, str]], indexes: list[int]) -> str:
    sample_ids = sorted(rows[index].get("sample_id", "") for index in indexes)
    digest = hashlib.sha1("\n".join(sample_ids).encode("utf-8")).hexdigest()[:12]
    return f"grp_{digest}"


def make_split_assignments(
    rows: list[dict[str, str]], groups: list[list[int]], eligible: list[bool], seed: int
) -> dict[int, str]:
    labels = sorted({row.get("canonical_label", "") for row in rows})
    label_index = {label: index for index, label in enumerate(labels)}
    group_counts: list[list[int]] = []
    all_group_counts: list[list[int]] = []
    for indexes in groups:
        counts = [0] * len(labels)
        all_counts = [0] * len(labels)
        for index in indexes:
            label = rows[index].get("canonical_label", "")
            all_counts[label_index[label]] += 1
            if eligible[index]:
                counts[label_index[label]] += 1
        group_counts.append(counts)
        all_group_counts.append(all_counts)
    totals_by_label = [sum(counts[i] for counts in group_counts) for i in range(len(labels))]
    all_totals_by_label = [sum(counts[i] for counts in all_group_counts) for i in range(len(labels))]
    grand_total = sum(sum(counts) for counts in group_counts)
    all_grand_total = sum(len(indexes) for indexes in groups)
    ratios = [DEFAULT_RATIOS[split] for split in SPLITS]
    targets = [[ratios[s] * total for total in totals_by_label] for s in range(3)]
    size_targets = [ratios[s] * grand_total for s in range(3)]
    all_targets = [[ratios[s] * total for total in all_totals_by_label] for s in range(3)]
    all_size_targets = [ratios[s] * all_grand_total for s in range(3)]
    counts = [[0] * len(labels) for _ in SPLITS]
    all_counts = [[0] * len(labels) for _ in SPLITS]
    sizes = [0] * len(SPLITS)
    all_sizes = [0] * len(SPLITS)
    assignment: dict[int, int] = {}
    rng = random.Random(seed)

    def objective(test_counts: list[list[int]], test_sizes: list[int],
                  test_all_counts: list[list[int]], test_all_sizes: list[int]) -> float:
        score = 0.0
        for split_index in range(3):
            target_size = max(size_targets[split_index], 1.0)
            score += 0.40 * ((test_sizes[split_index] - size_targets[split_index]) / target_size) ** 2
            for label_i in range(len(labels)):
                target = targets[split_index][label_i]
                scale = max(target, 1.0)
                score += ((test_counts[split_index][label_i] - target) / scale) ** 2
                all_target = all_targets[split_index][label_i]
                all_scale = max(all_target, 1.0)
                score += 0.04 * ((test_all_counts[split_index][label_i] - all_target) / all_scale) ** 2
            all_size_target = max(all_size_targets[split_index], 1.0)
            score += 0.04 * ((test_all_sizes[split_index] - all_size_targets[split_index]) / all_size_target) ** 2
        return score

    rarity = [1.0 / max(total, 1) for total in totals_by_label]
    order = list(range(len(groups)))
    rng.shuffle(order)
    order.sort(
        key=lambda group_i: (
            sum(group_counts[group_i][i] * rarity[i] for i in range(len(labels))),
            sum(group_counts[group_i]),
        ),
        reverse=True,
    )

    for group_i in order:
        options = []
        for split_i in range(3):
            counts[split_i] = [
                counts[split_i][i] + group_counts[group_i][i]
                for i in range(len(labels))
            ]
            all_counts[split_i] = [all_counts[split_i][i] + all_group_counts[group_i][i] for i in range(len(labels))]
            sizes[split_i] += sum(group_counts[group_i])
            all_sizes[split_i] += len(groups[group_i])
            options.append(objective(counts, sizes, all_counts, all_sizes))
            sizes[split_i] -= sum(group_counts[group_i])
            all_sizes[split_i] -= len(groups[group_i])
            counts[split_i] = [
                counts[split_i][i] - group_counts[group_i][i]
                for i in range(len(labels))
            ]
            all_counts[split_i] = [all_counts[split_i][i] - all_group_counts[group_i][i] for i in range(len(labels))]
        best = min(range(3), key=lambda split_i: (options[split_i], split_i))
        assignment[group_i] = best
        sizes[best] += sum(group_counts[group_i])
        all_sizes[best] += len(groups[group_i])
        counts[best] = [counts[best][i] + group_counts[group_i][i] for i in range(len(labels))]
        all_counts[best] = [all_counts[best][i] + all_group_counts[group_i][i] for i in range(len(labels))]

    # Deterministic local search improves balance without splitting groups.
    current = objective(counts, sizes, all_counts, all_sizes)
    for _ in range(30000):
        group_i = rng.randrange(len(groups))
        old = assignment[group_i]
        new = rng.randrange(3)
        if old == new:
            continue
        size = sum(group_counts[group_i])
        all_size = len(groups[group_i])
        sizes[old] -= size
        sizes[new] += size
        all_sizes[old] -= all_size
        all_sizes[new] += all_size
        for label_i, value in enumerate(group_counts[group_i]):
            counts[old][label_i] -= value
            counts[new][label_i] += value
            all_counts[old][label_i] -= all_group_counts[group_i][label_i]
            all_counts[new][label_i] += all_group_counts[group_i][label_i]
        proposed = objective(counts, sizes, all_counts, all_sizes)
        if proposed < current:
            assignment[group_i] = new
            current = proposed
        else:
            sizes[old] += size
            sizes[new] -= size
            all_sizes[old] += all_size
            all_sizes[new] -= all_size
            for label_i, value in enumerate(group_counts[group_i]):
                counts[old][label_i] += value
                counts[new][label_i] -= value
                all_counts[old][label_i] += all_group_counts[group_i][label_i]
                all_counts[new][label_i] -= all_group_counts[group_i][label_i]
    return {group_i: SPLITS[split_i] for group_i, split_i in assignment.items()}


def main() -> None:
    dataset_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=dataset_root / "annotations" / "samples.csv")
    parser.add_argument("--output-dir", type=Path, default=dataset_root / "annotations")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows, _ = read_csv(args.input)
    eligible, exclusion_reasons = assign_eligibility(rows)
    groups, group_bases = build_groups(rows)
    assignments = make_split_assignments(rows, groups, eligible, args.seed)

    split_for_row: dict[int, str] = {}
    group_records: list[dict[str, object]] = []
    split_manifest: list[dict[str, object]] = []
    for group_i, indexes in enumerate(groups):
        split = assignments[group_i]
        gid = group_id(rows, indexes)
        labels = sorted({rows[i].get("canonical_label", "") for i in indexes})
        sources = sorted({rows[i].get("source_dataset", "") for i in indexes})
        for index in indexes:
            split_for_row[index] = split
            row = rows[index]
            split_manifest.append({
                "sample_id": row.get("sample_id", ""),
                "group_id": gid,
                "training_split": split,
                "grouping_basis": "|".join(sorted(group_bases[group_i])),
                "source_dataset": row.get("source_dataset", ""),
                "source_split": row.get("source_split", ""),
                "canonical_label": row.get("canonical_label", ""),
                "media_status": row.get("media_status", ""),
                "asset_id": row.get("asset_id", ""),
                "source_video_key": row.get("source_video_key", ""),
                "signer_group": signer_key(row),
                "training_eligible": str(eligible[index]).lower(),
                "exclusion_reason": exclusion_reasons[index],
            })
        group_records.append({
            "group_id": gid,
            "training_split": split,
            "sample_count": len(indexes),
            "training_eligible_count": sum(eligible[i] for i in indexes),
            "grouping_basis": "|".join(sorted(group_bases[group_i])),
            "source_datasets": "|".join(sources),
            "canonical_labels": "|".join(labels),
        })

    split_manifest.sort(key=lambda row: str(row["sample_id"]))
    write_csv(
        args.output_dir / "split_manifest.csv",
        split_manifest,
        ["sample_id", "group_id", "training_split", "grouping_basis", "source_dataset", "source_split", "canonical_label", "media_status", "asset_id", "source_video_key", "signer_group", "training_eligible", "exclusion_reason"],
    )
    write_csv(
        args.output_dir / "split_groups.csv",
        group_records,
        ["group_id", "training_split", "sample_count", "training_eligible_count", "grouping_basis", "source_datasets", "canonical_labels"],
    )

    totals: dict[str, dict[str, object]] = {}
    for split in SPLITS:
        indexes = [i for i in range(len(rows)) if split_for_row[i] == split]
        usable = [i for i in indexes if eligible[i]]
        totals[split] = {
            "rows": len(indexes),
            "groups": sum(assignments[group_i] == split for group_i in range(len(groups))),
            "training_eligible_rows": len(usable),
            "unique_training_assets": len({rows[i].get("asset_id", "") for i in usable if rows[i].get("asset_id", "")}),
            "rows_by_label": dict(sorted(Counter(rows[i].get("canonical_label", "") for i in indexes).items())),
            "training_eligible_rows_by_label": dict(sorted(Counter(rows[i].get("canonical_label", "") for i in usable).items())),
        }

    all_keys: dict[tuple[str, str], set[str]] = defaultdict(set)
    for index, row in enumerate(rows):
        for kind, value in (("video", row.get("source_video_key", "").strip()), ("asset", row.get("asset_id", "").strip()), ("signer", signer_key(row))):
            if value:
                all_keys[(kind, value)].add(split_for_row[index])
    leakage_keys = sum(len(splits) > 1 for splits in all_keys.values())

    report = {
        "dataset_name": "dataset_Aya_ASL",
        "created_by": "scripts/create_grouped_splits.py",
        "seed": args.seed,
        "split_ratios": DEFAULT_RATIOS,
        "grouping": ["source_video_key", "asset_id", "source-scoped signer_id"],
        "annotation_rows": len(rows),
        "groups": len(groups),
        "rows_with_local_unique_training_media": sum(eligible),
        "rows_excluded_from_training": len(rows) - sum(eligible),
        "excluded_rows_by_reason": dict(sorted(Counter(reason for reason in exclusion_reasons if reason).items())),
        "cross_split_group_leakage_keys": leakage_keys,
        "splits": totals,
        "limitations": [
            "The source corpus akasheroor_asl has no signer IDs, so its leakage control uses source_video_key and asset_id only.",
            "The 30 labels are imbalanced; very rare labels may be absent from validation or test after signer grouping.",
            "Rows without one locally readable video asset, duplicate-content rows, frame-count mismatch rows, and assets with multiple labels are excluded from training by the sidecar flag.",
            "Original source_split values are preserved in samples.csv; this sidecar supplies the pooled train/validation/test assignment.",
        ],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "split_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"annotation_rows": len(rows), "groups": len(groups), "leakage_keys": leakage_keys, "eligible_rows": sum(eligible), "split_rows": {key: value["rows"] for key, value in totals.items()}, "eligible_rows_by_split": {key: value["training_eligible_rows"] for key, value in totals.items()}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
