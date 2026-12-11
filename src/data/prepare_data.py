import argparse
import json
from collections import defaultdict
from pathlib import Path

import polars as pl

from src.config import AuditConfig, PreprocessingConfig, _reject_overlap
from src.data import Split, audit_data, build_folds, load_records
from src.data.metadata import near_duplicate_candidates
from src.steps import step
from src.utils import fingerprint, read_json, write_json_atomic


def _persist_manifest(path: Path, manifest: dict[str, object]) -> None:
    text = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    try:
        if path.read_text(encoding="utf-8") == text:
            return
    except (FileNotFoundError, UnicodeDecodeError):
        pass
    write_json_atomic(path, manifest)


def load_splits(data_dir: Path, processed_dir: Path, seed: int, n_folds: int) -> list[Split]:
    """Rebuild the frozen folds from the prepared manifest, without writing."""
    manifest_path = processed_dir / "splits_manifest.json"
    report_path = processed_dir / "audit_report.json"
    if not manifest_path.is_file() or not report_path.is_file():
        raise ValueError("Prepared splits are missing; run prepare first")
    manifest = read_json(manifest_path)
    if manifest.get("seed") != seed or manifest.get("n_folds") != n_folds:
        raise ValueError("splits manifest does not match seed/n_folds")
    report = read_json(report_path)
    records = load_records(data_dir, report)
    expected = fingerprint(
        {
            "labels": sorted((record.image, record.identity) for record in records),
            "sha256": report["sha256"],
        }
    )
    if manifest.get("fingerprint") != expected:
        raise ValueError("splits manifest is stale; re-run prepare")
    splits, _conflicts, _unknown = build_folds(records, seed, n_folds)
    return splits


def prepare(data_dir: Path, processed_dir: Path, seed: int, n_folds: int) -> list[Split]:
    if n_folds < 2:
        raise ValueError("n_folds must be at least 2")
    _reject_overlap(data_dir, [processed_dir])
    report = audit_data(data_dir, processed_dir / "audit_report.json")
    records = load_records(data_dir, report)
    pl.DataFrame(report["metadata"]).write_parquet(processed_dir / "image_metadata.parquet")

    by_pixel_digest: dict[str, list[str]] = defaultdict(list)
    for key, digest in report["pixel_sha256"].items():
        by_pixel_digest[digest].append(key)
    exact_groups = [
        {"pixel_sha256": digest, "images": sorted(by_pixel_digest[digest])}
        for digest in sorted(by_pixel_digest)
        if len(by_pixel_digest[digest]) > 1
    ]
    near_duplicates = near_duplicate_candidates(report["metadata"])
    duplicates = {
        "exact_groups": exact_groups,
        "near_duplicate_candidates": near_duplicates,
    }
    write_json_atomic(processed_dir / "duplicate_groups.json", duplicates)

    class_to_index = {
        identity: index
        for index, identity in enumerate(
            sorted({record.identity for record in records if record.identity != "new_whale"})
        )
    }
    write_json_atomic(processed_dir / "class_to_index.json", class_to_index, sort_keys=True)

    fingerprint_data = {
        "labels": sorted((record.image, record.identity) for record in records),
        "sha256": report["sha256"],
    }
    data_fingerprint = fingerprint(fingerprint_data)
    content_fingerprint = fingerprint(
        {"labels": fingerprint_data["labels"], "pixel_sha256": report["pixel_sha256"]}
    )
    splits, conflicts, unknown_duplicates = build_folds(records, seed, n_folds)
    manifest = {
        "version": 2,
        "fingerprint": data_fingerprint,
        "content_fingerprint": content_fingerprint,
        "class_map_hash": fingerprint(class_to_index),
        "duplicate_summary": {
            "exact_groups": len(exact_groups),
            "near_duplicate_pairs": len(near_duplicates),
        },
        "seed": seed,
        "n_folds": n_folds,
        "conflicting_digests": {
            digest: {record.image: record.identity for record in group}
            for digest, group in conflicts.items()
        },
        "duplicate_new_whale": [record.image for record in unknown_duplicates],
        "folds": [
            {
                "train": [record.image for record in split.train],
                "known": [record.image for record in split.known],
                "unseen": [
                    record.image for record in split.unseen if record.identity != "new_whale"
                ],
                "new_whale": [
                    record.image for record in split.unseen if record.identity == "new_whale"
                ],
                "excluded": [record.image for record in split.excluded],
            }
            for split in splits
        ],
    }
    _persist_manifest(processed_dir / "splits_manifest.json", manifest)
    return splits


@step("folds manifest")
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--processed-dir", type=Path)
    parser.add_argument("--bake", action="store_true")
    args = parser.parse_args()
    config = AuditConfig(data_dir=args.data_dir, processed_dir=args.processed_dir)
    splits = prepare(config.data_dir, config.processed_dir, config.seed, config.n_folds)
    for fold, split in enumerate(splits, start=1):
        new_whales = sum(record.identity == "new_whale" for record in split.unseen)
        print(
            f"Fold {fold}: train={len(split.train)}, known={len(split.known)}, "
            f"unseen_identity={len(split.unseen) - new_whales}, new_whale={new_whales}, "
            f"excluded={len(split.excluded)}"
        )
    if args.bake:
        from src.preprocessing.bake import _train_records, bake

        preprocessing_config = PreprocessingConfig(
            data_dir=config.data_dir,
            train_dir=config.processed_dir / "train",
        )
        count = bake(_train_records(preprocessing_config), preprocessing_config)
        print(f"baked {count} images to {preprocessing_config.train_dir}")


if __name__ == "__main__":
    main()
