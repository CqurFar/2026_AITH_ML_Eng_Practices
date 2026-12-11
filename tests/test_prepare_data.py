import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from PIL import Image, ImageOps
from src.config import ROOT, AuditConfig
from src.data.prepare_data import load_splits, main, prepare

from tests.helpers.synthetic_data import make_synthetic_dataset

METADATA_OUTPUTS = (
    "audit_report.json",
    "image_metadata.parquet",
    "duplicate_groups.json",
    "class_to_index.json",
    "splits_manifest.json",
)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256_json(value: object) -> str:
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _snapshot(directory: Path) -> dict[str, bytes]:
    return {
        path.relative_to(directory).as_posix(): path.read_bytes()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def test_audit_config_resolves_relative_path_overrides_from_repo_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    config = AuditConfig(data_dir=Path("custom/raw"), processed_dir=Path("custom/processed"))

    assert config.data_dir == ROOT / "custom/raw"
    assert config.processed_dir == ROOT / "custom/processed"


def test_audit_config_rejects_processed_directory_inside_raw_data(tmp_path: Path) -> None:
    raw = tmp_path / "raw"

    with pytest.raises(ValueError, match="overlap"):
        AuditConfig(data_dir=raw, processed_dir=raw / "processed")


def test_prepare_rejects_output_inside_raw_data_before_writing(tmp_path: Path) -> None:
    raw = make_synthetic_dataset(tmp_path / "raw", n_identities=1, images_per_identity=1)
    before = _snapshot(raw)

    with pytest.raises(ValueError, match="overlap"):
        prepare(raw, raw / "processed", seed=17, n_folds=2)

    assert _snapshot(raw) == before
    assert not (raw / "processed").exists()


def test_prepare_cli_uses_path_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw = make_synthetic_dataset(tmp_path / "raw", n_identities=1, images_per_identity=1)
    processed = tmp_path / "isolated" / "processed"
    monkeypatch.setattr(
        sys,
        "argv",
        ["prepare", "--data-dir", str(raw), "--processed-dir", str(processed)],
    )

    main()

    assert (processed / "audit_report.json").is_file()
    assert (processed / "splits_manifest.json").is_file()


def test_prepare_writes_all_metadata_outputs_and_parquet(tmp_path: Path) -> None:
    raw = make_synthetic_dataset(tmp_path / "raw", n_identities=2, images_per_identity=2)
    processed = tmp_path / "processed"

    prepare(raw, processed, seed=17, n_folds=2)

    assert all((processed / name).is_file() for name in METADATA_OUTPUTS)
    metadata = pl.read_parquet(processed / "image_metadata.parquet")
    assert metadata.columns == [
        "key",
        "split",
        "image",
        "width",
        "height",
        "mode",
        "format",
        "exif_orientation",
        "pixel_sha256",
        "dhash",
        "dhash_flipped",
    ]
    assert metadata["key"].to_list() == [
        "train/whale_0_0.png",
        "train/whale_0_1.png",
        "train/whale_1_0.png",
        "train/whale_1_1.png",
        "test/test_0.png",
        "test/test_1.png",
    ]


def test_prepare_class_map_is_sorted_and_excludes_new_whale(tmp_path: Path) -> None:
    raw = make_synthetic_dataset(tmp_path / "raw", n_identities=2, images_per_identity=1)
    Image.new("RGB", (24, 16), (1, 2, 3)).save(raw / "train" / "unknown.png")
    with (raw / "train.csv").open("a", encoding="utf-8", newline="") as file:
        csv.writer(file).writerow(["unknown.png", "new_whale"])

    prepare(raw, tmp_path / "processed", seed=17, n_folds=2)

    class_map = _read_json(tmp_path / "processed" / "class_to_index.json")
    assert class_map == {"whale_0": 0, "whale_1": 1}
    assert list(class_map) == ["whale_0", "whale_1"]


def test_prepare_records_exact_decoded_pixel_duplicate_groups(tmp_path: Path) -> None:
    raw = make_synthetic_dataset(tmp_path / "raw", n_identities=1, images_per_identity=2)
    first = raw / "train" / "whale_0_0.png"
    second = raw / "train" / "whale_0_1.png"
    second.write_bytes(first.read_bytes())
    processed = tmp_path / "processed"

    prepare(raw, processed, seed=17, n_folds=2)

    duplicates = _read_json(processed / "duplicate_groups.json")
    report = _read_json(processed / "audit_report.json")
    assert duplicates["exact_groups"] == [
        {
            "pixel_sha256": report["pixel_sha256"]["train/whale_0_0.png"],
            "images": ["train/whale_0_0.png", "train/whale_0_1.png"],
        }
    ]


def test_prepare_records_near_duplicate_candidates_without_modifying_raw_data(
    tmp_path: Path,
) -> None:
    raw = make_synthetic_dataset(tmp_path / "raw", n_identities=1, images_per_identity=2)
    before = _snapshot(raw)
    processed = tmp_path / "processed"

    prepare(raw, processed, seed=17, n_folds=2)

    duplicates = _read_json(processed / "duplicate_groups.json")
    assert duplicates["exact_groups"] == []
    assert len(duplicates["near_duplicate_candidates"]) == 6
    assert {
        "left": "train/whale_0_0.png",
        "right": "train/whale_0_1.png",
        "distance": 0,
    } in duplicates["near_duplicate_candidates"]
    assert _snapshot(raw) == before


def test_prepare_manifest_adds_content_class_and_duplicate_provenance(tmp_path: Path) -> None:
    raw = make_synthetic_dataset(tmp_path / "raw", n_identities=1, images_per_identity=2)
    processed = tmp_path / "processed"

    prepare(raw, processed, seed=17, n_folds=2)

    manifest = _read_json(processed / "splits_manifest.json")
    report = _read_json(processed / "audit_report.json")
    class_map = _read_json(processed / "class_to_index.json")
    duplicates = _read_json(processed / "duplicate_groups.json")
    with (raw / "train.csv").open(encoding="utf-8", newline="") as file:
        labels = sorted((row["Image"], row["Id"]) for row in csv.DictReader(file))

    assert manifest["version"] == 2
    assert manifest["fingerprint"] == _sha256_json({"labels": labels, "sha256": report["sha256"]})
    assert manifest["content_fingerprint"] == _sha256_json(
        {"labels": labels, "pixel_sha256": report["pixel_sha256"]}
    )
    assert manifest["class_map_hash"] == _sha256_json(class_map)
    assert manifest["duplicate_summary"] == {
        "exact_groups": len(duplicates["exact_groups"]),
        "near_duplicate_pairs": len(duplicates["near_duplicate_candidates"]),
    }


def test_prepare_bake_creates_hwc_uint8_tensors_and_crlf_preprocessing_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = make_synthetic_dataset(tmp_path / "raw", n_identities=1, images_per_identity=2)
    processed = tmp_path / "processed"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare",
            "--data-dir",
            str(raw),
            "--processed-dir",
            str(processed),
            "--bake",
        ],
    )

    main()

    assert all((processed / name).is_file() for name in METADATA_OUTPUTS)
    tensors = sorted((processed / "train").glob("*.npy"))
    assert [path.name for path in tensors] == ["whale_0_0.npy", "whale_0_1.npy"]
    for path in tensors:
        tensor = np.load(path, allow_pickle=False)
        assert tensor.shape == (256, 512, 3)
        assert tensor.dtype == np.uint8
    manifest = (processed / "train" / "preprocessing.json").read_bytes()
    assert manifest == (
        b"{\r\n"
        b'  "target_height": 256,\r\n'
        b'  "target_width": 512,\r\n'
        b'  "interpolation": "bilinear",\r\n'
        b'  "mean": [\r\n'
        b"    0.485,\r\n"
        b"    0.456,\r\n"
        b"    0.406\r\n"
        b"  ],\r\n"
        b'  "std": [\r\n'
        b"    0.229,\r\n"
        b"    0.224,\r\n"
        b"    0.225\r\n"
        b"  ]\r\n"
        b"}\r\n"
    )
    assert b"\n" not in manifest.replace(b"\r\n", b"")


def test_prepare_bake_applies_exif_orientation_rgb_and_letterboxing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = make_synthetic_dataset(tmp_path / "raw", n_identities=1, images_per_identity=1)
    source = Image.new("RGB", (4, 2))
    source.putdata(
        [
            (255, 0, 0),
            (0, 255, 0),
            (0, 0, 255),
            (255, 255, 0),
            (255, 0, 255),
            (0, 255, 255),
            (255, 255, 255),
            (0, 0, 0),
        ]
    )
    exif = Image.Exif()
    exif[274] = 6
    source.save(raw / "train" / "whale_0_0.png", exif=exif)
    processed = tmp_path / "processed"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare",
            "--data-dir",
            str(raw),
            "--processed-dir",
            str(processed),
            "--bake",
        ],
    )

    main()

    with Image.open(raw / "train" / "whale_0_0.png") as opened:
        oriented = ImageOps.exif_transpose(opened).convert("RGB")
    expected = Image.new("RGB", (512, 256))
    expected.paste(oriented.resize((128, 256), Image.Resampling.BILINEAR), (192, 0))
    stored = np.load(processed / "train" / "whale_0_0.npy", allow_pickle=False)
    np.testing.assert_array_equal(stored, np.asarray(expected))


def test_prepare_bake_rerun_is_byte_deterministic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = make_synthetic_dataset(tmp_path / "raw", n_identities=1, images_per_identity=2)
    processed = tmp_path / "processed"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare",
            "--data-dir",
            str(raw),
            "--processed-dir",
            str(processed),
            "--bake",
        ],
    )

    main()
    first = _snapshot(processed)
    main()
    second = _snapshot(processed)

    assert second == first


def test_load_splits_rebuilds_folds_without_writing(tmp_path: Path) -> None:
    raw = make_synthetic_dataset(tmp_path / "raw", n_identities=2, images_per_identity=2)
    processed = tmp_path / "processed"
    prepared = prepare(raw, processed, seed=17, n_folds=2)
    snapshot = _snapshot(processed)

    loaded = load_splits(raw, processed, seed=17, n_folds=2)

    assert _snapshot(processed) == snapshot
    assert [len(split.train) for split in loaded] == [len(split.train) for split in prepared]
    for split in loaded:
        assert split.train and split.known and split.unseen


def test_load_splits_rejects_seed_mismatch(tmp_path: Path) -> None:
    raw = make_synthetic_dataset(tmp_path / "raw", n_identities=2, images_per_identity=2)
    processed = tmp_path / "processed"
    prepare(raw, processed, seed=17, n_folds=2)

    with pytest.raises(ValueError, match="seed"):
        load_splits(raw, processed, seed=99, n_folds=2)


def test_load_splits_rejects_stale_manifest(tmp_path: Path) -> None:
    raw = make_synthetic_dataset(tmp_path / "raw", n_identities=2, images_per_identity=2)
    processed = tmp_path / "processed"
    prepare(raw, processed, seed=17, n_folds=2)
    # Drop a row so the labels no longer match the manifest fingerprint.
    (raw / "train.csv").write_text("Image,Id\nwhale_0_0.png,whale_0\n", encoding="utf-8")

    with pytest.raises(ValueError, match="stale"):
        load_splits(raw, processed, seed=17, n_folds=2)


def test_load_splits_requires_prepared_manifest(tmp_path: Path) -> None:
    raw = make_synthetic_dataset(tmp_path / "raw", n_identities=2, images_per_identity=2)

    with pytest.raises(ValueError, match="prepare"):
        load_splits(raw, tmp_path / "processed", seed=17, n_folds=2)
