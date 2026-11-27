import csv
import hashlib
import struct
from pathlib import Path

import pytest
from PIL import Image, ImageOps
from src.data import audit_data, build_folds, load_records
from src.data.metadata import (
    hamming_distance,
    inspect_image,
    near_duplicate_candidates,
)


def _pixel_digest(image: Image.Image) -> str:
    return hashlib.sha256(
        struct.pack(">II", image.width, image.height) + image.tobytes()
    ).hexdigest()


def _write_dataset(
    root: Path, train: list[tuple[str, str, Image.Image]], test: list[tuple[str, Image.Image]]
) -> Path:
    for folder in ("train", "test"):
        (root / folder).mkdir(parents=True)
    with (root / "train.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Image", "Id"])
        writer.writerows((name, identity) for name, identity, _ in train)
    with (root / "sample_submission.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Image", "Id"])
        writer.writerows((name, "new_whale") for name, _ in test)
    for name, _, image in train:
        image.save(root / "train" / name)
    for name, image in test:
        image.save(root / "test" / name)
    return root


def test_inspect_image_applies_exif_transpose_and_hashes_canonical_rgb(tmp_path: Path) -> None:
    source = Image.new("L", (4, 2), 128)
    exif = Image.Exif()
    exif[274] = 6
    path = tmp_path / "oriented.png"
    source.save(path, format="PNG", exif=exif)
    with Image.open(path) as opened:
        canonical = ImageOps.exif_transpose(opened).convert("RGB")

    metadata = inspect_image(path, "train")

    assert metadata["key"] == "train/oriented.png"
    assert metadata["split"] == "train"
    assert metadata["image"] == "oriented.png"
    assert metadata["width"] == 2
    assert metadata["height"] == 4
    assert metadata["mode"] == "L"
    assert metadata["format"] == "PNG"
    assert metadata["exif_orientation"] == 6
    assert metadata["pixel_sha256"] == _pixel_digest(canonical)
    assert metadata["dhash"] == "0000000000000000"
    assert metadata["dhash_flipped"] == "0000000000000000"


def test_same_pixels_in_different_encodings_have_the_same_pixel_hash(tmp_path: Path) -> None:
    pixels = Image.new("RGB", (3, 2))
    pixels.putdata(
        [
            (255, 0, 0),
            (0, 255, 0),
            (0, 0, 255),
            (255, 255, 255),
            (0, 0, 0),
            (20, 40, 60),
        ]
    )
    png_path = tmp_path / "pixels.png"
    bmp_path = tmp_path / "pixels.bmp"
    pixels.save(png_path)
    pixels.save(bmp_path)

    png = inspect_image(png_path, "train")
    bmp = inspect_image(bmp_path, "train")

    expected = _pixel_digest(pixels)
    assert png["pixel_sha256"] == expected
    assert bmp["pixel_sha256"] == expected
    assert png["dhash"] == bmp["dhash"]
    assert png["dhash_flipped"] == bmp["dhash_flipped"]


def test_pixel_digest_includes_canonical_dimensions(tmp_path: Path) -> None:
    values = [
        (255, 0, 0),
        (0, 255, 0),
        (0, 0, 255),
        (255, 255, 255),
        (0, 0, 0),
        (20, 40, 60),
    ]
    row = Image.new("RGB", (1, 6))
    row.putdata(values)
    grid = Image.new("RGB", (2, 3))
    grid.putdata(values)
    row_path = tmp_path / "row.png"
    grid_path = tmp_path / "grid.png"
    row.save(row_path)
    grid.save(grid_path)

    row_metadata = inspect_image(row_path, "train")
    grid_metadata = inspect_image(grid_path, "train")

    assert row.tobytes() == grid.tobytes()
    assert row_metadata["pixel_sha256"] == _pixel_digest(row)
    assert grid_metadata["pixel_sha256"] == _pixel_digest(grid)
    assert row_metadata["pixel_sha256"] != grid_metadata["pixel_sha256"]


def test_reencoded_exact_duplicates_share_digest_and_fold_cohort(tmp_path: Path) -> None:
    duplicate = Image.new("RGB", (8, 6), (30, 60, 90))
    other_a = Image.new("RGB", (8, 6), (90, 60, 30))
    other_b = Image.new("RGB", (8, 6), (10, 20, 30))
    root = _write_dataset(
        tmp_path / "dataset",
        [
            ("a.png", "whale_a", duplicate),
            ("a_copy.bmp", "whale_a", duplicate),
            ("a_other.png", "whale_a", other_a),
            ("b.png", "whale_b", other_b),
        ],
        [("test.png", Image.new("RGB", (8, 6), (1, 2, 3)))],
    )

    report = audit_data(root)
    records = {record.image: record for record in load_records(root, report)}

    assert report["issues"] == []
    assert report["sha256"]["train/a.png"] != report["sha256"]["train/a_copy.bmp"]
    assert report["pixel_sha256"]["train/a.png"] == report["pixel_sha256"]["train/a_copy.bmp"]
    assert records["a.png"].digest == records["a_copy.bmp"].digest
    assert records["a.png"].digest == report["pixel_sha256"]["train/a.png"]

    splits, _, _ = build_folds(list(records.values()), seed=42, n_folds=2)
    for split in splits:
        cohorts = (split.train, split.known, split.unseen, split.excluded)
        duplicate_cohorts = [
            index
            for index, cohort in enumerate(cohorts)
            if {record.image for record in cohort} & {"a.png", "a_copy.bmp"}
        ]
        assert len(duplicate_cohorts) == 1
        assert {record.image for record in cohorts[duplicate_cohorts[0]]} >= {
            "a.png",
            "a_copy.bmp",
        }


def test_near_duplicate_candidates_are_thresholded_and_deterministic() -> None:
    rows = [
        {
            "key": "train/base.png",
            "dhash": "0000000000000000",
            "dhash_flipped": "0000000000000000",
        },
        {
            "key": "train/near.png",
            "dhash": "000000000000000f",
            "dhash_flipped": "000000000000000f",
        },
        {
            "key": "train/far.png",
            "dhash": "ffffffffffffffff",
            "dhash_flipped": "ffffffffffffffff",
        },
    ]
    expected = [
        {"left": "train/base.png", "right": "train/near.png", "distance": 4},
    ]

    assert hamming_distance("000f", "00ff") == 4
    assert near_duplicate_candidates(rows) == expected
    assert near_duplicate_candidates(list(reversed(rows))) == expected
    assert near_duplicate_candidates(rows, threshold=3) == []


def test_near_duplicate_candidates_compare_flipped_hashes() -> None:
    rows = [
        {"key": "train/left.png", "dhash": "0000000000000000", "dhash_flipped": "0000000000000000"},
        {
            "key": "train/mirror.png",
            "dhash": "ffffffffffffffff",
            "dhash_flipped": "0000000000000000",
        },
    ]

    assert near_duplicate_candidates(rows) == [
        {"left": "train/left.png", "right": "train/mirror.png", "distance": 0},
    ]


@pytest.mark.parametrize("suffix", ["png", "bmp"])
def test_audit_reports_train_test_duplicates_by_file_or_decoded_pixels(
    tmp_path: Path, suffix: str
) -> None:
    pixels = Image.new("RGB", (8, 6), (30, 60, 90))
    root = _write_dataset(
        tmp_path / "dataset",
        [("source.png", "whale_a", pixels)],
        [(f"copy.{suffix}", pixels)],
    )

    report = audit_data(root)

    assert (
        report["pixel_sha256"]["train/source.png"] == report["pixel_sha256"][f"test/copy.{suffix}"]
    )
    assert (report["sha256"]["train/source.png"] == report["sha256"][f"test/copy.{suffix}"]) is (
        suffix == "png"
    )
    assert report["issues"] == [f"train/test duplicate: test/copy.{suffix}"]
    assert [row["key"] for row in report["metadata"]] == [
        "train/source.png",
        f"test/copy.{suffix}",
    ]


def test_audit_records_decompression_bomb_as_an_issue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _write_dataset(
        tmp_path / "dataset",
        [("train.png", "whale_a", Image.new("RGB", (8, 6), "red"))],
        [("test.png", Image.new("RGB", (8, 6), "blue"))],
    )
    real_open = Image.open

    def guarded_open(path, *args, **kwargs):
        if Path(path).name == "train.png":
            raise Image.DecompressionBombError
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(Image, "open", guarded_open)

    report = audit_data(root)

    assert "train/train.png" in report["sha256"]
    assert "train/train.png" not in report["pixel_sha256"]
    assert "unreadable: train/train.png (DecompressionBombError)" in report["issues"]
