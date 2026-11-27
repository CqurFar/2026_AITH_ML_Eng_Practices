from __future__ import annotations

import hashlib
import struct
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def inspect_image(path: Path, split: str) -> dict[str, object]:
    with Image.open(path) as opened:
        image_format = opened.format
        mode = opened.mode
        orientation = int(opened.getexif().get(274, 1))
        image = ImageOps.exif_transpose(opened).convert("RGB")
        return {
            "key": f"{split}/{path.name}",
            "split": split,
            "image": path.name,
            "width": image.width,
            "height": image.height,
            "mode": mode,
            "format": image_format,
            "exif_orientation": orientation,
            "pixel_sha256": hashlib.sha256(
                struct.pack(">II", image.width, image.height) + image.tobytes()
            ).hexdigest(),
            "dhash": difference_hash(image),
            "dhash_flipped": difference_hash(image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)),
        }


def difference_hash(image: Image.Image) -> str:
    small = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = small.tobytes()
    value = 0
    for row in range(8):
        for column in range(8):
            value = (value << 1) | int(pixels[row * 9 + column] > pixels[row * 9 + column + 1])
    return f"{value:016x}"


def hamming_distance(left: str, right: str) -> int:
    return (int(left, 16) ^ int(right, 16)).bit_count()


def near_duplicate_candidates(
    rows: list[dict[str, object]], threshold: int = 6
) -> list[dict[str, object]]:
    ordered = sorted(rows, key=lambda row: str(row["key"]))
    if threshold < 0:
        return []
    variants = [(int(str(row["dhash"]), 16), int(str(row["dhash_flipped"]), 16)) for row in ordered]
    if threshold >= 64:
        pairs = combinations(range(len(ordered)), 2)
    else:
        band_count = threshold + 1
        band_size, extra = divmod(64, band_count)
        bands = []
        start = 0
        for index in range(band_count):
            size = band_size + (index < extra)
            bands.append((start, (1 << size) - 1))
            start += size

        # A close pair must match one of threshold + 1 disjoint bands exactly.
        normal = np.array([hashes[0] for hashes in variants], dtype=np.uint64)
        flipped = np.array([hashes[1] for hashes in variants], dtype=np.uint64)
        values = np.concatenate((normal, flipped))
        entry_rows = np.tile(np.arange(len(ordered)), 2)
        unique_pairs = set()
        for shift, mask in bands:
            keys = (values >> shift) & mask
            order = np.argsort(keys, kind="stable")
            sorted_keys = keys[order]
            boundaries = np.flatnonzero(sorted_keys[1:] != sorted_keys[:-1]) + 1
            for entries in np.split(order, boundaries):
                bucket_rows = np.unique(entry_rows[entries])
                chunks = [
                    bucket_rows[start : start + 256] for start in range(0, len(bucket_rows), 256)
                ]
                for left_block, left in enumerate(chunks):
                    for right_block in range(left_block, len(chunks)):
                        right = chunks[right_block]
                        if left_block == right_block:
                            first, second = np.triu_indices(len(left), 1)
                            left_rows, right_rows = left[first], left[second]
                        else:
                            left_rows = np.repeat(left, len(right))
                            right_rows = np.tile(right, len(left))
                        distance = np.bitwise_count(normal[left_rows] ^ normal[right_rows])
                        distance = np.minimum(
                            distance, np.bitwise_count(normal[left_rows] ^ flipped[right_rows])
                        )
                        distance = np.minimum(
                            distance, np.bitwise_count(flipped[left_rows] ^ normal[right_rows])
                        )
                        distance = np.minimum(
                            distance, np.bitwise_count(flipped[left_rows] ^ flipped[right_rows])
                        )
                        for match in np.flatnonzero(distance <= threshold):
                            unique_pairs.add((int(left_rows[match]), int(right_rows[match])))
        pairs = sorted(unique_pairs)

    candidates = []
    for left_index, right_index in pairs:
        left_hashes = variants[left_index]
        right_hashes = variants[right_index]
        distance = min((left ^ right).bit_count() for left in left_hashes for right in right_hashes)
        if distance <= threshold:
            candidates.append(
                {
                    "left": ordered[left_index]["key"],
                    "right": ordered[right_index]["key"],
                    "distance": distance,
                }
            )
    return candidates
