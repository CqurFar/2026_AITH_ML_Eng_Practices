from __future__ import annotations

import hashlib
import struct
from itertools import combinations
from pathlib import Path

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
    candidates = []
    for left, right in combinations(ordered, 2):
        distance = min(
            hamming_distance(str(left["dhash"]), str(right["dhash"])),
            hamming_distance(str(left["dhash"]), str(right["dhash_flipped"])),
            hamming_distance(str(left["dhash_flipped"]), str(right["dhash"])),
            hamming_distance(str(left["dhash_flipped"]), str(right["dhash_flipped"])),
        )
        if distance <= threshold:
            candidates.append({"left": left["key"], "right": right["key"], "distance": distance})
    return candidates
