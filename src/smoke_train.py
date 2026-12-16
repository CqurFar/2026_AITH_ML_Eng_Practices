from __future__ import annotations

import argparse
import csv
import json
import random
import tempfile
from dataclasses import replace
from pathlib import Path

from PIL import Image

from src.config import PreprocessingConfig, TrainingConfig, training_config
from src.data.prepare_data import prepare
from src.experiments.gitlab_tracking import (
    log_smoke_run,
    register_model_version,
    smoke_params,
)
from src.models.model_building import train
from src.preprocessing.bake import bake, train_records

ROOT = Path(__file__).resolve().parents[1]


def make_smoke_dataset(root: Path, seed: int = 42) -> Path:
    root = Path(root)
    (root / "train").mkdir(parents=True, exist_ok=True)
    (root / "test").mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    def write_image(folder: str, name: str) -> None:
        pixels = bytes(rng.randrange(256) for _ in range(32 * 32 * 3))
        Image.frombytes("RGB", (32, 32), pixels).save(root / folder / name)

    rows: list[tuple[str, str]] = []
    for identity in range(4):
        for index in range(2):
            name = f"whale_{identity}_{index}.png"
            write_image("train", name)
            rows.append((name, f"whale_{identity}"))
    for index in range(4):
        name = f"new_whale_{index}.png"
        write_image("train", name)
        rows.append((name, "new_whale"))
    with (root / "train.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Image", "Id"])
        writer.writerows(rows)
    test_names = ["test_0.png", "test_1.png"]
    for name in test_names:
        write_image("test", name)
    with (root / "sample_submission.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Image", "Id"])
        writer.writerows((name, "new_whale") for name in test_names)
    return root


def smoke_config(
    raw_dir: Path, processed_dir: Path, artifacts_dir: Path, seed: int = 42
) -> TrainingConfig:
    base = training_config(
        data_dir=raw_dir, processed_dir=processed_dir, artifacts_dir=artifacts_dir
    )
    return replace(
        base,
        seed=seed,
        n_folds=2,
        epochs=1,
        batch_size=4,
        num_workers=0,
        pin_memory=False,
        prefetch_factor=2,
        pretrained=False,
        augment_on_device=False,
        dropout=0.0,
        label_smoothing=0.0,
        unfrozen_blocks=1,
    )


def run_smoke(
    artifacts_dir: Path | None = None,
    *,
    seed: int = 42,
    tracking_dir: Path | None = None,
) -> dict[str, object]:
    artifacts_dir = (artifacts_dir or ROOT / "artifacts" / "hw5").resolve()
    tracking_dir = tracking_dir or ROOT / "mlruns"
    with tempfile.TemporaryDirectory(prefix="hw5-smoke-") as temporary:
        raw_dir = Path(temporary) / "raw"
        processed_dir = Path(temporary) / "processed"
        make_smoke_dataset(raw_dir, seed=seed)
        splits = prepare(raw_dir, processed_dir, seed=seed, n_folds=2)
        preprocessing = PreprocessingConfig(data_dir=raw_dir, train_dir=processed_dir / "train")
        bake(train_records(preprocessing), preprocessing)
        config = smoke_config(raw_dir, processed_dir, artifacts_dir, seed=seed)
        metrics = train(config, splits)
        run_dir = config.artifacts_dir / "runs" / str(metrics["run_id"])
        artifacts = [
            run_dir / "model.pkl",
            config.artifacts_dir / "metrics.json",
            run_dir / "oof.json",
        ]
        mlflow_run_id = log_smoke_run(config, metrics, artifacts, tracking_dir=tracking_dir)
        model_version = register_model_version(smoke_params(config, metrics), metrics, artifacts)
    return {
        "mlflow_run_id": mlflow_run_id,
        "model_version": model_version,
        "map_at_5": metrics["map_at_5"],
        "metrics_path": str(config.artifacts_dir / "metrics.json"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = run_smoke(args.artifacts_dir, seed=args.seed)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
