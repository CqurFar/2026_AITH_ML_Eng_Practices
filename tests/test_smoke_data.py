from pathlib import Path

from src.config import PreprocessingConfig
from src.data.prepare_data import prepare
from src.preprocessing.bake import _train_records, bake
from src.preprocessing.transforms import PREPROCESSING_MANIFEST
from src.smoke_train import make_smoke_dataset


def test_smoke_dataset_builds_folds_with_all_cohorts(tmp_path: Path) -> None:
    raw = make_smoke_dataset(tmp_path / "raw", seed=42)

    splits = prepare(raw, tmp_path / "processed", seed=42, n_folds=2)

    assert len(splits) == 2
    for split in splits:
        assert split.train and split.known
        unseen_identities = {
            record.identity for record in split.unseen if record.identity != "new_whale"
        }
        assert len(unseen_identities) >= 2
        assert sum(record.identity == "new_whale" for record in split.unseen) >= 2


def test_smoke_dataset_bakes_all_training_images(tmp_path: Path) -> None:
    raw = make_smoke_dataset(tmp_path / "raw", seed=42)
    processed = tmp_path / "processed"
    preprocessing = PreprocessingConfig(data_dir=raw, train_dir=processed / "train")

    count = bake(_train_records(preprocessing), preprocessing)

    assert count == 12
    assert (processed / "train" / PREPROCESSING_MANIFEST).is_file()
    assert len(list((processed / "train").glob("*.npy"))) == 12
