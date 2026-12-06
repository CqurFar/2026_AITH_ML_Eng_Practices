from dataclasses import asdict, replace
from pathlib import Path

import pytest
from src.config import TrainingConfig
from src.experiments.variants import (
    VARIANTS,
    apply_overrides,
    variant_config,
)


def _base(tmp_path: Path) -> TrainingConfig:
    return replace(TrainingConfig(), artifacts_dir=tmp_path / "hw3")


def test_variants_are_baseline_cosine_and_unfrozen_blocks() -> None:
    assert [variant.name for variant in VARIANTS] == [
        "baseline",
        "cosine_head",
        "unfrozen_blocks",
    ]


def test_baseline_has_no_overrides() -> None:
    assert VARIANTS[0].overrides == {}


def test_apply_overrides_rejects_fixed_fields() -> None:
    with pytest.raises(ValueError, match="fixed"):
        apply_overrides({"seed": 1})


def test_apply_overrides_rejects_unknown_keys() -> None:
    with pytest.raises(ValueError, match="unknown"):
        apply_overrides({"learning_rate": 1e-3})


def test_variant_config_isolates_artifacts(tmp_path: Path) -> None:
    base = _base(tmp_path)

    config = variant_config(VARIANTS[1], base)

    assert config.artifacts_dir == base.artifacts_dir / "cosine_head"
    assert config.checkpoints_dir == config.artifacts_dir / "checkpoints"
    assert config.logs_dir == config.artifacts_dir / "logs"
    assert config.seed == base.seed
    assert config.n_folds == base.n_folds


def test_variants_differ_only_in_declared_overrides(tmp_path: Path) -> None:
    base = _base(tmp_path)
    baseline = asdict(base)
    path_fields = {"artifacts_dir", "checkpoints_dir", "logs_dir"}

    for variant in VARIANTS[1:]:
        changed = asdict(variant_config(variant, base))
        actual = {
            key
            for key, value in changed.items()
            if key not in path_fields and value != baseline[key]
        }
        assert actual == set(variant.overrides)
