from collections.abc import Mapping
from dataclasses import dataclass, replace

from src.config import TrainingConfig

FIXED_FIELDS = frozenset(
    {
        "data_dir",
        "processed_dir",
        "artifacts_dir",
        "checkpoints_dir",
        "logs_dir",
        "train_dir",
        "seed",
        "n_folds",
    }
)


@dataclass(frozen=True, slots=True)
class Variant:
    name: str
    description: str
    overrides: Mapping[str, object]


VARIANTS: tuple[Variant, ...] = (
    Variant("baseline", "baseline: MobileNetV3-Small + linear head", {}),
    Variant(
        "cosine_head",
        "cosine head on MobileNetV3-Small (scale 16 default, no margin)",
        {"head": "cosine"},
    ),
    Variant(
        "pk_triplet",
        "P×K identity sampler (32×2) + batch-hard triplet (margin 0.3, weight 0.2)",
        {"sampler": "pk", "triplet_weight": 0.2},
    ),
)


def apply_overrides(overrides: Mapping[str, object]) -> dict[str, object]:
    unknown = set(overrides) - set(TrainingConfig.__dataclass_fields__)
    if unknown:
        raise ValueError(f"unknown overrides: {sorted(unknown)}")
    fixed = set(overrides) & FIXED_FIELDS
    if fixed:
        raise ValueError(f"cannot override fixed fields: {sorted(fixed)}")
    return dict(overrides)


def variant_config(variant: Variant, base: TrainingConfig) -> TrainingConfig:
    artifacts_dir = base.artifacts_dir / variant.name
    return replace(
        base,
        **apply_overrides(variant.overrides),
        artifacts_dir=artifacts_dir,
        checkpoints_dir=artifacts_dir / "checkpoints",
        logs_dir=artifacts_dir / "logs",
    )
