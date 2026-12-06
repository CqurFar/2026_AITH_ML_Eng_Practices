import math
from collections import Counter

import pytest
from src.models.sampler import PKBatchSampler


def test_pk_batch_sampler_yields_p_identities_times_k() -> None:
    labels = ["a"] * 3 + ["b"] + ["c"] * 5

    batch = next(iter(PKBatchSampler(labels, batch_size=6, p=3, k=2, seed=42)))

    counts = Counter(labels[index] for index in batch)
    assert len(batch) == 6
    assert len(counts) == 3
    assert all(count == 2 for count in counts.values())


def test_pk_batch_sampler_matches_baseline_step_count() -> None:
    labels = ["a"] * 3 + ["b"] * 2

    sampler = PKBatchSampler(labels, batch_size=4, p=2, k=2, seed=0)

    assert len(sampler) == math.ceil(len(labels) / 4)


def test_pk_batch_sampler_duplicates_singletons() -> None:
    sampler = PKBatchSampler(["only"], batch_size=2, p=1, k=2, seed=0)

    assert next(iter(sampler)) == [0, 0]


def test_pk_batch_sampler_is_seeded() -> None:
    labels = ["a", "a", "b", "b", "c", "c"]

    first = list(PKBatchSampler(labels, batch_size=4, p=2, k=2, seed=7))
    second = list(PKBatchSampler(labels, batch_size=4, p=2, k=2, seed=7))

    assert first == second


def test_pk_batch_sampler_rejects_invalid_shape() -> None:
    with pytest.raises(ValueError, match=r"p \* k"):
        PKBatchSampler(["a"], batch_size=3, p=2, k=2, seed=0)
