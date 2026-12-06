import math
import random
from collections import defaultdict
from collections.abc import Iterator, Sequence

from torch.utils.data import Sampler


class PKBatchSampler(Sampler[list[int]]):
    """Sample P identities with K images each, keeping the baseline step count."""

    def __init__(
        self,
        labels: Sequence[str],
        batch_size: int,
        p: int,
        k: int,
        seed: int,
    ) -> None:
        if batch_size < 1 or p < 1 or k < 2:
            raise ValueError("batch_size and p must be positive and k must be at least 2")
        if p * k != batch_size:
            raise ValueError("p * k must equal batch_size")
        if not labels:
            raise ValueError("labels must not be empty")
        self.batch_size = batch_size
        self.p = p
        self.k = k
        self._indices: dict[str, list[int]] = defaultdict(list)
        for index, label in enumerate(labels):
            self._indices[label].append(index)
        self._identities = list(self._indices)
        self._batches = math.ceil(len(labels) / batch_size)
        self._rng = random.Random(seed)

    def __len__(self) -> int:
        return self._batches

    def __iter__(self) -> Iterator[list[int]]:
        for _ in range(self._batches):
            identities = self._rng.sample(self._identities, min(self.p, len(self._identities)))
            while len(identities) < self.p:
                identities.append(self._rng.choice(self._identities))
            batch: list[int] = []
            for identity in identities:
                indices = self._indices[identity]
                if len(indices) >= self.k:
                    batch.extend(self._rng.sample(indices, self.k))
                else:
                    batch.extend(self._rng.choice(indices) for _ in range(self.k))
            self._rng.shuffle(batch)
            yield batch
