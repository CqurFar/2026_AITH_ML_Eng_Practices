import math

import torch
from torch import Tensor
from torch.nn import functional as F


def batch_hard_triplet(embedding: Tensor, labels: Tensor, margin: float = 0.3) -> Tensor:
    """Batch-hard triplet loss over L2-normalized embeddings."""
    if embedding.ndim != 2 or labels.ndim != 1 or embedding.shape[0] != labels.shape[0]:
        raise ValueError("embedding must be (N, D) and labels must be (N,)")
    if not math.isfinite(margin) or margin < 0:
        raise ValueError("margin must be finite and nonnegative")
    if labels.unique().numel() < 2:
        return embedding.sum() * 0.0
    normalized = F.normalize(embedding, dim=1)
    distances = torch.cdist(normalized, normalized)
    same = labels[:, None] == labels[None, :]
    positive = distances.masked_fill(~same, 0.0).max(dim=1).values
    negative = distances.masked_fill(same, float("inf")).min(dim=1).values
    return F.relu(positive - negative + margin).mean()
