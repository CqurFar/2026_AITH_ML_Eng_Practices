import pytest
import torch
from src.models.losses import batch_hard_triplet


def test_batch_hard_triplet_is_zero_for_separated_clusters() -> None:
    embedding = torch.tensor([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]])
    labels = torch.tensor([0, 0, 1, 1])

    assert batch_hard_triplet(embedding, labels, margin=0.3).item() == 0.0


def test_batch_hard_triplet_penalizes_overlapping_clusters() -> None:
    embedding = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5], [0.5, 0.5]])
    labels = torch.tensor([0, 0, 1, 1])

    assert batch_hard_triplet(embedding, labels, margin=0.3) > 0


def test_batch_hard_triplet_is_scale_invariant() -> None:
    embedding = torch.randn(4, 8)
    labels = torch.tensor([0, 0, 1, 1])

    assert torch.allclose(
        batch_hard_triplet(embedding, labels),
        batch_hard_triplet(embedding * 10, labels),
    )


def test_batch_hard_triplet_single_identity_is_zero_with_gradient() -> None:
    embedding = torch.randn(3, 4, requires_grad=True)

    loss = batch_hard_triplet(embedding, torch.zeros(3, dtype=torch.long))
    loss.backward()

    assert loss.item() == 0.0
    assert embedding.grad is not None
    assert torch.isfinite(embedding.grad).all()


@pytest.mark.parametrize(
    ("embedding", "labels"),
    [
        (torch.ones(4, 3, requires_grad=True), torch.tensor([0, 0, 1, 1])),
        (torch.randn(4, 3, requires_grad=True), torch.tensor([0, 0, 0, 0])),
        (torch.randn(2, 4, requires_grad=True), torch.tensor([0, 0])),
    ],
)
def test_batch_hard_triplet_degenerate_batches_have_finite_gradients(
    embedding: torch.Tensor, labels: torch.Tensor
) -> None:
    loss = batch_hard_triplet(embedding, labels)
    loss.backward()

    assert torch.isfinite(loss)
    assert embedding.grad is not None
    assert torch.isfinite(embedding.grad).all()


@pytest.mark.parametrize(
    ("embedding", "labels", "margin", "match"),
    [
        (torch.randn(3), torch.zeros(3, dtype=torch.long), 0.3, "embedding"),
        (torch.randn(3, 4), torch.zeros(2, dtype=torch.long), 0.3, "embedding"),
        (torch.randn(3, 4), torch.zeros(3, dtype=torch.long), -0.1, "margin"),
        (torch.randn(3, 4), torch.zeros(3, dtype=torch.long), float("nan"), "margin"),
    ],
)
def test_batch_hard_triplet_rejects_invalid_inputs(
    embedding: torch.Tensor, labels: torch.Tensor, margin: float, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        batch_hard_triplet(embedding, labels, margin=margin)
