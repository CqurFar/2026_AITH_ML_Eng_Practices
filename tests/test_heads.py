import pytest
import torch
from src.models.heads import CosineHead
from src.models.model_building import make_model
from torch import nn
from torch.nn import functional as F


def test_cosine_head_returns_scaled_normalized_logits() -> None:
    head = CosineHead(4, 3, scale=10.0)
    features = torch.randn(5, 4)
    logits = head(features)
    expected = 10.0 * F.normalize(features, dim=1) @ F.normalize(head.weight, dim=1).T
    assert logits.shape == (5, 3)
    assert torch.allclose(logits, expected)


def test_cosine_head_has_no_bias() -> None:
    assert not hasattr(CosineHead(4, 3), "bias")


@pytest.mark.parametrize("scale", [0.0, -1.0, float("nan"), float("inf")])
def test_cosine_head_rejects_invalid_scale(scale: float) -> None:
    with pytest.raises(ValueError, match="scale"):
        CosineHead(4, 3, scale=scale)


def test_cosine_head_logits_are_bounded_by_scale() -> None:
    head = CosineHead(4, 3, scale=10.0)
    logits = head(torch.randn(5, 4))
    assert logits.abs().max() <= 10.0 + 1e-5


def test_make_model_replaces_only_the_classifier_head() -> None:
    linear = make_model(3)
    cosine = make_model(3, head="cosine", head_scale=8.0)
    assert isinstance(linear.classifier[-1], nn.Linear)
    assert isinstance(cosine.classifier[-1], CosineHead)
    assert cosine.classifier[-1].weight.shape == (3, cosine.classifier[0].out_features)


def test_make_model_cosine_head_backpropagates() -> None:
    model = make_model(3, head="cosine", head_scale=8.0)
    logits = model(torch.randn(2, 3, 32, 32))
    logits.sum().backward()
    assert model.classifier[-1].weight.grad is not None


def test_make_model_rejects_unknown_head() -> None:
    with pytest.raises(ValueError, match="head"):
        make_model(3, head="arcface")
