"""Tests for the WellClassifier model architecture."""

import pytest
import torch

from src.ml.train import WellClassifier


@pytest.fixture
def model():
    return WellClassifier(n_features=7, n_classes=3, hidden_dims=[32, 16])


def test_model_output_shape(model):
    """Output should have shape (batch, n_classes)."""
    x = torch.randn(16, 7)
    out = model(x)
    assert out.shape == (16, 3)


def test_model_single_sample(model):
    """Model should handle a single sample without error."""
    x = torch.randn(1, 7)
    model.eval()
    with torch.no_grad():
        out = model(x)
    assert out.shape == (1, 3)


def test_softmax_sums_to_one(model):
    """Softmax probabilities should sum to ~1."""
    model.eval()
    x = torch.randn(8, 7)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)
    sums = probs.sum(dim=1)
    assert torch.allclose(sums, torch.ones(8), atol=1e-5)


def test_model_gradient_flow(model):
    """Gradients should flow through all layers."""
    x = torch.randn(4, 7)
    y = torch.tensor([0, 1, 2, 1])
    loss = torch.nn.CrossEntropyLoss()(model(x), y)
    loss.backward()

    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"No gradient for {name}"
