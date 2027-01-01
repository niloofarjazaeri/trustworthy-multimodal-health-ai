import numpy as np
import pytest
import torch

from healthai.corrupt import SCENARIOS, corrupt
from healthai.models import KINDS, HeartRateModel, legendre_kernel


@pytest.mark.parametrize("kind", KINDS)
def test_every_parameter_gets_a_gradient(kind):
    model = HeartRateModel(kind)
    out = model(torch.randn(4, 1, 512), torch.randn(4, 3, 256))
    assert out.shape == (4,)
    out.sum().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())


def test_masked_sensor_cannot_affect_the_output():
    model = HeartRateModel("fusion_lmu").eval()
    ppg, acc = torch.randn(2, 1, 512), torch.randn(2, 3, 256)
    mask = torch.tensor([[0.0, 1.0]] * 2)
    torch.testing.assert_close(model(ppg, acc, mask), model(ppg * 0 + 5, acc, mask))


def test_legendre_memory_reconstructs_its_window():
    """The state should hold the last `theta` inputs as Legendre coefficients."""
    order, theta, steps = 12, 48, 200
    u = np.sin(2 * np.pi * np.arange(steps) / 40)
    h = legendre_kernel(order, theta, steps).numpy()
    state = (h * u[::-1, None]).sum(0)
    delay = np.arange(4, 44)
    basis = np.polynomial.legendre.legvander(2 * delay / theta - 1, order - 1)
    # Alternative sign conventions differ only by reversing the window.
    rebuilt = basis @ (state * (-1.0) ** np.arange(order))
    rebuilt = min((rebuilt, basis @ state), key=lambda r: np.abs(r - u[-1 - delay]).mean())
    assert np.abs(rebuilt - u[-1 - delay]).mean() < 0.1


def test_corruption_masks_and_repeatability():
    ppg, acc = torch.randn(8, 1, 512), torch.randn(8, 3, 256)
    for scenario, severity in SCENARIOS:
        first, second = (
            corrupt(ppg, acc, scenario, severity, torch.Generator().manual_seed(0)) for _ in "ab"
        )
        assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))
        assert (first[2].min() == 0) == scenario.endswith("missing")
    flat = corrupt(ppg, acc, "contact_loss", 0.5, torch.Generator().manual_seed(0))[0]
    assert ((flat[:, 0].diff() == 0).sum(1) >= 255).all()
