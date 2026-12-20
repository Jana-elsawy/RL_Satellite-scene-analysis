import numpy as np
import pytest

torch = pytest.importorskip("torch")

from rltiles.unet import UNet, n_params  # noqa: E402


def test_output_shape_and_multiple():
    m = UNet(in_ch=10, base=8, depth=3)
    assert m.multiple == 8
    out = m(torch.zeros(2, 10, 32, 40))
    assert out.shape == (2, 1, 32, 40)


def test_parameter_count_is_small_enough_for_cpu():
    assert n_params(UNet(10, base=16, depth=3)) < 600_000


def test_can_overfit_a_tiny_problem():
    torch.manual_seed(0)
    x = torch.randn(4, 3, 16, 16)
    y = (x[:, :1] > 0).float()
    m = UNet(3, base=8, depth=2)
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    first = None
    for _ in range(60):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(m(x), y)
        if first is None:
            first = loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.5 * first
