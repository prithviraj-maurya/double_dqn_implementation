import torch

from dqn.network import QNetwork


def frames(batch=2):
    return torch.randint(0, 256, (batch, 4, 84, 84), dtype=torch.uint8)


def test_one_q_value_per_action():
    out = QNetwork(6)(frames(5))
    assert out.shape == (5, 6) and out.dtype == torch.float32


def test_layer_sizes():
    # 8,224 + 32,832 + 36,928 conv, 1,606,144 + 3,078 linear
    assert sum(p.numel() for p in QNetwork(6).parameters()) == 1_687_206


def test_pixels_are_scaled_to_0_1():
    net, seen = QNetwork(6), []
    first_conv = next(m for m in net.modules() if isinstance(m, torch.nn.Conv2d))
    first_conv.register_forward_pre_hook(lambda module, inputs: seen.append(inputs[0]))
    net(torch.full((1, 4, 84, 84), 255, dtype=torch.uint8))
    assert torch.allclose(seen[0], torch.ones(1, 4, 84, 84))


def test_q_values_can_be_negative():
    torch.manual_seed(0)
    values = torch.cat([QNetwork(6)(frames()) for _ in range(5)])
    assert values.min() < 0, "is there a ReLU after the last layer?"
