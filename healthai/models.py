"""Small 1-D networks that map an 8 s window to heart rate in bpm.

Every model takes (ppg, acc, mask). mask[:, 0] and mask[:, 1] say whether PPG and ACC are
present, so a fusion model can be told that a sensor has dropped out.
"""

import numpy as np
import torch
from scipy.linalg import expm
from torch import nn

KINDS = ("ppg", "acc", "gru", "lmu", "fusion", "fusion_lmu")
FEATURES = 64


def encoder(channels):
    """Two pooled conv blocks, then one conv: output is (n, 64, time / 4)."""
    return nn.Sequential(
        nn.Conv1d(channels, 32, 9, padding=4),
        nn.GroupNorm(4, 32),
        nn.GELU(),
        nn.MaxPool1d(2),
        nn.Conv1d(32, FEATURES, 7, padding=3),
        nn.GroupNorm(8, FEATURES),
        nn.GELU(),
        nn.MaxPool1d(2),
        nn.Conv1d(FEATURES, FEATURES, 5, padding=2),
        nn.GELU(),
    )


def legendre_kernel(order, theta, steps):
    """Impulse response of the Legendre delay system (Voelker et al., 2019).

    Row t holds the state `t` steps after a unit input. The state stores the last `theta`
    steps of the input as Legendre coefficients.
    """
    q = np.arange(order)
    r = (2 * q + 1)[:, None] / theta
    i, j = np.meshgrid(q, q, indexing="ij")
    a = np.where(i < j, -1.0, (-1.0) ** (i - j + 1)) * r
    b = ((-1.0) ** q)[:, None] * r
    # Zero-order hold for a time step of 1.
    block = np.zeros((order + 1, order + 1))
    block[:order, :order], block[:order, order:] = a, b
    block = expm(block)
    ad, state = block[:order, :order], block[:order, order]
    rows = []
    for _ in range(steps):
        rows.append(state)
        state = ad @ state
    return torch.tensor(np.stack(rows), dtype=torch.float32)


class LegendreMemory(nn.Module):
    """Fixed Legendre memory over learned inputs, computed as one causal convolution.

    This is the linear-memory form of the LMU: only the input and output maps are trained.
    At 16 feature steps per second, theta=48 gives each output three seconds of context.
    """

    def __init__(self, channels=FEATURES, inputs=8, order=32, theta=48):
        super().__init__()
        self.inputs, self.order, self.theta = inputs, order, theta
        self.read_in = nn.Conv1d(channels, inputs, 1)
        self.read_out = nn.Linear(inputs * order, channels)
        kernel = legendre_kernel(order, theta, 2 * theta)
        self.register_buffer("kernel", kernel.T.flip(-1)[:, None])  # (order, 1, steps)

    def forward(self, x):
        n, _, steps = x.shape
        u = self.read_in(x).reshape(n * self.inputs, 1, steps)
        u = nn.functional.pad(u, (self.kernel.shape[-1] - 1, 0))
        memory = nn.functional.conv1d(u, self.kernel).reshape(n, -1, steps)
        return nn.functional.gelu(self.read_out(memory.transpose(1, 2)))  # (n, steps, 64)


class HeartRateModel(nn.Module):
    def __init__(self, kind="fusion"):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        self.kind = kind
        self.fusion = kind.startswith("fusion")
        self.ppg_encoder = None if kind == "acc" else encoder(1)
        self.acc_encoder = encoder(3) if kind == "acc" or self.fusion else None
        self.gru = nn.GRU(FEATURES, FEATURES, batch_first=True) if kind == "gru" else None
        self.memory = LegendreMemory() if kind.endswith("lmu") else None
        width = 2 * FEATURES + 2 if self.fusion else FEATURES
        self.head = nn.Sequential(
            nn.Linear(width, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 1)
        )
        # One number for all axes, set from training participants only. It keeps the size of
        # the movement, which per-window scaling would remove.
        self.register_buffer("acc_scale", torch.tensor(1.0))

    def ppg_features(self, ppg):
        ppg = ppg - ppg.mean(-1, keepdim=True)
        ppg = ppg / ppg.std(-1, keepdim=True).clamp_min(1e-5)
        x = self.ppg_encoder(ppg)
        if self.gru is not None:
            return self.gru(x.transpose(1, 2))[0][:, -1]
        if self.memory is not None:
            return self.memory(x).mean(1)
        return x.mean(-1)

    def acc_features(self, acc):
        acc = (acc - acc.mean(-1, keepdim=True)) / self.acc_scale  # removes gravity
        return self.acc_encoder(acc).mean(-1)

    def forward(self, ppg, acc, mask=None):
        if mask is None:
            mask = ppg.new_ones(len(ppg), 2)
        parts = []
        if self.ppg_encoder is not None:
            parts.append(self.ppg_features(ppg) * mask[:, :1])
        if self.acc_encoder is not None:
            parts.append(self.acc_features(acc) * mask[:, 1:])
        if self.fusion:
            parts.append(mask)
        return 100 + 30 * self.head(torch.cat(parts, 1)).squeeze(-1)


def acc_scale(acc):
    """Typical within-window movement, from training windows."""
    return (acc - acc.mean(-1, keepdim=True)).square().mean().sqrt().clamp_min(1e-6)
