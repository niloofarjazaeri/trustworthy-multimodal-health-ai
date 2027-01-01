"""Size and speed of each network on one CPU thread. No trained weights needed."""

import time

import pandas as pd
import torch
from torch import nn

from .models import KINDS, HeartRateModel, LegendreMemory


def count_macs(model, inputs):
    """Multiply-accumulates of conv, linear, GRU and Legendre layers for one window."""
    total = 0

    def hook(layer, args, output):
        nonlocal total
        if isinstance(layer, nn.Conv1d):
            total += output.shape[-1] * layer.weight.numel()
        elif isinstance(layer, nn.Linear):
            total += output.numel() // output.shape[-1] * layer.weight.numel()
        elif isinstance(layer, nn.GRU):
            weights = sum(p.numel() for n, p in layer.named_parameters() if "weight" in n)
            total += args[0].shape[1] * weights
        elif isinstance(layer, LegendreMemory):
            total += args[0].shape[-1] * layer.inputs * layer.kernel.numel()

    kinds = (nn.Conv1d, nn.Linear, nn.GRU, LegendreMemory)
    handles = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, kinds)]
    model(*inputs)
    for h in handles:
        h.remove()
    return total


@torch.no_grad()
def profile(repeats=100):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    inputs = torch.randn(1, 1, 512), torch.randn(1, 3, 256)
    rows = []
    for kind in KINDS:
        model = HeartRateModel(kind).eval()
        macs = count_macs(model, inputs)
        times = []
        for _ in range(repeats + 10):
            start = time.perf_counter()
            model(*inputs)
            times.append(time.perf_counter() - start)
        parameters = sum(p.numel() for p in model.parameters())
        rows.append(
            {
                "model": kind,
                "parameters": parameters,
                "size_kb": parameters * 4 / 1024,
                "mmacs": macs / 1e6,
                "cpu_ms": sorted(times[10:])[repeats // 2] * 1000,
            }
        )
    torch.set_num_threads(threads)
    return pd.DataFrame(rows)
