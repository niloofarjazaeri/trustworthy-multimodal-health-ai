"""Training and prediction."""

import copy
import random

import numpy as np
import torch

from .corrupt import corrupt
from .models import HeartRateModel, acc_scale


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def sensor_dropout(n, rate, device):
    """Hide PPG in rate/2 of samples and ACC in another rate/2, never both."""
    mask = torch.ones(n, 2, device=device)
    r = torch.rand(n, device=device)
    mask[r < rate / 2, 0] = 0
    mask[(r >= rate / 2) & (r < rate), 1] = 0
    return mask


@torch.no_grad()
def predict(model, data, scenario="clean", severity=0.0, seed=123, batch=1024):
    model.eval()
    device = data.hr.device
    generator = torch.Generator(device=device).manual_seed(seed)
    out = []
    for i in range(0, len(data), batch):
        ppg, acc, mask = corrupt(
            data.ppg[i : i + batch], data.acc[i : i + batch], scenario, severity, generator
        )
        out.append(model(ppg, acc, mask))
    return torch.cat(out).cpu().numpy()


def participant_mae(hr, pred, subject):
    """Mean over people, so nobody counts more for having a longer recording."""
    error = np.abs(np.asarray(pred) - np.asarray(hr))
    return float(np.mean([error[subject == s].mean() for s in np.unique(subject)]))


def fit(train, val, kind="fusion", epochs=15, seed=42, dropout=0.0, batch=128, patience=5):
    """Train on `train`, keep the epoch with the lowest participant MAE on `val`."""
    seed_all(seed)
    device = train.hr.device
    model = HeartRateModel(kind).to(device)
    model.acc_scale.copy_(acc_scale(train.acc))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.SmoothL1Loss(beta=5.0)
    val_hr, val_subject = val.hr.cpu().numpy(), val.subject.cpu().numpy()
    best, best_state, stale, history = float("inf"), None, 0, []
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(train), device=device).split(batch):
            mask = sensor_dropout(len(idx), dropout if model.fusion else 0.0, device)
            ppg = train.ppg[idx] * mask[:, 0, None, None]
            acc = train.acc[idx] * mask[:, 1, None, None]
            optimizer.zero_grad()
            loss_fn(model(ppg, acc, mask), train.hr[idx]).backward()
            optimizer.step()
        history.append(participant_mae(val_hr, predict(model, val), val_subject))
        if history[-1] < best:
            best, stale = history[-1], 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is None:
        raise RuntimeError("Validation error was never finite; check the input signals")
    model.load_state_dict(best_state)
    return model, history
