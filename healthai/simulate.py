"""Simulated recordings in the official file layout, for tests and pipeline checks only.

Numbers from simulated data say nothing about real wearables, and `healthai report` will
not write them into the README.
"""

from pathlib import Path

import numpy as np

from .data import ACC_HZ, ACTIVITY_HZ, PPG_HZ, STRIDE_S, WINDOW_S, convert, write_meta

# activity code: (extra bpm, movement strength, movement rhythm in Hz)
BEHAVIOUR = {1: (0, 0.02, 0.3), 4: (45, 0.4, 1.2), 7: (25, 0.7, 1.8), 8: (5, 0.1, 0.5)}


def simulate_record(seed, minutes=20):
    rng = np.random.default_rng(seed)
    seconds = int(minutes * 60)
    codes = rng.permutation(np.repeat(list(BEHAVIOUR), 2))
    per_second = np.repeat(codes, int(np.ceil(seconds / len(codes))))[:seconds]
    extra, strength, rhythm = np.array([BEHAVIOUR[c] for c in per_second]).T

    # Heart rate follows activity slowly, plus a random walk.
    hr, level = np.empty(seconds), rng.uniform(55, 80)
    base = level
    for t in range(seconds):
        level += 0.03 * (base + extra[t] - level) + rng.normal(0, 0.4)
        hr[t] = level
    hr = np.clip(hr, 45, 190)

    def at(x, hz):
        return np.interp(np.arange(seconds * hz) / hz, np.arange(seconds), x)

    pulse = 2 * np.pi * np.cumsum(at(hr / 60, PPG_HZ)) / PPG_HZ
    swing = 2 * np.pi * np.cumsum(at(rhythm, PPG_HZ)) / PPG_HZ
    depth = at(strength, PPG_HZ)
    ppg = np.sin(pulse) + rng.uniform(0.2, 0.5) * np.sin(2 * pulse + rng.uniform(0, 2))
    ppg += rng.uniform(1.0, 2.0) * depth * np.sin(swing + rng.uniform(0, 6))
    ppg += rng.normal(0, 0.2, len(ppg))

    moving = (depth * np.sin(swing))[:: PPG_HZ // ACC_HZ]
    acc = moving[:, None] * rng.uniform(0.3, 1.0, 3) + np.array([0.0, 0.0, 1.0])
    acc += rng.normal(0, 0.02, acc.shape)

    n = (seconds - WINDOW_S) // STRIDE_S + 1
    label = [hr[k * STRIDE_S : k * STRIDE_S + WINDOW_S].mean() for k in range(n)]
    return {
        "signal": {"wrist": {"BVP": 50 * ppg[:, None], "ACC": acc}},
        "label": np.array(label),
        "activity": np.repeat(per_second, ACTIVITY_HZ)[:, None],
    }


def simulate(root, subjects=15, minutes=20):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for s in range(1, subjects + 1):
        np.savez(root / f"S{s}.npz", **convert(simulate_record(s, minutes)))
    write_meta(root, simulated=True)
