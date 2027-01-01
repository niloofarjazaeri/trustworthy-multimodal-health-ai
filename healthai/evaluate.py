"""Metrics, the classical baseline and participant-level uncertainty.

People, not windows, are the independent units here: consecutive windows share 75% of
their signal, so every interval and test below treats one participant as one observation.
"""

import numpy as np
from scipy.signal import welch
from scipy.stats import wilcoxon

from .data import PPG_HZ


def spectral_hr(ppg):
    """Strongest frequency between 0.5 and 3.5 Hz (30 to 210 bpm). Accepts (..., time)."""
    ppg = np.asarray(ppg)
    f, power = welch(ppg, fs=PPG_HZ, nperseg=min(512, ppg.shape[-1]), nfft=2048, axis=-1)
    band = (f >= 0.5) & (f <= 3.5)
    return f[band][power[..., band].argmax(-1)] * 60


def metrics(hr, pred):
    e = np.asarray(pred, float) - np.asarray(hr, float)
    return {"mae": np.abs(e).mean(), "rmse": np.sqrt((e**2).mean()), "bias": e.mean()}


def bootstrap_ci(values, n=10_000, seed=0):
    """95% percentile interval for the mean, resampling participants."""
    values = np.asarray(values, float)
    draws = np.random.default_rng(seed).choice(values, (n, len(values))).mean(1)
    return tuple(np.quantile(draws, [0.025, 0.975]))


def paired_comparison(a, b):
    """Compare per-participant MAE of two models. Negative difference: `a` is better."""
    d = np.asarray(a, float) - np.asarray(b, float)
    low, high = bootstrap_ci(d)
    return {
        "difference": d.mean(),
        "ci_low": low,
        "ci_high": high,
        "participants_better": int((d < 0).sum()),
        "participants": len(d),
        "wilcoxon_p": wilcoxon(d).pvalue if np.any(d) else 1.0,
    }


def participant_score(hr, pred, spread, alpha=0.1):
    """Smallest multiple of `spread` that covers 1 - alpha of one person's windows."""
    return float(np.quantile(np.abs(hr - pred) / spread, 1 - alpha, method="higher"))


def cross_participant_radius(scores, alpha=0.1):
    """Conformal quantile of other people's scores. Infinite if there are too few people.

    With alpha = 0.1 at least nine calibration participants are needed.
    """
    scores = np.sort(np.asarray(scores, float))
    k = int(np.ceil((len(scores) + 1) * (1 - alpha)))
    return float(scores[k - 1]) if k <= len(scores) else float("inf")


def risk_coverage(hr, pred, spread, fractions=(0.25, 0.5, 0.75, 1.0)):
    """MAE after keeping only the windows the model is most sure about."""
    order = np.argsort(spread, kind="stable")
    error = np.abs(hr - pred)[order]
    return {f: error[: max(1, int(len(error) * f))].mean() for f in fractions}
