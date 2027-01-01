"""Leave-one-participant-out experiment. One file per fold, so a stopped run can resume."""

import json
from pathlib import Path

import numpy as np
import torch

from .corrupt import SCENARIOS, label
from .data import Windows, is_simulated, load_subject, split
from .evaluate import metrics, spectral_hr
from .models import KINDS
from .train import fit, predict

# "+drop" trains with 30% sensor dropout. Changing this list after seeing LOSO results
# turns the benchmark into model selection on the test people, so freeze it first.
MODELS = ("ppg", "acc", "gru", "lmu", "fusion", "fusion_lmu", "fusion_lmu+drop")
DROPOUT = 0.3


def parse(name):
    kind, _, option = name.partition("+")
    if kind not in KINDS or option not in ("", "drop"):
        raise ValueError(f"Unknown model {name!r}")
    return kind, DROPOUT if option else 0.0


def available_subjects(root):
    return sorted(int(p.stem[1:]) for p in Path(root).glob("S*.npz"))


def config(data, models, seeds, epochs):
    return {
        "models": list(models),
        "seeds": list(seeds),
        "epochs": epochs,
        "dropout": DROPOUT,
        "scenarios": [list(s) for s in SCENARIOS],
        "subjects": available_subjects(data),
        "simulated": is_simulated(data),
    }


def check_config(out, new):
    """Folds made with different settings must never be averaged together."""
    path = Path(out) / "config.json"
    if path.exists():
        old = json.loads(path.read_text())
        if old != new:
            changed = [k for k in new if old.get(k) != new[k]]
            raise ValueError(f"{out} used different {', '.join(changed)}; choose a new --out")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(new, indent=2))


def run_fold(people, test, models, seeds, epochs, device):
    train_ids, val_ids, _ = split(test, sorted(people))
    train = Windows.concat([people[s] for s in train_ids]).to(device)
    val = Windows.concat([people[s] for s in val_ids]).to(device)
    held_out = people[test].to(device)
    hr = held_out.hr.cpu().numpy()
    result = {
        "hr": hr,
        "activity": held_out.activity.cpu().numpy(),
        "spectral|clean": spectral_hr(held_out.ppg[:, 0].cpu().numpy())[None],
    }
    for name in models:
        kind, dropout = parse(name)
        predictions = {}
        for seed in seeds:
            model, history = fit(train, val, kind, epochs, seed, dropout)
            for scenario, severity in SCENARIOS:
                predictions.setdefault(label(scenario, severity), []).append(
                    predict(model, held_out, scenario, severity)
                )
        for scenario, p in predictions.items():
            result[f"{name}|{scenario}"] = np.stack(p)
        mae = metrics(hr, result[f"{name}|clean"].mean(0))["mae"]
        print(f"  S{test} {name:16s} val {min(history):5.2f}  test {mae:5.2f} bpm", flush=True)
    return result


def run(data, out, models=MODELS, seeds=(42, 43, 44), epochs=15, tests=None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(out)
    check_config(out, config(data, models, seeds, epochs))
    people = {s: load_subject(data, s) for s in available_subjects(data)}
    if len(people) < 4:
        raise ValueError(f"Need at least 4 participants in {data}, found {len(people)}")
    for test in tests or sorted(people):
        path = out / f"S{test}.npz"
        if path.exists():
            print(f"S{test}: already done")
            continue
        print(f"S{test}: training on {device}")
        result = run_fold(people, test, models, seeds, epochs, device)
        partial = out / f"S{test}.partial.npz"
        np.savez_compressed(partial, **result)
        partial.rename(path)
