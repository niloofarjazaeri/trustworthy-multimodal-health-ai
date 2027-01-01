"""Turn fold files into tables, figures and the README results section."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import ACTIVITIES
from .evaluate import (
    bootstrap_ci,
    cross_participant_radius,
    metrics,
    paired_comparison,
    participant_score,
    risk_coverage,
)

NAMES = {
    "spectral": "Spectral peak (no learning)",
    "ppg": "PPG CNN",
    "acc": "ACC CNN (control)",
    "gru": "PPG CNN-GRU",
    "lmu": "PPG CNN-LMU",
    "fusion": "PPG + ACC CNN",
    "fusion_lmu": "PPG + ACC, LMU",
    "fusion_lmu+drop": "PPG + ACC, LMU, sensor dropout",
}
# Chosen before any real result: (candidate, reference, question)
COMPARISONS = (
    ("lmu", "ppg", "Does longer temporal memory help?"),
    ("fusion_lmu", "lmu", "Does adding motion help?"),
    ("fusion_lmu+drop", "fusion_lmu", "What does sensor dropout cost on clean data?"),
)
MAIN = "fusion_lmu+drop"
ALPHA = 0.1
SPREAD_FLOOR = 1.0  # bpm, so that agreeing networks never claim zero uncertainty
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = ("#257de0", "#f47230", "#00b894")
START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def load(out):
    out = Path(out)
    cfg = json.loads((out / "config.json").read_text())
    folds = {}
    for s in cfg["subjects"]:
        path = out / f"S{s}.npz"
        if path.exists():
            with np.load(path) as f:
                folds[s] = {k: f[k] for k in f.files}
    if not folds:
        raise FileNotFoundError(f"No finished folds in {out}")
    return cfg, folds


def participant_table(folds):
    """One row per participant, model and scenario. Seeds are averaged into one ensemble."""
    rows = []
    for s, fold in folds.items():
        for key in fold:
            if "|" in key:
                model, scenario = key.split("|")
                rows.append(
                    {
                        "subject": s,
                        "model": model,
                        "scenario": scenario,
                        **metrics(fold["hr"], fold[key].mean(0)),
                    }
                )
    return pd.DataFrame(rows)


def summary_table(people):
    clean = people[people.scenario == "clean"]
    rows = []
    for model, g in clean.groupby("model", sort=False):
        low, high = bootstrap_ci(g.mae)
        rows.append(
            {
                "model": model,
                "mae": g.mae.mean(),
                "sd": g.mae.std(),
                "ci_low": low,
                "ci_high": high,
                "rmse": g.rmse.mean(),
                "bias": g.bias.mean(),
                "worst_participant_mae": g.mae.max(),
            }
        )
    return pd.DataFrame(rows)


def comparison_table(people):
    mae = people[people.scenario == "clean"].pivot(index="subject", columns="model", values="mae")
    return pd.DataFrame(
        {"question": q, "model": a, "reference": b, **paired_comparison(mae[a], mae[b])}
        for a, b, q in COMPARISONS
        if a in mae and b in mae
    )


def activity_table(folds, models):
    rows = []
    for s, fold in folds.items():
        for code in np.unique(fold["activity"]):
            here = fold["activity"] == code
            for m in models:
                error = metrics(fold["hr"][here], fold[f"{m}|clean"].mean(0)[here])["mae"]
                rows.append((s, ACTIVITIES.get(int(code), f"code {code}"), m, error))
    df = pd.DataFrame(rows, columns=["subject", "activity", "model", "mae"])
    return df.groupby(["activity", "model"]).mae.mean().unstack()[list(models)]


def uncertainty_table(folds, model=MAIN, alpha=ALPHA):
    """Calibrate on everyone else's clean data, then test each person under every failure.

    The networks that scored the calibration people had seen the test person in training,
    so this is cross-conformal: checked empirically, without a finite-sample guarantee.
    """
    scenarios = [k.split("|")[1] for k in next(iter(folds.values())) if k.startswith(f"{model}|")]

    def parts(fold, scenario, method):
        p = fold[f"{model}|{scenario}"]
        spread = np.full(p.shape[1], SPREAD_FLOOR)
        if method == "ensemble":
            spread = spread + p.std(0)
        return fold["hr"], p.mean(0), spread

    rows = []
    for method in ("constant", "ensemble"):
        scores = {s: participant_score(*parts(f, "clean", method), alpha) for s, f in folds.items()}
        for s, fold in folds.items():
            q = cross_participant_radius([v for t, v in scores.items() if t != s], alpha)
            for scenario in scenarios:
                hr, mean, spread = parts(fold, scenario, method)
                rows.append(
                    {
                        "subject": s,
                        "method": method,
                        "scenario": scenario,
                        "coverage": (np.abs(hr - mean) <= q * spread).mean(),
                        "width": np.median(2 * q * spread),
                    }
                )
    return pd.DataFrame(rows)


def risk_table(folds, model=MAIN):
    rows = []
    for s, fold in folds.items():
        p = fold[f"{model}|clean"]
        rows.append({"subject": s, **risk_coverage(fold["hr"], p.mean(0), p.std(0))})
    return pd.DataFrame(rows).set_index("subject")


def _axes(height, title, xlabel, simulated):
    fig, ax = plt.subplots(figsize=(7.6, height), dpi=200)
    text = f"SIMULATED DATA, not a result. {title}" if simulated else title
    ax.set_title(text, loc="left", fontsize=10, color=INK, pad=12, x=0)
    ax.set_xlabel(xlabel, fontsize=9, color=MUTED)
    ax.tick_params(length=0, labelsize=9, labelcolor=INK)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    return fig, ax


def _save(fig, path):
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_participants(people, path, simulated):
    clean = people[people.scenario == "clean"]
    order = [m for m in NAMES if m in set(clean.model)][::-1]
    title = "Error for each unseen participant (dot) and the mean (bar)"
    fig, ax = _axes(0.42 * len(order) + 1, title, "MAE (bpm)", simulated)
    for y, model in enumerate(order):
        mae = clean[clean.model == model].mae
        ax.scatter(mae, [y] * len(mae), s=42, color=COLORS[0], alpha=0.45, linewidth=0)
        ax.plot([mae.mean()] * 2, [y - 0.3, y + 0.3], color=INK, linewidth=2)
        ax.annotate(
            f"{mae.mean():.1f}",
            (1.01, y),
            xycoords=("axes fraction", "data"),
            va="center",
            fontsize=9,
            color=INK,
        )
    ax.set_yticks(range(len(order)), [NAMES[m] for m in order])
    ax.set_xlim(left=0)
    _save(fig, path)


def _by_scenario(table, column, group, series, title, xlabel, path, simulated, target=None):
    scenarios = list(dict.fromkeys(table.scenario))[::-1]
    fig, ax = _axes(0.42 * len(scenarios) + 1.2, title, xlabel, simulated)
    means = table.groupby([group, "scenario"])[column].mean()
    offsets = np.linspace(0.16, -0.16, len(series))
    for (key, name), color, dy in zip(series.items(), COLORS, offsets, strict=False):
        x = [means[key, s] for s in scenarios]
        ax.scatter(x, np.arange(len(scenarios)) + dy, s=52, color=color, label=name, zorder=3)
    if target is not None:
        ax.axvline(target, color=INK, linewidth=1.2)
        ax.annotate(
            "target",
            (target, 1),
            xycoords=("data", "axes fraction"),
            xytext=(3, -2),
            textcoords="offset points",
            fontsize=8,
            color=MUTED,
            va="top",
        )
    ax.set_yticks(range(len(scenarios)), [s.replace("_", " ") for s in scenarios])
    ax.set_xlim(left=0)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncols=len(series),
        frameon=False,
        fontsize=8.5,
        handletextpad=0.2,
    )
    _save(fig, path)


def plot_robustness(people, path, simulated):
    present = set(people.model)
    series = {m: NAMES[m] for m in ("lmu", "fusion_lmu", MAIN) if m in present}
    table = people[people.model.isin(list(series))]
    title = "Error when a sensor fails at test time"
    _by_scenario(table, "mae", "model", series, title, "MAE (bpm)", path, simulated)


def plot_coverage(table, path, simulated):
    series = {"constant": "Same width for every window", "ensemble": "Scaled by ensemble spread"}
    title = "Do 90% intervals calibrated on clean data survive sensor failure?"
    _by_scenario(
        table,
        "coverage",
        "method",
        series,
        title,
        "Mean participant coverage",
        path,
        simulated,
        target=1 - ALPHA,
    )


def markdown(summary, comparisons, uncertainty, risk, figures):
    lines = [
        "Leave-one-participant-out, 15 folds. MAE is computed per participant and then averaged.",
        "",
        "| Model | MAE ± SD (bpm) | 95% CI | RMSE | Bias | Worst participant |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in summary.itertuples():
        lines.append(
            f"| {NAMES[r.model]} | {r.mae:.2f} ± {r.sd:.2f} | {r.ci_low:.2f} to {r.ci_high:.2f} "
            f"| {r.rmse:.2f} | {r.bias:+.2f} | {r.worst_participant_mae:.2f} |"
        )
    lines += ["", f"![Error per participant]({figures}/participants.png)", ""]
    lines += ["| Question | MAE change (95% CI) | Participants improved | Wilcoxon p |"]
    lines += ["|---|---:|---:|---:|"]
    for r in comparisons.itertuples():
        lines.append(
            f"| {r.question} | {r.difference:+.2f} ({r.ci_low:+.2f} to {r.ci_high:+.2f}) "
            f"| {r.participants_better}/{r.participants} | {r.wilcoxon_p:.3f} |"
        )
    lines += ["", f"![Error under sensor failure]({figures}/robustness.png)", ""]
    lines += [f"![Interval coverage]({figures}/coverage.png)", ""]
    clean = uncertainty[uncertainty.scenario == "clean"].groupby("method")
    for method, g in clean:
        reached = int((g.coverage >= 1 - ALPHA).sum())
        lines.append(
            f"- 90% intervals, {method} width, clean data: {reached}/{len(g)} participants reach "
            f"90% coverage; median width {g.width.median():.1f} bpm."
        )
    lines.append(
        f"- Keeping the half of windows with the lowest ensemble spread changes MAE from "
        f"{risk[1.0].mean():.2f} to {risk[0.5].mean():.2f} bpm."
    )
    return "\n".join(lines)


def report(out, results="results", readme="README.md"):
    cfg, folds = load(out)
    simulated, complete = cfg["simulated"], len(folds) == 15
    # Only a complete run on the real recordings may touch the public files.
    publish = complete and not simulated
    results = Path(results) if publish else Path(out) / "report"
    results.mkdir(parents=True, exist_ok=True)

    people = participant_table(folds)
    tables = {
        "participants": people,
        "summary": summary_table(people),
        "comparisons": comparison_table(people),
        "activity": activity_table(folds, [m for m in NAMES if f"{m}|clean" in folds[min(folds)]]),
    }
    plot_participants(people, results / "participants.png", simulated)
    plot_robustness(people, results / "robustness.png", simulated)
    has_main = MAIN in cfg["models"]
    if has_main:
        tables["uncertainty"] = uncertainty_table(folds)
        tables["risk_coverage"] = risk_table(folds)
        plot_coverage(tables["uncertainty"], results / "coverage.png", simulated)
    for name, table in tables.items():
        table.round(4).to_csv(results / f"{name}.csv", index=name in ("activity", "risk_coverage"))
    print(tables["summary"].round(2).to_string(index=False))

    if not publish:
        why = "the data are simulated" if simulated else f"only {len(folds)}/15 folds are done"
        print(f"\nREADME not changed because {why}. Tables and figures are in {results}")
        return tables
    (results / "config.json").write_text(json.dumps(cfg, indent=2))
    if has_main and readme:
        text = Path(readme).read_text(encoding="utf-8")
        before, rest = text.split(START)
        body = markdown(
            tables["summary"],
            tables["comparisons"],
            tables["uncertainty"],
            tables["risk_coverage"],
            results.as_posix(),
        )
        after = rest.split(END)[1]
        Path(readme).write_text(f"{before}{START}\n{body}\n{END}{after}", encoding="utf-8")
        print(f"\nUpdated {readme} and {results}/")
    return tables
