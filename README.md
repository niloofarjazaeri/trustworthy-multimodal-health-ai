# Trustworthy Multimodal Health AI

[![tests](https://github.com/niloofarjazaeri/trustworthy-multimodal-health-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/niloofarjazaeri/trustworthy-multimodal-health-ai/actions/workflows/ci.yml)
[![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/niloofarjazaeri/trustworthy-multimodal-health-ai/blob/main/notebooks/02_benchmark.ipynb)

**When a wearable sensor fails, does the model know that its heart-rate estimate is no longer reliable?**

This project estimates heart rate from wrist PPG and motion, then tests the estimate in the situations a watch really meets: a person it has never seen, movement, a missing sensor, and a sensor that has lost skin contact without reporting it.

![Model: PPG passes through a CNN and a Legendre memory, motion through a CNN, and both are fused using sensor-availability flags](docs/figures/architecture.svg)

## Results

<!-- RESULTS:START -->
**The benchmark on real recordings has not been run yet, so there are no results to report.** The code is tested on simulated signals only. This section is filled in by `healthai report`, which refuses to publish simulated data or an incomplete set of folds.
<!-- RESULTS:END -->

Published reference point on the same dataset: BeliefPPG reports 3.57 bpm MAE, leaving one participant out ([Bieri et al., 2023](https://arxiv.org/abs/2306.07730)). It also tracks heart rate from one window to the next. The models here see a single 8-second window.

## What is tested

| Question | How |
|---|---|
| Does it work for new people? | 15 folds. Each participant is held out once, and errors are averaged over people |
| Does motion data help? | The same network with and without the accelerometer, compared participant by participant |
| What if a sensor is missing? | PPG or motion removed at test time, with and without sensor dropout in training |
| What if a sensor fails silently? | Added noise, or a flat PPG stretch as in lost skin contact. The model is not told |
| Can the uncertainty be trusted? | 90% intervals calibrated on other people's clean data, then checked under every failure above |
| Could it run on a watch? | Parameters, operations and single-thread latency for each network |

The closest related work is [Jarboui (2026)](https://arxiv.org/abs/2612.08719), who calibrates heart-rate intervals by person on this dataset and others. That study covers wearers and activities. This one asks what happens to the intervals when a sensor fails.

## Models

| Name | Input | Idea |
|---|---|---|
| `spectral` | PPG | Strongest frequency from 0.5 to 3.5 Hz. No learning |
| `ppg` | PPG | CNN, averaged over time |
| `acc` | motion | Control: how much can be guessed from activity alone? |
| `gru` | PPG | CNN followed by a GRU |
| `lmu` | PPG | CNN followed by a Legendre memory |
| `fusion` | PPG + motion | Two CNNs with availability flags |
| `fusion_lmu` | PPG + motion | Adds the Legendre memory to the PPG branch |
| `fusion_lmu+drop` | PPG + motion | Also hides one sensor in 30% of training samples |

**Why a memory layer?** Each output of the CNN sees 40 samples, or 0.6 seconds. Below 96 bpm that is shorter than one heartbeat, so the plain CNN never sees two beats together. The memory gives every step three seconds of context. It uses the linear form of the Legendre Memory Unit ([Voelker et al., 2019](https://papers.nips.cc/paper/2019/hash/952285b9b7e7a1be5aa7849f32ffff05-Abstract.html)), the layer behind my earlier work on [cross-domain infant cry classification](https://github.com/niloofarjazaeri/infant-cry-domain-generalization).

Every network has fewer than 100,000 parameters. `healthai profile` prints size, operations and latency on your machine.

## Run it

```bash
git clone https://github.com/niloofarjazaeri/trustworthy-multimodal-health-ai
cd trustworthy-multimodal-health-ai
pip install -e ".[dev]"
pytest
```

Full benchmark. A GPU is strongly recommended, and a stopped run continues where it left off:

```bash
healthai prepare   # downloads PPG-DaLiA (2.7 GB) and keeps only the signals used
healthai run       # 7 models x 3 seeds x 15 held-out participants
healthai report    # tables, figures and the results section above
```

No GPU? Open the [benchmark notebook in Colab](https://colab.research.google.com/github/niloofarjazaeri/trustworthy-multimodal-health-ai/blob/main/notebooks/02_benchmark.ipynb). The [data audit notebook](notebooks/01_data_audit.ipynb) checks the recordings and the label alignment first.

To try the pipeline without the dataset, using simulated signals:

```bash
healthai simulate --minutes 5
healthai run --data data/simulated --out outputs/simulated --epochs 2
healthai report --out outputs/simulated
```

## Choices that keep the evaluation honest

- **Split by person, never by window.** Consecutive windows share 75% of their signal, so a random split would leak test data into training.
- **People are the unit of analysis.** Confidence intervals and tests use 15 participants, not about 65,000 overlapping windows.
- **Comparisons are fixed in advance.** The three model comparisons are listed in [`report.py`](healthai/report.py) and were chosen before any real result existed.
- **Limits of the intervals are stated.** Calibration reuses models across folds, so coverage is measured and not mathematically guaranteed.

## Code

```
healthai/
  data.py         download, safe loading, windows, splits by person
  models.py       CNN, GRU, Legendre memory, fusion
  corrupt.py      sensor failures
  train.py        training and prediction
  evaluate.py     metrics, spectral baseline, intervals
  experiment.py   leave-one-participant-out runs
  report.py       tables, figures, README results
```

## Limitations

The dataset has 15 people, one session each and one wristband model. That is too few to study fairness across age or skin tone, or to claim clinical performance. The simulated failures are simpler than real ones. This is research code and not a medical device. See the [model card](docs/model_card.md).

## Data and citation

[PPG-DaLiA](https://archive.ics.uci.edu/dataset/495/ppg+dalia) (CC BY 4.0) by Reiss, Indlekofer, Schmidt and Van Laerhoven, introduced in [Deep PPG, Sensors 2019](https://doi.org/10.3390/s19143079). To cite this repository, use the "Cite this repository" button or [`CITATION.cff`](CITATION.cff).

**Niloofar Jazaeri**, Ph.D. candidate in Computer Science, University of Ottawa
