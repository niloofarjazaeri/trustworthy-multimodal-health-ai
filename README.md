# Trustworthy Multimodal Health AI

Research-in-progress benchmark for motion-robust heart rate estimation from wrist PPG and accelerometry. ECG-derived labels are targets only. No clinical claims or measured benchmark results are made yet.

## Start in Google Colab

Run the notebooks in order. Upload this repository to GitHub first. Each notebook clones the public repository if absent, mounts Drive, and installs dependencies. Change DATA and OUT in the first cell if needed. Use a GPU for training.

| Notebook | Goal |
|---|---|
| [01 Data audit](notebooks/01_data_audit.ipynb) | Verify subject files, windows and alignment |
| [02 Baselines](notebooks/02_baselines.ipynb) | Spectral, PPG CNN, ACC CNN, PPG GRU and fusion |
| [03 Robustness](notebooks/03_robustness.ipynb) | Missing sensors, Gaussian noise, modality dropout |
| [04 Uncertainty](notebooks/04_uncertainty.ipynb) | Ensemble disagreement, empirical intervals, risk–coverage |
| [05 LOSO](notebooks/05_loso_benchmark.ipynb) | Participant-level benchmark across 15 folds |

## Dataset

Download [PPG-DaLiA](https://archive.ics.uci.edu/dataset/495/ppg+dalia), DOI 10.24432/C53890 (UCI lists CC BY 4.0). Cite the original dataset and publication as instructed by UCI. Extract the archive and any nested data.zip into Drive/MyDrive/health-ai/PPG-DaLiA. The loader recursively finds S1.pkl through S15.pkl. Load only trusted official pickle files. Do not commit raw data or subject-level outputs. Wrist BVP: 64 Hz; wrist ACC: 32 Hz; target labels: ECG-derived heart rate for 8-second windows with 2-second stride. Verify alignment against the official readme before reporting results.

## Evaluation

Each fold holds one test participant out; among remaining participants, the last three sorted IDs are reserved for validation (one) and calibration (two). Eleven train participants. The fixed S15 fold is for development only; freeze the protocol before LOSO and disclose that development exposure. No random window splits. Per-window PPG normalization, ACC in native units. Mean participant MAE is the primary final metric. Report participant SD rather than claiming independent window-level confidence intervals. Synthetic Gaussian corruption is not equivalent to real motion artifacts. Empirical intervals are not formal conformal guarantees; two calibration participants cannot yield a finite 90% subject-level maximum-error conformal interval. No clinical validity established.

## Local tests

```bash
pip install -r requirements.txt
python -m pytest -q
```

## Status

Starter implementation; synthetic unit tests only. Real-data training, Colab execution, alignment audit, LMU, Transformer, self-supervised pretraining and external validation remain pending. Code and dependencies are independent of private infant-cry research.
