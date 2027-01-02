"""PPG-DaLiA: download, safe conversion, windowing and participant-level splits.

Official layout: wrist PPG (BVP) at 64 Hz, wrist acceleration at 32 Hz, activity codes at
4 Hz, and one ECG-derived heart-rate label per 8 s window with a 2 s stride.
"""

import io
import json
import pickle
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

URL = "https://archive.ics.uci.edu/static/public/495/ppg+dalia.zip"
SUBJECTS = tuple(range(1, 16))
WINDOW_S, STRIDE_S = 8, 2
PPG_HZ, ACC_HZ, ACTIVITY_HZ = 64, 32, 4

# Codes from the dataset readme. 0 marks transitions between activities.
ACTIVITIES = {
    0: "transition",
    1: "sitting",
    2: "stairs",
    3: "table soccer",
    4: "cycling",
    5: "driving",
    6: "lunch",
    7: "walking",
    8: "working",
}


class NumpyUnpickler(pickle.Unpickler):
    """Reads arrays and plain containers only, so a tampered file cannot run code."""

    ALLOWED = {
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "scalar"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "scalar"),
        ("_codecs", "encode"),
    }

    def find_class(self, module, name):
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"Blocked {module}.{name} in the data file")
        return super().find_class(module, name)


def read_official_pickle(raw: bytes) -> dict:
    return NumpyUnpickler(io.BytesIO(raw), encoding="latin1").load()


def convert(record: dict) -> dict:
    """Keep the four arrays the benchmark uses and check that their lengths agree."""
    wrist = record["signal"]["wrist"]
    out = {
        "ppg": np.asarray(wrist["BVP"], np.float32).reshape(-1),
        "acc": np.asarray(wrist["ACC"], np.float32),
        "hr": np.asarray(record["label"], np.float32).reshape(-1),
        "activity": np.asarray(record["activity"]).reshape(-1).astype(np.int64),
    }
    if out["acc"].ndim != 2 or out["acc"].shape[1] != 3:
        raise ValueError("Expected three acceleration axes")
    n = len(out["hr"])
    for key, hz in (("ppg", PPG_HZ), ("acc", ACC_HZ), ("activity", ACTIVITY_HZ)):
        available = (len(out[key]) - WINDOW_S * hz) // (STRIDE_S * hz) + 1
        # The activity track may end a few seconds early; signals may not.
        if available < n and key != "activity":
            raise ValueError(f"{key} covers {available} windows but there are {n} labels")
    return out


def download(root) -> Path:
    """Fetch the official archive (about 2.7 GB) once."""
    target = Path(root) / "ppg_dalia.zip"
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    print(f"Downloading {URL}")
    with urllib.request.urlopen(URL) as response, open(partial, "wb") as f:
        shutil.copyfileobj(response, f, 1 << 20)
    partial.rename(target)
    return target


def _pickles_in_zip(path, nested=False):
    """Yield (subject, bytes) from the archive, including the data.zip inside it.

    Each person's folder also holds a zip of raw Empatica files, which is skipped.
    """
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            stem, suffix = Path(name).stem, Path(name).suffix
            if suffix == ".zip" and not nested:
                inner = Path(path).with_name("nested.zip")
                with archive.open(name) as src, open(inner, "wb") as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)
                yield from _pickles_in_zip(inner, nested=True)
                inner.unlink()
            elif suffix == ".pkl" and stem[:1] == "S" and stem[1:].isdigit():
                yield int(stem[1:]), archive.read(name)


def prepare(source, out):
    """Convert the official zip, or a folder of S*.pkl files, into one small file per person."""
    source, out = Path(source), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        records = ((int(p.stem[1:]), p.read_bytes()) for p in sorted(source.rglob("S*.pkl")))
    else:
        records = _pickles_in_zip(source)
    seen = []
    for subject, raw in records:
        if subject in seen:
            raise ValueError(f"S{subject} appears more than once in {source}")
        np.savez(out / f"S{subject}.npz", **convert(read_official_pickle(raw)))
        seen.append(subject)
        print(f"Prepared S{subject}")
    if not seen:
        raise FileNotFoundError(f"No S*.pkl files found in {source}")
    write_meta(out, simulated=False)


def write_meta(root, simulated: bool):
    Path(root, "meta.json").write_text(json.dumps({"simulated": simulated}))


def is_simulated(root) -> bool:
    return json.loads(Path(root, "meta.json").read_text())["simulated"]


@dataclass
class Windows:
    """Aligned windows held in memory. `mask` in the models refers to (ppg, acc)."""

    ppg: torch.Tensor  # (n, 1, 512)
    acc: torch.Tensor  # (n, 3, 256)
    hr: torch.Tensor  # (n,)
    activity: torch.Tensor  # (n,)
    subject: torch.Tensor  # (n,)

    def __len__(self):
        return len(self.hr)

    def to(self, device):
        return Windows(*(getattr(self, f).to(device) for f in self.__dataclass_fields__))

    @staticmethod
    def concat(parts):
        fields = Windows.__dataclass_fields__
        return Windows(*(torch.cat([getattr(p, f) for p in parts]) for f in fields))


def _slide(x, hz, n):
    """(time, channels) -> (n, channels, window)."""
    windows = np.lib.stride_tricks.sliding_window_view(x, WINDOW_S * hz, axis=0)
    return windows[:: STRIDE_S * hz][:n]


def load_subject(root, subject) -> Windows:
    with np.load(Path(root) / f"S{subject}.npz") as f:
        d = {k: f[k] for k in f.files}
    n = len(d["hr"])
    ppg = _slide(d["ppg"][:, None], PPG_HZ, n)
    acc = _slide(d["acc"], ACC_HZ, n)
    padded = np.pad(d["activity"], (0, max(0, (n * STRIDE_S + WINDOW_S) * ACTIVITY_HZ)))
    codes = _slide(padded[:, None], ACTIVITY_HZ, n)[:, 0]
    # A window counts towards an activity only if the whole window belongs to it.
    activity = np.where((codes == codes[:, :1]).all(1), codes[:, 0], 0)
    keep = np.isfinite(d["hr"]) & (d["hr"] > 0)
    keep &= np.isfinite(ppg).all((1, 2)) & np.isfinite(acc).all((1, 2))
    return Windows(
        torch.from_numpy(ppg[keep].copy()),
        torch.from_numpy(acc[keep].copy()),
        torch.from_numpy(d["hr"][keep]),
        torch.from_numpy(activity[keep]),
        torch.full((int(keep.sum()),), subject),
    )


def split(test, subjects=SUBJECTS, n_val=2):
    """Leave one participant out. The next `n_val` participants (cyclic) choose the epoch."""
    subjects = list(subjects)
    if test not in subjects:
        raise ValueError(f"S{test} is not in the dataset")
    i = subjects.index(test)
    others = subjects[i + 1 :] + subjects[:i]
    return others[n_val:], others[:n_val], [test]
