import io
import pickle
import zipfile

import numpy as np
import pytest

from healthai import data
from healthai.simulate import simulate_record


@pytest.fixture
def record():
    return simulate_record(seed=1, minutes=2)


def test_windows_are_aligned(tmp_path, record):
    np.savez(tmp_path / "S1.npz", **data.convert(record))
    w = data.load_subject(tmp_path, 1)
    k = 5  # starts at 10 s
    assert w.ppg.shape[1:] == (1, 512) and w.acc.shape[1:] == (3, 256)
    np.testing.assert_allclose(
        w.ppg[k, 0], record["signal"]["wrist"]["BVP"][640:1152, 0].astype("float32")
    )
    np.testing.assert_allclose(
        w.acc[k], record["signal"]["wrist"]["ACC"][320:576].T.astype("float32")
    )
    assert w.hr[k] == pytest.approx(record["label"][k], rel=1e-5)


def test_prepare_reads_nested_official_zip(tmp_path, record):
    raw_device_zip = io.BytesIO()
    with zipfile.ZipFile(raw_device_zip, "w") as z:
        z.writestr("BVP.csv", "0")
    inner = tmp_path / "data.zip"
    with zipfile.ZipFile(inner, "w") as z:
        # The official folders also hold a raw-device zip, listed before the next person.
        for subject in (3, 4):
            folder = f"PPG_FieldStudy/S{subject}/S{subject}"
            z.writestr(f"{folder}_E4.zip", raw_device_zip.getvalue())
            z.writestr(f"{folder}.pkl", pickle.dumps(record, protocol=2))
    outer = tmp_path / "official.zip"
    with zipfile.ZipFile(outer, "w") as z:
        z.write(inner, "data.zip")
    data.prepare(outer, tmp_path / "out")
    for subject in (3, 4):
        assert len(data.load_subject(tmp_path / "out", subject)) == len(record["label"])
    assert not data.is_simulated(tmp_path / "out")


def test_unpickler_blocks_code():
    class Evil:
        def __reduce__(self):
            return print, ("ran",)

    with pytest.raises(pickle.UnpicklingError):
        data.read_official_pickle(pickle.dumps(Evil()))


def test_short_signal_is_rejected(record):
    record["signal"]["wrist"]["BVP"] = record["signal"]["wrist"]["BVP"][:-640]
    with pytest.raises(ValueError, match="ppg covers"):
        data.convert(record)


def test_bad_windows_are_dropped(tmp_path, record):
    record["label"][0] = np.nan
    record["signal"]["wrist"]["BVP"][-1] = np.nan
    np.savez(tmp_path / "S1.npz", **data.convert(record))
    assert len(data.load_subject(tmp_path, 1)) == len(record["label"]) - 2


def test_window_across_two_activities_is_a_transition(tmp_path, record):
    record["activity"][:] = 1
    record["activity"][100:] = 7  # changes at 25 s
    np.savez(tmp_path / "S1.npz", **data.convert(record))
    activity = data.load_subject(tmp_path, 1).activity.numpy()
    assert activity[8] == 1 and activity[10] == 0 and activity[13] == 7


def test_split_never_shares_people():
    validation = []
    for s in data.SUBJECTS:
        train, val, test = data.split(s)
        assert sorted(train + val + test) == list(data.SUBJECTS)
        validation += val
    assert all(validation.count(s) == 2 for s in data.SUBJECTS)
