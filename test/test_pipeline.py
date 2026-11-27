import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
from sklearn.model_selection import GroupKFold

from data_imu import buat_data_imu, buat_jendela
from fitur import NAMA_FITUR, ekstrak_fitur


def test_jumlah_jendela():
    data = buat_data_imu(rekaman_per_kelas=1, seed=0)           # 4 rekaman, masing-masing 3000 sampel
    X, y, g = buat_jendela(data, panjang=100, langkah=50)
    assert X.shape == (4 * 59, 100, 3)                          # floor((3000 - 100) / 50) + 1 = 59


def test_bentuk_fitur():
    data = buat_data_imu(rekaman_per_kelas=1, seed=0)
    X, _, _ = buat_jendela(data)
    F = ekstrak_fitur(X)
    assert F.shape == (len(X), 16)
    assert len(NAMA_FITUR) == 16


def test_tidak_ada_rekaman_di_dua_sisi():
    data = buat_data_imu(rekaman_per_kelas=4, seed=0)
    X, y, g = buat_jendela(data)
    for latih, uji in GroupKFold(n_splits=4).split(X, y, g):
        assert set(g[latih]).isdisjoint(set(g[uji]))            # tidak ada kebocoran antar rekaman


def test_sinus_murni_terdeteksi_2_hz():
    t = np.arange(100) / 50
    az = 1 + 0.4 * np.sin(2 * np.pi * 2 * t)
    X = np.stack([np.zeros(100), np.zeros(100), az], axis=1)[None].astype("float32")
    F = ekstrak_fitur(X)[0]
    assert abs(F[NAMA_FITUR.index("frek_dom")] - 2.0) < 1e-6
    assert abs(F[NAMA_FITUR.index("amp_dom")] - 0.2) < 1e-3