"""Eksperimen utama: pengenalan aktivitas dari akselerometer (data sintetis).

Pemakaian:
    python src/run_experiment.py            # fitur + model klasik (cepat)
    python src/run_experiment.py --cnn      # tambah CNN 1D (butuh TensorFlow, beberapa menit)
"""
import argparse
import json
import os
import platform
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import matplotlib
matplotlib.use("Agg")                       # simpan gambar tanpa membuka jendela
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from data_imu import buat_data_imu, buat_jendela
from fitur import ekstrak_fitur

ROOT = Path(__file__).resolve().parent.parent       # folder utama repo, apa pun folder kerjamu


def model_logistik():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


def model_pohon():
    return DecisionTreeClassifier(max_depth=5, random_state=0)


MODEL = {"logistik": model_logistik, "pohon": model_pohon}


def ringkas(nilai):
    nilai = [float(v) for v in nilai]
    return {"nilai": [round(v, 3) for v in nilai],
            "rata2": round(float(np.mean(nilai)), 3),
            "std": round(float(np.std(nilai)), 3)}


def evaluasi_acak(F, y):
    """Split acak per jendela (BOCOR): hanya untuk memperlihatkan penggelembungan skor."""
    hasil = {}
    for nama, buat in MODEL.items():
        skor = []
        for rs in range(5):
            F_latih, F_uji, y_latih, y_uji = train_test_split(
                F, y, test_size=0.25, random_state=rs, stratify=y)
            skor.append(buat().fit(F_latih, y_latih).score(F_uji, y_uji))
        hasil[nama] = ringkas(skor)
    return hasil


def evaluasi_grup(F, y, g):
    """GroupKFold: semua jendela satu rekaman berada di sisi yang sama."""
    hasil = {}
    for nama, buat in MODEL.items():
        skor = []
        for latih, uji in GroupKFold(n_splits=4).split(F, y, g):
            skor.append(buat().fit(F[latih], y[latih]).score(F[uji], y[uji]))
        hasil[nama] = ringkas(skor)
    return hasil


def evaluasi_cnn(X, y, g):
    import keras
    from keras import layers

    def bangun_kecil():
        return keras.Sequential([
            keras.Input(shape=(100, 3)),
            layers.Conv1D(8, 5, padding="same", activation="relu"),
            layers.MaxPooling1D(2),
            layers.Conv1D(16, 5, padding="same", activation="relu"),
            layers.GlobalAveragePooling1D(),
            layers.Dense(4, activation="softmax"),
        ])

    def bangun_besar():
        return keras.Sequential([
            keras.Input(shape=(100, 3)),
            layers.Conv1D(16, 15, padding="same", activation="relu"),
            layers.MaxPooling1D(4),
            layers.Conv1D(32, 7, padding="same", activation="relu"),
            layers.MaxPooling1D(2),
            layers.Flatten(),
            layers.Dropout(0.3),
            layers.Dense(4, activation="softmax"),
        ])

    hasil = {}
    for nama, bangun, epochs in [("cnn1d_kecil", bangun_kecil, 40), ("cnn1d_filter_besar", bangun_besar, 60)]:
        skor = []
        for lipat, (latih, uji) in enumerate(GroupKFold(n_splits=4).split(X, y, g)):
            rata = X[latih].mean(axis=(0, 1))
            std = X[latih].std(axis=(0, 1))
            keras.utils.set_random_seed(lipat)
            model = bangun()
            model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.003),
                          loss="sparse_categorical_crossentropy", metrics=["accuracy"])
            model.fit((X[latih] - rata) / std, y[latih], epochs=epochs, batch_size=32, verbose=0)
            skor.append(model.evaluate((X[uji] - rata) / std, y[uji], verbose=0)[1])
        hasil[nama] = ringkas(skor)
        hasil[nama]["parameter"] = int(model.count_params())
    return hasil


def simpan_grafik(hasil):
    nama = list(MODEL)
    acak = [hasil["split_acak_per_jendela"][n]["rata2"] for n in nama]
    grup = [hasil["groupkfold4"][n]["rata2"] for n in nama]
    grup_std = [hasil["groupkfold4"][n]["std"] for n in nama]
    x = np.arange(len(nama))
    plt.figure(figsize=(6, 4))
    plt.bar(x - 0.2, acak, 0.4, label="Split acak per jendela (bocor)")
    plt.bar(x + 0.2, grup, 0.4, yerr=grup_std, capsize=4, label="GroupKFold per rekaman (benar)")
    plt.xticks(x, nama)
    plt.ylim(0, 1.05)
    plt.ylabel("Akurasi")
    plt.title("Cara membagi data mengubah skor")
    plt.legend(loc="lower right")
    plt.tight_layout()
    (ROOT / "docs").mkdir(exist_ok=True)
    plt.savefig(ROOT / "docs" / "validasi.png", dpi=120)


def tulis_ringkasan(hasil):
    baris = ["| Cara evaluasi | Model | Akurasi (rata-rata ± std) |", "|---|---|---|"]
    nama_cara = {"split_acak_per_jendela": "Split acak per jendela (bocor)",
                 "groupkfold4": "GroupKFold(4) per rekaman",
                 "cnn1d": "GroupKFold(4), sinyal mentah"}
    for kunci, isi in hasil.items():
        for model, r in isi.items():
            baris.append(f"| {nama_cara.get(kunci, kunci)} | {model} | {r['rata2']:.3f} ± {r['std']:.3f} |")
    (ROOT / "results" / "ringkasan.md").write_text("\n".join(baris) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cnn", action="store_true", help="tambahkan evaluasi CNN 1D (lambat)")
    args = parser.parse_args()

    data = buat_data_imu(rekaman_per_kelas=8, seed=11)
    X, y, g = buat_jendela(data, panjang=100, langkah=50)
    F = ekstrak_fitur(X)
    print(f"Rekaman: {len(data)}  Jendela: {X.shape}  Fitur: {F.shape}")

    hasil = {
        "split_acak_per_jendela": evaluasi_acak(F, y),
        "groupkfold4": evaluasi_grup(F, y, g),
    }
    if args.cnn:
        hasil["cnn1d"] = evaluasi_cnn(X, y, g)

    for kunci, isi in hasil.items():
        for model, r in isi.items():
            print(f"{kunci:<24} {model:<20} {r['rata2']:.3f} ± {r['std']:.3f}  {r['nilai']}")

    keluaran = {
        "lingkungan": {"python": platform.python_version(), "numpy": np.__version__,
                       "scikit-learn": sklearn.__version__},
        "data": {"rekaman": len(data), "jendela": int(len(X)), "fitur": int(F.shape[1])},
        "hasil": hasil,
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "metrics.json").write_text(
        json.dumps(keluaran, indent=2, ensure_ascii=False), encoding="utf-8")
    tulis_ringkasan(hasil)
    simpan_grafik(hasil)
    print("Tersimpan: results/metrics.json, results/ringkasan.md, docs/validasi.png")


if __name__ == "__main__":
    main()