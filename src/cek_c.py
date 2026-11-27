import numpy as np
from fitur import ekstrak_fitur, NAMA_FITUR

t = np.arange(100, dtype="float32") / 50.0
osc = np.sin(2 * np.pi * 2 * t)

A = np.stack([0.24 * osc, np.zeros(100), 1 + 0.4 * osc], axis=1)
B = np.stack([np.zeros(100), np.zeros(100),
              1 + 0.05 * np.sin(2 * np.pi * 7 * t)], axis=1)

X = np.stack([A, B]).astype("float32")      # bentuk (2, 100, 3)
F = ekstrak_fitur(X)

for nama_jendela, baris in zip(["Jendela A", "Jendela B"], F):
    print(nama_jendela)
    for nama, nilai in zip(NAMA_FITUR, baris):
        print(f"  {nama:<12} {nilai:.4f}")