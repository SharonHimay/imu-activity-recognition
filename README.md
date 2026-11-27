# IMU Activity Recognition: Evaluasi Jujur pada Data Akselerometer

Mengenali empat aktivitas (diam, jalan, lari, mengguncang) dari akselerometer 3 sumbu 50 Hz, dengan fokus pada **evaluasi tanpa kebocoran data**.

> **Catatan data:** datanya **sintetis** (dibuat oleh `src/data_imu.py`). Hasil ini menunjukkan metode dan jebakannya, bukan akurasi di dunia nyata. Data sensor asli akan lebih berantakan.

## Temuan utama

1. **Split acak menggelembungkan skor.** Membagi jendela yang saling tumpang tindih secara acak memberi akurasi sekitar 0.96. Membagi per rekaman memberi 0.75-0.82 (rata-rata 4 lipatan).
2. **Sebaran antar lipatan besar.** Std 0.148 (logistik) dan 0.113 (pohon) pada evaluasi yang benar, karena hanya ada 32 rekaman. Skor ini kasar.
3. **Fitur buatan tangan cukup murah untuk mikrokontroler.** 16 fitur yang sama diimplementasikan di C (`c/fitur_jendela.c`) dan    cocok dengan versi NumPy sampai 4 desimal pada dua jendela uji (`src/cek_c.py`).

## Hasil

| Cara evaluasi | Model | Akurasi (rata-rata ± std) |
|---|---|---|
| Split acak per jendela (bocor) | logistik | 0.958 ± 0.006 |
| Split acak per jendela (bocor) | pohon | 0.964 ± 0.015 |
| GroupKFold(4) per rekaman | logistik | 0.749 ± 0.148 |
| GroupKFold(4) per rekaman | pohon | 0.823 ± 0.113 |

![Perbandingan validasi](docs/validasi.png)

## Metode

- Jendela 100 sampel (2 detik), langkah 50 (tumpang tindih 50%)
- 16 fitur: statistik per sumbu, besaran, serta frekuensi dan amplitudo dominan (FFT)
- Model: regresi logistik dan pohon keputusan (kedalaman 5)
- Validasi: `GroupKFold(4)` dengan id rekaman sebagai grup

## Cara menjalankan

```
python -m pip install -r requirements.txt
python src/run_experiment.py
python -m pytest -q
```

Pembanding fitur C vs Python (butuh `gcc`):

```
gcc c/fitur_jendela.c -o fitur_jendela -lm
./fitur_jendela
python src/cek_c.py
```

## Keterbatasan

- Data sintetis, 32 rekaman: hasil antar lipatan bervariasi besar.
- Selisih pohon vs logistik **tidak** jelas secara statistik (rentang std tumpang tindih).
- Tanpa pencarian hyperparameter.
- Belum membandingkan dengan CNN 1D.

## Langkah berikutnya

Mengumpulkan data MPU6050 asli dengan ESP32 dari beberapa orang dan sesi, lalu mengulang evaluasi.