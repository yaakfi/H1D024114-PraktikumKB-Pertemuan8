# Praktikum Kecerdasan Buatan - Pertemuan 8
## JST 3: Klasifikasi Gambar dengan Convolutional Neural Network (CNN)

Nama: Muhammad Najmi Zahrian  
NIM: H1D024038  
Prodi: Teknik Informatika  
Mata Kuliah: Praktikum Kecerdasan Buatan (KB)  

---

### Deskripsi Proyek
Repositori ini berisi pengerjaan praktikum Kecerdasan Buatan Pertemuan 8 mengenai klasifikasi gambar menggunakan Convolutional Neural Network (CNN). Model ini dibangun menggunakan TensorFlow dan Keras untuk melakukan klasifikasi pada dataset Rock-Paper-Scissors (batu, kertas, gunting).

---

### Struktur Folder
Berikut adalah file yang ada di dalam repositori ini:
```text
├── prak8.py             # Script utama python untuk training CNN
├── hasil_cmd.txt        # Output log dari terminal saat program dijalankan
└── README.md            # Dokumentasi tugas
```

---

### Preprocessing & Dataset
- **Dataset**: Rock-Paper-Scissors Dataset.
- **Pembagian Data**: 
  - Training Data: 80% (1751 gambar)
  - Validation Data: 20% (437 gambar)
- **Normalisasi**: Citra di-rescale menggunakan `rescale=1./255` agar nilai piksel berada dalam rentang `0` sampai `1`.
- **Ukuran Input**: Gambar diubah ukurannya menjadi `150x150` piksel dengan format warna RGB.

---

### Arsitektur Model CNN
Arsitektur model sequential CNN yang digunakan terdiri dari lapisan berikut:

| No | Layer Name | Type & Configuration | Output Shape | Keterangan |
| :--- | :--- | :--- | :--- | :--- |
| 1 | Input Layer | `Input(shape=(150, 150, 3))` | `(None, 150, 150, 3)` | Input citra 150x150 RGB |
| 2 | Conv2D 1 | `32 filters, kernel 3x3, ReLU` | `(None, 148, 148, 32)` | Ekstraksi fitur dasar |
| 3 | Max Pooling 1 | `Pool size 2x2` | `(None, 74, 74, 32)` | Reduksi dimensi spasial |
| 4 | Conv2D 2 | `64 filters, kernel 3x3, ReLU` | `(None, 72, 72, 64)` | Ekstraksi fitur menengah |
| 5 | Max Pooling 2 | `Pool size 2x2` | `(None, 36, 36, 64)` | Reduksi dimensi spasial |
| 6 | Conv2D 3 | `128 filters, kernel 3x3, ReLU`| `(None, 34, 34, 128)`| Ekstraksi fitur tingkat tinggi |
| 7 | Max Pooling 3 | `Pool size 2x2` | `(None, 17, 17, 128)`| Reduksi dimensi spasial akhir |
| 8 | Flatten | `Flatten()` | `(None, 36992)` | Mengubah matriks 2D ke 1D |
| 9 | Dense (FC) | `512 neurons, ReLU` | `(None, 512)` | Fully connected layer |
| 10 | Output Layer | `3 neurons, Softmax` | `(None, 3)` | Output probabilitas kelas |

---

### Konfigurasi Training
- **Optimizer**: Adam
- **Loss Function**: categorical_crossentropy (karena multi-class classification dengan label one-hot encoded)
- **Metrics**: accuracy
- **Epoch**: 10

---

### Hasil Training dan Evaluasi
Berdasarkan log yang dicatat pada file `hasil_cmd.txt`, berikut adalah ringkasan hasil latihan model selama 10 epoch:

- **Epoch 1/10**: accuracy: 0.6733 | loss: 0.7882 | val_accuracy: 0.8696 | val_loss: 0.3950
- **Epoch 3/10**: accuracy: 0.9577 | loss: 0.1178 | val_accuracy: 0.9680 | val_loss: 0.1201
- **Epoch 6/10**: accuracy: 0.9914 | loss: 0.0291 | val_accuracy: 0.9771 | val_loss: 0.0746
- **Epoch 10/10**: accuracy: 1.0000 | loss: 0.00036 | val_accuracy: 0.9817 | val_loss: 0.0796

**Skor Akhir Evaluasi:**
- **Validation Loss**: 0.07956
- **Validation Accuracy**: **98.17%** (0.98169)

Model berhasil melakukan klasifikasi dengan sangat baik dengan tingkat akurasi mencapai 98.17% pada data validasi.

---

### Cara Menjalankan
1. Pastikan library TensorFlow, NumPy, dan Pandas sudah terinstall:
   ```bash
   pip install tensorflow numpy pandas
   ```
2. Pastikan folder dataset `rockpaperscissors` diletakkan sejajar dengan file `prak8.py`.
3. Jalankan script menggunakan perintah:
   ```bash
   python prak8.py
   ```
