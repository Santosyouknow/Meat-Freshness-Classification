# Klasifikasi Kesegaran Daging Berbasis CNN & Explainable AI (Grad-CAM) + Aplikasi Android Offline (TFLite)

[![Python](https://img.shields.io/badge/Python-3.12-3776AB.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16%20%7C%20TFLite%20FP16-FF6F00.svg)](https://www.tensorflow.org/)
[![Flutter](https://img.shields.io/badge/Flutter-Android%20APK%20v2.0%20(38.9%20MB)-02569B.svg)](https://flutter.dev/)
[![Test Accuracy](https://img.shields.io/badge/Best%20Test%20Accuracy-99.12%25-10B981.svg)](#hasil-eksperimen-4-model-ieee)
[![Spoiled Recall](https://img.shields.io/badge/Spoiled%20Recall-100.00%25-DC2626.svg)](#hasil-eksperimen-4-model-ieee)
[![Reproducible](https://img.shields.io/badge/Seed-42%20(70%2F15%2F15)-6366F1.svg)](Meat_Freshness_CNN_IEEE_Experiment.ipynb)

> **Tugas Besar & Paper IEEE Conference — Mata Kuliah Visi Komputer**  
> **Program Studi S1 Sains Data / Informatika — Telkom University Kampus Surabaya**

---

## Ringkasan Proyek

Repositori ini memuat keseluruhan implementasi *end-to-end* untuk klasifikasi mutu kesegaran daging 3 kelas (**`Fresh`**, **`Half-Fresh`**, **`Spoiled`**) secara non-destruktif berbasis citra RGB:

1. **Eksperimen Reproducible 4 Model CNN (Paper IEEE Conference):** Membandingkan **Custom CNN (Baseline)**, **Custom CNN + Augmentasi & Dropout**, **MobileNetV2 (Transfer Learning)**, dan **EfficientNetB0 (Transfer Learning)** pada dataset publik Kaggle Meat Freshness (**2.266 citra**) dengan **Stratified Split 70/15/15** dan **`seed = 42`**.
2. **Explainable AI (Grad-CAM & Spatial CAM):** Memvalidasi secara visual bahwa keputusan AI berfokus pada pigmen mioglobin dan tekstur jaringan daging—bukan nampan atau latar belakang.
3. **Aplikasi Android 100% Offline (`FreshMeatScanner.apk`):** Aplikasi mobile native berbasis **Flutter + TensorFlow Lite (`flutter_litert`, FP16 dual-output, 4.95 MB)** yang dapat memotret langsung dari kamera HP, mengambil foto dari galeri, menjalankan inferensi offline tanpa internet, dan menampilkan *overlay* peta atensi CAM real-time.
4. **Panduan Presentasi & Live Demo VS Code:** Skrip demo bersih ([`presentasi_vscode_demo.py`](presentasi_vscode_demo.py)) serta buku panduan belajar & 25 Q&A presentasi dosen ([`Buku_Panduan_Belajar_dan_QA_Presentasi.pdf`](Buku_Panduan_Belajar_dan_QA_Presentasi.pdf)).

---

## Unduh Aplikasi Android (`FreshMeatScanner.apk` v2.0 — Dual AI + Logo 3D)

- **Download APK (38.9 MB, Android `arm64-v8a`, 100% Offline):**  
  [FreshMeatScanner.apk (Direct Download)](https://github.com/Santosyouknow/Meat-Freshness-Classification/raw/main/FreshMeatScanner.apk)
- **Fitur APK v2.0:**
  - **Dual-Model Offline Switcher (`MobileNetV2` ↔ `EfficientNetB0`):** ganti model langsung di layar pemindai maupun di layar hasil untuk membandingkan akurasi & latensi (ms) secara real-time pada foto yang sama tanpa internet.
  - **UI Modern + Logo 3D Kustom:** tampilan *glassmorphism* + *Bento cards*, ikon aplikasi 3D di home screen Android, animasi *optical scan beam*, dan viewfinder kamera pro.
  - **Kamera HP, Galeri HP & 3 Sampel Dataset Cepat** (`Fresh`, `Half-Fresh`, `Spoiled`) + *overlay* heatmap Spatial CAM XAI dengan slider transparansi + riwayat pindaian sesi.

---

## Hasil Eksperimen 4 Model (IEEE)

Evaluasi dilakukan pada **Held-Out Test Set** independen (**340 citra**: `128 Fresh`, `119 Half-Fresh`, `93 Spoiled`), tanpa *data leakage* (`seed = 42`, `224×224`, `20 epoch`):

| Model | Test Accuracy | Macro F1-Score | Spoiled Recall | Total Params | Train Time (CPU) | Inference Latency (CPU) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Custom CNN (Baseline) | 90.00% | 90.58% | 93.55% (87/93) | 110,147 | 342.9 s | 25.8 ms |
| Custom CNN + Aug & Dropout | 87.94% | 88.92% | **100.00% (93/93)** | 110,819 | 627.1 s | 24.2 ms |
| **MobileNetV2 (Transfer Learning)** | **98.24%** | **98.38%** | **100.00% (93/93)** | **2,620,227** | **52.8 s** | **246.5 ms** |
| **EfficientNetB0 (Transfer Learning)** | **99.12%** | **99.19%** | **100.00% (93/93)** | 4,411,814 | 90.4 s | 408.2 ms |

> **Temuan Kunci Deployment:** **EfficientNetB0** meraih akurasi tertinggi (**99.12%**, hanya 3 kesalahan pada batas `Fresh <-> Half-Fresh`), sedangkan **MobileNetV2** dipilih sebagai mesin on-device di **`FreshMeatScanner.apk`** karena **40.6% lebih ringan**, **39.6% lebih cepat**, ukuran model TFLite FP16 hanya **4.95 MB**, dan tetap mempertahankan **100.00% Spoiled Recall** (0 daging busuk lolos).

### Visualisasi Utama Paper IEEE

| Kurva Pelatihan (Loss & Akurasi) | Confusion Matrix 4 Model |
| :---: | :---: |
| ![Training Curves](ieee_figures/fig4_training_curves.png) | ![Confusion Matrices](ieee_figures/fig5_confusion_matrices.png) |

| Validasi Explainable AI (Grad-CAM) | Analisis Salah Klasifikasi |
| :---: | :---: |
| ![Grad-CAM](ieee_figures/fig6_gradcam_mobilenetv2.png) | ![Misclassifications](ieee_figures/fig7_misclassifications.png) |

---

## Panduan Presentasi & Menjalankan Kode di VS Code

### 1. Instalasi Dependensi Python
```bash
pip install tensorflow opencv-python matplotlib seaborn pandas scikit-learn flask
```

### 2. Live Demo Presentasi di Terminal VS Code (Direkomendasikan)
Menampilkan ringkasan dataset `70/15/15`, tabel perbandingan 4 model IEEE, serta inferensi langsung model TFLite offline (identik dengan APK Android) beserta heatmap CAM XAI:
```bash
python presentasi_vscode_demo.py
```
Untuk menguji satu foto daging kustom sekaligus menampilkan jendela visualisasi:
```bash
python presentasi_vscode_demo.py --image "flutter_meat_scanner/assets/samples/sample_fresh.jpg" --show
```

### 3. Reproduksi Penuh Eksperimen 4 Model IEEE (`seed = 42`)
- Jalankan notebook Jupyter di VS Code / Google Colab: [`Meat_Freshness_CNN_IEEE_Experiment.ipynb`](Meat_Freshness_CNN_IEEE_Experiment.ipynb)
- Atau via skrip Python bersih:
```bash
python ieee_cnn_experiment.py
```

### 4. Konversi Ulang Model Keras ke TFLite FP16 Dual-Output
```bash
python export_tflite_model.py
```

### 5. Build Ulang Aplikasi Android Flutter (Opsional)
```bash
cd flutter_meat_scanner
flutter pub get
flutter test
flutter build apk --release --split-per-abi
```

### 6. Menjalankan Versi Web PWA Lokal (Opsional / Alternatif Laptop)
```bash
python mobile_app/app.py
```
Buka `http://localhost:5000` di browser laptop atau HP pada jaringan Wi-Fi yang sama.

---

## Struktur Repositori

```text
Meat-Freshness-Classification/
├── FreshMeatScanner.apk                         # Installer Android 100% Offline (30.0 MB, arm64-v8a)
├── Kelompok_PaperCNN_IEEE.pdf                   # Paper IEEE Conference (6 halaman, 2 kolom)
├── Kelompok_PaperCNN_IEEE.docx                  # File sumber Word Paper IEEE (live citations)
├── references_ieee_mendeley.bib                 # Daftar pustaka BibTeX (14 referensi IEEE)
├── Buku_Panduan_Belajar_dan_QA_Presentasi.pdf   # Buku panduan presentasi & 25 Q&A dosen
├── Buku_Panduan_Belajar_dan_QA_Presentasi.docx  # File sumber Word buku panduan
├── Buku_Panduan_Belajar_dan_QA_Presentasi.md    # Versi Markdown buku panduan
│
├── Meat_Freshness_CNN_IEEE_Experiment.ipynb     # Notebook reproducible 4 model (seed=42)
├── ieee_cnn_experiment.py                       # Skrip pelatihan & evaluasi 4 model IEEE
├── ieee_experiment_results.json                 # Rekap metrik lengkap 4 model
├── presentasi_vscode_demo.py                    # Skrip demo bersih khusus presentasi VS Code
├── export_tflite_model.py                       # Skrip konversi MobileNetV2 Keras -> TFLite FP16
├── demo_predict.py                              # Skrip inferensi tunggal + Grad-CAM Keras
├── eda_dataset.py                               # Skrip eksplorasi statistik dataset
├── mobilenetv2_meat_head.keras                  # Bobot classifier head MobileNetV2
├── efficientnetb0_meat_head.keras               # Bobot classifier head EfficientNetB0
├── meat_freshness_mobilenetv2.tflite            # Model FP16 dual-output on-device (4.95 MB)
│
├── flutter_meat_scanner/                        # Source code aplikasi Android native (Flutter)
│   ├── lib/main.dart                            # UI 3 layar (Hero, Scanner, Result + CAM Slider)
│   ├── lib/meat_classifier.dart                 # Engine TFLite on-device + renderer heatmap JET
│   ├── assets/models/                           # Model TFLite tertanam di APK
│   └── assets/samples/                          # 3 sampel uji bawaan (Fresh, Half-Fresh, Spoiled)
│
├── mobile_app/                                  # Aplikasi Web PWA + Backend Flask (opsional)
├── ieee_figures/                                # 7 gambar resolusi tinggi (300 DPI) Paper IEEE
├── archive (2)/                                 # Dataset Kaggle Meat Freshness (2.266 citra)
├── .vscode/settings.json                        # Konfigurasi tampilan bersih VS Code
└── README.md                                    # Dokumentasi resmi repositori
```

---

## Tim Kelompok & Kontribusi

| No. | Nama Anggota | NIM | Kontribusi Utama |
| :---: | :--- | :---: | :--- |
| 1 | **Pinaringan Iman Santoso** | `1203230037` | Desain eksperimen 4 model CNN, integrasi Grad-CAM, pengembangan Flutter Android APK & TFLite |
| 2 | **Gabriel Chrisoberryl Guevara Kaawoan** | `1203230041` | Kurasi dataset, stratified split 70/15/15, preprocessing & pipeline augmentasi |
| 3 | **Rizkia Putra Raditya** | `1203230083` | Evaluasi metrik kuantitatif, confusion matrix, analisis kesalahan klasifikasi & tabel IEEE |
| 4 | **Jonathan Ferdinand Mayon** | `1203230087` | Tinjauan pustaka (*Related Work*), manajemen sitasi IEEE & penulisan naskah |
| 5 | **Eldhien Anggi Dermawan Rambe** | `1203230109` | Visualisasi grafik/gambar 300 DPI, pengujian aplikasi, dokumentasi & penyusunan presentasi |
