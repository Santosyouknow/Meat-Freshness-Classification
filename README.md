# Comparative Evaluation of Custom CNN and Lightweight Transfer Learning Architectures with Grad-CAM for Automated Meat Freshness Classification

[![Python](https://img.shields.io/badge/Python-3.12-3776AB.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16%20%7C%20TFLite%20FP16-FF6F00.svg)](https://www.tensorflow.org/)
[![Flutter](https://img.shields.io/badge/Flutter-Android%20APK%20v2.1%20Offline-02569B.svg)](https://flutter.dev/)
[![3-Seed Acc](https://img.shields.io/badge/3--Seed%20Leakage--Free%20Acc-98.53%25-10B981.svg)](#hasil-eksperimen-5-model-leakage-free-3-seed)
[![Near-Dup Audit](https://img.shields.io/badge/Data%20Leakage-0%25%20(Group%20Split)-DC2626.svg)](#audit-near-duplicate--kebocoran-data)
[![IEEE Conference](https://img.shields.io/badge/Paper-IEEE%20Conference%20(6%20Hal)-6366F1.svg)](Kelompok_PaperCNN_IEEE.pdf)

> **Tugas Besar Final & Paper IEEE Conference — Mata Kuliah Visi Komputer**  
> **Program Studi S1 Informatika, Direktorat Kampus Surabaya, Telkom University**  
> **Dosen Pengampu & Corresponding Author:** Tanzilal Mustaqim (`tanzilal@telkomuniversity.ac.id`)

---

## Ringkasan Proyek

Repositori ini memuat seluruh paket final *end-to-end* untuk klasifikasi mutu kesegaran daging 3 kelas (**`Fresh`**, **`Half-Fresh`**, **`Spoiled`**) yang telah direvisi menyeluruh sesuai 21 poin review IEEE Conference:

1. **Audit *Near-Duplicate* & *Leakage-Free Stratified Group Split*:** Menggunakan **64-bit dHash (≤ 6)** dan **embedding cosine MobileNetV2 (≥ 0,94)** pada 2.266 citra Kaggle, ditemukan **`904` citra *near-duplicate*** (`1.673` klaster visual unik) yang menyebabkan **`29,71%` (`101/340`) kebocoran data uji** pada split acak biasa. Kami menggantinya dengan **Stratified Group Split 70/15/15 (0% kebocoran)** lintas **3 seed (`42, 43, 44`)**.
2. **Benchmark 5 Model + *Selective Fine-Tuning* + *Ablation Study* + Uji McNemar:** Membandingkan Custom CNN Baseline, Regularized Custom CNN (`±36°` rotasi), MobileNetV2 (Frozen), EfficientNetB0 (Frozen), dan **EfficientNetB0 (Fine-Tuned `block7a + top_conv`, `lr = 1e-5`)**, plus ablasi terkendali (`w/o RandomContrast`, `w/o BatchNorm`, & `Naive vs Group Split`).
3. **Explainable AI (Grad-CAM) & Analisis Risiko Keamanan Pangan (`False-Fresh`):** Melaporkan eksplisit kesalahan `Half-Fresh/Spoiled → Fresh`, Grad-CAM untuk **EfficientNetB0 (model terbaik)**, **MobileNetV2**, dan **citra salah klasifikasi** (*specular glare* & latar meja).
4. **Aplikasi Android 100% Offline (`FreshMeatScanner.apk` v2.1):** Aplikasi Flutter + `flutter_litert` dengan logo 3D kustom, **switcher langsung `MobileNetV2` ↔ `EfficientNetB0`**, model TFLite FP16 statis (`0` dynamic tensor, `4,95 MB` / `8,39 MB`, `13,9–23,0 ms` XNNPACK), dan overlay heatmap Spatial CAM real-time.

---

## Unduh Berkas Final & Aplikasi Android

- **Paper IEEE Conference Final (≤ 6 Halaman):** [`Kelompok_PaperCNN_IEEE.pdf`](Kelompok_PaperCNN_IEEE.pdf) | [`Kelompok_PaperCNN_IEEE.docx`](Kelompok_PaperCNN_IEEE.docx) | [`references_ieee_mendeley.bib`](references_ieee_mendeley.bib)
- **Lampiran NIM & Kontribusi Kelompok (Untuk Dosen):** [`Lembar_NIM_dan_Kontribusi_Kelompok.pdf`](Lembar_NIM_dan_Kontribusi_Kelompok.pdf)
- **Slide Presentasi Final (16 Slide — 12 Menit + 5 Menit Q&A):** [`Presentasi_Final_Tubes_Visi_Komputer.pdf`](Presentasi_Final_Tubes_Visi_Komputer.pdf) | [`Presentasi_Final_Tubes_Visi_Komputer.pptx`](Presentasi_Final_Tubes_Visi_Komputer.pptx)
- **Aplikasi Android 100% Offline v2.1 (`arm64-v8a`):** [Download `FreshMeatScanner.apk`](https://github.com/Santosyouknow/Meat-Freshness-Classification/raw/main/FreshMeatScanner.apk)

---

## Audit Near-Duplicate & Kebocoran Data

| Metrik Audit Dataset (Kaggle, `N = 2.266`) | Hasil Terukur |
| :--- | :---: |
| Near-Duplicate via 64-bit dHash (`Hamming ≤ 6`) | `481` citra |
| Near-Duplicate via Cosine Embedding (`≥ 0.94`, intra-kelas) | `824` citra |
| Gabungan Near-Duplicate → Klaster Visual Unik | **`904` citra → `1.673` klaster** |
| Kebocoran Data Uji pada Split Acak Biasa (`seed=42`) | **`101 / 340` (`29,71%`)** |
| Inflasi Akurasi Split Acak (3-Seed Mean) | `MobileNetV2: +0,59 pp` \| `EfficientNetB0: +0,88 pp` |
| Kebocoran pada Protokol Kami (`Stratified Group Split`) | **`0 / 1.021` (`0,00%`)** |

---

## Hasil Eksperimen 5 Model (Leakage-Free, 3-Seed `Mean ± Std`)

Dieksekusi pada **Intel Core i5-8300H (4C/8T, 2.30 GHz, 15.8 GB RAM)**, Python 3.12, TensorFlow 2.16.2 (`n = 1.021` total citra uji lintas seed `42, 43, 44`):

| Model Architecture | Test Accuracy (3 Seeds) | Macro F1 (3 Seeds) | Spoiled Recall | False-Fresh (3s) | Total Params | Train Time | Keras CPU | TFLite FP16 (XNNPACK) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Custom CNN (Baseline) | `87.17 ± 1.40%` | `88.01 ± 1.41%` | `93.04%` | `64` (`10` Sp) | `110,147` | `271.4 s` | `25.8 ms` | — |
| Custom CNN + Aug & Dropout | `85.50 ± 4.03%` | `85.94 ± 4.55%` | `97.92%` | `102` (`4` Sp) | `110,819` | `578.6 s` | `24.2 ms` | — |
| **MobileNetV2 (Frozen TL)** | `97.26 ± 1.72%` | `97.44 ± 1.61%` | `99.65%` | `9` (`0` Sp) | `2,620,227` | **`55.3 s`** | `246.5 ms` | **`4.95 MB · 13.9 ms`** |
| **EfficientNetB0 (Frozen TL)** | **`98.53 ± 0.51%`** | **`98.63 ± 0.48%`** | **`100.00%`** | `6` (`0` Sp) | `4,411,814` | `71.2 s` | `408.2 ms` | `8.39 MB · 23.0 ms` |
| **EfficientNetB0 (Fine-Tuned)** | `98.33 ± 0.61%` | `98.45 ± 0.55%` | **`100.00%`** | **`3` (`0` Sp)** | `4,411,814` | `142.3 s` | `408.2 ms` | `8.39 MB · 23.0 ms` |

- **Exact McNemar Test (`n = 1.021`):** Baseline vs. EfficientNetB0 FT `p = 2.55 × 10⁻²⁷`; MobileNetV2 vs. EfficientNetB0 Frozen `p = 0.0294 < 0.05` (signifikan); EfficientNetB0 Frozen vs. Fine-Tuned `p = 0.7905` (akurasi setara namun Fine-Tuning memangkas *False-Fresh* hingga **50%**: `6 → 3`).
- **Controlled Ablation Study (Seed 42):**
  - `Model 2 Full (Aug + BN + Drop)`: `80.88%` Acc, `Max ValLoss = 4.x`
  - `Model 2 w/o RandomContrast`: **`91.18%` Acc (`+10.30 pp`!)**, membuktikan jitter kontras mengganggu warna mioglobin!
  - `Model 2 w/o BatchNorm`: `Max ValLoss = 1.26` (`Std = 0.20`, **7× lebih stabil!**), membuktikan *BN running-stats drift* pemicu utama lonjakan `val_loss`.

### Visualisasi Utama Paper IEEE (`ieee_final_figures/`, 300 DPI)

| Kurva Pelatihan & Ablation Study | Confusion Matrix 4 Model (Seed 42) |
| :---: | :---: |
| ![Training & Ablation](ieee_final_figures/fig4_training_curves_ablation.png) | ![Confusion Matrices](ieee_final_figures/fig5_confusion_matrices.png) |

| Analisis Salah Klasifikasi + Grad-CAM | Grad-CAM: EfficientNetB0 vs MobileNetV2 |
| :---: | :---: |
| ![Misclass Grad-CAM](ieee_final_figures/fig6_misclass_gradcam.png) | ![Grad-CAM Comparison](ieee_final_figures/fig7_gradcam_comparison.png) |

---

## Panduan Reproduksi & Live Demo di VS Code

```bash
# 1. Instal dependensi Python
pip install tensorflow opencv-python matplotlib seaborn pandas scikit-learn scipy

# 2. Live demo cepat presentasi di Terminal VS Code (Audit + Tabel 3-Seed + Ablasi + Dual TFLite)
python presentasi_vscode_demo.py

# 3. Reproduksi penuh eksperimen 3-seed anti-kebocoran, ablation, fine-tuning & 7 gambar 300 DPI
python ieee_final_experiment.py

# 4. Konversi ulang static-shape [1,224,224,3] FP16 TFLite (MobileNetV2 & EfficientNetB0)
python export_tflite_model.py
```

---

## Tim Penulis & Kontribusi
- **Corresponding Author / Dosen Pengampu:** **Tanzilal Mustaqim\*** (`tanzilal@telkomuniversity.ac.id`) — *S1 Informatika, Direktorat Kampus Surabaya, Telkom University*
- **Anggota Kelompok:** Pinaringan Iman Santoso (`1203230037`), Gabriel Chrisoberryl Guevara Kaawoan (`1203230041`), Rizkia Putra Raditya (`1203230083`), Jonathan Ferdinand Mayon (`1203230087`), Eldhien Anggi Dermawan Rambe (`1203230109`). Rincian kontribusi tersedia di [`Lembar_NIM_dan_Kontribusi_Kelompok.pdf`](Lembar_NIM_dan_Kontribusi_Kelompok.pdf).
