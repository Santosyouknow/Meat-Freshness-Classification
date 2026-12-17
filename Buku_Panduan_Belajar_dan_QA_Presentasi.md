# BUKU PANDUAN BELAJAR & TANYA JAWAB PRESENTASI DOSEN
**Topik:** Klasifikasi Kesegaran Daging Berbasis Custom CNN, MobileNetV2, EfficientNetB0 & Grad-CAM XAI (+ Aplikasi Android APK Offline)  
**Tim:** Pinaringan Iman Santoso (1203230037), Gabriel Chrisoberryl G. K. (1203230041), Rizkia Putra Raditya (1203230083), Jonathan Ferdinand Mayon (1203230087), Eldhien Anggi D. Rambe (1203230109)  
**Repositori GitHub:** https://github.com/Santosyouknow/Meat-Freshness-Classification  
**Download Android APK (30 MB Offline):** https://github.com/Santosyouknow/Meat-Freshness-Classification/raw/main/FreshMeatScanner.apk

## 1. Angka Kunci Eksperimen (Seed = 42, Split 70/15/15, Test = 340 Citra)
| Model | Test Acc | Macro F1 | Spoiled Recall | Params | Train Time | CPU Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Custom CNN (Baseline) | 90,00% | 90,58% | 93,55% (87/93) | 110.147 | 342,9 s | 25,8 ms |
| Custom CNN + Aug & Dropout | 87,94% | 88,92% | **100,00% (93/93)** | 110.819 | 627,1 s | 24,2 ms |
| MobileNetV2 (TL) | 98,24% | 98,38% | **100,00% (93/93)** | 2.620.227 | **52,8 s** | 246,5 ms |
| **EfficientNetB0 (TL)** | **99,12%** | **99,19%** | **100,00% (93/93)** | 4.411.814 | 90,4 s | 408,2 ms |

> **Deployment Android Offline:** `FreshMeatScanner.apk` (`30,0 MB`, `arm64-v8a`, Flutter + `flutter_litert`) memuat `meat_freshness_mobilenetv2.tflite` (FP16 dual-output, `4,95 MB`) dengan latensi inferensi **8–16 ms** via XNNPACK dan berjalan **100% offline** tanpa server/internet.

## 1B. Hyperparameter Pelatihan Lengkap (`ieee_cnn_experiment.py`)
| Hyperparameter | Nilai / Konfigurasi | Keterangan |
| :--- | :--- | :--- |
| Random Seed | `42` (Python, NumPy, TensorFlow, Split) | 100% deterministik & *reproducible* |
| Input Image Size | `224 × 224 × 3` (RGB, `cv2.INTER_AREA`) | Dimensi baku ImageNet |
| Data Split | Stratified `70% / 15% / 15%` | `1.586` Train / `340` Val / `340` Test |
| Epochs | `20` epoch (semua 4 model) | Perbandingan adil (*apple-to-apple*) |
| Batch Size | `32` (Train & Eval) / `64` (Feature Extract) | Seimbang antara gradien & memori |
| Optimizer | `Adam` | Adaptif, konvergen cepat |
| Learning Rate | `1e-3` (`0,001`) | Diseragamkan di seluruh 4 model |
| Loss Function | `sparse_categorical_crossentropy` | Klasifikasi 3 kelas label integer |
| Normalisasi | Custom CNN `[0,1]`, MobileNetV2 `[-1,1]`, EffNetB0 internal | Mengikuti praproses baku tiap backbone |
| Data Augmentation | Flip H+V, Rotation `±10%`, Zoom `±10%`, Contrast `±10%` | Online di Training Set saja (Model 2) |
| Regularisasi | Model 2: `BN` + `Dropout(0.35, 0.25)` \| TL: `BN` + `Dropout(0.30, 0.20)` | Menekan *overfitting* |
| Transfer Learning | Frozen Backbone (`trainable=False`) + Head `256→128→3` | Hemat waktu latih & cegah *overfitting* |
| Callback / Patience | `ModelCheckpoint(monitor='val_loss', save_best_only=True)` | Tanpa EarlyStopping/patience; bobot terbaik otomatis dipakai uji |

## 2. Urutan Live Demo di VS Code & HP Android
### A. Demo VS Code (Laptop)
1. Buka 4 file inti di VS Code: `presentasi_vscode_demo.py`, `ieee_cnn_experiment.py`, `export_tflite_model.py`, `flutter_meat_scanner/lib/meat_classifier.dart`.
2. Jalankan di Terminal VS Code:
   ```bash
   python presentasi_vscode_demo.py
   ```
3. Tunjukkan ringkasan dataset 70/15/15, tabel 4 model IEEE, hasil inferensi TFLite (8–16 ms), lalu buka `presentasi_demo_output.png` di tab VS Code.

### B. Demo Aplikasi Android 100% Offline (`FreshMeatScanner.apk`)
1. Buka **Fresh Meat Scanner** di HP Android (berjalan offline penuh tanpa server laptop).
2. Tekan **Scan Meat Freshness** -> pilih **Kamera HP**, **Galeri HP**, atau 3 sampel cepat (`Fresh`, `Half-Fresh`, `Spoiled`).
3. Di layar hasil, tunjukkan prediksi kelas, confidence bar, rekomendasi keamanan pangan, dan geser **slider CAM XAI (0%–85%)**.

## 3. Ringkasan 25 Pertanyaan & Jawaban Presentasi Dosen
### Q1. Kenapa pembagian datanya 70/15/15 dan bukan 80/20 biasa?
- **Jawaban Inti:** Karena dalam standar evaluasi ilmiah IEEE, kita wajib memisahkan Validation Set (15%, 340 citra) untuk pemilihan model/checkpoint terbaik (best val_loss) dari Held-Out Test Set (15%, 340 citra) yang benar-benar tidak pernah disentuh selama pelatihan agar evaluasi akhir 100% objektif.
- **Poin Penguat:** Jika hanya memakai 80/20 tanpa test set terpisah, pemilihan epoch terbaik pada validation set berisiko membuat skor terlalu optimistis (validation overfitting).

### Q2. Apa arti Stratified Split dan kenapa harus menggunakan Seed = 42?
- **Jawaban Inti:** Stratified split memastikan proporsi ketiga kelas (37,6% Fresh, 34,8% Half-Fresh, 27,5% Spoiled) terjaga persis sama di Train, Validation, dan Test. Fixed seed = 42 menjamin pembagian data dan inisialisasi bobot bersifat deterministik sehingga dosen atau peneliti lain dapat mengulang notebook kami dan memperoleh hasil yang konsisten (reproducible).
- **Poin Penguat:** Sesuai ketentuan tugas, seluruh eksperimen bisa diulang langsung lewat notebook Meat_Freshness_CNN_IEEE_Experiment.ipynb di GitHub kami.

### Q3. Bagaimana kalian memastikan tidak ada Data Leakage pada eksperimen ini?
- **Jawaban Inti:** Ada tiga pengaman: (1) Kami mengecek tumpang tindih nama file (0 overlap), (2) Data augmentation hanya diterapkan secara online pada Training Set dan tidak pernah pada Validation/Test Set, dan (3) Test Set dikunci hingga pelatihan selesai total.
- **Poin Penguat:** Dengan tidak mengaugmentasi sebelum split, tidak mungkin ada versi rotasi/flip dari citra yang sama masuk ke train dan test sekaligus.

### Q4. Kenapa semua gambar di-resize ke 224×224 padahal ukuran aslinya 416×416?
- **Jawaban Inti:** Resolusi 224×224 piksel adalah dimensi input baku pre-trained ImageNet untuk MobileNetV2 dan EfficientNetB0. Menyeragamkan seluruh 4 model ke 224×224 menjamin perbandingan eksperimen yang adil (apple-to-apple) sekaligus menghemat memori dan waktu komputasi hingga ~3,4×.
- **Poin Penguat:** Kami memakai interpolasi cv2.INTER_AREA yang optimal untuk downsampling tanpa memunculkan artefak aliasing.

### Q5. Kenapa normalisasi pikselnya berbeda-beda antara Custom CNN, MobileNetV2, dan EfficientNetB0?
- **Jawaban Inti:** Setiap arsitektur pre-trained mengharapkan skala input yang sama dengan saat dilatih di ImageNet. Custom CNN memakai [0, 1] (x/255), MobileNetV2 memakai [-1, 1] (mobilenet_v2.preprocess_input), sedangkan EfficientNetB0 memiliki layer rescaling internal sehingga memakai efficientnet.preprocess_input.
- **Poin Penguat:** Jika salah normalisasi (misalnya membagi 255 pada EfficientNetB0), akurasi transfer learning bisa anjlok drastis.

### Q6. [PERTANYAAN JEBAKAN!] Kenapa Custom CNN + Augmentasi & Dropout akurasinya malah LEBIH RENDAH (87,94%) daripada Baseline tanpa augmentasi (90,00%), dan val_loss-nya melonjak di epoch awal?
- **Jawaban Inti:** Ini temuan ilmiah yang sangat menarik! Ada dua penyebab teknis: (1) Kombinasi BatchNormalization + augmentasi acak kuat pada CNN 3-layer kecil yang dilatih singkat (20 epoch) memicu pergeseran statistik running-mean/variance pada awal pelatihan, dan (2) RandomContrast ±10% sedikit menggeser intensitas warna merah muda sehingga batas halus Fresh vs Half-Fresh lebih sulit dipisahkan dalam 20 epoch. NAMUN perhatikan efek positif besarnya: Recall kelas Spoiled melonjak dari 93,55% (6 daging busuk lolos!) menjadi 100,00% (0 daging busuk lolos!).
- **Poin Penguat:** Jadi augmentasi & dropout tetap berhasil membuat model lebih aman terhadap kelas kritis Spoiled; untuk mengangkat akurasi keseluruhan, model scratch butuh epoch lebih panjang (40–50 epoch) dan sebaiknya menghindari RandomContrast agar fitur warna mioglobin tidak terdistorsi.

### Q7. Kenapa waktu latih MobileNetV2 (52,8 detik) dan EfficientNetB0 (90,4 detik) jauh LEBIH CEPAT dibanding Custom CNN Baseline (342,9 detik) padahal parameternya jutaan?
- **Jawaban Inti:** Karena pada pendekatan Transfer Learning berbasis Frozen Backbone (trainable=False), ekstraksi fitur melewati backbone hanya dilakukan SATU KALI di awal (forward pass tanpa backpropagation). Selama 20 epoch berikutnya, optimasi Adam hanya memperbarui bobot classifier head berukuran kecil, sehingga tiap epoch hanya butuh ~1 detik di CPU.
- **Poin Penguat:** Sebaliknya, pada Custom CNN dari nol, seluruh bobot konvolusi harus dihitung gradien dan diperbarui di setiap batch sepanjang 20 epoch.

### Q8. EfficientNetB0 akurasinya 99,12% sedangkan MobileNetV2 98,24%. Jadi mana yang lebih baik dipakai di aplikasi mobile?
- **Jawaban Inti:** Tergantung prioritas deployment (Accuracy vs Efficiency Trade-off). Jika prioritasnya akurasi maksimal di server/cloud, EfficientNetB0 unggul (+0,88%, hanya 3 salah dari 340 citra). Namun untuk perangkat mobile/edge dengan keterbatasan CPU dan baterai, MobileNetV2 lebih ideal karena 40,6% lebih ringan (2,62M vs 4,41M parameter) dan 39,6% lebih cepat (246,5 ms vs 408,2 ms) sembari tetap menjaga 100% Spoiled Recall.
- **Poin Penguat:** Di aplikasi Android offline kami (FreshMeatScanner.apk), kami menanamkan MobileNetV2 TFLite FP16 (4,95 MB) agar responsif dan hemat baterai; sementara di Web PWA (mobile_app/app.py), penguji tetap bisa membandingkan MobileNetV2 vs EfficientNetB0 secara langsung.

### Q9. Kenapa kalian tidak melakukan Fine-Tuning (unfreeze sebagian layer backbone)?
- **Jawaban Inti:** Dengan frozen backbone saja, MobileNetV2 dan EfficientNetB0 sudah mencapai 98,24%–99,12% pada 340 citra uji dengan konvergensi stabil dalam 5 epoch. Membuka seluruh/sebagian layer (fine-tuning) pada dataset 1.586 citra berisiko menimbulkan overfitting bila learning rate tidak sangat kecil. Kami mencantumkan selective fine-tuning (10^-5) sebagai saran penelitian lanjutan di Section V.
- **Poin Penguat:** Ini juga membuktikan bahwa fitur visual ImageNet sudah sangat kaya untuk menangkap warna dan tekstur pangan.

### Q10. Kenapa kalian tidak menggunakan arsitektur deteksi objek seperti YOLO atau Vision Transformer (ViT)?
- **Jawaban Inti:** Pertama, fokus tugas kita adalah klasifikasi mutu citra daging terpusat (single-object image classification), di mana CNN ringan jauh lebih efisien dibanding detektor multi-objek seperti YOLO. Kedua, Vision Transformer (ViT) membutuhkan puluhan hingga ratusan ribu citra agar tidak overfit dan berlatensi tinggi di CPU, sedangkan MobileNetV2/EfficientNetB0 didesain khusus untuk dataset menengah dan perangkat mobile.
- **Poin Penguat:** YOLO cocok sebagai tahap lanjutan bila ingin mendeteksi banyak potongan daging sekaligus di satu meja pasar.

### Q11. Pada Confusion Matrix, kenapa kesalahan model terbaik (3 error di EfficientNetB0, 6 error di MobileNetV2) semuanya terjadi antara Fresh dan Half-Fresh, dan nol di Spoiled?
- **Jawaban Inti:** Secara biologis, degradasi daging bersifat kontinu (bukan loncatan mendadak). Transisi awal dari Fresh ke Half-Fresh memiliki kemiripan warna yang sangat tipis, diperparah oleh pantulan cahaya lampu (specular glare) pada permukaan lemak basah seperti yang kami tampilkan pada Fig. 6 (Misclassification Analysis). Sebaliknya, daging Spoiled sudah mengalami oksidasi metmyoglobin yang sangat kontras sehingga mudah dibedakan 100%.
- **Poin Penguat:** Dari sisi keamanan pangan, error Fresh <-> Half-Fresh risikonya jauh lebih rendah dibanding memprediksi Spoiled sebagai Fresh.

### Q12. Apa bedanya angka akurasi di Laporan UTS (99,11% MobileNetV2) dengan Paper IEEE terbaru (99,12% EfficientNetB0, 98,24% MobileNetV2)?
- **Jawaban Inti:** Perbedaannya murni karena protokol pembagian data yang lebih ketat! Pada UTS sebelumnya kami memakai split bawaan Kaggle 80/20 (1.815 train / 451 valid tanpa test set terpisah). Untuk Paper IEEE Pekan 10, sesuai instruksi rubrik, kami menerapkan Stratified 3-way Split 70/15/15 (1.586 train / 340 val / 340 held-out test, seed=42) dan melaporkan skor murni pada Test Set yang belum pernah dilihat model.
- **Poin Penguat:** Hasil keduanya sama-sama konsisten >98% dan 100% Spoiled Recall, membuktikan ketangguhan metode kami.

### Q13. Apa manfaat nyata Grad-CAM di proyek ini? Bukankah tanpa Grad-CAM akurasinya sudah 99%?
- **Jawaban Inti:** Akurasi tinggi tidak selalu berarti model belajar fitur yang benar (fenomena shortcut learning). Tanpa Grad-CAM, bisa saja model menebak 'Spoiled' hanya karena warna nampan atau pencahayaan ruangan. Grad-CAM memvalidasi secara visual bahwa area aktivasi terpanas (merah) benar-benar berada di serat otot, diskolorasi pigmen, dan lemak daging, sementara nampan stainless steel tetap biru (diabaikan).
- **Poin Penguat:** Ini membangun kepercayaan pengguna dan inspektor keamanan pangan terhadap sistem AI.

### Q14. Bagaimana cara kerja Grad-CAM secara singkat, dan layer mana yang kalian ambil?
- **Jawaban Inti:** Grad-CAM mengambil output feature map dari lapisan konvolusi terakhir yang masih mempertahankan informasi spasial (7×7) — yaitu layer 'out_relu' pada MobileNetV2 dan 'top_activation' pada EfficientNetB0. Lalu TensorFlow GradientTape menghitung gradien skor kelas prediksi terhadap setiap channel feature map, merata-ratakannya menjadi bobot α_k^c, mengalikannya dengan peta aktivasi, menyaring nilai positif dengan ReLU, dan memproyeksikannya sebagai heatmap 224×224.
- **Poin Penguat:** Nilai positif (ReLU) dipilih karena kita hanya ingin melihat fitur yang mendukung kelas tersebut, bukan yang menolaknya.

### Q15. Apa arti warna merah, kuning, hijau, dan biru pada heatmap Grad-CAM?
- **Jawaban Inti:** Kami menggunakan skema warna JET: merah tua menandakan kontribusi/atensi tertinggi (area kunci keputusan AI), kuning/hijau menandakan kontribusi sedang, dan biru tua menandakan area yang tidak berpengaruh (bobot ~0).
- **Poin Penguat:** Di aplikasi mobile, pengguna bisa menggeser slider opacity 0%–85% untuk membandingkan foto asli dan area atensi Grad-CAM.

### Q16. Bagaimana arsitektur aplikasi mobile yang kalian buat?
- **Jawaban Inti:** Kami membangun aplikasi Android native siap instal (FreshMeatScanner.apk, 30,0 MB) berbasis Flutter + runtime TensorFlow Lite (flutter_litert) yang berjalan 100% offline langsung di HP tanpa internet/server. Di dalamnya tertanam model MobileNetV2 FP16 dual-output (4,95 MB) untuk prediksi 3 kelas sekaligus peta atensi CAM real-time, mendukung kamera HP, galeri, 3 sampel cepat bawaan, slider transparansi heatmap, dan riwayat scan.
- **Poin Penguat:** Selain APK Android native, kami juga menyediakan versi Web PWA (Flask + HTML5 di folder mobile_app/) sebagai alternatif pengujian cepat lewat browser laptop/iOS yang mendukung switch langsung antara MobileNetV2 dan EfficientNetB0.

### Q17. Apakah aplikasi ini bisa langsung dipakai di pasar tradisional dengan pencahayaan redup atau jenis daging lain?
- **Jawaban Inti:** Belum langsung tanpa kalibrasi ulang, dan kami menuliskannya secara jujur sebagai keterbatasan di Section V Paper. Dataset publik saat ini didominasi potongan daging pada nampan dengan pencahayaan ritel yang cukup seragam. Untuk pasar tradisional, diperlukan pengumpulan data lapangan multi-spesies (sapi, ayam, kambing), augmentasi pencahayaan ekstrem, dan validasi silang dengan uji kimia TVB-N.
- **Poin Penguat:** Kejujuran ilmiah soal keterbatasan (limitations) justru bernilai tinggi di mata dosen penguji!

### Q18. Apakah aplikasi ini benar-benar bisa berjalan 100% offline di HP tanpa server laptop?
- **Jawaban Inti:** Ya, sudah 100% offline! Kami sudah mengonversi model MobileNetV2 (.keras) menjadi TensorFlow Lite terkuantisasi FP16 (meat_freshness_mobilenetv2.tflite, 4,95 MB) lewat export_tflite_model.py dan mengompilasinya ke dalam FreshMeatScanner.apk. Bahkan saat HP dalam mode pesawat (airplane mode), kamera/galeri dan inferensi AI tetap berjalan lancar dalam hitungan milidetik.
- **Poin Penguat:** Ini membuktikan proyek kami tidak berhenti di notebook eksperimen saja, melainkan benar-benar tuntas sampai tahap edge deployment nyata.

### Q19. Bagaimana jika pengguna mengunggah foto yang BUKAN daging (misalnya foto wajah atau meja)?
- **Jawaban Inti:** Pada sistem klasifikasi Softmax tertutup (closed-set), foto non-daging tetap dipaksa masuk ke salah satu dari 3 kelas. Solusi pengembangannya adalah menambahkan ambang batas kepercayaan (confidence threshold) atau mekanisme Out-of-Distribution (OOD) detection seperti referensi terbaru Bramantyo et al. (IEEE Access, 2026) yang kami sitasi di paper.
- **Poin Penguat:** Menyebut referensi paper sendiri [1] saat menjawab pertanyaan dosen akan memberi kesan penguasaan literatur yang sangat kuat!

### Q20. Berapa jumlah referensi 5 tahun terakhir yang kalian gunakan di Paper IEEE?
- **Jawaban Inti:** Total ada 14 referensi IEEE bernomor otomatis di Microsoft Word (Manage Sources), di mana 11 di antaranya terbit dalam 5 tahun terakhir (2021–2026) — melebihi syarat minimal 8 referensi — ditambah 3 paper fondasi utama (MobileNetV2 2018, EfficientNet 2019, Grad-CAM 2020).
- **Poin Penguat:** Seluruh sitasi terurut otomatis berdasarkan urutan kemunculan pertama sesuai standar IEEE Conference.

### Q21. Bagaimana proses konversi model Keras (.keras) menjadi TensorFlow Lite (.tflite) untuk Android?
- **Jawaban Inti:** Di skrip export_tflite_model.py, kami menggabungkan backbone MobileNetV2 ImageNet, classifier head terlatih (mobilenetv2_meat_head.keras), dan layer peta aktivasi spasial 7×7 ke dalam satu model dual-output. Model diekspor via SavedModel (kompatibel Keras 3) lalu dikonversi dengan TFLiteConverter menggunakan kuantisasi FP16 (supported_types=[tf.float16]), menghasilkan file 4,95 MB dengan akurasi identik terhadap model FP32 aslinya.
- **Poin Penguat:** Kuantisasi FP16 memangkas ukuran bobot hampir 50% tanpa memerlukan dataset kalibrasi representatif seperti INT8 penuh dan menjaga akurasi sampel tetap 99,79%–100%.

### Q22. Bagaimana aplikasi Android menampilkan heatmap CAM secara offline padahal di HP tidak ada TensorFlow GradientTape?
- **Jawaban Inti:** Kami merancang model TFLite ber-output ganda (dual-output): Output 0 adalah vektor probabilitas Softmax [1, 3], dan Output 1 adalah peta aktivasi spasial Spatial CAM [1, 7, 7] hasil rata-rata aktivasi positif (ReLU) dari lapisan konvolusi terakhir out_relu MobileNetV2. Di Flutter (lib/meat_classifier.dart), matriks 7×7 tersebut di-normalisasi [0, 1], di-upsample secara bilinear ke 224×224, lalu diwarnai dengan skema JET langsung di Dart untuk ditampilkan sebagai overlay interaktif.
- **Poin Penguat:** Desain dual-output ini sangat cerdas karena hanya membutuhkan 1 kali forward pass di HP tanpa backpropagation.

### Q23. Kenapa inferensi TFLite di skrip demo (8–16 ms) jauh lebih cepat dibanding Keras penuh (246,5 ms)?
- **Jawaban Inti:** TensorFlow Lite membekukan grafik komputasi (frozen graph), menggabungkan operasi berurutan (operator fusion seperti Conv+BN+ReLU), menggunakan delegasi XNNPACK berbasis instruksi SIMD CPU, serta menghilangkan overhead Python eager execution dari Keras penuh. Hasilnya percepatan inferensi hingga >15× lebih cepat!
- **Poin Penguat:** Angka 246,5 ms di Paper IEEE dilaporkan secara konsisten memakai Keras penuh untuk seluruh 4 model agar perbandingannya 100% adil (apple-to-apple).

### Q24. Kenapa ukuran APK-nya 30 MB dan menggunakan arsitektur arm64-v8a?
- **Jawaban Inti:** Kami membangun APK dengan flag --split-per-abi sehingga hanya menyertakan pustaka native arm64-v8a (arsitektur prosesor >99% HP Android modern sejak 2017) plus Flutter engine, library TensorFlow Lite C++ (libtensorflowlite_jni.so), dan model FP16 4,95 MB. Hasilnya ukuran turun drastis dari 73,2 MB (universal) menjadi hanya 30,0 MB sehingga sangat ringan diunduh langsung dari GitHub.
- **Poin Penguat:** Versi fallback 32-bit (app-armeabi-v7a-release.apk, 25,4 MB) juga tetap kami sediakan di folder build jika diperlukan.

### Q25. Jika dosen meminta melihat langsung kode di VS Code untuk membuktikan keaslian & reproducibility, file apa saja yang harus dibuka?
- **Jawaban Inti:** Buka 4 file inti secara berurutan di VS Code: (1) Meat_Freshness_CNN_IEEE_Experiment.ipynb / ieee_cnn_experiment.py untuk menunjukkan stratified split 70/15/15 dengan seed=42 dan 4 arsitektur model; (2) export_tflite_model.py untuk menunjukkan konversi Keras -> TFLite FP16 dual-output; (3) presentasi_vscode_demo.py untuk menjalankan demo live di terminal VS Code; dan (4) flutter_meat_scanner/lib/meat_classifier.dart untuk menunjukkan inferensi offline di HP Android.
- **Poin Penguat:** Seluruh file tersebut 100% sinkron dengan repositori GitHub resmi kelompok kami.
