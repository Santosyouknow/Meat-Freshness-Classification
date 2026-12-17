# BUKU PANDUAN BELAJAR & TANYA JAWAB PRESENTASI DOSEN
**Topik:** Klasifikasi Kesegaran Daging Berbasis Custom CNN, MobileNetV2, EfficientNetB0 & Grad-CAM XAI  
**Tim:** Pinaringan Iman Santoso (1203230037), Gabriel Chrisoberryl G. K. (1203230041), Rizkia Putra Raditya (1203230083), Jonathan Ferdinand Mayon (1203230087), Eldhien Anggi D. Rambe (1203230109)

## 1. Angka Kunci Eksperimen (Seed = 42, Split 70/15/15, Test = 340 Citra)
| Model | Test Acc | Macro F1 | Spoiled Recall | Params | Train Time | CPU Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Custom CNN (Baseline) | 90,00% | 90,58% | 93,55% (87/93) | 110.147 | 342,9 s | 25,8 ms |
| Custom CNN + Aug & Dropout | 87,94% | 88,92% | **100,00% (93/93)** | 110.819 | 627,1 s | 24,2 ms |
| MobileNetV2 (TL) | 98,24% | 98,38% | **100,00% (93/93)** | 2.620.227 | **52,8 s** | 246,5 ms |
| **EfficientNetB0 (TL)** | **99,12%** | **99,19%** | **100,00% (93/93)** | 4.411.814 | 90,4 s | 408,2 ms |

## 2. Ringkasan 20 Pertanyaan & Jawaban Presentasi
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
- **Poin Penguat:** Di aplikasi mobile kami, pengguna/penguji bahkan bisa mengganti (switch) kedua model secara langsung!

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
- **Jawaban Inti:** Kami membangun aplikasi Mobile-First Progressive Web App (PWA) berbasis HTML5/CSS3/JavaScript yang terhubung ke backend inferensi Flask + TensorFlow (REST API /api/predict). Aplikasi mendukung kamera langsung (WebRTC & native camera capture), unggah dari galeri HP, pemilih model MobileNetV2/EfficientNetB0, slider Grad-CAM real-time, dan riwayat scan.
- **Poin Penguat:** Keunggulan PWA: bisa langsung dibuka di Android maupun iOS tanpa install APK dan bisa di-'Add to Home Screen' seperti aplikasi native.

### Q17. Apakah aplikasi ini bisa langsung dipakai di pasar tradisional dengan pencahayaan redup atau jenis daging lain?
- **Jawaban Inti:** Belum langsung tanpa kalibrasi ulang, dan kami menuliskannya secara jujur sebagai keterbatasan di Section V Paper. Dataset publik saat ini didominasi potongan daging pada nampan dengan pencahayaan ritel yang cukup seragam. Untuk pasar tradisional, diperlukan pengumpulan data lapangan multi-spesies (sapi, ayam, kambing), augmentasi pencahayaan ekstrem, dan validasi silang dengan uji kimia TVB-N.
- **Poin Penguat:** Kejujuran ilmiah soal keterbatasan (limitations) justru bernilai tinggi di mata dosen penguji!

### Q18. Bagaimana agar aplikasi bisa berjalan 100% offline di HP tanpa server laptop?
- **Jawaban Inti:** Model MobileNetV2 (.keras) dapat dikonversi ke format TensorFlow Lite (TFLite) dengan kuantisasi INT8 / FP16 sehingga ukuran total model menyusut ke <3 MB dan dapat dijalankan langsung secara offline di Android/iOS (misalnya via Flutter atau TensorFlow.js di browser).
- **Poin Penguat:** Ini sudah masuk dalam roadmap pengembangan lanjutan proyek kami.

### Q19. Bagaimana jika pengguna mengunggah foto yang BUKAN daging (misalnya foto wajah atau meja)?
- **Jawaban Inti:** Pada sistem klasifikasi Softmax tertutup (closed-set), foto non-daging tetap dipaksa masuk ke salah satu dari 3 kelas. Solusi pengembangannya adalah menambahkan ambang batas kepercayaan (confidence threshold) atau mekanisme Out-of-Distribution (OOD) detection seperti referensi terbaru Bramantyo et al. (IEEE Access, 2026) yang kami sitasi di paper.
- **Poin Penguat:** Menyebut referensi paper sendiri [1] saat menjawab pertanyaan dosen akan memberi kesan penguasaan literatur yang sangat kuat!

### Q20. Berapa jumlah referensi 5 tahun terakhir yang kalian gunakan di Paper IEEE?
- **Jawaban Inti:** Total ada 14 referensi IEEE bernomor otomatis di Microsoft Word (Manage Sources), di mana 11 di antaranya terbit dalam 5 tahun terakhir (2021–2026) — melebihi syarat minimal 8 referensi — ditambah 3 paper fondasi utama (MobileNetV2 2018, EfficientNet 2019, Grad-CAM 2020).
- **Poin Penguat:** Seluruh sitasi terurut otomatis berdasarkan urutan kemunculan pertama sesuai standar IEEE Conference.
