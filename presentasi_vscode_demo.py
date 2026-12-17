"""
===============================================================================
  PRESENTASI LIVE DEMO (VS CODE) — KLASIFIKASI KESEGARAN DAGING & XAI (CAM)
===============================================================================
Proyek  : Klasifikasi Mutu Kesegaran Daging Berbasis CNN & Explainable AI
Kampus  : Telkom University Kampus Surabaya — Mata Kuliah Visi Komputer
GitHub  : https://github.com/Santosyouknow/Meat-Freshness-Classification

Anggota Kelompok:
  1. Pinaringan Iman Santoso             (1203230037)
  2. Gabriel Chrisoberryl Guevara Kaawoan (1203230041)
  3. Rizkia Putra Raditya                (1203230083)
  4. Jonathan Ferdinand Mayon            (1203230087)
  5. Eldhien Anggi Dermawan Rambe        (1203230109)

Cara Menjalankan di Terminal VS Code:
  1. Demo lengkap (Dataset + Tabel 4 Model IEEE + Live TFLite 3 Sampel):
       python presentasi_vscode_demo.py
  2. Uji satu citra kustom + tampilkan jendela visualisasi:
       python presentasi_vscode_demo.py --image "path/ke/foto_daging.jpg" --show
===============================================================================
"""

import argparse
import json
import os
import time

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import cv2
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

# ---------------------------------------------------------------------------
# Konfigurasi Global (100% Sinkron dengan Paper IEEE & Aplikasi Android APK)
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS_JSON = os.path.join(PROJECT_ROOT, "ieee_experiment_results.json")
TFLITE_MODEL = os.path.join(PROJECT_ROOT, "meat_freshness_mobilenetv2.tflite")
SAMPLES_DIR = os.path.join(PROJECT_ROOT, "flutter_meat_scanner", "assets", "samples")

CLASSES = ["Fresh", "Half-Fresh", "Spoiled"]
CLASS_COLORS = {
    "Fresh": "#10B981",
    "Half-Fresh": "#F59E0B",
    "Spoiled": "#DC2626",
}


# ---------------------------------------------------------------------------
# 1. Ringkasan Dataset & Protokol Eksperimen (70/15/15, Seed = 42)
# ---------------------------------------------------------------------------
def show_dataset_summary(data: dict) -> None:
    ds = data["dataset"]
    sc = ds["split_counts"]
    print("\n" + "=" * 86)
    print("  [1/3] RINGKASAN DATASET & PROTOKOL EKSPERIMEN (REPRODUCIBLE, SEED = 42)")
    print("=" * 86)
    print(f"  Total Citra     : {ds['total']:,} citra RGB (Kaggle Meat Freshness Dataset)")
    print(f"  Dimensi Input   : {ds['img_size']} x {ds['img_size']} piksel | Batch Size: {ds['batch_size']} | Epochs: {ds['epochs']}")
    print("  Hyperparameter  : Optimizer=Adam | LR=1e-3 (0.001) | Loss=SparseCatCE | Checkpoint=Best val_loss")
    print(f"  Pembagian Data  : Stratified Split 70% Train / 15% Val / 15% Held-Out Test (Seed={ds['seed']})")
    print("-" * 86)
    print(f"  {'Partisi':<12} | {'Fresh':>8} | {'Half-Fresh':>12} | {'Spoiled':>9} | {'Total':>8}")
    print("-" * 86)
    for split_key, label in [("train", "Train (70%)"), ("val", "Val (15%)"), ("test", "Test (15%)"), ("total", "TOTAL")]:
        row = sc[split_key]
        total_row = row["Fresh"] + row["Half-Fresh"] + row["Spoiled"]
        print(f"  {label:<12} | {row['Fresh']:>8} | {row['Half-Fresh']:>12} | {row['Spoiled']:>9} | {total_row:>8}")
    print("=" * 86)


# ---------------------------------------------------------------------------
# 2. Tabel Perbandingan 4 Model CNN (Sesuai Tabel II Paper IEEE)
# ---------------------------------------------------------------------------
def show_benchmark_table(data: dict) -> None:
    print("\n" + "=" * 96)
    print("  [2/3] PERBANDINGAN 4 MODEL CNN PADA HELD-OUT TEST SET (340 CITRA)")
    print("=" * 96)
    header = (
        f"  {'Model':<27} | {'Test Acc':>8} | {'Macro F1':>8} | "
        f"{'Spoiled Rec':>11} | {'Params':>10} | {'Train(s)':>8} | {'CPU(ms)':>7}"
    )
    print(header)
    print("-" * 96)
    for name, m in data["models"].items():
        acc = m["test_accuracy"] * 100
        f1 = m["macro_f1"] * 100
        sp_rec = m["classification_report"]["Spoiled"]["recall"] * 100
        params = m["total_params"]
        t_sec = m["training_time_sec"]
        lat = m["latency_ms"]
        print(
            f"  {name:<27} | {acc:>7.2f}% | {f1:>7.2f}% | "
            f"{sp_rec:>10.2f}% | {params:>10,} | {t_sec:>8.1f} | {lat:>7.1f}"
        )
    print("=" * 96)
    print("  Catatan: EfficientNetB0 unggul akurasi (99.12%), MobileNetV2 paling efisien untuk Android APK")
    print("           (40.6% lebih ringan, 39.6% lebih cepat, tetap 100% Spoiled Recall / 0 daging busuk lolos).")


# ---------------------------------------------------------------------------
# 3. Mesin Inferensi Offline TFLite (Identik dengan APK FreshMeatScanner.apk)
# ---------------------------------------------------------------------------
class OfflineTFLitePredictor:
    """Wrapper bersih untuk menjalankan model FP16 dual-output (probs + Spatial CAM 7x7)."""

    def __init__(self, model_path: str):
        self.interpreter = tf.lite.Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()
        self.in_det = self.interpreter.get_input_details()
        self.out_det = self.interpreter.get_output_details()
        self.probs_idx = next(i for i, d in enumerate(self.out_det) if list(d["shape"]) == [1, 3])
        self.cam_idx = next(i for i, d in enumerate(self.out_det) if list(d["shape"]) == [1, 7, 7])

    def predict(self, image_path: str) -> dict:
        img_bgr = cv2.imread(image_path)
        if img_bgr is None:
            raise FileNotFoundError(f"Citra tidak dapat dibaca: {image_path}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_AREA)

        # Normalisasi MobileNetV2: [0, 255] -> [-1.0, 1.0]
        x = (img_resized.astype(np.float32) / 127.5) - 1.0
        x = np.expand_dims(x, axis=0)

        t0 = time.perf_counter()
        self.interpreter.set_tensor(self.in_det[0]["index"], x)
        self.interpreter.invoke()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        probs = self.interpreter.get_tensor(self.out_det[self.probs_idx]["index"])[0]
        cam_7x7 = self.interpreter.get_tensor(self.out_det[self.cam_idx]["index"])[0]
        cam_norm = (cam_7x7 - cam_7x7.min()) / (cam_7x7.max() - cam_7x7.min() + 1e-8)

        heatmap_u8 = cv2.resize(np.uint8(255 * cam_norm), (224, 224), interpolation=cv2.INTER_LINEAR)
        heatmap_rgb = cv2.cvtColor(cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        overlay = np.uint8(0.45 * heatmap_rgb + 0.55 * img_resized)

        pred_idx = int(np.argmax(probs))
        return {
            "filename": os.path.basename(image_path),
            "label": CLASSES[pred_idx],
            "confidence": float(probs[pred_idx] * 100.0),
            "probs": probs,
            "latency_ms": latency_ms,
            "image_rgb": img_resized,
            "overlay_rgb": overlay,
        }


def print_prediction_card(res: dict) -> None:
    print(f"\n  File      : {res['filename']}")
    print(f"  Prediksi  : {res['label'].upper()} ({res['confidence']:.2f}%)  |  Latensi TFLite: {res['latency_ms']:.1f} ms")
    for cls_name, p in zip(CLASSES, res["probs"]):
        bar_len = int(round(p * 28))
        bar = "#" * bar_len + "-" * (28 - bar_len)
        print(f"    {cls_name:<11} [{bar}] {p * 100:6.2f}%")


def save_visual_panel(results: list, out_path: str, show_window: bool = False) -> None:
    n = len(results)
    fig, axes = plt.subplots(n, 3, figsize=(12.5, 3.8 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)
    fig.patch.set_facecolor("#FFFFFF")

    for row, res in enumerate(results):
        # Kolom 1: Citra Asli
        axes[row, 0].imshow(res["image_rgb"])
        axes[row, 0].set_title(f"Citra Input\n({res['filename']})", fontsize=10, fontweight="bold")
        axes[row, 0].axis("off")

        # Kolom 2: Overlay CAM XAI
        axes[row, 1].imshow(res["overlay_rgb"])
        axes[row, 1].set_title(
            f"Spatial CAM XAI (MobileNetV2 TFLite)\nPrediksi: {res['label']} ({res['confidence']:.2f}%)",
            fontsize=10,
            fontweight="bold",
            color=CLASS_COLORS[res["label"]],
        )
        axes[row, 1].axis("off")

        # Kolom 3: Grafik Probabilitas
        y_pos = np.arange(len(CLASSES))
        bars = axes[row, 2].barh(y_pos, res["probs"] * 100, color=[CLASS_COLORS[c] for c in CLASSES], height=0.52)
        axes[row, 2].set_yticks(y_pos)
        axes[row, 2].set_yticklabels(CLASSES, fontsize=9.5, fontweight="bold")
        axes[row, 2].set_xlim(0, 112)
        axes[row, 2].set_xlabel("Confidence (%)", fontsize=9)
        axes[row, 2].set_title(f"Probabilitas Kelas ({res['latency_ms']:.1f} ms)", fontsize=10, fontweight="bold")
        axes[row, 2].grid(axis="x", linestyle="--", alpha=0.45)
        for bar, p in zip(bars, res["probs"]):
            axes[row, 2].text(
                bar.get_width() + 2,
                bar.get_y() + bar.get_height() / 2,
                f"{p * 100:.1f}%",
                va="center",
                fontsize=9,
                fontweight="bold",
            )

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"\n[OK] Panel visualisasi demo tersimpan ke: {out_path}")
    if show_window:
        plt.show()
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Demo Presentasi VS Code — Meat Freshness CNN + XAI")
    parser.add_argument("--image", type=str, default=None, help="Path citra daging kustom untuk diuji")
    parser.add_argument("--show", action="store_true", help="Buka jendela Matplotlib hasil visualisasi")
    args = parser.parse_args()

    with open(RESULTS_JSON, "r", encoding="utf-8") as f:
        exp_data = json.load(f)

    show_dataset_summary(exp_data)
    show_benchmark_table(exp_data)

    print("\n" + "=" * 86)
    print("  [3/3] LIVE INFERENSI OFFLINE TFLITE (MODEL IDENTIK DENGAN FRESHMEATSCANNER.APK)")
    print("=" * 86)
    size_mb = os.path.getsize(TFLITE_MODEL) / (1024 * 1024)
    print(f"  Model TFLite : {os.path.basename(TFLITE_MODEL)} ({size_mb:.2f} MB, FP16 Dual-Output)")

    predictor = OfflineTFLitePredictor(TFLITE_MODEL)
    if args.image:
        sample_paths = [args.image]
    else:
        sample_paths = [
            os.path.join(SAMPLES_DIR, "sample_fresh.jpg"),
            os.path.join(SAMPLES_DIR, "sample_half_fresh.jpg"),
            os.path.join(SAMPLES_DIR, "sample_spoiled.jpg"),
        ]

    results = []
    for path in sample_paths:
        res = predictor.predict(path)
        print_prediction_card(res)
        results.append(res)

    out_png = os.path.join(PROJECT_ROOT, "presentasi_demo_output.png")
    save_visual_panel(results, out_png, show_window=args.show)


if __name__ == "__main__":
    main()
