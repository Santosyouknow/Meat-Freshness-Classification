"""
===============================================================================
  PRESENTASI LIVE DEMO (VS CODE) — KLASIFIKASI KESEGARAN DAGING & XAI (CAM)
===============================================================================
Proyek  : Comparative Evaluation of Custom CNN and Lightweight Transfer Learning
          Architectures with Grad-CAM for Automated Meat Freshness Classification
Kampus  : S1 Informatika, Direktorat Kampus Surabaya, Telkom University
Dosen   : Tanzilal Mustaqim (Corresponding Author — tanzilal@telkomuniversity.ac.id)
GitHub  : https://github.com/Santosyouknow/Meat-Freshness-Classification

Cara Menjalankan di Terminal VS Code:
  1. Demo lengkap (Audit Near-Duplicate + Tabel 3-Seed + Ablasi + McNemar + Live Dual TFLite):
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

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS_JSON = os.path.join(PROJECT_ROOT, "ieee_final_results.json")
TFLITE_MB = os.path.join(PROJECT_ROOT, "meat_freshness_mobilenetv2.tflite")
TFLITE_EFF = os.path.join(PROJECT_ROOT, "meat_freshness_efficientnetb0.tflite")
SAMPLES_DIR = os.path.join(PROJECT_ROOT, "flutter_meat_scanner", "assets", "samples")

CLASSES = ["Fresh", "Half-Fresh", "Spoiled"]
CLASS_COLORS = {"Fresh": "#10B981", "Half-Fresh": "#F59E0B", "Spoiled": "#DC2626"}


def show_audit_and_protocol(data: dict) -> None:
    hw = data["hardware"]
    aud = data["dataset_audit"]
    pr = data["protocol"]
    print("\n" + "=" * 96)
    print("  [1/4] AUDIT NEAR-DUPLICATE, PROTOKOL ANTI-KEBOCORAN & PERANGKAT")
    print("=" * 96)
    print(f"  Perangkat       : {hw['cpu_model']} ({hw['physical_cores']}C/{hw['logical_threads']}T, {hw['ram_gb']} GB RAM)")
    print(f"  Dataset         : {aud['total_images']:,} citra RGB | Dimensi: {pr['img_size']}x{pr['img_size']} | Batch: {pr['batch_size']} | Epochs: {pr['epochs']} (+{pr['ft_epochs']} FT)")
    print(f"  Hyperparameter  : Optimizer={pr['optimizer']} | LR={pr['lr_base']} (FT={pr['lr_finetune']}) | Rotasi=+/-{pr['rotation_deg']:.0f} deg | Seeds={pr['seeds']}")
    print(f"  Audit Near-Dup  : dHash<={aud['dhash_threshold']} ({aud['images_with_dhash_neardup']} imgs) U Cosine>={aud['cosine_threshold']} ({aud['images_with_cosine_neardup']} imgs) = {aud['images_with_any_neardup']} imgs")
    print(f"  Klaster Unik    : {aud['unique_visual_groups']:,} grup visual | Kebocoran split acak biasa: {aud['naive_split_seed42_test_leaked_images']}/340 ({aud['naive_split_seed42_test_leaked_pct']}%)")
    print("  Solusi Kami     : Stratified Group Split 70/15/15 -> 0 klaster tumpang tindih (0% leakage) lintas 3 seed!")
    print("=" * 96)


def show_benchmark_and_ablation(data: dict) -> None:
    M = data["models_3seed_summary"]
    ab = data["ablation_seed42"]
    mcn = data["mcnemar_tests"]
    print("\n" + "=" * 102)
    print("  [2/4] BENCHMARK 5 MODEL (3-SEED MEAN +/- STD, LEAKAGE-FREE GROUP SPLIT, N=1,021 POOLED)")
    print("=" * 102)
    print(
        f"  {'Model Architecture':<29} | {'Test Acc (3s)':>14} | {'Macro F1 (3s)':>14} | "
        f"{'FalseFresh(3s)':>14} | {'Train(s)':>8} | {'Keras(ms)':>9}"
    )
    print("-" * 102)
    for name, s in M.items():
        acc = f"{s['acc_mean']*100:5.2f}+/-{s['acc_std']*100:4.2f}%"
        f1 = f"{s['f1_mean']*100:5.2f}+/-{s['f1_std']*100:4.2f}%"
        ff = f"{s['false_fresh_sum_3seeds']:2d} ({s['spoiled_as_fresh_sum_3seeds']} Sp)"
        print(f"  {name:<29} | {acc:>14} | {f1:>14} | {ff:>14} | {s['train_time_mean']:>8.1f} | {s['keras_cpu_latency_ms']:>9.1f}")
    print("=" * 102)

    mc_mb_ef = mcn["MobileNetV2_vs_EffNetB0_Frozen_pooled3seeds"]
    mc_base_ft = mcn["Baseline_vs_EffNetB0_FineTuned_pooled3seeds"]
    print(f"  McNemar Exact (n={mc_mb_ef['n_total']}): Baseline vs EffNetB0 FT p={mc_base_ft['p_value_exact']:.2e} | MobileNetV2 vs EffNetB0 Frozen p={mc_mb_ef['p_value_exact']:.4f}")

    print("\n" + "=" * 96)
    print("  [3/4] CONTROLLED ABLATION STUDY (SEED 42 — BUKTI RANDOMCONTRAST & BATCHNORM DRIFT)")
    print("=" * 96)
    for k, v in ab.items():
        print(f"  {k:<46} | Acc={v['test_accuracy']*100:5.2f}% | MaxValLoss={v['val_loss_max']:5.2f} | StdValLoss={v['val_loss_std']:4.2f}")
    print("=" * 96)


class OfflineTFLitePredictor:
    def __init__(self, model_path: str, norm_minus_one: bool):
        self.norm_minus_one = norm_minus_one
        self.interpreter = tf.lite.Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()
        self.in_det = self.interpreter.get_input_details()
        self.out_det = self.interpreter.get_output_details()
        self.probs_idx = next(i for i, d in enumerate(self.out_det) if list(d["shape"]) == [1, 3])
        self.cam_idx = next(i for i, d in enumerate(self.out_det) if list(d["shape"]) == [1, 7, 7])

    def predict(self, image_path: str) -> dict:
        img_bgr = cv2.imread(image_path)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_AREA)
        x = img_resized.astype(np.float32)
        if self.norm_minus_one:
            x = (x / 127.5) - 1.0
        x = np.expand_dims(x, axis=0)

        t0 = time.perf_counter()
        self.interpreter.set_tensor(self.in_det[0]["index"], x)
        self.interpreter.invoke()
        lat_ms = (time.perf_counter() - t0) * 1000.0

        probs = self.interpreter.get_tensor(self.out_det[self.probs_idx]["index"])[0]
        cam = self.interpreter.get_tensor(self.out_det[self.cam_idx]["index"])[0]
        cam_norm = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        hm_rgb = cv2.cvtColor(cv2.applyColorMap(cv2.resize(np.uint8(255 * cam_norm), (224, 224)), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        overlay = np.uint8(0.45 * hm_rgb + 0.55 * img_resized)
        pred_i = int(np.argmax(probs))
        return {
            "filename": os.path.basename(image_path),
            "label": CLASSES[pred_i],
            "confidence": float(probs[pred_i] * 100.0),
            "probs": probs,
            "latency_ms": lat_ms,
            "image_rgb": img_resized,
            "overlay_rgb": overlay,
        }


def main():
    parser = argparse.ArgumentParser(description="Live Demo Presentasi VS Code — Meat Freshness CNN + XAI")
    parser.add_argument("--image", type=str, default=None, help="Path citra daging kustom untuk diuji")
    parser.add_argument("--show", action="store_true", help="Buka jendela Matplotlib hasil visualisasi")
    args = parser.parse_args()

    with open(RESULTS_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    show_audit_and_protocol(data)
    show_benchmark_and_ablation(data)

    print("\n" + "=" * 96)
    print("  [4/4] LIVE DUAL-MODEL TFLITE FP16 OFFLINE (IDENTIK DENGAN FRESHMEATSCANNER.APK v2.1)")
    print("=" * 96)
    mb_pred = OfflineTFLitePredictor(TFLITE_MB, norm_minus_one=True)
    eff_pred = OfflineTFLitePredictor(TFLITE_EFF, norm_minus_one=False)

    paths = [args.image] if args.image else [
        os.path.join(SAMPLES_DIR, "sample_fresh.jpg"),
        os.path.join(SAMPLES_DIR, "sample_half_fresh.jpg"),
        os.path.join(SAMPLES_DIR, "sample_spoiled.jpg"),
    ]
    results = []
    for p in paths:
        r_mb = mb_pred.predict(p)
        r_ef = eff_pred.predict(p)
        print(
            f"  {r_mb['filename']:<22} | MobileNetV2: {r_mb['label']:<10} ({r_mb['confidence']:6.2f}%, {r_mb['latency_ms']:4.1f}ms) | "
            f"EfficientNetB0: {r_ef['label']:<10} ({r_ef['confidence']:6.2f}%, {r_ef['latency_ms']:4.1f}ms)"
        )
        results.append(r_mb)

    out_png = os.path.join(PROJECT_ROOT, "presentasi_demo_output.png")
    fig, axes = plt.subplots(len(results), 3, figsize=(12, 3.6 * len(results)))
    if len(results) == 1:
        axes = np.expand_dims(axes, axis=0)
    for row, res in enumerate(results):
        axes[row, 0].imshow(res["image_rgb"])
        axes[row, 0].set_title(f"Input: {res['filename']}", fontsize=9.5, fontweight="bold")
        axes[row, 0].axis("off")
        axes[row, 1].imshow(res["overlay_rgb"])
        axes[row, 1].set_title(f"CAM XAI: {res['label']} ({res['confidence']:.1f}%)", fontsize=9.5, fontweight="bold", color=CLASS_COLORS[res["label"]])
        axes[row, 1].axis("off")
        y_pos = np.arange(3)
        axes[row, 2].barh(y_pos, res["probs"] * 100, color=[CLASS_COLORS[c] for c in CLASSES], height=0.5)
        axes[row, 2].set_yticks(y_pos)
        axes[row, 2].set_yticklabels(CLASSES, fontsize=9, fontweight="bold")
        axes[row, 2].set_xlim(0, 110)
        axes[row, 2].set_title(f"Probabilitas ({res['latency_ms']:.1f} ms)", fontsize=9.5, fontweight="bold")
        axes[row, 2].grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    print(f"\n[OK] Visualisasi demo tersimpan ke: {out_png}")
    if args.show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
