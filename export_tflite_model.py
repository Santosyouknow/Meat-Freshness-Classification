"""
Konversi Model Keras MobileNetV2 -> TensorFlow Lite (FP16 Dual-Output)
======================================================================
Proyek : Klasifikasi Kesegaran Daging + Explainable AI (Grad-CAM / Spatial CAM)
Tim    : Visi Komputer — Telkom University Kampus Surabaya

Output model TFLite (meat_freshness_mobilenetv2.tflite, ~4.95 MB):
  - Input  : float32 [1, 224, 224, 3] ternormalisasi ke [-1, 1]
  - Output :
      1) probs       [1, 3]    -> probabilitas Softmax (Fresh, Half-Fresh, Spoiled)
      2) spatial_cam [1, 7, 7] -> peta atensi spasial dari layer out_relu MobileNetV2
"""

import os
import shutil
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
HEAD_PATH = os.path.join(PROJECT_ROOT, "mobilenetv2_meat_head.keras")
OUT_TFLITE = os.path.join(PROJECT_ROOT, "meat_freshness_mobilenetv2.tflite")
FLUTTER_ASSET_TFLITE = os.path.join(
    PROJECT_ROOT, "flutter_meat_scanner", "assets", "models", "meat_freshness_mobilenetv2.tflite"
)
CLASSES = ["Fresh", "Half-Fresh", "Spoiled"]


def build_dual_output_model() -> tf.keras.Model:
    """Gabungkan backbone MobileNetV2 ImageNet + classifier head terlatih + peta CAM 7x7."""
    base_model = MobileNetV2(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
    head_model = tf.keras.models.load_model(HEAD_PATH)

    inp = tf.keras.Input(shape=(224, 224, 3), name="input_image")
    feat_map = base_model(inp, training=False)          # [None, 7, 7, 1280]
    probs = head_model(feat_map, training=False)        # [None, 3]
    spatial_cam = tf.keras.layers.Lambda(
        lambda x: tf.reduce_mean(tf.nn.relu(x), axis=-1),
        name="spatial_cam",
    )(feat_map)                                         # [None, 7, 7]

    return tf.keras.Model(
        inputs=inp,
        outputs=[probs, spatial_cam],
        name="FreshMeatScanner_MobileNetV2",
    )


def export_fp16_tflite(model: tf.keras.Model) -> None:
    """Ekspor model Keras 3 ke SavedModel lalu kuantisasi FP16 ke format .tflite."""
    saved_dir = os.path.join(PROJECT_ROOT, "_tmp_saved_model_mb")
    try:
        model.export(saved_dir)
        converter = tf.lite.TFLiteConverter.from_saved_model(saved_dir)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
        tflite_bytes = converter.convert()
    finally:
        shutil.rmtree(saved_dir, ignore_errors=True)

    with open(OUT_TFLITE, "wb") as f:
        f.write(tflite_bytes)

    if os.path.isdir(os.path.dirname(FLUTTER_ASSET_TFLITE)):
        shutil.copy2(OUT_TFLITE, FLUTTER_ASSET_TFLITE)

    size_mb = os.path.getsize(OUT_TFLITE) / (1024 * 1024)
    print(f"[OK] Model TFLite FP16 tersimpan: {OUT_TFLITE} ({size_mb:.2f} MB)")


def verify_tflite_on_samples() -> None:
    """Verifikasi akurasi & bentuk tensor TFLite pada 3 sampel nyata."""
    interpreter = tf.lite.Interpreter(model_path=OUT_TFLITE)
    interpreter.allocate_tensors()
    in_det = interpreter.get_input_details()
    out_det = interpreter.get_output_details()

    probs_idx = next(i for i, d in enumerate(out_det) if list(d["shape"]) == [1, 3])
    cam_idx = next(i for i, d in enumerate(out_det) if list(d["shape"]) == [1, 7, 7])

    print("\nVerifikasi Inferensi TFLite pada 3 Sampel:")
    for smp in ["fresh", "half_fresh", "spoiled"]:
        sample_path = os.path.join(PROJECT_ROOT, "mobile_app", "static", "samples", f"sample_{smp}.jpg")
        img = cv2.cvtColor(cv2.imread(sample_path), cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)
        x = preprocess_input(np.expand_dims(img.astype(np.float32), axis=0))

        interpreter.set_tensor(in_det[0]["index"], x)
        interpreter.invoke()
        pr = interpreter.get_tensor(out_det[probs_idx]["index"])[0]
        cm = interpreter.get_tensor(out_det[cam_idx]["index"])[0]
        pred_i = int(np.argmax(pr))
        print(
            f"  - {smp:10s} -> Prediksi: {CLASSES[pred_i]:10s} "
            f"({pr[pred_i] * 100:6.2f}%) | CAM range: [{cm.min():.3f}, {cm.max():.3f}]"
        )


if __name__ == "__main__":
    print("[1/3] Membangun arsitektur dual-output MobileNetV2 + Spatial CAM...")
    dual_model = build_dual_output_model()
    print("[2/3] Mengonversi ke TensorFlow Lite (FP16)...")
    export_fp16_tflite(dual_model)
    print("[3/3] Memverifikasi inferensi pada sampel uji...")
    verify_tflite_on_samples()
