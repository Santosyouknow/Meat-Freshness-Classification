"""
Konversi Model Keras Dual-Engine -> TensorFlow Lite (FP16 Dual-Output)
======================================================================
Proyek : Klasifikasi Kesegaran Daging + Explainable AI (Grad-CAM / Spatial CAM)
Tim    : Visi Komputer — Telkom University Kampus Surabaya

Menghasilkan 2 model TFLite FP16 siap offline untuk aplikasi Android Flutter:
  1. meat_freshness_mobilenetv2.tflite    (~4.95 MB) | Input [-1, 1]   | MobileNetV2 (Fast)
  2. meat_freshness_efficientnetb0.tflite (~8.50 MB) | Input [0, 255]  | EfficientNetB0 (99.12% Acc)

Masing-masing model ber-output ganda:
  - probs       [1, 3]    -> probabilitas Softmax (Fresh, Half-Fresh, Spoiled)
  - spatial_cam [1, 7, 7] -> peta atensi spasial dari layer konvolusi akhir
"""

import os
import shutil
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2, EfficientNetB0
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mb_preprocess
from tensorflow.keras.applications.efficientnet import preprocess_input as eff_preprocess

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
FLUTTER_MODELS_DIR = os.path.join(PROJECT_ROOT, "flutter_meat_scanner", "assets", "models")
CLASSES = ["Fresh", "Half-Fresh", "Spoiled"]


def export_model(model_key: str) -> str:
    if model_key == "mobilenetv2":
        head_path = os.path.join(PROJECT_ROOT, "mobilenetv2_meat_head.keras")
        out_name = "meat_freshness_mobilenetv2.tflite"
        base_model = MobileNetV2(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
        preprocess_fn = mb_preprocess
        title = "MobileNetV2"
    elif model_key == "efficientnetb0":
        head_path = os.path.join(PROJECT_ROOT, "efficientnetb0_meat_head.keras")
        out_name = "meat_freshness_efficientnetb0.tflite"
        base_model = EfficientNetB0(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
        preprocess_fn = eff_preprocess
        title = "EfficientNetB0"
    else:
        raise ValueError(f"Model tidak dikenal: {model_key}")

    print(f"\n=== [{title}] Membangun dual-output model & mengonversi ke TFLite FP16 ===")
    head_model = tf.keras.models.load_model(head_path)

    inp = tf.keras.Input(shape=(224, 224, 3), name="input_image")
    feat_map = base_model(inp, training=False)          # [None, 7, 7, C]
    probs = head_model(feat_map, training=False)        # [None, 3]
    spatial_cam = tf.keras.layers.Lambda(
        lambda x: tf.reduce_mean(tf.nn.relu(x), axis=-1),
        name="spatial_cam",
    )(feat_map)                                         # [None, 7, 7]

    full_model = tf.keras.Model(inputs=inp, outputs=[probs, spatial_cam], name=f"FreshMeat_{title}")

    out_tflite = os.path.join(PROJECT_ROOT, out_name)
    saved_dir = os.path.join(PROJECT_ROOT, f"_tmp_saved_model_{model_key}")
    try:
        full_model.export(saved_dir)
        converter = tf.lite.TFLiteConverter.from_saved_model(saved_dir)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
        tflite_bytes = converter.convert()
    finally:
        shutil.rmtree(saved_dir, ignore_errors=True)

    with open(out_tflite, "wb") as f:
        f.write(tflite_bytes)

    os.makedirs(FLUTTER_MODELS_DIR, exist_ok=True)
    shutil.copy2(out_tflite, os.path.join(FLUTTER_MODELS_DIR, out_name))

    size_mb = os.path.getsize(out_tflite) / (1024 * 1024)
    print(f"[OK] {out_name} tersimpan ({size_mb:.2f} MB) & disalin ke Flutter assets/models/")

    # Verifikasi inferensi pada 3 sampel nyata
    interpreter = tf.lite.Interpreter(model_path=out_tflite)
    interpreter.allocate_tensors()
    in_det = interpreter.get_input_details()
    out_det = interpreter.get_output_details()
    probs_idx = next(i for i, d in enumerate(out_det) if list(d["shape"]) == [1, 3])
    cam_idx = next(i for i, d in enumerate(out_det) if list(d["shape"]) == [1, 7, 7])

    print(f"Verifikasi {title} TFLite (in={in_det[0]['shape'].tolist()}, probs_idx={probs_idx}, cam_idx={cam_idx}):")
    for smp in ["fresh", "half_fresh", "spoiled"]:
        sample_path = os.path.join(PROJECT_ROOT, "mobile_app", "static", "samples", f"sample_{smp}.jpg")
        img = cv2.cvtColor(cv2.imread(sample_path), cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)
        x = preprocess_fn(np.expand_dims(img.astype(np.float32), axis=0))

        interpreter.set_tensor(in_det[0]["index"], x)
        interpreter.invoke()
        pr = interpreter.get_tensor(out_det[probs_idx]["index"])[0]
        cm = interpreter.get_tensor(out_det[cam_idx]["index"])[0]
        pred_i = int(np.argmax(pr))
        print(
            f"  - {smp:10s} -> {CLASSES[pred_i]:10s} ({pr[pred_i] * 100:6.2f}%) "
            f"| CAM [{cm.min():.3f}, {cm.max():.3f}]"
        )
    return out_tflite


if __name__ == "__main__":
    export_model("mobilenetv2")
    export_model("efficientnetb0")
