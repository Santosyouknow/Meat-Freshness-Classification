import os
import io
import time
import base64
import socket
import numpy as np
import cv2
from PIL import Image
from flask import Flask, render_template, request, jsonify

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2, EfficientNetB0
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mb_preprocess
from tensorflow.keras.applications.efficientnet import preprocess_input as eff_preprocess

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static"),
)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB max upload

CLASSES = ["Fresh", "Half-Fresh", "Spoiled"]

DIAGNOSIS_META = {
    "Fresh": {
        "title": "FRESH MEAT",
        "subtitle": "Optimal Quality • Safe to Consume",
        "status_color": "#16A34A",
        "badge_text": "GRADE A • SAFE",
        "tags": ["Oxymyoglobin Active", "Firm White Marbling", "Low Microbial Risk"],
        "biochemical": (
            "Dominasi pigmen oxymyoglobin (Fe2+ teroksigenasi) menghasilkan warna merah cerah segar "
            "dengan struktur lemak marbling putih bersih dan padat."
        ),
        "recommendation": (
            "Daging sangat layak dikonsumsi. Simpan pada suhu chiller 0–4°C jika akan dimasak dalam 1–2 hari, "
            "atau bekukan di freezer (-18°C) untuk penyimpanan jangka panjang."
        ),
    },
    "Half-Fresh": {
        "title": "HALF-FRESH",
        "subtitle": "Transitional Stage • Cook Immediately",
        "status_color": "#D97706",
        "badge_text": "WARNING • TRANSITION",
        "tags": ["Early Oxidation", "Dull Pink Tone", "Cook Thoroughly"],
        "biochemical": (
            "Fase transisi awal degradasi: sebagian oxymyoglobin mulai teroksidasi menjadi metmyoglobin "
            "sehingga warna tampak memudar/kusam dan kelembapan permukaan meningkat."
        ),
        "recommendation": (
            "Segera olah dan masak hingga matang sempurna (suhu internal ≥75°C). "
            "Periksa bau sebelum dimasak dan jangan simpan ulang di suhu ruang."
        ),
    },
    "Spoiled": {
        "title": "SPOILED MEAT",
        "subtitle": "Degraded Quality • Do Not Consume",
        "status_color": "#DC2626",
        "badge_text": "DANGER • REJECT",
        "tags": ["Metmyoglobin Dominant", "Lipid Breakdown", "Foodborne Risk"],
        "biochemical": (
            "Oksidasi lanjut menjadi metmyoglobin (Fe3+) disertai dekomposisi enzimatik dan pertumbuhan "
            "bakteri pembusuk yang memicu diskolorasi kecokelatan/keabu-abuan dan lendir permukaan."
        ),
        "recommendation": (
            "TIDAK LAYAK KONSUMSI. Berisiko tinggi memicu keracunan pangan (Salmonella / E. coli). "
            "Segera pisahkan dari bahan pangan lain dan buang secara higienis."
        ),
    },
}

MODEL_CACHE = {}


def get_model_bundle(model_key: str):
    model_key = model_key.lower()
    if model_key not in ("mobilenetv2", "efficientnetb0"):
        model_key = "mobilenetv2"

    if model_key in MODEL_CACHE:
        return MODEL_CACHE[model_key]

    if model_key == "mobilenetv2":
        head_path = os.path.join(PROJECT_ROOT, "mobilenetv2_meat_head.keras")
        base_model = MobileNetV2(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
        head_model = tf.keras.models.load_model(head_path)
        last_conv = "out_relu"
        preprocess_fn = mb_preprocess
        display_name = "MobileNetV2"
        params_str = "2.62M"
        paper_acc = "98.24%"
    else:
        head_path = os.path.join(PROJECT_ROOT, "efficientnetb0_meat_head.keras")
        base_model = EfficientNetB0(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
        head_model = tf.keras.models.load_model(head_path)
        last_conv = "top_activation"
        preprocess_fn = eff_preprocess
        display_name = "EfficientNetB0"
        params_str = "4.41M"
        paper_acc = "99.12%"

    grad_model = tf.keras.Model(
        base_model.inputs,
        [base_model.get_layer(last_conv).output, base_model.output],
    )

    # Warmup one dummy forward pass so user latency is realistic
    dummy = tf.zeros((1, 224, 224, 3), dtype=tf.float32)
    _, b_out = grad_model(dummy, training=False)
    _ = head_model(b_out, training=False)

    bundle = {
        "grad_model": grad_model,
        "head_model": head_model,
        "preprocess_fn": preprocess_fn,
        "display_name": display_name,
        "params_str": params_str,
        "paper_acc": paper_acc,
    }
    MODEL_CACHE[model_key] = bundle
    return bundle


def encode_rgb_to_data_url(img_rgb: np.ndarray, fmt="JPEG", quality=90) -> str:
    pil_im = Image.fromarray(img_rgb.astype(np.uint8))
    buf = io.BytesIO()
    if fmt == "PNG":
        pil_im.save(buf, format="PNG")
        mime = "image/png"
    else:
        pil_im.save(buf, format="JPEG", quality=quality)
        mime = "image/jpeg"
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def run_inference_and_gradcam(img_rgb: np.ndarray, model_key: str):
    bundle = get_model_bundle(model_key)

    # Resize cleanly to 224x224 for model, keep 448x448 preview for sharp UI display
    preview_rgb = cv2.resize(img_rgb, (448, 448), interpolation=cv2.INTER_AREA)
    input_rgb = cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_AREA)
    img_tensor = tf.constant(
        bundle["preprocess_fn"](np.expand_dims(input_rgb.astype(np.float32), axis=0))
    )

    t0 = time.perf_counter()
    with tf.GradientTape() as tape:
        conv_out, base_out = bundle["grad_model"](img_tensor, training=False)
        preds = bundle["head_model"](base_out, training=False)
        pred_index = int(tf.argmax(preds[0]).numpy())
        class_score = preds[:, pred_index]

    grads = tape.gradient(class_score, conv_out)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_map = conv_out[0]
    heatmap = conv_map @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-10)
    heatmap_np = heatmap.numpy()
    latency_ms = (time.perf_counter() - t0) * 1000.0

    probs = preds.numpy()[0].tolist()
    pred_label = CLASSES[pred_index]
    confidence = probs[pred_index] * 100.0

    # Build crisp 448x448 JET heatmap and 45% blended overlay
    hm_resized = cv2.resize(heatmap_np, (448, 448), interpolation=cv2.INTER_CUBIC)
    hm_resized = np.clip(hm_resized, 0.0, 1.0)
    hm_color_bgr = cv2.applyColorMap(np.uint8(255 * hm_resized), cv2.COLORMAP_JET)
    hm_color_rgb = cv2.cvtColor(hm_color_bgr, cv2.COLOR_BGR2RGB)
    overlay_rgb = np.uint8(0.45 * hm_color_rgb + 0.55 * preview_rgb)

    meta = DIAGNOSIS_META[pred_label]
    return {
        "prediction": pred_label,
        "confidence": round(confidence, 2),
        "probabilities": {
            CLASSES[i]: round(probs[i] * 100.0, 2) for i in range(len(CLASSES))
        },
        "latency_ms": round(latency_ms, 1),
        "model": {
            "key": model_key,
            "name": bundle["display_name"],
            "params": bundle["params_str"],
            "paper_accuracy": bundle["paper_acc"],
        },
        "diagnosis": meta,
        "original_image": encode_rgb_to_data_url(preview_rgb, "JPEG", 92),
        "heatmap_image": encode_rgb_to_data_url(hm_color_rgb, "JPEG", 88),
        "overlay_image": encode_rgb_to_data_url(overlay_rgb, "JPEG", 92),
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "loaded_models": list(MODEL_CACHE.keys())})


@app.route("/api/predict", methods=["POST"])
def predict():
    model_key = request.form.get("model", "mobilenetv2")
    sample_name = request.form.get("sample", "").strip()

    img_rgb = None
    if sample_name in ("fresh", "half_fresh", "spoiled"):
        sample_path = os.path.join(BASE_DIR, "static", "samples", f"sample_{sample_name}.jpg")
        if not os.path.exists(sample_path):
            return jsonify({"error": "Sample image not found."}), 404
        pil_im = Image.open(sample_path).convert("RGB")
        img_rgb = np.array(pil_im)
    elif "image" in request.files and request.files["image"].filename != "":
        file_bytes = request.files["image"].read()
        try:
            pil_im = Image.open(io.BytesIO(file_bytes)).convert("RGB")
            img_rgb = np.array(pil_im)
        except Exception as exc:
            return jsonify({"error": f"Format gambar tidak valid: {exc}"}), 400
    else:
        return jsonify({"error": "Mohon unggah foto daging atau pilih sampel uji."}), 400

    try:
        result = run_inference_and_gradcam(img_rgb, model_key)
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": f"Gagal memproses inferensi: {exc}"}), 500


def get_lan_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


if __name__ == "__main__":
    print("\n" + "=" * 62)
    print("  FRESH MEAT SCANNER — Mobile AI App (CNN + Grad-CAM XAI)")
    print("=" * 62)
    print("[Init] Memuat model default MobileNetV2...")
    get_model_bundle("mobilenetv2")
    lan_ip = get_lan_ip()
    print(f"[Ready] Buka di Laptop  : http://127.0.0.1:5000")
    print(f"[Ready] Buka di HP (LAN): http://{lan_ip}:5000")
    print("=" * 62 + "\n")
    app.run(host="0.0.0.0", port=5000, debug=False)
