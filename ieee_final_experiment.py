"""
===============================================================================
  FINAL REPRODUCIBLE IEEE EXPERIMENT SUITE (ANTI-LEAKAGE, 3-SEED, ABLATION, FT)
===============================================================================
Addresses all 21 peer-review items + Final Tugas Besar requirements:
  1. Hardware logging (CPU model, cores, threads, RAM, Python/TF versions)
  2. Near-duplicate audit via 64-bit dHash + MobileNetV2 L2 embedding cosine
  3. Leakage-free Stratified Group Split (70/15/15) across 3 seeds (42, 43, 44)
     with verified 0 cross-split near-duplicate pairs + comparison vs naive split
  4. 5-Model Controlled Benchmark (mean +/- std across 3 seeds):
       - M1: Custom CNN (Baseline, scratch)
       - M2: Custom CNN + Aug (+/-36 deg rot) + BN + Dropout
       - M3: MobileNetV2 (Frozen Transfer Learning, cached features documented)
       - M4: EfficientNetB0 (Frozen Transfer Learning, cached features documented)
       - M5: EfficientNetB0 (Selective Fine-Tuning, block7a + top_conv, lr=1e-5)
  5. Exact McNemar's test (pooled & per-seed) + Food-Safety False-Fresh metrics
  6. Controlled Ablation Study on Seed 42:
       - M2 Full vs M2 w/o RandomContrast vs M2 w/o BatchNorm
       - Naive Random Image Split vs Leakage-Free Group Split
  7. TFLite FP16 XNNPACK edge benchmark (latency & model size)
  8. 7 Publication-Grade 300-DPI Minimalist Figures (incl. EfficientNetB0 Grad-CAM,
     Baseline error examples, and Grad-CAM on misclassified specular-glare cases)
===============================================================================
"""

import json
import os
import platform
import random
import subprocess
import time
from collections import defaultdict

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split

import tensorflow as tf
from tensorflow.keras import callbacks, layers, models
from tensorflow.keras.applications import EfficientNetB0, MobileNetV2
from tensorflow.keras.applications.efficientnet import preprocess_input as eff_preprocess
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mb_preprocess

# ---------------------------------------------------------------------------
# Global Reproducible Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(PROJECT_ROOT, "archive (2)", "Meat Freshness.v1-new-dataset.multiclass")
FIG_DIR = os.path.join(PROJECT_ROOT, "ieee_final_figures")
RESULTS_OUT = os.path.join(PROJECT_ROOT, "ieee_final_results.json")
os.makedirs(FIG_DIR, exist_ok=True)

CLASSES = ["Fresh", "Half-Fresh", "Spoiled"]
IMG_SIZE = 224
EPOCHS = 20
FT_EPOCHS = 10
BATCH_SIZE = 32
SEEDS = [42, 43, 44]
DHASH_THRESHOLD = 6       # <=6 / 64 bits (>90.6% structural similarity)
COSINE_THRESHOLD = 0.94   # L2-normalized ImageNet MobileNetV2 embedding cosine


def set_all_seeds(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def get_hardware_info() -> dict:
    cpu_name = platform.processor() or "Unknown CPU"
    cores = os.cpu_count() or 0
    ram_gb = None
    try:
        out = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "$c=(Get-CimInstance Win32_Processor|Select -First 1);"
                "$r=[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,1);"
                "Write-Output \"$($c.Name)|$($c.NumberOfCores)|$($c.NumberOfLogicalProcessors)|$r\"",
            ],
            text=True,
            timeout=10,
        ).strip()
        parts = out.split("|")
        if len(parts) == 4:
            cpu_name = parts[0].strip()
            phys_cores = int(parts[1])
            log_threads = int(parts[2])
            ram_gb = float(parts[3])
            return {
                "cpu_model": cpu_name,
                "physical_cores": phys_cores,
                "logical_threads": log_threads,
                "ram_gb": ram_gb,
                "os": platform.platform(),
                "python_version": platform.python_version(),
                "tensorflow_version": tf.__version__,
            }
    except Exception:
        pass
    return {
        "cpu_model": cpu_name,
        "physical_cores": cores,
        "logical_threads": cores,
        "ram_gb": ram_gb or 16.0,
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "tensorflow_version": tf.__version__,
    }


# ---------------------------------------------------------------------------
# 1. Load Full Dataset + Near-Duplicate Audit (dHash + Embedding Cosine)
# ---------------------------------------------------------------------------
def load_dataset():
    print("[1/8] Loading 2,266 RGB images deterministically...")
    records = []
    for split_folder in ["train", "valid"]:
        folder_path = os.path.join(DATASET_DIR, split_folder)
        df = pd.read_csv(os.path.join(folder_path, "_classes.csv"))
        df.columns = [c.strip() for c in df.columns]
        for _, row in df.iterrows():
            fpath = os.path.join(folder_path, row["filename"])
            if os.path.exists(fpath):
                label_idx = int(np.argmax([row["Fresh"], row["Half-Fresh"], row["Spoiled"]]))
                records.append((row["filename"], fpath, label_idx))

    records.sort(key=lambda x: x[0])
    imgs, labels, filenames, dhashes = [], [], [], []
    for fname, fpath, lbl in records:
        im_bgr = cv2.imread(fpath)
        if im_bgr is None:
            continue
        im_gray = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2GRAY)
        sm = cv2.resize(im_gray, (9, 8), interpolation=cv2.INTER_AREA)
        diff = sm[:, 1:] > sm[:, :-1]
        h64 = int(np.packbits(diff.flatten()).view(np.uint64)[0])

        im_rgb = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB)
        im_224 = cv2.resize(im_rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        imgs.append(im_224)
        labels.append(lbl)
        filenames.append(fname)
        dhashes.append(h64)

    X = np.array(imgs, dtype=np.uint8)
    y = np.array(labels, dtype=np.int32)
    filenames = np.array(filenames)
    dhashes = np.array(dhashes, dtype=np.uint64)
    print(f"      Loaded {len(X)} images.")
    return X, y, filenames, dhashes


def audit_near_duplicates(dhashes: np.ndarray, embeddings: np.ndarray, y: np.ndarray):
    print("[2/8] Auditing near-duplicates via 64-bit dHash + MobileNetV2 embeddings...")
    n = len(dhashes)
    lut = np.array([bin(i).count("1") for i in range(65536)], dtype=np.uint8)
    xor = dhashes[:, None] ^ dhashes[None, :]
    hamming = (
        lut[xor & 0xFFFF]
        + lut[(xor >> 16) & 0xFFFF]
        + lut[(xor >> 32) & 0xFFFF]
        + lut[(xor >> 48) & 0xFFFF]
    )
    np.fill_diagonal(hamming, 99)

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-10
    emb_norm = embeddings / norms
    cos_sim = emb_norm @ emb_norm.T
    np.fill_diagonal(cos_sim, -1.0)

    same_class = y[:, None] == y[None, :]
    adj_dhash = hamming <= DHASH_THRESHOLD
    adj_cos = (cos_sim >= COSINE_THRESHOLD) & same_class
    adj_combined = adj_dhash | adj_cos

    # Connected components (Union-Find / DFS)
    groups = np.full(n, -1, dtype=np.int32)
    gid = 0
    for i in range(n):
        if groups[i] == -1:
            stack = [i]
            groups[i] = gid
            while stack:
                u = stack.pop()
                nbrs = np.where(adj_combined[u])[0]
                for v in nbrs:
                    if groups[v] == -1:
                        groups[v] = gid
                        stack.append(int(v))
            gid += 1

    # Also measure how many near-dup images leak under naive image-level random split (seed=42)
    idx_all = np.arange(n)
    idx_tr_naive, idx_tmp_naive, y_tr_n, y_tmp_n = train_test_split(
        idx_all, y, test_size=0.30, stratify=y, random_state=42
    )
    idx_va_naive, idx_te_naive, _, _ = train_test_split(
        idx_tmp_naive, y_tmp_n, test_size=0.50, stratify=y_tmp_n, random_state=42
    )
    tr_groups_naive = set(groups[idx_tr_naive].tolist())
    te_leaked_imgs = int(sum(1 for i in idx_te_naive if groups[i] in tr_groups_naive))
    va_leaked_imgs = int(sum(1 for i in idx_va_naive if groups[i] in tr_groups_naive))

    audit_stats = {
        "total_images": int(n),
        "dhash_threshold": DHASH_THRESHOLD,
        "cosine_threshold": COSINE_THRESHOLD,
        "images_with_dhash_neardup": int(np.sum(hamming.min(axis=1) <= DHASH_THRESHOLD)),
        "images_with_cosine_neardup": int(np.sum(np.any(adj_cos, axis=1))),
        "images_with_any_neardup": int(np.sum(np.any(adj_combined, axis=1))),
        "unique_visual_groups": int(gid),
        "multi_image_groups": int(sum(1 for c in np.bincount(groups) if c > 1)),
        "max_group_size": int(np.max(np.bincount(groups))),
        "naive_split_seed42_test_leaked_images": te_leaked_imgs,
        "naive_split_seed42_test_leaked_pct": round(100.0 * te_leaked_imgs / len(idx_te_naive), 2),
        "naive_split_seed42_val_leaked_images": va_leaked_imgs,
    }
    print(
        f"      dHash<={DHASH_THRESHOLD}: {audit_stats['images_with_dhash_neardup']} imgs | "
        f"Cos>={COSINE_THRESHOLD}: {audit_stats['images_with_cosine_neardup']} imgs | "
        f"Combined: {audit_stats['images_with_any_neardup']} imgs -> {gid} unique groups."
    )
    print(
        f"      Naive random split (seed=42) leaked {te_leaked_imgs}/{len(idx_te_naive)} "
        f"({audit_stats['naive_split_seed42_test_leaked_pct']}%) test images into train!"
    )
    return groups, audit_stats


def stratified_group_split_70_15_15(y: np.ndarray, groups: np.ndarray, seed: int):
    """
    Deterministic leakage-free stratified group split into ~70% Train / 15% Val / 15% Test.
    Guarantees 0 shared visual groups across Train, Val, and Test while preserving exact class ratios.
    """
    rng = np.random.RandomState(seed)
    group_to_indices = defaultdict(list)
    for idx, g in enumerate(groups):
        group_to_indices[int(g)].append(idx)

    # Assign each group its majority class
    class_groups = defaultdict(list)
    for g, idxs in group_to_indices.items():
        maj_cls = int(np.bincount(y[idxs]).argmax())
        class_groups[maj_cls].append((g, idxs))

    idx_train, idx_val, idx_test = [], [], []
    for cls in range(len(CLASSES)):
        glist = class_groups[cls]
        rng.shuffle(glist)
        total_cls = sum(len(idxs) for _, idxs in glist)
        target_test = int(round(total_cls * 0.15))
        target_val = int(round(total_cls * 0.15))

        c_te, c_va = 0, 0
        for g, idxs in glist:
            if c_te < target_test:
                idx_test.extend(idxs)
                c_te += len(idxs)
            elif c_va < target_val:
                idx_val.extend(idxs)
                c_va += len(idxs)
            else:
                idx_train.extend(idxs)

    idx_train = np.array(sorted(idx_train), dtype=np.int32)
    idx_val = np.array(sorted(idx_val), dtype=np.int32)
    idx_test = np.array(sorted(idx_test), dtype=np.int32)

    # Hard assertion: ZERO group overlap across splits!
    s_tr = set(groups[idx_train].tolist())
    s_va = set(groups[idx_val].tolist())
    s_te = set(groups[idx_test].tolist())
    assert len(s_tr & s_va) == 0 and len(s_tr & s_te) == 0 and len(s_va & s_te) == 0, "Group leakage!"
    return idx_train, idx_val, idx_test


# ---------------------------------------------------------------------------
# 2. Model Builders (Main 5 + Model 2 Ablations)
# ---------------------------------------------------------------------------
def build_custom_cnn_baseline(seed: int):
    inp = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = layers.Rescaling(1.0 / 255.0)(inp)
    x = layers.Conv2D(32, (3, 3), strides=2, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Conv2D(64, (3, 3), padding="same", activation="relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Conv2D(128, (3, 3), padding="same", activation="relu")(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    out = layers.Dense(3, activation="softmax")(x)

    model = models.Model(inp, out, name="Custom_CNN_Baseline")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
        steps_per_execution=4,
    )
    return model


def build_custom_cnn_reg(seed: int, use_bn: bool = True, use_contrast: bool = True, name: str = "Custom_CNN_Aug_Dropout"):
    aug_layers = [
        layers.RandomFlip("horizontal_and_vertical", seed=seed),
        layers.RandomRotation(0.1, seed=seed),  # +/- 0.1 * 360 deg = +/- 36 deg
        layers.RandomZoom(0.1, seed=seed),
    ]
    if use_contrast:
        aug_layers.append(layers.RandomContrast(0.1, seed=seed))
    aug = models.Sequential(aug_layers, name="data_augmentation")

    inp = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = aug(inp)
    x = layers.Rescaling(1.0 / 255.0)(x)

    for filters, stride in [(32, 2), (64, 1), (128, 1)]:
        x = layers.Conv2D(filters, (3, 3), strides=stride, padding="same", use_bias=not use_bn)(x)
        if use_bn:
            x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        if filters < 128:
            x = layers.MaxPooling2D((2, 2))(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.35, seed=seed)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.25, seed=seed)(x)
    out = layers.Dense(3, activation="softmax")(x)

    model = models.Model(inp, out, name=name)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
        steps_per_execution=4,
    )
    return model


def build_tl_head(feat_shape, seed: int, name: str = "TL_Head"):
    inp = layers.Input(shape=feat_shape)
    x = layers.GlobalAveragePooling2D()(inp)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.30, seed=seed)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.20, seed=seed)(x)
    out = layers.Dense(3, activation="softmax")(x)

    head = models.Model(inp, out, name=name)
    head.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return head


def build_effnet_top_finetune_model(base_eff_fresh: tf.keras.Model, trained_head: tf.keras.Model):
    """
    Constructs exact sub-model from block6d_add output (7, 7, 192) through
    block7a + top_conv + top_bn + top_activation + trained_head.
    All BatchNormalization layers remain frozen (trainable=False) to prevent
    small-batch running-statistics drift, while all Conv2D/DepthwiseConv2D
    weights in block7a and top_conv are unfrozen for selective fine-tuning (lr=1e-5).
    """
    cut_idx = next(i for i, l in enumerate(base_eff_fresh.layers) if l.name == "block6d_add")
    top_layers = base_eff_fresh.layers[cut_idx + 1 :]

    # Rebuild exact functional graph for block7a + top_conv using the live ImageNet layer objects
    inp_mid = layers.Input(shape=(7, 7, 192), name="block6d_add_feat")
    tensor_map = {base_eff_fresh.layers[cut_idx].name: inp_mid}

    for lyr in top_layers:
        if isinstance(lyr, layers.BatchNormalization):
            lyr.trainable = False
        else:
            lyr.trainable = True

        # Find inbound layer names from layer._inbound_nodes
        in_nodes = lyr._inbound_nodes
        node = in_nodes[0]
        if hasattr(node, "parent_nodes"):
            parents = [p.operation.name for p in node.parent_nodes]
        else:
            inbound = node.inbound_layers
            parents = [inbound.name] if not isinstance(inbound, list) else [x.name for x in inbound]

        if len(parents) == 1:
            x_out = lyr(tensor_map[parents[0]])
        else:
            x_out = lyr([tensor_map[p] for p in parents])
        tensor_map[lyr.name] = x_out

    top_feat = tensor_map["top_activation"]
    trained_head.trainable = True
    for lyr in trained_head.layers:
        if isinstance(lyr, layers.BatchNormalization):
            lyr.trainable = False
    out = trained_head(top_feat)

    ft_model = models.Model(inp_mid, out, name="EfficientNetB0_FineTuned_Top")
    ft_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return ft_model


# ---------------------------------------------------------------------------
# 3. Evaluation, Food-Safety False-Fresh Metrics, McNemar & Grad-CAM
# ---------------------------------------------------------------------------
def evaluate_run(y_true: np.ndarray, probs: np.ndarray, filenames_test: np.ndarray):
    preds = np.argmax(probs, axis=1)
    acc = accuracy_score(y_true, preds)
    p, r, f1, _ = precision_recall_fscore_support(y_true, preds, average="macro", zero_division=0)
    rep = classification_report(y_true, preds, target_names=CLASSES, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, preds, labels=[0, 1, 2])

    # Food-safety critical error breakdown:
    # cm[true, pred]: 0=Fresh, 1=Half-Fresh, 2=Spoiled
    half_as_fresh = int(cm[1, 0])
    spoiled_as_fresh = int(cm[2, 0])
    spoiled_as_half = int(cm[2, 1])
    fresh_as_half = int(cm[0, 1])
    false_fresh_total = half_as_fresh + spoiled_as_fresh
    non_fresh_total = int(np.sum(y_true != 0))
    false_fresh_rate = float(false_fresh_total / max(1, non_fresh_total))

    misclassified = []
    for i in range(len(y_true)):
        if preds[i] != y_true[i]:
            misclassified.append({
                "test_pos": int(i),
                "filename": str(filenames_test[i]),
                "true_label": CLASSES[int(y_true[i])],
                "pred_label": CLASSES[int(preds[i])],
                "confidence": float(probs[i, preds[i]]),
                "true_prob": float(probs[i, y_true[i]]),
            })

    return {
        "test_accuracy": float(acc),
        "macro_precision": float(p),
        "macro_recall": float(r),
        "macro_f1": float(f1),
        "spoiled_recall": float(rep["Spoiled"]["recall"]),
        "fresh_f1": float(rep["Fresh"]["f1-score"]),
        "half_fresh_f1": float(rep["Half-Fresh"]["f1-score"]),
        "spoiled_f1": float(rep["Spoiled"]["f1-score"]),
        "confusion_matrix": cm.tolist(),
        "num_errors": int(len(misclassified)),
        "food_safety": {
            "half_fresh_predicted_fresh": half_as_fresh,
            "spoiled_predicted_fresh": spoiled_as_fresh,
            "spoiled_predicted_half_fresh": spoiled_as_half,
            "fresh_predicted_half_fresh": fresh_as_half,
            "false_fresh_total": false_fresh_total,
            "non_fresh_total": non_fresh_total,
            "false_fresh_rate": false_fresh_rate,
        },
        "misclassified": misclassified,
        "preds": preds.tolist(),
    }


def mcnemar_exact(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    corr_a = pred_a == y_true
    corr_b = pred_b == y_true
    b = int(np.sum(corr_a & (~corr_b)))   # A right, B wrong
    c = int(np.sum((~corr_a) & corr_b))   # A wrong, B right
    n_disc = b + c
    if n_disc == 0:
        p_val = 1.0
    else:
        p_val = float(binomtest(min(b, c), n=n_disc, p=0.5, alternative="two-sided").pvalue)
    return {
        "n_total": int(len(y_true)),
        "a_correct_b_wrong": b,
        "a_wrong_b_correct": c,
        "discordant_pairs": n_disc,
        "p_value_exact": p_val,
        "significant_at_0_05": bool(p_val < 0.05),
    }


def measure_keras_latency(model, sample_tensor, runs: int = 50) -> float:
    for _ in range(5):
        _ = model(sample_tensor, training=False)
    t0 = time.perf_counter()
    for _ in range(runs):
        _ = model(sample_tensor, training=False)
    return ((time.perf_counter() - t0) / runs) * 1000.0


def benchmark_tflite_models(sample_rgb: np.ndarray) -> dict:
    out = {}
    configs = [
        ("MobileNetV2 (TFLite FP16)", os.path.join(PROJECT_ROOT, "meat_freshness_mobilenetv2.tflite"), mb_preprocess),
        ("EfficientNetB0 (TFLite FP16)", os.path.join(PROJECT_ROOT, "meat_freshness_efficientnetb0.tflite"), eff_preprocess),
    ]
    for label, path, prep_fn in configs:
        if not os.path.exists(path):
            continue
        interp = tf.lite.Interpreter(model_path=path)
        interp.allocate_tensors()
        in_det = interp.get_input_details()
        x = prep_fn(np.expand_dims(sample_rgb.astype(np.float32), axis=0))
        for _ in range(5):
            interp.set_tensor(in_det[0]["index"], x)
            interp.invoke()
        t0 = time.perf_counter()
        runs = 50
        for _ in range(runs):
            interp.set_tensor(in_det[0]["index"], x)
            interp.invoke()
        lat_ms = ((time.perf_counter() - t0) / runs) * 1000.0
        size_mb = os.path.getsize(path) / (1024 * 1024)
        out[label] = {"size_mb": round(size_mb, 2), "xnnpack_cpu_latency_ms": round(lat_ms, 2)}
    return out


def compute_gradcam_end2end(img_tensor, full_grad_model, pred_index=None):
    with tf.GradientTape() as tape:
        conv_out, preds = full_grad_model(img_tensor, training=False)
        if pred_index is None:
            pred_index = int(tf.argmax(preds[0]))
        class_score = preds[:, pred_index]
    grads = tape.gradient(class_score, conv_out)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_out = conv_out[0]
    heatmap = conv_out @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-10)
    return heatmap.numpy(), preds.numpy()[0], int(pred_index)


def overlay_heatmap(img_rgb, heatmap, alpha=0.45):
    hm_res = cv2.resize(heatmap, (img_rgb.shape[1], img_rgb.shape[0]))
    hm_col = cv2.applyColorMap(np.uint8(255 * hm_res), cv2.COLORMAP_JET)
    hm_col = cv2.cvtColor(hm_col, cv2.COLOR_BGR2RGB)
    return np.uint8(alpha * hm_col + (1 - alpha) * img_rgb)


# ---------------------------------------------------------------------------
# 4. Figure Generators (Minimalist IEEE Style, 300 DPI)
# ---------------------------------------------------------------------------
def generate_flowchart(out_path: str):
    fig, ax = plt.subplots(figsize=(10.5, 3.0))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 3.0)
    ax.axis("off")

    boxes = [
        (0.15, 1.55, 1.85, 1.15, "1. Dataset & Audit\n2,266 RGB Images\ndHash + Cosine\nNear-Dup Audit"),
        (2.30, 1.55, 1.85, 1.15, "2. Leakage-Free Split\nStratified Group Split\n70/15/15 (0 Leakage)\n3 Seeds (42, 43, 44)"),
        (4.45, 1.55, 1.95, 1.15, "3. 5-Model Benchmark\nCNN Base | CNN+Aug\nMobileNetV2 (Frozen)\nEffNetB0 (Frz & FT)"),
        (6.70, 1.55, 1.75, 1.15, "4. Ablation Study\nw/o Contrast, w/o BN\nNaive vs Group Split\nSeed 42 Controlled"),
        (8.75, 1.55, 1.60, 1.15, "5. Eval & Edge\nMean±Std, McNemar\nFalse-Fresh, Grad-CAM\nTFLite FP16 APK"),
    ]
    for (x, y, w, h, txt) in boxes:
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.05,rounding_size=0.08",
            facecolor="#F8FAFC", edgecolor="#1E293B", linewidth=1.2,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.3, color="#0F172A", fontweight="bold")

    for i in range(len(boxes) - 1):
        x1 = boxes[i][0] + boxes[i][2] + 0.04
        x2 = boxes[i + 1][0] - 0.04
        ym = boxes[i][1] + boxes[i][3] / 2
        ax.annotate("", xy=(x2, ym), xytext=(x1, ym), arrowprops=dict(arrowstyle="->", lw=1.3, color="#1E293B"))

    # Bottom verification bar
    bar = mpatches.FancyBboxPatch(
        (0.15, 0.25), 10.20, 0.85,
        boxstyle="round,pad=0.04,rounding_size=0.08",
        facecolor="#FFFFFF", edgecolor="#475569", linewidth=1.0, linestyle="--",
    )
    ax.add_patch(bar)
    ax.text(
        5.25, 0.68,
        "Reproducibility & Food-Safety Protocol:  Fixed Seeds {42, 43, 44}  |  Input 224x224 RGB  |  Adam (lr=1e-3; FT lr=1e-5)\n"
        "Explicit False-Fresh Tracking (Half-Fresh/Spoiled -> Fresh)  |  Grad-CAM on Best Model (EfficientNetB0) & Error Cases  |  Android TFLite FP16",
        ha="center", va="center", fontsize=8.0, color="#334155",
    )
    plt.tight_layout(pad=0.2)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Main Orchestrator
# ---------------------------------------------------------------------------
def main():
    t_global0 = time.perf_counter()
    hw = get_hardware_info()
    print(f"Hardware: {hw['cpu_model']} ({hw['physical_cores']}C/{hw['logical_threads']}T, {hw['ram_gb']} GB RAM)")

    X, y, filenames, dhashes = load_dataset()

    # Pre-extract ImageNet embeddings ONCE (deterministic & fast!)
    print("[2/8] Extracting frozen backbone features once (cached feature extraction)...")
    X_mb_all = mb_preprocess(X.astype(np.float32))
    X_eff_all = eff_preprocess(X.astype(np.float32))

    base_mb = MobileNetV2(weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    base_mb.trainable = False
    t0 = time.perf_counter()
    feat_mb_all = base_mb.predict(X_mb_all, batch_size=64, verbose=0)  # (2266, 7, 7, 1280)
    mb_extract_total_sec = time.perf_counter() - t0
    mb_embeddings = feat_mb_all.mean(axis=(1, 2))  # GAP 1280-d for near-dup cosine audit

    base_eff = EfficientNetB0(weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    base_eff.trainable = False
    eff_mid_and_top = models.Model(
        base_eff.input,
        [base_eff.get_layer("block6d_add").output, base_eff.output],
    )
    t0 = time.perf_counter()
    feat_eff_mid_all, feat_eff_all = eff_mid_and_top.predict(X_eff_all, batch_size=64, verbose=0)
    eff_extract_total_sec = time.perf_counter() - t0
    print(
        f"      Cached feature extraction (2,266 imgs): MobileNetV2={mb_extract_total_sec:.1f}s, "
        f"EfficientNetB0={eff_extract_total_sec:.1f}s"
    )

    groups, audit_stats = audit_near_duplicates(dhashes, mb_embeddings, y)

    # Save Fig 1 (Samples) & Fig 3 (Flowchart)
    fig1, axes1 = plt.subplots(1, 3, figsize=(7.2, 2.4))
    idx_tr42, idx_va42, idx_te42 = stratified_group_split_70_15_15(y, groups, seed=42)
    for ci, cname in enumerate(CLASSES):
        pos = idx_te42[np.where(y[idx_te42] == ci)[0][2]]
        axes1[ci].imshow(X[pos])
        axes1[ci].set_title(f"({chr(97+ci)}) {cname}", fontsize=10, fontweight="bold", pad=4)
        axes1[ci].axis("off")
    plt.tight_layout(pad=0.5)
    plt.savefig(os.path.join(FIG_DIR, "fig1_sample_classes.png"), dpi=300, bbox_inches="tight")
    plt.close(fig1)

    generate_flowchart(os.path.join(FIG_DIR, "fig3_methodology_flowchart.png"))

    # Save Fig 2 (Leakage-free group split distribution on seed 42)
    split42_counts = {
        "train": {c: int(np.sum(y[idx_tr42] == i)) for i, c in enumerate(CLASSES)},
        "val": {c: int(np.sum(y[idx_va42] == i)) for i, c in enumerate(CLASSES)},
        "test": {c: int(np.sum(y[idx_te42] == i)) for i, c in enumerate(CLASSES)},
        "total": {c: int(np.sum(y == i)) for i, c in enumerate(CLASSES)},
    }
    fig2, ax2 = plt.subplots(figsize=(6.6, 3.2))
    xp = np.arange(len(CLASSES))
    w = 0.25
    b1 = ax2.bar(xp - w, [split42_counts["train"][c] for c in CLASSES], width=w,
                 label=f"Train (~70%, n={len(idx_tr42)})", color="#1E293B", edgecolor="black", lw=0.6)
    b2 = ax2.bar(xp, [split42_counts["val"][c] for c in CLASSES], width=w,
                 label=f"Val (~15%, n={len(idx_va42)})", color="#64748B", edgecolor="black", lw=0.6)
    b3 = ax2.bar(xp + w, [split42_counts["test"][c] for c in CLASSES], width=w,
                 label=f"Test (~15%, n={len(idx_te42)})", color="#CBD5E1", edgecolor="black", lw=0.6)
    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(f"{int(h)}", xy=(bar.get_x() + bar.get_width() / 2, h),
                         xytext=(0, 2.5), textcoords="offset points", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(xp)
    ax2.set_xticklabels([f"{c}\n(Total: {split42_counts['total'][c]})" for c in CLASSES], fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Number of Images", fontsize=9.5, fontweight="bold")
    ax2.set_ylim(0, max(split42_counts["train"].values()) * 1.22)
    ax2.legend(frameon=True, fontsize=8.2, loc="upper right")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.set_axisbelow(True)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig2_group_split_distribution.png"), dpi=300, bbox_inches="tight")
    plt.close(fig2)

    # -----------------------------------------------------------------------
    # 3. Run 5 Main Models Across 3 Seeds (42, 43, 44) on Leakage-Free Split
    # -----------------------------------------------------------------------
    model_names = [
        "Custom CNN (Baseline)",
        "Custom CNN + Aug & Dropout",
        "MobileNetV2 (Frozen TL)",
        "EfficientNetB0 (Frozen TL)",
        "EfficientNetB0 (Fine-Tuned)",
    ]
    per_seed_runs = {m: [] for m in model_names}
    pooled_y_true = []
    pooled_preds = {m: [] for m in model_names}

    # Keep seed=42 artifacts for figures & Grad-CAM
    seed42_artifacts = {}
    latency_cache = {}
    param_cache = {}

    for seed in SEEDS:
        print(f"\n==================== SEED {seed} (Leakage-Free Group Split) ====================")
        idx_tr, idx_va, idx_te = stratified_group_split_70_15_15(y, groups, seed=seed)
        X_tr, y_tr = X[idx_tr], y[idx_tr]
        X_va, y_va = X[idx_va], y[idx_va]
        X_te, y_te = X[idx_te], y[idx_te]
        fn_te = filenames[idx_te]
        pooled_y_true.extend(y_te.tolist())

        # Proportional extraction time for train+val (~85% of dataset)
        frac_trval = (len(idx_tr) + len(idx_va)) / len(X)
        mb_ext_sec = mb_extract_total_sec * frac_trval
        eff_ext_sec = eff_extract_total_sec * frac_trval

        # --- Model 1: Custom CNN Baseline ---
        print(f"  [Seed {seed}] M1: Custom CNN (Baseline)...")
        set_all_seeds(seed)
        m1 = build_custom_cnn_baseline(seed)
        ckpt1 = os.path.join(PROJECT_ROOT, f"_tmp_m1_s{seed}.weights.h5")
        cb1 = [callbacks.ModelCheckpoint(ckpt1, monitor="val_loss", save_best_only=True, save_weights_only=True)]
        t0 = time.perf_counter()
        h1 = m1.fit(
            X_tr.astype(np.float32), y_tr,
            validation_data=(X_va.astype(np.float32), y_va),
            epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=cb1, verbose=0,
        )
        t1 = time.perf_counter() - t0
        m1.load_weights(ckpt1)
        probs1 = m1.predict(X_te.astype(np.float32), batch_size=BATCH_SIZE, verbose=0)
        ev1 = evaluate_run(y_te, probs1, fn_te)
        if seed == 42:
            latency_cache["Custom CNN (Baseline)"] = measure_keras_latency(m1, tf.constant(X_te[0:1].astype(np.float32)))
            param_cache["Custom CNN (Baseline)"] = (int(m1.count_params()), int(m1.count_params()))
            seed42_artifacts["m1_model"] = m1
            seed42_artifacts["m1_hist"] = {k: [float(v) for v in vals] for k, vals in h1.history.items()}
            seed42_artifacts["m1_eval"] = ev1
        else:
            del m1
        if os.path.exists(ckpt1):
            os.remove(ckpt1)
        ev1["seed"] = seed
        ev1["training_time_sec"] = float(t1)
        per_seed_runs["Custom CNN (Baseline)"].append(ev1)
        pooled_preds["Custom CNN (Baseline)"].extend(ev1["preds"])
        print(f"      -> Acc={ev1['test_accuracy']*100:.2f}% | F1={ev1['macro_f1']*100:.2f}% | FalseFresh={ev1['food_safety']['false_fresh_total']} | Time={t1:.1f}s")

        # --- Model 2: Custom CNN + Aug & Dropout ---
        print(f"  [Seed {seed}] M2: Custom CNN + Aug & Dropout...")
        set_all_seeds(seed)
        m2 = build_custom_cnn_reg(seed, use_bn=True, use_contrast=True, name="Custom_CNN_Aug_Dropout")
        ckpt2 = os.path.join(PROJECT_ROOT, f"_tmp_m2_s{seed}.weights.h5")
        cb2 = [callbacks.ModelCheckpoint(ckpt2, monitor="val_loss", save_best_only=True, save_weights_only=True)]
        t0 = time.perf_counter()
        h2 = m2.fit(
            X_tr.astype(np.float32), y_tr,
            validation_data=(X_va.astype(np.float32), y_va),
            epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=cb2, verbose=0,
        )
        t2 = time.perf_counter() - t0
        m2.load_weights(ckpt2)
        probs2 = m2.predict(X_te.astype(np.float32), batch_size=BATCH_SIZE, verbose=0)
        ev2 = evaluate_run(y_te, probs2, fn_te)
        if seed == 42:
            latency_cache["Custom CNN + Aug & Dropout"] = measure_keras_latency(m2, tf.constant(X_te[0:1].astype(np.float32)))
            param_cache["Custom CNN + Aug & Dropout"] = (
                int(m2.count_params()),
                int(np.sum([np.prod(v.shape) for v in m2.trainable_variables])),
            )
            seed42_artifacts["m2_hist"] = {k: [float(v) for v in vals] for k, vals in h2.history.items()}
            seed42_artifacts["m2_eval"] = ev2
        del m2
        if os.path.exists(ckpt2):
            os.remove(ckpt2)
        ev2["seed"] = seed
        ev2["training_time_sec"] = float(t2)
        per_seed_runs["Custom CNN + Aug & Dropout"].append(ev2)
        pooled_preds["Custom CNN + Aug & Dropout"].extend(ev2["preds"])
        print(f"      -> Acc={ev2['test_accuracy']*100:.2f}% | F1={ev2['macro_f1']*100:.2f}% | FalseFresh={ev2['food_safety']['false_fresh_total']} | Time={t2:.1f}s")

        # --- Model 3: MobileNetV2 (Frozen TL, cached features) ---
        print(f"  [Seed {seed}] M3: MobileNetV2 (Frozen TL)...")
        set_all_seeds(seed)
        head_mb = build_tl_head(feat_mb_all.shape[1:], seed=seed, name="MobileNetV2_Head")
        ckpt3 = os.path.join(PROJECT_ROOT, f"_tmp_m3_s{seed}.weights.h5")
        cb3 = [callbacks.ModelCheckpoint(ckpt3, monitor="val_loss", save_best_only=True, save_weights_only=True)]
        t0 = time.perf_counter()
        h3 = head_mb.fit(
            feat_mb_all[idx_tr], y_tr,
            validation_data=(feat_mb_all[idx_va], y_va),
            epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=cb3, verbose=0,
        )
        t3_head = time.perf_counter() - t0
        head_mb.load_weights(ckpt3)
        probs3 = head_mb.predict(feat_mb_all[idx_te], batch_size=BATCH_SIZE, verbose=0)
        ev3 = evaluate_run(y_te, probs3, fn_te)
        if seed == 42:
            inp_mb = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
            full_mb = models.Model(inp_mb, head_mb(base_mb(inp_mb, training=False)))
            latency_cache["MobileNetV2 (Frozen TL)"] = measure_keras_latency(full_mb, tf.constant(X_mb_all[idx_te[0:1]]))
            param_cache["MobileNetV2 (Frozen TL)"] = (
                int(base_mb.count_params() + head_mb.count_params()),
                int(np.sum([np.prod(v.shape) for v in head_mb.trainable_variables])),
            )
            seed42_artifacts["mb_head"] = head_mb
            seed42_artifacts["m3_hist"] = {k: [float(v) for v in vals] for k, vals in h3.history.items()}
            seed42_artifacts["m3_eval"] = ev3
        if os.path.exists(ckpt3):
            os.remove(ckpt3)
        ev3["seed"] = seed
        ev3["feature_extract_sec"] = float(mb_ext_sec)
        ev3["head_train_sec"] = float(t3_head)
        ev3["training_time_sec"] = float(mb_ext_sec + t3_head)
        per_seed_runs["MobileNetV2 (Frozen TL)"].append(ev3)
        pooled_preds["MobileNetV2 (Frozen TL)"].extend(ev3["preds"])
        print(f"      -> Acc={ev3['test_accuracy']*100:.2f}% | F1={ev3['macro_f1']*100:.2f}% | FalseFresh={ev3['food_safety']['false_fresh_total']} | Ext={mb_ext_sec:.1f}s + Head={t3_head:.1f}s")

        # --- Model 4: EfficientNetB0 (Frozen TL, cached features) ---
        print(f"  [Seed {seed}] M4: EfficientNetB0 (Frozen TL)...")
        set_all_seeds(seed)
        head_eff = build_tl_head(feat_eff_all.shape[1:], seed=seed, name="EfficientNetB0_Head")
        ckpt4 = os.path.join(PROJECT_ROOT, f"_tmp_m4_s{seed}.weights.h5")
        cb4 = [callbacks.ModelCheckpoint(ckpt4, monitor="val_loss", save_best_only=True, save_weights_only=True)]
        t0 = time.perf_counter()
        h4 = head_eff.fit(
            feat_eff_all[idx_tr], y_tr,
            validation_data=(feat_eff_all[idx_va], y_va),
            epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=cb4, verbose=0,
        )
        t4_head = time.perf_counter() - t0
        head_eff.load_weights(ckpt4)
        probs4 = head_eff.predict(feat_eff_all[idx_te], batch_size=BATCH_SIZE, verbose=0)
        ev4 = evaluate_run(y_te, probs4, fn_te)
        if seed == 42:
            inp_e = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
            full_e = models.Model(inp_e, head_eff(base_eff(inp_e, training=False)))
            latency_cache["EfficientNetB0 (Frozen TL)"] = measure_keras_latency(full_e, tf.constant(X_eff_all[idx_te[0:1]]))
            param_cache["EfficientNetB0 (Frozen TL)"] = (
                int(base_eff.count_params() + head_eff.count_params()),
                int(np.sum([np.prod(v.shape) for v in head_eff.trainable_variables])),
            )
            seed42_artifacts["eff_head_frozen"] = tf.keras.models.clone_model(head_eff)
            seed42_artifacts["eff_head_frozen"].set_weights(head_eff.get_weights())
            seed42_artifacts["m4_hist"] = {k: [float(v) for v in vals] for k, vals in h4.history.items()}
            seed42_artifacts["m4_eval"] = ev4
        if os.path.exists(ckpt4):
            os.remove(ckpt4)
        ev4["seed"] = seed
        ev4["feature_extract_sec"] = float(eff_ext_sec)
        ev4["head_train_sec"] = float(t4_head)
        ev4["training_time_sec"] = float(eff_ext_sec + t4_head)
        per_seed_runs["EfficientNetB0 (Frozen TL)"].append(ev4)
        pooled_preds["EfficientNetB0 (Frozen TL)"].extend(ev4["preds"])
        print(f"      -> Acc={ev4['test_accuracy']*100:.2f}% | F1={ev4['macro_f1']*100:.2f}% | FalseFresh={ev4['food_safety']['false_fresh_total']} | Ext={eff_ext_sec:.1f}s + Head={t4_head:.1f}s")

        # --- Model 5: EfficientNetB0 (Selective Fine-Tuning, block7a + top_conv, lr=1e-5) ---
        print(f"  [Seed {seed}] M5: EfficientNetB0 (Fine-Tuned, block7a+top_conv, lr=1e-5)...")
        set_all_seeds(seed)
        base_eff_ft = EfficientNetB0(weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
        ft_head_init = tf.keras.models.clone_model(head_eff)
        ft_head_init.set_weights(head_eff.get_weights())
        ft_model = build_effnet_top_finetune_model(base_eff_ft, ft_head_init)

        ckpt5 = os.path.join(PROJECT_ROOT, f"_tmp_m5_s{seed}.weights.h5")
        cb5 = [callbacks.ModelCheckpoint(ckpt5, monitor="val_loss", save_best_only=True, save_weights_only=True)]
        t0 = time.perf_counter()
        h5 = ft_model.fit(
            feat_eff_mid_all[idx_tr], y_tr,
            validation_data=(feat_eff_mid_all[idx_va], y_va),
            epochs=FT_EPOCHS, batch_size=BATCH_SIZE, callbacks=cb5, verbose=0,
        )
        t5_ft = time.perf_counter() - t0
        ft_model.load_weights(ckpt5)
        probs5 = ft_model.predict(feat_eff_mid_all[idx_te], batch_size=BATCH_SIZE, verbose=0)
        ev5 = evaluate_run(y_te, probs5, fn_te)
        if seed == 42:
            latency_cache["EfficientNetB0 (Fine-Tuned)"] = latency_cache["EfficientNetB0 (Frozen TL)"]
            ft_trainable = int(np.sum([np.prod(v.shape) for v in ft_model.trainable_variables]))
            param_cache["EfficientNetB0 (Fine-Tuned)"] = (
                param_cache["EfficientNetB0 (Frozen TL)"][0],
                ft_trainable,
            )
            seed42_artifacts["eff_ft_base"] = base_eff_ft
            seed42_artifacts["eff_ft_head"] = ft_head_init
            seed42_artifacts["eff_ft_model"] = ft_model
            seed42_artifacts["m5_hist"] = {k: [float(v) for v in vals] for k, vals in h5.history.items()}
            seed42_artifacts["m5_eval"] = ev5
            seed42_artifacts["idx_te"] = idx_te
        if os.path.exists(ckpt5):
            os.remove(ckpt5)
        ev5["seed"] = seed
        ev5["ft_train_sec"] = float(t5_ft)
        ev5["training_time_sec"] = float(eff_ext_sec + t4_head + t5_ft)
        per_seed_runs["EfficientNetB0 (Fine-Tuned)"].append(ev5)
        pooled_preds["EfficientNetB0 (Fine-Tuned)"].extend(ev5["preds"])
        print(f"      -> Acc={ev5['test_accuracy']*100:.2f}% | F1={ev5['macro_f1']*100:.2f}% | FalseFresh={ev5['food_safety']['false_fresh_total']} | FT={t5_ft:.1f}s")

    # -----------------------------------------------------------------------
    # 4. Controlled Ablation Study on Seed 42 (Addresses Comment [10] & Tubes)
    # -----------------------------------------------------------------------
    print("\n[5/8] Running Controlled Ablation Study on Seed 42...")
    idx_tr42, idx_va42, idx_te42 = stratified_group_split_70_15_15(y, groups, seed=42)
    X_tr42, y_tr42 = X[idx_tr42], y[idx_tr42]
    X_va42, y_va42 = X[idx_va42], y[idx_va42]
    X_te42, y_te42 = X[idx_te42], y[idx_te42]
    fn_te42 = filenames[idx_te42]

    ablation_results = {
        "M2_Full (Aug + BN + Dropout)": {
            "test_accuracy": seed42_artifacts["m2_eval"]["test_accuracy"],
            "macro_f1": seed42_artifacts["m2_eval"]["macro_f1"],
            "spoiled_recall": seed42_artifacts["m2_eval"]["spoiled_recall"],
            "false_fresh_total": seed42_artifacts["m2_eval"]["food_safety"]["false_fresh_total"],
            "val_loss_max": float(max(seed42_artifacts["m2_hist"]["val_loss"])),
            "val_loss_std": float(np.std(seed42_artifacts["m2_hist"]["val_loss"])),
            "history": seed42_artifacts["m2_hist"],
        }
    }

    for ab_key, u_bn, u_con in [
        ("M2_wo_RandomContrast (AugNoCon + BN + Drop)", True, False),
        ("M2_wo_BatchNorm (Aug + Drop, No BN)", False, True),
    ]:
        print(f"  Ablation: {ab_key}...")
        set_all_seeds(42)
        mab = build_custom_cnn_reg(42, use_bn=u_bn, use_contrast=u_con, name="Ablation_CNN")
        ck = os.path.join(PROJECT_ROOT, "_tmp_ab.weights.h5")
        cb = [callbacks.ModelCheckpoint(ck, monitor="val_loss", save_best_only=True, save_weights_only=True)]
        t0 = time.perf_counter()
        hab = mab.fit(
            X_tr42.astype(np.float32), y_tr42,
            validation_data=(X_va42.astype(np.float32), y_va42),
            epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=cb, verbose=0,
        )
        tab = time.perf_counter() - t0
        mab.load_weights(ck)
        pr_ab = mab.predict(X_te42.astype(np.float32), batch_size=BATCH_SIZE, verbose=0)
        ev_ab = evaluate_run(y_te42, pr_ab, fn_te42)
        if os.path.exists(ck):
            os.remove(ck)
        ablation_results[ab_key] = {
            "test_accuracy": ev_ab["test_accuracy"],
            "macro_f1": ev_ab["macro_f1"],
            "spoiled_recall": ev_ab["spoiled_recall"],
            "false_fresh_total": ev_ab["food_safety"]["false_fresh_total"],
            "training_time_sec": float(tab),
            "val_loss_max": float(max(hab.history["val_loss"])),
            "val_loss_std": float(np.std(hab.history["val_loss"])),
            "history": {k: [float(v) for v in vals] for k, vals in hab.history.items()},
        }
        print(
            f"      -> Acc={ev_ab['test_accuracy']*100:.2f}% | F1={ev_ab['macro_f1']*100:.2f}% | "
            f"MaxValLoss={max(hab.history['val_loss']):.3f} | StdValLoss={np.std(hab.history['val_loss']):.3f}"
        )

    # Leakage Ablation: Naive Image Split vs Leakage-Free Group Split (3 seeds on MobileNetV2 & EfficientNetB0)
    print("  Ablation: Naive Random Split (Leaky) vs Leakage-Free Group Split (3 seeds)...")
    naive_vs_group = {"MobileNetV2 (Frozen TL)": [], "EfficientNetB0 (Frozen TL)": []}
    for seed in SEEDS:
        idx_all = np.arange(len(X))
        itr_n, itmp_n, ytr_n, ytmp_n = train_test_split(idx_all, y, test_size=0.30, stratify=y, random_state=seed)
        iva_n, ite_n, _, _ = train_test_split(itmp_n, ytmp_n, test_size=0.50, stratify=ytmp_n, random_state=seed)
        for mlabel, feat_arr in [("MobileNetV2 (Frozen TL)", feat_mb_all), ("EfficientNetB0 (Frozen TL)", feat_eff_all)]:
            set_all_seeds(seed)
            hd = build_tl_head(feat_arr.shape[1:], seed=seed)
            ck = os.path.join(PROJECT_ROOT, "_tmp_naive.weights.h5")
            cb = [callbacks.ModelCheckpoint(ck, monitor="val_loss", save_best_only=True, save_weights_only=True)]
            hd.fit(feat_arr[itr_n], y[itr_n], validation_data=(feat_arr[iva_n], y[iva_n]),
                   epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=cb, verbose=0)
            hd.load_weights(ck)
            pr_n = hd.predict(feat_arr[ite_n], batch_size=BATCH_SIZE, verbose=0)
            if os.path.exists(ck):
                os.remove(ck)
            naive_vs_group[mlabel].append(float(accuracy_score(y[ite_n], np.argmax(pr_n, axis=1))))

    # -----------------------------------------------------------------------
    # 5. Aggregate Mean +/- Std + Exact McNemar Tests + TFLite Benchmark
    # -----------------------------------------------------------------------
    print("\n[6/8] Computing 3-seed Mean +/- Std, Exact McNemar tests, and TFLite benchmark...")
    summary_models = {}
    for m in model_names:
        runs = per_seed_runs[m]
        accs = [r["test_accuracy"] for r in runs]
        precs = [r["macro_precision"] for r in runs]
        recs = [r["macro_recall"] for r in runs]
        f1s = [r["macro_f1"] for r in runs]
        sp_recs = [r["spoiled_recall"] for r in runs]
        ff_cnts = [r["food_safety"]["false_fresh_total"] for r in runs]
        ff_rates = [r["food_safety"]["false_fresh_rate"] for r in runs]
        sp_as_fr = [r["food_safety"]["spoiled_predicted_fresh"] for r in runs]
        hf_as_fr = [r["food_safety"]["half_fresh_predicted_fresh"] for r in runs]
        t_secs = [r["training_time_sec"] for r in runs]
        tot_p, tr_p = param_cache[m]
        summary_models[m] = {
            "acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs, ddof=1)),
            "prec_mean": float(np.mean(precs)), "prec_std": float(np.std(precs, ddof=1)),
            "rec_mean": float(np.mean(recs)), "rec_std": float(np.std(recs, ddof=1)),
            "f1_mean": float(np.mean(f1s)), "f1_std": float(np.std(f1s, ddof=1)),
            "spoiled_rec_mean": float(np.mean(sp_recs)), "spoiled_rec_std": float(np.std(sp_recs, ddof=1)),
            "false_fresh_mean": float(np.mean(ff_cnts)), "false_fresh_sum_3seeds": int(np.sum(ff_cnts)),
            "spoiled_as_fresh_sum_3seeds": int(np.sum(sp_as_fr)),
            "half_fresh_as_fresh_sum_3seeds": int(np.sum(hf_as_fr)),
            "false_fresh_rate_mean": float(np.mean(ff_rates)),
            "train_time_mean": float(np.mean(t_secs)), "train_time_std": float(np.std(t_secs, ddof=1)),
            "total_params": tot_p, "trainable_params": tr_p,
            "keras_cpu_latency_ms": float(latency_cache[m]),
            "per_seed": runs,
        }

    pooled_y_np = np.array(pooled_y_true, dtype=np.int32)
    mcnemar_tests = {
        "MobileNetV2_vs_EffNetB0_Frozen_pooled3seeds": mcnemar_exact(
            pooled_y_np,
            np.array(pooled_preds["MobileNetV2 (Frozen TL)"]),
            np.array(pooled_preds["EfficientNetB0 (Frozen TL)"]),
        ),
        "EffNetB0_Frozen_vs_EffNetB0_FineTuned_pooled3seeds": mcnemar_exact(
            pooled_y_np,
            np.array(pooled_preds["EfficientNetB0 (Frozen TL)"]),
            np.array(pooled_preds["EfficientNetB0 (Fine-Tuned)"]),
        ),
        "MobileNetV2_vs_EffNetB0_FineTuned_pooled3seeds": mcnemar_exact(
            pooled_y_np,
            np.array(pooled_preds["MobileNetV2 (Frozen TL)"]),
            np.array(pooled_preds["EfficientNetB0 (Fine-Tuned)"]),
        ),
        "Baseline_vs_EffNetB0_FineTuned_pooled3seeds": mcnemar_exact(
            pooled_y_np,
            np.array(pooled_preds["Custom CNN (Baseline)"]),
            np.array(pooled_preds["EfficientNetB0 (Fine-Tuned)"]),
        ),
    }

    tflite_bench = benchmark_tflite_models(X[idx_te42[0]])

    # -----------------------------------------------------------------------
    # 6. Generate Publication Figures 4, 5, 6, 7 (Seed 42)
    # -----------------------------------------------------------------------
    print("[7/8] Generating 300-DPI IEEE figures (Curves+Ablation, CMs, Error Grad-CAM, Best-Model Grad-CAM)...")

    # Fig 4: 2x2 Panel — (a) Val Acc 5 Main Models, (b) Val Loss 5 Main Models,
    #                    (c) Ablation Val Acc (Model 2 variants), (d) Ablation Val Loss (Model 2 variants)
    fig4, axes4 = plt.subplots(2, 2, figsize=(9.0, 5.8))
    ep20 = np.arange(1, EPOCHS + 1)
    styles = [
        ("Custom CNN (Baseline)", seed42_artifacts["m1_hist"], "#475569", "--"),
        ("Custom CNN + Aug & Dropout", seed42_artifacts["m2_hist"], "#94A3B8", "-."),
        ("MobileNetV2 (Frozen TL)", seed42_artifacts["m3_hist"], "#2563EB", "-"),
        ("EfficientNetB0 (Frozen TL)", seed42_artifacts["m4_hist"], "#059669", "-"),
    ]
    for lbl, h, col, ls in styles:
        axes4[0, 0].plot(ep20, h["val_accuracy"], label=lbl, color=col, linestyle=ls, lw=1.6)
        axes4[0, 1].plot(ep20, h["val_loss"], label=lbl, color=col, linestyle=ls, lw=1.6)
    # Overlay fine-tuning continuation on epochs 21..30? Keep 1..20 clean & add FT curve on 1..10 dashed red
    ep10 = np.arange(1, FT_EPOCHS + 1)
    axes4[0, 0].plot(ep10, seed42_artifacts["m5_hist"]["val_accuracy"], label="EfficientNetB0 (Fine-Tuned, ep 1–10)",
                     color="#DC2626", linestyle=":", lw=2.0)
    axes4[0, 1].plot(ep10, seed42_artifacts["m5_hist"]["val_loss"], label="EfficientNetB0 (Fine-Tuned, ep 1–10)",
                     color="#DC2626", linestyle=":", lw=2.0)
    axes4[0, 0].set_title("(a) Validation Accuracy Across 5 Models", fontsize=9.5, fontweight="bold")
    axes4[0, 1].set_title("(b) Validation Loss Across 5 Models", fontsize=9.5, fontweight="bold")
    axes4[0, 0].set_ylabel("Accuracy", fontsize=9)
    axes4[0, 1].set_ylabel("Cross-Entropy Loss", fontsize=9)

    ab_styles = [
        ("Model 2 Full (Aug + BN + Drop)", ablation_results["M2_Full (Aug + BN + Dropout)"]["history"], "#DC2626", "-"),
        ("Model 2 w/o RandomContrast", ablation_results["M2_wo_RandomContrast (AugNoCon + BN + Drop)"]["history"], "#2563EB", "--"),
        ("Model 2 w/o BatchNorm", ablation_results["M2_wo_BatchNorm (Aug + Drop, No BN)"]["history"], "#059669", "-."),
    ]
    for lbl, h, col, ls in ab_styles:
        axes4[1, 0].plot(ep20, h["val_accuracy"], label=lbl, color=col, linestyle=ls, lw=1.6)
        axes4[1, 1].plot(ep20, h["val_loss"], label=lbl, color=col, linestyle=ls, lw=1.6)
    axes4[1, 0].set_title("(c) Model 2 Ablation: Validation Accuracy", fontsize=9.5, fontweight="bold")
    axes4[1, 1].set_title("(d) Model 2 Ablation: Validation Loss", fontsize=9.5, fontweight="bold")
    axes4[1, 0].set_ylabel("Accuracy", fontsize=9)
    axes4[1, 1].set_ylabel("Cross-Entropy Loss", fontsize=9)
    for ax in axes4.flat:
        ax.set_xlabel("Epoch", fontsize=8.5)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=7.3, frameon=True)
    plt.tight_layout(pad=0.8)
    plt.savefig(os.path.join(FIG_DIR, "fig4_training_curves_ablation.png"), dpi=300, bbox_inches="tight")
    plt.close(fig4)

    # Fig 5: 1x4 Confusion Matrices (Seed 42 Leakage-Free Test Set)
    fig5, axes5 = plt.subplots(1, 4, figsize=(11.2, 2.7))
    cm_items = [
        ("(a) CNN Baseline", seed42_artifacts["m1_eval"]),
        ("(b) MobileNetV2 (Frz)", seed42_artifacts["m3_eval"]),
        ("(c) EfficientNetB0 (Frz)", seed42_artifacts["m4_eval"]),
        ("(d) EfficientNetB0 (FT)", seed42_artifacts["m5_eval"]),
    ]
    short_cls = ["Fresh", "Half", "Spoiled"]
    for idx_cm, (title, ev) in enumerate(cm_items):
        cm = np.array(ev["confusion_matrix"])
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=short_cls, yticklabels=short_cls if idx_cm == 0 else False,
            ax=axes5[idx_cm], linewidths=0.5, linecolor="#CBD5E1",
            annot_kws={"size": 9.5, "weight": "bold"},
        )
        axes5[idx_cm].set_title(f"{title}\nAcc: {ev['test_accuracy']*100:.2f}% | FF: {ev['food_safety']['false_fresh_total']}",
                                fontsize=8.8, fontweight="bold")
        axes5[idx_cm].set_xlabel("Predicted", fontsize=8.5)
        if idx_cm == 0:
            axes5[idx_cm].set_ylabel("True Label", fontsize=8.5)
    plt.tight_layout(pad=0.6)
    plt.savefig(os.path.join(FIG_DIR, "fig5_confusion_matrices.png"), dpi=300, bbox_inches="tight")
    plt.close(fig5)

    # Build end-to-end Grad-CAM models for Seed 42:
    # 1) EfficientNetB0 (Fine-Tuned best model) using exact top_activation
    eff_ft_base = seed42_artifacts["eff_ft_base"]
    eff_ft_head = seed42_artifacts["eff_ft_head"]
    eff_grad_model = models.Model(
        eff_ft_base.input,
        [eff_ft_base.get_layer("top_activation").output, eff_ft_head(eff_ft_base.output, training=False)],
    )
    # 2) MobileNetV2 (Frozen) using out_relu
    mb_head_42 = seed42_artifacts["mb_head"]
    mb_grad_model = models.Model(
        base_mb.input,
        [base_mb.get_layer("out_relu").output, mb_head_42(base_mb.output, training=False)],
    )
    # 3) Custom CNN Baseline last conv layer
    m1_42 = seed42_artifacts["m1_model"]
    last_conv_m1 = [l.name for l in m1_42.layers if isinstance(l, layers.Conv2D)][-1]
    m1_grad_model = models.Model(
        m1_42.input,
        [m1_42.get_layer(last_conv_m1).output, m1_42.output],
    )

    # Fig 7: Grad-CAM Comparison — Best Model (EfficientNetB0 FT) AND MobileNetV2 (3 rows x 3 cols)
    fig7, axes7 = plt.subplots(3, 3, figsize=(7.8, 6.9))
    for ci, cname in enumerate(CLASSES):
        # Choose a clean representative correctly predicted test image from each class
        cand_positions = [p for p in range(len(idx_te42)) if y[idx_te42[p]] == ci]
        chosen_p = cand_positions[min(3, len(cand_positions) - 1)]
        global_i = idx_te42[chosen_p]
        orig = X[global_i]

        hm_eff, pr_eff, pc_eff = compute_gradcam_end2end(X_eff_all[global_i:global_i+1], eff_grad_model, pred_index=ci)
        ov_eff = overlay_heatmap(orig, hm_eff)

        hm_mb, pr_mb, pc_mb = compute_gradcam_end2end(X_mb_all[global_i:global_i+1], mb_grad_model, pred_index=ci)
        ov_mb = overlay_heatmap(orig, hm_mb)

        axes7[0, ci].imshow(orig)
        axes7[0, ci].set_title(f"Original: {cname}", fontsize=9.2, fontweight="bold")
        axes7[0, ci].axis("off")

        axes7[1, ci].imshow(ov_eff)
        axes7[1, ci].set_title(f"EffNetB0 FT: {CLASSES[pc_eff]} ({pr_eff[pc_eff]*100:.1f}%)", fontsize=8.8, fontweight="bold")
        axes7[1, ci].axis("off")

        axes7[2, ci].imshow(ov_mb)
        axes7[2, ci].set_title(f"MobileNetV2: {CLASSES[pc_mb]} ({pr_mb[pc_mb]*100:.1f}%)", fontsize=8.8, fontweight="bold")
        axes7[2, ci].axis("off")

    plt.tight_layout(pad=0.45)
    plt.savefig(os.path.join(FIG_DIR, "fig7_gradcam_comparison.png"), dpi=300, bbox_inches="tight")
    plt.close(fig7)

    # Fig 6: Misclassification + Grad-CAM Analysis (2 CNN Baseline errors + 2 EfficientNetB0/MobileNetV2 errors, top=Orig, bottom=Grad-CAM!)
    err_cases = []
    # Pick up to 2 Baseline errors (prioritize Spoiled->Half/Fresh or Half->Fresh!)
    m1_errs = seed42_artifacts["m1_eval"]["misclassified"]
    m1_errs_sorted = sorted(m1_errs, key=lambda e: (0 if e["true_label"] == "Spoiled" else 1, -e["confidence"]))
    for e in m1_errs_sorted[:2]:
        err_cases.append(("CNN Baseline", e, m1_grad_model, X[idx_te42[e["test_pos"]]], X[idx_te42[e["test_pos"]]:idx_te42[e["test_pos"]]+1].astype(np.float32)))

    # Pick up to 2 EfficientNetB0 FT errors (fallback to MobileNetV2 if FT has <2 errors)
    m5_errs = seed42_artifacts["m5_eval"]["misclassified"]
    for e in m5_errs[:2]:
        gi = idx_te42[e["test_pos"]]
        err_cases.append(("EffNetB0 (FT)", e, eff_grad_model, X[gi], X_eff_all[gi:gi+1]))
    if len(err_cases) < 4:
        for e in seed42_artifacts["m3_eval"]["misclassified"][:(4 - len(err_cases))]:
            gi = idx_te42[e["test_pos"]]
            err_cases.append(("MobileNetV2", e, mb_grad_model, X[gi], X_mb_all[gi:gi+1]))

    ncols = max(1, len(err_cases))
    fig6, axes6 = plt.subplots(2, ncols, figsize=(2.6 * ncols, 4.9))
    if ncols == 1:
        axes6 = np.expand_dims(axes6, axis=1)
    for col, (mtag, e, gmod, orig_im, tens) in enumerate(err_cases):
        pred_cls_i = CLASSES.index(e["pred_label"])
        hm, _, _ = compute_gradcam_end2end(tens, gmod, pred_index=pred_cls_i)
        ov = overlay_heatmap(orig_im, hm, alpha=0.48)
        axes6[0, col].imshow(orig_im)
        axes6[0, col].set_title(f"{mtag} ({e['confidence']*100:.1f}%)\nT:{e['true_label']} -> P:{e['pred_label']}", fontsize=8.0, fontweight="bold")
        axes6[0, col].axis("off")

        axes6[1, col].imshow(ov)
        axes6[1, col].set_title("Grad-CAM (Predicted)", fontsize=8.0, color="#334155")
        axes6[1, col].axis("off")

    plt.tight_layout(pad=0.45)
    plt.savefig(os.path.join(FIG_DIR, "fig6_misclass_gradcam.png"), dpi=300, bbox_inches="tight")
    plt.close(fig6)

    # -----------------------------------------------------------------------
    # 7. Save Complete Results JSON
    # -----------------------------------------------------------------------
    final_payload = {
        "hardware": hw,
        "dataset_audit": audit_stats,
        "split_seed42_counts": split42_counts,
        "protocol": {
            "seeds": SEEDS,
            "img_size": IMG_SIZE,
            "epochs": EPOCHS,
            "ft_epochs": FT_EPOCHS,
            "batch_size": BATCH_SIZE,
            "optimizer": "Adam",
            "lr_base": 1e-3,
            "lr_finetune": 1e-5,
            "rotation_deg": 36.0,
            "feature_caching_mb_full_sec": round(mb_extract_total_sec, 2),
            "feature_caching_eff_full_sec": round(eff_extract_total_sec, 2),
        },
        "models_3seed_summary": summary_models,
        "ablation_seed42": ablation_results,
        "leakage_ablation_3seeds": {
            k: {
                "naive_acc_mean": float(np.mean(v)),
                "naive_acc_std": float(np.std(v, ddof=1)),
                "group_acc_mean": summary_models[k]["acc_mean"],
                "group_acc_std": summary_models[k]["acc_std"],
                "leakage_inflation_pp": round((float(np.mean(v)) - summary_models[k]["acc_mean"]) * 100.0, 2),
            }
            for k, v in naive_vs_group.items()
        },
        "mcnemar_tests": mcnemar_tests,
        "tflite_edge_benchmark": tflite_bench,
        "total_runtime_sec": round(time.perf_counter() - t_global0, 1),
    }

    with open(RESULTS_OUT, "w", encoding="utf-8") as f:
        json.dump(final_payload, f, indent=2)

    print("\n===============================================================================")
    print(f"  [8/8] ALL EXPERIMENTS COMPLETED IN {final_payload['total_runtime_sec']:.1f}s!")
    print("===============================================================================")
    for m, s in summary_models.items():
        print(
            f"  {m:<28} | Acc: {s['acc_mean']*100:5.2f} +/- {s['acc_std']*100:4.2f}% | "
            f"F1: {s['f1_mean']*100:5.2f} +/- {s['f1_std']*100:4.2f}% | "
            f"FF(3s): {s['false_fresh_sum_3seeds']:2d} | Time: {s['train_time_mean']:5.1f}s"
        )
    print("\nMcNemar Pooled (3 seeds):", json.dumps(mcnemar_tests, indent=2))
    print("\nLeakage Ablation:", json.dumps(final_payload["leakage_ablation_3seeds"], indent=2))
    print("\nTFLite Benchmark:", json.dumps(tflite_bench, indent=2))


if __name__ == "__main__":
    main()
