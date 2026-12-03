import os
import random
import time
import json
import numpy as np
import pandas as pd
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# Reproducibility seeds
SEED = 42
os.environ['PYTHONHASHSEED'] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)

import tensorflow as tf
tf.random.set_seed(SEED)

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.applications import MobileNetV2, EfficientNetB0
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mb_preprocess
from tensorflow.keras.applications.efficientnet import preprocess_input as eff_preprocess

CLASSES = ["Fresh", "Half-Fresh", "Spoiled"]
IMG_SIZE = 224
EPOCHS = 20
BATCH_SIZE = 32
FIG_DIR = "ieee_figures"
os.makedirs(FIG_DIR, exist_ok=True)


def load_full_dataset():
    print("[1/6] Memuat seluruh dataset Meat Freshness (2.266 citra)...")
    base_dir = os.path.join("archive (2)", "Meat Freshness.v1-new-dataset.multiclass")
    records = []
    for split_folder in ["train", "valid"]:
        folder_path = os.path.join(base_dir, split_folder)
        df = pd.read_csv(os.path.join(folder_path, "_classes.csv"))
        df.columns = [c.strip() for c in df.columns]
        for _, row in df.iterrows():
            fpath = os.path.join(folder_path, row["filename"])
            if os.path.exists(fpath):
                label_idx = int(np.argmax([row["Fresh"], row["Half-Fresh"], row["Spoiled"]]))
                records.append((row["filename"], fpath, label_idx))

    # Deterministic sort before splitting
    records.sort(key=lambda x: x[0])

    imgs, labels, filenames = [], [], []
    for fname, fpath, lbl in records:
        im = cv2.imread(fpath)
        if im is not None:
            im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            im = cv2.resize(im, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
            imgs.append(im)
            labels.append(lbl)
            filenames.append(fname)

    X = np.array(imgs, dtype=np.uint8)
    y = np.array(labels, dtype=np.int32)
    filenames = np.array(filenames)

    # Stratified 70% Train / 15% Validation / 15% Test
    idx_all = np.arange(len(X))
    idx_train, idx_temp, y_train_idx, y_temp_idx = train_test_split(
        idx_all, y, test_size=0.30, stratify=y, random_state=SEED
    )
    idx_val, idx_test, _, _ = train_test_split(
        idx_temp, y_temp_idx, test_size=0.50, stratify=y_temp_idx, random_state=SEED
    )

    print(f"Total: {len(X)} | Train: {len(idx_train)} (70%) | Val: {len(idx_val)} (15%) | Test: {len(idx_test)} (15%)")
    return X, y, filenames, idx_train, idx_val, idx_test


def build_custom_cnn_baseline():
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
    )
    return model


def build_custom_cnn_aug_dropout():
    aug = models.Sequential([
        layers.RandomFlip("horizontal_and_vertical", seed=SEED),
        layers.RandomRotation(0.1, seed=SEED),
        layers.RandomZoom(0.1, seed=SEED),
        layers.RandomContrast(0.1, seed=SEED),
    ], name="data_augmentation")

    inp = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = aug(inp)
    x = layers.Rescaling(1.0 / 255.0)(x)

    x = layers.Conv2D(32, (3, 3), strides=2, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2D(64, (3, 3), padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2D(128, (3, 3), padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.35, seed=SEED)(x)

    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.25, seed=SEED)(x)
    out = layers.Dense(3, activation="softmax")(x)

    model = models.Model(inp, out, name="Custom_CNN_Aug_Dropout")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_tl_head(feat_shape, name="TL_Head"):
    inp = layers.Input(shape=feat_shape)
    x = layers.GlobalAveragePooling2D()(inp)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3, seed=SEED)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.2, seed=SEED)(x)
    out = layers.Dense(3, activation="softmax")(x)

    head = models.Model(inp, out, name=name)
    head.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return head


def measure_latency(model, sample_tensor, runs=50):
    for _ in range(5):
        _ = model(sample_tensor, training=False)
    t0 = time.perf_counter()
    for _ in range(runs):
        _ = model(sample_tensor, training=False)
    return ((time.perf_counter() - t0) / runs) * 1000.0


def evaluate_predictions(y_true, probs, filenames_test):
    preds = np.argmax(probs, axis=1)
    acc = accuracy_score(y_true, preds)
    p, r, f1, _ = precision_recall_fscore_support(y_true, preds, average="macro", zero_division=0)
    rep = classification_report(y_true, preds, target_names=CLASSES, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, preds)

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
        "classification_report": rep,
        "confusion_matrix": cm.tolist(),
        "num_errors": len(misclassified),
        "misclassified": misclassified,
    }


def compute_gradcam(img_tensor, base_model, head_model, last_conv_name, pred_index=None):
    grad_model = tf.keras.Model(
        base_model.inputs,
        [base_model.get_layer(last_conv_name).output, base_model.output],
    )
    with tf.GradientTape() as tape:
        conv_out, base_out = grad_model(img_tensor, training=False)
        preds = head_model(base_out, training=False)
        if pred_index is None:
            pred_index = tf.argmax(preds[0])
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


def main():
    X, y, filenames, idx_train, idx_val, idx_test = load_full_dataset()
    X_train, y_train = X[idx_train], y[idx_train]
    X_val, y_val = X[idx_val], y[idx_val]
    X_test, y_test = X[idx_test], y[idx_test]
    fn_test = filenames[idx_test]

    dataset_summary = {
        "total": int(len(X)),
        "split_counts": {
            "train": {c: int(np.sum(y_train == i)) for i, c in enumerate(CLASSES)},
            "val": {c: int(np.sum(y_val == i)) for i, c in enumerate(CLASSES)},
            "test": {c: int(np.sum(y_test == i)) for i, c in enumerate(CLASSES)},
            "total": {c: int(np.sum(y == i)) for i, c in enumerate(CLASSES)},
        },
        "train_total": int(len(X_train)),
        "val_total": int(len(X_val)),
        "test_total": int(len(X_test)),
        "img_size": IMG_SIZE,
        "seed": SEED,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
    }

    results = {"dataset": dataset_summary, "models": {}}

    # Save Figure 1: Sample Images (1 per class)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.55))
    for i, cname in enumerate(CLASSES):
        pos = np.where(y_test == i)[0][3]
        axes[i].imshow(X_test[pos])
        axes[i].set_title(f"({chr(97+i)}) {cname}", fontsize=11, fontweight="bold", pad=4)
        axes[i].axis("off")
    plt.tight_layout(pad=0.6)
    plt.savefig(os.path.join(FIG_DIR, "fig1_sample_classes.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # Save Figure 2: Class Distribution (Stacked / Grouped by Split)
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    x_pos = np.arange(len(CLASSES))
    w = 0.25
    tr_c = [dataset_summary["split_counts"]["train"][c] for c in CLASSES]
    va_c = [dataset_summary["split_counts"]["val"][c] for c in CLASSES]
    te_c = [dataset_summary["split_counts"]["test"][c] for c in CLASSES]
    b1 = ax.bar(x_pos - w, tr_c, width=w, label="Train (70%, n=1,586)", color="#1D4ED8", edgecolor="black", linewidth=0.6)
    b2 = ax.bar(x_pos, va_c, width=w, label="Validation (15%, n=340)", color="#059669", edgecolor="black", linewidth=0.6)
    b3 = ax.bar(x_pos + w, te_c, width=w, label="Test (15%, n=340)", color="#D97706", edgecolor="black", linewidth=0.6)
    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{int(h)}", xy=(bar.get_x() + bar.get_width()/2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"{c}\n(Total: {dataset_summary['split_counts']['total'][c]})" for c in CLASSES], fontsize=10, fontweight="bold")
    ax.set_ylabel("Number of Images", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, max(tr_c) * 1.18)
    ax.legend(frameon=True, fontsize=9, loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig2_class_distribution.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # ==========================================================
    # MODEL 1: Custom CNN Baseline (No Aug, No Dropout)
    # ==========================================================
    print("\n[2/6] Training Model 1: Custom CNN (Baseline)...")
    tf.keras.backend.clear_session()
    tf.random.set_seed(SEED)
    np.random.seed(SEED)

    m1 = build_custom_cnn_baseline()
    ckpt1 = "best_custom_cnn_baseline.weights.h5"
    cb1 = [callbacks.ModelCheckpoint(ckpt1, monitor="val_loss", save_best_only=True, save_weights_only=True)]

    t0 = time.perf_counter()
    h1 = m1.fit(
        X_train.astype(np.float32), y_train,
        validation_data=(X_val.astype(np.float32), y_val),
        epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=cb1, verbose=2,
    )
    t_train1 = time.perf_counter() - t0

    m1.load_weights(ckpt1)
    probs1 = m1.predict(X_test.astype(np.float32), batch_size=BATCH_SIZE, verbose=0)
    eval1 = evaluate_predictions(y_test, probs1, fn_test)
    lat1 = measure_latency(m1, tf.constant(X_test[0:1].astype(np.float32)))

    results["models"]["Custom CNN (Baseline)"] = {
        **eval1,
        "total_params": int(m1.count_params()),
        "trainable_params": int(np.sum([np.prod(v.shape) for v in m1.trainable_variables])),
        "training_time_sec": float(t_train1),
        "latency_ms": float(lat1),
        "best_val_acc": float(max(h1.history["val_accuracy"])),
        "history": {k: [float(v) for v in vals] for k, vals in h1.history.items()},
    }
    print(f"--> Custom CNN Baseline | Test Acc: {eval1['test_accuracy']*100:.2f}% | F1: {eval1['macro_f1']*100:.2f}% | Time: {t_train1:.1f}s | Params: {m1.count_params():,}")

    # ==========================================================
    # MODEL 2: Custom CNN + Augmentation & Dropout
    # ==========================================================
    print("\n[3/6] Training Model 2: Custom CNN + Aug & Dropout...")
    tf.keras.backend.clear_session()
    tf.random.set_seed(SEED)
    np.random.seed(SEED)

    m2 = build_custom_cnn_aug_dropout()
    ckpt2 = "best_custom_cnn_aug.weights.h5"
    cb2 = [callbacks.ModelCheckpoint(ckpt2, monitor="val_loss", save_best_only=True, save_weights_only=True)]

    t0 = time.perf_counter()
    h2 = m2.fit(
        X_train.astype(np.float32), y_train,
        validation_data=(X_val.astype(np.float32), y_val),
        epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=cb2, verbose=2,
    )
    t_train2 = time.perf_counter() - t0

    m2.load_weights(ckpt2)
    probs2 = m2.predict(X_test.astype(np.float32), batch_size=BATCH_SIZE, verbose=0)
    eval2 = evaluate_predictions(y_test, probs2, fn_test)
    lat2 = measure_latency(m2, tf.constant(X_test[0:1].astype(np.float32)))

    results["models"]["Custom CNN + Aug & Dropout"] = {
        **eval2,
        "total_params": int(m2.count_params()),
        "trainable_params": int(np.sum([np.prod(v.shape) for v in m2.trainable_variables])),
        "training_time_sec": float(t_train2),
        "latency_ms": float(lat2),
        "best_val_acc": float(max(h2.history["val_accuracy"])),
        "history": {k: [float(v) for v in vals] for k, vals in h2.history.items()},
    }
    print(f"--> Custom CNN + Aug & Dropout | Test Acc: {eval2['test_accuracy']*100:.2f}% | F1: {eval2['macro_f1']*100:.2f}% | Time: {t_train2:.1f}s | Params: {m2.count_params():,}")

    # ==========================================================
    # MODEL 3: MobileNetV2 (Transfer Learning)
    # ==========================================================
    print("\n[4/6] Training Model 3: MobileNetV2 (Transfer Learning)...")
    tf.keras.backend.clear_session()
    tf.random.set_seed(SEED)
    np.random.seed(SEED)

    X_train_mb = mb_preprocess(X_train.astype(np.float32))
    X_val_mb = mb_preprocess(X_val.astype(np.float32))
    X_test_mb = mb_preprocess(X_test.astype(np.float32))

    base_mb = MobileNetV2(weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    base_mb.trainable = False

    t0 = time.perf_counter()
    feat_tr_mb = base_mb.predict(X_train_mb, batch_size=64, verbose=0)
    feat_va_mb = base_mb.predict(X_val_mb, batch_size=64, verbose=0)
    feat_te_mb = base_mb.predict(X_test_mb, batch_size=64, verbose=0)

    head_mb = build_tl_head(feat_tr_mb.shape[1:], name="MobileNetV2_Head")
    ckpt3 = "best_mobilenetv2_head.weights.h5"
    cb3 = [callbacks.ModelCheckpoint(ckpt3, monitor="val_loss", save_best_only=True, save_weights_only=True)]

    h3 = head_mb.fit(
        feat_tr_mb, y_train,
        validation_data=(feat_va_mb, y_val),
        epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=cb3, verbose=2,
    )
    t_train3 = time.perf_counter() - t0

    head_mb.load_weights(ckpt3)
    probs3 = head_mb.predict(feat_te_mb, batch_size=BATCH_SIZE, verbose=0)
    eval3 = evaluate_predictions(y_test, probs3, fn_test)

    inp_mb = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    full_mb = models.Model(inp_mb, head_mb(base_mb(inp_mb, training=False)))
    lat3 = measure_latency(full_mb, tf.constant(X_test_mb[0:1]))

    total_p3 = int(base_mb.count_params() + head_mb.count_params())
    train_p3 = int(np.sum([np.prod(v.shape) for v in head_mb.trainable_variables]))

    results["models"]["MobileNetV2 (TL)"] = {
        **eval3,
        "total_params": total_p3,
        "trainable_params": train_p3,
        "training_time_sec": float(t_train3),
        "latency_ms": float(lat3),
        "best_val_acc": float(max(h3.history["val_accuracy"])),
        "history": {k: [float(v) for v in vals] for k, vals in h3.history.items()},
    }
    print(f"--> MobileNetV2 (TL) | Test Acc: {eval3['test_accuracy']*100:.2f}% | F1: {eval3['macro_f1']*100:.2f}% | Time: {t_train3:.1f}s | Params: {total_p3:,}")

    # Generate Grad-CAM visualization for MobileNetV2 right here while base_mb & head_mb are loaded
    fig_gc, axes_gc = plt.subplots(2, 3, figsize=(8.2, 5.2))
    for col_i, cname in enumerate(CLASSES):
        pos = np.where(y_test == col_i)[0][3]
        orig = X_test[pos]
        hm, pr, pred_c = compute_gradcam(X_test_mb[pos:pos+1], base_mb, head_mb, "out_relu", pred_index=col_i)
        ov = overlay_heatmap(orig, hm)
        axes_gc[0, col_i].imshow(orig)
        axes_gc[0, col_i].set_title(f"Original: {cname}", fontsize=10, fontweight="bold")
        axes_gc[0, col_i].axis("off")

        axes_gc[1, col_i].imshow(ov)
        axes_gc[1, col_i].set_title(f"Grad-CAM: {CLASSES[pred_c]} ({pr[pred_c]*100:.1f}%)", fontsize=10, fontweight="bold",
                                    color="#15803D" if pred_c == col_i else "#B91C1C")
        axes_gc[1, col_i].axis("off")
    plt.tight_layout(pad=0.6)
    plt.savefig(os.path.join(FIG_DIR, "fig6_gradcam_mobilenetv2.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # ==========================================================
    # MODEL 4: EfficientNetB0 (Transfer Learning)
    # ==========================================================
    print("\n[5/6] Training Model 4: EfficientNetB0 (Transfer Learning)...")
    tf.keras.backend.clear_session()
    tf.random.set_seed(SEED)
    np.random.seed(SEED)

    X_train_eff = eff_preprocess(X_train.astype(np.float32))
    X_val_eff = eff_preprocess(X_val.astype(np.float32))
    X_test_eff = eff_preprocess(X_test.astype(np.float32))

    base_eff = EfficientNetB0(weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    base_eff.trainable = False

    t0 = time.perf_counter()
    feat_tr_eff = base_eff.predict(X_train_eff, batch_size=64, verbose=0)
    feat_va_eff = base_eff.predict(X_val_eff, batch_size=64, verbose=0)
    feat_te_eff = base_eff.predict(X_test_eff, batch_size=64, verbose=0)

    head_eff = build_tl_head(feat_tr_eff.shape[1:], name="EfficientNetB0_Head")
    ckpt4 = "best_efficientnetb0_head.weights.h5"
    cb4 = [callbacks.ModelCheckpoint(ckpt4, monitor="val_loss", save_best_only=True, save_weights_only=True)]

    h4 = head_eff.fit(
        feat_tr_eff, y_train,
        validation_data=(feat_va_eff, y_val),
        epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=cb4, verbose=2,
    )
    t_train4 = time.perf_counter() - t0

    head_eff.load_weights(ckpt4)
    probs4 = head_eff.predict(feat_te_eff, batch_size=BATCH_SIZE, verbose=0)
    eval4 = evaluate_predictions(y_test, probs4, fn_test)

    inp_eff = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    full_eff = models.Model(inp_eff, head_eff(base_eff(inp_eff, training=False)))
    lat4 = measure_latency(full_eff, tf.constant(X_test_eff[0:1]))

    total_p4 = int(base_eff.count_params() + head_eff.count_params())
    train_p4 = int(np.sum([np.prod(v.shape) for v in head_eff.trainable_variables]))

    results["models"]["EfficientNetB0 (TL)"] = {
        **eval4,
        "total_params": total_p4,
        "trainable_params": train_p4,
        "training_time_sec": float(t_train4),
        "latency_ms": float(lat4),
        "best_val_acc": float(max(h4.history["val_accuracy"])),
        "history": {k: [float(v) for v in vals] for k, vals in h4.history.items()},
    }
    print(f"--> EfficientNetB0 (TL) | Test Acc: {eval4['test_accuracy']*100:.2f}% | F1: {eval4['macro_f1']*100:.2f}% | Time: {t_train4:.1f}s | Params: {total_p4:,}")

    # ==========================================================
    # [6/6] Generate All IEEE Publication Figures & Save JSON
    # ==========================================================
    print("\n[6/6] Menyimpan hasil JSON dan membuat seluruh grafik publikasi IEEE (300 DPI)...")
    with open("ieee_experiment_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Figure 4: Training vs Validation Accuracy & Loss (2x2 grid for all 4 models)
    model_names = list(results["models"].keys())
    colors = ["#DC2626", "#D97706", "#2563EB", "#059669"]
    markers = ["o", "s", "^", "D"]
    ep = np.arange(1, EPOCHS + 1)

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8))
    for idx_m, mname in enumerate(model_names):
        hist = results["models"][mname]["history"]
        c, mk = colors[idx_m], markers[idx_m]
        axes[0, 0].plot(ep, hist["accuracy"], linestyle="-", marker=mk, markersize=4, lw=1.8, color=c, label=mname)
        axes[0, 1].plot(ep, hist["val_accuracy"], linestyle="-", marker=mk, markersize=4, lw=1.8, color=c, label=mname)
        axes[1, 0].plot(ep, hist["loss"], linestyle="-", marker=mk, markersize=4, lw=1.8, color=c, label=mname)
        axes[1, 1].plot(ep, hist["val_loss"], linestyle="-", marker=mk, markersize=4, lw=1.8, color=c, label=mname)

    titles = [
        "(a) Training Accuracy over Epochs",
        "(b) Validation Accuracy over Epochs",
        "(c) Training Loss over Epochs",
        "(d) Validation Loss over Epochs",
    ]
    ylabels = ["Accuracy", "Accuracy", "Cross-Entropy Loss", "Cross-Entropy Loss"]
    for ax, title, yl in zip(axes.flat, titles, ylabels):
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Epoch", fontsize=10)
        ax.set_ylabel(yl, fontsize=10)
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8.5, frameon=True, loc="best")
    plt.tight_layout(pad=1.0)
    plt.savefig(os.path.join(FIG_DIR, "fig4_training_curves.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # Figure 5: Confusion Matrices (1x4 horizontal row, crisp and compact for full-width IEEE figure)
    fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.2))
    cmaps = ["Reds", "Oranges", "Blues", "Greens"]
    short_labels = ["Fresh", "Half", "Spoiled"]
    for idx_m, mname in enumerate(model_names):
        cm = np.array(results["models"][mname]["confusion_matrix"])
        acc_m = results["models"][mname]["test_accuracy"] * 100
        sns.heatmap(
            cm, annot=True, fmt="d", cmap=cmaps[idx_m], ax=axes[idx_m],
            xticklabels=short_labels, yticklabels=short_labels, cbar=False,
            annot_kws={"size": 12, "weight": "bold"}, linewidths=0.5, linecolor="gray"
        )
        axes[idx_m].set_title(f"({chr(97+idx_m)}) {mname}\nAcc: {acc_m:.2f}%", fontsize=10, fontweight="bold")
        axes[idx_m].set_xlabel("Predicted", fontsize=9.5, fontweight="bold")
        if idx_m == 0:
            axes[idx_m].set_ylabel("True Label", fontsize=9.5, fontweight="bold")
        else:
            axes[idx_m].set_ylabel("")
    plt.tight_layout(pad=0.8)
    plt.savefig(os.path.join(FIG_DIR, "fig5_confusion_matrices.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # Figure 7: Misclassification Analysis (collect up to 4 illustrative errors across models)
    # Prefer errors from MobileNetV2 / EfficientNetB0 first, then Custom CNN
    err_samples = []
    seen_pos = set()
    for mname in ["MobileNetV2 (TL)", "EfficientNetB0 (TL)", "Custom CNN + Aug & Dropout", "Custom CNN (Baseline)"]:
        for e in results["models"][mname]["misclassified"]:
            if e["test_pos"] not in seen_pos:
                err_samples.append((mname, e))
                seen_pos.add(e["test_pos"])
            if len(err_samples) >= 4:
                break
        if len(err_samples) >= 4:
            break

    n_err = max(1, len(err_samples))
    fig, axes = plt.subplots(1, n_err, figsize=(3.1 * n_err, 3.1))
    if n_err == 1:
        axes = [axes]
    for i, (mname, e) in enumerate(err_samples):
        img_e = X_test[e["test_pos"]]
        axes[i].imshow(img_e)
        short_m = mname.replace(" (TL)", "").replace("Custom CNN ", "CNN ")
        axes[i].set_title(
            f"{short_m}\nTrue: {e['true_label']} | Pred: {e['pred_label']}\n(Conf: {e['confidence']*100:.1f}%)",
            fontsize=9.5, fontweight="bold", color="#991B1B", pad=4
        )
        axes[i].axis("off")
    plt.tight_layout(pad=0.7)
    plt.savefig(os.path.join(FIG_DIR, "fig7_misclassifications.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # Cleanup temporary weights
    for wf in [ckpt1, ckpt2, ckpt3, ckpt4]:
        if os.path.exists(wf):
            os.remove(wf)

    print("\n=== EKSPERIMEN 4 MODEL IEEE SELESAI 100%! ===")


if __name__ == "__main__":
    main()
