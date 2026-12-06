"""
Özellik çıkarımı + autoencoder eğitimi (sadece NORMAL veriyle).

Anomali skoru = rekonstrüksiyon hatası (standartlaştırılmış özellik uzayında MSE).
Eşik, normal verinin hata dağılımının yüksek persentilinden seçilir.

Çıktılar (artifacts/ altına):
  - autoencoder.keras   : eğitilmiş model
  - scaler.npz          : özellik mean/std (z-score) + threshold
  - metrics.png         : hata histogramı + ROC

CLI:
    python train_autoencoder.py --data data --epochs 60
"""

import argparse
import os

import numpy as np

from features import extract_batch
from signal_config import FEATURE_DIM, FEATURE_NAMES


def build_autoencoder(dim: int):
    import tensorflow as tf
    from tensorflow.keras import layers, Model

    inp = layers.Input(shape=(dim,), name="feat_in")
    x = layers.Dense(16, activation="relu")(inp)
    x = layers.Dense(8, activation="relu")(x)
    z = layers.Dense(3, activation="relu", name="bottleneck")(x)   # darboğaz
    x = layers.Dense(8, activation="relu")(z)
    x = layers.Dense(16, activation="relu")(x)
    out = layers.Dense(dim, activation="linear", name="feat_out")(x)

    model = Model(inp, out, name="ae_anomaly")
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
    return model


def recon_error(model, X):
    pred = model.predict(X, verbose=0)
    return np.mean((pred - X) ** 2, axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--percentile", type=float, default=99.0,
                    help="eşik için normal hata persentili")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # --- veri -> özellik ---
    normal_raw = np.load(os.path.join(args.data, "normal.npy"))
    fault_raw = np.load(os.path.join(args.data, "fault.npy"))
    print(f"özellik çıkarılıyor: normal={len(normal_raw)} fault={len(fault_raw)}")

    Fn = extract_batch(normal_raw).astype(np.float32)   # (N, DIM)
    Ff = extract_batch(fault_raw).astype(np.float32)

    # --- train/val/test bölünmesi (normal) ---
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(Fn))
    n_tr = int(0.7 * len(Fn))
    n_va = int(0.15 * len(Fn))
    tr, va, te = idx[:n_tr], idx[n_tr:n_tr + n_va], idx[n_tr + n_va:]

    # --- standartlaştırma (sadece train normal üzerinden) ---
    mean = Fn[tr].mean(axis=0)
    std = Fn[tr].std(axis=0) + 1e-6

    def z(x):
        return (x - mean) / std

    Xtr, Xva, Xte = z(Fn[tr]), z(Fn[va]), z(Fn[te])
    Xf = z(Ff)

    # --- model ---
    model = build_autoencoder(FEATURE_DIM)
    model.summary()
    import tensorflow as tf
    es = tf.keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True)
    model.fit(Xtr, Xtr, validation_data=(Xva, Xva),
              epochs=args.epochs, batch_size=64, callbacks=[es], verbose=2)

    # --- eşik (train normal hatası persentili) ---
    err_tr = recon_error(model, Xtr)
    threshold = float(np.percentile(err_tr, args.percentile))

    # --- değerlendirme ---
    err_normal = recon_error(model, Xte)
    err_fault = recon_error(model, Xf)
    y_true = np.concatenate([np.zeros(len(err_normal)), np.ones(len(err_fault))])
    y_score = np.concatenate([err_normal, err_fault])

    tp = np.sum(err_fault > threshold)
    fp = np.sum(err_normal > threshold)
    recall = tp / len(err_fault)
    far = fp / len(err_normal)       # yanlış alarm oranı
    print(f"\nEşik={threshold:.5f} (p{args.percentile})")
    print(f"Arıza recall  : {recall*100:.1f}%")
    print(f"Yanlış alarm  : {far*100:.1f}%")
    labels_path = os.path.join(args.data, "fault_labels.npy")
    if os.path.exists(labels_path):
        labels = np.load(labels_path)
        for ft in np.unique(labels):
            print(f"  recall {ft:<10}: {np.mean(err_fault[labels == ft] > threshold)*100:.1f}%")

    try:
        from sklearn.metrics import roc_auc_score
        print(f"ROC-AUC       : {roc_auc_score(y_true, y_score):.4f}")
    except Exception as e:
        print(f"(sklearn yok, AUC atlandı: {e})")

    # --- grafikler ---
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(7, 4))
        plt.hist(err_normal, bins=60, alpha=0.6, label="normal", density=True)
        plt.hist(err_fault, bins=60, alpha=0.6, label="arıza", density=True)
        plt.axvline(threshold, color="r", ls="--", label="eşik")
        plt.xlabel("rekonstrüksiyon hatası (MSE)")
        plt.legend()
        plt.title("Anomali skoru dağılımı")
        plt.tight_layout()
        plt.savefig(os.path.join(args.out, "metrics.png"), dpi=120)
        print(f"grafik -> {args.out}/metrics.png")
    except Exception as e:
        print(f"(matplotlib yok, grafik atlandı: {e})")

    # --- kaydet ---
    model.save(os.path.join(args.out, "autoencoder.keras"))
    np.savez(os.path.join(args.out, "scaler.npz"),
             mean=mean, std=std, threshold=threshold,
             feature_names=np.array(FEATURE_NAMES))
    # quantization için temsili (standartlaştırılmış) normal örnekler
    np.save(os.path.join(args.out, "repr_normal.npy"), Xtr.astype(np.float32))
    print(f"model + scaler -> {args.out}/")


if __name__ == "__main__":
    main()
