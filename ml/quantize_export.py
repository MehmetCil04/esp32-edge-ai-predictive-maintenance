"""
Eğitilmiş autoencoder'ı int8 full-integer quantize eder ve firmware için
C başlık dosyalarına dönüştürür.

Üretilenler:
  - firmware/src/model.h         : TFLite modelinin C byte dizisi (g_model[])
  - firmware/src/model_params.h  : özellik mean/std (z-score) + anomali eşiği
  - ml/model/ae_int8.tflite      : aynı model, edge-sim/ (Python cihaz ikizi) için
  - ml/model/params.json         : aynı mean/std/eşik, edge-sim/ için

Ardından int8 modeli, eğitimde hiç görülmemiş yeni sentetik veriyle (farklı tohum)
cihazdaki adımların aynısıyla çalıştırır ve recall / yanlış alarm oranını yazar.
Eşik float modelden geldiği için bu kontrol önemlidir: cihaz int8 modeli çalıştırır.

CLI:
    python quantize_export.py --artifacts artifacts --fw ../firmware/src --model-dir model
"""

import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def to_c_array(data: bytes, var: str) -> str:
    lines = [f"const unsigned char {var}[] = {{"]
    for i in range(0, len(data), 12):
        chunk = ", ".join(f"0x{b:02x}" for b in data[i:i + 12])
        lines.append(f"  {chunk},")
    lines.append("};")
    lines.append(f"const unsigned int {var}_len = {len(data)};")
    return "\n".join(lines)


def int8_errors(interp, Z: np.ndarray) -> np.ndarray:
    """firmware/src/inference.cpp ile aynı: quantize -> invoke -> dequantize -> MSE."""
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    in_scale, in_zp = inp["quantization"]
    out_scale, out_zp = out["quantization"]
    errs = np.empty(len(Z), dtype=np.float32)
    for i, z in enumerate(Z):
        q = np.clip(np.round(z / in_scale) + in_zp, -128, 127).astype(np.int8)
        interp.set_tensor(inp["index"], q[None, :])
        interp.invoke()
        rec = (interp.get_tensor(out["index"])[0].astype(np.float32) - out_zp) * out_scale
        errs[i] = np.mean((rec - z) ** 2)
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--fw", default=os.path.join("..", "firmware", "src"))
    ap.add_argument("--model-dir", default=os.path.join(HERE, "model"))
    ap.add_argument("--eval-normal", type=int, default=2000)
    ap.add_argument("--eval-fault", type=int, default=500, help="her arıza tipinden adet")
    args = ap.parse_args()

    import tensorflow as tf

    model = tf.keras.models.load_model(os.path.join(args.artifacts, "autoencoder.keras"))
    repr_X = np.load(os.path.join(args.artifacts, "repr_normal.npy"))

    def repr_dataset():
        for i in range(min(500, len(repr_X))):
            yield [repr_X[i:i + 1].astype(np.float32)]

    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = repr_dataset
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    tflite_model = conv.convert()

    os.makedirs(args.fw, exist_ok=True)

    # --- model.h ---
    header = (
        "// OTOMATIK URETILDI - quantize_export.py\n"
        "// int8 quantized autoencoder (TensorFlow Lite Micro)\n"
        "#pragma once\n\n"
        + to_c_array(tflite_model, "g_model") + "\n"
    )
    model_h = os.path.join(args.fw, "model.h")
    with open(model_h, "w", encoding="utf-8") as f:
        f.write(header)

    # --- model_params.h ---
    sc = np.load(os.path.join(args.artifacts, "scaler.npz"), allow_pickle=True)
    mean = sc["mean"].astype(np.float32)
    std = sc["std"].astype(np.float32)
    threshold = float(sc["threshold"])
    dim = len(mean)

    def carr(a):
        return ", ".join(f"{v:.8f}f" for v in a)

    params = (
        "// OTOMATIK URETILDI - quantize_export.py\n"
        "#pragma once\n\n"
        f"#define FEATURE_DIM {dim}\n"
        f"#define ANOMALY_THRESHOLD {threshold:.8f}f\n\n"
        f"// z-score standartlastirma (firmware features.cpp ile ayni sira)\n"
        f"const float kFeatMean[FEATURE_DIM] = {{ {carr(mean)} }};\n"
        f"const float kFeatStd[FEATURE_DIM]  = {{ {carr(std)} }};\n"
    )
    params_h = os.path.join(args.fw, "model_params.h")
    with open(params_h, "w", encoding="utf-8") as f:
        f.write(params)

    # --- edge-sim/ için taşınabilir kopyalar ---
    os.makedirs(args.model_dir, exist_ok=True)
    with open(os.path.join(args.model_dir, "ae_int8.tflite"), "wb") as f:
        f.write(tflite_model)
    with open(os.path.join(args.model_dir, "params.json"), "w", encoding="utf-8") as f:
        json.dump({"feature_names": [str(n) for n in sc["feature_names"]],
                   "mean": [float(v) for v in mean], "std": [float(v) for v in std],
                   "threshold": threshold}, f, indent=2)
        f.write("\n")

    kb = len(tflite_model) / 1024.0
    print(f"TFLite model boyutu : {len(tflite_model)} bayt ({kb:.1f} KB)")
    print(f"yazildi -> {model_h}")
    print(f"yazildi -> {params_h}")
    print(f"yazildi -> {args.model_dir}/ae_int8.tflite, params.json")
    print(f"anomali esigi       : {threshold:.5f}")

    # --- int8 kontrolü: eğitimde görülmemiş yeni sentetik veri (farklı tohum) ---
    import synth_data
    from features import extract_batch

    synth_data.RNG = np.random.default_rng(2026)
    normal, fault, labels = synth_data.make_dataset(args.eval_normal, args.eval_fault)
    interp = tf.lite.Interpreter(model_content=tflite_model)
    interp.allocate_tensors()
    err_n = int8_errors(interp, (extract_batch(normal).astype(np.float32) - mean) / std)
    err_f = int8_errors(interp, (extract_batch(fault).astype(np.float32) - mean) / std)

    print(f"\nint8 kontrol (yeni veri, normal={len(normal)}, ariza={len(fault)}):")
    print(f"  yanlis alarm (normal) : {np.mean(err_n > threshold) * 100:.1f}%")
    print(f"  recall (tum arizalar) : {np.mean(err_f > threshold) * 100:.1f}%")
    for ft in synth_data.FAULT_TYPES:
        m = labels == ft
        print(f"    {ft:<10}: {np.mean(err_f[m] > threshold) * 100:.1f}%")


if __name__ == "__main__":
    main()
