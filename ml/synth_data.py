"""
Sentetik motor akımı üretimi: normal + arıza profilleri.

Gerçek motorda bir akım sensöründen (ACS712 / PZEM-004T) toplanan veriyle
değiştirilebilir; format aynıdır: (M, WINDOW) ham örnek matrisi.

Üretilen arıza modları:
  - bearing : rulman aşınması  -> yüksek harmonik (3., 5., 7.) artışı
  - overload: aşırı yük         -> genlik (rms) artışı
  - imbalance: faz/yük dengesizliği -> 2. harmonik + DC kayması
  - spikes  : aralıklı darbeler -> yüksek crest factor

CLI:
    python synth_data.py --out data --normal 6000 --fault 1000
"""

import argparse
import os

import numpy as np

from signal_config import FS_HZ, WINDOW, MAINS_HZ

RNG = np.random.default_rng(42)

FAULT_TYPES = ["bearing", "overload", "imbalance", "spikes"]


def _base_wave(amp, t, noise=0.02):
    """Temiz sinüzoidal taban akımı + ölçüm gürültüsü."""
    sig = amp * np.sin(2 * np.pi * MAINS_HZ * t)
    sig += RNG.normal(0, noise * amp, size=t.shape)
    return sig


def _window(kind: str) -> np.ndarray:
    t = np.arange(WINDOW) / FS_HZ
    amp = RNG.uniform(4.0, 6.0)        # nominal yük akımı (A), değişken çalışma noktası
    phase = RNG.uniform(0, 2 * np.pi)
    tt = t + phase / (2 * np.pi * MAINS_HZ)

    sig = _base_wave(amp, tt)

    if kind == "normal":
        # küçük, sağlıklı 3. harmonik
        sig += 0.03 * amp * np.sin(2 * np.pi * 3 * MAINS_HZ * tt)

    elif kind == "bearing":
        # belirgin yüksek harmonikler
        for h, g in [(3, 0.18), (5, 0.15), (7, 0.12)]:
            sig += g * amp * np.sin(2 * np.pi * h * MAINS_HZ * tt + RNG.uniform(0, 1))

    elif kind == "overload":
        sig *= RNG.uniform(1.4, 1.8)   # rms belirgin yükselir

    elif kind == "imbalance":
        sig += 0.25 * amp * np.sin(2 * np.pi * 2 * MAINS_HZ * tt)  # 2. harmonik
        sig += RNG.uniform(0.1, 0.3) * amp                        # DC kayması

    elif kind == "spikes":
        n_spikes = RNG.integers(2, 5)
        idx = RNG.integers(0, WINDOW, size=n_spikes)
        sig[idx] += RNG.uniform(2.0, 4.0, size=n_spikes) * amp     # darbe -> crest artar

    else:
        raise ValueError(kind)

    return sig.astype(np.float32)


def make_dataset(n_normal: int, n_fault_each: int):
    normal = np.stack([_window("normal") for _ in range(n_normal)])
    faults, labels = [], []
    for ft in FAULT_TYPES:
        faults.append(np.stack([_window(ft) for _ in range(n_fault_each)]))
        labels += [ft] * n_fault_each
    fault = np.concatenate(faults, axis=0)
    return normal, fault, np.array(labels)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--normal", type=int, default=6000)
    ap.add_argument("--fault", type=int, default=1000, help="her arıza tipinden adet")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    normal, fault, labels = make_dataset(args.normal, args.fault)

    np.save(os.path.join(args.out, "normal.npy"), normal)
    np.save(os.path.join(args.out, "fault.npy"), fault)
    np.save(os.path.join(args.out, "fault_labels.npy"), labels)

    print(f"normal: {normal.shape}  fault: {fault.shape}")
    print(f"arıza tipleri: {FAULT_TYPES}")
    print(f"kaydedildi -> {args.out}/")


if __name__ == "__main__":
    main()
