"""
Ham akım penceresinden özellik vektörü çıkarımı.

Tasarım notu: tam FFT yerine yalnızca izlenen harmonik frekanslarında
*tek-bin DFT* (Hann pencereli korelasyon, Goertzel ile eşdeğer) hesaplanır.
Böylece ESP32 tarafında FFT kütüphanesine (esp-dsp) ihtiyaç kalmaz ve
firmware/src/features.cpp ile birebir aynı aritmetik kullanılır.

Özellik vektörü (FEATURE_DIM = 8), signal_config.FEATURE_NAMES sırasıyla:
  rms   : AC efektif değer (genlik / aşırı yük)
  crest : tepe / rms       (sıçrama / darbe arızaları)
  h1..h7: her harmoniğin, harmonik enerji toplamına oranı (dağılım profili)
"""

import numpy as np

from signal_config import FS_HZ, WINDOW, MAINS_HZ, HARMONICS, FEATURE_DIM

# Hann penceresi - bir kez hesaplanır
_HANN = np.hanning(WINDOW).astype(np.float64)

# Her harmonik için önceden hesaplanmış cos/sin çekirdekleri (DFT korelasyonu)
_N = np.arange(WINDOW)
_COS = {k: np.cos(2 * np.pi * k * MAINS_HZ * _N / FS_HZ) for k in HARMONICS}
_SIN = {k: np.sin(2 * np.pi * k * MAINS_HZ * _N / FS_HZ) for k in HARMONICS}


def extract_features(window: np.ndarray) -> np.ndarray:
    """window: (WINDOW,) ham akım (A) -> (FEATURE_DIM,) özellik vektörü."""
    x = np.asarray(window, dtype=np.float64)
    assert x.shape[-1] == WINDOW, f"pencere {WINDOW} örnek olmalı"

    ac = x - x.mean()                      # DC çıkar
    rms = np.sqrt(np.mean(ac * ac)) + 1e-9
    peak = np.max(np.abs(ac))
    crest = peak / rms

    w = ac * _HANN
    mags = []
    for k in HARMONICS:
        re = np.dot(w, _COS[k])
        im = np.dot(w, _SIN[k])
        mags.append(np.hypot(re, im))
    mags = np.array(mags)
    harm_ratios = mags / (mags.sum() + 1e-9)

    feat = np.concatenate(([rms, crest], harm_ratios)).astype(np.float64)
    assert feat.shape[0] == FEATURE_DIM
    return feat


def extract_batch(windows: np.ndarray) -> np.ndarray:
    """windows: (M, WINDOW) -> (M, FEATURE_DIM)"""
    return np.stack([extract_features(w) for w in windows], axis=0)
