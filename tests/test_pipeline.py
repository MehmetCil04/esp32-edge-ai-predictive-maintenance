"""Checks that need no TensorFlow: features, synthetic faults, and the shipped int8 model."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "edge-sim"))

import synth_data  # noqa: E402
from features import extract_features  # noqa: E402
from signal_config import FEATURE_DIM, WINDOW  # noqa: E402


def test_feature_vector_shape():
    f = extract_features(synth_data._window("normal"))
    assert f.shape == (FEATURE_DIM,)
    assert np.isclose(f[2:].sum(), 1.0, atol=1e-6)  # harmonic ratios sum to 1


def test_pure_sine_puts_energy_in_fundamental():
    t = np.arange(WINDOW) / 1600
    f = extract_features(5 * np.sin(2 * np.pi * 50 * t))
    assert f[2] > 0.9                      # h1 dominates
    assert abs(f[0] - 5 / np.sqrt(2)) < 0.05  # rms of a 5 A sine
    assert abs(f[1] - np.sqrt(2)) < 0.05      # crest factor of a sine


def test_overload_raises_rms():
    rms_n = np.mean([extract_features(synth_data._window("normal"))[0] for _ in range(50)])
    rms_o = np.mean([extract_features(synth_data._window("overload"))[0] for _ in range(50)])
    assert rms_o > 1.3 * rms_n


@pytest.fixture(scope="module")
def model():
    pytest.importorskip("ai_edge_litert")
    from edge_device import EdgeModel
    return EdgeModel(ROOT / "ml" / "model")


def test_int8_model_separates_normal_and_faults(model):
    normal = [model.score(extract_features(synth_data._window("normal"))) for _ in range(300)]
    false_alarm = np.mean(np.array(normal) > model.threshold)
    assert false_alarm < 0.05
    for kind in synth_data.FAULT_TYPES:
        scores = [model.score(extract_features(synth_data._window(kind))) for _ in range(100)]
        recall = np.mean(np.array(scores) > model.threshold)
        assert recall > 0.9, f"{kind}: recall {recall:.2f}"
