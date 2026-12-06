"""
Scores the committed int8 model (ml/model/ae_int8.tflite, the same bytes as
firmware/src/model.h) on fresh synthetic data it never saw in training.

    python edge-sim/evaluate.py --normal 2000 --fault 500 --seed 2026
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "edge-sim"))

import synth_data  # noqa: E402
from edge_device import EdgeModel  # noqa: E402
from features import extract_batch  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--normal", type=int, default=2000)
    ap.add_argument("--fault", type=int, default=500, help="windows per fault type")
    ap.add_argument("--seed", type=int, default=2026, help="not 42, which made the training data")
    args = ap.parse_args()

    synth_data.RNG = np.random.default_rng(args.seed)
    normal, fault, labels = synth_data.make_dataset(args.normal, args.fault)
    model = EdgeModel(ROOT / "ml" / "model")
    s_n = np.array([model.score(f) for f in extract_batch(normal)])
    s_f = np.array([model.score(f) for f in extract_batch(fault)])
    thr = model.threshold
    size = (ROOT / "ml" / "model" / "ae_int8.tflite").stat().st_size

    print(f"| int8 model | {size} bytes ({size / 1024:.1f} KB) |")
    print("|---|---|")
    print(f"| threshold (z-space MSE) | {thr:.3f} |")
    print(f"| false alarms on normal ({len(s_n)} windows) | {np.mean(s_n > thr) * 100:.1f}% |")
    print(f"| recall, all faults ({len(s_f)} windows) | {np.mean(s_f > thr) * 100:.1f}% |")
    for ft in synth_data.FAULT_TYPES:
        print(f"| recall, `{ft}` | {np.mean(s_f[labels == ft] > thr) * 100:.1f}% |")
    try:
        from sklearn.metrics import roc_auc_score
        y = np.r_[np.zeros(len(s_n)), np.ones(len(s_f))]
        print(f"| ROC-AUC | {roc_auc_score(y, np.r_[s_n, s_f]):.4f} |")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
