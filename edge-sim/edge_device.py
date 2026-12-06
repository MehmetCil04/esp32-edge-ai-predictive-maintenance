"""
Edge device twin: a Python stand-in for the ESP32 firmware, for hardware-free demos.

It does what firmware/src/main.cpp does, with the same pieces:
  synthetic motor current (ml/synth_data.py)  ->  256-sample window
  -> features (ml/features.py, same math as firmware/src/features.cpp)
  -> z-score (ml/model/params.json, same numbers as model_params.h)
  -> the same int8 TFLite model that is baked into firmware/src/model.h
  -> reconstruction error vs threshold  ->  NORMAL / ANOMALY

Instead of an OLED it publishes one JSON message per window to MQTT:
  topic   <TOPIC_PREFIX>/<DEVICE_ID>/anomaly
  payload {"score": .., "threshold": .., "anomaly": 0|1, "fault": "none|bearing|..",
           "irms": .., "crest": .., "ts": ..}

Fault injection (the twin of the FAULT button in the Wokwi circuit):
  publish "bearing" | "overload" | "imbalance" | "spikes" | "none"
  to <TOPIC_PREFIX>/<DEVICE_ID>/cmd/fault
  or set FAULT_CYCLE=1 to cycle through normal and every fault mode on its own.
"""
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import paho.mqtt.client as mqtt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml"))

from features import extract_features  # noqa: E402
from signal_config import FS_HZ, WINDOW  # noqa: E402
import synth_data  # noqa: E402

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:  # full TensorFlow also works
    from tensorflow.lite.python.interpreter import Interpreter

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("edge-sim")

MQTT_HOST = os.environ.get("MQTT_HOST", "localhost")
MQTT_PORT = int(os.environ.get("MQTT_PORT", "1883"))
DEVICE_ID = os.environ.get("DEVICE_ID", "edge-sim")
TOPIC_PREFIX = os.environ.get("TOPIC_PREFIX", "edge")
PUBLISH_EVERY_S = float(os.environ.get("PUBLISH_EVERY_S", "1.0"))
FAULT_CYCLE = os.environ.get("FAULT_CYCLE", "0") == "1"
CYCLE_NORMAL_S = float(os.environ.get("CYCLE_NORMAL_S", "60"))
CYCLE_FAULT_S = float(os.environ.get("CYCLE_FAULT_S", "30"))

MODES = ["none"] + synth_data.FAULT_TYPES


class EdgeModel:
    """int8 autoencoder, run exactly like firmware/src/inference.cpp."""

    def __init__(self, model_dir: Path):
        params = json.loads((model_dir / "params.json").read_text(encoding="utf-8"))
        self.mean = np.array(params["mean"], dtype=np.float32)
        self.std = np.array(params["std"], dtype=np.float32)
        self.threshold = float(params["threshold"])
        self.interp = Interpreter(model_path=str(model_dir / "ae_int8.tflite"))
        self.interp.allocate_tensors()
        self.inp = self.interp.get_input_details()[0]
        self.out = self.interp.get_output_details()[0]

    def score(self, feat: np.ndarray) -> float:
        z = (feat.astype(np.float32) - self.mean) / self.std
        in_scale, in_zp = self.inp["quantization"]
        q = np.clip(np.round(z / in_scale) + in_zp, -128, 127).astype(np.int8)
        self.interp.set_tensor(self.inp["index"], q[None, :])
        self.interp.invoke()
        out_scale, out_zp = self.out["quantization"]
        rec = (self.interp.get_tensor(self.out["index"])[0].astype(np.float32) - out_zp) * out_scale
        return float(np.mean((rec - z) ** 2))


def window_for(mode: str) -> np.ndarray:
    return synth_data._window("normal" if mode == "none" else mode)


def cycle_mode(t0: float) -> str:
    """normal for CYCLE_NORMAL_S, then each fault for CYCLE_FAULT_S, repeat."""
    period = len(synth_data.FAULT_TYPES) * (CYCLE_NORMAL_S + CYCLE_FAULT_S)
    t = (time.time() - t0) % period
    slot = int(t // (CYCLE_NORMAL_S + CYCLE_FAULT_S))
    in_slot = t - slot * (CYCLE_NORMAL_S + CYCLE_FAULT_S)
    return "none" if in_slot < CYCLE_NORMAL_S else synth_data.FAULT_TYPES[slot]


def main() -> None:
    model = EdgeModel(ROOT / "ml" / "model")
    log.info("model loaded, threshold=%.5f, window=%d @ %d Hz", model.threshold, WINDOW, FS_HZ)

    state = {"mode": "none"}
    base = f"{TOPIC_PREFIX}/{DEVICE_ID}"

    client = mqtt.Client(client_id=DEVICE_ID, callback_api_version=mqtt.CallbackAPIVersion.VERSION2)
    client.will_set(f"{base}/status", "offline", retain=True)

    def on_connect(c, userdata, flags, reason_code, properties):
        log.info("MQTT connected (rc=%s)", reason_code)
        c.publish(f"{base}/status", "online", retain=True)
        c.subscribe(f"{base}/cmd/fault")

    def on_message(c, userdata, msg):
        mode = msg.payload.decode("utf-8", "ignore").strip().lower()
        if mode in MODES:
            state["mode"] = mode
            log.info("fault mode -> %s", mode)
        else:
            log.warning("unknown fault mode %r, expected one of %s", mode, MODES)

    client.on_connect = on_connect
    client.on_message = on_message
    while True:
        try:
            client.connect(MQTT_HOST, MQTT_PORT, keepalive=60)
            break
        except OSError as e:
            log.warning("MQTT connect failed (%s), retrying", e)
            time.sleep(2)
    client.loop_start()

    t0 = time.time()
    while True:
        mode = cycle_mode(t0) if FAULT_CYCLE else state["mode"]
        feat = extract_features(window_for(mode))
        score = model.score(feat)
        anomaly = score > model.threshold
        payload = {
            "score": round(score, 5),
            "threshold": round(model.threshold, 5),
            "anomaly": int(anomaly),
            "fault": mode,
            "irms": round(float(feat[0]), 3),
            "crest": round(float(feat[1]), 3),
            "ts": int(time.time()),
        }
        client.publish(f"{base}/anomaly", json.dumps(payload))
        log.info("%-7s score=%.4f fault=%s", "ANOMALY" if anomaly else "NORMAL", score, mode)
        time.sleep(PUBLISH_EVERY_S)


if __name__ == "__main__":
    main()
