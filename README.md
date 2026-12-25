# ESP32 Edge AI: motor current anomaly detection (TinyML predictive maintenance)

[![ci](https://github.com/MehmetCil04/esp32-edge-ai-predictive-maintenance/actions/workflows/ci.yml/badge.svg)](https://github.com/MehmetCil04/esp32-edge-ai-predictive-maintenance/actions/workflows/ci.yml)

An int8 autoencoder runs on an ESP32 with **TensorFlow Lite Micro** and flags faults in a
motor's current waveform. The decision is made **on the device**; no cloud is needed for it.

It is the second half of [modbus-mqtt-gateway](https://github.com/MehmetCil04/modbus-mqtt-gateway):
the gateway **collects and plots** industrial data, this project **turns a signal into a
decision**. A Python twin of the device plugs into the gateway's Docker stack, so one
`docker compose up` shows live anomaly scores in Grafana next to the Modbus telemetry.

Türkçe: [README.tr.md](README.tr.md)

![Grafana: edge-AI anomaly score next to the gateway telemetry](docs/grafana-edge-ai.png)
*The bottom row is this project: the int8 model's score (log scale) against the red threshold
while the device twin cycles through overload, imbalance, spikes and bearing faults. The top
rows are the Modbus telemetry from the gateway.*

> **Honest scope.** The model is trained on **synthetic** motor current (`ml/synth_data.py`)
> with four injected fault types. It shows the full TinyML path (DSP features → training →
> int8 quantization → on-device inference → telemetry), not a validated product.
> `ml/collect_data.py` and the `esp32_rawdump` firmware build are there to retrain on a real
> current sensor (ACS712 / PZEM-004T).

---

## How it works

```
 current sensor      ESP32 firmware (firmware/src)
 (ACS712 / PZEM  ┌───────────────────────────────────────────────┐
  or Wokwi       │ ADC @1600 Hz → 256-sample window → 8 features │ → OLED: NORMAL / ANOMALY
  custom chip)   │ → z-score → int8 autoencoder (TFLM)           │ → LED + serial log
       ───────►  │ → reconstruction error vs threshold           │
                 └───────────────────────────────────────────────┘
```

1. Sample the current at **1600 Hz** in **256-sample** windows.
2. Extract an **8-value feature vector**: RMS, crest factor and the share of six mains
   harmonics (50–350 Hz).
3. Reconstruct it with an autoencoder trained **only on normal data**.
4. If the **reconstruction error** is above a threshold, raise **ANOMALY**.

Why an autoencoder: in predictive maintenance there is plenty of "normal" data and very little
labelled failure data. The model learns normal and treats everything else as suspicious.

### Results (synthetic data)

The committed int8 model, scored by CI (`edge-sim/evaluate.py`) on fresh synthetic windows
generated with a different seed from the training data:

| int8 model | 5992 bytes (5.9 KB) |
|---|---|
| threshold (z-space MSE, p99 of training normal) | 1.397 |
| false alarms on normal (2000 windows) | 1.8% |
| recall, all four faults (2000 windows) | 100% |
| ROC-AUC | 1.000 |
| firmware (`esp32_sim`) | RAM 13.8%, flash 27.8% of an ESP32 |

The synthetic faults are well separated from normal, so these numbers show that the pipeline
works end to end, not that it would hold on a real motor. The false-alarm rate is set by the
threshold choice (99th percentile of normal error). Retraining is not seeded, and one CI
retrain reached only 82.6% float recall, so check the per-fault recall after each retrain.

## Technical highlights

| Area | Detail |
|------|--------|
| **Edge ML** | TensorFlow Lite Micro, full-integer int8 quantization |
| **Model** | Unsupervised autoencoder 8→16→8→3→8→16→8, reconstruction error as score |
| **DSP** | Hann-windowed **single-bin DFT** (Goertzel-style) at six harmonics, no FFT library |
| **One code path** | One firmware source for a real ESP32 and for Wokwi; so far it has only been run in Wokwi, not on a physical board |
| **Simulation** | Wokwi **custom chip** written in C and compiled to WebAssembly, with a FAULT button |
| **Consistency** | Feature extraction is identical in Python (`ml/`) and C (`firmware/`) |
| **Device twin** | `edge-sim/` runs the same int8 `.tflite` with the same quantization steps as `inference.cpp` and publishes to MQTT |

## Repository layout

```
├── ml/                        # Python training pipeline
│   ├── signal_config.py       # sampling and feature constants (shared with firmware)
│   ├── features.py            # feature extraction (same math as features.cpp)
│   ├── synth_data.py          # synthetic normal and fault current
│   ├── collect_data.py        # record real windows from the device over serial
│   ├── train_autoencoder.py   # training, threshold, metrics
│   ├── quantize_export.py     # int8 → firmware/src/model.h + ml/model/
│   └── model/                 # ae_int8.tflite + params.json (used by edge-sim)
├── firmware/                  # PlatformIO / ESP32 (Arduino)
│   ├── platformio.ini         # esp32_sim / esp32_real / esp32_rawdump
│   └── src/                   # main loop, sensor, features, TFLM inference, OLED
├── sim/                       # Wokwi circuit + current-source custom chip
├── edge-sim/                  # Python twin of the device → MQTT
└── tests/                     # pytest, no TensorFlow needed
```

## Run it

### 1) Train and export the model (Python 3.10–3.12)

```bash
cd ml
pip install -r requirements.txt
python synth_data.py            # data/normal.npy + data/fault.npy
python train_autoencoder.py     # artifacts/: model, scaler, metrics.png
python quantize_export.py       # firmware/src/model.h, model_params.h, ml/model/
```

The trained model is committed, so steps 2–4 work without retraining.

### 2) Build the firmware

```bash
cd firmware
pio run -e esp32_sim                 # for Wokwi
pio run -e esp32_real -t upload      # real ESP32 + current sensor
```

### 3) Simulate in Wokwi

```bash
cd sim/wokwi-current-chip && make    # build chip.wasm (WASI SDK)
```

Start `sim/wokwi.toml` with the Wokwi VS Code extension. The circuit is an ESP32, an OLED,
the current-source custom chip and a **FAULT** button. The OLED shows **NORMAL**; press
FAULT and the chip injects fault signatures, the score jumps above the threshold, the OLED
shows **ANOMALY** and the LED turns on.

### 4) Live in Grafana, together with the gateway

```bash
git clone https://github.com/MehmetCil04/modbus-mqtt-gateway
cd modbus-mqtt-gateway/cloud
docker compose up -d --build
```

Grafana at http://localhost:3000 (admin / admin). The `edge-ai-sim` service is built from
this repository and cycles through normal and the four fault modes. To drive it by hand, set
`FAULT_CYCLE: "0"` and send a fault:

```bash
docker exec gw-mosquitto mosquitto_pub -t edge/edge-sim/cmd/fault -m bearing
docker exec gw-mosquitto mosquitto_pub -t edge/edge-sim/cmd/fault -m none
```

MQTT contract, one message per window on `edge/<device>/anomaly`:

```json
{"score": 0.0412, "threshold": 0.1234, "anomaly": 0, "fault": "none", "irms": 3.55, "crest": 1.43, "ts": 1765000000}
```

### 5) Retrain on real data (optional)

```bash
cd firmware && pio run -e esp32_rawdump -t upload    # device prints raw samples
cd ../ml && python collect_data.py --port COM5 --out data/normal.npy
python train_autoencoder.py && python quantize_export.py
```

## Fault models (synthetic data and Wokwi chip)

| Mode | Physical cause | Effect on the signal |
|------|----------------|----------------------|
| `bearing` | bearing wear | higher 3rd/5th/7th harmonics |
| `overload` | overload | RMS rises clearly |
| `imbalance` | phase or load imbalance | 2nd harmonic + DC offset |
| `spikes` | intermittent electrical spikes | crest factor rises |

## Design notes

- **Python ↔ C consistency:** `ml/signal_config.py` and `firmware/src/signal_config.h` hold the
  same constants, and both sides use the same Hann-windowed single-bin DFT, so the feature
  space the model saw in training is the one it sees on the device.
- **Why no full FFT:** only six harmonic bins are needed, so a single-bin DFT is enough and
  removes the DSP library dependency.
- **int8 vs float threshold:** the threshold comes from the float model; `quantize_export.py`
  re-checks recall and false alarms with the int8 model the device actually runs.
- **One code path:** `sensor_source` gives the real ADC and the Wokwi chip the same
  `readSample()`; only the calibration constants differ.

## License

MIT, see [LICENSE](LICENSE).
