"""
ESP32'den seri port üzerinden ham akım örneklerini toplayıp CSV/NPY'ye yazar.

Firmware, RAW modunda her satıra bir akım örneği (float, A) basar.
Bu araç WINDOW'luk pencerelere bölüp synth_data.py ile aynı formatta kaydeder
-> böylece gerçek veriyle de aynı eğitim hattı çalışır (hibrit).

CLI:
    python collect_data.py --port COM5 --baud 115200 --windows 2000 --out data/normal_real.npy
"""

import argparse

import numpy as np

from signal_config import WINDOW


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True, help="örn. COM5 veya /dev/ttyUSB0")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--windows", type=int, default=2000, help="toplanacak pencere sayısı")
    ap.add_argument("--out", default="data/normal_real.npy")
    args = ap.parse_args()

    try:
        import serial
    except ImportError:
        raise SystemExit("pyserial gerekli:  pip install pyserial")

    ser = serial.Serial(args.port, args.baud, timeout=2)
    print(f"{args.port} @ {args.baud} dinleniyor... ({args.windows} pencere)")

    samples = []
    windows = []
    while len(windows) < args.windows:
        line = ser.readline().decode(errors="ignore").strip()
        if not line:
            continue
        try:
            samples.append(float(line))
        except ValueError:
            continue
        if len(samples) >= WINDOW:
            windows.append(np.array(samples[:WINDOW], dtype=np.float32))
            samples = samples[WINDOW:]
            if len(windows) % 100 == 0:
                print(f"  {len(windows)}/{args.windows}")

    data = np.stack(windows)
    np.save(args.out, data)
    print(f"kaydedildi: {data.shape} -> {args.out}")


if __name__ == "__main__":
    main()
