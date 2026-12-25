# ESP32 Edge AI — Motor Akım Anomali Tespiti (TinyML Kestirimci Bakım)

English: [README.md](README.md). Sonuçlar, Python cihaz ikizi (`edge-sim/`) ve
[modbus-mqtt-gateway](https://github.com/MehmetCil04/modbus-mqtt-gateway) Grafana demosu
İngilizce README'de anlatılıyor.

ESP32 üzerinde **TensorFlow Lite Micro** ile çalışan, motor/fan akım sinyalinden
**anomali (arıza) tespiti** yapan uçtan uca bir TinyML projesi. Bulut veya sunucu yok —
karar tamamen cihaz üzerinde (**edge inference**) veriliyor.

> Bu proje, [modbus-mqtt-gateway](https://github.com/MehmetCil04/modbus-mqtt-gateway)
> projesinin doğal devamıdır: orada veriyi **topluyor ve görselleştiriyorduk**; burada
> veriden **karar üretiyoruz** (predictive maintenance).

---

## 🎯 Ne yapıyor?

Bir motorun akım dalga formu, sağlıklı çalışırken belirli bir "imzaya" sahiptir. Rulman
aşınması, dengesizlik, aşırı yük veya elektriksel darbeler bu imzayı bozar. Proje:

1. Akım sinyalini **1600 Hz**'de örnekler (256 örneklik pencereler).
2. Her pencereden **8 boyutlu özellik vektörü** çıkarır (RMS, crest factor + harmonik dağılımı).
3. **Yalnızca normal veriyle eğitilmiş bir autoencoder** ile vektörü yeniden kurar.
4. **Rekonstrüksiyon hatası** bir eşiği aşarsa → **ANOMALİ** (OLED + LED + seri port).

Autoencoder seçimi bilinçli: kestirimci bakımda bol "normal", az "arıza" verisi olur.
Autoencoder denetimsiz (unsupervised) çalışır — sadece normali öğrenir, geri kalanı anomali sayar.

```
 Akım sensörü        ESP32 (firmware)
 (ACS712/PZEM    ┌──────────────────────────────────────────────┐
  veya Wokwi     │  ADC → pencere(256) → özellik(8) →            │
  custom chip)   │     z-score → int8 autoencoder (TFLM) →       │  → OLED: NORMAL / ANOMALİ
       ───────►  │     rekonstrüksiyon hatası → eşik karşılaştır │  → LED + seri log
                 └──────────────────────────────────────────────┘
```

---

## 🧠 Teknik öne çıkanlar

| Alan | Detay |
|------|-------|
| **Edge ML** | TensorFlow Lite Micro, int8 full-integer quantization |
| **Model** | Denetimsiz autoencoder (8→16→8→3→8→16→8), rekonstrüksiyon hatası skoru |
| **DSP / Özellik** | Hann pencereli **tek-bin DFT** (Goertzel benzeri) — FFT kütüphanesi gerekmez |
| **Hibrit** | Gerçek ESP32 ve Wokwi için tek firmware kodu; şimdiye kadar yalnız Wokwi'de çalıştırıldı, fiziksel kartta denenmedi |
| **Simülasyon** | C ile yazılıp WASM'a derlenen Wokwi **custom chip** ile arıza enjeksiyonu |
| **Tutarlılık** | Özellik çıkarımı Python (`ml/`) ve C (`firmware/`) tarafında **birebir aynı** |

---

## 📁 Depo yapısı

```
esp32-edge-ai-predictive-maintenance/
├── ml/                       # Python eğitim hattı
│   ├── signal_config.py      # örnekleme/özellik sabitleri (firmware ile ortak)
│   ├── features.py           # özellik çıkarımı (C ile birebir aynı)
│   ├── synth_data.py         # sentetik normal + arıza akım profilleri
│   ├── collect_data.py       # gerçek cihazdan seri port ile veri toplama
│   ├── train_autoencoder.py  # autoencoder eğitimi + eşik + metrikler
│   └── quantize_export.py    # int8 quantize → firmware/src/model.h
├── firmware/                 # PlatformIO / ESP32 (Arduino)
│   ├── platformio.ini        # esp32_sim / esp32_real / esp32_rawdump env'leri
│   └── src/
│       ├── main.cpp          # örnekleme döngüsü + durum makinesi
│       ├── sensor_source.*   # akım kaynağı soyutlaması (ADC)
│       ├── features.*        # özellik çıkarımı (DSP)
│       ├── inference.*       # TFLM interpreter + rekonstrüksiyon hatası
│       ├── display.*         # SSD1306 OLED durum ekranı
│       ├── model_params.h    # mean/std + eşik (üretilir)
│       └── model.h           # int8 model C dizisi (üretilir)
├── sim/                      # Wokwi hibrit demo
│   ├── wokwi.toml
│   ├── diagram.json          # ESP32 + OLED + custom chip + ARIZA butonu
│   └── wokwi-current-chip/   # akım kaynağı + arıza enjeksiyonlu custom chip
└── docs/                     # görseller (mimari, metrikler, ekran görüntüleri)
```

---

## 🚀 Çalıştırma

### 1) Modeli eğit ve dışa aktar (Python)

> **Not:** TensorFlow için **Python 3.10–3.12** önerilir. (3.13/3.14'te TF wheel'i henüz
> olmayabilir.) `ml/` numpy kısımları her sürümde çalışır; eğitim/quantize TF gerektirir.

```bash
cd ml
python -m pip install -r requirements.txt

python synth_data.py            # data/normal.npy + data/fault.npy
python train_autoencoder.py     # artifacts/autoencoder.keras + scaler + metrics.png
python quantize_export.py        # firmware/src/model.h + model_params.h
```

Beklenen çıktı: normal vs arıza rekonstrüksiyon hatası net ayrışır (yüksek ROC-AUC),
model boyutu birkaç KB.

### 2) Firmware'i derle ve çalıştır

```bash
cd firmware
pio run -e esp32_sim          # Wokwi/simülasyon
# veya gerçek donanım:
pio run -e esp32_real -t upload
```

### 3) Wokwi'de simüle et (hibrit demo)

```bash
cd sim/wokwi-current-chip && make     # chip.wasm üret (WASI SDK)
```

VS Code'da **Wokwi** eklentisiyle `sim/wokwi.toml`'ı başlat. Devre:
ESP32 + OLED + akım custom chip + **ARIZA** butonu.

- Başlangıçta OLED **NORMAL**, seri portta düşük skor.
- **ARIZA** butonuna basınca custom chip arıza imzaları enjekte eder →
  rekonstrüksiyon hatası eşiği aşar → OLED **ANOMALİ**, LED yanar, seri logda skor sıçrar.

> `model.h` henüz üretilmediyse firmware yine derlenir ama OLED **"MODEL YOK"** gösterir;
> 1. adımı çalıştırınca tam anlamıyla devreye girer.

### 4) (Opsiyonel) Gerçek veriyle eğit

```bash
cd firmware && pio run -e esp32_rawdump -t upload      # cihaz ham örnek basar
cd ../ml && python collect_data.py --port COM5 --out data/normal.npy
# sonra train_autoencoder.py + quantize_export.py
```

---

## 🔧 Arıza modelleri (sentetik / custom chip)

| Mod | Fiziksel karşılık | Sinyaldeki etki |
|-----|-------------------|-----------------|
| `bearing` | rulman aşınması | yüksek harmonikler (3./5./7.) artar |
| `overload` | aşırı yük | RMS belirgin yükselir |
| `imbalance` | faz/yük dengesizliği | 2. harmonik + DC kayması |
| `spikes` | aralıklı elektriksel darbe | crest factor (tepe/RMS) artar |

---

## 🧩 Tasarım notları

- **Python ↔ C tutarlılığı:** `ml/signal_config.py` ile `firmware/src/signal_config.h`
  aynı sabitleri taşır; özellik çıkarımı iki tarafta da aynı Hann pencereli tek-bin DFT'dir.
  Bu sayede modelin eğitimde gördüğü özellik uzayı ile cihazdaki uzay kaymaz.
- **Neden tam FFT yok:** sadece 6 harmonik bini gerektiğinden tek-bin DFT yeterli ve
  taşınabilir; harici DSP kütüphanesi bağımlılığı ortadan kalkar.
- **Hibrit tek kod yolu:** `sensor_source` hem gerçek ADC hem Wokwi custom chip için
  aynı `readSample()`'ı kullanır; fark yalnızca kalibrasyon sabitlerindedir.

## 📜 Lisans

MIT — bkz. [LICENSE](LICENSE).
