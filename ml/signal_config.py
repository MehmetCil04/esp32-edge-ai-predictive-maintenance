"""
Sinyal ve özellik çıkarımı için ortak yapılandırma.

Bu sabitler Python eğitim hattı (ml/) ile ESP32 firmware'i (firmware/src/features.*)
arasında BİREBİR aynı olmalıdır. Aksi halde modelin gördüğü özellik uzayı ile
cihazdaki özellik uzayı kayar ve anomali skoru anlamsızlaşır.
"""

# --- Örnekleme ---
FS_HZ = 1600          # örnekleme frekansı (Hz)
WINDOW = 256          # pencere başına ham örnek sayısı (FFT boyutu)
MAINS_HZ = 50         # şebeke taban frekansı (TR)

# FFT bin genişliği = FS_HZ / WINDOW = 6.25 Hz  ->  50 Hz = bin 8
BIN_HZ = FS_HZ / WINDOW

# İzlenen harmonikler (taban * k).  Rulman/harmonik arızaları yüksek harmoniklerde belirir.
HARMONICS = [1, 2, 3, 4, 5, 7]   # 50,100,150,200,250,350 Hz

# Özellik vektörü düzeni (FIRMWARE İLE AYNI SIRADA OLMALI):
#   [0] rms            - efektif akım (genlik/aşırı yük)
#   [1] crest          - tepe / rms (sıçrama/darbe arızaları)
#   [2..7] h1..h7 oranı - her harmonik genliğinin toplam AC enerjisine oranı
FEATURE_NAMES = ["rms", "crest"] + [f"h{k}" for k in HARMONICS]
FEATURE_DIM = len(FEATURE_NAMES)   # = 8
