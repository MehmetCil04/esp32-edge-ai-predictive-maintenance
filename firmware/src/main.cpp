// ============================================================================
//  ESP32 Edge AI Kestirimci Bakim - Motor Akim Anomali Tespiti (TinyML)
// ----------------------------------------------------------------------------
//  Akis: akim ornekle (FS_HZ) -> WINDOW pencere -> ozellik cikar ->
//        autoencoder (TFLM) -> rekonstruksiyon hatasi -> esik -> NORMAL/ANOMALI
//
//  Build env'leri (platformio.ini):
//    esp32_sim     : Wokwi / simulasyon (varsayilan)
//    esp32_real    : gercek donanim (ACS712 / PZEM analog)
//    esp32_rawdump : ham ornekleri seri porta basar (collect_data.py icin)
// ============================================================================
#include <Arduino.h>

#include "signal_config.h"
#include "model_params.h"
#include "sensor_source.h"
#include "features.h"
#include "inference.h"
#include "display.h"

static float g_window[WINDOW];
static int   g_idx = 0;
static uint32_t g_lastSample = 0;

#ifndef ANOMALY_LED
#define ANOMALY_LED 2
#endif

void setup() {
  Serial.begin(115200);
  delay(200);
  Serial.println("\n=== Edge AI PdM (ESP32 / TFLM) ===");

  pinMode(ANOMALY_LED, OUTPUT);
  digitalWrite(ANOMALY_LED, LOW);

  sensor::begin();
  display::begin();
  inference::begin();   // placeholder ise modelReady()=false kalir

#if defined(RAW_DUMP)
  Serial.println("# RAW_DUMP modu: her satir bir akim ornegi (A)");
#endif
}

static void processWindow() {
#if defined(RAW_DUMP)
  // ham ornekleri bas (collect_data.py WINDOW'luk pencerelere boler)
  for (int i = 0; i < WINDOW; ++i) Serial.println(g_window[i], 5);
  return;
#endif

  float feat[FEATURE_DIM];
  features::extract(g_window, feat);

  float score = inference::reconstructionError(feat);
  bool ready = inference::modelReady();
  bool anomaly = inference::isAnomaly(score);

  digitalWrite(ANOMALY_LED, anomaly ? HIGH : LOW);
  display::show(ready, anomaly, score, ANOMALY_THRESHOLD, feat[0]);

  if (ready) {
    Serial.printf("%s | skor=%.4f esik=%.4f | Irms=%.2fA crest=%.2f\n",
                  anomaly ? "ANOMALI" : "NORMAL",
                  score, ANOMALY_THRESHOLD, feat[0], feat[1]);
  } else {
    Serial.println("MODEL YOK - ml/ pipeline'ini calistirip model.h uretin.");
  }
}

void loop() {
  uint32_t now = micros();
  if ((uint32_t)(now - g_lastSample) >= SAMPLE_US) {
    g_lastSample = now;
    g_window[g_idx++] = sensor::readSample();
    if (g_idx >= WINDOW) {
      g_idx = 0;
      processWindow();
    }
  }
}
