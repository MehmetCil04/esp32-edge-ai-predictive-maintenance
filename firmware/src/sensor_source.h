// Akim kaynagi soyutlamasi.
// Tek kod yolu hem SIM (Wokwi custom chip -> ADC) hem gercek donanim
// (ACS712 / PZEM analog cikis -> ADC) icin calisir. Fark sadece kalibrasyon.
#pragma once

#include <Arduino.h>

namespace sensor {
// ADC pini (Wokwi diagram.json ve gercek baglanti ile ayni olmali)
constexpr int kCurrentPin = 34;   // ESP32 ADC1_CH6

void begin();

// Tek bir akim ornegi dondurur (Amper). ADC sayimi -> Amper donusumu burada.
float readSample();
}  // namespace sensor
