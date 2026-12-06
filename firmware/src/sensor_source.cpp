#include "sensor_source.h"

namespace sensor {

// ACS712-benzeri analog akim sensoru kalibrasyonu:
//   Vout = Vzero + sensitivity * I   ->  I = (Vadc - Vzero) / sensitivity
// Wokwi'de custom chip ayni elektriksel araliga (0..3.3V) olceklenmis sinyal verir,
// boylece ayni donusum hem sim hem gercek icin gecerlidir.
static constexpr float kVref       = 3.3f;     // ADC referans (V)
static constexpr int   kAdcMax     = 4095;     // 12-bit ADC
static constexpr float kVzero      = 1.65f;    // 0 A'da cikis (orta nokta)
static constexpr float kSensitivity = 0.100f;  // V/A (ACS712-20A: 0.100)

void begin() {
  analogReadResolution(12);
#if !defined(USE_SIM)
  // gercek donanimda tam olcek icin zayiflatma
  analogSetPinAttenuation(kCurrentPin, ADC_11db);
#endif
  pinMode(kCurrentPin, INPUT);
}

float readSample() {
  int raw = analogRead(kCurrentPin);
  float v = (raw * kVref) / kAdcMax;
  return (v - kVzero) / kSensitivity;   // Amper
}

}  // namespace sensor
