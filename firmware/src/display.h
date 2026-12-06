// SSD1306 OLED durum ekrani.
#pragma once

namespace display {
void begin();

// Anomali durumu + skor + esigi gosterir.
//   ready=false ise "MODEL YOK" ekrani basar.
void show(bool ready, bool anomaly, float score, float threshold, float rms);
}  // namespace display
