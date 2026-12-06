#include "display.h"

#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>

namespace display {

static constexpr int kW = 128;
static constexpr int kH = 64;
static Adafruit_SSD1306 oled(kW, kH, &Wire, -1);
static bool ok = false;

void begin() {
  Wire.begin(21, 22);                 // ESP32 I2C: SDA=21, SCL=22
  ok = oled.begin(SSD1306_SWITCHCAPVCC, 0x3C);
  if (ok) {
    oled.clearDisplay();
    oled.setTextColor(SSD1306_WHITE);
    oled.setTextSize(1);
    oled.setCursor(0, 0);
    oled.println("Edge AI PdM");
    oled.println("baslatiliyor...");
    oled.display();
  }
}

void show(bool ready, bool anomaly, float score, float threshold, float rms) {
  if (!ok) return;
  oled.clearDisplay();
  oled.setTextColor(SSD1306_WHITE);

  if (!ready) {
    oled.setTextSize(1);
    oled.setCursor(0, 0);
    oled.println("MODEL YOK");
    oled.println();
    oled.println("ml/ pipeline'i");
    oled.println("calistir -> model.h");
    oled.display();
    return;
  }

  // baslik
  oled.setTextSize(2);
  oled.setCursor(0, 0);
  oled.println(anomaly ? "ANOMALI!" : "NORMAL");

  // skor / esik / rms
  oled.setTextSize(1);
  oled.setCursor(0, 24);
  oled.printf("skor : %.3f\n", score);
  oled.printf("esik : %.3f\n", threshold);
  oled.printf("Irms : %.2f A\n", rms);

  // skor cubugu (esik = orta referans)
  int barW = (int)(kW * (score / (threshold * 2.0f)));
  if (barW < 0) barW = 0;
  if (barW > kW) barW = kW;
  oled.drawRect(0, kH - 8, kW, 8, SSD1306_WHITE);
  oled.fillRect(0, kH - 8, barW, 8, SSD1306_WHITE);
  // esik isareti
  oled.drawFastVLine(kW / 2, kH - 10, 10, SSD1306_WHITE);

  oled.display();
}

}  // namespace display
