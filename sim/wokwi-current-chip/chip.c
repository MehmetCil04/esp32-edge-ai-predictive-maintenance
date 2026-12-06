// ============================================================================
//  Wokwi custom chip: current-source
// ----------------------------------------------------------------------------
//  Sentetik 50 Hz motor akimi uretir ve ACS712 benzeri analog gerilim olarak
//  OUT pininden verir:   V = VZERO + SENS * I   (firmware sensor_source.cpp ile ayni)
//
//  FAULT pini HIGH iken ariza imzalari enjekte edilir:
//    - rulman asinmasi : 3./5./7. harmonik artisi
//    - dengesizlik     : 2. harmonik
//    - darbe (spike)    : periyodik tepe -> crest factor artisi
//
//  Onceki projedeki wokwi-pzem-004t WASM custom chip ile ayni derleme akisi:
//    WASI SDK clang ile wasm32 hedefli derlenir (bkz. README / Makefile).
// ============================================================================
#include "wokwi-api.h"
#include <stdlib.h>
#include <math.h>

#define UPDATE_HZ 12800       // ESP32'nin 1600 Hz ornekleme hizinin 8 kati (puruzsuz dalga)
#define MAINS_HZ  50.0
#define VZERO     1.65        // 0 A cikis gerilimi (orta nokta)
#define SENS      0.100       // V/A  (ACS712-20A)
#define AMP       5.0         // nominal yuk akimi genligi (A)

typedef struct {
  pin_t    out;
  pin_t    fault;
  uint32_t t;                 // ornek sayaci
} chip_state_t;

static void on_timer(void *user_data) {
  chip_state_t *chip = (chip_state_t *)user_data;
  double ts = (double)chip->t / UPDATE_HZ;
  double w  = 2.0 * M_PI * MAINS_HZ * ts;

  double cur = AMP * sin(w);
  cur += 0.03 * AMP * sin(3.0 * w);          // saglikli kucuk 3. harmonik

  if (pin_read(chip->fault)) {
    cur += 0.18 * AMP * sin(3.0 * w);        // rulman
    cur += 0.15 * AMP * sin(5.0 * w);
    cur += 0.12 * AMP * sin(7.0 * w);
    cur += 0.25 * AMP * sin(2.0 * w);        // dengesizlik
    if ((chip->t % 2000) < 3) cur += 3.0 * AMP;   // periyodik darbe
  }

  double v = VZERO + SENS * cur;
  if (v < 0.0) v = 0.0;
  if (v > 3.3) v = 3.3;
  pin_dac_write(chip->out, v);
  chip->t++;
}

void chip_init(void) {
  chip_state_t *chip = (chip_state_t *)malloc(sizeof(chip_state_t));
  chip->out   = pin_init("OUT", ANALOG);
  chip->fault = pin_init("FAULT", INPUT_PULLDOWN);
  chip->t     = 0;

  const timer_config_t cfg = {
      .callback  = on_timer,
      .user_data = chip,
  };
  timer_t timer = timer_init(&cfg);
  timer_start(timer, 1000000 / UPDATE_HZ, true);
}
