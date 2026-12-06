#include "features.h"

#include <math.h>

namespace features {

// Hann penceresi ve harmonik cos/sin cekirdekleri - ilk cagrida hesaplanir.
static float hann[WINDOW];
static float cosK[NUM_HARMONICS][WINDOW];
static float sinK[NUM_HARMONICS][WINDOW];
static bool  inited = false;

static void initTables() {
  for (int n = 0; n < WINDOW; ++n) {
    // numpy.hanning ile ayni: 0.5 - 0.5*cos(2*pi*n/(N-1))
    hann[n] = 0.5f - 0.5f * cosf(2.0f * (float)M_PI * n / (WINDOW - 1));
  }
  for (int h = 0; h < NUM_HARMONICS; ++h) {
    float f = kHarmonics[h] * MAINS_HZ;
    for (int n = 0; n < WINDOW; ++n) {
      float ph = 2.0f * (float)M_PI * f * n / FS_HZ;
      cosK[h][n] = cosf(ph);
      sinK[h][n] = sinf(ph);
    }
  }
  inited = true;
}

void extract(const float* raw, float* out) {
  if (!inited) initTables();

  // DC bileseni
  float mean = 0.0f;
  for (int n = 0; n < WINDOW; ++n) mean += raw[n];
  mean /= WINDOW;

  // rms + tepe (AC uzerinden)
  float sumSq = 0.0f, peak = 0.0f;
  for (int n = 0; n < WINDOW; ++n) {
    float ac = raw[n] - mean;
    sumSq += ac * ac;
    float a = fabsf(ac);
    if (a > peak) peak = a;
  }
  float rms = sqrtf(sumSq / WINDOW) + 1e-9f;
  float crest = peak / rms;

  // harmonik tek-bin DFT (Hann pencereli)
  float mags[NUM_HARMONICS];
  float magSum = 1e-9f;
  for (int h = 0; h < NUM_HARMONICS; ++h) {
    float re = 0.0f, im = 0.0f;
    for (int n = 0; n < WINDOW; ++n) {
      float w = (raw[n] - mean) * hann[n];
      re += w * cosK[h][n];
      im += w * sinK[h][n];
    }
    mags[h] = sqrtf(re * re + im * im);
    magSum += mags[h];
  }

  out[0] = rms;
  out[1] = crest;
  for (int h = 0; h < NUM_HARMONICS; ++h) {
    out[2 + h] = mags[h] / magSum;
  }
}

}  // namespace features
