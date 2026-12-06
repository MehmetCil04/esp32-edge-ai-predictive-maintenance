#include "inference.h"

#include <Arduino.h>
#include <math.h>

#include "model.h"

#ifndef MODEL_IS_PLACEHOLDER
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"
#endif

namespace inference {

static bool g_ready = false;

#ifndef MODEL_IS_PLACEHOLDER

// Autoencoder yalnizca tam-bagli (Dense=FullyConnected) katmanlardan olusur.
// Tensor arena: kucuk model icin 8 KB fazlasiyla yeterli.
constexpr int kArenaSize = 8 * 1024;
static uint8_t g_arena[kArenaSize];

static const tflite::Model*    g_tfl_model = nullptr;
static tflite::MicroInterpreter* g_interpreter = nullptr;
static TfLiteTensor* g_input = nullptr;
static TfLiteTensor* g_output = nullptr;

bool begin() {
  g_tfl_model = tflite::GetModel(g_model);
  if (g_tfl_model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.printf("[inference] model surum uyumsuz: %lu\n",
                  (unsigned long)g_tfl_model->version());
    return false;
  }

  // Autoencoder icin gereken operatorler (FullyConnected + RELU)
  static tflite::MicroMutableOpResolver<3> resolver;
  resolver.AddFullyConnected();
  resolver.AddRelu();
  resolver.AddQuantize();   // int8 G/C donusumleri icin

  static tflite::MicroInterpreter interp(g_tfl_model, resolver,
                                         g_arena, kArenaSize,
                                         nullptr);
  g_interpreter = &interp;

  if (g_interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("[inference] AllocateTensors basarisiz (arena yetersiz?)");
    return false;
  }
  g_input = g_interpreter->input(0);
  g_output = g_interpreter->output(0);
  g_ready = true;
  Serial.printf("[inference] hazir. arena kullanimi: %u bayt\n",
                (unsigned)g_interpreter->arena_used_bytes());
  return true;
}

float reconstructionError(const float* feat) {
  if (!g_ready) return -1.0f;

  // 1) z-score standartlastir
  float zin[FEATURE_DIM];
  for (int i = 0; i < FEATURE_DIM; ++i) {
    zin[i] = (feat[i] - kFeatMean[i]) / kFeatStd[i];
  }

  // 2) int8 quantize -> giris tensoru
  const float in_scale = g_input->params.scale;
  const int   in_zp    = g_input->params.zero_point;
  for (int i = 0; i < FEATURE_DIM; ++i) {
    int q = (int)lroundf(zin[i] / in_scale) + in_zp;
    if (q < -128) q = -128;
    if (q > 127) q = 127;
    g_input->data.int8[i] = (int8_t)q;
  }

  // 3) calistir
  if (g_interpreter->Invoke() != kTfLiteOk) return -1.0f;

  // 4) cikis dequantize + MSE (standart uzayda)
  const float out_scale = g_output->params.scale;
  const int   out_zp    = g_output->params.zero_point;
  float mse = 0.0f;
  for (int i = 0; i < FEATURE_DIM; ++i) {
    float rec = (g_output->data.int8[i] - out_zp) * out_scale;
    float d = rec - zin[i];
    mse += d * d;
  }
  return mse / FEATURE_DIM;
}

#else  // ---- MODEL_IS_PLACEHOLDER: gercek model henuz uretilmedi ----

bool begin() {
  Serial.println("[inference] PLACEHOLDER model - cikarim devre disi.");
  Serial.println("[inference] ml/ pipeline'ini calistirip model.h uretin.");
  g_ready = false;
  return false;
}

float reconstructionError(const float* /*feat*/) { return -1.0f; }

#endif

bool modelReady() { return g_ready; }

}  // namespace inference
