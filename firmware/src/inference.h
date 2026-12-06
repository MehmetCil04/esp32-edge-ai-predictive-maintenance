// TensorFlow Lite Micro ile autoencoder cikarimi + anomali skoru.
#pragma once

#include "model_params.h"  // FEATURE_DIM, ANOMALY_THRESHOLD

namespace inference {

// Modeli yukler ve interpreter'i hazirlar. true = hazir.
bool begin();

// feat: FEATURE_DIM ham ozellik (features::extract ciktisi).
// Donus: standartlastirilmis uzaydaki rekonstruksiyon hatasi (MSE).
//        Model yoksa (placeholder) -1.0 doner.
float reconstructionError(const float* feat);

// Skor anomali esigini astiysa true.
inline bool isAnomaly(float score) {
  return score >= 0.0f && score > ANOMALY_THRESHOLD;
}

// Model gercekten yuklendi mi (placeholder degil mi)?
bool modelReady();

}  // namespace inference
