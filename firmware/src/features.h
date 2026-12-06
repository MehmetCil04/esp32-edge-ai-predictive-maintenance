// Ham akim penceresinden ozellik vektoru cikarimi.
// ml/features.py ile birebir ayni aritmetik (Hann pencereli tek-bin DFT).
#pragma once

#include "model_params.h"   // FEATURE_DIM
#include "signal_config.h"  // WINDOW

namespace features {

// raw: WINDOW uzunlugunda ham akim ornekleri (A)
// out: FEATURE_DIM uzunlugunda ozellik vektoru [rms, crest, h1..h7]
void extract(const float* raw, float* out);

}  // namespace features
