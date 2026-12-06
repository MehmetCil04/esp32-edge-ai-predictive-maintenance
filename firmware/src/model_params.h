// OTOMATIK URETILDI - quantize_export.py
#pragma once

#define FEATURE_DIM 8
#define ANOMALY_THRESHOLD 1.39685524f

// z-score standartlastirma (firmware features.cpp ile ayni sira)
const float kFeatMean[FEATURE_DIM] = { 3.53470039f, 1.42418683f, 0.96056658f, 0.00262395f, 0.02892754f, 0.00263455f, 0.00263827f, 0.00260882f };
const float kFeatStd[FEATURE_DIM]  = { 0.40461263f, 0.01388354f, 0.00330165f, 0.00134126f, 0.00204725f, 0.00134847f, 0.00136272f, 0.00136681f };
