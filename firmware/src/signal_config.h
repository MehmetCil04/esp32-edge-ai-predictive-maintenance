// Sinyal / ozellik cikarimi sabitleri.
// DIKKAT: bu degerler ml/signal_config.py ile BIREBIR ayni olmali.
#pragma once

#define FS_HZ        1600     // ornekleme frekansi (Hz)
#define WINDOW       256      // pencere basina ham ornek
#define MAINS_HZ     50.0f    // sebeke taban frekansi
#define SAMPLE_US    (1000000UL / FS_HZ)   // ornekler arasi periyot (us) = 625

// Izlenen harmonikler (taban * k) - ml/signal_config.py HARMONICS ile ayni
static const int kHarmonics[] = {1, 2, 3, 4, 5, 7};
#define NUM_HARMONICS 6

// Ozellik vektoru: [rms, crest, h1, h2, h3, h4, h5, h7]
// FEATURE_DIM model_params.h icinde tanimli (= 2 + NUM_HARMONICS = 8)
