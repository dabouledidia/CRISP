#pragma once
#include "immintrin.h"
#include <stddef.h>
#include <stdint.h>

float euclidean_distance(float * t, float * s, int size);

namespace faiss {


float fvec_L2sqr_avx512_early_exit(
        const float* x,
        const float* y,
        size_t d,
        float limit);

float fvec_L2sqr_avx512_adsampling(
        const float* x,
        const float* y,
        size_t d,
        float limit,
        const float* ratios,
        size_t check_step);

void fvec_L2sqr_batch_avx512(
        const float* query,
        const float* centroids,
        size_t num_centroids,
        size_t d,
        float* results);

} // namespace faiss