#include "distance_ops.h"

#include <cstdio>
#include <cassert>
#include <immintrin.h>
#include <string>

float euclidean_distance(float * t, float * s, int size) {
    float distance = 0;
    while (size > 0) {
        size--;
        distance += (t[size] - s[size]) * (t[size] - s[size]);
    }  
    return distance;
}

namespace faiss {

// reads 0 <= d < 4 floats as __m128
static inline __m128 masked_read (int d, const float *x) {
    assert (0 <= d && d < 4);
    __attribute__((__aligned__(16))) float buf[4] = {0, 0, 0, 0};
    switch (d) {
        case 3:
            buf[2] = x[2];
        case 2:
            buf[1] = x[1];
        case 1:
            buf[0] = x[0];
    }
    return _mm_load_ps(buf);
}

float
fvec_L2sqr_avx512_early_exit(const float* x, const float* y, size_t d, float limit) {
    __m512 msum0 = _mm512_setzero_ps();
    size_t processed_d = 0;

    while (d >= 16) {
        __m512 mx = _mm512_loadu_ps (x); x += 16;
        __m512 my = _mm512_loadu_ps (y); y += 16;
        const __m512 a_m_b1 = mx - my;
        msum0 += a_m_b1 * a_m_b1;
        d -= 16;
        processed_d += 16;

        // Early Exit Check every 64 dimensions
        if (processed_d >= 64) {
            float current_sum = _mm512_reduce_add_ps(msum0);
            if (current_sum > limit) {
                return current_sum; 
            }
            processed_d = 0; 
        }
    }

    __m256 msum1 = _mm512_extractf32x8_ps(msum0, 1);
    msum1 +=       _mm512_extractf32x8_ps(msum0, 0);

    if (d >= 8) {
        __m256 mx = _mm256_loadu_ps (x); x += 8;
        __m256 my = _mm256_loadu_ps (y); y += 8;
        const __m256 a_m_b1 = mx - my;
        msum1 += a_m_b1 * a_m_b1;
        d -= 8;
    }

    __m128 msum2 = _mm256_extractf128_ps(msum1, 1);
    msum2 +=       _mm256_extractf128_ps(msum1, 0);

    if (d >= 4) {
        __m128 mx = _mm_loadu_ps (x); x += 4;
        __m128 my = _mm_loadu_ps (y); y += 4;
        const __m128 a_m_b1 = mx - my;
        msum2 += a_m_b1 * a_m_b1;
        d -= 4;
    }

    if (d > 0) {
        __m128 mx = masked_read (d, x);
        __m128 my = masked_read (d, y);
        __m128 a_m_b1 = mx - my;
        msum2 += a_m_b1 * a_m_b1;
    }

    msum2 = _mm_hadd_ps (msum2, msum2);
    msum2 = _mm_hadd_ps (msum2, msum2);
    return  _mm_cvtss_f32 (msum2);
}

// ADSampling Implementation
float
fvec_L2sqr_avx512_adsampling(const float* x, const float* y, size_t d, float limit, const float* ratios, size_t check_step) {
    __m512 msum0 = _mm512_setzero_ps();
    size_t processed_d = 0;
    size_t check_idx = 0;

    while (d >= 16) {
        __m512 mx = _mm512_loadu_ps (x); x += 16;
        __m512 my = _mm512_loadu_ps (y); y += 16;
        const __m512 a_m_b1 = mx - my;
        msum0 += a_m_b1 * a_m_b1;
        d -= 16;
        processed_d += 16;

        // Dynamic Early Exit Check
        if (processed_d % check_step == 0) {
            float current_sum = _mm512_reduce_add_ps(msum0);
            
            // ADSampling check
            if (current_sum > limit * ratios[check_idx]) {
                return limit + 1.0f; 
            }
            check_idx++;
        }
    }

    __m256 msum1 = _mm512_extractf32x8_ps(msum0, 1);
    msum1 +=       _mm512_extractf32x8_ps(msum0, 0);

    if (d >= 8) {
        __m256 mx = _mm256_loadu_ps (x); x += 8;
        __m256 my = _mm256_loadu_ps (y); y += 8;
        const __m256 a_m_b1 = mx - my;
        msum1 += a_m_b1 * a_m_b1;
        d -= 8;
    }

    __m128 msum2 = _mm256_extractf128_ps(msum1, 1);
    msum2 +=       _mm256_extractf128_ps(msum1, 0);

    if (d >= 4) {
        __m128 mx = _mm_loadu_ps (x); x += 4;
        __m128 my = _mm_loadu_ps (y); y += 4;
        const __m128 a_m_b1 = mx - my;
        msum2 += a_m_b1 * a_m_b1;
        d -= 4;
    }

    if (d > 0) {
        __m128 mx = masked_read (d, x);
        __m128 my = masked_read (d, y);
        __m128 a_m_b1 = mx - my;
        msum2 += a_m_b1 * a_m_b1;
    }

    msum2 = _mm_hadd_ps (msum2, msum2);
    msum2 = _mm_hadd_ps (msum2, msum2);
    return  _mm_cvtss_f32 (msum2);
}

// Batch Distance Computation
void
fvec_L2sqr_batch_avx512(const float* query, const float* centroids, size_t num_centroids, size_t d, float* results) {
    for (size_t c = 0; c < num_centroids; c++) {
        const float* centroid = centroids + c * d;
        __m512 msum0 = _mm512_setzero_ps();

        size_t dim = d;
        const float* x = query;
        const float* y = centroid;

        while (dim >= 16) {
            __m512 mx = _mm512_loadu_ps(x); x += 16;
            __m512 my = _mm512_loadu_ps(y); y += 16;
            const __m512 a_m_b1 = mx - my;
            msum0 += a_m_b1 * a_m_b1;
            dim -= 16;
        }

        __m256 msum1 = _mm512_extractf32x8_ps(msum0, 1);
        msum1 += _mm512_extractf32x8_ps(msum0, 0);

        if (dim >= 8) {
            __m256 mx = _mm256_loadu_ps(x); x += 8;
            __m256 my = _mm256_loadu_ps(y); y += 8;
            const __m256 a_m_b1 = mx - my;
            msum1 += a_m_b1 * a_m_b1;
            dim -= 8;
        }

        __m128 msum2 = _mm256_extractf128_ps(msum1, 1);
        msum2 += _mm256_extractf128_ps(msum1, 0);

        if (dim >= 4) {
            __m128 mx = _mm_loadu_ps(x); x += 4;
            __m128 my = _mm_loadu_ps(y); y += 4;
            const __m128 a_m_b1 = mx - my;
            msum2 += a_m_b1 * a_m_b1;
            dim -= 4;
        }

        if (dim > 0) {
            __m128 mx = masked_read(dim, x);
            __m128 my = masked_read(dim, y);
            __m128 a_m_b1 = mx - my;
            msum2 += a_m_b1 * a_m_b1;
        }

        msum2 = _mm_hadd_ps(msum2, msum2);
        msum2 = _mm_hadd_ps(msum2, msum2);
        results[c] = _mm_cvtss_f32(msum2);
    }
}

} // namespace faiss
