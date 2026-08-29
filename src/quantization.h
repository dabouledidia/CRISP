#ifndef QUANTIZATION_H
#define QUANTIZATION_H

#include <vector>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <immintrin.h>


inline int get_binary_block_size(int dim) {
    return (dim + 63) / 64;
}

inline void quantize_vector(const float* vec, int dim, uint64_t* code) {
    int blocks = get_binary_block_size(dim);
    memset(code, 0, blocks * sizeof(uint64_t));
    
    for (int i = 0; i < dim; i++) {
        if (vec[i] > 0) {
            int block_idx = i / 64;
            int bit_idx = i % 64;
            code[block_idx] |= (1ULL << bit_idx);
        }
    }
}


// Returns number of uint64_t blocks used per vector, padded to 512-bit (8-block) boundary for AVX-512
inline int get_aligned_bq_blocks(int dim) {
    int blocks = (dim + 63) / 64;
    return (blocks + 7) / 8 * 8; // Round up to multiple of 8
}

inline int hamming_distance(const uint64_t* code1, const uint64_t* code2, int blocks) {
    int dist = 0;
    int i = 0;
    for (; i < blocks; i += 8) {
        int remaining = blocks - i;
        __mmask8 mask = (remaining >= 8) ? 0xFF : (1 << remaining) - 1;
        __m512i v1 = _mm512_maskz_loadu_epi64(mask, (const void*)(code1 + i));
        __m512i v2 = _mm512_maskz_loadu_epi64(mask, (const void*)(code2 + i));
        __m512i v_xor = _mm512_xor_si512(v1, v2);
        dist += _mm512_reduce_add_epi64(_mm512_popcnt_epi64(v_xor));
    }
    return dist;
}

inline int hamming_distance_fast(const uint64_t* code1, const uint64_t* code2, int blocks) {
    int dist = 0;
    for (int i = 0; i < blocks; i += 8) {
        __m512i v1 = _mm512_loadu_si512((const void*)(code1 + i));
        __m512i v2 = _mm512_loadu_si512((const void*)(code2 + i));
        __m512i v_xor = _mm512_xor_si512(v1, v2);
        dist += _mm512_reduce_add_epi64(_mm512_popcnt_epi64(v_xor));
    }
    return dist;
}

#endif
