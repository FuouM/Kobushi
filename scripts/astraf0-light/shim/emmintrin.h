#pragma once
// The SSE2 intrinsics that the package's baseline kernels use, in WebAssembly SIMD.
#include <cstdint>
#include <wasm_simd128.h>

typedef float __m128 __attribute__((vector_size(16)));
typedef long long __m128i __attribute__((vector_size(16)));
#define AF_SSE static inline __attribute__((always_inline))

AF_SSE v128_t af_v(__m128 a) { return (v128_t)a; }
AF_SSE v128_t af_v(__m128i a) { return (v128_t)a; }

AF_SSE __m128 _mm_setzero_ps() { return __m128{}; }
AF_SSE __m128 _mm_set1_ps(float x) { return __m128{x, x, x, x}; }
AF_SSE __m128 _mm_setr_ps(float a, float b, float c, float d) { return __m128{a, b, c, d}; }
AF_SSE __m128 _mm_loadu_ps(const float *p) { return (__m128)wasm_v128_load(p); }
AF_SSE void _mm_storeu_ps(float *p, __m128 a) { wasm_v128_store(p, af_v(a)); }
AF_SSE float _mm_cvtss_f32(__m128 a) { return a[0]; }
AF_SSE __m128 _mm_add_ps(__m128 a, __m128 b) { return a + b; }
AF_SSE __m128 _mm_sub_ps(__m128 a, __m128 b) { return a - b; }
AF_SSE __m128 _mm_mul_ps(__m128 a, __m128 b) { return a * b; }
AF_SSE __m128 _mm_div_ps(__m128 a, __m128 b) { return a / b; }
AF_SSE __m128 _mm_max_ps(__m128 a, __m128 b) { return (__m128)wasm_f32x4_pmax(af_v(b), af_v(a)); }
AF_SSE __m128 _mm_min_ps(__m128 a, __m128 b) { return (__m128)wasm_f32x4_pmin(af_v(b), af_v(a)); }
AF_SSE __m128 _mm_cmpeq_ps(__m128 a, __m128 b) { return (__m128)wasm_f32x4_eq(af_v(a), af_v(b)); }
AF_SSE int _mm_movemask_ps(__m128 a) { return int(wasm_i32x4_bitmask(af_v(a))); }
AF_SSE __m128 _mm_movehl_ps(__m128 a, __m128 b) { return __m128{b[2], b[3], a[2], a[3]}; }
#define _mm_shuffle_ps(a, b, i)                                                                    \
    ((__m128)wasm_i32x4_shuffle(af_v(a), af_v(b), (i) & 3, (i) >> 2 & 3, 4 + ((i) >> 4 & 3),       \
                                4 + ((i) >> 6 & 3)))
#define _MM_TRANSPOSE4_PS(r0, r1, r2, r3)                                                          \
    do {                                                                                           \
        __m128 t0 = _mm_shuffle_ps(r0, r1, 0x44), t1 = _mm_shuffle_ps(r0, r1, 0xee);               \
        __m128 t2 = _mm_shuffle_ps(r2, r3, 0x44), t3 = _mm_shuffle_ps(r2, r3, 0xee);               \
        r0 = _mm_shuffle_ps(t0, t2, 0x88);                                                         \
        r1 = _mm_shuffle_ps(t0, t2, 0xdd);                                                         \
        r2 = _mm_shuffle_ps(t1, t3, 0x88);                                                         \
        r3 = _mm_shuffle_ps(t1, t3, 0xdd);                                                         \
    } while (0)

AF_SSE __m128i _mm_setzero_si128() { return __m128i{}; }
AF_SSE __m128i _mm_set1_epi16(short x) { return (__m128i)wasm_i16x8_splat(x); }
AF_SSE __m128i _mm_set1_epi32(int x) { return (__m128i)wasm_i32x4_splat(x); }
AF_SSE __m128i _mm_load_si128(const __m128i *p) { return (__m128i)wasm_v128_load(p); }
AF_SSE __m128i _mm_loadu_si128(const __m128i *p) { return (__m128i)wasm_v128_load(p); }
AF_SSE void _mm_store_si128(__m128i *p, __m128i a) { wasm_v128_store(p, af_v(a)); }
AF_SSE int _mm_cvtsi128_si32(__m128i a) { return wasm_i32x4_extract_lane(af_v(a), 0); }
AF_SSE __m128i _mm_add_epi32(__m128i a, __m128i b) { return (__m128i)wasm_i32x4_add(af_v(a), af_v(b)); }
AF_SSE __m128i _mm_sub_epi32(__m128i a, __m128i b) { return (__m128i)wasm_i32x4_sub(af_v(a), af_v(b)); }
AF_SSE __m128i _mm_sub_epi16(__m128i a, __m128i b) { return (__m128i)wasm_i16x8_sub(af_v(a), af_v(b)); }
AF_SSE __m128i _mm_max_epi16(__m128i a, __m128i b) { return (__m128i)wasm_i16x8_max(af_v(a), af_v(b)); }
AF_SSE __m128i _mm_madd_epi16(__m128i a, __m128i b) { return (__m128i)wasm_i32x4_dot_i16x8(af_v(a), af_v(b)); }
AF_SSE __m128i _mm_and_si128(__m128i a, __m128i b) { return a & b; }
AF_SSE __m128i _mm_or_si128(__m128i a, __m128i b) { return a | b; }
AF_SSE __m128i _mm_xor_si128(__m128i a, __m128i b) { return a ^ b; }
AF_SSE __m128i _mm_cmpeq_epi8(__m128i a, __m128i b) { return (__m128i)wasm_i8x16_eq(af_v(a), af_v(b)); }
AF_SSE int _mm_movemask_epi8(__m128i a) { return int(wasm_i8x16_bitmask(af_v(a))); }
AF_SSE __m128i _mm_slli_epi16(__m128i a, int n) { return (__m128i)wasm_i16x8_shl(af_v(a), n); }
AF_SSE __m128i _mm_srli_epi16(__m128i a, int n) { return (__m128i)wasm_u16x8_shr(af_v(a), n); }
AF_SSE __m128i _mm_srai_epi16(__m128i a, int n) { return (__m128i)wasm_i16x8_shr(af_v(a), n); }
AF_SSE __m128i _mm_slli_epi32(__m128i a, int n) { return (__m128i)wasm_i32x4_shl(af_v(a), n); }
AF_SSE __m128i _mm_srai_epi32(__m128i a, int n) { return (__m128i)wasm_i32x4_shr(af_v(a), n); }
AF_SSE __m128i _mm_srli_epi32(__m128i a, int n) { return (__m128i)wasm_u32x4_shr(af_v(a), n); }
AF_SSE __m128i _mm_packs_epi32(__m128i a, __m128i b) { return (__m128i)wasm_i16x8_narrow_i32x4(af_v(a), af_v(b)); }
AF_SSE __m128i _mm_castps_si128(__m128 a) { return (__m128i)a; }
AF_SSE __m128 _mm_castsi128_ps(__m128i a) { return (__m128)a; }
AF_SSE __m128 _mm_cvtepi32_ps(__m128i a) { return (__m128)wasm_f32x4_convert_i32x4(af_v(a)); }
AF_SSE __m128i _mm_cvttps_epi32(__m128 a) { return (__m128i)wasm_i32x4_trunc_sat_f32x4(af_v(a)); }
AF_SSE __m128i _mm_cvtps_epi32(__m128 a) { return (__m128i)wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(af_v(a))); }
#define _mm_shuffle_epi32(a, i)                                                                    \
    ((__m128i)wasm_i32x4_shuffle(af_v(a), af_v(a), (i) & 3, (i) >> 2 & 3, (i) >> 4 & 3, (i) >> 6 & 3))
#define _mm_shufflelo_epi16(a, i)                                                                  \
    ((__m128i)wasm_i16x8_shuffle(af_v(a), af_v(a), (i) & 3, (i) >> 2 & 3, (i) >> 4 & 3,            \
                                 (i) >> 6 & 3, 4, 5, 6, 7))
#define _mm_shufflehi_epi16(a, i)                                                                  \
    ((__m128i)wasm_i16x8_shuffle(af_v(a), af_v(a), 0, 1, 2, 3, 4 + ((i) & 3), 4 + ((i) >> 2 & 3),  \
                                 4 + ((i) >> 4 & 3), 4 + ((i) >> 6 & 3)))
#define _mm_srli_si128(a, n)                                                                       \
    ((__m128i)wasm_i8x16_shuffle(af_v(a), wasm_i32x4_const_splat(0), n, n + 1, n + 2, n + 3,       \
                                 n + 4, n + 5, n + 6, n + 7, n + 8, n + 9, n + 10, n + 11, n + 12, \
                                 n + 13, n + 14, n + 15))

// WebAssembly has no flush-to-zero mode.
AF_SSE unsigned _mm_getcsr() { return 0; }
AF_SSE void _mm_setcsr(unsigned) {}
#undef AF_SSE
