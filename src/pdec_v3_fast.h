#pragma once
// =============================================================================
// Ultra-fast single-thread AVX2/FMA CPU evaluator for PDEC1 v3 checkpoints
// (Conservative Chiral S^2-LLG PDE + Autonomous C2 x sigma-Equivariant
//  Pure-Cubic / Linear-SE Catcher — ZERO transcendental MLP/SE gates,
//  JOINT S* + X* warm-start!).
//
// Reads weights via `pdec3::Model` from `../hybrid/v3/pdec_v3_ref.h` (read-only)
// and implements `hexm::IEvaluator` with exact joint parent-to-child warm start
// (`MapStateToOpponentFrame` + `EvalWarm` matching `pdec3::WarmChild` + `EvalWarm`
// up to FP32 FMA rounding ~1e-5).
//
// Zero heap allocations per Eval()/EvalWarm(); one instance per search thread.
// Supports arbitrary square board sizes (11x11, 9x9, ...), both tied_cubic=0/1,
// and both se_r > 0 and se_r == 0.
// =============================================================================
#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "pdec_v3_ref.h"
#include "pdec_v4_loader.h"
#include "eval_api.h"

namespace pdec3fast {

static inline float* Alloc64(size_t n_floats) {
  const size_t bytes = ((std::max<size_t>(1, n_floats) * sizeof(float) + 63u) & ~size_t(63u));
  void* p = std::aligned_alloc(64, bytes);
  if (!p) throw std::bad_alloc();
  std::memset(p, 0, bytes);
  return static_cast<float*>(p);
}

static constexpr float kLog2E = 1.44269504088896340736f;

// Fast exact Horner deg-4 2^x for x <= 0 (clamps at -80 to guarantee zero FP32 subnormals!).
static inline __m256 Exp2Neg256(__m256 x) noexcept {
  x = _mm256_max_ps(x, _mm256_set1_ps(-80.0f));
  const __m256 magic = _mm256_set1_ps(12582912.0f + 127.0f);
  __m256 z = _mm256_add_ps(x, magic);
  __m256 f = _mm256_sub_ps(x, _mm256_sub_ps(z, magic));
  __m256 p = _mm256_fmadd_ps(_mm256_set1_ps(9.57003888e-3f), f, _mm256_set1_ps(5.59176803e-2f));
  p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(2.40247443e-1f));
  p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(6.93121850e-1f));
  p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(9.99999285e-1f));
  __m256 pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_castps_si256(z), 23));
  return _mm256_mul_ps(p, pow2n);
}

// Shift-free exact Horner deg-4 2^(max(s, s_lo) - mx_i), where mx_i = round(mx),
// s_lo = mx_i - 80, magic_shift = (12582912 + 127) - mx_i (exact softmax invariance!).
static inline __m256 Exp2ShiftedHorner256(__m256 s, __m256 s_lo, __m256 magic_shift) noexcept {
  const __m256 sc = _mm256_max_ps(s, s_lo);
  const __m256 z = _mm256_add_ps(sc, magic_shift);
  const __m256 f = _mm256_sub_ps(sc, _mm256_sub_ps(z, magic_shift));
  __m256 p = _mm256_fmadd_ps(_mm256_set1_ps(9.57003888e-3f), f, _mm256_set1_ps(5.59176803e-2f));
  p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(2.40247443e-1f));
  p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(6.93121850e-1f));
  p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(9.99999285e-1f));
  const __m256 pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_castps_si256(z), 23));
  return _mm256_mul_ps(p, pow2n);
}

static inline __m256 RcpNr256(__m256 d) noexcept {
  __m256 r = _mm256_rcp_ps(d);
  return _mm256_mul_ps(r, _mm256_fnmadd_ps(d, r, _mm256_set1_ps(2.0f)));
}

// Exact Horner [7/6] minimax rational al4 * tanh(x) on (-inf, +inf): max FP32 err = 1.15e-6!
static inline __m256 TanhScaledHorner256(__m256 x, __m256 al4) noexcept {
  x = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(7.0f)), _mm256_set1_ps(-7.0f));
  const __m256 x2 = _mm256_mul_ps(x, x);
  __m256 n = _mm256_fmadd_ps(_mm256_set1_ps(3.9296e-6f), x2, _mm256_set1_ps(2.2768962e-3f));
  n = _mm256_fmadd_ps(n, x2, _mm256_set1_ps(1.230207854e-1f));
  n = _mm256_fmadd_ps(n, x2, _mm256_set1_ps(9.999956878e-1f));
  __m256 d = _mm256_fmadd_ps(_mm256_set1_ps(1.423409e-4f), x2, _mm256_set1_ps(2.10717457e-2f));
  d = _mm256_fmadd_ps(d, x2, _mm256_set1_ps(4.563392654e-1f));
  d = _mm256_fmadd_ps(d, x2, _mm256_set1_ps(1.0f));
  return _mm256_mul_ps(_mm256_mul_ps(_mm256_mul_ps(al4, x), n), RcpNr256(d));
}

// 2-way ILP interleaved exact Horner [7/6] minimax rational al4 * tanh({xa, xb}): bit-exact, 0 spills!
static inline void TanhPairScaledHorner256(__m256 xa, __m256 xb, __m256 al4,
                                           __m256& out_a, __m256& out_b) noexcept {
  const __m256 vp7 = _mm256_set1_ps(7.0f), vm7 = _mm256_set1_ps(-7.0f);
  xa = _mm256_max_ps(_mm256_min_ps(xa, vp7), vm7);
  xb = _mm256_max_ps(_mm256_min_ps(xb, vp7), vm7);
  const __m256 xa2 = _mm256_mul_ps(xa, xa);
  const __m256 xb2 = _mm256_mul_ps(xb, xb);
  const __m256 cn3 = _mm256_set1_ps(3.9296e-6f), cn2 = _mm256_set1_ps(2.2768962e-3f);
  const __m256 cn1 = _mm256_set1_ps(1.230207854e-1f), cn0 = _mm256_set1_ps(9.999956878e-1f);
  __m256 na = _mm256_fmadd_ps(cn3, xa2, cn2), nb = _mm256_fmadd_ps(cn3, xb2, cn2);
  na = _mm256_fmadd_ps(na, xa2, cn1);         nb = _mm256_fmadd_ps(nb, xb2, cn1);
  na = _mm256_fmadd_ps(na, xa2, cn0);         nb = _mm256_fmadd_ps(nb, xb2, cn0);
  const __m256 cd3 = _mm256_set1_ps(1.423409e-4f), cd2 = _mm256_set1_ps(2.10717457e-2f);
  const __m256 cd1 = _mm256_set1_ps(4.563392654e-1f), cd0 = _mm256_set1_ps(1.0f);
  __m256 da = _mm256_fmadd_ps(cd3, xa2, cd2), db = _mm256_fmadd_ps(cd3, xb2, cd2);
  da = _mm256_fmadd_ps(da, xa2, cd1);         db = _mm256_fmadd_ps(db, xb2, cd1);
  da = _mm256_fmadd_ps(da, xa2, cd0);         db = _mm256_fmadd_ps(db, xb2, cd0);
  const __m256 v2 = _mm256_set1_ps(2.0f);
  __m256 ra = _mm256_rcp_ps(da), rb = _mm256_rcp_ps(db);
  ra = _mm256_mul_ps(ra, _mm256_fnmadd_ps(da, ra, v2));
  rb = _mm256_mul_ps(rb, _mm256_fnmadd_ps(db, rb, v2));
  out_a = _mm256_mul_ps(_mm256_mul_ps(_mm256_mul_ps(al4, xa), na), ra);
  out_b = _mm256_mul_ps(_mm256_mul_ps(_mm256_mul_ps(al4, xb), nb), rb);
}

// Exact Estrin [7/6] minimax rational tanh(x) on (-inf, +inf): max FP32 err = 1.15e-6!
static inline __m256 Tanh256(__m256 x) noexcept {
  return TanhScaledHorner256(x, _mm256_set1_ps(1.0f));
}

// AVX2 8x8 block transpose for 11x11 boards (optional sign flip, 0.00e+00 exact diff!)
template <bool Neg>
static inline void Transpose11x11Avx2(const float* __restrict s, float* __restrict d) noexcept {
  const __m256 sign = _mm256_set1_ps(-0.0f);
  __m256 r0 = _mm256_loadu_ps(s + 0 * 11), r1 = _mm256_loadu_ps(s + 1 * 11);
  __m256 r2 = _mm256_loadu_ps(s + 2 * 11), r3 = _mm256_loadu_ps(s + 3 * 11);
  __m256 r4 = _mm256_loadu_ps(s + 4 * 11), r5 = _mm256_loadu_ps(s + 5 * 11);
  __m256 r6 = _mm256_loadu_ps(s + 6 * 11), r7 = _mm256_loadu_ps(s + 7 * 11);
  if constexpr (Neg) {
    r0 = _mm256_xor_ps(r0, sign); r1 = _mm256_xor_ps(r1, sign);
    r2 = _mm256_xor_ps(r2, sign); r3 = _mm256_xor_ps(r3, sign);
    r4 = _mm256_xor_ps(r4, sign); r5 = _mm256_xor_ps(r5, sign);
    r6 = _mm256_xor_ps(r6, sign); r7 = _mm256_xor_ps(r7, sign);
  }
  __m256 t0 = _mm256_unpacklo_ps(r0, r1), t1 = _mm256_unpackhi_ps(r0, r1);
  __m256 t2 = _mm256_unpacklo_ps(r2, r3), t3 = _mm256_unpackhi_ps(r2, r3);
  __m256 t4 = _mm256_unpacklo_ps(r4, r5), t5 = _mm256_unpackhi_ps(r4, r5);
  __m256 t6 = _mm256_unpacklo_ps(r6, r7), t7 = _mm256_unpackhi_ps(r6, r7);
  __m256 s0 = _mm256_shuffle_ps(t0, t2, 0x44), s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
  __m256 s2 = _mm256_shuffle_ps(t1, t3, 0x44), s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
  __m256 s4 = _mm256_shuffle_ps(t4, t6, 0x44), s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
  __m256 s6 = _mm256_shuffle_ps(t5, t7, 0x44), s7 = _mm256_shuffle_ps(t5, t7, 0xEE);
  _mm256_storeu_ps(d + 0 * 11, _mm256_permute2f128_ps(s0, s4, 0x20));
  _mm256_storeu_ps(d + 1 * 11, _mm256_permute2f128_ps(s1, s5, 0x20));
  _mm256_storeu_ps(d + 2 * 11, _mm256_permute2f128_ps(s2, s6, 0x20));
  _mm256_storeu_ps(d + 3 * 11, _mm256_permute2f128_ps(s3, s7, 0x20));
  _mm256_storeu_ps(d + 4 * 11, _mm256_permute2f128_ps(s0, s4, 0x31));
  _mm256_storeu_ps(d + 5 * 11, _mm256_permute2f128_ps(s1, s5, 0x31));
  _mm256_storeu_ps(d + 6 * 11, _mm256_permute2f128_ps(s2, s6, 0x31));
  _mm256_storeu_ps(d + 7 * 11, _mm256_permute2f128_ps(s3, s7, 0x31));
  for (int r = 0; r < 8; ++r) {
    for (int c = 8; c < 11; ++c) {
      d[r * 11 + c] = Neg ? -s[c * 11 + r] : s[c * 11 + r];
      d[c * 11 + r] = Neg ? -s[r * 11 + c] : s[r * 11 + c];
    }
  }
  for (int r = 8; r < 11; ++r)
    for (int c = 8; c < 11; ++c)
      d[r * 11 + c] = Neg ? -s[c * 11 + r] : s[c * 11 + r];
}

static inline float HSum256(__m256 v) noexcept {
  __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  a = _mm_add_ps(a, _mm_movehl_ps(a, a));
  a = _mm_add_ss(a, _mm_movehdup_ps(a));
  return _mm_cvtss_f32(a);
}

static inline float HMax256(__m256 v) noexcept {
  __m128 a = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  a = _mm_max_ps(a, _mm_movehl_ps(a, a));
  a = _mm_max_ss(a, _mm_movehdup_ps(a));
  return _mm_cvtss_f32(a);
}

// Register-blocked 3x4-YMM (3 rows x 32 cols = 12 accs -> 4 passes on 11x11, 0 tail!)
// + 4x3-YMM (24-col for 9x9 -> 2x32+24, 0 tail!) + 4x1-YMM AVX2/FMA Matmul:
//   Y[out, Ns] = W[out, in] @ X[in, Ns]                  (accum=false, scale=nullptr)
//   Y[out, Ns] += W[out, in] @ X[in, Ns]                 (accum=true,  scale=nullptr)
//   Y[out, Ns] += scale[out] * (W[out, in] @ X[in, Ns])  (scale!=nullptr)
static inline void MatmulAvx2(const float* __restrict W, int out, int in,
                              const float* __restrict X, int Nw, int Ns,
                              float* __restrict Y, bool accum = false,
                              const float* __restrict scale = nullptr) noexcept {
  int c = 0;
  for (; c + 32 <= Nw; c += 32) {
    int o = 0;
    for (; o + 3 <= out && (out - o != 4); o += 3) {
      const float* w0 = W + size_t(o + 0) * in;
      const float* w1 = W + size_t(o + 1) * in;
      const float* w2 = W + size_t(o + 2) * in;
      float* y0 = Y + size_t(o + 0) * Ns + c;
      float* y1 = Y + size_t(o + 1) * Ns + c;
      float* y2 = Y + size_t(o + 2) * Ns + c;
      __m256 a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23;
      if (accum && !scale) {
        a00 = _mm256_load_ps(y0 + 0); a01 = _mm256_load_ps(y0 + 8); a02 = _mm256_load_ps(y0 + 16); a03 = _mm256_load_ps(y0 + 24);
        a10 = _mm256_load_ps(y1 + 0); a11 = _mm256_load_ps(y1 + 8); a12 = _mm256_load_ps(y1 + 16); a13 = _mm256_load_ps(y1 + 24);
        a20 = _mm256_load_ps(y2 + 0); a21 = _mm256_load_ps(y2 + 8); a22 = _mm256_load_ps(y2 + 16); a23 = _mm256_load_ps(y2 + 24);
      } else {
        a00 = a01 = a02 = a03 = _mm256_setzero_ps();
        a10 = a11 = a12 = a13 = _mm256_setzero_ps();
        a20 = a21 = a22 = a23 = _mm256_setzero_ps();
      }
      for (int k = 0; k < in; ++k) {
        const float* xk = X + size_t(k) * Ns + c;
        const __m256 v0 = _mm256_broadcast_ss(w0 + k);
        const __m256 v1 = _mm256_broadcast_ss(w1 + k);
        const __m256 v2 = _mm256_broadcast_ss(w2 + k);
        __m256 x = _mm256_load_ps(xk + 0);
        a00 = _mm256_fmadd_ps(v0, x, a00); a10 = _mm256_fmadd_ps(v1, x, a10); a20 = _mm256_fmadd_ps(v2, x, a20);
        x = _mm256_load_ps(xk + 8);
        a01 = _mm256_fmadd_ps(v0, x, a01); a11 = _mm256_fmadd_ps(v1, x, a11); a21 = _mm256_fmadd_ps(v2, x, a21);
        x = _mm256_load_ps(xk + 16);
        a02 = _mm256_fmadd_ps(v0, x, a02); a12 = _mm256_fmadd_ps(v1, x, a12); a22 = _mm256_fmadd_ps(v2, x, a22);
        x = _mm256_load_ps(xk + 24);
        a03 = _mm256_fmadd_ps(v0, x, a03); a13 = _mm256_fmadd_ps(v1, x, a13); a23 = _mm256_fmadd_ps(v2, x, a23);
      }
      if (scale) {
        const __m256 s0 = _mm256_set1_ps(scale[o + 0]), s1 = _mm256_set1_ps(scale[o + 1]), s2 = _mm256_set1_ps(scale[o + 2]);
        _mm256_store_ps(y0 + 0,  _mm256_fmadd_ps(s0, a00, _mm256_load_ps(y0 + 0)));
        _mm256_store_ps(y0 + 8,  _mm256_fmadd_ps(s0, a01, _mm256_load_ps(y0 + 8)));
        _mm256_store_ps(y0 + 16, _mm256_fmadd_ps(s0, a02, _mm256_load_ps(y0 + 16)));
        _mm256_store_ps(y0 + 24, _mm256_fmadd_ps(s0, a03, _mm256_load_ps(y0 + 24)));
        _mm256_store_ps(y1 + 0,  _mm256_fmadd_ps(s1, a10, _mm256_load_ps(y1 + 0)));
        _mm256_store_ps(y1 + 8,  _mm256_fmadd_ps(s1, a11, _mm256_load_ps(y1 + 8)));
        _mm256_store_ps(y1 + 16, _mm256_fmadd_ps(s1, a12, _mm256_load_ps(y1 + 16)));
        _mm256_store_ps(y1 + 24, _mm256_fmadd_ps(s1, a13, _mm256_load_ps(y1 + 24)));
        _mm256_store_ps(y2 + 0,  _mm256_fmadd_ps(s2, a20, _mm256_load_ps(y2 + 0)));
        _mm256_store_ps(y2 + 8,  _mm256_fmadd_ps(s2, a21, _mm256_load_ps(y2 + 8)));
        _mm256_store_ps(y2 + 16, _mm256_fmadd_ps(s2, a22, _mm256_load_ps(y2 + 16)));
        _mm256_store_ps(y2 + 24, _mm256_fmadd_ps(s2, a23, _mm256_load_ps(y2 + 24)));
      } else {
        _mm256_store_ps(y0 + 0, a00); _mm256_store_ps(y0 + 8, a01); _mm256_store_ps(y0 + 16, a02); _mm256_store_ps(y0 + 24, a03);
        _mm256_store_ps(y1 + 0, a10); _mm256_store_ps(y1 + 8, a11); _mm256_store_ps(y1 + 16, a12); _mm256_store_ps(y1 + 24, a13);
        _mm256_store_ps(y2 + 0, a20); _mm256_store_ps(y2 + 8, a21); _mm256_store_ps(y2 + 16, a22); _mm256_store_ps(y2 + 24, a23);
      }
    }
    for (; o + 2 <= out; o += 2) {
      const float* w0 = W + size_t(o + 0) * in, *w1 = W + size_t(o + 1) * in;
      float* y0 = Y + size_t(o + 0) * Ns + c, *y1 = Y + size_t(o + 1) * Ns + c;
      __m256 a00, a01, a02, a03, a10, a11, a12, a13;
      if (accum && !scale) {
        a00 = _mm256_load_ps(y0 + 0); a01 = _mm256_load_ps(y0 + 8); a02 = _mm256_load_ps(y0 + 16); a03 = _mm256_load_ps(y0 + 24);
        a10 = _mm256_load_ps(y1 + 0); a11 = _mm256_load_ps(y1 + 8); a12 = _mm256_load_ps(y1 + 16); a13 = _mm256_load_ps(y1 + 24);
      } else {
        a00 = a01 = a02 = a03 = a10 = a11 = a12 = a13 = _mm256_setzero_ps();
      }
      for (int k = 0; k < in; ++k) {
        const float* xk = X + size_t(k) * Ns + c;
        const __m256 x0 = _mm256_load_ps(xk + 0), x1 = _mm256_load_ps(xk + 8);
        const __m256 x2 = _mm256_load_ps(xk + 16), x3 = _mm256_load_ps(xk + 24);
        const __m256 v0 = _mm256_broadcast_ss(w0 + k), v1 = _mm256_broadcast_ss(w1 + k);
        a00 = _mm256_fmadd_ps(v0, x0, a00); a01 = _mm256_fmadd_ps(v0, x1, a01); a02 = _mm256_fmadd_ps(v0, x2, a02); a03 = _mm256_fmadd_ps(v0, x3, a03);
        a10 = _mm256_fmadd_ps(v1, x0, a10); a11 = _mm256_fmadd_ps(v1, x1, a11); a12 = _mm256_fmadd_ps(v1, x2, a12); a13 = _mm256_fmadd_ps(v1, x3, a13);
      }
      if (scale) {
        const __m256 s0 = _mm256_set1_ps(scale[o + 0]), s1 = _mm256_set1_ps(scale[o + 1]);
        _mm256_store_ps(y0 + 0,  _mm256_fmadd_ps(s0, a00, _mm256_load_ps(y0 + 0)));
        _mm256_store_ps(y0 + 8,  _mm256_fmadd_ps(s0, a01, _mm256_load_ps(y0 + 8)));
        _mm256_store_ps(y0 + 16, _mm256_fmadd_ps(s0, a02, _mm256_load_ps(y0 + 16)));
        _mm256_store_ps(y0 + 24, _mm256_fmadd_ps(s0, a03, _mm256_load_ps(y0 + 24)));
        _mm256_store_ps(y1 + 0,  _mm256_fmadd_ps(s1, a10, _mm256_load_ps(y1 + 0)));
        _mm256_store_ps(y1 + 8,  _mm256_fmadd_ps(s1, a11, _mm256_load_ps(y1 + 8)));
        _mm256_store_ps(y1 + 16, _mm256_fmadd_ps(s1, a12, _mm256_load_ps(y1 + 16)));
        _mm256_store_ps(y1 + 24, _mm256_fmadd_ps(s1, a13, _mm256_load_ps(y1 + 24)));
      } else {
        _mm256_store_ps(y0 + 0, a00); _mm256_store_ps(y0 + 8, a01); _mm256_store_ps(y0 + 16, a02); _mm256_store_ps(y0 + 24, a03);
        _mm256_store_ps(y1 + 0, a10); _mm256_store_ps(y1 + 8, a11); _mm256_store_ps(y1 + 16, a12); _mm256_store_ps(y1 + 24, a13);
      }
    }
    for (; o < out; ++o) {
      const float* w0 = W + size_t(o) * in;
      float* y0 = Y + size_t(o) * Ns + c;
      __m256 a00, a01, a02, a03;
      if (accum && !scale) {
        a00 = _mm256_load_ps(y0 + 0); a01 = _mm256_load_ps(y0 + 8); a02 = _mm256_load_ps(y0 + 16); a03 = _mm256_load_ps(y0 + 24);
      } else {
        a00 = a01 = a02 = a03 = _mm256_setzero_ps();
      }
      for (int k = 0; k < in; ++k) {
        const float* xk = X + size_t(k) * Ns + c;
        const __m256 v0 = _mm256_broadcast_ss(w0 + k);
        a00 = _mm256_fmadd_ps(v0, _mm256_load_ps(xk + 0), a00);
        a01 = _mm256_fmadd_ps(v0, _mm256_load_ps(xk + 8), a01);
        a02 = _mm256_fmadd_ps(v0, _mm256_load_ps(xk + 16), a02);
        a03 = _mm256_fmadd_ps(v0, _mm256_load_ps(xk + 24), a03);
      }
      if (scale) {
        const __m256 s0 = _mm256_set1_ps(scale[o]);
        _mm256_store_ps(y0 + 0,  _mm256_fmadd_ps(s0, a00, _mm256_load_ps(y0 + 0)));
        _mm256_store_ps(y0 + 8,  _mm256_fmadd_ps(s0, a01, _mm256_load_ps(y0 + 8)));
        _mm256_store_ps(y0 + 16, _mm256_fmadd_ps(s0, a02, _mm256_load_ps(y0 + 16)));
        _mm256_store_ps(y0 + 24, _mm256_fmadd_ps(s0, a03, _mm256_load_ps(y0 + 24)));
      } else {
        _mm256_store_ps(y0 + 0, a00); _mm256_store_ps(y0 + 8, a01); _mm256_store_ps(y0 + 16, a02); _mm256_store_ps(y0 + 24, a03);
      }
    }
  }
  for (; c + 24 <= Nw; c += 24) {
    int o = 0;
    for (; o + 4 <= out; o += 4) {
      const float* w0 = W + size_t(o + 0) * in;
      const float* w1 = W + size_t(o + 1) * in;
      const float* w2 = W + size_t(o + 2) * in;
      const float* w3 = W + size_t(o + 3) * in;
      float* y0 = Y + size_t(o + 0) * Ns + c;
      float* y1 = Y + size_t(o + 1) * Ns + c;
      float* y2 = Y + size_t(o + 2) * Ns + c;
      float* y3 = Y + size_t(o + 3) * Ns + c;
      __m256 a00, a01, a02, a10, a11, a12, a20, a21, a22, a30, a31, a32;
      if (accum && !scale) {
        a00 = _mm256_load_ps(y0 + 0); a01 = _mm256_load_ps(y0 + 8); a02 = _mm256_load_ps(y0 + 16);
        a10 = _mm256_load_ps(y1 + 0); a11 = _mm256_load_ps(y1 + 8); a12 = _mm256_load_ps(y1 + 16);
        a20 = _mm256_load_ps(y2 + 0); a21 = _mm256_load_ps(y2 + 8); a22 = _mm256_load_ps(y2 + 16);
        a30 = _mm256_load_ps(y3 + 0); a31 = _mm256_load_ps(y3 + 8); a32 = _mm256_load_ps(y3 + 16);
      } else {
        a00 = a01 = a02 = _mm256_setzero_ps();
        a10 = a11 = a12 = _mm256_setzero_ps();
        a20 = a21 = a22 = _mm256_setzero_ps();
        a30 = a31 = a32 = _mm256_setzero_ps();
      }
      for (int k = 0; k < in; ++k) {
        const float* xk = X + size_t(k) * Ns + c;
        const __m256 x0 = _mm256_load_ps(xk + 0);
        const __m256 x1 = _mm256_load_ps(xk + 8);
        const __m256 x2 = _mm256_load_ps(xk + 16);
        __m256 v = _mm256_broadcast_ss(w0 + k);
        a00 = _mm256_fmadd_ps(v, x0, a00); a01 = _mm256_fmadd_ps(v, x1, a01); a02 = _mm256_fmadd_ps(v, x2, a02);
        v = _mm256_broadcast_ss(w1 + k);
        a10 = _mm256_fmadd_ps(v, x0, a10); a11 = _mm256_fmadd_ps(v, x1, a11); a12 = _mm256_fmadd_ps(v, x2, a12);
        v = _mm256_broadcast_ss(w2 + k);
        a20 = _mm256_fmadd_ps(v, x0, a20); a21 = _mm256_fmadd_ps(v, x1, a21); a22 = _mm256_fmadd_ps(v, x2, a22);
        v = _mm256_broadcast_ss(w3 + k);
        a30 = _mm256_fmadd_ps(v, x0, a30); a31 = _mm256_fmadd_ps(v, x1, a31); a32 = _mm256_fmadd_ps(v, x2, a32);
      }
      if (scale) {
        const __m256 s0 = _mm256_set1_ps(scale[o + 0]), s1 = _mm256_set1_ps(scale[o + 1]);
        const __m256 s2 = _mm256_set1_ps(scale[o + 2]), s3 = _mm256_set1_ps(scale[o + 3]);
        _mm256_store_ps(y0 + 0,  _mm256_fmadd_ps(s0, a00, _mm256_load_ps(y0 + 0)));
        _mm256_store_ps(y0 + 8,  _mm256_fmadd_ps(s0, a01, _mm256_load_ps(y0 + 8)));
        _mm256_store_ps(y0 + 16, _mm256_fmadd_ps(s0, a02, _mm256_load_ps(y0 + 16)));
        _mm256_store_ps(y1 + 0,  _mm256_fmadd_ps(s1, a10, _mm256_load_ps(y1 + 0)));
        _mm256_store_ps(y1 + 8,  _mm256_fmadd_ps(s1, a11, _mm256_load_ps(y1 + 8)));
        _mm256_store_ps(y1 + 16, _mm256_fmadd_ps(s1, a12, _mm256_load_ps(y1 + 16)));
        _mm256_store_ps(y2 + 0,  _mm256_fmadd_ps(s2, a20, _mm256_load_ps(y2 + 0)));
        _mm256_store_ps(y2 + 8,  _mm256_fmadd_ps(s2, a21, _mm256_load_ps(y2 + 8)));
        _mm256_store_ps(y2 + 16, _mm256_fmadd_ps(s2, a22, _mm256_load_ps(y2 + 16)));
        _mm256_store_ps(y3 + 0,  _mm256_fmadd_ps(s3, a30, _mm256_load_ps(y3 + 0)));
        _mm256_store_ps(y3 + 8,  _mm256_fmadd_ps(s3, a31, _mm256_load_ps(y3 + 8)));
        _mm256_store_ps(y3 + 16, _mm256_fmadd_ps(s3, a32, _mm256_load_ps(y3 + 16)));
      } else {
        _mm256_store_ps(y0 + 0, a00); _mm256_store_ps(y0 + 8, a01); _mm256_store_ps(y0 + 16, a02);
        _mm256_store_ps(y1 + 0, a10); _mm256_store_ps(y1 + 8, a11); _mm256_store_ps(y1 + 16, a12);
        _mm256_store_ps(y2 + 0, a20); _mm256_store_ps(y2 + 8, a21); _mm256_store_ps(y2 + 16, a22);
        _mm256_store_ps(y3 + 0, a30); _mm256_store_ps(y3 + 8, a31); _mm256_store_ps(y3 + 16, a32);
      }
    }
    for (; o + 2 <= out; o += 2) {
      const float* w0 = W + size_t(o + 0) * in;
      const float* w1 = W + size_t(o + 1) * in;
      float* y0 = Y + size_t(o + 0) * Ns + c;
      float* y1 = Y + size_t(o + 1) * Ns + c;
      __m256 a00, a01, a02, a10, a11, a12;
      if (accum && !scale) {
        a00 = _mm256_load_ps(y0 + 0); a01 = _mm256_load_ps(y0 + 8); a02 = _mm256_load_ps(y0 + 16);
        a10 = _mm256_load_ps(y1 + 0); a11 = _mm256_load_ps(y1 + 8); a12 = _mm256_load_ps(y1 + 16);
      } else {
        a00 = a01 = a02 = a10 = a11 = a12 = _mm256_setzero_ps();
      }
      for (int k = 0; k < in; ++k) {
        const float* xk = X + size_t(k) * Ns + c;
        const __m256 x0 = _mm256_load_ps(xk + 0), x1 = _mm256_load_ps(xk + 8), x2 = _mm256_load_ps(xk + 16);
        __m256 v = _mm256_broadcast_ss(w0 + k);
        a00 = _mm256_fmadd_ps(v, x0, a00); a01 = _mm256_fmadd_ps(v, x1, a01); a02 = _mm256_fmadd_ps(v, x2, a02);
        v = _mm256_broadcast_ss(w1 + k);
        a10 = _mm256_fmadd_ps(v, x0, a10); a11 = _mm256_fmadd_ps(v, x1, a11); a12 = _mm256_fmadd_ps(v, x2, a12);
      }
      if (scale) {
        const __m256 s0 = _mm256_set1_ps(scale[o + 0]), s1 = _mm256_set1_ps(scale[o + 1]);
        _mm256_store_ps(y0 + 0,  _mm256_fmadd_ps(s0, a00, _mm256_load_ps(y0 + 0)));
        _mm256_store_ps(y0 + 8,  _mm256_fmadd_ps(s0, a01, _mm256_load_ps(y0 + 8)));
        _mm256_store_ps(y0 + 16, _mm256_fmadd_ps(s0, a02, _mm256_load_ps(y0 + 16)));
        _mm256_store_ps(y1 + 0,  _mm256_fmadd_ps(s1, a10, _mm256_load_ps(y1 + 0)));
        _mm256_store_ps(y1 + 8,  _mm256_fmadd_ps(s1, a11, _mm256_load_ps(y1 + 8)));
        _mm256_store_ps(y1 + 16, _mm256_fmadd_ps(s1, a12, _mm256_load_ps(y1 + 16)));
      } else {
        _mm256_store_ps(y0 + 0, a00); _mm256_store_ps(y0 + 8, a01); _mm256_store_ps(y0 + 16, a02);
        _mm256_store_ps(y1 + 0, a10); _mm256_store_ps(y1 + 8, a11); _mm256_store_ps(y1 + 16, a12);
      }
    }
    for (; o < out; ++o) {
      const float* w0 = W + size_t(o) * in;
      float* y0 = Y + size_t(o) * Ns + c;
      __m256 a00, a01, a02;
      if (accum && !scale) { a00 = _mm256_load_ps(y0 + 0); a01 = _mm256_load_ps(y0 + 8); a02 = _mm256_load_ps(y0 + 16); }
      else { a00 = a01 = a02 = _mm256_setzero_ps(); }
      for (int k = 0; k < in; ++k) {
        const float* xk = X + size_t(k) * Ns + c;
        const __m256 v0 = _mm256_broadcast_ss(w0 + k);
        a00 = _mm256_fmadd_ps(v0, _mm256_load_ps(xk + 0), a00);
        a01 = _mm256_fmadd_ps(v0, _mm256_load_ps(xk + 8), a01);
        a02 = _mm256_fmadd_ps(v0, _mm256_load_ps(xk + 16), a02);
      }
      if (scale) {
        const __m256 s0 = _mm256_set1_ps(scale[o]);
        _mm256_store_ps(y0 + 0,  _mm256_fmadd_ps(s0, a00, _mm256_load_ps(y0 + 0)));
        _mm256_store_ps(y0 + 8,  _mm256_fmadd_ps(s0, a01, _mm256_load_ps(y0 + 8)));
        _mm256_store_ps(y0 + 16, _mm256_fmadd_ps(s0, a02, _mm256_load_ps(y0 + 16)));
      } else {
        _mm256_store_ps(y0 + 0, a00); _mm256_store_ps(y0 + 8, a01); _mm256_store_ps(y0 + 16, a02);
      }
    }
  }
  for (; c < Nw; c += 8) {
    int o = 0;
    for (; o + 4 <= out; o += 4) {
      const float* w0 = W + size_t(o + 0) * in, *w1 = W + size_t(o + 1) * in;
      const float* w2 = W + size_t(o + 2) * in, *w3 = W + size_t(o + 3) * in;
      float* y0 = Y + size_t(o + 0) * Ns + c, *y1 = Y + size_t(o + 1) * Ns + c;
      float* y2 = Y + size_t(o + 2) * Ns + c, *y3 = Y + size_t(o + 3) * Ns + c;
      __m256 a0 = (accum && !scale) ? _mm256_load_ps(y0) : _mm256_setzero_ps();
      __m256 a1 = (accum && !scale) ? _mm256_load_ps(y1) : _mm256_setzero_ps();
      __m256 a2 = (accum && !scale) ? _mm256_load_ps(y2) : _mm256_setzero_ps();
      __m256 a3 = (accum && !scale) ? _mm256_load_ps(y3) : _mm256_setzero_ps();
      for (int k = 0; k < in; ++k) {
        const __m256 x = _mm256_load_ps(X + size_t(k) * Ns + c);
        a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(w0 + k), x, a0);
        a1 = _mm256_fmadd_ps(_mm256_broadcast_ss(w1 + k), x, a1);
        a2 = _mm256_fmadd_ps(_mm256_broadcast_ss(w2 + k), x, a2);
        a3 = _mm256_fmadd_ps(_mm256_broadcast_ss(w3 + k), x, a3);
      }
      if (scale) {
        _mm256_store_ps(y0, _mm256_fmadd_ps(_mm256_set1_ps(scale[o + 0]), a0, _mm256_load_ps(y0)));
        _mm256_store_ps(y1, _mm256_fmadd_ps(_mm256_set1_ps(scale[o + 1]), a1, _mm256_load_ps(y1)));
        _mm256_store_ps(y2, _mm256_fmadd_ps(_mm256_set1_ps(scale[o + 2]), a2, _mm256_load_ps(y2)));
        _mm256_store_ps(y3, _mm256_fmadd_ps(_mm256_set1_ps(scale[o + 3]), a3, _mm256_load_ps(y3)));
      } else {
        _mm256_store_ps(y0, a0); _mm256_store_ps(y1, a1); _mm256_store_ps(y2, a2); _mm256_store_ps(y3, a3);
      }
    }
    for (; o + 2 <= out; o += 2) {
      const float* w0 = W + size_t(o + 0) * in, *w1 = W + size_t(o + 1) * in;
      float* y0 = Y + size_t(o + 0) * Ns + c, *y1 = Y + size_t(o + 1) * Ns + c;
      __m256 a0 = (accum && !scale) ? _mm256_load_ps(y0) : _mm256_setzero_ps();
      __m256 a1 = (accum && !scale) ? _mm256_load_ps(y1) : _mm256_setzero_ps();
      for (int k = 0; k < in; ++k) {
        const __m256 x = _mm256_load_ps(X + size_t(k) * Ns + c);
        a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(w0 + k), x, a0);
        a1 = _mm256_fmadd_ps(_mm256_broadcast_ss(w1 + k), x, a1);
      }
      if (scale) {
        _mm256_store_ps(y0, _mm256_fmadd_ps(_mm256_set1_ps(scale[o + 0]), a0, _mm256_load_ps(y0)));
        _mm256_store_ps(y1, _mm256_fmadd_ps(_mm256_set1_ps(scale[o + 1]), a1, _mm256_load_ps(y1)));
      } else {
        _mm256_store_ps(y0, a0); _mm256_store_ps(y1, a1);
      }
    }
    for (; o < out; ++o) {
      const float* w0 = W + size_t(o) * in;
      float* y0 = Y + size_t(o) * Ns + c;
      __m256 a0 = (accum && !scale) ? _mm256_load_ps(y0) : _mm256_setzero_ps();
      for (int k = 0; k < in; ++k) a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(w0 + k), _mm256_load_ps(X + size_t(k) * Ns + c), a0);
      if (scale) _mm256_store_ps(y0, _mm256_fmadd_ps(_mm256_set1_ps(scale[o]), a0, _mm256_load_ps(y0)));
      else _mm256_store_ps(y0, a0);
    }
  }
}

// Register-blocked 3x4 (32-col, 4 passes on 11x11) + 4x3 AVX2/FMA Matmul with bias
static inline void MatmulBiasAvx2(const float* __restrict W, const float* __restrict bias,
                                  int out, int in, const float* __restrict X, int Nw, int Ns,
                                  float* __restrict Y) noexcept {
  int c = 0;
  for (; c + 32 <= Nw; c += 32) {
    int o = 0;
    for (; o + 3 <= out && (out - o != 4); o += 3) {
      const float* w0 = W + size_t(o + 0) * in, *w1 = W + size_t(o + 1) * in, *w2 = W + size_t(o + 2) * in;
      __m256 a00 = _mm256_set1_ps(bias[o + 0]), a01 = a00, a02 = a00, a03 = a00;
      __m256 a10 = _mm256_set1_ps(bias[o + 1]), a11 = a10, a12 = a10, a13 = a10;
      __m256 a20 = _mm256_set1_ps(bias[o + 2]), a21 = a20, a22 = a20, a23 = a20;
      for (int k = 0; k < in; ++k) {
        const float* xk = X + size_t(k) * Ns + c;
        const __m256 v0 = _mm256_broadcast_ss(w0 + k), v1 = _mm256_broadcast_ss(w1 + k), v2 = _mm256_broadcast_ss(w2 + k);
        __m256 x = _mm256_load_ps(xk + 0);
        a00 = _mm256_fmadd_ps(v0, x, a00); a10 = _mm256_fmadd_ps(v1, x, a10); a20 = _mm256_fmadd_ps(v2, x, a20);
        x = _mm256_load_ps(xk + 8);
        a01 = _mm256_fmadd_ps(v0, x, a01); a11 = _mm256_fmadd_ps(v1, x, a11); a21 = _mm256_fmadd_ps(v2, x, a21);
        x = _mm256_load_ps(xk + 16);
        a02 = _mm256_fmadd_ps(v0, x, a02); a12 = _mm256_fmadd_ps(v1, x, a12); a22 = _mm256_fmadd_ps(v2, x, a22);
        x = _mm256_load_ps(xk + 24);
        a03 = _mm256_fmadd_ps(v0, x, a03); a13 = _mm256_fmadd_ps(v1, x, a13); a23 = _mm256_fmadd_ps(v2, x, a23);
      }
      float* y0 = Y + size_t(o + 0) * Ns + c, *y1 = Y + size_t(o + 1) * Ns + c, *y2 = Y + size_t(o + 2) * Ns + c;
      _mm256_store_ps(y0 + 0, a00); _mm256_store_ps(y0 + 8, a01); _mm256_store_ps(y0 + 16, a02); _mm256_store_ps(y0 + 24, a03);
      _mm256_store_ps(y1 + 0, a10); _mm256_store_ps(y1 + 8, a11); _mm256_store_ps(y1 + 16, a12); _mm256_store_ps(y1 + 24, a13);
      _mm256_store_ps(y2 + 0, a20); _mm256_store_ps(y2 + 8, a21); _mm256_store_ps(y2 + 16, a22); _mm256_store_ps(y2 + 24, a23);
    }
    for (; o + 2 <= out; o += 2) {
      const float* w0 = W + size_t(o + 0) * in, *w1 = W + size_t(o + 1) * in;
      __m256 a00 = _mm256_set1_ps(bias[o + 0]), a01 = a00, a02 = a00, a03 = a00;
      __m256 a10 = _mm256_set1_ps(bias[o + 1]), a11 = a10, a12 = a10, a13 = a10;
      for (int k = 0; k < in; ++k) {
        const float* xk = X + size_t(k) * Ns + c;
        const __m256 x0 = _mm256_load_ps(xk + 0), x1 = _mm256_load_ps(xk + 8);
        const __m256 x2 = _mm256_load_ps(xk + 16), x3 = _mm256_load_ps(xk + 24);
        const __m256 v0 = _mm256_broadcast_ss(w0 + k), v1 = _mm256_broadcast_ss(w1 + k);
        a00 = _mm256_fmadd_ps(v0, x0, a00); a01 = _mm256_fmadd_ps(v0, x1, a01); a02 = _mm256_fmadd_ps(v0, x2, a02); a03 = _mm256_fmadd_ps(v0, x3, a03);
        a10 = _mm256_fmadd_ps(v1, x0, a10); a11 = _mm256_fmadd_ps(v1, x1, a11); a12 = _mm256_fmadd_ps(v1, x2, a12); a13 = _mm256_fmadd_ps(v1, x3, a13);
      }
      float* y0 = Y + size_t(o + 0) * Ns + c, *y1 = Y + size_t(o + 1) * Ns + c;
      _mm256_store_ps(y0 + 0, a00); _mm256_store_ps(y0 + 8, a01); _mm256_store_ps(y0 + 16, a02); _mm256_store_ps(y0 + 24, a03);
      _mm256_store_ps(y1 + 0, a10); _mm256_store_ps(y1 + 8, a11); _mm256_store_ps(y1 + 16, a12); _mm256_store_ps(y1 + 24, a13);
    }
    for (; o < out; ++o) {
      const float* w0 = W + size_t(o) * in;
      __m256 a00 = _mm256_set1_ps(bias[o]), a01 = a00, a02 = a00, a03 = a00;
      for (int k = 0; k < in; ++k) {
        const float* xk = X + size_t(k) * Ns + c;
        const __m256 v0 = _mm256_broadcast_ss(w0 + k);
        a00 = _mm256_fmadd_ps(v0, _mm256_load_ps(xk + 0), a00);
        a01 = _mm256_fmadd_ps(v0, _mm256_load_ps(xk + 8), a01);
        a02 = _mm256_fmadd_ps(v0, _mm256_load_ps(xk + 16), a02);
        a03 = _mm256_fmadd_ps(v0, _mm256_load_ps(xk + 24), a03);
      }
      float* y0 = Y + size_t(o) * Ns + c;
      _mm256_store_ps(y0 + 0, a00); _mm256_store_ps(y0 + 8, a01); _mm256_store_ps(y0 + 16, a02); _mm256_store_ps(y0 + 24, a03);
    }
  }
  for (; c + 24 <= Nw; c += 24) {
    int o = 0;
    for (; o + 4 <= out; o += 4) {
      const float* w0 = W + size_t(o + 0) * in;
      const float* w1 = W + size_t(o + 1) * in;
      const float* w2 = W + size_t(o + 2) * in;
      const float* w3 = W + size_t(o + 3) * in;
      __m256 a00 = _mm256_set1_ps(bias[o + 0]), a01 = a00, a02 = a00;
      __m256 a10 = _mm256_set1_ps(bias[o + 1]), a11 = a10, a12 = a10;
      __m256 a20 = _mm256_set1_ps(bias[o + 2]), a21 = a20, a22 = a20;
      __m256 a30 = _mm256_set1_ps(bias[o + 3]), a31 = a30, a32 = a30;
      for (int k = 0; k < in; ++k) {
        const float* xk = X + size_t(k) * Ns + c;
        const __m256 x0 = _mm256_load_ps(xk + 0), x1 = _mm256_load_ps(xk + 8), x2 = _mm256_load_ps(xk + 16);
        __m256 v = _mm256_broadcast_ss(w0 + k);
        a00 = _mm256_fmadd_ps(v, x0, a00); a01 = _mm256_fmadd_ps(v, x1, a01); a02 = _mm256_fmadd_ps(v, x2, a02);
        v = _mm256_broadcast_ss(w1 + k);
        a10 = _mm256_fmadd_ps(v, x0, a10); a11 = _mm256_fmadd_ps(v, x1, a11); a12 = _mm256_fmadd_ps(v, x2, a12);
        v = _mm256_broadcast_ss(w2 + k);
        a20 = _mm256_fmadd_ps(v, x0, a20); a21 = _mm256_fmadd_ps(v, x1, a21); a22 = _mm256_fmadd_ps(v, x2, a22);
        v = _mm256_broadcast_ss(w3 + k);
        a30 = _mm256_fmadd_ps(v, x0, a30); a31 = _mm256_fmadd_ps(v, x1, a31); a32 = _mm256_fmadd_ps(v, x2, a32);
      }
      float* y0 = Y + size_t(o + 0) * Ns + c;
      float* y1 = Y + size_t(o + 1) * Ns + c;
      float* y2 = Y + size_t(o + 2) * Ns + c;
      float* y3 = Y + size_t(o + 3) * Ns + c;
      _mm256_store_ps(y0 + 0, a00); _mm256_store_ps(y0 + 8, a01); _mm256_store_ps(y0 + 16, a02);
      _mm256_store_ps(y1 + 0, a10); _mm256_store_ps(y1 + 8, a11); _mm256_store_ps(y1 + 16, a12);
      _mm256_store_ps(y2 + 0, a20); _mm256_store_ps(y2 + 8, a21); _mm256_store_ps(y2 + 16, a22);
      _mm256_store_ps(y3 + 0, a30); _mm256_store_ps(y3 + 8, a31); _mm256_store_ps(y3 + 16, a32);
    }
    for (; o < out; ++o) {
      const float* w0 = W + size_t(o) * in;
      __m256 a00 = _mm256_set1_ps(bias[o]), a01 = a00, a02 = a00;
      for (int k = 0; k < in; ++k) {
        const float* xk = X + size_t(k) * Ns + c;
        const __m256 v0 = _mm256_broadcast_ss(w0 + k);
        a00 = _mm256_fmadd_ps(v0, _mm256_load_ps(xk + 0), a00);
        a01 = _mm256_fmadd_ps(v0, _mm256_load_ps(xk + 8), a01);
        a02 = _mm256_fmadd_ps(v0, _mm256_load_ps(xk + 16), a02);
      }
      float* y0 = Y + size_t(o) * Ns + c;
      _mm256_store_ps(y0 + 0, a00); _mm256_store_ps(y0 + 8, a01); _mm256_store_ps(y0 + 16, a02);
    }
  }
  for (; c < Nw; c += 8) {
    int o = 0;
    for (; o + 4 <= out; o += 4) {
      const float* w0 = W + size_t(o + 0) * in, *w1 = W + size_t(o + 1) * in;
      const float* w2 = W + size_t(o + 2) * in, *w3 = W + size_t(o + 3) * in;
      __m256 a0 = _mm256_set1_ps(bias[o + 0]), a1 = _mm256_set1_ps(bias[o + 1]);
      __m256 a2 = _mm256_set1_ps(bias[o + 2]), a3 = _mm256_set1_ps(bias[o + 3]);
      for (int k = 0; k < in; ++k) {
        const __m256 x = _mm256_load_ps(X + size_t(k) * Ns + c);
        a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(w0 + k), x, a0);
        a1 = _mm256_fmadd_ps(_mm256_broadcast_ss(w1 + k), x, a1);
        a2 = _mm256_fmadd_ps(_mm256_broadcast_ss(w2 + k), x, a2);
        a3 = _mm256_fmadd_ps(_mm256_broadcast_ss(w3 + k), x, a3);
      }
      _mm256_store_ps(Y + size_t(o + 0) * Ns + c, a0);
      _mm256_store_ps(Y + size_t(o + 1) * Ns + c, a1);
      _mm256_store_ps(Y + size_t(o + 2) * Ns + c, a2);
      _mm256_store_ps(Y + size_t(o + 3) * Ns + c, a3);
    }
    for (; o < out; ++o) {
      const float* w0 = W + size_t(o) * in;
      __m256 a0 = _mm256_set1_ps(bias[o]);
      for (int k = 0; k < in; ++k) a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(w0 + k), _mm256_load_ps(X + size_t(k) * Ns + c), a0);
      _mm256_store_ps(Y + size_t(o) * Ns + c, a0);
    }
  }
}

// Register-blocked 4x3 AVX2/FMA Matmul initializing accumulators from Src[out, Ns]:
//   Y[out, Ns] = Src[out, Ns] + W[out, in] @ X[in, Ns]
static inline void MatmulFromSrcAvx2(const float* __restrict W, int out, int in,
                                     const float* __restrict X, const float* __restrict Src,
                                     int Nw, int Ns, float* __restrict Y) noexcept {
  int c = 0;
  for (; c + 24 <= Nw; c += 24) {
    int o = 0;
    for (; o + 4 <= out; o += 4) {
      const float* w0 = W + size_t(o + 0) * in;
      const float* w1 = W + size_t(o + 1) * in;
      const float* w2 = W + size_t(o + 2) * in;
      const float* w3 = W + size_t(o + 3) * in;
      const float* s0 = Src + size_t(o + 0) * Ns + c;
      const float* s1 = Src + size_t(o + 1) * Ns + c;
      const float* s2 = Src + size_t(o + 2) * Ns + c;
      const float* s3 = Src + size_t(o + 3) * Ns + c;
      __m256 a00 = _mm256_load_ps(s0 + 0), a01 = _mm256_load_ps(s0 + 8), a02 = _mm256_load_ps(s0 + 16);
      __m256 a10 = _mm256_load_ps(s1 + 0), a11 = _mm256_load_ps(s1 + 8), a12 = _mm256_load_ps(s1 + 16);
      __m256 a20 = _mm256_load_ps(s2 + 0), a21 = _mm256_load_ps(s2 + 8), a22 = _mm256_load_ps(s2 + 16);
      __m256 a30 = _mm256_load_ps(s3 + 0), a31 = _mm256_load_ps(s3 + 8), a32 = _mm256_load_ps(s3 + 16);
      for (int k = 0; k < in; ++k) {
        const float* xk = X + size_t(k) * Ns + c;
        const __m256 x0 = _mm256_load_ps(xk + 0);
        const __m256 x1 = _mm256_load_ps(xk + 8);
        const __m256 x2 = _mm256_load_ps(xk + 16);
        __m256 v = _mm256_broadcast_ss(w0 + k);
        a00 = _mm256_fmadd_ps(v, x0, a00); a01 = _mm256_fmadd_ps(v, x1, a01); a02 = _mm256_fmadd_ps(v, x2, a02);
        v = _mm256_broadcast_ss(w1 + k);
        a10 = _mm256_fmadd_ps(v, x0, a10); a11 = _mm256_fmadd_ps(v, x1, a11); a12 = _mm256_fmadd_ps(v, x2, a12);
        v = _mm256_broadcast_ss(w2 + k);
        a20 = _mm256_fmadd_ps(v, x0, a20); a21 = _mm256_fmadd_ps(v, x1, a21); a22 = _mm256_fmadd_ps(v, x2, a22);
        v = _mm256_broadcast_ss(w3 + k);
        a30 = _mm256_fmadd_ps(v, x0, a30); a31 = _mm256_fmadd_ps(v, x1, a31); a32 = _mm256_fmadd_ps(v, x2, a32);
      }
      float* y0 = Y + size_t(o + 0) * Ns + c;
      float* y1 = Y + size_t(o + 1) * Ns + c;
      float* y2 = Y + size_t(o + 2) * Ns + c;
      float* y3 = Y + size_t(o + 3) * Ns + c;
      _mm256_store_ps(y0 + 0, a00); _mm256_store_ps(y0 + 8, a01); _mm256_store_ps(y0 + 16, a02);
      _mm256_store_ps(y1 + 0, a10); _mm256_store_ps(y1 + 8, a11); _mm256_store_ps(y1 + 16, a12);
      _mm256_store_ps(y2 + 0, a20); _mm256_store_ps(y2 + 8, a21); _mm256_store_ps(y2 + 16, a22);
      _mm256_store_ps(y3 + 0, a30); _mm256_store_ps(y3 + 8, a31); _mm256_store_ps(y3 + 16, a32);
    }
    for (; o < out; ++o) {
      const float* w0 = W + size_t(o) * in;
      const float* s0 = Src + size_t(o) * Ns + c;
      __m256 a00 = _mm256_load_ps(s0 + 0), a01 = _mm256_load_ps(s0 + 8), a02 = _mm256_load_ps(s0 + 16);
      for (int k = 0; k < in; ++k) {
        const float* xk = X + size_t(k) * Ns + c;
        const __m256 v0 = _mm256_broadcast_ss(w0 + k);
        a00 = _mm256_fmadd_ps(v0, _mm256_load_ps(xk + 0), a00);
        a01 = _mm256_fmadd_ps(v0, _mm256_load_ps(xk + 8), a01);
        a02 = _mm256_fmadd_ps(v0, _mm256_load_ps(xk + 16), a02);
      }
      float* y0 = Y + size_t(o) * Ns + c;
      _mm256_store_ps(y0 + 0, a00); _mm256_store_ps(y0 + 8, a01); _mm256_store_ps(y0 + 16, a02);
    }
  }
  for (; c < Nw; c += 8) {
    int o = 0;
    for (; o + 4 <= out; o += 4) {
      const float* w0 = W + size_t(o + 0) * in, *w1 = W + size_t(o + 1) * in;
      const float* w2 = W + size_t(o + 2) * in, *w3 = W + size_t(o + 3) * in;
      __m256 a0 = _mm256_load_ps(Src + size_t(o + 0) * Ns + c);
      __m256 a1 = _mm256_load_ps(Src + size_t(o + 1) * Ns + c);
      __m256 a2 = _mm256_load_ps(Src + size_t(o + 2) * Ns + c);
      __m256 a3 = _mm256_load_ps(Src + size_t(o + 3) * Ns + c);
      for (int k = 0; k < in; ++k) {
        const __m256 x = _mm256_load_ps(X + size_t(k) * Ns + c);
        a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(w0 + k), x, a0);
        a1 = _mm256_fmadd_ps(_mm256_broadcast_ss(w1 + k), x, a1);
        a2 = _mm256_fmadd_ps(_mm256_broadcast_ss(w2 + k), x, a2);
        a3 = _mm256_fmadd_ps(_mm256_broadcast_ss(w3 + k), x, a3);
      }
      _mm256_store_ps(Y + size_t(o + 0) * Ns + c, a0);
      _mm256_store_ps(Y + size_t(o + 1) * Ns + c, a1);
      _mm256_store_ps(Y + size_t(o + 2) * Ns + c, a2);
      _mm256_store_ps(Y + size_t(o + 3) * Ns + c, a3);
    }
    for (; o < out; ++o) {
      const float* w0 = W + size_t(o) * in;
      __m256 a0 = _mm256_load_ps(Src + size_t(o) * Ns + c);
      for (int k = 0; k < in; ++k) a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(w0 + k), _mm256_load_ps(X + size_t(k) * Ns + c), a0);
      _mm256_store_ps(Y + size_t(o) * Ns + c, a0);
    }
  }
}

// Linear panel packing for 3x4 (32-col) AVX2 microkernel:
//   Panels of 3 rows ([in][3]) while (out - o >= 3 && out - o != 4), then panels of 2 ([in][2]),
//   and 1 ([in]) only if out == 1 -> ZERO 1x4 tails for ALL out >= 2 + single linear prefetch stream!
static inline void PackMat32(const float* src, int out, int in, std::vector<float>& dst) {
  dst.resize(size_t(out) * in);
  float* d = dst.data();
  int o = 0;
  for (; o + 3 <= out && (out - o != 4); o += 3) {
    const float* s0 = src + size_t(o + 0) * in;
    const float* s1 = src + size_t(o + 1) * in;
    const float* s2 = src + size_t(o + 2) * in;
    for (int k = 0; k < in; ++k) { *d++ = s0[k]; *d++ = s1[k]; *d++ = s2[k]; }
  }
  for (; o + 2 <= out; o += 2) {
    const float* s0 = src + size_t(o + 0) * in;
    const float* s1 = src + size_t(o + 1) * in;
    for (int k = 0; k < in; ++k) { *d++ = s0[k]; *d++ = s1[k]; }
  }
  if (o < out) std::memcpy(d, src + size_t(o) * in, sizeof(float) * in);
}

static inline void Tile3x4PackedAvx2(const float* __restrict Wp, int hdim,
                                     const float* __restrict X, int c, int Ns, float dst[3][32]) noexcept {
  __m256 a00 = _mm256_setzero_ps(), a01 = a00, a02 = a00, a03 = a00;
  __m256 a10 = a00, a11 = a00, a12 = a00, a13 = a00;
  __m256 a20 = a00, a21 = a00, a22 = a00, a23 = a00;
  for (int k = 0; k < hdim; ++k) {
    const float* xk = X + size_t(k) * Ns + c;
    const __m256 v0 = _mm256_broadcast_ss(Wp + 0);
    const __m256 v1 = _mm256_broadcast_ss(Wp + 1);
    const __m256 v2 = _mm256_broadcast_ss(Wp + 2);
    Wp += 3;
    __m256 x = _mm256_load_ps(xk + 0);
    a00 = _mm256_fmadd_ps(v0, x, a00); a10 = _mm256_fmadd_ps(v1, x, a10); a20 = _mm256_fmadd_ps(v2, x, a20);
    x = _mm256_load_ps(xk + 8);
    a01 = _mm256_fmadd_ps(v0, x, a01); a11 = _mm256_fmadd_ps(v1, x, a11); a21 = _mm256_fmadd_ps(v2, x, a21);
    x = _mm256_load_ps(xk + 16);
    a02 = _mm256_fmadd_ps(v0, x, a02); a12 = _mm256_fmadd_ps(v1, x, a12); a22 = _mm256_fmadd_ps(v2, x, a22);
    x = _mm256_load_ps(xk + 24);
    a03 = _mm256_fmadd_ps(v0, x, a03); a13 = _mm256_fmadd_ps(v1, x, a13); a23 = _mm256_fmadd_ps(v2, x, a23);
  }
  _mm256_store_ps(dst[0] + 0, a00); _mm256_store_ps(dst[0] + 8, a01); _mm256_store_ps(dst[0] + 16, a02); _mm256_store_ps(dst[0] + 24, a03);
  _mm256_store_ps(dst[1] + 0, a10); _mm256_store_ps(dst[1] + 8, a11); _mm256_store_ps(dst[1] + 16, a12); _mm256_store_ps(dst[1] + 24, a13);
  _mm256_store_ps(dst[2] + 0, a20); _mm256_store_ps(dst[2] + 8, a21); _mm256_store_ps(dst[2] + 16, a22); _mm256_store_ps(dst[2] + 24, a23);
}

// Linear-packed 3x4 (32-col) AVX2/FMA Matmul (100% of 11x11 Nw=128 in packed path; exact fallback on 9x9 tail!)
static inline void MatmulPacked32Avx2(const float* __restrict Wp32, const float* __restrict W,
                                      int out, int in, const float* __restrict X, int Nw, int Ns,
                                      float* __restrict Y, bool accum = true) noexcept {
  int c = 0;
  for (; c + 32 <= Nw; c += 32) {
    const float* wp = Wp32;
    int o = 0;
    for (; o + 3 <= out && (out - o != 4); o += 3) {
      float* y0 = Y + size_t(o + 0) * Ns + c;
      float* y1 = Y + size_t(o + 1) * Ns + c;
      float* y2 = Y + size_t(o + 2) * Ns + c;
      __m256 a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23;
      if (accum) {
        a00 = _mm256_load_ps(y0 + 0); a01 = _mm256_load_ps(y0 + 8); a02 = _mm256_load_ps(y0 + 16); a03 = _mm256_load_ps(y0 + 24);
        a10 = _mm256_load_ps(y1 + 0); a11 = _mm256_load_ps(y1 + 8); a12 = _mm256_load_ps(y1 + 16); a13 = _mm256_load_ps(y1 + 24);
        a20 = _mm256_load_ps(y2 + 0); a21 = _mm256_load_ps(y2 + 8); a22 = _mm256_load_ps(y2 + 16); a23 = _mm256_load_ps(y2 + 24);
      } else {
        a00 = a01 = a02 = a03 = _mm256_setzero_ps();
        a10 = a11 = a12 = a13 = _mm256_setzero_ps();
        a20 = a21 = a22 = a23 = _mm256_setzero_ps();
      }
      for (int k = 0; k < in; ++k) {
        const float* xk = X + size_t(k) * Ns + c;
        const __m256 v0 = _mm256_broadcast_ss(wp + 0);
        const __m256 v1 = _mm256_broadcast_ss(wp + 1);
        const __m256 v2 = _mm256_broadcast_ss(wp + 2);
        wp += 3;
        __m256 x = _mm256_load_ps(xk + 0);
        a00 = _mm256_fmadd_ps(v0, x, a00); a10 = _mm256_fmadd_ps(v1, x, a10); a20 = _mm256_fmadd_ps(v2, x, a20);
        x = _mm256_load_ps(xk + 8);
        a01 = _mm256_fmadd_ps(v0, x, a01); a11 = _mm256_fmadd_ps(v1, x, a11); a21 = _mm256_fmadd_ps(v2, x, a21);
        x = _mm256_load_ps(xk + 16);
        a02 = _mm256_fmadd_ps(v0, x, a02); a12 = _mm256_fmadd_ps(v1, x, a12); a22 = _mm256_fmadd_ps(v2, x, a22);
        x = _mm256_load_ps(xk + 24);
        a03 = _mm256_fmadd_ps(v0, x, a03); a13 = _mm256_fmadd_ps(v1, x, a13); a23 = _mm256_fmadd_ps(v2, x, a23);
      }
      _mm256_store_ps(y0 + 0, a00); _mm256_store_ps(y0 + 8, a01); _mm256_store_ps(y0 + 16, a02); _mm256_store_ps(y0 + 24, a03);
      _mm256_store_ps(y1 + 0, a10); _mm256_store_ps(y1 + 8, a11); _mm256_store_ps(y1 + 16, a12); _mm256_store_ps(y1 + 24, a13);
      _mm256_store_ps(y2 + 0, a20); _mm256_store_ps(y2 + 8, a21); _mm256_store_ps(y2 + 16, a22); _mm256_store_ps(y2 + 24, a23);
    }
    for (; o + 2 <= out; o += 2) {
      float* y0 = Y + size_t(o + 0) * Ns + c, *y1 = Y + size_t(o + 1) * Ns + c;
      __m256 a00, a01, a02, a03, a10, a11, a12, a13;
      if (accum) {
        a00 = _mm256_load_ps(y0 + 0); a01 = _mm256_load_ps(y0 + 8); a02 = _mm256_load_ps(y0 + 16); a03 = _mm256_load_ps(y0 + 24);
        a10 = _mm256_load_ps(y1 + 0); a11 = _mm256_load_ps(y1 + 8); a12 = _mm256_load_ps(y1 + 16); a13 = _mm256_load_ps(y1 + 24);
      } else {
        a00 = a01 = a02 = a03 = a10 = a11 = a12 = a13 = _mm256_setzero_ps();
      }
      for (int k = 0; k < in; ++k) {
        const float* xk = X + size_t(k) * Ns + c;
        const __m256 x0 = _mm256_load_ps(xk + 0), x1 = _mm256_load_ps(xk + 8);
        const __m256 x2 = _mm256_load_ps(xk + 16), x3 = _mm256_load_ps(xk + 24);
        const __m256 v0 = _mm256_broadcast_ss(wp + 0), v1 = _mm256_broadcast_ss(wp + 1);
        wp += 2;
        a00 = _mm256_fmadd_ps(v0, x0, a00); a01 = _mm256_fmadd_ps(v0, x1, a01); a02 = _mm256_fmadd_ps(v0, x2, a02); a03 = _mm256_fmadd_ps(v0, x3, a03);
        a10 = _mm256_fmadd_ps(v1, x0, a10); a11 = _mm256_fmadd_ps(v1, x1, a11); a12 = _mm256_fmadd_ps(v1, x2, a12); a13 = _mm256_fmadd_ps(v1, x3, a13);
      }
      _mm256_store_ps(y0 + 0, a00); _mm256_store_ps(y0 + 8, a01); _mm256_store_ps(y0 + 16, a02); _mm256_store_ps(y0 + 24, a03);
      _mm256_store_ps(y1 + 0, a10); _mm256_store_ps(y1 + 8, a11); _mm256_store_ps(y1 + 16, a12); _mm256_store_ps(y1 + 24, a13);
    }
    for (; o < out; ++o) {
      float* y0 = Y + size_t(o) * Ns + c;
      __m256 a00 = accum ? _mm256_load_ps(y0 + 0) : _mm256_setzero_ps();
      __m256 a01 = accum ? _mm256_load_ps(y0 + 8) : _mm256_setzero_ps();
      __m256 a02 = accum ? _mm256_load_ps(y0 + 16) : _mm256_setzero_ps();
      __m256 a03 = accum ? _mm256_load_ps(y0 + 24) : _mm256_setzero_ps();
      for (int k = 0; k < in; ++k) {
        const float* xk = X + size_t(k) * Ns + c;
        const __m256 v0 = _mm256_broadcast_ss(wp + k);
        a00 = _mm256_fmadd_ps(v0, _mm256_load_ps(xk + 0), a00);
        a01 = _mm256_fmadd_ps(v0, _mm256_load_ps(xk + 8), a01);
        a02 = _mm256_fmadd_ps(v0, _mm256_load_ps(xk + 16), a02);
        a03 = _mm256_fmadd_ps(v0, _mm256_load_ps(xk + 24), a03);
      }
      wp += in;
      _mm256_store_ps(y0 + 0, a00); _mm256_store_ps(y0 + 8, a01); _mm256_store_ps(y0 + 16, a02); _mm256_store_ps(y0 + 24, a03);
    }
  }
  if (c < Nw) MatmulAvx2(W, out, in, X + c, Nw - c, Ns, Y + c, accum);
}

// Linear-packed 3x4 (32-col) AVX2/FMA Matmul with per-row bias
static inline void MatmulBiasPacked32Avx2(const float* __restrict Wp32, const float* __restrict W,
                                          const float* __restrict bias, int out, int in,
                                          const float* __restrict X, int Nw, int Ns,
                                          float* __restrict Y) noexcept {
  int c = 0;
  for (; c + 32 <= Nw; c += 32) {
    const float* wp = Wp32;
    int o = 0;
    for (; o + 3 <= out && (out - o != 4); o += 3) {
      __m256 a00 = _mm256_set1_ps(bias[o + 0]), a01 = a00, a02 = a00, a03 = a00;
      __m256 a10 = _mm256_set1_ps(bias[o + 1]), a11 = a10, a12 = a10, a13 = a10;
      __m256 a20 = _mm256_set1_ps(bias[o + 2]), a21 = a20, a22 = a20, a23 = a20;
      for (int k = 0; k < in; ++k) {
        const float* xk = X + size_t(k) * Ns + c;
        const __m256 v0 = _mm256_broadcast_ss(wp + 0);
        const __m256 v1 = _mm256_broadcast_ss(wp + 1);
        const __m256 v2 = _mm256_broadcast_ss(wp + 2);
        wp += 3;
        __m256 x = _mm256_load_ps(xk + 0);
        a00 = _mm256_fmadd_ps(v0, x, a00); a10 = _mm256_fmadd_ps(v1, x, a10); a20 = _mm256_fmadd_ps(v2, x, a20);
        x = _mm256_load_ps(xk + 8);
        a01 = _mm256_fmadd_ps(v0, x, a01); a11 = _mm256_fmadd_ps(v1, x, a11); a21 = _mm256_fmadd_ps(v2, x, a21);
        x = _mm256_load_ps(xk + 16);
        a02 = _mm256_fmadd_ps(v0, x, a02); a12 = _mm256_fmadd_ps(v1, x, a12); a22 = _mm256_fmadd_ps(v2, x, a22);
        x = _mm256_load_ps(xk + 24);
        a03 = _mm256_fmadd_ps(v0, x, a03); a13 = _mm256_fmadd_ps(v1, x, a13); a23 = _mm256_fmadd_ps(v2, x, a23);
      }
      float* y0 = Y + size_t(o + 0) * Ns + c, *y1 = Y + size_t(o + 1) * Ns + c, *y2 = Y + size_t(o + 2) * Ns + c;
      _mm256_store_ps(y0 + 0, a00); _mm256_store_ps(y0 + 8, a01); _mm256_store_ps(y0 + 16, a02); _mm256_store_ps(y0 + 24, a03);
      _mm256_store_ps(y1 + 0, a10); _mm256_store_ps(y1 + 8, a11); _mm256_store_ps(y1 + 16, a12); _mm256_store_ps(y1 + 24, a13);
      _mm256_store_ps(y2 + 0, a20); _mm256_store_ps(y2 + 8, a21); _mm256_store_ps(y2 + 16, a22); _mm256_store_ps(y2 + 24, a23);
    }
    for (; o + 2 <= out; o += 2) {
      __m256 a00 = _mm256_set1_ps(bias[o + 0]), a01 = a00, a02 = a00, a03 = a00;
      __m256 a10 = _mm256_set1_ps(bias[o + 1]), a11 = a10, a12 = a10, a13 = a10;
      for (int k = 0; k < in; ++k) {
        const float* xk = X + size_t(k) * Ns + c;
        const __m256 x0 = _mm256_load_ps(xk + 0), x1 = _mm256_load_ps(xk + 8);
        const __m256 x2 = _mm256_load_ps(xk + 16), x3 = _mm256_load_ps(xk + 24);
        const __m256 v0 = _mm256_broadcast_ss(wp + 0), v1 = _mm256_broadcast_ss(wp + 1);
        wp += 2;
        a00 = _mm256_fmadd_ps(v0, x0, a00); a01 = _mm256_fmadd_ps(v0, x1, a01); a02 = _mm256_fmadd_ps(v0, x2, a02); a03 = _mm256_fmadd_ps(v0, x3, a03);
        a10 = _mm256_fmadd_ps(v1, x0, a10); a11 = _mm256_fmadd_ps(v1, x1, a11); a12 = _mm256_fmadd_ps(v1, x2, a12); a13 = _mm256_fmadd_ps(v1, x3, a13);
      }
      float* y0 = Y + size_t(o + 0) * Ns + c, *y1 = Y + size_t(o + 1) * Ns + c;
      _mm256_store_ps(y0 + 0, a00); _mm256_store_ps(y0 + 8, a01); _mm256_store_ps(y0 + 16, a02); _mm256_store_ps(y0 + 24, a03);
      _mm256_store_ps(y1 + 0, a10); _mm256_store_ps(y1 + 8, a11); _mm256_store_ps(y1 + 16, a12); _mm256_store_ps(y1 + 24, a13);
    }
    for (; o < out; ++o) {
      __m256 a00 = _mm256_set1_ps(bias[o]), a01 = a00, a02 = a00, a03 = a00;
      for (int k = 0; k < in; ++k) {
        const float* xk = X + size_t(k) * Ns + c;
        const __m256 v0 = _mm256_broadcast_ss(wp + k);
        a00 = _mm256_fmadd_ps(v0, _mm256_load_ps(xk + 0), a00);
        a01 = _mm256_fmadd_ps(v0, _mm256_load_ps(xk + 8), a01);
        a02 = _mm256_fmadd_ps(v0, _mm256_load_ps(xk + 16), a02);
        a03 = _mm256_fmadd_ps(v0, _mm256_load_ps(xk + 24), a03);
      }
      wp += in;
      float* y0 = Y + size_t(o) * Ns + c;
      _mm256_store_ps(y0 + 0, a00); _mm256_store_ps(y0 + 8, a01); _mm256_store_ps(y0 + 16, a02); _mm256_store_ps(y0 + 24, a03);
    }
  }
  if (c < Nw) MatmulBiasAvx2(W, bias, out, in, X + c, Nw - c, Ns, Y + c);
}

// Linear-packed 3x4 (32-col) AVX2/FMA Matmul initializing accumulators from Src[out, Ns]:
//   Y[out, Ns] = Src[out, Ns] + W[out, in] @ X[in, Ns]
static inline void MatmulFromSrcPacked32Avx2(const float* __restrict Wp32, const float* __restrict W,
                                             int out, int in, const float* __restrict X,
                                             const float* __restrict Src, int Nw, int Ns,
                                             float* __restrict Y) noexcept {
  int c = 0;
  for (; c + 32 <= Nw; c += 32) {
    const float* wp = Wp32;
    int o = 0;
    for (; o + 3 <= out && (out - o != 4); o += 3) {
      const float* s0 = Src + size_t(o + 0) * Ns + c;
      const float* s1 = Src + size_t(o + 1) * Ns + c;
      const float* s2 = Src + size_t(o + 2) * Ns + c;
      __m256 a00 = _mm256_load_ps(s0 + 0), a01 = _mm256_load_ps(s0 + 8), a02 = _mm256_load_ps(s0 + 16), a03 = _mm256_load_ps(s0 + 24);
      __m256 a10 = _mm256_load_ps(s1 + 0), a11 = _mm256_load_ps(s1 + 8), a12 = _mm256_load_ps(s1 + 16), a13 = _mm256_load_ps(s1 + 24);
      __m256 a20 = _mm256_load_ps(s2 + 0), a21 = _mm256_load_ps(s2 + 8), a22 = _mm256_load_ps(s2 + 16), a23 = _mm256_load_ps(s2 + 24);
      for (int k = 0; k < in; ++k) {
        const float* xk = X + size_t(k) * Ns + c;
        const __m256 v0 = _mm256_broadcast_ss(wp + 0);
        const __m256 v1 = _mm256_broadcast_ss(wp + 1);
        const __m256 v2 = _mm256_broadcast_ss(wp + 2);
        wp += 3;
        __m256 x = _mm256_load_ps(xk + 0);
        a00 = _mm256_fmadd_ps(v0, x, a00); a10 = _mm256_fmadd_ps(v1, x, a10); a20 = _mm256_fmadd_ps(v2, x, a20);
        x = _mm256_load_ps(xk + 8);
        a01 = _mm256_fmadd_ps(v0, x, a01); a11 = _mm256_fmadd_ps(v1, x, a11); a21 = _mm256_fmadd_ps(v2, x, a21);
        x = _mm256_load_ps(xk + 16);
        a02 = _mm256_fmadd_ps(v0, x, a02); a12 = _mm256_fmadd_ps(v1, x, a12); a22 = _mm256_fmadd_ps(v2, x, a22);
        x = _mm256_load_ps(xk + 24);
        a03 = _mm256_fmadd_ps(v0, x, a03); a13 = _mm256_fmadd_ps(v1, x, a13); a23 = _mm256_fmadd_ps(v2, x, a23);
      }
      float* y0 = Y + size_t(o + 0) * Ns + c;
      float* y1 = Y + size_t(o + 1) * Ns + c;
      float* y2 = Y + size_t(o + 2) * Ns + c;
      _mm256_store_ps(y0 + 0, a00); _mm256_store_ps(y0 + 8, a01); _mm256_store_ps(y0 + 16, a02); _mm256_store_ps(y0 + 24, a03);
      _mm256_store_ps(y1 + 0, a10); _mm256_store_ps(y1 + 8, a11); _mm256_store_ps(y1 + 16, a12); _mm256_store_ps(y1 + 24, a13);
      _mm256_store_ps(y2 + 0, a20); _mm256_store_ps(y2 + 8, a21); _mm256_store_ps(y2 + 16, a22); _mm256_store_ps(y2 + 24, a23);
    }
    for (; o + 2 <= out; o += 2) {
      const float* s0 = Src + size_t(o + 0) * Ns + c, *s1 = Src + size_t(o + 1) * Ns + c;
      __m256 a00 = _mm256_load_ps(s0 + 0), a01 = _mm256_load_ps(s0 + 8), a02 = _mm256_load_ps(s0 + 16), a03 = _mm256_load_ps(s0 + 24);
      __m256 a10 = _mm256_load_ps(s1 + 0), a11 = _mm256_load_ps(s1 + 8), a12 = _mm256_load_ps(s1 + 16), a13 = _mm256_load_ps(s1 + 24);
      for (int k = 0; k < in; ++k) {
        const float* xk = X + size_t(k) * Ns + c;
        const __m256 x0 = _mm256_load_ps(xk + 0), x1 = _mm256_load_ps(xk + 8);
        const __m256 x2 = _mm256_load_ps(xk + 16), x3 = _mm256_load_ps(xk + 24);
        const __m256 v0 = _mm256_broadcast_ss(wp + 0), v1 = _mm256_broadcast_ss(wp + 1);
        wp += 2;
        a00 = _mm256_fmadd_ps(v0, x0, a00); a01 = _mm256_fmadd_ps(v0, x1, a01); a02 = _mm256_fmadd_ps(v0, x2, a02); a03 = _mm256_fmadd_ps(v0, x3, a03);
        a10 = _mm256_fmadd_ps(v1, x0, a10); a11 = _mm256_fmadd_ps(v1, x1, a11); a12 = _mm256_fmadd_ps(v1, x2, a12); a13 = _mm256_fmadd_ps(v1, x3, a13);
      }
      float* y0 = Y + size_t(o + 0) * Ns + c, *y1 = Y + size_t(o + 1) * Ns + c;
      _mm256_store_ps(y0 + 0, a00); _mm256_store_ps(y0 + 8, a01); _mm256_store_ps(y0 + 16, a02); _mm256_store_ps(y0 + 24, a03);
      _mm256_store_ps(y1 + 0, a10); _mm256_store_ps(y1 + 8, a11); _mm256_store_ps(y1 + 16, a12); _mm256_store_ps(y1 + 24, a13);
    }
    for (; o < out; ++o) {
      const float* s0 = Src + size_t(o) * Ns + c;
      __m256 a00 = _mm256_load_ps(s0 + 0), a01 = _mm256_load_ps(s0 + 8), a02 = _mm256_load_ps(s0 + 16), a03 = _mm256_load_ps(s0 + 24);
      for (int k = 0; k < in; ++k) {
        const float* xk = X + size_t(k) * Ns + c;
        const __m256 v0 = _mm256_broadcast_ss(wp + k);
        a00 = _mm256_fmadd_ps(v0, _mm256_load_ps(xk + 0), a00);
        a01 = _mm256_fmadd_ps(v0, _mm256_load_ps(xk + 8), a01);
        a02 = _mm256_fmadd_ps(v0, _mm256_load_ps(xk + 16), a02);
        a03 = _mm256_fmadd_ps(v0, _mm256_load_ps(xk + 24), a03);
      }
      wp += in;
      float* y0 = Y + size_t(o) * Ns + c;
      _mm256_store_ps(y0 + 0, a00); _mm256_store_ps(y0 + 8, a01); _mm256_store_ps(y0 + 16, a02); _mm256_store_ps(y0 + 24, a03);
    }
  }
  if (c < Nw) MatmulFromSrcAvx2(W, out, in, X + c, Src + c, Nw - c, Ns, Y + c);
}

// AVX2-vectorized small matrix-vector multiply y[out] = (bias ? bias[o] : 0) + W[out, in] @ x[in]
static inline void MatVecAvx2(const float* __restrict W, const float* __restrict bias,
                              int out, int in, const float* __restrict x, float* __restrict y) noexcept {
  int o = 0;
  for (; o + 4 <= out; o += 4) {
    const float* w0 = W + size_t(o + 0) * in;
    const float* w1 = W + size_t(o + 1) * in;
    const float* w2 = W + size_t(o + 2) * in;
    const float* w3 = W + size_t(o + 3) * in;
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    int k = 0;
    for (; k + 8 <= in; k += 8) {
      const __m256 vx = _mm256_loadu_ps(x + k);
      a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + k), vx, a0);
      a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + k), vx, a1);
      a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + k), vx, a2);
      a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + k), vx, a3);
    }
    float s0 = HSum256(a0) + (bias ? bias[o + 0] : 0.0f);
    float s1 = HSum256(a1) + (bias ? bias[o + 1] : 0.0f);
    float s2 = HSum256(a2) + (bias ? bias[o + 2] : 0.0f);
    float s3 = HSum256(a3) + (bias ? bias[o + 3] : 0.0f);
    for (; k < in; ++k) {
      const float vx = x[k];
      s0 += w0[k] * vx; s1 += w1[k] * vx; s2 += w2[k] * vx; s3 += w3[k] * vx;
    }
    y[o + 0] = s0; y[o + 1] = s1; y[o + 2] = s2; y[o + 3] = s3;
  }
  for (; o < out; ++o) {
    const float* w0 = W + size_t(o) * in;
    __m256 a0 = _mm256_setzero_ps();
    int k = 0;
    for (; k + 8 <= in; k += 8) a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + k), _mm256_loadu_ps(x + k), a0);
    float s0 = HSum256(a0) + (bias ? bias[o] : 0.0f);
    for (; k < in; ++k) s0 += w0[k] * x[k];
    y[o] = s0;
  }
}

static inline void Tile2x4PackedAvx2(const float* __restrict Wp, int hdim,
                                     const float* __restrict X, int c, int Ns, float dst[2][32]) noexcept {
  __m256 a00 = _mm256_setzero_ps(), a01 = a00, a02 = a00, a03 = a00;
  __m256 a10 = a00, a11 = a00, a12 = a00, a13 = a00;
  for (int k = 0; k < hdim; ++k) {
    const float* xk = X + size_t(k) * Ns + c;
    const __m256 x0 = _mm256_load_ps(xk + 0), x1 = _mm256_load_ps(xk + 8);
    const __m256 x2 = _mm256_load_ps(xk + 16), x3 = _mm256_load_ps(xk + 24);
    const __m256 v0 = _mm256_broadcast_ss(Wp + 0), v1 = _mm256_broadcast_ss(Wp + 1);
    Wp += 2;
    a00 = _mm256_fmadd_ps(v0, x0, a00); a01 = _mm256_fmadd_ps(v0, x1, a01); a02 = _mm256_fmadd_ps(v0, x2, a02); a03 = _mm256_fmadd_ps(v0, x3, a03);
    a10 = _mm256_fmadd_ps(v1, x0, a10); a11 = _mm256_fmadd_ps(v1, x1, a11); a12 = _mm256_fmadd_ps(v1, x2, a12); a13 = _mm256_fmadd_ps(v1, x3, a13);
  }
  _mm256_store_ps(dst[0] + 0, a00); _mm256_store_ps(dst[0] + 8, a01); _mm256_store_ps(dst[0] + 16, a02); _mm256_store_ps(dst[0] + 24, a03);
  _mm256_store_ps(dst[1] + 0, a10); _mm256_store_ps(dst[1] + 8, a11); _mm256_store_ps(dst[1] + 16, a12); _mm256_store_ps(dst[1] + 24, a13);
}

// Helpers: register-blocked 3x4 / 2x4 / 1x4 FMA tiles (32 cols -> 4 passes on 11x11, 0 tail!)
static inline void Tile3x4Avx2(const float* __restrict W, int o, int hdim,
                               const float* __restrict X, int c, int Ns, float dst[3][32]) noexcept {
  const float* w0 = W + size_t(o + 0) * hdim;
  const float* w1 = W + size_t(o + 1) * hdim;
  const float* w2 = W + size_t(o + 2) * hdim;
  __m256 a00 = _mm256_setzero_ps(), a01 = a00, a02 = a00, a03 = a00;
  __m256 a10 = a00, a11 = a00, a12 = a00, a13 = a00;
  __m256 a20 = a00, a21 = a00, a22 = a00, a23 = a00;
  for (int k = 0; k < hdim; ++k) {
    const float* xk = X + size_t(k) * Ns + c;
    const __m256 v0 = _mm256_broadcast_ss(w0 + k);
    const __m256 v1 = _mm256_broadcast_ss(w1 + k);
    const __m256 v2 = _mm256_broadcast_ss(w2 + k);
    __m256 x = _mm256_load_ps(xk + 0);
    a00 = _mm256_fmadd_ps(v0, x, a00); a10 = _mm256_fmadd_ps(v1, x, a10); a20 = _mm256_fmadd_ps(v2, x, a20);
    x = _mm256_load_ps(xk + 8);
    a01 = _mm256_fmadd_ps(v0, x, a01); a11 = _mm256_fmadd_ps(v1, x, a11); a21 = _mm256_fmadd_ps(v2, x, a21);
    x = _mm256_load_ps(xk + 16);
    a02 = _mm256_fmadd_ps(v0, x, a02); a12 = _mm256_fmadd_ps(v1, x, a12); a22 = _mm256_fmadd_ps(v2, x, a22);
    x = _mm256_load_ps(xk + 24);
    a03 = _mm256_fmadd_ps(v0, x, a03); a13 = _mm256_fmadd_ps(v1, x, a13); a23 = _mm256_fmadd_ps(v2, x, a23);
  }
  _mm256_store_ps(dst[0] + 0, a00); _mm256_store_ps(dst[0] + 8, a01); _mm256_store_ps(dst[0] + 16, a02); _mm256_store_ps(dst[0] + 24, a03);
  _mm256_store_ps(dst[1] + 0, a10); _mm256_store_ps(dst[1] + 8, a11); _mm256_store_ps(dst[1] + 16, a12); _mm256_store_ps(dst[1] + 24, a13);
  _mm256_store_ps(dst[2] + 0, a20); _mm256_store_ps(dst[2] + 8, a21); _mm256_store_ps(dst[2] + 16, a22); _mm256_store_ps(dst[2] + 24, a23);
}

static inline void Tile2x4Avx2(const float* __restrict W, int o, int hdim,
                               const float* __restrict X, int c, int Ns, float dst[2][32]) noexcept {
  const float* w0 = W + size_t(o + 0) * hdim, *w1 = W + size_t(o + 1) * hdim;
  __m256 a00 = _mm256_setzero_ps(), a01 = a00, a02 = a00, a03 = a00;
  __m256 a10 = a00, a11 = a00, a12 = a00, a13 = a00;
  for (int k = 0; k < hdim; ++k) {
    const float* xk = X + size_t(k) * Ns + c;
    const __m256 x0 = _mm256_load_ps(xk + 0), x1 = _mm256_load_ps(xk + 8);
    const __m256 x2 = _mm256_load_ps(xk + 16), x3 = _mm256_load_ps(xk + 24);
    const __m256 v0 = _mm256_broadcast_ss(w0 + k), v1 = _mm256_broadcast_ss(w1 + k);
    a00 = _mm256_fmadd_ps(v0, x0, a00); a01 = _mm256_fmadd_ps(v0, x1, a01); a02 = _mm256_fmadd_ps(v0, x2, a02); a03 = _mm256_fmadd_ps(v0, x3, a03);
    a10 = _mm256_fmadd_ps(v1, x0, a10); a11 = _mm256_fmadd_ps(v1, x1, a11); a12 = _mm256_fmadd_ps(v1, x2, a12); a13 = _mm256_fmadd_ps(v1, x3, a13);
  }
  _mm256_store_ps(dst[0] + 0, a00); _mm256_store_ps(dst[0] + 8, a01); _mm256_store_ps(dst[0] + 16, a02); _mm256_store_ps(dst[0] + 24, a03);
  _mm256_store_ps(dst[1] + 0, a10); _mm256_store_ps(dst[1] + 8, a11); _mm256_store_ps(dst[1] + 16, a12); _mm256_store_ps(dst[1] + 24, a13);
}

static inline void Tile1x4Avx2(const float* __restrict W, int o, int hdim,
                               const float* __restrict X, int c, int Ns, float dst[32]) noexcept {
  const float* w0 = W + size_t(o) * hdim;
  __m256 a00 = _mm256_setzero_ps(), a01 = a00, a02 = a00, a03 = a00;
  for (int k = 0; k < hdim; ++k) {
    const float* xk = X + size_t(k) * Ns + c;
    const __m256 v0 = _mm256_broadcast_ss(w0 + k);
    a00 = _mm256_fmadd_ps(v0, _mm256_load_ps(xk + 0), a00);
    a01 = _mm256_fmadd_ps(v0, _mm256_load_ps(xk + 8), a01);
    a02 = _mm256_fmadd_ps(v0, _mm256_load_ps(xk + 16), a02);
    a03 = _mm256_fmadd_ps(v0, _mm256_load_ps(xk + 24), a03);
  }
  _mm256_store_ps(dst + 0, a00); _mm256_store_ps(dst + 8, a01); _mm256_store_ps(dst + 16, a02); _mm256_store_ps(dst + 24, a03);
}

// Helper: register-blocked 4x3 FMA tile W[o..o+3, 0..hdim-1] @ X[0..hdim-1, c..c+23] -> dst[4][24]
static inline void Tile4x3Avx2(const float* __restrict W, int o, int hdim,
                               const float* __restrict X, int c, int Ns, float dst[4][24]) noexcept {
  const float* w0 = W + size_t(o + 0) * hdim;
  const float* w1 = W + size_t(o + 1) * hdim;
  const float* w2 = W + size_t(o + 2) * hdim;
  const float* w3 = W + size_t(o + 3) * hdim;
  __m256 a00 = _mm256_setzero_ps(), a01 = a00, a02 = a00;
  __m256 a10 = a00, a11 = a00, a12 = a00;
  __m256 a20 = a00, a21 = a00, a22 = a00;
  __m256 a30 = a00, a31 = a00, a32 = a00;
  for (int k = 0; k < hdim; ++k) {
    const float* xk = X + size_t(k) * Ns + c;
    const __m256 x0 = _mm256_load_ps(xk + 0), x1 = _mm256_load_ps(xk + 8), x2 = _mm256_load_ps(xk + 16);
    __m256 v = _mm256_broadcast_ss(w0 + k);
    a00 = _mm256_fmadd_ps(v, x0, a00); a01 = _mm256_fmadd_ps(v, x1, a01); a02 = _mm256_fmadd_ps(v, x2, a02);
    v = _mm256_broadcast_ss(w1 + k);
    a10 = _mm256_fmadd_ps(v, x0, a10); a11 = _mm256_fmadd_ps(v, x1, a11); a12 = _mm256_fmadd_ps(v, x2, a12);
    v = _mm256_broadcast_ss(w2 + k);
    a20 = _mm256_fmadd_ps(v, x0, a20); a21 = _mm256_fmadd_ps(v, x1, a21); a22 = _mm256_fmadd_ps(v, x2, a22);
    v = _mm256_broadcast_ss(w3 + k);
    a30 = _mm256_fmadd_ps(v, x0, a30); a31 = _mm256_fmadd_ps(v, x1, a31); a32 = _mm256_fmadd_ps(v, x2, a32);
  }
  _mm256_store_ps(dst[0] + 0, a00); _mm256_store_ps(dst[0] + 8, a01); _mm256_store_ps(dst[0] + 16, a02);
  _mm256_store_ps(dst[1] + 0, a10); _mm256_store_ps(dst[1] + 8, a11); _mm256_store_ps(dst[1] + 16, a12);
  _mm256_store_ps(dst[2] + 0, a20); _mm256_store_ps(dst[2] + 8, a21); _mm256_store_ps(dst[2] + 16, a22);
  _mm256_store_ps(dst[3] + 0, a30); _mm256_store_ps(dst[3] + 8, a31); _mm256_store_ps(dst[3] + 16, a32);
}

// Helper: register-blocked 4x1 FMA tile W[o..o+3, 0..hdim-1] @ X[0..hdim-1, c..c+7] -> dst[4][8]
static inline void Tile4x1Avx2(const float* __restrict W, int o, int hdim,
                               const float* __restrict X, int c, int Ns, float dst[4][8]) noexcept {
  const float* w0 = W + size_t(o + 0) * hdim;
  const float* w1 = W + size_t(o + 1) * hdim;
  const float* w2 = W + size_t(o + 2) * hdim;
  const float* w3 = W + size_t(o + 3) * hdim;
  __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
  for (int k = 0; k < hdim; ++k) {
    const __m256 x = _mm256_load_ps(X + size_t(k) * Ns + c);
    a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(w0 + k), x, a0);
    a1 = _mm256_fmadd_ps(_mm256_broadcast_ss(w1 + k), x, a1);
    a2 = _mm256_fmadd_ps(_mm256_broadcast_ss(w2 + k), x, a2);
    a3 = _mm256_fmadd_ps(_mm256_broadcast_ss(w3 + k), x, a3);
  }
  _mm256_store_ps(dst[0], a0); _mm256_store_ps(dst[1], a1);
  _mm256_store_ps(dst[2], a2); _mm256_store_ps(dst[3], a3);
}

// Forward declarations for 9x9 tail fallback
static inline void PairProjAvx2(const float* __restrict Wp, const float* __restrict Wm,
                                int out, int hdim, const float* __restrict xp, const float* __restrict xm,
                                int Nw, int Ns, float* __restrict a, float* __restrict b) noexcept;
static inline void FusedPairOddOddDownAvx2(const float* __restrict W1p, const float* __restrict W1m,
                                           const float* __restrict W2p, const float* __restrict W2m,
                                           int hid, int hdim, const float* __restrict xp, const float* __restrict xm,
                                           const float* __restrict Wdp, const float* __restrict Wdm, int dy,
                                           int Nw, int Ns, float* __restrict Yp, float* __restrict Ym) noexcept;

// Linear-packed PairProj: a = Wp @ xp + Wm @ xm, b = Wp @ xp - Wm @ xm (100% packed on 11x11!)
static inline void PairProjPacked32Avx2(const float* __restrict Wp32, const float* __restrict Wm32,
                                        const float* __restrict Wp, const float* __restrict Wm,
                                        int out, int hdim, const float* __restrict xp, const float* __restrict xm,
                                        int Nw, int Ns, float* __restrict a, float* __restrict b) noexcept {
  int c = 0;
  for (; c + 32 <= Nw; c += 32) {
    const float* pp = Wp32;
    const float* pm = Wm32;
    int o = 0;
    for (; o + 3 <= out && (out - o != 4); o += 3) {
      alignas(32) float tp[3][32], tm[3][32];
      Tile3x4PackedAvx2(pp, hdim, xp, c, Ns, tp); pp += size_t(3) * hdim;
      Tile3x4PackedAvx2(pm, hdim, xm, c, Ns, tm); pm += size_t(3) * hdim;
      for (int r = 0; r < 3; ++r) {
        float* ao = a + size_t(o + r) * Ns + c;
        float* bo = b + size_t(o + r) * Ns + c;
        for (int v = 0; v < 32; v += 8) {
          const __m256 p = _mm256_load_ps(tp[r] + v), q = _mm256_load_ps(tm[r] + v);
          _mm256_store_ps(ao + v, _mm256_add_ps(p, q));
          _mm256_store_ps(bo + v, _mm256_sub_ps(p, q));
        }
      }
    }
    for (; o + 2 <= out; o += 2) {
      alignas(32) float tp[2][32], tm[2][32];
      Tile2x4PackedAvx2(pp, hdim, xp, c, Ns, tp); pp += size_t(2) * hdim;
      Tile2x4PackedAvx2(pm, hdim, xm, c, Ns, tm); pm += size_t(2) * hdim;
      for (int r = 0; r < 2; ++r) {
        float* ao = a + size_t(o + r) * Ns + c;
        float* bo = b + size_t(o + r) * Ns + c;
        for (int v = 0; v < 32; v += 8) {
          const __m256 p = _mm256_load_ps(tp[r] + v), q = _mm256_load_ps(tm[r] + v);
          _mm256_store_ps(ao + v, _mm256_add_ps(p, q));
          _mm256_store_ps(bo + v, _mm256_sub_ps(p, q));
        }
      }
    }
    for (; o < out; ++o) {
      alignas(32) float tp[32], tm[32];
      Tile1x4Avx2(Wp, o, hdim, xp, c, Ns, tp);
      Tile1x4Avx2(Wm, o, hdim, xm, c, Ns, tm);
      float* ao = a + size_t(o) * Ns + c;
      float* bo = b + size_t(o) * Ns + c;
      for (int v = 0; v < 32; v += 8) {
        const __m256 p = _mm256_load_ps(tp + v), q = _mm256_load_ps(tm + v);
        _mm256_store_ps(ao + v, _mm256_add_ps(p, q));
        _mm256_store_ps(bo + v, _mm256_sub_ps(p, q));
      }
    }
  }
  if (c < Nw) PairProjAvx2(Wp, Wm, out, hdim, xp + c, xm + c, Nw - c, Ns, a + c, b + c);
}

// Compute a = Wp @ xp + Wm @ xm, b = Wp @ xp - Wm @ xm (L1d-tiled 3x4 32-col + 4x3 24-col)
static inline void PairProjAvx2(const float* __restrict Wp, const float* __restrict Wm,
                                int out, int hdim, const float* __restrict xp, const float* __restrict xm,
                                int Nw, int Ns, float* __restrict a, float* __restrict b) noexcept {
  int c = 0;
  for (; c + 32 <= Nw; c += 32) {
    int o = 0;
    for (; o + 3 <= out && (out - o != 4); o += 3) {
      alignas(32) float tp[3][32], tm[3][32];
      Tile3x4Avx2(Wp, o, hdim, xp, c, Ns, tp);
      Tile3x4Avx2(Wm, o, hdim, xm, c, Ns, tm);
      for (int r = 0; r < 3; ++r) {
        float* ao = a + size_t(o + r) * Ns + c;
        float* bo = b + size_t(o + r) * Ns + c;
        for (int v = 0; v < 32; v += 8) {
          const __m256 p = _mm256_load_ps(tp[r] + v), q = _mm256_load_ps(tm[r] + v);
          _mm256_store_ps(ao + v, _mm256_add_ps(p, q));
          _mm256_store_ps(bo + v, _mm256_sub_ps(p, q));
        }
      }
    }
    for (; o + 2 <= out; o += 2) {
      alignas(32) float tp[2][32], tm[2][32];
      Tile2x4Avx2(Wp, o, hdim, xp, c, Ns, tp);
      Tile2x4Avx2(Wm, o, hdim, xm, c, Ns, tm);
      for (int r = 0; r < 2; ++r) {
        float* ao = a + size_t(o + r) * Ns + c;
        float* bo = b + size_t(o + r) * Ns + c;
        for (int v = 0; v < 32; v += 8) {
          const __m256 p = _mm256_load_ps(tp[r] + v), q = _mm256_load_ps(tm[r] + v);
          _mm256_store_ps(ao + v, _mm256_add_ps(p, q));
          _mm256_store_ps(bo + v, _mm256_sub_ps(p, q));
        }
      }
    }
    for (; o < out; ++o) {
      alignas(32) float tp[32], tm[32];
      Tile1x4Avx2(Wp, o, hdim, xp, c, Ns, tp);
      Tile1x4Avx2(Wm, o, hdim, xm, c, Ns, tm);
      float* ao = a + size_t(o) * Ns + c;
      float* bo = b + size_t(o) * Ns + c;
      for (int v = 0; v < 32; v += 8) {
        const __m256 p = _mm256_load_ps(tp + v), q = _mm256_load_ps(tm + v);
        _mm256_store_ps(ao + v, _mm256_add_ps(p, q));
        _mm256_store_ps(bo + v, _mm256_sub_ps(p, q));
      }
    }
  }
  for (; c + 24 <= Nw; c += 24) {
    int o = 0;
    for (; o + 4 <= out; o += 4) {
      alignas(32) float tp[4][24], tm[4][24];
      Tile4x3Avx2(Wp, o, hdim, xp, c, Ns, tp);
      Tile4x3Avx2(Wm, o, hdim, xm, c, Ns, tm);
      for (int r = 0; r < 4; ++r) {
        float* ao = a + size_t(o + r) * Ns + c;
        float* bo = b + size_t(o + r) * Ns + c;
        for (int v = 0; v < 24; v += 8) {
          const __m256 p = _mm256_load_ps(tp[r] + v), q = _mm256_load_ps(tm[r] + v);
          _mm256_store_ps(ao + v, _mm256_add_ps(p, q));
          _mm256_store_ps(bo + v, _mm256_sub_ps(p, q));
        }
      }
    }
    for (; o < out; ++o) {
      const float* wp0 = Wp + size_t(o) * hdim;
      const float* wm0 = Wm + size_t(o) * hdim;
      __m256 p0 = _mm256_setzero_ps(), p1 = p0, p2 = p0;
      __m256 q0 = p0, q1 = p0, q2 = p0;
      for (int k = 0; k < hdim; ++k) {
        const float* xkp = xp + size_t(k) * Ns + c, *xkm = xm + size_t(k) * Ns + c;
        const __m256 vp = _mm256_broadcast_ss(wp0 + k), vm = _mm256_broadcast_ss(wm0 + k);
        p0 = _mm256_fmadd_ps(vp, _mm256_load_ps(xkp + 0),  p0); q0 = _mm256_fmadd_ps(vm, _mm256_load_ps(xkm + 0),  q0);
        p1 = _mm256_fmadd_ps(vp, _mm256_load_ps(xkp + 8),  p1); q1 = _mm256_fmadd_ps(vm, _mm256_load_ps(xkm + 8),  q1);
        p2 = _mm256_fmadd_ps(vp, _mm256_load_ps(xkp + 16), p2); q2 = _mm256_fmadd_ps(vm, _mm256_load_ps(xkm + 16), q2);
      }
      float* ao = a + size_t(o) * Ns + c;
      float* bo = b + size_t(o) * Ns + c;
      _mm256_store_ps(ao + 0,  _mm256_add_ps(p0, q0)); _mm256_store_ps(bo + 0,  _mm256_sub_ps(p0, q0));
      _mm256_store_ps(ao + 8,  _mm256_add_ps(p1, q1)); _mm256_store_ps(bo + 8,  _mm256_sub_ps(p1, q1));
      _mm256_store_ps(ao + 16, _mm256_add_ps(p2, q2)); _mm256_store_ps(bo + 16, _mm256_sub_ps(p2, q2));
    }
  }
  for (; c < Nw; c += 8) {
    int o = 0;
    for (; o + 4 <= out; o += 4) {
      const float* wp0 = Wp + size_t(o + 0) * hdim, *wp1 = Wp + size_t(o + 1) * hdim;
      const float* wp2 = Wp + size_t(o + 2) * hdim, *wp3 = Wp + size_t(o + 3) * hdim;
      const float* wm0 = Wm + size_t(o + 0) * hdim, *wm1 = Wm + size_t(o + 1) * hdim;
      const float* wm2 = Wm + size_t(o + 2) * hdim, *wm3 = Wm + size_t(o + 3) * hdim;
      __m256 p0 = _mm256_setzero_ps(), p1 = p0, p2 = p0, p3 = p0;
      __m256 q0 = p0, q1 = p0, q2 = p0, q3 = p0;
      for (int k = 0; k < hdim; ++k) {
        const __m256 x0 = _mm256_load_ps(xp + size_t(k) * Ns + c);
        const __m256 x1 = _mm256_load_ps(xm + size_t(k) * Ns + c);
        p0 = _mm256_fmadd_ps(_mm256_broadcast_ss(wp0 + k), x0, p0);
        p1 = _mm256_fmadd_ps(_mm256_broadcast_ss(wp1 + k), x0, p1);
        p2 = _mm256_fmadd_ps(_mm256_broadcast_ss(wp2 + k), x0, p2);
        p3 = _mm256_fmadd_ps(_mm256_broadcast_ss(wp3 + k), x0, p3);
        q0 = _mm256_fmadd_ps(_mm256_broadcast_ss(wm0 + k), x1, q0);
        q1 = _mm256_fmadd_ps(_mm256_broadcast_ss(wm1 + k), x1, q1);
        q2 = _mm256_fmadd_ps(_mm256_broadcast_ss(wm2 + k), x1, q2);
        q3 = _mm256_fmadd_ps(_mm256_broadcast_ss(wm3 + k), x1, q3);
      }
      _mm256_store_ps(a + size_t(o + 0) * Ns + c, _mm256_add_ps(p0, q0)); _mm256_store_ps(b + size_t(o + 0) * Ns + c, _mm256_sub_ps(p0, q0));
      _mm256_store_ps(a + size_t(o + 1) * Ns + c, _mm256_add_ps(p1, q1)); _mm256_store_ps(b + size_t(o + 1) * Ns + c, _mm256_sub_ps(p1, q1));
      _mm256_store_ps(a + size_t(o + 2) * Ns + c, _mm256_add_ps(p2, q2)); _mm256_store_ps(b + size_t(o + 2) * Ns + c, _mm256_sub_ps(p2, q2));
      _mm256_store_ps(a + size_t(o + 3) * Ns + c, _mm256_add_ps(p3, q3)); _mm256_store_ps(b + size_t(o + 3) * Ns + c, _mm256_sub_ps(p3, q3));
    }
    for (; o < out; ++o) {
      const float* wp0 = Wp + size_t(o) * hdim;
      const float* wm0 = Wm + size_t(o) * hdim;
      __m256 p0 = _mm256_setzero_ps(), q0 = p0;
      for (int k = 0; k < hdim; ++k) {
        p0 = _mm256_fmadd_ps(_mm256_broadcast_ss(wp0 + k), _mm256_load_ps(xp + size_t(k) * Ns + c), p0);
        q0 = _mm256_fmadd_ps(_mm256_broadcast_ss(wm0 + k), _mm256_load_ps(xm + size_t(k) * Ns + c), q0);
      }
      _mm256_store_ps(a + size_t(o) * Ns + c, _mm256_add_ps(p0, q0));
      _mm256_store_ps(b + size_t(o) * Ns + c, _mm256_sub_ps(p0, q0));
    }
  }
}

// L1d-hot fused PairProj (4x3, ZERO row tails!) + Pure-Cubic (Horner 3-FMA) -> sum_out, diff_out
static inline void FusedPairCubicAvx2(const float* __restrict Wgp, const float* __restrict Wgm, int hg,
                                      const float* __restrict xgp, const float* __restrict xgm,
                                      const float* __restrict Wup, const float* __restrict Wum, int hu,
                                      const float* __restrict xup, const float* __restrict xum,
                                      const float* __restrict coef, int out, bool tied,
                                      int Nw, int Ns, float* __restrict sum_out, float* __restrict diff_out) noexcept {
  int c = 0;
  for (; c + 24 <= Nw; c += 24) {
    int o = 0;
    for (; o + 4 <= out; o += 4) {
      alignas(32) float gp[4][24], gm[4][24];
      Tile4x3Avx2(Wgp, o, hg, xgp, c, Ns, gp);
      Tile4x3Avx2(Wgm, o, hg, xgm, c, Ns, gm);
      if (tied) {
        for (int r = 0; r < 4; ++r) {
          const __m256 c0 = _mm256_set1_ps(coef[3 * (o + r) + 0]);
          const __m256 c1 = _mm256_set1_ps(coef[3 * (o + r) + 1]);
          const __m256 c2 = _mm256_set1_ps(coef[3 * (o + r) + 2]);
          float* so = sum_out + size_t(o + r) * Ns + c;
          float* do_ = diff_out + size_t(o + r) * Ns + c;
          for (int v = 0; v < 24; v += 8) {
            const __m256 p = _mm256_load_ps(gp[r] + v), q = _mm256_load_ps(gm[r] + v);
            const __m256 x = _mm256_add_ps(p, q), y = _mm256_sub_ps(p, q);
            const __m256 ha = _mm256_mul_ps(_mm256_fmadd_ps(x, _mm256_fmadd_ps(c2, x, c1), c0), x);
            const __m256 hb = _mm256_mul_ps(_mm256_fmadd_ps(y, _mm256_fmadd_ps(c2, y, c1), c0), y);
            _mm256_store_ps(so + v, _mm256_add_ps(ha, hb));
            _mm256_store_ps(do_ + v, _mm256_sub_ps(ha, hb));
          }
        }
      } else {
        alignas(32) float up[4][24], um[4][24];
        Tile4x3Avx2(Wup, o, hu, xup, c, Ns, up);
        Tile4x3Avx2(Wum, o, hu, xum, c, Ns, um);
        for (int r = 0; r < 4; ++r) {
          const __m256 c0 = _mm256_set1_ps(coef[3 * (o + r) + 0]);
          const __m256 c1 = _mm256_set1_ps(coef[3 * (o + r) + 1]);
          const __m256 c2 = _mm256_set1_ps(coef[3 * (o + r) + 2]);
          float* so = sum_out + size_t(o + r) * Ns + c;
          float* do_ = diff_out + size_t(o + r) * Ns + c;
          for (int v = 0; v < 24; v += 8) {
            const __m256 p = _mm256_load_ps(gp[r] + v), q = _mm256_load_ps(gm[r] + v);
            const __m256 x = _mm256_add_ps(p, q), y = _mm256_sub_ps(p, q);
            const __m256 upv = _mm256_load_ps(up[r] + v), umv = _mm256_load_ps(um[r] + v);
            const __m256 ua = _mm256_add_ps(upv, umv), ub = _mm256_sub_ps(upv, umv);
            const __m256 ha = _mm256_mul_ps(_mm256_fmadd_ps(x, _mm256_fmadd_ps(c2, x, c1), c0), ua);
            const __m256 hb = _mm256_mul_ps(_mm256_fmadd_ps(y, _mm256_fmadd_ps(c2, y, c1), c0), ub);
            _mm256_store_ps(so + v, _mm256_add_ps(ha, hb));
            _mm256_store_ps(do_ + v, _mm256_sub_ps(ha, hb));
          }
        }
      }
    }
    for (; o < out; ++o) {
      const __m256 c0 = _mm256_set1_ps(coef[3 * o + 0]);
      const __m256 c1 = _mm256_set1_ps(coef[3 * o + 1]);
      const __m256 c2 = _mm256_set1_ps(coef[3 * o + 2]);
      __m256 p0 = _mm256_setzero_ps(), p1 = p0, p2 = p0, q0 = p0, q1 = p0, q2 = p0;
      const float* wp = Wgp + size_t(o) * hg, *wm = Wgm + size_t(o) * hg;
      for (int k = 0; k < hg; ++k) {
        const float* xkp = xgp + size_t(k) * Ns + c, *xkm = xgm + size_t(k) * Ns + c;
        const __m256 vp = _mm256_broadcast_ss(wp + k), vm = _mm256_broadcast_ss(wm + k);
        p0 = _mm256_fmadd_ps(vp, _mm256_load_ps(xkp + 0), p0);  q0 = _mm256_fmadd_ps(vm, _mm256_load_ps(xkm + 0), q0);
        p1 = _mm256_fmadd_ps(vp, _mm256_load_ps(xkp + 8), p1);  q1 = _mm256_fmadd_ps(vm, _mm256_load_ps(xkm + 8), q1);
        p2 = _mm256_fmadd_ps(vp, _mm256_load_ps(xkp + 16), p2); q2 = _mm256_fmadd_ps(vm, _mm256_load_ps(xkm + 16), q2);
      }
      alignas(32) float ga[24], gb[24];
      _mm256_store_ps(ga + 0, _mm256_add_ps(p0, q0)); _mm256_store_ps(gb + 0, _mm256_sub_ps(p0, q0));
      _mm256_store_ps(ga + 8, _mm256_add_ps(p1, q1)); _mm256_store_ps(gb + 8, _mm256_sub_ps(p1, q1));
      _mm256_store_ps(ga + 16, _mm256_add_ps(p2, q2)); _mm256_store_ps(gb + 16, _mm256_sub_ps(p2, q2));
      float* so = sum_out + size_t(o) * Ns + c, *do_ = diff_out + size_t(o) * Ns + c;
      if (tied) {
        for (int v = 0; v < 24; v += 8) {
          const __m256 x = _mm256_load_ps(ga + v), y = _mm256_load_ps(gb + v);
          const __m256 ha = _mm256_mul_ps(_mm256_fmadd_ps(x, _mm256_fmadd_ps(c2, x, c1), c0), x);
          const __m256 hb = _mm256_mul_ps(_mm256_fmadd_ps(y, _mm256_fmadd_ps(c2, y, c1), c0), y);
          _mm256_store_ps(so + v, _mm256_add_ps(ha, hb));
          _mm256_store_ps(do_ + v, _mm256_sub_ps(ha, hb));
        }
      } else {
        __m256 u0 = _mm256_setzero_ps(), u1 = u0, u2 = u0, w0 = u0, w1 = u0, w2 = u0;
        const float* wup = Wup + size_t(o) * hu, *wum = Wum + size_t(o) * hu;
        for (int k = 0; k < hu; ++k) {
          const float* xkp = xup + size_t(k) * Ns + c, *xkm = xum + size_t(k) * Ns + c;
          const __m256 vp = _mm256_broadcast_ss(wup + k), vm = _mm256_broadcast_ss(wum + k);
          u0 = _mm256_fmadd_ps(vp, _mm256_load_ps(xkp + 0), u0);  w0 = _mm256_fmadd_ps(vm, _mm256_load_ps(xkm + 0), w0);
          u1 = _mm256_fmadd_ps(vp, _mm256_load_ps(xkp + 8), u1);  w1 = _mm256_fmadd_ps(vm, _mm256_load_ps(xkm + 8), w1);
          u2 = _mm256_fmadd_ps(vp, _mm256_load_ps(xkp + 16), u2); w2 = _mm256_fmadd_ps(vm, _mm256_load_ps(xkm + 16), w2);
        }
        auto emit = [&](int v, __m256 upv, __m256 umv) {
          const __m256 x = _mm256_load_ps(ga + v), y = _mm256_load_ps(gb + v);
          const __m256 ha = _mm256_mul_ps(_mm256_fmadd_ps(x, _mm256_fmadd_ps(c2, x, c1), c0), _mm256_add_ps(upv, umv));
          const __m256 hb = _mm256_mul_ps(_mm256_fmadd_ps(y, _mm256_fmadd_ps(c2, y, c1), c0), _mm256_sub_ps(upv, umv));
          _mm256_store_ps(so + v, _mm256_add_ps(ha, hb));
          _mm256_store_ps(do_ + v, _mm256_sub_ps(ha, hb));
        };
        emit(0, u0, w0); emit(8, u1, w1); emit(16, u2, w2);
      }
    }
  }
  for (; c < Nw; c += 8) {
    int o = 0;
    for (; o + 4 <= out; o += 4) {
      alignas(32) float gp[4][8], gm[4][8];
      Tile4x1Avx2(Wgp, o, hg, xgp, c, Ns, gp);
      Tile4x1Avx2(Wgm, o, hg, xgm, c, Ns, gm);
      if (tied) {
        for (int r = 0; r < 4; ++r) {
          const __m256 c0 = _mm256_set1_ps(coef[3 * (o + r) + 0]);
          const __m256 c1 = _mm256_set1_ps(coef[3 * (o + r) + 1]);
          const __m256 c2 = _mm256_set1_ps(coef[3 * (o + r) + 2]);
          const __m256 p = _mm256_load_ps(gp[r]), q = _mm256_load_ps(gm[r]);
          const __m256 x = _mm256_add_ps(p, q), y = _mm256_sub_ps(p, q);
          const __m256 ha = _mm256_mul_ps(_mm256_fmadd_ps(x, _mm256_fmadd_ps(c2, x, c1), c0), x);
          const __m256 hb = _mm256_mul_ps(_mm256_fmadd_ps(y, _mm256_fmadd_ps(c2, y, c1), c0), y);
          _mm256_store_ps(sum_out + size_t(o + r) * Ns + c, _mm256_add_ps(ha, hb));
          _mm256_store_ps(diff_out + size_t(o + r) * Ns + c, _mm256_sub_ps(ha, hb));
        }
      } else {
        alignas(32) float up[4][8], um[4][8];
        Tile4x1Avx2(Wup, o, hu, xup, c, Ns, up);
        Tile4x1Avx2(Wum, o, hu, xum, c, Ns, um);
        for (int r = 0; r < 4; ++r) {
          const __m256 c0 = _mm256_set1_ps(coef[3 * (o + r) + 0]);
          const __m256 c1 = _mm256_set1_ps(coef[3 * (o + r) + 1]);
          const __m256 c2 = _mm256_set1_ps(coef[3 * (o + r) + 2]);
          const __m256 p = _mm256_load_ps(gp[r]), q = _mm256_load_ps(gm[r]);
          const __m256 x = _mm256_add_ps(p, q), y = _mm256_sub_ps(p, q);
          const __m256 ua = _mm256_add_ps(_mm256_load_ps(up[r]), _mm256_load_ps(um[r]));
          const __m256 ub = _mm256_sub_ps(_mm256_load_ps(up[r]), _mm256_load_ps(um[r]));
          const __m256 ha = _mm256_mul_ps(_mm256_fmadd_ps(x, _mm256_fmadd_ps(c2, x, c1), c0), ua);
          const __m256 hb = _mm256_mul_ps(_mm256_fmadd_ps(y, _mm256_fmadd_ps(c2, y, c1), c0), ub);
          _mm256_store_ps(sum_out + size_t(o + r) * Ns + c, _mm256_add_ps(ha, hb));
          _mm256_store_ps(diff_out + size_t(o + r) * Ns + c, _mm256_sub_ps(ha, hb));
        }
      }
    }
    for (; o < out; ++o) {
      const __m256 c0 = _mm256_set1_ps(coef[3 * o + 0]);
      const __m256 c1 = _mm256_set1_ps(coef[3 * o + 1]);
      const __m256 c2 = _mm256_set1_ps(coef[3 * o + 2]);
      __m256 p0 = _mm256_setzero_ps(), q0 = p0;
      for (int k = 0; k < hg; ++k) {
        p0 = _mm256_fmadd_ps(_mm256_broadcast_ss(Wgp + size_t(o) * hg + k), _mm256_load_ps(xgp + size_t(k) * Ns + c), p0);
        q0 = _mm256_fmadd_ps(_mm256_broadcast_ss(Wgm + size_t(o) * hg + k), _mm256_load_ps(xgm + size_t(k) * Ns + c), q0);
      }
      const __m256 x = _mm256_add_ps(p0, q0), y = _mm256_sub_ps(p0, q0);
      __m256 ua = x, ub = y;
      if (!tied) {
        __m256 u0 = _mm256_setzero_ps(), w0 = u0;
        for (int k = 0; k < hu; ++k) {
          u0 = _mm256_fmadd_ps(_mm256_broadcast_ss(Wup + size_t(o) * hu + k), _mm256_load_ps(xup + size_t(k) * Ns + c), u0);
          w0 = _mm256_fmadd_ps(_mm256_broadcast_ss(Wum + size_t(o) * hu + k), _mm256_load_ps(xum + size_t(k) * Ns + c), w0);
        }
        ua = _mm256_add_ps(u0, w0); ub = _mm256_sub_ps(u0, w0);
      }
      const __m256 ha = _mm256_mul_ps(_mm256_fmadd_ps(x, _mm256_fmadd_ps(c2, x, c1), c0), ua);
      const __m256 hb = _mm256_mul_ps(_mm256_fmadd_ps(y, _mm256_fmadd_ps(c2, y, c1), c0), ub);
      _mm256_store_ps(sum_out + size_t(o) * Ns + c, _mm256_add_ps(ha, hb));
      _mm256_store_ps(diff_out + size_t(o) * Ns + c, _mm256_sub_ps(ha, hb));
    }
  }
}

// L1d-hot fused Odd x Odd Chiral Flux (4x3, ZERO buf_a/b/c/d memory traffic!)
static inline void FusedPairOddOddAvx2(const float* __restrict W1p, const float* __restrict W1m,
                                       const float* __restrict W2p, const float* __restrict W2m,
                                       int out, int hdim, const float* __restrict xp, const float* __restrict xm,
                                       int Nw, int Ns, float* __restrict sum_out, float* __restrict diff_out) noexcept {
  int c = 0;
  for (; c + 24 <= Nw; c += 24) {
    int o = 0;
    for (; o + 4 <= out; o += 4) {
      alignas(32) float p1[4][24], m1[4][24], p2[4][24], m2[4][24];
      Tile4x3Avx2(W1p, o, hdim, xp, c, Ns, p1);
      Tile4x3Avx2(W1m, o, hdim, xm, c, Ns, m1);
      Tile4x3Avx2(W2p, o, hdim, xp, c, Ns, p2);
      Tile4x3Avx2(W2m, o, hdim, xm, c, Ns, m2);
      for (int r = 0; r < 4; ++r) {
        float* so = sum_out + size_t(o + r) * Ns + c;
        float* do_ = diff_out + size_t(o + r) * Ns + c;
        for (int v = 0; v < 24; v += 8) {
          const __m256 a1 = _mm256_load_ps(p1[r] + v), b1 = _mm256_load_ps(m1[r] + v);
          const __m256 a2 = _mm256_load_ps(p2[r] + v), b2 = _mm256_load_ps(m2[r] + v);
          const __m256 oa = _mm256_mul_ps(_mm256_add_ps(a1, b1), _mm256_add_ps(a2, b2));
          const __m256 ob = _mm256_mul_ps(_mm256_sub_ps(a1, b1), _mm256_sub_ps(a2, b2));
          _mm256_store_ps(so + v, _mm256_add_ps(oa, ob));
          _mm256_store_ps(do_ + v, _mm256_sub_ps(oa, ob));
        }
      }
    }
    for (; o < out; ++o) {
      __m256 a10 = _mm256_setzero_ps(), a11 = a10, a12 = a10, b10 = a10, b11 = a10, b12 = a10;
      __m256 a20 = a10, a21 = a10, a22 = a10, b20 = a10, b21 = a10, b22 = a10;
      for (int k = 0; k < hdim; ++k) {
        const float* xkp = xp + size_t(k) * Ns + c, *xkm = xm + size_t(k) * Ns + c;
        const __m256 xp0 = _mm256_load_ps(xkp), xp1 = _mm256_load_ps(xkp + 8), xp2 = _mm256_load_ps(xkp + 16);
        const __m256 xm0 = _mm256_load_ps(xkm), xm1 = _mm256_load_ps(xkm + 8), xm2 = _mm256_load_ps(xkm + 16);
        __m256 v = _mm256_broadcast_ss(W1p + size_t(o) * hdim + k);
        a10 = _mm256_fmadd_ps(v, xp0, a10); a11 = _mm256_fmadd_ps(v, xp1, a11); a12 = _mm256_fmadd_ps(v, xp2, a12);
        v = _mm256_broadcast_ss(W1m + size_t(o) * hdim + k);
        b10 = _mm256_fmadd_ps(v, xm0, b10); b11 = _mm256_fmadd_ps(v, xm1, b11); b12 = _mm256_fmadd_ps(v, xm2, b12);
        v = _mm256_broadcast_ss(W2p + size_t(o) * hdim + k);
        a20 = _mm256_fmadd_ps(v, xp0, a20); a21 = _mm256_fmadd_ps(v, xp1, a21); a22 = _mm256_fmadd_ps(v, xp2, a22);
        v = _mm256_broadcast_ss(W2m + size_t(o) * hdim + k);
        b20 = _mm256_fmadd_ps(v, xm0, b20); b21 = _mm256_fmadd_ps(v, xm1, b21); b22 = _mm256_fmadd_ps(v, xm2, b22);
      }
      float* so = sum_out + size_t(o) * Ns + c, *do_ = diff_out + size_t(o) * Ns + c;
      auto emit = [&](int v, __m256 u1, __m256 v1, __m256 u2, __m256 v2) {
        const __m256 oa = _mm256_mul_ps(_mm256_add_ps(u1, v1), _mm256_add_ps(u2, v2));
        const __m256 ob = _mm256_mul_ps(_mm256_sub_ps(u1, v1), _mm256_sub_ps(u2, v2));
        _mm256_store_ps(so + v, _mm256_add_ps(oa, ob));
        _mm256_store_ps(do_ + v, _mm256_sub_ps(oa, ob));
      };
      emit(0, a10, b10, a20, b20); emit(8, a11, b11, a21, b21); emit(16, a12, b12, a22, b22);
    }
  }
  for (; c < Nw; c += 8) {
    int o = 0;
    for (; o + 4 <= out; o += 4) {
      alignas(32) float p1[4][8], m1[4][8], p2[4][8], m2[4][8];
      Tile4x1Avx2(W1p, o, hdim, xp, c, Ns, p1);
      Tile4x1Avx2(W1m, o, hdim, xm, c, Ns, m1);
      Tile4x1Avx2(W2p, o, hdim, xp, c, Ns, p2);
      Tile4x1Avx2(W2m, o, hdim, xm, c, Ns, m2);
      for (int r = 0; r < 4; ++r) {
        const __m256 a1 = _mm256_load_ps(p1[r]), b1 = _mm256_load_ps(m1[r]);
        const __m256 a2 = _mm256_load_ps(p2[r]), b2 = _mm256_load_ps(m2[r]);
        const __m256 oa = _mm256_mul_ps(_mm256_add_ps(a1, b1), _mm256_add_ps(a2, b2));
        const __m256 ob = _mm256_mul_ps(_mm256_sub_ps(a1, b1), _mm256_sub_ps(a2, b2));
        _mm256_store_ps(sum_out + size_t(o + r) * Ns + c, _mm256_add_ps(oa, ob));
        _mm256_store_ps(diff_out + size_t(o + r) * Ns + c, _mm256_sub_ps(oa, ob));
      }
    }
    for (; o < out; ++o) {
      __m256 a1 = _mm256_setzero_ps(), b1 = a1, a2 = a1, b2 = a1;
      for (int k = 0; k < hdim; ++k) {
        const __m256 x0 = _mm256_load_ps(xp + size_t(k) * Ns + c);
        const __m256 x1 = _mm256_load_ps(xm + size_t(k) * Ns + c);
        a1 = _mm256_fmadd_ps(_mm256_broadcast_ss(W1p + size_t(o) * hdim + k), x0, a1);
        b1 = _mm256_fmadd_ps(_mm256_broadcast_ss(W1m + size_t(o) * hdim + k), x1, b1);
        a2 = _mm256_fmadd_ps(_mm256_broadcast_ss(W2p + size_t(o) * hdim + k), x0, a2);
        b2 = _mm256_fmadd_ps(_mm256_broadcast_ss(W2m + size_t(o) * hdim + k), x1, b2);
      }
      const __m256 oa = _mm256_mul_ps(_mm256_add_ps(a1, b1), _mm256_add_ps(a2, b2));
      const __m256 ob = _mm256_mul_ps(_mm256_sub_ps(a1, b1), _mm256_sub_ps(a2, b2));
      _mm256_store_ps(sum_out + size_t(o) * Ns + c, _mm256_add_ps(oa, ob));
      _mm256_store_ps(diff_out + size_t(o) * Ns + c, _mm256_sub_ps(oa, ob));
    }
  }
}

// Contiguous 3x4 (32-col) tile accumulator: Y[out, Ns][*, c..c+31] += W[out, in] @ Tile[in][32]
static inline void AccumTile32PackedAvx2(const float* __restrict Wp, int out, int in,
                                         const float (* __restrict Tile)[32], int c, int Ns,
                                         float* __restrict Y) noexcept {
  int o = 0;
  for (; o + 3 <= out && (out - o != 4); o += 3) {
    float* y0 = Y + size_t(o + 0) * Ns + c;
    float* y1 = Y + size_t(o + 1) * Ns + c;
    float* y2 = Y + size_t(o + 2) * Ns + c;
    __m256 a00 = _mm256_load_ps(y0 + 0), a01 = _mm256_load_ps(y0 + 8), a02 = _mm256_load_ps(y0 + 16), a03 = _mm256_load_ps(y0 + 24);
    __m256 a10 = _mm256_load_ps(y1 + 0), a11 = _mm256_load_ps(y1 + 8), a12 = _mm256_load_ps(y1 + 16), a13 = _mm256_load_ps(y1 + 24);
    __m256 a20 = _mm256_load_ps(y2 + 0), a21 = _mm256_load_ps(y2 + 8), a22 = _mm256_load_ps(y2 + 16), a23 = _mm256_load_ps(y2 + 24);
    for (int k = 0; k < in; ++k) {
      const float* tk = Tile[k];
      const __m256 v0 = _mm256_broadcast_ss(Wp + 0);
      const __m256 v1 = _mm256_broadcast_ss(Wp + 1);
      const __m256 v2 = _mm256_broadcast_ss(Wp + 2);
      Wp += 3;
      __m256 x = _mm256_load_ps(tk + 0);
      a00 = _mm256_fmadd_ps(v0, x, a00); a10 = _mm256_fmadd_ps(v1, x, a10); a20 = _mm256_fmadd_ps(v2, x, a20);
      x = _mm256_load_ps(tk + 8);
      a01 = _mm256_fmadd_ps(v0, x, a01); a11 = _mm256_fmadd_ps(v1, x, a11); a21 = _mm256_fmadd_ps(v2, x, a21);
      x = _mm256_load_ps(tk + 16);
      a02 = _mm256_fmadd_ps(v0, x, a02); a12 = _mm256_fmadd_ps(v1, x, a12); a22 = _mm256_fmadd_ps(v2, x, a22);
      x = _mm256_load_ps(tk + 24);
      a03 = _mm256_fmadd_ps(v0, x, a03); a13 = _mm256_fmadd_ps(v1, x, a13); a23 = _mm256_fmadd_ps(v2, x, a23);
    }
    _mm256_store_ps(y0 + 0, a00); _mm256_store_ps(y0 + 8, a01); _mm256_store_ps(y0 + 16, a02); _mm256_store_ps(y0 + 24, a03);
    _mm256_store_ps(y1 + 0, a10); _mm256_store_ps(y1 + 8, a11); _mm256_store_ps(y1 + 16, a12); _mm256_store_ps(y1 + 24, a13);
    _mm256_store_ps(y2 + 0, a20); _mm256_store_ps(y2 + 8, a21); _mm256_store_ps(y2 + 16, a22); _mm256_store_ps(y2 + 24, a23);
  }
  for (; o + 2 <= out; o += 2) {
    float* y0 = Y + size_t(o + 0) * Ns + c, *y1 = Y + size_t(o + 1) * Ns + c;
    __m256 a00 = _mm256_load_ps(y0 + 0), a01 = _mm256_load_ps(y0 + 8), a02 = _mm256_load_ps(y0 + 16), a03 = _mm256_load_ps(y0 + 24);
    __m256 a10 = _mm256_load_ps(y1 + 0), a11 = _mm256_load_ps(y1 + 8), a12 = _mm256_load_ps(y1 + 16), a13 = _mm256_load_ps(y1 + 24);
    for (int k = 0; k < in; ++k) {
      const float* tk = Tile[k];
      const __m256 x0 = _mm256_load_ps(tk + 0), x1 = _mm256_load_ps(tk + 8);
      const __m256 x2 = _mm256_load_ps(tk + 16), x3 = _mm256_load_ps(tk + 24);
      const __m256 v0 = _mm256_broadcast_ss(Wp + 0), v1 = _mm256_broadcast_ss(Wp + 1);
      Wp += 2;
      a00 = _mm256_fmadd_ps(v0, x0, a00); a01 = _mm256_fmadd_ps(v0, x1, a01); a02 = _mm256_fmadd_ps(v0, x2, a02); a03 = _mm256_fmadd_ps(v0, x3, a03);
      a10 = _mm256_fmadd_ps(v1, x0, a10); a11 = _mm256_fmadd_ps(v1, x1, a11); a12 = _mm256_fmadd_ps(v1, x2, a12); a13 = _mm256_fmadd_ps(v1, x3, a13);
    }
    _mm256_store_ps(y0 + 0, a00); _mm256_store_ps(y0 + 8, a01); _mm256_store_ps(y0 + 16, a02); _mm256_store_ps(y0 + 24, a03);
    _mm256_store_ps(y1 + 0, a10); _mm256_store_ps(y1 + 8, a11); _mm256_store_ps(y1 + 16, a12); _mm256_store_ps(y1 + 24, a13);
  }
  for (; o < out; ++o) {
    float* y0 = Y + size_t(o) * Ns + c;
    __m256 a00 = _mm256_load_ps(y0 + 0), a01 = _mm256_load_ps(y0 + 8), a02 = _mm256_load_ps(y0 + 16), a03 = _mm256_load_ps(y0 + 24);
    for (int k = 0; k < in; ++k) {
      const float* tk = Tile[k];
      const __m256 v0 = _mm256_broadcast_ss(Wp + k);
      a00 = _mm256_fmadd_ps(v0, _mm256_load_ps(tk + 0), a00);
      a01 = _mm256_fmadd_ps(v0, _mm256_load_ps(tk + 8), a01);
      a02 = _mm256_fmadd_ps(v0, _mm256_load_ps(tk + 16), a02);
      a03 = _mm256_fmadd_ps(v0, _mm256_load_ps(tk + 24), a03);
    }
    _mm256_store_ps(y0 + 0, a00); _mm256_store_ps(y0 + 8, a01); _mm256_store_ps(y0 + 16, a02); _mm256_store_ps(y0 + 24, a03);
  }
}

static inline void AccumTile32Avx2(const float* __restrict W, int out, int in,
                                   const float (* __restrict Tile)[32], int c, int Ns,
                                   float* __restrict Y) noexcept {
  int o = 0;
  for (; o + 3 <= out && (out - o != 4); o += 3) {
    const float* w0 = W + size_t(o + 0) * in;
    const float* w1 = W + size_t(o + 1) * in;
    const float* w2 = W + size_t(o + 2) * in;
    float* y0 = Y + size_t(o + 0) * Ns + c;
    float* y1 = Y + size_t(o + 1) * Ns + c;
    float* y2 = Y + size_t(o + 2) * Ns + c;
    __m256 a00 = _mm256_load_ps(y0 + 0), a01 = _mm256_load_ps(y0 + 8), a02 = _mm256_load_ps(y0 + 16), a03 = _mm256_load_ps(y0 + 24);
    __m256 a10 = _mm256_load_ps(y1 + 0), a11 = _mm256_load_ps(y1 + 8), a12 = _mm256_load_ps(y1 + 16), a13 = _mm256_load_ps(y1 + 24);
    __m256 a20 = _mm256_load_ps(y2 + 0), a21 = _mm256_load_ps(y2 + 8), a22 = _mm256_load_ps(y2 + 16), a23 = _mm256_load_ps(y2 + 24);
    for (int k = 0; k < in; ++k) {
      const float* tk = Tile[k];
      const __m256 v0 = _mm256_broadcast_ss(w0 + k);
      const __m256 v1 = _mm256_broadcast_ss(w1 + k);
      const __m256 v2 = _mm256_broadcast_ss(w2 + k);
      __m256 x = _mm256_load_ps(tk + 0);
      a00 = _mm256_fmadd_ps(v0, x, a00); a10 = _mm256_fmadd_ps(v1, x, a10); a20 = _mm256_fmadd_ps(v2, x, a20);
      x = _mm256_load_ps(tk + 8);
      a01 = _mm256_fmadd_ps(v0, x, a01); a11 = _mm256_fmadd_ps(v1, x, a11); a21 = _mm256_fmadd_ps(v2, x, a21);
      x = _mm256_load_ps(tk + 16);
      a02 = _mm256_fmadd_ps(v0, x, a02); a12 = _mm256_fmadd_ps(v1, x, a12); a22 = _mm256_fmadd_ps(v2, x, a22);
      x = _mm256_load_ps(tk + 24);
      a03 = _mm256_fmadd_ps(v0, x, a03); a13 = _mm256_fmadd_ps(v1, x, a13); a23 = _mm256_fmadd_ps(v2, x, a23);
    }
    _mm256_store_ps(y0 + 0, a00); _mm256_store_ps(y0 + 8, a01); _mm256_store_ps(y0 + 16, a02); _mm256_store_ps(y0 + 24, a03);
    _mm256_store_ps(y1 + 0, a10); _mm256_store_ps(y1 + 8, a11); _mm256_store_ps(y1 + 16, a12); _mm256_store_ps(y1 + 24, a13);
    _mm256_store_ps(y2 + 0, a20); _mm256_store_ps(y2 + 8, a21); _mm256_store_ps(y2 + 16, a22); _mm256_store_ps(y2 + 24, a23);
  }
  for (; o + 2 <= out; o += 2) {
    const float* w0 = W + size_t(o + 0) * in, *w1 = W + size_t(o + 1) * in;
    float* y0 = Y + size_t(o + 0) * Ns + c, *y1 = Y + size_t(o + 1) * Ns + c;
    __m256 a00 = _mm256_load_ps(y0 + 0), a01 = _mm256_load_ps(y0 + 8), a02 = _mm256_load_ps(y0 + 16), a03 = _mm256_load_ps(y0 + 24);
    __m256 a10 = _mm256_load_ps(y1 + 0), a11 = _mm256_load_ps(y1 + 8), a12 = _mm256_load_ps(y1 + 16), a13 = _mm256_load_ps(y1 + 24);
    for (int k = 0; k < in; ++k) {
      const float* tk = Tile[k];
      const __m256 x0 = _mm256_load_ps(tk + 0), x1 = _mm256_load_ps(tk + 8);
      const __m256 x2 = _mm256_load_ps(tk + 16), x3 = _mm256_load_ps(tk + 24);
      const __m256 v0 = _mm256_broadcast_ss(w0 + k), v1 = _mm256_broadcast_ss(w1 + k);
      a00 = _mm256_fmadd_ps(v0, x0, a00); a01 = _mm256_fmadd_ps(v0, x1, a01); a02 = _mm256_fmadd_ps(v0, x2, a02); a03 = _mm256_fmadd_ps(v0, x3, a03);
      a10 = _mm256_fmadd_ps(v1, x0, a10); a11 = _mm256_fmadd_ps(v1, x1, a11); a12 = _mm256_fmadd_ps(v1, x2, a12); a13 = _mm256_fmadd_ps(v1, x3, a13);
    }
    _mm256_store_ps(y0 + 0, a00); _mm256_store_ps(y0 + 8, a01); _mm256_store_ps(y0 + 16, a02); _mm256_store_ps(y0 + 24, a03);
    _mm256_store_ps(y1 + 0, a10); _mm256_store_ps(y1 + 8, a11); _mm256_store_ps(y1 + 16, a12); _mm256_store_ps(y1 + 24, a13);
  }
  for (; o < out; ++o) {
    const float* w0 = W + size_t(o) * in;
    float* y0 = Y + size_t(o) * Ns + c;
    __m256 a00 = _mm256_load_ps(y0 + 0), a01 = _mm256_load_ps(y0 + 8), a02 = _mm256_load_ps(y0 + 16), a03 = _mm256_load_ps(y0 + 24);
    for (int k = 0; k < in; ++k) {
      const float* tk = Tile[k];
      const __m256 v0 = _mm256_broadcast_ss(w0 + k);
      a00 = _mm256_fmadd_ps(v0, _mm256_load_ps(tk + 0), a00);
      a01 = _mm256_fmadd_ps(v0, _mm256_load_ps(tk + 8), a01);
      a02 = _mm256_fmadd_ps(v0, _mm256_load_ps(tk + 16), a02);
      a03 = _mm256_fmadd_ps(v0, _mm256_load_ps(tk + 24), a03);
    }
    _mm256_store_ps(y0 + 0, a00); _mm256_store_ps(y0 + 8, a01); _mm256_store_ps(y0 + 16, a02); _mm256_store_ps(y0 + 24, a03);
  }
}

// Accumulate Y[out, Ns][*, c..c+23] += W[out, in] @ Tile[in][24] (100% L1d-hot Tile!)
static inline void AccumTile24Avx2(const float* __restrict W, int out, int in,
                                   const float (* __restrict Tile)[24], int c, int Ns,
                                   float* __restrict Y) noexcept {
  int o = 0;
  for (; o + 4 <= out; o += 4) {
    const float* w0 = W + size_t(o + 0) * in;
    const float* w1 = W + size_t(o + 1) * in;
    const float* w2 = W + size_t(o + 2) * in;
    const float* w3 = W + size_t(o + 3) * in;
    float* y0 = Y + size_t(o + 0) * Ns + c;
    float* y1 = Y + size_t(o + 1) * Ns + c;
    float* y2 = Y + size_t(o + 2) * Ns + c;
    float* y3 = Y + size_t(o + 3) * Ns + c;
    __m256 a00 = _mm256_load_ps(y0), a01 = _mm256_load_ps(y0 + 8), a02 = _mm256_load_ps(y0 + 16);
    __m256 a10 = _mm256_load_ps(y1), a11 = _mm256_load_ps(y1 + 8), a12 = _mm256_load_ps(y1 + 16);
    __m256 a20 = _mm256_load_ps(y2), a21 = _mm256_load_ps(y2 + 8), a22 = _mm256_load_ps(y2 + 16);
    __m256 a30 = _mm256_load_ps(y3), a31 = _mm256_load_ps(y3 + 8), a32 = _mm256_load_ps(y3 + 16);
    for (int k = 0; k < in; ++k) {
      const __m256 x0 = _mm256_load_ps(Tile[k] + 0);
      const __m256 x1 = _mm256_load_ps(Tile[k] + 8);
      const __m256 x2 = _mm256_load_ps(Tile[k] + 16);
      __m256 v = _mm256_broadcast_ss(w0 + k);
      a00 = _mm256_fmadd_ps(v, x0, a00); a01 = _mm256_fmadd_ps(v, x1, a01); a02 = _mm256_fmadd_ps(v, x2, a02);
      v = _mm256_broadcast_ss(w1 + k);
      a10 = _mm256_fmadd_ps(v, x0, a10); a11 = _mm256_fmadd_ps(v, x1, a11); a12 = _mm256_fmadd_ps(v, x2, a12);
      v = _mm256_broadcast_ss(w2 + k);
      a20 = _mm256_fmadd_ps(v, x0, a20); a21 = _mm256_fmadd_ps(v, x1, a21); a22 = _mm256_fmadd_ps(v, x2, a22);
      v = _mm256_broadcast_ss(w3 + k);
      a30 = _mm256_fmadd_ps(v, x0, a30); a31 = _mm256_fmadd_ps(v, x1, a31); a32 = _mm256_fmadd_ps(v, x2, a32);
    }
    _mm256_store_ps(y0, a00); _mm256_store_ps(y0 + 8, a01); _mm256_store_ps(y0 + 16, a02);
    _mm256_store_ps(y1, a10); _mm256_store_ps(y1 + 8, a11); _mm256_store_ps(y1 + 16, a12);
    _mm256_store_ps(y2, a20); _mm256_store_ps(y2 + 8, a21); _mm256_store_ps(y2 + 16, a22);
    _mm256_store_ps(y3, a30); _mm256_store_ps(y3 + 8, a31); _mm256_store_ps(y3 + 16, a32);
  }
  for (; o + 2 <= out; o += 2) {
    const float* w0 = W + size_t(o + 0) * in, *w1 = W + size_t(o + 1) * in;
    float* y0 = Y + size_t(o + 0) * Ns + c, *y1 = Y + size_t(o + 1) * Ns + c;
    __m256 a00 = _mm256_load_ps(y0), a01 = _mm256_load_ps(y0 + 8), a02 = _mm256_load_ps(y0 + 16);
    __m256 a10 = _mm256_load_ps(y1), a11 = _mm256_load_ps(y1 + 8), a12 = _mm256_load_ps(y1 + 16);
    for (int k = 0; k < in; ++k) {
      const __m256 x0 = _mm256_load_ps(Tile[k] + 0), x1 = _mm256_load_ps(Tile[k] + 8), x2 = _mm256_load_ps(Tile[k] + 16);
      __m256 v = _mm256_broadcast_ss(w0 + k);
      a00 = _mm256_fmadd_ps(v, x0, a00); a01 = _mm256_fmadd_ps(v, x1, a01); a02 = _mm256_fmadd_ps(v, x2, a02);
      v = _mm256_broadcast_ss(w1 + k);
      a10 = _mm256_fmadd_ps(v, x0, a10); a11 = _mm256_fmadd_ps(v, x1, a11); a12 = _mm256_fmadd_ps(v, x2, a12);
    }
    _mm256_store_ps(y0, a00); _mm256_store_ps(y0 + 8, a01); _mm256_store_ps(y0 + 16, a02);
    _mm256_store_ps(y1, a10); _mm256_store_ps(y1 + 8, a11); _mm256_store_ps(y1 + 16, a12);
  }
  for (; o < out; ++o) {
    const float* w0 = W + size_t(o) * in;
    float* y0 = Y + size_t(o) * Ns + c;
    __m256 a00 = _mm256_load_ps(y0), a01 = _mm256_load_ps(y0 + 8), a02 = _mm256_load_ps(y0 + 16);
    for (int k = 0; k < in; ++k) {
      const __m256 v = _mm256_broadcast_ss(w0 + k);
      a00 = _mm256_fmadd_ps(v, _mm256_load_ps(Tile[k] + 0),  a00);
      a01 = _mm256_fmadd_ps(v, _mm256_load_ps(Tile[k] + 8),  a01);
      a02 = _mm256_fmadd_ps(v, _mm256_load_ps(Tile[k] + 16), a02);
    }
    _mm256_store_ps(y0, a00); _mm256_store_ps(y0 + 8, a01); _mm256_store_ps(y0 + 16, a02);
  }
}

static inline void AccumTile8Avx2(const float* __restrict W, int out, int in,
                                  const float (* __restrict Tile)[8], int c, int Ns,
                                  float* __restrict Y) noexcept {
  int o = 0;
  for (; o + 4 <= out; o += 4) {
    const float* w0 = W + size_t(o + 0) * in, *w1 = W + size_t(o + 1) * in;
    const float* w2 = W + size_t(o + 2) * in, *w3 = W + size_t(o + 3) * in;
    float* y0 = Y + size_t(o + 0) * Ns + c, *y1 = Y + size_t(o + 1) * Ns + c;
    float* y2 = Y + size_t(o + 2) * Ns + c, *y3 = Y + size_t(o + 3) * Ns + c;
    __m256 a0 = _mm256_load_ps(y0), a1 = _mm256_load_ps(y1), a2 = _mm256_load_ps(y2), a3 = _mm256_load_ps(y3);
    for (int k = 0; k < in; ++k) {
      const __m256 x = _mm256_load_ps(Tile[k]);
      a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(w0 + k), x, a0);
      a1 = _mm256_fmadd_ps(_mm256_broadcast_ss(w1 + k), x, a1);
      a2 = _mm256_fmadd_ps(_mm256_broadcast_ss(w2 + k), x, a2);
      a3 = _mm256_fmadd_ps(_mm256_broadcast_ss(w3 + k), x, a3);
    }
    _mm256_store_ps(y0, a0); _mm256_store_ps(y1, a1); _mm256_store_ps(y2, a2); _mm256_store_ps(y3, a3);
  }
  for (; o + 2 <= out; o += 2) {
    const float* w0 = W + size_t(o + 0) * in, *w1 = W + size_t(o + 1) * in;
    float* y0 = Y + size_t(o + 0) * Ns + c, *y1 = Y + size_t(o + 1) * Ns + c;
    __m256 a0 = _mm256_load_ps(y0), a1 = _mm256_load_ps(y1);
    for (int k = 0; k < in; ++k) {
      const __m256 x = _mm256_load_ps(Tile[k]);
      a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(w0 + k), x, a0);
      a1 = _mm256_fmadd_ps(_mm256_broadcast_ss(w1 + k), x, a1);
    }
    _mm256_store_ps(y0, a0); _mm256_store_ps(y1, a1);
  }
  for (; o < out; ++o) {
    const float* w0 = W + size_t(o) * in;
    float* y0 = Y + size_t(o) * Ns + c;
    __m256 a0 = _mm256_load_ps(y0);
    for (int k = 0; k < in; ++k) a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(w0 + k), _mm256_load_ps(Tile[k]), a0);
    _mm256_store_ps(y0, a0);
  }
}

// Fused N-term (N=1,2,3) strided L1d-hot tile accumulator (single Y load/store across all N terms!)
template <int NT>
static inline void AccumNTiles24StridedAvx2(const float* __restrict W0, const float* __restrict W1,
                                            const float* __restrict W2, int out, int nb, int w_stride,
                                            const float (* __restrict T0)[24], const float (* __restrict T1)[24],
                                            const float (* __restrict T2)[24], int c, int Ns,
                                            float* __restrict Y) noexcept {
  auto body4 = [&](const float* W, const float (*T)[24], int o,
                   __m256& a00, __m256& a01, __m256& a02, __m256& a10, __m256& a11, __m256& a12,
                   __m256& a20, __m256& a21, __m256& a22, __m256& a30, __m256& a31, __m256& a32) {
    const float* w0 = W + size_t(o + 0) * w_stride;
    const float* w1 = W + size_t(o + 1) * w_stride;
    const float* w2 = W + size_t(o + 2) * w_stride;
    const float* w3 = W + size_t(o + 3) * w_stride;
    for (int k = 0; k < nb; ++k) {
      const __m256 x0 = _mm256_load_ps(T[k] + 0), x1 = _mm256_load_ps(T[k] + 8), x2 = _mm256_load_ps(T[k] + 16);
      __m256 v = _mm256_broadcast_ss(w0 + k);
      a00 = _mm256_fmadd_ps(v, x0, a00); a01 = _mm256_fmadd_ps(v, x1, a01); a02 = _mm256_fmadd_ps(v, x2, a02);
      v = _mm256_broadcast_ss(w1 + k);
      a10 = _mm256_fmadd_ps(v, x0, a10); a11 = _mm256_fmadd_ps(v, x1, a11); a12 = _mm256_fmadd_ps(v, x2, a12);
      v = _mm256_broadcast_ss(w2 + k);
      a20 = _mm256_fmadd_ps(v, x0, a20); a21 = _mm256_fmadd_ps(v, x1, a21); a22 = _mm256_fmadd_ps(v, x2, a22);
      v = _mm256_broadcast_ss(w3 + k);
      a30 = _mm256_fmadd_ps(v, x0, a30); a31 = _mm256_fmadd_ps(v, x1, a31); a32 = _mm256_fmadd_ps(v, x2, a32);
    }
  };
  int o = 0;
  for (; o + 4 <= out; o += 4) {
    float* y0 = Y + size_t(o + 0) * Ns + c; float* y1 = Y + size_t(o + 1) * Ns + c;
    float* y2 = Y + size_t(o + 2) * Ns + c; float* y3 = Y + size_t(o + 3) * Ns + c;
    __m256 a00 = _mm256_load_ps(y0), a01 = _mm256_load_ps(y0 + 8), a02 = _mm256_load_ps(y0 + 16);
    __m256 a10 = _mm256_load_ps(y1), a11 = _mm256_load_ps(y1 + 8), a12 = _mm256_load_ps(y1 + 16);
    __m256 a20 = _mm256_load_ps(y2), a21 = _mm256_load_ps(y2 + 8), a22 = _mm256_load_ps(y2 + 16);
    __m256 a30 = _mm256_load_ps(y3), a31 = _mm256_load_ps(y3 + 8), a32 = _mm256_load_ps(y3 + 16);
    body4(W0, T0, o, a00, a01, a02, a10, a11, a12, a20, a21, a22, a30, a31, a32);
    if constexpr (NT >= 2) body4(W1, T1, o, a00, a01, a02, a10, a11, a12, a20, a21, a22, a30, a31, a32);
    if constexpr (NT >= 3) body4(W2, T2, o, a00, a01, a02, a10, a11, a12, a20, a21, a22, a30, a31, a32);
    _mm256_store_ps(y0, a00); _mm256_store_ps(y0 + 8, a01); _mm256_store_ps(y0 + 16, a02);
    _mm256_store_ps(y1, a10); _mm256_store_ps(y1 + 8, a11); _mm256_store_ps(y1 + 16, a12);
    _mm256_store_ps(y2, a20); _mm256_store_ps(y2 + 8, a21); _mm256_store_ps(y2 + 16, a22);
    _mm256_store_ps(y3, a30); _mm256_store_ps(y3 + 8, a31); _mm256_store_ps(y3 + 16, a32);
  }
  auto body2 = [&](const float* W, const float (*T)[24], int oi,
                   __m256& a00, __m256& a01, __m256& a02, __m256& a10, __m256& a11, __m256& a12) {
    const float* w0 = W + size_t(oi + 0) * w_stride, *w1 = W + size_t(oi + 1) * w_stride;
    for (int k = 0; k < nb; ++k) {
      const __m256 x0 = _mm256_load_ps(T[k] + 0), x1 = _mm256_load_ps(T[k] + 8), x2 = _mm256_load_ps(T[k] + 16);
      __m256 v = _mm256_broadcast_ss(w0 + k);
      a00 = _mm256_fmadd_ps(v, x0, a00); a01 = _mm256_fmadd_ps(v, x1, a01); a02 = _mm256_fmadd_ps(v, x2, a02);
      v = _mm256_broadcast_ss(w1 + k);
      a10 = _mm256_fmadd_ps(v, x0, a10); a11 = _mm256_fmadd_ps(v, x1, a11); a12 = _mm256_fmadd_ps(v, x2, a12);
    }
  };
  for (; o + 2 <= out; o += 2) {
    float* y0 = Y + size_t(o + 0) * Ns + c; float* y1 = Y + size_t(o + 1) * Ns + c;
    __m256 a00 = _mm256_load_ps(y0), a01 = _mm256_load_ps(y0 + 8), a02 = _mm256_load_ps(y0 + 16);
    __m256 a10 = _mm256_load_ps(y1), a11 = _mm256_load_ps(y1 + 8), a12 = _mm256_load_ps(y1 + 16);
    body2(W0, T0, o, a00, a01, a02, a10, a11, a12);
    if constexpr (NT >= 2) body2(W1, T1, o, a00, a01, a02, a10, a11, a12);
    if constexpr (NT >= 3) body2(W2, T2, o, a00, a01, a02, a10, a11, a12);
    _mm256_store_ps(y0, a00); _mm256_store_ps(y0 + 8, a01); _mm256_store_ps(y0 + 16, a02);
    _mm256_store_ps(y1, a10); _mm256_store_ps(y1 + 8, a11); _mm256_store_ps(y1 + 16, a12);
  }
  for (; o < out; ++o) {
    float* y0 = Y + size_t(o) * Ns + c;
    __m256 a00 = _mm256_load_ps(y0), a01 = _mm256_load_ps(y0 + 8), a02 = _mm256_load_ps(y0 + 16);
    auto body1 = [&](const float* W, const float (*T)[24]) {
      const float* w0 = W + size_t(o) * w_stride;
      for (int k = 0; k < nb; ++k) {
        const __m256 v = _mm256_broadcast_ss(w0 + k);
        a00 = _mm256_fmadd_ps(v, _mm256_load_ps(T[k] + 0),  a00);
        a01 = _mm256_fmadd_ps(v, _mm256_load_ps(T[k] + 8),  a01);
        a02 = _mm256_fmadd_ps(v, _mm256_load_ps(T[k] + 16), a02);
      }
    };
    body1(W0, T0);
    if constexpr (NT >= 2) body1(W1, T1);
    if constexpr (NT >= 3) body1(W2, T2);
    _mm256_store_ps(y0, a00); _mm256_store_ps(y0 + 8, a01); _mm256_store_ps(y0 + 16, a02);
  }
}

template <int NT>
static inline void AccumNTiles8StridedAvx2(const float* __restrict W0, const float* __restrict W1,
                                           const float* __restrict W2, int out, int nb, int w_stride,
                                           const float (* __restrict T0)[8], const float (* __restrict T1)[8],
                                           const float (* __restrict T2)[8], int c, int Ns,
                                           float* __restrict Y) noexcept {
  int o = 0;
  for (; o + 4 <= out; o += 4) {
    float* y0 = Y + size_t(o + 0) * Ns + c, *y1 = Y + size_t(o + 1) * Ns + c;
    float* y2 = Y + size_t(o + 2) * Ns + c, *y3 = Y + size_t(o + 3) * Ns + c;
    __m256 a0 = _mm256_load_ps(y0), a1 = _mm256_load_ps(y1), a2 = _mm256_load_ps(y2), a3 = _mm256_load_ps(y3);
    auto b4 = [&](const float* W, const float (*T)[8]) {
      const float* w0 = W + size_t(o + 0) * w_stride, *w1 = W + size_t(o + 1) * w_stride;
      const float* w2 = W + size_t(o + 2) * w_stride, *w3 = W + size_t(o + 3) * w_stride;
      for (int k = 0; k < nb; ++k) {
        const __m256 x = _mm256_load_ps(T[k]);
        a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(w0 + k), x, a0);
        a1 = _mm256_fmadd_ps(_mm256_broadcast_ss(w1 + k), x, a1);
        a2 = _mm256_fmadd_ps(_mm256_broadcast_ss(w2 + k), x, a2);
        a3 = _mm256_fmadd_ps(_mm256_broadcast_ss(w3 + k), x, a3);
      }
    };
    b4(W0, T0);
    if constexpr (NT >= 2) b4(W1, T1);
    if constexpr (NT >= 3) b4(W2, T2);
    _mm256_store_ps(y0, a0); _mm256_store_ps(y1, a1); _mm256_store_ps(y2, a2); _mm256_store_ps(y3, a3);
  }
  for (; o + 2 <= out; o += 2) {
    float* y0 = Y + size_t(o + 0) * Ns + c, *y1 = Y + size_t(o + 1) * Ns + c;
    __m256 a0 = _mm256_load_ps(y0), a1 = _mm256_load_ps(y1);
    auto b2 = [&](const float* W, const float (*T)[8]) {
      const float* w0 = W + size_t(o + 0) * w_stride, *w1 = W + size_t(o + 1) * w_stride;
      for (int k = 0; k < nb; ++k) {
        const __m256 x = _mm256_load_ps(T[k]);
        a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(w0 + k), x, a0);
        a1 = _mm256_fmadd_ps(_mm256_broadcast_ss(w1 + k), x, a1);
      }
    };
    b2(W0, T0);
    if constexpr (NT >= 2) b2(W1, T1);
    if constexpr (NT >= 3) b2(W2, T2);
    _mm256_store_ps(y0, a0); _mm256_store_ps(y1, a1);
  }
  for (; o < out; ++o) {
    float* y0 = Y + size_t(o) * Ns + c;
    __m256 a0 = _mm256_load_ps(y0);
    auto b1 = [&](const float* W, const float (*T)[8]) {
      const float* w0 = W + size_t(o) * w_stride;
      for (int k = 0; k < nb; ++k) a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(w0 + k), _mm256_load_ps(T[k]), a0);
    };
    b1(W0, T0);
    if constexpr (NT >= 2) b1(W1, T1);
    if constexpr (NT >= 3) b1(W2, T2);
    _mm256_store_ps(y0, a0);
  }
}

// Ultra-fast L1d-resident o0-outer Packed Strip-4/5/6 Pure-Cubic + Exact Variational -grad Phi_4 / Phi_4^Huber!
//   - Outer loop over pre-packed kPhi4Blk=16/32 panels -> 1x L2 weight load per tick (vs 6x)!
//   - Inner 3x4 32-col loop -> 4 passes on 11x11 (0 tail!), 2x32+24 on 9x9 (0 tail!)
//   - Concatenated down panels [Wdp | Wup_p4 | Wgp_p4] -> single zero-stride AccumTile32Avx2!
//   - Algebraic shortcut (DropC0): gu = g*u, ha = (c2*g + c1)*gu, wgu = rsqrt(1+ak*gu^2)*gu -> eua = wgu*g, ega = wgu*u!
struct Phi4DownBlk {
  int o0 = 0, nb = 0;
  std::vector<float> wp, wm;
  std::vector<float> wbp, wbm;
  std::vector<float> wp32, wm32, wbp32, wbm32;
  std::vector<float> wgp32, wgm32, wup32, wum32;
};

template <bool OddSector, bool PureQuad, bool Huber, bool DropC0>
static inline void FusedPairCubicPhi4DownPackedAvx2(
    const float* __restrict Wgp, const float* __restrict Wgm, int hg,
    const float* __restrict xgp, const float* __restrict xgm,
    const float* __restrict Wup, const float* __restrict Wum, int hu,
    const float* __restrict xup, const float* __restrict xum,
    const float* __restrict coef,
    const std::vector<Phi4DownBlk>& blks,
    const float* __restrict a_kap,
    int dy, int dy_back, int Nw, int Ns,
    float* __restrict Yp, float* __restrict Ym,
    float* __restrict Yep, float* __restrict Yem) noexcept {
  constexpr int kMaxBlk = 40;
  const __m256 v1 = _mm256_set1_ps(1.0f);
  const __m256 vhalf = _mm256_set1_ps(0.5f);
  const __m256 vthree = _mm256_set1_ps(3.0f);
  auto rsqrt_nr = [&](__m256 x) noexcept {
    __m256 r = _mm256_rsqrt_ps(x);
    return _mm256_mul_ps(_mm256_mul_ps(vhalf, r), _mm256_fnmadd_ps(_mm256_mul_ps(x, r), r, vthree));
  };
  auto emit_vec = [&](int o, __m256 gpv, __m256 gmv, __m256 upv, __m256 umv,
                      float* dst_st, float* dst_dt, float* dst_su, float* dst_du,
                      float* dst_sg, float* dst_dg) noexcept {
    const __m256 c1 = _mm256_set1_ps(coef[3 * o + 1]);
    const __m256 ga = _mm256_add_ps(gpv, gmv), gb = _mm256_sub_ps(gpv, gmv);
    const __m256 ua = _mm256_add_ps(upv, umv), ub = _mm256_sub_ps(upv, umv);
    const __m256 gu_a = _mm256_mul_ps(ga, ua), gu_b = _mm256_mul_ps(gb, ub);
    __m256 ha, hb;
    if constexpr (PureQuad) {
      ha = _mm256_mul_ps(c1, gu_a);
      hb = _mm256_mul_ps(c1, gu_b);
    } else if constexpr (DropC0) {
      const __m256 c2 = _mm256_set1_ps(coef[3 * o + 2]);
      ha = _mm256_mul_ps(_mm256_fmadd_ps(c2, ga, c1), gu_a);
      hb = _mm256_mul_ps(_mm256_fmadd_ps(c2, gb, c1), gu_b);
    } else {
      const __m256 c0 = _mm256_set1_ps(coef[3 * o + 0]);
      const __m256 c2 = _mm256_set1_ps(coef[3 * o + 2]);
      ha = _mm256_mul_ps(_mm256_fmadd_ps(ga, _mm256_fmadd_ps(c2, ga, c1), c0), ua);
      hb = _mm256_mul_ps(_mm256_fmadd_ps(gb, _mm256_fmadd_ps(c2, gb, c1), c0), ub);
    }
    __m256 wgu_a = gu_a, wgu_b = gu_b;
    if constexpr (Huber) {
      const __m256 ak = _mm256_set1_ps(a_kap[o]);
      const __m256 wa = rsqrt_nr(_mm256_fmadd_ps(ak, _mm256_mul_ps(gu_a, gu_a), v1));
      const __m256 wb = rsqrt_nr(_mm256_fmadd_ps(ak, _mm256_mul_ps(gu_b, gu_b), v1));
      wgu_a = _mm256_mul_ps(wa, gu_a);
      wgu_b = _mm256_mul_ps(wb, gu_b);
    }
    const __m256 eua = _mm256_mul_ps(wgu_a, ga), eub = _mm256_mul_ps(wgu_b, gb);
    const __m256 ega = _mm256_mul_ps(wgu_a, ua), egb = _mm256_mul_ps(wgu_b, ub);
    _mm256_store_ps(dst_st, _mm256_add_ps(ha, hb));  _mm256_store_ps(dst_dt, _mm256_sub_ps(ha, hb));
    _mm256_store_ps(dst_su, _mm256_add_ps(eua, eub)); _mm256_store_ps(dst_du, _mm256_sub_ps(eua, eub));
    _mm256_store_ps(dst_sg, _mm256_add_ps(ega, egb)); _mm256_store_ps(dst_dg, _mm256_sub_ps(ega, egb));
  };

  for (const auto& blk : blks) {
    const int o0 = blk.o0, nb = blk.nb;
    int c = 0;
    for (; c + 32 <= Nw; c += 32) {
      alignas(32) float tp[3 * kMaxBlk][32], tm[3 * kMaxBlk][32];
      const float* pgp = blk.wgp32.data();
      const float* pgm = blk.wgm32.data();
      const float* pup = blk.wup32.data();
      const float* pum = blk.wum32.data();
      int r = 0;
      for (; r + 3 <= nb && (nb - r != 4); r += 3) {
        const int o = o0 + r;
        alignas(32) float gp[3][32], up[3][32], gm[3][32], um[3][32];
        Tile3x4PackedAvx2(pgp, hg, xgp, c, Ns, gp); pgp += size_t(3) * hg;
        Tile3x4PackedAvx2(pup, hu, xup, c, Ns, up); pup += size_t(3) * hu;
        Tile3x4PackedAvx2(pgm, hg, xgm, c, Ns, gm); pgm += size_t(3) * hg;
        Tile3x4PackedAvx2(pum, hu, xum, c, Ns, um); pum += size_t(3) * hu;
        for (int q = 0; q < 3; ++q) {
          for (int v = 0; v < 32; v += 8) {
            emit_vec(o + q, _mm256_load_ps(gp[q] + v), _mm256_load_ps(gm[q] + v),
                     _mm256_load_ps(up[q] + v), _mm256_load_ps(um[q] + v),
                     tp[r + q] + v, tm[r + q] + v,
                     tp[nb + r + q] + v, tm[nb + r + q] + v,
                     tp[2 * nb + r + q] + v, tm[2 * nb + r + q] + v);
          }
        }
      }
      for (; r + 2 <= nb; r += 2) {
        const int o = o0 + r;
        alignas(32) float gp[2][32], up[2][32], gm[2][32], um[2][32];
        Tile2x4PackedAvx2(pgp, hg, xgp, c, Ns, gp); pgp += size_t(2) * hg;
        Tile2x4PackedAvx2(pup, hu, xup, c, Ns, up); pup += size_t(2) * hu;
        Tile2x4PackedAvx2(pgm, hg, xgm, c, Ns, gm); pgm += size_t(2) * hg;
        Tile2x4PackedAvx2(pum, hu, xum, c, Ns, um); pum += size_t(2) * hu;
        for (int q = 0; q < 2; ++q) {
          for (int v = 0; v < 32; v += 8) {
            emit_vec(o + q, _mm256_load_ps(gp[q] + v), _mm256_load_ps(gm[q] + v),
                     _mm256_load_ps(up[q] + v), _mm256_load_ps(um[q] + v),
                     tp[r + q] + v, tm[r + q] + v,
                     tp[nb + r + q] + v, tm[nb + r + q] + v,
                     tp[2 * nb + r + q] + v, tm[2 * nb + r + q] + v);
          }
        }
      }
      for (; r < nb; ++r) {
        const int o = o0 + r;
        alignas(32) float gp[32], up[32], gm[32], um[32];
        Tile1x4Avx2(Wgp, o, hg, xgp, c, Ns, gp);
        Tile1x4Avx2(Wup, o, hu, xup, c, Ns, up);
        Tile1x4Avx2(Wgm, o, hg, xgm, c, Ns, gm);
        Tile1x4Avx2(Wum, o, hu, xum, c, Ns, um);
        for (int v = 0; v < 32; v += 8) {
          emit_vec(o, _mm256_load_ps(gp + v), _mm256_load_ps(gm + v),
                   _mm256_load_ps(up + v), _mm256_load_ps(um + v),
                   tp[r] + v, tm[r] + v,
                   tp[nb + r] + v, tm[nb + r] + v,
                   tp[2 * nb + r] + v, tm[2 * nb + r] + v);
        }
      }
      if constexpr (!OddSector) {
        AccumTile32PackedAvx2(blk.wp32.data(), dy, 3 * nb, tp, c, Ns, Yp);
        AccumTile32PackedAvx2(blk.wm32.data(), dy, 3 * nb, tm, c, Ns, Ym);
      } else {
        AccumTile32PackedAvx2(blk.wp32.data(), dy, 2 * nb, tp, c, Ns, Yp);
        AccumTile32PackedAvx2(blk.wm32.data(), dy, 2 * nb, tm, c, Ns, Ym);
        AccumTile32PackedAvx2(blk.wbp32.data(), dy_back, nb, tp + 2 * nb, c, Ns, Yep);
        AccumTile32PackedAvx2(blk.wbm32.data(), dy_back, nb, tm + 2 * nb, c, Ns, Yem);
      }
    }
    for (; c + 24 <= Nw; c += 24) {
      alignas(32) float tp[3 * kMaxBlk][24], tm[3 * kMaxBlk][24];
      int r = 0;
      for (; r + 4 <= nb; r += 4) {
        const int o = o0 + r;
        alignas(32) float gp[4][24], up[4][24], gm[4][24], um[4][24];
        Tile4x3Avx2(Wgp, o, hg, xgp, c, Ns, gp);
        Tile4x3Avx2(Wup, o, hu, xup, c, Ns, up);
        Tile4x3Avx2(Wgm, o, hg, xgm, c, Ns, gm);
        Tile4x3Avx2(Wum, o, hu, xum, c, Ns, um);
        for (int q = 0; q < 4; ++q) {
          for (int v = 0; v < 24; v += 8) {
            emit_vec(o + q, _mm256_load_ps(gp[q] + v), _mm256_load_ps(gm[q] + v),
                     _mm256_load_ps(up[q] + v), _mm256_load_ps(um[q] + v),
                     tp[r + q] + v, tm[r + q] + v,
                     tp[nb + r + q] + v, tm[nb + r + q] + v,
                     tp[2 * nb + r + q] + v, tm[2 * nb + r + q] + v);
          }
        }
      }
      for (; r < nb; ++r) {
        const int o = o0 + r;
        __m256 p0 = _mm256_setzero_ps(), p1 = p0, p2 = p0, m0 = p0, m1 = p0, m2 = p0;
        const float* wp = Wgp + size_t(o) * hg, *wm = Wgm + size_t(o) * hg;
        for (int k = 0; k < hg; ++k) {
          const float* xkp = xgp + size_t(k) * Ns + c, *xkm = xgm + size_t(k) * Ns + c;
          const __m256 vp = _mm256_broadcast_ss(wp + k), vm = _mm256_broadcast_ss(wm + k);
          p0 = _mm256_fmadd_ps(vp, _mm256_load_ps(xkp + 0),  p0); m0 = _mm256_fmadd_ps(vm, _mm256_load_ps(xkm + 0),  m0);
          p1 = _mm256_fmadd_ps(vp, _mm256_load_ps(xkp + 8),  p1); m1 = _mm256_fmadd_ps(vm, _mm256_load_ps(xkm + 8),  m1);
          p2 = _mm256_fmadd_ps(vp, _mm256_load_ps(xkp + 16), p2); m2 = _mm256_fmadd_ps(vm, _mm256_load_ps(xkm + 16), m2);
        }
        __m256 u0 = _mm256_setzero_ps(), u1 = u0, u2 = u0, w0 = u0, w1 = u0, w2 = u0;
        const float* wup = Wup + size_t(o) * hu, *wum = Wum + size_t(o) * hu;
        for (int k = 0; k < hu; ++k) {
          const float* xkp = xup + size_t(k) * Ns + c, *xkm = xum + size_t(k) * Ns + c;
          const __m256 vp = _mm256_broadcast_ss(wup + k), vm = _mm256_broadcast_ss(wum + k);
          u0 = _mm256_fmadd_ps(vp, _mm256_load_ps(xkp + 0),  u0); w0 = _mm256_fmadd_ps(vm, _mm256_load_ps(xkm + 0),  w0);
          u1 = _mm256_fmadd_ps(vp, _mm256_load_ps(xkp + 8),  u1); w1 = _mm256_fmadd_ps(vm, _mm256_load_ps(xkm + 8),  w1);
          u2 = _mm256_fmadd_ps(vp, _mm256_load_ps(xkp + 16), u2); w2 = _mm256_fmadd_ps(vm, _mm256_load_ps(xkm + 16), w2);
        }
        emit_vec(o, p0, m0, u0, w0, tp[r] + 0,  tm[r] + 0,  tp[nb + r] + 0,  tm[nb + r] + 0,  tp[2 * nb + r] + 0,  tm[2 * nb + r] + 0);
        emit_vec(o, p1, m1, u1, w1, tp[r] + 8,  tm[r] + 8,  tp[nb + r] + 8,  tm[nb + r] + 8,  tp[2 * nb + r] + 8,  tm[2 * nb + r] + 8);
        emit_vec(o, p2, m2, u2, w2, tp[r] + 16, tm[r] + 16, tp[nb + r] + 16, tm[nb + r] + 16, tp[2 * nb + r] + 16, tm[2 * nb + r] + 16);
      }
      if constexpr (!OddSector) {
        AccumTile24Avx2(blk.wp.data(), dy, 3 * nb, tp, c, Ns, Yp);
        AccumTile24Avx2(blk.wm.data(), dy, 3 * nb, tm, c, Ns, Ym);
      } else {
        AccumTile24Avx2(blk.wp.data(), dy, 2 * nb, tp, c, Ns, Yp);
        AccumTile24Avx2(blk.wm.data(), dy, 2 * nb, tm, c, Ns, Ym);
        AccumTile24Avx2(blk.wbp.data(), dy_back, nb, tp + 2 * nb, c, Ns, Yep);
        AccumTile24Avx2(blk.wbm.data(), dy_back, nb, tm + 2 * nb, c, Ns, Yem);
      }
    }
    for (; c < Nw; c += 8) {
      alignas(32) float tp[3 * kMaxBlk][8], tm[3 * kMaxBlk][8];
      int r = 0;
      for (; r + 4 <= nb; r += 4) {
        const int o = o0 + r;
        alignas(32) float gp[4][8], up[4][8], gm[4][8], um[4][8];
        Tile4x1Avx2(Wgp, o, hg, xgp, c, Ns, gp);
        Tile4x1Avx2(Wup, o, hu, xup, c, Ns, up);
        Tile4x1Avx2(Wgm, o, hg, xgm, c, Ns, gm);
        Tile4x1Avx2(Wum, o, hu, xum, c, Ns, um);
        for (int q = 0; q < 4; ++q) {
          emit_vec(o + q, _mm256_load_ps(gp[q]), _mm256_load_ps(gm[q]),
                   _mm256_load_ps(up[q]), _mm256_load_ps(um[q]),
                   tp[r + q], tm[r + q], tp[nb + r + q], tm[nb + r + q],
                   tp[2 * nb + r + q], tm[2 * nb + r + q]);
        }
      }
      for (; r < nb; ++r) {
        const int o = o0 + r;
        __m256 p0 = _mm256_setzero_ps(), m0 = p0, u0 = p0, w0 = p0;
        for (int k = 0; k < hg; ++k) {
          p0 = _mm256_fmadd_ps(_mm256_broadcast_ss(Wgp + size_t(o) * hg + k), _mm256_load_ps(xgp + size_t(k) * Ns + c), p0);
          m0 = _mm256_fmadd_ps(_mm256_broadcast_ss(Wgm + size_t(o) * hg + k), _mm256_load_ps(xgm + size_t(k) * Ns + c), m0);
        }
        for (int k = 0; k < hu; ++k) {
          u0 = _mm256_fmadd_ps(_mm256_broadcast_ss(Wup + size_t(o) * hu + k), _mm256_load_ps(xup + size_t(k) * Ns + c), u0);
          w0 = _mm256_fmadd_ps(_mm256_broadcast_ss(Wum + size_t(o) * hu + k), _mm256_load_ps(xum + size_t(k) * Ns + c), w0);
        }
        emit_vec(o, p0, m0, u0, w0, tp[r], tm[r], tp[nb + r], tm[nb + r], tp[2 * nb + r], tm[2 * nb + r]);
      }
      if constexpr (!OddSector) {
        AccumTile8Avx2(blk.wp.data(), dy, 3 * nb, tp, c, Ns, Yp);
        AccumTile8Avx2(blk.wm.data(), dy, 3 * nb, tm, c, Ns, Ym);
      } else {
        AccumTile8Avx2(blk.wp.data(), dy, 2 * nb, tp, c, Ns, Yp);
        AccumTile8Avx2(blk.wm.data(), dy, 2 * nb, tm, c, Ns, Ym);
        AccumTile8Avx2(blk.wbp.data(), dy_back, nb, tp + 2 * nb, c, Ns, Yep);
        AccumTile8Avx2(blk.wbm.data(), dy_back, nb, tm + 2 * nb, c, Ns, Yem);
      }
    }
  }
}

// L1d-fused Strip-4/5/6 Pure-Cubic (or Pure-Quad) + Exact 2-Term Variational -grad Phi_4 / Phi_4^Huber (kBlk=32 -> 18.4 KiB L1d!)
//   Reuses ga, gb, ua, ub directly in AVX2 registers for BOTH router AND exact Term-1/Term-2 -grad Phi_4!
//   OddSector=false: Even sector -> Yp=X_pp, Ym=X_pm via (Wdp/Wdm, Wup_p4/Wum_p4, Wgp_p4/Wgm_p4)
//   OddSector=true : Odd sector  -> Yp=X_mp, Ym=X_mm via (Wdp/Wdm, Wup_p4/Wum_p4) + back-reaction Yep/Yem via Wgp_p4/Wgm_p4!
//   PureQuad=true  : Strip-5 pure 3-pt quadratic router (c0=c2=0 -> ha=(c1*ga)*ua, hb=(c1*gb)*ub; 100% quartic in -grad Phi_4!)
//   Huber=true     : Strip-6 exact variational Pseudo-Huber w = rsqrt(1 + a*kap*g^2*u^2) (exact J = J^T, A-stable!)
template <bool OddSector, bool PureQuad = false, bool Huber = false>
static inline void FusedPairCubicPhi4DownAvx2(
    const float* __restrict Wgp, const float* __restrict Wgm, int hg,
    const float* __restrict xgp, const float* __restrict xgm,
    const float* __restrict Wup, const float* __restrict Wum, int hu,
    const float* __restrict xup, const float* __restrict xum,
    const float* __restrict coef, int hid,
    const float* __restrict Wdp, const float* __restrict Wdm,
    const float* __restrict Wup_p4, const float* __restrict Wum_p4,
    const float* __restrict Wgp_p4, const float* __restrict Wgm_p4,
    const float* __restrict a_kap,
    int dy, int dy_back, int Nw, int Ns,
    float* __restrict Yp, float* __restrict Ym,
    float* __restrict Yep, float* __restrict Yem) noexcept {
  constexpr int kBlk = 32;
  const __m256 v1 = _mm256_set1_ps(1.0f);
  const __m256 vhalf = _mm256_set1_ps(0.5f);
  const __m256 vthree = _mm256_set1_ps(3.0f);
  auto rsqrt_nr = [&](__m256 x) noexcept {
    __m256 r = _mm256_rsqrt_ps(x);
    return _mm256_mul_ps(_mm256_mul_ps(vhalf, r), _mm256_fnmadd_ps(_mm256_mul_ps(x, r), r, vthree));
  };
  int c = 0;
  for (; c + 24 <= Nw; c += 24) {
    for (int o0 = 0; o0 < hid; o0 += kBlk) {
      const int nb = std::min(kBlk, hid - o0);
      alignas(32) float st[kBlk][24], dt[kBlk][24];
      alignas(32) float su[kBlk][24], du[kBlk][24];
      alignas(32) float sg[kBlk][24], dg[kBlk][24];
      int r = 0;
      for (; r + 4 <= nb; r += 4) {
        const int o = o0 + r;
        alignas(32) float gp[4][24], gm[4][24], up[4][24], um[4][24];
        Tile4x3Avx2(Wgp, o, hg, xgp, c, Ns, gp);
        Tile4x3Avx2(Wgm, o, hg, xgm, c, Ns, gm);
        Tile4x3Avx2(Wup, o, hu, xup, c, Ns, up);
        Tile4x3Avx2(Wum, o, hu, xum, c, Ns, um);
        for (int q = 0; q < 4; ++q) {
          const __m256 c1 = _mm256_set1_ps(coef[3 * (o + q) + 1]);
          const __m256 c0 = PureQuad ? _mm256_setzero_ps() : _mm256_set1_ps(coef[3 * (o + q) + 0]);
          const __m256 c2 = PureQuad ? _mm256_setzero_ps() : _mm256_set1_ps(coef[3 * (o + q) + 2]);
          const __m256 ak = Huber ? _mm256_set1_ps(a_kap[o + q]) : _mm256_setzero_ps();
          for (int v = 0; v < 24; v += 8) {
            const __m256 p = _mm256_load_ps(gp[q] + v), m = _mm256_load_ps(gm[q] + v);
            const __m256 ga = _mm256_add_ps(p, m), gb = _mm256_sub_ps(p, m);
            const __m256 upv = _mm256_load_ps(up[q] + v), umv = _mm256_load_ps(um[q] + v);
            const __m256 ua = _mm256_add_ps(upv, umv), ub = _mm256_sub_ps(upv, umv);
            const __m256 ga2 = _mm256_mul_ps(ga, ga), gb2 = _mm256_mul_ps(gb, gb);
            const __m256 ua2 = _mm256_mul_ps(ua, ua), ub2 = _mm256_mul_ps(ub, ub);
            __m256 ha, hb;
            if constexpr (PureQuad) {
              ha = _mm256_mul_ps(_mm256_mul_ps(c1, ga), ua);
              hb = _mm256_mul_ps(_mm256_mul_ps(c1, gb), ub);
            } else {
              ha = _mm256_mul_ps(_mm256_fmadd_ps(c2, ga2, _mm256_fmadd_ps(c1, ga, c0)), ua);
              hb = _mm256_mul_ps(_mm256_fmadd_ps(c2, gb2, _mm256_fmadd_ps(c1, gb, c0)), ub);
            }
            __m256 eua, eub, ega, egb;
            if constexpr (Huber) {
              const __m256 wa = rsqrt_nr(_mm256_fmadd_ps(ak, _mm256_mul_ps(ga2, ua2), v1));
              const __m256 wb = rsqrt_nr(_mm256_fmadd_ps(ak, _mm256_mul_ps(gb2, ub2), v1));
              eua = _mm256_mul_ps(_mm256_mul_ps(wa, ga2), ua); eub = _mm256_mul_ps(_mm256_mul_ps(wb, gb2), ub);
              ega = _mm256_mul_ps(_mm256_mul_ps(wa, ua2), ga); egb = _mm256_mul_ps(_mm256_mul_ps(wb, ub2), gb);
            } else {
              eua = _mm256_mul_ps(ga2, ua); eub = _mm256_mul_ps(gb2, ub);
              ega = _mm256_mul_ps(ua2, ga); egb = _mm256_mul_ps(ub2, gb);
            }
            _mm256_store_ps(st[r + q] + v, _mm256_add_ps(ha, hb));
            _mm256_store_ps(dt[r + q] + v, _mm256_sub_ps(ha, hb));
            _mm256_store_ps(su[r + q] + v, _mm256_add_ps(eua, eub));
            _mm256_store_ps(du[r + q] + v, _mm256_sub_ps(eua, eub));
            _mm256_store_ps(sg[r + q] + v, _mm256_add_ps(ega, egb));
            _mm256_store_ps(dg[r + q] + v, _mm256_sub_ps(ega, egb));
          }
        }
      }
      for (; r < nb; ++r) {
        const int o = o0 + r;
        const __m256 c1 = _mm256_set1_ps(coef[3 * o + 1]);
        const __m256 c0 = PureQuad ? _mm256_setzero_ps() : _mm256_set1_ps(coef[3 * o + 0]);
        const __m256 c2 = PureQuad ? _mm256_setzero_ps() : _mm256_set1_ps(coef[3 * o + 2]);
        const __m256 ak = Huber ? _mm256_set1_ps(a_kap[o]) : _mm256_setzero_ps();
        __m256 p0 = _mm256_setzero_ps(), p1 = p0, p2 = p0, m0 = p0, m1 = p0, m2 = p0;
        const float* wp = Wgp + size_t(o) * hg, *wm = Wgm + size_t(o) * hg;
        for (int k = 0; k < hg; ++k) {
          const float* xkp = xgp + size_t(k) * Ns + c, *xkm = xgm + size_t(k) * Ns + c;
          const __m256 vp = _mm256_broadcast_ss(wp + k), vm = _mm256_broadcast_ss(wm + k);
          p0 = _mm256_fmadd_ps(vp, _mm256_load_ps(xkp + 0),  p0); m0 = _mm256_fmadd_ps(vm, _mm256_load_ps(xkm + 0),  m0);
          p1 = _mm256_fmadd_ps(vp, _mm256_load_ps(xkp + 8),  p1); m1 = _mm256_fmadd_ps(vm, _mm256_load_ps(xkm + 8),  m1);
          p2 = _mm256_fmadd_ps(vp, _mm256_load_ps(xkp + 16), p2); m2 = _mm256_fmadd_ps(vm, _mm256_load_ps(xkm + 16), m2);
        }
        __m256 u0 = _mm256_setzero_ps(), u1 = u0, u2 = u0, w0 = u0, w1 = u0, w2 = u0;
        const float* wup = Wup + size_t(o) * hu, *wum = Wum + size_t(o) * hu;
        for (int k = 0; k < hu; ++k) {
          const float* xkp = xup + size_t(k) * Ns + c, *xkm = xum + size_t(k) * Ns + c;
          const __m256 vp = _mm256_broadcast_ss(wup + k), vm = _mm256_broadcast_ss(wum + k);
          u0 = _mm256_fmadd_ps(vp, _mm256_load_ps(xkp + 0),  u0); w0 = _mm256_fmadd_ps(vm, _mm256_load_ps(xkm + 0),  w0);
          u1 = _mm256_fmadd_ps(vp, _mm256_load_ps(xkp + 8),  u1); w1 = _mm256_fmadd_ps(vm, _mm256_load_ps(xkm + 8),  w1);
          u2 = _mm256_fmadd_ps(vp, _mm256_load_ps(xkp + 16), u2); w2 = _mm256_fmadd_ps(vm, _mm256_load_ps(xkm + 16), w2);
        }
        auto emit = [&](int v, __m256 gpv, __m256 gmv, __m256 upv, __m256 umv) {
          const __m256 ga = _mm256_add_ps(gpv, gmv), gb = _mm256_sub_ps(gpv, gmv);
          const __m256 ua = _mm256_add_ps(upv, umv), ub = _mm256_sub_ps(upv, umv);
          const __m256 ga2 = _mm256_mul_ps(ga, ga), gb2 = _mm256_mul_ps(gb, gb);
          const __m256 ua2 = _mm256_mul_ps(ua, ua), ub2 = _mm256_mul_ps(ub, ub);
          __m256 ha, hb;
          if constexpr (PureQuad) {
            ha = _mm256_mul_ps(_mm256_mul_ps(c1, ga), ua);
            hb = _mm256_mul_ps(_mm256_mul_ps(c1, gb), ub);
          } else {
            ha = _mm256_mul_ps(_mm256_fmadd_ps(c2, ga2, _mm256_fmadd_ps(c1, ga, c0)), ua);
            hb = _mm256_mul_ps(_mm256_fmadd_ps(c2, gb2, _mm256_fmadd_ps(c1, gb, c0)), ub);
          }
          __m256 eua, eub, ega, egb;
          if constexpr (Huber) {
            const __m256 wa = rsqrt_nr(_mm256_fmadd_ps(ak, _mm256_mul_ps(ga2, ua2), v1));
            const __m256 wb = rsqrt_nr(_mm256_fmadd_ps(ak, _mm256_mul_ps(gb2, ub2), v1));
            eua = _mm256_mul_ps(_mm256_mul_ps(wa, ga2), ua); eub = _mm256_mul_ps(_mm256_mul_ps(wb, gb2), ub);
            ega = _mm256_mul_ps(_mm256_mul_ps(wa, ua2), ga); egb = _mm256_mul_ps(_mm256_mul_ps(wb, ub2), gb);
          } else {
            eua = _mm256_mul_ps(ga2, ua); eub = _mm256_mul_ps(gb2, ub);
            ega = _mm256_mul_ps(ua2, ga); egb = _mm256_mul_ps(ub2, gb);
          }
          _mm256_store_ps(st[r] + v, _mm256_add_ps(ha, hb)); _mm256_store_ps(dt[r] + v, _mm256_sub_ps(ha, hb));
          _mm256_store_ps(su[r] + v, _mm256_add_ps(eua, eub)); _mm256_store_ps(du[r] + v, _mm256_sub_ps(eua, eub));
          _mm256_store_ps(sg[r] + v, _mm256_add_ps(ega, egb)); _mm256_store_ps(dg[r] + v, _mm256_sub_ps(ega, egb));
        };
        emit(0, p0, m0, u0, w0); emit(8, p1, m1, u1, w1); emit(16, p2, m2, u2, w2);
      }
      if constexpr (!OddSector) {
        AccumNTiles24StridedAvx2<3>(Wdp + o0, Wup_p4 + o0, Wgp_p4 + o0, dy, nb, hid, st, su, sg, c, Ns, Yp);
        AccumNTiles24StridedAvx2<3>(Wdm + o0, Wum_p4 + o0, Wgm_p4 + o0, dy, nb, hid, dt, du, dg, c, Ns, Ym);
      } else {
        AccumNTiles24StridedAvx2<2>(Wdp + o0, Wup_p4 + o0, nullptr, dy, nb, hid, st, su, nullptr, c, Ns, Yp);
        AccumNTiles24StridedAvx2<2>(Wdm + o0, Wum_p4 + o0, nullptr, dy, nb, hid, dt, du, nullptr, c, Ns, Ym);
        AccumNTiles24StridedAvx2<1>(Wgp_p4 + o0, nullptr, nullptr, dy_back, nb, hid, sg, nullptr, nullptr, c, Ns, Yep);
        AccumNTiles24StridedAvx2<1>(Wgm_p4 + o0, nullptr, nullptr, dy_back, nb, hid, dg, nullptr, nullptr, c, Ns, Yem);
      }
    }
  }
  for (; c < Nw; c += 8) {
    for (int o0 = 0; o0 < hid; o0 += kBlk) {
      const int nb = std::min(kBlk, hid - o0);
      alignas(32) float st[kBlk][8], dt[kBlk][8];
      alignas(32) float su[kBlk][8], du[kBlk][8];
      alignas(32) float sg[kBlk][8], dg[kBlk][8];
      int r = 0;
      for (; r + 4 <= nb; r += 4) {
        const int o = o0 + r;
        alignas(32) float gp[4][8], gm[4][8], up[4][8], um[4][8];
        Tile4x1Avx2(Wgp, o, hg, xgp, c, Ns, gp);
        Tile4x1Avx2(Wgm, o, hg, xgm, c, Ns, gm);
        Tile4x1Avx2(Wup, o, hu, xup, c, Ns, up);
        Tile4x1Avx2(Wum, o, hu, xum, c, Ns, um);
        for (int q = 0; q < 4; ++q) {
          const __m256 c1 = _mm256_set1_ps(coef[3 * (o + q) + 1]);
          const __m256 c0 = PureQuad ? _mm256_setzero_ps() : _mm256_set1_ps(coef[3 * (o + q) + 0]);
          const __m256 c2 = PureQuad ? _mm256_setzero_ps() : _mm256_set1_ps(coef[3 * (o + q) + 2]);
          const __m256 ak = Huber ? _mm256_set1_ps(a_kap[o + q]) : _mm256_setzero_ps();
          const __m256 p = _mm256_load_ps(gp[q]), m = _mm256_load_ps(gm[q]);
          const __m256 ga = _mm256_add_ps(p, m), gb = _mm256_sub_ps(p, m);
          const __m256 upv = _mm256_load_ps(up[q]), umv = _mm256_load_ps(um[q]);
          const __m256 ua = _mm256_add_ps(upv, umv), ub = _mm256_sub_ps(upv, umv);
          const __m256 ga2 = _mm256_mul_ps(ga, ga), gb2 = _mm256_mul_ps(gb, gb);
          const __m256 ua2 = _mm256_mul_ps(ua, ua), ub2 = _mm256_mul_ps(ub, ub);
          __m256 ha, hb;
          if constexpr (PureQuad) {
            ha = _mm256_mul_ps(_mm256_mul_ps(c1, ga), ua);
            hb = _mm256_mul_ps(_mm256_mul_ps(c1, gb), ub);
          } else {
            ha = _mm256_mul_ps(_mm256_fmadd_ps(c2, ga2, _mm256_fmadd_ps(c1, ga, c0)), ua);
            hb = _mm256_mul_ps(_mm256_fmadd_ps(c2, gb2, _mm256_fmadd_ps(c1, gb, c0)), ub);
          }
          __m256 eua, eub, ega, egb;
          if constexpr (Huber) {
            const __m256 wa = rsqrt_nr(_mm256_fmadd_ps(ak, _mm256_mul_ps(ga2, ua2), v1));
            const __m256 wb = rsqrt_nr(_mm256_fmadd_ps(ak, _mm256_mul_ps(gb2, ub2), v1));
            eua = _mm256_mul_ps(_mm256_mul_ps(wa, ga2), ua); eub = _mm256_mul_ps(_mm256_mul_ps(wb, gb2), ub);
            ega = _mm256_mul_ps(_mm256_mul_ps(wa, ua2), ga); egb = _mm256_mul_ps(_mm256_mul_ps(wb, ub2), gb);
          } else {
            eua = _mm256_mul_ps(ga2, ua); eub = _mm256_mul_ps(gb2, ub);
            ega = _mm256_mul_ps(ua2, ga); egb = _mm256_mul_ps(ub2, gb);
          }
          _mm256_store_ps(st[r + q], _mm256_add_ps(ha, hb)); _mm256_store_ps(dt[r + q], _mm256_sub_ps(ha, hb));
          _mm256_store_ps(su[r + q], _mm256_add_ps(eua, eub)); _mm256_store_ps(du[r + q], _mm256_sub_ps(eua, eub));
          _mm256_store_ps(sg[r + q], _mm256_add_ps(ega, egb)); _mm256_store_ps(dg[r + q], _mm256_sub_ps(ega, egb));
        }
      }
      for (; r < nb; ++r) {
        const int o = o0 + r;
        const __m256 c1 = _mm256_set1_ps(coef[3 * o + 1]);
        const __m256 c0 = PureQuad ? _mm256_setzero_ps() : _mm256_set1_ps(coef[3 * o + 0]);
        const __m256 c2 = PureQuad ? _mm256_setzero_ps() : _mm256_set1_ps(coef[3 * o + 2]);
        const __m256 ak = Huber ? _mm256_set1_ps(a_kap[o]) : _mm256_setzero_ps();
        __m256 p0 = _mm256_setzero_ps(), m0 = p0, u0 = p0, w0 = p0;
        for (int k = 0; k < hg; ++k) {
          p0 = _mm256_fmadd_ps(_mm256_broadcast_ss(Wgp + size_t(o) * hg + k), _mm256_load_ps(xgp + size_t(k) * Ns + c), p0);
          m0 = _mm256_fmadd_ps(_mm256_broadcast_ss(Wgm + size_t(o) * hg + k), _mm256_load_ps(xgm + size_t(k) * Ns + c), m0);
        }
        for (int k = 0; k < hu; ++k) {
          u0 = _mm256_fmadd_ps(_mm256_broadcast_ss(Wup + size_t(o) * hu + k), _mm256_load_ps(xup + size_t(k) * Ns + c), u0);
          w0 = _mm256_fmadd_ps(_mm256_broadcast_ss(Wum + size_t(o) * hu + k), _mm256_load_ps(xum + size_t(k) * Ns + c), w0);
        }
        const __m256 ga = _mm256_add_ps(p0, m0), gb = _mm256_sub_ps(p0, m0);
        const __m256 ua = _mm256_add_ps(u0, w0), ub = _mm256_sub_ps(u0, w0);
        const __m256 ga2 = _mm256_mul_ps(ga, ga), gb2 = _mm256_mul_ps(gb, gb);
        const __m256 ua2 = _mm256_mul_ps(ua, ua), ub2 = _mm256_mul_ps(ub, ub);
        __m256 ha, hb;
        if constexpr (PureQuad) {
          ha = _mm256_mul_ps(_mm256_mul_ps(c1, ga), ua);
          hb = _mm256_mul_ps(_mm256_mul_ps(c1, gb), ub);
        } else {
          ha = _mm256_mul_ps(_mm256_fmadd_ps(c2, ga2, _mm256_fmadd_ps(c1, ga, c0)), ua);
          hb = _mm256_mul_ps(_mm256_fmadd_ps(c2, gb2, _mm256_fmadd_ps(c1, gb, c0)), ub);
        }
        __m256 eua, eub, ega, egb;
        if constexpr (Huber) {
          const __m256 wa = rsqrt_nr(_mm256_fmadd_ps(ak, _mm256_mul_ps(ga2, ua2), v1));
          const __m256 wb = rsqrt_nr(_mm256_fmadd_ps(ak, _mm256_mul_ps(gb2, ub2), v1));
          eua = _mm256_mul_ps(_mm256_mul_ps(wa, ga2), ua); eub = _mm256_mul_ps(_mm256_mul_ps(wb, gb2), ub);
          ega = _mm256_mul_ps(_mm256_mul_ps(wa, ua2), ga); egb = _mm256_mul_ps(_mm256_mul_ps(wb, ub2), gb);
        } else {
          eua = _mm256_mul_ps(ga2, ua); eub = _mm256_mul_ps(gb2, ub);
          ega = _mm256_mul_ps(ua2, ga); egb = _mm256_mul_ps(ub2, gb);
        }
        _mm256_store_ps(st[r], _mm256_add_ps(ha, hb)); _mm256_store_ps(dt[r], _mm256_sub_ps(ha, hb));
        _mm256_store_ps(su[r], _mm256_add_ps(eua, eub)); _mm256_store_ps(du[r], _mm256_sub_ps(eua, eub));
        _mm256_store_ps(sg[r], _mm256_add_ps(ega, egb)); _mm256_store_ps(dg[r], _mm256_sub_ps(ega, egb));
      }
      if constexpr (!OddSector) {
        AccumNTiles8StridedAvx2<3>(Wdp + o0, Wup_p4 + o0, Wgp_p4 + o0, dy, nb, hid, st, su, sg, c, Ns, Yp);
        AccumNTiles8StridedAvx2<3>(Wdm + o0, Wum_p4 + o0, Wgm_p4 + o0, dy, nb, hid, dt, du, dg, c, Ns, Ym);
      } else {
        AccumNTiles8StridedAvx2<2>(Wdp + o0, Wup_p4 + o0, nullptr, dy, nb, hid, st, su, nullptr, c, Ns, Yp);
        AccumNTiles8StridedAvx2<2>(Wdm + o0, Wum_p4 + o0, nullptr, dy, nb, hid, dt, du, nullptr, c, Ns, Ym);
        AccumNTiles8StridedAvx2<1>(Wgp_p4 + o0, nullptr, nullptr, dy_back, nb, hid, sg, nullptr, nullptr, c, Ns, Yep);
        AccumNTiles8StridedAvx2<1>(Wgm_p4 + o0, nullptr, nullptr, dy_back, nb, hid, dg, nullptr, nullptr, c, Ns, Yem);
      }
    }
  }
}

// L1d-fused Pure-Cubic Up + Horner Cubic + Down projection (ZERO 138 KiB sum_buf/diff_buf L2 traffic!)
static inline void FusedPairCubicDownAvx2(const float* __restrict Wgp, const float* __restrict Wgm, int hg,
                                          const float* __restrict xgp, const float* __restrict xgm,
                                          const float* __restrict Wup, const float* __restrict Wum, int hu,
                                          const float* __restrict xup, const float* __restrict xum,
                                          const float* __restrict coef, int hid, bool tied,
                                          const float* __restrict Wdp, const float* __restrict Wdm, int dy,
                                          int Nw, int Ns, float* __restrict Yp, float* __restrict Ym) noexcept {
  constexpr int kMaxHid = 160;
  int c = 0;
  for (; c + 24 <= Nw; c += 24) {
    alignas(32) float st[kMaxHid][24], dt[kMaxHid][24];
    int o = 0;
    for (; o + 4 <= hid; o += 4) {
      alignas(32) float gp[4][24], gm[4][24];
      Tile4x3Avx2(Wgp, o, hg, xgp, c, Ns, gp);
      Tile4x3Avx2(Wgm, o, hg, xgm, c, Ns, gm);
      if (tied) {
        for (int r = 0; r < 4; ++r) {
          const __m256 c0 = _mm256_set1_ps(coef[3 * (o + r) + 0]);
          const __m256 c1 = _mm256_set1_ps(coef[3 * (o + r) + 1]);
          const __m256 c2 = _mm256_set1_ps(coef[3 * (o + r) + 2]);
          for (int v = 0; v < 24; v += 8) {
            const __m256 p = _mm256_load_ps(gp[r] + v), q = _mm256_load_ps(gm[r] + v);
            const __m256 x = _mm256_add_ps(p, q), y = _mm256_sub_ps(p, q);
            const __m256 ha = _mm256_mul_ps(_mm256_fmadd_ps(x, _mm256_fmadd_ps(c2, x, c1), c0), x);
            const __m256 hb = _mm256_mul_ps(_mm256_fmadd_ps(y, _mm256_fmadd_ps(c2, y, c1), c0), y);
            _mm256_store_ps(st[o + r] + v, _mm256_add_ps(ha, hb));
            _mm256_store_ps(dt[o + r] + v, _mm256_sub_ps(ha, hb));
          }
        }
      } else {
        alignas(32) float up[4][24], um[4][24];
        Tile4x3Avx2(Wup, o, hu, xup, c, Ns, up);
        Tile4x3Avx2(Wum, o, hu, xum, c, Ns, um);
        for (int r = 0; r < 4; ++r) {
          const __m256 c0 = _mm256_set1_ps(coef[3 * (o + r) + 0]);
          const __m256 c1 = _mm256_set1_ps(coef[3 * (o + r) + 1]);
          const __m256 c2 = _mm256_set1_ps(coef[3 * (o + r) + 2]);
          for (int v = 0; v < 24; v += 8) {
            const __m256 p = _mm256_load_ps(gp[r] + v), q = _mm256_load_ps(gm[r] + v);
            const __m256 x = _mm256_add_ps(p, q), y = _mm256_sub_ps(p, q);
            const __m256 upv = _mm256_load_ps(up[r] + v), umv = _mm256_load_ps(um[r] + v);
            const __m256 ua = _mm256_add_ps(upv, umv), ub = _mm256_sub_ps(upv, umv);
            const __m256 ha = _mm256_mul_ps(_mm256_fmadd_ps(x, _mm256_fmadd_ps(c2, x, c1), c0), ua);
            const __m256 hb = _mm256_mul_ps(_mm256_fmadd_ps(y, _mm256_fmadd_ps(c2, y, c1), c0), ub);
            _mm256_store_ps(st[o + r] + v, _mm256_add_ps(ha, hb));
            _mm256_store_ps(dt[o + r] + v, _mm256_sub_ps(ha, hb));
          }
        }
      }
    }
    for (; o < hid; ++o) {
      const __m256 c0 = _mm256_set1_ps(coef[3 * o + 0]);
      const __m256 c1 = _mm256_set1_ps(coef[3 * o + 1]);
      const __m256 c2 = _mm256_set1_ps(coef[3 * o + 2]);
      __m256 p0 = _mm256_setzero_ps(), p1 = p0, p2 = p0, q0 = p0, q1 = p0, q2 = p0;
      const float* wp = Wgp + size_t(o) * hg, *wm = Wgm + size_t(o) * hg;
      for (int k = 0; k < hg; ++k) {
        const float* xkp = xgp + size_t(k) * Ns + c, *xkm = xgm + size_t(k) * Ns + c;
        const __m256 vp = _mm256_broadcast_ss(wp + k), vm = _mm256_broadcast_ss(wm + k);
        p0 = _mm256_fmadd_ps(vp, _mm256_load_ps(xkp + 0),  p0); q0 = _mm256_fmadd_ps(vm, _mm256_load_ps(xkm + 0),  q0);
        p1 = _mm256_fmadd_ps(vp, _mm256_load_ps(xkp + 8),  p1); q1 = _mm256_fmadd_ps(vm, _mm256_load_ps(xkm + 8),  q1);
        p2 = _mm256_fmadd_ps(vp, _mm256_load_ps(xkp + 16), p2); q2 = _mm256_fmadd_ps(vm, _mm256_load_ps(xkm + 16), q2);
      }
      alignas(32) float ga[24], gb[24];
      _mm256_store_ps(ga + 0, _mm256_add_ps(p0, q0)); _mm256_store_ps(gb + 0, _mm256_sub_ps(p0, q0));
      _mm256_store_ps(ga + 8, _mm256_add_ps(p1, q1)); _mm256_store_ps(gb + 8, _mm256_sub_ps(p1, q1));
      _mm256_store_ps(ga + 16, _mm256_add_ps(p2, q2)); _mm256_store_ps(gb + 16, _mm256_sub_ps(p2, q2));
      if (tied) {
        for (int v = 0; v < 24; v += 8) {
          const __m256 x = _mm256_load_ps(ga + v), y = _mm256_load_ps(gb + v);
          const __m256 ha = _mm256_mul_ps(_mm256_fmadd_ps(x, _mm256_fmadd_ps(c2, x, c1), c0), x);
          const __m256 hb = _mm256_mul_ps(_mm256_fmadd_ps(y, _mm256_fmadd_ps(c2, y, c1), c0), y);
          _mm256_store_ps(st[o] + v, _mm256_add_ps(ha, hb));
          _mm256_store_ps(dt[o] + v, _mm256_sub_ps(ha, hb));
        }
      } else {
        __m256 u0 = _mm256_setzero_ps(), u1 = u0, u2 = u0, w0 = u0, w1 = u0, w2 = u0;
        const float* wup = Wup + size_t(o) * hu, *wum = Wum + size_t(o) * hu;
        for (int k = 0; k < hu; ++k) {
          const float* xkp = xup + size_t(k) * Ns + c, *xkm = xum + size_t(k) * Ns + c;
          const __m256 vp = _mm256_broadcast_ss(wup + k), vm = _mm256_broadcast_ss(wum + k);
          u0 = _mm256_fmadd_ps(vp, _mm256_load_ps(xkp + 0),  u0); w0 = _mm256_fmadd_ps(vm, _mm256_load_ps(xkm + 0),  w0);
          u1 = _mm256_fmadd_ps(vp, _mm256_load_ps(xkp + 8),  u1); w1 = _mm256_fmadd_ps(vm, _mm256_load_ps(xkm + 8),  w1);
          u2 = _mm256_fmadd_ps(vp, _mm256_load_ps(xkp + 16), u2); w2 = _mm256_fmadd_ps(vm, _mm256_load_ps(xkm + 16), w2);
        }
        auto emit = [&](int v, __m256 upv, __m256 umv) {
          const __m256 x = _mm256_load_ps(ga + v), y = _mm256_load_ps(gb + v);
          const __m256 ha = _mm256_mul_ps(_mm256_fmadd_ps(x, _mm256_fmadd_ps(c2, x, c1), c0), _mm256_add_ps(upv, umv));
          const __m256 hb = _mm256_mul_ps(_mm256_fmadd_ps(y, _mm256_fmadd_ps(c2, y, c1), c0), _mm256_sub_ps(upv, umv));
          _mm256_store_ps(st[o] + v, _mm256_add_ps(ha, hb));
          _mm256_store_ps(dt[o] + v, _mm256_sub_ps(ha, hb));
        };
        emit(0, u0, w0); emit(8, u1, w1); emit(16, u2, w2);
      }
    }
    AccumTile24Avx2(Wdp, dy, hid, st, c, Ns, Yp);
    AccumTile24Avx2(Wdm, dy, hid, dt, c, Ns, Ym);
  }
  for (; c < Nw; c += 8) {
    alignas(32) float st[kMaxHid][8], dt[kMaxHid][8];
    int o = 0;
    for (; o + 4 <= hid; o += 4) {
      alignas(32) float gp[4][8], gm[4][8];
      Tile4x1Avx2(Wgp, o, hg, xgp, c, Ns, gp);
      Tile4x1Avx2(Wgm, o, hg, xgm, c, Ns, gm);
      if (tied) {
        for (int r = 0; r < 4; ++r) {
          const __m256 c0 = _mm256_set1_ps(coef[3 * (o + r) + 0]);
          const __m256 c1 = _mm256_set1_ps(coef[3 * (o + r) + 1]);
          const __m256 c2 = _mm256_set1_ps(coef[3 * (o + r) + 2]);
          const __m256 p = _mm256_load_ps(gp[r]), q = _mm256_load_ps(gm[r]);
          const __m256 x = _mm256_add_ps(p, q), y = _mm256_sub_ps(p, q);
          const __m256 ha = _mm256_mul_ps(_mm256_fmadd_ps(x, _mm256_fmadd_ps(c2, x, c1), c0), x);
          const __m256 hb = _mm256_mul_ps(_mm256_fmadd_ps(y, _mm256_fmadd_ps(c2, y, c1), c0), y);
          _mm256_store_ps(st[o + r], _mm256_add_ps(ha, hb));
          _mm256_store_ps(dt[o + r], _mm256_sub_ps(ha, hb));
        }
      } else {
        alignas(32) float up[4][8], um[4][8];
        Tile4x1Avx2(Wup, o, hu, xup, c, Ns, up);
        Tile4x1Avx2(Wum, o, hu, xum, c, Ns, um);
        for (int r = 0; r < 4; ++r) {
          const __m256 c0 = _mm256_set1_ps(coef[3 * (o + r) + 0]);
          const __m256 c1 = _mm256_set1_ps(coef[3 * (o + r) + 1]);
          const __m256 c2 = _mm256_set1_ps(coef[3 * (o + r) + 2]);
          const __m256 p = _mm256_load_ps(gp[r]), q = _mm256_load_ps(gm[r]);
          const __m256 x = _mm256_add_ps(p, q), y = _mm256_sub_ps(p, q);
          const __m256 ua = _mm256_add_ps(_mm256_load_ps(up[r]), _mm256_load_ps(um[r]));
          const __m256 ub = _mm256_sub_ps(_mm256_load_ps(up[r]), _mm256_load_ps(um[r]));
          const __m256 ha = _mm256_mul_ps(_mm256_fmadd_ps(x, _mm256_fmadd_ps(c2, x, c1), c0), ua);
          const __m256 hb = _mm256_mul_ps(_mm256_fmadd_ps(y, _mm256_fmadd_ps(c2, y, c1), c0), ub);
          _mm256_store_ps(st[o + r], _mm256_add_ps(ha, hb));
          _mm256_store_ps(dt[o + r], _mm256_sub_ps(ha, hb));
        }
      }
    }
    for (; o < hid; ++o) {
      const __m256 c0 = _mm256_set1_ps(coef[3 * o + 0]);
      const __m256 c1 = _mm256_set1_ps(coef[3 * o + 1]);
      const __m256 c2 = _mm256_set1_ps(coef[3 * o + 2]);
      __m256 p0 = _mm256_setzero_ps(), q0 = p0;
      for (int k = 0; k < hg; ++k) {
        p0 = _mm256_fmadd_ps(_mm256_broadcast_ss(Wgp + size_t(o) * hg + k), _mm256_load_ps(xgp + size_t(k) * Ns + c), p0);
        q0 = _mm256_fmadd_ps(_mm256_broadcast_ss(Wgm + size_t(o) * hg + k), _mm256_load_ps(xgm + size_t(k) * Ns + c), q0);
      }
      const __m256 x = _mm256_add_ps(p0, q0), y = _mm256_sub_ps(p0, q0);
      __m256 ua = x, ub = y;
      if (!tied) {
        __m256 u0 = _mm256_setzero_ps(), w0 = u0;
        for (int k = 0; k < hu; ++k) {
          u0 = _mm256_fmadd_ps(_mm256_broadcast_ss(Wup + size_t(o) * hu + k), _mm256_load_ps(xup + size_t(k) * Ns + c), u0);
          w0 = _mm256_fmadd_ps(_mm256_broadcast_ss(Wum + size_t(o) * hu + k), _mm256_load_ps(xum + size_t(k) * Ns + c), w0);
        }
        ua = _mm256_add_ps(u0, w0); ub = _mm256_sub_ps(u0, w0);
      }
      const __m256 ha = _mm256_mul_ps(_mm256_fmadd_ps(x, _mm256_fmadd_ps(c2, x, c1), c0), ua);
      const __m256 hb = _mm256_mul_ps(_mm256_fmadd_ps(y, _mm256_fmadd_ps(c2, y, c1), c0), ub);
      _mm256_store_ps(st[o], _mm256_add_ps(ha, hb));
      _mm256_store_ps(dt[o], _mm256_sub_ps(ha, hb));
    }
    AccumTile8Avx2(Wdp, dy, hid, st, c, Ns, Yp);
    AccumTile8Avx2(Wdm, dy, hid, dt, c, Ns, Ym);
  }
}

// Linear-packed L1d-fused Odd x Odd Chiral Flux + Down projection (100% packed 3x4 on 11x11!)
static inline void FusedPairOddOddDownPackedAvx2(
    const float* __restrict W1p32, const float* __restrict W1m32,
    const float* __restrict W2p32, const float* __restrict W2m32,
    const float* __restrict W1p, const float* __restrict W1m,
    const float* __restrict W2p, const float* __restrict W2m,
    int hid, int hdim, const float* __restrict xp, const float* __restrict xm,
    const float* __restrict Wdp32, const float* __restrict Wdm32,
    const float* __restrict Wdp, const float* __restrict Wdm, int dy,
    int Nw, int Ns, float* __restrict Yp, float* __restrict Ym) noexcept {
  constexpr int kMaxHid = 160;
  int c = 0;
  for (; c + 32 <= Nw; c += 32) {
    alignas(32) float st[kMaxHid][32], dt[kMaxHid][32];
    const float *p1p = W1p32, *p1m = W1m32, *p2p = W2p32, *p2m = W2m32;
    int o = 0;
    for (; o + 3 <= hid && (hid - o != 4); o += 3) {
      alignas(32) float p1[3][32], p2[3][32], m1[3][32], m2[3][32];
      Tile3x4PackedAvx2(p1p, hdim, xp, c, Ns, p1); p1p += size_t(3) * hdim;
      Tile3x4PackedAvx2(p2p, hdim, xp, c, Ns, p2); p2p += size_t(3) * hdim;
      Tile3x4PackedAvx2(p1m, hdim, xm, c, Ns, m1); p1m += size_t(3) * hdim;
      Tile3x4PackedAvx2(p2m, hdim, xm, c, Ns, m2); p2m += size_t(3) * hdim;
      for (int r = 0; r < 3; ++r) {
        for (int v = 0; v < 32; v += 8) {
          const __m256 a1 = _mm256_load_ps(p1[r] + v), b1 = _mm256_load_ps(m1[r] + v);
          const __m256 a2 = _mm256_load_ps(p2[r] + v), b2 = _mm256_load_ps(m2[r] + v);
          const __m256 oa = _mm256_mul_ps(_mm256_add_ps(a1, b1), _mm256_add_ps(a2, b2));
          const __m256 ob = _mm256_mul_ps(_mm256_sub_ps(a1, b1), _mm256_sub_ps(a2, b2));
          _mm256_store_ps(st[o + r] + v, _mm256_add_ps(oa, ob));
          _mm256_store_ps(dt[o + r] + v, _mm256_sub_ps(oa, ob));
        }
      }
    }
    for (; o + 2 <= hid; o += 2) {
      alignas(32) float p1[2][32], p2[2][32], m1[2][32], m2[2][32];
      Tile2x4PackedAvx2(p1p, hdim, xp, c, Ns, p1); p1p += size_t(2) * hdim;
      Tile2x4PackedAvx2(p2p, hdim, xp, c, Ns, p2); p2p += size_t(2) * hdim;
      Tile2x4PackedAvx2(p1m, hdim, xm, c, Ns, m1); p1m += size_t(2) * hdim;
      Tile2x4PackedAvx2(p2m, hdim, xm, c, Ns, m2); p2m += size_t(2) * hdim;
      for (int r = 0; r < 2; ++r) {
        for (int v = 0; v < 32; v += 8) {
          const __m256 a1 = _mm256_load_ps(p1[r] + v), b1 = _mm256_load_ps(m1[r] + v);
          const __m256 a2 = _mm256_load_ps(p2[r] + v), b2 = _mm256_load_ps(m2[r] + v);
          const __m256 oa = _mm256_mul_ps(_mm256_add_ps(a1, b1), _mm256_add_ps(a2, b2));
          const __m256 ob = _mm256_mul_ps(_mm256_sub_ps(a1, b1), _mm256_sub_ps(a2, b2));
          _mm256_store_ps(st[o + r] + v, _mm256_add_ps(oa, ob));
          _mm256_store_ps(dt[o + r] + v, _mm256_sub_ps(oa, ob));
        }
      }
    }
    for (; o < hid; ++o) {
      alignas(32) float p1[32], p2[32], m1[32], m2[32];
      Tile1x4Avx2(W1p, o, hdim, xp, c, Ns, p1);
      Tile1x4Avx2(W2p, o, hdim, xp, c, Ns, p2);
      Tile1x4Avx2(W1m, o, hdim, xm, c, Ns, m1);
      Tile1x4Avx2(W2m, o, hdim, xm, c, Ns, m2);
      for (int v = 0; v < 32; v += 8) {
        const __m256 a1 = _mm256_load_ps(p1 + v), b1 = _mm256_load_ps(m1 + v);
        const __m256 a2 = _mm256_load_ps(p2 + v), b2 = _mm256_load_ps(m2 + v);
        const __m256 oa = _mm256_mul_ps(_mm256_add_ps(a1, b1), _mm256_add_ps(a2, b2));
        const __m256 ob = _mm256_mul_ps(_mm256_sub_ps(a1, b1), _mm256_sub_ps(a2, b2));
        _mm256_store_ps(st[o] + v, _mm256_add_ps(oa, ob));
        _mm256_store_ps(dt[o] + v, _mm256_sub_ps(oa, ob));
      }
    }
    AccumTile32PackedAvx2(Wdp32, dy, hid, st, c, Ns, Yp);
    AccumTile32PackedAvx2(Wdm32, dy, hid, dt, c, Ns, Ym);
  }
  if (c < Nw) {
    FusedPairOddOddDownAvx2(W1p, W1m, W2p, W2m, hid, hdim, xp + c, xm + c,
                            Wdp, Wdm, dy, Nw - c, Ns, Yp + c, Ym + c);
  }
}

// L1d-fused Odd x Odd Chiral Flux + Down projection (3x4 32-col primary -> 4 passes on 11x11, 0 tail!)
static inline void FusedPairOddOddDownAvx2(const float* __restrict W1p, const float* __restrict W1m,
                                           const float* __restrict W2p, const float* __restrict W2m,
                                           int hid, int hdim, const float* __restrict xp, const float* __restrict xm,
                                           const float* __restrict Wdp, const float* __restrict Wdm, int dy,
                                           int Nw, int Ns, float* __restrict Yp, float* __restrict Ym) noexcept {
  constexpr int kMaxHid = 160;
  int c = 0;
  for (; c + 32 <= Nw; c += 32) {
    alignas(32) float st[kMaxHid][32], dt[kMaxHid][32];
    int o = 0;
    for (; o + 3 <= hid && (hid - o != 4); o += 3) {
      alignas(32) float p1[3][32], p2[3][32], m1[3][32], m2[3][32];
      Tile3x4Avx2(W1p, o, hdim, xp, c, Ns, p1);
      Tile3x4Avx2(W2p, o, hdim, xp, c, Ns, p2);
      Tile3x4Avx2(W1m, o, hdim, xm, c, Ns, m1);
      Tile3x4Avx2(W2m, o, hdim, xm, c, Ns, m2);
      for (int r = 0; r < 3; ++r) {
        for (int v = 0; v < 32; v += 8) {
          const __m256 a1 = _mm256_load_ps(p1[r] + v), b1 = _mm256_load_ps(m1[r] + v);
          const __m256 a2 = _mm256_load_ps(p2[r] + v), b2 = _mm256_load_ps(m2[r] + v);
          const __m256 oa = _mm256_mul_ps(_mm256_add_ps(a1, b1), _mm256_add_ps(a2, b2));
          const __m256 ob = _mm256_mul_ps(_mm256_sub_ps(a1, b1), _mm256_sub_ps(a2, b2));
          _mm256_store_ps(st[o + r] + v, _mm256_add_ps(oa, ob));
          _mm256_store_ps(dt[o + r] + v, _mm256_sub_ps(oa, ob));
        }
      }
    }
    for (; o + 2 <= hid; o += 2) {
      alignas(32) float p1[2][32], p2[2][32], m1[2][32], m2[2][32];
      Tile2x4Avx2(W1p, o, hdim, xp, c, Ns, p1);
      Tile2x4Avx2(W2p, o, hdim, xp, c, Ns, p2);
      Tile2x4Avx2(W1m, o, hdim, xm, c, Ns, m1);
      Tile2x4Avx2(W2m, o, hdim, xm, c, Ns, m2);
      for (int r = 0; r < 2; ++r) {
        for (int v = 0; v < 32; v += 8) {
          const __m256 a1 = _mm256_load_ps(p1[r] + v), b1 = _mm256_load_ps(m1[r] + v);
          const __m256 a2 = _mm256_load_ps(p2[r] + v), b2 = _mm256_load_ps(m2[r] + v);
          const __m256 oa = _mm256_mul_ps(_mm256_add_ps(a1, b1), _mm256_add_ps(a2, b2));
          const __m256 ob = _mm256_mul_ps(_mm256_sub_ps(a1, b1), _mm256_sub_ps(a2, b2));
          _mm256_store_ps(st[o + r] + v, _mm256_add_ps(oa, ob));
          _mm256_store_ps(dt[o + r] + v, _mm256_sub_ps(oa, ob));
        }
      }
    }
    for (; o < hid; ++o) {
      alignas(32) float p1[32], p2[32], m1[32], m2[32];
      Tile1x4Avx2(W1p, o, hdim, xp, c, Ns, p1);
      Tile1x4Avx2(W2p, o, hdim, xp, c, Ns, p2);
      Tile1x4Avx2(W1m, o, hdim, xm, c, Ns, m1);
      Tile1x4Avx2(W2m, o, hdim, xm, c, Ns, m2);
      for (int v = 0; v < 32; v += 8) {
        const __m256 a1 = _mm256_load_ps(p1 + v), b1 = _mm256_load_ps(m1 + v);
        const __m256 a2 = _mm256_load_ps(p2 + v), b2 = _mm256_load_ps(m2 + v);
        const __m256 oa = _mm256_mul_ps(_mm256_add_ps(a1, b1), _mm256_add_ps(a2, b2));
        const __m256 ob = _mm256_mul_ps(_mm256_sub_ps(a1, b1), _mm256_sub_ps(a2, b2));
        _mm256_store_ps(st[o] + v, _mm256_add_ps(oa, ob));
        _mm256_store_ps(dt[o] + v, _mm256_sub_ps(oa, ob));
      }
    }
    AccumTile32Avx2(Wdp, dy, hid, st, c, Ns, Yp);
    AccumTile32Avx2(Wdm, dy, hid, dt, c, Ns, Ym);
  }
  for (; c + 24 <= Nw; c += 24) {
    alignas(32) float st[kMaxHid][24], dt[kMaxHid][24];
    int o = 0;
    for (; o + 4 <= hid; o += 4) {
      alignas(32) float p1[4][24], m1[4][24], p2[4][24], m2[4][24];
      Tile4x3Avx2(W1p, o, hdim, xp, c, Ns, p1);
      Tile4x3Avx2(W1m, o, hdim, xm, c, Ns, m1);
      Tile4x3Avx2(W2p, o, hdim, xp, c, Ns, p2);
      Tile4x3Avx2(W2m, o, hdim, xm, c, Ns, m2);
      for (int r = 0; r < 4; ++r) {
        for (int v = 0; v < 24; v += 8) {
          const __m256 a1 = _mm256_load_ps(p1[r] + v), b1 = _mm256_load_ps(m1[r] + v);
          const __m256 a2 = _mm256_load_ps(p2[r] + v), b2 = _mm256_load_ps(m2[r] + v);
          const __m256 oa = _mm256_mul_ps(_mm256_add_ps(a1, b1), _mm256_add_ps(a2, b2));
          const __m256 ob = _mm256_mul_ps(_mm256_sub_ps(a1, b1), _mm256_sub_ps(a2, b2));
          _mm256_store_ps(st[o + r] + v, _mm256_add_ps(oa, ob));
          _mm256_store_ps(dt[o + r] + v, _mm256_sub_ps(oa, ob));
        }
      }
    }
    for (; o < hid; ++o) {
      __m256 a10 = _mm256_setzero_ps(), a11 = a10, a12 = a10, b10 = a10, b11 = a10, b12 = a10;
      __m256 a20 = a10, a21 = a10, a22 = a10, b20 = a10, b21 = a10, b22 = a10;
      for (int k = 0; k < hdim; ++k) {
        const float* xkp = xp + size_t(k) * Ns + c, *xkm = xm + size_t(k) * Ns + c;
        const __m256 xp0 = _mm256_load_ps(xkp), xp1 = _mm256_load_ps(xkp + 8), xp2 = _mm256_load_ps(xkp + 16);
        const __m256 xm0 = _mm256_load_ps(xkm), xm1 = _mm256_load_ps(xkm + 8), xm2 = _mm256_load_ps(xkm + 16);
        __m256 v = _mm256_broadcast_ss(W1p + size_t(o) * hdim + k);
        a10 = _mm256_fmadd_ps(v, xp0, a10); a11 = _mm256_fmadd_ps(v, xp1, a11); a12 = _mm256_fmadd_ps(v, xp2, a12);
        v = _mm256_broadcast_ss(W1m + size_t(o) * hdim + k);
        b10 = _mm256_fmadd_ps(v, xm0, b10); b11 = _mm256_fmadd_ps(v, xm1, b11); b12 = _mm256_fmadd_ps(v, xm2, b12);
        v = _mm256_broadcast_ss(W2p + size_t(o) * hdim + k);
        a20 = _mm256_fmadd_ps(v, xp0, a20); a21 = _mm256_fmadd_ps(v, xp1, a21); a22 = _mm256_fmadd_ps(v, xp2, a22);
        v = _mm256_broadcast_ss(W2m + size_t(o) * hdim + k);
        b20 = _mm256_fmadd_ps(v, xm0, b20); b21 = _mm256_fmadd_ps(v, xm1, b21); b22 = _mm256_fmadd_ps(v, xm2, b22);
      }
      auto emit = [&](int v, __m256 u1, __m256 v1, __m256 u2, __m256 v2) {
        const __m256 oa = _mm256_mul_ps(_mm256_add_ps(u1, v1), _mm256_add_ps(u2, v2));
        const __m256 ob = _mm256_mul_ps(_mm256_sub_ps(u1, v1), _mm256_sub_ps(u2, v2));
        _mm256_store_ps(st[o] + v, _mm256_add_ps(oa, ob));
        _mm256_store_ps(dt[o] + v, _mm256_sub_ps(oa, ob));
      };
      emit(0, a10, b10, a20, b20); emit(8, a11, b11, a21, b21); emit(16, a12, b12, a22, b22);
    }
    AccumTile24Avx2(Wdp, dy, hid, st, c, Ns, Yp);
    AccumTile24Avx2(Wdm, dy, hid, dt, c, Ns, Ym);
  }
  for (; c < Nw; c += 8) {
    alignas(32) float st[kMaxHid][8], dt[kMaxHid][8];
    int o = 0;
    for (; o + 4 <= hid; o += 4) {
      alignas(32) float p1[4][8], m1[4][8], p2[4][8], m2[4][8];
      Tile4x1Avx2(W1p, o, hdim, xp, c, Ns, p1);
      Tile4x1Avx2(W1m, o, hdim, xm, c, Ns, m1);
      Tile4x1Avx2(W2p, o, hdim, xp, c, Ns, p2);
      Tile4x1Avx2(W2m, o, hdim, xm, c, Ns, m2);
      for (int r = 0; r < 4; ++r) {
        const __m256 a1 = _mm256_load_ps(p1[r]), b1 = _mm256_load_ps(m1[r]);
        const __m256 a2 = _mm256_load_ps(p2[r]), b2 = _mm256_load_ps(m2[r]);
        const __m256 oa = _mm256_mul_ps(_mm256_add_ps(a1, b1), _mm256_add_ps(a2, b2));
        const __m256 ob = _mm256_mul_ps(_mm256_sub_ps(a1, b1), _mm256_sub_ps(a2, b2));
        _mm256_store_ps(st[o + r], _mm256_add_ps(oa, ob));
        _mm256_store_ps(dt[o + r], _mm256_sub_ps(oa, ob));
      }
    }
    for (; o < hid; ++o) {
      __m256 a1 = _mm256_setzero_ps(), b1 = a1, a2 = a1, b2 = a1;
      for (int k = 0; k < hdim; ++k) {
        const __m256 x0 = _mm256_load_ps(xp + size_t(k) * Ns + c);
        const __m256 x1 = _mm256_load_ps(xm + size_t(k) * Ns + c);
        a1 = _mm256_fmadd_ps(_mm256_broadcast_ss(W1p + size_t(o) * hdim + k), x0, a1);
        b1 = _mm256_fmadd_ps(_mm256_broadcast_ss(W1m + size_t(o) * hdim + k), x1, b1);
        a2 = _mm256_fmadd_ps(_mm256_broadcast_ss(W2p + size_t(o) * hdim + k), x0, a2);
        b2 = _mm256_fmadd_ps(_mm256_broadcast_ss(W2m + size_t(o) * hdim + k), x1, b2);
      }
      const __m256 oa = _mm256_mul_ps(_mm256_add_ps(a1, b1), _mm256_add_ps(a2, b2));
      const __m256 ob = _mm256_mul_ps(_mm256_sub_ps(a1, b1), _mm256_sub_ps(a2, b2));
      _mm256_store_ps(st[o], _mm256_add_ps(oa, ob));
      _mm256_store_ps(dt[o], _mm256_sub_ps(oa, ob));
    }
    AccumTile8Avx2(Wdp, dy, hid, st, c, Ns, Yp);
    AccumTile8Avx2(Wdm, dy, hid, dt, c, Ns, Ym);
  }
}

// Shared immutable prepacked model data for PDEC1 v3 on a given square board (R, C).
struct FastModelData {
  pdec3::Model mdl;
  pdec4load::V4Meta v4meta;
  int R = 11, C = 11, N = 121, Nw = 128, Np = 144;
  int PR = 15, PC = 15, P0 = 32, Span = 168, PadN = 240;

  // PDE dense 12-bond & on-site packed matrices
  std::vector<float> W_disp, W_disp_T, Ast_T;
  int disp_off[2 * pdec3::kHalf] = {};

  // Exact C2 x sigma irrep-factored PDE matrices for ANY even Hs <= 32 (5.44x fewer exchange MACs, zero approximation!)
  bool use_irrep_pde = false;
  std::vector<float> W_ir_pp, W_ir_pm, W_ir_mp, W_ir_mm;  // [P x 11P], [P x 11P], [2P x 16P], [2P x 16P]
  std::vector<float> W_ir_pp32, W_ir_pm32, W_ir_mp32, W_ir_mm32;  // Linear PackMat32 for 4-full-GEMM path!
  // L1d-chunked (<=4-ch Stencil + Irrep GEMM) weight slices (kept for diagnostics)
  struct PdeIrChunk {
    int sector = 0;   // 0=pp, 1=pm, 2=mp, 3=mm
    int q_off = 0;    // channel offset in q_pad_[0..D-1]
    int ch_off = 0;   // channel offset inside sector
    int nc = 0;       // 1..4 channels in this chunk
    std::vector<float> ws, wf, w6, w7;
    std::vector<float> ws32, wf32, w632, w732;
  };
  std::vector<PdeIrChunk> pde_chunks;
  std::vector<float> dAm_ee, dAm_oo, dAo_ee, dAo_oo;      // Sparse occupied-cell deltas [2P x 2P], [4P x 4P]
  std::vector<float> Bb_q;                                // [D][Np] (pp[P], pm[P], mp[2P], mm[2P])
  std::vector<float> hvec_q;                              // Qir @ hvec [D] (nonzero only on pm[P..2P-1])

  // L1d-chunked K-blocked CatcherLocal pw weight slices (eliminates 129 KiB loc_* L2 spills!)
  struct LocChunk {
    int grp = 0;   // 0=ep, 1=em, 2=op, 3=om
    int ch0 = 0, nc = 0;
    std::vector<float> w_same, w_flip, w_mp, w_mm;
    std::vector<float> w_same32, w_flip32, w_mp32, w_mm32;
  };

  struct OnTerm { float w; int b; };
  std::vector<OnTerm> alist;
  std::vector<int> abeg;

  // Pre-transposed Walsh-Hadamard backward weights + 24-row PackMat32 V_on blocks!
  std::vector<float> on_WppT, on_WpmT, on_WmpT, on_WmmT;
  std::vector<float> on_bdiff, on_al4;
  struct VonBlk {
    int r0 = 0, rm = 0;
    std::vector<float> wpp32, wpm32, wmp32, wmm32;
    std::vector<float> wppT32, wpmT32, wmpT32, wmmT32;
  };
  std::vector<VonBlk> von_blks;

  // Padded border field Bb_pad[D][PadN] & sq -> padded index map
  std::vector<float> Bb_pad;
  std::vector<int> sq2p;

  // Precomputed constant stem border features [Np] + linear-packed Stem weights
  std::vector<float> fpp_edge, fpm_edge, fmp_edge, fmm_edge;
  std::vector<float> st_Wpp32, st_Wpm32, st_Wmp32, st_Wmm32;

  // Pre-packed L1d-contiguous concatenated Phi4 down-projection panels (32-wide: 5 passes on me=160, 2x24 on mo=48!)
  static constexpr int kPhi4Blk = 32;

  // Per-stage prepacked Catcher data (1 stage for v3/v4/v5/v6/S3-S6; 2 untied stages for S7!)
  struct FastStageData {
    // Raw small/stencil/SE/poly vectors for this stage
    std::vector<float> cat_alpha, cat_g1;
    std::vector<float> dw_pp, dw_pm, dw_mp, dw_mm, fl_pp, fl_pm, fl_mp, fl_mm;
    std::vector<float> dr_mp_e, dr_mm_e, dr_mp_o, dr_mm_o;
    std::vector<float> cat_g3, cat_g2;
    std::vector<float> se_W1pp, se_W2pp, se_Wpp, se_bpp, se_Wpm, se_W1pm, se_W2pm;
    std::vector<float> cb_ce, cb_co;

    // Prepacked local K-chunks
    std::vector<LocChunk> loc_chunks;

    // Pre-split [Wp | Wm] pair-projection weights (Wq pre-scaled by kLog2E / sqrt(dh))
    std::vector<float> att_Wq_p, att_Wq_m, att_Wk_p, att_Wk_m;
    std::vector<float> att_Wve_p, att_Wve_m, att_Wvo_p, att_Wvo_m;
    std::vector<float> att_Wqkv_p, att_Wqkv_m;  // Stacked [Wq; Wk; Wve] for ONE pass over (ep, em)!
    std::vector<float> att_Wqkv_p32, att_Wqkv_m32, att_Wvo_p32, att_Wvo_m32;
    std::vector<float> cb_Wge_p, cb_Wge_m, cb_Wue_p, cb_Wue_m;
    std::vector<float> cb_Wgo_p, cb_Wgo_m, cb_Wuo_p, cb_Wuo_m;
    std::vector<float> oo_W1_p, oo_W1_m, oo_W2_p, oo_W2_m;
    std::vector<float> oo_W1_p32, oo_W1_m32, oo_W2_p32, oo_W2_m32;

    // Pre-scaled residual output projection weights (eliminates ls1/ls2/ls3 runtime scale + tmp_x_!)
    std::vector<float> pw_pp_s, pw_pm_s, pw_mp_s, pw_mm_s;
    std::vector<float> pw_pp_s32, pw_pm_s32, pw_mp_s32, pw_mm_s32;
    std::vector<float> att_Woe_pp_s, att_Woe_pm_s, att_Woo_mp_s, att_Woo_mm_s;
    std::vector<float> att_Woe_pp_s32, att_Woe_pm_s32, att_Woo_mp_s32, att_Woo_mm_s32;
    std::vector<float> cb_Wde_pp_s, cb_Wde_pm_s, cb_Wdo_mp_s, cb_Wdo_mm_s;
    std::vector<float> oo_Wpp_s, oo_Wpm_s;
    std::vector<float> oo_Wpp_s32, oo_Wpm_s32;
    // Strip-4/5/6/7 pre-transposed & pre-scaled exact variational -grad Phi_4 pullback matrices
    std::vector<float> phi4_Wue_pp_s, phi4_Wue_pm_s, phi4_Wge_pp_s, phi4_Wge_pm_s;
    std::vector<float> phi4_Wgo_pp_s, phi4_Wgo_pm_s, phi4_Wuo_mp_s, phi4_Wuo_mm_s;
    std::vector<float> phi4_ak_e, phi4_ak_o;
    std::vector<Phi4DownBlk> phi4_e_blks, phi4_o_blks;

    // Pre-scaled base-2 polar / Yukawa attention biases [Hp][N][Np] & transposed [Hp][Nw/8][N][8]
    std::vector<float> bias_a_pad, bias_b_pad;
    std::vector<float> bias_a_T, bias_b_T;
  };
  std::vector<FastStageData> stages;

  static void SplitPairW(const std::vector<float>& W, int out, int hdim, float scale,
                         std::vector<float>& Wp, std::vector<float>& Wm) {
    Wp.resize(size_t(out) * hdim);
    Wm.resize(size_t(out) * hdim);
    for (int o = 0; o < out; ++o) {
      const float* row = W.data() + size_t(o) * (2 * hdim);
      for (int k = 0; k < hdim; ++k) {
        Wp[size_t(o) * hdim + k] = row[k] * scale;
        Wm[size_t(o) * hdim + k] = row[hdim + k] * scale;
      }
    }
  }

  void Load(const std::string& path, int R_ = 11, int C_ = 11) {
    v4meta = pdec4load::V4Meta{};
    const uint32_t ver = pdec4load::PeekPdecVersion(path);
    if (ver == 4) {
      pdec4load::LoadPdecV4(path, mdl, v4meta);
    } else {
      mdl.Load(path);
    }
    InitFromModel(R_, C_);
  }

  void InitFromModel(int R_, int C_) {
    R = R_; C = C_; N = R * C;
    Nw = (N + 7) & ~7;
    Np = ((Nw + 15) & ~15);
    if ((Np & 16) == 0) Np += 16;  // odd multiple of 16 floats (64B aligned, 0 4K-aliasing!)
    PR = R + 4; PC = C + 4;
    P0 = 2 * PC + 2;
    const int p_last = (R + 1) * PC + (C + 1);
    Span = ((p_last - P0 + 1) + 7) & ~7;
    PadN = ((PR * PC + 15) & ~15) + 16;

    const auto& cf = mdl.cfg;
    const int D = cf.D(), P = cf.P(), M = cf.m_on;
    const int De_h = cf.de_h, Do_h = cf.do_h;
    const int Hp = cf.Hp, dh = cf.dh, dve = cf.dve, dvo = cf.dvo;

    sq2p.resize(N);
    for (int r = 0; r < R; ++r)
      for (int c = 0; c < C; ++c) sq2p[r * C + c] = (r + 2) * PC + (c + 2);

    // 1) 12 displacements
    constexpr int nDisp = 2 * pdec3::kHalf;
    W_disp.assign(size_t(nDisp) * D * D, 0.0f);
    for (int p = 0; p < pdec3::kHalf; ++p) {
      disp_off[p] = pdec3::kDr[p] * PC + pdec3::kDc[p];
      disp_off[pdec3::kHalf + p] = -disp_off[p];
      const float* Wp = &mdl.W[size_t(p) * D * D];
      for (int a = 0; a < D; ++a)
        for (int b = 0; b < D; ++b) {
          W_disp[(size_t(p) * D + a) * D + b] = Wp[a * D + b];
          W_disp[(size_t(pdec3::kHalf + p) * D + a) * D + b] = Wp[b * D + a];
        }
    }
    W_disp_T.assign(size_t(nDisp) * D * D, 0.0f);
    for (int d = 0; d < nDisp; ++d)
      for (int a = 0; a < D; ++a)
        for (int b = 0; b < D; ++b)
          W_disp_T[(size_t(d) * D + b) * D + a] = W_disp[(size_t(d) * D + a) * D + b];

    Ast_T.assign(size_t(3) * D * D, 0.0f);
    for (int t = 0; t < 3; ++t)
      for (int a = 0; a < D; ++a)
        for (int b = 0; b < D; ++b)
          Ast_T[(size_t(t) * D + b) * D + a] = mdl.Ast[(size_t(t) * D + a) * D + b];

    // Sparse on-site Ast fallback list (for D != 24)
    alist.clear();
    abeg.assign(size_t(3 * D + 1), 0);
    for (int a = 0; a < D; ++a) {
      for (int t = 0; t < 3; ++t) {
        abeg[size_t(a * 3 + t)] = int(alist.size());
        const float* A = &mdl.Ast[size_t(t) * D * D];
        for (int b = 0; b < D; ++b) {
          const float w = A[a * D + b];
          if (std::fabs(w) > 1e-12f) alist.push_back(OnTerm{w, b});
        }
      }
    }
    abeg[size_t(3 * D)] = int(alist.size());

    // Constant border field Bb_pad[D][PadN]
    Bb_pad.assign(size_t(D) * PadN, 0.0f);
    auto bkind = [&](int r, int c) -> int {
      if (r >= 0 && r < R && c >= 0 && c < C) return -1;
      if (c >= 0 && c < C && r < 0) return 0;
      if (c >= 0 && c < C && r >= R) return 1;
      if (r >= 0 && r < R && c < 0) return 2;
      if (r >= 0 && r < R && c >= C) return 3;
      return -1;
    };
    for (int r = 0; r < R; ++r)
      for (int c = 0; c < C; ++c) {
        const int p_idx = (r + 2) * PC + (c + 2);
        for (int k = 0; k < pdec3::kHalf; ++k) {
          const float* Wp = &mdl.W[size_t(k) * D * D];
          const int k1 = bkind(r + pdec3::kDr[k], c + pdec3::kDc[k]);
          if (k1 >= 0) {
            const float* s = &mdl.bsp[size_t(k1) * D];
            for (int a = 0; a < D; ++a) {
              float acc = 0.0f;
              for (int b = 0; b < D; ++b) acc += Wp[a * D + b] * s[b];
              Bb_pad[size_t(a) * PadN + p_idx] += acc;
            }
          }
          const int k2 = bkind(r - pdec3::kDr[k], c - pdec3::kDc[k]);
          if (k2 >= 0) {
            const float* s = &mdl.bsp[size_t(k2) * D];
            for (int a = 0; a < D; ++a) {
              float acc = 0.0f;
              for (int b = 0; b < D; ++b) acc += Wp[b * D + a] * s[b];
              Bb_pad[size_t(a) * PadN + p_idx] += acc;
            }
          }
        }
      }

    // Exact C2 x sigma Irrep PDE factorization for ANY even Hs <= 32 (Hs=8 D=24, Hs=12 D=36, ...; auto-verified < 1e-5!)
    use_irrep_pde = false;
    pde_chunks.clear();
    if (D == 3 * cf.hs && cf.hs >= 2 && (cf.hs & 1) == 0 && P == cf.hs / 2 && P <= 16) {
      const auto Qir = pdec4load::BuildSpinIrrepQ(cf.hs);
      const int EE = 2 * P, OO = 4 * P;
      auto to_q = [&](const float* M) {
        std::vector<double> T(size_t(D) * D, 0.0), Out(size_t(D) * D, 0.0);
        for (int i = 0; i < D; ++i)
          for (int k = 0; k < D; ++k) {
            const double qik = Qir[size_t(i) * D + k];
            if (qik == 0.0) continue;
            for (int j = 0; j < D; ++j) T[size_t(i) * D + j] += qik * double(M[size_t(k) * D + j]);
          }
        for (int i = 0; i < D; ++i)
          for (int k = 0; k < D; ++k) {
            const double tik = T[size_t(i) * D + k];
            if (tik == 0.0) continue;
            for (int j = 0; j < D; ++j) Out[size_t(i) * D + j] += tik * Qir[size_t(j) * D + k];
          }
        return Out;
      };
      // Block ids: 0=pp[0..P-1], 1=pm[P..2P-1], 2=mp[2P..4P-1], 3=mm[4P..6P-1]
      auto blk_id = [P](int idx) { return (idx < P) ? 0 : (idx < 2 * P ? 1 : (idx < 4 * P ? 2 : 3)); };
      auto is_diag_blk = [&](int i, int j) { return blk_id(i) == blk_id(j); };
      auto is_off_eeoo = [&](int i, int j) {
        int a = blk_id(i), b = blk_id(j);
        return (a == 0 && b == 1) || (a == 1 && b == 0) || (a == 2 && b == 3) || (a == 3 && b == 2);
      };
      auto is_ar1_blk = [&](int i, int j) {
        int a = blk_id(i), b = blk_id(j);
        return (a == 0 && b == 2) || (a == 2 && b == 0) || (a == 1 && b == 3) || (a == 3 && b == 1);
      };
      auto is_bb2_blk = [&](int i, int j) {
        int a = blk_id(i), b = blk_id(j);
        return (a == 0 && b == 3) || (a == 3 && b == 0) || (a == 1 && b == 2) || (a == 2 && b == 1);
      };

      std::vector<double> Wq[6], Aq[3];
      for (int p = 0; p < 6; ++p) Wq[p] = to_q(&mdl.W[size_t(p) * D * D]);
      for (int t = 0; t < 3; ++t) Aq[t] = to_q(&mdl.Ast[size_t(t) * D * D]);

      std::vector<double> SA(size_t(D) * D), AR1(size_t(D) * D), SD(size_t(D) * D), BB2(size_t(D) * D);
      double max_err = 0.0;
      for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j) {
          const size_t ij = size_t(i) * D + j, ji = size_t(j) * D + i;
          SA[ij]  = 0.5 * (Wq[0][ij] + Wq[0][ji]);
          AR1[ij] = 0.5 * (Wq[0][ij] - Wq[0][ji]);
          SD[ij]  = 0.5 * (Wq[4][ij] + Wq[4][ji]);
          BB2[ij] = 0.5 * (Wq[4][ij] - Wq[4][ji]);
        }
      for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j) {
          const size_t ij = size_t(i) * D + j, ji = size_t(j) * D + i;
          const double sa_e = is_diag_blk(i, j) ? SA[ij] : 0.0;
          const double sa_o = is_off_eeoo(i, j) ? SA[ij] : 0.0;
          const double ar1  = is_ar1_blk(i, j)  ? AR1[ij] : 0.0;
          const double sb   = is_diag_blk(i, j) ? Wq[2][ij] : 0.0;
          const double sc   = is_diag_blk(i, j) ? Wq[3][ij] : 0.0;
          const double sd_e = is_diag_blk(i, j) ? SD[ij] : 0.0;
          const double sd_o = is_off_eeoo(i, j) ? SD[ij] : 0.0;
          const double bb2  = is_bb2_blk(i, j)  ? BB2[ij] : 0.0;
          max_err = std::max(max_err, std::abs(Wq[0][ij] - (sa_e + sa_o + ar1)));
          max_err = std::max(max_err, std::abs(Wq[1][ij] - (sa_e - sa_o + ar1)));
          max_err = std::max(max_err, std::abs(Wq[2][ij] - sb));
          max_err = std::max(max_err, std::abs(Wq[2][ij] - Wq[2][ji]));
          max_err = std::max(max_err, std::abs(Wq[3][ij] - sc));
          max_err = std::max(max_err, std::abs(Wq[3][ij] - Wq[3][ji]));
          max_err = std::max(max_err, std::abs(Wq[4][ij] - (sd_e + sd_o + bb2)));
          max_err = std::max(max_err, std::abs(Wq[5][ij] - (sd_e - sd_o + bb2)));

          const double am_e = is_diag_blk(i, j) ? Aq[0][ij] : 0.0;
          const double am_o = is_off_eeoo(i, j) ? Aq[0][ij] : 0.0;
          const double ae_e = is_diag_blk(i, j) ? Aq[2][ij] : 0.0;
          max_err = std::max(max_err, std::abs(Aq[0][ij] - (am_e + am_o)));
          max_err = std::max(max_err, std::abs(Aq[1][ij] - (am_e - am_o)));
          max_err = std::max(max_err, std::abs(Aq[2][ij] - ae_e));
        }

      if (max_err < 1e-5) {
        use_irrep_pde = true;
        auto copy_blk = [D](std::vector<float>& dst, int ncols, int col_off,
                            const std::vector<double>& M, int r0, int nr, int c0, int nc) {
          for (int r = 0; r < nr; ++r)
            for (int c = 0; c < nc; ++c)
              dst[size_t(r) * ncols + (col_off + c)] = float(M[size_t(r0 + r) * D + (c0 + c)]);
        };
        auto copy_diff_blk = [D](std::vector<float>& dst, int ncols, int col_off,
                                 const std::vector<double>& A, const std::vector<double>& B,
                                 int r0, int nr, int c0, int nc) {
          for (int r = 0; r < nr; ++r)
            for (int c = 0; c < nc; ++c)
              dst[size_t(r) * ncols + (col_off + c)] =
                  float(A[size_t(r0 + r) * D + (c0 + c)] - B[size_t(r0 + r) * D + (c0 + c)]);
        };

        const int C_e = 11 * P, C_o = 16 * P;
        // W_ir_pp [P x 11P]: [Ae_pp(P), SA_pp(P), SB_pp(P), SC_pp(P), SD_pp(P),
        //                     SA_pp_pm(P), SD_pp_pm(P), AR1_pp_mp(2P), BB2_pp_mm(2P)]
        W_ir_pp.assign(size_t(P) * C_e, 0.0f);
        copy_blk(W_ir_pp, C_e, 0 * P, Aq[2], 0, P, 0, P);
        copy_blk(W_ir_pp, C_e, 1 * P, SA,    0, P, 0, P);
        copy_blk(W_ir_pp, C_e, 2 * P, Wq[2], 0, P, 0, P);
        copy_blk(W_ir_pp, C_e, 3 * P, Wq[3], 0, P, 0, P);
        copy_blk(W_ir_pp, C_e, 4 * P, SD,    0, P, 0, P);
        copy_blk(W_ir_pp, C_e, 5 * P, SA,    0, P, P, P);
        copy_blk(W_ir_pp, C_e, 6 * P, SD,    0, P, P, P);
        copy_blk(W_ir_pp, C_e, 7 * P, AR1,   0, P, 2 * P, 2 * P);
        copy_blk(W_ir_pp, C_e, 9 * P, BB2,   0, P, 4 * P, 2 * P);

        // W_ir_pm [P x 11P]: [Ae_pm(P), SA_pm(P), SB_pm(P), SC_pm(P), SD_pm(P),
        //                     SA_pm_pp(P), SD_pm_pp(P), AR1_pm_mm(2P), BB2_pm_mp(2P)]
        W_ir_pm.assign(size_t(P) * C_e, 0.0f);
        copy_blk(W_ir_pm, C_e, 0 * P, Aq[2], P, P, P, P);
        copy_blk(W_ir_pm, C_e, 1 * P, SA,    P, P, P, P);
        copy_blk(W_ir_pm, C_e, 2 * P, Wq[2], P, P, P, P);
        copy_blk(W_ir_pm, C_e, 3 * P, Wq[3], P, P, P, P);
        copy_blk(W_ir_pm, C_e, 4 * P, SD,    P, P, P, P);
        copy_blk(W_ir_pm, C_e, 5 * P, SA,    P, P, 0, P);
        copy_blk(W_ir_pm, C_e, 6 * P, SD,    P, P, 0, P);
        copy_blk(W_ir_pm, C_e, 7 * P, AR1,   P, P, 4 * P, 2 * P);
        copy_blk(W_ir_pm, C_e, 9 * P, BB2,   P, P, 2 * P, 2 * P);

        // W_ir_mp [2P x 16P]: [Ae_mp(2P), SA_mp(2P), SB_mp(2P), SC_mp(2P), SD_mp(2P),
        //                      SA_mp_mm(2P), SD_mp_mm(2P), AR1_mp_pp(P), BB2_mp_pm(P)]
        W_ir_mp.assign(size_t(2 * P) * C_o, 0.0f);
        copy_blk(W_ir_mp, C_o, 0 * P,  Aq[2], 2 * P, 2 * P, 2 * P, 2 * P);
        copy_blk(W_ir_mp, C_o, 2 * P,  SA,    2 * P, 2 * P, 2 * P, 2 * P);
        copy_blk(W_ir_mp, C_o, 4 * P,  Wq[2], 2 * P, 2 * P, 2 * P, 2 * P);
        copy_blk(W_ir_mp, C_o, 6 * P,  Wq[3], 2 * P, 2 * P, 2 * P, 2 * P);
        copy_blk(W_ir_mp, C_o, 8 * P,  SD,    2 * P, 2 * P, 2 * P, 2 * P);
        copy_blk(W_ir_mp, C_o, 10 * P, SA,    2 * P, 2 * P, 4 * P, 2 * P);
        copy_blk(W_ir_mp, C_o, 12 * P, SD,    2 * P, 2 * P, 4 * P, 2 * P);
        copy_blk(W_ir_mp, C_o, 14 * P, AR1,   2 * P, 2 * P, 0, P);
        copy_blk(W_ir_mp, C_o, 15 * P, BB2,   2 * P, 2 * P, P, P);

        // W_ir_mm [2P x 16P]: [Ae_mm(2P), SA_mm(2P), SB_mm(2P), SC_mm(2P), SD_mm(2P),
        //                      SA_mm_mp(2P), SD_mm_mp(2P), AR1_mm_pm(P), BB2_mm_pp(P)]
        W_ir_mm.assign(size_t(2 * P) * C_o, 0.0f);
        copy_blk(W_ir_mm, C_o, 0 * P,  Aq[2], 4 * P, 2 * P, 4 * P, 2 * P);
        copy_blk(W_ir_mm, C_o, 2 * P,  SA,    4 * P, 2 * P, 4 * P, 2 * P);
        copy_blk(W_ir_mm, C_o, 4 * P,  Wq[2], 4 * P, 2 * P, 4 * P, 2 * P);
        copy_blk(W_ir_mm, C_o, 6 * P,  Wq[3], 4 * P, 2 * P, 4 * P, 2 * P);
        copy_blk(W_ir_mm, C_o, 8 * P,  SD,    4 * P, 2 * P, 4 * P, 2 * P);
        copy_blk(W_ir_mm, C_o, 10 * P, SA,    4 * P, 2 * P, 2 * P, 2 * P);
        copy_blk(W_ir_mm, C_o, 12 * P, SD,    4 * P, 2 * P, 2 * P, 2 * P);
        copy_blk(W_ir_mm, C_o, 14 * P, AR1,   4 * P, 2 * P, P, P);
        copy_blk(W_ir_mm, C_o, 15 * P, BB2,   4 * P, 2 * P, 0, P);

        // Sparse occupied-cell delta matrices: dAm = Am - Ae, dAo = Ao - Ae (block-diag EE[2P x 2P], OO[4P x 4P])
        dAm_ee.assign(size_t(EE) * EE, 0.0f); dAm_oo.assign(size_t(OO) * OO, 0.0f);
        dAo_ee.assign(size_t(EE) * EE, 0.0f); dAo_oo.assign(size_t(OO) * OO, 0.0f);
        copy_diff_blk(dAm_ee, EE, 0, Aq[0], Aq[2], 0,  EE, 0,  EE);
        copy_diff_blk(dAm_oo, OO, 0, Aq[0], Aq[2], EE, OO, EE, OO);
        copy_diff_blk(dAo_ee, EE, 0, Aq[1], Aq[2], 0,  EE, 0,  EE);
        copy_diff_blk(dAo_oo, OO, 0, Aq[1], Aq[2], EE, OO, EE, OO);

        // Pre-transform Bb_pad -> Bb_q[D][Np] and hvec -> hvec_q[D]
        Bb_q.assign(size_t(D) * Np, 0.0f);
        for (int sq = 0; sq < N; ++sq) {
          const int p_idx = sq2p[sq];
          for (int q = 0; q < D; ++q) {
            double acc = 0.0;
            for (int a = 0; a < D; ++a) acc += Qir[size_t(q) * D + a] * double(Bb_pad[size_t(a) * PadN + p_idx]);
            Bb_q[size_t(q) * Np + sq] = float(acc);
          }
        }
        hvec_q.assign(D, 0.0f);
        for (int q = 0; q < D; ++q) {
          double acc = 0.0;
          for (int a = 0; a < D; ++a) acc += Qir[size_t(q) * D + a] * double(mdl.hvec[a]);
          hvec_q[q] = float(acc);
        }

        // Pack full 4-sector irrep exchange matrices (eliminates 10x RMW passes + memcpy on bf_q_!)
        PackMat32(W_ir_pp.data(), P,     C_e, W_ir_pp32);
        PackMat32(W_ir_pm.data(), P,     C_e, W_ir_pm32);
        PackMat32(W_ir_mp.data(), 2 * P, C_o, W_ir_mp32);
        PackMat32(W_ir_mm.data(), 2 * P, C_o, W_ir_mm32);

        // Pre-slice L1d-hot <=4-ch PDE Stencil + Irrep GEMM chunks (kept for diagnostics)
        auto sl_idx = [](const std::vector<float>& W, int out, int in_tot, const std::vector<int>& cols) {
          std::vector<float> S(size_t(out) * cols.size());
          for (int o = 0; o < out; ++o)
            for (size_t k = 0; k < cols.size(); ++k) S[size_t(o) * cols.size() + k] = W[size_t(o) * in_tot + cols[k]];
          return S;
        };
        auto mk_blks = [&](const std::vector<float>& W, int out, int in_tot, int stride, int b0, int nb, int ch0, int nc) {
          std::vector<int> cols; cols.reserve(size_t(nb) * nc);
          for (int blk = b0; blk < b0 + nb; ++blk)
            for (int k = 0; k < nc; ++k) cols.push_back(blk * stride + ch0 + k);
          return sl_idx(W, out, in_tot, cols);
        };
        auto sl_cols = [](const std::vector<float>& W, int out, int in_tot, int c0, int nc) {
          std::vector<float> S(size_t(out) * nc);
          for (int o = 0; o < out; ++o)
            for (int k = 0; k < nc; ++k) S[size_t(o) * nc + k] = W[size_t(o) * in_tot + (c0 + k)];
          return S;
        };
        const int step_e = (P == 6) ? 3 : 4;
        const int step_o = 4;
        for (int ch0 = 0; ch0 < P; ch0 += step_e) {
          const int nc = std::min(step_e, P - ch0);
          pde_chunks.push_back({0, 0 * P + ch0, ch0, nc,
              mk_blks(W_ir_pp, P, C_e, P, 0, 5, ch0, nc),
              mk_blks(W_ir_pm, P, C_e, P, 5, 2, ch0, nc),
              sl_cols(W_ir_mp, 2 * P, C_o, 14 * P + ch0, nc),
              sl_cols(W_ir_mm, 2 * P, C_o, 15 * P + ch0, nc),
              {}, {}, {}, {}});
        }
        for (int ch0 = 0; ch0 < P; ch0 += step_e) {
          const int nc = std::min(step_e, P - ch0);
          pde_chunks.push_back({1, 1 * P + ch0, ch0, nc,
              mk_blks(W_ir_pm, P, C_e, P, 0, 5, ch0, nc),
              mk_blks(W_ir_pp, P, C_e, P, 5, 2, ch0, nc),
              sl_cols(W_ir_mm, 2 * P, C_o, 14 * P + ch0, nc),
              sl_cols(W_ir_mp, 2 * P, C_o, 15 * P + ch0, nc),
              {}, {}, {}, {}});
        }
        for (int ch0 = 0; ch0 < 2 * P; ch0 += step_o) {
          const int nc = std::min(step_o, 2 * P - ch0);
          pde_chunks.push_back({2, 2 * P + ch0, ch0, nc,
              mk_blks(W_ir_mp, 2 * P, C_o, 2 * P, 0, 5, ch0, nc),
              mk_blks(W_ir_mm, 2 * P, C_o, 2 * P, 5, 2, ch0, nc),
              sl_cols(W_ir_pp, P, C_e, 7 * P + ch0, nc),
              sl_cols(W_ir_pm, P, C_e, 9 * P + ch0, nc),
              {}, {}, {}, {}});
        }
        for (int ch0 = 0; ch0 < 2 * P; ch0 += step_o) {
          const int nc = std::min(step_o, 2 * P - ch0);
          pde_chunks.push_back({3, 4 * P + ch0, ch0, nc,
              mk_blks(W_ir_mm, 2 * P, C_o, 2 * P, 0, 5, ch0, nc),
              mk_blks(W_ir_mp, 2 * P, C_o, 2 * P, 5, 2, ch0, nc),
              sl_cols(W_ir_pm, P, C_e, 7 * P + ch0, nc),
              sl_cols(W_ir_pp, P, C_e, 9 * P + ch0, nc),
              {}, {}, {}, {}});
        }
        for (auto& pc : pde_chunks) {
          const int ns = (pc.sector < 2) ? P : (2 * P);
          const int n6 = (pc.sector < 2) ? (2 * P) : P;
          PackMat32(pc.ws.data(), ns, 5 * pc.nc, pc.ws32);
          PackMat32(pc.wf.data(), ns, 2 * pc.nc, pc.wf32);
          PackMat32(pc.w6.data(), n6, pc.nc,     pc.w632);
          PackMat32(pc.w7.data(), n6, pc.nc,     pc.w732);
        }
      }
    }

    // Transposed Walsh-Hadamard V_on weights + 24-row PackMat32 V_on blocks!
    auto tr_mat = [](const std::vector<float>& W, int rows, int cols, std::vector<float>& WT) {
      WT.resize(size_t(rows) * cols);
      for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) WT[size_t(c) * rows + r] = W[size_t(r) * cols + c];
    };
    tr_mat(mdl.on_Wpp, M, P, on_WppT);
    tr_mat(mdl.on_Wpm, M, P, on_WpmT);
    tr_mat(mdl.on_Wmp, M, 2 * P, on_WmpT);
    tr_mat(mdl.on_Wmm, M, 2 * P, on_WmmT);
    on_bdiff.resize(M); on_al4.resize(M);
    for (int r = 0; r < M; ++r) {
      on_bdiff[r] = mdl.on_bemp[r] - mdl.on_bocc[r];
      on_al4[r] = 0.25f * mdl.on_al[r];
    }
    von_blks.clear();
    for (int r0 = 0; r0 < M; r0 += 24) {
      const int rm = std::min(24, M - r0);
      VonBlk vb;
      vb.r0 = r0; vb.rm = rm;
      PackMat32(mdl.on_Wpp.data() + size_t(r0) * P,     rm, P,     vb.wpp32);
      PackMat32(mdl.on_Wpm.data() + size_t(r0) * P,     rm, P,     vb.wpm32);
      PackMat32(mdl.on_Wmp.data() + size_t(r0) * (2*P), rm, 2 * P, vb.wmp32);
      PackMat32(mdl.on_Wmm.data() + size_t(r0) * (2*P), rm, 2 * P, vb.wmm32);
      auto pack_T_slice = [&](const std::vector<float>& WT, int out_n, std::vector<float>& dst) {
        std::vector<float> tmp(size_t(out_n) * rm);
        for (int o = 0; o < out_n; ++o)
          std::memcpy(tmp.data() + size_t(o) * rm, WT.data() + size_t(o) * M + r0, sizeof(float) * rm);
        PackMat32(tmp.data(), out_n, rm, dst);
      };
      pack_T_slice(on_WppT, P,     vb.wppT32);
      pack_T_slice(on_WpmT, P,     vb.wpmT32);
      pack_T_slice(on_WmpT, 2 * P, vb.wmpT32);
      pack_T_slice(on_WmmT, 2 * P, vb.wmmT32);
      von_blks.push_back(std::move(vb));
    }

    // Constant stem border features
    fpp_edge.assign(Np, 0.0f); fpm_edge.assign(Np, 0.0f);
    fmp_edge.assign(Np, 0.0f); fmm_edge.assign(Np, 0.0f);
    for (int i = 0; i < N; ++i) {
      const int r = i / C, c = i % C;
      const float e_tb = (r == 0 || r == R - 1) ? 1.0f : 0.0f;
      const float e_lr = (c == 0 || c == C - 1) ? 1.0f : 0.0f;
      const float o_tb = float(r == 0) - float(r == R - 1);
      const float o_lr = float(c == 0) - float(c == C - 1);
      fpp_edge[i] = e_tb + e_lr;
      fpm_edge[i] = e_tb - e_lr;
      fmp_edge[i] = o_tb + o_lr;
      fmm_edge[i] = o_tb - o_lr;
    }
    PackMat32(mdl.st_Wpp.data(), De_h, cf.Fpp(), st_Wpp32);
    PackMat32(mdl.st_Wpm.data(), De_h, cf.Fpm(), st_Wpm32);
    PackMat32(mdl.st_Wmp.data(), Do_h, cf.Fmp(), st_Wmp32);
    PackMat32(mdl.st_Wmm.data(), Do_h, cf.Fmm(), st_Wmm32);

    // Build prepacked Catcher stage(s): 1 stage on v3/v4/v5/v6/S3-S6, 2 untied stages on S7!
    auto build_stage = [&](const auto& src, const auto& smeta, FastStageData& st) {
      st.cat_alpha = src.cat_alpha;
      st.cat_g1    = src.cat_g1;
      st.dw_pp     = src.dw_pp;     st.dw_pm     = src.dw_pm;
      st.dw_mp     = src.dw_mp;     st.dw_mm     = src.dw_mm;
      st.fl_pp     = src.fl_pp;     st.fl_pm     = src.fl_pm;
      st.fl_mp     = src.fl_mp;     st.fl_mm     = src.fl_mm;
      st.dr_mp_e   = src.dr_mp_e;   st.dr_mm_e   = src.dr_mm_e;
      st.dr_mp_o   = src.dr_mp_o;   st.dr_mm_o   = src.dr_mm_o;
      st.cat_g3    = src.cat_g3;    st.cat_g2    = src.cat_g2;
      st.se_W1pp   = src.se_W1pp;   st.se_W2pp   = src.se_W2pp;
      st.se_Wpp    = src.se_Wpp;    st.se_bpp    = src.se_bpp;
      st.se_Wpm    = src.se_Wpm;
      st.se_W1pm   = smeta.se_W1pm; st.se_W2pm   = smeta.se_W2pm;
      st.cb_ce     = src.cb_ce;     st.cb_co     = src.cb_co;

      const float q_scale = kLog2E / std::sqrt(float(dh));
      SplitPairW(src.att_Wq,  Hp * dh,  De_h, q_scale, st.att_Wq_p,  st.att_Wq_m);
      SplitPairW(src.att_Wk,  Hp * dh,  De_h, 1.0f,    st.att_Wk_p,  st.att_Wk_m);
      SplitPairW(src.att_Wve, Hp * dve, De_h, 1.0f,    st.att_Wve_p, st.att_Wve_m);
      if (!v4meta.drop_att_vo_odd && dvo > 0) {
        SplitPairW(src.att_Wvo, Hp * dvo, Do_h, 1.0f, st.att_Wvo_p, st.att_Wvo_m);
      } else {
        st.att_Wvo_p.clear(); st.att_Wvo_m.clear();
      }
      st.att_Wqkv_p.clear(); st.att_Wqkv_m.clear();
      st.att_Wqkv_p.insert(st.att_Wqkv_p.end(), st.att_Wq_p.begin(), st.att_Wq_p.end());
      st.att_Wqkv_p.insert(st.att_Wqkv_p.end(), st.att_Wk_p.begin(), st.att_Wk_p.end());
      st.att_Wqkv_p.insert(st.att_Wqkv_p.end(), st.att_Wve_p.begin(), st.att_Wve_p.end());
      st.att_Wqkv_m.insert(st.att_Wqkv_m.end(), st.att_Wq_m.begin(), st.att_Wq_m.end());
      st.att_Wqkv_m.insert(st.att_Wqkv_m.end(), st.att_Wk_m.begin(), st.att_Wk_m.end());
      st.att_Wqkv_m.insert(st.att_Wqkv_m.end(), st.att_Wve_m.begin(), st.att_Wve_m.end());
      const int n_qkv_st = 2 * Hp * dh + Hp * dve;
      PackMat32(st.att_Wqkv_p.data(), n_qkv_st, De_h, st.att_Wqkv_p32);
      PackMat32(st.att_Wqkv_m.data(), n_qkv_st, De_h, st.att_Wqkv_m32);
      if (!st.att_Wvo_p.empty()) {
        PackMat32(st.att_Wvo_p.data(), Hp * dvo, Do_h, st.att_Wvo_p32);
        PackMat32(st.att_Wvo_m.data(), Hp * dvo, Do_h, st.att_Wvo_m32);
      } else {
        st.att_Wvo_p32.clear(); st.att_Wvo_m32.clear();
      }

      SplitPairW(src.cb_Wge,  cf.me,    De_h, 1.0f,    st.cb_Wge_p,  st.cb_Wge_m);
      if (!cf.tied_cubic) SplitPairW(src.cb_Wue, cf.me, De_h, 1.0f, st.cb_Wue_p, st.cb_Wue_m);
      SplitPairW(src.cb_Wgo,  cf.mo,    De_h, 1.0f,    st.cb_Wgo_p,  st.cb_Wgo_m);
      SplitPairW(src.cb_Wuo,  cf.mo,    Do_h, 1.0f,    st.cb_Wuo_p,  st.cb_Wuo_m);
      SplitPairW(src.oo_W1,   cf.moo,   Do_h, 1.0f,    st.oo_W1_p,   st.oo_W1_m);
      SplitPairW(src.oo_W2,   cf.moo,   Do_h, 1.0f,    st.oo_W2_p,   st.oo_W2_m);
      PackMat32(st.oo_W1_p.data(), cf.moo, Do_h, st.oo_W1_p32);
      PackMat32(st.oo_W1_m.data(), cf.moo, Do_h, st.oo_W1_m32);
      PackMat32(st.oo_W2_p.data(), cf.moo, Do_h, st.oo_W2_p32);
      PackMat32(st.oo_W2_m.data(), cf.moo, Do_h, st.oo_W2_m32);

      auto scale_rows = [](const std::vector<float>& W, int out, int in, const float* ls, std::vector<float>& Ws) {
        Ws.resize(size_t(out) * in);
        for (int o = 0; o < out; ++o) {
          const float s = ls[o];
          for (int k = 0; k < in; ++k) Ws[size_t(o) * in + k] = W[size_t(o) * in + k] * s;
        }
      };
      const int De = cf.De(), Do = cf.Do(), Dtot = cf.Dtot();
      const bool drop_fl = (v4meta.drop_fl != 0);
      const int in_pw_e = drop_fl ? (De_h + Do) : Dtot;
      const int in_pw_o = drop_fl ? (Do_h + De) : Dtot;
      scale_rows(src.pw_pp, De_h, in_pw_e, src.ls1.data(), st.pw_pp_s);
      scale_rows(src.pw_pm, De_h, in_pw_e, src.ls1.data() + De_h, st.pw_pm_s);
      scale_rows(src.pw_mp, Do_h, in_pw_o, src.ls1.data() + De, st.pw_mp_s);
      scale_rows(src.pw_mm, Do_h, in_pw_o, src.ls1.data() + De + Do_h, st.pw_mm_s);
      PackMat32(st.pw_pp_s.data(), De_h, in_pw_e, st.pw_pp_s32);
      PackMat32(st.pw_pm_s.data(), De_h, in_pw_e, st.pw_pm_s32);
      PackMat32(st.pw_mp_s.data(), Do_h, in_pw_o, st.pw_mp_s32);
      PackMat32(st.pw_mm_s.data(), Do_h, in_pw_o, st.pw_mm_s32);

      st.loc_chunks.clear();
      auto slice_pw = [](const std::vector<float>& W, int out, int in_tot, int c0, int nc) {
        std::vector<float> S(size_t(out) * nc);
        for (int o = 0; o < out; ++o)
          for (int k = 0; k < nc; ++k) S[size_t(o) * nc + k] = W[size_t(o) * in_tot + (c0 + k)];
        return S;
      };
      const int off_e0 = drop_fl ? De_h : De, off_e1 = off_e0 + Do_h;
      const int off_o0 = drop_fl ? Do_h : Do, off_o1 = off_o0 + De_h;
      const int loc_step_e = drop_fl ? ((De_h <= 16) ? De_h : ((De_h + 2) / 3 <= 16 ? (De_h + 2) / 3 : 14)) : 10;
      const int loc_step_o = drop_fl ? ((Do_h <= 16) ? Do_h : ((Do_h + 1) / 2 <= 16 ? (Do_h + 1) / 2 : 14)) : 10;
      for (int ch0 = 0; ch0 < De_h; ch0 += loc_step_e) {
        const int nc = std::min(loc_step_e, De_h - ch0);
        st.loc_chunks.push_back({0, ch0, nc,
            slice_pw(st.pw_pp_s, De_h, in_pw_e, ch0, nc),
            drop_fl ? std::vector<float>{} : slice_pw(st.pw_pm_s, De_h, in_pw_e, De_h + ch0, nc),
            slice_pw(st.pw_mp_s, Do_h, in_pw_o, off_o0 + ch0, nc),
            slice_pw(st.pw_mm_s, Do_h, in_pw_o, off_o1 + ch0, nc),
            {}, {}, {}, {}});
      }
      for (int ch0 = 0; ch0 < De_h; ch0 += loc_step_e) {
        const int nc = std::min(loc_step_e, De_h - ch0);
        st.loc_chunks.push_back({1, ch0, nc,
            slice_pw(st.pw_pm_s, De_h, in_pw_e, ch0, nc),
            drop_fl ? std::vector<float>{} : slice_pw(st.pw_pp_s, De_h, in_pw_e, De_h + ch0, nc),
            slice_pw(st.pw_mm_s, Do_h, in_pw_o, off_o0 + ch0, nc),
            slice_pw(st.pw_mp_s, Do_h, in_pw_o, off_o1 + ch0, nc),
            {}, {}, {}, {}});
      }
      for (int ch0 = 0; ch0 < Do_h; ch0 += loc_step_o) {
        const int nc = std::min(loc_step_o, Do_h - ch0);
        st.loc_chunks.push_back({2, ch0, nc,
            slice_pw(st.pw_mp_s, Do_h, in_pw_o, ch0, nc),
            drop_fl ? std::vector<float>{} : slice_pw(st.pw_mm_s, Do_h, in_pw_o, Do_h + ch0, nc),
            slice_pw(st.pw_pp_s, De_h, in_pw_e, off_e0 + ch0, nc),
            slice_pw(st.pw_pm_s, De_h, in_pw_e, off_e1 + ch0, nc),
            {}, {}, {}, {}});
      }
      for (int ch0 = 0; ch0 < Do_h; ch0 += loc_step_o) {
        const int nc = std::min(loc_step_o, Do_h - ch0);
        st.loc_chunks.push_back({3, ch0, nc,
            slice_pw(st.pw_mm_s, Do_h, in_pw_o, ch0, nc),
            drop_fl ? std::vector<float>{} : slice_pw(st.pw_mp_s, Do_h, in_pw_o, Do_h + ch0, nc),
            slice_pw(st.pw_pm_s, De_h, in_pw_e, off_e0 + ch0, nc),
            slice_pw(st.pw_pp_s, De_h, in_pw_e, off_e1 + ch0, nc),
            {}, {}, {}, {}});
      }
      for (auto& ck : st.loc_chunks) {
        const int n_same = (ck.grp < 2) ? De_h : Do_h;
        const int n_mp   = (ck.grp < 2) ? Do_h : De_h;
        PackMat32(ck.w_same.data(), n_same, ck.nc, ck.w_same32);
        if (!ck.w_flip.empty()) PackMat32(ck.w_flip.data(), n_same, ck.nc, ck.w_flip32);
        PackMat32(ck.w_mp.data(),   n_mp,   ck.nc, ck.w_mp32);
        PackMat32(ck.w_mm.data(),   n_mp,   ck.nc, ck.w_mm32);
      }

      scale_rows(src.att_Woe_pp, De_h, Hp * dve, src.ls3.data(), st.att_Woe_pp_s);
      scale_rows(src.att_Woe_pm, De_h, Hp * dve, src.ls3.data() + De_h, st.att_Woe_pm_s);
      PackMat32(st.att_Woe_pp_s.data(), De_h, Hp * dve, st.att_Woe_pp_s32);
      PackMat32(st.att_Woe_pm_s.data(), De_h, Hp * dve, st.att_Woe_pm_s32);
      if (!v4meta.drop_att_vo_odd && dvo > 0) {
        scale_rows(src.att_Woo_mp, Do_h, Hp * dvo, src.ls3.data() + De, st.att_Woo_mp_s);
        scale_rows(src.att_Woo_mm, Do_h, Hp * dvo, src.ls3.data() + De + Do_h, st.att_Woo_mm_s);
        PackMat32(st.att_Woo_mp_s.data(), Do_h, Hp * dvo, st.att_Woo_mp_s32);
        PackMat32(st.att_Woo_mm_s.data(), Do_h, Hp * dvo, st.att_Woo_mm_s32);
      } else {
        st.att_Woo_mp_s.clear(); st.att_Woo_mm_s.clear();
        st.att_Woo_mp_s32.clear(); st.att_Woo_mm_s32.clear();
      }

      scale_rows(src.cb_Wde_pp, De_h, cf.me,  src.ls2.data(), st.cb_Wde_pp_s);
      scale_rows(src.cb_Wde_pm, De_h, cf.me,  src.ls2.data() + De_h, st.cb_Wde_pm_s);
      scale_rows(src.cb_Wdo_mp, Do_h, cf.mo,  src.ls2.data() + De, st.cb_Wdo_mp_s);
      scale_rows(src.cb_Wdo_mm, Do_h, cf.mo,  src.ls2.data() + De + Do_h, st.cb_Wdo_mm_s);
      scale_rows(src.oo_Wpp,    De_h, cf.moo, src.ls2.data(), st.oo_Wpp_s);
      scale_rows(src.oo_Wpm,    De_h, cf.moo, src.ls2.data() + De_h, st.oo_Wpm_s);
      PackMat32(st.oo_Wpp_s.data(), De_h, cf.moo, st.oo_Wpp_s32);
      PackMat32(st.oo_Wpm_s.data(), De_h, cf.moo, st.oo_Wpm_s32);

      if (v4meta.lg4_explicit) {
        for (int o = 0; o < De_h; ++o) {
          const float sp = src.ls2[o], sm = src.ls2[De_h + o];
          for (int m = 0; m < cf.me; ++m) {
            const float lm = smeta.cb_lam_e[m];
            st.cb_Wde_pp_s[size_t(o) * cf.me + m] -= sp * st.cb_Wue_p[size_t(m) * De_h + o] * lm;
            st.cb_Wde_pm_s[size_t(o) * cf.me + m] -= sm * st.cb_Wue_m[size_t(m) * De_h + o] * lm;
          }
        }
      }

      st.phi4_Wue_pp_s.clear(); st.phi4_Wue_pm_s.clear(); st.phi4_Wge_pp_s.clear(); st.phi4_Wge_pm_s.clear();
      st.phi4_Wgo_pp_s.clear(); st.phi4_Wgo_pm_s.clear(); st.phi4_Wuo_mp_s.clear(); st.phi4_Wuo_mm_s.clear();
      st.phi4_ak_e.clear(); st.phi4_ak_o.clear();
      if (v4meta.exact_grad_phi4) {
        std::vector<double> ke4(cf.me), ko4(cf.mo);
        const double ah = (v4meta.phi4_huber && v4meta.phi4_huber_a > 0.0f) ? double(v4meta.phi4_huber_a) : 0.0;
        if (ah > 0.0) { st.phi4_ak_e.resize(cf.me); st.phi4_ak_o.resize(cf.mo); }
        for (int m = 0; m < cf.me; ++m) {
          const double kp = pdec4load::Softplus64(double(smeta.cb_kap_e[m]));
          ke4[m] = 0.25 * kp;
          if (ah > 0.0) st.phi4_ak_e[m] = float(ah * kp);
        }
        for (int m = 0; m < cf.mo; ++m) {
          const double kp = pdec4load::Softplus64(double(smeta.cb_kap_o[m]));
          ko4[m] = 0.25 * kp;
          if (ah > 0.0) st.phi4_ak_o[m] = float(ah * kp);
        }
        auto build_p4 = [](const std::vector<float>& Win, int hid, int out, const float* s2,
                           const std::vector<double>& k4, std::vector<float>& dst) {
          dst.resize(size_t(out) * hid);
          for (int o = 0; o < out; ++o) {
            const double neg_s = -double(s2[o]);
            for (int m = 0; m < hid; ++m)
              dst[size_t(o) * hid + m] = float(neg_s * double(Win[size_t(m) * out + o]) * k4[m]);
          }
        };
        build_p4(st.cb_Wue_p, cf.me, De_h, src.ls2.data(),              ke4, st.phi4_Wue_pp_s);
        build_p4(st.cb_Wue_m, cf.me, De_h, src.ls2.data() + De_h,       ke4, st.phi4_Wue_pm_s);
        build_p4(st.cb_Wge_p, cf.me, De_h, src.ls2.data(),              ke4, st.phi4_Wge_pp_s);
        build_p4(st.cb_Wge_m, cf.me, De_h, src.ls2.data() + De_h,       ke4, st.phi4_Wge_pm_s);
        build_p4(st.cb_Wgo_p, cf.mo, De_h, src.ls2.data(),              ko4, st.phi4_Wgo_pp_s);
        build_p4(st.cb_Wgo_m, cf.mo, De_h, src.ls2.data() + De_h,       ko4, st.phi4_Wgo_pm_s);
        build_p4(st.cb_Wuo_p, cf.mo, Do_h, src.ls2.data() + De,         ko4, st.phi4_Wuo_mp_s);
        build_p4(st.cb_Wuo_m, cf.mo, Do_h, src.ls2.data() + De + Do_h,  ko4, st.phi4_Wuo_mm_s);

        st.phi4_e_blks.clear();
        {
          const int n_be = std::max(1, (cf.me + kPhi4Blk - 1) / kPhi4Blk);
          int bsz_e = (cf.me + n_be - 1) / n_be;
          if (n_be > 1 && bsz_e % 3 != 0 && bsz_e + (3 - bsz_e % 3) <= 36) bsz_e += (3 - bsz_e % 3);
          for (int o0 = 0; o0 < cf.me; ) {
            int nb = std::min(bsz_e, cf.me - o0);
            if (cf.me - (o0 + nb) > 0 && cf.me - (o0 + nb) < 6 && nb + (cf.me - (o0 + nb)) <= 40) nb = cf.me - o0;
            Phi4DownBlk blk;
            blk.o0 = o0; blk.nb = nb;
            blk.wp.resize(size_t(De_h) * (3 * nb));
            blk.wm.resize(size_t(De_h) * (3 * nb));
            for (int o = 0; o < De_h; ++o) {
              float* dp = blk.wp.data() + size_t(o) * (3 * nb);
              float* dm = blk.wm.data() + size_t(o) * (3 * nb);
              std::memcpy(dp + 0 * nb, st.cb_Wde_pp_s.data()   + size_t(o) * cf.me + o0, sizeof(float) * nb);
              std::memcpy(dp + 1 * nb, st.phi4_Wue_pp_s.data() + size_t(o) * cf.me + o0, sizeof(float) * nb);
              std::memcpy(dp + 2 * nb, st.phi4_Wge_pp_s.data() + size_t(o) * cf.me + o0, sizeof(float) * nb);
              std::memcpy(dm + 0 * nb, st.cb_Wde_pm_s.data()   + size_t(o) * cf.me + o0, sizeof(float) * nb);
              std::memcpy(dm + 1 * nb, st.phi4_Wue_pm_s.data() + size_t(o) * cf.me + o0, sizeof(float) * nb);
              std::memcpy(dm + 2 * nb, st.phi4_Wge_pm_s.data() + size_t(o) * cf.me + o0, sizeof(float) * nb);
            }
            PackMat32(blk.wp.data(), De_h, 3 * nb, blk.wp32);
            PackMat32(blk.wm.data(), De_h, 3 * nb, blk.wm32);
            PackMat32(st.cb_Wge_p.data() + size_t(o0) * De_h, nb, De_h, blk.wgp32);
            PackMat32(st.cb_Wge_m.data() + size_t(o0) * De_h, nb, De_h, blk.wgm32);
            PackMat32(st.cb_Wue_p.data() + size_t(o0) * De_h, nb, De_h, blk.wup32);
            PackMat32(st.cb_Wue_m.data() + size_t(o0) * De_h, nb, De_h, blk.wum32);
            st.phi4_e_blks.push_back(std::move(blk));
            o0 += nb;
          }
        }
        st.phi4_o_blks.clear();
        {
          const int n_bo = std::max(1, (cf.mo + kPhi4Blk - 1) / kPhi4Blk);
          int bsz_o = (cf.mo + n_bo - 1) / n_bo;
          if (n_bo > 1 && bsz_o % 3 != 0 && bsz_o + (3 - bsz_o % 3) <= 36) bsz_o += (3 - bsz_o % 3);
          for (int o0 = 0; o0 < cf.mo; ) {
            int nb = std::min(bsz_o, cf.mo - o0);
            if (cf.mo - (o0 + nb) > 0 && cf.mo - (o0 + nb) < 6 && nb + (cf.mo - (o0 + nb)) <= 40) nb = cf.mo - o0;
            Phi4DownBlk blk;
            blk.o0 = o0; blk.nb = nb;
            blk.wp.resize(size_t(Do_h) * (2 * nb));
            blk.wm.resize(size_t(Do_h) * (2 * nb));
            blk.wbp.resize(size_t(De_h) * nb);
            blk.wbm.resize(size_t(De_h) * nb);
            for (int o = 0; o < Do_h; ++o) {
              float* dp = blk.wp.data() + size_t(o) * (2 * nb);
              float* dm = blk.wm.data() + size_t(o) * (2 * nb);
              std::memcpy(dp + 0 * nb, st.cb_Wdo_mp_s.data()   + size_t(o) * cf.mo + o0, sizeof(float) * nb);
              std::memcpy(dp + 1 * nb, st.phi4_Wuo_mp_s.data() + size_t(o) * cf.mo + o0, sizeof(float) * nb);
              std::memcpy(dm + 0 * nb, st.cb_Wdo_mm_s.data()   + size_t(o) * cf.mo + o0, sizeof(float) * nb);
              std::memcpy(dm + 1 * nb, st.phi4_Wuo_mm_s.data() + size_t(o) * cf.mo + o0, sizeof(float) * nb);
            }
            for (int o = 0; o < De_h; ++o) {
              std::memcpy(blk.wbp.data() + size_t(o) * nb, st.phi4_Wgo_pp_s.data() + size_t(o) * cf.mo + o0, sizeof(float) * nb);
              std::memcpy(blk.wbm.data() + size_t(o) * nb, st.phi4_Wgo_pm_s.data() + size_t(o) * cf.mo + o0, sizeof(float) * nb);
            }
            PackMat32(blk.wp.data(), Do_h, 2 * nb, blk.wp32);
            PackMat32(blk.wm.data(), Do_h, 2 * nb, blk.wm32);
            PackMat32(blk.wbp.data(), De_h, nb, blk.wbp32);
            PackMat32(blk.wbm.data(), De_h, nb, blk.wbm32);
            PackMat32(st.cb_Wgo_p.data() + size_t(o0) * De_h, nb, De_h, blk.wgp32);
            PackMat32(st.cb_Wgo_m.data() + size_t(o0) * De_h, nb, De_h, blk.wgm32);
            PackMat32(st.cb_Wuo_p.data() + size_t(o0) * Do_h, nb, Do_h, blk.wup32);
            PackMat32(st.cb_Wuo_m.data() + size_t(o0) * Do_h, nb, Do_h, blk.wum32);
            st.phi4_o_blks.push_back(std::move(blk));
            o0 += nb;
          }
        }
      }

      st.bias_a_pad.assign(size_t(Hp) * N * Np, -1e30f);
      st.bias_b_pad.assign(size_t(Hp) * N * Np, -1e30f);
      const double sq3_2 = 0.8660254037844386;
      static constexpr double kLockedAxesDeg[4] = {150.0, 60.0, 150.0, 30.0};
      constexpr double kPi = 3.14159265358979323846;
      std::vector<double> yk_b(Hp, 0.0), yk_inv_xi(Hp, 0.0);
      std::vector<double> yk_c2a(Hp, 0.0), yk_s2a(Hp, 0.0), yk_c2b(Hp, 0.0), yk_s2b(Hp, 0.0);
      if (v4meta.yukawa_attn) {
        for (int h = 0; h < Hp; ++h) {
          yk_b[h] = double(smeta.att_yk_b[h]);
          const double xi = pdec4load::Softplus64(double(smeta.att_yk_xi[h])) + 0.25;
          yk_inv_xi[h] = 1.0 / xi;
          const double deg = kLockedAxesDeg[h % 4];
          const double tha = deg * (kPi / 180.0);
          const double thb = (60.0 - deg) * (kPi / 180.0);
          yk_c2a[h] = std::cos(2.0 * tha); yk_s2a[h] = std::sin(2.0 * tha);
          yk_c2b[h] = std::cos(2.0 * thb); yk_s2b[h] = std::sin(2.0 * thb);
        }
      }
      for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
          const double dr = double(i / C - j / C), dc = double(i % C - j % C);
          const double x = dc + 0.5 * dr, y = sq3_2 * dr;
          const double rr = std::sqrt(x * x + y * y);
          const double r2 = std::max(x * x + y * y, 1e-12);
          const double c2 = (rr > 1e-9) ? (x * x - y * y) / r2 : 0.0;
          const double s2 = (rr > 1e-9) ? (2.0 * x * y) / r2 : 0.0;
          if (v4meta.yukawa_attn) {
            for (int h = 0; h < Hp; ++h) {
              const double env = yk_b[h] * std::exp(-rr * yk_inv_xi[h]);
              const double ca = c2 * yk_c2a[h] + s2 * yk_s2a[h];
              const double cb = c2 * yk_c2b[h] + s2 * yk_s2b[h];
              st.bias_a_pad[(size_t(h) * N + i) * Np + j] = float(env * ca) * kLog2E;
              st.bias_b_pad[(size_t(h) * N + i) * Np + j] = float(env * cb) * kLog2E;
            }
          } else {
            const double u2e = 0.5 * c2 + sq3_2 * s2;
            const double u2o = 0.5 * s2 - sq3_2 * c2;
            const double rad[4] = {1.0, std::exp(-0.5 * rr), std::exp(-0.2 * rr), 1.0 / (1.0 + rr)};
            float mpe[8], mpo[4];
            for (int b = 0; b < 4; ++b) {
              mpe[2 * b + 0] = float(rad[b]);
              mpe[2 * b + 1] = float(rad[b] * u2e);
              mpo[b] = float(rad[b] * u2o);
            }
            for (int h = 0; h < Hp; ++h) {
              float be = 0.0f, bo = 0.0f;
              for (int k = 0; k < 8; ++k) be += src.att_cmp_e[h * 8 + k] * mpe[k];
              for (int k = 0; k < 4; ++k) bo += src.att_cmp_o[h * 4 + k] * mpo[k];
              st.bias_a_pad[(size_t(h) * N + i) * Np + j] = (be + bo) * kLog2E;
              st.bias_b_pad[(size_t(h) * N + i) * Np + j] = (be - bo) * kLog2E;
            }
          }
        }

      const int NB = Nw / 8;
      st.bias_a_T.assign(size_t(Hp) * NB * N * 8, 0.0f);
      st.bias_b_T.assign(size_t(Hp) * NB * N * 8, 0.0f);
      for (int h = 0; h < Hp; ++h) {
        for (int ib = 0; ib < NB; ++ib) {
          for (int j = 0; j < N; ++j) {
            for (int lane = 0; lane < 8; ++lane) {
              const int i = ib * 8 + lane;
              if (i < N) {
                st.bias_a_T[(size_t(h) * NB + ib) * N * 8 + size_t(j) * 8 + lane] =
                    st.bias_a_pad[(size_t(h) * N + i) * Np + j];
                st.bias_b_T[(size_t(h) * NB + ib) * N * 8 + size_t(j) * 8 + lane] =
                    st.bias_b_pad[(size_t(h) * N + i) * Np + j];
              }
            }
          }
        }
      }
    };

    stages.clear();
    stages.resize(1 + v4meta.extra_stages.size());
    build_stage(mdl, v4meta, stages[0]);
    for (size_t s = 0; s < v4meta.extra_stages.size(); ++s) {
      build_stage(v4meta.extra_stages[s], v4meta.extra_stages[s], stages[1 + s]);
    }
  }
};

// Thread-local AVX2/FMA evaluator for PDEC1 v3 (zero heap allocs per eval!).
class PdecV3FastEvaluator final : public hexm::IEvaluator {
 public:
  PdecV3FastEvaluator(std::shared_ptr<const FastModelData> fm, std::string name = "",
                      int k_pde = -1, int k_cat = -1, int K_pde = -1, int K_cat = -1)
      : fm_(std::move(fm)), name_(std::move(name)) {
    const auto& cf = fm_->mdl.cfg;
    D_ = cf.D(); Hs_ = cf.hs; P_ = cf.P(); M_ = cf.m_on;
    De_h_ = cf.de_h; Do_h_ = cf.do_h; De_ = cf.De(); Do_ = cf.Do(); Dtot_ = cf.Dtot();
    Me_ = cf.me; Mo_ = cf.mo; Moo_ = cf.moo; se_r_ = cf.se_r; Cpp_ = cf.Cpp();
    Hp_ = cf.Hp; dh_ = cf.dh; dve_ = cf.dve; dvo_ = cf.dvo;
    dve_p_ = (dve_ + 7) & ~7;
    dvo_p_ = (dvo_ + 7) & ~7;
    N_ = fm_->N; Nw_ = fm_->Nw; Np_ = fm_->Np;
    PadN_ = fm_->PadN; P0_ = fm_->P0; Span_ = fm_->Span;
    K_pde_ = (K_pde > 0) ? K_pde : cf.K_pde;
    K_cat_ = (K_cat > 0) ? K_cat : cf.K_cat;
    k_pde_ = (k_pde >= 0) ? k_pde : cf.Kw_pde;
    k_cat_ = (k_cat >= 0) ? k_cat : cf.Kw_cat;
    if (name_.empty()) name_ = "pdec3_avx2";

    // PDE scratch
    S_ = Alloc64(size_t(D_) * PadN_);
    Bf_ = Alloc64(size_t(D_) * PadN_);
    Bconst_ = Alloc64(size_t(D_) * PadN_);
    S_aos_ = Alloc64(size_t(PadN_) * std::max(24, D_));
    Bf_aos_ = Alloc64(size_t(N_) * std::max(24, D_));
    Bb_aos_ = Alloc64(size_t(N_) * std::max(24, D_));
    m0_ = Alloc64(PadN_); m1_ = Alloc64(PadN_); m2_ = Alloc64(PadN_);
    is_emp_ = Alloc64(Np_); sgn_t_ = Alloc64(Np_);

    qpp_ = Alloc64(size_t(P_) * Np_); qpm_ = Alloc64(size_t(P_) * Np_);
    qmp_ = Alloc64(size_t(2 * P_) * Np_); qmm_ = Alloc64(size_t(2 * P_) * Np_);
    x0_ = Alloc64(size_t(M_) * Np_); x1_ = Alloc64(size_t(M_) * Np_);
    x2_ = Alloc64(size_t(M_) * Np_); x3_ = Alloc64(size_t(M_) * Np_);
    gpp_ = Alloc64(size_t(M_) * Np_); gpm_ = Alloc64(size_t(M_) * Np_);
    gmp_ = Alloc64(size_t(M_) * Np_); gmm_ = Alloc64(size_t(M_) * Np_);
    bpp_ = Alloc64(size_t(P_) * Np_); bpm_ = Alloc64(size_t(P_) * Np_);
    bmp_ = Alloc64(size_t(2 * P_) * Np_); bmm_ = Alloc64(size_t(2 * P_) * Np_);

    // Irrep-factored general-D PDE scratch (zero L2 spill Stencil + OnsiteWh + 5.44x fewer exchange MACs)
    S_soa_ = Alloc64(size_t(D_) * Np_);
    q_pad_ = Alloc64(size_t(D_) * PadN_);
    Bb_q_cur_ = Alloc64(size_t(D_) * Np_);
    bf_q_ = Alloc64(size_t(D_) * Np_);
    st_pde_blk_ = Alloc64(size_t(36) * Np_);
    x_ir_pp_ = Alloc64(size_t(std::max(1, 11 * P_)) * Np_);
    x_ir_pm_ = Alloc64(size_t(std::max(1, 11 * P_)) * Np_);
    x_ir_mp_ = Alloc64(size_t(std::max(1, 16 * P_)) * Np_);
    x_ir_mm_ = Alloc64(size_t(std::max(1, 16 * P_)) * Np_);

    // Stem & Autonomous Catcher scratch on compact [*, Np]
    fpp_ = Alloc64(size_t(cf.Fpp()) * Np_);
    fpm_ = Alloc64(size_t(cf.Fpm()) * Np_);
    fmp_ = Alloc64(size_t(cf.Fmp()) * Np_);
    fmm_ = Alloc64(size_t(cf.Fmm()) * Np_);
    u_ = Alloc64(size_t(Dtot_) * Np_);
    X_ = Alloc64(size_t(Dtot_) * Np_);
    nx_ = Alloc64(size_t(Dtot_) * Np_);
    xs_ = Alloc64(size_t(Dtot_) * Np_);
    tmp_x_ = Alloc64(size_t(Dtot_) * Np_);
    loc_pp_ = Alloc64(size_t(Dtot_) * Np_);
    loc_pm_ = Alloc64(size_t(Dtot_) * Np_);
    loc_mp_ = Alloc64(size_t(Dtot_) * Np_);
    loc_mm_ = Alloc64(size_t(Dtot_) * Np_);
    dw_in_ = Alloc64(PadN_);
    pad_loc_ = Alloc64(size_t(16) * PadN_);
    loc_blk_ = Alloc64(size_t(64) * Np_);
    tmp_map_ = Alloc64(size_t(D_ + int(fm_->stages.size()) * Dtot_) * N_);

    qkv_a_ = Alloc64(size_t(2 * Hp_ * dh_ + Hp_ * dve_) * Np_);
    qkv_b_ = Alloc64(size_t(2 * Hp_ * dh_ + Hp_ * dve_) * Np_);
    qa_ = qkv_a_; ka_ = qkv_a_ + size_t(Hp_ * dh_) * Np_; vea_ = qkv_a_ + size_t(2 * Hp_ * dh_) * Np_;
    qb_ = qkv_b_; kb_ = qkv_b_ + size_t(Hp_ * dh_) * Np_; veb_ = qkv_b_ + size_t(2 * Hp_ * dh_) * Np_;
    voa_ = Alloc64(size_t(Hp_ * dvo_) * Np_); vob_ = Alloc64(size_t(Hp_ * dvo_) * Np_);
    aea_ = Alloc64(size_t(Hp_ * dve_) * Np_); aeb_ = Alloc64(size_t(Hp_ * dve_) * Np_);
    aoa_ = Alloc64(size_t(Hp_ * dvo_) * Np_); aob_ = Alloc64(size_t(Hp_ * dvo_) * Np_);
    att_ = Alloc64(12 * size_t(Np_));
    att_T24_ = Alloc64(size_t(4) * N_ * 8);
    inv_rms_ = Alloc64(Np_);
    vpack_e_ = Alloc64(size_t(Nw_) * std::max(8, dve_p_));
    vpack_o_ = Alloc64(size_t(Nw_) * std::max(8, dvo_p_));
    vpack_eo_ = Alloc64(size_t(Nw_) * 16);
    const int rem = N_ - (Nw_ - 8);
    for (int k = 0; k < 8; ++k) tail_mask_[k] = (k < rem) ? 1.0f : 0.0f;

    const int mx_ch = std::max({Hp_ * dve_, Hp_ * dvo_, Me_, Mo_, Moo_});
    buf_a_ = Alloc64(size_t(mx_ch) * Np_);
    buf_b_ = Alloc64(size_t(mx_ch) * Np_);
    buf_c_ = Alloc64(size_t(mx_ch) * Np_);
    buf_d_ = Alloc64(size_t(mx_ch) * Np_);
    sum_buf_ = Alloc64(size_t(mx_ch) * Np_);
    diff_buf_ = Alloc64(size_t(mx_ch) * Np_);

    ctx_pp_.resize(Cpp_); ctx_pm_.resize(De_h_);
    s1_phys_.assign(size_t(2 + 4 * P_ + 2), 0.0f);
    ctx_phys_.assign(size_t(std::max(1, fm_->v4meta.f_phys_tot)), 0.0f);
    se_h_.resize(std::max(1, se_r_));
    se_pm_h_.resize(std::max(1, fm_->v4meta.se_pm_r));
    se_pp_.resize(Cpp_); se_pm_.resize(De_h_);
    ch_mean_.resize(Dtot_); ch_rms_.resize(Dtot_);
    z_.resize(cf.Z()); z_val_.resize(std::max(cf.Z() + Dtot_ + 2, 2 * De_)); vz_.resize(cf.pr); weff_.resize(De_);

    // Pre-fill constant border rows of stem feature buffers
    std::memcpy(fpp_ + size_t(6 * P_ + 2) * Np_, fm_->fpp_edge.data(), sizeof(float) * Np_);
    std::memcpy(fpm_ + size_t(6 * P_ + 1) * Np_, fm_->fpm_edge.data(), sizeof(float) * Np_);
    std::memcpy(fmp_ + size_t(6 * P_ + 0) * Np_, fm_->fmp_edge.data(), sizeof(float) * Np_);
    std::memcpy(fmm_ + size_t(6 * P_ + 0) * Np_, fm_->fmm_edge.data(), sizeof(float) * Np_);
  }

  ~PdecV3FastEvaluator() override {
    for (float* p : {S_, Bf_, Bconst_, S_aos_, Bf_aos_, Bb_aos_, m0_, m1_, m2_, is_emp_, sgn_t_,
                     qpp_, qpm_, qmp_, qmm_, x0_, x1_, x2_, x3_, gpp_, gpm_, gmp_, gmm_, bpp_, bpm_, bmp_, bmm_,
                     S_soa_, q_pad_, Bb_q_cur_, bf_q_, st_pde_blk_, x_ir_pp_, x_ir_pm_, x_ir_mp_, x_ir_mm_,
                     fpp_, fpm_, fmp_, fmm_, u_, X_, nx_, xs_, tmp_x_,
                     loc_pp_, loc_pm_, loc_mp_, loc_mm_, dw_in_, pad_loc_, loc_blk_, tmp_map_,
                     qkv_a_, qkv_b_, voa_, vob_, aea_, aeb_, aoa_, aob_,
                     att_, att_T24_, inv_rms_, vpack_e_, vpack_o_, vpack_eo_,
                     buf_a_, buf_b_, buf_c_, buf_d_, sum_buf_, diff_buf_}) {
      std::free(p);
    }
  }

  const char* Name() const override { return name_.c_str(); }
  bool SupportsWarm() const override { return true; }
  int StateFloats() const override { return (D_ + int(fm_->stages.size()) * Dtot_) * N_; }
  void MapStateToOpponentFrame(const float* __restrict src, float* __restrict dst) const override {
    const int R = fm_->R, C = fm_->C, N = N_;
    const int n_st = int(fm_->stages.size());
    if (R == 11 && C == 11) {
      for (int k = 0; k < P_; ++k) {
        const int a = 2 * k, b = 2 * k + 1;
        Transpose11x11Avx2<false>(src + size_t(3 * b + 1) * N, dst + size_t(3 * a + 0) * N);
        Transpose11x11Avx2<false>(src + size_t(3 * b + 0) * N, dst + size_t(3 * a + 1) * N);
        Transpose11x11Avx2<true> (src + size_t(3 * b + 2) * N, dst + size_t(3 * a + 2) * N);
        Transpose11x11Avx2<false>(src + size_t(3 * a + 1) * N, dst + size_t(3 * b + 0) * N);
        Transpose11x11Avx2<false>(src + size_t(3 * a + 0) * N, dst + size_t(3 * b + 1) * N);
        Transpose11x11Avx2<true> (src + size_t(3 * a + 2) * N, dst + size_t(3 * b + 2) * N);
      }
      for (int si = 0; si < n_st; ++si) {
        const float* srcX = src + size_t(D_ + si * Dtot_) * N;
        float* dstX = dst + size_t(D_ + si * Dtot_) * N;
        for (int ch = 0; ch < De_h_; ++ch) {
          Transpose11x11Avx2<false>(srcX + size_t(ch) * N, dstX + size_t(ch) * N);
          Transpose11x11Avx2<true> (srcX + size_t(De_h_ + ch) * N, dstX + size_t(De_h_ + ch) * N);
        }
        for (int ch = 0; ch < Do_h_; ++ch) {
          Transpose11x11Avx2<false>(srcX + size_t(De_ + ch) * N, dstX + size_t(De_ + ch) * N);
          Transpose11x11Avx2<true> (srcX + size_t(De_ + Do_h_ + ch) * N, dstX + size_t(De_ + Do_h_ + ch) * N);
        }
      }
      return;
    }
    auto tr_copy = [R, C](const float* __restrict s, float* __restrict d) {
      for (int r = 0; r < R; ++r)
        for (int c = 0; c < C; ++c) d[r * C + c] = s[c * C + r];
    };
    auto tr_neg = [R, C](const float* __restrict s, float* __restrict d) {
      for (int r = 0; r < R; ++r)
        for (int c = 0; c < C; ++c) d[r * C + c] = -s[c * C + r];
    };
    for (int k = 0; k < P_; ++k) {
      const int a = 2 * k, b = 2 * k + 1;
      tr_copy(src + size_t(3 * b + 1) * N, dst + size_t(3 * a + 0) * N);
      tr_copy(src + size_t(3 * b + 0) * N, dst + size_t(3 * a + 1) * N);
      tr_neg (src + size_t(3 * b + 2) * N, dst + size_t(3 * a + 2) * N);
      tr_copy(src + size_t(3 * a + 1) * N, dst + size_t(3 * b + 0) * N);
      tr_copy(src + size_t(3 * a + 0) * N, dst + size_t(3 * b + 1) * N);
      tr_neg (src + size_t(3 * a + 2) * N, dst + size_t(3 * b + 2) * N);
    }
    for (int si = 0; si < n_st; ++si) {
      const float* srcX = src + size_t(D_ + si * Dtot_) * N;
      float* dstX = dst + size_t(D_ + si * Dtot_) * N;
      for (int ch = 0; ch < De_h_; ++ch) {
        tr_copy(srcX + size_t(ch) * N, dstX + size_t(ch) * N);
        tr_neg (srcX + size_t(De_h_ + ch) * N, dstX + size_t(De_h_ + ch) * N);
      }
      for (int ch = 0; ch < Do_h_; ++ch) {
        tr_copy(srcX + size_t(De_ + ch) * N, dstX + size_t(De_ + ch) * N);
        tr_neg (srcX + size_t(De_ + Do_h_ + ch) * N, dstX + size_t(De_ + Do_h_ + ch) * N);
      }
    }
  }

  // Zero-copy fused parent-frame AVX2 8x8 transpose directly into S_soa_ & X_ (and xs_ for ExactXAXB S7!)
  void EvalWarmFromParent(const uint8_t* ct, const float* parent_state, const uint8_t* /*parent_ct*/,
                          float* out_state, hexm::EvalOut& out) override {
    if (!parent_state) {
      Run(ct, nullptr, K_pde_, K_cat_, out.logits, &out.value, nullptr, out_state);
      return;
    }
    if (fm_->use_irrep_pde && fm_->R == 11 && fm_->C == 11) {
      constexpr int N = 121;
      auto zero_tail = [&](float* p) { for (int j = N; j < Nw_; ++j) p[j] = 0.0f; };
      auto tr_x_11 = [&](const float* srcX, float* dstX) {
        for (int ch = 0; ch < De_h_; ++ch) {
          float* dp = dstX + size_t(ch) * Np_;
          float* dm = dstX + size_t(De_h_ + ch) * Np_;
          Transpose11x11Avx2<false>(srcX + size_t(ch) * N, dp); zero_tail(dp);
          Transpose11x11Avx2<true> (srcX + size_t(De_h_ + ch) * N, dm); zero_tail(dm);
        }
        for (int ch = 0; ch < Do_h_; ++ch) {
          float* dp = dstX + size_t(De_ + ch) * Np_;
          float* dm = dstX + size_t(De_ + Do_h_ + ch) * Np_;
          Transpose11x11Avx2<false>(srcX + size_t(De_ + ch) * N, dp); zero_tail(dp);
          Transpose11x11Avx2<true> (srcX + size_t(De_ + Do_h_ + ch) * N, dm); zero_tail(dm);
        }
      };
      for (int k = 0; k < P_; ++k) {
        const int a = 2 * k, b = 2 * k + 1;
        float* sa0 = S_soa_ + size_t(3 * a + 0) * Np_;
        float* sa1 = S_soa_ + size_t(3 * a + 1) * Np_;
        float* sa2 = S_soa_ + size_t(3 * a + 2) * Np_;
        float* sb0 = S_soa_ + size_t(3 * b + 0) * Np_;
        float* sb1 = S_soa_ + size_t(3 * b + 1) * Np_;
        float* sb2 = S_soa_ + size_t(3 * b + 2) * Np_;
        Transpose11x11Avx2<false>(parent_state + size_t(3 * b + 1) * N, sa0); zero_tail(sa0);
        Transpose11x11Avx2<false>(parent_state + size_t(3 * b + 0) * N, sa1); zero_tail(sa1);
        Transpose11x11Avx2<true> (parent_state + size_t(3 * b + 2) * N, sa2); zero_tail(sa2);
        Transpose11x11Avx2<false>(parent_state + size_t(3 * a + 1) * N, sb0); zero_tail(sb0);
        Transpose11x11Avx2<false>(parent_state + size_t(3 * a + 0) * N, sb1); zero_tail(sb1);
        Transpose11x11Avx2<true> (parent_state + size_t(3 * a + 2) * N, sb2); zero_tail(sb2);
      }
      if (fm_->stages.size() <= 1) {
        tr_x_11(parent_state + size_t(D_) * N, X_);
      } else {
        tr_x_11(parent_state + size_t(D_) * N, xs_);
        tr_x_11(parent_state + size_t(D_ + Dtot_) * N, X_);
      }
      RunPdeIrrepDispatch(ct, nullptr, k_pde_, out_state, true);
      ComputeStemIrrepDispatch();
      RunCatcherCascade(/*is_warm=*/true, k_cat_);
      if (out_state) {
        if (fm_->stages.size() <= 1) {
          float* dstX = out_state + size_t(D_) * N;
          for (int c = 0; c < Dtot_; ++c) std::memcpy(dstX + size_t(c) * N, X_ + size_t(c) * Np_, sizeof(float) * N);
        } else {
          float* dstXA = out_state + size_t(D_) * N;
          float* dstXB = out_state + size_t(D_ + Dtot_) * N;
          for (int c = 0; c < Dtot_; ++c) std::memcpy(dstXA + size_t(c) * N, xs_ + size_t(c) * Np_, sizeof(float) * N);
          for (int c = 0; c < Dtot_; ++c) std::memcpy(dstXB + size_t(c) * N, X_  + size_t(c) * Np_, sizeof(float) * N);
        }
      }
      ReadoutAvx2(ct, out.logits, &out.value, nullptr);
      return;
    }
    MapStateToOpponentFrame(parent_state, tmp_map_);
    Run(ct, tmp_map_, k_pde_, k_cat_, out.logits, &out.value, nullptr, out_state);
  }

  const pdec3::Model& RawModel() const { return fm_->mdl; }
  int ColdPdeTicks() const { return K_pde_; }
  int ColdCatTicks() const { return K_cat_; }
  int WarmPdeTicks() const { return k_pde_; }
  int WarmCatTicks() const { return k_cat_; }

  void Eval(const uint8_t* ct, hexm::EvalOut& out) override {
    Run(ct, nullptr, K_pde_, K_cat_, out.logits, &out.value, nullptr, nullptr);
  }

  void EvalWarm(const uint8_t* ct, const float* init_state, const uint8_t* /*init_ct*/,
                float* out_state, hexm::EvalOut& out) override {
    if (init_state) Run(ct, init_state, k_pde_, k_cat_, out.logits, &out.value, nullptr, out_state);
    else Run(ct, nullptr, K_pde_, K_cat_, out.logits, &out.value, nullptr, out_state);
  }

  // Optional per-stage micro-profiler for warm (kp, kc) tuning (zero cost in Eval/EvalWarm).
  void ProfileWarm(const uint8_t* ct, const float* init_state, int kp, int kc, int iters = 500) noexcept {
    double t_pde = 0, t_stem = 0, t_loc = 0, t_att = 0, t_mlp = 0, t_rd = 0;
    std::vector<float> lg(N_);
    float v = 0;
    auto now = []() { return std::chrono::steady_clock::now(); };
    auto us = [](auto a, auto b) { return std::chrono::duration<double, std::micro>(b - a).count(); };
    for (int it = 0; it < iters; ++it) {
      auto t0 = now();
      if (fm_->use_irrep_pde) RunPdeIrrepDispatch(ct, init_state, kp, nullptr);
      else if (D_ == 24) RunPdeD24(ct, init_state, kp, nullptr);
      else RunPdeGen(ct, init_state, kp, nullptr);
      auto t1 = now();
      if (fm_->use_irrep_pde) ComputeStemIrrepDispatch();
      else if (D_ == 24) ComputeStemD24(ct);
      else ComputeStemGen(ct);
      if (fm_->stages.size() <= 1) {
        const float* initX = init_state + size_t(D_) * N_;
        for (int c = 0; c < Dtot_; ++c) {
          std::memcpy(X_ + size_t(c) * Np_, initX + size_t(c) * N_, sizeof(float) * N_);
          for (int j = N_; j < Nw_; ++j) X_[size_t(c) * Np_ + j] = 0.0f;
        }
      } else {
        const float* initXA = init_state + size_t(D_) * N_;
        const float* initXB = init_state + size_t(D_ + Dtot_) * N_;
        for (int c = 0; c < Dtot_; ++c) {
          std::memcpy(xs_ + size_t(c) * Np_, initXA + size_t(c) * N_, sizeof(float) * N_);
          std::memcpy(X_  + size_t(c) * Np_, initXB + size_t(c) * N_, sizeof(float) * N_);
          for (int j = N_; j < Nw_; ++j) {
            xs_[size_t(c) * Np_ + j] = 0.0f;
            X_[size_t(c) * Np_ + j] = 0.0f;
          }
        }
      }
      auto t2 = now();
      auto prof_tick = [&](const FastModelData::FastStageData& st, float* Xc, const float* anc) {
        auto s0 = now(); CatcherLocalAvx2(st, Xc, anc);
        auto s1 = now(); CatcherAttnAvx2(st, Xc);
        auto s2 = now(); CatcherMlpAvx2(st, Xc);
        auto s3 = now();
        t_loc += us(s0, s1); t_att += us(s1, s2); t_mlp += us(s2, s3);
      };
      if (fm_->stages.size() <= 1) {
        for (int k = 0; k < kc; ++k) prof_tick(fm_->stages[0], X_, u_);
      } else {
        int kc_a = kc >> 1, kc_b = kc - kc_a;
        if (kc == k_cat_ && fm_->v4meta.Kw_2a + fm_->v4meta.Kw_2b == k_cat_) {
          kc_a = fm_->v4meta.Kw_2a; kc_b = fm_->v4meta.Kw_2b;
        }
        if (kc_a > 0) {
          for (int k = 0; k < kc_a; ++k) prof_tick(fm_->stages[0], xs_, u_);
          for (int k = 0; k < kc_b; ++k) prof_tick(fm_->stages[1], X_, xs_);
        } else {
          for (int k = 0; k < kc_b; ++k) prof_tick(fm_->stages[1], X_, u_);
        }
      }
      auto t3 = now();
      ReadoutAvx2(ct, lg.data(), &v, nullptr);
      auto t4 = now();
      t_pde += us(t0, t1); t_stem += us(t1, t2); t_rd += us(t3, t4);
    }
    double d = double(iters);
    std::printf("  [Profile warm(%d,%d) avg over %d]: PDE=%.1f | Stem+X=%.1f | Cat(Loc=%.1f Attn=%.1f MLP=%.1f) | Rd=%.1f | Sum=%.1f us\n",
                kp, kc, iters, t_pde / d, t_stem / d, t_loc / d, t_att / d, t_mlp / d, t_rd / d,
                (t_pde + t_stem + t_loc + t_att + t_mlp + t_rd) / d);
  }

  // Full forward (cold if init_state == nullptr, else joint [S*, X*] / ExactXAXB [S*, X_A*, X_B*] warm-start)
  void Run(const uint8_t* ct, const float* init_state, int pde_ticks, int cat_ticks,
           float* logits, float* value, float* margin, float* out_state) noexcept {
    const size_t nS = size_t(D_) * N_;
    const size_t nX = size_t(Dtot_) * N_;
    if (fm_->use_irrep_pde) {
      RunPdeIrrepDispatch(ct, init_state, pde_ticks, out_state);
      ComputeStemIrrepDispatch();
    } else if (D_ == 24) {
      RunPdeD24(ct, init_state, pde_ticks, out_state);
      ComputeStemD24(ct);
    } else {
      RunPdeGen(ct, init_state, pde_ticks, out_state);
      ComputeStemGen(ct);
    }

    if (!init_state) {
      if (fm_->stages.size() <= 1) std::memcpy(X_, u_, sizeof(float) * size_t(Dtot_) * Np_);
    } else if (fm_->stages.size() <= 1) {
      const float* initX = init_state + nS;
      for (int c = 0; c < Dtot_; ++c) {
        std::memcpy(X_ + size_t(c) * Np_, initX + size_t(c) * N_, sizeof(float) * N_);
        for (int j = N_; j < Nw_; ++j) X_[size_t(c) * Np_ + j] = 0.0f;
      }
    } else {
      const float* initXA = init_state + nS;
      const float* initXB = init_state + nS + nX;
      for (int c = 0; c < Dtot_; ++c) {
        std::memcpy(xs_ + size_t(c) * Np_, initXA + size_t(c) * N_, sizeof(float) * N_);
        std::memcpy(X_  + size_t(c) * Np_, initXB + size_t(c) * N_, sizeof(float) * N_);
        for (int j = N_; j < Nw_; ++j) {
          xs_[size_t(c) * Np_ + j] = 0.0f;
          X_[size_t(c) * Np_ + j] = 0.0f;
        }
      }
    }

    RunCatcherCascade(/*is_warm=*/(init_state != nullptr), cat_ticks);

    if (out_state) {
      if (fm_->stages.size() <= 1) {
        float* dstX = out_state + nS;
        for (int c = 0; c < Dtot_; ++c) std::memcpy(dstX + size_t(c) * N_, X_ + size_t(c) * Np_, sizeof(float) * N_);
      } else {
        float* dstXA = out_state + nS;
        float* dstXB = out_state + nS + nX;
        for (int c = 0; c < Dtot_; ++c) std::memcpy(dstXA + size_t(c) * N_, xs_ + size_t(c) * Np_, sizeof(float) * N_);
        for (int c = 0; c < Dtot_; ++c) std::memcpy(dstXB + size_t(c) * N_, X_  + size_t(c) * Np_, sizeof(float) * N_);
      }
    }

    ReadoutAvx2(ct, logits, value, margin);
  }

 private:
  // ---- 1A0. Exact C2 x sigma Irrep-Factored PDE Engine (Hs=8 D=24, Hs=12 D=36, or any even Hs<=32!) ----
  void RunPdeIrrepDispatch(const uint8_t* ct, const float* init_state, int ticks, float* out_state, bool preloaded_s = false) noexcept {
    if (P_ == 4) RunPdeIrrep<4>(ct, init_state, ticks, out_state, preloaded_s);
    else if (P_ == 6) RunPdeIrrep<6>(ct, init_state, ticks, out_state, preloaded_s);
    else RunPdeIrrep<0>(ct, init_state, ticks, out_state, preloaded_s);
  }

  template <int P_FIX>
  void RunPdeIrrep(const uint8_t* ct, const float* init_state, int ticks, float* out_state, bool preloaded_s = false) noexcept {
    const int P = (P_FIX > 0) ? P_FIX : P_;
    const int Hs = 2 * P, D = 6 * P, EE = 2 * P, OO = 4 * P;
    const auto& mdl = fm_->mdl;
    const int R = fm_->R, C = fm_->C, PC = fm_->PC;
    const int d0 = fm_->disp_off[0], d1 = fm_->disp_off[1], d2 = fm_->disp_off[2];
    const int d3 = fm_->disp_off[3], d4 = fm_->disp_off[4], d5 = fm_->disp_off[5];
    const __m256 invs2 = _mm256_set1_ps(pdec3::kInvSqrt2);

    // 1) Board masks + sparse occupied lists (my_idx, opp_idx) + Bb_q_cur + S_soa init
    int my_idx[256], opp_idx[256];
    int n_my = 0, n_opp = 0;
    for (int sq = 0; sq < N_; ++sq) {
      const uint8_t t = ct[sq];
      if (t == 2) {
        is_emp_[sq] = 1.0f; sgn_t_[sq] = 0.0f;
      } else if (t == 0) {
        is_emp_[sq] = 0.0f; sgn_t_[sq] = 1.0f; my_idx[n_my++] = sq;
      } else {
        is_emp_[sq] = 0.0f; sgn_t_[sq] = -1.0f; opp_idx[n_opp++] = sq;
      }
    }
    for (int sq = N_; sq < Nw_; ++sq) { is_emp_[sq] = 0.0f; sgn_t_[sq] = 0.0f; }

    std::memcpy(Bb_q_cur_, fm_->Bb_q.data(), sizeof(float) * size_t(D) * Np_);
    for (int q = 0; q < D; ++q) {
      const float hq = fm_->hvec_q[q];
      if (hq == 0.0f) continue;
      const __m256 vhq = _mm256_set1_ps(hq);
      float* dst = Bb_q_cur_ + size_t(q) * Np_;
      for (int v = 0; v < Nw_; v += 8)
        _mm256_store_ps(dst + v, _mm256_fmadd_ps(vhq, _mm256_load_ps(sgn_t_ + v), _mm256_load_ps(dst + v)));
    }

    if (!preloaded_s) {
      if (!init_state) {
        for (int a = 0; a < Hs; ++a) {
          std::memset(S_soa_ + size_t(3 * a + 0) * Np_, 0, sizeof(float) * Nw_);
          std::memset(S_soa_ + size_t(3 * a + 1) * Np_, 0, sizeof(float) * Nw_);
          float* sz = S_soa_ + size_t(3 * a + 2) * Np_;
          const float ez = (a % 2 == 0) ? 1.0f : -1.0f;
          for (int sq = 0; sq < N_; ++sq) {
            const uint8_t t = ct[sq];
            sz[sq] = (t == 0) ? 1.0f : (t == 1 ? -1.0f : ez);
          }
          for (int sq = N_; sq < Nw_; ++sq) sz[sq] = 0.0f;
        }
      } else {
        for (int d = 0; d < D; ++d) {
          float* dst = S_soa_ + size_t(d) * Np_;
          std::memcpy(dst, init_state + size_t(d) * N_, sizeof(float) * N_);
          for (int sq = N_; sq < Nw_; ++sq) dst[sq] = 0.0f;
        }
      }
    }

    float* q_pp = x_ir_pp_;  // [0..P-1]
    float* q_pm = x_ir_pm_;  // [0..P-1]
    float* q_mp = x_ir_mp_;  // [0..2P-1]
    float* q_mm = x_ir_mm_;  // [0..2P-1]

    // Helper: non-overlapping scatter of compact q[D][Np] into zero-halo q_pad[D][PadN] (zero STLF stall!)
    auto scatter_q_to_pad = [&](const float* src_ch, float* pad_ch) {
      if (C == 11) {
        for (int r = 0; r < R; ++r) {
          float* dst_r = pad_ch + (r + 2) * PC + 2;
          const float* src_r = src_ch + r * 11;
          _mm256_storeu_ps(dst_r, _mm256_loadu_ps(src_r));
          dst_r[8] = src_r[8]; dst_r[9] = src_r[9]; dst_r[10] = src_r[10];
        }
      } else if (C == 9) {
        for (int r = 0; r < R; ++r) {
          float* dst_r = pad_ch + (r + 2) * PC + 2;
          const float* src_r = src_ch + r * 9;
          _mm256_storeu_ps(dst_r, _mm256_loadu_ps(src_r));
          dst_r[8] = src_r[8];
        }
      } else {
        for (int r = 0; r < R; ++r) std::memcpy(pad_ch + (r + 2) * PC + 2, src_ch + r * C, sizeof(float) * C);
      }
    };

    // Initial S_soa -> q_compact & q_pad
    for (int k = 0; k < P; ++k) {
      const int a = 2 * k, b = 2 * k + 1;
      const float *sxa = S_soa_ + size_t(3 * a + 0) * Np_, *sya = sxa + Np_, *sza = sya + Np_;
      const float *sxb = S_soa_ + size_t(3 * b + 0) * Np_, *syb = sxb + Np_, *szb = syb + Np_;
      float* dpp = q_pp + size_t(k) * Np_;
      float* dpm = q_pm + size_t(k) * Np_;
      float* dmp0 = q_mp + size_t(2 * k + 0) * Np_;
      float* dmp1 = q_mp + size_t(2 * k + 1) * Np_;
      float* dmm0 = q_mm + size_t(2 * k + 0) * Np_;
      float* dmm1 = q_mm + size_t(2 * k + 1) * Np_;
      for (int v = 0; v < Nw_; v += 8) {
        const __m256 za = _mm256_load_ps(sza + v), zb = _mm256_load_ps(szb + v);
        _mm256_store_ps(dpp + v, _mm256_mul_ps(invs2, _mm256_sub_ps(za, zb)));
        _mm256_store_ps(dpm + v, _mm256_mul_ps(invs2, _mm256_add_ps(za, zb)));
        const __m256 xa = _mm256_load_ps(sxa + v), yb = _mm256_load_ps(syb + v);
        _mm256_store_ps(dmp0 + v, _mm256_mul_ps(invs2, _mm256_add_ps(xa, yb)));
        _mm256_store_ps(dmm0 + v, _mm256_mul_ps(invs2, _mm256_sub_ps(xa, yb)));
        const __m256 ya = _mm256_load_ps(sya + v), xb = _mm256_load_ps(sxb + v);
        _mm256_store_ps(dmp1 + v, _mm256_mul_ps(invs2, _mm256_add_ps(ya, xb)));
        _mm256_store_ps(dmm1 + v, _mm256_mul_ps(invs2, _mm256_sub_ps(ya, xb)));
      }
      scatter_q_to_pad(dpp,  q_pad_ + size_t(0 * P + k) * PadN_);
      scatter_q_to_pad(dpm,  q_pad_ + size_t(1 * P + k) * PadN_);
      scatter_q_to_pad(dmp0, q_pad_ + size_t(2 * P + 2 * k + 0) * PadN_);
      scatter_q_to_pad(dmp1, q_pad_ + size_t(2 * P + 2 * k + 1) * PadN_);
      scatter_q_to_pad(dmm0, q_pad_ + size_t(4 * P + 2 * k + 0) * PadN_);
      scatter_q_to_pad(dmm1, q_pad_ + size_t(4 * P + 2 * k + 1) * PadN_);
    }

    float* bf_pp = bf_q_;
    float* bf_pm = bf_q_ + size_t(P) * Np_;
    float* bf_mp = bf_q_ + size_t(2 * P) * Np_;
    float* bf_mm = bf_q_ + size_t(4 * P) * Np_;

    auto stencil_ch = [&](const float* qp, float* y_c0, float* y_c2, float* y_c3, float* y_c4,
                          float* y_c1, float* y_c5, float* y_c6, float* y_c7) {
      auto eval8 = [&](const float* base, int dst_off) {
        const __m256 a0 = _mm256_loadu_ps(base + d0), b0 = _mm256_loadu_ps(base - d0);
        const __m256 a1 = _mm256_loadu_ps(base + d1), b1 = _mm256_loadu_ps(base - d1);
        const __m256 E0 = _mm256_add_ps(a0, b0), E1 = _mm256_add_ps(a1, b1);
        const __m256 O0 = _mm256_sub_ps(a0, b0), O1 = _mm256_sub_ps(a1, b1);
        _mm256_storeu_ps(y_c0 + dst_off, _mm256_add_ps(E0, E1));
        _mm256_storeu_ps(y_c1 + dst_off, _mm256_sub_ps(E0, E1));
        _mm256_storeu_ps(y_c6 + dst_off, _mm256_add_ps(O0, O1));
        _mm256_storeu_ps(y_c2 + dst_off, _mm256_add_ps(_mm256_loadu_ps(base + d2), _mm256_loadu_ps(base - d2)));
        _mm256_storeu_ps(y_c3 + dst_off, _mm256_add_ps(_mm256_loadu_ps(base + d3), _mm256_loadu_ps(base - d3)));
        const __m256 a4 = _mm256_loadu_ps(base + d4), b4 = _mm256_loadu_ps(base - d4);
        const __m256 a5 = _mm256_loadu_ps(base + d5), b5 = _mm256_loadu_ps(base - d5);
        const __m256 E4 = _mm256_add_ps(a4, b4), E5 = _mm256_add_ps(a5, b5);
        const __m256 O4 = _mm256_sub_ps(a4, b4), O5 = _mm256_sub_ps(a5, b5);
        _mm256_storeu_ps(y_c4 + dst_off, _mm256_add_ps(E4, E5));
        _mm256_storeu_ps(y_c5 + dst_off, _mm256_sub_ps(E4, E5));
        _mm256_storeu_ps(y_c7 + dst_off, _mm256_add_ps(O4, O5));
      };
      if (C == 11) {
        for (int r = 0; r < R; ++r) {
          const float* base = qp + (r + 2) * PC + 2;
          const int d_row = r * 11;
          eval8(base, d_row);
          const float* b8 = base + 8;
          const __m128 a0 = _mm_loadu_ps(b8 + d0), b0 = _mm_loadu_ps(b8 - d0);
          const __m128 a1 = _mm_loadu_ps(b8 + d1), b1 = _mm_loadu_ps(b8 - d1);
          const __m128 E0 = _mm_add_ps(a0, b0), E1 = _mm_add_ps(a1, b1);
          const __m128 O0 = _mm_sub_ps(a0, b0), O1 = _mm_sub_ps(a1, b1);
          _mm_storeu_ps(y_c0 + d_row + 8, _mm_add_ps(E0, E1));
          _mm_storeu_ps(y_c1 + d_row + 8, _mm_sub_ps(E0, E1));
          _mm_storeu_ps(y_c6 + d_row + 8, _mm_add_ps(O0, O1));
          _mm_storeu_ps(y_c2 + d_row + 8, _mm_add_ps(_mm_loadu_ps(b8 + d2), _mm_loadu_ps(b8 - d2)));
          _mm_storeu_ps(y_c3 + d_row + 8, _mm_add_ps(_mm_loadu_ps(b8 + d3), _mm_loadu_ps(b8 - d3)));
          const __m128 a4 = _mm_loadu_ps(b8 + d4), b4 = _mm_loadu_ps(b8 - d4);
          const __m128 a5 = _mm_loadu_ps(b8 + d5), b5 = _mm_loadu_ps(b8 - d5);
          const __m128 E4 = _mm_add_ps(a4, b4), E5 = _mm_add_ps(a5, b5);
          const __m128 O4 = _mm_sub_ps(a4, b4), O5 = _mm_sub_ps(a5, b5);
          _mm_storeu_ps(y_c4 + d_row + 8, _mm_add_ps(E4, E5));
          _mm_storeu_ps(y_c5 + d_row + 8, _mm_sub_ps(E4, E5));
          _mm_storeu_ps(y_c7 + d_row + 8, _mm_add_ps(O4, O5));
        }
        y_c0[N_] = y_c1[N_] = y_c2[N_] = y_c3[N_] = y_c4[N_] = y_c5[N_] = y_c6[N_] = y_c7[N_] = 0.0f;
      } else {
        for (int r = 0; r < R; ++r) {
          const int p_row = (r + 2) * PC + 2;
          const int d_row = r * C;
          int c = 0;
          for (; c + 8 <= C; c += 8) eval8(qp + p_row + c, d_row + c);
          for (; c < C; ++c) {
            const int p = p_row + c, i = d_row + c;
            const float E0 = qp[p + d0] + qp[p - d0], O0 = qp[p + d0] - qp[p - d0];
            const float E1 = qp[p + d1] + qp[p - d1], O1 = qp[p + d1] - qp[p - d1];
            const float E4 = qp[p + d4] + qp[p - d4], O4 = qp[p + d4] - qp[p - d4];
            const float E5 = qp[p + d5] + qp[p - d5], O5 = qp[p + d5] - qp[p - d5];
            y_c0[i] = E0 + E1; y_c1[i] = E0 - E1; y_c6[i] = O0 + O1;
            y_c2[i] = qp[p + d2] + qp[p - d2]; y_c3[i] = qp[p + d3] + qp[p - d3];
            y_c4[i] = E4 + E5; y_c5[i] = E4 - E5; y_c7[i] = O4 + O5;
          }
        }
      }
    };

    auto apply_occ_delta = [&](const int* idxs, int cnt, const float* dEE, const float* dOO) {
      for (int b0 = 0; b0 < cnt; b0 += 8) {
        const int m = std::min(8, cnt - b0);
        int ids[8];
        for (int j = 0; j < m; ++j) ids[j] = idxs[b0 + j];
        for (int j = m; j < 8; ++j) ids[j] = 0;
        // EE [2P x 2P]: q_pp[0..P-1], q_pm[0..P-1]
        alignas(32) float qee[32][8], bee[32][8];
        for (int k = 0; k < P; ++k) {
          const float* sp = q_pp + size_t(k) * Np_;
          const float* sm = q_pm + size_t(k) * Np_;
          for (int j = 0; j < m; ++j) { qee[k][j] = sp[ids[j]]; qee[P + k][j] = sm[ids[j]]; }
          for (int j = m; j < 8; ++j) { qee[k][j] = 0.0f; qee[P + k][j] = 0.0f; }
        }
        int oe = 0;
        for (; oe + 4 <= EE; oe += 4) {
          const float *w0 = dEE + (oe + 0) * EE, *w1 = dEE + (oe + 1) * EE;
          const float *w2 = dEE + (oe + 2) * EE, *w3 = dEE + (oe + 3) * EE;
          __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
          for (int k = 0; k < EE; ++k) {
            const __m256 x = _mm256_load_ps(qee[k]);
            a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(w0 + k), x, a0);
            a1 = _mm256_fmadd_ps(_mm256_broadcast_ss(w1 + k), x, a1);
            a2 = _mm256_fmadd_ps(_mm256_broadcast_ss(w2 + k), x, a2);
            a3 = _mm256_fmadd_ps(_mm256_broadcast_ss(w3 + k), x, a3);
          }
          _mm256_store_ps(bee[oe + 0], a0); _mm256_store_ps(bee[oe + 1], a1);
          _mm256_store_ps(bee[oe + 2], a2); _mm256_store_ps(bee[oe + 3], a3);
        }
        for (; oe < EE; ++oe) {
          const float* w0 = dEE + oe * EE;
          __m256 a0 = _mm256_setzero_ps();
          for (int k = 0; k < EE; ++k) a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(w0 + k), _mm256_load_ps(qee[k]), a0);
          _mm256_store_ps(bee[oe], a0);
        }
        for (int k = 0; k < P; ++k) {
          float* dp = bf_pp + size_t(k) * Np_;
          float* dm = bf_pm + size_t(k) * Np_;
          for (int j = 0; j < m; ++j) { dp[ids[j]] += bee[k][j]; dm[ids[j]] += bee[P + k][j]; }
        }
        // OO [4P x 4P]: q_mp[0..2P-1], q_mm[0..2P-1]
        alignas(32) float qoo[64][8], boo[64][8];
        for (int k = 0; k < 2 * P; ++k) {
          const float* sp = q_mp + size_t(k) * Np_;
          const float* sm = q_mm + size_t(k) * Np_;
          for (int j = 0; j < m; ++j) { qoo[k][j] = sp[ids[j]]; qoo[2 * P + k][j] = sm[ids[j]]; }
          for (int j = m; j < 8; ++j) { qoo[k][j] = 0.0f; qoo[2 * P + k][j] = 0.0f; }
        }
        for (int oo = 0; oo < OO; oo += 4) {
          const float *w0 = dOO + (oo + 0) * OO, *w1 = dOO + (oo + 1) * OO;
          const float *w2 = dOO + (oo + 2) * OO, *w3 = dOO + (oo + 3) * OO;
          __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
          for (int k = 0; k < OO; ++k) {
            const __m256 x = _mm256_load_ps(qoo[k]);
            a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(w0 + k), x, a0);
            a1 = _mm256_fmadd_ps(_mm256_broadcast_ss(w1 + k), x, a1);
            a2 = _mm256_fmadd_ps(_mm256_broadcast_ss(w2 + k), x, a2);
            a3 = _mm256_fmadd_ps(_mm256_broadcast_ss(w3 + k), x, a3);
          }
          _mm256_store_ps(boo[oo + 0], a0); _mm256_store_ps(boo[oo + 1], a1);
          _mm256_store_ps(boo[oo + 2], a2); _mm256_store_ps(boo[oo + 3], a3);
        }
        for (int k = 0; k < 2 * P; ++k) {
          float* dp = bf_mp + size_t(k) * Np_;
          float* dm = bf_mm + size_t(k) * Np_;
          for (int j = 0; j < m; ++j) { dp[ids[j]] += boo[k][j]; dm[ids[j]] += boo[2 * P + k][j]; }
        }
      }
    };

    auto field_irrep = [&]() {
      // A) Direct 4-sector stencil into x_ir_*_ (q_self already sits at slot 0 -> ZERO memcpy!)
      for (int k = 0; k < P; ++k) {
        stencil_ch(q_pad_ + size_t(0 * P + k) * PadN_,
                   x_ir_pp_ + size_t(1 * P + k) * Np_,  x_ir_pp_ + size_t(2 * P + k) * Np_,
                   x_ir_pp_ + size_t(3 * P + k) * Np_,  x_ir_pp_ + size_t(4 * P + k) * Np_,
                   x_ir_pm_ + size_t(5 * P + k) * Np_,  x_ir_pm_ + size_t(6 * P + k) * Np_,
                   x_ir_mp_ + size_t(14 * P + k) * Np_, x_ir_mm_ + size_t(15 * P + k) * Np_);
      }
      for (int k = 0; k < P; ++k) {
        stencil_ch(q_pad_ + size_t(1 * P + k) * PadN_,
                   x_ir_pm_ + size_t(1 * P + k) * Np_,  x_ir_pm_ + size_t(2 * P + k) * Np_,
                   x_ir_pm_ + size_t(3 * P + k) * Np_,  x_ir_pm_ + size_t(4 * P + k) * Np_,
                   x_ir_pp_ + size_t(5 * P + k) * Np_,  x_ir_pp_ + size_t(6 * P + k) * Np_,
                   x_ir_mm_ + size_t(14 * P + k) * Np_, x_ir_mp_ + size_t(15 * P + k) * Np_);
      }
      for (int k = 0; k < 2 * P; ++k) {
        stencil_ch(q_pad_ + size_t(2 * P + k) * PadN_,
                   x_ir_mp_ + size_t(2 * P + k) * Np_,  x_ir_mp_ + size_t(4 * P + k) * Np_,
                   x_ir_mp_ + size_t(6 * P + k) * Np_,  x_ir_mp_ + size_t(8 * P + k) * Np_,
                   x_ir_mm_ + size_t(10 * P + k) * Np_, x_ir_mm_ + size_t(12 * P + k) * Np_,
                   x_ir_pp_ + size_t(7 * P + k) * Np_,  x_ir_pm_ + size_t(9 * P + k) * Np_);
      }
      for (int k = 0; k < 2 * P; ++k) {
        stencil_ch(q_pad_ + size_t(4 * P + k) * PadN_,
                   x_ir_mm_ + size_t(2 * P + k) * Np_,  x_ir_mm_ + size_t(4 * P + k) * Np_,
                   x_ir_mm_ + size_t(6 * P + k) * Np_,  x_ir_mm_ + size_t(8 * P + k) * Np_,
                   x_ir_mp_ + size_t(10 * P + k) * Np_, x_ir_mp_ + size_t(12 * P + k) * Np_,
                   x_ir_pm_ + size_t(7 * P + k) * Np_,  x_ir_pp_ + size_t(9 * P + k) * Np_);
      }
      // B) ONLY 4 full linear-packed 3x4 GEMMs initialized directly from Bb_q_cur_ (ZERO bf_q_ memcpy, 1x write vs 10x RMW!)
      MatmulFromSrcPacked32Avx2(fm_->W_ir_pp32.data(), fm_->W_ir_pp.data(), P,     11 * P, x_ir_pp_, Bb_q_cur_ + size_t(0 * P) * Np_, Nw_, Np_, bf_pp);
      MatmulFromSrcPacked32Avx2(fm_->W_ir_pm32.data(), fm_->W_ir_pm.data(), P,     11 * P, x_ir_pm_, Bb_q_cur_ + size_t(1 * P) * Np_, Nw_, Np_, bf_pm);
      MatmulFromSrcPacked32Avx2(fm_->W_ir_mp32.data(), fm_->W_ir_mp.data(), 2 * P, 16 * P, x_ir_mp_, Bb_q_cur_ + size_t(2 * P) * Np_, Nw_, Np_, bf_mp);
      MatmulFromSrcPacked32Avx2(fm_->W_ir_mm32.data(), fm_->W_ir_mm.data(), 2 * P, 16 * P, x_ir_mm_, Bb_q_cur_ + size_t(4 * P) * Np_, Nw_, Np_, bf_mm);

      // B2) Sparse exact occupied-cell Ast deltas (only on ~15-30 occupied cells instead of all 128!)
      if (n_my > 0) apply_occ_delta(my_idx, n_my, fm_->dAm_ee.data(), fm_->dAm_oo.data());
      if (n_opp > 0) apply_occ_delta(opp_idx, n_opp, fm_->dAo_ee.data(), fm_->dAo_oo.data());

      // C) L1d-hot Linear-Packed 3x4 (32-col, 4 passes on 11x11, 0 tail on P=6, 2P=12, M=48!) tiled Walsh-Hadamard V_on
      const float* Wpp = mdl.on_Wpp.data();
      const float* Wpm = mdl.on_Wpm.data();
      const float* Wmp = mdl.on_Wmp.data();
      const float* Wmm = mdl.on_Wmm.data();
      const float* WppT = fm_->on_WppT.data();
      const float* WpmT = fm_->on_WpmT.data();
      const float* WmpT = fm_->on_WmpT.data();
      const float* WmmT = fm_->on_WmmT.data();
      int c = 0;
      for (; c + 32 <= Nw_; c += 32) {
        const __m256 ie0 = _mm256_load_ps(is_emp_ + c), ie1 = _mm256_load_ps(is_emp_ + c + 8);
        const __m256 ie2 = _mm256_load_ps(is_emp_ + c + 16), ie3 = _mm256_load_ps(is_emp_ + c + 24);
        const __m256 sg0 = _mm256_load_ps(sgn_t_ + c),  sg1 = _mm256_load_ps(sgn_t_ + c + 8);
        const __m256 sg2 = _mm256_load_ps(sgn_t_ + c + 16), sg3 = _mm256_load_ps(sgn_t_ + c + 24);
        for (const auto& vb : fm_->von_blks) {
          const int r0 = vb.r0, rm = vb.rm;
          alignas(32) float gpp_t[24][32], gpm_t[24][32], gmp_t[24][32], gmm_t[24][32];
          const float* pwpp = vb.wpp32.data();
          const float* pwpm = vb.wpm32.data();
          const float* pwmp = vb.wmp32.data();
          const float* pwmm = vb.wmm32.data();
          int rr = 0;
          for (; rr + 3 <= rm && (rm - rr != 4); rr += 3) {
            const int r = r0 + rr;
            alignas(32) float v0b[3][32], v1b[3][32], v2b[3][32], v3b[3][32];
            {
              __m256 a00 = _mm256_fmadd_ps(_mm256_set1_ps(fm_->on_bdiff[r + 0]), ie0, _mm256_set1_ps(mdl.on_bocc[r + 0]));
              __m256 a01 = _mm256_fmadd_ps(_mm256_set1_ps(fm_->on_bdiff[r + 0]), ie1, _mm256_set1_ps(mdl.on_bocc[r + 0]));
              __m256 a02 = _mm256_fmadd_ps(_mm256_set1_ps(fm_->on_bdiff[r + 0]), ie2, _mm256_set1_ps(mdl.on_bocc[r + 0]));
              __m256 a03 = _mm256_fmadd_ps(_mm256_set1_ps(fm_->on_bdiff[r + 0]), ie3, _mm256_set1_ps(mdl.on_bocc[r + 0]));
              __m256 a10 = _mm256_fmadd_ps(_mm256_set1_ps(fm_->on_bdiff[r + 1]), ie0, _mm256_set1_ps(mdl.on_bocc[r + 1]));
              __m256 a11 = _mm256_fmadd_ps(_mm256_set1_ps(fm_->on_bdiff[r + 1]), ie1, _mm256_set1_ps(mdl.on_bocc[r + 1]));
              __m256 a12 = _mm256_fmadd_ps(_mm256_set1_ps(fm_->on_bdiff[r + 1]), ie2, _mm256_set1_ps(mdl.on_bocc[r + 1]));
              __m256 a13 = _mm256_fmadd_ps(_mm256_set1_ps(fm_->on_bdiff[r + 1]), ie3, _mm256_set1_ps(mdl.on_bocc[r + 1]));
              __m256 a20 = _mm256_fmadd_ps(_mm256_set1_ps(fm_->on_bdiff[r + 2]), ie0, _mm256_set1_ps(mdl.on_bocc[r + 2]));
              __m256 a21 = _mm256_fmadd_ps(_mm256_set1_ps(fm_->on_bdiff[r + 2]), ie1, _mm256_set1_ps(mdl.on_bocc[r + 2]));
              __m256 a22 = _mm256_fmadd_ps(_mm256_set1_ps(fm_->on_bdiff[r + 2]), ie2, _mm256_set1_ps(mdl.on_bocc[r + 2]));
              __m256 a23 = _mm256_fmadd_ps(_mm256_set1_ps(fm_->on_bdiff[r + 2]), ie3, _mm256_set1_ps(mdl.on_bocc[r + 2]));
              for (int k = 0; k < P; ++k) {
                const float* qk = q_pp + size_t(k) * Np_ + c;
                const __m256 w0 = _mm256_broadcast_ss(pwpp + 0);
                const __m256 w1 = _mm256_broadcast_ss(pwpp + 1);
                const __m256 w2 = _mm256_broadcast_ss(pwpp + 2);
                pwpp += 3;
                __m256 x = _mm256_load_ps(qk + 0);  a00 = _mm256_fmadd_ps(w0, x, a00); a10 = _mm256_fmadd_ps(w1, x, a10); a20 = _mm256_fmadd_ps(w2, x, a20);
                x = _mm256_load_ps(qk + 8);  a01 = _mm256_fmadd_ps(w0, x, a01); a11 = _mm256_fmadd_ps(w1, x, a11); a21 = _mm256_fmadd_ps(w2, x, a21);
                x = _mm256_load_ps(qk + 16); a02 = _mm256_fmadd_ps(w0, x, a02); a12 = _mm256_fmadd_ps(w1, x, a12); a22 = _mm256_fmadd_ps(w2, x, a22);
                x = _mm256_load_ps(qk + 24); a03 = _mm256_fmadd_ps(w0, x, a03); a13 = _mm256_fmadd_ps(w1, x, a13); a23 = _mm256_fmadd_ps(w2, x, a23);
              }
              _mm256_store_ps(v0b[0], a00); _mm256_store_ps(v0b[0] + 8, a01); _mm256_store_ps(v0b[0] + 16, a02); _mm256_store_ps(v0b[0] + 24, a03);
              _mm256_store_ps(v0b[1], a10); _mm256_store_ps(v0b[1] + 8, a11); _mm256_store_ps(v0b[1] + 16, a12); _mm256_store_ps(v0b[1] + 24, a13);
              _mm256_store_ps(v0b[2], a20); _mm256_store_ps(v0b[2] + 8, a21); _mm256_store_ps(v0b[2] + 16, a22); _mm256_store_ps(v0b[2] + 24, a23);
            }
            {
              __m256 a00 = _mm256_mul_ps(_mm256_set1_ps(mdl.on_bsgn[r + 0]), sg0), a01 = _mm256_mul_ps(_mm256_set1_ps(mdl.on_bsgn[r + 0]), sg1);
              __m256 a02 = _mm256_mul_ps(_mm256_set1_ps(mdl.on_bsgn[r + 0]), sg2), a03 = _mm256_mul_ps(_mm256_set1_ps(mdl.on_bsgn[r + 0]), sg3);
              __m256 a10 = _mm256_mul_ps(_mm256_set1_ps(mdl.on_bsgn[r + 1]), sg0), a11 = _mm256_mul_ps(_mm256_set1_ps(mdl.on_bsgn[r + 1]), sg1);
              __m256 a12 = _mm256_mul_ps(_mm256_set1_ps(mdl.on_bsgn[r + 1]), sg2), a13 = _mm256_mul_ps(_mm256_set1_ps(mdl.on_bsgn[r + 1]), sg3);
              __m256 a20 = _mm256_mul_ps(_mm256_set1_ps(mdl.on_bsgn[r + 2]), sg0), a21 = _mm256_mul_ps(_mm256_set1_ps(mdl.on_bsgn[r + 2]), sg1);
              __m256 a22 = _mm256_mul_ps(_mm256_set1_ps(mdl.on_bsgn[r + 2]), sg2), a23 = _mm256_mul_ps(_mm256_set1_ps(mdl.on_bsgn[r + 2]), sg3);
              for (int k = 0; k < P; ++k) {
                const float* qk = q_pm + size_t(k) * Np_ + c;
                const __m256 w0 = _mm256_broadcast_ss(pwpm + 0);
                const __m256 w1 = _mm256_broadcast_ss(pwpm + 1);
                const __m256 w2 = _mm256_broadcast_ss(pwpm + 2);
                pwpm += 3;
                __m256 x = _mm256_load_ps(qk + 0);  a00 = _mm256_fmadd_ps(w0, x, a00); a10 = _mm256_fmadd_ps(w1, x, a10); a20 = _mm256_fmadd_ps(w2, x, a20);
                x = _mm256_load_ps(qk + 8);  a01 = _mm256_fmadd_ps(w0, x, a01); a11 = _mm256_fmadd_ps(w1, x, a11); a21 = _mm256_fmadd_ps(w2, x, a21);
                x = _mm256_load_ps(qk + 16); a02 = _mm256_fmadd_ps(w0, x, a02); a12 = _mm256_fmadd_ps(w1, x, a12); a22 = _mm256_fmadd_ps(w2, x, a22);
                x = _mm256_load_ps(qk + 24); a03 = _mm256_fmadd_ps(w0, x, a03); a13 = _mm256_fmadd_ps(w1, x, a13); a23 = _mm256_fmadd_ps(w2, x, a23);
              }
              _mm256_store_ps(v1b[0], a00); _mm256_store_ps(v1b[0] + 8, a01); _mm256_store_ps(v1b[0] + 16, a02); _mm256_store_ps(v1b[0] + 24, a03);
              _mm256_store_ps(v1b[1], a10); _mm256_store_ps(v1b[1] + 8, a11); _mm256_store_ps(v1b[1] + 16, a12); _mm256_store_ps(v1b[1] + 24, a13);
              _mm256_store_ps(v1b[2], a20); _mm256_store_ps(v1b[2] + 8, a21); _mm256_store_ps(v1b[2] + 16, a22); _mm256_store_ps(v1b[2] + 24, a23);
            }
            Tile3x4PackedAvx2(pwmp, 2 * P, q_mp, c, Np_, v2b); pwmp += size_t(3) * (2 * P);
            Tile3x4PackedAvx2(pwmm, 2 * P, q_mm, c, Np_, v3b); pwmm += size_t(3) * (2 * P);
            for (int j = 0; j < 3; ++j) {
              const __m256 al4 = _mm256_set1_ps(fm_->on_al4[r + j]);
              for (int vi = 0; vi < 32; vi += 8) {
                const __m256 v0 = _mm256_load_ps(v0b[j] + vi), v1 = _mm256_load_ps(v1b[j] + vi);
                const __m256 v2 = _mm256_load_ps(v2b[j] + vi), v3 = _mm256_load_ps(v3b[j] + vi);
                const __m256 s01 = _mm256_add_ps(v0, v1), d01 = _mm256_sub_ps(v0, v1);
                const __m256 s23 = _mm256_add_ps(v2, v3), d23 = _mm256_sub_ps(v2, v3);
                __m256 g0, g1, g2, g3;
                TanhPairScaledHorner256(_mm256_add_ps(s01, s23), _mm256_sub_ps(s01, s23), al4, g0, g1);
                TanhPairScaledHorner256(_mm256_add_ps(d01, d23), _mm256_sub_ps(d01, d23), al4, g2, g3);
                const __m256 g0p1 = _mm256_add_ps(g0, g1), g0m1 = _mm256_sub_ps(g0, g1);
                const __m256 g2p3 = _mm256_add_ps(g2, g3), g2m3 = _mm256_sub_ps(g2, g3);
                _mm256_store_ps(gpp_t[rr + j] + vi, _mm256_add_ps(g0p1, g2p3));
                _mm256_store_ps(gpm_t[rr + j] + vi, _mm256_sub_ps(g0p1, g2p3));
                _mm256_store_ps(gmp_t[rr + j] + vi, _mm256_add_ps(g0m1, g2m3));
                _mm256_store_ps(gmm_t[rr + j] + vi, _mm256_sub_ps(g0m1, g2m3));
              }
            }
          }
          for (; rr < rm; ++rr) {
            const int r = r0 + rr;
            const __m256 al4 = _mm256_set1_ps(fm_->on_al4[r]);
            for (int vi = 0; vi < 32; vi += 8) {
              const __m256 ie = _mm256_load_ps(is_emp_ + c + vi), sg = _mm256_load_ps(sgn_t_ + c + vi);
              __m256 v0 = _mm256_fmadd_ps(_mm256_set1_ps(fm_->on_bdiff[r]), ie, _mm256_set1_ps(mdl.on_bocc[r]));
              __m256 v1 = _mm256_mul_ps(_mm256_set1_ps(mdl.on_bsgn[r]), sg);
              __m256 v2 = _mm256_setzero_ps(), v3 = v2;
              for (int k = 0; k < P; ++k) {
                v0 = _mm256_fmadd_ps(_mm256_broadcast_ss(Wpp + size_t(r) * P + k), _mm256_load_ps(q_pp + size_t(k) * Np_ + c + vi), v0);
                v1 = _mm256_fmadd_ps(_mm256_broadcast_ss(Wpm + size_t(r) * P + k), _mm256_load_ps(q_pm + size_t(k) * Np_ + c + vi), v1);
              }
              for (int k = 0; k < 2 * P; ++k) {
                v2 = _mm256_fmadd_ps(_mm256_broadcast_ss(Wmp + size_t(r) * (2 * P) + k), _mm256_load_ps(q_mp + size_t(k) * Np_ + c + vi), v2);
                v3 = _mm256_fmadd_ps(_mm256_broadcast_ss(Wmm + size_t(r) * (2 * P) + k), _mm256_load_ps(q_mm + size_t(k) * Np_ + c + vi), v3);
              }
              const __m256 s01 = _mm256_add_ps(v0, v1), d01 = _mm256_sub_ps(v0, v1);
              const __m256 s23 = _mm256_add_ps(v2, v3), d23 = _mm256_sub_ps(v2, v3);
              __m256 g0, g1, g2, g3;
              TanhPairScaledHorner256(_mm256_add_ps(s01, s23), _mm256_sub_ps(s01, s23), al4, g0, g1);
              TanhPairScaledHorner256(_mm256_add_ps(d01, d23), _mm256_sub_ps(d01, d23), al4, g2, g3);
              const __m256 g0p1 = _mm256_add_ps(g0, g1), g0m1 = _mm256_sub_ps(g0, g1);
              const __m256 g2p3 = _mm256_add_ps(g2, g3), g2m3 = _mm256_sub_ps(g2, g3);
              _mm256_store_ps(gpp_t[rr] + vi, _mm256_add_ps(g0p1, g2p3));
              _mm256_store_ps(gpm_t[rr] + vi, _mm256_sub_ps(g0p1, g2p3));
              _mm256_store_ps(gmp_t[rr] + vi, _mm256_add_ps(g0m1, g2m3));
              _mm256_store_ps(gmm_t[rr] + vi, _mm256_sub_ps(g0m1, g2m3));
            }
          }
          AccumTile32PackedAvx2(vb.wppT32.data(), P,     rm, gpp_t, c, Np_, bf_pp);
          AccumTile32PackedAvx2(vb.wpmT32.data(), P,     rm, gpm_t, c, Np_, bf_pm);
          AccumTile32PackedAvx2(vb.wmpT32.data(), 2 * P, rm, gmp_t, c, Np_, bf_mp);
          AccumTile32PackedAvx2(vb.wmmT32.data(), 2 * P, rm, gmm_t, c, Np_, bf_mm);
        }
      }
      for (; c + 24 <= Nw_; c += 24) {
        const __m256 ie0 = _mm256_load_ps(is_emp_ + c), ie1 = _mm256_load_ps(is_emp_ + c + 8), ie2 = _mm256_load_ps(is_emp_ + c + 16);
        const __m256 sg0 = _mm256_load_ps(sgn_t_ + c),  sg1 = _mm256_load_ps(sgn_t_ + c + 8),  sg2 = _mm256_load_ps(sgn_t_ + c + 16);
        for (int r0 = 0; r0 < M_; r0 += 32) {
          const int rm = std::min(32, M_ - r0);
          alignas(32) float gpp_t[32][24], gpm_t[32][24], gmp_t[32][24], gmm_t[32][24];
          int rr = 0;
          for (; rr + 4 <= rm; rr += 4) {
            const int r = r0 + rr;
            alignas(32) float v0b[4][24], v1b[4][24], v2b[4][24], v3b[4][24];
            // v0 = Wpp[r..r+3, 0..P-1] @ q_pp + bocc + bdiff * is_emp
            {
              __m256 a00 = _mm256_fmadd_ps(_mm256_set1_ps(fm_->on_bdiff[r + 0]), ie0, _mm256_set1_ps(mdl.on_bocc[r + 0]));
              __m256 a01 = _mm256_fmadd_ps(_mm256_set1_ps(fm_->on_bdiff[r + 0]), ie1, _mm256_set1_ps(mdl.on_bocc[r + 0]));
              __m256 a02 = _mm256_fmadd_ps(_mm256_set1_ps(fm_->on_bdiff[r + 0]), ie2, _mm256_set1_ps(mdl.on_bocc[r + 0]));
              __m256 a10 = _mm256_fmadd_ps(_mm256_set1_ps(fm_->on_bdiff[r + 1]), ie0, _mm256_set1_ps(mdl.on_bocc[r + 1]));
              __m256 a11 = _mm256_fmadd_ps(_mm256_set1_ps(fm_->on_bdiff[r + 1]), ie1, _mm256_set1_ps(mdl.on_bocc[r + 1]));
              __m256 a12 = _mm256_fmadd_ps(_mm256_set1_ps(fm_->on_bdiff[r + 1]), ie2, _mm256_set1_ps(mdl.on_bocc[r + 1]));
              __m256 a20 = _mm256_fmadd_ps(_mm256_set1_ps(fm_->on_bdiff[r + 2]), ie0, _mm256_set1_ps(mdl.on_bocc[r + 2]));
              __m256 a21 = _mm256_fmadd_ps(_mm256_set1_ps(fm_->on_bdiff[r + 2]), ie1, _mm256_set1_ps(mdl.on_bocc[r + 2]));
              __m256 a22 = _mm256_fmadd_ps(_mm256_set1_ps(fm_->on_bdiff[r + 2]), ie2, _mm256_set1_ps(mdl.on_bocc[r + 2]));
              __m256 a30 = _mm256_fmadd_ps(_mm256_set1_ps(fm_->on_bdiff[r + 3]), ie0, _mm256_set1_ps(mdl.on_bocc[r + 3]));
              __m256 a31 = _mm256_fmadd_ps(_mm256_set1_ps(fm_->on_bdiff[r + 3]), ie1, _mm256_set1_ps(mdl.on_bocc[r + 3]));
              __m256 a32 = _mm256_fmadd_ps(_mm256_set1_ps(fm_->on_bdiff[r + 3]), ie2, _mm256_set1_ps(mdl.on_bocc[r + 3]));
              for (int k = 0; k < P; ++k) {
                const float* qk = q_pp + size_t(k) * Np_ + c;
                const __m256 x0 = _mm256_load_ps(qk), x1 = _mm256_load_ps(qk + 8), x2 = _mm256_load_ps(qk + 16);
                __m256 w = _mm256_broadcast_ss(Wpp + size_t(r + 0) * P + k);
                a00 = _mm256_fmadd_ps(w, x0, a00); a01 = _mm256_fmadd_ps(w, x1, a01); a02 = _mm256_fmadd_ps(w, x2, a02);
                w = _mm256_broadcast_ss(Wpp + size_t(r + 1) * P + k);
                a10 = _mm256_fmadd_ps(w, x0, a10); a11 = _mm256_fmadd_ps(w, x1, a11); a12 = _mm256_fmadd_ps(w, x2, a12);
                w = _mm256_broadcast_ss(Wpp + size_t(r + 2) * P + k);
                a20 = _mm256_fmadd_ps(w, x0, a20); a21 = _mm256_fmadd_ps(w, x1, a21); a22 = _mm256_fmadd_ps(w, x2, a22);
                w = _mm256_broadcast_ss(Wpp + size_t(r + 3) * P + k);
                a30 = _mm256_fmadd_ps(w, x0, a30); a31 = _mm256_fmadd_ps(w, x1, a31); a32 = _mm256_fmadd_ps(w, x2, a32);
              }
              _mm256_store_ps(v0b[0], a00); _mm256_store_ps(v0b[0] + 8, a01); _mm256_store_ps(v0b[0] + 16, a02);
              _mm256_store_ps(v0b[1], a10); _mm256_store_ps(v0b[1] + 8, a11); _mm256_store_ps(v0b[1] + 16, a12);
              _mm256_store_ps(v0b[2], a20); _mm256_store_ps(v0b[2] + 8, a21); _mm256_store_ps(v0b[2] + 16, a22);
              _mm256_store_ps(v0b[3], a30); _mm256_store_ps(v0b[3] + 8, a31); _mm256_store_ps(v0b[3] + 16, a32);
            }
            // v1 = Wpm[r..r+3, 0..P-1] @ q_pm + bsgn * sgn_t
            {
              __m256 a00 = _mm256_mul_ps(_mm256_set1_ps(mdl.on_bsgn[r + 0]), sg0);
              __m256 a01 = _mm256_mul_ps(_mm256_set1_ps(mdl.on_bsgn[r + 0]), sg1);
              __m256 a02 = _mm256_mul_ps(_mm256_set1_ps(mdl.on_bsgn[r + 0]), sg2);
              __m256 a10 = _mm256_mul_ps(_mm256_set1_ps(mdl.on_bsgn[r + 1]), sg0);
              __m256 a11 = _mm256_mul_ps(_mm256_set1_ps(mdl.on_bsgn[r + 1]), sg1);
              __m256 a12 = _mm256_mul_ps(_mm256_set1_ps(mdl.on_bsgn[r + 1]), sg2);
              __m256 a20 = _mm256_mul_ps(_mm256_set1_ps(mdl.on_bsgn[r + 2]), sg0);
              __m256 a21 = _mm256_mul_ps(_mm256_set1_ps(mdl.on_bsgn[r + 2]), sg1);
              __m256 a22 = _mm256_mul_ps(_mm256_set1_ps(mdl.on_bsgn[r + 2]), sg2);
              __m256 a30 = _mm256_mul_ps(_mm256_set1_ps(mdl.on_bsgn[r + 3]), sg0);
              __m256 a31 = _mm256_mul_ps(_mm256_set1_ps(mdl.on_bsgn[r + 3]), sg1);
              __m256 a32 = _mm256_mul_ps(_mm256_set1_ps(mdl.on_bsgn[r + 3]), sg2);
              for (int k = 0; k < P; ++k) {
                const float* qk = q_pm + size_t(k) * Np_ + c;
                const __m256 x0 = _mm256_load_ps(qk), x1 = _mm256_load_ps(qk + 8), x2 = _mm256_load_ps(qk + 16);
                __m256 w = _mm256_broadcast_ss(Wpm + size_t(r + 0) * P + k);
                a00 = _mm256_fmadd_ps(w, x0, a00); a01 = _mm256_fmadd_ps(w, x1, a01); a02 = _mm256_fmadd_ps(w, x2, a02);
                w = _mm256_broadcast_ss(Wpm + size_t(r + 1) * P + k);
                a10 = _mm256_fmadd_ps(w, x0, a10); a11 = _mm256_fmadd_ps(w, x1, a11); a12 = _mm256_fmadd_ps(w, x2, a12);
                w = _mm256_broadcast_ss(Wpm + size_t(r + 2) * P + k);
                a20 = _mm256_fmadd_ps(w, x0, a20); a21 = _mm256_fmadd_ps(w, x1, a21); a22 = _mm256_fmadd_ps(w, x2, a22);
                w = _mm256_broadcast_ss(Wpm + size_t(r + 3) * P + k);
                a30 = _mm256_fmadd_ps(w, x0, a30); a31 = _mm256_fmadd_ps(w, x1, a31); a32 = _mm256_fmadd_ps(w, x2, a32);
              }
              _mm256_store_ps(v1b[0], a00); _mm256_store_ps(v1b[0] + 8, a01); _mm256_store_ps(v1b[0] + 16, a02);
              _mm256_store_ps(v1b[1], a10); _mm256_store_ps(v1b[1] + 8, a11); _mm256_store_ps(v1b[1] + 16, a12);
              _mm256_store_ps(v1b[2], a20); _mm256_store_ps(v1b[2] + 8, a21); _mm256_store_ps(v1b[2] + 16, a22);
              _mm256_store_ps(v1b[3], a30); _mm256_store_ps(v1b[3] + 8, a31); _mm256_store_ps(v1b[3] + 16, a32);
            }
            // v2 = Wmp[r..r+3, 0..2P-1] @ q_mp
            {
              __m256 a00 = _mm256_setzero_ps(), a01 = a00, a02 = a00;
              __m256 a10 = a00, a11 = a00, a12 = a00;
              __m256 a20 = a00, a21 = a00, a22 = a00;
              __m256 a30 = a00, a31 = a00, a32 = a00;
              for (int k = 0; k < 2 * P; ++k) {
                const float* qk = q_mp + size_t(k) * Np_ + c;
                const __m256 x0 = _mm256_load_ps(qk), x1 = _mm256_load_ps(qk + 8), x2 = _mm256_load_ps(qk + 16);
                __m256 w = _mm256_broadcast_ss(Wmp + size_t(r + 0) * (2 * P) + k);
                a00 = _mm256_fmadd_ps(w, x0, a00); a01 = _mm256_fmadd_ps(w, x1, a01); a02 = _mm256_fmadd_ps(w, x2, a02);
                w = _mm256_broadcast_ss(Wmp + size_t(r + 1) * (2 * P) + k);
                a10 = _mm256_fmadd_ps(w, x0, a10); a11 = _mm256_fmadd_ps(w, x1, a11); a12 = _mm256_fmadd_ps(w, x2, a12);
                w = _mm256_broadcast_ss(Wmp + size_t(r + 2) * (2 * P) + k);
                a20 = _mm256_fmadd_ps(w, x0, a20); a21 = _mm256_fmadd_ps(w, x1, a21); a22 = _mm256_fmadd_ps(w, x2, a22);
                w = _mm256_broadcast_ss(Wmp + size_t(r + 3) * (2 * P) + k);
                a30 = _mm256_fmadd_ps(w, x0, a30); a31 = _mm256_fmadd_ps(w, x1, a31); a32 = _mm256_fmadd_ps(w, x2, a32);
              }
              _mm256_store_ps(v2b[0], a00); _mm256_store_ps(v2b[0] + 8, a01); _mm256_store_ps(v2b[0] + 16, a02);
              _mm256_store_ps(v2b[1], a10); _mm256_store_ps(v2b[1] + 8, a11); _mm256_store_ps(v2b[1] + 16, a12);
              _mm256_store_ps(v2b[2], a20); _mm256_store_ps(v2b[2] + 8, a21); _mm256_store_ps(v2b[2] + 16, a22);
              _mm256_store_ps(v2b[3], a30); _mm256_store_ps(v2b[3] + 8, a31); _mm256_store_ps(v2b[3] + 16, a32);
            }
            // v3 = Wmm[r..r+3, 0..2P-1] @ q_mm
            {
              __m256 a00 = _mm256_setzero_ps(), a01 = a00, a02 = a00;
              __m256 a10 = a00, a11 = a00, a12 = a00;
              __m256 a20 = a00, a21 = a00, a22 = a00;
              __m256 a30 = a00, a31 = a00, a32 = a00;
              for (int k = 0; k < 2 * P; ++k) {
                const float* qk = q_mm + size_t(k) * Np_ + c;
                const __m256 x0 = _mm256_load_ps(qk), x1 = _mm256_load_ps(qk + 8), x2 = _mm256_load_ps(qk + 16);
                __m256 w = _mm256_broadcast_ss(Wmm + size_t(r + 0) * (2 * P) + k);
                a00 = _mm256_fmadd_ps(w, x0, a00); a01 = _mm256_fmadd_ps(w, x1, a01); a02 = _mm256_fmadd_ps(w, x2, a02);
                w = _mm256_broadcast_ss(Wmm + size_t(r + 1) * (2 * P) + k);
                a10 = _mm256_fmadd_ps(w, x0, a10); a11 = _mm256_fmadd_ps(w, x1, a11); a12 = _mm256_fmadd_ps(w, x2, a12);
                w = _mm256_broadcast_ss(Wmm + size_t(r + 2) * (2 * P) + k);
                a20 = _mm256_fmadd_ps(w, x0, a20); a21 = _mm256_fmadd_ps(w, x1, a21); a22 = _mm256_fmadd_ps(w, x2, a22);
                w = _mm256_broadcast_ss(Wmm + size_t(r + 3) * (2 * P) + k);
                a30 = _mm256_fmadd_ps(w, x0, a30); a31 = _mm256_fmadd_ps(w, x1, a31); a32 = _mm256_fmadd_ps(w, x2, a32);
              }
              _mm256_store_ps(v3b[0], a00); _mm256_store_ps(v3b[0] + 8, a01); _mm256_store_ps(v3b[0] + 16, a02);
              _mm256_store_ps(v3b[1], a10); _mm256_store_ps(v3b[1] + 8, a11); _mm256_store_ps(v3b[1] + 16, a12);
              _mm256_store_ps(v3b[2], a20); _mm256_store_ps(v3b[2] + 8, a21); _mm256_store_ps(v3b[2] + 16, a22);
              _mm256_store_ps(v3b[3], a30); _mm256_store_ps(v3b[3] + 8, a31); _mm256_store_ps(v3b[3] + 16, a32);
            }
            for (int j = 0; j < 4; ++j) {
              const __m256 al4 = _mm256_set1_ps(fm_->on_al4[r + j]);
              for (int vi = 0; vi < 24; vi += 8) {
                const __m256 v0 = _mm256_load_ps(v0b[j] + vi), v1 = _mm256_load_ps(v1b[j] + vi);
                const __m256 v2 = _mm256_load_ps(v2b[j] + vi), v3 = _mm256_load_ps(v3b[j] + vi);
                const __m256 s01 = _mm256_add_ps(v0, v1), d01 = _mm256_sub_ps(v0, v1);
                const __m256 s23 = _mm256_add_ps(v2, v3), d23 = _mm256_sub_ps(v2, v3);
                const __m256 g0 = TanhScaledHorner256(_mm256_add_ps(s01, s23), al4);
                const __m256 g1 = TanhScaledHorner256(_mm256_sub_ps(s01, s23), al4);
                const __m256 g2 = TanhScaledHorner256(_mm256_add_ps(d01, d23), al4);
                const __m256 g3 = TanhScaledHorner256(_mm256_sub_ps(d01, d23), al4);
                const __m256 g0p1 = _mm256_add_ps(g0, g1), g0m1 = _mm256_sub_ps(g0, g1);
                const __m256 g2p3 = _mm256_add_ps(g2, g3), g2m3 = _mm256_sub_ps(g2, g3);
                _mm256_store_ps(gpp_t[rr + j] + vi, _mm256_add_ps(g0p1, g2p3));
                _mm256_store_ps(gpm_t[rr + j] + vi, _mm256_sub_ps(g0p1, g2p3));
                _mm256_store_ps(gmp_t[rr + j] + vi, _mm256_add_ps(g0m1, g2m3));
                _mm256_store_ps(gmm_t[rr + j] + vi, _mm256_sub_ps(g0m1, g2m3));
              }
            }
          }
          for (; rr < rm; ++rr) {
            const int r = r0 + rr;
            const __m256 al4 = _mm256_set1_ps(fm_->on_al4[r]);
            for (int vi = 0; vi < 24; vi += 8) {
              const __m256 ie = _mm256_load_ps(is_emp_ + c + vi), sg = _mm256_load_ps(sgn_t_ + c + vi);
              __m256 v0 = _mm256_fmadd_ps(_mm256_set1_ps(fm_->on_bdiff[r]), ie, _mm256_set1_ps(mdl.on_bocc[r]));
              __m256 v1 = _mm256_mul_ps(_mm256_set1_ps(mdl.on_bsgn[r]), sg);
              __m256 v2 = _mm256_setzero_ps(), v3 = v2;
              for (int k = 0; k < P; ++k) {
                v0 = _mm256_fmadd_ps(_mm256_broadcast_ss(Wpp + size_t(r) * P + k), _mm256_load_ps(q_pp + size_t(k) * Np_ + c + vi), v0);
                v1 = _mm256_fmadd_ps(_mm256_broadcast_ss(Wpm + size_t(r) * P + k), _mm256_load_ps(q_pm + size_t(k) * Np_ + c + vi), v1);
              }
              for (int k = 0; k < 2 * P; ++k) {
                v2 = _mm256_fmadd_ps(_mm256_broadcast_ss(Wmp + size_t(r) * (2 * P) + k), _mm256_load_ps(q_mp + size_t(k) * Np_ + c + vi), v2);
                v3 = _mm256_fmadd_ps(_mm256_broadcast_ss(Wmm + size_t(r) * (2 * P) + k), _mm256_load_ps(q_mm + size_t(k) * Np_ + c + vi), v3);
              }
              const __m256 s01 = _mm256_add_ps(v0, v1), d01 = _mm256_sub_ps(v0, v1);
              const __m256 s23 = _mm256_add_ps(v2, v3), d23 = _mm256_sub_ps(v2, v3);
              const __m256 g0 = TanhScaledHorner256(_mm256_add_ps(s01, s23), al4);
              const __m256 g1 = TanhScaledHorner256(_mm256_sub_ps(s01, s23), al4);
              const __m256 g2 = TanhScaledHorner256(_mm256_add_ps(d01, d23), al4);
              const __m256 g3 = TanhScaledHorner256(_mm256_sub_ps(d01, d23), al4);
              const __m256 g0p1 = _mm256_add_ps(g0, g1), g0m1 = _mm256_sub_ps(g0, g1);
              const __m256 g2p3 = _mm256_add_ps(g2, g3), g2m3 = _mm256_sub_ps(g2, g3);
              _mm256_store_ps(gpp_t[rr] + vi, _mm256_add_ps(g0p1, g2p3));
              _mm256_store_ps(gpm_t[rr] + vi, _mm256_sub_ps(g0p1, g2p3));
              _mm256_store_ps(gmp_t[rr] + vi, _mm256_add_ps(g0m1, g2m3));
              _mm256_store_ps(gmm_t[rr] + vi, _mm256_sub_ps(g0m1, g2m3));
            }
          }
          // Backward 4x3 + 2x3 + 1x3 accumulation straight into bf_{pp,pm,mp,mm} while g*_t is L1d-hot!
          auto bwd4 = [&](const float* WT, int out_n, const float gt[32][24], float* bf) {
            int o = 0;
            for (; o + 4 <= out_n; o += 4) {
              const float* w0 = WT + size_t(o + 0) * M_ + r0;
              const float* w1 = WT + size_t(o + 1) * M_ + r0;
              const float* w2 = WT + size_t(o + 2) * M_ + r0;
              const float* w3 = WT + size_t(o + 3) * M_ + r0;
              float* y0 = bf + size_t(o + 0) * Np_ + c;
              float* y1 = bf + size_t(o + 1) * Np_ + c;
              float* y2 = bf + size_t(o + 2) * Np_ + c;
              float* y3 = bf + size_t(o + 3) * Np_ + c;
              __m256 a00 = _mm256_load_ps(y0), a01 = _mm256_load_ps(y0 + 8), a02 = _mm256_load_ps(y0 + 16);
              __m256 a10 = _mm256_load_ps(y1), a11 = _mm256_load_ps(y1 + 8), a12 = _mm256_load_ps(y1 + 16);
              __m256 a20 = _mm256_load_ps(y2), a21 = _mm256_load_ps(y2 + 8), a22 = _mm256_load_ps(y2 + 16);
              __m256 a30 = _mm256_load_ps(y3), a31 = _mm256_load_ps(y3 + 8), a32 = _mm256_load_ps(y3 + 16);
              for (int k = 0; k < rm; ++k) {
                const __m256 x0 = _mm256_load_ps(gt[k]), x1 = _mm256_load_ps(gt[k] + 8), x2 = _mm256_load_ps(gt[k] + 16);
                __m256 v = _mm256_broadcast_ss(w0 + k);
                a00 = _mm256_fmadd_ps(v, x0, a00); a01 = _mm256_fmadd_ps(v, x1, a01); a02 = _mm256_fmadd_ps(v, x2, a02);
                v = _mm256_broadcast_ss(w1 + k);
                a10 = _mm256_fmadd_ps(v, x0, a10); a11 = _mm256_fmadd_ps(v, x1, a11); a12 = _mm256_fmadd_ps(v, x2, a12);
                v = _mm256_broadcast_ss(w2 + k);
                a20 = _mm256_fmadd_ps(v, x0, a20); a21 = _mm256_fmadd_ps(v, x1, a21); a22 = _mm256_fmadd_ps(v, x2, a22);
                v = _mm256_broadcast_ss(w3 + k);
                a30 = _mm256_fmadd_ps(v, x0, a30); a31 = _mm256_fmadd_ps(v, x1, a31); a32 = _mm256_fmadd_ps(v, x2, a32);
              }
              _mm256_store_ps(y0, a00); _mm256_store_ps(y0 + 8, a01); _mm256_store_ps(y0 + 16, a02);
              _mm256_store_ps(y1, a10); _mm256_store_ps(y1 + 8, a11); _mm256_store_ps(y1 + 16, a12);
              _mm256_store_ps(y2, a20); _mm256_store_ps(y2 + 8, a21); _mm256_store_ps(y2 + 16, a22);
              _mm256_store_ps(y3, a30); _mm256_store_ps(y3 + 8, a31); _mm256_store_ps(y3 + 16, a32);
            }
            for (; o + 2 <= out_n; o += 2) {
              const float* w0 = WT + size_t(o + 0) * M_ + r0;
              const float* w1 = WT + size_t(o + 1) * M_ + r0;
              float* y0 = bf + size_t(o + 0) * Np_ + c;
              float* y1 = bf + size_t(o + 1) * Np_ + c;
              __m256 a00 = _mm256_load_ps(y0), a01 = _mm256_load_ps(y0 + 8), a02 = _mm256_load_ps(y0 + 16);
              __m256 a10 = _mm256_load_ps(y1), a11 = _mm256_load_ps(y1 + 8), a12 = _mm256_load_ps(y1 + 16);
              for (int k = 0; k < rm; ++k) {
                const __m256 x0 = _mm256_load_ps(gt[k]), x1 = _mm256_load_ps(gt[k] + 8), x2 = _mm256_load_ps(gt[k] + 16);
                __m256 v = _mm256_broadcast_ss(w0 + k);
                a00 = _mm256_fmadd_ps(v, x0, a00); a01 = _mm256_fmadd_ps(v, x1, a01); a02 = _mm256_fmadd_ps(v, x2, a02);
                v = _mm256_broadcast_ss(w1 + k);
                a10 = _mm256_fmadd_ps(v, x0, a10); a11 = _mm256_fmadd_ps(v, x1, a11); a12 = _mm256_fmadd_ps(v, x2, a12);
              }
              _mm256_store_ps(y0, a00); _mm256_store_ps(y0 + 8, a01); _mm256_store_ps(y0 + 16, a02);
              _mm256_store_ps(y1, a10); _mm256_store_ps(y1 + 8, a11); _mm256_store_ps(y1 + 16, a12);
            }
            for (; o < out_n; ++o) {
              const float* w0 = WT + size_t(o) * M_ + r0;
              float* y0 = bf + size_t(o) * Np_ + c;
              __m256 a00 = _mm256_load_ps(y0), a01 = _mm256_load_ps(y0 + 8), a02 = _mm256_load_ps(y0 + 16);
              for (int k = 0; k < rm; ++k) {
                const __m256 v = _mm256_broadcast_ss(w0 + k);
                a00 = _mm256_fmadd_ps(v, _mm256_load_ps(gt[k]), a00);
                a01 = _mm256_fmadd_ps(v, _mm256_load_ps(gt[k] + 8), a01);
                a02 = _mm256_fmadd_ps(v, _mm256_load_ps(gt[k] + 16), a02);
              }
              _mm256_store_ps(y0, a00); _mm256_store_ps(y0 + 8, a01); _mm256_store_ps(y0 + 16, a02);
            }
          };
          bwd4(WppT, P,     gpp_t, bf_pp);
          bwd4(WpmT, P,     gpm_t, bf_pm);
          bwd4(WmpT, 2 * P, gmp_t, bf_mp);
          bwd4(WmmT, 2 * P, gmm_t, bf_mm);
        }
      }
      for (; c < Nw_; c += 8) {
        const __m256 ie = _mm256_load_ps(is_emp_ + c), sg = _mm256_load_ps(sgn_t_ + c);
        for (int r0 = 0; r0 < M_; r0 += 32) {
          const int rm = std::min(32, M_ - r0);
          alignas(32) float gpp_t[32][8], gpm_t[32][8], gmp_t[32][8], gmm_t[32][8];
          for (int rr = 0; rr < rm; ++rr) {
            const int r = r0 + rr;
            __m256 v0 = _mm256_fmadd_ps(_mm256_set1_ps(fm_->on_bdiff[r]), ie, _mm256_set1_ps(mdl.on_bocc[r]));
            __m256 v1 = _mm256_mul_ps(_mm256_set1_ps(mdl.on_bsgn[r]), sg);
            __m256 v2 = _mm256_setzero_ps(), v3 = v2;
            for (int k = 0; k < P; ++k) {
              v0 = _mm256_fmadd_ps(_mm256_broadcast_ss(Wpp + size_t(r) * P + k), _mm256_load_ps(q_pp + size_t(k) * Np_ + c), v0);
              v1 = _mm256_fmadd_ps(_mm256_broadcast_ss(Wpm + size_t(r) * P + k), _mm256_load_ps(q_pm + size_t(k) * Np_ + c), v1);
            }
            for (int k = 0; k < 2 * P; ++k) {
              v2 = _mm256_fmadd_ps(_mm256_broadcast_ss(Wmp + size_t(r) * (2 * P) + k), _mm256_load_ps(q_mp + size_t(k) * Np_ + c), v2);
              v3 = _mm256_fmadd_ps(_mm256_broadcast_ss(Wmm + size_t(r) * (2 * P) + k), _mm256_load_ps(q_mm + size_t(k) * Np_ + c), v3);
            }
            const __m256 al4 = _mm256_set1_ps(fm_->on_al4[r]);
            const __m256 s01 = _mm256_add_ps(v0, v1), d01 = _mm256_sub_ps(v0, v1);
            const __m256 s23 = _mm256_add_ps(v2, v3), d23 = _mm256_sub_ps(v2, v3);
            const __m256 g0 = TanhScaledHorner256(_mm256_add_ps(s01, s23), al4);
            const __m256 g1 = TanhScaledHorner256(_mm256_sub_ps(s01, s23), al4);
            const __m256 g2 = TanhScaledHorner256(_mm256_add_ps(d01, d23), al4);
            const __m256 g3 = TanhScaledHorner256(_mm256_sub_ps(d01, d23), al4);
            const __m256 g0p1 = _mm256_add_ps(g0, g1), g0m1 = _mm256_sub_ps(g0, g1);
            const __m256 g2p3 = _mm256_add_ps(g2, g3), g2m3 = _mm256_sub_ps(g2, g3);
            _mm256_store_ps(gpp_t[rr], _mm256_add_ps(g0p1, g2p3));
            _mm256_store_ps(gpm_t[rr], _mm256_sub_ps(g0p1, g2p3));
            _mm256_store_ps(gmp_t[rr], _mm256_add_ps(g0m1, g2m3));
            _mm256_store_ps(gmm_t[rr], _mm256_sub_ps(g0m1, g2m3));
          }
          auto bwd1 = [&](const float* WT, int out_n, const float gt[32][8], float* bf) {
            int o = 0;
            for (; o + 4 <= out_n; o += 4) {
              const float* w0 = WT + size_t(o + 0) * M_ + r0;
              const float* w1 = WT + size_t(o + 1) * M_ + r0;
              const float* w2 = WT + size_t(o + 2) * M_ + r0;
              const float* w3 = WT + size_t(o + 3) * M_ + r0;
              __m256 a0 = _mm256_load_ps(bf + size_t(o + 0) * Np_ + c);
              __m256 a1 = _mm256_load_ps(bf + size_t(o + 1) * Np_ + c);
              __m256 a2 = _mm256_load_ps(bf + size_t(o + 2) * Np_ + c);
              __m256 a3 = _mm256_load_ps(bf + size_t(o + 3) * Np_ + c);
              for (int k = 0; k < rm; ++k) {
                const __m256 x = _mm256_load_ps(gt[k]);
                a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(w0 + k), x, a0);
                a1 = _mm256_fmadd_ps(_mm256_broadcast_ss(w1 + k), x, a1);
                a2 = _mm256_fmadd_ps(_mm256_broadcast_ss(w2 + k), x, a2);
                a3 = _mm256_fmadd_ps(_mm256_broadcast_ss(w3 + k), x, a3);
              }
              _mm256_store_ps(bf + size_t(o + 0) * Np_ + c, a0);
              _mm256_store_ps(bf + size_t(o + 1) * Np_ + c, a1);
              _mm256_store_ps(bf + size_t(o + 2) * Np_ + c, a2);
              _mm256_store_ps(bf + size_t(o + 3) * Np_ + c, a3);
            }
            for (; o + 2 <= out_n; o += 2) {
              const float* w0 = WT + size_t(o + 0) * M_ + r0;
              const float* w1 = WT + size_t(o + 1) * M_ + r0;
              __m256 a0 = _mm256_load_ps(bf + size_t(o + 0) * Np_ + c);
              __m256 a1 = _mm256_load_ps(bf + size_t(o + 1) * Np_ + c);
              for (int k = 0; k < rm; ++k) {
                const __m256 x = _mm256_load_ps(gt[k]);
                a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(w0 + k), x, a0);
                a1 = _mm256_fmadd_ps(_mm256_broadcast_ss(w1 + k), x, a1);
              }
              _mm256_store_ps(bf + size_t(o + 0) * Np_ + c, a0);
              _mm256_store_ps(bf + size_t(o + 1) * Np_ + c, a1);
            }
            for (; o < out_n; ++o) {
              const float* w0 = WT + size_t(o) * M_ + r0;
              __m256 a0 = _mm256_load_ps(bf + size_t(o) * Np_ + c);
              for (int k = 0; k < rm; ++k) a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(w0 + k), _mm256_load_ps(gt[k]), a0);
              _mm256_store_ps(bf + size_t(o) * Np_ + c, a0);
            }
          };
          bwd1(WppT, P,     gpp_t, bf_pp);
          bwd1(WpmT, P,     gpm_t, bf_pm);
          bwd1(WmpT, 2 * P, gmp_t, bf_mp);
          bwd1(WmmT, 2 * P, gmm_t, bf_mm);
        }
      }
    };

    const float dt = mdl.cfg.dt;
    const __m256 v1 = _mm256_set1_ps(1.0f), v05 = _mm256_set1_ps(0.5f), v025 = _mm256_set1_ps(0.25f);
    auto cayley_spin = [&](__m256 sx, __m256 sy, __m256 sz, __m256 bx, __m256 by, __m256 bz,
                           __m256 wa, __m256 ga, __m256& nx, __m256& ny, __m256& nz) {
      const __m256 cx = _mm256_fmsub_ps(sy, bz, _mm256_mul_ps(sz, by));
      const __m256 cy = _mm256_fmsub_ps(sz, bx, _mm256_mul_ps(sx, bz));
      const __m256 cz = _mm256_fmsub_ps(sx, by, _mm256_mul_ps(sy, bx));
      const __m256 ox = _mm256_fmadd_ps(wa, bx, _mm256_mul_ps(ga, cx));
      const __m256 oy = _mm256_fmadd_ps(wa, by, _mm256_mul_ps(ga, cy));
      const __m256 oz = _mm256_fmadd_ps(wa, bz, _mm256_mul_ps(ga, cz));
      const __m256 q  = _mm256_mul_ps(v025, _mm256_fmadd_ps(ox, ox, _mm256_fmadd_ps(oy, oy, _mm256_mul_ps(oz, oz))));
      const __m256 inv = RcpNr256(_mm256_add_ps(v1, q));
      const __m256 k1  = _mm256_sub_ps(v1, q);
      const __m256 os  = _mm256_mul_ps(v05, _mm256_fmadd_ps(ox, sx, _mm256_fmadd_ps(oy, sy, _mm256_mul_ps(oz, sz))));
      const __m256 tx  = _mm256_fmsub_ps(oy, sz, _mm256_mul_ps(oz, sy));
      const __m256 ty  = _mm256_fmsub_ps(oz, sx, _mm256_mul_ps(ox, sz));
      const __m256 tz  = _mm256_fmsub_ps(ox, sy, _mm256_mul_ps(oy, sx));
      nx = _mm256_mul_ps(_mm256_fmadd_ps(k1, sx, _mm256_fmadd_ps(os, ox, tx)), inv);
      ny = _mm256_mul_ps(_mm256_fmadd_ps(k1, sy, _mm256_fmadd_ps(os, oy, ty)), inv);
      nz = _mm256_mul_ps(_mm256_fmadd_ps(k1, sz, _mm256_fmadd_ps(os, oz, tz)), inv);
    };

    for (int tick = 0; tick < ticks; ++tick) {
      field_irrep();
      // Fused 8-wide AVX2 bf_q -> Bf_S + Cayley + updated S -> q_compact & q_pad!
      for (int k = 0; k < P; ++k) {
        const int a = 2 * k, b = 2 * k + 1;
        const __m256 wa = _mm256_set1_ps(dt * mdl.om[a]);
        const __m256 ga = _mm256_set1_ps(dt * mdl.gam[a]);
        float *sxa = S_soa_ + size_t(3 * a + 0) * Np_, *sya = sxa + Np_, *sza = sya + Np_;
        float *sxb = S_soa_ + size_t(3 * b + 0) * Np_, *syb = sxb + Np_, *szb = syb + Np_;
        const float* rpp = bf_pp + size_t(k) * Np_;
        const float* rpm = bf_pm + size_t(k) * Np_;
        const float* rmp0 = bf_mp + size_t(2 * k + 0) * Np_;
        const float* rmp1 = bf_mp + size_t(2 * k + 1) * Np_;
        const float* rmm0 = bf_mm + size_t(2 * k + 0) * Np_;
        const float* rmm1 = bf_mm + size_t(2 * k + 1) * Np_;
        float* dpp = q_pp + size_t(k) * Np_;
        float* dpm = q_pm + size_t(k) * Np_;
        float* dmp0 = q_mp + size_t(2 * k + 0) * Np_;
        float* dmp1 = q_mp + size_t(2 * k + 1) * Np_;
        float* dmm0 = q_mm + size_t(2 * k + 0) * Np_;
        float* dmm1 = q_mm + size_t(2 * k + 1) * Np_;
        for (int v = 0; v < Nw_; v += 8) {
          const __m256 vpp = _mm256_load_ps(rpp + v), vpm = _mm256_load_ps(rpm + v);
          const __m256 vmp0 = _mm256_load_ps(rmp0 + v), vmp1 = _mm256_load_ps(rmp1 + v);
          const __m256 vmm0 = _mm256_load_ps(rmm0 + v), vmm1 = _mm256_load_ps(rmm1 + v);
          const __m256 bza = _mm256_mul_ps(invs2, _mm256_add_ps(vpm, vpp));
          const __m256 bzb = _mm256_mul_ps(invs2, _mm256_sub_ps(vpm, vpp));
          const __m256 bxa = _mm256_mul_ps(invs2, _mm256_add_ps(vmp0, vmm0));
          const __m256 byb = _mm256_mul_ps(invs2, _mm256_sub_ps(vmp0, vmm0));
          const __m256 bya = _mm256_mul_ps(invs2, _mm256_add_ps(vmp1, vmm1));
          const __m256 bxb = _mm256_mul_ps(invs2, _mm256_sub_ps(vmp1, vmm1));
          __m256 nxa, nya, nza, nxb, nyb, nzb;
          cayley_spin(_mm256_load_ps(sxa + v), _mm256_load_ps(sya + v), _mm256_load_ps(sza + v),
                      bxa, bya, bza, wa, ga, nxa, nya, nza);
          cayley_spin(_mm256_load_ps(sxb + v), _mm256_load_ps(syb + v), _mm256_load_ps(szb + v),
                      bxb, byb, bzb, wa, ga, nxb, nyb, nzb);
          _mm256_store_ps(sxa + v, nxa); _mm256_store_ps(sya + v, nya); _mm256_store_ps(sza + v, nza);
          _mm256_store_ps(sxb + v, nxb); _mm256_store_ps(syb + v, nyb); _mm256_store_ps(szb + v, nzb);
          _mm256_store_ps(dpp + v,  _mm256_mul_ps(invs2, _mm256_sub_ps(nza, nzb)));
          _mm256_store_ps(dpm + v,  _mm256_mul_ps(invs2, _mm256_add_ps(nza, nzb)));
          _mm256_store_ps(dmp0 + v, _mm256_mul_ps(invs2, _mm256_add_ps(nxa, nyb)));
          _mm256_store_ps(dmm0 + v, _mm256_mul_ps(invs2, _mm256_sub_ps(nxa, nyb)));
          _mm256_store_ps(dmp1 + v, _mm256_mul_ps(invs2, _mm256_add_ps(nya, nxb)));
          _mm256_store_ps(dmm1 + v, _mm256_mul_ps(invs2, _mm256_sub_ps(nya, nxb)));
        }
        for (int sq = N_; sq < Nw_; ++sq) {
          dpp[sq] = 0.0f; dpm[sq] = 0.0f; dmp0[sq] = 0.0f; dmp1[sq] = 0.0f; dmm0[sq] = 0.0f; dmm1[sq] = 0.0f;
        }
        scatter_q_to_pad(dpp,  q_pad_ + size_t(0 * P + k) * PadN_);
        scatter_q_to_pad(dpm,  q_pad_ + size_t(1 * P + k) * PadN_);
        scatter_q_to_pad(dmp0, q_pad_ + size_t(2 * P + 2 * k + 0) * PadN_);
        scatter_q_to_pad(dmp1, q_pad_ + size_t(2 * P + 2 * k + 1) * PadN_);
        scatter_q_to_pad(dmm0, q_pad_ + size_t(4 * P + 2 * k + 0) * PadN_);
        scatter_q_to_pad(dmm1, q_pad_ + size_t(4 * P + 2 * k + 1) * PadN_);
      }
    }
    field_irrep();

    if (out_state) {
      for (int d = 0; d < D; ++d)
        std::memcpy(out_state + size_t(d) * N_, S_soa_ + size_t(d) * Np_, sizeof(float) * N_);
    }
  }

  // ---- 2A0. Vectorized 8-wide AVX2 Stem directly from S_soa + q_compact + bf_q ----
  void ComputeStemIrrepDispatch() noexcept {
    if (P_ == 4) ComputeStemIrrep<4>();
    else if (P_ == 6) ComputeStemIrrep<6>();
    else ComputeStemIrrep<0>();
  }

  template <int P_FIX>
  void ComputeStemIrrep() noexcept {
    const int P = (P_FIX > 0) ? P_FIX : P_;
    const auto& mdl = fm_->mdl;
    const auto& cf = mdl.cfg;
    const __m256 invs2 = _mm256_set1_ps(pdec3::kInvSqrt2);
    const __m256 v2 = _mm256_set1_ps(2.0f);
    const float* q_pp = x_ir_pp_;
    const float* q_pm = x_ir_pm_;
    const float* q_mp = x_ir_mp_;
    const float* q_mm = x_ir_mm_;
    const float* bf_pp = bf_q_;
    const float* bf_pm = bf_q_ + size_t(P) * Np_;
    const float* bf_mp = bf_q_ + size_t(2 * P) * Np_;
    const float* bf_mm = bf_q_ + size_t(4 * P) * Np_;

    const bool want_s1_phys = (fm_->v4meta.se_phys_thermostat != 0);
    const int last_v = Nw_ - 8;
    const __m256 tmask = _mm256_load_ps(tail_mask_);
    const __m256 veps6 = _mm256_set1_ps(1e-6f);
    float ep_sum[16] = {};
    double tq_sum = 0.0;

    for (int k = 0; k < P; ++k) {
      const int a = 2 * k, b = 2 * k + 1;
      const float *sxa = S_soa_ + size_t(3 * a + 0) * Np_, *sya = sxa + Np_, *sza = sya + Np_;
      const float *sxb = S_soa_ + size_t(3 * b + 0) * Np_, *syb = sxb + Np_, *szb = syb + Np_;
      const float *rqpp = q_pp + size_t(k) * Np_, *rqpm = q_pm + size_t(k) * Np_;
      const float *rqmp0 = q_mp + size_t(2 * k + 0) * Np_, *rqmp1 = q_mp + size_t(2 * k + 1) * Np_;
      const float *rqmm0 = q_mm + size_t(2 * k + 0) * Np_, *rqmm1 = q_mm + size_t(2 * k + 1) * Np_;
      const float *rbpp = bf_pp + size_t(k) * Np_, *rbpm = bf_pm + size_t(k) * Np_;
      const float *rbmp0 = bf_mp + size_t(2 * k + 0) * Np_, *rbmp1 = bf_mp + size_t(2 * k + 1) * Np_;
      const float *rbmm0 = bf_mm + size_t(2 * k + 0) * Np_, *rbmm1 = bf_mm + size_t(2 * k + 1) * Np_;

      float *fp0 = fpp_ + size_t(0 * P + k) * Np_, *fp1 = fpp_ + size_t(1 * P + k) * Np_;
      float *fp2 = fpp_ + size_t(2 * P + k) * Np_, *fp3 = fpp_ + size_t(3 * P + k) * Np_;
      float *fp4 = fpp_ + size_t(4 * P + k) * Np_, *fp5 = fpp_ + size_t(5 * P + k) * Np_;
      float *fm0 = fpm_ + size_t(0 * P + k) * Np_, *fm1 = fpm_ + size_t(1 * P + k) * Np_;
      float *fm2 = fpm_ + size_t(2 * P + k) * Np_, *fm3 = fpm_ + size_t(3 * P + k) * Np_;
      float *fm4 = fpm_ + size_t(4 * P + k) * Np_, *fm5 = fpm_ + size_t(5 * P + k) * Np_;
      float *mp0 = fmp_ + size_t(0 * P + k) * Np_, *mp1 = fmp_ + size_t(1 * P + k) * Np_;
      float *mp2 = fmp_ + size_t(2 * P + k) * Np_, *mp3 = fmp_ + size_t(3 * P + k) * Np_;
      float *mp4 = fmp_ + size_t(4 * P + k) * Np_, *mp5 = fmp_ + size_t(5 * P + k) * Np_;
      float *mm0 = fmm_ + size_t(0 * P + k) * Np_, *mm1 = fmm_ + size_t(1 * P + k) * Np_;
      float *mm2 = fmm_ + size_t(2 * P + k) * Np_, *mm3 = fmm_ + size_t(3 * P + k) * Np_;
      float *mm4 = fmm_ + size_t(4 * P + k) * Np_, *mm5 = fmm_ + size_t(5 * P + k) * Np_;

      __m256 e_acc = _mm256_setzero_ps(), tq_acc = _mm256_setzero_ps();
      for (int v = 0; v < Nw_; v += 8) {
        const __m256 vqpp = _mm256_load_ps(rqpp + v), vqpm = _mm256_load_ps(rqpm + v);
        const __m256 vbpp = _mm256_load_ps(rbpp + v), vbpm = _mm256_load_ps(rbpm + v);
        const __m256 vbmp0 = _mm256_load_ps(rbmp0 + v), vbmp1 = _mm256_load_ps(rbmp1 + v);
        const __m256 vbmm0 = _mm256_load_ps(rbmm0 + v), vbmm1 = _mm256_load_ps(rbmm1 + v);
        _mm256_store_ps(fp0 + v, vqpp); _mm256_store_ps(fp1 + v, vbpp);
        _mm256_store_ps(fm0 + v, vqpm); _mm256_store_ps(fm1 + v, vbpm);
        _mm256_store_ps(mp0 + v, _mm256_load_ps(rqmp0 + v)); _mm256_store_ps(mp1 + v, _mm256_load_ps(rqmp1 + v));
        _mm256_store_ps(mp2 + v, vbmp0); _mm256_store_ps(mp3 + v, vbmp1);
        _mm256_store_ps(mm0 + v, _mm256_load_ps(rqmm0 + v)); _mm256_store_ps(mm1 + v, _mm256_load_ps(rqmm1 + v));
        _mm256_store_ps(mm2 + v, vbmm0); _mm256_store_ps(mm3 + v, vbmm1);

        const __m256 sax = _mm256_load_ps(sxa + v), say = _mm256_load_ps(sya + v), saz = _mm256_load_ps(sza + v);
        const __m256 sbx = _mm256_load_ps(sxb + v), sby = _mm256_load_ps(syb + v), sbz = _mm256_load_ps(szb + v);
        const __m256 baz = _mm256_mul_ps(invs2, _mm256_add_ps(vbpm, vbpp));
        const __m256 bbz = _mm256_mul_ps(invs2, _mm256_sub_ps(vbpm, vbpp));
        const __m256 bax = _mm256_mul_ps(invs2, _mm256_add_ps(vbmp0, vbmm0));
        const __m256 bby = _mm256_mul_ps(invs2, _mm256_sub_ps(vbmp0, vbmm0));
        const __m256 bay = _mm256_mul_ps(invs2, _mm256_add_ps(vbmp1, vbmm1));
        const __m256 bbx = _mm256_mul_ps(invs2, _mm256_sub_ps(vbmp1, vbmm1));

        const __m256 tqax = _mm256_fmsub_ps(say, baz, _mm256_mul_ps(saz, bay));
        const __m256 tqay = _mm256_fmsub_ps(saz, bax, _mm256_mul_ps(sax, baz));
        const __m256 tqaz = _mm256_fmsub_ps(sax, bay, _mm256_mul_ps(say, bax));
        const __m256 tqbx = _mm256_fmsub_ps(sby, bbz, _mm256_mul_ps(sbz, bby));
        const __m256 tqby = _mm256_fmsub_ps(sbz, bbx, _mm256_mul_ps(sbx, bbz));
        const __m256 tqbz = _mm256_fmsub_ps(sbx, bby, _mm256_mul_ps(sby, bbx));

        const __m256 sba = _mm256_fmadd_ps(sax, bax, _mm256_fmadd_ps(say, bay, _mm256_mul_ps(saz, baz)));
        const __m256 sbb = _mm256_fmadd_ps(sbx, bbx, _mm256_fmadd_ps(sby, bby, _mm256_mul_ps(sbz, bbz)));
        const __m256 q1a = _mm256_fmsub_ps(sax, sax, _mm256_mul_ps(say, say));
        const __m256 q1b = _mm256_fmsub_ps(sbx, sbx, _mm256_mul_ps(sby, sby));
        const __m256 q2a = _mm256_mul_ps(v2, _mm256_mul_ps(sax, say));
        const __m256 q2b = _mm256_mul_ps(v2, _mm256_mul_ps(sbx, sby));
        const __m256 tn2a = _mm256_fmadd_ps(tqax, tqax, _mm256_fmadd_ps(tqay, tqay, _mm256_mul_ps(tqaz, tqaz)));
        const __m256 tn2b = _mm256_fmadd_ps(tqbx, tqbx, _mm256_fmadd_ps(tqby, tqby, _mm256_mul_ps(tqbz, tqbz)));

        const __m256 sb_sum = _mm256_add_ps(sba, sbb);
        _mm256_store_ps(fp2 + v, _mm256_mul_ps(invs2, sb_sum));
        _mm256_store_ps(fp3 + v, _mm256_mul_ps(invs2, _mm256_sub_ps(q1a, q1b)));
        _mm256_store_ps(fp4 + v, _mm256_mul_ps(invs2, _mm256_add_ps(q2a, q2b)));
        _mm256_store_ps(fp5 + v, _mm256_mul_ps(invs2, _mm256_add_ps(tn2a, tn2b)));

        if (want_s1_phys) {
          __m256 es = sb_sum;
          __m256 ts = _mm256_add_ps(_mm256_sqrt_ps(_mm256_add_ps(tn2a, veps6)),
                                    _mm256_sqrt_ps(_mm256_add_ps(tn2b, veps6)));
          if (v == last_v) {
            es = _mm256_mul_ps(es, tmask);
            ts = _mm256_mul_ps(ts, tmask);
          }
          e_acc = _mm256_add_ps(e_acc, es);
          tq_acc = _mm256_add_ps(tq_acc, ts);
        }

        _mm256_store_ps(fm2 + v, _mm256_mul_ps(invs2, _mm256_sub_ps(sba, sbb)));
        _mm256_store_ps(fm3 + v, _mm256_mul_ps(invs2, _mm256_add_ps(q1a, q1b)));
        _mm256_store_ps(fm4 + v, _mm256_mul_ps(invs2, _mm256_sub_ps(q2a, q2b)));
        _mm256_store_ps(fm5 + v, _mm256_mul_ps(invs2, _mm256_sub_ps(tn2a, tn2b)));

        _mm256_store_ps(mp4 + v, _mm256_mul_ps(invs2, _mm256_add_ps(tqax, tqby)));
        _mm256_store_ps(mp5 + v, _mm256_mul_ps(invs2, _mm256_add_ps(tqay, tqbx)));
        _mm256_store_ps(mm4 + v, _mm256_mul_ps(invs2, _mm256_sub_ps(tqax, tqby)));
        _mm256_store_ps(mm5 + v, _mm256_mul_ps(invs2, _mm256_sub_ps(tqay, tqbx)));
      }
      if (want_s1_phys) {
        ep_sum[k] = HSum256(e_acc);
        tq_sum += double(HSum256(tq_acc));
      }
    }
    if (want_s1_phys) ComputeS1PhysIrrep(P, ep_sum, float(tq_sum));
    const __m256 v1 = _mm256_set1_ps(1.0f);
    float* focc = fpp_ + size_t(6 * P + 0) * Np_;
    float* femp = fpp_ + size_t(6 * P + 1) * Np_;
    float* fsgn = fpm_ + size_t(6 * P + 0) * Np_;
    for (int v = 0; v < Nw_; v += 8) {
      const __m256 ie = _mm256_load_ps(is_emp_ + v);
      _mm256_store_ps(focc + v, _mm256_sub_ps(v1, ie));
      _mm256_store_ps(femp + v, ie);
      _mm256_store_ps(fsgn + v, _mm256_load_ps(sgn_t_ + v));
    }
    for (int sq = N_; sq < Nw_; ++sq) focc[sq] = 0.0f;

    MatmulBiasPacked32Avx2(fm_->st_Wpp32.data(), mdl.st_Wpp.data(), mdl.st_bpp.data(), De_h_, cf.Fpp(), fpp_, Nw_, Np_, u_);
    MatmulPacked32Avx2(fm_->st_Wpm32.data(), mdl.st_Wpm.data(), De_h_, cf.Fpm(), fpm_, Nw_, Np_, u_ + size_t(De_h_) * Np_, false);
    MatmulPacked32Avx2(fm_->st_Wmp32.data(), mdl.st_Wmp.data(), Do_h_, cf.Fmp(), fmp_, Nw_, Np_, u_ + size_t(De_) * Np_, false);
    MatmulPacked32Avx2(fm_->st_Wmm32.data(), mdl.st_Wmm.data(), Do_h_, cf.Fmm(), fmm_, Nw_, Np_, u_ + size_t(De_ + Do_h_) * Np_, false);
  }

  // Exact Strip-5 Stage-1 Physical Thermostat Invariants (28 scalars: n_st, n_st2, E_p[P], Sb_p[P], Sz_p[P], g2_p[P], qsky, tq)
  void ComputeS1PhysIrrep(int P, const float* ep_sum, float tq_sum) noexcept {
    const int Hs = 2 * P;
    const int R = fm_->R, C = fm_->C, PC = fm_->PC;
    const int d0 = fm_->disp_off[0], d1 = fm_->disp_off[1], d2 = fm_->disp_off[2];
    const float invN = 1.0f / float(N_);
    const float inv6N = 1.0f / float(6 * N_);

    // 1) Board-phase scalars [0..1]
    float emp_sum = 0.0f;
    for (int sq = 0; sq < N_; ++sq) emp_sum += is_emp_[sq];
    const float n_st = 1.0f - emp_sum * invN;
    s1_phys_[0] = n_st;
    s1_phys_[1] = n_st * n_st;

    // 2) E_p[k] [2..2+P-1]
    for (int k = 0; k < P; ++k) s1_phys_[2 + k] = -0.5f * ep_sum[k] * invN;

    // 3) Sb_p[k], Sz_p[k], g2_p[k], and smooth |Q_sky| via zero-halo pad_loc_[0..2]
    const int last_v = Nw_ - 8;
    const __m256 tmask = _mm256_load_ps(tail_mask_);
    const __m256 veps8 = _mm256_set1_ps(1e-8f);
    float sb_h[32], sz_h[32], g2_h[32];
    double qsky_tot = 0.0;
    float* px = pad_loc_ + size_t(0) * PadN_;
    float* py = pad_loc_ + size_t(1) * PadN_;
    float* pz = pad_loc_ + size_t(2) * PadN_;

    auto scatter_s = [&](const float* src, float* dst) {
      if (C == 11) {
        for (int r = 0; r < R; ++r) {
          float* dr = dst + (r + 2) * PC + 2;
          const float* sr = src + r * 11;
          _mm256_storeu_ps(dr, _mm256_loadu_ps(sr));
          dr[8] = sr[8]; dr[9] = sr[9]; dr[10] = sr[10];
        }
      } else if (C == 9) {
        for (int r = 0; r < R; ++r) {
          float* dr = dst + (r + 2) * PC + 2;
          const float* sr = src + r * 9;
          _mm256_storeu_ps(dr, _mm256_loadu_ps(sr));
          dr[8] = sr[8];
        }
      } else {
        for (int r = 0; r < R; ++r) std::memcpy(dst + (r + 2) * PC + 2, src + r * C, sizeof(float) * C);
      }
    };

    for (int h = 0; h < Hs; ++h) {
      const float* sx = S_soa_ + size_t(3 * h + 0) * Np_;
      const float* sy = sx + Np_;
      const float* sz = sy + Np_;
      __m256 mxv = _mm256_setzero_ps(), myv = mxv, mzv = mxv;
      for (int v = 0; v < last_v; v += 8) {
        mxv = _mm256_add_ps(mxv, _mm256_load_ps(sx + v));
        myv = _mm256_add_ps(myv, _mm256_load_ps(sy + v));
        mzv = _mm256_add_ps(mzv, _mm256_load_ps(sz + v));
      }
      mxv = _mm256_add_ps(mxv, _mm256_mul_ps(_mm256_load_ps(sx + last_v), tmask));
      myv = _mm256_add_ps(myv, _mm256_mul_ps(_mm256_load_ps(sy + last_v), tmask));
      mzv = _mm256_add_ps(mzv, _mm256_mul_ps(_mm256_load_ps(sz + last_v), tmask));
      const float mx = HSum256(mxv) * invN, my = HSum256(myv) * invN, mz = HSum256(mzv) * invN;
      sb_h[h] = std::sqrt(mx * mx + my * my + mz * mz + 1e-6f);
      sz_h[h] = mz;

      scatter_s(sx, px); scatter_s(sy, py); scatter_s(sz, pz);
      __m256 g2v = _mm256_setzero_ps(), qsv = _mm256_setzero_ps();
      float g2_sc = 0.0f, qs_sc = 0.0f;
      for (int r = 0; r < R; ++r) {
        const int p_row = (r + 2) * PC + 2;
        int c = 0;
        for (; c + 8 <= C; c += 8) {
          const int p = p_row + c;
          const __m256 cx = _mm256_loadu_ps(px + p), cy = _mm256_loadu_ps(py + p), cz = _mm256_loadu_ps(pz + p);
          const __m256 x_p0 = _mm256_loadu_ps(px + p + d0), x_m0 = _mm256_loadu_ps(px + p - d0);
          const __m256 y_p0 = _mm256_loadu_ps(py + p + d0), y_m0 = _mm256_loadu_ps(py + p - d0);
          const __m256 z_p0 = _mm256_loadu_ps(pz + p + d0), z_m0 = _mm256_loadu_ps(pz + p - d0);
          const __m256 x_p1 = _mm256_loadu_ps(px + p + d1), x_m1 = _mm256_loadu_ps(px + p - d1);
          const __m256 y_p1 = _mm256_loadu_ps(py + p + d1), y_m1 = _mm256_loadu_ps(py + p - d1);
          const __m256 z_p1 = _mm256_loadu_ps(pz + p + d1), z_m1 = _mm256_loadu_ps(pz + p - d1);
          const __m256 x_p2 = _mm256_loadu_ps(px + p + d2), x_m2 = _mm256_loadu_ps(px + p - d2);
          const __m256 y_p2 = _mm256_loadu_ps(py + p + d2), y_m2 = _mm256_loadu_ps(py + p - d2);
          const __m256 z_p2 = _mm256_loadu_ps(pz + p + d2), z_m2 = _mm256_loadu_ps(pz + p - d2);
          auto acc_diff = [&](__m256 nxv, __m256 nyv, __m256 nzv) {
            const __m256 dx = _mm256_sub_ps(nxv, cx), dy = _mm256_sub_ps(nyv, cy), dz = _mm256_sub_ps(nzv, cz);
            g2v = _mm256_fmadd_ps(dx, dx, _mm256_fmadd_ps(dy, dy, _mm256_fmadd_ps(dz, dz, g2v)));
          };
          acc_diff(x_p0, y_p0, z_p0); acc_diff(x_m0, y_m0, z_m0);
          acc_diff(x_p1, y_p1, z_p1); acc_diff(x_m1, y_m1, z_m1);
          acc_diff(x_p2, y_p2, z_p2); acc_diff(x_m2, y_m2, z_m2);
          const __m256 drx = _mm256_sub_ps(x_p0, x_m0), dry = _mm256_sub_ps(y_p0, y_m0), drz = _mm256_sub_ps(z_p0, z_m0);
          const __m256 dcx = _mm256_sub_ps(x_p1, x_m1), dcy = _mm256_sub_ps(y_p1, y_m1), dcz = _mm256_sub_ps(z_p1, z_m1);
          const __m256 krx = _mm256_fmsub_ps(dry, dcz, _mm256_mul_ps(drz, dcy));
          const __m256 kry = _mm256_fmsub_ps(drz, dcx, _mm256_mul_ps(drx, dcz));
          const __m256 krz = _mm256_fmsub_ps(drx, dcy, _mm256_mul_ps(dry, dcx));
          const __m256 qr = _mm256_fmadd_ps(cx, krx, _mm256_fmadd_ps(cy, kry, _mm256_mul_ps(cz, krz)));
          qsv = _mm256_add_ps(qsv, _mm256_sqrt_ps(_mm256_fmadd_ps(qr, qr, veps8)));
        }
        for (; c < C; ++c) {
          const int p = p_row + c;
          const float cx = px[p], cy = py[p], cz = pz[p];
          const int offs[6] = {d0, -d0, d1, -d1, d2, -d2};
          for (int k = 0; k < 6; ++k) {
            const float dx = px[p + offs[k]] - cx, dy = py[p + offs[k]] - cy, dz = pz[p + offs[k]] - cz;
            g2_sc += dx * dx + dy * dy + dz * dz;
          }
          const float drx = px[p + d0] - px[p - d0], dry = py[p + d0] - py[p - d0], drz = pz[p + d0] - pz[p - d0];
          const float dcx = px[p + d1] - px[p - d1], dcy = py[p + d1] - py[p - d1], dcz = pz[p + d1] - pz[p - d1];
          const float qr = cx * (dry * dcz - drz * dcy) + cy * (drz * dcx - drx * dcz) + cz * (drx * dcy - dry * dcx);
          qs_sc += std::sqrt(qr * qr + 1e-8f);
        }
      }
      g2_h[h] = (HSum256(g2v) + g2_sc) * inv6N;
      qsky_tot += double(HSum256(qsv) + qs_sc);
    }

    for (int k = 0; k < P; ++k) {
      s1_phys_[2 + 1 * P + k] = 0.5f * (sb_h[2 * k] + sb_h[2 * k + 1]);
      s1_phys_[2 + 2 * P + k] = 0.5f * (sz_h[2 * k] - sz_h[2 * k + 1]);
      s1_phys_[2 + 3 * P + k] = 0.5f * (g2_h[2 * k] + g2_h[2 * k + 1]);
    }
    s1_phys_[2 + 4 * P + 0] = float(qsky_tot / double(Hs * N_));
    s1_phys_[2 + 4 * P + 1] = float(double(tq_sum) / double(Hs * N_));
  }

  // ---- 1A. Specialized zero-padding-waste AoS 4-cell x 24-ch PDE engine (D=24, Hs=8) ----
  void RunPdeD24(const uint8_t* ct, const float* init_state, int ticks, float* out_state) noexcept {
    constexpr int D24 = 24, Hs8 = 8, P4 = 4, nDisp = 2 * pdec3::kHalf;
    const int* sq2p = fm_->sq2p.data();
    const float* hvec = fm_->mdl.hvec.data();
    const auto& mdl = fm_->mdl;
    for (int sq = 0; sq < N_; ++sq) {
      const int p = sq2p[sq];
      const uint8_t t = ct[sq];
      is_emp_[sq] = (t == 2) ? 1.0f : 0.0f;
      const float hs_sign = (t == 0) ? 1.0f : (t == 1 ? -1.0f : 0.0f);
      sgn_t_[sq] = hs_sign;
      float* bb = Bb_aos_ + size_t(sq) * D24;
      for (int a = 0; a < D24; ++a) bb[a] = fm_->Bb_pad[size_t(a) * PadN_ + p];
      if (hs_sign != 0.0f) {
        for (int a = 0; a < Hs8; ++a) bb[3 * a + 2] += hs_sign * hvec[3 * a + 2];
      }
      float* sp = S_aos_ + size_t(p) * D24;
      if (!init_state) {
        std::memset(sp, 0, sizeof(float) * D24);
        for (int a = 0; a < Hs8; ++a) sp[3 * a + 2] = (t == 0) ? 1.0f : (t == 1 ? -1.0f : ((a % 2 == 0) ? 1.0f : -1.0f));
      } else {
        for (int d = 0; d < D24; ++d) sp[d] = init_state[size_t(d) * N_ + sq];
      }
    }

    auto field_d24 = [&]() {
      const float* Wt = fm_->W_disp_T.data();
      const float* At = fm_->Ast_T.data();
      const int* doff = fm_->disp_off;
      for (int d_grp = 0; d_grp < nDisp; d_grp += 6) {
        const bool first = (d_grp == 0);
        const bool last = (d_grp + 6 == nDisp);
        int sq = 0;
        for (; sq + 4 <= N_; sq += 4) {
          const int p0 = sq2p[sq + 0], p1 = sq2p[sq + 1], p2 = sq2p[sq + 2], p3 = sq2p[sq + 3];
          const float* init0 = (first ? Bb_aos_ : Bf_aos_) + size_t(sq + 0) * D24;
          const float* init1 = (first ? Bb_aos_ : Bf_aos_) + size_t(sq + 1) * D24;
          const float* init2 = (first ? Bb_aos_ : Bf_aos_) + size_t(sq + 2) * D24;
          const float* init3 = (first ? Bb_aos_ : Bf_aos_) + size_t(sq + 3) * D24;
          __m256 r00 = _mm256_load_ps(init0), r01 = _mm256_load_ps(init0 + 8), r02 = _mm256_load_ps(init0 + 16);
          __m256 r10 = _mm256_load_ps(init1), r11 = _mm256_load_ps(init1 + 8), r12 = _mm256_load_ps(init1 + 16);
          __m256 r20 = _mm256_load_ps(init2), r21 = _mm256_load_ps(init2 + 8), r22 = _mm256_load_ps(init2 + 16);
          __m256 r30 = _mm256_load_ps(init3), r31 = _mm256_load_ps(init3 + 8), r32 = _mm256_load_ps(init3 + 16);
          for (int disp = d_grp; disp < d_grp + 6; ++disp) {
            const int off = doff[disp];
            const float* s0 = S_aos_ + size_t(p0 + off) * D24;
            const float* s1 = S_aos_ + size_t(p1 + off) * D24;
            const float* s2 = S_aos_ + size_t(p2 + off) * D24;
            const float* s3 = S_aos_ + size_t(p3 + off) * D24;
            const float* W = Wt + size_t(disp) * D24 * D24;
            for (int b = 0; b < D24; ++b) {
              const __m256 w0 = _mm256_loadu_ps(W + b * D24 + 0);
              const __m256 w1 = _mm256_loadu_ps(W + b * D24 + 8);
              const __m256 w2 = _mm256_loadu_ps(W + b * D24 + 16);
              __m256 v = _mm256_broadcast_ss(s0 + b);
              r00 = _mm256_fmadd_ps(v, w0, r00); r01 = _mm256_fmadd_ps(v, w1, r01); r02 = _mm256_fmadd_ps(v, w2, r02);
              v = _mm256_broadcast_ss(s1 + b);
              r10 = _mm256_fmadd_ps(v, w0, r10); r11 = _mm256_fmadd_ps(v, w1, r11); r12 = _mm256_fmadd_ps(v, w2, r12);
              v = _mm256_broadcast_ss(s2 + b);
              r20 = _mm256_fmadd_ps(v, w0, r20); r21 = _mm256_fmadd_ps(v, w1, r21); r22 = _mm256_fmadd_ps(v, w2, r22);
              v = _mm256_broadcast_ss(s3 + b);
              r30 = _mm256_fmadd_ps(v, w0, r30); r31 = _mm256_fmadd_ps(v, w1, r31); r32 = _mm256_fmadd_ps(v, w2, r32);
            }
          }
          if (last) {
            auto add_ast = [&](int i, int p, __m256& c0, __m256& c1, __m256& c2) {
              const float* A = At + size_t(ct[i]) * D24 * D24;
              const float* s = S_aos_ + size_t(p) * D24;
              for (int b = 0; b < D24; ++b) {
                const __m256 v = _mm256_broadcast_ss(s + b);
                c0 = _mm256_fmadd_ps(v, _mm256_loadu_ps(A + b * D24 + 0), c0);
                c1 = _mm256_fmadd_ps(v, _mm256_loadu_ps(A + b * D24 + 8), c1);
                c2 = _mm256_fmadd_ps(v, _mm256_loadu_ps(A + b * D24 + 16), c2);
              }
            };
            add_ast(sq + 0, p0, r00, r01, r02);
            add_ast(sq + 1, p1, r10, r11, r12);
            add_ast(sq + 2, p2, r20, r21, r22);
            add_ast(sq + 3, p3, r30, r31, r32);
          }
          float* o0 = Bf_aos_ + size_t(sq + 0) * D24;
          float* o1 = Bf_aos_ + size_t(sq + 1) * D24;
          float* o2 = Bf_aos_ + size_t(sq + 2) * D24;
          float* o3 = Bf_aos_ + size_t(sq + 3) * D24;
          _mm256_store_ps(o0, r00); _mm256_store_ps(o0 + 8, r01); _mm256_store_ps(o0 + 16, r02);
          _mm256_store_ps(o1, r10); _mm256_store_ps(o1 + 8, r11); _mm256_store_ps(o1 + 16, r12);
          _mm256_store_ps(o2, r20); _mm256_store_ps(o2 + 8, r21); _mm256_store_ps(o2 + 16, r22);
          _mm256_store_ps(o3, r30); _mm256_store_ps(o3 + 8, r31); _mm256_store_ps(o3 + 16, r32);
        }
        for (; sq < N_; ++sq) {
          const int p0 = sq2p[sq];
          const float* init0 = (first ? Bb_aos_ : Bf_aos_) + size_t(sq) * D24;
          __m256 r00 = _mm256_load_ps(init0), r01 = _mm256_load_ps(init0 + 8), r02 = _mm256_load_ps(init0 + 16);
          for (int disp = d_grp; disp < d_grp + 6; ++disp) {
            const float* s0 = S_aos_ + size_t(p0 + doff[disp]) * D24;
            const float* W = Wt + size_t(disp) * D24 * D24;
            for (int b = 0; b < D24; ++b) {
              const __m256 v = _mm256_broadcast_ss(s0 + b);
              r00 = _mm256_fmadd_ps(v, _mm256_loadu_ps(W + b * D24 + 0), r00);
              r01 = _mm256_fmadd_ps(v, _mm256_loadu_ps(W + b * D24 + 8), r01);
              r02 = _mm256_fmadd_ps(v, _mm256_loadu_ps(W + b * D24 + 16), r02);
            }
          }
          if (last) {
            const float* A = At + size_t(ct[sq]) * D24 * D24;
            const float* s = S_aos_ + size_t(p0) * D24;
            for (int b = 0; b < D24; ++b) {
              const __m256 v = _mm256_broadcast_ss(s + b);
              r00 = _mm256_fmadd_ps(v, _mm256_loadu_ps(A + b * D24 + 0), r00);
              r01 = _mm256_fmadd_ps(v, _mm256_loadu_ps(A + b * D24 + 8), r01);
              r02 = _mm256_fmadd_ps(v, _mm256_loadu_ps(A + b * D24 + 16), r02);
            }
          }
          float* o0 = Bf_aos_ + size_t(sq) * D24;
          _mm256_store_ps(o0, r00); _mm256_store_ps(o0 + 8, r01); _mm256_store_ps(o0 + 16, r02);
        }
      }

      // 2) Exact conservative Walsh-Hadamard nonlinear on-site V_on
      for (int i = 0; i < N_; ++i) {
        const float* sp = S_aos_ + size_t(sq2p[i]) * D24;
        for (int k = 0; k < P4; ++k) {
          const int a = 6 * k, b = 6 * k + 3;
          qpp_[size_t(k) * Np_ + i] = pdec3::kInvSqrt2 * (sp[a + 2] - sp[b + 2]);
          qpm_[size_t(k) * Np_ + i] = pdec3::kInvSqrt2 * (sp[a + 2] + sp[b + 2]);
          qmp_[size_t(2 * k + 0) * Np_ + i] = pdec3::kInvSqrt2 * (sp[a + 0] + sp[b + 1]);
          qmp_[size_t(2 * k + 1) * Np_ + i] = pdec3::kInvSqrt2 * (sp[a + 1] + sp[b + 0]);
          qmm_[size_t(2 * k + 0) * Np_ + i] = pdec3::kInvSqrt2 * (sp[a + 0] - sp[b + 1]);
          qmm_[size_t(2 * k + 1) * Np_ + i] = pdec3::kInvSqrt2 * (sp[a + 1] - sp[b + 0]);
        }
      }
      MatmulAvx2(mdl.on_Wpp.data(), M_, P4, qpp_, Nw_, Np_, x0_, false);
      MatmulAvx2(mdl.on_Wpm.data(), M_, P4, qpm_, Nw_, Np_, x1_, false);
      MatmulAvx2(mdl.on_Wmp.data(), M_, 2 * P4, qmp_, Nw_, Np_, x2_, false);
      MatmulAvx2(mdl.on_Wmm.data(), M_, 2 * P4, qmm_, Nw_, Np_, x3_, false);
      for (int r = 0; r < M_; ++r) {
        const __m256 bocc = _mm256_set1_ps(mdl.on_bocc[r]);
        const __m256 bdiff = _mm256_set1_ps(fm_->on_bdiff[r]);
        const __m256 bsgn = _mm256_set1_ps(mdl.on_bsgn[r]);
        const __m256 al4 = _mm256_set1_ps(fm_->on_al4[r]);
        const float* rx0 = x0_ + size_t(r) * Np_;
        const float* rx1 = x1_ + size_t(r) * Np_;
        const float* rx2 = x2_ + size_t(r) * Np_;
        const float* rx3 = x3_ + size_t(r) * Np_;
        float* rgpp = gpp_ + size_t(r) * Np_;
        float* rgpm = gpm_ + size_t(r) * Np_;
        float* rgmp = gmp_ + size_t(r) * Np_;
        float* rgmm = gmm_ + size_t(r) * Np_;
        for (int v = 0; v < Nw_; v += 8) {
          const __m256 v0 = _mm256_add_ps(_mm256_load_ps(rx0 + v), _mm256_fmadd_ps(bdiff, _mm256_load_ps(is_emp_ + v), bocc));
          const __m256 v1 = _mm256_fmadd_ps(bsgn, _mm256_load_ps(sgn_t_ + v), _mm256_load_ps(rx1 + v));
          const __m256 v2 = _mm256_load_ps(rx2 + v);
          const __m256 v3 = _mm256_load_ps(rx3 + v);
          const __m256 s01 = _mm256_add_ps(v0, v1), d01 = _mm256_sub_ps(v0, v1);
          const __m256 s23 = _mm256_add_ps(v2, v3), d23 = _mm256_sub_ps(v2, v3);
          const __m256 g0 = _mm256_mul_ps(al4, Tanh256(_mm256_add_ps(s01, s23)));
          const __m256 g1 = _mm256_mul_ps(al4, Tanh256(_mm256_sub_ps(s01, s23)));
          const __m256 g2 = _mm256_mul_ps(al4, Tanh256(_mm256_add_ps(d01, d23)));
          const __m256 g3 = _mm256_mul_ps(al4, Tanh256(_mm256_sub_ps(d01, d23)));
          const __m256 g0p1 = _mm256_add_ps(g0, g1), g0m1 = _mm256_sub_ps(g0, g1);
          const __m256 g2p3 = _mm256_add_ps(g2, g3), g2m3 = _mm256_sub_ps(g2, g3);
          _mm256_store_ps(rgpp + v, _mm256_add_ps(g0p1, g2p3));
          _mm256_store_ps(rgpm + v, _mm256_sub_ps(g0p1, g2p3));
          _mm256_store_ps(rgmp + v, _mm256_add_ps(g0m1, g2m3));
          _mm256_store_ps(rgmm + v, _mm256_sub_ps(g0m1, g2m3));
        }
      }
      MatmulAvx2(fm_->on_WppT.data(), P4, M_, gpp_, Nw_, Np_, bpp_, false);
      MatmulAvx2(fm_->on_WpmT.data(), P4, M_, gpm_, Nw_, Np_, bpm_, false);
      MatmulAvx2(fm_->on_WmpT.data(), 2 * P4, M_, gmp_, Nw_, Np_, bmp_, false);
      MatmulAvx2(fm_->on_WmmT.data(), 2 * P4, M_, gmm_, Nw_, Np_, bmm_, false);
      for (int i = 0; i < N_; ++i) {
        float* bp = Bf_aos_ + size_t(i) * D24;
        for (int k = 0; k < P4; ++k) {
          const int a = 6 * k, b = 6 * k + 3;
          const float vpp = bpp_[size_t(k) * Np_ + i], vpm = bpm_[size_t(k) * Np_ + i];
          const float vmp0 = bmp_[size_t(2 * k + 0) * Np_ + i], vmp1 = bmp_[size_t(2 * k + 1) * Np_ + i];
          const float vmm0 = bmm_[size_t(2 * k + 0) * Np_ + i], vmm1 = bmm_[size_t(2 * k + 1) * Np_ + i];
          bp[a + 2] += pdec3::kInvSqrt2 * (vpm + vpp);
          bp[b + 2] += pdec3::kInvSqrt2 * (vpm - vpp);
          bp[a + 0] += pdec3::kInvSqrt2 * (vmp0 + vmm0);
          bp[b + 1] += pdec3::kInvSqrt2 * (vmp0 - vmm0);
          bp[a + 1] += pdec3::kInvSqrt2 * (vmp1 + vmm1);
          bp[b + 0] += pdec3::kInvSqrt2 * (vmp1 - vmm1);
        }
      }
    };

    const float dt = mdl.cfg.dt;
    float wa[Hs8], ga[Hs8];
    for (int a = 0; a < Hs8; ++a) { wa[a] = dt * mdl.om[a]; ga[a] = dt * mdl.gam[a]; }

    for (int tick = 0; tick < ticks; ++tick) {
      field_d24();
      for (int i = 0; i < N_; ++i) {
        float* sp = S_aos_ + size_t(sq2p[i]) * D24;
        const float* bp = Bf_aos_ + size_t(i) * D24;
        alignas(32) float Ox[8], Oy[8], Oz[8], denom[8], k1[8], Os[8];
        for (int a = 0; a < Hs8; ++a) {
          const float sx = sp[3 * a + 0], sy = sp[3 * a + 1], sz = sp[3 * a + 2];
          const float bx = bp[3 * a + 0], by = bp[3 * a + 1], bz = bp[3 * a + 2];
          const float cx = sy * bz - sz * by, cy = sz * bx - sx * bz, cz = sx * by - sy * bx;
          const float ox = wa[a] * bx + ga[a] * cx, oy = wa[a] * by + ga[a] * cy, oz = wa[a] * bz + ga[a] * cz;
          const float q = 0.25f * (ox * ox + oy * oy + oz * oz);
          Ox[a] = ox; Oy[a] = oy; Oz[a] = oz;
          denom[a] = 1.0f + q; k1[a] = 1.0f - q;
          Os[a] = 0.5f * (ox * sx + oy * sy + oz * sz);
        }
        alignas(32) float inv[8];
        _mm256_store_ps(inv, RcpNr256(_mm256_load_ps(denom)));
        for (int a = 0; a < Hs8; ++a) {
          const float sx = sp[3 * a + 0], sy = sp[3 * a + 1], sz = sp[3 * a + 2];
          const float iv = inv[a], ka = k1[a], os = Os[a];
          const float ox = Ox[a], oy = Oy[a], oz = Oz[a];
          sp[3 * a + 0] = (ka * sx + (oy * sz - oz * sy) + os * ox) * iv;
          sp[3 * a + 1] = (ka * sy + (oz * sx - ox * sz) + os * oy) * iv;
          sp[3 * a + 2] = (ka * sz + (ox * sy - oy * sx) + os * oz) * iv;
        }
      }
    }
    field_d24();

    if (out_state) {
      for (int i = 0; i < N_; ++i) {
        const float* sp = S_aos_ + size_t(sq2p[i]) * D24;
        for (int d = 0; d < D24; ++d) out_state[size_t(d) * N_ + i] = sp[d];
      }
    }
  }

  // ---- 1B. General-D PDE fallback ----
  void RunPdeGen(const uint8_t* ct, const float* init_state, int ticks, float* out_state) noexcept {
    const int* sq2p = fm_->sq2p.data();
    const float* hvec = fm_->mdl.hvec.data();
    std::memcpy(Bconst_, fm_->Bb_pad.data(), sizeof(float) * size_t(D_) * PadN_);
    if (!init_state) {
      for (int a = 0; a < Hs_; ++a) {
        std::memset(S_ + size_t(3 * a + 0) * PadN_ + P0_, 0, sizeof(float) * Span_);
        std::memset(S_ + size_t(3 * a + 1) * PadN_ + P0_, 0, sizeof(float) * Span_);
      }
    }
    for (int sq = 0; sq < N_; ++sq) {
      const int p = sq2p[sq];
      const uint8_t t = ct[sq];
      m0_[p] = (t == 0) ? 1.0f : 0.0f; m1_[p] = (t == 1) ? 1.0f : 0.0f; m2_[p] = (t == 2) ? 1.0f : 0.0f;
      is_emp_[sq] = (t == 2) ? 1.0f : 0.0f;
      const float hs_sign = (t == 0) ? 1.0f : (t == 1 ? -1.0f : 0.0f);
      sgn_t_[sq] = hs_sign;
      if (hs_sign != 0.0f)
        for (int a = 0; a < Hs_; ++a) Bconst_[size_t(3 * a + 2) * PadN_ + p] += hs_sign * hvec[3 * a + 2];
      if (!init_state) {
        for (int a = 0; a < Hs_; ++a)
          S_[size_t(3 * a + 2) * PadN_ + p] = (t == 0) ? 1.0f : (t == 1 ? -1.0f : ((a % 2 == 0) ? 1.0f : -1.0f));
      } else {
        for (int d = 0; d < D_; ++d) S_[size_t(d) * PadN_ + p] = init_state[size_t(d) * N_ + sq];
      }
    }
    auto pde_field = [&]() {
      const float* Wd = fm_->W_disp.data();
      const int* doff = fm_->disp_off;
      const auto& alist = fm_->alist;
      const auto& abeg = fm_->abeg;
      constexpr int nDisp = 2 * pdec3::kHalf;
      for (int c = 0; c < Span_; c += 8) {
        for (int a = 0; a < D_; ++a) {
          __m256 r0 = _mm256_loadu_ps(Bconst_ + size_t(a) * PadN_ + P0_ + c);
          for (int disp = 0; disp < nDisp; ++disp) {
            const float* wa = Wd + (size_t(disp) * D_ + a) * D_;
            for (int b = 0; b < D_; ++b)
              r0 = _mm256_fmadd_ps(_mm256_broadcast_ss(wa + b), _mm256_loadu_ps(S_ + size_t(b) * PadN_ + P0_ + doff[disp] + c), r0);
          }
          for (int tp = 0; tp < 3; ++tp) {
            const int a0 = abeg[a * 3 + tp], a1 = abeg[a * 3 + tp + 1];
            if (a0 == a1) continue;
            const float* mp = (tp == 0 ? m0_ : (tp == 1 ? m1_ : m2_)) + P0_ + c;
            __m256 q0 = _mm256_setzero_ps();
            for (int t = a0; t < a1; ++t)
              q0 = _mm256_fmadd_ps(_mm256_set1_ps(alist[t].w), _mm256_loadu_ps(S_ + size_t(alist[t].b) * PadN_ + P0_ + c), q0);
            r0 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(mp), r0);
          }
          _mm256_storeu_ps(Bf_ + size_t(a) * PadN_ + P0_ + c, r0);
        }
      }
      const auto& mdl = fm_->mdl;
      for (int k = 0; k < P_; ++k) {
        const int a = 2 * k, b = 2 * k + 1;
        const float* xa = S_ + size_t(3 * a) * PadN_, *ya = xa + PadN_, *za = ya + PadN_;
        const float* xb = S_ + size_t(3 * b) * PadN_, *yb = xb + PadN_, *zb = yb + PadN_;
        for (int i = 0; i < N_; ++i) {
          const int p = sq2p[i];
          qpp_[size_t(k) * Np_ + i] = pdec3::kInvSqrt2 * (za[p] - zb[p]);
          qpm_[size_t(k) * Np_ + i] = pdec3::kInvSqrt2 * (za[p] + zb[p]);
          qmp_[size_t(2 * k + 0) * Np_ + i] = pdec3::kInvSqrt2 * (xa[p] + yb[p]);
          qmp_[size_t(2 * k + 1) * Np_ + i] = pdec3::kInvSqrt2 * (ya[p] + xb[p]);
          qmm_[size_t(2 * k + 0) * Np_ + i] = pdec3::kInvSqrt2 * (xa[p] - yb[p]);
          qmm_[size_t(2 * k + 1) * Np_ + i] = pdec3::kInvSqrt2 * (ya[p] - xb[p]);
        }
      }
      MatmulAvx2(mdl.on_Wpp.data(), M_, P_, qpp_, Nw_, Np_, x0_, false);
      MatmulAvx2(mdl.on_Wpm.data(), M_, P_, qpm_, Nw_, Np_, x1_, false);
      MatmulAvx2(mdl.on_Wmp.data(), M_, 2 * P_, qmp_, Nw_, Np_, x2_, false);
      MatmulAvx2(mdl.on_Wmm.data(), M_, 2 * P_, qmm_, Nw_, Np_, x3_, false);
      for (int r = 0; r < M_; ++r) {
        const __m256 bocc = _mm256_set1_ps(mdl.on_bocc[r]), bdiff = _mm256_set1_ps(fm_->on_bdiff[r]);
        const __m256 bsgn = _mm256_set1_ps(mdl.on_bsgn[r]), al4 = _mm256_set1_ps(fm_->on_al4[r]);
        for (int v = 0; v < Nw_; v += 8) {
          const __m256 v0 = _mm256_add_ps(_mm256_load_ps(x0_ + size_t(r) * Np_ + v), _mm256_fmadd_ps(bdiff, _mm256_load_ps(is_emp_ + v), bocc));
          const __m256 v1 = _mm256_fmadd_ps(bsgn, _mm256_load_ps(sgn_t_ + v), _mm256_load_ps(x1_ + size_t(r) * Np_ + v));
          const __m256 v2 = _mm256_load_ps(x2_ + size_t(r) * Np_ + v), v3 = _mm256_load_ps(x3_ + size_t(r) * Np_ + v);
          const __m256 s01 = _mm256_add_ps(v0, v1), d01 = _mm256_sub_ps(v0, v1);
          const __m256 s23 = _mm256_add_ps(v2, v3), d23 = _mm256_sub_ps(v2, v3);
          const __m256 g0 = _mm256_mul_ps(al4, Tanh256(_mm256_add_ps(s01, s23)));
          const __m256 g1 = _mm256_mul_ps(al4, Tanh256(_mm256_sub_ps(s01, s23)));
          const __m256 g2 = _mm256_mul_ps(al4, Tanh256(_mm256_add_ps(d01, d23)));
          const __m256 g3 = _mm256_mul_ps(al4, Tanh256(_mm256_sub_ps(d01, d23)));
          const __m256 g0p1 = _mm256_add_ps(g0, g1), g0m1 = _mm256_sub_ps(g0, g1);
          const __m256 g2p3 = _mm256_add_ps(g2, g3), g2m3 = _mm256_sub_ps(g2, g3);
          _mm256_store_ps(gpp_ + size_t(r) * Np_ + v, _mm256_add_ps(g0p1, g2p3));
          _mm256_store_ps(gpm_ + size_t(r) * Np_ + v, _mm256_sub_ps(g0p1, g2p3));
          _mm256_store_ps(gmp_ + size_t(r) * Np_ + v, _mm256_add_ps(g0m1, g2m3));
          _mm256_store_ps(gmm_ + size_t(r) * Np_ + v, _mm256_sub_ps(g0m1, g2m3));
        }
      }
      MatmulAvx2(fm_->on_WppT.data(), P_, M_, gpp_, Nw_, Np_, bpp_, false);
      MatmulAvx2(fm_->on_WpmT.data(), P_, M_, gpm_, Nw_, Np_, bpm_, false);
      MatmulAvx2(fm_->on_WmpT.data(), 2 * P_, M_, gmp_, Nw_, Np_, bmp_, false);
      MatmulAvx2(fm_->on_WmmT.data(), 2 * P_, M_, gmm_, Nw_, Np_, bmm_, false);
      for (int k = 0; k < P_; ++k) {
        const int a = 2 * k, b = 2 * k + 1;
        float* Bxa = Bf_ + size_t(3 * a) * PadN_, *Bya = Bxa + PadN_, *Bza = Bya + PadN_;
        float* Bxb = Bf_ + size_t(3 * b) * PadN_, *Byb = Bxb + PadN_, *Bzb = Byb + PadN_;
        for (int i = 0; i < N_; ++i) {
          const int p = sq2p[i];
          const float vpp = bpp_[size_t(k) * Np_ + i], vpm = bpm_[size_t(k) * Np_ + i];
          const float vmp0 = bmp_[size_t(2 * k + 0) * Np_ + i], vmp1 = bmp_[size_t(2 * k + 1) * Np_ + i];
          const float vmm0 = bmm_[size_t(2 * k + 0) * Np_ + i], vmm1 = bmm_[size_t(2 * k + 1) * Np_ + i];
          Bza[p] += pdec3::kInvSqrt2 * (vpm + vpp); Bzb[p] += pdec3::kInvSqrt2 * (vpm - vpp);
          Bxa[p] += pdec3::kInvSqrt2 * (vmp0 + vmm0); Byb[p] += pdec3::kInvSqrt2 * (vmp0 - vmm0);
          Bya[p] += pdec3::kInvSqrt2 * (vmp1 + vmm1); Bxb[p] += pdec3::kInvSqrt2 * (vmp1 - vmm1);
        }
      }
    };
    const float dt = fm_->mdl.cfg.dt;
    for (int tick = 0; tick < ticks; ++tick) {
      pde_field();
      for (int a = 0; a < Hs_; ++a) {
        const float wa = dt * fm_->mdl.om[a], ga = dt * fm_->mdl.gam[a];
        float* sx = S_ + size_t(3 * a) * PadN_, *sy = sx + PadN_, *sz = sy + PadN_;
        const float* bx = Bf_ + size_t(3 * a) * PadN_, *by = bx + PadN_, *bz = by + PadN_;
        for (int i = 0; i < N_; ++i) {
          const int p = sq2p[i];
          const float x = sx[p], y = sy[p], z = sz[p], Bx = bx[p], By = by[p], Bz = bz[p];
          const float cx = y * Bz - z * By, cy = z * Bx - x * Bz, cz = x * By - y * Bx;
          const float Ox = wa * Bx + ga * cx, Oy = wa * By + ga * cy, Oz = wa * Bz + ga * cz;
          const float On2 = Ox * Ox + Oy * Oy + Oz * Oz;
          const float inv = 1.0f / (1.0f + 0.25f * On2);
          const float Os = 0.5f * (Ox * x + Oy * y + Oz * z);
          const float k1 = 1.0f - 0.25f * On2;
          sx[p] = (k1 * x + (Oy * z - Oz * y) + Os * Ox) * inv;
          sy[p] = (k1 * y + (Oz * x - Ox * z) + Os * Oy) * inv;
          sz[p] = (k1 * z + (Ox * y - Oy * x) + Os * Oz) * inv;
        }
      }
    }
    pde_field();
    if (out_state) {
      for (int d = 0; d < D_; ++d) {
        const float* sd = S_ + size_t(d) * PadN_;
        float* dst = out_state + size_t(d) * N_;
        for (int sq = 0; sq < N_; ++sq) dst[sq] = sd[sq2p[sq]];
      }
    }
  }

  // ---- 2. Exact C2 x sigma Stem ----
  void ComputeStemD24(const uint8_t* ct) noexcept {
    constexpr int D24 = 24, P4 = 4;
    const int* sq2p = fm_->sq2p.data();
    const auto& mdl = fm_->mdl;
    const auto& cf = mdl.cfg;
    for (int i = 0; i < N_; ++i) {
      const float* sp = S_aos_ + size_t(sq2p[i]) * D24;
      const float* bp = Bf_aos_ + size_t(i) * D24;
      for (int k = 0; k < P4; ++k) {
        const int a = 6 * k, b = 6 * k + 3;
        const float sax = sp[a + 0], say = sp[a + 1], saz = sp[a + 2];
        const float sbx = sp[b + 0], sby = sp[b + 1], sbz = sp[b + 2];
        const float bax = bp[a + 0], bay = bp[a + 1], baz = bp[a + 2];
        const float bbx = bp[b + 0], bby = bp[b + 1], bbz = bp[b + 2];
        const float tqax = say * baz - saz * bay, tqay = saz * bax - sax * baz, tqaz = sax * bay - say * bax;
        const float tqbx = sby * bbz - sbz * bby, tqby = sbz * bbx - sbx * bbz, tqbz = sbx * bby - sby * bbx;
        const float sba = sax * bax + say * bay + saz * baz;
        const float sbb = sbx * bbx + sby * bby + sbz * bbz;
        const float q1a = sax * sax - say * say, q1b = sbx * sbx - sby * sby;
        const float q2a = 2.0f * sax * say, q2b = 2.0f * sbx * sby;
        const float tn2a = tqax * tqax + tqay * tqay + tqaz * tqaz;
        const float tn2b = tqbx * tqbx + tqby * tqby + tqbz * tqbz;

        fpp_[size_t(0 * P4 + k) * Np_ + i] = pdec3::kInvSqrt2 * (saz - sbz);
        fpp_[size_t(1 * P4 + k) * Np_ + i] = pdec3::kInvSqrt2 * (baz - bbz);
        fpp_[size_t(2 * P4 + k) * Np_ + i] = pdec3::kInvSqrt2 * (sba + sbb);
        fpp_[size_t(3 * P4 + k) * Np_ + i] = pdec3::kInvSqrt2 * (q1a - q1b);
        fpp_[size_t(4 * P4 + k) * Np_ + i] = pdec3::kInvSqrt2 * (q2a + q2b);
        fpp_[size_t(5 * P4 + k) * Np_ + i] = pdec3::kInvSqrt2 * (tn2a + tn2b);

        fpm_[size_t(0 * P4 + k) * Np_ + i] = pdec3::kInvSqrt2 * (saz + sbz);
        fpm_[size_t(1 * P4 + k) * Np_ + i] = pdec3::kInvSqrt2 * (baz + bbz);
        fpm_[size_t(2 * P4 + k) * Np_ + i] = pdec3::kInvSqrt2 * (sba - sbb);
        fpm_[size_t(3 * P4 + k) * Np_ + i] = pdec3::kInvSqrt2 * (q1a + q1b);
        fpm_[size_t(4 * P4 + k) * Np_ + i] = pdec3::kInvSqrt2 * (q2a - q2b);
        fpm_[size_t(5 * P4 + k) * Np_ + i] = pdec3::kInvSqrt2 * (tn2a - tn2b);

        fmp_[size_t(0 * P4 + k) * Np_ + i] = pdec3::kInvSqrt2 * (sax + sby);
        fmp_[size_t(1 * P4 + k) * Np_ + i] = pdec3::kInvSqrt2 * (say + sbx);
        fmp_[size_t(2 * P4 + k) * Np_ + i] = pdec3::kInvSqrt2 * (bax + bby);
        fmp_[size_t(3 * P4 + k) * Np_ + i] = pdec3::kInvSqrt2 * (bay + bbx);
        fmp_[size_t(4 * P4 + k) * Np_ + i] = pdec3::kInvSqrt2 * (tqax + tqby);
        fmp_[size_t(5 * P4 + k) * Np_ + i] = pdec3::kInvSqrt2 * (tqay + tqbx);

        fmm_[size_t(0 * P4 + k) * Np_ + i] = pdec3::kInvSqrt2 * (sax - sby);
        fmm_[size_t(1 * P4 + k) * Np_ + i] = pdec3::kInvSqrt2 * (say - sbx);
        fmm_[size_t(2 * P4 + k) * Np_ + i] = pdec3::kInvSqrt2 * (bax - bby);
        fmm_[size_t(3 * P4 + k) * Np_ + i] = pdec3::kInvSqrt2 * (bay - bbx);
        fmm_[size_t(4 * P4 + k) * Np_ + i] = pdec3::kInvSqrt2 * (tqax - tqby);
        fmm_[size_t(5 * P4 + k) * Np_ + i] = pdec3::kInvSqrt2 * (tqay - tqbx);
      }
      const uint8_t t = ct[i];
      fpp_[size_t(6 * P4 + 0) * Np_ + i] = (t != 2) ? 1.0f : 0.0f;
      fpp_[size_t(6 * P4 + 1) * Np_ + i] = (t == 2) ? 1.0f : 0.0f;
      fpm_[size_t(6 * P4 + 0) * Np_ + i] = (t == 0) ? 1.0f : (t == 1 ? -1.0f : 0.0f);
    }
    MatmulBiasPacked32Avx2(fm_->st_Wpp32.data(), mdl.st_Wpp.data(), mdl.st_bpp.data(), De_h_, cf.Fpp(), fpp_, Nw_, Np_, u_);
    MatmulPacked32Avx2(fm_->st_Wpm32.data(), mdl.st_Wpm.data(), De_h_, cf.Fpm(), fpm_, Nw_, Np_, u_ + size_t(De_h_) * Np_, false);
    MatmulPacked32Avx2(fm_->st_Wmp32.data(), mdl.st_Wmp.data(), Do_h_, cf.Fmp(), fmp_, Nw_, Np_, u_ + size_t(De_) * Np_, false);
    MatmulPacked32Avx2(fm_->st_Wmm32.data(), mdl.st_Wmm.data(), Do_h_, cf.Fmm(), fmm_, Nw_, Np_, u_ + size_t(De_ + Do_h_) * Np_, false);
  }

  void ComputeStemGen(const uint8_t* ct) noexcept {
    const int* sq2p = fm_->sq2p.data();
    const auto& mdl = fm_->mdl;
    const auto& cf = mdl.cfg;
    for (int k = 0; k < P_; ++k) {
      const int a = 2 * k, b = 2 * k + 1;
      const float *sxa = S_ + size_t(3 * a) * PadN_, *sya = sxa + PadN_, *sza = sya + PadN_;
      const float *sxb = S_ + size_t(3 * b) * PadN_, *syb = sxb + PadN_, *szb = syb + PadN_;
      const float *bxa = Bf_ + size_t(3 * a) * PadN_, *bya = bxa + PadN_, *bza = bya + PadN_;
      const float *bxb = Bf_ + size_t(3 * b) * PadN_, *byb = bxb + PadN_, *bzb = byb + PadN_;
      for (int i = 0; i < N_; ++i) {
        const int p = sq2p[i];
        const float sax = sxa[p], say = sya[p], saz = sza[p];
        const float sbx = sxb[p], sby = syb[p], sbz = szb[p];
        const float bax = bxa[p], bay = bya[p], baz = bza[p];
        const float bbx = bxb[p], bby = byb[p], bbz = bzb[p];
        const float tqax = say * baz - saz * bay, tqay = saz * bax - sax * baz, tqaz = sax * bay - say * bax;
        const float tqbx = sby * bbz - sbz * bby, tqby = sbz * bbx - sbx * bbz, tqbz = sbx * bby - sby * bbx;
        const float sba = sax * bax + say * bay + saz * baz;
        const float sbb = sbx * bbx + sby * bby + sbz * bbz;
        const float q1a = sax * sax - say * say, q1b = sbx * sbx - sby * sby;
        const float q2a = 2.0f * sax * say, q2b = 2.0f * sbx * sby;
        const float tn2a = tqax * tqax + tqay * tqay + tqaz * tqaz;
        const float tn2b = tqbx * tqbx + tqby * tqby + tqbz * tqbz;

        fpp_[size_t(0 * P_ + k) * Np_ + i] = pdec3::kInvSqrt2 * (saz - sbz);
        fpp_[size_t(1 * P_ + k) * Np_ + i] = pdec3::kInvSqrt2 * (baz - bbz);
        fpp_[size_t(2 * P_ + k) * Np_ + i] = pdec3::kInvSqrt2 * (sba + sbb);
        fpp_[size_t(3 * P_ + k) * Np_ + i] = pdec3::kInvSqrt2 * (q1a - q1b);
        fpp_[size_t(4 * P_ + k) * Np_ + i] = pdec3::kInvSqrt2 * (q2a + q2b);
        fpp_[size_t(5 * P_ + k) * Np_ + i] = pdec3::kInvSqrt2 * (tn2a + tn2b);

        fpm_[size_t(0 * P_ + k) * Np_ + i] = pdec3::kInvSqrt2 * (saz + sbz);
        fpm_[size_t(1 * P_ + k) * Np_ + i] = pdec3::kInvSqrt2 * (baz + bbz);
        fpm_[size_t(2 * P_ + k) * Np_ + i] = pdec3::kInvSqrt2 * (sba - sbb);
        fpm_[size_t(3 * P_ + k) * Np_ + i] = pdec3::kInvSqrt2 * (q1a + q1b);
        fpm_[size_t(4 * P_ + k) * Np_ + i] = pdec3::kInvSqrt2 * (q2a - q2b);
        fpm_[size_t(5 * P_ + k) * Np_ + i] = pdec3::kInvSqrt2 * (tn2a - tn2b);

        fmp_[size_t(0 * P_ + k) * Np_ + i] = pdec3::kInvSqrt2 * (sax + sby);
        fmp_[size_t(1 * P_ + k) * Np_ + i] = pdec3::kInvSqrt2 * (say + sbx);
        fmp_[size_t(2 * P_ + k) * Np_ + i] = pdec3::kInvSqrt2 * (bax + bby);
        fmp_[size_t(3 * P_ + k) * Np_ + i] = pdec3::kInvSqrt2 * (bay + bbx);
        fmp_[size_t(4 * P_ + k) * Np_ + i] = pdec3::kInvSqrt2 * (tqax + tqby);
        fmp_[size_t(5 * P_ + k) * Np_ + i] = pdec3::kInvSqrt2 * (tqay + tqbx);

        fmm_[size_t(0 * P_ + k) * Np_ + i] = pdec3::kInvSqrt2 * (sax - sby);
        fmm_[size_t(1 * P_ + k) * Np_ + i] = pdec3::kInvSqrt2 * (say - sbx);
        fmm_[size_t(2 * P_ + k) * Np_ + i] = pdec3::kInvSqrt2 * (bax - bby);
        fmm_[size_t(3 * P_ + k) * Np_ + i] = pdec3::kInvSqrt2 * (bay - bbx);
        fmm_[size_t(4 * P_ + k) * Np_ + i] = pdec3::kInvSqrt2 * (tqax - tqby);
        fmm_[size_t(5 * P_ + k) * Np_ + i] = pdec3::kInvSqrt2 * (tqay - tqbx);
      }
    }
    for (int i = 0; i < N_; ++i) {
      const uint8_t t = ct[i];
      fpp_[size_t(6 * P_ + 0) * Np_ + i] = (t != 2) ? 1.0f : 0.0f;
      fpp_[size_t(6 * P_ + 1) * Np_ + i] = (t == 2) ? 1.0f : 0.0f;
      fpm_[size_t(6 * P_ + 0) * Np_ + i] = (t == 0) ? 1.0f : (t == 1 ? -1.0f : 0.0f);
    }
    MatmulBiasPacked32Avx2(fm_->st_Wpp32.data(), mdl.st_Wpp.data(), mdl.st_bpp.data(), De_h_, cf.Fpp(), fpp_, Nw_, Np_, u_);
    MatmulPacked32Avx2(fm_->st_Wpm32.data(), mdl.st_Wpm.data(), De_h_, cf.Fpm(), fpm_, Nw_, Np_, u_ + size_t(De_h_) * Np_, false);
    MatmulPacked32Avx2(fm_->st_Wmp32.data(), mdl.st_Wmp.data(), Do_h_, cf.Fmp(), fmp_, Nw_, Np_, u_ + size_t(De_) * Np_, false);
    MatmulPacked32Avx2(fm_->st_Wmm32.data(), mdl.st_Wmm.data(), Do_h_, cf.Fmm(), fmm_, Nw_, Np_, u_ + size_t(De_ + Do_h_) * Np_, false);
  }

  // ---- 3. Catcher Primitives ----
  // 100% sequential c-outer RMSNorm (eliminates stride-576B L1d thrashing on Dtot=112..144; 0.00e+00 bit-exact!)
  inline void RmsAllAvx2(const float* __restrict src, const float* __restrict g, float* __restrict dst) noexcept {
    const __m256 invD = _mm256_set1_ps(1.0f / float(Dtot_));
    const __m256 eps = _mm256_set1_ps(1e-6f);
    const __m256 half = _mm256_set1_ps(0.5f), three = _mm256_set1_ps(3.0f);
    std::memset(inv_rms_, 0, sizeof(float) * size_t(Nw_));
    for (int c = 0; c < Dtot_; ++c) {
      const float* sc = src + size_t(c) * Np_;
      int v = 0;
      for (; v + 32 <= Nw_; v += 32) {
        const __m256 a0 = _mm256_load_ps(sc + v), a1 = _mm256_load_ps(sc + v + 8);
        const __m256 a2 = _mm256_load_ps(sc + v + 16), a3 = _mm256_load_ps(sc + v + 24);
        _mm256_store_ps(inv_rms_ + v,      _mm256_fmadd_ps(a0, a0, _mm256_load_ps(inv_rms_ + v)));
        _mm256_store_ps(inv_rms_ + v + 8,  _mm256_fmadd_ps(a1, a1, _mm256_load_ps(inv_rms_ + v + 8)));
        _mm256_store_ps(inv_rms_ + v + 16, _mm256_fmadd_ps(a2, a2, _mm256_load_ps(inv_rms_ + v + 16)));
        _mm256_store_ps(inv_rms_ + v + 24, _mm256_fmadd_ps(a3, a3, _mm256_load_ps(inv_rms_ + v + 24)));
      }
      for (; v < Nw_; v += 8) {
        const __m256 a = _mm256_load_ps(sc + v);
        _mm256_store_ps(inv_rms_ + v, _mm256_fmadd_ps(a, a, _mm256_load_ps(inv_rms_ + v)));
      }
    }
    for (int v = 0; v < Nw_; v += 8) {
      const __m256 x = _mm256_fmadd_ps(_mm256_load_ps(inv_rms_ + v), invD, eps);
      __m256 r = _mm256_rsqrt_ps(x);
      r = _mm256_mul_ps(_mm256_mul_ps(half, r), _mm256_fnmadd_ps(_mm256_mul_ps(x, r), r, three));
      _mm256_store_ps(inv_rms_ + v, r);
    }
    for (int c = 0; c < Dtot_; ++c) {
      const __m256 gc = _mm256_set1_ps(g[c]);
      const float* sc = src + size_t(c) * Np_;
      float* dc = dst + size_t(c) * Np_;
      int v = 0;
      for (; v + 32 <= Nw_; v += 32) {
        _mm256_store_ps(dc + v,      _mm256_mul_ps(_mm256_load_ps(sc + v),      _mm256_mul_ps(_mm256_load_ps(inv_rms_ + v), gc)));
        _mm256_store_ps(dc + v + 8,  _mm256_mul_ps(_mm256_load_ps(sc + v + 8),  _mm256_mul_ps(_mm256_load_ps(inv_rms_ + v + 8), gc)));
        _mm256_store_ps(dc + v + 16, _mm256_mul_ps(_mm256_load_ps(sc + v + 16), _mm256_mul_ps(_mm256_load_ps(inv_rms_ + v + 16), gc)));
        _mm256_store_ps(dc + v + 24, _mm256_mul_ps(_mm256_load_ps(sc + v + 24), _mm256_mul_ps(_mm256_load_ps(inv_rms_ + v + 24), gc)));
      }
      for (; v < Nw_; v += 8)
        _mm256_store_ps(dc + v, _mm256_mul_ps(_mm256_load_ps(sc + v), _mm256_mul_ps(_mm256_load_ps(inv_rms_ + v), gc)));
    }
  }

  // Fused 100% sequential c-outer Pre-tick Tether (X = (1-alpha)*X + alpha*u) + RMSNorm -> dst
  inline void TetherRmsAllAvx2(float* __restrict X, const float* __restrict u,
                               const float* __restrict alpha, const float* __restrict g,
                               float* __restrict dst) noexcept {
    const __m256 invD = _mm256_set1_ps(1.0f / float(Dtot_));
    const __m256 eps = _mm256_set1_ps(1e-6f);
    const __m256 half = _mm256_set1_ps(0.5f), three = _mm256_set1_ps(3.0f);
    std::memset(inv_rms_, 0, sizeof(float) * size_t(Nw_));
    for (int c = 0; c < Dtot_; ++c) {
      const float al = alpha[c];
      const __m256 val = _mm256_set1_ps(al), vom = _mm256_set1_ps(1.0f - al);
      float* xc = X + size_t(c) * Np_;
      const float* uc = u + size_t(c) * Np_;
      int v = 0;
      for (; v + 32 <= Nw_; v += 32) {
        const __m256 x0 = _mm256_fmadd_ps(val, _mm256_load_ps(uc + v),      _mm256_mul_ps(vom, _mm256_load_ps(xc + v)));
        const __m256 x1 = _mm256_fmadd_ps(val, _mm256_load_ps(uc + v + 8),  _mm256_mul_ps(vom, _mm256_load_ps(xc + v + 8)));
        const __m256 x2 = _mm256_fmadd_ps(val, _mm256_load_ps(uc + v + 16), _mm256_mul_ps(vom, _mm256_load_ps(xc + v + 16)));
        const __m256 x3 = _mm256_fmadd_ps(val, _mm256_load_ps(uc + v + 24), _mm256_mul_ps(vom, _mm256_load_ps(xc + v + 24)));
        _mm256_store_ps(xc + v, x0); _mm256_store_ps(xc + v + 8, x1); _mm256_store_ps(xc + v + 16, x2); _mm256_store_ps(xc + v + 24, x3);
        _mm256_store_ps(inv_rms_ + v,      _mm256_fmadd_ps(x0, x0, _mm256_load_ps(inv_rms_ + v)));
        _mm256_store_ps(inv_rms_ + v + 8,  _mm256_fmadd_ps(x1, x1, _mm256_load_ps(inv_rms_ + v + 8)));
        _mm256_store_ps(inv_rms_ + v + 16, _mm256_fmadd_ps(x2, x2, _mm256_load_ps(inv_rms_ + v + 16)));
        _mm256_store_ps(inv_rms_ + v + 24, _mm256_fmadd_ps(x3, x3, _mm256_load_ps(inv_rms_ + v + 24)));
      }
      for (; v < Nw_; v += 8) {
        const __m256 x0 = _mm256_fmadd_ps(val, _mm256_load_ps(uc + v), _mm256_mul_ps(vom, _mm256_load_ps(xc + v)));
        _mm256_store_ps(xc + v, x0);
        _mm256_store_ps(inv_rms_ + v, _mm256_fmadd_ps(x0, x0, _mm256_load_ps(inv_rms_ + v)));
      }
    }
    for (int v = 0; v < Nw_; v += 8) {
      const __m256 x = _mm256_fmadd_ps(_mm256_load_ps(inv_rms_ + v), invD, eps);
      __m256 r = _mm256_rsqrt_ps(x);
      r = _mm256_mul_ps(_mm256_mul_ps(half, r), _mm256_fnmadd_ps(_mm256_mul_ps(x, r), r, three));
      _mm256_store_ps(inv_rms_ + v, r);
    }
    for (int c = 0; c < Dtot_; ++c) {
      const __m256 gc = _mm256_set1_ps(g[c]);
      const float* xc = X + size_t(c) * Np_;
      float* dc = dst + size_t(c) * Np_;
      int v = 0;
      for (; v + 32 <= Nw_; v += 32) {
        _mm256_store_ps(dc + v,      _mm256_mul_ps(_mm256_load_ps(xc + v),      _mm256_mul_ps(_mm256_load_ps(inv_rms_ + v), gc)));
        _mm256_store_ps(dc + v + 8,  _mm256_mul_ps(_mm256_load_ps(xc + v + 8),  _mm256_mul_ps(_mm256_load_ps(inv_rms_ + v + 8), gc)));
        _mm256_store_ps(dc + v + 16, _mm256_mul_ps(_mm256_load_ps(xc + v + 16), _mm256_mul_ps(_mm256_load_ps(inv_rms_ + v + 16), gc)));
        _mm256_store_ps(dc + v + 24, _mm256_mul_ps(_mm256_load_ps(xc + v + 24), _mm256_mul_ps(_mm256_load_ps(inv_rms_ + v + 24), gc)));
      }
      for (; v < Nw_; v += 8)
        _mm256_store_ps(dc + v, _mm256_mul_ps(_mm256_load_ps(xc + v), _mm256_mul_ps(_mm256_load_ps(inv_rms_ + v), gc)));
    }
  }

  // Fused 100% sequential c-outer RMSNorm + per-channel mean/sumsq reduction (eliminates 16x stride-576B L2 passes!)
  inline void RmsAllWithStatsAvx2(const float* __restrict src, const float* __restrict g,
                                  float* __restrict dst, float* __restrict mean_out,
                                  float* __restrict rms_out) noexcept {
    const __m256 invD = _mm256_set1_ps(1.0f / float(Dtot_));
    const __m256 eps = _mm256_set1_ps(1e-6f);
    const __m256 half = _mm256_set1_ps(0.5f), three = _mm256_set1_ps(3.0f);
    const __m256 tmask = _mm256_load_ps(tail_mask_);
    const float invN = 1.0f / float(N_);
    std::memset(inv_rms_, 0, sizeof(float) * size_t(Nw_));
    for (int c = 0; c < Dtot_; ++c) {
      const float* sc = src + size_t(c) * Np_;
      int v = 0;
      for (; v + 32 <= Nw_; v += 32) {
        const __m256 a0 = _mm256_load_ps(sc + v), a1 = _mm256_load_ps(sc + v + 8);
        const __m256 a2 = _mm256_load_ps(sc + v + 16), a3 = _mm256_load_ps(sc + v + 24);
        _mm256_store_ps(inv_rms_ + v,      _mm256_fmadd_ps(a0, a0, _mm256_load_ps(inv_rms_ + v)));
        _mm256_store_ps(inv_rms_ + v + 8,  _mm256_fmadd_ps(a1, a1, _mm256_load_ps(inv_rms_ + v + 8)));
        _mm256_store_ps(inv_rms_ + v + 16, _mm256_fmadd_ps(a2, a2, _mm256_load_ps(inv_rms_ + v + 16)));
        _mm256_store_ps(inv_rms_ + v + 24, _mm256_fmadd_ps(a3, a3, _mm256_load_ps(inv_rms_ + v + 24)));
      }
      for (; v < Nw_; v += 8) {
        const __m256 a = _mm256_load_ps(sc + v);
        _mm256_store_ps(inv_rms_ + v, _mm256_fmadd_ps(a, a, _mm256_load_ps(inv_rms_ + v)));
      }
    }
    for (int v = 0; v < Nw_; v += 8) {
      const __m256 x = _mm256_fmadd_ps(_mm256_load_ps(inv_rms_ + v), invD, eps);
      __m256 r = _mm256_rsqrt_ps(x);
      r = _mm256_mul_ps(_mm256_mul_ps(half, r), _mm256_fnmadd_ps(_mm256_mul_ps(x, r), r, three));
      _mm256_store_ps(inv_rms_ + v, r);
    }
    const int last_v = Nw_ - 8;
    for (int c = 0; c < Dtot_; ++c) {
      const __m256 gc = _mm256_set1_ps(g[c]);
      const float* sc = src + size_t(c) * Np_;
      float* dc = dst + size_t(c) * Np_;
      __m256 sm0 = _mm256_setzero_ps(), sm1 = sm0, s20 = sm0, s21 = sm0;
      int v = 0;
      for (; v + 16 <= last_v; v += 16) {
        const __m256 y0 = _mm256_mul_ps(_mm256_mul_ps(_mm256_load_ps(sc + v),     _mm256_load_ps(inv_rms_ + v)),     gc);
        const __m256 y1 = _mm256_mul_ps(_mm256_mul_ps(_mm256_load_ps(sc + v + 8), _mm256_load_ps(inv_rms_ + v + 8)), gc);
        _mm256_store_ps(dc + v, y0); _mm256_store_ps(dc + v + 8, y1);
        sm0 = _mm256_add_ps(sm0, y0); sm1 = _mm256_add_ps(sm1, y1);
        s20 = _mm256_fmadd_ps(y0, y0, s20); s21 = _mm256_fmadd_ps(y1, y1, s21);
      }
      for (; v < last_v; v += 8) {
        const __m256 y = _mm256_mul_ps(_mm256_mul_ps(_mm256_load_ps(sc + v), _mm256_load_ps(inv_rms_ + v)), gc);
        _mm256_store_ps(dc + v, y);
        sm0 = _mm256_add_ps(sm0, y);
        s20 = _mm256_fmadd_ps(y, y, s20);
      }
      {
        const __m256 y = _mm256_mul_ps(_mm256_mul_ps(_mm256_mul_ps(_mm256_load_ps(sc + last_v), _mm256_load_ps(inv_rms_ + last_v)), gc), tmask);
        _mm256_store_ps(dc + last_v, y);
        sm0 = _mm256_add_ps(sm0, y);
        s20 = _mm256_fmadd_ps(y, y, s20);
      }
      if (mean_out) mean_out[c] = HSum256(_mm256_add_ps(sm0, sm1)) * invN;
      rms_out[c] = std::sqrt(HSum256(_mm256_add_ps(s20, s21)) * invN + 1e-6f);
    }
  }

  // Strip-5/6/7 Sequential c-outer Even-Only RMSNorm (computes inv_rms across ALL Dtot channels, stores ONLY 0..De-1!)
  inline void RmsEvenAvx2(const float* __restrict src, const float* __restrict g_e, float* __restrict dst) noexcept {
    const __m256 invD = _mm256_set1_ps(1.0f / float(Dtot_));
    const __m256 eps = _mm256_set1_ps(1e-6f);
    const __m256 half = _mm256_set1_ps(0.5f), three = _mm256_set1_ps(3.0f);
    std::memset(inv_rms_, 0, sizeof(float) * size_t(Nw_));
    for (int c = 0; c < Dtot_; ++c) {
      const float* sc = src + size_t(c) * Np_;
      int v = 0;
      for (; v + 32 <= Nw_; v += 32) {
        const __m256 a0 = _mm256_load_ps(sc + v), a1 = _mm256_load_ps(sc + v + 8);
        const __m256 a2 = _mm256_load_ps(sc + v + 16), a3 = _mm256_load_ps(sc + v + 24);
        _mm256_store_ps(inv_rms_ + v,      _mm256_fmadd_ps(a0, a0, _mm256_load_ps(inv_rms_ + v)));
        _mm256_store_ps(inv_rms_ + v + 8,  _mm256_fmadd_ps(a1, a1, _mm256_load_ps(inv_rms_ + v + 8)));
        _mm256_store_ps(inv_rms_ + v + 16, _mm256_fmadd_ps(a2, a2, _mm256_load_ps(inv_rms_ + v + 16)));
        _mm256_store_ps(inv_rms_ + v + 24, _mm256_fmadd_ps(a3, a3, _mm256_load_ps(inv_rms_ + v + 24)));
      }
      for (; v < Nw_; v += 8) {
        const __m256 a = _mm256_load_ps(sc + v);
        _mm256_store_ps(inv_rms_ + v, _mm256_fmadd_ps(a, a, _mm256_load_ps(inv_rms_ + v)));
      }
    }
    for (int v = 0; v < Nw_; v += 8) {
      const __m256 x = _mm256_fmadd_ps(_mm256_load_ps(inv_rms_ + v), invD, eps);
      __m256 r = _mm256_rsqrt_ps(x);
      r = _mm256_mul_ps(_mm256_mul_ps(half, r), _mm256_fnmadd_ps(_mm256_mul_ps(x, r), r, three));
      _mm256_store_ps(inv_rms_ + v, r);
    }
    for (int c = 0; c < De_; ++c) {
      const __m256 gc = _mm256_set1_ps(g_e[c]);
      const float* sc = src + size_t(c) * Np_;
      float* dc = dst + size_t(c) * Np_;
      int v = 0;
      for (; v + 32 <= Nw_; v += 32) {
        _mm256_store_ps(dc + v,      _mm256_mul_ps(_mm256_load_ps(sc + v),      _mm256_mul_ps(_mm256_load_ps(inv_rms_ + v), gc)));
        _mm256_store_ps(dc + v + 8,  _mm256_mul_ps(_mm256_load_ps(sc + v + 8),  _mm256_mul_ps(_mm256_load_ps(inv_rms_ + v + 8), gc)));
        _mm256_store_ps(dc + v + 16, _mm256_mul_ps(_mm256_load_ps(sc + v + 16), _mm256_mul_ps(_mm256_load_ps(inv_rms_ + v + 16), gc)));
        _mm256_store_ps(dc + v + 24, _mm256_mul_ps(_mm256_load_ps(sc + v + 24), _mm256_mul_ps(_mm256_load_ps(inv_rms_ + v + 24), gc)));
      }
      for (; v < Nw_; v += 8)
        _mm256_store_ps(dc + v, _mm256_mul_ps(_mm256_load_ps(sc + v), _mm256_mul_ps(_mm256_load_ps(inv_rms_ + v), gc)));
    }
  }

  // Strip-5 Fused RMSNorm + Exact 12-Scalar Stage-2 Physical Thermostat Stats + ctx_pm (zero extra memory pass!)
  inline void RmsAllWithPhysStatsAvx2(const float* __restrict src, const float* __restrict g,
                                      float* __restrict dst, float* __restrict ctx_pm_out,
                                      float s2_out[12]) noexcept {
    const __m256 invD = _mm256_set1_ps(1.0f / float(Dtot_));
    const __m256 eps = _mm256_set1_ps(1e-6f);
    const __m256 half = _mm256_set1_ps(0.5f), three = _mm256_set1_ps(3.0f);
    const __m256 tmask = _mm256_load_ps(tail_mask_);
    const float invN = 1.0f / float(N_);
    const int last_v = Nw_ - 8;
    for (int v = 0; v < Nw_; v += 8) {
      __m256 s = _mm256_setzero_ps();
      for (int c = 0; c < Dtot_; ++c) {
        const __m256 a = _mm256_load_ps(src + size_t(c) * Np_ + v);
        s = _mm256_fmadd_ps(a, a, s);
      }
      const __m256 x = _mm256_fmadd_ps(s, invD, eps);
      __m256 r = _mm256_rsqrt_ps(x);
      r = _mm256_mul_ps(_mm256_mul_ps(half, r), _mm256_fnmadd_ps(_mm256_mul_ps(x, r), r, three));
      _mm256_store_ps(inv_rms_ + v, r);
    }

    double x_sq[4] = {0.0, 0.0, 0.0, 0.0};
    double nx_sq[4] = {0.0, 0.0, 0.0, 0.0};
    double ep_m2 = 0.0, em_m2 = 0.0, ep_ma_sum = 0.0;

    for (int c = 0; c < Dtot_; ++c) {
      const int sec = (c < De_h_) ? 0 : (c < De_ ? 1 : (c < De_ + Do_h_ ? 2 : 3));
      const __m256 gc = _mm256_set1_ps(g[c]);
      const float* sc = src + size_t(c) * Np_;
      float* dc = dst + size_t(c) * Np_;
      __m256 x2v = _mm256_setzero_ps(), y2v = x2v, xmv = x2v, ymv = x2v;
      for (int v = 0; v < last_v; v += 8) {
        const __m256 xv = _mm256_load_ps(sc + v);
        const __m256 yv = _mm256_mul_ps(_mm256_mul_ps(xv, _mm256_load_ps(inv_rms_ + v)), gc);
        _mm256_store_ps(dc + v, yv);
        x2v = _mm256_fmadd_ps(xv, xv, x2v);
        y2v = _mm256_fmadd_ps(yv, yv, y2v);
        if (sec < 2) {
          xmv = _mm256_add_ps(xmv, xv);
          if (sec == 1) ymv = _mm256_add_ps(ymv, yv);
        }
      }
      {
        const __m256 xv = _mm256_mul_ps(_mm256_load_ps(sc + last_v), tmask);
        const __m256 yv = _mm256_mul_ps(_mm256_mul_ps(xv, _mm256_load_ps(inv_rms_ + last_v)), gc);
        _mm256_store_ps(dc + last_v, yv);
        x2v = _mm256_fmadd_ps(xv, xv, x2v);
        y2v = _mm256_fmadd_ps(yv, yv, y2v);
        if (sec < 2) {
          xmv = _mm256_add_ps(xmv, xv);
          if (sec == 1) ymv = _mm256_add_ps(ymv, yv);
        }
      }
      x_sq[sec] += double(HSum256(x2v));
      nx_sq[sec] += double(HSum256(y2v));
      if (sec == 0) {
        const float mu = HSum256(xmv) * invN;
        ep_m2 += double(mu) * double(mu);
        ep_ma_sum += double(mu);
      } else if (sec == 1) {
        const float mu = HSum256(xmv) * invN;
        em_m2 += double(mu) * double(mu);
        ctx_pm_out[c - De_h_] = HSum256(ymv) * invN;
      }
    }
    const double inv_deN = 1.0 / double(De_h_ * N_);
    const double inv_doN = 1.0 / double(Do_h_ * N_);
    const float ep_r = std::sqrt(float(x_sq[0] * inv_deN) + 1e-6f);
    const float em_r = std::sqrt(float(x_sq[1] * inv_deN) + 1e-6f);
    const float op_r = std::sqrt(float(x_sq[2] * inv_doN) + 1e-6f);
    const float om_r = std::sqrt(float(x_sq[3] * inv_doN) + 1e-6f);
    const float ee = ep_r * ep_r + em_r * em_r;
    const float oo = op_r * op_r + om_r * om_r;
    s2_out[0] = ep_r;
    s2_out[1] = em_r;
    s2_out[2] = op_r;
    s2_out[3] = om_r;
    s2_out[4] = std::sqrt(float(ep_m2 / double(De_h_)) + 1e-6f);
    s2_out[5] = std::sqrt(float(em_m2 / double(De_h_)) + 1e-6f);
    s2_out[6] = float(ep_ma_sum / double(De_h_));
    s2_out[7] = ee / (ee + oo + 1e-6f);
    s2_out[8]  = std::sqrt(float(nx_sq[0] * inv_deN) + 1e-6f);
    s2_out[9]  = std::sqrt(float(nx_sq[1] * inv_deN) + 1e-6f);
    s2_out[10] = std::sqrt(float(nx_sq[2] * inv_doN) + 1e-6f);
    s2_out[11] = std::sqrt(float(nx_sq[3] * inv_doN) + 1e-6f);
  }

  // Zero-gather, zero-branch 2-ring Hex DW + Flip + Dirac Skew-Gradient (hoisted kernel constants!)
  void SpatialBlockAvx2(const float* __restrict src, int ch_cnt,
                        const float* __restrict dw, const float* __restrict fl,
                        const float* __restrict drmp, const float* __restrict drmm,
                        float* __restrict out_same, float* __restrict out_flip,
                        float* __restrict out_gmp, float* __restrict out_gmm) noexcept {
    const int R = fm_->R, C = fm_->C, PC = fm_->PC;
    const int d0 = fm_->disp_off[0], d1 = fm_->disp_off[1], d2 = fm_->disp_off[2];
    const int d3 = fm_->disp_off[3], d4 = fm_->disp_off[4], d5 = fm_->disp_off[5];
    for (int ch = 0; ch < ch_cnt; ++ch) {
      const float* xc = src + size_t(ch) * Np_;
      if (C >= 8 && C <= 16) {
        for (int r = 0; r < R; ++r) {
          float* dst_r = dw_in_ + (r + 2) * PC + 2;
          const float* src_r = xc + r * C;
          _mm256_storeu_ps(dst_r, _mm256_loadu_ps(src_r));
          _mm256_storeu_ps(dst_r + (C - 8), _mm256_loadu_ps(src_r + (C - 8)));
        }
      } else {
        for (int r = 0; r < R; ++r) std::memcpy(dw_in_ + (r + 2) * PC + 2, xc + r * C, sizeof(float) * C);
      }

      const float* kd = dw + size_t(ch) * 5;
      const float* kf = fl + size_t(ch) * 2;
      const float* kmp = drmp + size_t(ch) * 3;
      const float* kmm = drmm + size_t(ch) * 3;
      const __m256 vkd0 = _mm256_set1_ps(kd[0]), vkd1 = _mm256_set1_ps(kd[1]);
      const __m256 vkd2 = _mm256_set1_ps(kd[2]), vkd3 = _mm256_set1_ps(kd[3]), vkd4 = _mm256_set1_ps(kd[4]);
      const __m256 vkf0 = _mm256_set1_ps(kf[0]), vkf1 = _mm256_set1_ps(kf[1]);
      const __m256 vkmp0 = _mm256_set1_ps(kmp[0]), vkmp1 = _mm256_set1_ps(kmp[1]), vkmp2 = _mm256_set1_ps(kmp[2]);
      const __m256 vkmm0 = _mm256_set1_ps(kmm[0]), vkmm1 = _mm256_set1_ps(kmm[1]), vkmm2 = _mm256_set1_ps(kmm[2]);
      float* ys = out_same + size_t(ch) * Np_;
      float* yf = out_flip + size_t(ch) * Np_;
      float* ymp = out_gmp + size_t(ch) * Np_;
      float* ymm = out_gmm + size_t(ch) * Np_;
      auto eval8 = [&](int p, int dst_off) {
        const float* base = dw_in_ + p;
        __m256 rs = _mm256_mul_ps(vkd0, _mm256_loadu_ps(base));
        const __m256 a0 = _mm256_loadu_ps(base + d0), b0 = _mm256_loadu_ps(base - d0);
        const __m256 a1 = _mm256_loadu_ps(base + d1), b1 = _mm256_loadu_ps(base - d1);
        const __m256 S0 = _mm256_add_ps(a0, b0), S1 = _mm256_add_ps(a1, b1);
        const __m256 D0 = _mm256_sub_ps(a0, b0), D1 = _mm256_sub_ps(a1, b1);
        rs = _mm256_fmadd_ps(vkd1, _mm256_add_ps(S0, S1), rs);
        __m256 rf  = _mm256_mul_ps(vkf0,  _mm256_sub_ps(S0, S1));
        __m256 rmp = _mm256_mul_ps(vkmp0, _mm256_add_ps(D0, D1));
        __m256 rmm = _mm256_mul_ps(vkmm0, _mm256_sub_ps(D0, D1));
        {
          const __m256 a2 = _mm256_loadu_ps(base + d2), b2 = _mm256_loadu_ps(base - d2);
          rs  = _mm256_fmadd_ps(vkd2,  _mm256_add_ps(a2, b2), rs);
          rmm = _mm256_fmadd_ps(vkmm1, _mm256_sub_ps(a2, b2), rmm);
        }
        {
          const __m256 a3 = _mm256_loadu_ps(base + d3), b3 = _mm256_loadu_ps(base - d3);
          rs  = _mm256_fmadd_ps(vkd3,  _mm256_add_ps(a3, b3), rs);
          rmp = _mm256_fmadd_ps(vkmp1, _mm256_sub_ps(a3, b3), rmp);
        }
        {
          const __m256 a4 = _mm256_loadu_ps(base + d4), b4 = _mm256_loadu_ps(base - d4);
          const __m256 a5 = _mm256_loadu_ps(base + d5), b5 = _mm256_loadu_ps(base - d5);
          const __m256 S4 = _mm256_add_ps(a4, b4), S5 = _mm256_add_ps(a5, b5);
          const __m256 D4 = _mm256_sub_ps(a4, b4), D5 = _mm256_sub_ps(a5, b5);
          rs  = _mm256_fmadd_ps(vkd4,  _mm256_add_ps(S4, S5), rs);
          rf  = _mm256_fmadd_ps(vkf1,  _mm256_sub_ps(S4, S5), rf);
          rmp = _mm256_fmadd_ps(vkmp2, _mm256_sub_ps(D4, D5), rmp);
          rmm = _mm256_fmadd_ps(vkmm2, _mm256_add_ps(D4, D5), rmm);
        }
        _mm256_storeu_ps(ys + dst_off, rs);
        _mm256_storeu_ps(yf + dst_off, rf);
        _mm256_storeu_ps(ymp + dst_off, rmp);
        _mm256_storeu_ps(ymm + dst_off, rmm);
      };

      if (C >= 8) {
        for (int r = 0; r < R; ++r) {
          const int p_row = (r + 2) * PC + 2;
          const int d_row = r * C;
          int c = 0;
          for (; c + 8 <= C; c += 8) eval8(p_row + c, d_row + c);
          if (c < C) eval8(p_row + (C - 8), d_row + (C - 8));
        }
      } else {
        for (int r = 0; r < R; ++r) {
          for (int c = 0; c < C; ++c) {
            const int p = (r + 2) * PC + (c + 2);
            const int i = r * C + c;
            const float S0 = dw_in_[p + d0] + dw_in_[p - d0], D0 = dw_in_[p + d0] - dw_in_[p - d0];
            const float S1 = dw_in_[p + d1] + dw_in_[p - d1], D1 = dw_in_[p + d1] - dw_in_[p - d1];
            const float S2 = dw_in_[p + d2] + dw_in_[p - d2], D2 = dw_in_[p + d2] - dw_in_[p - d2];
            const float S3 = dw_in_[p + d3] + dw_in_[p - d3], D3 = dw_in_[p + d3] - dw_in_[p - d3];
            const float S4 = dw_in_[p + d4] + dw_in_[p - d4], D4 = dw_in_[p + d4] - dw_in_[p - d4];
            const float S5 = dw_in_[p + d5] + dw_in_[p - d5], D5 = dw_in_[p + d5] - dw_in_[p - d5];
            ys[i] = kd[0] * dw_in_[p] + kd[1] * (S0 + S1) + kd[2] * S2 + kd[3] * S3 + kd[4] * (S4 + S5);
            yf[i] = kf[0] * (S0 - S1) + kf[1] * (S4 - S5);
            ymp[i] = kmp[0] * (D0 + D1) + kmp[1] * D3 + kmp[2] * (D4 - D5);
            ymm[i] = kmm[0] * (D0 - D1) + kmm[1] * D2 + kmm[2] * (D4 + D5);
          }
        }
      }
    }
  }

  template <int MR>
  inline void ScoreBlock(const float* __restrict qh, const float* __restrict kh, const float* __restrict bh,
                         int i0, float* __restrict S, float* __restrict mx_out) noexcept {
    if (dh_ == 2) {
      if constexpr (MR <= 4) {
        // ZERO-SPILL register-resident dh==2 ScoreBlock: q0[MR]+q1[MR]+mxb[MR]+k0+k1+s <= 15 YMMs!
        __m256 q0[MR], q1[MR], mxb[MR];
        const __m256 ninf = _mm256_set1_ps(-1e30f);
        for (int r = 0; r < MR; ++r) {
          q0[r] = _mm256_broadcast_ss(qh + i0 + r);
          q1[r] = _mm256_broadcast_ss(qh + Np_ + i0 + r);
          mxb[r] = ninf;
        }
        for (int j = 0; j < Nw_; j += 8) {
          const __m256 k0 = _mm256_load_ps(kh + j);
          const __m256 k1 = _mm256_load_ps(kh + Np_ + j);
          for (int r = 0; r < MR; ++r) {
            const __m256 s = _mm256_fmadd_ps(q1[r], k1, _mm256_fmadd_ps(q0[r], k0, _mm256_loadu_ps(bh + size_t(i0 + r) * Np_ + j)));
            _mm256_store_ps(S + size_t(r) * Np_ + j, s);
            mxb[r] = _mm256_max_ps(mxb[r], s);
          }
        }
        for (int r = 0; r < MR; ++r) mx_out[r] = HMax256(mxb[r]);
        return;
      } else {
        alignas(32) float mxb[MR][8];
        const __m256 ninf = _mm256_set1_ps(-1e30f);
        for (int r = 0; r < MR; ++r) _mm256_store_ps(mxb[r], ninf);
        __m256 q0[MR], q1[MR];
        for (int r = 0; r < MR; ++r) {
          q0[r] = _mm256_broadcast_ss(qh + i0 + r);
          q1[r] = _mm256_broadcast_ss(qh + Np_ + i0 + r);
        }
        for (int j = 0; j < Nw_; j += 16) {
          const __m256 k00 = _mm256_load_ps(kh + j), k01 = _mm256_load_ps(kh + j + 8);
          const __m256 k10 = _mm256_load_ps(kh + Np_ + j), k11 = _mm256_load_ps(kh + Np_ + j + 8);
          for (int r = 0; r < MR; ++r) {
            const float* br = bh + size_t(i0 + r) * Np_ + j;
            __m256 s0 = _mm256_fmadd_ps(q1[r], k10, _mm256_fmadd_ps(q0[r], k00, _mm256_loadu_ps(br)));
            __m256 s1 = _mm256_fmadd_ps(q1[r], k11, _mm256_fmadd_ps(q0[r], k01, _mm256_loadu_ps(br + 8)));
            _mm256_store_ps(S + size_t(r) * Np_ + j, s0);
            _mm256_store_ps(S + size_t(r) * Np_ + j + 8, s1);
            _mm256_store_ps(mxb[r], _mm256_max_ps(_mm256_load_ps(mxb[r]), _mm256_max_ps(s0, s1)));
          }
        }
        for (int r = 0; r < MR; ++r) mx_out[r] = HMax256(_mm256_load_ps(mxb[r]));
        return;
      }
    }
    alignas(32) float mxb[MR][8];
    const __m256 ninf = _mm256_set1_ps(-1e30f);
    for (int r = 0; r < MR; ++r) _mm256_store_ps(mxb[r], ninf);
    int j = 0;
    for (; j + 16 <= Nw_; j += 16) {
      __m256 s0[MR], s1[MR];
      for (int r = 0; r < MR; ++r) {
        const float* br = bh + size_t(i0 + r) * Np_ + j;
        s0[r] = _mm256_loadu_ps(br);
        s1[r] = _mm256_loadu_ps(br + 8);
      }
      for (int d = 0; d < dh_; ++d) {
        const float* kd = kh + size_t(d) * Np_ + j;
        const __m256 k0 = _mm256_load_ps(kd);
        const __m256 k1 = _mm256_load_ps(kd + 8);
        const float* qd = qh + size_t(d) * Np_ + i0;
        for (int r = 0; r < MR; ++r) {
          const __m256 vr = _mm256_broadcast_ss(qd + r);
          s0[r] = _mm256_fmadd_ps(vr, k0, s0[r]);
          s1[r] = _mm256_fmadd_ps(vr, k1, s1[r]);
        }
      }
      for (int r = 0; r < MR; ++r) {
        _mm256_store_ps(S + size_t(r) * Np_ + j, s0[r]);
        _mm256_store_ps(S + size_t(r) * Np_ + j + 8, s1[r]);
        _mm256_store_ps(mxb[r], _mm256_max_ps(_mm256_load_ps(mxb[r]), _mm256_max_ps(s0[r], s1[r])));
      }
    }
    for (; j < Nw_; j += 8) {
      __m256 s0[MR];
      for (int r = 0; r < MR; ++r) s0[r] = _mm256_loadu_ps(bh + size_t(i0 + r) * Np_ + j);
      for (int d = 0; d < dh_; ++d) {
        const __m256 k0 = _mm256_load_ps(kh + size_t(d) * Np_ + j);
        const float* qd = qh + size_t(d) * Np_ + i0;
        for (int r = 0; r < MR; ++r) s0[r] = _mm256_fmadd_ps(_mm256_broadcast_ss(qd + r), k0, s0[r]);
      }
      for (int r = 0; r < MR; ++r) {
        _mm256_store_ps(S + size_t(r) * Np_ + j, s0[r]);
        _mm256_store_ps(mxb[r], _mm256_max_ps(_mm256_load_ps(mxb[r]), s0[r]));
      }
    }
    for (int r = 0; r < MR; ++r) mx_out[r] = HMax256(_mm256_load_ps(mxb[r]));
  }

  // Packed-vo_pair AV for dve==8 && dvo==4 (25% fewer AV FMAs! Optional fused a+b sum/diff emit!)
  template <int MR, bool FuseSD>
  inline void AvBlockFusedEO84(const float* __restrict W, const float* __restrict VpE,
                               const float* __restrict VpO, const float* __restrict invz,
                               float* __restrict aeh, float* __restrict beh,
                               float* __restrict aoh, float* __restrict boh, int i0) noexcept {
    __m256 ae[MR], ao[MR];
    for (int r = 0; r < MR; ++r) { ae[r] = _mm256_setzero_ps(); ao[r] = _mm256_setzero_ps(); }
    int j = 0;
    for (; j + 2 <= N_; j += 2) {
      const __m256 ve0 = _mm256_load_ps(VpE + size_t(j) * 8);
      const __m256 ve1 = _mm256_load_ps(VpE + size_t(j + 1) * 8);
      const __m256 vop = _mm256_load_ps(VpO + size_t(j >> 1) * 8);
      for (int r = 0; r < MR; ++r) {
        const float* wr = W + size_t(r) * Np_ + j;
        const __m256 w0 = _mm256_broadcast_ss(wr);
        const __m256 w1 = _mm256_broadcast_ss(wr + 1);
        const __m256 w01 = _mm256_insertf128_ps(w0, _mm256_castps256_ps128(w1), 1);
        ae[r] = _mm256_fmadd_ps(w0, ve0, ae[r]);
        ae[r] = _mm256_fmadd_ps(w1, ve1, ae[r]);
        ao[r] = _mm256_fmadd_ps(w01, vop, ao[r]);
      }
    }
    if (j < N_) {
      const __m256 ve0 = _mm256_load_ps(VpE + size_t(j) * 8);
      const __m256 vop = _mm256_load_ps(VpO + size_t(j >> 1) * 8);
      for (int r = 0; r < MR; ++r) {
        const __m256 w0 = _mm256_broadcast_ss(W + size_t(r) * Np_ + j);
        const __m256 w00 = _mm256_insertf128_ps(w0, _mm_setzero_ps(), 1);
        ae[r] = _mm256_fmadd_ps(w0, ve0, ae[r]);
        ao[r] = _mm256_fmadd_ps(w00, vop, ao[r]);
      }
    }
    alignas(32) float be[MR][8];
    alignas(16) float bo[MR][4];
    for (int r = 0; r < MR; ++r) {
      const __m256 iz = _mm256_set1_ps(invz[r]);
      _mm256_store_ps(be[r], _mm256_mul_ps(ae[r], iz));
      const __m128 ao4 = _mm_add_ps(_mm256_castps256_ps128(ao[r]), _mm256_extractf128_ps(ao[r], 1));
      _mm_store_ps(bo[r], _mm_mul_ps(ao4, _mm_set1_ps(invz[r])));
    }
    if constexpr (!FuseSD) {
      for (int dd = 0; dd < 8; ++dd) {
        float* dst = aeh + size_t(dd) * Np_ + i0;
        for (int r = 0; r < MR; ++r) dst[r] = be[r][dd];
      }
      for (int dd = 0; dd < 4; ++dd) {
        float* dst = aoh + size_t(dd) * Np_ + i0;
        for (int r = 0; r < MR; ++r) dst[r] = bo[r][dd];
      }
    } else {
      for (int dd = 0; dd < 8; ++dd) {
        float* sa = aeh + size_t(dd) * Np_ + i0;
        float* db = beh + size_t(dd) * Np_ + i0;
        for (int r = 0; r < MR; ++r) {
          const float va = sa[r], vb = be[r][dd];
          sa[r] = va + vb; db[r] = va - vb;
        }
      }
      for (int dd = 0; dd < 4; ++dd) {
        float* sa = aoh + size_t(dd) * Np_ + i0;
        float* db = boh + size_t(dd) * Np_ + i0;
        for (int r = 0; r < MR; ++r) {
          const float va = sa[r], vb = bo[r][dd];
          sa[r] = va + vb; db[r] = va - vb;
        }
      }
    }
  }

  // Fused single-cache-line AV for general dve<=8 && dvo<=8
  template <int MR>
  inline void AvBlockFusedEO(const float* __restrict W, const float* __restrict VpEO,
                             const float* __restrict invz, float* __restrict aeh, float* __restrict aoh,
                             int i0) noexcept {
    __m256 ae[MR], ao[MR];
    for (int r = 0; r < MR; ++r) { ae[r] = _mm256_setzero_ps(); ao[r] = _mm256_setzero_ps(); }
    for (int j = 0; j < N_; ++j) {
      const float* vp = VpEO + size_t(j) * 16;
      const __m256 ve = _mm256_load_ps(vp);
      const __m256 vo = _mm256_load_ps(vp + 8);
      for (int r = 0; r < MR; ++r) {
        const __m256 w = _mm256_broadcast_ss(W + size_t(r) * Np_ + j);
        ae[r] = _mm256_fmadd_ps(w, ve, ae[r]);
        ao[r] = _mm256_fmadd_ps(w, vo, ao[r]);
      }
    }
    alignas(32) float be[MR][8], bo[MR][8];
    for (int r = 0; r < MR; ++r) {
      const __m256 iz = _mm256_set1_ps(invz[r]);
      _mm256_store_ps(be[r], _mm256_mul_ps(ae[r], iz));
      _mm256_store_ps(bo[r], _mm256_mul_ps(ao[r], iz));
    }
    for (int dd = 0; dd < dve_; ++dd) {
      float* dst = aeh + size_t(dd) * Np_ + i0;
      for (int r = 0; r < MR; ++r) dst[r] = be[r][dd];
    }
    for (int dd = 0; dd < dvo_; ++dd) {
      float* dst = aoh + size_t(dd) * Np_ + i0;
      for (int r = 0; r < MR; ++r) dst[r] = bo[r][dd];
    }
  }

  template <int MR>
  inline void AvBlock(const float* __restrict W, const float* __restrict Vp, int vp_stride, int d0, int dlim,
                      const float* __restrict invz, float* __restrict out, int i0) noexcept {
    __m256 acc[MR];
    for (int r = 0; r < MR; ++r) acc[r] = _mm256_setzero_ps();
    int j = 0;
    for (; j + 2 <= N_; j += 2) {
      const __m256 v0 = _mm256_load_ps(Vp + size_t(j) * vp_stride + d0);
      const __m256 v1 = _mm256_load_ps(Vp + size_t(j + 1) * vp_stride + d0);
      for (int r = 0; r < MR; ++r) {
        acc[r] = _mm256_fmadd_ps(_mm256_broadcast_ss(W + size_t(r) * Np_ + j), v0, acc[r]);
        acc[r] = _mm256_fmadd_ps(_mm256_broadcast_ss(W + size_t(r) * Np_ + j + 1), v1, acc[r]);
      }
    }
    if (j < N_) {
      const __m256 v0 = _mm256_load_ps(Vp + size_t(j) * vp_stride + d0);
      for (int r = 0; r < MR; ++r) acc[r] = _mm256_fmadd_ps(_mm256_broadcast_ss(W + size_t(r) * Np_ + j), v0, acc[r]);
    }
    alignas(32) float buf[MR][8];
    for (int r = 0; r < MR; ++r) _mm256_store_ps(buf[r], _mm256_mul_ps(acc[r], _mm256_set1_ps(invz[r])));
    for (int dd = 0; dd < dlim; ++dd) {
      float* dst = out + size_t(d0 + dd) * Np_ + i0;
      for (int r = 0; r < MR; ++r) dst[r] = buf[r][dd];
    }
  }

  // 4-way ILP unrolled SoftmaxRow with exact tail_mask_ zeroing for j >= N_
  inline float SoftmaxRow(float* __restrict pr, float mx_scalar) noexcept {
    const int last_v = Nw_ - 8;
    const __m256 mx = _mm256_set1_ps(mx_scalar);
    __m256 z0 = _mm256_setzero_ps(), z1 = z0, z2 = z0, z3 = z0;
    int jj = 0;
    for (; jj + 32 <= last_v; jj += 32) {
      const __m256 e0 = Exp2Neg256(_mm256_sub_ps(_mm256_load_ps(pr + jj + 0),  mx));
      const __m256 e1 = Exp2Neg256(_mm256_sub_ps(_mm256_load_ps(pr + jj + 8),  mx));
      const __m256 e2 = Exp2Neg256(_mm256_sub_ps(_mm256_load_ps(pr + jj + 16), mx));
      const __m256 e3 = Exp2Neg256(_mm256_sub_ps(_mm256_load_ps(pr + jj + 24), mx));
      _mm256_store_ps(pr + jj + 0,  e0); _mm256_store_ps(pr + jj + 8,  e1);
      _mm256_store_ps(pr + jj + 16, e2); _mm256_store_ps(pr + jj + 24, e3);
      z0 = _mm256_add_ps(z0, e0); z1 = _mm256_add_ps(z1, e1);
      z2 = _mm256_add_ps(z2, e2); z3 = _mm256_add_ps(z3, e3);
    }
    for (; jj < last_v; jj += 8) {
      const __m256 e0 = Exp2Neg256(_mm256_sub_ps(_mm256_load_ps(pr + jj), mx));
      _mm256_store_ps(pr + jj, e0);
      z0 = _mm256_add_ps(z0, e0);
    }
    {
      const __m256 e0 = _mm256_mul_ps(Exp2Neg256(_mm256_sub_ps(_mm256_load_ps(pr + last_v), mx)), _mm256_load_ps(tail_mask_));
      _mm256_store_ps(pr + last_v, e0);
      z0 = _mm256_add_ps(z0, e0);
    }
    const float zs = HSum256(_mm256_add_ps(_mm256_add_ps(z0, z1), _mm256_add_ps(z2, z3)));
    return 1.0f / zs;
  }

  // Transposed-24Q Attention for DH in {2,4,8} & (dve%4==0, dvo%4==0) (covers v4/v5 AND v6-Wide dh=4,dve=16,dvo=8!):
  //   - ZERO vpack transpose (reads veh/voh directly!)
  //   - ZERO HMax256 / HSum256 / scalar 1/z (vector RcpNr256 over 8 queries at once!)
  //   - ZERO padded-key Exp2 waste (strictly j=0..N-1!)
  //   - Pure 4x3 GEMM AV across 24 queries x 4 dims (100% SIMD utilization on both ve & vo!)
  //   - Direct aligned 8-wide stores + fused AVX2 (a+b)/(a-b) on b-heads!
  template <bool FuseSD, int DH>
  void RunHeadsAvx2T24(const float* Q, const float* K, const float* VE, const float* VO,
                       const float* bias_T, const float* bias_pad,
                       float* AE, float* BE, float* AO, float* BO) noexcept {
    const int NB = Nw_ / 8;
    for (int h = 0; h < Hp_; ++h) {
      const float* bhT = bias_T + size_t(h) * NB * N_ * 8;
      const float* bhP = bias_pad + size_t(h) * N_ * Np_;
      const float* qh = Q + size_t(h * DH) * Np_;
      const float* kh = K + size_t(h * DH) * Np_;
      const float* veh = VE + size_t(h * dve_) * Np_;
      const float* voh = (VO && dvo_ > 0) ? (VO + size_t(h * dvo_) * Np_) : nullptr;
      float* aeh = AE + size_t(h * dve_) * Np_;
      float* beh = BE ? (BE + size_t(h * dve_) * Np_) : nullptr;
      float* aoh = (AO && dvo_ > 0) ? (AO + size_t(h * dvo_) * Np_) : nullptr;
      float* boh = (BO && dvo_ > 0) ? (BO + size_t(h * dvo_) * Np_) : nullptr;

      int ib0 = 0;
      const __m256 vmagic = _mm256_set1_ps(12582912.0f + 127.0f);
      const __m256 v80 = _mm256_set1_ps(80.0f);
      // 32-query blocks (4 passes on 11x11 -> ZERO scalar tail i=120! 2x32 + 1x24 on 9x9 -> ZERO tail!)
      for (; ib0 + 4 <= NB; ib0 += 4) {
        const int i = ib0 * 8;
        const float* b0 = bhT + size_t(ib0 + 0) * N_ * 8;
        const float* b1 = bhT + size_t(ib0 + 1) * N_ * 8;
        const float* b2 = bhT + size_t(ib0 + 2) * N_ * 8;
        const float* b3 = bhT + size_t(ib0 + 3) * N_ * 8;

        __m256 mx0 = _mm256_set1_ps(-1e30f), mx1 = mx0, mx2 = mx0, mx3 = mx0;
        if constexpr (DH == 2) {
          const __m256 q00 = _mm256_load_ps(qh + i + 0),  q10 = _mm256_load_ps(qh + Np_ + i + 0);
          const __m256 q01 = _mm256_load_ps(qh + i + 8),  q11 = _mm256_load_ps(qh + Np_ + i + 8);
          const __m256 q02 = _mm256_load_ps(qh + i + 16), q12 = _mm256_load_ps(qh + Np_ + i + 16);
          const __m256 q03 = _mm256_load_ps(qh + i + 24), q13 = _mm256_load_ps(qh + Np_ + i + 24);
          for (int j = 0; j < N_; ++j) {
            const __m256 k0 = _mm256_broadcast_ss(kh + j);
            const __m256 k1 = _mm256_broadcast_ss(kh + Np_ + j);
            const __m256 s0 = _mm256_fmadd_ps(q10, k1, _mm256_fmadd_ps(q00, k0, _mm256_loadu_ps(b0 + size_t(j) * 8)));
            const __m256 s1 = _mm256_fmadd_ps(q11, k1, _mm256_fmadd_ps(q01, k0, _mm256_loadu_ps(b1 + size_t(j) * 8)));
            const __m256 s2 = _mm256_fmadd_ps(q12, k1, _mm256_fmadd_ps(q02, k0, _mm256_loadu_ps(b2 + size_t(j) * 8)));
            const __m256 s3 = _mm256_fmadd_ps(q13, k1, _mm256_fmadd_ps(q03, k0, _mm256_loadu_ps(b3 + size_t(j) * 8)));
            float* dst = att_T24_ + size_t(j) * 32;
            _mm256_store_ps(dst + 0, s0); _mm256_store_ps(dst + 8, s1); _mm256_store_ps(dst + 16, s2); _mm256_store_ps(dst + 24, s3);
            mx0 = _mm256_max_ps(mx0, s0); mx1 = _mm256_max_ps(mx1, s1); mx2 = _mm256_max_ps(mx2, s2); mx3 = _mm256_max_ps(mx3, s3);
          }
        } else {
          alignas(32) float qt[DH][32];
          for (int d = 0; d < DH; ++d) {
            const float* qd = qh + size_t(d) * Np_ + i;
            _mm256_store_ps(qt[d] + 0,  _mm256_load_ps(qd + 0));
            _mm256_store_ps(qt[d] + 8,  _mm256_load_ps(qd + 8));
            _mm256_store_ps(qt[d] + 16, _mm256_load_ps(qd + 16));
            _mm256_store_ps(qt[d] + 24, _mm256_load_ps(qd + 24));
          }
          for (int j = 0; j < N_; ++j) {
            __m256 s0 = _mm256_loadu_ps(b0 + size_t(j) * 8);
            __m256 s1 = _mm256_loadu_ps(b1 + size_t(j) * 8);
            __m256 s2 = _mm256_loadu_ps(b2 + size_t(j) * 8);
            __m256 s3 = _mm256_loadu_ps(b3 + size_t(j) * 8);
            for (int d = 0; d < DH; ++d) {
              const __m256 kd = _mm256_broadcast_ss(kh + size_t(d) * Np_ + j);
              s0 = _mm256_fmadd_ps(_mm256_load_ps(qt[d] + 0),  kd, s0);
              s1 = _mm256_fmadd_ps(_mm256_load_ps(qt[d] + 8),  kd, s1);
              s2 = _mm256_fmadd_ps(_mm256_load_ps(qt[d] + 16), kd, s2);
              s3 = _mm256_fmadd_ps(_mm256_load_ps(qt[d] + 24), kd, s3);
            }
            float* dst = att_T24_ + size_t(j) * 32;
            _mm256_store_ps(dst + 0, s0); _mm256_store_ps(dst + 8, s1); _mm256_store_ps(dst + 16, s2); _mm256_store_ps(dst + 24, s3);
            mx0 = _mm256_max_ps(mx0, s0); mx1 = _mm256_max_ps(mx1, s1); mx2 = _mm256_max_ps(mx2, s2); mx3 = _mm256_max_ps(mx3, s3);
          }
        }

        const __m256 mi0 = _mm256_round_ps(mx0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m256 mi1 = _mm256_round_ps(mx1, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m256 mi2 = _mm256_round_ps(mx2, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m256 mi3 = _mm256_round_ps(mx3, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m256 lo0 = _mm256_sub_ps(mi0, v80), lo1 = _mm256_sub_ps(mi1, v80), lo2 = _mm256_sub_ps(mi2, v80), lo3 = _mm256_sub_ps(mi3, v80);
        const __m256 ms0 = _mm256_sub_ps(vmagic, mi0), ms1 = _mm256_sub_ps(vmagic, mi1), ms2 = _mm256_sub_ps(vmagic, mi2), ms3 = _mm256_sub_ps(vmagic, mi3);
        __m256 z0 = _mm256_setzero_ps(), z1 = z0, z2 = z0, z3 = z0;
        for (int j = 0; j < N_; ++j) {
          float* p = att_T24_ + size_t(j) * 32;
          const __m256 e0 = Exp2ShiftedHorner256(_mm256_load_ps(p + 0),  lo0, ms0);
          const __m256 e1 = Exp2ShiftedHorner256(_mm256_load_ps(p + 8),  lo1, ms1);
          const __m256 e2 = Exp2ShiftedHorner256(_mm256_load_ps(p + 16), lo2, ms2);
          const __m256 e3 = Exp2ShiftedHorner256(_mm256_load_ps(p + 24), lo3, ms3);
          _mm256_store_ps(p + 0, e0); _mm256_store_ps(p + 8, e1); _mm256_store_ps(p + 16, e2); _mm256_store_ps(p + 24, e3);
          z0 = _mm256_add_ps(z0, e0); z1 = _mm256_add_ps(z1, e1); z2 = _mm256_add_ps(z2, e2); z3 = _mm256_add_ps(z3, e3);
        }
        const __m256 iz0 = RcpNr256(z0), iz1 = RcpNr256(z1), iz2 = RcpNr256(z2), iz3 = RcpNr256(z3);

        auto av3x4 = [&](const float* vbase, float* out_a, float* out_b) {
          const float* v0 = vbase + size_t(0) * Np_, *v1 = vbase + size_t(1) * Np_, *v2 = vbase + size_t(2) * Np_;
          __m256 a00 = _mm256_setzero_ps(), a01 = a00, a02 = a00, a03 = a00;
          __m256 a10 = a00, a11 = a00, a12 = a00, a13 = a00;
          __m256 a20 = a00, a21 = a00, a22 = a00, a23 = a00;
          for (int k = 0; k < N_; ++k) {
            const float* wp = att_T24_ + size_t(k) * 32;
            const __m256 b_0 = _mm256_broadcast_ss(v0 + k), b_1 = _mm256_broadcast_ss(v1 + k), b_2 = _mm256_broadcast_ss(v2 + k);
            __m256 w = _mm256_load_ps(wp + 0);  a00 = _mm256_fmadd_ps(b_0, w, a00); a10 = _mm256_fmadd_ps(b_1, w, a10); a20 = _mm256_fmadd_ps(b_2, w, a20);
            w = _mm256_load_ps(wp + 8);  a01 = _mm256_fmadd_ps(b_0, w, a01); a11 = _mm256_fmadd_ps(b_1, w, a11); a21 = _mm256_fmadd_ps(b_2, w, a21);
            w = _mm256_load_ps(wp + 16); a02 = _mm256_fmadd_ps(b_0, w, a02); a12 = _mm256_fmadd_ps(b_1, w, a12); a22 = _mm256_fmadd_ps(b_2, w, a22);
            w = _mm256_load_ps(wp + 24); a03 = _mm256_fmadd_ps(b_0, w, a03); a13 = _mm256_fmadd_ps(b_1, w, a13); a23 = _mm256_fmadd_ps(b_2, w, a23);
          }
          auto emit_row = [&](int r, __m256 c0, __m256 c1, __m256 c2, __m256 c3) {
            const __m256 p0 = _mm256_mul_ps(c0, iz0), p1 = _mm256_mul_ps(c1, iz1), p2 = _mm256_mul_ps(c2, iz2), p3 = _mm256_mul_ps(c3, iz3);
            float* da = out_a + size_t(r) * Np_ + i;
            if constexpr (!FuseSD) {
              _mm256_store_ps(da + 0, p0); _mm256_store_ps(da + 8, p1); _mm256_store_ps(da + 16, p2); _mm256_store_ps(da + 24, p3);
            } else {
              float* db = out_b + size_t(r) * Np_ + i;
              const __m256 q0 = _mm256_load_ps(da + 0), q1 = _mm256_load_ps(da + 8), q2 = _mm256_load_ps(da + 16), q3 = _mm256_load_ps(da + 24);
              _mm256_store_ps(da + 0,  _mm256_add_ps(q0, p0)); _mm256_store_ps(db + 0,  _mm256_sub_ps(q0, p0));
              _mm256_store_ps(da + 8,  _mm256_add_ps(q1, p1)); _mm256_store_ps(db + 8,  _mm256_sub_ps(q1, p1));
              _mm256_store_ps(da + 16, _mm256_add_ps(q2, p2)); _mm256_store_ps(db + 16, _mm256_sub_ps(q2, p2));
              _mm256_store_ps(da + 24, _mm256_add_ps(q3, p3)); _mm256_store_ps(db + 24, _mm256_sub_ps(q3, p3));
            }
          };
          emit_row(0, a00, a01, a02, a03); emit_row(1, a10, a11, a12, a13); emit_row(2, a20, a21, a22, a23);
        };
        auto av2x4 = [&](const float* vbase, float* out_a, float* out_b) {
          const float* v0 = vbase + size_t(0) * Np_, *v1 = vbase + size_t(1) * Np_;
          __m256 a00 = _mm256_setzero_ps(), a01 = a00, a02 = a00, a03 = a00;
          __m256 a10 = a00, a11 = a00, a12 = a00, a13 = a00;
          for (int k = 0; k < N_; ++k) {
            const float* wp = att_T24_ + size_t(k) * 32;
            const __m256 w0 = _mm256_load_ps(wp + 0), w1 = _mm256_load_ps(wp + 8), w2 = _mm256_load_ps(wp + 16), w3 = _mm256_load_ps(wp + 24);
            const __m256 b_0 = _mm256_broadcast_ss(v0 + k), b_1 = _mm256_broadcast_ss(v1 + k);
            a00 = _mm256_fmadd_ps(b_0, w0, a00); a01 = _mm256_fmadd_ps(b_0, w1, a01); a02 = _mm256_fmadd_ps(b_0, w2, a02); a03 = _mm256_fmadd_ps(b_0, w3, a03);
            a10 = _mm256_fmadd_ps(b_1, w0, a10); a11 = _mm256_fmadd_ps(b_1, w1, a11); a12 = _mm256_fmadd_ps(b_1, w2, a12); a13 = _mm256_fmadd_ps(b_1, w3, a13);
          }
          auto emit_row = [&](int r, __m256 c0, __m256 c1, __m256 c2, __m256 c3) {
            const __m256 p0 = _mm256_mul_ps(c0, iz0), p1 = _mm256_mul_ps(c1, iz1), p2 = _mm256_mul_ps(c2, iz2), p3 = _mm256_mul_ps(c3, iz3);
            float* da = out_a + size_t(r) * Np_ + i;
            if constexpr (!FuseSD) {
              _mm256_store_ps(da + 0, p0); _mm256_store_ps(da + 8, p1); _mm256_store_ps(da + 16, p2); _mm256_store_ps(da + 24, p3);
            } else {
              float* db = out_b + size_t(r) * Np_ + i;
              const __m256 q0 = _mm256_load_ps(da + 0), q1 = _mm256_load_ps(da + 8), q2 = _mm256_load_ps(da + 16), q3 = _mm256_load_ps(da + 24);
              _mm256_store_ps(da + 0,  _mm256_add_ps(q0, p0)); _mm256_store_ps(db + 0,  _mm256_sub_ps(q0, p0));
              _mm256_store_ps(da + 8,  _mm256_add_ps(q1, p1)); _mm256_store_ps(db + 8,  _mm256_sub_ps(q1, p1));
              _mm256_store_ps(da + 16, _mm256_add_ps(q2, p2)); _mm256_store_ps(db + 16, _mm256_sub_ps(q2, p2));
              _mm256_store_ps(da + 24, _mm256_add_ps(q3, p3)); _mm256_store_ps(db + 24, _mm256_sub_ps(q3, p3));
            }
          };
          emit_row(0, a00, a01, a02, a03); emit_row(1, a10, a11, a12, a13);
        };
        auto av1x4 = [&](const float* v0, float* da, float* db) {
          __m256 a00 = _mm256_setzero_ps(), a01 = a00, a02 = a00, a03 = a00;
          for (int k = 0; k < N_; ++k) {
            const float* wp = att_T24_ + size_t(k) * 32;
            const __m256 v = _mm256_broadcast_ss(v0 + k);
            a00 = _mm256_fmadd_ps(v, _mm256_load_ps(wp + 0), a00);
            a01 = _mm256_fmadd_ps(v, _mm256_load_ps(wp + 8), a01);
            a02 = _mm256_fmadd_ps(v, _mm256_load_ps(wp + 16), a02);
            a03 = _mm256_fmadd_ps(v, _mm256_load_ps(wp + 24), a03);
          }
          const __m256 p0 = _mm256_mul_ps(a00, iz0), p1 = _mm256_mul_ps(a01, iz1), p2 = _mm256_mul_ps(a02, iz2), p3 = _mm256_mul_ps(a03, iz3);
          if constexpr (!FuseSD) {
            _mm256_store_ps(da + i + 0, p0); _mm256_store_ps(da + i + 8, p1); _mm256_store_ps(da + i + 16, p2); _mm256_store_ps(da + i + 24, p3);
          } else {
            const __m256 q0 = _mm256_load_ps(da + i + 0), q1 = _mm256_load_ps(da + i + 8), q2 = _mm256_load_ps(da + i + 16), q3 = _mm256_load_ps(da + i + 24);
            _mm256_store_ps(da + i + 0,  _mm256_add_ps(q0, p0)); _mm256_store_ps(db + i + 0,  _mm256_sub_ps(q0, p0));
            _mm256_store_ps(da + i + 8,  _mm256_add_ps(q1, p1)); _mm256_store_ps(db + i + 8,  _mm256_sub_ps(q1, p1));
            _mm256_store_ps(da + i + 16, _mm256_add_ps(q2, p2)); _mm256_store_ps(db + i + 16, _mm256_sub_ps(q2, p2));
            _mm256_store_ps(da + i + 24, _mm256_add_ps(q3, p3)); _mm256_store_ps(db + i + 24, _mm256_sub_ps(q3, p3));
          }
        };
        int d0 = 0;
        for (; d0 + 3 <= dve_ && (dve_ - d0 != 4); d0 += 3)
          av3x4(veh + size_t(d0) * Np_, aeh + size_t(d0) * Np_, beh ? (beh + size_t(d0) * Np_) : nullptr);
        for (; d0 + 2 <= dve_; d0 += 2)
          av2x4(veh + size_t(d0) * Np_, aeh + size_t(d0) * Np_, beh ? (beh + size_t(d0) * Np_) : nullptr);
        if (d0 < dve_) av1x4(veh + size_t(d0) * Np_, aeh + size_t(d0) * Np_, beh ? (beh + size_t(d0) * Np_) : nullptr);
        d0 = 0;
        for (; d0 + 3 <= dvo_ && (dvo_ - d0 != 4); d0 += 3)
          av3x4(voh + size_t(d0) * Np_, aoh + size_t(d0) * Np_, boh ? (boh + size_t(d0) * Np_) : nullptr);
        for (; d0 + 2 <= dvo_; d0 += 2)
          av2x4(voh + size_t(d0) * Np_, aoh + size_t(d0) * Np_, boh ? (boh + size_t(d0) * Np_) : nullptr);
        if (d0 < dvo_) av1x4(voh + size_t(d0) * Np_, aoh + size_t(d0) * Np_, boh ? (boh + size_t(d0) * Np_) : nullptr);
      }
      for (; ib0 + 3 <= NB; ib0 += 3) {
        const int i = ib0 * 8;
        const float* b0 = bhT + size_t(ib0 + 0) * N_ * 8;
        const float* b1 = bhT + size_t(ib0 + 1) * N_ * 8;
        const float* b2 = bhT + size_t(ib0 + 2) * N_ * 8;

        // 1) Fused 3-block Score into interleaved att_T24_[j*24 + {0,8,16}] (single contiguous stream!)
        __m256 mx0 = _mm256_set1_ps(-1e30f), mx1 = mx0, mx2 = mx0;
        if constexpr (DH == 2) {
          const __m256 q00 = _mm256_load_ps(qh + i + 0),  q10 = _mm256_load_ps(qh + Np_ + i + 0);
          const __m256 q01 = _mm256_load_ps(qh + i + 8),  q11 = _mm256_load_ps(qh + Np_ + i + 8);
          const __m256 q02 = _mm256_load_ps(qh + i + 16), q12 = _mm256_load_ps(qh + Np_ + i + 16);
          for (int j = 0; j < N_; ++j) {
            const __m256 k0 = _mm256_broadcast_ss(kh + j);
            const __m256 k1 = _mm256_broadcast_ss(kh + Np_ + j);
            const __m256 s0 = _mm256_fmadd_ps(q10, k1, _mm256_fmadd_ps(q00, k0, _mm256_loadu_ps(b0 + size_t(j) * 8)));
            const __m256 s1 = _mm256_fmadd_ps(q11, k1, _mm256_fmadd_ps(q01, k0, _mm256_loadu_ps(b1 + size_t(j) * 8)));
            const __m256 s2 = _mm256_fmadd_ps(q12, k1, _mm256_fmadd_ps(q02, k0, _mm256_loadu_ps(b2 + size_t(j) * 8)));
            float* dst = att_T24_ + size_t(j) * 24;
            _mm256_store_ps(dst + 0, s0); _mm256_store_ps(dst + 8, s1); _mm256_store_ps(dst + 16, s2);
            mx0 = _mm256_max_ps(mx0, s0); mx1 = _mm256_max_ps(mx1, s1); mx2 = _mm256_max_ps(mx2, s2);
          }
        } else {
          alignas(32) float qt[DH][24];
          for (int d = 0; d < DH; ++d) {
            const float* qd = qh + size_t(d) * Np_ + i;
            _mm256_store_ps(qt[d] + 0,  _mm256_load_ps(qd + 0));
            _mm256_store_ps(qt[d] + 8,  _mm256_load_ps(qd + 8));
            _mm256_store_ps(qt[d] + 16, _mm256_load_ps(qd + 16));
          }
          for (int j = 0; j < N_; ++j) {
            __m256 s0 = _mm256_loadu_ps(b0 + size_t(j) * 8);
            __m256 s1 = _mm256_loadu_ps(b1 + size_t(j) * 8);
            __m256 s2 = _mm256_loadu_ps(b2 + size_t(j) * 8);
            for (int d = 0; d < DH; ++d) {
              const __m256 kd = _mm256_broadcast_ss(kh + size_t(d) * Np_ + j);
              s0 = _mm256_fmadd_ps(_mm256_load_ps(qt[d] + 0),  kd, s0);
              s1 = _mm256_fmadd_ps(_mm256_load_ps(qt[d] + 8),  kd, s1);
              s2 = _mm256_fmadd_ps(_mm256_load_ps(qt[d] + 16), kd, s2);
            }
            float* dst = att_T24_ + size_t(j) * 24;
            _mm256_store_ps(dst + 0, s0); _mm256_store_ps(dst + 8, s1); _mm256_store_ps(dst + 16, s2);
            mx0 = _mm256_max_ps(mx0, s0); mx1 = _mm256_max_ps(mx1, s1); mx2 = _mm256_max_ps(mx2, s2);
          }
        }

        // 2) Exact shift-free Horner deg-4 Softmax across all 3 blocks (mx_i = round(mx) -> ZERO s-mx sub!)
        const __m256 mi0 = _mm256_round_ps(mx0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m256 mi1 = _mm256_round_ps(mx1, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m256 mi2 = _mm256_round_ps(mx2, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m256 lo0 = _mm256_sub_ps(mi0, v80), lo1 = _mm256_sub_ps(mi1, v80), lo2 = _mm256_sub_ps(mi2, v80);
        const __m256 ms0 = _mm256_sub_ps(vmagic, mi0), ms1 = _mm256_sub_ps(vmagic, mi1), ms2 = _mm256_sub_ps(vmagic, mi2);
        __m256 z0 = _mm256_setzero_ps(), z1 = z0, z2 = z0;
        for (int j = 0; j < N_; ++j) {
          float* p = att_T24_ + size_t(j) * 24;
          const __m256 e0 = Exp2ShiftedHorner256(_mm256_load_ps(p + 0),  lo0, ms0);
          const __m256 e1 = Exp2ShiftedHorner256(_mm256_load_ps(p + 8),  lo1, ms1);
          const __m256 e2 = Exp2ShiftedHorner256(_mm256_load_ps(p + 16), lo2, ms2);
          _mm256_store_ps(p + 0, e0); _mm256_store_ps(p + 8, e1); _mm256_store_ps(p + 16, e2);
          z0 = _mm256_add_ps(z0, e0); z1 = _mm256_add_ps(z1, e1); z2 = _mm256_add_ps(z2, e2);
        }
        const __m256 iz0 = RcpNr256(z0), iz1 = RcpNr256(z1), iz2 = RcpNr256(z2);

        // 3) Pure 4x3 GEMM AV directly from contiguous att_T24_[k*24] & veh/voh -> direct aligned stores (+ fused a±b!)
        auto av4x3 = [&](const float* vbase, float* out_a, float* out_b) {
          const float* v0 = vbase + size_t(0) * Np_;
          const float* v1 = vbase + size_t(1) * Np_;
          const float* v2 = vbase + size_t(2) * Np_;
          const float* v3 = vbase + size_t(3) * Np_;
          __m256 a00 = _mm256_setzero_ps(), a01 = a00, a02 = a00;
          __m256 a10 = a00, a11 = a00, a12 = a00;
          __m256 a20 = a00, a21 = a00, a22 = a00;
          __m256 a30 = a00, a31 = a00, a32 = a00;
          for (int k = 0; k < N_; ++k) {
            const float* wp = att_T24_ + size_t(k) * 24;
            const __m256 w0 = _mm256_load_ps(wp + 0);
            const __m256 w1 = _mm256_load_ps(wp + 8);
            const __m256 w2 = _mm256_load_ps(wp + 16);
            __m256 v = _mm256_broadcast_ss(v0 + k);
            a00 = _mm256_fmadd_ps(v, w0, a00); a01 = _mm256_fmadd_ps(v, w1, a01); a02 = _mm256_fmadd_ps(v, w2, a02);
            v = _mm256_broadcast_ss(v1 + k);
            a10 = _mm256_fmadd_ps(v, w0, a10); a11 = _mm256_fmadd_ps(v, w1, a11); a12 = _mm256_fmadd_ps(v, w2, a12);
            v = _mm256_broadcast_ss(v2 + k);
            a20 = _mm256_fmadd_ps(v, w0, a20); a21 = _mm256_fmadd_ps(v, w1, a21); a22 = _mm256_fmadd_ps(v, w2, a22);
            v = _mm256_broadcast_ss(v3 + k);
            a30 = _mm256_fmadd_ps(v, w0, a30); a31 = _mm256_fmadd_ps(v, w1, a31); a32 = _mm256_fmadd_ps(v, w2, a32);
          }
          auto emit_row = [&](int r, __m256 c0, __m256 c1, __m256 c2) {
            const __m256 p0 = _mm256_mul_ps(c0, iz0), p1 = _mm256_mul_ps(c1, iz1), p2 = _mm256_mul_ps(c2, iz2);
            float* da = out_a + size_t(r) * Np_ + i;
            if constexpr (!FuseSD) {
              _mm256_store_ps(da + 0, p0); _mm256_store_ps(da + 8, p1); _mm256_store_ps(da + 16, p2);
            } else {
              float* db = out_b + size_t(r) * Np_ + i;
              const __m256 q0 = _mm256_load_ps(da + 0), q1 = _mm256_load_ps(da + 8), q2 = _mm256_load_ps(da + 16);
              _mm256_store_ps(da + 0,  _mm256_add_ps(q0, p0)); _mm256_store_ps(db + 0,  _mm256_sub_ps(q0, p0));
              _mm256_store_ps(da + 8,  _mm256_add_ps(q1, p1)); _mm256_store_ps(db + 8,  _mm256_sub_ps(q1, p1));
              _mm256_store_ps(da + 16, _mm256_add_ps(q2, p2)); _mm256_store_ps(db + 16, _mm256_sub_ps(q2, p2));
            }
          };
          emit_row(0, a00, a01, a02); emit_row(1, a10, a11, a12);
          emit_row(2, a20, a21, a22); emit_row(3, a30, a31, a32);
        };
        auto av2x3 = [&](const float* vbase, float* out_a, float* out_b) {
          const float* v0 = vbase + size_t(0) * Np_, *v1 = vbase + size_t(1) * Np_;
          __m256 a00 = _mm256_setzero_ps(), a01 = a00, a02 = a00;
          __m256 a10 = a00, a11 = a00, a12 = a00;
          for (int k = 0; k < N_; ++k) {
            const float* wp = att_T24_ + size_t(k) * 24;
            const __m256 w0 = _mm256_load_ps(wp + 0), w1 = _mm256_load_ps(wp + 8), w2 = _mm256_load_ps(wp + 16);
            __m256 v = _mm256_broadcast_ss(v0 + k);
            a00 = _mm256_fmadd_ps(v, w0, a00); a01 = _mm256_fmadd_ps(v, w1, a01); a02 = _mm256_fmadd_ps(v, w2, a02);
            v = _mm256_broadcast_ss(v1 + k);
            a10 = _mm256_fmadd_ps(v, w0, a10); a11 = _mm256_fmadd_ps(v, w1, a11); a12 = _mm256_fmadd_ps(v, w2, a12);
          }
          auto emit_row = [&](int r, __m256 c0, __m256 c1, __m256 c2) {
            const __m256 p0 = _mm256_mul_ps(c0, iz0), p1 = _mm256_mul_ps(c1, iz1), p2 = _mm256_mul_ps(c2, iz2);
            float* da = out_a + size_t(r) * Np_ + i;
            if constexpr (!FuseSD) {
              _mm256_store_ps(da + 0, p0); _mm256_store_ps(da + 8, p1); _mm256_store_ps(da + 16, p2);
            } else {
              float* db = out_b + size_t(r) * Np_ + i;
              const __m256 q0 = _mm256_load_ps(da + 0), q1 = _mm256_load_ps(da + 8), q2 = _mm256_load_ps(da + 16);
              _mm256_store_ps(da + 0,  _mm256_add_ps(q0, p0)); _mm256_store_ps(db + 0,  _mm256_sub_ps(q0, p0));
              _mm256_store_ps(da + 8,  _mm256_add_ps(q1, p1)); _mm256_store_ps(db + 8,  _mm256_sub_ps(q1, p1));
              _mm256_store_ps(da + 16, _mm256_add_ps(q2, p2)); _mm256_store_ps(db + 16, _mm256_sub_ps(q2, p2));
            }
          };
          emit_row(0, a00, a01, a02); emit_row(1, a10, a11, a12);
        };
        auto av1x3 = [&](const float* v0, float* da, float* db) {
          __m256 a00 = _mm256_setzero_ps(), a01 = a00, a02 = a00;
          for (int k = 0; k < N_; ++k) {
            const float* wp = att_T24_ + size_t(k) * 24;
            const __m256 v = _mm256_broadcast_ss(v0 + k);
            a00 = _mm256_fmadd_ps(v, _mm256_load_ps(wp + 0), a00);
            a01 = _mm256_fmadd_ps(v, _mm256_load_ps(wp + 8), a01);
            a02 = _mm256_fmadd_ps(v, _mm256_load_ps(wp + 16), a02);
          }
          const __m256 p0 = _mm256_mul_ps(a00, iz0), p1 = _mm256_mul_ps(a01, iz1), p2 = _mm256_mul_ps(a02, iz2);
          if constexpr (!FuseSD) {
            _mm256_store_ps(da + i + 0, p0); _mm256_store_ps(da + i + 8, p1); _mm256_store_ps(da + i + 16, p2);
          } else {
            const __m256 q0 = _mm256_load_ps(da + i + 0), q1 = _mm256_load_ps(da + i + 8), q2 = _mm256_load_ps(da + i + 16);
            _mm256_store_ps(da + i + 0,  _mm256_add_ps(q0, p0)); _mm256_store_ps(db + i + 0,  _mm256_sub_ps(q0, p0));
            _mm256_store_ps(da + i + 8,  _mm256_add_ps(q1, p1)); _mm256_store_ps(db + i + 8,  _mm256_sub_ps(q1, p1));
            _mm256_store_ps(da + i + 16, _mm256_add_ps(q2, p2)); _mm256_store_ps(db + i + 16, _mm256_sub_ps(q2, p2));
          }
        };
        int d0 = 0;
        for (; d0 + 4 <= dve_; d0 += 4)
          av4x3(veh + size_t(d0) * Np_, aeh + size_t(d0) * Np_, beh ? (beh + size_t(d0) * Np_) : nullptr);
        if (d0 + 2 <= dve_) {
          av2x3(veh + size_t(d0) * Np_, aeh + size_t(d0) * Np_, beh ? (beh + size_t(d0) * Np_) : nullptr);
          d0 += 2;
        }
        if (d0 < dve_) av1x3(veh + size_t(d0) * Np_, aeh + size_t(d0) * Np_, beh ? (beh + size_t(d0) * Np_) : nullptr);
        d0 = 0;
        for (; d0 + 4 <= dvo_; d0 += 4)
          av4x3(voh + size_t(d0) * Np_, aoh + size_t(d0) * Np_, boh ? (boh + size_t(d0) * Np_) : nullptr);
        if (d0 + 2 <= dvo_) {
          av2x3(voh + size_t(d0) * Np_, aoh + size_t(d0) * Np_, boh ? (boh + size_t(d0) * Np_) : nullptr);
          d0 += 2;
        }
        if (d0 < dvo_) av1x3(voh + size_t(d0) * Np_, aoh + size_t(d0) * Np_, boh ? (boh + size_t(d0) * Np_) : nullptr);
      }

      // Remaining full 8-query blocks (0 on 11x11 and 0 on 9x9!)
      for (; ib0 < NB; ++ib0) {
        const int i = ib0 * 8;
        const float* b0 = bhT + size_t(ib0) * N_ * 8;
        float* w0p = att_T24_;
        __m256 mx = _mm256_set1_ps(-1e30f);
        for (int j = 0; j < N_; ++j) {
          __m256 s = _mm256_loadu_ps(b0 + size_t(j) * 8);
          for (int d = 0; d < DH; ++d)
            s = _mm256_fmadd_ps(_mm256_load_ps(qh + size_t(d) * Np_ + i), _mm256_broadcast_ss(kh + size_t(d) * Np_ + j), s);
          _mm256_store_ps(w0p + size_t(j) * 8, s);
          mx = _mm256_max_ps(mx, s);
        }
        __m256 z0 = _mm256_setzero_ps(), z1 = z0, z2 = z0, z3 = z0;
        int j = 0;
        for (; j + 4 <= N_; j += 4) {
          const __m256 e0 = Exp2Neg256(_mm256_sub_ps(_mm256_load_ps(w0p + size_t(j + 0) * 8), mx));
          const __m256 e1 = Exp2Neg256(_mm256_sub_ps(_mm256_load_ps(w0p + size_t(j + 1) * 8), mx));
          const __m256 e2 = Exp2Neg256(_mm256_sub_ps(_mm256_load_ps(w0p + size_t(j + 2) * 8), mx));
          const __m256 e3 = Exp2Neg256(_mm256_sub_ps(_mm256_load_ps(w0p + size_t(j + 3) * 8), mx));
          _mm256_store_ps(w0p + size_t(j + 0) * 8, e0); _mm256_store_ps(w0p + size_t(j + 1) * 8, e1);
          _mm256_store_ps(w0p + size_t(j + 2) * 8, e2); _mm256_store_ps(w0p + size_t(j + 3) * 8, e3);
          z0 = _mm256_add_ps(z0, e0); z1 = _mm256_add_ps(z1, e1);
          z2 = _mm256_add_ps(z2, e2); z3 = _mm256_add_ps(z3, e3);
        }
        for (; j < N_; ++j) {
          const __m256 e0 = Exp2Neg256(_mm256_sub_ps(_mm256_load_ps(w0p + size_t(j) * 8), mx));
          _mm256_store_ps(w0p + size_t(j) * 8, e0); z0 = _mm256_add_ps(z0, e0);
        }
        const __m256 iz = RcpNr256(_mm256_add_ps(_mm256_add_ps(z0, z1), _mm256_add_ps(z2, z3)));
        auto av4x1 = [&](const float* vbase, float* out_a, float* out_b) {
          __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
          const float* v0 = vbase + size_t(0) * Np_, *v1 = vbase + size_t(1) * Np_;
          const float* v2 = vbase + size_t(2) * Np_, *v3 = vbase + size_t(3) * Np_;
          for (int k = 0; k < N_; ++k) {
            const __m256 w = _mm256_load_ps(w0p + size_t(k) * 8);
            a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(v0 + k), w, a0);
            a1 = _mm256_fmadd_ps(_mm256_broadcast_ss(v1 + k), w, a1);
            a2 = _mm256_fmadd_ps(_mm256_broadcast_ss(v2 + k), w, a2);
            a3 = _mm256_fmadd_ps(_mm256_broadcast_ss(v3 + k), w, a3);
          }
          __m256 res[4] = {a0, a1, a2, a3};
          for (int r = 0; r < 4; ++r) {
            const __m256 p = _mm256_mul_ps(res[r], iz);
            float* da = out_a + size_t(r) * Np_ + i;
            if constexpr (!FuseSD) _mm256_store_ps(da, p);
            else {
              const __m256 q = _mm256_load_ps(da);
              _mm256_store_ps(da, _mm256_add_ps(q, p));
              _mm256_store_ps(out_b + size_t(r) * Np_ + i, _mm256_sub_ps(q, p));
            }
          }
        };
        auto av2x1 = [&](const float* vbase, float* out_a, float* out_b) {
          __m256 a0 = _mm256_setzero_ps(), a1 = a0;
          const float* v0 = vbase + size_t(0) * Np_, *v1 = vbase + size_t(1) * Np_;
          for (int k = 0; k < N_; ++k) {
            const __m256 w = _mm256_load_ps(w0p + size_t(k) * 8);
            a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(v0 + k), w, a0);
            a1 = _mm256_fmadd_ps(_mm256_broadcast_ss(v1 + k), w, a1);
          }
          __m256 res[2] = {a0, a1};
          for (int r = 0; r < 2; ++r) {
            const __m256 p = _mm256_mul_ps(res[r], iz);
            float* da = out_a + size_t(r) * Np_ + i;
            if constexpr (!FuseSD) _mm256_store_ps(da, p);
            else {
              const __m256 q = _mm256_load_ps(da);
              _mm256_store_ps(da, _mm256_add_ps(q, p));
              _mm256_store_ps(out_b + size_t(r) * Np_ + i, _mm256_sub_ps(q, p));
            }
          }
        };
        auto av1x1 = [&](const float* v0, float* da, float* db) {
          __m256 a0 = _mm256_setzero_ps();
          for (int k = 0; k < N_; ++k) a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(v0 + k), _mm256_load_ps(w0p + size_t(k) * 8), a0);
          const __m256 p = _mm256_mul_ps(a0, iz);
          if constexpr (!FuseSD) _mm256_store_ps(da + i, p);
          else {
            const __m256 q = _mm256_load_ps(da + i);
            _mm256_store_ps(da + i, _mm256_add_ps(q, p));
            _mm256_store_ps(db + i, _mm256_sub_ps(q, p));
          }
        };
        int d0 = 0;
        for (; d0 + 4 <= dve_; d0 += 4)
          av4x1(veh + size_t(d0) * Np_, aeh + size_t(d0) * Np_, beh ? (beh + size_t(d0) * Np_) : nullptr);
        if (d0 + 2 <= dve_) {
          av2x1(veh + size_t(d0) * Np_, aeh + size_t(d0) * Np_, beh ? (beh + size_t(d0) * Np_) : nullptr);
          d0 += 2;
        }
        if (d0 < dve_) av1x1(veh + size_t(d0) * Np_, aeh + size_t(d0) * Np_, beh ? (beh + size_t(d0) * Np_) : nullptr);
        d0 = 0;
        for (; d0 + 4 <= dvo_; d0 += 4)
          av4x1(voh + size_t(d0) * Np_, aoh + size_t(d0) * Np_, boh ? (boh + size_t(d0) * Np_) : nullptr);
        if (d0 + 2 <= dvo_) {
          av2x1(voh + size_t(d0) * Np_, aoh + size_t(d0) * Np_, boh ? (boh + size_t(d0) * Np_) : nullptr);
          d0 += 2;
        }
        if (d0 < dvo_) av1x1(voh + size_t(d0) * Np_, aoh + size_t(d0) * Np_, boh ? (boh + size_t(d0) * Np_) : nullptr);
      }

      // Tail queries (only needed if ib0*8 < N_; ZERO on 11x11 and 9x9!)
      for (int i = ib0 * 8; i < N_; ++i) {
        float mx[1];
        ScoreBlock<1>(qh, kh, bhP, i, att_, mx);
        const float iz = SoftmaxRow(att_, mx[0]);
        for (int dd = 0; dd < dve_; ++dd) {
          const float* vd = veh + size_t(dd) * Np_;
          __m256 acc = _mm256_setzero_ps();
          for (int j = 0; j < Nw_; j += 8) acc = _mm256_fmadd_ps(_mm256_load_ps(att_ + j), _mm256_load_ps(vd + j), acc);
          const float vb = HSum256(acc) * iz;
          if constexpr (!FuseSD) aeh[size_t(dd) * Np_ + i] = vb;
          else {
            const float va = aeh[size_t(dd) * Np_ + i];
            aeh[size_t(dd) * Np_ + i] = va + vb;
            beh[size_t(dd) * Np_ + i] = va - vb;
          }
        }
        for (int dd = 0; dd < dvo_; ++dd) {
          const float* vd = voh + size_t(dd) * Np_;
          __m256 acc = _mm256_setzero_ps();
          for (int j = 0; j < Nw_; j += 8) acc = _mm256_fmadd_ps(_mm256_load_ps(att_ + j), _mm256_load_ps(vd + j), acc);
          const float vb = HSum256(acc) * iz;
          if constexpr (!FuseSD) aoh[size_t(dd) * Np_ + i] = vb;
          else {
            const float va = aoh[size_t(dd) * Np_ + i];
            aoh[size_t(dd) * Np_ + i] = va + vb;
            boh[size_t(dd) * Np_ + i] = va - vb;
          }
        }
      }
    }
  }

  template <bool FuseSD>
  void RunHeadsAvx2EO84(const float* Q, const float* K, const float* VE, const float* VO,
                        const float* bias_pad, float* AE, float* BE, float* AO, float* BO) noexcept {
    for (int h = 0; h < Hp_; ++h) {
      const float* bh = bias_pad + size_t(h) * N_ * Np_;
      const float* qh = Q + size_t(h * dh_) * Np_;
      const float* kh = K + size_t(h * dh_) * Np_;
      const float* veh = VE + size_t(h * 8) * Np_;
      const float* voh = VO + size_t(h * 4) * Np_;
      float* aeh = AE + size_t(h * 8) * Np_;
      float* beh = BE ? (BE + size_t(h * 8) * Np_) : nullptr;
      float* aoh = AO + size_t(h * 4) * Np_;
      float* boh = BO ? (BO + size_t(h * 4) * Np_) : nullptr;

      // Pure AVX2 8x8 transpose for VE -> vpack_e_[N][8] & 4x8 transpose for VO -> vpack_o_[Nw/2][8]!
      for (int j = 0; j < Nw_; j += 8) {
        const __m256 r0 = _mm256_load_ps(veh + 0 * Np_ + j), r1 = _mm256_load_ps(veh + 1 * Np_ + j);
        const __m256 r2 = _mm256_load_ps(veh + 2 * Np_ + j), r3 = _mm256_load_ps(veh + 3 * Np_ + j);
        const __m256 r4 = _mm256_load_ps(veh + 4 * Np_ + j), r5 = _mm256_load_ps(veh + 5 * Np_ + j);
        const __m256 r6 = _mm256_load_ps(veh + 6 * Np_ + j), r7 = _mm256_load_ps(veh + 7 * Np_ + j);
        const __m256 t0 = _mm256_unpacklo_ps(r0, r1), t1 = _mm256_unpackhi_ps(r0, r1);
        const __m256 t2 = _mm256_unpacklo_ps(r2, r3), t3 = _mm256_unpackhi_ps(r2, r3);
        const __m256 t4 = _mm256_unpacklo_ps(r4, r5), t5 = _mm256_unpackhi_ps(r4, r5);
        const __m256 t6 = _mm256_unpacklo_ps(r6, r7), t7 = _mm256_unpackhi_ps(r6, r7);
        const __m256 s0 = _mm256_shuffle_ps(t0, t2, 0x44), s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
        const __m256 s2 = _mm256_shuffle_ps(t1, t3, 0x44), s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
        const __m256 s4 = _mm256_shuffle_ps(t4, t6, 0x44), s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
        const __m256 s6 = _mm256_shuffle_ps(t5, t7, 0x44), s7 = _mm256_shuffle_ps(t5, t7, 0xEE);
        float* de = vpack_e_ + size_t(j) * 8;
        _mm256_store_ps(de + 0 * 8, _mm256_permute2f128_ps(s0, s4, 0x20));
        _mm256_store_ps(de + 1 * 8, _mm256_permute2f128_ps(s1, s5, 0x20));
        _mm256_store_ps(de + 2 * 8, _mm256_permute2f128_ps(s2, s6, 0x20));
        _mm256_store_ps(de + 3 * 8, _mm256_permute2f128_ps(s3, s7, 0x20));
        _mm256_store_ps(de + 4 * 8, _mm256_permute2f128_ps(s0, s4, 0x31));
        _mm256_store_ps(de + 5 * 8, _mm256_permute2f128_ps(s1, s5, 0x31));
        _mm256_store_ps(de + 6 * 8, _mm256_permute2f128_ps(s2, s6, 0x31));
        _mm256_store_ps(de + 7 * 8, _mm256_permute2f128_ps(s3, s7, 0x31));

        const __m256 o0 = _mm256_load_ps(voh + 0 * Np_ + j), o1 = _mm256_load_ps(voh + 1 * Np_ + j);
        const __m256 o2 = _mm256_load_ps(voh + 2 * Np_ + j), o3 = _mm256_load_ps(voh + 3 * Np_ + j);
        const __m256 u0 = _mm256_unpacklo_ps(o0, o1), u1 = _mm256_unpackhi_ps(o0, o1);
        const __m256 u2 = _mm256_unpacklo_ps(o2, o3), u3 = _mm256_unpackhi_ps(o2, o3);
        const __m256 q0 = _mm256_shuffle_ps(u0, u2, 0x44), q1 = _mm256_shuffle_ps(u0, u2, 0xEE);
        const __m256 q2 = _mm256_shuffle_ps(u1, u3, 0x44), q3 = _mm256_shuffle_ps(u1, u3, 0xEE);
        float* d_o = vpack_o_ + size_t(j >> 1) * 8;
        _mm256_store_ps(d_o + 0 * 8, _mm256_permute2f128_ps(q0, q1, 0x20));
        _mm256_store_ps(d_o + 1 * 8, _mm256_permute2f128_ps(q2, q3, 0x20));
        _mm256_store_ps(d_o + 2 * 8, _mm256_permute2f128_ps(q0, q1, 0x31));
        _mm256_store_ps(d_o + 3 * 8, _mm256_permute2f128_ps(q2, q3, 0x31));
      }

      int i = 0;
      for (; i + 12 <= N_; i += 12) {
        float mx[12], invz[12];
        ScoreBlock<4>(qh, kh, bh, i + 0, att_ + 0 * size_t(Np_), mx + 0);
        ScoreBlock<4>(qh, kh, bh, i + 4, att_ + 4 * size_t(Np_), mx + 4);
        ScoreBlock<4>(qh, kh, bh, i + 8, att_ + 8 * size_t(Np_), mx + 8);
        for (int r = 0; r < 12; ++r) invz[r] = SoftmaxRow(att_ + size_t(r) * Np_, mx[r]);
        AvBlockFusedEO84<6, FuseSD>(att_ + 0 * size_t(Np_), vpack_e_, vpack_o_, invz + 0, aeh, beh, aoh, boh, i + 0);
        AvBlockFusedEO84<6, FuseSD>(att_ + 6 * size_t(Np_), vpack_e_, vpack_o_, invz + 6, aeh, beh, aoh, boh, i + 6);
      }
      for (; i + 4 <= N_; i += 4) {
        float mx[4], invz[4];
        ScoreBlock<4>(qh, kh, bh, i, att_, mx);
        for (int r = 0; r < 4; ++r) invz[r] = SoftmaxRow(att_ + size_t(r) * Np_, mx[r]);
        AvBlockFusedEO84<4, FuseSD>(att_, vpack_e_, vpack_o_, invz, aeh, beh, aoh, boh, i);
      }
      for (; i < N_; ++i) {
        float mx[1], invz[1];
        ScoreBlock<1>(qh, kh, bh, i, att_, mx);
        invz[0] = SoftmaxRow(att_, mx[0]);
        AvBlockFusedEO84<1, FuseSD>(att_, vpack_e_, vpack_o_, invz, aeh, beh, aoh, boh, i);
      }
    }
  }

  void RunHeadsAvx2(const float* Q, const float* K, const float* VE, const float* VO,
                    const float* bias_pad, float* AE, float* AO) noexcept {
    for (int h = 0; h < Hp_; ++h) {
      const float* bh = bias_pad + size_t(h) * N_ * Np_;
      const float* qh = Q + size_t(h * dh_) * Np_;
      const float* kh = K + size_t(h * dh_) * Np_;
      const float* veh = VE + size_t(h * dve_) * Np_;
      const float* voh = (VO && dvo_ > 0) ? (VO + size_t(h * dvo_) * Np_) : nullptr;
      float* aeh = AE + size_t(h * dve_) * Np_;
      float* aoh = (AO && dvo_ > 0) ? (AO + size_t(h * dvo_) * Np_) : nullptr;

      if (dve_ <= 8 && dvo_ <= 8) {
        for (int j = 0; j < N_; ++j) {
          float* pe = vpack_eo_ + size_t(j) * 16;
          for (int d = 0; d < dve_; ++d) pe[d] = veh[size_t(d) * Np_ + j];
          for (int d = 0; d < dvo_; ++d) pe[8 + d] = voh[size_t(d) * Np_ + j];
        }
        int i = 0;
        for (; i + 6 <= N_; i += 6) {
          float mx[6], invz[6];
          ScoreBlock<6>(qh, kh, bh, i, att_, mx);
          for (int r = 0; r < 6; ++r) invz[r] = SoftmaxRow(att_ + size_t(r) * Np_, mx[r]);
          AvBlockFusedEO<6>(att_, vpack_eo_, invz, aeh, aoh, i);
        }
        for (; i < N_; ++i) {
          float mx[1], invz[1];
          ScoreBlock<1>(qh, kh, bh, i, att_, mx);
          invz[0] = SoftmaxRow(att_, mx[0]);
          AvBlockFusedEO<1>(att_, vpack_eo_, invz, aeh, aoh, i);
        }
      } else {
        for (int j = 0; j < N_; ++j) {
          float* pe = vpack_e_ + size_t(j) * dve_p_;
          for (int d = 0; d < dve_; ++d) pe[d] = veh[size_t(d) * Np_ + j];
          float* po = vpack_o_ + size_t(j) * dvo_p_;
          for (int d = 0; d < dvo_; ++d) po[d] = voh[size_t(d) * Np_ + j];
        }
        int i = 0;
        for (; i + 12 <= N_; i += 12) {
          float mx[12], invz[12];
          ScoreBlock<4>(qh, kh, bh, i + 0, att_ + 0 * size_t(Np_), mx + 0);
          ScoreBlock<4>(qh, kh, bh, i + 4, att_ + 4 * size_t(Np_), mx + 4);
          ScoreBlock<4>(qh, kh, bh, i + 8, att_ + 8 * size_t(Np_), mx + 8);
          for (int r = 0; r < 12; ++r) invz[r] = SoftmaxRow(att_ + size_t(r) * Np_, mx[r]);
          for (int d0 = 0; d0 < dve_; d0 += 8) AvBlock<12>(att_, vpack_e_, dve_p_, d0, std::min(8, dve_ - d0), invz, aeh, i);
          for (int d0 = 0; d0 < dvo_; d0 += 8) AvBlock<12>(att_, vpack_o_, dvo_p_, d0, std::min(8, dvo_ - d0), invz, aoh, i);
        }
        for (; i + 4 <= N_; i += 4) {
          float mx[4], invz[4];
          ScoreBlock<4>(qh, kh, bh, i, att_, mx);
          for (int r = 0; r < 4; ++r) invz[r] = SoftmaxRow(att_ + size_t(r) * Np_, mx[r]);
          for (int d0 = 0; d0 < dve_; d0 += 8) AvBlock<4>(att_, vpack_e_, dve_p_, d0, std::min(8, dve_ - d0), invz, aeh, i);
          for (int d0 = 0; d0 < dvo_; d0 += 8) AvBlock<4>(att_, vpack_o_, dvo_p_, d0, std::min(8, dvo_ - d0), invz, aoh, i);
        }
        for (; i < N_; ++i) {
          float mx[1], invz[1];
          ScoreBlock<1>(qh, kh, bh, i, att_, mx);
          invz[0] = SoftmaxRow(att_, mx[0]);
          for (int d0 = 0; d0 < dve_; d0 += 8) AvBlock<1>(att_, vpack_e_, dve_p_, d0, std::min(8, dve_ - d0), invz, aeh, i);
          for (int d0 = 0; d0 < dvo_; d0 += 8) AvBlock<1>(att_, vpack_o_, dvo_p_, d0, std::min(8, dvo_ - d0), invz, aoh, i);
        }
      }
    }
  }

  // ---- 4. Autonomous Pure-Cubic / Dual-Stage Catcher Cascade (ExactXAXB Coupled Contract) ----
  void RunCatcherCascade(bool is_warm, int cat_ticks) noexcept {
    if (fm_->stages.size() <= 1) {
      for (int t = 0; t < cat_ticks; ++t) CatcherTickAvx2(fm_->stages[0], X_, u_);
      return;
    }
    int kc_a = cat_ticks >> 1;
    int kc_b = cat_ticks - kc_a;
    if (!is_warm && cat_ticks == K_cat_ && fm_->v4meta.K_2a + fm_->v4meta.K_2b == K_cat_) {
      kc_a = fm_->v4meta.K_2a; kc_b = fm_->v4meta.K_2b;
    } else if (is_warm && cat_ticks == k_cat_ && fm_->v4meta.Kw_2a + fm_->v4meta.Kw_2b == k_cat_) {
      kc_a = fm_->v4meta.Kw_2a; kc_b = fm_->v4meta.Kw_2b;
    }
    if (!is_warm) {
      if (kc_a > 0) {
        std::memcpy(xs_, u_, sizeof(float) * size_t(Dtot_) * Np_);
        for (int t = 0; t < kc_a; ++t) CatcherTickAvx2(fm_->stages[0], xs_, u_);
        std::memcpy(X_, xs_, sizeof(float) * size_t(Dtot_) * Np_);
        for (int t = 0; t < kc_b; ++t) CatcherTickAvx2(fm_->stages[1], X_, xs_);
      } else {
        std::memcpy(xs_, u_, sizeof(float) * size_t(Dtot_) * Np_);
        std::memcpy(X_, u_, sizeof(float) * size_t(Dtot_) * Np_);
        for (int t = 0; t < kc_b; ++t) CatcherTickAvx2(fm_->stages[1], X_, u_);
      }
    } else {
      // ExactXAXB: xs_ holds X_A_parent (mapped), X_ holds X_B_parent (mapped)!
      if (kc_a > 0) {
        for (int t = 0; t < kc_a; ++t) CatcherTickAvx2(fm_->stages[0], xs_, u_);
        for (int t = 0; t < kc_b; ++t) CatcherTickAvx2(fm_->stages[1], X_, xs_);
      } else {
        for (int t = 0; t < kc_b; ++t) CatcherTickAvx2(fm_->stages[1], X_, u_);
      }
    }
  }

  void CatcherTickAvx2(const FastModelData::FastStageData& st, float* Xc, const float* anchor) noexcept {
    CatcherLocalAvx2(st, Xc, anchor);
    CatcherAttnAvx2(st, Xc);
    CatcherMlpAvx2(st, Xc);
  }

  void CatcherLocalAvx2(const FastModelData::FastStageData& st, float* Xc, const float* anchor) noexcept {
    // (0)+(1) Fused Pre-tick tether to `anchor` + sequential RMSNorm -> nx_
    TetherRmsAllAvx2(Xc, anchor, st.cat_alpha.data(), st.cat_g1.data(), nx_);
    const float* ep = nx_;
    const float* em = nx_ + size_t(De_h_) * Np_;
    const float* op = nx_ + size_t(De_) * Np_;
    const float* om = op + size_t(Do_h_) * Np_;
    float* Xp = Xc;
    float* Xm = Xc + size_t(De_h_) * Np_;
    float* Xop = Xc + size_t(De_) * Np_;
    float* Xom = Xop + size_t(Do_h_) * Np_;
    const int R = fm_->R, C = fm_->C, PC = fm_->PC;
    const int d0 = fm_->disp_off[0], d1 = fm_->disp_off[1], d2 = fm_->disp_off[2];
    const int d3 = fm_->disp_off[3], d4 = fm_->disp_off[4], d5 = fm_->disp_off[5];
    const bool drop_fl = (fm_->v4meta.drop_fl != 0);
    const int off_e0 = drop_fl ? De_h_ : De_, off_e1 = off_e0 + Do_h_;
    const int off_o0 = drop_fl ? Do_h_ : Do_, off_o1 = off_o0 + De_h_;
    const int in_pw_e = drop_fl ? (De_h_ + Do_) : Dtot_;
    const int in_pw_o = drop_fl ? (Do_h_ + De_) : Dtot_;

    auto run_group = [&](auto drop_fl_tag, const float* src, int nch,
                         const float* dw, const float* fl, const float* drmp, const float* drmm,
                         float* dst_s, float* dst_f, float* dst_mp, float* dst_mm) {
      constexpr bool kDropFl = decltype(drop_fl_tag)::value;
      for (int ch0 = 0; ch0 < nch; ch0 += 4) {
        const int nb = std::min(4, nch - ch0);
        // 1) Non-overlapping 4-ch scatter into L1d-hot pad_loc_[0..3] (3.8 KiB, zero STLF stall!)
        for (int b = 0; b < nb; ++b) {
          const float* xc = src + size_t(ch0 + b) * Np_;
          float* dp = pad_loc_ + size_t(b) * PadN_;
          if (C == 11) {
            for (int r = 0; r < R; ++r) {
              float* dr = dp + (r + 2) * PC + 2;
              const float* sr = xc + r * 11;
              _mm256_storeu_ps(dr, _mm256_loadu_ps(sr));
              dr[8] = sr[8]; dr[9] = sr[9]; dr[10] = sr[10];
            }
          } else if (C == 9) {
            for (int r = 0; r < R; ++r) {
              float* dr = dp + (r + 2) * PC + 2;
              const float* sr = xc + r * 9;
              _mm256_storeu_ps(dr, _mm256_loadu_ps(sr));
              dr[8] = sr[8];
            }
          } else {
            for (int r = 0; r < R; ++r) std::memcpy(dp + (r + 2) * PC + 2, xc + r * C, sizeof(float) * C);
          }
        }
        // 2) Zero-spill stencil directly into sector feature matrices loc_{pp,pm,mp,mm}_
        for (int b = 0; b < nb; ++b) {
          const int ch = ch0 + b;
          const float* dp = pad_loc_ + size_t(b) * PadN_;
          const float* kd = dw + size_t(ch) * 5;
          const float* kf = kDropFl ? nullptr : (fl + size_t(ch) * 2);
          const float* kmp = drmp + size_t(ch) * 3;
          const float* kmm = drmm + size_t(ch) * 3;
          // Hoist 7 constants (<= 15 YMM peak -> 0 YMM spills on kDropFl!) and broadcast 4 single-use ones
          const __m256 vkd1 = _mm256_set1_ps(kd[1]), vkd2 = _mm256_set1_ps(kd[2]);
          const __m256 vkd3 = _mm256_set1_ps(kd[3]), vkd4 = _mm256_set1_ps(kd[4]);
          const __m256 vkmp0 = _mm256_set1_ps(kmp[0]), vkmp2 = _mm256_set1_ps(kmp[2]);
          const __m256 vkmm0 = _mm256_set1_ps(kmm[0]), vkmm2 = _mm256_set1_ps(kmm[2]);
          float* ys = dst_s + size_t(ch) * Np_;
          float* yf = kDropFl ? nullptr : (dst_f + size_t(ch) * Np_);
          float* ymp = dst_mp + size_t(ch) * Np_;
          float* ymm = dst_mm + size_t(ch) * Np_;
          auto eval8 = [&](const float* base, int dst_off) {
            __m256 rs = _mm256_mul_ps(_mm256_broadcast_ss(kd + 0), _mm256_loadu_ps(base));
            const __m256 a0 = _mm256_loadu_ps(base + d0), b0 = _mm256_loadu_ps(base - d0);
            const __m256 a1 = _mm256_loadu_ps(base + d1), b1 = _mm256_loadu_ps(base - d1);
            const __m256 S0 = _mm256_add_ps(a0, b0), S1 = _mm256_add_ps(a1, b1);
            const __m256 D0 = _mm256_sub_ps(a0, b0), D1 = _mm256_sub_ps(a1, b1);
            rs = _mm256_fmadd_ps(vkd1, _mm256_add_ps(S0, S1), rs);
            __m256 rf = kDropFl ? _mm256_setzero_ps() : _mm256_mul_ps(_mm256_broadcast_ss(kf + 0), _mm256_sub_ps(S0, S1));
            __m256 rmp = _mm256_mul_ps(vkmp0, _mm256_add_ps(D0, D1));
            __m256 rmm = _mm256_mul_ps(vkmm0, _mm256_sub_ps(D0, D1));
            const __m256 a2 = _mm256_loadu_ps(base + d2), b2 = _mm256_loadu_ps(base - d2);
            rs  = _mm256_fmadd_ps(vkd2, _mm256_add_ps(a2, b2), rs);
            rmm = _mm256_fmadd_ps(_mm256_broadcast_ss(kmm + 1), _mm256_sub_ps(a2, b2), rmm);
            const __m256 a3 = _mm256_loadu_ps(base + d3), b3 = _mm256_loadu_ps(base - d3);
            rs  = _mm256_fmadd_ps(vkd3, _mm256_add_ps(a3, b3), rs);
            rmp = _mm256_fmadd_ps(_mm256_broadcast_ss(kmp + 1), _mm256_sub_ps(a3, b3), rmp);
            const __m256 a4 = _mm256_loadu_ps(base + d4), b4 = _mm256_loadu_ps(base - d4);
            const __m256 a5 = _mm256_loadu_ps(base + d5), b5 = _mm256_loadu_ps(base - d5);
            const __m256 S4 = _mm256_add_ps(a4, b4), S5 = _mm256_add_ps(a5, b5);
            const __m256 D4 = _mm256_sub_ps(a4, b4), D5 = _mm256_sub_ps(a5, b5);
            rs  = _mm256_fmadd_ps(vkd4, _mm256_add_ps(S4, S5), rs);
            if constexpr (!kDropFl) rf = _mm256_fmadd_ps(_mm256_broadcast_ss(kf + 1), _mm256_sub_ps(S4, S5), rf);
            rmp = _mm256_fmadd_ps(vkmp2, _mm256_sub_ps(D4, D5), rmp);
            rmm = _mm256_fmadd_ps(vkmm2, _mm256_add_ps(D4, D5), rmm);
            _mm256_storeu_ps(ys + dst_off, rs);
            if constexpr (!kDropFl) _mm256_storeu_ps(yf + dst_off, rf);
            _mm256_storeu_ps(ymp + dst_off, rmp); _mm256_storeu_ps(ymm + dst_off, rmm);
          };
          if (C == 11) {
            const __m128 skd1 = _mm256_castps256_ps128(vkd1), skd2 = _mm256_castps256_ps128(vkd2);
            const __m128 skd3 = _mm256_castps256_ps128(vkd3), skd4 = _mm256_castps256_ps128(vkd4);
            const __m128 skmp0 = _mm256_castps256_ps128(vkmp0), skmp2 = _mm256_castps256_ps128(vkmp2);
            const __m128 skmm0 = _mm256_castps256_ps128(vkmm0), skmm2 = _mm256_castps256_ps128(vkmm2);
            for (int r = 0; r < R; ++r) {
              const float* base = dp + (r + 2) * PC + 2;
              const int d_row = r * 11;
              eval8(base, d_row);
              const float* b8 = base + 8;
              __m128 rs = _mm_mul_ps(_mm_broadcast_ss(kd + 0), _mm_loadu_ps(b8));
              const __m128 a0 = _mm_loadu_ps(b8 + d0), b0 = _mm_loadu_ps(b8 - d0);
              const __m128 a1 = _mm_loadu_ps(b8 + d1), b1 = _mm_loadu_ps(b8 - d1);
              const __m128 S0 = _mm_add_ps(a0, b0), S1 = _mm_add_ps(a1, b1);
              const __m128 D0 = _mm_sub_ps(a0, b0), D1 = _mm_sub_ps(a1, b1);
              rs = _mm_fmadd_ps(skd1, _mm_add_ps(S0, S1), rs);
              __m128 rf = kDropFl ? _mm_setzero_ps() : _mm_mul_ps(_mm_broadcast_ss(kf + 0), _mm_sub_ps(S0, S1));
              __m128 rmp = _mm_mul_ps(skmp0, _mm_add_ps(D0, D1));
              __m128 rmm = _mm_mul_ps(skmm0, _mm_sub_ps(D0, D1));
              const __m128 a2 = _mm_loadu_ps(b8 + d2), b2 = _mm_loadu_ps(b8 - d2);
              rs  = _mm_fmadd_ps(skd2, _mm_add_ps(a2, b2), rs);
              rmm = _mm_fmadd_ps(_mm_broadcast_ss(kmm + 1), _mm_sub_ps(a2, b2), rmm);
              const __m128 a3 = _mm_loadu_ps(b8 + d3), b3 = _mm_loadu_ps(b8 - d3);
              rs  = _mm_fmadd_ps(skd3, _mm_add_ps(a3, b3), rs);
              rmp = _mm_fmadd_ps(_mm_broadcast_ss(kmp + 1), _mm_sub_ps(a3, b3), rmp);
              const __m128 a4 = _mm_loadu_ps(b8 + d4), b4 = _mm_loadu_ps(b8 - d4);
              const __m128 a5 = _mm_loadu_ps(b8 + d5), b5 = _mm_loadu_ps(b8 - d5);
              const __m128 S4 = _mm_add_ps(a4, b4), S5 = _mm_add_ps(a5, b5);
              const __m128 D4 = _mm_sub_ps(a4, b4), D5 = _mm_sub_ps(a5, b5);
              rs  = _mm_fmadd_ps(skd4, _mm_add_ps(S4, S5), rs);
              if constexpr (!kDropFl) rf = _mm_fmadd_ps(_mm_broadcast_ss(kf + 1), _mm_sub_ps(S4, S5), rf);
              rmp = _mm_fmadd_ps(skmp2, _mm_sub_ps(D4, D5), rmp);
              rmm = _mm_fmadd_ps(skmm2, _mm_add_ps(D4, D5), rmm);
              _mm_storeu_ps(ys + d_row + 8, rs);
              if constexpr (!kDropFl) _mm_storeu_ps(yf + d_row + 8, rf);
              _mm_storeu_ps(ymp + d_row + 8, rmp); _mm_storeu_ps(ymm + d_row + 8, rmm);
            }
            ys[N_] = ymp[N_] = ymm[N_] = 0.0f;
            if constexpr (!kDropFl) yf[N_] = 0.0f;
          } else {
            for (int r = 0; r < R; ++r) {
              const int p_row = (r + 2) * PC + 2, d_row = r * C;
              int c = 0;
              for (; c + 8 <= C; c += 8) eval8(dp + p_row + c, d_row + c);
              for (; c < C; ++c) {
                const int p = p_row + c, i = d_row + c;
                const float S0 = dp[p + d0] + dp[p - d0], D0 = dp[p + d0] - dp[p - d0];
                const float S1 = dp[p + d1] + dp[p - d1], D1 = dp[p + d1] - dp[p - d1];
                const float S2 = dp[p + d2] + dp[p - d2], D2 = dp[p + d2] - dp[p - d2];
                const float S3 = dp[p + d3] + dp[p - d3], D3 = dp[p + d3] - dp[p - d3];
                const float S4 = dp[p + d4] + dp[p - d4], D4 = dp[p + d4] - dp[p - d4];
                const float S5 = dp[p + d5] + dp[p - d5], D5 = dp[p + d5] - dp[p - d5];
                ys[i]  = kd[0] * dp[p] + kd[1] * (S0 + S1) + kd[2] * S2 + kd[3] * S3 + kd[4] * (S4 + S5);
                if constexpr (!kDropFl) yf[i] = kf[0] * (S0 - S1) + kf[1] * (S4 - S5);
                ymp[i] = kmp[0] * (D0 + D1) + kmp[1] * D3 + kmp[2] * (D4 - D5);
                ymm[i] = kmm[0] * (D0 - D1) + kmm[1] * D2 + kmm[2] * (D4 + D5);
              }
            }
          }
        }
      }
    };

    if (drop_fl) {
      run_group(std::true_type{}, ep, De_h_, st.dw_pp.data(), nullptr,
                st.dr_mp_e.data(), st.dr_mm_e.data(),
                loc_pp_, nullptr, loc_mp_ + size_t(off_o0) * Np_, loc_mm_ + size_t(off_o1) * Np_);
      run_group(std::true_type{}, em, De_h_, st.dw_pm.data(), nullptr,
                st.dr_mp_e.data() + size_t(De_h_) * 3, st.dr_mm_e.data() + size_t(De_h_) * 3,
                loc_pm_, nullptr, loc_mm_ + size_t(off_o0) * Np_, loc_mp_ + size_t(off_o1) * Np_);
      run_group(std::true_type{}, op, Do_h_, st.dw_mp.data(), nullptr,
                st.dr_mp_o.data(), st.dr_mm_o.data(),
                loc_mp_, nullptr, loc_pp_ + size_t(off_e0) * Np_, loc_pm_ + size_t(off_e1) * Np_);
      run_group(std::true_type{}, om, Do_h_, st.dw_mm.data(), nullptr,
                st.dr_mp_o.data() + size_t(Do_h_) * 3, st.dr_mm_o.data() + size_t(Do_h_) * 3,
                loc_mm_, nullptr, loc_pm_ + size_t(off_e0) * Np_, loc_pp_ + size_t(off_e1) * Np_);
    } else {
      run_group(std::false_type{}, ep, De_h_, st.dw_pp.data(), st.fl_pp.data(),
                st.dr_mp_e.data(), st.dr_mm_e.data(),
                loc_pp_, loc_pm_ + size_t(De_h_) * Np_, loc_mp_ + size_t(off_o0) * Np_, loc_mm_ + size_t(off_o1) * Np_);
      run_group(std::false_type{}, em, De_h_, st.dw_pm.data(), st.fl_pm.data(),
                st.dr_mp_e.data() + size_t(De_h_) * 3, st.dr_mm_e.data() + size_t(De_h_) * 3,
                loc_pm_, loc_pp_ + size_t(De_h_) * Np_, loc_mm_ + size_t(off_o0) * Np_, loc_mp_ + size_t(off_o1) * Np_);
      run_group(std::false_type{}, op, Do_h_, st.dw_mp.data(), st.fl_mp.data(),
                st.dr_mp_o.data(), st.dr_mm_o.data(),
                loc_mp_, loc_mm_ + size_t(Do_h_) * Np_, loc_pp_ + size_t(off_e0) * Np_, loc_pm_ + size_t(off_e1) * Np_);
      run_group(std::false_type{}, om, Do_h_, st.dw_mm.data(), st.fl_mm.data(),
                st.dr_mp_o.data() + size_t(Do_h_) * 3, st.dr_mm_o.data() + size_t(Do_h_) * 3,
                loc_mm_, loc_mp_ + size_t(Do_h_) * Np_, loc_pm_ + size_t(off_e0) * Np_, loc_pp_ + size_t(off_e1) * Np_);
    }

    // ONLY 4 full linear-packed 3x4 pw GEMMs directly into Xc (1x RMW over Xc vs 5-7x!)
    MatmulPacked32Avx2(st.pw_pp_s32.data(), st.pw_pp_s.data(), De_h_, in_pw_e, loc_pp_, Nw_, Np_, Xp,  true);
    MatmulPacked32Avx2(st.pw_pm_s32.data(), st.pw_pm_s.data(), De_h_, in_pw_e, loc_pm_, Nw_, Np_, Xm,  true);
    MatmulPacked32Avx2(st.pw_mp_s32.data(), st.pw_mp_s.data(), Do_h_, in_pw_o, loc_mp_, Nw_, Np_, Xop, true);
    MatmulPacked32Avx2(st.pw_mm_s32.data(), st.pw_mm_s.data(), Do_h_, in_pw_o, loc_mm_, Nw_, Np_, Xom, true);
  }

  void CatcherAttnAvx2(const FastModelData::FastStageData& st, float* Xc) noexcept {
    const bool drop_vo = (fm_->v4meta.drop_att_vo_odd != 0) || (dvo_ == 0);
    // (2) Exact sigma-paired Polar/Yukawa Attention (linear-packed [Wq;Wk;Wve] & Woe!)
    if (drop_vo) {
      RmsEvenAvx2(Xc, st.cat_g3.data(), nx_);
    } else {
      RmsAllAvx2(Xc, st.cat_g3.data(), nx_);
    }
    const float* ep = nx_;
    const float* em = nx_ + size_t(De_h_) * Np_;
    const int n_qkv = 2 * Hp_ * dh_ + Hp_ * dve_;
    PairProjPacked32Avx2(st.att_Wqkv_p32.data(), st.att_Wqkv_m32.data(),
                         st.att_Wqkv_p.data(), st.att_Wqkv_m.data(),
                         n_qkv, De_h_, ep, em, Nw_, Np_, qkv_a_, qkv_b_);
    if (!drop_vo) {
      const float* op = nx_ + size_t(De_) * Np_;
      const float* om = op + size_t(Do_h_) * Np_;
      PairProjPacked32Avx2(st.att_Wvo_p32.data(), st.att_Wvo_m32.data(),
                           st.att_Wvo_p.data(), st.att_Wvo_m.data(),
                           Hp_ * dvo_, Do_h_, op, om, Nw_, Np_, voa_, vob_);
    }

    const float* p_voa = drop_vo ? nullptr : voa_;
    const float* p_vob = drop_vo ? nullptr : vob_;
    float* p_aoa = drop_vo ? nullptr : aoa_;
    float* p_aob = drop_vo ? nullptr : aob_;

    if (dh_ == 2 || dh_ == 3 || dh_ == 4 || dh_ == 8) {
      if (dh_ == 2) {
        RunHeadsAvx2T24<false, 2>(qa_, ka_, vea_, p_voa, st.bias_a_T.data(), st.bias_a_pad.data(), aea_, nullptr, p_aoa, nullptr);
        RunHeadsAvx2T24<true,  2>(qb_, kb_, veb_, p_vob, st.bias_b_T.data(), st.bias_b_pad.data(), aea_, aeb_,    p_aoa, p_aob);
      } else if (dh_ == 3) {
        RunHeadsAvx2T24<false, 3>(qa_, ka_, vea_, p_voa, st.bias_a_T.data(), st.bias_a_pad.data(), aea_, nullptr, p_aoa, nullptr);
        RunHeadsAvx2T24<true,  3>(qb_, kb_, veb_, p_vob, st.bias_b_T.data(), st.bias_b_pad.data(), aea_, aeb_,    p_aoa, p_aob);
      } else if (dh_ == 4) {
        RunHeadsAvx2T24<false, 4>(qa_, ka_, vea_, p_voa, st.bias_a_T.data(), st.bias_a_pad.data(), aea_, nullptr, p_aoa, nullptr);
        RunHeadsAvx2T24<true,  4>(qb_, kb_, veb_, p_vob, st.bias_b_T.data(), st.bias_b_pad.data(), aea_, aeb_,    p_aoa, p_aob);
      } else {
        RunHeadsAvx2T24<false, 8>(qa_, ka_, vea_, p_voa, st.bias_a_T.data(), st.bias_a_pad.data(), aea_, nullptr, p_aoa, nullptr);
        RunHeadsAvx2T24<true,  8>(qb_, kb_, veb_, p_vob, st.bias_b_T.data(), st.bias_b_pad.data(), aea_, aeb_,    p_aoa, p_aob);
      }
      MatmulPacked32Avx2(st.att_Woe_pp_s32.data(), st.att_Woe_pp_s.data(), De_h_, Hp_ * dve_, aea_, Nw_, Np_, Xc, true);
      MatmulPacked32Avx2(st.att_Woe_pm_s32.data(), st.att_Woe_pm_s.data(), De_h_, Hp_ * dve_, aeb_, Nw_, Np_, Xc + size_t(De_h_) * Np_, true);
      if (!drop_vo) {
        MatmulPacked32Avx2(st.att_Woo_mp_s32.data(), st.att_Woo_mp_s.data(), Do_h_, Hp_ * dvo_, aoa_, Nw_, Np_, Xc + size_t(De_) * Np_, true);
        MatmulPacked32Avx2(st.att_Woo_mm_s32.data(), st.att_Woo_mm_s.data(), Do_h_, Hp_ * dvo_, aob_, Nw_, Np_, Xc + size_t(De_ + Do_h_) * Np_, true);
      }
    } else if (!drop_vo && dve_ == 8 && dvo_ == 4) {
      RunHeadsAvx2EO84<false>(qa_, ka_, vea_, voa_, st.bias_a_pad.data(), aea_, nullptr, aoa_, nullptr);
      RunHeadsAvx2EO84<true> (qb_, kb_, veb_, vob_, st.bias_b_pad.data(), aea_, aeb_,    aoa_, aob_);
      MatmulAvx2(st.att_Woe_pp_s.data(), De_h_, Hp_ * 8, aea_, Nw_, Np_, Xc, true);
      MatmulAvx2(st.att_Woe_pm_s.data(), De_h_, Hp_ * 8, aeb_, Nw_, Np_, Xc + size_t(De_h_) * Np_, true);
      MatmulAvx2(st.att_Woo_mp_s.data(), Do_h_, Hp_ * 4, aoa_, Nw_, Np_, Xc + size_t(De_) * Np_, true);
      MatmulAvx2(st.att_Woo_mm_s.data(), Do_h_, Hp_ * 4, aob_, Nw_, Np_, Xc + size_t(De_ + Do_h_) * Np_, true);
    } else {
      RunHeadsAvx2(qa_, ka_, vea_, p_voa, st.bias_a_pad.data(), aea_, p_aoa);
      RunHeadsAvx2(qb_, kb_, veb_, p_vob, st.bias_b_pad.data(), aeb_, p_aob);
      for (int c = 0; c < Hp_ * dve_; ++c) {
        const float* a = aea_ + size_t(c) * Np_, *b = aeb_ + size_t(c) * Np_;
        float* s = sum_buf_ + size_t(c) * Np_, *d = diff_buf_ + size_t(c) * Np_;
        for (int v = 0; v < Nw_; v += 8) {
          const __m256 va = _mm256_load_ps(a + v), vb = _mm256_load_ps(b + v);
          _mm256_store_ps(s + v, _mm256_add_ps(va, vb));
          _mm256_store_ps(d + v, _mm256_sub_ps(va, vb));
        }
      }
      MatmulAvx2(st.att_Woe_pp_s.data(), De_h_, Hp_ * dve_, sum_buf_,  Nw_, Np_, Xc, true);
      MatmulAvx2(st.att_Woe_pm_s.data(), De_h_, Hp_ * dve_, diff_buf_, Nw_, Np_, Xc + size_t(De_h_) * Np_, true);
      if (!drop_vo) {
        for (int c = 0; c < Hp_ * dvo_; ++c) {
          const float* a = aoa_ + size_t(c) * Np_, *b = aob_ + size_t(c) * Np_;
          float* s = sum_buf_ + size_t(c) * Np_, *d = diff_buf_ + size_t(c) * Np_;
          for (int v = 0; v < Nw_; v += 8) {
            const __m256 va = _mm256_load_ps(a + v), vb = _mm256_load_ps(b + v);
            _mm256_store_ps(s + v, _mm256_add_ps(va, vb));
            _mm256_store_ps(d + v, _mm256_sub_ps(va, vb));
          }
        }
        MatmulAvx2(st.att_Woo_mp_s.data(), Do_h_, Hp_ * dvo_, sum_buf_,  Nw_, Np_, Xc + size_t(De_) * Np_, true);
        MatmulAvx2(st.att_Woo_mm_s.data(), Do_h_, Hp_ * dvo_, diff_buf_, Nw_, Np_, Xc + size_t(De_ + Do_h_) * Np_, true);
      }
    }
  }

  void CatcherMlpAvx2(const FastModelData::FastStageData& st, float* Xc) noexcept {
    const auto& cf = fm_->mdl.cfg;
    // (3) Fused RMSNorm + SE stats (or Strip-5 40-scalar Physical Thermostat!) + in-place SE affine + 3x4 Fused Cubic/Phi_4 & Odd-Odd!
    const float* se_in_ptr = nullptr;
    int se_in_dim = Cpp_;
    if (fm_->v4meta.se_phys_thermostat) {
      float s2_phys[12];
      RmsAllWithPhysStatsAvx2(Xc, st.cat_g2.data(), nx_, ctx_pm_.data(), s2_phys);
      const int n_s1 = int(s1_phys_.size());
      std::memcpy(ctx_phys_.data(), s1_phys_.data(), sizeof(float) * size_t(n_s1));
      std::memcpy(ctx_phys_.data() + n_s1, s2_phys, sizeof(float) * 12);
      se_in_ptr = ctx_phys_.data();
      se_in_dim = fm_->v4meta.f_phys_tot;
    } else {
      float* ch_mean = ch_mean_.data();
      float* ch_rms = ch_rms_.data();
      RmsAllWithStatsAvx2(Xc, st.cat_g2.data(), nx_, ch_mean, ch_rms);
      for (int c = 0; c < De_h_; ++c) {
        ctx_pp_[c] = ch_mean[c];
        ctx_pp_[De_h_ + c] = ch_rms[c];
        ctx_pp_[2 * De_h_ + c] = ch_rms[De_h_ + c];
        ctx_pm_[c] = ch_mean[De_h_ + c];
      }
      for (int c = 0; c < Do_h_; ++c) {
        ctx_pp_[3 * De_h_ + c] = ch_rms[De_ + c];
        ctx_pp_[3 * De_h_ + Do_h_ + c] = ch_rms[De_ + Do_h_ + c];
      }
      se_in_ptr = ctx_pp_.data();
      se_in_dim = Cpp_;
    }

    if (se_r_ > 0) {
      MatVecAvx2(st.se_W1pp.data(), nullptr, se_r_, se_in_dim, se_in_ptr, se_h_.data());
      MatVecAvx2(st.se_W2pp.data(), st.se_bpp.data(), Cpp_, se_r_, se_h_.data(), se_pp_.data());
    } else {
      MatVecAvx2(st.se_Wpp.data(), st.se_bpp.data(), Cpp_, se_in_dim, se_in_ptr, se_pp_.data());
    }
    if (fm_->v4meta.se_pm_r > 0) {
      const int r_pm = fm_->v4meta.se_pm_r;
      MatVecAvx2(st.se_W1pm.data(), nullptr, r_pm, De_h_, ctx_pm_.data(), se_pm_h_.data());
      MatVecAvx2(st.se_W2pm.data(), nullptr, De_h_, r_pm, se_pm_h_.data(), se_pm_.data());
    } else {
      MatVecAvx2(st.se_Wpm.data(), nullptr, De_h_, De_h_, ctx_pm_.data(), se_pm_.data());
    }

    // In-place SE affine + 3x4 Fused Cubic/Phi4 & Odd-Odd + pre-scaled ls2
    float* eps = nx_;
    float* ems = nx_ + size_t(De_h_) * Np_;
    float* ops = nx_ + size_t(De_) * Np_;
    float* oms = ops + size_t(Do_h_) * Np_;
    for (int c = 0; c < De_h_; ++c) {
      const __m256 sp = _mm256_set1_ps(1.0f + se_pp_[c]);
      const __m256 sm = _mm256_set1_ps(1.0f + se_pp_[De_h_ + c]);
      const __m256 bp = _mm256_set1_ps(se_pp_[2 * De_h_ + c]);
      const __m256 bm = _mm256_set1_ps(se_pm_[c]);
      float* cp = eps + size_t(c) * Np_;
      float* cm = ems + size_t(c) * Np_;
      for (int v = 0; v < Nw_; v += 8) {
        _mm256_store_ps(cp + v, _mm256_fmadd_ps(_mm256_load_ps(cp + v), sp, bp));
        _mm256_store_ps(cm + v, _mm256_fmadd_ps(_mm256_load_ps(cm + v), sm, bm));
      }
    }
    for (int c = 0; c < Do_h_; ++c) {
      const __m256 sp = _mm256_set1_ps(1.0f + se_pp_[3 * De_h_ + c]);
      const __m256 sm = _mm256_set1_ps(1.0f + se_pp_[3 * De_h_ + Do_h_ + c]);
      float* cp = ops + size_t(c) * Np_;
      float* cm = oms + size_t(c) * Np_;
      for (int v = 0; v < Nw_; v += 8) {
        _mm256_store_ps(cp + v, _mm256_mul_ps(_mm256_load_ps(cp + v), sp));
        _mm256_store_ps(cm + v, _mm256_mul_ps(_mm256_load_ps(cm + v), sm));
      }
    }

    if (fm_->v4meta.exact_grad_phi4) {
      const bool use_huber = (fm_->v4meta.phi4_huber != 0 && fm_->v4meta.phi4_huber_a > 0.0f);
      const bool drop_c0 = (fm_->v4meta.drop_c0 != 0);
      auto run_phi4 = [&](auto pq_tag, auto hub_tag, auto c0_tag) {
        constexpr bool kPQ = decltype(pq_tag)::value;
        constexpr bool kHub = decltype(hub_tag)::value;
        constexpr bool kDC0 = decltype(c0_tag)::value;
        FusedPairCubicPhi4DownPackedAvx2<false, kPQ, kHub, kDC0>(
            st.cb_Wge_p.data(), st.cb_Wge_m.data(), De_h_, eps, ems,
            st.cb_Wue_p.data(), st.cb_Wue_m.data(), De_h_, eps, ems,
            st.cb_ce.data(), st.phi4_e_blks,
            kHub ? st.phi4_ak_e.data() : nullptr,
            De_h_, 0, Nw_, Np_, Xc, Xc + size_t(De_h_) * Np_, nullptr, nullptr);
        FusedPairCubicPhi4DownPackedAvx2<true, kPQ, kHub, kDC0>(
            st.cb_Wgo_p.data(), st.cb_Wgo_m.data(), De_h_, eps, ems,
            st.cb_Wuo_p.data(), st.cb_Wuo_m.data(), Do_h_, ops, oms,
            st.cb_co.data(), st.phi4_o_blks,
            kHub ? st.phi4_ak_o.data() : nullptr,
            Do_h_, De_h_, Nw_, Np_, Xc + size_t(De_) * Np_, Xc + size_t(De_ + Do_h_) * Np_,
            Xc, Xc + size_t(De_h_) * Np_);
      };
      if (use_huber && !fm_->v4meta.router_pure_quad) {
        if (drop_c0) run_phi4(std::false_type{}, std::true_type{}, std::true_type{});
        else         run_phi4(std::false_type{}, std::true_type{}, std::false_type{});
      } else if (use_huber && fm_->v4meta.router_pure_quad) {
        run_phi4(std::true_type{}, std::true_type{}, std::true_type{});
      } else if (fm_->v4meta.router_pure_quad) {
        run_phi4(std::true_type{}, std::false_type{}, std::true_type{});
      } else {
        if (drop_c0) run_phi4(std::false_type{}, std::false_type{}, std::true_type{});
        else         run_phi4(std::false_type{}, std::false_type{}, std::false_type{});
      }
    } else {
      if (Me_ <= 160) {
        FusedPairCubicDownAvx2(st.cb_Wge_p.data(), st.cb_Wge_m.data(), De_h_, eps, ems,
                               cf.tied_cubic ? nullptr : st.cb_Wue_p.data(),
                               cf.tied_cubic ? nullptr : st.cb_Wue_m.data(), De_h_, eps, ems,
                               st.cb_ce.data(), Me_, cf.tied_cubic != 0,
                               st.cb_Wde_pp_s.data(), st.cb_Wde_pm_s.data(), De_h_,
                               Nw_, Np_, Xc, Xc + size_t(De_h_) * Np_);
      } else {
        FusedPairCubicAvx2(st.cb_Wge_p.data(), st.cb_Wge_m.data(), De_h_, eps, ems,
                           cf.tied_cubic ? nullptr : st.cb_Wue_p.data(),
                           cf.tied_cubic ? nullptr : st.cb_Wue_m.data(), De_h_, eps, ems,
                           st.cb_ce.data(), Me_, cf.tied_cubic != 0, Nw_, Np_, sum_buf_, diff_buf_);
        MatmulAvx2(st.cb_Wde_pp_s.data(), De_h_, Me_, sum_buf_,  Nw_, Np_, Xc, true);
        MatmulAvx2(st.cb_Wde_pm_s.data(), De_h_, Me_, diff_buf_, Nw_, Np_, Xc + size_t(De_h_) * Np_, true);
      }

      if (Mo_ <= 160) {
        FusedPairCubicDownAvx2(st.cb_Wgo_p.data(), st.cb_Wgo_m.data(), De_h_, eps, ems,
                               st.cb_Wuo_p.data(), st.cb_Wuo_m.data(), Do_h_, ops, oms,
                               st.cb_co.data(), Mo_, false,
                               st.cb_Wdo_mp_s.data(), st.cb_Wdo_mm_s.data(), Do_h_,
                               Nw_, Np_, Xc + size_t(De_) * Np_, Xc + size_t(De_ + Do_h_) * Np_);
      } else {
        FusedPairCubicAvx2(st.cb_Wgo_p.data(), st.cb_Wgo_m.data(), De_h_, eps, ems,
                           st.cb_Wuo_p.data(), st.cb_Wuo_m.data(), Do_h_, ops, oms,
                           st.cb_co.data(), Mo_, false, Nw_, Np_, sum_buf_, diff_buf_);
        MatmulAvx2(st.cb_Wdo_mp_s.data(), Do_h_, Mo_, sum_buf_,  Nw_, Np_, Xc + size_t(De_) * Np_, true);
        MatmulAvx2(st.cb_Wdo_mm_s.data(), Do_h_, Mo_, diff_buf_, Nw_, Np_, Xc + size_t(De_ + Do_h_) * Np_, true);
      }
    }

    // Fused Linear-Packed Odd x Odd Chiral Flux -> L1d-tiled directly into Xc
    if (Moo_ <= 160) {
      FusedPairOddOddDownPackedAvx2(st.oo_W1_p32.data(), st.oo_W1_m32.data(),
                                    st.oo_W2_p32.data(), st.oo_W2_m32.data(),
                                    st.oo_W1_p.data(), st.oo_W1_m.data(),
                                    st.oo_W2_p.data(), st.oo_W2_m.data(),
                                    Moo_, Do_h_, ops, oms,
                                    st.oo_Wpp_s32.data(), st.oo_Wpm_s32.data(),
                                    st.oo_Wpp_s.data(), st.oo_Wpm_s.data(), De_h_,
                                    Nw_, Np_, Xc, Xc + size_t(De_h_) * Np_);
    } else {
      FusedPairOddOddAvx2(st.oo_W1_p.data(), st.oo_W1_m.data(),
                          st.oo_W2_p.data(), st.oo_W2_m.data(),
                          Moo_, Do_h_, ops, oms, Nw_, Np_, sum_buf_, diff_buf_);
      MatmulAvx2(st.oo_Wpp_s.data(), De_h_, Moo_, sum_buf_,  Nw_, Np_, Xc, true);
      MatmulAvx2(st.oo_Wpm_s.data(), De_h_, Moo_, diff_buf_, Nw_, Np_, Xc + size_t(De_h_) * Np_, true);
    }
  }

  // ---- 5. Final Norm + Pooled Linear Value/Margin (optional Policy-Weighted Pool) + Factorized Policy ----
  void ReadoutAvx2(const uint8_t* ct, float* logits, float* value, float* margin) noexcept {
    const auto& mdl = fm_->mdl;
    const auto& cf = mdl.cfg;
    const float invN = 1.0f / float(N_);
    float* ch_mean = ch_mean_.data();
    float* ch_rms = ch_rms_.data();
    RmsAllWithStatsAvx2(X_, mdl.gf.data(), nx_, ch_mean, ch_rms);
    for (int c = 0; c < De_; ++c) { z_[c] = ch_mean[c]; z_[De_ + c] = ch_rms[c]; }
    for (int c = 0; c < Do_; ++c) z_[2 * De_ + c] = ch_rms[De_ + c];
    int cnt[3] = {0, 0, 0};
    for (int i = 0; i < N_; ++i) ++cnt[ct[i]];
    for (int q = 0; q < 3; ++q) z_[2 * De_ + Do_ + q] = float(cnt[q]) * invN;

    const int Z = cf.Z();
    const bool pol_pool = (fm_->v4meta.val_pol_pool != 0);
    const bool dead_rd = (fm_->v4meta.dead_rd_pruned != 0);

    // Compute policy logits first whenever requested OR needed by policy-weighted value pooling
    if (logits || pol_pool || dead_rd) {
      for (int r = 0; r < cf.pr; ++r) {
        float s = 0.0f;
        const float* pv = mdl.p_V.data() + size_t(r) * Z;
        for (int c = 0; c < Z; ++c) s += pv[c] * z_[c];
        vz_[r] = s;
      }
      for (int c = 0; c < De_; ++c) {
        float w = mdl.p_w[c];
        for (int r = 0; r < cf.pr; ++r) w += vz_[r] * mdl.p_U[size_t(r) * De_ + c];
        weff_[c] = w;
      }
      const __m256 bp = _mm256_set1_ps(mdl.p_b[0]);
      for (int v = 0; v < Nw_; v += 8) {
        __m256 acc = bp;
        for (int c = 0; c < De_; ++c)
          acc = _mm256_fmadd_ps(_mm256_set1_ps(weff_[c]), _mm256_load_ps(nx_ + size_t(c) * Np_ + v), acc);
        _mm256_store_ps(att_ + v, acc);
      }
      if (logits) std::memcpy(logits, att_, sizeof(float) * N_);
    }

    if (!pol_pool && !dead_rd) {
      float sv = mdl.h_bv[0], sm = mdl.h_bm[0];
      for (int c = 0; c < Z; ++c) { sv += mdl.h_wv[c] * z_[c]; sm += mdl.h_wm[c] * z_[c]; }
      if (value) *value = std::tanh(sv);
      if (margin) *margin = std::tanh(sm);
      return;
    }

    // Policy softmax on empty squares (fallback to all squares if board is full)
    const bool any_emp = (cnt[2] > 0);
    float mx = -1e30f;
    for (int i = 0; i < N_; ++i) {
      if (!any_emp || ct[i] == 2) mx = std::max(mx, att_[i]);
    }
    alignas(32) float pp[256];
    float psum = 0.0f;
    for (int i = 0; i < N_; ++i) {
      if (!any_emp || ct[i] == 2) {
        const float w = std::exp(att_[i] - mx);
        pp[i] = w;
        psum += w;
      } else {
        pp[i] = 0.0f;
      }
    }
    for (int i = N_; i < Nw_; ++i) pp[i] = 0.0f;
    const float invp = 1.0f / std::max(psum, 1e-12f);

    if (dead_rd) {
      // Exact Strip 3 / Strip 4 symmetry-pruned Value readout: z_val = [mean_e (De), pol_e (De)] (Zv = 2 * De)
      for (int i = 0; i < N_; ++i) pp[i] *= invp;
      std::memcpy(z_val_.data(), ch_mean, sizeof(float) * De_);
      for (int c = 0; c < De_; ++c) {
        const float* xc = nx_ + size_t(c) * Np_;
        __m256 acc = _mm256_setzero_ps();
        for (int v = 0; v < Nw_; v += 8) acc = _mm256_fmadd_ps(_mm256_load_ps(pp + v), _mm256_load_ps(xc + v), acc);
        z_val_[De_ + c] = HSum256(acc);
      }
      const int Zv = 2 * De_;
      float sv = mdl.h_bv[0], sm = mdl.h_bm[0];
      for (int c = 0; c < Zv; ++c) { sv += mdl.h_wv[c] * z_val_[c]; sm += mdl.h_wm[c] * z_val_[c]; }
      if (value) *value = std::tanh(sv);
      if (margin) *margin = std::tanh(sm);
      return;
    }

    float p_ent = 0.0f, p_max = 0.0f;
    for (int i = 0; i < N_; ++i) {
      const float pi = pp[i] * invp;
      pp[i] = pi;
      if (pi > 0.0f) {
        p_ent -= pi * std::log(std::max(pi, 1e-12f));
        if (pi > p_max) p_max = pi;
      }
    }

    std::memcpy(z_val_.data(), z_.data(), sizeof(float) * Z);
    for (int c = 0; c < De_; ++c) {
      const float* xc = nx_ + size_t(c) * Np_;
      __m256 acc = _mm256_setzero_ps();
      for (int v = 0; v < Nw_; v += 8) acc = _mm256_fmadd_ps(_mm256_load_ps(pp + v), _mm256_load_ps(xc + v), acc);
      z_val_[Z + c] = HSum256(acc);
    }
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    for (int c = 0; c < Do_; ++c) {
      const float* xc = nx_ + size_t(De_ + c) * Np_;
      __m256 acc = _mm256_setzero_ps();
      for (int v = 0; v < Nw_; v += 8)
        acc = _mm256_fmadd_ps(_mm256_load_ps(pp + v), _mm256_and_ps(absm, _mm256_load_ps(xc + v)), acc);
      z_val_[Z + De_ + c] = HSum256(acc);
    }
    z_val_[Z + Dtot_ + 0] = p_ent;
    z_val_[Z + Dtot_ + 1] = p_max;

    const int Zv = Z + Dtot_ + 2;
    float sv = mdl.h_bv[0], sm = mdl.h_bm[0];
    for (int c = 0; c < Zv; ++c) { sv += mdl.h_wv[c] * z_val_[c]; sm += mdl.h_wm[c] * z_val_[c]; }
    if (value) *value = std::tanh(sv);
    if (margin) *margin = std::tanh(sm);
  }

  std::shared_ptr<const FastModelData> fm_;
  std::string name_;
  int D_ = 0, Hs_ = 0, P_ = 0, M_ = 0;
  int De_h_ = 0, Do_h_ = 0, De_ = 0, Do_ = 0, Dtot_ = 0;
  int Me_ = 0, Mo_ = 0, Moo_ = 0, se_r_ = 0, Cpp_ = 0;
  int Hp_ = 0, dh_ = 0, dve_ = 0, dvo_ = 0, dve_p_ = 8, dvo_p_ = 8;
  int N_ = 121, Nw_ = 128, Np_ = 144, PadN_ = 240, P0_ = 32, Span_ = 168;
  int K_pde_ = 14, K_cat_ = 4, k_pde_ = 2, k_cat_ = 1;
  float *S_, *Bf_, *Bconst_, *S_aos_, *Bf_aos_, *Bb_aos_, *m0_, *m1_, *m2_, *is_emp_, *sgn_t_;
  float *qpp_, *qpm_, *qmp_, *qmm_, *x0_, *x1_, *x2_, *x3_, *gpp_, *gpm_, *gmp_, *gmm_, *bpp_, *bpm_, *bmp_, *bmm_;
  float *S_soa_, *q_pad_, *Bb_q_cur_, *bf_q_, *st_pde_blk_, *x_ir_pp_, *x_ir_pm_, *x_ir_mp_, *x_ir_mm_;
  float *fpp_, *fpm_, *fmp_, *fmm_, *u_, *X_, *nx_, *xs_, *tmp_x_;
  float *loc_pp_, *loc_pm_, *loc_mp_, *loc_mm_, *dw_in_, *pad_loc_, *loc_blk_, *tmp_map_;
  float *qkv_a_, *qkv_b_, *qa_, *qb_, *ka_, *kb_, *vea_, *veb_, *voa_, *vob_, *aea_, *aeb_, *aoa_, *aob_;
  float *att_, *att_T24_, *inv_rms_, *vpack_e_, *vpack_o_, *vpack_eo_;
  float *buf_a_, *buf_b_, *buf_c_, *buf_d_, *sum_buf_, *diff_buf_;
  alignas(32) float tail_mask_[8] = {};
  std::vector<float> ctx_pp_, ctx_pm_, s1_phys_, ctx_phys_, se_h_, se_pm_h_, se_pp_, se_pm_, ch_mean_, ch_rms_, z_, z_val_, vz_, weff_;
};

}  // namespace pdec3fast
