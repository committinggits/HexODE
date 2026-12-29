#pragma once
// =============================================================================
// Ultra-fast single-thread AVX2/FMA CPU evaluator for Strip-8 SpinorFlow v3
// (`S8_spinorflow_128k`, PDEC1 ver=4 ncfg=60, 154 deployed tensors, 223,333 p,
//  126,726 B payload / 128,862 B disk, ExactXAXB coupled fixed-point cascade).
//
// Zero legacy runtime branches: compile-time specialized for exact S8 dims
// (Hs=12, D=36, M=48, De_h=40, Do_h=16, Dtot=112, Hp=3 [150,60,30 deg], dh=4,
//  dve=16, dvo=0, Me=224, Mo=64, Moo=48, SeR=32, SePmR=16, Pr=32):
//   - Exact C_2 x sigma irrep-factored Stage-1 PDE (5.44x fewer exchange MACs)
//   - Fused 19-tap d_hex <= 2 Local stencil (r=1 + 2-bridge + collinear r=2 dw2)
//     in a single zero-branch pass over L1d-hot 2-cell-padded scratch
//   - Transposed-32Q/24Q shift-free Horner Exp2 Yukawa Attention (Hp=3, dh=4)
//   - L1d-packed 32-row Fused Cubic + Exact Variational -grad Phi_4^Huber
//   - Exact Stage-1 (u_stem) -> Stage-2B direct skip anchor blend (1 FMA/vec)
//   - Zero-copy AVX2 8x8 Transpose11x11 EvalWarmFromParent (0.00e+00 parity)
//   - Zero heap allocations per Eval()/EvalWarm(); 0 YMM spills in hot loops!
// =============================================================================
#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "s8_spec.h"
#include "eval_api.h"

namespace s8fast {

static constexpr int kHs    = s8train::kS8Hs;     // 12
static constexpr int kP     = s8train::kS8P;      // 6
static constexpr int kD     = s8train::kS8D;      // 36
static constexpr int kM     = s8train::kS8Mon;    // 48
static constexpr int kDeH   = s8train::kS8Deh;    // 40
static constexpr int kDoH   = s8train::kS8Doh;    // 16
static constexpr int kDe    = s8train::kS8De;     // 80
static constexpr int kDo    = s8train::kS8Do;     // 32
static constexpr int kDtot  = s8train::kS8Dtot;   // 112
static constexpr int kCpp   = s8train::kS8Cpp;    // 152
static constexpr int kSeR   = s8train::kS8SeR;    // 32
static constexpr int kSePmR = s8train::kS8SePmR;  // 16
static constexpr int kHp    = s8train::kS8Hp;     // 3
static constexpr int kDh    = s8train::kS8Dh;     // 4
static constexpr int kDve   = s8train::kS8Dve;    // 16
static constexpr int kMe    = s8train::kS8Me;     // 224
static constexpr int kMo    = s8train::kS8Mo;     // 64
static constexpr int kMoo   = s8train::kS8Moo;    // 48
static constexpr int kPr    = s8train::kS8Pr;     // 32
static constexpr int kZ     = s8train::kS8Z;      // 195
static constexpr int kZVal  = s8train::kS8Zval;   // 160
static constexpr int kFpp   = s8train::kS8Fpp;    // 39
static constexpr int kFpm   = s8train::kS8Fpm;    // 38
static constexpr int kFmp   = s8train::kS8Fmp;    // 37
static constexpr int kFmm   = s8train::kS8Fmm;    // 37
static constexpr int kInPwE = s8train::kS8InPwE;  // 72
static constexpr int kInPwO = s8train::kS8InPwO;  // 96
static constexpr int kHalf  = 6;
static constexpr int kHalfDR[kHalf] = {0, 1, 1, 1, 2, 1};
static constexpr int kHalfDC[kHalf] = {1, 0, -1, 1, -1, -2};
static constexpr float kLog2E    = 1.44269504088896340736f;
static constexpr float kInvSqrt2 = 0.70710678118654752440f;

static inline float* Alloc64(size_t n_floats) {
  const size_t bytes = ((std::max<size_t>(1, n_floats) * sizeof(float) + 63u) & ~size_t(63u));
  void* p = std::aligned_alloc(64, bytes);
  if (!p) throw std::bad_alloc();
  std::memset(p, 0, bytes);
  return static_cast<float*>(p);
}

static inline double Softplus64(double x) noexcept {
  return (x > 20.0) ? x : std::log1p(std::exp(x));
}

static inline double Sigmoid64(double x) noexcept {
  return 1.0 / (1.0 + std::exp(-x));
}

static inline bool IsStrip8Bin(const std::string& path) {
  return s8train::IsStrip8SpinorFlowBin(path.c_str());
}

// =============================================================================
// 1. Zero-Spill AVX2/FMA Low-Level Math & Packed GEMM Microkernels
// =============================================================================
static inline __m256 Exp2Neg256(__m256 x) noexcept {
  x = _mm256_max_ps(x, _mm256_set1_ps(-80.0f));
  const __m256 magic = _mm256_set1_ps(12582912.0f + 127.0f);
  const __m256 z = _mm256_add_ps(x, magic);
  const __m256 f = _mm256_sub_ps(x, _mm256_sub_ps(z, magic));
  __m256 p = _mm256_fmadd_ps(_mm256_set1_ps(9.57003888e-3f), f, _mm256_set1_ps(5.59176803e-2f));
  p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(2.40247443e-1f));
  p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(6.93121850e-1f));
  p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(9.99999285e-1f));
  const __m256 pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_castps_si256(z), 23));
  return _mm256_mul_ps(p, pow2n);
}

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
  const __m256 r = _mm256_rcp_ps(d);
  return _mm256_mul_ps(r, _mm256_fnmadd_ps(d, r, _mm256_set1_ps(2.0f)));
}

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

static inline float HSum256(__m256 v) noexcept {
  __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  a = _mm_add_ps(a, _mm_movehl_ps(a, a));
  a = _mm_add_ss(a, _mm_movehdup_ps(a));
  return _mm_cvtss_f32(a);
}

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

// Linear panel packing for 3x4 / 2x4 (32-col) AVX2 microkernel (0 1x4 tails for all out >= 2!)
static inline void PackMat32(const float* src, int out, int in, std::vector<float>& dst) {
  dst.resize(size_t(out) * size_t(in));
  float* d = dst.data();
  int o = 0;
  for (; o + 3 <= out && (out - o != 4); o += 3) {
    const float* s0 = src + size_t(o + 0) * size_t(in);
    const float* s1 = src + size_t(o + 1) * size_t(in);
    const float* s2 = src + size_t(o + 2) * size_t(in);
    for (int k = 0; k < in; ++k) { *d++ = s0[k]; *d++ = s1[k]; *d++ = s2[k]; }
  }
  for (; o + 2 <= out; o += 2) {
    const float* s0 = src + size_t(o + 0) * size_t(in);
    const float* s1 = src + size_t(o + 1) * size_t(in);
    for (int k = 0; k < in; ++k) { *d++ = s0[k]; *d++ = s1[k]; }
  }
  if (o < out) std::memcpy(d, src + size_t(o) * size_t(in), sizeof(float) * size_t(in));
}

static inline void Tile3x4PackedAvx2(const float* __restrict Wp, int hdim,
                                     const float* __restrict X, int c, int Ns, float dst[3][32]) noexcept {
  __m256 a00 = _mm256_setzero_ps(), a01 = a00, a02 = a00, a03 = a00;
  __m256 a10 = a00, a11 = a00, a12 = a00, a13 = a00;
  __m256 a20 = a00, a21 = a00, a22 = a00, a23 = a00;
  for (int k = 0; k < hdim; ++k) {
    const float* xk = X + size_t(k) * size_t(Ns) + c;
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

static inline void Tile2x4PackedAvx2(const float* __restrict Wp, int hdim,
                                     const float* __restrict X, int c, int Ns, float dst[2][32]) noexcept {
  __m256 a00 = _mm256_setzero_ps(), a01 = a00, a02 = a00, a03 = a00;
  __m256 a10 = a00, a11 = a00, a12 = a00, a13 = a00;
  for (int k = 0; k < hdim; ++k) {
    const float* xk = X + size_t(k) * size_t(Ns) + c;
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

static inline void Tile4x3Avx2(const float* __restrict W, int o, int hdim,
                               const float* __restrict X, int c, int Ns, float dst[4][24]) noexcept {
  const float* w0 = W + size_t(o + 0) * size_t(hdim);
  const float* w1 = W + size_t(o + 1) * size_t(hdim);
  const float* w2 = W + size_t(o + 2) * size_t(hdim);
  const float* w3 = W + size_t(o + 3) * size_t(hdim);
  __m256 a00 = _mm256_setzero_ps(), a01 = a00, a02 = a00;
  __m256 a10 = a00, a11 = a00, a12 = a00;
  __m256 a20 = a00, a21 = a00, a22 = a00;
  __m256 a30 = a00, a31 = a00, a32 = a00;
  for (int k = 0; k < hdim; ++k) {
    const float* xk = X + size_t(k) * size_t(Ns) + c;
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

static inline void Tile4x1Avx2(const float* __restrict W, int o, int hdim,
                               const float* __restrict X, int c, int Ns, float dst[4][8]) noexcept {
  const float* w0 = W + size_t(o + 0) * size_t(hdim);
  const float* w1 = W + size_t(o + 1) * size_t(hdim);
  const float* w2 = W + size_t(o + 2) * size_t(hdim);
  const float* w3 = W + size_t(o + 3) * size_t(hdim);
  __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
  for (int k = 0; k < hdim; ++k) {
    const __m256 x = _mm256_load_ps(X + size_t(k) * size_t(Ns) + c);
    a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(w0 + k), x, a0);
    a1 = _mm256_fmadd_ps(_mm256_broadcast_ss(w1 + k), x, a1);
    a2 = _mm256_fmadd_ps(_mm256_broadcast_ss(w2 + k), x, a2);
    a3 = _mm256_fmadd_ps(_mm256_broadcast_ss(w3 + k), x, a3);
  }
  _mm256_store_ps(dst[0], a0); _mm256_store_ps(dst[1], a1);
  _mm256_store_ps(dst[2], a2); _mm256_store_ps(dst[3], a3);
}

// Unified zero-spill linear-packed 3x4 (32-col primary on 11x11) + 4x3 (24-col on 9x9) + 4x1 tail GEMM
template <bool Accum, bool HasBias, bool HasSrc>
static inline void GemmPackedAvx2(const float* __restrict Wp32, const float* __restrict W,
                                  int out, int in, const float* __restrict X, int Nw, int Ns,
                                  float* __restrict Y, const float* __restrict bias = nullptr,
                                  const float* __restrict Src = nullptr) noexcept {
  int c = 0;
  for (; c + 32 <= Nw; c += 32) {
    const float* wp = Wp32;
    int o = 0;
    for (; o + 3 <= out && (out - o != 4); o += 3) {
      float* y0 = Y + size_t(o + 0) * size_t(Ns) + c;
      float* y1 = Y + size_t(o + 1) * size_t(Ns) + c;
      float* y2 = Y + size_t(o + 2) * size_t(Ns) + c;
      __m256 a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23;
      if constexpr (Accum) {
        a00 = _mm256_load_ps(y0 + 0); a01 = _mm256_load_ps(y0 + 8); a02 = _mm256_load_ps(y0 + 16); a03 = _mm256_load_ps(y0 + 24);
        a10 = _mm256_load_ps(y1 + 0); a11 = _mm256_load_ps(y1 + 8); a12 = _mm256_load_ps(y1 + 16); a13 = _mm256_load_ps(y1 + 24);
        a20 = _mm256_load_ps(y2 + 0); a21 = _mm256_load_ps(y2 + 8); a22 = _mm256_load_ps(y2 + 16); a23 = _mm256_load_ps(y2 + 24);
      } else if constexpr (HasBias) {
        a00 = _mm256_set1_ps(bias[o + 0]); a01 = a00; a02 = a00; a03 = a00;
        a10 = _mm256_set1_ps(bias[o + 1]); a11 = a10; a12 = a10; a13 = a10;
        a20 = _mm256_set1_ps(bias[o + 2]); a21 = a20; a22 = a20; a23 = a20;
      } else if constexpr (HasSrc) {
        const float* s0 = Src + size_t(o + 0) * size_t(Ns) + c;
        const float* s1 = Src + size_t(o + 1) * size_t(Ns) + c;
        const float* s2 = Src + size_t(o + 2) * size_t(Ns) + c;
        a00 = _mm256_load_ps(s0 + 0); a01 = _mm256_load_ps(s0 + 8); a02 = _mm256_load_ps(s0 + 16); a03 = _mm256_load_ps(s0 + 24);
        a10 = _mm256_load_ps(s1 + 0); a11 = _mm256_load_ps(s1 + 8); a12 = _mm256_load_ps(s1 + 16); a13 = _mm256_load_ps(s1 + 24);
        a20 = _mm256_load_ps(s2 + 0); a21 = _mm256_load_ps(s2 + 8); a22 = _mm256_load_ps(s2 + 16); a23 = _mm256_load_ps(s2 + 24);
      } else {
        a00 = a01 = a02 = a03 = _mm256_setzero_ps();
        a10 = a11 = a12 = a13 = _mm256_setzero_ps();
        a20 = a21 = a22 = a23 = _mm256_setzero_ps();
      }
      for (int k = 0; k < in; ++k) {
        const float* xk = X + size_t(k) * size_t(Ns) + c;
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
      float* y0 = Y + size_t(o + 0) * size_t(Ns) + c;
      float* y1 = Y + size_t(o + 1) * size_t(Ns) + c;
      __m256 a00, a01, a02, a03, a10, a11, a12, a13;
      if constexpr (Accum) {
        a00 = _mm256_load_ps(y0 + 0); a01 = _mm256_load_ps(y0 + 8); a02 = _mm256_load_ps(y0 + 16); a03 = _mm256_load_ps(y0 + 24);
        a10 = _mm256_load_ps(y1 + 0); a11 = _mm256_load_ps(y1 + 8); a12 = _mm256_load_ps(y1 + 16); a13 = _mm256_load_ps(y1 + 24);
      } else if constexpr (HasBias) {
        a00 = _mm256_set1_ps(bias[o + 0]); a01 = a00; a02 = a00; a03 = a00;
        a10 = _mm256_set1_ps(bias[o + 1]); a11 = a10; a12 = a10; a13 = a10;
      } else if constexpr (HasSrc) {
        const float* s0 = Src + size_t(o + 0) * size_t(Ns) + c;
        const float* s1 = Src + size_t(o + 1) * size_t(Ns) + c;
        a00 = _mm256_load_ps(s0 + 0); a01 = _mm256_load_ps(s0 + 8); a02 = _mm256_load_ps(s0 + 16); a03 = _mm256_load_ps(s0 + 24);
        a10 = _mm256_load_ps(s1 + 0); a11 = _mm256_load_ps(s1 + 8); a12 = _mm256_load_ps(s1 + 16); a13 = _mm256_load_ps(s1 + 24);
      } else {
        a00 = a01 = a02 = a03 = a10 = a11 = a12 = a13 = _mm256_setzero_ps();
      }
      for (int k = 0; k < in; ++k) {
        const float* xk = X + size_t(k) * size_t(Ns) + c;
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
  }
  for (; c + 24 <= Nw; c += 24) {
    int o = 0;
    for (; o + 4 <= out; o += 4) {
      const float* w0 = W + size_t(o + 0) * size_t(in);
      const float* w1 = W + size_t(o + 1) * size_t(in);
      const float* w2 = W + size_t(o + 2) * size_t(in);
      const float* w3 = W + size_t(o + 3) * size_t(in);
      float* y0 = Y + size_t(o + 0) * size_t(Ns) + c;
      float* y1 = Y + size_t(o + 1) * size_t(Ns) + c;
      float* y2 = Y + size_t(o + 2) * size_t(Ns) + c;
      float* y3 = Y + size_t(o + 3) * size_t(Ns) + c;
      __m256 a00, a01, a02, a10, a11, a12, a20, a21, a22, a30, a31, a32;
      if constexpr (Accum) {
        a00 = _mm256_load_ps(y0); a01 = _mm256_load_ps(y0 + 8); a02 = _mm256_load_ps(y0 + 16);
        a10 = _mm256_load_ps(y1); a11 = _mm256_load_ps(y1 + 8); a12 = _mm256_load_ps(y1 + 16);
        a20 = _mm256_load_ps(y2); a21 = _mm256_load_ps(y2 + 8); a22 = _mm256_load_ps(y2 + 16);
        a30 = _mm256_load_ps(y3); a31 = _mm256_load_ps(y3 + 8); a32 = _mm256_load_ps(y3 + 16);
      } else if constexpr (HasBias) {
        a00 = _mm256_set1_ps(bias[o + 0]); a01 = a00; a02 = a00;
        a10 = _mm256_set1_ps(bias[o + 1]); a11 = a10; a12 = a10;
        a20 = _mm256_set1_ps(bias[o + 2]); a21 = a20; a22 = a20;
        a30 = _mm256_set1_ps(bias[o + 3]); a31 = a30; a32 = a30;
      } else if constexpr (HasSrc) {
        const float* s0 = Src + size_t(o + 0) * size_t(Ns) + c;
        const float* s1 = Src + size_t(o + 1) * size_t(Ns) + c;
        const float* s2 = Src + size_t(o + 2) * size_t(Ns) + c;
        const float* s3 = Src + size_t(o + 3) * size_t(Ns) + c;
        a00 = _mm256_load_ps(s0); a01 = _mm256_load_ps(s0 + 8); a02 = _mm256_load_ps(s0 + 16);
        a10 = _mm256_load_ps(s1); a11 = _mm256_load_ps(s1 + 8); a12 = _mm256_load_ps(s1 + 16);
        a20 = _mm256_load_ps(s2); a21 = _mm256_load_ps(s2 + 8); a22 = _mm256_load_ps(s2 + 16);
        a30 = _mm256_load_ps(s3); a31 = _mm256_load_ps(s3 + 8); a32 = _mm256_load_ps(s3 + 16);
      } else {
        a00 = a01 = a02 = a10 = a11 = a12 = a20 = a21 = a22 = a30 = a31 = a32 = _mm256_setzero_ps();
      }
      for (int k = 0; k < in; ++k) {
        const float* xk = X + size_t(k) * size_t(Ns) + c;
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
      _mm256_store_ps(y0, a00); _mm256_store_ps(y0 + 8, a01); _mm256_store_ps(y0 + 16, a02);
      _mm256_store_ps(y1, a10); _mm256_store_ps(y1 + 8, a11); _mm256_store_ps(y1 + 16, a12);
      _mm256_store_ps(y2, a20); _mm256_store_ps(y2 + 8, a21); _mm256_store_ps(y2 + 16, a22);
      _mm256_store_ps(y3, a30); _mm256_store_ps(y3 + 8, a31); _mm256_store_ps(y3 + 16, a32);
    }
    for (; o + 2 <= out; o += 2) {
      const float* w0 = W + size_t(o + 0) * size_t(in);
      const float* w1 = W + size_t(o + 1) * size_t(in);
      float* y0 = Y + size_t(o + 0) * size_t(Ns) + c;
      float* y1 = Y + size_t(o + 1) * size_t(Ns) + c;
      __m256 a00, a01, a02, a10, a11, a12;
      if constexpr (Accum) {
        a00 = _mm256_load_ps(y0); a01 = _mm256_load_ps(y0 + 8); a02 = _mm256_load_ps(y0 + 16);
        a10 = _mm256_load_ps(y1); a11 = _mm256_load_ps(y1 + 8); a12 = _mm256_load_ps(y1 + 16);
      } else if constexpr (HasBias) {
        a00 = _mm256_set1_ps(bias[o + 0]); a01 = a00; a02 = a00;
        a10 = _mm256_set1_ps(bias[o + 1]); a11 = a10; a12 = a10;
      } else if constexpr (HasSrc) {
        const float* s0 = Src + size_t(o + 0) * size_t(Ns) + c;
        const float* s1 = Src + size_t(o + 1) * size_t(Ns) + c;
        a00 = _mm256_load_ps(s0); a01 = _mm256_load_ps(s0 + 8); a02 = _mm256_load_ps(s0 + 16);
        a10 = _mm256_load_ps(s1); a11 = _mm256_load_ps(s1 + 8); a12 = _mm256_load_ps(s1 + 16);
      } else {
        a00 = a01 = a02 = a10 = a11 = a12 = _mm256_setzero_ps();
      }
      for (int k = 0; k < in; ++k) {
        const float* xk = X + size_t(k) * size_t(Ns) + c;
        const __m256 x0 = _mm256_load_ps(xk + 0), x1 = _mm256_load_ps(xk + 8), x2 = _mm256_load_ps(xk + 16);
        __m256 v = _mm256_broadcast_ss(w0 + k);
        a00 = _mm256_fmadd_ps(v, x0, a00); a01 = _mm256_fmadd_ps(v, x1, a01); a02 = _mm256_fmadd_ps(v, x2, a02);
        v = _mm256_broadcast_ss(w1 + k);
        a10 = _mm256_fmadd_ps(v, x0, a10); a11 = _mm256_fmadd_ps(v, x1, a11); a12 = _mm256_fmadd_ps(v, x2, a12);
      }
      _mm256_store_ps(y0, a00); _mm256_store_ps(y0 + 8, a01); _mm256_store_ps(y0 + 16, a02);
      _mm256_store_ps(y1, a10); _mm256_store_ps(y1 + 8, a11); _mm256_store_ps(y1 + 16, a12);
    }
  }
  for (; c < Nw; c += 8) {
    int o = 0;
    for (; o + 4 <= out; o += 4) {
      const float* w0 = W + size_t(o + 0) * size_t(in);
      const float* w1 = W + size_t(o + 1) * size_t(in);
      const float* w2 = W + size_t(o + 2) * size_t(in);
      const float* w3 = W + size_t(o + 3) * size_t(in);
      float* y0 = Y + size_t(o + 0) * size_t(Ns) + c;
      float* y1 = Y + size_t(o + 1) * size_t(Ns) + c;
      float* y2 = Y + size_t(o + 2) * size_t(Ns) + c;
      float* y3 = Y + size_t(o + 3) * size_t(Ns) + c;
      __m256 a0, a1, a2, a3;
      if constexpr (Accum) { a0 = _mm256_load_ps(y0); a1 = _mm256_load_ps(y1); a2 = _mm256_load_ps(y2); a3 = _mm256_load_ps(y3); }
      else if constexpr (HasBias) { a0 = _mm256_set1_ps(bias[o]); a1 = _mm256_set1_ps(bias[o + 1]); a2 = _mm256_set1_ps(bias[o + 2]); a3 = _mm256_set1_ps(bias[o + 3]); }
      else if constexpr (HasSrc) { a0 = _mm256_load_ps(Src + size_t(o) * size_t(Ns) + c); a1 = _mm256_load_ps(Src + size_t(o + 1) * size_t(Ns) + c); a2 = _mm256_load_ps(Src + size_t(o + 2) * size_t(Ns) + c); a3 = _mm256_load_ps(Src + size_t(o + 3) * size_t(Ns) + c); }
      else { a0 = a1 = a2 = a3 = _mm256_setzero_ps(); }
      for (int k = 0; k < in; ++k) {
        const __m256 x = _mm256_load_ps(X + size_t(k) * size_t(Ns) + c);
        a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(w0 + k), x, a0);
        a1 = _mm256_fmadd_ps(_mm256_broadcast_ss(w1 + k), x, a1);
        a2 = _mm256_fmadd_ps(_mm256_broadcast_ss(w2 + k), x, a2);
        a3 = _mm256_fmadd_ps(_mm256_broadcast_ss(w3 + k), x, a3);
      }
      _mm256_store_ps(y0, a0); _mm256_store_ps(y1, a1); _mm256_store_ps(y2, a2); _mm256_store_ps(y3, a3);
    }
    for (; o + 2 <= out; o += 2) {
      const float* w0 = W + size_t(o + 0) * size_t(in);
      const float* w1 = W + size_t(o + 1) * size_t(in);
      float* y0 = Y + size_t(o + 0) * size_t(Ns) + c;
      float* y1 = Y + size_t(o + 1) * size_t(Ns) + c;
      __m256 a0, a1;
      if constexpr (Accum) { a0 = _mm256_load_ps(y0); a1 = _mm256_load_ps(y1); }
      else if constexpr (HasBias) { a0 = _mm256_set1_ps(bias[o]); a1 = _mm256_set1_ps(bias[o + 1]); }
      else if constexpr (HasSrc) { a0 = _mm256_load_ps(Src + size_t(o) * size_t(Ns) + c); a1 = _mm256_load_ps(Src + size_t(o + 1) * size_t(Ns) + c); }
      else { a0 = a1 = _mm256_setzero_ps(); }
      for (int k = 0; k < in; ++k) {
        const __m256 x = _mm256_load_ps(X + size_t(k) * size_t(Ns) + c);
        a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(w0 + k), x, a0);
        a1 = _mm256_fmadd_ps(_mm256_broadcast_ss(w1 + k), x, a1);
      }
      _mm256_store_ps(y0, a0); _mm256_store_ps(y1, a1);
    }
  }
}

static inline void MatVecAvx2(const float* __restrict W, const float* __restrict bias,
                              int out, int in, const float* __restrict x, float* __restrict y) noexcept {
  int o = 0;
  for (; o + 4 <= out; o += 4) {
    const float* w0 = W + size_t(o + 0) * size_t(in);
    const float* w1 = W + size_t(o + 1) * size_t(in);
    const float* w2 = W + size_t(o + 2) * size_t(in);
    const float* w3 = W + size_t(o + 3) * size_t(in);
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
    const float* w0 = W + size_t(o) * size_t(in);
    __m256 a0 = _mm256_setzero_ps();
    int k = 0;
    for (; k + 8 <= in; k += 8) a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + k), _mm256_loadu_ps(x + k), a0);
    float s0 = HSum256(a0) + (bias ? bias[o] : 0.0f);
    for (; k < in; ++k) s0 += w0[k] * x[k];
    y[o] = s0;
  }
}

static inline void AccumTile32PackedAvx2(const float* __restrict Wp, int out, int in,
                                         const float (* __restrict Tile)[32], int c, int Ns,
                                         float* __restrict Y) noexcept {
  int o = 0;
  for (; o + 3 <= out && (out - o != 4); o += 3) {
    float* y0 = Y + size_t(o + 0) * size_t(Ns) + c;
    float* y1 = Y + size_t(o + 1) * size_t(Ns) + c;
    float* y2 = Y + size_t(o + 2) * size_t(Ns) + c;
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
    float* y0 = Y + size_t(o + 0) * size_t(Ns) + c;
    float* y1 = Y + size_t(o + 1) * size_t(Ns) + c;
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
}

static inline void AccumTile24Avx2(const float* __restrict W, int out, int in,
                                   const float (* __restrict Tile)[24], int c, int Ns,
                                   float* __restrict Y) noexcept {
  int o = 0;
  for (; o + 4 <= out; o += 4) {
    const float* w0 = W + size_t(o + 0) * size_t(in);
    const float* w1 = W + size_t(o + 1) * size_t(in);
    const float* w2 = W + size_t(o + 2) * size_t(in);
    const float* w3 = W + size_t(o + 3) * size_t(in);
    float* y0 = Y + size_t(o + 0) * size_t(Ns) + c;
    float* y1 = Y + size_t(o + 1) * size_t(Ns) + c;
    float* y2 = Y + size_t(o + 2) * size_t(Ns) + c;
    float* y3 = Y + size_t(o + 3) * size_t(Ns) + c;
    __m256 a00 = _mm256_load_ps(y0), a01 = _mm256_load_ps(y0 + 8), a02 = _mm256_load_ps(y0 + 16);
    __m256 a10 = _mm256_load_ps(y1), a11 = _mm256_load_ps(y1 + 8), a12 = _mm256_load_ps(y1 + 16);
    __m256 a20 = _mm256_load_ps(y2), a21 = _mm256_load_ps(y2 + 8), a22 = _mm256_load_ps(y2 + 16);
    __m256 a30 = _mm256_load_ps(y3), a31 = _mm256_load_ps(y3 + 8), a32 = _mm256_load_ps(y3 + 16);
    for (int k = 0; k < in; ++k) {
      const __m256 x0 = _mm256_load_ps(Tile[k] + 0), x1 = _mm256_load_ps(Tile[k] + 8), x2 = _mm256_load_ps(Tile[k] + 16);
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
    const float* w0 = W + size_t(o + 0) * size_t(in), *w1 = W + size_t(o + 1) * size_t(in);
    float* y0 = Y + size_t(o + 0) * size_t(Ns) + c, *y1 = Y + size_t(o + 1) * size_t(Ns) + c;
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
}

static inline void AccumTile8Avx2(const float* __restrict W, int out, int in,
                                  const float (* __restrict Tile)[8], int c, int Ns,
                                  float* __restrict Y) noexcept {
  int o = 0;
  for (; o + 4 <= out; o += 4) {
    const float* w0 = W + size_t(o + 0) * size_t(in), *w1 = W + size_t(o + 1) * size_t(in);
    const float* w2 = W + size_t(o + 2) * size_t(in), *w3 = W + size_t(o + 3) * size_t(in);
    float* y0 = Y + size_t(o + 0) * size_t(Ns) + c, *y1 = Y + size_t(o + 1) * size_t(Ns) + c;
    float* y2 = Y + size_t(o + 2) * size_t(Ns) + c, *y3 = Y + size_t(o + 3) * size_t(Ns) + c;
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
    const float* w0 = W + size_t(o + 0) * size_t(in), *w1 = W + size_t(o + 1) * size_t(in);
    float* y0 = Y + size_t(o + 0) * size_t(Ns) + c, *y1 = Y + size_t(o + 1) * size_t(Ns) + c;
    __m256 a0 = _mm256_load_ps(y0), a1 = _mm256_load_ps(y1);
    for (int k = 0; k < in; ++k) {
      const __m256 x = _mm256_load_ps(Tile[k]);
      a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(w0 + k), x, a0);
      a1 = _mm256_fmadd_ps(_mm256_broadcast_ss(w1 + k), x, a1);
    }
    _mm256_store_ps(y0, a0); _mm256_store_ps(y1, a1);
  }
}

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
      Tile3x4PackedAvx2(pp, hdim, xp, c, Ns, tp); pp += size_t(3) * size_t(hdim);
      Tile3x4PackedAvx2(pm, hdim, xm, c, Ns, tm); pm += size_t(3) * size_t(hdim);
      for (int r = 0; r < 3; ++r) {
        float* ao = a + size_t(o + r) * size_t(Ns) + c;
        float* bo = b + size_t(o + r) * size_t(Ns) + c;
        for (int v = 0; v < 32; v += 8) {
          const __m256 p = _mm256_load_ps(tp[r] + v), q = _mm256_load_ps(tm[r] + v);
          _mm256_store_ps(ao + v, _mm256_add_ps(p, q));
          _mm256_store_ps(bo + v, _mm256_sub_ps(p, q));
        }
      }
    }
    for (; o + 2 <= out; o += 2) {
      alignas(32) float tp[2][32], tm[2][32];
      Tile2x4PackedAvx2(pp, hdim, xp, c, Ns, tp); pp += size_t(2) * size_t(hdim);
      Tile2x4PackedAvx2(pm, hdim, xm, c, Ns, tm); pm += size_t(2) * size_t(hdim);
      for (int r = 0; r < 2; ++r) {
        float* ao = a + size_t(o + r) * size_t(Ns) + c;
        float* bo = b + size_t(o + r) * size_t(Ns) + c;
        for (int v = 0; v < 32; v += 8) {
          const __m256 p = _mm256_load_ps(tp[r] + v), q = _mm256_load_ps(tm[r] + v);
          _mm256_store_ps(ao + v, _mm256_add_ps(p, q));
          _mm256_store_ps(bo + v, _mm256_sub_ps(p, q));
        }
      }
    }
  }
  for (; c + 24 <= Nw; c += 24) {
    for (int o = 0; o + 4 <= out; o += 4) {
      alignas(32) float tp[4][24], tm[4][24];
      Tile4x3Avx2(Wp, o, hdim, xp, c, Ns, tp);
      Tile4x3Avx2(Wm, o, hdim, xm, c, Ns, tm);
      for (int r = 0; r < 4; ++r) {
        float* ao = a + size_t(o + r) * size_t(Ns) + c;
        float* bo = b + size_t(o + r) * size_t(Ns) + c;
        for (int v = 0; v < 24; v += 8) {
          const __m256 p = _mm256_load_ps(tp[r] + v), q = _mm256_load_ps(tm[r] + v);
          _mm256_store_ps(ao + v, _mm256_add_ps(p, q));
          _mm256_store_ps(bo + v, _mm256_sub_ps(p, q));
        }
      }
    }
  }
  for (; c < Nw; c += 8) {
    for (int o = 0; o + 4 <= out; o += 4) {
      alignas(32) float tp[4][8], tm[4][8];
      Tile4x1Avx2(Wp, o, hdim, xp, c, Ns, tp);
      Tile4x1Avx2(Wm, o, hdim, xm, c, Ns, tm);
      for (int r = 0; r < 4; ++r) {
        const __m256 p = _mm256_load_ps(tp[r]), q = _mm256_load_ps(tm[r]);
        _mm256_store_ps(a + size_t(o + r) * size_t(Ns) + c, _mm256_add_ps(p, q));
        _mm256_store_ps(b + size_t(o + r) * size_t(Ns) + c, _mm256_sub_ps(p, q));
      }
    }
  }
}

struct Phi4DownBlk {
  int o0 = 0, nb = 0;
  std::vector<float> wp, wm, wbp, wbm;
  std::vector<float> wp32, wm32, wbp32, wbm32;
  std::vector<float> wgp32, wgm32, wup32, wum32;
};

template <int Width>
__attribute__((noinline))
static void EmitPhi4HuberTileAvx2(int nrows,
                                  const float (* __restrict gp)[Width], const float (* __restrict gm)[Width],
                                  const float (* __restrict up)[Width], const float (* __restrict um)[Width],
                                  const float* __restrict coef2, const float* __restrict a_kap,
                                  int o0, int r0, int nb,
                                  float (* __restrict tp)[Width], float (* __restrict tm)[Width]) noexcept {
  const __m256 v1 = _mm256_set1_ps(1.0f);
  const __m256 vhalf = _mm256_set1_ps(0.5f);
  const __m256 vthree = _mm256_set1_ps(3.0f);
  for (int q = 0; q < nrows; ++q) {
    const int o = o0 + q;
    const int r = r0 + q;
    const float* gpq = gp[q]; const float* gmq = gm[q];
    const float* upq = up[q]; const float* umq = um[q];
    float* dst_st = tp[r];          float* dst_dt = tm[r];
    float* dst_su = tp[nb + r];     float* dst_du = tm[nb + r];
    float* dst_sg = tp[2 * nb + r]; float* dst_dg = tm[2 * nb + r];
#pragma GCC unroll 1
    for (int v = 0; v < Width; v += 8) {
      const __m256 gpv = _mm256_load_ps(gpq + v), gmv = _mm256_load_ps(gmq + v);
      const __m256 ga = _mm256_add_ps(gpv, gmv), gb = _mm256_sub_ps(gpv, gmv);
      const __m256 upv = _mm256_load_ps(upq + v), umv = _mm256_load_ps(umq + v);
      const __m256 ua = _mm256_add_ps(upv, umv), ub = _mm256_sub_ps(upv, umv);
      const __m256 gu_a = _mm256_mul_ps(ga, ua), gu_b = _mm256_mul_ps(gb, ub);
      {
        const __m256 c1 = _mm256_broadcast_ss(coef2 + 2 * o + 0);
        const __m256 c2 = _mm256_broadcast_ss(coef2 + 2 * o + 1);
        const __m256 ha = _mm256_mul_ps(_mm256_fmadd_ps(c2, ga, c1), gu_a);
        const __m256 hb = _mm256_mul_ps(_mm256_fmadd_ps(c2, gb, c1), gu_b);
        _mm256_store_ps(dst_st + v, _mm256_add_ps(ha, hb));
        _mm256_store_ps(dst_dt + v, _mm256_sub_ps(ha, hb));
      }
      const __m256 ak = _mm256_broadcast_ss(a_kap + o);
      const __m256 va = _mm256_fmadd_ps(ak, _mm256_mul_ps(gu_a, gu_a), v1);
      const __m256 ra = _mm256_rsqrt_ps(va);
      const __m256 wgu_a = _mm256_mul_ps(
          _mm256_mul_ps(_mm256_mul_ps(vhalf, ra), _mm256_fnmadd_ps(_mm256_mul_ps(va, ra), ra, vthree)), gu_a);
      const __m256 vb = _mm256_fmadd_ps(ak, _mm256_mul_ps(gu_b, gu_b), v1);
      const __m256 rb = _mm256_rsqrt_ps(vb);
      const __m256 wgu_b = _mm256_mul_ps(
          _mm256_mul_ps(_mm256_mul_ps(vhalf, rb), _mm256_fnmadd_ps(_mm256_mul_ps(vb, rb), rb, vthree)), gu_b);
      const __m256 eua = _mm256_mul_ps(wgu_a, ga), eub = _mm256_mul_ps(wgu_b, gb);
      _mm256_store_ps(dst_su + v, _mm256_add_ps(eua, eub));
      _mm256_store_ps(dst_du + v, _mm256_sub_ps(eua, eub));
      const __m256 ega = _mm256_mul_ps(wgu_a, ua), egb = _mm256_mul_ps(wgu_b, ub);
      _mm256_store_ps(dst_sg + v, _mm256_add_ps(ega, egb));
      _mm256_store_ps(dst_dg + v, _mm256_sub_ps(ega, egb));
    }
  }
}

// Exact L1d-resident o0-outer Packed S8 Pure-Cubic + Variational -grad Phi_4^Huber (DropC0=true, Huber=true)
template <bool OddSector>
static inline void FusedPairCubicPhi4HuberPackedAvx2(
    const float* __restrict Wgp, const float* __restrict Wgm, int hg,
    const float* __restrict xgp, const float* __restrict xgm,
    const float* __restrict Wup, const float* __restrict Wum, int hu,
    const float* __restrict xup, const float* __restrict xum,
    const float* __restrict coef2,  // [hid, 2] = (c1, c2)
    const std::vector<Phi4DownBlk>& blks,
    const float* __restrict a_kap,
    int dy, int dy_back, int Nw, int Ns,
    float* __restrict Yp, float* __restrict Ym,
    float* __restrict Yep, float* __restrict Yem) noexcept {
  constexpr int kBlk = 32;

  for (const auto& blk : blks) {
    const int o0 = blk.o0, nb = blk.nb;  // nb == 32 on S8 (Me=224=7*32, Mo=64=2*32)
    int c = 0;
    for (; c + 32 <= Nw; c += 32) {
      alignas(32) float tp[3 * kBlk][32], tm[3 * kBlk][32];
      const float* pgp = blk.wgp32.data();
      const float* pgm = blk.wgm32.data();
      const float* pup = blk.wup32.data();
      const float* pum = blk.wum32.data();
      int r = 0;
      for (; r + 3 <= nb && (nb - r != 4); r += 3) {
        alignas(32) float gp[3][32], up[3][32], gm[3][32], um[3][32];
        Tile3x4PackedAvx2(pgp, hg, xgp, c, Ns, gp); pgp += size_t(3) * size_t(hg);
        Tile3x4PackedAvx2(pup, hu, xup, c, Ns, up); pup += size_t(3) * size_t(hu);
        Tile3x4PackedAvx2(pgm, hg, xgm, c, Ns, gm); pgm += size_t(3) * size_t(hg);
        Tile3x4PackedAvx2(pum, hu, xum, c, Ns, um); pum += size_t(3) * size_t(hu);
        EmitPhi4HuberTileAvx2<32>(3, gp, gm, up, um, coef2, a_kap, o0 + r, r, nb, tp, tm);
      }
      for (; r + 2 <= nb; r += 2) {
        alignas(32) float gp[2][32], up[2][32], gm[2][32], um[2][32];
        Tile2x4PackedAvx2(pgp, hg, xgp, c, Ns, gp); pgp += size_t(2) * size_t(hg);
        Tile2x4PackedAvx2(pup, hu, xup, c, Ns, up); pup += size_t(2) * size_t(hu);
        Tile2x4PackedAvx2(pgm, hg, xgm, c, Ns, gm); pgm += size_t(2) * size_t(hg);
        Tile2x4PackedAvx2(pum, hu, xum, c, Ns, um); pum += size_t(2) * size_t(hu);
        EmitPhi4HuberTileAvx2<32>(2, gp, gm, up, um, coef2, a_kap, o0 + r, r, nb, tp, tm);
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
      alignas(32) float tp[3 * kBlk][24], tm[3 * kBlk][24];
      for (int r = 0; r < nb; r += 4) {
        const int o = o0 + r;
        alignas(32) float gp[4][24], up[4][24], gm[4][24], um[4][24];
        Tile4x3Avx2(Wgp, o, hg, xgp, c, Ns, gp);
        Tile4x3Avx2(Wup, o, hu, xup, c, Ns, up);
        Tile4x3Avx2(Wgm, o, hg, xgm, c, Ns, gm);
        Tile4x3Avx2(Wum, o, hu, xum, c, Ns, um);
        EmitPhi4HuberTileAvx2<24>(4, gp, gm, up, um, coef2, a_kap, o, r, nb, tp, tm);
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
      alignas(32) float tp[3 * kBlk][8], tm[3 * kBlk][8];
      for (int r = 0; r < nb; r += 4) {
        const int o = o0 + r;
        alignas(32) float gp[4][8], up[4][8], gm[4][8], um[4][8];
        Tile4x1Avx2(Wgp, o, hg, xgp, c, Ns, gp);
        Tile4x1Avx2(Wup, o, hu, xup, c, Ns, up);
        Tile4x1Avx2(Wgm, o, hg, xgm, c, Ns, gm);
        Tile4x1Avx2(Wum, o, hu, xum, c, Ns, um);
        EmitPhi4HuberTileAvx2<8>(4, gp, gm, up, um, coef2, a_kap, o, r, nb, tp, tm);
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

// Linear-packed L1d-fused Odd x Odd Chiral Flux (Moo=48 = 16*3 exact 3x4 panels -> 0 tails!)
static inline void FusedPairOddOddDownPackedAvx2(
    const float* __restrict W1p32, const float* __restrict W1m32,
    const float* __restrict W2p32, const float* __restrict W2m32,
    const float* __restrict W1p, const float* __restrict W1m,
    const float* __restrict W2p, const float* __restrict W2m,
    int hid, int hdim, const float* __restrict xp, const float* __restrict xm,
    const float* __restrict Wdp32, const float* __restrict Wdm32,
    const float* __restrict Wdp, const float* __restrict Wdm, int dy,
    int Nw, int Ns, float* __restrict Yp, float* __restrict Ym) noexcept {
  constexpr int kMaxHid = kMoo;
  int c = 0;
  for (; c + 32 <= Nw; c += 32) {
    alignas(32) float st[kMaxHid][32], dt[kMaxHid][32];
    const float *p1p = W1p32, *p1m = W1m32, *p2p = W2p32, *p2m = W2m32;
    for (int o = 0; o < hid; o += 3) {
      alignas(32) float p1[3][32], p2[3][32], m1[3][32], m2[3][32];
      Tile3x4PackedAvx2(p1p, hdim, xp, c, Ns, p1); p1p += size_t(3) * size_t(hdim);
      Tile3x4PackedAvx2(p2p, hdim, xp, c, Ns, p2); p2p += size_t(3) * size_t(hdim);
      Tile3x4PackedAvx2(p1m, hdim, xm, c, Ns, m1); p1m += size_t(3) * size_t(hdim);
      Tile3x4PackedAvx2(p2m, hdim, xm, c, Ns, m2); p2m += size_t(3) * size_t(hdim);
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
    AccumTile32PackedAvx2(Wdp32, dy, hid, st, c, Ns, Yp);
    AccumTile32PackedAvx2(Wdm32, dy, hid, dt, c, Ns, Ym);
  }
  for (; c + 24 <= Nw; c += 24) {
    alignas(32) float st[kMaxHid][24], dt[kMaxHid][24];
    for (int o = 0; o < hid; o += 4) {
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
    AccumTile24Avx2(Wdp, dy, hid, st, c, Ns, Yp);
    AccumTile24Avx2(Wdm, dy, hid, dt, c, Ns, Ym);
  }
  for (; c < Nw; c += 8) {
    alignas(32) float st[kMaxHid][8], dt[kMaxHid][8];
    for (int o = 0; o < hid; o += 4) {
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
    AccumTile8Avx2(Wdp, dy, hid, st, c, Ns, Yp);
    AccumTile8Avx2(Wdm, dy, hid, dt, c, Ns, Ym);
  }
}

// =============================================================================
// 2. Shared Immutable Prepacked Strip-8 SpinorFlow Model Data (per board RxC)
// =============================================================================
struct FastS8Model {
  int R = 11, C = 11, N = 121, Nw = 128, Np = 144;
  int PR = 15, PC = 15, PadN = 240;
  int disp_off[kHalf] = {};
  int r2_off[3] = {};  // Collinear r=2: {(0,2), (2,0), (2,-2)}

  // Header metadata
  int K_pde = s8train::kS8Kpde, Kw_pde = s8train::kS8Kwpde;
  int K_cat = s8train::kS8Kcat, Kw_cat = s8train::kS8Kwcat;
  int K_2a = s8train::kS8K2a, K_2b = s8train::kS8K2b;
  int Kw_2a = s8train::kS8Kw2a, Kw_2b = s8train::kS8Kw2b;
  float dt = s8train::kS8Dt, eta_min = s8train::kS8EtaMin, eta_max = s8train::kS8EtaMax;
  float ls2_cap = s8train::kS8Ls2Cap, phi4_huber_a = s8train::kS8HuberA;
  int n_payload_bytes = 0, n_disk_bytes = 0, n_params = s8train::kS8TotalParams;
  int n_nf3_tensors = 0, n_nf4_tensors = 0;

  // Stage-1 Irrep-factored PDE weights
  std::vector<float> W_ir_pp, W_ir_pm, W_ir_mp, W_ir_mm;
  std::vector<float> W_ir_pp32, W_ir_pm32, W_ir_mp32, W_ir_mm32;
  std::vector<float> dAm_ee, dAm_oo, dAo_ee, dAo_oo;
  std::vector<float> Bb_q, hvec_q, om, gam;
  std::vector<float> on_Wpp, on_Wpm, on_Wmp, on_Wmm;
  std::vector<float> on_WppT, on_WpmT, on_WmpT, on_WmmT;
  std::vector<float> on_bocc, on_bdiff, on_bsgn, on_al4;
  struct VonBlk {
    int r0 = 0, rm = 0;
    std::vector<float> wpp32, wpm32, wmp32, wmm32;
    std::vector<float> wppT32, wpmT32, wmpT32, wmmT32;
  };
  std::vector<VonBlk> von_blks;

  // Stem weights & constant border features
  std::vector<float> fpp_edge, fpm_edge, fmp_edge, fmm_edge;
  std::vector<float> st_Wpp, st_Wpm, st_Wmp, st_Wmm, st_bpp;
  std::vector<float> st_Wpp32, st_Wpm32, st_Wmp32, st_Wmm32;

  // Per-stage prepacked Catcher data (Stage 2A & Stage 2B)
  struct FastStageData {
    std::vector<float> cat_alpha, cat_g1;
    std::vector<float> dw_pp, dw_pm, dw_mp, dw_mm;
    std::vector<float> dw2_pp, dw2_pm, dw2_mp, dw2_mm;
    std::vector<float> dr_mp_e, dr_mm_e, dr_mp_o, dr_mm_o;
    std::vector<float> pw_pp_s, pw_pm_s, pw_mp_s, pw_mm_s;
    std::vector<float> pw_pp_s32, pw_pm_s32, pw_mp_s32, pw_mm_s32;

    std::vector<float> cat_g3;
    std::vector<float> att_Wqkv_p, att_Wqkv_m, att_Wqkv_p32, att_Wqkv_m32;
    std::vector<float> att_Woe_pp_s, att_Woe_pm_s, att_Woe_pp_s32, att_Woe_pm_s32;
    std::vector<float> bias_a_pad, bias_b_pad, bias_a_T, bias_b_T;

    std::vector<float> cat_g2, se_W1pp, se_W2pp, se_bpp, se_W1pm, se_W2pm;
    std::vector<float> cb_Wge_p, cb_Wge_m, cb_Wue_p, cb_Wue_m, cb_ce;
    std::vector<float> cb_Wgo_p, cb_Wgo_m, cb_Wuo_p, cb_Wuo_m, cb_co;
    std::vector<float> phi4_ak_e, phi4_ak_o;
    std::vector<Phi4DownBlk> phi4_e_blks, phi4_o_blks;
    std::vector<float> oo_W1_p, oo_W1_m, oo_W2_p, oo_W2_m;
    std::vector<float> oo_W1_p32, oo_W1_m32, oo_W2_p32, oo_W2_m32;
    std::vector<float> oo_Wpp_s, oo_Wpm_s, oo_Wpp_s32, oo_Wpm_s32;
  };
  FastStageData stages[2];

  // Stage 1 (u_stem) -> Stage 2B direct skip anchor coefficients
  std::vector<float> skip_one_m_beta, skip_beta_scale;

  // Deployed Readout (dead_rd_pruned=1: Z=195, Z_val=160)
  std::vector<float> gf, h_wv, h_wm, p_w, p_U, p_V;
  float h_bv = 0.0f, h_bm = 0.0f, p_b = 0.0f;

  static void SplitPairW(const float* W, int out, int hdim, float scale,
                         std::vector<float>& Wp, std::vector<float>& Wm) {
    Wp.resize(size_t(out) * size_t(hdim));
    Wm.resize(size_t(out) * size_t(hdim));
    for (int o = 0; o < out; ++o) {
      const float* row = W + size_t(o) * size_t(2 * hdim);
      for (int k = 0; k < hdim; ++k) {
        Wp[size_t(o) * size_t(hdim) + k] = row[k] * scale;
        Wm[size_t(o) * size_t(hdim) + k] = row[hdim + k] * scale;
      }
    }
  }

  static std::vector<double> BuildSpinIrrepQ() {
    const double s2 = 0.70710678118654752440;
    std::vector<double> Q(size_t(kD) * size_t(kD), 0.0);
    int row = 0;
    for (int k = 0; k < kP; ++k) { int a = 2*k, b = 2*k+1; Q[size_t(row)*kD + 3*a + 2] = s2; Q[size_t(row)*kD + 3*b + 2] = -s2; ++row; }
    for (int k = 0; k < kP; ++k) { int a = 2*k, b = 2*k+1; Q[size_t(row)*kD + 3*a + 2] = s2; Q[size_t(row)*kD + 3*b + 2] =  s2; ++row; }
    for (int k = 0; k < kP; ++k) {
      int a = 2*k, b = 2*k+1;
      Q[size_t(row)*kD + 3*a + 0] = s2; Q[size_t(row)*kD + 3*b + 1] = s2; ++row;
      Q[size_t(row)*kD + 3*a + 1] = s2; Q[size_t(row)*kD + 3*b + 0] = s2; ++row;
    }
    for (int k = 0; k < kP; ++k) {
      int a = 2*k, b = 2*k+1;
      Q[size_t(row)*kD + 3*a + 0] = s2; Q[size_t(row)*kD + 3*b + 1] = -s2; ++row;
      Q[size_t(row)*kD + 3*a + 1] = s2; Q[size_t(row)*kD + 3*b + 0] = -s2; ++row;
    }
    return Q;
  }

  void Load(const std::string& path, int R_ = 11, int C_ = 11) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("s8fast: cannot open " + path);
    std::vector<uint8_t> buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    n_disk_bytes = int(buf.size());
    size_t off = 0;
    auto rd = [&](void* dst, size_t n) {
      if (off + n > buf.size()) throw std::runtime_error("s8fast: truncated binary");
      std::memcpy(dst, buf.data() + off, n);
      off += n;
    };
    char magic[8]; rd(magic, 8);
    if (std::memcmp(magic, "PDEC1\0\0\0", 8) != 0) throw std::runtime_error("s8fast: bad PDEC1 magic");
    uint32_t ver = 0, ncfg = 0;
    rd(&ver, 4); rd(&ncfg, 4);
    if (ver != 4u || ncfg < uint32_t(s8train::kS8HeaderNcfg))
      throw std::runtime_error("s8fast: requires PDEC1 ver=4 ncfg>=60");
    std::vector<int32_t> iv(ncfg);
    rd(iv.data(), size_t(ncfg) * 4);
    float fc[8]; rd(fc, sizeof(fc));
    if (iv[0] != kHs || iv[4] != kDeH || iv[5] != kDoH || iv[6] != kMe ||
        iv[7] != kMo || iv[8] != kMoo || iv[10] != kSeR || iv[13] != kHp ||
        iv[14] != kDh || iv[15] != kDve || iv[16] != 0 || iv[17] != kPr ||
        iv[37] != s8train::P_COUNT || iv[42] != kSePmR ||
        (iv[46] & s8train::kS8HeaderFlags) != s8train::kS8HeaderFlags ||
        iv[50] != 2 || iv[57] != s8train::kS8R2Taps || iv[58] != 1 || iv[59] != s8train::kS8SpecVersion) {
      throw std::runtime_error("s8fast: header does not match frozen Strip-8 SpinorFlow v3 spec");
    }
    K_pde = iv[1]; Kw_pde = iv[2]; K_cat = iv[11]; Kw_cat = iv[12];
    K_2a = iv[51]; K_2b = iv[52]; Kw_2a = iv[53]; Kw_2b = iv[54];
    const int nf4_g = (iv[48] > 0) ? iv[48] : s8train::kS8Nf4Group;
    const int nf3_g = (iv[55] > 0) ? iv[55] : s8train::kS8Nf3Group;
    dt = fc[0]; eta_min = fc[1]; eta_max = fc[2];
    ls2_cap = fc[3]; phi4_huber_a = fc[4];

    n_payload_bytes = 0; n_nf3_tensors = 0; n_nf4_tensors = 0;
    std::vector<float> params(s8train::kS8TotalParams, 0.0f);
    for (int i = 0; i < s8train::P_COUNT; ++i) {
      const auto& sp = s8train::S8Param(static_cast<s8train::ParamId>(i));
      uint32_t kind = 0, rows = 0, cols = 0;
      rd(&kind, 4); rd(&rows, 4); rd(&cols, 4);
      const size_t n = size_t(rows) * size_t(cols);
      if (int(n) != sp.numel) throw std::runtime_error(std::string("s8fast: tensor size mismatch on ") + sp.name);
      float* dst = params.data() + sp.offset;
      if (kind == 0u) {
        rd(dst, n * 4);
        n_payload_bytes += int(n * 4);
      } else if (kind == 2u) {
        const uint16_t* hp = reinterpret_cast<const uint16_t*>(buf.data() + off);
        off += n * 2;
        for (size_t j = 0; j < n; ++j) dst[j] = s8train::Fp16BitsToF32(hp[j]);
        n_payload_bytes += int(n * 2);
      } else if (kind == 1u) {
        const uint16_t* sh = reinterpret_cast<const uint16_t*>(buf.data() + off); off += size_t(rows) * 2;
        const int8_t* qp = reinterpret_cast<const int8_t*>(buf.data() + off); off += n;
        for (uint32_t r = 0; r < rows; ++r) {
          const float s = s8train::Fp16BitsToF32(sh[r]);
          for (uint32_t c = 0; c < cols; ++c) dst[size_t(r) * cols + c] = float(qp[size_t(r) * cols + c]) * s;
        }
        n_payload_bytes += int(size_t(rows) * 2 + n);
      } else if (kind == 3u) {
        const size_t g = size_t(nf4_g), ng = n / g;
        const uint16_t* sh = reinterpret_cast<const uint16_t*>(buf.data() + off); off += ng * 2;
        const uint8_t* pk = buf.data() + off; off += n / 2;
        for (size_t gr = 0; gr < ng; ++gr) {
          const float s = s8train::Fp16BitsToF32(sh[gr]);
          const size_t base = gr * g;
          for (size_t k = 0; k < g; ++k) {
            const size_t pos = base + k;
            const uint8_t b = pk[pos >> 1];
            const uint8_t nib = (pos & 1u) ? (b >> 4) : (b & 0x0Fu);
            dst[pos] = s8train::kQloraNf4Lut[nib] * s;
          }
        }
        n_payload_bytes += int(ng * 2 + n / 2);
        ++n_nf4_tensors;
      } else if (kind == 4u) {
        if (nf3_g != 16 || (n % 16u) != 0u) throw std::runtime_error("s8fast: invalid NF3 group size");
        const size_t ng = n / 16u;
        uint16_t sm = 0; rd(&sm, 2);
        const double s_T = double(s8train::Fp16BitsToF32(sm));
        const uint8_t* sg = buf.data() + off; off += ng;
        const uint8_t* pk = buf.data() + off; off += ng * 6u;
        for (size_t gr = 0; gr < ng; ++gr) {
          const size_t base = gr * 16u;
          if (sg[gr] == 0u) {
            for (size_t k = 0; k < 16u; ++k) dst[base + k] = 0.0f;
            continue;
          }
          const double s = s_T * (double(sg[gr]) / 255.0);
          uint64_t bits48 = 0ull;
          const uint8_t* gp = pk + gr * 6u;
          for (int b = 0; b < 6; ++b) bits48 |= (uint64_t(gp[b]) << (8 * b));
          for (int k = 0; k < 16; ++k) {
            const unsigned qid = unsigned((bits48 >> (3 * k)) & 7ull);
            dst[base + size_t(k)] = float(double(s8train::kQloraNf3Lut[qid]) * s);
          }
        }
        n_payload_bytes += int(2u + ng + ng * 6u);
        ++n_nf3_tensors;
      } else {
        throw std::runtime_error("s8fast: unknown tensor kind");
      }
    }
    if (off != buf.size()) throw std::runtime_error("s8fast: trailing bytes in S8 binary");
    BuildPrepacked(params, R_, C_);
  }

 private:
  void BuildPrepacked(const std::vector<float>& params, int R_, int C_) {
    R = R_; C = C_; N = R * C;
    Nw = (N + 7) & ~7;
    Np = (Nw + 15) & ~15;
    if ((Np & 16) == 0) Np += 16;
    PR = R + 4; PC = C + 4;
    PadN = ((PR * PC + 15) & ~15) + 16;

    for (int h = 0; h < kHalf; ++h) disp_off[h] = kHalfDR[h] * PC + kHalfDC[h];
    for (int h = 0; h < 3; ++h) r2_off[h] = s8train::kS8R2HalfDR[h] * PC + s8train::kS8R2HalfDC[h];

    auto Pptr = [&](s8train::ParamId id) -> const float* { return params.data() + s8train::S8Param(id).offset; };
    auto Pvec = [&](s8train::ParamId id) -> std::vector<float> {
      const auto& sp = s8train::S8Param(id);
      return std::vector<float>(params.data() + sp.offset, params.data() + sp.offset + sp.numel);
    };

    // ---- 1. Stage-1 Irrep-Factored PDE ----
    const auto Qir = BuildSpinIrrepQ();
    std::vector<double> sg(kD, 1.0), Rs(size_t(kD) * kD, 0.0);
    for (int a = 0; a < kHs; ++a) { sg[3 * a + 0] = -1.0; sg[3 * a + 1] = -1.0; }
    for (int k = 0; k < kP; ++k) {
      const int a = 2 * k, b = 2 * k + 1;
      Rs[size_t(3*a+0)*kD + 3*b+1] = 1.0; Rs[size_t(3*a+1)*kD + 3*b+0] = 1.0; Rs[size_t(3*a+2)*kD + 3*b+2] = -1.0;
      Rs[size_t(3*b+0)*kD + 3*a+1] = 1.0; Rs[size_t(3*b+1)*kD + 3*a+0] = 1.0; Rs[size_t(3*b+2)*kD + 3*a+2] = -1.0;
    }
    auto qtmq = [&](const std::vector<double>& M) {
      std::vector<double> T(size_t(kD) * kD, 0.0), O(size_t(kD) * kD, 0.0);
      for (int i = 0; i < kD; ++i) for (int k = 0; k < kD; ++k) {
        const double m = M[size_t(i)*kD + k];
        if (m != 0.0) for (int j = 0; j < kD; ++j) T[size_t(i)*kD + j] += m * Qir[size_t(k)*kD + j];
      }
      for (int i = 0; i < kD; ++i) for (int k = 0; k < kD; ++k) {
        const double q = Qir[size_t(k)*kD + i];
        if (q != 0.0) for (int j = 0; j < kD; ++j) O[size_t(i)*kD + j] += q * T[size_t(k)*kD + j];
      }
      return O;
    };
    auto to_q = [&](const std::vector<double>& M) {
      std::vector<double> T(size_t(kD) * kD, 0.0), O(size_t(kD) * kD, 0.0);
      for (int i = 0; i < kD; ++i) for (int k = 0; k < kD; ++k) {
        const double q = Qir[size_t(i)*kD + k];
        if (q != 0.0) for (int j = 0; j < kD; ++j) T[size_t(i)*kD + j] += q * M[size_t(k)*kD + j];
      }
      for (int i = 0; i < kD; ++i) for (int k = 0; k < kD; ++k) {
        const double t = T[size_t(i)*kD + k];
        if (t != 0.0) for (int j = 0; j < kD; ++j) O[size_t(i)*kD + j] += t * Qir[size_t(j)*kD + k];
      }
      return O;
    };
    auto ps = [&](const std::vector<double>& M) {
      std::vector<double> T(size_t(kD) * kD, 0.0), O(size_t(kD) * kD, 0.0);
      for (int i = 0; i < kD; ++i) for (int k = 0; k < kD; ++k) {
        const double m = M[size_t(i)*kD + k];
        if (m != 0.0) for (int j = 0; j < kD; ++j) T[size_t(i)*kD + j] += m * Rs[size_t(k)*kD + j];
      }
      for (int i = 0; i < kD; ++i) for (int k = 0; k < kD; ++k) {
        const double r = Rs[size_t(i)*kD + k];
        if (r != 0.0) for (int j = 0; j < kD; ++j) O[size_t(i)*kD + j] += r * T[size_t(k)*kD + j];
      }
      return O;
    };
    auto unpack_sym = [&](const float* v, int n, int r0, int c0, std::vector<double>& M) {
      int idx = 0;
      for (int r = 0; r < n; ++r) for (int c = r; c < n; ++c) {
        const double val = double(v[idx++]);
        M[size_t(r0 + r)*kD + (c0 + c)] = val;
        M[size_t(r0 + c)*kD + (c0 + r)] = val;
      }
    };
    auto asm_c2_q = [&](s8train::ParamId ee, s8train::ParamId oo) {
      std::vector<double> M(size_t(kD)*kD, 0.0);
      unpack_sym(Pptr(ee), 2*kP, 0, 0, M);
      unpack_sym(Pptr(oo), 4*kP, 2*kP, 2*kP, M);
      return M;  // already in Qir basis!
    };
    auto asm_c2s_q = [&](s8train::ParamId pp, s8train::ParamId pm, s8train::ParamId mp, s8train::ParamId mm) {
      std::vector<double> M(size_t(kD)*kD, 0.0);
      unpack_sym(Pptr(pp), kP, 0, 0, M);
      unpack_sym(Pptr(pm), kP, kP, kP, M);
      unpack_sym(Pptr(mp), 2*kP, 2*kP, 2*kP, M);
      unpack_sym(Pptr(mm), 2*kP, 4*kP, 4*kP, M);
      return M;  // already in Qir basis!
    };
    auto asm_dm_q = [&](s8train::ParamId id, bool sig_odd) {
      std::vector<double> M(size_t(kD)*kD, 0.0);
      const float* Kraw = Pptr(id);
      for (int r = 0; r < kP; ++r) for (int c = 0; c < 2*kP; ++c) {
        const double v0 = double(Kraw[size_t(r)*(2*kP) + c]);
        const double v1 = double(Kraw[size_t(kP + r)*(2*kP) + c]);
        const int c0 = sig_odd ? (4*kP + c) : (2*kP + c);
        const int c1 = sig_odd ? (2*kP + c) : (4*kP + c);
        M[size_t(r)*kD + c0] = v0; M[size_t(c0)*kD + r] = -v0;
        M[size_t(kP + r)*kD + c1] = v1; M[size_t(c1)*kD + (kP + r)] = -v1;
      }
      return M;  // already in Qir basis!
    };

    const auto SA_q  = asm_c2_q(s8train::P_pde_SA_EE, s8train::P_pde_SA_OO);
    const auto SB_q  = asm_c2s_q(s8train::P_pde_SB_pp, s8train::P_pde_SB_pm, s8train::P_pde_SB_mp, s8train::P_pde_SB_mm);
    const auto SC_q  = asm_c2s_q(s8train::P_pde_SC_pp, s8train::P_pde_SC_pm, s8train::P_pde_SC_mp, s8train::P_pde_SC_mm);
    const auto SD_q  = asm_c2_q(s8train::P_pde_SD_EE, s8train::P_pde_SD_OO);
    const auto AR1_q = asm_dm_q(s8train::P_pde_dm_r1, false);
    const auto BB2_q = asm_dm_q(s8train::P_pde_dm_b2, true);
    const auto Am_q  = asm_c2_q(s8train::P_pde_Am_EE, s8train::P_pde_Am_OO);
    const auto Ae_q  = asm_c2s_q(s8train::P_pde_Ae_pp, s8train::P_pde_Ae_pm, s8train::P_pde_Ae_mp, s8train::P_pde_Ae_mm);
    const auto Ao_q  = to_q(ps(qtmq(Am_q)));

    auto addM = [](const std::vector<double>& A, const std::vector<double>& B) {
      std::vector<double> R(A.size());
      for (size_t i = 0; i < A.size(); ++i) R[i] = A[i] + B[i];
      return R;
    };
    // Spin-basis W[0..5] for exact border field Bb_q
    const auto SA_s = qtmq(SA_q), SB_s = qtmq(SB_q), SC_s = qtmq(SC_q), SD_s = qtmq(SD_q);
    const auto AR1_s = qtmq(AR1_q), BB2_s = qtmq(BB2_q);
    const std::vector<double> W6_s[6] = {
        addM(SA_s, AR1_s), addM(ps(SA_s), AR1_s), SB_s, SC_s, addM(SD_s, BB2_s), addM(ps(SD_s), BB2_s),
    };

    // Border spin templates bsp[4][kD]
    std::vector<double> bsp(size_t(4) * kD, 0.0), Tv(kD, 0.0);
    const float* bT = Pptr(s8train::P_pde_bT);
    for (int a = 0; a < kHs; ++a) {
      const double x = bT[3*a + 0], y = bT[3*a + 1], z = bT[3*a + 2];
      const double inv = 1.0 / std::sqrt(x*x + y*y + z*z + 1e-12);
      Tv[3*a + 0] = x * inv; Tv[3*a + 1] = y * inv; Tv[3*a + 2] = z * inv;
    }
    for (int i = 0; i < kD; ++i) {
      bsp[0*kD + i] = Tv[i];
      bsp[1*kD + i] = sg[i] * Tv[i];
      double li = 0.0;
      for (int j = 0; j < kD; ++j) li += Rs[size_t(i)*kD + j] * Tv[j];
      bsp[2*kD + i] = li;
      bsp[3*kD + i] = sg[i] * li;
    }
    auto bkind = [&](int r, int c) -> int {
      if (r >= 0 && r < R && c >= 0 && c < C) return -1;
      if (c >= 0 && c < C && r < 0) return 0;
      if (c >= 0 && c < C && r >= R) return 1;
      if (r >= 0 && r < R && c < 0) return 2;
      if (r >= 0 && r < R && c >= C) return 3;
      return -1;
    };
    Bb_q.assign(size_t(kD) * size_t(Np), 0.0f);
    for (int r = 0; r < R; ++r) {
      for (int c = 0; c < C; ++c) {
        const int sq = r * C + c;
        double bb_s[kD] = {};
        for (int h = 0; h < kHalf; ++h) {
          const int k1 = bkind(r + kHalfDR[h], c + kHalfDC[h]);
          if (k1 >= 0) {
            const double* sp = &bsp[size_t(k1) * kD];
            for (int a = 0; a < kD; ++a) {
              double acc = 0.0;
              for (int b = 0; b < kD; ++b) acc += W6_s[h][size_t(a)*kD + b] * sp[b];
              bb_s[a] += acc;
            }
          }
          const int k2 = bkind(r - kHalfDR[h], c - kHalfDC[h]);
          if (k2 >= 0) {
            const double* sp = &bsp[size_t(k2) * kD];
            for (int a = 0; a < kD; ++a) {
              double acc = 0.0;
              for (int b = 0; b < kD; ++b) acc += W6_s[h][size_t(b)*kD + a] * sp[b];
              bb_s[a] += acc;
            }
          }
        }
        for (int q = 0; q < kD; ++q) {
          double acc = 0.0;
          for (int a = 0; a < kD; ++a) acc += Qir[size_t(q)*kD + a] * bb_s[a];
          Bb_q[size_t(q)*Np + sq] = float(acc);
        }
      }
    }

    // hvec_q, om, gam
    std::vector<double> hvec_s(kD, 0.0);
    const float* hz = Pptr(s8train::P_pde_hz);
    const float* om_p = Pptr(s8train::P_pde_om);
    const float* gam_p = Pptr(s8train::P_pde_gam);
    om.resize(kHs); gam.resize(kHs);
    for (int k = 0; k < kP; ++k) {
      hvec_s[3*(2*k) + 2] = double(hz[k]);
      hvec_s[3*(2*k + 1) + 2] = double(hz[k]);
      om[2*k] = om[2*k + 1] = om_p[k];
      gam[2*k] = gam[2*k + 1] = float(Softplus64(double(gam_p[k])) + 1e-4);
    }
    hvec_q.assign(kD, 0.0f);
    for (int q = 0; q < kD; ++q) {
      double acc = 0.0;
      for (int a = 0; a < kD; ++a) acc += Qir[size_t(q)*kD + a] * hvec_s[a];
      hvec_q[q] = float(acc);
    }

    // 4-sector Irrep Exchange matrices (exact C_2 x sigma block structure!)
    auto copy_blk = [](std::vector<float>& dst, int ncols, int col_off,
                       const std::vector<double>& M, int r0, int nr, int c0, int nc) {
      for (int r = 0; r < nr; ++r)
        for (int c = 0; c < nc; ++c)
          dst[size_t(r)*ncols + (col_off + c)] = float(M[size_t(r0 + r)*kD + (c0 + c)]);
    };
    auto copy_diff = [](std::vector<float>& dst, int ncols, const std::vector<double>& A,
                        const std::vector<double>& B, int r0, int nr, int c0, int nc) {
      for (int r = 0; r < nr; ++r)
        for (int c = 0; c < nc; ++c)
          dst[size_t(r)*ncols + c] = float(A[size_t(r0 + r)*kD + (c0 + c)] - B[size_t(r0 + r)*kD + (c0 + c)]);
    };

    constexpr int Ce = 11 * kP, Co = 16 * kP;
    W_ir_pp.assign(size_t(kP) * Ce, 0.0f);
    copy_blk(W_ir_pp, Ce, 0*kP, Ae_q,  0, kP, 0, kP);
    copy_blk(W_ir_pp, Ce, 1*kP, SA_q,  0, kP, 0, kP);
    copy_blk(W_ir_pp, Ce, 2*kP, SB_q,  0, kP, 0, kP);
    copy_blk(W_ir_pp, Ce, 3*kP, SC_q,  0, kP, 0, kP);
    copy_blk(W_ir_pp, Ce, 4*kP, SD_q,  0, kP, 0, kP);
    copy_blk(W_ir_pp, Ce, 5*kP, SA_q,  0, kP, kP, kP);
    copy_blk(W_ir_pp, Ce, 6*kP, SD_q,  0, kP, kP, kP);
    copy_blk(W_ir_pp, Ce, 7*kP, AR1_q, 0, kP, 2*kP, 2*kP);
    copy_blk(W_ir_pp, Ce, 9*kP, BB2_q, 0, kP, 4*kP, 2*kP);

    W_ir_pm.assign(size_t(kP) * Ce, 0.0f);
    copy_blk(W_ir_pm, Ce, 0*kP, Ae_q,  kP, kP, kP, kP);
    copy_blk(W_ir_pm, Ce, 1*kP, SA_q,  kP, kP, kP, kP);
    copy_blk(W_ir_pm, Ce, 2*kP, SB_q,  kP, kP, kP, kP);
    copy_blk(W_ir_pm, Ce, 3*kP, SC_q,  kP, kP, kP, kP);
    copy_blk(W_ir_pm, Ce, 4*kP, SD_q,  kP, kP, kP, kP);
    copy_blk(W_ir_pm, Ce, 5*kP, SA_q,  kP, kP, 0, kP);
    copy_blk(W_ir_pm, Ce, 6*kP, SD_q,  kP, kP, 0, kP);
    copy_blk(W_ir_pm, Ce, 7*kP, AR1_q, kP, kP, 4*kP, 2*kP);
    copy_blk(W_ir_pm, Ce, 9*kP, BB2_q, kP, kP, 2*kP, 2*kP);

    W_ir_mp.assign(size_t(2*kP) * Co, 0.0f);
    copy_blk(W_ir_mp, Co, 0*kP,  Ae_q,  2*kP, 2*kP, 2*kP, 2*kP);
    copy_blk(W_ir_mp, Co, 2*kP,  SA_q,  2*kP, 2*kP, 2*kP, 2*kP);
    copy_blk(W_ir_mp, Co, 4*kP,  SB_q,  2*kP, 2*kP, 2*kP, 2*kP);
    copy_blk(W_ir_mp, Co, 6*kP,  SC_q,  2*kP, 2*kP, 2*kP, 2*kP);
    copy_blk(W_ir_mp, Co, 8*kP,  SD_q,  2*kP, 2*kP, 2*kP, 2*kP);
    copy_blk(W_ir_mp, Co, 10*kP, SA_q,  2*kP, 2*kP, 4*kP, 2*kP);
    copy_blk(W_ir_mp, Co, 12*kP, SD_q,  2*kP, 2*kP, 4*kP, 2*kP);
    copy_blk(W_ir_mp, Co, 14*kP, AR1_q, 2*kP, 2*kP, 0, kP);
    copy_blk(W_ir_mp, Co, 15*kP, BB2_q, 2*kP, 2*kP, kP, kP);

    W_ir_mm.assign(size_t(2*kP) * Co, 0.0f);
    copy_blk(W_ir_mm, Co, 0*kP,  Ae_q,  4*kP, 2*kP, 4*kP, 2*kP);
    copy_blk(W_ir_mm, Co, 2*kP,  SA_q,  4*kP, 2*kP, 4*kP, 2*kP);
    copy_blk(W_ir_mm, Co, 4*kP,  SB_q,  4*kP, 2*kP, 4*kP, 2*kP);
    copy_blk(W_ir_mm, Co, 6*kP,  SC_q,  4*kP, 2*kP, 4*kP, 2*kP);
    copy_blk(W_ir_mm, Co, 8*kP,  SD_q,  4*kP, 2*kP, 4*kP, 2*kP);
    copy_blk(W_ir_mm, Co, 10*kP, SA_q,  4*kP, 2*kP, 2*kP, 2*kP);
    copy_blk(W_ir_mm, Co, 12*kP, SD_q,  4*kP, 2*kP, 2*kP, 2*kP);
    copy_blk(W_ir_mm, Co, 14*kP, AR1_q, 4*kP, 2*kP, kP, kP);
    copy_blk(W_ir_mm, Co, 15*kP, BB2_q, 4*kP, 2*kP, 0, kP);

    PackMat32(W_ir_pp.data(), kP,   Ce, W_ir_pp32);
    PackMat32(W_ir_pm.data(), kP,   Ce, W_ir_pm32);
    PackMat32(W_ir_mp.data(), 2*kP, Co, W_ir_mp32);
    PackMat32(W_ir_mm.data(), 2*kP, Co, W_ir_mm32);

    constexpr int EE = 2 * kP, OO = 4 * kP;
    dAm_ee.assign(size_t(EE)*EE, 0.0f); dAm_oo.assign(size_t(OO)*OO, 0.0f);
    dAo_ee.assign(size_t(EE)*EE, 0.0f); dAo_oo.assign(size_t(OO)*OO, 0.0f);
    copy_diff(dAm_ee, EE, Am_q, Ae_q, 0,  EE, 0,  EE);
    copy_diff(dAm_oo, OO, Am_q, Ae_q, EE, OO, EE, OO);
    copy_diff(dAo_ee, EE, Ao_q, Ae_q, 0,  EE, 0,  EE);
    copy_diff(dAo_oo, OO, Ao_q, Ae_q, EE, OO, EE, OO);

    // Walsh-Hadamard V_on (2 exact 24-row blocks)
    on_Wpp = Pvec(s8train::P_on_Wpp); on_Wpm = Pvec(s8train::P_on_Wpm);
    on_Wmp = Pvec(s8train::P_on_Wmp); on_Wmm = Pvec(s8train::P_on_Wmm);
    on_bocc = Pvec(s8train::P_on_bocc); on_bsgn = Pvec(s8train::P_on_bsgn);
    const float* on_bemp = Pptr(s8train::P_on_bemp);
    const float* on_al   = Pptr(s8train::P_on_al);
    on_bdiff.resize(kM); on_al4.resize(kM);
    for (int m = 0; m < kM; ++m) { on_bdiff[m] = on_bemp[m] - on_bocc[m]; on_al4[m] = 0.25f * on_al[m]; }
    auto tr_mat = [](const std::vector<float>& W, int rows, int cols, std::vector<float>& WT) {
      WT.resize(size_t(rows)*cols);
      for (int r = 0; r < rows; ++r) for (int c = 0; c < cols; ++c) WT[size_t(c)*rows + r] = W[size_t(r)*cols + c];
    };
    tr_mat(on_Wpp, kM, kP, on_WppT); tr_mat(on_Wpm, kM, kP, on_WpmT);
    tr_mat(on_Wmp, kM, 2*kP, on_WmpT); tr_mat(on_Wmm, kM, 2*kP, on_WmmT);
    von_blks.clear();
    for (int r0 = 0; r0 < kM; r0 += 24) {
      VonBlk vb; vb.r0 = r0; vb.rm = 24;
      PackMat32(on_Wpp.data() + size_t(r0)*kP,     24, kP,   vb.wpp32);
      PackMat32(on_Wpm.data() + size_t(r0)*kP,     24, kP,   vb.wpm32);
      PackMat32(on_Wmp.data() + size_t(r0)*(2*kP), 24, 2*kP, vb.wmp32);
      PackMat32(on_Wmm.data() + size_t(r0)*(2*kP), 24, 2*kP, vb.wmm32);
      auto pack_T = [&](const std::vector<float>& WT, int out_n, std::vector<float>& dst) {
        std::vector<float> tmp(size_t(out_n)*24);
        for (int o = 0; o < out_n; ++o) std::memcpy(tmp.data() + size_t(o)*24, WT.data() + size_t(o)*kM + r0, sizeof(float)*24);
        PackMat32(tmp.data(), out_n, 24, dst);
      };
      pack_T(on_WppT, kP, vb.wppT32); pack_T(on_WpmT, kP, vb.wpmT32);
      pack_T(on_WmpT, 2*kP, vb.wmpT32); pack_T(on_WmmT, 2*kP, vb.wmmT32);
      von_blks.push_back(std::move(vb));
    }

    // ---- 2. Stem ----
    fpp_edge.assign(Np, 0.0f); fpm_edge.assign(Np, 0.0f);
    fmp_edge.assign(Np, 0.0f); fmm_edge.assign(Np, 0.0f);
    for (int sq = 0; sq < N; ++sq) {
      const int r = sq / C, c = sq % C;
      const float etb = (r == 0 || r == R - 1) ? 1.0f : 0.0f;
      const float elr = (c == 0 || c == C - 1) ? 1.0f : 0.0f;
      const float otb = float(r == 0) - float(r == R - 1);
      const float olr = float(c == 0) - float(c == C - 1);
      fpp_edge[sq] = etb + elr; fpm_edge[sq] = etb - elr;
      fmp_edge[sq] = otb + olr; fmm_edge[sq] = otb - olr;
    }
    st_Wpp = Pvec(s8train::P_st_Wpp); st_bpp = Pvec(s8train::P_st_bpp);
    st_Wpm = Pvec(s8train::P_st_Wpm); st_Wmp = Pvec(s8train::P_st_Wmp); st_Wmm = Pvec(s8train::P_st_Wmm);
    PackMat32(st_Wpp.data(), kDeH, kFpp, st_Wpp32);
    PackMat32(st_Wpm.data(), kDeH, kFpm, st_Wpm32);
    PackMat32(st_Wmp.data(), kDoH, kFmp, st_Wmp32);
    PackMat32(st_Wmm.data(), kDoH, kFmm, st_Wmm32);

    // ---- 3. Stage 2A & Stage 2B Prepacked Catchers ----
    auto scale_mat = [](const std::vector<float>& W, int out, int in, const float* ls,
                        std::vector<float>& dst, std::vector<float>& dst32) {
      dst.resize(size_t(out)*in);
      for (int o = 0; o < out; ++o)
        for (int k = 0; k < in; ++k) dst[size_t(o)*in + k] = W[size_t(o)*in + k] * ls[o];
      PackMat32(dst.data(), out, in, dst32);
    };
    auto build_p4 = [](const std::vector<float>& Win, int hid, int out, const float* s2,
                       const std::vector<double>& k4, std::vector<float>& dst) {
      dst.resize(size_t(out)*hid);
      for (int o = 0; o < out; ++o) {
        const double neg_s = -double(s2[o]);
        for (int m = 0; m < hid; ++m) dst[size_t(o)*hid + m] = float(neg_s * double(Win[size_t(m)*out + o]) * k4[m]);
      }
    };

    for (int si = 0; si < 2; ++si) {
      auto sid = [&](s8train::Stage2LocalId lid) { return s8train::StageParamId(si, lid); };
      auto& st = stages[si];
      const float* p_eta = Pptr(sid(s8train::S2L_cat_eta));
      const float* p_dtc = Pptr(sid(s8train::S2L_cat_dtc));
      const float* p_ls1 = Pptr(sid(s8train::S2L_ls1));
      const float* p_ls3 = Pptr(sid(s8train::S2L_ls3));
      const float* p_ls2 = Pptr(sid(s8train::S2L_ls2));
      std::vector<double> dt_c(kDtot);
      st.cat_alpha.resize(kDtot);
      std::vector<float> s1(kDtot), s3(kDe), s2(kDtot);
      for (int c = 0; c < kDtot; ++c) {
        st.cat_alpha[c] = float(double(eta_min) + double(eta_max - eta_min) * Sigmoid64(double(p_eta[c])));
        dt_c[c] = 1.25 * Sigmoid64(double(p_dtc[c]));
        s1[c] = float(dt_c[c] * std::tanh(double(p_ls1[c])));
        s2[c] = float(double(ls2_cap) * std::tanh((dt_c[c] * double(p_ls2[c])) / double(ls2_cap)));
      }
      for (int c = 0; c < kDe; ++c) s3[c] = float(dt_c[c] * std::tanh(double(p_ls3[c])));

      // Local (r=1 + 2-bridge + collinear r=2 dw2 + pw with folded pw_diag & ls1!)
      st.cat_g1  = Pvec(sid(s8train::S2L_cat_g1));
      st.dw_pp   = Pvec(sid(s8train::S2L_dw_pp));   st.dw_pm   = Pvec(sid(s8train::S2L_dw_pm));
      st.dw_mp   = Pvec(sid(s8train::S2L_dw_mp));   st.dw_mm   = Pvec(sid(s8train::S2L_dw_mm));
      st.dr_mp_e = Pvec(sid(s8train::S2L_dr_mp_e)); st.dr_mm_e = Pvec(sid(s8train::S2L_dr_mm_e));
      st.dr_mp_o = Pvec(sid(s8train::S2L_dr_mp_o)); st.dr_mm_o = Pvec(sid(s8train::S2L_dr_mm_o));
      st.dw2_pp  = Pvec(sid(s8train::S2L_dw2_pp));  st.dw2_pm  = Pvec(sid(s8train::S2L_dw2_pm));
      st.dw2_mp  = Pvec(sid(s8train::S2L_dw2_mp));  st.dw2_mm  = Pvec(sid(s8train::S2L_dw2_mm));
      auto pw_pp = Pvec(sid(s8train::S2L_pw_pp)), pw_pm = Pvec(sid(s8train::S2L_pw_pm));
      auto pw_mp = Pvec(sid(s8train::S2L_pw_mp)), pw_mm = Pvec(sid(s8train::S2L_pw_mm));
      const float* pwd = Pptr(sid(s8train::S2L_pw_diag));
      for (int c = 0; c < kDeH; ++c) { pw_pp[size_t(c)*kInPwE + c] += pwd[c]; pw_pm[size_t(c)*kInPwE + c] += pwd[kDeH + c]; }
      for (int c = 0; c < kDoH; ++c) { pw_mp[size_t(c)*kInPwO + c] += pwd[kDe + c]; pw_mm[size_t(c)*kInPwO + c] += pwd[kDe + kDoH + c]; }
      scale_mat(pw_pp, kDeH, kInPwE, s1.data(),             st.pw_pp_s, st.pw_pp_s32);
      scale_mat(pw_pm, kDeH, kInPwE, s1.data() + kDeH,      st.pw_pm_s, st.pw_pm_s32);
      scale_mat(pw_mp, kDoH, kInPwO, s1.data() + kDe,       st.pw_mp_s, st.pw_mp_s32);
      scale_mat(pw_mm, kDoH, kInPwO, s1.data() + kDe + kDoH,st.pw_mm_s, st.pw_mm_s32);

      // Attention (Hp=3, dh=4, dve=16, axes [150, 60, 30 deg], log2e pre-multiplied!)
      st.cat_g3 = Pvec(sid(s8train::S2L_cat_g3));
      std::vector<float> qp, qm, kp, km, vp, vm;
      SplitPairW(Pptr(sid(s8train::S2L_att_Wq)),  kHp*kDh,  kDeH, kLog2E / std::sqrt(float(kDh)), qp, qm);
      SplitPairW(Pptr(sid(s8train::S2L_att_Wk)),  kHp*kDh,  kDeH, 1.0f, kp, km);
      SplitPairW(Pptr(sid(s8train::S2L_att_Wve)), kHp*kDve, kDeH, 1.0f, vp, vm);
      st.att_Wqkv_p.clear(); st.att_Wqkv_m.clear();
      st.att_Wqkv_p.insert(st.att_Wqkv_p.end(), qp.begin(), qp.end());
      st.att_Wqkv_p.insert(st.att_Wqkv_p.end(), kp.begin(), kp.end());
      st.att_Wqkv_p.insert(st.att_Wqkv_p.end(), vp.begin(), vp.end());
      st.att_Wqkv_m.insert(st.att_Wqkv_m.end(), qm.begin(), qm.end());
      st.att_Wqkv_m.insert(st.att_Wqkv_m.end(), km.begin(), km.end());
      st.att_Wqkv_m.insert(st.att_Wqkv_m.end(), vm.begin(), vm.end());
      PackMat32(st.att_Wqkv_p.data(), kHp*(2*kDh + kDve), kDeH, st.att_Wqkv_p32);
      PackMat32(st.att_Wqkv_m.data(), kHp*(2*kDh + kDve), kDeH, st.att_Wqkv_m32);
      scale_mat(Pvec(sid(s8train::S2L_att_Woe_pp)), kDeH, kHp*kDve, s3.data(),        st.att_Woe_pp_s, st.att_Woe_pp_s32);
      scale_mat(Pvec(sid(s8train::S2L_att_Woe_pm)), kDeH, kHp*kDve, s3.data() + kDeH, st.att_Woe_pm_s, st.att_Woe_pm_s32);

      // Exact Hp=3 Yukawa bias tables (pre-scaled by kLog2E)
      const float* yk_bp = Pptr(sid(s8train::S2L_att_yk_b));
      const float* yk_xp = Pptr(sid(s8train::S2L_att_yk_xi));
      st.bias_a_pad.assign(size_t(kHp)*N*Np, -1e30f);
      st.bias_b_pad.assign(size_t(kHp)*N*Np, -1e30f);
      constexpr double sq3_2 = 0.8660254037844386;
      constexpr double kPi = 3.14159265358979323846;
      double yb[kHp], yixi[kHp], c2a[kHp], s2a[kHp], c2b[kHp], s2b[kHp];
      for (int h = 0; h < kHp; ++h) {
        yb[h] = double(yk_bp[h]);
        yixi[h] = 1.0 / (Softplus64(double(yk_xp[h])) + 0.25);
        const double deg = double(s8train::kS8YukawaAxesDeg[h]);  // {150.0, 60.0, 30.0}!
        const double tha = deg * (kPi / 180.0), thb = (60.0 - deg) * (kPi / 180.0);
        c2a[h] = std::cos(2.0*tha); s2a[h] = std::sin(2.0*tha);
        c2b[h] = std::cos(2.0*thb); s2b[h] = std::sin(2.0*thb);
      }
      for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
          const double dr = double(i / C - j / C), dc = double(i % C - j % C);
          const double x = dc + 0.5 * dr, y = sq3_2 * dr;
          const double r2 = std::max(x*x + y*y, 1e-12), rr = std::sqrt(x*x + y*y);
          const double c2 = (rr > 1e-9) ? (x*x - y*y) / r2 : 0.0;
          const double s2 = (rr > 1e-9) ? (2.0*x*y) / r2 : 0.0;
          for (int h = 0; h < kHp; ++h) {
            const double env = yb[h] * std::exp(-rr * yixi[h]);
            st.bias_a_pad[(size_t(h)*N + i)*Np + j] = float(env * (c2*c2a[h] + s2*s2a[h])) * kLog2E;
            st.bias_b_pad[(size_t(h)*N + i)*Np + j] = float(env * (c2*c2b[h] + s2*s2b[h])) * kLog2E;
          }
        }
      }
      const int NB = Nw / 8;
      st.bias_a_T.assign(size_t(kHp)*NB*N*8, 0.0f);
      st.bias_b_T.assign(size_t(kHp)*NB*N*8, 0.0f);
      for (int h = 0; h < kHp; ++h)
        for (int ib = 0; ib < NB; ++ib)
          for (int j = 0; j < N; ++j)
            for (int lane = 0; lane < 8; ++lane) {
              const int i = ib*8 + lane;
              if (i < N) {
                st.bias_a_T[((size_t(h)*NB + ib)*N + j)*8 + lane] = st.bias_a_pad[(size_t(h)*N + i)*Np + j];
                st.bias_b_T[((size_t(h)*NB + ib)*N + j)*8 + lane] = st.bias_b_pad[(size_t(h)*N + i)*Np + j];
              }
            }

      // SE + Upgraded Cubic Router + Exact Variational -grad Phi_4^Huber (7x32 even, 2x32 odd)
      st.cat_g2  = Pvec(sid(s8train::S2L_cat_g2));
      st.se_W1pp = Pvec(sid(s8train::S2L_se_W1pp)); st.se_W2pp = Pvec(sid(s8train::S2L_se_W2pp));
      st.se_bpp  = Pvec(sid(s8train::S2L_se_bpp));
      st.se_W1pm = Pvec(sid(s8train::S2L_se_W1pm)); st.se_W2pm = Pvec(sid(s8train::S2L_se_W2pm));

      SplitPairW(Pptr(sid(s8train::S2L_cb_Wge)), kMe, kDeH, 1.0f, st.cb_Wge_p, st.cb_Wge_m);
      SplitPairW(Pptr(sid(s8train::S2L_cb_Wue)), kMe, kDeH, 1.0f, st.cb_Wue_p, st.cb_Wue_m);
      SplitPairW(Pptr(sid(s8train::S2L_cb_Wgo)), kMo, kDeH, 1.0f, st.cb_Wgo_p, st.cb_Wgo_m);
      SplitPairW(Pptr(sid(s8train::S2L_cb_Wuo)), kMo, kDoH, 1.0f, st.cb_Wuo_p, st.cb_Wuo_m);
      st.cb_ce = Pvec(sid(s8train::S2L_cb_ce));
      st.cb_co = Pvec(sid(s8train::S2L_cb_co));

      std::vector<float> Wde_pp_s, Wde_pm_s, Wdo_mp_s, Wdo_mm_s, dummy;
      scale_mat(Pvec(sid(s8train::S2L_cb_Wde_pp)), kDeH, kMe, s2.data(),             Wde_pp_s, dummy);
      scale_mat(Pvec(sid(s8train::S2L_cb_Wde_pm)), kDeH, kMe, s2.data() + kDeH,      Wde_pm_s, dummy);
      scale_mat(Pvec(sid(s8train::S2L_cb_Wdo_mp)), kDoH, kMo, s2.data() + kDe,       Wdo_mp_s, dummy);
      scale_mat(Pvec(sid(s8train::S2L_cb_Wdo_mm)), kDoH, kMo, s2.data() + kDe + kDoH,Wdo_mm_s, dummy);

      const float* ke_p = Pptr(sid(s8train::S2L_cb_kap_e));
      const float* ko_p = Pptr(sid(s8train::S2L_cb_kap_o));
      std::vector<double> ke4(kMe), ko4(kMo);
      st.phi4_ak_e.resize(kMe); st.phi4_ak_o.resize(kMo);
      for (int m = 0; m < kMe; ++m) { const double kp = Softplus64(double(ke_p[m])); ke4[m] = 0.25*kp; st.phi4_ak_e[m] = float(double(phi4_huber_a)*kp); }
      for (int m = 0; m < kMo; ++m) { const double kp = Softplus64(double(ko_p[m])); ko4[m] = 0.25*kp; st.phi4_ak_o[m] = float(double(phi4_huber_a)*kp); }

      std::vector<float> p4_Wue_pp, p4_Wue_pm, p4_Wge_pp, p4_Wge_pm, p4_Wgo_pp, p4_Wgo_pm, p4_Wuo_mp, p4_Wuo_mm;
      build_p4(st.cb_Wue_p, kMe, kDeH, s2.data(),              ke4, p4_Wue_pp);
      build_p4(st.cb_Wue_m, kMe, kDeH, s2.data() + kDeH,       ke4, p4_Wue_pm);
      build_p4(st.cb_Wge_p, kMe, kDeH, s2.data(),              ke4, p4_Wge_pp);
      build_p4(st.cb_Wge_m, kMe, kDeH, s2.data() + kDeH,       ke4, p4_Wge_pm);
      build_p4(st.cb_Wgo_p, kMo, kDeH, s2.data(),              ko4, p4_Wgo_pp);
      build_p4(st.cb_Wgo_m, kMo, kDeH, s2.data() + kDeH,       ko4, p4_Wgo_pm);
      build_p4(st.cb_Wuo_p, kMo, kDoH, s2.data() + kDe,        ko4, p4_Wuo_mp);
      build_p4(st.cb_Wuo_m, kMo, kDoH, s2.data() + kDe + kDoH, ko4, p4_Wuo_mm);

      st.phi4_e_blks.clear();
      for (int o0 = 0; o0 < kMe; o0 += 32) {
        constexpr int nb = 32;
        Phi4DownBlk blk; blk.o0 = o0; blk.nb = nb;
        blk.wp.resize(size_t(kDeH)*(3*nb)); blk.wm.resize(size_t(kDeH)*(3*nb));
        for (int o = 0; o < kDeH; ++o) {
          float* dp = blk.wp.data() + size_t(o)*(3*nb);
          float* dm = blk.wm.data() + size_t(o)*(3*nb);
          std::memcpy(dp + 0*nb, Wde_pp_s.data()  + size_t(o)*kMe + o0, sizeof(float)*nb);
          std::memcpy(dp + 1*nb, p4_Wue_pp.data() + size_t(o)*kMe + o0, sizeof(float)*nb);
          std::memcpy(dp + 2*nb, p4_Wge_pp.data() + size_t(o)*kMe + o0, sizeof(float)*nb);
          std::memcpy(dm + 0*nb, Wde_pm_s.data()  + size_t(o)*kMe + o0, sizeof(float)*nb);
          std::memcpy(dm + 1*nb, p4_Wue_pm.data() + size_t(o)*kMe + o0, sizeof(float)*nb);
          std::memcpy(dm + 2*nb, p4_Wge_pm.data() + size_t(o)*kMe + o0, sizeof(float)*nb);
        }
        PackMat32(blk.wp.data(), kDeH, 3*nb, blk.wp32);
        PackMat32(blk.wm.data(), kDeH, 3*nb, blk.wm32);
        PackMat32(st.cb_Wge_p.data() + size_t(o0)*kDeH, nb, kDeH, blk.wgp32);
        PackMat32(st.cb_Wge_m.data() + size_t(o0)*kDeH, nb, kDeH, blk.wgm32);
        PackMat32(st.cb_Wue_p.data() + size_t(o0)*kDeH, nb, kDeH, blk.wup32);
        PackMat32(st.cb_Wue_m.data() + size_t(o0)*kDeH, nb, kDeH, blk.wum32);
        st.phi4_e_blks.push_back(std::move(blk));
      }
      st.phi4_o_blks.clear();
      for (int o0 = 0; o0 < kMo; o0 += 32) {
        constexpr int nb = 32;
        Phi4DownBlk blk; blk.o0 = o0; blk.nb = nb;
        blk.wp.resize(size_t(kDoH)*(2*nb)); blk.wm.resize(size_t(kDoH)*(2*nb));
        blk.wbp.resize(size_t(kDeH)*nb);    blk.wbm.resize(size_t(kDeH)*nb);
        for (int o = 0; o < kDoH; ++o) {
          float* dp = blk.wp.data() + size_t(o)*(2*nb);
          float* dm = blk.wm.data() + size_t(o)*(2*nb);
          std::memcpy(dp + 0*nb, Wdo_mp_s.data()  + size_t(o)*kMo + o0, sizeof(float)*nb);
          std::memcpy(dp + 1*nb, p4_Wuo_mp.data() + size_t(o)*kMo + o0, sizeof(float)*nb);
          std::memcpy(dm + 0*nb, Wdo_mm_s.data()  + size_t(o)*kMo + o0, sizeof(float)*nb);
          std::memcpy(dm + 1*nb, p4_Wuo_mm.data() + size_t(o)*kMo + o0, sizeof(float)*nb);
        }
        for (int o = 0; o < kDeH; ++o) {
          std::memcpy(blk.wbp.data() + size_t(o)*nb, p4_Wgo_pp.data() + size_t(o)*kMo + o0, sizeof(float)*nb);
          std::memcpy(blk.wbm.data() + size_t(o)*nb, p4_Wgo_pm.data() + size_t(o)*kMo + o0, sizeof(float)*nb);
        }
        PackMat32(blk.wp.data(), kDoH, 2*nb, blk.wp32);
        PackMat32(blk.wm.data(), kDoH, 2*nb, blk.wm32);
        PackMat32(blk.wbp.data(), kDeH, nb, blk.wbp32);
        PackMat32(blk.wbm.data(), kDeH, nb, blk.wbm32);
        PackMat32(st.cb_Wgo_p.data() + size_t(o0)*kDeH, nb, kDeH, blk.wgp32);
        PackMat32(st.cb_Wgo_m.data() + size_t(o0)*kDeH, nb, kDeH, blk.wgm32);
        PackMat32(st.cb_Wuo_p.data() + size_t(o0)*kDoH, nb, kDoH, blk.wup32);
        PackMat32(st.cb_Wuo_m.data() + size_t(o0)*kDoH, nb, kDoH, blk.wum32);
        st.phi4_o_blks.push_back(std::move(blk));
      }

      // Odd x Odd Chiral Flux (Moo=48 = 16*3)
      SplitPairW(Pptr(sid(s8train::S2L_oo_W1)), kMoo, kDoH, 1.0f, st.oo_W1_p, st.oo_W1_m);
      SplitPairW(Pptr(sid(s8train::S2L_oo_W2)), kMoo, kDoH, 1.0f, st.oo_W2_p, st.oo_W2_m);
      PackMat32(st.oo_W1_p.data(), kMoo, kDoH, st.oo_W1_p32);
      PackMat32(st.oo_W1_m.data(), kMoo, kDoH, st.oo_W1_m32);
      PackMat32(st.oo_W2_p.data(), kMoo, kDoH, st.oo_W2_p32);
      PackMat32(st.oo_W2_m.data(), kMoo, kDoH, st.oo_W2_m32);
      scale_mat(Pvec(sid(s8train::S2L_oo_Wpp)), kDeH, kMoo, s2.data(),        st.oo_Wpp_s, st.oo_Wpp_s32);
      scale_mat(Pvec(sid(s8train::S2L_oo_Wpm)), kDeH, kMoo, s2.data() + kDeH, st.oo_Wpm_s, st.oo_Wpm_s32);
    }

    // ---- 4. Stage 1 (u_stem) -> Stage 2B Direct Skip Anchor ----
    const float* sg_p = Pptr(s8train::P_s1_skip_u_gate);
    const float* ss_p = Pptr(s8train::P_s1_skip_u_scale);
    skip_one_m_beta.resize(kDtot);
    skip_beta_scale.resize(kDtot);
    for (int c = 0; c < kDtot; ++c) {
      const double bu = 0.5 * Sigmoid64(double(sg_p[c]));
      skip_one_m_beta[c] = float(1.0 - bu);
      skip_beta_scale[c] = float(bu * double(ss_p[c]));
    }

    // ---- 5. Deployed Readout ----
    gf   = Pvec(s8train::P_gf);
    h_wv = Pvec(s8train::P_h_wv); h_bv = Pptr(s8train::P_h_bv)[0];
    h_wm = Pvec(s8train::P_h_wm); h_bm = Pptr(s8train::P_h_bm)[0];
    p_w  = Pvec(s8train::P_p_w);
    p_U  = Pvec(s8train::P_p_U);
    p_V  = Pvec(s8train::P_p_V);
    p_b  = Pptr(s8train::P_p_b)[0];
  }
};

// =============================================================================
// 3. Thread-Local Zero-Alloc AVX2/FMA Strip-8 Evaluator (hexm::IEvaluator)
// =============================================================================
class S8FastEvaluator final : public hexm::IEvaluator {
 public:
  S8FastEvaluator(std::shared_ptr<const FastS8Model> fm, std::string name = "",
                  int k_pde = -1, int k_cat = -1, int K_pde = -1, int K_cat = -1)
      : fm_(std::move(fm)), name_(std::move(name)),
        N_(fm_->N), Nw_(fm_->Nw), Np_(fm_->Np), PadN_(fm_->PadN),
        K_pde_(K_pde > 0 ? K_pde : fm_->K_pde),
        K_cat_(K_cat > 0 ? K_cat : fm_->K_cat),
        k_pde_(k_pde >= 0 ? k_pde : fm_->Kw_pde),
        k_cat_(k_cat >= 0 ? k_cat : fm_->Kw_cat) {
    if (name_.empty()) name_ = "s8_spinorflow_avx2";

    S_soa_    = Alloc64(size_t(kD) * Np_);
    q_pad_    = Alloc64(size_t(kD) * PadN_);
    Bb_q_cur_ = Alloc64(size_t(kD) * Np_);
    bf_q_     = Alloc64(size_t(kD) * Np_);
    x_ir_pp_  = Alloc64(size_t(11 * kP) * Np_);
    x_ir_pm_  = Alloc64(size_t(11 * kP) * Np_);
    x_ir_mp_  = Alloc64(size_t(16 * kP) * Np_);
    x_ir_mm_  = Alloc64(size_t(16 * kP) * Np_);
    is_emp_   = Alloc64(Np_);
    sgn_t_    = Alloc64(Np_);

    fpp_ = Alloc64(size_t(kFpp) * Np_);
    fpm_ = Alloc64(size_t(kFpm) * Np_);
    fmp_ = Alloc64(size_t(kFmp) * Np_);
    fmm_ = Alloc64(size_t(kFmm) * Np_);
    u_   = Alloc64(size_t(kDtot) * Np_);
    xs_  = Alloc64(size_t(kDtot) * Np_);  // Stage 2A state X_A
    X_   = Alloc64(size_t(kDtot) * Np_);  // Stage 2B state X_B
    anc_ = Alloc64(size_t(kDtot) * Np_);  // Blended 2B anchor
    nx_  = Alloc64(size_t(kDtot) * Np_);
    loc_pp_ = Alloc64(size_t(kInPwE) * Np_);
    loc_pm_ = Alloc64(size_t(kInPwE) * Np_);
    loc_mp_ = Alloc64(size_t(kInPwO) * Np_);
    loc_mm_ = Alloc64(size_t(kInPwO) * Np_);
    pad_loc_ = Alloc64(size_t(4) * PadN_);
    tmp_map_ = Alloc64(size_t(kD + 2 * kDtot) * N_);

    qkv_a_ = Alloc64(size_t(kHp * (2 * kDh + kDve)) * Np_);
    qkv_b_ = Alloc64(size_t(kHp * (2 * kDh + kDve)) * Np_);
    qa_ = qkv_a_; ka_ = qkv_a_ + size_t(kHp * kDh) * Np_; vea_ = qkv_a_ + size_t(2 * kHp * kDh) * Np_;
    qb_ = qkv_b_; kb_ = qkv_b_ + size_t(kHp * kDh) * Np_; veb_ = qkv_b_ + size_t(2 * kHp * kDh) * Np_;
    aea_ = Alloc64(size_t(kHp * kDve) * Np_);
    aeb_ = Alloc64(size_t(kHp * kDve) * Np_);
    att_T24_ = Alloc64(size_t(4) * N_ * 8);
    inv_rms_ = Alloc64(Np_);
    rd_att_  = Alloc64(std::max(256, Nw_));
    rd_pp_   = Alloc64(std::max(256, Nw_));

    const int rem = N_ - (Nw_ - 8);
    for (int k = 0; k < 8; ++k) tail_mask_[k] = (k < rem) ? 1.0f : 0.0f;

    // Pre-fill constant border rows of stem feature buffers
    std::memcpy(fpp_ + size_t(6 * kP + 2) * Np_, fm_->fpp_edge.data(), sizeof(float) * size_t(Np_));
    std::memcpy(fpm_ + size_t(6 * kP + 1) * Np_, fm_->fpm_edge.data(), sizeof(float) * size_t(Np_));
    std::memcpy(fmp_ + size_t(6 * kP + 0) * Np_, fm_->fmp_edge.data(), sizeof(float) * size_t(Np_));
    std::memcpy(fmm_ + size_t(6 * kP + 0) * Np_, fm_->fmm_edge.data(), sizeof(float) * size_t(Np_));
  }

  ~S8FastEvaluator() override {
    for (float* p : {S_soa_, q_pad_, Bb_q_cur_, bf_q_, x_ir_pp_, x_ir_pm_, x_ir_mp_, x_ir_mm_, is_emp_, sgn_t_,
                     fpp_, fpm_, fmp_, fmm_, u_, xs_, X_, anc_, nx_,
                     loc_pp_, loc_pm_, loc_mp_, loc_mm_, pad_loc_, tmp_map_,
                     qkv_a_, qkv_b_, aea_, aeb_, att_T24_, inv_rms_, rd_att_, rd_pp_}) {
      std::free(p);
    }
  }
  S8FastEvaluator(const S8FastEvaluator&) = delete;
  S8FastEvaluator& operator=(const S8FastEvaluator&) = delete;

  const char* Name() const override { return name_.c_str(); }
  bool SupportsWarm() const override { return true; }
  int StateFloats() const override { return (kD + 2 * kDtot) * N_; }

  void MapStateToOpponentFrame(const float* __restrict src, float* __restrict dst) const override {
    const int R = fm_->R, C = fm_->C, N = N_;
    if (R == 11 && C == 11) {
      for (int k = 0; k < kP; ++k) {
        const int a = 2 * k, b = 2 * k + 1;
        Transpose11x11Avx2<false>(src + size_t(3*b + 1)*N, dst + size_t(3*a + 0)*N);
        Transpose11x11Avx2<false>(src + size_t(3*b + 0)*N, dst + size_t(3*a + 1)*N);
        Transpose11x11Avx2<true> (src + size_t(3*b + 2)*N, dst + size_t(3*a + 2)*N);
        Transpose11x11Avx2<false>(src + size_t(3*a + 1)*N, dst + size_t(3*b + 0)*N);
        Transpose11x11Avx2<false>(src + size_t(3*a + 0)*N, dst + size_t(3*b + 1)*N);
        Transpose11x11Avx2<true> (src + size_t(3*a + 2)*N, dst + size_t(3*b + 2)*N);
      }
      for (int si = 0; si < 2; ++si) {
        const float* sX = src + size_t(kD + si * kDtot) * N;
        float* dX = dst + size_t(kD + si * kDtot) * N;
        for (int ch = 0; ch < kDeH; ++ch) {
          Transpose11x11Avx2<false>(sX + size_t(ch)*N,        dX + size_t(ch)*N);
          Transpose11x11Avx2<true> (sX + size_t(kDeH + ch)*N, dX + size_t(kDeH + ch)*N);
        }
        for (int ch = 0; ch < kDoH; ++ch) {
          Transpose11x11Avx2<false>(sX + size_t(kDe + ch)*N,        dX + size_t(kDe + ch)*N);
          Transpose11x11Avx2<true> (sX + size_t(kDe + kDoH + ch)*N, dX + size_t(kDe + kDoH + ch)*N);
        }
      }
      return;
    }
    auto tr = [R, C](const float* s, float* d, bool neg) {
      for (int r = 0; r < R; ++r)
        for (int c = 0; c < C; ++c) d[r*C + c] = neg ? -s[c*R + r] : s[c*R + r];
    };
    for (int k = 0; k < kP; ++k) {
      const int a = 2 * k, b = 2 * k + 1;
      tr(src + size_t(3*b + 1)*N, dst + size_t(3*a + 0)*N, false);
      tr(src + size_t(3*b + 0)*N, dst + size_t(3*a + 1)*N, false);
      tr(src + size_t(3*b + 2)*N, dst + size_t(3*a + 2)*N, true);
      tr(src + size_t(3*a + 1)*N, dst + size_t(3*b + 0)*N, false);
      tr(src + size_t(3*a + 0)*N, dst + size_t(3*b + 1)*N, false);
      tr(src + size_t(3*a + 2)*N, dst + size_t(3*b + 2)*N, true);
    }
    for (int si = 0; si < 2; ++si) {
      const float* sX = src + size_t(kD + si * kDtot) * N;
      float* dX = dst + size_t(kD + si * kDtot) * N;
      for (int ch = 0; ch < kDeH; ++ch) { tr(sX + size_t(ch)*N, dX + size_t(ch)*N, false); tr(sX + size_t(kDeH+ch)*N, dX + size_t(kDeH+ch)*N, true); }
      for (int ch = 0; ch < kDoH; ++ch) { tr(sX + size_t(kDe+ch)*N, dX + size_t(kDe+ch)*N, false); tr(sX + size_t(kDe+kDoH+ch)*N, dX + size_t(kDe+kDoH+ch)*N, true); }
    }
  }

  void Eval(const uint8_t* ct, hexm::EvalOut& out) override {
    Run(ct, nullptr, K_pde_, K_cat_, out.logits, &out.value, nullptr, nullptr);
  }

  void EvalWarm(const uint8_t* ct, const float* init_state, const uint8_t* /*init_ct*/,
                float* out_state, hexm::EvalOut& out) override {
    if (init_state) Run(ct, init_state, k_pde_, k_cat_, out.logits, &out.value, nullptr, out_state);
    else            Run(ct, nullptr,    K_pde_, K_cat_, out.logits, &out.value, nullptr, out_state);
  }

  // Zero-copy fused parent-frame AVX2 8x8 transpose -> 0.00e+00 bit-identical to MapStateToOpponentFrame + Run!
  void EvalWarmFromParent(const uint8_t* ct, const float* parent_state, const uint8_t* /*parent_ct*/,
                          float* out_state, hexm::EvalOut& out) override {
    if (!parent_state) {
      Run(ct, nullptr, K_pde_, K_cat_, out.logits, &out.value, nullptr, out_state);
      return;
    }
    if (fm_->R == 11 && fm_->C == 11) {
      constexpr int N = 121;
      auto zero_tail = [&](float* p) { for (int j = N; j < Nw_; ++j) p[j] = 0.0f; };
      auto tr_x_11 = [&](const float* sX, float* dX) {
        for (int ch = 0; ch < kDeH; ++ch) {
          float* dp = dX + size_t(ch) * Np_;
          float* dm = dX + size_t(kDeH + ch) * Np_;
          Transpose11x11Avx2<false>(sX + size_t(ch) * N, dp); zero_tail(dp);
          Transpose11x11Avx2<true> (sX + size_t(kDeH + ch) * N, dm); zero_tail(dm);
        }
        for (int ch = 0; ch < kDoH; ++ch) {
          float* dp = dX + size_t(kDe + ch) * Np_;
          float* dm = dX + size_t(kDe + kDoH + ch) * Np_;
          Transpose11x11Avx2<false>(sX + size_t(kDe + ch) * N, dp); zero_tail(dp);
          Transpose11x11Avx2<true> (sX + size_t(kDe + kDoH + ch) * N, dm); zero_tail(dm);
        }
      };
      for (int k = 0; k < kP; ++k) {
        const int a = 2 * k, b = 2 * k + 1;
        float* sa0 = S_soa_ + size_t(3*a + 0)*Np_, *sa1 = sa0 + Np_, *sa2 = sa1 + Np_;
        float* sb0 = S_soa_ + size_t(3*b + 0)*Np_, *sb1 = sb0 + Np_, *sb2 = sb1 + Np_;
        Transpose11x11Avx2<false>(parent_state + size_t(3*b + 1)*N, sa0); zero_tail(sa0);
        Transpose11x11Avx2<false>(parent_state + size_t(3*b + 0)*N, sa1); zero_tail(sa1);
        Transpose11x11Avx2<true> (parent_state + size_t(3*b + 2)*N, sa2); zero_tail(sa2);
        Transpose11x11Avx2<false>(parent_state + size_t(3*a + 1)*N, sb0); zero_tail(sb0);
        Transpose11x11Avx2<false>(parent_state + size_t(3*a + 0)*N, sb1); zero_tail(sb1);
        Transpose11x11Avx2<true> (parent_state + size_t(3*a + 2)*N, sb2); zero_tail(sb2);
      }
      tr_x_11(parent_state + size_t(kD) * N, xs_);
      tr_x_11(parent_state + size_t(kD + kDtot) * N, X_);
      RunPdeIrrep(ct, nullptr, k_pde_, out_state, true);
      ComputeStemIrrep();
      int kc_a = k_cat_ >> 1, kc_b = k_cat_ - kc_a;
      if (fm_->Kw_2a + fm_->Kw_2b == k_cat_) { kc_a = fm_->Kw_2a; kc_b = fm_->Kw_2b; }
      RunCatcherCascade(true, kc_a, kc_b);
      if (out_state) {
        float* dXA = out_state + size_t(kD) * N;
        float* dXB = out_state + size_t(kD + kDtot) * N;
        for (int c = 0; c < kDtot; ++c) std::memcpy(dXA + size_t(c)*N, xs_ + size_t(c)*Np_, sizeof(float)*N);
        for (int c = 0; c < kDtot; ++c) std::memcpy(dXB + size_t(c)*N, X_  + size_t(c)*Np_, sizeof(float)*N);
      }
      ReadoutAvx2(ct, out.logits, &out.value, nullptr);
      return;
    }
    MapStateToOpponentFrame(parent_state, tmp_map_);
    Run(ct, tmp_map_, k_pde_, k_cat_, out.logits, &out.value, nullptr, out_state);
  }

  void Run(const uint8_t* ct, const float* init_state, int pde_ticks, int cat_ticks,
           float* logits, float* value, float* margin, float* out_state) noexcept {
    const bool is_warm = (init_state != nullptr);
    int kc_a = cat_ticks >> 1, kc_b = cat_ticks - kc_a;
    if (!is_warm && cat_ticks == K_cat_ && fm_->K_2a + fm_->K_2b == K_cat_) {
      kc_a = fm_->K_2a; kc_b = fm_->K_2b;
    } else if (is_warm && cat_ticks == k_cat_ && fm_->Kw_2a + fm_->Kw_2b == k_cat_) {
      kc_a = fm_->Kw_2a; kc_b = fm_->Kw_2b;
    }
    RunSplit(ct, init_state, pde_ticks, kc_a, kc_b, logits, value, margin, out_state);
  }

  void RunSplit(const uint8_t* ct, const float* init_state, int pde_ticks, int kc_a, int kc_b,
                float* logits, float* value, float* margin, float* out_state) noexcept {
    const size_t nS = size_t(kD) * size_t(N_);
    const size_t nX = size_t(kDtot) * size_t(N_);
    RunPdeIrrep(ct, init_state, pde_ticks, out_state, false);
    ComputeStemIrrep();
    if (init_state) {
      const float* iXA = init_state + nS;
      const float* iXB = init_state + nS + nX;
      for (int c = 0; c < kDtot; ++c) {
        std::memcpy(xs_ + size_t(c)*Np_, iXA + size_t(c)*N_, sizeof(float)*N_);
        std::memcpy(X_  + size_t(c)*Np_, iXB + size_t(c)*N_, sizeof(float)*N_);
        for (int j = N_; j < Nw_; ++j) { xs_[size_t(c)*Np_ + j] = 0.0f; X_[size_t(c)*Np_ + j] = 0.0f; }
      }
    }
    RunCatcherCascade(init_state != nullptr, kc_a, kc_b);
    if (out_state) {
      float* dXA = out_state + nS;
      float* dXB = out_state + nS + nX;
      for (int c = 0; c < kDtot; ++c) std::memcpy(dXA + size_t(c)*N_, xs_ + size_t(c)*Np_, sizeof(float)*N_);
      for (int c = 0; c < kDtot; ++c) std::memcpy(dXB + size_t(c)*N_, X_  + size_t(c)*Np_, sizeof(float)*N_);
    }
    ReadoutAvx2(ct, logits, value, margin);
  }

  void ProfileWarm(const uint8_t* ct, const float* init_state, int kp, int kc, int iters = 200) noexcept {
    double t_pde = 0, t_stem = 0, t_loc = 0, t_att = 0, t_mlp = 0, t_skip = 0, t_rd = 0;
    std::vector<float> lg(N_);
    float v = 0;
    auto now = []() { return std::chrono::steady_clock::now(); };
    auto us = [](auto a, auto b) { return std::chrono::duration<double, std::micro>(b - a).count(); };
    int kc_a = kc >> 1, kc_b = kc - kc_a;
    if (kc == k_cat_ && fm_->Kw_2a + fm_->Kw_2b == k_cat_) { kc_a = fm_->Kw_2a; kc_b = fm_->Kw_2b; }
    for (int it = 0; it < iters; ++it) {
      auto t0 = now();
      RunPdeIrrep(ct, init_state, kp, nullptr, false);
      auto t1 = now();
      ComputeStemIrrep();
      const float* iXA = init_state + size_t(kD) * N_;
      const float* iXB = init_state + size_t(kD + kDtot) * N_;
      for (int c = 0; c < kDtot; ++c) {
        std::memcpy(xs_ + size_t(c)*Np_, iXA + size_t(c)*N_, sizeof(float)*N_);
        std::memcpy(X_  + size_t(c)*Np_, iXB + size_t(c)*N_, sizeof(float)*N_);
        for (int j = N_; j < Nw_; ++j) { xs_[size_t(c)*Np_ + j] = 0.0f; X_[size_t(c)*Np_ + j] = 0.0f; }
      }
      auto t2 = now();
      auto prof_tick = [&](const FastS8Model::FastStageData& st, float* Xc, const float* anc) {
        auto s0 = now(); CatcherLocalAvx2(st, Xc, anc);
        auto s1 = now(); CatcherAttnAvx2(st, Xc);
        auto s2 = now(); CatcherMlpAvx2(st, Xc);
        auto s3 = now();
        t_loc += us(s0, s1); t_att += us(s1, s2); t_mlp += us(s2, s3);
      };
      if (kc_a > 0) { for (int k = 0; k < kc_a; ++k) prof_tick(fm_->stages[0], xs_, u_); }
      else { std::memcpy(xs_, u_, sizeof(float) * size_t(kDtot) * Np_); }
      auto sk0 = now();
      BlendAnchor2B(xs_, u_, anc_);
      auto sk1 = now();
      t_skip += us(sk0, sk1);
      for (int k = 0; k < kc_b; ++k) prof_tick(fm_->stages[1], X_, anc_);
      auto t3 = now();
      ReadoutAvx2(ct, lg.data(), &v, nullptr);
      auto t4 = now();
      t_pde += us(t0, t1); t_stem += us(t1, t2); t_rd += us(t3, t4);
    }
    const double d = double(iters);
    std::printf("  [S8 Profile warm(%d,%d+%d) avg over %d]: PDE=%.1f | Stem+X=%.1f | Cat(Loc=%.1f Attn=%.1f MLP=%.1f) | Skip2B=%.1f | Rd=%.1f | Sum=%.1f us\n",
                kp, kc_a, kc_b, iters, t_pde/d, t_stem/d, t_loc/d, t_att/d, t_mlp/d, t_skip/d, t_rd/d,
                (t_pde + t_stem + t_loc + t_att + t_mlp + t_skip + t_rd)/d);
  }

  const FastS8Model& Model() const { return *fm_; }

 private:
  // ---- Stage 1: Exact C_2 x sigma Irrep-Factored S^2-LLG PDE ----
  void RunPdeIrrep(const uint8_t* ct, const float* init_state, int ticks,
                   float* out_state, bool preloaded_s) noexcept {
    const int R = fm_->R, C = fm_->C, PC = fm_->PC;
    const int d0 = fm_->disp_off[0], d1 = fm_->disp_off[1], d2 = fm_->disp_off[2];
    const int d3 = fm_->disp_off[3], d4 = fm_->disp_off[4], d5 = fm_->disp_off[5];
    const __m256 invs2 = _mm256_set1_ps(kInvSqrt2);

    int my_idx[256], opp_idx[256];
    int n_my = 0, n_opp = 0;
    for (int sq = 0; sq < N_; ++sq) {
      const uint8_t t = ct[sq];
      if (t == 2) { is_emp_[sq] = 1.0f; sgn_t_[sq] = 0.0f; }
      else if (t == 0) { is_emp_[sq] = 0.0f; sgn_t_[sq] = 1.0f; my_idx[n_my++] = sq; }
      else { is_emp_[sq] = 0.0f; sgn_t_[sq] = -1.0f; opp_idx[n_opp++] = sq; }
    }
    for (int sq = N_; sq < Nw_; ++sq) { is_emp_[sq] = 0.0f; sgn_t_[sq] = 0.0f; }

    std::memcpy(Bb_q_cur_, fm_->Bb_q.data(), sizeof(float) * size_t(kD) * Np_);
    for (int q = 0; q < kD; ++q) {
      const float hq = fm_->hvec_q[q];
      if (hq == 0.0f) continue;
      const __m256 vhq = _mm256_set1_ps(hq);
      float* dst = Bb_q_cur_ + size_t(q) * Np_;
      for (int v = 0; v < Nw_; v += 8)
        _mm256_store_ps(dst + v, _mm256_fmadd_ps(vhq, _mm256_load_ps(sgn_t_ + v), _mm256_load_ps(dst + v)));
    }

    if (!preloaded_s) {
      if (!init_state) {
        for (int a = 0; a < kHs; ++a) {
          std::memset(S_soa_ + size_t(3*a + 0)*Np_, 0, sizeof(float) * size_t(Nw_));
          std::memset(S_soa_ + size_t(3*a + 1)*Np_, 0, sizeof(float) * size_t(Nw_));
          float* sz = S_soa_ + size_t(3*a + 2)*Np_;
          const float ez = (a & 1) ? -1.0f : 1.0f;
          for (int sq = 0; sq < N_; ++sq) sz[sq] = (ct[sq] == 0) ? 1.0f : (ct[sq] == 1 ? -1.0f : ez);
          for (int sq = N_; sq < Nw_; ++sq) sz[sq] = 0.0f;
        }
      } else {
        for (int d = 0; d < kD; ++d) {
          float* dst = S_soa_ + size_t(d)*Np_;
          std::memcpy(dst, init_state + size_t(d)*N_, sizeof(float) * size_t(N_));
          for (int sq = N_; sq < Nw_; ++sq) dst[sq] = 0.0f;
        }
      }
    }

    float* q_pp = x_ir_pp_;
    float* q_pm = x_ir_pm_;
    float* q_mp = x_ir_mp_;
    float* q_mm = x_ir_mm_;
    auto scatter_q_to_pad = [&](const float* src, float* dp) {
      if (C == 11) {
        for (int r = 0; r < R; ++r) {
          float* dr = dp + (r + 2) * PC + 2;
          const float* sr = src + r * 11;
          _mm256_storeu_ps(dr, _mm256_loadu_ps(sr));
          dr[8] = sr[8]; dr[9] = sr[9]; dr[10] = sr[10];
        }
      } else if (C == 9) {
        for (int r = 0; r < R; ++r) {
          float* dr = dp + (r + 2) * PC + 2;
          const float* sr = src + r * 9;
          _mm256_storeu_ps(dr, _mm256_loadu_ps(sr));
          dr[8] = sr[8];
        }
      } else {
        for (int r = 0; r < R; ++r) std::memcpy(dp + (r + 2)*PC + 2, src + r*C, sizeof(float)*size_t(C));
      }
    };

    for (int k = 0; k < kP; ++k) {
      const int a = 2*k, b = 2*k + 1;
      const float *sxa = S_soa_ + size_t(3*a + 0)*Np_, *sya = sxa + Np_, *sza = sya + Np_;
      const float *sxb = S_soa_ + size_t(3*b + 0)*Np_, *syb = sxb + Np_, *szb = syb + Np_;
      float *dpp = q_pp + size_t(k)*Np_, *dpm = q_pm + size_t(k)*Np_;
      float *dmp0 = q_mp + size_t(2*k + 0)*Np_, *dmp1 = dmp0 + Np_;
      float *dmm0 = q_mm + size_t(2*k + 0)*Np_, *dmm1 = dmm0 + Np_;
      for (int v = 0; v < Nw_; v += 8) {
        const __m256 xa = _mm256_load_ps(sxa + v), ya = _mm256_load_ps(sya + v), za = _mm256_load_ps(sza + v);
        const __m256 xb = _mm256_load_ps(sxb + v), yb = _mm256_load_ps(syb + v), zb = _mm256_load_ps(szb + v);
        _mm256_store_ps(dpp  + v, _mm256_mul_ps(invs2, _mm256_sub_ps(za, zb)));
        _mm256_store_ps(dpm  + v, _mm256_mul_ps(invs2, _mm256_add_ps(za, zb)));
        _mm256_store_ps(dmp0 + v, _mm256_mul_ps(invs2, _mm256_add_ps(xa, yb)));
        _mm256_store_ps(dmm0 + v, _mm256_mul_ps(invs2, _mm256_sub_ps(xa, yb)));
        _mm256_store_ps(dmp1 + v, _mm256_mul_ps(invs2, _mm256_add_ps(ya, xb)));
        _mm256_store_ps(dmm1 + v, _mm256_mul_ps(invs2, _mm256_sub_ps(ya, xb)));
      }
      for (int sq = N_; sq < Nw_; ++sq) dpp[sq] = dpm[sq] = dmp0[sq] = dmp1[sq] = dmm0[sq] = dmm1[sq] = 0.0f;
      scatter_q_to_pad(dpp,  q_pad_ + size_t(0*kP + k)*PadN_);
      scatter_q_to_pad(dpm,  q_pad_ + size_t(1*kP + k)*PadN_);
      scatter_q_to_pad(dmp0, q_pad_ + size_t(2*kP + 2*k + 0)*PadN_);
      scatter_q_to_pad(dmp1, q_pad_ + size_t(2*kP + 2*k + 1)*PadN_);
      scatter_q_to_pad(dmm0, q_pad_ + size_t(4*kP + 2*k + 0)*PadN_);
      scatter_q_to_pad(dmm1, q_pad_ + size_t(4*kP + 2*k + 1)*PadN_);
    }

    float* bf_pp = bf_q_;
    float* bf_pm = bf_q_ + size_t(kP) * Np_;
    float* bf_mp = bf_q_ + size_t(2 * kP) * Np_;
    float* bf_mm = bf_q_ + size_t(4 * kP) * Np_;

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
          const int p_row = (r + 2) * PC + 2, d_row = r * C;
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
      constexpr int EE = 2 * kP, OO = 4 * kP;
      for (int b0 = 0; b0 < cnt; b0 += 8) {
        const int m = std::min(8, cnt - b0);
        int ids[8];
        for (int j = 0; j < m; ++j) ids[j] = idxs[b0 + j];
        for (int j = m; j < 8; ++j) ids[j] = 0;
        alignas(32) float qee[EE][8], bee[EE][8];
        for (int k = 0; k < kP; ++k) {
          const float* sp = q_pp + size_t(k)*Np_, *sm = q_pm + size_t(k)*Np_;
          for (int j = 0; j < m; ++j) { qee[k][j] = sp[ids[j]]; qee[kP + k][j] = sm[ids[j]]; }
          for (int j = m; j < 8; ++j) { qee[k][j] = 0.0f; qee[kP + k][j] = 0.0f; }
        }
        for (int oe = 0; oe < EE; oe += 4) {
          const float *w0 = dEE + (oe+0)*EE, *w1 = dEE + (oe+1)*EE, *w2 = dEE + (oe+2)*EE, *w3 = dEE + (oe+3)*EE;
          __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
          for (int k = 0; k < EE; ++k) {
            const __m256 x = _mm256_load_ps(qee[k]);
            a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(w0 + k), x, a0);
            a1 = _mm256_fmadd_ps(_mm256_broadcast_ss(w1 + k), x, a1);
            a2 = _mm256_fmadd_ps(_mm256_broadcast_ss(w2 + k), x, a2);
            a3 = _mm256_fmadd_ps(_mm256_broadcast_ss(w3 + k), x, a3);
          }
          _mm256_store_ps(bee[oe+0], a0); _mm256_store_ps(bee[oe+1], a1);
          _mm256_store_ps(bee[oe+2], a2); _mm256_store_ps(bee[oe+3], a3);
        }
        for (int k = 0; k < kP; ++k) {
          float *dp = bf_pp + size_t(k)*Np_, *dm = bf_pm + size_t(k)*Np_;
          for (int j = 0; j < m; ++j) { dp[ids[j]] += bee[k][j]; dm[ids[j]] += bee[kP + k][j]; }
        }
        alignas(32) float qoo[OO][8], boo[OO][8];
        for (int k = 0; k < 2*kP; ++k) {
          const float *sp = q_mp + size_t(k)*Np_, *sm = q_mm + size_t(k)*Np_;
          for (int j = 0; j < m; ++j) { qoo[k][j] = sp[ids[j]]; qoo[2*kP + k][j] = sm[ids[j]]; }
          for (int j = m; j < 8; ++j) { qoo[k][j] = 0.0f; qoo[2*kP + k][j] = 0.0f; }
        }
        for (int oo = 0; oo < OO; oo += 4) {
          const float *w0 = dOO + (oo+0)*OO, *w1 = dOO + (oo+1)*OO, *w2 = dOO + (oo+2)*OO, *w3 = dOO + (oo+3)*OO;
          __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
          for (int k = 0; k < OO; ++k) {
            const __m256 x = _mm256_load_ps(qoo[k]);
            a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(w0 + k), x, a0);
            a1 = _mm256_fmadd_ps(_mm256_broadcast_ss(w1 + k), x, a1);
            a2 = _mm256_fmadd_ps(_mm256_broadcast_ss(w2 + k), x, a2);
            a3 = _mm256_fmadd_ps(_mm256_broadcast_ss(w3 + k), x, a3);
          }
          _mm256_store_ps(boo[oo+0], a0); _mm256_store_ps(boo[oo+1], a1);
          _mm256_store_ps(boo[oo+2], a2); _mm256_store_ps(boo[oo+3], a3);
        }
        for (int k = 0; k < 2*kP; ++k) {
          float *dp = bf_mp + size_t(k)*Np_, *dm = bf_mm + size_t(k)*Np_;
          for (int j = 0; j < m; ++j) { dp[ids[j]] += boo[k][j]; dm[ids[j]] += boo[2*kP + k][j]; }
        }
      }
    };

    auto field_irrep = [&]() {
      for (int k = 0; k < kP; ++k) {
        stencil_ch(q_pad_ + size_t(0*kP + k)*PadN_,
                   x_ir_pp_ + size_t(1*kP + k)*Np_,  x_ir_pp_ + size_t(2*kP + k)*Np_,
                   x_ir_pp_ + size_t(3*kP + k)*Np_,  x_ir_pp_ + size_t(4*kP + k)*Np_,
                   x_ir_pm_ + size_t(5*kP + k)*Np_,  x_ir_pm_ + size_t(6*kP + k)*Np_,
                   x_ir_mp_ + size_t(14*kP + k)*Np_, x_ir_mm_ + size_t(15*kP + k)*Np_);
      }
      for (int k = 0; k < kP; ++k) {
        stencil_ch(q_pad_ + size_t(1*kP + k)*PadN_,
                   x_ir_pm_ + size_t(1*kP + k)*Np_,  x_ir_pm_ + size_t(2*kP + k)*Np_,
                   x_ir_pm_ + size_t(3*kP + k)*Np_,  x_ir_pm_ + size_t(4*kP + k)*Np_,
                   x_ir_pp_ + size_t(5*kP + k)*Np_,  x_ir_pp_ + size_t(6*kP + k)*Np_,
                   x_ir_mm_ + size_t(14*kP + k)*Np_, x_ir_mp_ + size_t(15*kP + k)*Np_);
      }
      for (int k = 0; k < 2*kP; ++k) {
        stencil_ch(q_pad_ + size_t(2*kP + k)*PadN_,
                   x_ir_mp_ + size_t(2*kP + k)*Np_,  x_ir_mp_ + size_t(4*kP + k)*Np_,
                   x_ir_mp_ + size_t(6*kP + k)*Np_,  x_ir_mp_ + size_t(8*kP + k)*Np_,
                   x_ir_mm_ + size_t(10*kP + k)*Np_, x_ir_mm_ + size_t(12*kP + k)*Np_,
                   x_ir_pp_ + size_t(7*kP + k)*Np_,  x_ir_pm_ + size_t(9*kP + k)*Np_);
      }
      for (int k = 0; k < 2*kP; ++k) {
        stencil_ch(q_pad_ + size_t(4*kP + k)*PadN_,
                   x_ir_mm_ + size_t(2*kP + k)*Np_,  x_ir_mm_ + size_t(4*kP + k)*Np_,
                   x_ir_mm_ + size_t(6*kP + k)*Np_,  x_ir_mm_ + size_t(8*kP + k)*Np_,
                   x_ir_mp_ + size_t(10*kP + k)*Np_, x_ir_mp_ + size_t(12*kP + k)*Np_,
                   x_ir_pm_ + size_t(7*kP + k)*Np_,  x_ir_pp_ + size_t(9*kP + k)*Np_);
      }
      GemmPackedAvx2<false, false, true>(fm_->W_ir_pp32.data(), fm_->W_ir_pp.data(), kP,   11*kP, x_ir_pp_, Nw_, Np_, bf_pp, nullptr, Bb_q_cur_ + size_t(0*kP)*Np_);
      GemmPackedAvx2<false, false, true>(fm_->W_ir_pm32.data(), fm_->W_ir_pm.data(), kP,   11*kP, x_ir_pm_, Nw_, Np_, bf_pm, nullptr, Bb_q_cur_ + size_t(1*kP)*Np_);
      GemmPackedAvx2<false, false, true>(fm_->W_ir_mp32.data(), fm_->W_ir_mp.data(), 2*kP, 16*kP, x_ir_mp_, Nw_, Np_, bf_mp, nullptr, Bb_q_cur_ + size_t(2*kP)*Np_);
      GemmPackedAvx2<false, false, true>(fm_->W_ir_mm32.data(), fm_->W_ir_mm.data(), 2*kP, 16*kP, x_ir_mm_, Nw_, Np_, bf_mm, nullptr, Bb_q_cur_ + size_t(4*kP)*Np_);

      if (n_my > 0) apply_occ_delta(my_idx, n_my, fm_->dAm_ee.data(), fm_->dAm_oo.data());
      if (n_opp > 0) apply_occ_delta(opp_idx, n_opp, fm_->dAo_ee.data(), fm_->dAo_oo.data());

      // L1d-hot Linear-Packed 24-row Walsh-Hadamard V_on (M=48 = 2*24 -> 0 tails!)
      const float* Wpp = fm_->on_Wpp.data(), *Wpm = fm_->on_Wpm.data();
      const float* Wmp = fm_->on_Wmp.data(), *Wmm = fm_->on_Wmm.data();
      const float* WppT = fm_->on_WppT.data(), *WpmT = fm_->on_WpmT.data();
      const float* WmpT = fm_->on_WmpT.data(), *WmmT = fm_->on_WmmT.data();
      int c = 0;
      for (; c + 32 <= Nw_; c += 32) {
        const __m256 ie0 = _mm256_load_ps(is_emp_ + c), ie1 = _mm256_load_ps(is_emp_ + c + 8);
        const __m256 ie2 = _mm256_load_ps(is_emp_ + c + 16), ie3 = _mm256_load_ps(is_emp_ + c + 24);
        const __m256 sg0 = _mm256_load_ps(sgn_t_ + c), sg1 = _mm256_load_ps(sgn_t_ + c + 8);
        const __m256 sg2 = _mm256_load_ps(sgn_t_ + c + 16), sg3 = _mm256_load_ps(sgn_t_ + c + 24);
        for (const auto& vb : fm_->von_blks) {
          const int r0 = vb.r0;
          alignas(32) float gpp_t[24][32], gpm_t[24][32], gmp_t[24][32], gmm_t[24][32];
          const float *pwpp = vb.wpp32.data(), *pwpm = vb.wpm32.data(), *pwmp = vb.wmp32.data(), *pwmm = vb.wmm32.data();
          for (int rr = 0; rr < 24; rr += 3) {
            const int r = r0 + rr;
            alignas(32) float v0b[3][32], v1b[3][32], v2b[3][32], v3b[3][32];
            {
              __m256 a00 = _mm256_fmadd_ps(_mm256_set1_ps(fm_->on_bdiff[r+0]), ie0, _mm256_set1_ps(fm_->on_bocc[r+0]));
              __m256 a01 = _mm256_fmadd_ps(_mm256_set1_ps(fm_->on_bdiff[r+0]), ie1, _mm256_set1_ps(fm_->on_bocc[r+0]));
              __m256 a02 = _mm256_fmadd_ps(_mm256_set1_ps(fm_->on_bdiff[r+0]), ie2, _mm256_set1_ps(fm_->on_bocc[r+0]));
              __m256 a03 = _mm256_fmadd_ps(_mm256_set1_ps(fm_->on_bdiff[r+0]), ie3, _mm256_set1_ps(fm_->on_bocc[r+0]));
              __m256 a10 = _mm256_fmadd_ps(_mm256_set1_ps(fm_->on_bdiff[r+1]), ie0, _mm256_set1_ps(fm_->on_bocc[r+1]));
              __m256 a11 = _mm256_fmadd_ps(_mm256_set1_ps(fm_->on_bdiff[r+1]), ie1, _mm256_set1_ps(fm_->on_bocc[r+1]));
              __m256 a12 = _mm256_fmadd_ps(_mm256_set1_ps(fm_->on_bdiff[r+1]), ie2, _mm256_set1_ps(fm_->on_bocc[r+1]));
              __m256 a13 = _mm256_fmadd_ps(_mm256_set1_ps(fm_->on_bdiff[r+1]), ie3, _mm256_set1_ps(fm_->on_bocc[r+1]));
              __m256 a20 = _mm256_fmadd_ps(_mm256_set1_ps(fm_->on_bdiff[r+2]), ie0, _mm256_set1_ps(fm_->on_bocc[r+2]));
              __m256 a21 = _mm256_fmadd_ps(_mm256_set1_ps(fm_->on_bdiff[r+2]), ie1, _mm256_set1_ps(fm_->on_bocc[r+2]));
              __m256 a22 = _mm256_fmadd_ps(_mm256_set1_ps(fm_->on_bdiff[r+2]), ie2, _mm256_set1_ps(fm_->on_bocc[r+2]));
              __m256 a23 = _mm256_fmadd_ps(_mm256_set1_ps(fm_->on_bdiff[r+2]), ie3, _mm256_set1_ps(fm_->on_bocc[r+2]));
              for (int k = 0; k < kP; ++k) {
                const float* qk = q_pp + size_t(k)*Np_ + c;
                const __m256 w0 = _mm256_broadcast_ss(pwpp + 0), w1 = _mm256_broadcast_ss(pwpp + 1), w2 = _mm256_broadcast_ss(pwpp + 2);
                pwpp += 3;
                __m256 x = _mm256_load_ps(qk + 0);  a00 = _mm256_fmadd_ps(w0, x, a00); a10 = _mm256_fmadd_ps(w1, x, a10); a20 = _mm256_fmadd_ps(w2, x, a20);
                x = _mm256_load_ps(qk + 8);         a01 = _mm256_fmadd_ps(w0, x, a01); a11 = _mm256_fmadd_ps(w1, x, a11); a21 = _mm256_fmadd_ps(w2, x, a21);
                x = _mm256_load_ps(qk + 16);        a02 = _mm256_fmadd_ps(w0, x, a02); a12 = _mm256_fmadd_ps(w1, x, a12); a22 = _mm256_fmadd_ps(w2, x, a22);
                x = _mm256_load_ps(qk + 24);        a03 = _mm256_fmadd_ps(w0, x, a03); a13 = _mm256_fmadd_ps(w1, x, a13); a23 = _mm256_fmadd_ps(w2, x, a23);
              }
              _mm256_store_ps(v0b[0], a00); _mm256_store_ps(v0b[0]+8, a01); _mm256_store_ps(v0b[0]+16, a02); _mm256_store_ps(v0b[0]+24, a03);
              _mm256_store_ps(v0b[1], a10); _mm256_store_ps(v0b[1]+8, a11); _mm256_store_ps(v0b[1]+16, a12); _mm256_store_ps(v0b[1]+24, a13);
              _mm256_store_ps(v0b[2], a20); _mm256_store_ps(v0b[2]+8, a21); _mm256_store_ps(v0b[2]+16, a22); _mm256_store_ps(v0b[2]+24, a23);
            }
            {
              __m256 a00 = _mm256_mul_ps(_mm256_set1_ps(fm_->on_bsgn[r+0]), sg0), a01 = _mm256_mul_ps(_mm256_set1_ps(fm_->on_bsgn[r+0]), sg1);
              __m256 a02 = _mm256_mul_ps(_mm256_set1_ps(fm_->on_bsgn[r+0]), sg2), a03 = _mm256_mul_ps(_mm256_set1_ps(fm_->on_bsgn[r+0]), sg3);
              __m256 a10 = _mm256_mul_ps(_mm256_set1_ps(fm_->on_bsgn[r+1]), sg0), a11 = _mm256_mul_ps(_mm256_set1_ps(fm_->on_bsgn[r+1]), sg1);
              __m256 a12 = _mm256_mul_ps(_mm256_set1_ps(fm_->on_bsgn[r+1]), sg2), a13 = _mm256_mul_ps(_mm256_set1_ps(fm_->on_bsgn[r+1]), sg3);
              __m256 a20 = _mm256_mul_ps(_mm256_set1_ps(fm_->on_bsgn[r+2]), sg0), a21 = _mm256_mul_ps(_mm256_set1_ps(fm_->on_bsgn[r+2]), sg1);
              __m256 a22 = _mm256_mul_ps(_mm256_set1_ps(fm_->on_bsgn[r+2]), sg2), a23 = _mm256_mul_ps(_mm256_set1_ps(fm_->on_bsgn[r+2]), sg3);
              for (int k = 0; k < kP; ++k) {
                const float* qk = q_pm + size_t(k)*Np_ + c;
                const __m256 w0 = _mm256_broadcast_ss(pwpm + 0), w1 = _mm256_broadcast_ss(pwpm + 1), w2 = _mm256_broadcast_ss(pwpm + 2);
                pwpm += 3;
                __m256 x = _mm256_load_ps(qk + 0);  a00 = _mm256_fmadd_ps(w0, x, a00); a10 = _mm256_fmadd_ps(w1, x, a10); a20 = _mm256_fmadd_ps(w2, x, a20);
                x = _mm256_load_ps(qk + 8);         a01 = _mm256_fmadd_ps(w0, x, a01); a11 = _mm256_fmadd_ps(w1, x, a11); a21 = _mm256_fmadd_ps(w2, x, a21);
                x = _mm256_load_ps(qk + 16);        a02 = _mm256_fmadd_ps(w0, x, a02); a12 = _mm256_fmadd_ps(w1, x, a12); a22 = _mm256_fmadd_ps(w2, x, a22);
                x = _mm256_load_ps(qk + 24);        a03 = _mm256_fmadd_ps(w0, x, a03); a13 = _mm256_fmadd_ps(w1, x, a13); a23 = _mm256_fmadd_ps(w2, x, a23);
              }
              _mm256_store_ps(v1b[0], a00); _mm256_store_ps(v1b[0]+8, a01); _mm256_store_ps(v1b[0]+16, a02); _mm256_store_ps(v1b[0]+24, a03);
              _mm256_store_ps(v1b[1], a10); _mm256_store_ps(v1b[1]+8, a11); _mm256_store_ps(v1b[1]+16, a12); _mm256_store_ps(v1b[1]+24, a13);
              _mm256_store_ps(v1b[2], a20); _mm256_store_ps(v1b[2]+8, a21); _mm256_store_ps(v1b[2]+16, a22); _mm256_store_ps(v1b[2]+24, a23);
            }
            Tile3x4PackedAvx2(pwmp, 2*kP, q_mp, c, Np_, v2b); pwmp += size_t(3)*(2*kP);
            Tile3x4PackedAvx2(pwmm, 2*kP, q_mm, c, Np_, v3b); pwmm += size_t(3)*(2*kP);
            for (int j = 0; j < 3; ++j) {
              const __m256 al4 = _mm256_set1_ps(fm_->on_al4[r + j]);
              for (int vi = 0; vi < 32; vi += 8) {
                const __m256 v0 = _mm256_load_ps(v0b[j]+vi), v1 = _mm256_load_ps(v1b[j]+vi);
                const __m256 v2 = _mm256_load_ps(v2b[j]+vi), v3 = _mm256_load_ps(v3b[j]+vi);
                const __m256 s01 = _mm256_add_ps(v0, v1), d01 = _mm256_sub_ps(v0, v1);
                const __m256 s23 = _mm256_add_ps(v2, v3), d23 = _mm256_sub_ps(v2, v3);
                __m256 g0, g1, g2, g3;
                TanhPairScaledHorner256(_mm256_add_ps(s01, s23), _mm256_sub_ps(s01, s23), al4, g0, g1);
                TanhPairScaledHorner256(_mm256_add_ps(d01, d23), _mm256_sub_ps(d01, d23), al4, g2, g3);
                const __m256 g0p1 = _mm256_add_ps(g0, g1), g0m1 = _mm256_sub_ps(g0, g1);
                const __m256 g2p3 = _mm256_add_ps(g2, g3), g2m3 = _mm256_sub_ps(g2, g3);
                _mm256_store_ps(gpp_t[rr+j]+vi, _mm256_add_ps(g0p1, g2p3));
                _mm256_store_ps(gpm_t[rr+j]+vi, _mm256_sub_ps(g0p1, g2p3));
                _mm256_store_ps(gmp_t[rr+j]+vi, _mm256_add_ps(g0m1, g2m3));
                _mm256_store_ps(gmm_t[rr+j]+vi, _mm256_sub_ps(g0m1, g2m3));
              }
            }
          }
          AccumTile32PackedAvx2(vb.wppT32.data(), kP,   24, gpp_t, c, Np_, bf_pp);
          AccumTile32PackedAvx2(vb.wpmT32.data(), kP,   24, gpm_t, c, Np_, bf_pm);
          AccumTile32PackedAvx2(vb.wmpT32.data(), 2*kP, 24, gmp_t, c, Np_, bf_mp);
          AccumTile32PackedAvx2(vb.wmmT32.data(), 2*kP, 24, gmm_t, c, Np_, bf_mm);
        }
      }
      for (; c + 24 <= Nw_; c += 24) {
        for (int r0 = 0; r0 < kM; r0 += 24) {
          alignas(32) float gpp_t[24][24], gpm_t[24][24], gmp_t[24][24], gmm_t[24][24];
          for (int rr = 0; rr < 24; rr += 4) {
            const int r = r0 + rr;
            alignas(32) float v0b[4][24], v1b[4][24], v2b[4][24], v3b[4][24];
            Tile4x3Avx2(Wpp, r, kP,   q_pp, c, Np_, v0b);
            Tile4x3Avx2(Wpm, r, kP,   q_pm, c, Np_, v1b);
            Tile4x3Avx2(Wmp, r, 2*kP, q_mp, c, Np_, v2b);
            Tile4x3Avx2(Wmm, r, 2*kP, q_mm, c, Np_, v3b);
            for (int j = 0; j < 4; ++j) {
              for (int vi = 0; vi < 24; vi += 8) {
                const __m256 v0 = _mm256_add_ps(_mm256_load_ps(v0b[j]+vi),
                    _mm256_fmadd_ps(_mm256_broadcast_ss(&fm_->on_bdiff[r+j]), _mm256_load_ps(is_emp_ + c + vi),
                                    _mm256_broadcast_ss(&fm_->on_bocc[r+j])));
                const __m256 v1 = _mm256_fmadd_ps(_mm256_broadcast_ss(&fm_->on_bsgn[r+j]), _mm256_load_ps(sgn_t_ + c + vi),
                                                  _mm256_load_ps(v1b[j]+vi));
                const __m256 v2 = _mm256_load_ps(v2b[j]+vi), v3 = _mm256_load_ps(v3b[j]+vi);
                const __m256 s01 = _mm256_add_ps(v0, v1), d01 = _mm256_sub_ps(v0, v1);
                const __m256 s23 = _mm256_add_ps(v2, v3), d23 = _mm256_sub_ps(v2, v3);
                const __m256 al4 = _mm256_broadcast_ss(&fm_->on_al4[r+j]);
                __m256 g0, g1, g2, g3;
                TanhPairScaledHorner256(_mm256_add_ps(s01, s23), _mm256_sub_ps(s01, s23), al4, g0, g1);
                TanhPairScaledHorner256(_mm256_add_ps(d01, d23), _mm256_sub_ps(d01, d23), al4, g2, g3);
                const __m256 g0p1 = _mm256_add_ps(g0, g1), g0m1 = _mm256_sub_ps(g0, g1);
                const __m256 g2p3 = _mm256_add_ps(g2, g3), g2m3 = _mm256_sub_ps(g2, g3);
                _mm256_store_ps(gpp_t[rr+j]+vi, _mm256_add_ps(g0p1, g2p3));
                _mm256_store_ps(gpm_t[rr+j]+vi, _mm256_sub_ps(g0p1, g2p3));
                _mm256_store_ps(gmp_t[rr+j]+vi, _mm256_add_ps(g0m1, g2m3));
                _mm256_store_ps(gmm_t[rr+j]+vi, _mm256_sub_ps(g0m1, g2m3));
              }
            }
          }
          auto bwd24 = [&](const float* WT, int out_n, const float gt[24][24], float* bf) {
            alignas(32) float tmpW[12 * 24];
            for (int o = 0; o < out_n; ++o) std::memcpy(tmpW + size_t(o)*24, WT + size_t(o)*kM + r0, sizeof(float)*24);
            AccumTile24Avx2(tmpW, out_n, 24, gt, c, Np_, bf);
          };
          bwd24(WppT, kP, gpp_t, bf_pp); bwd24(WpmT, kP, gpm_t, bf_pm);
          bwd24(WmpT, 2*kP, gmp_t, bf_mp); bwd24(WmmT, 2*kP, gmm_t, bf_mm);
        }
      }
      for (; c < Nw_; c += 8) {
        const __m256 ie = _mm256_load_ps(is_emp_ + c), sg = _mm256_load_ps(sgn_t_ + c);
        for (int r0 = 0; r0 < kM; r0 += 24) {
          alignas(32) float gpp_t[24][8], gpm_t[24][8], gmp_t[24][8], gmm_t[24][8];
          for (int rr = 0; rr < 24; ++rr) {
            const int r = r0 + rr;
            __m256 v0 = _mm256_fmadd_ps(_mm256_set1_ps(fm_->on_bdiff[r]), ie, _mm256_set1_ps(fm_->on_bocc[r]));
            __m256 v1 = _mm256_mul_ps(_mm256_set1_ps(fm_->on_bsgn[r]), sg);
            __m256 v2 = _mm256_setzero_ps(), v3 = v2;
            for (int k = 0; k < kP; ++k) {
              v0 = _mm256_fmadd_ps(_mm256_broadcast_ss(Wpp + size_t(r)*kP + k), _mm256_load_ps(q_pp + size_t(k)*Np_ + c), v0);
              v1 = _mm256_fmadd_ps(_mm256_broadcast_ss(Wpm + size_t(r)*kP + k), _mm256_load_ps(q_pm + size_t(k)*Np_ + c), v1);
            }
            for (int k = 0; k < 2*kP; ++k) {
              v2 = _mm256_fmadd_ps(_mm256_broadcast_ss(Wmp + size_t(r)*(2*kP) + k), _mm256_load_ps(q_mp + size_t(k)*Np_ + c), v2);
              v3 = _mm256_fmadd_ps(_mm256_broadcast_ss(Wmm + size_t(r)*(2*kP) + k), _mm256_load_ps(q_mm + size_t(k)*Np_ + c), v3);
            }
            const __m256 al4 = _mm256_set1_ps(fm_->on_al4[r]);
            const __m256 s01 = _mm256_add_ps(v0, v1), d01 = _mm256_sub_ps(v0, v1);
            const __m256 s23 = _mm256_add_ps(v2, v3), d23 = _mm256_sub_ps(v2, v3);
            __m256 g0, g1, g2, g3;
            TanhPairScaledHorner256(_mm256_add_ps(s01, s23), _mm256_sub_ps(s01, s23), al4, g0, g1);
            TanhPairScaledHorner256(_mm256_add_ps(d01, d23), _mm256_sub_ps(d01, d23), al4, g2, g3);
            const __m256 g0p1 = _mm256_add_ps(g0, g1), g0m1 = _mm256_sub_ps(g0, g1);
            const __m256 g2p3 = _mm256_add_ps(g2, g3), g2m3 = _mm256_sub_ps(g2, g3);
            _mm256_store_ps(gpp_t[rr], _mm256_add_ps(g0p1, g2p3));
            _mm256_store_ps(gpm_t[rr], _mm256_sub_ps(g0p1, g2p3));
            _mm256_store_ps(gmp_t[rr], _mm256_add_ps(g0m1, g2m3));
            _mm256_store_ps(gmm_t[rr], _mm256_sub_ps(g0m1, g2m3));
          }
          auto bwd8 = [&](const float* WT, int out_n, const float gt[24][8], float* bf) {
            alignas(32) float tmpW[12 * 24];
            for (int o = 0; o < out_n; ++o) std::memcpy(tmpW + size_t(o)*24, WT + size_t(o)*kM + r0, sizeof(float)*24);
            AccumTile8Avx2(tmpW, out_n, 24, gt, c, Np_, bf);
          };
          bwd8(WppT, kP, gpp_t, bf_pp); bwd8(WpmT, kP, gpm_t, bf_pm);
          bwd8(WmpT, 2*kP, gmp_t, bf_mp); bwd8(WmmT, 2*kP, gmm_t, bf_mm);
        }
      }
    };

    const float dt = fm_->dt;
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
      for (int k = 0; k < kP; ++k) {
        const int a = 2*k, b = 2*k + 1;
        const __m256 wa = _mm256_set1_ps(dt * fm_->om[a]), ga = _mm256_set1_ps(dt * fm_->gam[a]);
        float *sxa = S_soa_ + size_t(3*a + 0)*Np_, *sya = sxa + Np_, *sza = sya + Np_;
        float *sxb = S_soa_ + size_t(3*b + 0)*Np_, *syb = sxb + Np_, *szb = syb + Np_;
        const float *rpp = bf_pp + size_t(k)*Np_, *rpm = bf_pm + size_t(k)*Np_;
        const float *rmp0 = bf_mp + size_t(2*k + 0)*Np_, *rmp1 = rmp0 + Np_;
        const float *rmm0 = bf_mm + size_t(2*k + 0)*Np_, *rmm1 = rmm0 + Np_;
        float *dpp = q_pp + size_t(k)*Np_, *dpm = q_pm + size_t(k)*Np_;
        float *dmp0 = q_mp + size_t(2*k + 0)*Np_, *dmp1 = dmp0 + Np_;
        float *dmm0 = q_mm + size_t(2*k + 0)*Np_, *dmm1 = dmm0 + Np_;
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
          cayley_spin(_mm256_load_ps(sxa+v), _mm256_load_ps(sya+v), _mm256_load_ps(sza+v), bxa, bya, bza, wa, ga, nxa, nya, nza);
          cayley_spin(_mm256_load_ps(sxb+v), _mm256_load_ps(syb+v), _mm256_load_ps(szb+v), bxb, byb, bzb, wa, ga, nxb, nyb, nzb);
          _mm256_store_ps(sxa+v, nxa); _mm256_store_ps(sya+v, nya); _mm256_store_ps(sza+v, nza);
          _mm256_store_ps(sxb+v, nxb); _mm256_store_ps(syb+v, nyb); _mm256_store_ps(szb+v, nzb);
          _mm256_store_ps(dpp +v, _mm256_mul_ps(invs2, _mm256_sub_ps(nza, nzb)));
          _mm256_store_ps(dpm +v, _mm256_mul_ps(invs2, _mm256_add_ps(nza, nzb)));
          _mm256_store_ps(dmp0+v, _mm256_mul_ps(invs2, _mm256_add_ps(nxa, nyb)));
          _mm256_store_ps(dmm0+v, _mm256_mul_ps(invs2, _mm256_sub_ps(nxa, nyb)));
          _mm256_store_ps(dmp1+v, _mm256_mul_ps(invs2, _mm256_add_ps(nya, nxb)));
          _mm256_store_ps(dmm1+v, _mm256_mul_ps(invs2, _mm256_sub_ps(nya, nxb)));
        }
        for (int sq = N_; sq < Nw_; ++sq) dpp[sq] = dpm[sq] = dmp0[sq] = dmp1[sq] = dmm0[sq] = dmm1[sq] = 0.0f;
        scatter_q_to_pad(dpp,  q_pad_ + size_t(0*kP + k)*PadN_);
        scatter_q_to_pad(dpm,  q_pad_ + size_t(1*kP + k)*PadN_);
        scatter_q_to_pad(dmp0, q_pad_ + size_t(2*kP + 2*k + 0)*PadN_);
        scatter_q_to_pad(dmp1, q_pad_ + size_t(2*kP + 2*k + 1)*PadN_);
        scatter_q_to_pad(dmm0, q_pad_ + size_t(4*kP + 2*k + 0)*PadN_);
        scatter_q_to_pad(dmm1, q_pad_ + size_t(4*kP + 2*k + 1)*PadN_);
      }
    }
    field_irrep();
    if (out_state) {
      for (int d = 0; d < kD; ++d) std::memcpy(out_state + size_t(d)*N_, S_soa_ + size_t(d)*Np_, sizeof(float)*size_t(N_));
    }
  }

  // ---- Stage 1 -> 2 Stem (8-wide AVX2) ----
  void ComputeStemIrrep() noexcept {
    const __m256 invs2 = _mm256_set1_ps(kInvSqrt2), v2 = _mm256_set1_ps(2.0f);
    const float *q_pp = x_ir_pp_, *q_pm = x_ir_pm_, *q_mp = x_ir_mp_, *q_mm = x_ir_mm_;
    const float *bf_pp = bf_q_, *bf_pm = bf_q_ + size_t(kP)*Np_;
    const float *bf_mp = bf_q_ + size_t(2*kP)*Np_, *bf_mm = bf_q_ + size_t(4*kP)*Np_;

    for (int k = 0; k < kP; ++k) {
      const int a = 2*k, b = 2*k + 1;
      const float *sxa = S_soa_ + size_t(3*a+0)*Np_, *sya = sxa+Np_, *sza = sya+Np_;
      const float *sxb = S_soa_ + size_t(3*b+0)*Np_, *syb = sxb+Np_, *szb = syb+Np_;
      const float *rqpp = q_pp + size_t(k)*Np_, *rqpm = q_pm + size_t(k)*Np_;
      const float *rqmp0 = q_mp + size_t(2*k)*Np_, *rqmp1 = rqmp0+Np_;
      const float *rqmm0 = q_mm + size_t(2*k)*Np_, *rqmm1 = rqmm0+Np_;
      const float *rbpp = bf_pp + size_t(k)*Np_, *rbpm = bf_pm + size_t(k)*Np_;
      const float *rbmp0 = bf_mp + size_t(2*k)*Np_, *rbmp1 = rbmp0+Np_;
      const float *rbmm0 = bf_mm + size_t(2*k)*Np_, *rbmm1 = rbmm0+Np_;

      float *fp0 = fpp_+size_t(0*kP+k)*Np_, *fp1 = fpp_+size_t(1*kP+k)*Np_, *fp2 = fpp_+size_t(2*kP+k)*Np_;
      float *fp3 = fpp_+size_t(3*kP+k)*Np_, *fp4 = fpp_+size_t(4*kP+k)*Np_, *fp5 = fpp_+size_t(5*kP+k)*Np_;
      float *fm0 = fpm_+size_t(0*kP+k)*Np_, *fm1 = fpm_+size_t(1*kP+k)*Np_, *fm2 = fpm_+size_t(2*kP+k)*Np_;
      float *fm3 = fpm_+size_t(3*kP+k)*Np_, *fm4 = fpm_+size_t(4*kP+k)*Np_, *fm5 = fpm_+size_t(5*kP+k)*Np_;
      float *mp0 = fmp_+size_t(0*kP+k)*Np_, *mp1 = fmp_+size_t(1*kP+k)*Np_, *mp2 = fmp_+size_t(2*kP+k)*Np_;
      float *mp3 = fmp_+size_t(3*kP+k)*Np_, *mp4 = fmp_+size_t(4*kP+k)*Np_, *mp5 = fmp_+size_t(5*kP+k)*Np_;
      float *mm0 = fmm_+size_t(0*kP+k)*Np_, *mm1 = fmm_+size_t(1*kP+k)*Np_, *mm2 = fmm_+size_t(2*kP+k)*Np_;
      float *mm3 = fmm_+size_t(3*kP+k)*Np_, *mm4 = fmm_+size_t(4*kP+k)*Np_, *mm5 = fmm_+size_t(5*kP+k)*Np_;

      for (int v = 0; v < Nw_; v += 8) {
        const __m256 vbpp = _mm256_load_ps(rbpp+v), vbpm = _mm256_load_ps(rbpm+v);
        const __m256 vbmp0 = _mm256_load_ps(rbmp0+v), vbmp1 = _mm256_load_ps(rbmp1+v);
        const __m256 vbmm0 = _mm256_load_ps(rbmm0+v), vbmm1 = _mm256_load_ps(rbmm1+v);
        _mm256_store_ps(fp0+v, _mm256_load_ps(rqpp+v)); _mm256_store_ps(fp1+v, vbpp);
        _mm256_store_ps(fm0+v, _mm256_load_ps(rqpm+v)); _mm256_store_ps(fm1+v, vbpm);
        _mm256_store_ps(mp0+v, _mm256_load_ps(rqmp0+v)); _mm256_store_ps(mp1+v, _mm256_load_ps(rqmp1+v));
        _mm256_store_ps(mp2+v, vbmp0); _mm256_store_ps(mp3+v, vbmp1);
        _mm256_store_ps(mm0+v, _mm256_load_ps(rqmm0+v)); _mm256_store_ps(mm1+v, _mm256_load_ps(rqmm1+v));
        _mm256_store_ps(mm2+v, vbmm0); _mm256_store_ps(mm3+v, vbmm1);

        const __m256 sax = _mm256_load_ps(sxa+v), say = _mm256_load_ps(sya+v), saz = _mm256_load_ps(sza+v);
        const __m256 sbx = _mm256_load_ps(sxb+v), sby = _mm256_load_ps(syb+v), sbz = _mm256_load_ps(szb+v);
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

        _mm256_store_ps(fp2+v, _mm256_mul_ps(invs2, _mm256_add_ps(sba, sbb)));
        _mm256_store_ps(fp3+v, _mm256_mul_ps(invs2, _mm256_sub_ps(q1a, q1b)));
        _mm256_store_ps(fp4+v, _mm256_mul_ps(invs2, _mm256_add_ps(q2a, q2b)));
        _mm256_store_ps(fp5+v, _mm256_mul_ps(invs2, _mm256_add_ps(tn2a, tn2b)));
        _mm256_store_ps(fm2+v, _mm256_mul_ps(invs2, _mm256_sub_ps(sba, sbb)));
        _mm256_store_ps(fm3+v, _mm256_mul_ps(invs2, _mm256_add_ps(q1a, q1b)));
        _mm256_store_ps(fm4+v, _mm256_mul_ps(invs2, _mm256_sub_ps(q2a, q2b)));
        _mm256_store_ps(fm5+v, _mm256_mul_ps(invs2, _mm256_sub_ps(tn2a, tn2b)));
        _mm256_store_ps(mp4+v, _mm256_mul_ps(invs2, _mm256_add_ps(tqax, tqby)));
        _mm256_store_ps(mp5+v, _mm256_mul_ps(invs2, _mm256_add_ps(tqay, tqbx)));
        _mm256_store_ps(mm4+v, _mm256_mul_ps(invs2, _mm256_sub_ps(tqax, tqby)));
        _mm256_store_ps(mm5+v, _mm256_mul_ps(invs2, _mm256_sub_ps(tqay, tqbx)));
      }
    }
    const __m256 v1 = _mm256_set1_ps(1.0f);
    float *focc = fpp_ + size_t(6*kP + 0)*Np_, *femp = fpp_ + size_t(6*kP + 1)*Np_;
    float *fsgn = fpm_ + size_t(6*kP + 0)*Np_;
    for (int v = 0; v < Nw_; v += 8) {
      const __m256 ie = _mm256_load_ps(is_emp_ + v);
      _mm256_store_ps(focc + v, _mm256_sub_ps(v1, ie));
      _mm256_store_ps(femp + v, ie);
      _mm256_store_ps(fsgn + v, _mm256_load_ps(sgn_t_ + v));
    }
    for (int sq = N_; sq < Nw_; ++sq) focc[sq] = 0.0f;

    GemmPackedAvx2<false, true,  false>(fm_->st_Wpp32.data(), fm_->st_Wpp.data(), kDeH, kFpp, fpp_, Nw_, Np_, u_, fm_->st_bpp.data());
    GemmPackedAvx2<false, false, false>(fm_->st_Wpm32.data(), fm_->st_Wpm.data(), kDeH, kFpm, fpm_, Nw_, Np_, u_ + size_t(kDeH)*Np_);
    GemmPackedAvx2<false, false, false>(fm_->st_Wmp32.data(), fm_->st_Wmp.data(), kDoH, kFmp, fmp_, Nw_, Np_, u_ + size_t(kDe)*Np_);
    GemmPackedAvx2<false, false, false>(fm_->st_Wmm32.data(), fm_->st_Wmm.data(), kDoH, kFmm, fmm_, Nw_, Np_, u_ + size_t(kDe+kDoH)*Np_);
  }

  // ---- Stage 2A -> 2B u_stem Direct Skip Anchor Blend (1 FMA per vector!) ----
  inline void BlendAnchor2B(const float* __restrict xa, const float* __restrict u, float* __restrict dst) noexcept {
    const float* omb = fm_->skip_one_m_beta.data();
    const float* bsc = fm_->skip_beta_scale.data();
    for (int c = 0; c < kDtot; ++c) {
      const __m256 v1 = _mm256_set1_ps(omb[c]), v2 = _mm256_set1_ps(bsc[c]);
      const float *pa = xa + size_t(c)*Np_, *pu = u + size_t(c)*Np_;
      float* pd = dst + size_t(c)*Np_;
      int v = 0;
      for (; v + 32 <= Nw_; v += 32) {
        _mm256_store_ps(pd+v+0,  _mm256_fmadd_ps(v2, _mm256_load_ps(pu+v+0),  _mm256_mul_ps(v1, _mm256_load_ps(pa+v+0))));
        _mm256_store_ps(pd+v+8,  _mm256_fmadd_ps(v2, _mm256_load_ps(pu+v+8),  _mm256_mul_ps(v1, _mm256_load_ps(pa+v+8))));
        _mm256_store_ps(pd+v+16, _mm256_fmadd_ps(v2, _mm256_load_ps(pu+v+16), _mm256_mul_ps(v1, _mm256_load_ps(pa+v+16))));
        _mm256_store_ps(pd+v+24, _mm256_fmadd_ps(v2, _mm256_load_ps(pu+v+24), _mm256_mul_ps(v1, _mm256_load_ps(pa+v+24))));
      }
      for (; v < Nw_; v += 8)
        _mm256_store_ps(pd+v, _mm256_fmadd_ps(v2, _mm256_load_ps(pu+v), _mm256_mul_ps(v1, _mm256_load_ps(pa+v))));
    }
  }

  void RunCatcherCascade(bool is_warm, int kc_a, int kc_b) noexcept {
    if (!is_warm) {
      std::memcpy(xs_, u_, sizeof(float) * size_t(kDtot) * Np_);
      for (int t = 0; t < kc_a; ++t) CatcherTickAvx2(fm_->stages[0], xs_, u_);
      BlendAnchor2B(xs_, u_, anc_);
      std::memcpy(X_, anc_, sizeof(float) * size_t(kDtot) * Np_);
      for (int t = 0; t < kc_b; ++t) CatcherTickAvx2(fm_->stages[1], X_, anc_);
    } else {
      if (kc_a > 0) { for (int t = 0; t < kc_a; ++t) CatcherTickAvx2(fm_->stages[0], xs_, u_); }
      else { std::memcpy(xs_, u_, sizeof(float) * size_t(kDtot) * Np_); }
      BlendAnchor2B(xs_, u_, anc_);
      for (int t = 0; t < kc_b; ++t) CatcherTickAvx2(fm_->stages[1], X_, anc_);
    }
  }

  void CatcherTickAvx2(const FastS8Model::FastStageData& st, float* Xc, const float* anchor) noexcept {
    CatcherLocalAvx2(st, Xc, anchor);
    CatcherAttnAvx2(st, Xc);
    CatcherMlpAvx2(st, Xc);
  }

  // ---- RMSNorm helpers ----
  inline void TetherRmsAllAvx2(float* __restrict X, const float* __restrict u,
                               const float* __restrict alpha, const float* __restrict g,
                               float* __restrict dst) noexcept {
    const __m256 invD = _mm256_set1_ps(1.0f / float(kDtot));
    const __m256 eps = _mm256_set1_ps(1e-6f), half = _mm256_set1_ps(0.5f), three = _mm256_set1_ps(3.0f);
    std::memset(inv_rms_, 0, sizeof(float) * size_t(Nw_));
    for (int c = 0; c < kDtot; ++c) {
      const float al = alpha[c];
      const __m256 val = _mm256_set1_ps(al), vom = _mm256_set1_ps(1.0f - al);
      float* xc = X + size_t(c)*Np_;
      const float* uc = u + size_t(c)*Np_;
      int v = 0;
      for (; v + 32 <= Nw_; v += 32) {
        const __m256 x0 = _mm256_fmadd_ps(val, _mm256_load_ps(uc+v+0),  _mm256_mul_ps(vom, _mm256_load_ps(xc+v+0)));
        const __m256 x1 = _mm256_fmadd_ps(val, _mm256_load_ps(uc+v+8),  _mm256_mul_ps(vom, _mm256_load_ps(xc+v+8)));
        const __m256 x2 = _mm256_fmadd_ps(val, _mm256_load_ps(uc+v+16), _mm256_mul_ps(vom, _mm256_load_ps(xc+v+16)));
        const __m256 x3 = _mm256_fmadd_ps(val, _mm256_load_ps(uc+v+24), _mm256_mul_ps(vom, _mm256_load_ps(xc+v+24)));
        _mm256_store_ps(xc+v+0, x0); _mm256_store_ps(xc+v+8, x1); _mm256_store_ps(xc+v+16, x2); _mm256_store_ps(xc+v+24, x3);
        _mm256_store_ps(inv_rms_+v+0,  _mm256_fmadd_ps(x0, x0, _mm256_load_ps(inv_rms_+v+0)));
        _mm256_store_ps(inv_rms_+v+8,  _mm256_fmadd_ps(x1, x1, _mm256_load_ps(inv_rms_+v+8)));
        _mm256_store_ps(inv_rms_+v+16, _mm256_fmadd_ps(x2, x2, _mm256_load_ps(inv_rms_+v+16)));
        _mm256_store_ps(inv_rms_+v+24, _mm256_fmadd_ps(x3, x3, _mm256_load_ps(inv_rms_+v+24)));
      }
      for (; v < Nw_; v += 8) {
        const __m256 x0 = _mm256_fmadd_ps(val, _mm256_load_ps(uc+v), _mm256_mul_ps(vom, _mm256_load_ps(xc+v)));
        _mm256_store_ps(xc+v, x0);
        _mm256_store_ps(inv_rms_+v, _mm256_fmadd_ps(x0, x0, _mm256_load_ps(inv_rms_+v)));
      }
    }
    for (int v = 0; v < Nw_; v += 8) {
      const __m256 x = _mm256_fmadd_ps(_mm256_load_ps(inv_rms_+v), invD, eps);
      __m256 r = _mm256_rsqrt_ps(x);
      r = _mm256_mul_ps(_mm256_mul_ps(half, r), _mm256_fnmadd_ps(_mm256_mul_ps(x, r), r, three));
      _mm256_store_ps(inv_rms_+v, r);
    }
    for (int c = 0; c < kDtot; ++c) {
      const __m256 gc = _mm256_set1_ps(g[c]);
      const float* xc = X + size_t(c)*Np_;
      float* dc = dst + size_t(c)*Np_;
      int v = 0;
      for (; v + 32 <= Nw_; v += 32) {
        _mm256_store_ps(dc+v+0,  _mm256_mul_ps(_mm256_load_ps(xc+v+0),  _mm256_mul_ps(_mm256_load_ps(inv_rms_+v+0),  gc)));
        _mm256_store_ps(dc+v+8,  _mm256_mul_ps(_mm256_load_ps(xc+v+8),  _mm256_mul_ps(_mm256_load_ps(inv_rms_+v+8),  gc)));
        _mm256_store_ps(dc+v+16, _mm256_mul_ps(_mm256_load_ps(xc+v+16), _mm256_mul_ps(_mm256_load_ps(inv_rms_+v+16), gc)));
        _mm256_store_ps(dc+v+24, _mm256_mul_ps(_mm256_load_ps(xc+v+24), _mm256_mul_ps(_mm256_load_ps(inv_rms_+v+24), gc)));
      }
      for (; v < Nw_; v += 8)
        _mm256_store_ps(dc+v, _mm256_mul_ps(_mm256_load_ps(xc+v), _mm256_mul_ps(_mm256_load_ps(inv_rms_+v), gc)));
    }
  }

  inline void RmsEvenAvx2(const float* __restrict src, const float* __restrict g_e, float* __restrict dst) noexcept {
    const __m256 invD = _mm256_set1_ps(1.0f / float(kDtot));
    const __m256 eps = _mm256_set1_ps(1e-6f), half = _mm256_set1_ps(0.5f), three = _mm256_set1_ps(3.0f);
    std::memset(inv_rms_, 0, sizeof(float) * size_t(Nw_));
    for (int c = 0; c < kDtot; ++c) {
      const float* sc = src + size_t(c)*Np_;
      int v = 0;
      for (; v + 32 <= Nw_; v += 32) {
        const __m256 a0 = _mm256_load_ps(sc+v+0), a1 = _mm256_load_ps(sc+v+8);
        const __m256 a2 = _mm256_load_ps(sc+v+16), a3 = _mm256_load_ps(sc+v+24);
        _mm256_store_ps(inv_rms_+v+0,  _mm256_fmadd_ps(a0, a0, _mm256_load_ps(inv_rms_+v+0)));
        _mm256_store_ps(inv_rms_+v+8,  _mm256_fmadd_ps(a1, a1, _mm256_load_ps(inv_rms_+v+8)));
        _mm256_store_ps(inv_rms_+v+16, _mm256_fmadd_ps(a2, a2, _mm256_load_ps(inv_rms_+v+16)));
        _mm256_store_ps(inv_rms_+v+24, _mm256_fmadd_ps(a3, a3, _mm256_load_ps(inv_rms_+v+24)));
      }
      for (; v < Nw_; v += 8) {
        const __m256 a = _mm256_load_ps(sc+v);
        _mm256_store_ps(inv_rms_+v, _mm256_fmadd_ps(a, a, _mm256_load_ps(inv_rms_+v)));
      }
    }
    for (int v = 0; v < Nw_; v += 8) {
      const __m256 x = _mm256_fmadd_ps(_mm256_load_ps(inv_rms_+v), invD, eps);
      __m256 r = _mm256_rsqrt_ps(x);
      r = _mm256_mul_ps(_mm256_mul_ps(half, r), _mm256_fnmadd_ps(_mm256_mul_ps(x, r), r, three));
      _mm256_store_ps(inv_rms_+v, r);
    }
    for (int c = 0; c < kDe; ++c) {
      const __m256 gc = _mm256_set1_ps(g_e[c]);
      const float* sc = src + size_t(c)*Np_;
      float* dc = dst + size_t(c)*Np_;
      int v = 0;
      for (; v + 32 <= Nw_; v += 32) {
        _mm256_store_ps(dc+v+0,  _mm256_mul_ps(_mm256_load_ps(sc+v+0),  _mm256_mul_ps(_mm256_load_ps(inv_rms_+v+0),  gc)));
        _mm256_store_ps(dc+v+8,  _mm256_mul_ps(_mm256_load_ps(sc+v+8),  _mm256_mul_ps(_mm256_load_ps(inv_rms_+v+8),  gc)));
        _mm256_store_ps(dc+v+16, _mm256_mul_ps(_mm256_load_ps(sc+v+16), _mm256_mul_ps(_mm256_load_ps(inv_rms_+v+16), gc)));
        _mm256_store_ps(dc+v+24, _mm256_mul_ps(_mm256_load_ps(sc+v+24), _mm256_mul_ps(_mm256_load_ps(inv_rms_+v+24), gc)));
      }
      for (; v < Nw_; v += 8)
        _mm256_store_ps(dc+v, _mm256_mul_ps(_mm256_load_ps(sc+v), _mm256_mul_ps(_mm256_load_ps(inv_rms_+v), gc)));
    }
  }

  inline void RmsAllWithStatsAvx2(const float* __restrict src, const float* __restrict g,
                                  float* __restrict dst, float* __restrict mean_out,
                                  float* __restrict rms_out) noexcept {
    const __m256 invD = _mm256_set1_ps(1.0f / float(kDtot));
    const __m256 eps = _mm256_set1_ps(1e-6f), half = _mm256_set1_ps(0.5f), three = _mm256_set1_ps(3.0f);
    const __m256 tmask = _mm256_load_ps(tail_mask_);
    const float invN = 1.0f / float(N_);
    std::memset(inv_rms_, 0, sizeof(float) * size_t(Nw_));
    for (int c = 0; c < kDtot; ++c) {
      const float* sc = src + size_t(c)*Np_;
      int v = 0;
      for (; v + 32 <= Nw_; v += 32) {
        const __m256 a0 = _mm256_load_ps(sc+v+0), a1 = _mm256_load_ps(sc+v+8);
        const __m256 a2 = _mm256_load_ps(sc+v+16), a3 = _mm256_load_ps(sc+v+24);
        _mm256_store_ps(inv_rms_+v+0,  _mm256_fmadd_ps(a0, a0, _mm256_load_ps(inv_rms_+v+0)));
        _mm256_store_ps(inv_rms_+v+8,  _mm256_fmadd_ps(a1, a1, _mm256_load_ps(inv_rms_+v+8)));
        _mm256_store_ps(inv_rms_+v+16, _mm256_fmadd_ps(a2, a2, _mm256_load_ps(inv_rms_+v+16)));
        _mm256_store_ps(inv_rms_+v+24, _mm256_fmadd_ps(a3, a3, _mm256_load_ps(inv_rms_+v+24)));
      }
      for (; v < Nw_; v += 8) {
        const __m256 a = _mm256_load_ps(sc+v);
        _mm256_store_ps(inv_rms_+v, _mm256_fmadd_ps(a, a, _mm256_load_ps(inv_rms_+v)));
      }
    }
    for (int v = 0; v < Nw_; v += 8) {
      const __m256 x = _mm256_fmadd_ps(_mm256_load_ps(inv_rms_+v), invD, eps);
      __m256 r = _mm256_rsqrt_ps(x);
      r = _mm256_mul_ps(_mm256_mul_ps(half, r), _mm256_fnmadd_ps(_mm256_mul_ps(x, r), r, three));
      _mm256_store_ps(inv_rms_+v, r);
    }
    const int last_v = Nw_ - 8;
    for (int c = 0; c < kDtot; ++c) {
      const __m256 gc = _mm256_set1_ps(g[c]);
      const float* sc = src + size_t(c)*Np_;
      float* dc = dst + size_t(c)*Np_;
      __m256 sm0 = _mm256_setzero_ps(), sm1 = sm0, s20 = sm0, s21 = sm0;
      int v = 0;
      for (; v + 16 <= last_v; v += 16) {
        const __m256 y0 = _mm256_mul_ps(_mm256_mul_ps(_mm256_load_ps(sc+v),   _mm256_load_ps(inv_rms_+v)),   gc);
        const __m256 y1 = _mm256_mul_ps(_mm256_mul_ps(_mm256_load_ps(sc+v+8), _mm256_load_ps(inv_rms_+v+8)), gc);
        _mm256_store_ps(dc+v, y0); _mm256_store_ps(dc+v+8, y1);
        sm0 = _mm256_add_ps(sm0, y0); sm1 = _mm256_add_ps(sm1, y1);
        s20 = _mm256_fmadd_ps(y0, y0, s20); s21 = _mm256_fmadd_ps(y1, y1, s21);
      }
      for (; v < last_v; v += 8) {
        const __m256 y = _mm256_mul_ps(_mm256_mul_ps(_mm256_load_ps(sc+v), _mm256_load_ps(inv_rms_+v)), gc);
        _mm256_store_ps(dc+v, y);
        sm0 = _mm256_add_ps(sm0, y); s20 = _mm256_fmadd_ps(y, y, s20);
      }
      {
        const __m256 y = _mm256_mul_ps(_mm256_mul_ps(_mm256_mul_ps(_mm256_load_ps(sc+last_v), _mm256_load_ps(inv_rms_+last_v)), gc), tmask);
        _mm256_store_ps(dc+last_v, y);
        sm0 = _mm256_add_ps(sm0, y); s20 = _mm256_fmadd_ps(y, y, s20);
      }
      mean_out[c] = HSum256(_mm256_add_ps(sm0, sm1)) * invN;
      rms_out[c]  = std::sqrt(HSum256(_mm256_add_ps(s20, s21)) * invN + 1e-6f);
    }
  }

  // ---- Stage 2A/2B Local: Out-of-line 19-Tap d_hex <= 2 Stencil (0 YMM spills, 4x smaller I-cache!) ----
  __attribute__((noinline))
  void RunLocalStencilGroup(const float* __restrict src, int nch,
                            const float* __restrict dw, const float* __restrict dw2,
                            const float* __restrict drmp, const float* __restrict drmm,
                            float* __restrict dst_s, float* __restrict dst_mp, float* __restrict dst_mm) noexcept {
    const int R = fm_->R, C = fm_->C, PC = fm_->PC;
    const int d0 = fm_->disp_off[0], d1 = fm_->disp_off[1], d2 = fm_->disp_off[2];
    const int d3 = fm_->disp_off[3], d4 = fm_->disp_off[4], d5 = fm_->disp_off[5];
    const int r2_0 = fm_->r2_off[0], r2_1 = fm_->r2_off[1], r2_2 = fm_->r2_off[2];

    for (int ch0 = 0; ch0 < nch; ch0 += 4) {
      const int nb = std::min(4, nch - ch0);
      for (int b = 0; b < nb; ++b) {
        const float* xc = src + size_t(ch0 + b)*Np_;
        float* dp = pad_loc_ + size_t(b)*PadN_;
        if (C == 11) {
          for (int r = 0; r < R; ++r) {
            float* dr = dp + (r + 2)*PC + 2;
            const float* sr = xc + r*11;
            _mm256_storeu_ps(dr, _mm256_loadu_ps(sr));
            dr[8] = sr[8]; dr[9] = sr[9]; dr[10] = sr[10];
          }
        } else if (C == 9) {
          for (int r = 0; r < R; ++r) {
            float* dr = dp + (r + 2)*PC + 2;
            const float* sr = xc + r*9;
            _mm256_storeu_ps(dr, _mm256_loadu_ps(sr));
            dr[8] = sr[8];
          }
        } else {
          for (int r = 0; r < R; ++r) std::memcpy(dp + (r + 2)*PC + 2, xc + r*C, sizeof(float)*size_t(C));
        }
      }
      for (int b = 0; b < nb; ++b) {
        const int ch = ch0 + b;
        const float* dp = pad_loc_ + size_t(b)*PadN_;
        const float *kd = dw + size_t(ch)*5, *kd2 = dw2 + size_t(ch)*2;
        const float *kmp = drmp + size_t(ch)*3, *kmm = drmm + size_t(ch)*3;
        float *ys = dst_s + size_t(ch)*Np_, *ymp = dst_mp + size_t(ch)*Np_, *ymm = dst_mm + size_t(ch)*Np_;
        auto eval8_r1 = [&](const float* base, int dst_off) {
          __m256 rs = _mm256_mul_ps(_mm256_broadcast_ss(kd + 0), _mm256_loadu_ps(base));
          __m256 rmp, rmm;
          {
            const __m256 a0 = _mm256_loadu_ps(base + d0), b0 = _mm256_loadu_ps(base - d0);
            const __m256 S0 = _mm256_add_ps(a0, b0), D0 = _mm256_sub_ps(a0, b0);
            const __m256 a1 = _mm256_loadu_ps(base + d1), b1 = _mm256_loadu_ps(base - d1);
            const __m256 S1 = _mm256_add_ps(a1, b1), D1 = _mm256_sub_ps(a1, b1);
            rs  = _mm256_fmadd_ps(_mm256_broadcast_ss(kd + 1), _mm256_add_ps(S0, S1), rs);
            rmp = _mm256_mul_ps(_mm256_broadcast_ss(kmp + 0), _mm256_add_ps(D0, D1));
            rmm = _mm256_mul_ps(_mm256_broadcast_ss(kmm + 0), _mm256_sub_ps(D0, D1));
          }
          {
            const __m256 a2 = _mm256_loadu_ps(base + d2), b2 = _mm256_loadu_ps(base - d2);
            rs  = _mm256_fmadd_ps(_mm256_broadcast_ss(kd + 2), _mm256_add_ps(a2, b2), rs);
            rmm = _mm256_fmadd_ps(_mm256_broadcast_ss(kmm + 1), _mm256_sub_ps(a2, b2), rmm);
          }
          {
            const __m256 a3 = _mm256_loadu_ps(base + d3), b3 = _mm256_loadu_ps(base - d3);
            rs  = _mm256_fmadd_ps(_mm256_broadcast_ss(kd + 3), _mm256_add_ps(a3, b3), rs);
            rmp = _mm256_fmadd_ps(_mm256_broadcast_ss(kmp + 1), _mm256_sub_ps(a3, b3), rmp);
          }
          {
            const __m256 a4 = _mm256_loadu_ps(base + d4), b4 = _mm256_loadu_ps(base - d4);
            const __m256 S4 = _mm256_add_ps(a4, b4), D4 = _mm256_sub_ps(a4, b4);
            const __m256 a5 = _mm256_loadu_ps(base + d5), b5 = _mm256_loadu_ps(base - d5);
            rs  = _mm256_fmadd_ps(_mm256_broadcast_ss(kd + 4), _mm256_add_ps(S4, _mm256_add_ps(a5, b5)), rs);
            _mm256_storeu_ps(ys + dst_off, rs);
            const __m256 D5 = _mm256_sub_ps(a5, b5);
            rmp = _mm256_fmadd_ps(_mm256_broadcast_ss(kmp + 2), _mm256_sub_ps(D4, D5), rmp);
            _mm256_storeu_ps(ymp + dst_off, rmp);
            rmm = _mm256_fmadd_ps(_mm256_broadcast_ss(kmm + 2), _mm256_add_ps(D4, D5), rmm);
            _mm256_storeu_ps(ymm + dst_off, rmm);
          }
        };
        if (C == 11) {
          for (int r = 0; r < R; ++r) {
            const float* base = dp + (r + 2)*PC + 2;
            const int d_row = r * 11;
            eval8_r1(base, d_row);
            const float* b8 = base + 8;
            __m128 rs = _mm_mul_ps(_mm_broadcast_ss(kd + 0), _mm_loadu_ps(b8));
            const __m128 a0 = _mm_loadu_ps(b8 + d0), b0 = _mm_loadu_ps(b8 - d0);
            const __m128 a1 = _mm_loadu_ps(b8 + d1), b1 = _mm_loadu_ps(b8 - d1);
            const __m128 S0 = _mm_add_ps(a0, b0), S1 = _mm_add_ps(a1, b1);
            const __m128 D0 = _mm_sub_ps(a0, b0), D1 = _mm_sub_ps(a1, b1);
            rs = _mm_fmadd_ps(_mm_broadcast_ss(kd + 1), _mm_add_ps(S0, S1), rs);
            __m128 rmp = _mm_mul_ps(_mm_broadcast_ss(kmp + 0), _mm_add_ps(D0, D1));
            __m128 rmm = _mm_mul_ps(_mm_broadcast_ss(kmm + 0), _mm_sub_ps(D0, D1));
            const __m128 a2 = _mm_loadu_ps(b8 + d2), b2 = _mm_loadu_ps(b8 - d2);
            rs  = _mm_fmadd_ps(_mm_broadcast_ss(kd + 2), _mm_add_ps(a2, b2), rs);
            rmm = _mm_fmadd_ps(_mm_broadcast_ss(kmm + 1), _mm_sub_ps(a2, b2), rmm);
            const __m128 a3 = _mm_loadu_ps(b8 + d3), b3 = _mm_loadu_ps(b8 - d3);
            rs  = _mm_fmadd_ps(_mm_broadcast_ss(kd + 3), _mm_add_ps(a3, b3), rs);
            rmp = _mm_fmadd_ps(_mm_broadcast_ss(kmp + 1), _mm_sub_ps(a3, b3), rmp);
            const __m128 a4 = _mm_loadu_ps(b8 + d4), b4 = _mm_loadu_ps(b8 - d4);
            const __m128 a5 = _mm_loadu_ps(b8 + d5), b5 = _mm_loadu_ps(b8 - d5);
            const __m128 S4 = _mm_add_ps(a4, b4), S5 = _mm_add_ps(a5, b5);
            const __m128 D4 = _mm_sub_ps(a4, b4), D5 = _mm_sub_ps(a5, b5);
            rs  = _mm_fmadd_ps(_mm_broadcast_ss(kd + 4), _mm_add_ps(S4, S5), rs);
            rmp = _mm_fmadd_ps(_mm_broadcast_ss(kmp + 2), _mm_sub_ps(D4, D5), rmp);
            rmm = _mm_fmadd_ps(_mm_broadcast_ss(kmm + 2), _mm_add_ps(D4, D5), rmm);
            _mm_storeu_ps(ys + d_row + 8, rs);
            _mm_storeu_ps(ymp + d_row + 8, rmp);
            _mm_storeu_ps(ymm + d_row + 8, rmm);
          }
          // Pass 2: collinear r=2 dw2 over L1d-hot dp; scalar cols 8..10 so row r+1 col 0 is never overwritten!
          const __m256 w20 = _mm256_broadcast_ss(kd2 + 0), w21 = _mm256_broadcast_ss(kd2 + 1);
          const float sw20 = kd2[0], sw21 = kd2[1];
          for (int r = 0; r < R; ++r) {
            const float* base = dp + (r + 2)*PC + 2;
            const int d_row = r * 11;
            __m256 rs = _mm256_loadu_ps(ys + d_row);
            const __m256 s20 = _mm256_add_ps(_mm256_loadu_ps(base + r2_0), _mm256_loadu_ps(base - r2_0));
            const __m256 s21 = _mm256_add_ps(_mm256_loadu_ps(base + r2_1), _mm256_loadu_ps(base - r2_1));
            const __m256 s22 = _mm256_add_ps(_mm256_loadu_ps(base + r2_2), _mm256_loadu_ps(base - r2_2));
            rs = _mm256_fmadd_ps(w20, _mm256_add_ps(s20, s21), rs);
            rs = _mm256_fmadd_ps(w21, s22, rs);
            _mm256_storeu_ps(ys + d_row, rs);
            for (int q = 8; q < 11; ++q) {
              const float* p = base + q;
              ys[d_row + q] += sw20 * ((p[r2_0] + p[-r2_0]) + (p[r2_1] + p[-r2_1])) + sw21 * (p[r2_2] + p[-r2_2]);
            }
          }
          ys[N_] = ymp[N_] = ymm[N_] = 0.0f;
        } else {
          for (int r = 0; r < R; ++r) {
            const int p_row = (r + 2)*PC + 2, d_row = r * C;
            int c = 0;
#pragma GCC unroll 1
            for (; c + 8 <= C; c += 8) eval8_r1(dp + p_row + c, d_row + c);
            for (; c < C; ++c) {
              const int p = p_row + c, i = d_row + c;
              const float S0 = dp[p+d0] + dp[p-d0], D0 = dp[p+d0] - dp[p-d0];
              const float S1 = dp[p+d1] + dp[p-d1], D1 = dp[p+d1] - dp[p-d1];
              const float S2 = dp[p+d2] + dp[p-d2], D2 = dp[p+d2] - dp[p-d2];
              const float S3 = dp[p+d3] + dp[p-d3], D3 = dp[p+d3] - dp[p-d3];
              const float S4 = dp[p+d4] + dp[p-d4], D4 = dp[p+d4] - dp[p-d4];
              const float S5 = dp[p+d5] + dp[p-d5], D5 = dp[p+d5] - dp[p-d5];
              ys[i]  = kd[0]*dp[p] + kd[1]*(S0+S1) + kd[2]*S2 + kd[3]*S3 + kd[4]*(S4+S5);
              ymp[i] = kmp[0]*(D0+D1) + kmp[1]*D3 + kmp[2]*(D4-D5);
              ymm[i] = kmm[0]*(D0-D1) + kmm[1]*D2 + kmm[2]*(D4+D5);
            }
          }
          const __m256 w20 = _mm256_broadcast_ss(kd2 + 0), w21 = _mm256_broadcast_ss(kd2 + 1);
          const float sw20 = kd2[0], sw21 = kd2[1];
          for (int r = 0; r < R; ++r) {
            const int p_row = (r + 2)*PC + 2, d_row = r * C;
            int c = 0;
#pragma GCC unroll 1
            for (; c + 8 <= C; c += 8) {
              const float* base = dp + p_row + c;
              __m256 rs = _mm256_loadu_ps(ys + d_row + c);
              const __m256 s20 = _mm256_add_ps(_mm256_loadu_ps(base + r2_0), _mm256_loadu_ps(base - r2_0));
              const __m256 s21 = _mm256_add_ps(_mm256_loadu_ps(base + r2_1), _mm256_loadu_ps(base - r2_1));
              const __m256 s22 = _mm256_add_ps(_mm256_loadu_ps(base + r2_2), _mm256_loadu_ps(base - r2_2));
              rs = _mm256_fmadd_ps(w20, _mm256_add_ps(s20, s21), rs);
              rs = _mm256_fmadd_ps(w21, s22, rs);
              _mm256_storeu_ps(ys + d_row + c, rs);
            }
            for (; c < C; ++c) {
              const int p = p_row + c, i = d_row + c;
              ys[i] += sw20 * ((dp[p+r2_0] + dp[p-r2_0]) + (dp[p+r2_1] + dp[p-r2_1])) + sw21 * (dp[p+r2_2] + dp[p-r2_2]);
            }
          }
        }
      }
    }
  }

  void CatcherLocalAvx2(const FastS8Model::FastStageData& st, float* Xc, const float* anchor) noexcept {
    TetherRmsAllAvx2(Xc, anchor, st.cat_alpha.data(), st.cat_g1.data(), nx_);
    const float *ep = nx_, *em = nx_ + size_t(kDeH)*Np_;
    const float *op = nx_ + size_t(kDe)*Np_, *om = op + size_t(kDoH)*Np_;

    RunLocalStencilGroup(ep, kDeH, st.dw_pp.data(), st.dw2_pp.data(), st.dr_mp_e.data(), st.dr_mm_e.data(),
                         loc_pp_, loc_mp_ + size_t(kDoH)*Np_, loc_mm_ + size_t(kDoH + kDeH)*Np_);
    RunLocalStencilGroup(em, kDeH, st.dw_pm.data(), st.dw2_pm.data(), st.dr_mp_e.data() + size_t(kDeH)*3, st.dr_mm_e.data() + size_t(kDeH)*3,
                         loc_pm_, loc_mm_ + size_t(kDoH)*Np_, loc_mp_ + size_t(kDoH + kDeH)*Np_);
    RunLocalStencilGroup(op, kDoH, st.dw_mp.data(), st.dw2_mp.data(), st.dr_mp_o.data(), st.dr_mm_o.data(),
                         loc_mp_, loc_pp_ + size_t(kDeH)*Np_, loc_pm_ + size_t(kDeH + kDoH)*Np_);
    RunLocalStencilGroup(om, kDoH, st.dw_mm.data(), st.dw2_mm.data(), st.dr_mp_o.data() + size_t(kDoH)*3, st.dr_mm_o.data() + size_t(kDoH)*3,
                         loc_mm_, loc_pm_ + size_t(kDeH)*Np_, loc_pp_ + size_t(kDeH + kDoH)*Np_);

    GemmPackedAvx2<true, false, false>(st.pw_pp_s32.data(), st.pw_pp_s.data(), kDeH, kInPwE, loc_pp_, Nw_, Np_, Xc);
    GemmPackedAvx2<true, false, false>(st.pw_pm_s32.data(), st.pw_pm_s.data(), kDeH, kInPwE, loc_pm_, Nw_, Np_, Xc + size_t(kDeH)*Np_);
    GemmPackedAvx2<true, false, false>(st.pw_mp_s32.data(), st.pw_mp_s.data(), kDoH, kInPwO, loc_mp_, Nw_, Np_, Xc + size_t(kDe)*Np_);
    GemmPackedAvx2<true, false, false>(st.pw_mm_s32.data(), st.pw_mm_s.data(), kDoH, kInPwO, loc_mm_, Nw_, Np_, Xc + size_t(kDe+kDoH)*Np_);
  }

  // ---- Stage 2A/2B Transposed-32Q/24Q Yukawa Attention (Hp=3, dh=4, dve=16, dvo=0) ----
  template <bool FuseSD>
  void RunHeadsAvx2T24(const float* Q, const float* K, const float* VE,
                       const float* bias_T, float* AE, float* BE) noexcept {
    const int NB = Nw_ / 8;
    const __m256 vmagic = _mm256_set1_ps(12582912.0f + 127.0f);
    const __m256 v80 = _mm256_set1_ps(80.0f);
    for (int h = 0; h < kHp; ++h) {
      const float* bhT = bias_T + size_t(h) * NB * N_ * 8;
      const float* qh  = Q  + size_t(h * kDh)  * Np_;
      const float* kh  = K  + size_t(h * kDh)  * Np_;
      const float* veh = VE + size_t(h * kDve) * Np_;
      float* aeh = AE + size_t(h * kDve) * Np_;
      float* beh = BE ? (BE + size_t(h * kDve) * Np_) : nullptr;

      int ib0 = 0;
      for (; ib0 + 4 <= NB; ib0 += 4) {
        const int i = ib0 * 8;
        const float* b0 = bhT + size_t(ib0 + 0) * N_ * 8;
        const float* b1 = bhT + size_t(ib0 + 1) * N_ * 8;
        const float* b2 = bhT + size_t(ib0 + 2) * N_ * 8;
        const float* b3 = bhT + size_t(ib0 + 3) * N_ * 8;
        __m256 mx0 = _mm256_set1_ps(-1e30f), mx1 = mx0, mx2 = mx0, mx3 = mx0;
        const float *q0p = qh + 0*Np_ + i, *q1p = qh + 1*Np_ + i, *q2p = qh + 2*Np_ + i, *q3p = qh + 3*Np_ + i;
        for (int j = 0; j < N_; ++j) {
          const __m256 k0 = _mm256_broadcast_ss(kh + 0*Np_ + j);
          const __m256 k1 = _mm256_broadcast_ss(kh + 1*Np_ + j);
          const __m256 k2 = _mm256_broadcast_ss(kh + 2*Np_ + j);
          const __m256 k3 = _mm256_broadcast_ss(kh + 3*Np_ + j);
          __m256 s0 = _mm256_loadu_ps(b0 + size_t(j)*8);
          __m256 s1 = _mm256_loadu_ps(b1 + size_t(j)*8);
          __m256 s2 = _mm256_loadu_ps(b2 + size_t(j)*8);
          __m256 s3 = _mm256_loadu_ps(b3 + size_t(j)*8);
          s0 = _mm256_fmadd_ps(_mm256_load_ps(q0p+0),  k0, s0); s1 = _mm256_fmadd_ps(_mm256_load_ps(q0p+8),  k0, s1);
          s2 = _mm256_fmadd_ps(_mm256_load_ps(q0p+16), k0, s2); s3 = _mm256_fmadd_ps(_mm256_load_ps(q0p+24), k0, s3);
          s0 = _mm256_fmadd_ps(_mm256_load_ps(q1p+0),  k1, s0); s1 = _mm256_fmadd_ps(_mm256_load_ps(q1p+8),  k1, s1);
          s2 = _mm256_fmadd_ps(_mm256_load_ps(q1p+16), k1, s2); s3 = _mm256_fmadd_ps(_mm256_load_ps(q1p+24), k1, s3);
          s0 = _mm256_fmadd_ps(_mm256_load_ps(q2p+0),  k2, s0); s1 = _mm256_fmadd_ps(_mm256_load_ps(q2p+8),  k2, s1);
          s2 = _mm256_fmadd_ps(_mm256_load_ps(q2p+16), k2, s2); s3 = _mm256_fmadd_ps(_mm256_load_ps(q2p+24), k2, s3);
          s0 = _mm256_fmadd_ps(_mm256_load_ps(q3p+0),  k3, s0); s1 = _mm256_fmadd_ps(_mm256_load_ps(q3p+8),  k3, s1);
          s2 = _mm256_fmadd_ps(_mm256_load_ps(q3p+16), k3, s2); s3 = _mm256_fmadd_ps(_mm256_load_ps(q3p+24), k3, s3);
          float* dst = att_T24_ + size_t(j) * 32;
          _mm256_store_ps(dst + 0, s0); _mm256_store_ps(dst + 8, s1); _mm256_store_ps(dst + 16, s2); _mm256_store_ps(dst + 24, s3);
          mx0 = _mm256_max_ps(mx0, s0); mx1 = _mm256_max_ps(mx1, s1); mx2 = _mm256_max_ps(mx2, s2); mx3 = _mm256_max_ps(mx3, s3);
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

        auto emit_row32 = [&](float* da, float* db, __m256 c0, __m256 c1, __m256 c2, __m256 c3) {
          const __m256 p0 = _mm256_mul_ps(c0, iz0), p1 = _mm256_mul_ps(c1, iz1), p2 = _mm256_mul_ps(c2, iz2), p3 = _mm256_mul_ps(c3, iz3);
          if constexpr (!FuseSD) {
            _mm256_store_ps(da+0, p0); _mm256_store_ps(da+8, p1); _mm256_store_ps(da+16, p2); _mm256_store_ps(da+24, p3);
          } else {
            const __m256 q0 = _mm256_load_ps(da+0), q1 = _mm256_load_ps(da+8), q2 = _mm256_load_ps(da+16), q3 = _mm256_load_ps(da+24);
            _mm256_store_ps(da+0,  _mm256_add_ps(q0, p0)); _mm256_store_ps(db+0,  _mm256_sub_ps(q0, p0));
            _mm256_store_ps(da+8,  _mm256_add_ps(q1, p1)); _mm256_store_ps(db+8,  _mm256_sub_ps(q1, p1));
            _mm256_store_ps(da+16, _mm256_add_ps(q2, p2)); _mm256_store_ps(db+16, _mm256_sub_ps(q2, p2));
            _mm256_store_ps(da+24, _mm256_add_ps(q3, p3)); _mm256_store_ps(db+24, _mm256_sub_ps(q3, p3));
          }
        };
        // dve = 16 = 4*3 + 2*2 -> 0 1-row tails!
        int d0 = 0;
        for (; d0 + 3 <= kDve && (kDve - d0 != 4); d0 += 3) {
          const float *v0 = veh + size_t(d0+0)*Np_, *v1 = veh + size_t(d0+1)*Np_, *v2 = veh + size_t(d0+2)*Np_;
          __m256 a00 = _mm256_setzero_ps(), a01 = a00, a02 = a00, a03 = a00;
          __m256 a10 = a00, a11 = a00, a12 = a00, a13 = a00;
          __m256 a20 = a00, a21 = a00, a22 = a00, a23 = a00;
          for (int k = 0; k < N_; ++k) {
            const float* wp = att_T24_ + size_t(k) * 32;
            const __m256 b_0 = _mm256_broadcast_ss(v0+k), b_1 = _mm256_broadcast_ss(v1+k), b_2 = _mm256_broadcast_ss(v2+k);
            __m256 w = _mm256_load_ps(wp+0);  a00 = _mm256_fmadd_ps(b_0, w, a00); a10 = _mm256_fmadd_ps(b_1, w, a10); a20 = _mm256_fmadd_ps(b_2, w, a20);
            w = _mm256_load_ps(wp+8);         a01 = _mm256_fmadd_ps(b_0, w, a01); a11 = _mm256_fmadd_ps(b_1, w, a11); a21 = _mm256_fmadd_ps(b_2, w, a21);
            w = _mm256_load_ps(wp+16);        a02 = _mm256_fmadd_ps(b_0, w, a02); a12 = _mm256_fmadd_ps(b_1, w, a12); a22 = _mm256_fmadd_ps(b_2, w, a22);
            w = _mm256_load_ps(wp+24);        a03 = _mm256_fmadd_ps(b_0, w, a03); a13 = _mm256_fmadd_ps(b_1, w, a13); a23 = _mm256_fmadd_ps(b_2, w, a23);
          }
          emit_row32(aeh+size_t(d0+0)*Np_+i, beh ? beh+size_t(d0+0)*Np_+i : nullptr, a00, a01, a02, a03);
          emit_row32(aeh+size_t(d0+1)*Np_+i, beh ? beh+size_t(d0+1)*Np_+i : nullptr, a10, a11, a12, a13);
          emit_row32(aeh+size_t(d0+2)*Np_+i, beh ? beh+size_t(d0+2)*Np_+i : nullptr, a20, a21, a22, a23);
        }
        for (; d0 + 2 <= kDve; d0 += 2) {
          const float *v0 = veh + size_t(d0+0)*Np_, *v1 = veh + size_t(d0+1)*Np_;
          __m256 a00 = _mm256_setzero_ps(), a01 = a00, a02 = a00, a03 = a00;
          __m256 a10 = a00, a11 = a00, a12 = a00, a13 = a00;
          for (int k = 0; k < N_; ++k) {
            const float* wp = att_T24_ + size_t(k) * 32;
            const __m256 w0 = _mm256_load_ps(wp+0), w1 = _mm256_load_ps(wp+8), w2 = _mm256_load_ps(wp+16), w3 = _mm256_load_ps(wp+24);
            const __m256 b_0 = _mm256_broadcast_ss(v0+k), b_1 = _mm256_broadcast_ss(v1+k);
            a00 = _mm256_fmadd_ps(b_0, w0, a00); a01 = _mm256_fmadd_ps(b_0, w1, a01); a02 = _mm256_fmadd_ps(b_0, w2, a02); a03 = _mm256_fmadd_ps(b_0, w3, a03);
            a10 = _mm256_fmadd_ps(b_1, w0, a10); a11 = _mm256_fmadd_ps(b_1, w1, a11); a12 = _mm256_fmadd_ps(b_1, w2, a12); a13 = _mm256_fmadd_ps(b_1, w3, a13);
          }
          emit_row32(aeh+size_t(d0+0)*Np_+i, beh ? beh+size_t(d0+0)*Np_+i : nullptr, a00, a01, a02, a03);
          emit_row32(aeh+size_t(d0+1)*Np_+i, beh ? beh+size_t(d0+1)*Np_+i : nullptr, a10, a11, a12, a13);
        }
      }
      for (; ib0 + 3 <= NB; ib0 += 3) {
        const int i = ib0 * 8;
        const float* b0 = bhT + size_t(ib0 + 0) * N_ * 8;
        const float* b1 = bhT + size_t(ib0 + 1) * N_ * 8;
        const float* b2 = bhT + size_t(ib0 + 2) * N_ * 8;
        __m256 mx0 = _mm256_set1_ps(-1e30f), mx1 = mx0, mx2 = mx0;
        const float *q0p = qh + 0*Np_ + i, *q1p = qh + 1*Np_ + i, *q2p = qh + 2*Np_ + i, *q3p = qh + 3*Np_ + i;
        for (int j = 0; j < N_; ++j) {
          const __m256 k0 = _mm256_broadcast_ss(kh + 0*Np_ + j);
          const __m256 k1 = _mm256_broadcast_ss(kh + 1*Np_ + j);
          const __m256 k2 = _mm256_broadcast_ss(kh + 2*Np_ + j);
          const __m256 k3 = _mm256_broadcast_ss(kh + 3*Np_ + j);
          __m256 s0 = _mm256_loadu_ps(b0 + size_t(j)*8);
          __m256 s1 = _mm256_loadu_ps(b1 + size_t(j)*8);
          __m256 s2 = _mm256_loadu_ps(b2 + size_t(j)*8);
          s0 = _mm256_fmadd_ps(_mm256_load_ps(q0p+0),  k0, s0); s1 = _mm256_fmadd_ps(_mm256_load_ps(q0p+8),  k0, s1); s2 = _mm256_fmadd_ps(_mm256_load_ps(q0p+16), k0, s2);
          s0 = _mm256_fmadd_ps(_mm256_load_ps(q1p+0),  k1, s0); s1 = _mm256_fmadd_ps(_mm256_load_ps(q1p+8),  k1, s1); s2 = _mm256_fmadd_ps(_mm256_load_ps(q1p+16), k1, s2);
          s0 = _mm256_fmadd_ps(_mm256_load_ps(q2p+0),  k2, s0); s1 = _mm256_fmadd_ps(_mm256_load_ps(q2p+8),  k2, s1); s2 = _mm256_fmadd_ps(_mm256_load_ps(q2p+16), k2, s2);
          s0 = _mm256_fmadd_ps(_mm256_load_ps(q3p+0),  k3, s0); s1 = _mm256_fmadd_ps(_mm256_load_ps(q3p+8),  k3, s1); s2 = _mm256_fmadd_ps(_mm256_load_ps(q3p+16), k3, s2);
          float* dst = att_T24_ + size_t(j) * 24;
          _mm256_store_ps(dst + 0, s0); _mm256_store_ps(dst + 8, s1); _mm256_store_ps(dst + 16, s2);
          mx0 = _mm256_max_ps(mx0, s0); mx1 = _mm256_max_ps(mx1, s1); mx2 = _mm256_max_ps(mx2, s2);
        }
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
        for (int d0 = 0; d0 < kDve; d0 += 4) {
          const float *v0 = veh+size_t(d0+0)*Np_, *v1 = veh+size_t(d0+1)*Np_, *v2 = veh+size_t(d0+2)*Np_, *v3 = veh+size_t(d0+3)*Np_;
          __m256 a00 = _mm256_setzero_ps(), a01 = a00, a02 = a00;
          __m256 a10 = a00, a11 = a00, a12 = a00;
          __m256 a20 = a00, a21 = a00, a22 = a00;
          __m256 a30 = a00, a31 = a00, a32 = a00;
          for (int k = 0; k < N_; ++k) {
            const float* wp = att_T24_ + size_t(k) * 24;
            const __m256 w0 = _mm256_load_ps(wp+0), w1 = _mm256_load_ps(wp+8), w2 = _mm256_load_ps(wp+16);
            __m256 v = _mm256_broadcast_ss(v0+k); a00 = _mm256_fmadd_ps(v, w0, a00); a01 = _mm256_fmadd_ps(v, w1, a01); a02 = _mm256_fmadd_ps(v, w2, a02);
            v = _mm256_broadcast_ss(v1+k);        a10 = _mm256_fmadd_ps(v, w0, a10); a11 = _mm256_fmadd_ps(v, w1, a11); a12 = _mm256_fmadd_ps(v, w2, a12);
            v = _mm256_broadcast_ss(v2+k);        a20 = _mm256_fmadd_ps(v, w0, a20); a21 = _mm256_fmadd_ps(v, w1, a21); a22 = _mm256_fmadd_ps(v, w2, a22);
            v = _mm256_broadcast_ss(v3+k);        a30 = _mm256_fmadd_ps(v, w0, a30); a31 = _mm256_fmadd_ps(v, w1, a31); a32 = _mm256_fmadd_ps(v, w2, a32);
          }
          auto emit24 = [&](int r, __m256 c0, __m256 c1, __m256 c2) {
            const __m256 p0 = _mm256_mul_ps(c0, iz0), p1 = _mm256_mul_ps(c1, iz1), p2 = _mm256_mul_ps(c2, iz2);
            float* da = aeh + size_t(d0+r)*Np_ + i;
            if constexpr (!FuseSD) {
              _mm256_store_ps(da+0, p0); _mm256_store_ps(da+8, p1); _mm256_store_ps(da+16, p2);
            } else {
              float* db = beh + size_t(d0+r)*Np_ + i;
              const __m256 q0 = _mm256_load_ps(da+0), q1 = _mm256_load_ps(da+8), q2 = _mm256_load_ps(da+16);
              _mm256_store_ps(da+0,  _mm256_add_ps(q0, p0)); _mm256_store_ps(db+0,  _mm256_sub_ps(q0, p0));
              _mm256_store_ps(da+8,  _mm256_add_ps(q1, p1)); _mm256_store_ps(db+8,  _mm256_sub_ps(q1, p1));
              _mm256_store_ps(da+16, _mm256_add_ps(q2, p2)); _mm256_store_ps(db+16, _mm256_sub_ps(q2, p2));
            }
          };
          emit24(0, a00, a01, a02); emit24(1, a10, a11, a12); emit24(2, a20, a21, a22); emit24(3, a30, a31, a32);
        }
      }
      for (; ib0 < NB; ++ib0) {
        const int i = ib0 * 8;
        const float* b0 = bhT + size_t(ib0) * N_ * 8;
        __m256 mx = _mm256_set1_ps(-1e30f);
        for (int j = 0; j < N_; ++j) {
          __m256 s = _mm256_loadu_ps(b0 + size_t(j)*8);
          for (int d = 0; d < kDh; ++d)
            s = _mm256_fmadd_ps(_mm256_load_ps(qh + size_t(d)*Np_ + i), _mm256_broadcast_ss(kh + size_t(d)*Np_ + j), s);
          _mm256_store_ps(att_T24_ + size_t(j)*8, s);
          mx = _mm256_max_ps(mx, s);
        }
        __m256 zs = _mm256_setzero_ps();
        for (int j = 0; j < N_; ++j) {
          const __m256 e = Exp2Neg256(_mm256_sub_ps(_mm256_load_ps(att_T24_ + size_t(j)*8), mx));
          _mm256_store_ps(att_T24_ + size_t(j)*8, e);
          zs = _mm256_add_ps(zs, e);
        }
        const __m256 iz = RcpNr256(zs);
        for (int d0 = 0; d0 < kDve; d0 += 4) {
          __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
          const float *v0 = veh+size_t(d0+0)*Np_, *v1 = veh+size_t(d0+1)*Np_, *v2 = veh+size_t(d0+2)*Np_, *v3 = veh+size_t(d0+3)*Np_;
          for (int k = 0; k < N_; ++k) {
            const __m256 w = _mm256_load_ps(att_T24_ + size_t(k)*8);
            a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(v0+k), w, a0);
            a1 = _mm256_fmadd_ps(_mm256_broadcast_ss(v1+k), w, a1);
            a2 = _mm256_fmadd_ps(_mm256_broadcast_ss(v2+k), w, a2);
            a3 = _mm256_fmadd_ps(_mm256_broadcast_ss(v3+k), w, a3);
          }
          __m256 res[4] = {a0, a1, a2, a3};
          for (int r = 0; r < 4; ++r) {
            const __m256 p = _mm256_mul_ps(res[r], iz);
            float* da = aeh + size_t(d0+r)*Np_ + i;
            if constexpr (!FuseSD) _mm256_store_ps(da, p);
            else {
              const __m256 q = _mm256_load_ps(da);
              _mm256_store_ps(da, _mm256_add_ps(q, p));
              _mm256_store_ps(beh + size_t(d0+r)*Np_ + i, _mm256_sub_ps(q, p));
            }
          }
        }
      }
    }
  }

  void CatcherAttnAvx2(const FastS8Model::FastStageData& st, float* Xc) noexcept {
    RmsEvenAvx2(Xc, st.cat_g3.data(), nx_);
    const float *ep = nx_, *em = nx_ + size_t(kDeH)*Np_;
    constexpr int n_qkv = kHp * (2 * kDh + kDve);  // 72
    PairProjPacked32Avx2(st.att_Wqkv_p32.data(), st.att_Wqkv_m32.data(),
                         st.att_Wqkv_p.data(), st.att_Wqkv_m.data(),
                         n_qkv, kDeH, ep, em, Nw_, Np_, qkv_a_, qkv_b_);
    RunHeadsAvx2T24<false>(qa_, ka_, vea_, st.bias_a_T.data(), aea_, nullptr);
    RunHeadsAvx2T24<true> (qb_, kb_, veb_, st.bias_b_T.data(), aea_, aeb_);
    GemmPackedAvx2<true, false, false>(st.att_Woe_pp_s32.data(), st.att_Woe_pp_s.data(), kDeH, kHp*kDve, aea_, Nw_, Np_, Xc);
    GemmPackedAvx2<true, false, false>(st.att_Woe_pm_s32.data(), st.att_Woe_pm_s.data(), kDeH, kHp*kDve, aeb_, Nw_, Np_, Xc + size_t(kDeH)*Np_);
  }

  // ---- Stage 2A/2B SE + Upgraded Cubic + Variational -grad Phi_4^Huber + Odd x Odd ----
  void CatcherMlpAvx2(const FastS8Model::FastStageData& st, float* Xc) noexcept {
    RmsAllWithStatsAvx2(Xc, st.cat_g2.data(), nx_, ch_mean_, ch_rms_);
    for (int c = 0; c < kDeH; ++c) {
      ctx_pp_[c]          = ch_mean_[c];
      ctx_pp_[kDeH + c]   = ch_rms_[c];
      ctx_pp_[2*kDeH + c] = ch_rms_[kDeH + c];
      ctx_pm_[c]          = ch_mean_[kDeH + c];
    }
    for (int c = 0; c < kDoH; ++c) {
      ctx_pp_[3*kDeH + c]        = ch_rms_[kDe + c];
      ctx_pp_[3*kDeH + kDoH + c] = ch_rms_[kDe + kDoH + c];
    }
    MatVecAvx2(st.se_W1pp.data(), nullptr,          kSeR,   kCpp,   ctx_pp_, se_h_);
    MatVecAvx2(st.se_W2pp.data(), st.se_bpp.data(), kCpp,   kSeR,   se_h_,   se_pp_);
    MatVecAvx2(st.se_W1pm.data(), nullptr,          kSePmR, kDeH,   ctx_pm_, se_pm_h_);
    MatVecAvx2(st.se_W2pm.data(), nullptr,          kDeH,   kSePmR, se_pm_h_,se_pm_);

    float *eps = nx_, *ems = nx_ + size_t(kDeH)*Np_;
    float *ops = nx_ + size_t(kDe)*Np_, *oms = ops + size_t(kDoH)*Np_;
    for (int c = 0; c < kDeH; ++c) {
      const __m256 sp = _mm256_set1_ps(1.0f + se_pp_[c]), sm = _mm256_set1_ps(1.0f + se_pp_[kDeH + c]);
      const __m256 bp = _mm256_set1_ps(se_pp_[2*kDeH + c]), bm = _mm256_set1_ps(se_pm_[c]);
      float *cp = eps + size_t(c)*Np_, *cm = ems + size_t(c)*Np_;
      for (int v = 0; v < Nw_; v += 8) {
        _mm256_store_ps(cp+v, _mm256_fmadd_ps(_mm256_load_ps(cp+v), sp, bp));
        _mm256_store_ps(cm+v, _mm256_fmadd_ps(_mm256_load_ps(cm+v), sm, bm));
      }
    }
    for (int c = 0; c < kDoH; ++c) {
      const __m256 sp = _mm256_set1_ps(1.0f + se_pp_[3*kDeH + c]);
      const __m256 sm = _mm256_set1_ps(1.0f + se_pp_[3*kDeH + kDoH + c]);
      float *cp = ops + size_t(c)*Np_, *cm = oms + size_t(c)*Np_;
      for (int v = 0; v < Nw_; v += 8) {
        _mm256_store_ps(cp+v, _mm256_mul_ps(_mm256_load_ps(cp+v), sp));
        _mm256_store_ps(cm+v, _mm256_mul_ps(_mm256_load_ps(cm+v), sm));
      }
    }

    FusedPairCubicPhi4HuberPackedAvx2<false>(
        st.cb_Wge_p.data(), st.cb_Wge_m.data(), kDeH, eps, ems,
        st.cb_Wue_p.data(), st.cb_Wue_m.data(), kDeH, eps, ems,
        st.cb_ce.data(), st.phi4_e_blks, st.phi4_ak_e.data(),
        kDeH, 0, Nw_, Np_, Xc, Xc + size_t(kDeH)*Np_, nullptr, nullptr);
    FusedPairCubicPhi4HuberPackedAvx2<true>(
        st.cb_Wgo_p.data(), st.cb_Wgo_m.data(), kDeH, eps, ems,
        st.cb_Wuo_p.data(), st.cb_Wuo_m.data(), kDoH, ops, oms,
        st.cb_co.data(), st.phi4_o_blks, st.phi4_ak_o.data(),
        kDoH, kDeH, Nw_, Np_, Xc + size_t(kDe)*Np_, Xc + size_t(kDe+kDoH)*Np_,
        Xc, Xc + size_t(kDeH)*Np_);
    FusedPairOddOddDownPackedAvx2(
        st.oo_W1_p32.data(), st.oo_W1_m32.data(), st.oo_W2_p32.data(), st.oo_W2_m32.data(),
        st.oo_W1_p.data(),   st.oo_W1_m.data(),   st.oo_W2_p.data(),   st.oo_W2_m.data(),
        kMoo, kDoH, ops, oms,
        st.oo_Wpp_s32.data(), st.oo_Wpm_s32.data(), st.oo_Wpp_s.data(), st.oo_Wpm_s.data(),
        kDeH, Nw_, Np_, Xc, Xc + size_t(kDeH)*Np_);
  }

  // ---- Deployed Readout (dead_rd_pruned=1: Z=195, Z_val=160; 0 YMM spills!) ----
  void ReadoutAvx2(const uint8_t* ct, float* logits, float* value, float* margin) noexcept {
    const float invN = 1.0f / float(N_);
    RmsAllWithStatsAvx2(X_, fm_->gf.data(), nx_, ch_mean_, ch_rms_);
    for (int c = 0; c < kDe; ++c) { z_[c] = ch_mean_[c]; z_[kDe + c] = ch_rms_[c]; }
    for (int c = 0; c < kDo; ++c) z_[2*kDe + c] = ch_rms_[kDe + c];
    int cnt[3] = {0, 0, 0};
    for (int i = 0; i < N_; ++i) ++cnt[ct[i]];
    for (int q = 0; q < 3; ++q) z_[2*kDe + kDo + q] = float(cnt[q]) * invN;

    MatVecAvx2(fm_->p_V.data(), nullptr, kPr, kZ, z_, vz_);
    for (int c = 0; c < kDe; ++c) {
      float w = fm_->p_w[c];
      for (int r = 0; r < kPr; ++r) w += vz_[r] * fm_->p_U[size_t(r)*kDe + c];
      weff_[c] = w;
    }
    const __m256 bp = _mm256_set1_ps(fm_->p_b);
    for (int v = 0; v < Nw_; v += 8) {
      __m256 acc = bp;
      for (int c = 0; c < kDe; ++c)
        acc = _mm256_fmadd_ps(_mm256_set1_ps(weff_[c]), _mm256_load_ps(nx_ + size_t(c)*Np_ + v), acc);
      _mm256_store_ps(rd_att_ + v, acc);
    }
    if (logits) std::memcpy(logits, rd_att_, sizeof(float) * size_t(N_));

    const bool any_emp = (cnt[2] > 0);
    float mx = -1e30f;
    for (int i = 0; i < N_; ++i) if (!any_emp || ct[i] == 2) mx = std::max(mx, rd_att_[i]);
    float psum = 0.0f;
    for (int i = 0; i < N_; ++i) {
      if (!any_emp || ct[i] == 2) { const float w = std::exp(rd_att_[i] - mx); rd_pp_[i] = w; psum += w; }
      else { rd_pp_[i] = 0.0f; }
    }
    for (int i = N_; i < Nw_; ++i) rd_pp_[i] = 0.0f;
    const float invp = 1.0f / std::max(psum, 1e-12f);
    for (int i = 0; i < N_; ++i) rd_pp_[i] *= invp;

    std::memcpy(z_val_, ch_mean_, sizeof(float) * size_t(kDe));
    for (int c = 0; c < kDe; ++c) {
      const float* xc = nx_ + size_t(c)*Np_;
      __m256 acc = _mm256_setzero_ps();
      for (int v = 0; v < Nw_; v += 8) acc = _mm256_fmadd_ps(_mm256_load_ps(rd_pp_ + v), _mm256_load_ps(xc + v), acc);
      z_val_[kDe + c] = HSum256(acc);
    }
    float sv = fm_->h_bv, sm = fm_->h_bm;
    for (int c = 0; c < kZVal; ++c) { sv += fm_->h_wv[c] * z_val_[c]; sm += fm_->h_wm[c] * z_val_[c]; }
    if (value)  *value  = std::tanh(sv);
    if (margin) *margin = std::tanh(sm);
  }

  std::shared_ptr<const FastS8Model> fm_;
  std::string name_;
  int N_, Nw_, Np_, PadN_;
  int K_pde_, K_cat_, k_pde_, k_cat_;
  float *S_soa_, *q_pad_, *Bb_q_cur_, *bf_q_, *x_ir_pp_, *x_ir_pm_, *x_ir_mp_, *x_ir_mm_, *is_emp_, *sgn_t_;
  float *fpp_, *fpm_, *fmp_, *fmm_, *u_, *xs_, *X_, *anc_, *nx_;
  float *loc_pp_, *loc_pm_, *loc_mp_, *loc_mm_, *pad_loc_, *tmp_map_;
  float *qkv_a_, *qkv_b_, *qa_, *qb_, *ka_, *kb_, *vea_, *veb_, *aea_, *aeb_, *att_T24_, *inv_rms_, *rd_att_, *rd_pp_;
  alignas(32) float tail_mask_[8] = {};
  alignas(32) float ch_mean_[kDtot] = {}, ch_rms_[kDtot] = {};
  alignas(32) float ctx_pp_[kCpp] = {}, ctx_pm_[kDeH] = {}, se_h_[kSeR] = {}, se_pm_h_[kSePmR] = {};
  alignas(32) float se_pp_[kCpp] = {}, se_pm_[kDeH] = {};
  alignas(32) float z_[kZ] = {}, z_val_[kZVal] = {}, vz_[kPr] = {}, weff_[kDe] = {};
};

}  // namespace s8fast

namespace hexm {

inline std::shared_ptr<const s8fast::FastS8Model> GetSharedS8Model(const std::string& path) {
  static std::mutex mu;
  static std::map<std::string, std::shared_ptr<const s8fast::FastS8Model>> cache;
  std::lock_guard<std::mutex> lk(mu);
  auto it = cache.find(path);
  if (it != cache.end()) return it->second;
  auto fm = std::make_shared<s8fast::FastS8Model>();
  fm->Load(path, kS, kS);
  cache[path] = fm;
  return fm;
}

inline std::unique_ptr<IEvaluator> MakeS8Evaluator(const std::string& path, const std::string& label,
                                                   int k_pde, int k_cat, int K_pde, int K_cat) {
  return std::make_unique<s8fast::S8FastEvaluator>(GetSharedS8Model(path), label, k_pde, k_cat, K_pde, K_cat);
}

}  // namespace hexm
