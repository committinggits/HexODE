#pragma once
// =============================================================================
// SpinorFlow v3 :: General Fusion Plan -> Zero-Spill sm_89 Inline-PTX Header
//   Namespace    : sf3_s8_l2fp16_ptx
//   Model Name   : S8_spinorflow_128k (format=pdec1_v4)
//   Geometry     : 11x11 (N=121) | Block=512T (16 warps) | DeqMode=l2_fp16
//   Resources    : SMEM=99184 B (<= 101376 B) | cmem=46672 B (<= 65536 B)
//   DCE Pruned   : 2 dead op(s), 25910 B aux weights eliminated (0 runtime cost)
// =============================================================================
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace sf3_s8_l2fp16_ptx {

static constexpr int kBoardR            = 11;
static constexpr int kBoardC            = 11;
static constexpr int kBoardN            = 121;
static constexpr int kBlockThreads      = 512;
static constexpr int kNumWarps          = 16;
static constexpr int kPlannedSmemBytes  = 99184;
static constexpr int kPlannedCmemBytes  = 46672;
static constexpr int kDceRemovedOps     = 2;
static constexpr int kDceRemovedBytes   = 25910;
static constexpr int kLiveWeightCount   = 154;
static constexpr int kPoolStateChannels = 260;
static constexpr int kMaxSmemOptin      = 101376;
static constexpr float kInvSqrt2        = 0.70710678118654752440f;
static constexpr float kLog2E           = 1.44269504088896340736f;
static_assert(kPlannedSmemBytes <= kMaxSmemOptin, "Planned SMEM exceeds target opt-in cap");
static_assert(kPlannedCmemBytes <= 65536, "Planned cmem exceeds 64 KiB hardware constant bank");

__device__ __constant__ float c_lut_nf3_g16_u8[8] = { -1.0f, -0.624508679f, -0.35131225f, -0.11389412f, 0.11389412f, 0.35131225f, 0.624508679f, 1.0f };
static constexpr float kHostLut_nf3_g16_u8[8] = { -1.0f, -0.624508679f, -0.35131225f, -0.11389412f, 0.11389412f, 0.35131225f, 0.624508679f, 1.0f };
__device__ __constant__ float c_lut_nf3_g16[8] = { -1.0f, -0.624508679f, -0.35131225f, -0.11389412f, 0.11389412f, 0.35131225f, 0.624508679f, 1.0f };
static constexpr float kHostLut_nf3_g16[8] = { -1.0f, -0.624508679f, -0.35131225f, -0.11389412f, 0.11389412f, 0.35131225f, 0.624508679f, 1.0f };
__device__ __constant__ float c_lut_nf4_g32[16] = { -1.0f, -0.696192801f, -0.525073051f, -0.394917488f, -0.284441382f, -0.18477343f, -0.0910500363f, 0.0f, 0.0795802996f, 0.160930201f, 0.246112302f, 0.337915242f, 0.440709829f, 0.562617004f, 0.722956836f, 1.0f };
static constexpr float kHostLut_nf4_g32[16] = { -1.0f, -0.696192801f, -0.525073051f, -0.394917488f, -0.284441382f, -0.18477343f, -0.0910500363f, 0.0f, 0.0795802996f, 0.160930201f, 0.246112302f, 0.337915242f, 0.440709829f, 0.562617004f, 0.722956836f, 1.0f };

#define SPINOR_V3_CUDA_CHECK(expr) \
  do { cudaError_t e__ = (expr); if (e__ != cudaSuccess) { \
    throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(e__)); } } while (0)

__device__ __forceinline__ float FastRsqrt(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(SPINOR_PTX_PORTABLE_FALLBACK)
  float y; asm("rsqrt.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y;
#else
  return rsqrtf(x);
#endif
}

__device__ __forceinline__ float FastTanh(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(SPINOR_PTX_PORTABLE_FALLBACK)
  float y; asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y;
#else
  return tanhf(x);
#endif
}

__device__ __forceinline__ float FastExp2(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(SPINOR_PTX_PORTABLE_FALLBACK)
  float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y;
#else
  return exp2f(x);
#endif
}

__device__ __forceinline__ float SigmoidDev(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float SiluDev(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float4 LdF4(const float* p) { return *reinterpret_cast<const float4*>(p); }
__device__ __forceinline__ void StF4(float* p, float4 v) { *reinterpret_cast<float4*>(p) = v; }
__device__ __forceinline__ void Fma4(float4& a, float w, float4 x) {
  a.x = fmaf(w, x.x, a.x); a.y = fmaf(w, x.y, a.y); a.z = fmaf(w, x.z, a.z); a.w = fmaf(w, x.w, a.w);
}
__device__ __forceinline__ uint32_t PackH2(float lo, float hi) {
  const __half2 h = __floats2half2_rn(lo, hi); return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t PackH2Clamp(float lo, float hi) {
  return PackH2(fminf(fmaxf(lo, -65000.0f), 65000.0f), fminf(fmaxf(hi, -65000.0f), 65000.0f));
}
__device__ __forceinline__ float2 UnpackH2(uint32_t u) {
  return __half22float2(*reinterpret_cast<const __half2*>(&u));
}
__device__ __forceinline__ uint32_t HAdd2U32(uint32_t a, uint32_t b) {
  const __half2 r = __hadd2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b));
  return *reinterpret_cast<const uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t HSub2U32(uint32_t a, uint32_t b) {
  const __half2 r = __hsub2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b));
  return *reinterpret_cast<const uint32_t*>(&r);
}
__device__ __forceinline__ int SwizH2(int row, int col_h2) { return col_h2 ^ (row & 4); }
__device__ __forceinline__ int SwizH(int row, int col) { return col ^ ((row & 4) << 1); }
__device__ __forceinline__ int SwizVH2(int d, int j_h2) { return j_h2 ^ ((d & 7) << 2); }
__device__ __forceinline__ int SwizVH(int d, int j) { return j ^ ((d & 7) << 3); }
__device__ __forceinline__ void LoadMmaASwiz(
    const __half* base, int stride_h2, int sq0, int k0_h2, int gid_m, int tg_m,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  const uint32_t* u32 = reinterpret_cast<const uint32_t*>(base);
  const int r0 = sq0 + gid_m, r1 = r0 + 8, sw = gid_m & 4;
  const int c0 = k0_h2 + (tg_m ^ sw), c1 = k0_h2 + ((tg_m + 4) ^ sw);
  a0 = u32[r0 * stride_h2 + c0]; a1 = u32[r1 * stride_h2 + c0];
  a2 = u32[r0 * stride_h2 + c1]; a3 = u32[r1 * stride_h2 + c1];
}

__device__ __forceinline__ void PtxMmaM16N8K16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(SPINOR_PTX_PORTABLE_FALLBACK)
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// Table-Driven In-Register Mixed-Quant MMA B-Tile Loaders (NF3_G16, NF4_G32, ROW_I8, FP16)
__device__ __forceinline__ void LoadMmaB_FP16(
    const __half* __restrict__ W, int row, int k0, int K_pad, int t4, uint32_t& b0, uint32_t& b1) {
  const __half* wr = W + size_t(row) * K_pad + k0;
  b0 = __ldg(reinterpret_cast<const uint32_t*>(wr + 2 * t4));
  b1 = __ldg(reinterpret_cast<const uint32_t*>(wr + 8 + 2 * t4));
}

// NF3_G16_U8: double-quantized 1 uint64_t per 16 weights (bits[0..47]=16x3b LSB, bits[48..55]=u8 sub-scale) + s_T/255!
// Zero branches when qg==0 (0*lut==0); 1 single 64-bit __ldg per K=16 MMA tile, 0.000e+00 bit-parity!
template <int kCols>
__device__ __forceinline__ void LoadMmaB_NF3_G16_U8(
    const uint64_t* __restrict__ W_q64, float s_T_div255, const float* __restrict__ lut,
    int row, int k0, int t4, uint32_t& b0, uint32_t& b1) {
  if constexpr ((kCols & 15) == 0) {
    const uint64_t word = __ldg(W_q64 + ((size_t(row) * kCols + k0) >> 4));
    const float s = float(static_cast<uint32_t>(word >> 48) & 0xFFu) * s_T_div255;
    const int sh0 = 6 * t4;
    b0 = PackH2(lut[static_cast<int>((word >> sh0) & 7ULL)] * s,
                lut[static_cast<int>((word >> (sh0 + 3)) & 7ULL)] * s);
    b1 = PackH2(lut[static_cast<int>((word >> (24 + sh0)) & 7ULL)] * s,
                lut[static_cast<int>((word >> (27 + sh0)) & 7ULL)] * s);
  } else {
    const size_t e0 = size_t(row) * kCols + k0;
    const uint64_t w0 = __ldg(W_q64 + (e0 >> 4));
    const float s0 = float(static_cast<uint32_t>(w0 >> 48) & 0xFFu) * s_T_div255;
    const int sh0 = ((static_cast<int>(e0 >> 3) & 1) ? 24 : 0) + 6 * t4;
    b0 = PackH2(lut[static_cast<int>((w0 >> sh0) & 7ULL)] * s0,
                lut[static_cast<int>((w0 >> (sh0 + 3)) & 7ULL)] * s0);
    if (k0 + 8 < kCols) {
      const size_t e1 = e0 + 8;
      const uint64_t w1 = __ldg(W_q64 + (e1 >> 4));
      const float s1 = float(static_cast<uint32_t>(w1 >> 48) & 0xFFu) * s_T_div255;
      const int sh1 = ((static_cast<int>(e1 >> 3) & 1) ? 24 : 0) + 6 * t4;
      b1 = PackH2(lut[static_cast<int>((w1 >> sh1) & 7ULL)] * s1,
                  lut[static_cast<int>((w1 >> (sh1 + 3)) & 7ULL)] * s1);
    } else { b1 = 0u; }
  }
}

// NF3_G16: 1 uint64_t per 16 weights (bits[0..47]=16x3-bit LSB indices, bits[48..63]=FP16 scale)
// Supports BOTH row-aligned (kCols%16==0 -> 1 __ldg) AND flat-grouped (kCols%8==0 -> 2 __ldg) with 0 bit loss!
template <int kCols>
__device__ __forceinline__ void LoadMmaB_NF3_G16(
    const uint64_t* __restrict__ W_q64, const float* __restrict__ lut,
    int row, int k0, int t4, uint32_t& b0, uint32_t& b1) {
  if constexpr ((kCols & 15) == 0) {
    const uint64_t word = __ldg(W_q64 + ((size_t(row) * kCols + k0) >> 4));
    const uint16_t s16 = static_cast<uint16_t>(word >> 48);
    const float s = __half2float(*reinterpret_cast<const __half*>(&s16));
    const int sh0 = 6 * t4;
    const int q0 = static_cast<int>((word >> sh0) & 7ULL);
    const int q1 = static_cast<int>((word >> (sh0 + 3)) & 7ULL);
    const int q2 = static_cast<int>((word >> (24 + sh0)) & 7ULL);
    const int q3 = static_cast<int>((word >> (27 + sh0)) & 7ULL);
    b0 = PackH2(lut[q0] * s, lut[q1] * s);
    b1 = PackH2(lut[q2] * s, lut[q3] * s);
  } else {
    const size_t e0 = size_t(row) * kCols + k0;
    const uint64_t w0 = __ldg(W_q64 + (e0 >> 4));
    const uint16_t s0_16 = static_cast<uint16_t>(w0 >> 48);
    const float s0 = __half2float(*reinterpret_cast<const __half*>(&s0_16));
    const int sh0 = ((static_cast<int>(e0 >> 3) & 1) ? 24 : 0) + 6 * t4;
    b0 = PackH2(lut[static_cast<int>((w0 >> sh0) & 7ULL)] * s0,
                lut[static_cast<int>((w0 >> (sh0 + 3)) & 7ULL)] * s0);
    if (k0 + 8 < kCols) {
      const size_t e1 = e0 + 8;
      const uint64_t w1 = __ldg(W_q64 + (e1 >> 4));
      const uint16_t s1_16 = static_cast<uint16_t>(w1 >> 48);
      const float s1 = __half2float(*reinterpret_cast<const __half*>(&s1_16));
      const int sh1 = ((static_cast<int>(e1 >> 3) & 1) ? 24 : 0) + 6 * t4;
      b1 = PackH2(lut[static_cast<int>((w1 >> sh1) & 7ULL)] * s1,
                  lut[static_cast<int>((w1 >> (sh1 + 3)) & 7ULL)] * s1);
    } else { b1 = 0u; }
  }
}

// NF4_G32: 16 bytes (lo/hi nibbles) + 1 FP16 scale per 32 weights (flat-grouped, exact 0 bit loss for any kCols%8==0!)
template <int kCols>
__device__ __forceinline__ void LoadMmaB_NF4_G32(
    const uint8_t* __restrict__ W_q4, const __half* __restrict__ W_sc, const float* __restrict__ lut,
    int row, int k0, int t4, uint32_t& b0, uint32_t& b1) {
  if constexpr ((kCols & 31) == 0) {
    const size_t elem = size_t(row) * kCols + k0;
    const size_t g_idx = elem >> 5;
    const float s = __half2float(__ldg(W_sc + g_idx));
    const size_t boff = (elem >> 1) + t4;
    const uint8_t by0 = __ldg(W_q4 + boff);
    const uint8_t by1 = __ldg(W_q4 + boff + 4);
    b0 = PackH2(lut[by0 & 15] * s, lut[by0 >> 4] * s);
    b1 = PackH2(lut[by1 & 15] * s, lut[by1 >> 4] * s);
  } else {
    const size_t e0 = size_t(row) * kCols + k0;
    const float s0 = __half2float(__ldg(W_sc + (e0 >> 5)));
    const uint8_t by0 = __ldg(W_q4 + (e0 >> 1) + t4);
    b0 = PackH2(lut[by0 & 15] * s0, lut[by0 >> 4] * s0);
    if (k0 + 8 < kCols) {
      const size_t e1 = e0 + 8;
      const float s1 = __half2float(__ldg(W_sc + (e1 >> 5)));
      const uint8_t by1 = __ldg(W_q4 + (e1 >> 1) + t4);
      b1 = PackH2(lut[by1 & 15] * s1, lut[by1 >> 4] * s1);
    } else { b1 = 0u; }
  }
}

// ROW_I8: 1 FP16 scale per row + signed int8 weights
template <int kCols>
__device__ __forceinline__ void LoadMmaB_ROW_I8(
    const int8_t* __restrict__ W_i8, const __half* __restrict__ W_sc,
    int row, int k0, int t4, uint32_t& b0, uint32_t& b1) {
  const float s = __half2float(__ldg(W_sc + row));
  const int8_t* wr = W_i8 + size_t(row) * kCols + k0;
  b0 = PackH2(float(__ldg(wr + 2 * t4)) * s, float(__ldg(wr + 2 * t4 + 1)) * s);
  if (k0 + 8 < kCols) {
    b1 = PackH2(float(__ldg(wr + 8 + 2 * t4)) * s, float(__ldg(wr + 8 + 2 * t4 + 1)) * s);
  } else { b1 = 0u; }
}

// Host quantization packers (exact flat-grouped bit-parity with in-register MMA loaders)
inline std::vector<uint64_t> PackFp32ToNf3G16U8U64(
    const float* src, int numel, const float* lut8, float& s_T_div255_out, int opt_steps = 4) {
  const int ng = (numel + 15) / 16;
  std::vector<uint64_t> out(size_t(ng), 0ULL);
  std::vector<float> s_opt(size_t(ng), 0.0f);
  float mid[7]; for (int i = 0; i < 7; ++i) mid[i] = 0.5f * (lut8[i] + lut8[i + 1]);
  float s_max = 0.0f;
  for (int g = 0; g < ng; ++g) {
    float v[16] = {}; float s = 0.0f;
    for (int i = 0; i < 16; ++i) {
      const int idx = g * 16 + i;
      v[i] = (idx < numel) ? src[idx] : 0.0f;
      s = std::max(s, std::fabs(v[i]));
    }
    for (int it = 0; it < opt_steps; ++it) {
      const float inv = 1.0f / std::max(s, 1e-7f);
      float num = 0.0f, den = 0.0f;
      for (int i = 0; i < 16; ++i) {
        int q = 0; while (q < 7 && v[i] * inv >= mid[q]) ++q;
        num += v[i] * lut8[q]; den += lut8[q] * lut8[q];
      }
      s = (den > 1e-12f) ? std::max(0.0f, num / den) : 0.0f;
    }
    s_opt[g] = s;
    s_max = std::max(s_max, s);
  }
  const float s_T = __half2float(__float2half_rn(std::max(s_max, 1e-7f)));
  s_T_div255_out = s_T * (1.0f / 255.0f);
  for (int g = 0; g < ng; ++g) {
    const float rf = (s_opt[g] / std::max(s_T, 1e-12f)) * 255.0f;
    const int qg = std::max(0, std::min(255, int(std::nearbyint(rf))));
    uint64_t word = uint64_t(qg & 0xFF) << 48;
    if (qg > 0) {
      const float inv = 1.0f / std::max(s_T_div255_out * float(qg), 1e-7f);
      for (int i = 0; i < 16; ++i) {
        const int idx = g * 16 + i;
        const float vi = (idx < numel) ? src[idx] : 0.0f;
        int q = 0; while (q < 7 && vi * inv >= mid[q]) ++q;
        word |= (uint64_t(q & 7) << (3 * i));
      }
    }
    out[g] = word;
  }
  return out;
}

inline std::vector<uint64_t> PackFp32ToNf3G16U64(
    const float* src, int numel, const float* lut8, int opt_steps = 4) {
  const int ng = (numel + 15) / 16;
  std::vector<uint64_t> out(size_t(ng), 0ULL);
  float mid[7]; for (int i = 0; i < 7; ++i) mid[i] = 0.5f * (lut8[i] + lut8[i + 1]);
  for (int g = 0; g < ng; ++g) {
    float v[16] = {}; float s = 0.0f;
    for (int i = 0; i < 16; ++i) {
      const int idx = g * 16 + i;
      v[i] = (idx < numel) ? src[idx] : 0.0f;
      s = std::max(s, std::fabs(v[i]));
    }
    for (int it = 0; it < opt_steps; ++it) {
      const float inv = 1.0f / std::max(s, 1e-7f);
      float num = 0.0f, den = 0.0f;
      for (int i = 0; i < 16; ++i) {
        int q = 0; while (q < 7 && v[i] * inv >= mid[q]) ++q;
        num += v[i] * lut8[q]; den += lut8[q] * lut8[q];
      }
      s = (den > 1e-12f) ? std::max(0.0f, num / den) : 0.0f;
    }
    const __half sh = __float2half_rn(s); const float sd = __half2float(sh);
    uint16_t s16 = 0; std::memcpy(&s16, &sh, 2);
    uint64_t word = uint64_t(s16) << 48;
    if (sd > 0.0f) {
      const float inv = 1.0f / std::max(sd, 1e-7f);
      for (int i = 0; i < 16; ++i) {
        int q = 0; while (q < 7 && v[i] * inv >= mid[q]) ++q;
        word |= (uint64_t(q & 7) << (3 * i));
      }
    }
    out[g] = word;
  }
  return out;
}

inline void PackFp32ToNf4G32(
    const float* src, int numel, const float* lut16,
    std::vector<uint8_t>& q4_out, std::vector<__half>& sc_out, int opt_steps = 4) {
  const int ng = (numel + 31) / 32;
  q4_out.assign(size_t(ng) * 16, 0u);
  sc_out.assign(size_t(ng), __float2half_rn(0.0f));
  float mid[15]; for (int i = 0; i < 15; ++i) mid[i] = 0.5f * (lut16[i] + lut16[i + 1]);
  for (int g = 0; g < ng; ++g) {
    float v[32] = {}; float s = 0.0f;
    for (int i = 0; i < 32; ++i) {
      const int idx = g * 32 + i;
      v[i] = (idx < numel) ? src[idx] : 0.0f;
      s = std::max(s, std::fabs(v[i]));
    }
    for (int it = 0; it < opt_steps; ++it) {
      const float inv = 1.0f / std::max(s, 1e-7f);
      float num = 0.0f, den = 0.0f;
      for (int i = 0; i < 32; ++i) {
        int q = 0; while (q < 15 && v[i] * inv >= mid[q]) ++q;
        num += v[i] * lut16[q]; den += lut16[q] * lut16[q];
      }
      s = (den > 1e-12f) ? std::max(0.0f, num / den) : 0.0f;
    }
    const __half sh = __float2half_rn(s); const float sd = __half2float(sh);
    sc_out[g] = sh;
    if (sd > 0.0f) {
      const float inv = 1.0f / std::max(sd, 1e-7f);
      for (int i = 0; i < 16; ++i) {
        int q0 = 0; while (q0 < 15 && v[2 * i] * inv >= mid[q0]) ++q0;
        int q1 = 0; while (q1 < 15 && v[2 * i + 1] * inv >= mid[q1]) ++q1;
        q4_out[size_t(g) * 16 + i] = static_cast<uint8_t>((q0 & 15) | ((q1 & 15) << 4));
      }
    }
  }
}

inline std::vector<__half> PackFp32ToFp16Mat(const float* src, int rows, int cols, int k_pad) {
  std::vector<__half> out(size_t(rows) * k_pad, __float2half_rn(0.0f));
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < cols; ++c)
      out[size_t(r) * k_pad + c] = __float2half_rn(src[size_t(r) * cols + c]);
  return out;
}

// Parameterized SpinorFlow v3 Dual-Stage Constants (derived purely from fused_plan IR)
static constexpr int kHs = 12, kP = 6, kD = 36, kMon = 48;
static constexpr int kFpp = 39, kFpm = 38, kFmp = 37, kFmm = 37;
static constexpr int kNumStages = 2, kDeh = 40, kDoh = 16, kDe = 80, kDo = 32, kDtot = 112;
static constexpr int kMe = 224, kMo = 64, kMoo = 48;
static constexpr int kMePad = 224, kMoPad = 64, kMooPad = 48;
static constexpr int kSeR = 32, kSePmR = 16, kCpp = 152;
static constexpr int kHp = 3, kDh = 4, kDve = 16, kPr = 32, kZ = 195, kZval = 160;
static constexpr bool kHasR2Bridge = true;
static constexpr int  kR2Taps      = 2;
static constexpr bool kHasUSkip2B  = true;
static constexpr float kDtPde      = 0.180000007f;

struct IrrepWarpSpanV3 { uint8_t out_base, n_out, half, st0_beg, st0_len, st1_beg, st1_len, st2_beg, st2_len; uint16_t w0_off, w1_off, w2_off; };
__device__ __constant__ IrrepWarpSpanV3 c_irv3[16];
struct ConstStage2V3 {
  float dw_all[kDtot * 5];
  float dr_mp_all[kDtot * 3];
  float dr_mm_all[kDtot * 3];
  float dw2_all[kDtot * 2];
  float cat_alpha[kDtot], cat_g1[kDtot], cat_g2[kDtot], cat_g3[kDe];
  float ls1[kDtot], ls2[kDtot], ls3[kDe];
  float cb_ce[kMe * 2], cb_co[kMo * 2];
  float cb_mke4[kMe], cb_mko4[kMo], cb_ake[kMe], cb_ako[kMo];
};
struct alignas(16) PdeConstBank {
  float hvec_q[kD];
  float Ast_q_ee[3][2 * kP][2 * kP];
  float Ast_q_oo[3][4 * kP][4 * kP];
  float4 W_ir[744];
  float on_Wpp[kMon][kP];
  float on_Wpm[kMon][kP];
  float on_Wmp[kMon][2 * kP];
  float on_Wmm[kMon][2 * kP];
  float on_bocc[kMon], on_bemp[kMon], on_bsgn[kMon], on_al4[kMon];
  float wa[kHs], ga[kHs];
  ConstStage2V3 stg[2];
  float skip_u_beta[kDtot], skip_u_bs[kDtot];
  float gf[kDtot], h_wv[kZval], h_wm[kZval], p_w[kDe];
  float p_b, h_bv, h_bm;
};
static_assert(sizeof(PdeConstBank) <= 65536, "PdeConstBank exceeds 64 KiB cmem");
__device__ __constant__ PdeConstBank c_pde;

struct alignas(16) StageDevPack {
  float bias_lut[2 * kHp * 441];
  float se_W1pp[kSeR * kCpp], se_W2pp[kCpp * kSeR], se_bpp[kCpp];
  float se_W1pm[kSePmR * kDeh], se_W2pm[kDeh * kSePmR];
  __half   pw_pp_h[4480];
  __half   pw_pm_h[4480];
  __half   pw_mp_h[1792];
  __half   pw_mm_h[1792];
  __half   att_qkv_e_h[5760];
  __half   att_Woe_pp_h[1920];
  __half   att_Woe_pm_h[1920];
  __half   cb_Wge_h[17920];
  __half   cb_Wue_h[17920];
  __half   cb_Wde_pp_h[8960];
  __half   cb_Wde_pm_h[8960];
  __half   phi4_Wue_pp_h[8960];
  __half   phi4_Wue_pm_h[8960];
  __half   phi4_Wge_pp_h[8960];
  __half   phi4_Wge_pm_h[8960];
  __half   cb_Wgo_h[5120];
  __half   cb_Wuo_h[2048];
  __half   cb_Wdo_mp_h[1024];
  __half   cb_Wdo_mm_h[1024];
  __half   phi4_Wgo_pp_h[2560];
  __half   phi4_Wgo_pm_h[2560];
  __half   phi4_Wuo_mp_h[1024];
  __half   phi4_Wuo_mm_h[1024];
  __half   oo_W1_h[1536];
  __half   oo_W2_h[1536];
  __half   oo_Wpp_h[1920];
  __half   oo_Wpm_h[1920];
};

struct alignas(16) CoupledDevRuntime {
  StageDevPack stg[2];
  uint8_t nb11[12 * 128], nb9[12 * 128];
  uint8_t nb11_r2[6 * 128], nb9_r2[6 * 128];
  float Bb11_q[kD * 128], Bb9_q[kD * 128];
  float st_Wpp[kDeh * kFpp], st_bpp[kDeh], st_Wpm[kDeh * kFpm], st_Wmp[kDoh * kFmp], st_Wmm[kDoh * kFmm];
  float p_U[kPr * kDe], p_V[kPr * kZ];
};
inline void BuildNbR2Table(int S, uint8_t* dst_nb2) {
  constexpr int kDr[6] = { 0, 0, 2, -2, 2, -2 };
  constexpr int kDc[6] = { 2, -2, 0, 0, -2, 2 };
  const int N = S * S;
  for (int t = 0; t < 6; ++t)
    for (int i = 0; i < 128; ++i) dst_nb2[t * 128 + i] = static_cast<uint8_t>(N);
  for (int r = 0; r < S; ++r)
    for (int c = 0; c < S; ++c) {
      const int i = r * S + c;
      for (int t = 0; t < 6; ++t) {
        const int nr = r + kDr[t], nc = c + kDc[t];
        if (nr >= 0 && nr < S && nc >= 0 && nc < S) dst_nb2[t * 128 + i] = static_cast<uint8_t>(nr * S + nc);
      }
    }
}

struct PoolTaskV3 {
  int32_t parent_sid;
  int32_t dst_sid;
  uint8_t kp;
  uint8_t kc;
  uint8_t is_warm;
  uint8_t map_opp;
};
static_assert(sizeof(PoolTaskV3) == 12, "PoolTaskV3 must match BatchTask binary layout");

static constexpr int kScrHalfs = 18432;
struct alignas(16) SmemTaskMeta {
  const float* init_S;
  const void*  init_X;
  float*       out_S;
  void*        out_X;
  float*       logits_out;
  float*       val_out;
  float*       mar_out;
  int          b, kp_ticks, kc_pack, is_warm, map_opp, softmax_out, cur_nt;
  int          nt_s[kNumStages];
};
struct alignas(16) SmemLayoutV3 {
  SmemTaskMeta task;
  uint8_t ct_s[128];
  float   inv_rms[128];
  float   rms_p[4][128];
  float   ctx_pp[160];
  float   ctx_pm[48];
  float   se_h[32];
  float   se_h_pm[16];
  float   se_s[kDtot];
  float   se_b[kDe];
  float   p_eff[kDe];
  float   vz_s[32];
  union PhaseMem {
    struct PdeMem {
      float Q_s[kD * 128];
      float Bf_q[kD * 128];
      float st_buf[96 * 128];
    } pde;
    struct CatMem {
      __half X_s[128 * kDtot];
      __half u_s[128 * kDtot];
      __half scr_u[18432];
    } cat;
  } u;
};
static_assert(sizeof(SmemLayoutV3) <= kMaxSmemOptin, "SmemLayoutV3 exceeds target opt-in SMEM cap");
static constexpr int kEffectiveSmemBytes = static_cast<int>(sizeof(SmemLayoutV3));

template <int kS>
__device__ __forceinline__ void V3DevicePdeField(
    const CoupledDevRuntime* __restrict__ rt, SmemLayoutV3& sm) {
  constexpr int kN = kS * kS;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = tid >> 7, cell = tid & 127;
  const bool active = (cell < kN);
  const uint8_t* __restrict__ nb_tbl = (kS == 11) ? rt->nb11 : rt->nb9;
  const float* __restrict__ Bb_q_tbl = (kS == 11) ? rt->Bb11_q : rt->Bb9_q;
  const uint8_t* ct_s = sm.ct_s;
  float* Q_s = sm.u.pde.Q_s; float* Bf_q = sm.u.pde.Bf_q; float* st_buf = sm.u.pde.st_buf;
  const int j0 = lane * 4;
  if (active) {
    const uint8_t t = ct_s[cell];
    const float hs = (t == 0) ? 1.0f : (t == 1 ? -1.0f : 0.0f);
    if (gid == 0) {
      #pragma unroll 1
      for (int a = 0; a < 2 * kP; ++a) {
        float acc = fmaf(hs, c_pde.hvec_q[a], __ldg(&Bb_q_tbl[a * 128 + cell]));
        #pragma unroll
        for (int b = 0; b < 2 * kP; ++b) acc = fmaf(c_pde.Ast_q_ee[t][a][b], Q_s[b * 128 + cell], acc);
        Bf_q[a * 128 + cell] = acc;
      }
    } else {
      const int per_g = (4 * kP) / 3;
      const int a_beg = (gid - 1) * per_g;
      #pragma unroll 1
      for (int da = 0; da < per_g; ++da) {
        const int a = a_beg + da;
        float acc = fmaf(hs, c_pde.hvec_q[2 * kP + a], __ldg(&Bb_q_tbl[(2 * kP + a) * 128 + cell]));
        #pragma unroll 4
        for (int b = 0; b < 4 * kP; ++b) acc = fmaf(c_pde.Ast_q_oo[t][a][b], Q_s[(2 * kP + b) * 128 + cell], acc);
        Bf_q[(2 * kP + a) * 128 + cell] = acc;
      }
    }
  } else {
    const int c_beg = gid * (kD / 4);
    for (int dc = 0; dc < (kD / 4); ++dc) Bf_q[(c_beg + dc) * 128 + cell] = 0.0f;
  }
  auto wr_st = [&](int qch, int r0, int r2, int r3, int r4, int r1, int r5, int r6, int r7) {
    if (!active) {
      st_buf[r0*128+cell]=0.0f; st_buf[r2*128+cell]=0.0f; st_buf[r3*128+cell]=0.0f; st_buf[r4*128+cell]=0.0f;
      st_buf[r1*128+cell]=0.0f; st_buf[r5*128+cell]=0.0f; st_buf[r6*128+cell]=0.0f; st_buf[r7*128+cell]=0.0f; return;
    }
    const float* q = Q_s + qch * 128;
    const float a0 = q[__ldg(&nb_tbl[0*128+cell])], b0 = q[__ldg(&nb_tbl[6*128+cell])];
    const float a1 = q[__ldg(&nb_tbl[1*128+cell])], b1 = q[__ldg(&nb_tbl[7*128+cell])];
    const float E0 = a0 + b0, O0 = a0 - b0, E1 = a1 + b1, O1 = a1 - b1;
    st_buf[r0*128+cell] = E0 + E1; st_buf[r1*128+cell] = E0 - E1; st_buf[r6*128+cell] = O0 + O1;
    st_buf[r2*128+cell] = q[__ldg(&nb_tbl[2*128+cell])] + q[__ldg(&nb_tbl[8*128+cell])];
    st_buf[r3*128+cell] = q[__ldg(&nb_tbl[3*128+cell])] + q[__ldg(&nb_tbl[9*128+cell])];
    const float a4 = q[__ldg(&nb_tbl[4*128+cell])], b4 = q[__ldg(&nb_tbl[10*128+cell])];
    const float a5 = q[__ldg(&nb_tbl[5*128+cell])], b5 = q[__ldg(&nb_tbl[11*128+cell])];
    const float E4 = a4 + b4, O4 = a4 - b4, E5 = a5 + b5, O5 = a5 - b5;
    st_buf[r4*128+cell] = E4 + E5; st_buf[r5*128+cell] = E4 - E5; st_buf[r7*128+cell] = O4 + O5;
  };
  float4 y0 = make_float4(0,0,0,0), y1 = y0, y2 = y0, y3 = y0;
  const IrrepWarpSpanV3 sp = c_irv3[wid];
  for (int dj = 0; dj < (2 * kP) / 4; ++dj) {
    const int p = gid * ((2 * kP) / 4) + dj;
    if (p < kP) wr_st(p, p, kP+p, 2*kP+p, 3*kP+p, 10*kP+p, 11*kP+p, 12*kP+p, 15*kP+p);
    else { const int k = p - kP; wr_st(kP+k, 6*kP+k, 7*kP+k, 8*kP+k, 9*kP+k, 4*kP+k, 5*kP+k, 14*kP+k, 13*kP+k); }
  }
  __syncthreads();
  #pragma unroll 2
  for (int k = 0; k < int(sp.st0_len); ++k) { const float4 x4 = LdF4(&st_buf[(int(sp.st0_beg)+k)*128 + j0]); const float4 w4 = c_pde.W_ir[int(sp.w0_off)+k]; Fma4(y0,w4.x,x4); Fma4(y1,w4.y,x4); Fma4(y2,w4.z,x4); Fma4(y3,w4.w,x4); }
  __syncthreads();
  for (int dj = 0; dj < (2 * kP) / 4; ++dj) { const int k = gid * ((2 * kP) / 4) + dj; wr_st(2*kP+k, 4*kP+k, 6*kP+k, 8*kP+k, 10*kP+k, 12*kP+k, 14*kP+k, k, 2*kP+k); }
  __syncthreads();
  #pragma unroll 2
  for (int k = 0; k < int(sp.st1_len); ++k) { const float4 x4 = LdF4(&st_buf[(int(sp.st1_beg)+k)*128 + j0]); const float4 w4 = c_pde.W_ir[int(sp.w1_off)+k]; Fma4(y0,w4.x,x4); Fma4(y1,w4.y,x4); Fma4(y2,w4.z,x4); Fma4(y3,w4.w,x4); }
  __syncthreads();
  for (int dj = 0; dj < (2 * kP) / 4; ++dj) { const int k = gid * ((2 * kP) / 4) + dj; wr_st(4*kP+k, 8*kP+k, 10*kP+k, 12*kP+k, 14*kP+k, 4*kP+k, 6*kP+k, 2*kP+k, k); }
  __syncthreads();
  #pragma unroll 2
  for (int k = 0; k < int(sp.st2_len); ++k) { const float4 x4 = LdF4(&st_buf[(int(sp.st2_beg)+k)*128 + j0]); const float4 w4 = c_pde.W_ir[int(sp.w2_off)+k]; Fma4(y0,w4.x,x4); Fma4(y1,w4.y,x4); Fma4(y2,w4.z,x4); Fma4(y3,w4.w,x4); }
  auto add4 = [&](int ch, float4 v) { float4 b4 = LdF4(&Bf_q[ch*128 + j0]); b4.x+=v.x; b4.y+=v.y; b4.z+=v.z; b4.w+=v.w; StF4(&Bf_q[ch*128 + j0], b4); };
  if (sp.half == 0) { const int c0 = int(sp.out_base); add4(c0, y0); add4(c0+1, y1); add4(c0+2, y2); if (sp.n_out == 4) add4(c0+3, y3); }
  __syncthreads();
  if (sp.half == 1) { const int c0 = int(sp.out_base); add4(c0, y0); add4(c0+1, y1); add4(c0+2, y2); add4(c0+3, y3); }
  __syncthreads();
  float bpp[kP]{}, bpm[kP]{}, bmp[2*kP]{}, bmm[2*kP]{};
  if (active) {
    const uint8_t t = ct_s[cell]; const float sgn_f = (t == 0) ? 1.0f : (t == 1 ? -1.0f : 0.0f);
    const int r_per = kMon / 4, r_beg = gid * r_per;
    #pragma unroll 1
    for (int dr = 0; dr < r_per; ++dr) {
      const int r = r_beg + dr;
      float v0 = (t == 2) ? c_pde.on_bemp[r] : c_pde.on_bocc[r], v1 = sgn_f * c_pde.on_bsgn[r], v2 = 0.0f, v3 = 0.0f;
      #pragma unroll
      for (int k = 0; k < kP; ++k) { v0 = fmaf(c_pde.on_Wpp[r][k], Q_s[k*128+cell], v0); v1 = fmaf(c_pde.on_Wpm[r][k], Q_s[(kP+k)*128+cell], v1); }
      #pragma unroll
      for (int k = 0; k < 2*kP; ++k) { v2 = fmaf(c_pde.on_Wmp[r][k], Q_s[(2*kP+k)*128+cell], v2); v3 = fmaf(c_pde.on_Wmm[r][k], Q_s[(4*kP+k)*128+cell], v3); }
      const float al4 = c_pde.on_al4[r];
      const float g0 = al4*FastTanh(v0+v1+v2+v3), g1 = al4*FastTanh(v0+v1-v2-v3), g2 = al4*FastTanh(v0-v1+v2-v3), g3 = al4*FastTanh(v0-v1-v2+v3);
      const float gpp = (g0+g1)+(g2+g3), gpm = (g0+g1)-(g2+g3), gmp = (g0-g1)+(g2-g3), gmm = (g0-g1)-(g2-g3);
      #pragma unroll
      for (int k = 0; k < kP; ++k) { bpp[k] = fmaf(c_pde.on_Wpp[r][k], gpp, bpp[k]); bpm[k] = fmaf(c_pde.on_Wpm[r][k], gpm, bpm[k]); }
      #pragma unroll
      for (int k = 0; k < 2*kP; ++k) { bmp[k] = fmaf(c_pde.on_Wmp[r][k], gmp, bmp[k]); bmm[k] = fmaf(c_pde.on_Wmm[r][k], gmm, bmm[k]); }
    }
  }
  for (int turn = 0; turn < 4; ++turn) {
    if (active && gid == turn) {
      #pragma unroll
      for (int k = 0; k < kP; ++k) { Bf_q[k*128+cell] += bpp[k]; Bf_q[(kP+k)*128+cell] += bpm[k]; }
      #pragma unroll
      for (int k = 0; k < 2*kP; ++k) { Bf_q[(2*kP+k)*128+cell] += bmp[k]; Bf_q[(4*kP+k)*128+cell] += bmm[k]; }
    }
    __syncthreads();
  }
}

template <int kS>
__device__ __forceinline__ void V3ComputeInvRms(SmemLayoutV3& sm, int gid, int cell, bool active) {
  constexpr int kH2Tot = kDtot / 2;
  constexpr int kPerG = (kH2Tot + 3) / 4;
  float s = 0.0f;
  if (active) {
    const uint32_t* row_u32 = reinterpret_cast<const uint32_t*>(sm.u.cat.X_s + cell * kDtot);
    #pragma unroll 2
    for (int i = 0; i < kPerG; ++i) {
      const int h2 = gid * kPerG + i;
      if (h2 < kH2Tot) {
        const float2 v = UnpackH2(row_u32[SwizH2(cell, h2)]);
        s = fmaf(v.x, v.x, fmaf(v.y, v.y, s));
      }
    }
  }
  sm.rms_p[gid][cell] = s;
  __syncthreads();
  if (gid == 0) {
    constexpr float kInvD = 1.0f / float(kDtot);
    const float tot = sm.rms_p[0][cell] + sm.rms_p[1][cell] + sm.rms_p[2][cell] + sm.rms_p[3][cell];
    sm.inv_rms[cell] = active ? FastRsqrt(fmaf(tot, kInvD, 1e-6f)) : 0.0f;
  }
  __syncthreads();
}

template <int kS>
__device__ __forceinline__ void V3StageLocal(
    const CoupledDevRuntime* __restrict__ rt, int st, SmemLayoutV3& sm, bool do_tether) {
  constexpr int kN = kS * kS;
  int tid = threadIdx.x; asm volatile("" : "+r"(tid));
  const StageDevPack* stg = &rt->stg[st]; asm volatile("" : "+l"(stg));
  const ConstStage2V3& cw = c_pde.stg[st];
  const uint8_t* __restrict__ nb_tbl = (kS == 11) ? rt->nb11 : rt->nb9;
  const int wid = tid >> 5, lane = tid & 31, gid = tid >> 7, cell = tid & 127;
  const bool active = (cell < kN);
  const int gid_m = lane >> 2, tg_m = lane & 3, mt = wid & 7, sq0 = mt * 16, ng = wid >> 3;
  const int r_lo = sq0 + gid_m, r_hi = r_lo + 8;
  constexpr int kNSlices = kDtot / 16, kNbE = kDeh / 8, kNbO = kDoh / 8;
  if (do_tether) {
    const int c_h2 = tid & 63, r_off = tid >> 6;
    if (c_h2 < kDtot / 2) {
      const int c0 = c_h2 * 2;
      const float a0 = cw.cat_alpha[c0], a1 = cw.cat_alpha[c0 + 1];
      #pragma unroll 1
      for (int r = r_off; r < kN; r += 8) {
        const int sw = SwizH2(r, c_h2);
        uint32_t* xp = reinterpret_cast<uint32_t*>(sm.u.cat.X_s + r * kDtot) + sw;
        const uint32_t* up = reinterpret_cast<const uint32_t*>(sm.u.cat.u_s + r * kDtot) + sw;
        const float2 xv = UnpackH2(*xp), uv = UnpackH2(*up);
        *xp = PackH2(fmaf(1.0f - a0, xv.x, a0 * uv.x), fmaf(1.0f - a1, xv.y, a1 * uv.y));
      }
    }
    __syncthreads();
  }
  V3ComputeInvRms<kS>(sm, gid, cell, active);
  const StageDevPack* wp = stg; asm volatile("" : "+l"(wp));
  __half* s_v = sm.u.cat.scr_u;
  float acc_e[kNbE][4]{}; float acc_o[kNbO][4]{};
  const uint8_t* __restrict__ nb2_tbl = (kS == 11) ? rt->nb11_r2 : rt->nb9_r2;
  #pragma unroll 1
  for (int sl = 0; sl < kNSlices; ++sl) {
    const StageDevPack* wpl = wp; asm volatile("" : "+l"(wpl));
    const int c_base = sl * 16;
    #pragma unroll 1
    for (int dc = 0; dc < 4; ++dc) {
      const int loc_k = gid * 4 + dc, xch = c_base + loc_k, sw_dst = SwizH(cell, loc_k);
      if (!active) {
        const __half hz = __float2half_rn(0.0f);
        for (int q = 0; q < 4; ++q) s_v[(q * 128 + cell) * 16 + sw_dst] = hz;
        continue;
      }
      const int kind = (xch < kDeh) ? 0 : (xch < kDe ? 1 : (xch < kDe + kDoh ? 2 : 3));
      const float g = cw.cat_g1[xch];
      auto ld_nx = [&](int nc) -> float { return __half2float(sm.u.cat.X_s[nc * kDtot + SwizH(nc, xch)]) * sm.inv_rms[nc]; };
      const float* dw = cw.dw_all + xch * 5;
      const float* dmp = cw.dr_mp_all + xch * 3;
      const float* dmm = cw.dr_mm_all + xch * 3;
      float ys = dw[0] * ld_nx(cell), ymp = 0.0f, ymm = 0.0f;
      { const float vp0 = ld_nx(int(__ldg(&nb_tbl[0 * 128 + cell]))), vm0 = ld_nx(int(__ldg(&nb_tbl[6 * 128 + cell])));
        const float vp1 = ld_nx(int(__ldg(&nb_tbl[1 * 128 + cell]))), vm1 = ld_nx(int(__ldg(&nb_tbl[7 * 128 + cell])));
        ys = fmaf(dw[1], (vp0 + vm0) + (vp1 + vm1), ys);
        ymp = fmaf(dmp[0], (vp0 - vm0) + (vp1 - vm1), ymp);
        ymm = fmaf(dmm[0], (vp0 - vm0) - (vp1 - vm1), ymm); }
      { const float vp2 = ld_nx(int(__ldg(&nb_tbl[2 * 128 + cell]))), vm2 = ld_nx(int(__ldg(&nb_tbl[8 * 128 + cell])));
        const float vp3 = ld_nx(int(__ldg(&nb_tbl[3 * 128 + cell]))), vm3 = ld_nx(int(__ldg(&nb_tbl[9 * 128 + cell])));
        ys = fmaf(dw[2], vp2 + vm2, fmaf(dw[3], vp3 + vm3, ys));
        ymp = fmaf(dmp[1], vp3 - vm3, ymp); ymm = fmaf(dmm[1], vp2 - vm2, ymm); }
      { const float vp4 = ld_nx(int(__ldg(&nb_tbl[4 * 128 + cell]))), vm4 = ld_nx(int(__ldg(&nb_tbl[10 * 128 + cell])));
        const float vp5 = ld_nx(int(__ldg(&nb_tbl[5 * 128 + cell]))), vm5 = ld_nx(int(__ldg(&nb_tbl[11 * 128 + cell])));
        ys = fmaf(dw[4], (vp4 + vm4) + (vp5 + vm5), ys);
        ymp = fmaf(dmp[2], (vp4 - vm4) - (vp5 - vm5), ymp);
        ymm = fmaf(dmm[2], (vp4 - vm4) + (vp5 - vm5), ymm); }
      { const float* dw2 = cw.dw2_all + xch * kR2Taps;
        ys = fmaf(dw2[0], (ld_nx(int(__ldg(&nb2_tbl[0 * 128 + cell]))) + ld_nx(int(__ldg(&nb2_tbl[1 * 128 + cell]))) + ld_nx(int(__ldg(&nb2_tbl[2 * 128 + cell]))) + ld_nx(int(__ldg(&nb2_tbl[3 * 128 + cell])))), ys);
        ys = fmaf(dw2[1], (ld_nx(int(__ldg(&nb2_tbl[4 * 128 + cell]))) + ld_nx(int(__ldg(&nb2_tbl[5 * 128 + cell])))), ys);
      }
      ys *= g; ymp *= g; ymm *= g;
      float vpp = 0.0f, vpm = 0.0f, vmp = 0.0f, vmm = 0.0f;
      if (kind == 0)      { vpp = ys; vmp = ymp; vmm = ymm; }
      else if (kind == 1) { vpm = ys; vmp = ymm; vmm = ymp; }
      else if (kind == 2) { vpp = ymp; vpm = ymm; vmp = ys; }
      else                { vpp = ymm; vpm = ymp; vmm = ys; }
      s_v[(0 * 128 + cell) * 16 + sw_dst] = __float2half_rn(vpp);
      s_v[(1 * 128 + cell) * 16 + sw_dst] = __float2half_rn(vpm);
      s_v[(2 * 128 + cell) * 16 + sw_dst] = __float2half_rn(vmp);
      s_v[(3 * 128 + cell) * 16 + sw_dst] = __float2half_rn(vmm);
    }
    __syncthreads();
    const bool do_e = (ng == 0) ? !(c_base >= kDeh && c_base + 16 <= kDe) : !(c_base + 16 <= kDeh);
    if (do_e) {
      uint32_t ae0, ae1, ae2, ae3;
      LoadMmaASwiz(s_v + ng * 128 * 16, 8, sq0, 0, gid_m, tg_m, ae0, ae1, ae2, ae3);
      #pragma unroll
      for (int nb = 0; nb < kNbE; ++nb) {
        uint32_t b0, b1;
        if (ng == 0) { LoadMmaB_FP16(wpl->pw_pp_h, nb * 8 + gid_m, c_base, 112, tg_m, b0, b1); }
        else         { LoadMmaB_FP16(wpl->pw_pm_h, nb * 8 + gid_m, c_base, 112, tg_m, b0, b1); }
        PtxMmaM16N8K16(acc_e[nb][0], acc_e[nb][1], acc_e[nb][2], acc_e[nb][3], ae0, ae1, ae2, ae3, b0, b1);
      }
    }
    const bool do_o = (ng == 0) ? !(c_base >= kDe + kDoh) : !(c_base >= kDe && c_base + 16 <= kDe + kDoh);
    if (do_o) {
      uint32_t ao0, ao1, ao2, ao3;
      LoadMmaASwiz(s_v + (2 + ng) * 128 * 16, 8, sq0, 0, gid_m, tg_m, ao0, ao1, ao2, ao3);
      #pragma unroll
      for (int nb = 0; nb < kNbO; ++nb) {
        uint32_t b0, b1;
        if (ng == 0) { LoadMmaB_FP16(wpl->pw_mp_h, nb * 8 + gid_m, c_base, 112, tg_m, b0, b1); }
        else         { LoadMmaB_FP16(wpl->pw_mm_h, nb * 8 + gid_m, c_base, 112, tg_m, b0, b1); }
        PtxMmaM16N8K16(acc_o[nb][0], acc_o[nb][1], acc_o[nb][2], acc_o[nb][3], ao0, ao1, ao2, ao3, b0, b1);
      }
    }
    __syncthreads();
  }
  auto add_res = [&](int h2_base, const float (&a)[4]) {
    const int c_h2 = h2_base + tg_m, c0 = c_h2 * 2;
    const float l0 = cw.ls1[c0], l1 = cw.ls1[c0 + 1];
    if (r_lo < kN) { uint32_t* p = reinterpret_cast<uint32_t*>(sm.u.cat.X_s + r_lo * kDtot) + SwizH2(r_lo, c_h2); const float2 x = UnpackH2(*p); *p = PackH2(fmaf(l0, a[0], x.x), fmaf(l1, a[1], x.y)); }
    if (r_hi < kN) { uint32_t* p = reinterpret_cast<uint32_t*>(sm.u.cat.X_s + r_hi * kDtot) + SwizH2(r_hi, c_h2); const float2 x = UnpackH2(*p); *p = PackH2(fmaf(l0, a[2], x.x), fmaf(l1, a[3], x.y)); }
  };
  const int e_h2 = (ng == 0) ? 0 : (kDeh / 2);
  const int o_h2 = (kDe / 2) + ((ng == 0) ? 0 : (kDoh / 2));
  #pragma unroll
  for (int nb = 0; nb < kNbE; ++nb) add_res(e_h2 + nb * 4, acc_e[nb]);
  #pragma unroll
  for (int nb = 0; nb < kNbO; ++nb) add_res(o_h2 + nb * 4, acc_o[nb]);
  __syncthreads();
}

template <int kS>
__device__ __forceinline__ void V3StageAttn(const CoupledDevRuntime* __restrict__ rt, int st, SmemLayoutV3& sm) {
  constexpr int kN = kS * kS;
  int tid = threadIdx.x; asm volatile("" : "+r"(tid));
  const StageDevPack* stg = &rt->stg[st]; asm volatile("" : "+l"(stg));
  const ConstStage2V3& cw = c_pde.stg[st];
  const int wid = tid >> 5, lane = tid & 31, gid = tid >> 7, cell = tid & 127;
  const bool active = (cell < kN);
  const int gid_m = lane >> 2, tg_m = lane & 3, mt = wid & 7, sq0 = mt * 16, ng = wid >> 3;
  const int r_lo = sq0 + gid_m, r_hi = r_lo + 8;
  constexpr int kNbE = kDeh / 8, kKcE = kDe / 16;
  V3ComputeInvRms<kS>(sm, gid, cell, active);
  const StageDevPack* wa = stg; asm volatile("" : "+l"(wa));
  constexpr int kTotHeads = 2 * kHp;
  __half* Q_s = sm.u.cat.scr_u;
  __half* K_s = Q_s + kTotHeads * 128 * kDh;
  __half* V_s = K_s + kTotHeads * 128 * kDh;
  const uint32_t sgn_mask = (ng == 1) ? 0x80008000u : 0u;
  const float ir_lo = (r_lo < kN) ? sm.inv_rms[r_lo] : 0.0f;
  const float ir_hi = (r_hi < kN) ? sm.inv_rms[r_hi] : 0.0f;
  #pragma unroll 1
  for (int h = 0; h < kHp; ++h) {
    float qkv_e[3][4]{};
    #pragma unroll 1
    for (int kc_i = 0; kc_i < kKcE; ++kc_i) {
      const int k0 = kc_i * 16;
      uint32_t a0, a1, a2, a3;
      LoadMmaASwiz(sm.u.cat.X_s, kDtot / 2, sq0, k0 >> 1, gid_m, tg_m, a0, a1, a2, a3);
      if (k0 < kDeh && k0 + 16 > kDeh) { a2 ^= sgn_mask; a3 ^= sgn_mask; }
      else if (k0 >= kDeh)             { a0 ^= sgn_mask; a1 ^= sgn_mask; a2 ^= sgn_mask; a3 ^= sgn_mask; }
      #pragma unroll
      for (int nb = 0; nb < 3; ++nb) {
        uint32_t b0, b1;
        LoadMmaB_FP16(wa->att_qkv_e_h, h * 24 + nb * 8 + gid_m, k0, 80, tg_m, b0, b1);
        PtxMmaM16N8K16(qkv_e[nb][0], qkv_e[nb][1], qkv_e[nb][2], qkv_e[nb][3], a0, a1, a2, a3, b0, b1);
      }
    }
    const int hid = ng * kHp + h;
    if (tg_m < 2) {
      *reinterpret_cast<uint32_t*>(Q_s + (hid * 128 + r_lo) * 4 + tg_m * 2) = PackH2(qkv_e[0][0] * ir_lo, qkv_e[0][1] * ir_lo);
      *reinterpret_cast<uint32_t*>(Q_s + (hid * 128 + r_hi) * 4 + tg_m * 2) = PackH2(qkv_e[0][2] * ir_hi, qkv_e[0][3] * ir_hi);
    } else {
      const int kc = (tg_m - 2) * 2;
      *reinterpret_cast<uint32_t*>(K_s + (hid * 128 + r_lo) * 4 + kc) = PackH2(qkv_e[0][0] * ir_lo, qkv_e[0][1] * ir_lo);
      *reinterpret_cast<uint32_t*>(K_s + (hid * 128 + r_hi) * 4 + kc) = PackH2(qkv_e[0][2] * ir_hi, qkv_e[0][3] * ir_hi);
    }
    #pragma unroll
    for (int blk_v = 0; blk_v < 2; ++blk_v) {
      const int d0 = blk_v * 8 + tg_m * 2;
      V_s[(hid * 16 + d0 + 0) * 128 + SwizVH(d0 + 0, r_lo)] = __float2half_rn(qkv_e[1 + blk_v][0] * ir_lo);
      V_s[(hid * 16 + d0 + 1) * 128 + SwizVH(d0 + 1, r_lo)] = __float2half_rn(qkv_e[1 + blk_v][1] * ir_lo);
      V_s[(hid * 16 + d0 + 0) * 128 + SwizVH(d0 + 0, r_hi)] = __float2half_rn(qkv_e[1 + blk_v][2] * ir_hi);
      V_s[(hid * 16 + d0 + 1) * 128 + SwizVH(d0 + 1, r_hi)] = __float2half_rn(qkv_e[1 + blk_v][3] * ir_hi);
    }
  }
  __syncthreads();
  // Universal 100%-warp-utilization FlashAttention-2: 2*Hp*8 tiles / 16 warps = EXACTLY kHp tiles/warp!
  uint32_t s0_0 = 0u, s0_1 = 0u, s0_2 = 0u, s0_3 = 0u;
  uint32_t s1_0 = 0u, s1_1 = 0u, s1_2 = 0u, s1_3 = 0u;
  uint32_t s2_0 = 0u, s2_1 = 0u, s2_2 = 0u, s2_3 = 0u;
  #pragma unroll 1
  for (int qi = 0; qi < kHp; ++qi) {
    const int t_idx = qi * 16 + wid;
    const int head_id = t_idx >> 3, q_tile = t_idx & 7;
    const int br_fa = head_id / kHp, h_fa = head_id % kHp;
    const int q_lo = q_tile * 16 + gid_m, q_hi = q_lo + 8;
    const int r_ql = (q_lo < kN) ? (q_lo / kS) : 0, c_ql = (q_lo < kN) ? (q_lo % kS) : 0;
    const int r_qh = (q_hi < kN) ? (q_hi / kS) : 0, c_qh = (q_hi < kN) ? (q_hi % kS) : 0;
    const uint2 ql_u = *reinterpret_cast<const uint2*>(Q_s + (head_id * 128 + q_lo) * 4);
    const uint2 qh_u = *reinterpret_cast<const uint2*>(Q_s + (head_id * 128 + q_hi) * 4);
    const float2 ql01 = UnpackH2(ql_u.x), ql23 = UnpackH2(ql_u.y);
    const float2 qh01 = UnpackH2(qh_u.x), qh23 = UnpackH2(qh_u.y);
    float mx_lo = -1e30f, mx_hi = -1e30f, zs_lo = 0.0f, zs_hi = 0.0f, o0[4]{}, o1[4]{};
    const float* blut = wa->bias_lut + (br_fa * kHp + h_fa) * 441;
    #pragma unroll 1
    for (int kb = 0; kb < kN; kb += 16) {
      const int j0 = kb + tg_m * 2, j1 = j0 + 1, j2 = j0 + 8, j3 = j0 + 9;
      auto score_k = [&](int j, float& sl, float& sh) {
        if (j < kN) {
          const uint2 ku = *reinterpret_cast<const uint2*>(K_s + (head_id * 128 + j) * 4);
          const float2 k01 = UnpackH2(ku.x), k23 = UnpackH2(ku.y);
          const int jr = j / kS, jc = j - jr * kS;
          sl = fmaf(ql01.x, k01.x, fmaf(ql01.y, k01.y, fmaf(ql23.x, k23.x, fmaf(ql23.y, k23.y, __ldg(&blut[(r_ql - jr + 10) * 21 + (c_ql - jc + 10)])))));
          sh = fmaf(qh01.x, k01.x, fmaf(qh01.y, k01.y, fmaf(qh23.x, k23.x, fmaf(qh23.y, k23.y, __ldg(&blut[(r_qh - jr + 10) * 21 + (c_qh - jc + 10)])))));
        } else { sl = -1e30f; sh = -1e30f; }
      };
      float sl0, sh0, sl1, sh1, sl2, sh2, sl3, sh3;
      score_k(j0, sl0, sh0); score_k(j1, sl1, sh1); score_k(j2, sl2, sh2); score_k(j3, sl3, sh3);
      float bmx_lo = fmaxf(fmaxf(sl0, sl1), fmaxf(sl2, sl3));
      float bmx_hi = fmaxf(fmaxf(sh0, sh1), fmaxf(sh2, sh3));
      bmx_lo = fmaxf(bmx_lo, __shfl_xor_sync(0xFFFFFFFFu, bmx_lo, 1)); bmx_lo = fmaxf(bmx_lo, __shfl_xor_sync(0xFFFFFFFFu, bmx_lo, 2));
      bmx_hi = fmaxf(bmx_hi, __shfl_xor_sync(0xFFFFFFFFu, bmx_hi, 1)); bmx_hi = fmaxf(bmx_hi, __shfl_xor_sync(0xFFFFFFFFu, bmx_hi, 2));
      const float nmx_lo = fmaxf(mx_lo, bmx_lo), nmx_hi = fmaxf(mx_hi, bmx_hi);
      if (kb > 0) {
        const float scl = FastExp2(mx_lo - nmx_lo), sch = FastExp2(mx_hi - nmx_hi);
        zs_lo *= scl; zs_hi *= sch;
        o0[0] *= scl; o0[1] *= scl; o0[2] *= sch; o0[3] *= sch; o1[0] *= scl; o1[1] *= scl; o1[2] *= sch; o1[3] *= sch;
      }
      mx_lo = nmx_lo; mx_hi = nmx_hi;
      const float pl0 = (j0 < kN) ? FastExp2(sl0 - mx_lo) : 0.0f, pl1 = (j1 < kN) ? FastExp2(sl1 - mx_lo) : 0.0f;
      const float pl2 = (j2 < kN) ? FastExp2(sl2 - mx_lo) : 0.0f, pl3 = (j3 < kN) ? FastExp2(sl3 - mx_lo) : 0.0f;
      const float ph0 = (j0 < kN) ? FastExp2(sh0 - mx_hi) : 0.0f, ph1 = (j1 < kN) ? FastExp2(sh1 - mx_hi) : 0.0f;
      const float ph2 = (j2 < kN) ? FastExp2(sh2 - mx_hi) : 0.0f, ph3 = (j3 < kN) ? FastExp2(sh3 - mx_hi) : 0.0f;
      float bzl = (pl0 + pl1) + (pl2 + pl3), bzh = (ph0 + ph1) + (ph2 + ph3);
      bzl += __shfl_xor_sync(0xFFFFFFFFu, bzl, 1); bzl += __shfl_xor_sync(0xFFFFFFFFu, bzl, 2);
      bzh += __shfl_xor_sync(0xFFFFFFFFu, bzh, 1); bzh += __shfl_xor_sync(0xFFFFFFFFu, bzh, 2);
      zs_lo += bzl; zs_hi += bzh;
      const uint32_t a0 = PackH2(pl0, pl1), a1 = PackH2(ph0, ph1), a2 = PackH2(pl2, pl3), a3 = PackH2(ph2, ph3);
      const int jh0 = SwizVH2(gid_m, (kb >> 1) + tg_m), jh1 = SwizVH2(gid_m, (kb >> 1) + tg_m + 4);
      const uint32_t* vp0 = reinterpret_cast<const uint32_t*>(V_s + (head_id * 16 + gid_m) * 128);
      const uint32_t* vp1 = reinterpret_cast<const uint32_t*>(V_s + (head_id * 16 + 8 + gid_m) * 128);
      PtxMmaM16N8K16(o0[0], o0[1], o0[2], o0[3], a0, a1, a2, a3, vp0[jh0], vp0[jh1]);
      PtxMmaM16N8K16(o1[0], o1[1], o1[2], o1[3], a0, a1, a2, a3, vp1[jh0], vp1[jh1]);
    }
    const float il = (q_lo < kN) ? (1.0f / fmaxf(zs_lo, 1e-12f)) : 0.0f;
    const float ih = (q_hi < kN) ? (1.0f / fmaxf(zs_hi, 1e-12f)) : 0.0f;
    const uint32_t p0 = PackH2(o0[0] * il, o0[1] * il), p1 = PackH2(o0[2] * ih, o0[3] * ih);
    const uint32_t p2 = PackH2(o1[0] * il, o1[1] * il), p3 = PackH2(o1[2] * ih, o1[3] * ih);
    if (qi == 0) { s0_0 = p0; s0_1 = p1; s0_2 = p2; s0_3 = p3; }
    else if (qi == 1) { s1_0 = p0; s1_1 = p1; s1_2 = p2; s1_3 = p3; }
    else if (qi == 2) { s2_0 = p0; s2_1 = p1; s2_2 = p2; s2_3 = p3; }
  }
  __syncthreads();
  __half* O_e = sm.u.cat.scr_u;
  { auto dump_o = [&](int qi_c, uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3) {
      const int t_idx = qi_c * 16 + wid, head_id = t_idx >> 3, q_tile = t_idx & 7;
      const int br_fa = head_id / kHp, h_fa = head_id % kHp;
      const int ql = q_tile * 16 + gid_m, qh = ql + 8;
      uint32_t* ol = reinterpret_cast<uint32_t*>(O_e + (br_fa * 128 + ql) * 48);
      uint32_t* oh = reinterpret_cast<uint32_t*>(O_e + (br_fa * 128 + qh) * 48);
      ol[SwizH2(ql, h_fa * 8 + tg_m)] = p0; oh[SwizH2(qh, h_fa * 8 + tg_m)] = p1;
      ol[SwizH2(ql, h_fa * 8 + 4 + tg_m)] = p2; oh[SwizH2(qh, h_fa * 8 + 4 + tg_m)] = p3;
    };
    dump_o(0, s0_0, s0_1, s0_2, s0_3);
    dump_o(1, s1_0, s1_1, s1_2, s1_3);
    dump_o(2, s2_0, s2_1, s2_2, s2_3);
  }
  __syncthreads();
  float out_e[kNbE][4]{};
  #pragma unroll 1
  for (int kc_i = 0; kc_i < 3; ++kc_i) {
    const StageDevPack* wal = wa; asm volatile("" : "+l"(wal));
    uint32_t a0, a1, a2, a3, ba0, ba1, ba2, ba3;
    LoadMmaASwiz(O_e, 24, sq0, kc_i * 8, gid_m, tg_m, a0, a1, a2, a3);
    LoadMmaASwiz(O_e + 128 * 48, 24, sq0, kc_i * 8, gid_m, tg_m, ba0, ba1, ba2, ba3);
    if (ng == 0) { a0 = HAdd2U32(a0, ba0); a1 = HAdd2U32(a1, ba1); a2 = HAdd2U32(a2, ba2); a3 = HAdd2U32(a3, ba3); }
    else         { a0 = HSub2U32(a0, ba0); a1 = HSub2U32(a1, ba1); a2 = HSub2U32(a2, ba2); a3 = HSub2U32(a3, ba3); }
    #pragma unroll
    for (int nb = 0; nb < kNbE; ++nb) {
      uint32_t b0, b1;
      if (ng == 0) { LoadMmaB_FP16(wal->att_Woe_pp_h, nb * 8 + gid_m, kc_i * 16, 48, tg_m, b0, b1); }
      else         { LoadMmaB_FP16(wal->att_Woe_pm_h, nb * 8 + gid_m, kc_i * 16, 48, tg_m, b0, b1); }
      PtxMmaM16N8K16(out_e[nb][0], out_e[nb][1], out_e[nb][2], out_e[nb][3], a0, a1, a2, a3, b0, b1);
    }
  }
  const int e_h2 = (ng == 0) ? 0 : (kDeh / 2);
  #pragma unroll
  for (int nb = 0; nb < kNbE; ++nb) {
    const int c_h2 = e_h2 + nb * 4 + tg_m, c0 = c_h2 * 2;
    const float l0 = cw.ls3[c0], l1 = cw.ls3[c0 + 1];
    if (r_lo < kN) { uint32_t* p = reinterpret_cast<uint32_t*>(sm.u.cat.X_s + r_lo * kDtot) + SwizH2(r_lo, c_h2); const float2 x = UnpackH2(*p); *p = PackH2(fmaf(l0, out_e[nb][0], x.x), fmaf(l1, out_e[nb][1], x.y)); }
    if (r_hi < kN) { uint32_t* p = reinterpret_cast<uint32_t*>(sm.u.cat.X_s + r_hi * kDtot) + SwizH2(r_hi, c_h2); const float2 x = UnpackH2(*p); *p = PackH2(fmaf(l0, out_e[nb][2], x.x), fmaf(l1, out_e[nb][3], x.y)); }
  }
  __syncthreads();
}

template <int kS>
__device__ __forceinline__ void V3StageMlp(const CoupledDevRuntime* __restrict__ rt, int st, SmemLayoutV3& sm) {
  constexpr int kN = kS * kS;
  int tid = threadIdx.x; asm volatile("" : "+r"(tid));
  const StageDevPack* stg = &rt->stg[st]; asm volatile("" : "+l"(stg));
  const ConstStage2V3& cw = c_pde.stg[st];
  const int wid = tid >> 5, lane = tid & 31, gid = tid >> 7, cell = tid & 127;
  const bool active = (cell < kN);
  const int gid_m = lane >> 2, tg_m = lane & 3, mt = wid & 7, sq0 = mt * 16, ng = wid >> 3;
  const int r_lo = sq0 + gid_m, r_hi = r_lo + 8;
  constexpr int kNbE = kDeh / 8, kNbO = kDoh / 8, kKcE = kDe / 16, kKcO = kDo / 16;
  V3ComputeInvRms<kS>(sm, gid, cell, active);
  const StageDevPack* wm = stg; asm volatile("" : "+l"(wm));
  constexpr float kInvN = 1.0f / float(kN);
  const int j0 = lane * 4;
  const float4 r4 = LdF4(&sm.inv_rms[j0]);
  #pragma unroll 1
  for (int c = wid; c < kDtot; c += 16) {
    const float g = cw.cat_g2[c];
    const float v0 = (j0 + 0 < kN) ? (__half2float(sm.u.cat.X_s[(j0 + 0) * kDtot + SwizH(j0 + 0, c)]) * r4.x * g) : 0.0f;
    const float v1 = (j0 + 1 < kN) ? (__half2float(sm.u.cat.X_s[(j0 + 1) * kDtot + SwizH(j0 + 1, c)]) * r4.y * g) : 0.0f;
    const float v2 = (j0 + 2 < kN) ? (__half2float(sm.u.cat.X_s[(j0 + 2) * kDtot + SwizH(j0 + 2, c)]) * r4.z * g) : 0.0f;
    const float v3 = (j0 + 3 < kN) ? (__half2float(sm.u.cat.X_s[(j0 + 3) * kDtot + SwizH(j0 + 3, c)]) * r4.w * g) : 0.0f;
    float s1 = (v0 + v1) + (v2 + v3), s2 = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) { s1 += __shfl_down_sync(0xFFFFFFFFu, s1, off); s2 += __shfl_down_sync(0xFFFFFFFFu, s2, off); }
    if (lane == 0) {
      if (c < kDeh) { sm.ctx_pp[c] = s1 * kInvN; sm.ctx_pp[kDeh + c] = sqrtf(s2 * kInvN + 1e-6f); }
      else if (c < kDe) { sm.ctx_pm[c - kDeh] = s1 * kInvN; sm.ctx_pp[2 * kDeh + (c - kDeh)] = sqrtf(s2 * kInvN + 1e-6f); }
      else { sm.ctx_pp[3 * kDeh + (c - kDe)] = sqrtf(s2 * kInvN + 1e-6f); }
    }
  }
  __syncthreads();
  if (tid < kSeR) {
    float a = 0.0f;
    #pragma unroll 4
    for (int c = 0; c < kCpp; ++c) a = fmaf(__ldg(&wm->se_W1pp[tid * kCpp + c]), sm.ctx_pp[c], a);
    sm.se_h[tid] = a;
  } else if (tid >= 32 && tid < 32 + kSePmR) {
    const int r = tid - 32; float a = 0.0f;
    #pragma unroll 4
    for (int c = 0; c < kDeh; ++c) a = fmaf(__ldg(&wm->se_W1pm[r * kDeh + c]), sm.ctx_pm[c], a);
    sm.se_h_pm[r] = a;
  }
  __syncthreads();
  if (tid < kCpp) {
    float a = __ldg(&wm->se_bpp[tid]);
    #pragma unroll 4
    for (int c = 0; c < kSeR; ++c) a = fmaf(__ldg(&wm->se_W2pp[tid * kSeR + c]), sm.se_h[c], a);
    if (tid < 2 * kDeh) sm.se_s[tid] = (1.0f + a) * cw.cat_g2[tid];
    else if (tid < 3 * kDeh) sm.se_b[tid - 2 * kDeh] = a;
    else { const int xc = kDe + (tid - 3 * kDeh); sm.se_s[xc] = (1.0f + a) * cw.cat_g2[xc]; }
  } else if (tid >= 160 && tid < 160 + kDeh) {
    const int r = tid - 160; float a = 0.0f;
    #pragma unroll 4
    for (int c = 0; c < kSePmR; ++c) a = fmaf(__ldg(&wm->se_W2pm[r * kSePmR + c]), sm.se_h_pm[c], a);
    sm.se_b[kDeh + r] = a;
  }
  __syncthreads();
  __half* X_se = sm.u.cat.scr_u;
  float*  mrg  = reinterpret_cast<float*>(sm.u.cat.scr_u + 128 * kDtot);
  { const int c_h2 = tid & 63, r_off = tid >> 6;
    if (c_h2 < kDtot / 2) {
      const int c0 = c_h2 * 2;
      const float s0 = sm.se_s[c0], s1 = sm.se_s[c0 + 1], b0 = (c0 < kDe) ? sm.se_b[c0] : 0.0f, b1 = (c0 < kDe) ? sm.se_b[c0 + 1] : 0.0f;
      #pragma unroll 1
      for (int r = r_off; r < 128; r += 8) {
        const int sw = SwizH2(r, c_h2);
        uint32_t* dp = reinterpret_cast<uint32_t*>(X_se + r * kDtot) + sw;
        if (r < kN) { const float ir = sm.inv_rms[r]; const float2 xv = UnpackH2(*(reinterpret_cast<const uint32_t*>(sm.u.cat.X_s + r * kDtot) + sw)); *dp = PackH2Clamp(fmaf(xv.x * ir, s0, b0), fmaf(xv.y * ir, s1, b1)); }
        else *dp = 0u;
      }
    }
  }
  __syncthreads();
  auto merge_slab2 = [&](int c_h2_base, bool is_sub, const float (&t0)[4], const float (&t1)[4], bool has_t1) {
    if (ng == 0) {
      mrg[r_lo * 16 + tg_m * 2 + 0] = t0[0]; mrg[r_lo * 16 + tg_m * 2 + 1] = t0[1];
      mrg[r_hi * 16 + tg_m * 2 + 0] = t0[2]; mrg[r_hi * 16 + tg_m * 2 + 1] = t0[3];
      if (has_t1) {
        mrg[r_lo * 16 + 8 + tg_m * 2 + 0] = t1[0]; mrg[r_lo * 16 + 8 + tg_m * 2 + 1] = t1[1];
        mrg[r_hi * 16 + 8 + tg_m * 2 + 0] = t1[2]; mrg[r_hi * 16 + 8 + tg_m * 2 + 1] = t1[3];
      }
    }
    __syncthreads();
    if (ng == 1) {
      auto apply_one = [&](int slab_off, int c_h2, const float (&tb)[4]) {
        const int c0 = c_h2 * 2;
        const float l0 = cw.ls2[c0], l1 = cw.ls2[c0 + 1];
        if (r_lo < kN) {
          const float a0 = mrg[r_lo * 16 + slab_off + tg_m * 2], a1 = mrg[r_lo * 16 + slab_off + tg_m * 2 + 1];
          const float d0 = is_sub ? (a0 - tb[0]) : (a0 + tb[0]), d1 = is_sub ? (a1 - tb[1]) : (a1 + tb[1]);
          uint32_t* p = reinterpret_cast<uint32_t*>(sm.u.cat.X_s + r_lo * kDtot) + SwizH2(r_lo, c_h2);
          const float2 x = UnpackH2(*p); *p = PackH2(fmaf(l0, d0, x.x), fmaf(l1, d1, x.y));
        }
        if (r_hi < kN) {
          const float a0 = mrg[r_hi * 16 + slab_off + tg_m * 2], a1 = mrg[r_hi * 16 + slab_off + tg_m * 2 + 1];
          const float d0 = is_sub ? (a0 - tb[2]) : (a0 + tb[2]), d1 = is_sub ? (a1 - tb[3]) : (a1 + tb[3]);
          uint32_t* p = reinterpret_cast<uint32_t*>(sm.u.cat.X_s + r_hi * kDtot) + SwizH2(r_hi, c_h2);
          const float2 x = UnpackH2(*p); *p = PackH2(fmaf(l0, d0, x.x), fmaf(l1, d1, x.y));
        }
      };
      apply_one(0, c_h2_base + tg_m, t0);
      if (has_t1) apply_one(8, c_h2_base + 4 + tg_m, t1);
    }
    __syncthreads();
  };
  uint32_t og_0_0 = 0u, og_0_1 = 0u, og_0_2 = 0u, og_0_3 = 0u;
  uint32_t og_1_0 = 0u, og_1_1 = 0u, og_1_2 = 0u, og_1_3 = 0u;
  uint32_t og_2_0 = 0u, og_2_1 = 0u, og_2_2 = 0u, og_2_3 = 0u;
  uint32_t og_3_0 = 0u, og_3_1 = 0u, og_3_2 = 0u, og_3_3 = 0u;
  { int tid_o = threadIdx.x; asm volatile("" : "+r"(tid_o));
    const int wid_o = tid_o >> 5, lane_o = tid_o & 31, gid_o = lane_o >> 2, tg_o = lane_o & 3;
    const int sq0_o = (wid_o & 7) * 16, ng_o = wid_o >> 3;
    const uint32_t sgn_o = (ng_o == 1) ? 0x80008000u : 0u;
    const StageDevPack* wo = &rt->stg[st]; asm volatile("" : "+l"(wo));
    float res_mp[kNbO][4]{}, res_mm[kNbO][4]{};
    #pragma unroll 1
    for (int mc = 0; mc < 4; ++mc) {
      const StageDevPack* wol = wo; asm volatile("" : "+l"(wol));
      const int m0 = mc * 16;
      auto eval_o8 = [&](int m_off, uint32_t& ho_lo, uint32_t& ho_hi, uint32_t& ou_lo, uint32_t& ou_hi, uint32_t& og_lo, uint32_t& og_hi) {
        if (m_off >= kMo) { ho_lo = ho_hi = ou_lo = ou_hi = og_lo = og_hi = 0u; return; }
        float gv[4]{}, uv[4]{};
        #pragma unroll 1
        for (int kc_i = 0; kc_i < kKcE; ++kc_i) {
          const int k0 = kc_i * 16; uint32_t a0, a1, a2, a3, b0, b1;
          LoadMmaASwiz(X_se, kDtot / 2, sq0_o, k0 >> 1, gid_o, tg_o, a0, a1, a2, a3);
          if (k0 < kDeh && k0 + 16 > kDeh) { a2 ^= sgn_o; a3 ^= sgn_o; }
          else if (k0 >= kDeh)             { a0 ^= sgn_o; a1 ^= sgn_o; a2 ^= sgn_o; a3 ^= sgn_o; }
          LoadMmaB_FP16(wol->cb_Wgo_h, m_off + gid_o, k0, 80, tg_o, b0, b1);
          PtxMmaM16N8K16(gv[0], gv[1], gv[2], gv[3], a0, a1, a2, a3, b0, b1);
        }
        #pragma unroll 1
        for (int kc_i = 0; kc_i < kKcO; ++kc_i) {
          const int k0 = kc_i * 16; uint32_t a0, a1, a2, a3, b0, b1;
          LoadMmaASwiz(X_se, kDtot / 2, sq0_o, (kDe + k0) >> 1, gid_o, tg_o, a0, a1, a2, a3);
          if (k0 < kDoh && k0 + 16 > kDoh) { a2 ^= sgn_o; a3 ^= sgn_o; }
          else if (k0 >= kDoh)             { a0 ^= sgn_o; a1 ^= sgn_o; a2 ^= sgn_o; a3 ^= sgn_o; }
          LoadMmaB_FP16(wol->cb_Wuo_h, m_off + gid_o, k0, 32, tg_o, b0, b1);
          PtxMmaM16N8K16(uv[0], uv[1], uv[2], uv[3], a0, a1, a2, a3, b0, b1);
        }
        const int ma = m_off + tg_o * 2, mb = ma + 1;
        const float ca1 = cw.cb_co[ma * 2], ca2 = cw.cb_co[ma * 2 + 1];
        const float cb1 = cw.cb_co[mb * 2], cb2 = cw.cb_co[mb * 2 + 1];
        const float ka = cw.cb_mko4[ma], kb = cw.cb_mko4[mb];
        const float aka = cw.cb_ako[ma], akb = cw.cb_ako[mb];
        const float g02 = gv[0]*gv[0], g12 = gv[1]*gv[1], g22 = gv[2]*gv[2], g32 = gv[3]*gv[3];
        const float u02 = uv[0]*uv[0], u12 = uv[1]*uv[1], u22 = uv[2]*uv[2], u32 = uv[3]*uv[3];
        const float w0 = ka * FastRsqrt(fmaf(aka, g02*u02, 1.0f)), w1 = kb * FastRsqrt(fmaf(akb, g12*u12, 1.0f));
        const float w2 = ka * FastRsqrt(fmaf(aka, g22*u22, 1.0f)), w3 = kb * FastRsqrt(fmaf(akb, g32*u32, 1.0f));
        ho_lo = PackH2Clamp((gv[0]*fmaf(ca2, gv[0], ca1))*uv[0], (gv[1]*fmaf(cb2, gv[1], cb1))*uv[1]);
        ho_hi = PackH2Clamp((gv[2]*fmaf(ca2, gv[2], ca1))*uv[2], (gv[3]*fmaf(cb2, gv[3], cb1))*uv[3]);
        ou_lo = PackH2Clamp((w0*g02)*uv[0], (w1*g12)*uv[1]); ou_hi = PackH2Clamp((w2*g22)*uv[2], (w3*g32)*uv[3]);
        og_lo = PackH2Clamp((w0*u02)*gv[0], (w1*u12)*gv[1]); og_hi = PackH2Clamp((w2*u22)*gv[2], (w3*u32)*gv[3]);
      };
      uint32_t ha0, ha1, ha2, ha3, ou0, ou1, ou2, ou3, g0, g1, g2, g3;
      eval_o8(m0, ha0, ha1, ou0, ou1, g0, g1); eval_o8(m0 + 8, ha2, ha3, ou2, ou3, g2, g3);
      if (mc == 0) { og_0_0 = g0; og_0_1 = g1; og_0_2 = g2; og_0_3 = g3; }
      else if (mc == 1) { og_1_0 = g0; og_1_1 = g1; og_1_2 = g2; og_1_3 = g3; }
      else if (mc == 2) { og_2_0 = g0; og_2_1 = g1; og_2_2 = g2; og_2_3 = g3; }
      else if (mc == 3) { og_3_0 = g0; og_3_1 = g1; og_3_2 = g2; og_3_3 = g3; }
      asm volatile("" : "+l"(wol));
      #pragma unroll
      for (int nb = 0; nb < kNbO; ++nb) {
        uint32_t b0, b1;
        LoadMmaB_FP16(wol->cb_Wdo_mp_h, nb * 8 + gid_o, m0, 64, tg_o, b0, b1); PtxMmaM16N8K16(res_mp[nb][0], res_mp[nb][1], res_mp[nb][2], res_mp[nb][3], ha0, ha1, ha2, ha3, b0, b1);
        LoadMmaB_FP16(wol->cb_Wdo_mm_h, nb * 8 + gid_o, m0, 64, tg_o, b0, b1); PtxMmaM16N8K16(res_mm[nb][0], res_mm[nb][1], res_mm[nb][2], res_mm[nb][3], ha0, ha1, ha2, ha3, b0, b1);
      }
      asm volatile("" : "+l"(wol));
      #pragma unroll
      for (int nb = 0; nb < kNbO; ++nb) {
        uint32_t b0, b1;
        LoadMmaB_FP16(wol->phi4_Wuo_mp_h, nb * 8 + gid_o, m0, 64, tg_o, b0, b1); PtxMmaM16N8K16(res_mp[nb][0], res_mp[nb][1], res_mp[nb][2], res_mp[nb][3], ou0, ou1, ou2, ou3, b0, b1);
        LoadMmaB_FP16(wol->phi4_Wuo_mm_h, nb * 8 + gid_o, m0, 64, tg_o, b0, b1); PtxMmaM16N8K16(res_mm[nb][0], res_mm[nb][1], res_mm[nb][2], res_mm[nb][3], ou0, ou1, ou2, ou3, b0, b1);
      }
    }
    #pragma unroll
    for (int nb = 0; nb < kNbO; nb += 2) merge_slab2(kDe / 2 + nb * 4, false, res_mp[nb], res_mp[(nb + 1 < kNbO) ? (nb + 1) : nb], nb + 1 < kNbO);
    #pragma unroll
    for (int nb = 0; nb < kNbO; nb += 2) merge_slab2(kDe / 2 + kDoh / 2 + nb * 4, true, res_mm[nb], res_mm[(nb + 1 < kNbO) ? (nb + 1) : nb], nb + 1 < kNbO);
  }
  { int tid_e = threadIdx.x; asm volatile("" : "+r"(tid_e));
    const int wid_e = tid_e >> 5, lane_e = tid_e & 31, gid_e = lane_e >> 2, tg_e = lane_e & 3;
    const int sq0_e = (wid_e & 7) * 16, ng_e = wid_e >> 3;
    const uint32_t sgn_e = (ng_e == 1) ? 0x80008000u : 0u;
    const StageDevPack* wc = &rt->stg[st]; asm volatile("" : "+l"(wc));
    float res_pp[kNbE][4]{}, res_pm[kNbE][4]{};
    auto accum_og = [&](int m0, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
      #pragma unroll
      for (int nb = 0; nb < kNbE; ++nb) {
        uint32_t b0, b1;
        LoadMmaB_FP16(wc->phi4_Wgo_pp_h, nb * 8 + gid_e, m0, 64, tg_e, b0, b1); PtxMmaM16N8K16(res_pp[nb][0], res_pp[nb][1], res_pp[nb][2], res_pp[nb][3], a0, a1, a2, a3, b0, b1);
        LoadMmaB_FP16(wc->phi4_Wgo_pm_h, nb * 8 + gid_e, m0, 64, tg_e, b0, b1); PtxMmaM16N8K16(res_pm[nb][0], res_pm[nb][1], res_pm[nb][2], res_pm[nb][3], a0, a1, a2, a3, b0, b1);
      }
    };
    accum_og(0, og_0_0, og_0_1, og_0_2, og_0_3);
    accum_og(16, og_1_0, og_1_1, og_1_2, og_1_3);
    accum_og(32, og_2_0, og_2_1, og_2_2, og_2_3);
    accum_og(48, og_3_0, og_3_1, og_3_2, og_3_3);
    #pragma unroll 1
    for (int m0 = 0; m0 < kMePad; m0 += 16) {
      const StageDevPack* wcl = wc; asm volatile("" : "+l"(wcl));
      auto eval_e8 = [&](int m_off, uint32_t& he_lo, uint32_t& he_hi, uint32_t& eu_lo, uint32_t& eu_hi, uint32_t& eg_lo, uint32_t& eg_hi) {
        if (m_off >= kMe) { he_lo = he_hi = eu_lo = eu_hi = eg_lo = eg_hi = 0u; return; }
        float gv[4]{}, uv[4]{};
        #pragma unroll 1
        for (int kc_i = 0; kc_i < kKcE; ++kc_i) {
          const int k0 = kc_i * 16; uint32_t a0, a1, a2, a3, b0, b1;
          LoadMmaASwiz(X_se, kDtot / 2, sq0_e, k0 >> 1, gid_e, tg_e, a0, a1, a2, a3);
          if (k0 < kDeh && k0 + 16 > kDeh) { a2 ^= sgn_e; a3 ^= sgn_e; }
          else if (k0 >= kDeh)             { a0 ^= sgn_e; a1 ^= sgn_e; a2 ^= sgn_e; a3 ^= sgn_e; }
          LoadMmaB_FP16(wcl->cb_Wge_h, m_off + gid_e, k0, 80, tg_e, b0, b1); PtxMmaM16N8K16(gv[0], gv[1], gv[2], gv[3], a0, a1, a2, a3, b0, b1);
          LoadMmaB_FP16(wcl->cb_Wue_h, m_off + gid_e, k0, 80, tg_e, b0, b1); PtxMmaM16N8K16(uv[0], uv[1], uv[2], uv[3], a0, a1, a2, a3, b0, b1);
        }
        const int ma = m_off + tg_e * 2, mb = ma + 1;
        const float ca1 = cw.cb_ce[ma * 2], ca2 = cw.cb_ce[ma * 2 + 1];
        const float cb1 = cw.cb_ce[mb * 2], cb2 = cw.cb_ce[mb * 2 + 1];
        const float ka = cw.cb_mke4[ma], kb = cw.cb_mke4[mb];
        const float aka = cw.cb_ake[ma], akb = cw.cb_ake[mb];
        const float g02 = gv[0]*gv[0], g12 = gv[1]*gv[1], g22 = gv[2]*gv[2], g32 = gv[3]*gv[3];
        const float u02 = uv[0]*uv[0], u12 = uv[1]*uv[1], u22 = uv[2]*uv[2], u32 = uv[3]*uv[3];
        const float w0 = ka * FastRsqrt(fmaf(aka, g02*u02, 1.0f)), w1 = kb * FastRsqrt(fmaf(akb, g12*u12, 1.0f));
        const float w2 = ka * FastRsqrt(fmaf(aka, g22*u22, 1.0f)), w3 = kb * FastRsqrt(fmaf(akb, g32*u32, 1.0f));
        he_lo = PackH2Clamp((gv[0]*fmaf(ca2, gv[0], ca1))*uv[0], (gv[1]*fmaf(cb2, gv[1], cb1))*uv[1]);
        he_hi = PackH2Clamp((gv[2]*fmaf(ca2, gv[2], ca1))*uv[2], (gv[3]*fmaf(cb2, gv[3], cb1))*uv[3]);
        eu_lo = PackH2Clamp((w0*g02)*uv[0], (w1*g12)*uv[1]); eu_hi = PackH2Clamp((w2*g22)*uv[2], (w3*g32)*uv[3]);
        eg_lo = PackH2Clamp((w0*u02)*gv[0], (w1*u12)*gv[1]); eg_hi = PackH2Clamp((w2*u22)*gv[2], (w3*u32)*gv[3]);
      };
      uint32_t ha0, ha1, ha2, ha3, eu0, eu1, eu2, eu3, eg0, eg1, eg2, eg3;
      eval_e8(m0, ha0, ha1, eu0, eu1, eg0, eg1); eval_e8(m0 + 8, ha2, ha3, eu2, eu3, eg2, eg3);
      asm volatile("" : "+l"(wcl));
      #pragma unroll
      for (int nb = 0; nb < kNbE; ++nb) {
        uint32_t b0, b1;
        LoadMmaB_FP16(wcl->cb_Wde_pp_h, nb * 8 + gid_e, m0, 224, tg_e, b0, b1); PtxMmaM16N8K16(res_pp[nb][0], res_pp[nb][1], res_pp[nb][2], res_pp[nb][3], ha0, ha1, ha2, ha3, b0, b1);
        LoadMmaB_FP16(wcl->cb_Wde_pm_h, nb * 8 + gid_e, m0, 224, tg_e, b0, b1); PtxMmaM16N8K16(res_pm[nb][0], res_pm[nb][1], res_pm[nb][2], res_pm[nb][3], ha0, ha1, ha2, ha3, b0, b1);
      }
      asm volatile("" : "+l"(wcl));
      #pragma unroll
      for (int nb = 0; nb < kNbE; ++nb) {
        uint32_t b0, b1;
        LoadMmaB_FP16(wcl->phi4_Wue_pp_h, nb * 8 + gid_e, m0, 224, tg_e, b0, b1); PtxMmaM16N8K16(res_pp[nb][0], res_pp[nb][1], res_pp[nb][2], res_pp[nb][3], eu0, eu1, eu2, eu3, b0, b1);
        LoadMmaB_FP16(wcl->phi4_Wue_pm_h, nb * 8 + gid_e, m0, 224, tg_e, b0, b1); PtxMmaM16N8K16(res_pm[nb][0], res_pm[nb][1], res_pm[nb][2], res_pm[nb][3], eu0, eu1, eu2, eu3, b0, b1);
      }
      asm volatile("" : "+l"(wcl));
      #pragma unroll
      for (int nb = 0; nb < kNbE; ++nb) {
        uint32_t b0, b1;
        LoadMmaB_FP16(wcl->phi4_Wge_pp_h, nb * 8 + gid_e, m0, 224, tg_e, b0, b1); PtxMmaM16N8K16(res_pp[nb][0], res_pp[nb][1], res_pp[nb][2], res_pp[nb][3], eg0, eg1, eg2, eg3, b0, b1);
        LoadMmaB_FP16(wcl->phi4_Wge_pm_h, nb * 8 + gid_e, m0, 224, tg_e, b0, b1); PtxMmaM16N8K16(res_pm[nb][0], res_pm[nb][1], res_pm[nb][2], res_pm[nb][3], eg0, eg1, eg2, eg3, b0, b1);
      }
    }
    #pragma unroll 1
    for (int m0 = 0; m0 < kMooPad; m0 += 16) {
      const StageDevPack* wcl = wc; asm volatile("" : "+l"(wcl));
      auto eval_oo8 = [&](int m_off, uint32_t& ho_lo, uint32_t& ho_hi) {
        if (m_off >= kMoo) { ho_lo = ho_hi = 0u; return; }
        float v1[4]{}, v2[4]{};
        #pragma unroll 1
        for (int kc_i = 0; kc_i < kKcO; ++kc_i) {
          const int k0 = kc_i * 16; uint32_t a0, a1, a2, a3, b0, b1;
          LoadMmaASwiz(X_se, kDtot / 2, sq0_e, (kDe + k0) >> 1, gid_e, tg_e, a0, a1, a2, a3);
          if (k0 < kDoh && k0 + 16 > kDoh) { a2 ^= sgn_e; a3 ^= sgn_e; }
          else if (k0 >= kDoh)             { a0 ^= sgn_e; a1 ^= sgn_e; a2 ^= sgn_e; a3 ^= sgn_e; }
          LoadMmaB_FP16(wcl->oo_W1_h, m_off + gid_e, k0, 32, tg_e, b0, b1); PtxMmaM16N8K16(v1[0], v1[1], v1[2], v1[3], a0, a1, a2, a3, b0, b1);
          LoadMmaB_FP16(wcl->oo_W2_h, m_off + gid_e, k0, 32, tg_e, b0, b1); PtxMmaM16N8K16(v2[0], v2[1], v2[2], v2[3], a0, a1, a2, a3, b0, b1);
        }
        ho_lo = PackH2Clamp(v1[0]*v2[0], v1[1]*v2[1]); ho_hi = PackH2Clamp(v1[2]*v2[2], v1[3]*v2[3]);
      };
      uint32_t oo0, oo1, oo2, oo3; eval_oo8(m0, oo0, oo1); eval_oo8(m0 + 8, oo2, oo3);
      asm volatile("" : "+l"(wcl));
      #pragma unroll
      for (int nb = 0; nb < kNbE; ++nb) {
        uint32_t b0, b1;
        LoadMmaB_FP16(wcl->oo_Wpp_h, nb * 8 + gid_e, m0, 48, tg_e, b0, b1); PtxMmaM16N8K16(res_pp[nb][0], res_pp[nb][1], res_pp[nb][2], res_pp[nb][3], oo0, oo1, oo2, oo3, b0, b1);
        LoadMmaB_FP16(wcl->oo_Wpm_h, nb * 8 + gid_e, m0, 48, tg_e, b0, b1); PtxMmaM16N8K16(res_pm[nb][0], res_pm[nb][1], res_pm[nb][2], res_pm[nb][3], oo0, oo1, oo2, oo3, b0, b1);
      }
    }
    // X_se is now dead -> reuse full scr_u (128 * kMrgBigF floats) to merge ALL kNbE tiles in 1 barrier pair per branch!
    __syncthreads();
    constexpr int kMrgBigTiles = (kScrHalfs / 256) / 8;
    constexpr int kMrgChunk = (kNbE < kMrgBigTiles) ? kNbE : kMrgBigTiles;
    constexpr int kMrgStride = kMrgChunk * 8;
    const int r_lo_e = sq0_e + gid_e, r_hi_e = r_lo_e + 8;
    float* mrg_big = reinterpret_cast<float*>(sm.u.cat.scr_u);
    auto merge_even_all = [&](int h2_base, bool is_sub, const float (&res)[kNbE][4]) {
      #pragma unroll
      for (int nb0 = 0; nb0 < kNbE; nb0 += kMrgChunk) {
        if (ng_e == 0) {
          #pragma unroll
          for (int d = 0; d < kMrgChunk; ++d) if (nb0 + d < kNbE) {
            mrg_big[r_lo_e * kMrgStride + d * 8 + tg_e * 2 + 0] = res[nb0 + d][0];
            mrg_big[r_lo_e * kMrgStride + d * 8 + tg_e * 2 + 1] = res[nb0 + d][1];
            mrg_big[r_hi_e * kMrgStride + d * 8 + tg_e * 2 + 0] = res[nb0 + d][2];
            mrg_big[r_hi_e * kMrgStride + d * 8 + tg_e * 2 + 1] = res[nb0 + d][3];
          }
        }
        __syncthreads();
        if (ng_e == 1) {
          #pragma unroll
          for (int d = 0; d < kMrgChunk; ++d) if (nb0 + d < kNbE) {
            const int nb = nb0 + d;
            const int c_h2 = h2_base + nb * 4 + tg_e, c0 = c_h2 * 2;
            const float l0 = cw.ls2[c0], l1 = cw.ls2[c0 + 1];
            if (r_lo_e < kN) {
              const float a0 = mrg_big[r_lo_e * kMrgStride + d * 8 + tg_e * 2 + 0];
              const float a1 = mrg_big[r_lo_e * kMrgStride + d * 8 + tg_e * 2 + 1];
              const float d0 = is_sub ? (a0 - res[nb][0]) : (a0 + res[nb][0]);
              const float d1 = is_sub ? (a1 - res[nb][1]) : (a1 + res[nb][1]);
              uint32_t* p = reinterpret_cast<uint32_t*>(sm.u.cat.X_s + r_lo_e * kDtot) + SwizH2(r_lo_e, c_h2);
              const float2 x = UnpackH2(*p); *p = PackH2(fmaf(l0, d0, x.x), fmaf(l1, d1, x.y));
            }
            if (r_hi_e < kN) {
              const float a0 = mrg_big[r_hi_e * kMrgStride + d * 8 + tg_e * 2 + 0];
              const float a1 = mrg_big[r_hi_e * kMrgStride + d * 8 + tg_e * 2 + 1];
              const float d0 = is_sub ? (a0 - res[nb][2]) : (a0 + res[nb][2]);
              const float d1 = is_sub ? (a1 - res[nb][3]) : (a1 + res[nb][3]);
              uint32_t* p = reinterpret_cast<uint32_t*>(sm.u.cat.X_s + r_hi_e * kDtot) + SwizH2(r_hi_e, c_h2);
              const float2 x = UnpackH2(*p); *p = PackH2(fmaf(l0, d0, x.x), fmaf(l1, d1, x.y));
            }
          }
        }
        __syncthreads();
      }
    };
    merge_even_all(0, false, res_pp);
    merge_even_all(kDeh / 2, true, res_pm);
  }
}

template <int kS>
__device__ __forceinline__ void V3RunPhase1PdeAndStem(const CoupledDevRuntime* __restrict__ rt, SmemLayoutV3& sm) {
  constexpr int kN = kS * kS;
  int tid = threadIdx.x; asm volatile("" : "+r"(tid));
  const int gid = tid >> 7, cell = tid & 127;
  const bool active = (cell < kN);
  uint8_t* ct_s = sm.ct_s;
  float* Q_s = sm.u.pde.Q_s; float* Bf_q = sm.u.pde.Bf_q; float* st_buf = sm.u.pde.st_buf;
  const int is_warm = sm.task.is_warm, map_opp = sm.task.map_opp, kp_ticks = sm.task.kp_ticks;
  const float* init_S = sm.task.init_S;
  if (active) {
    const int r_c = cell / kS, c_c = cell - r_c * kS;
    const int s_cell = (map_opp != 0) ? (c_c * kS + r_c) : cell;
    for (int k = gid; k < kP; k += 4) {
      const int a = 2 * k, bb = 2 * k + 1;
      float xa, ya, za, xb, yb, zb;
      if (is_warm == 0 || init_S == nullptr) {
        const uint8_t t = ct_s[cell];
        xa = 0.0f; ya = 0.0f; za = (t == 0) ? 1.0f : (t == 1 ? -1.0f : 1.0f);
        xb = 0.0f; yb = 0.0f; zb = (t == 0) ? 1.0f : (t == 1 ? -1.0f : -1.0f);
      } else if (map_opp == 0) {
        xa = __ldg(&init_S[(3*a+0)*kN+cell]); ya = __ldg(&init_S[(3*a+1)*kN+cell]); za = __ldg(&init_S[(3*a+2)*kN+cell]);
        xb = __ldg(&init_S[(3*bb+0)*kN+cell]); yb = __ldg(&init_S[(3*bb+1)*kN+cell]); zb = __ldg(&init_S[(3*bb+2)*kN+cell]);
      } else {
        xa =  __ldg(&init_S[(3*bb+1)*kN+s_cell]); ya =  __ldg(&init_S[(3*bb+0)*kN+s_cell]); za = -__ldg(&init_S[(3*bb+2)*kN+s_cell]);
        xb =  __ldg(&init_S[(3*a+1)*kN+s_cell]);  yb =  __ldg(&init_S[(3*a+0)*kN+s_cell]);  zb = -__ldg(&init_S[(3*a+2)*kN+s_cell]);
      }
      Q_s[(0+k)*128+cell] = kInvSqrt2*(za-zb); Q_s[(kP+k)*128+cell] = kInvSqrt2*(za+zb);
      Q_s[(2*kP+2*k)*128+cell] = kInvSqrt2*(xa+yb); Q_s[(2*kP+2*k+1)*128+cell] = kInvSqrt2*(ya+xb);
      Q_s[(4*kP+2*k)*128+cell] = kInvSqrt2*(xa-yb); Q_s[(4*kP+2*k+1)*128+cell] = kInvSqrt2*(ya-xb);
    }
  } else {
    for (int dc = 0; dc < (kD / 4); ++dc) Q_s[(gid*(kD/4)+dc)*128+cell] = 0.0f;
  }
  __syncthreads();
  #pragma unroll 1
  for (int tk = 0; tk < kp_ticks; ++tk) {
    V3DevicePdeField<kS>(rt, sm);
    if (active) {
      for (int k = gid; k < kP; k += 4) {
        const int a = 2*k, bb = 2*k+1;
        const float qpp=Q_s[k*128+cell], qpm=Q_s[(kP+k)*128+cell], qmp0=Q_s[(2*kP+2*k)*128+cell], qmp1=Q_s[(2*kP+2*k+1)*128+cell], qmm0=Q_s[(4*kP+2*k)*128+cell], qmm1=Q_s[(4*kP+2*k+1)*128+cell];
        const float bpp=Bf_q[k*128+cell], bpm=Bf_q[(kP+k)*128+cell], bmp0=Bf_q[(2*kP+2*k)*128+cell], bmp1=Bf_q[(2*kP+2*k+1)*128+cell], bmm0=Bf_q[(4*kP+2*k)*128+cell], bmm1=Bf_q[(4*kP+2*k+1)*128+cell];
        auto cay = [&](int sp, float x, float y, float z, float Bx, float By, float Bz, float& nx, float& ny, float& nz) {
          const float cx=y*Bz-z*By, cy=z*Bx-x*Bz, cz=x*By-y*Bx, wa=c_pde.wa[sp], ga=c_pde.ga[sp];
          const float Ox=wa*Bx+ga*cx, Oy=wa*By+ga*cy, Oz=wa*Bz+ga*cz, On2=Ox*Ox+Oy*Oy+Oz*Oz;
          const float inv=1.0f/(1.0f+0.25f*On2), Os=Ox*x+Oy*y+Oz*z, k1=1.0f-0.25f*On2;
          nx=(k1*x+(Oy*z-Oz*y)+0.5f*Os*Ox)*inv; ny=(k1*y+(Oz*x-Ox*z)+0.5f*Os*Oy)*inv; nz=(k1*z+(Ox*y-Oy*x)+0.5f*Os*Oz)*inv;
        };
        float nxa, nya, nza, nxb, nyb, nzb;
        cay(a,  kInvSqrt2*(qmp0+qmm0), kInvSqrt2*(qmp1+qmm1), kInvSqrt2*(qpm+qpp), kInvSqrt2*(bmp0+bmm0), kInvSqrt2*(bmp1+bmm1), kInvSqrt2*(bpm+bpp), nxa, nya, nza);
        cay(bb, kInvSqrt2*(qmp1-qmm1), kInvSqrt2*(qmp0-qmm0), kInvSqrt2*(qpm-qpp), kInvSqrt2*(bmp1-bmm1), kInvSqrt2*(bmp0-bmm0), kInvSqrt2*(bpm-bpp), nxb, nyb, nzb);
        Q_s[k*128+cell]=kInvSqrt2*(nza-nzb); Q_s[(kP+k)*128+cell]=kInvSqrt2*(nza+nzb);
        Q_s[(2*kP+2*k)*128+cell]=kInvSqrt2*(nxa+nyb); Q_s[(2*kP+2*k+1)*128+cell]=kInvSqrt2*(nya+nxb);
        Q_s[(4*kP+2*k)*128+cell]=kInvSqrt2*(nxa-nyb); Q_s[(4*kP+2*k+1)*128+cell]=kInvSqrt2*(nya-nxb);
      }
    }
    __syncthreads();
  }
  float* out_S = sm.task.out_S;
  if (out_S != nullptr && active) {
    for (int k = gid; k < kP; k += 4) {
      const int a = 2*k, bb = 2*k+1;
      const float qpp=Q_s[k*128+cell], qpm=Q_s[(kP+k)*128+cell], qmp0=Q_s[(2*kP+2*k)*128+cell], qmp1=Q_s[(2*kP+2*k+1)*128+cell], qmm0=Q_s[(4*kP+2*k)*128+cell], qmm1=Q_s[(4*kP+2*k+1)*128+cell];
      out_S[(3*a+0)*kN+cell]=kInvSqrt2*(qmp0+qmm0); out_S[(3*a+1)*kN+cell]=kInvSqrt2*(qmp1+qmm1); out_S[(3*a+2)*kN+cell]=kInvSqrt2*(qpm+qpp);
      out_S[(3*bb+0)*kN+cell]=kInvSqrt2*(qmp1-qmm1); out_S[(3*bb+1)*kN+cell]=kInvSqrt2*(qmp0-qmm0); out_S[(3*bb+2)*kN+cell]=kInvSqrt2*(qpm-qpp);
    }
  }
  V3DevicePdeField<kS>(rt, sm);
  constexpr int kUePerT = kDeh / 2, kUoPerT = kDoh / 2;
  float u_e[kUePerT]{}, u_o[kUoPerT]{};
  if (active && gid < 2) {
    const int r_c = cell / kS, c_c = cell - r_c * kS; const uint8_t t = ct_s[cell];
    const float e_tb = (r_c == 0 || r_c == kS - 1) ? 1.0f : 0.0f, e_lr = (c_c == 0 || c_c == kS - 1) ? 1.0f : 0.0f;
    const int fb = gid * kFpp;
    #pragma unroll 1
    for (int k = 0; k < kP; ++k) {
      const float qpp=Q_s[k*128+cell], qpm=Q_s[(kP+k)*128+cell], qmp0=Q_s[(2*kP+2*k)*128+cell], qmp1=Q_s[(2*kP+2*k+1)*128+cell], qmm0=Q_s[(4*kP+2*k)*128+cell], qmm1=Q_s[(4*kP+2*k+1)*128+cell];
      const float bpp=Bf_q[k*128+cell], bpm=Bf_q[(kP+k)*128+cell], bmp0=Bf_q[(2*kP+2*k)*128+cell], bmp1=Bf_q[(2*kP+2*k+1)*128+cell], bmm0=Bf_q[(4*kP+2*k)*128+cell], bmm1=Bf_q[(4*kP+2*k+1)*128+cell];
      const float sax=kInvSqrt2*(qmp0+qmm0), say=kInvSqrt2*(qmp1+qmm1), saz=kInvSqrt2*(qpm+qpp), sbx=kInvSqrt2*(qmp1-qmm1), sby=kInvSqrt2*(qmp0-qmm0), sbz=kInvSqrt2*(qpm-qpp);
      const float bax=kInvSqrt2*(bmp0+bmm0), bay=kInvSqrt2*(bmp1+bmm1), baz=kInvSqrt2*(bpm+bpp), bbx=kInvSqrt2*(bmp1-bmm1), bby=kInvSqrt2*(bmp0-bmm0), bbz=kInvSqrt2*(bpm-bpp);
      const float tqax=say*baz-saz*bay, tqay=saz*bax-sax*baz, tqaz=sax*bay-say*bax, tqbx=sby*bbz-sbz*bby, tqby=sbz*bbx-sbx*bbz, tqbz=sbx*bby-sby*bbx;
      const float sba=sax*bax+say*bay+saz*baz, sbb=sbx*bbx+sby*bby+sbz*bbz, q1a=sax*sax-say*say, q1b=sbx*sbx-sby*sby, q2a=2*sax*say, q2b=2*sbx*sby;
      const float tn2a=tqax*tqax+tqay*tqay+tqaz*tqaz, tn2b=tqbx*tqbx+tqby*tqby+tqbz*tqbz;
      if (gid == 0) { st_buf[(fb+k)*128+cell]=qpp; st_buf[(fb+kP+k)*128+cell]=bpp; st_buf[(fb+2*kP+k)*128+cell]=kInvSqrt2*(sba+sbb); st_buf[(fb+3*kP+k)*128+cell]=kInvSqrt2*(q1a-q1b); st_buf[(fb+4*kP+k)*128+cell]=kInvSqrt2*(q2a+q2b); st_buf[(fb+5*kP+k)*128+cell]=kInvSqrt2*(tn2a+tn2b); }
      else          { st_buf[(fb+k)*128+cell]=qpm; st_buf[(fb+kP+k)*128+cell]=bpm; st_buf[(fb+2*kP+k)*128+cell]=kInvSqrt2*(sba-sbb); st_buf[(fb+3*kP+k)*128+cell]=kInvSqrt2*(q1a+q1b); st_buf[(fb+4*kP+k)*128+cell]=kInvSqrt2*(q2a-q2b); st_buf[(fb+5*kP+k)*128+cell]=kInvSqrt2*(tn2a-tn2b); }
    }
    if (gid == 0) { st_buf[(fb+6*kP)*128+cell]=(t!=2)?1.0f:0.0f; st_buf[(fb+6*kP+1)*128+cell]=(t==2)?1.0f:0.0f; st_buf[(fb+6*kP+2)*128+cell]=e_tb+e_lr; }
    else          { st_buf[(fb+6*kP)*128+cell]=(t==0)?1.0f:(t==1?-1.0f:0.0f); st_buf[(fb+6*kP+1)*128+cell]=e_tb-e_lr; }
  }
  __syncthreads();
  if (active) {
    const int ob = (gid & 1) * kUePerT;
    if (gid < 2) {
      #pragma unroll
      for (int o = 0; o < kUePerT; ++o) u_e[o] = __ldg(&rt->st_bpp[ob + o]);
      #pragma unroll 1
      for (int k = 0; k < kFpp; ++k) { const float fk = st_buf[k*128+cell];
        #pragma unroll
        for (int o = 0; o < kUePerT; ++o) u_e[o] = fmaf(__ldg(&rt->st_Wpp[(ob+o)*kFpp+k]), fk, u_e[o]); }
    } else {
      #pragma unroll 1
      for (int k = 0; k < kFpm; ++k) { const float fk = st_buf[(kFpp+k)*128+cell];
        #pragma unroll
        for (int o = 0; o < kUePerT; ++o) u_e[o] = fmaf(__ldg(&rt->st_Wpm[(ob+o)*kFpm+k]), fk, u_e[o]); }
    }
  }
  __syncthreads();
  if (active && gid < 2) {
    const int r_c = cell / kS, c_c = cell - r_c * kS;
    const float o_tb = float(r_c == 0) - float(r_c == kS - 1), o_lr = float(c_c == 0) - float(c_c == kS - 1);
    const int fb = gid * kFmp;
    #pragma unroll 1
    for (int k = 0; k < kP; ++k) {
      const float qpp=Q_s[k*128+cell], qpm=Q_s[(kP+k)*128+cell], qmp0=Q_s[(2*kP+2*k)*128+cell], qmp1=Q_s[(2*kP+2*k+1)*128+cell], qmm0=Q_s[(4*kP+2*k)*128+cell], qmm1=Q_s[(4*kP+2*k+1)*128+cell];
      const float bpp=Bf_q[k*128+cell], bpm=Bf_q[(kP+k)*128+cell], bmp0=Bf_q[(2*kP+2*k)*128+cell], bmp1=Bf_q[(2*kP+2*k+1)*128+cell], bmm0=Bf_q[(4*kP+2*k)*128+cell], bmm1=Bf_q[(4*kP+2*k+1)*128+cell];
      const float sax=kInvSqrt2*(qmp0+qmm0), say=kInvSqrt2*(qmp1+qmm1), saz=kInvSqrt2*(qpm+qpp), sbx=kInvSqrt2*(qmp1-qmm1), sby=kInvSqrt2*(qmp0-qmm0), sbz=kInvSqrt2*(qpm-qpp);
      const float bax=kInvSqrt2*(bmp0+bmm0), bay=kInvSqrt2*(bmp1+bmm1), baz=kInvSqrt2*(bpm+bpp), bbx=kInvSqrt2*(bmp1-bmm1), bby=kInvSqrt2*(bmp0-bmm0), bbz=kInvSqrt2*(bpm-bpp);
      const float tqax=say*baz-saz*bay, tqay=saz*bax-sax*baz, tqbx=sby*bbz-sbz*bby, tqby=sbz*bbx-sbx*bbz;
      if (gid == 0) { st_buf[(fb+k)*128+cell]=qmp0; st_buf[(fb+kP+k)*128+cell]=qmp1; st_buf[(fb+2*kP+k)*128+cell]=bmp0; st_buf[(fb+3*kP+k)*128+cell]=bmp1; st_buf[(fb+4*kP+k)*128+cell]=kInvSqrt2*(tqax+tqby); st_buf[(fb+5*kP+k)*128+cell]=kInvSqrt2*(tqay+tqbx); }
      else          { st_buf[(fb+k)*128+cell]=qmm0; st_buf[(fb+kP+k)*128+cell]=qmm1; st_buf[(fb+2*kP+k)*128+cell]=bmm0; st_buf[(fb+3*kP+k)*128+cell]=bmm1; st_buf[(fb+4*kP+k)*128+cell]=kInvSqrt2*(tqax-tqby); st_buf[(fb+5*kP+k)*128+cell]=kInvSqrt2*(tqay-tqbx); }
    }
    st_buf[(fb+6*kP)*128+cell] = (gid == 0) ? (o_tb + o_lr) : (o_tb - o_lr);
  }
  __syncthreads();
  if (active) {
    const int ob = (gid & 1) * kUoPerT;
    if (gid < 2) {
      #pragma unroll 1
      for (int k = 0; k < kFmp; ++k) { const float fk = st_buf[k*128+cell];
        #pragma unroll
        for (int o = 0; o < kUoPerT; ++o) u_o[o] = fmaf(__ldg(&rt->st_Wmp[(ob+o)*kFmp+k]), fk, u_o[o]); }
    } else {
      #pragma unroll 1
      for (int k = 0; k < kFmm; ++k) { const float fk = st_buf[(kFmp+k)*128+cell];
        #pragma unroll
        for (int o = 0; o < kUoPerT; ++o) u_o[o] = fmaf(__ldg(&rt->st_Wmm[(ob+o)*kFmm+k]), fk, u_o[o]); }
    }
  }
  __syncthreads();
  __half* X_s = sm.u.cat.X_s; __half* u_s = sm.u.cat.u_s;
  const int br_g = gid >> 1, hg = gid & 1, e_ch = br_g*kDeh + hg*kUePerT, o_ch = kDe + br_g*kDoh + hg*kUoPerT;
  if (active) {
    #pragma unroll
    for (int i = 0; i < kUePerT; ++i) { const __half hv = __float2half_rn(u_e[i]); const int sw = SwizH(cell, e_ch+i); u_s[cell*kDtot+sw] = hv; X_s[cell*kDtot+sw] = hv; }
    #pragma unroll
    for (int i = 0; i < kUoPerT; ++i) { const __half hv = __float2half_rn(u_o[i]); const int sw = SwizH(cell, o_ch+i); u_s[cell*kDtot+sw] = hv; X_s[cell*kDtot+sw] = hv; }
  } else {
    const int h2_per = (kDtot / 2) / 4;
    #pragma unroll
    for (int i = 0; i < h2_per; ++i) { reinterpret_cast<uint32_t*>(X_s + cell*kDtot)[gid*h2_per+i] = 0u; reinterpret_cast<uint32_t*>(u_s + cell*kDtot)[gid*h2_per+i] = 0u; }
  }
  __syncthreads();
}

template <int kS>
__device__ __forceinline__ void V3RunReadout(const CoupledDevRuntime* __restrict__ rt, SmemLayoutV3& sm) {
  constexpr int kN = kS * kS;
  int tid = threadIdx.x; asm volatile("" : "+r"(tid));
  const int wid = tid >> 5, lane = tid & 31, gid = tid >> 7, cell = tid & 127;
  const bool active = (cell < kN);
  V3ComputeInvRms<kS>(sm, gid, cell, active);
  __half* X_s = sm.u.cat.X_s; float* z_s = reinterpret_cast<float*>(sm.u.cat.scr_u); float* pol_p = z_s + 208;
  constexpr float kInvN = 1.0f / float(kN);
  const int j0 = lane * 4;
  const float4 r4 = LdF4(&sm.inv_rms[j0]);
  for (int c = wid; c < kDtot; c += 16) {
    const float g = c_pde.gf[c];
    const float v0 = (j0+0 < kN) ? (__half2float(X_s[(j0+0)*kDtot + SwizH(j0+0, c)]) * r4.x * g) : 0.0f;
    const float v1 = (j0+1 < kN) ? (__half2float(X_s[(j0+1)*kDtot + SwizH(j0+1, c)]) * r4.y * g) : 0.0f;
    const float v2 = (j0+2 < kN) ? (__half2float(X_s[(j0+2)*kDtot + SwizH(j0+2, c)]) * r4.z * g) : 0.0f;
    const float v3 = (j0+3 < kN) ? (__half2float(X_s[(j0+3)*kDtot + SwizH(j0+3, c)]) * r4.w * g) : 0.0f;
    float s1 = (v0+v1)+(v2+v3), s2 = v0*v0+v1*v1+v2*v2+v3*v3;
    for (int off = 16; off > 0; off >>= 1) { s1 += __shfl_down_sync(0xFFFFFFFFu, s1, off); s2 += __shfl_down_sync(0xFFFFFFFFu, s2, off); }
    if (lane == 0) { if (c < kDe) { z_s[c] = s1 * kInvN; z_s[kDe + c] = sqrtf(s2 * kInvN + 1e-6f); } else z_s[2*kDe + (c - kDe)] = sqrtf(s2 * kInvN + 1e-6f); }
  }
  if (wid == 15) {
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f;
    for (int s = 0; s < 4; ++s) if (j0 + s < kN) { const uint8_t t = sm.ct_s[j0 + s]; c0 += (t == 0); c1 += (t == 1); c2 += (t == 2); }
    for (int off = 16; off > 0; off >>= 1) { c0 += __shfl_down_sync(0xFFFFFFFFu, c0, off); c1 += __shfl_down_sync(0xFFFFFFFFu, c1, off); c2 += __shfl_down_sync(0xFFFFFFFFu, c2, off); }
    if (lane == 0) { z_s[2*kDe + kDo + 0] = c0 * kInvN; z_s[2*kDe + kDo + 1] = c1 * kInvN; z_s[2*kDe + kDo + 2] = c2 * kInvN; }
  }
  __syncthreads();
  if (tid < kPr) { float a = 0.0f; for (int c = 0; c < kZ; ++c) a = fmaf(__ldg(&rt->p_V[tid * kZ + c]), z_s[c], a); sm.vz_s[tid] = a; }
  __syncthreads();
  if (tid < kDe) { float a = c_pde.p_w[tid]; for (int r = 0; r < kPr; ++r) a = fmaf(sm.vz_s[r], __ldg(&rt->p_U[r * kDe + tid]), a); sm.p_eff[tid] = a * c_pde.gf[tid]; }
  __syncthreads();
  const int b = sm.task.b, softmax_out = sm.task.softmax_out;
  if (gid == 0) {
    float lg = 0.0f;
    if (active) {
      const uint32_t* xu = reinterpret_cast<const uint32_t*>(X_s + cell * kDtot);
      for (int h2 = 0; h2 < kDe / 2; ++h2) { const float2 xv = UnpackH2(xu[SwizH2(cell, h2)]); lg = fmaf(sm.p_eff[h2*2], xv.x, fmaf(sm.p_eff[h2*2+1], xv.y, lg)); }
      lg = fmaf(lg, sm.inv_rms[cell], c_pde.p_b);
      if (!softmax_out) sm.task.logits_out[size_t(b) * kN + cell] = lg;
    }
    pol_p[cell] = lg;
  }
  __syncthreads();
  if (wid == 0) {
    const float4 lg4 = LdF4(&pol_p[j0]);
    const bool any_emp = (z_s[2*kDe + kDo + 2] > 0.0f);
    const bool e0 = (j0+0 < kN) && (!any_emp || sm.ct_s[j0+0] == 2), e1 = (j0+1 < kN) && (!any_emp || sm.ct_s[j0+1] == 2);
    const bool e2 = (j0+2 < kN) && (!any_emp || sm.ct_s[j0+2] == 2), e3 = (j0+3 < kN) && (!any_emp || sm.ct_s[j0+3] == 2);
    float mx = -1e30f; if (e0) mx = fmaxf(mx, lg4.x); if (e1) mx = fmaxf(mx, lg4.y); if (e2) mx = fmaxf(mx, lg4.z); if (e3) mx = fmaxf(mx, lg4.w);
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    const float p0 = e0 ? FastExp2((lg4.x - mx) * kLog2E) : 0.0f, p1 = e1 ? FastExp2((lg4.y - mx) * kLog2E) : 0.0f;
    const float p2 = e2 ? FastExp2((lg4.z - mx) * kLog2E) : 0.0f, p3 = e3 ? FastExp2((lg4.w - mx) * kLog2E) : 0.0f;
    float zs = (p0 + p1) + (p2 + p3); for (int off = 16; off > 0; off >>= 1) zs += __shfl_xor_sync(0xFFFFFFFFu, zs, off);
    const float inv = 1.0f / fmaxf(zs, 1e-12f);
    const float n0 = p0 * inv, n1 = p1 * inv, n2 = p2 * inv, n3 = p3 * inv;
    if (softmax_out) { float* lo = sm.task.logits_out + size_t(b) * kN; if (j0+0 < kN) lo[j0+0] = n0; if (j0+1 < kN) lo[j0+1] = n1; if (j0+2 < kN) lo[j0+2] = n2; if (j0+3 < kN) lo[j0+3] = n3; }
    StF4(&pol_p[j0], make_float4(n0, n1, n2, n3));
  }
  __syncthreads();
  { const float4 p4 = LdF4(&pol_p[j0]), r4p = LdF4(&sm.inv_rms[j0]);
    const float pr0 = p4.x*r4p.x, pr1 = p4.y*r4p.y, pr2 = p4.z*r4p.z, pr3 = p4.w*r4p.w;
    for (int c = wid; c < kDe; c += 16) {
      const float x0 = (j0+0 < kN) ? __half2float(X_s[(j0+0)*kDtot + SwizH(j0+0, c)]) : 0.0f;
      const float x1 = (j0+1 < kN) ? __half2float(X_s[(j0+1)*kDtot + SwizH(j0+1, c)]) : 0.0f;
      const float x2 = (j0+2 < kN) ? __half2float(X_s[(j0+2)*kDtot + SwizH(j0+2, c)]) : 0.0f;
      const float x3 = (j0+3 < kN) ? __half2float(X_s[(j0+3)*kDtot + SwizH(j0+3, c)]) : 0.0f;
      float s = c_pde.gf[c] * (pr0*x0 + pr1*x1 + pr2*x2 + pr3*x3);
      for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, off);
      if (lane == 0) z_s[kDe + c] = s;
    }
  }
  __syncthreads();
  if (tid == 32) { float sv = c_pde.h_bv; for (int c = 0; c < kZval; ++c) sv = fmaf(c_pde.h_wv[c], z_s[c], sv); sm.task.val_out[b] = FastTanh(sv); }
  else if (tid == 64 && sm.task.mar_out) { float sm_ = c_pde.h_bm; for (int c = 0; c < kZval; ++c) sm_ = fmaf(c_pde.h_wm[c], z_s[c], sm_); sm.task.mar_out[b] = FastTanh(sm_); }
}

template <int kS, typename PoolX>
__device__ __forceinline__ void V3CoupledCascadeBody(
    const CoupledDevRuntime* __restrict__ rt,
    const uint8_t* __restrict__ ct_all,
    const PoolTaskV3* __restrict__ tasks,
    uint8_t* __restrict__ pool_base,
    size_t pool_slot_bytes,
    const float* __restrict__ init_S_all,
    const PoolX* __restrict__ init_X_all,
    float* __restrict__ out_S_all,
    PoolX* __restrict__ out_X_all,
    float* __restrict__ logits_out,
    float* __restrict__ val_out,
    float* __restrict__ mar_out,
    int B, int kp_ticks, int kc_pack, int is_warm, int map_opp, int softmax_out) {
  constexpr int kN = kS * kS;
  constexpr size_t kSBytes = size_t(kD) * kN * sizeof(float);
  const int b = blockIdx.x; if (b >= B) return;
  extern __shared__ char smem_raw[];
  SmemLayoutV3& sm = *reinterpret_cast<SmemLayoutV3*>(smem_raw);
  { int tid = threadIdx.x; asm volatile("" : "+r"(tid));
    const int gid = tid >> 7, cell = tid & 127;
    if (tid == 0) {
      sm.task.logits_out  = logits_out;
      sm.task.val_out     = val_out;
      sm.task.mar_out     = mar_out;
      sm.task.b           = b;
      sm.task.softmax_out = softmax_out;
      if (tasks != nullptr) {
        const PoolTaskV3 tk = tasks[b];
        const int warm_l = (tk.is_warm != 0 && tk.parent_sid >= 0 && pool_base != nullptr) ? 1 : 0;
        sm.task.kp_ticks = int(tk.kp);
        sm.task.kc_pack  = int(tk.kc);
        sm.task.is_warm  = warm_l;
        sm.task.map_opp  = (tk.map_opp != 0) ? 1 : 0;
        if (warm_l) {
          const uint8_t* p = pool_base + size_t(tk.parent_sid) * pool_slot_bytes;
          sm.task.init_S = reinterpret_cast<const float*>(p);
          sm.task.init_X = p + kSBytes;
        } else {
          sm.task.init_S = nullptr; sm.task.init_X = nullptr;
        }
        if (tk.dst_sid >= 0 && pool_base != nullptr) {
          uint8_t* p = pool_base + size_t(tk.dst_sid) * pool_slot_bytes;
          sm.task.out_S = reinterpret_cast<float*>(p);
          sm.task.out_X = p + kSBytes;
        } else {
          sm.task.out_S = nullptr; sm.task.out_X = nullptr;
        }
        int rem = int(tk.kc);
        for (int si = 0; si < kNumStages; ++si) { const int sh = rem / (kNumStages - si); sm.task.nt_s[si] = sh; rem -= sh; }
      } else {
        sm.task.init_S   = (init_S_all != nullptr) ? (init_S_all + size_t(b) * kD * kN) : nullptr;
        sm.task.init_X   = (init_X_all != nullptr) ? static_cast<const void*>(init_X_all + size_t(b) * (kNumStages * kDtot) * kN) : nullptr;
        sm.task.out_S    = (out_S_all  != nullptr) ? (out_S_all  + size_t(b) * kD * kN) : nullptr;
        sm.task.out_X    = (out_X_all  != nullptr) ? static_cast<void*>(out_X_all  + size_t(b) * (kNumStages * kDtot) * kN) : nullptr;
        sm.task.kp_ticks = kp_ticks; sm.task.kc_pack = kc_pack;
        sm.task.is_warm  = is_warm; sm.task.map_opp = map_opp;
        sm.task.nt_s[0] = (kc_pack == 0) ? 4 : ((kc_pack >> 0) & 0xFF);
        sm.task.nt_s[1] = (kc_pack == 0) ? 4 : ((kc_pack >> 8) & 0xFF);
      }
    }
    if (gid == 0) sm.ct_s[cell] = (cell < kN) ? __ldg(&ct_all[size_t(b) * kN + cell]) : uint8_t(2);
  }
  __syncthreads();
  V3RunPhase1PdeAndStem<kS>(rt, sm);
  auto load_warm_X = [&](int x_off) {
    int tid_l = threadIdx.x; asm volatile("" : "+r"(tid_l));
    const int gid_l = tid_l >> 7, cell_l = tid_l & 127;
    const PoolX* ix = reinterpret_cast<const PoolX*>(sm.task.init_X);
    if (sm.task.is_warm == 0 || ix == nullptr || cell_l >= kN) return;
    const int r_c = cell_l / kS, c_c = cell_l - r_c * kS, s_cell = (sm.task.map_opp != 0) ? (c_c*kS+r_c) : cell_l;
    const int c_per = kDtot / 4, c_beg = gid_l * c_per;
    const PoolX* src = ix + size_t(x_off) * kN;
    #pragma unroll 1
    for (int dc = 0; dc < c_per; ++dc) {
      const int ch = c_beg + dc;
      const bool neg = (sm.task.map_opp != 0) && ((ch >= kDeh && ch < kDe) || (ch >= kDe + kDoh));
      float v;
      if constexpr (sizeof(PoolX) == 2) { v = __half2float(__ldg(&src[size_t(ch)*kN + s_cell])); }
      else                              { v = __ldg(&src[size_t(ch)*kN + s_cell]); }
      sm.u.cat.X_s[cell_l*kDtot + SwizH(cell_l, ch)] = __float2half_rn(neg ? -v : v);
    }
  };
  auto save_out_X = [&](int x_off) {
    int tid_s = threadIdx.x; asm volatile("" : "+r"(tid_s));
    const int gid_s = tid_s >> 7, cell_s = tid_s & 127;
    PoolX* ox = reinterpret_cast<PoolX*>(sm.task.out_X);
    if (ox == nullptr || cell_s >= kN) return;
    PoolX* dst = ox + size_t(x_off) * kN;
    const int c_per = kDtot / 4, c_beg = gid_s * c_per;
    #pragma unroll 1
    for (int dc = 0; dc < c_per; ++dc) {
      const int ch = c_beg + dc;
      const __half hv = sm.u.cat.X_s[cell_s*kDtot + SwizH(cell_s, ch)];
      if constexpr (sizeof(PoolX) == 2) { dst[size_t(ch)*kN + cell_s] = hv; }
      else                              { dst[size_t(ch)*kN + cell_s] = __half2float(hv); }
    }
  };
  if (sm.task.nt_s[0] > 0) load_warm_X(0);
  __syncthreads();
  #pragma unroll 1
  for (int st = 0; st < kNumStages; ++st) {
    if (st > 0) {
      int tid_a = threadIdx.x; asm volatile("" : "+r"(tid_a));
      const int c_h2 = tid_a & 63, r_off = tid_a >> 6;
      if (c_h2 < kDtot / 2) {
        const int c0 = c_h2 * 2;
        const float omb0 = 1.0f - c_pde.skip_u_beta[c0], omb1 = 1.0f - c_pde.skip_u_beta[c0 + 1];
        const float bs0  = c_pde.skip_u_bs[c0], bs1 = c_pde.skip_u_bs[c0 + 1];
        const bool is_cold = (sm.task.is_warm == 0);
        #pragma unroll 1
        for (int r = r_off; r < kN; r += 8) {
          const int sw = SwizH2(r, c_h2);
          uint32_t* xp = reinterpret_cast<uint32_t*>(sm.u.cat.X_s + r*kDtot) + sw;
          uint32_t* up = reinterpret_cast<uint32_t*>(sm.u.cat.u_s + r*kDtot) + sw;
          const float2 xa = UnpackH2(*xp), us = UnpackH2(*up);
          const uint32_t anc = PackH2(fmaf(omb0, xa.x, bs0 * us.x), fmaf(omb1, xa.y, bs1 * us.y));
          *up = anc; if (is_cold) *xp = anc;
        }
      }
      __syncthreads();
      load_warm_X(st * kDtot);
      __syncthreads();
    }
    if (threadIdx.x == 0) sm.task.cur_nt = sm.task.nt_s[st];
    __syncthreads();
    #pragma unroll 1
    for (int tk = 0; tk < *(const volatile int*)&sm.task.cur_nt; ++tk) {
      V3StageLocal<kS>(rt, st, sm, (sm.task.is_warm != 0) || (tk > 0));
      V3StageAttn<kS>(rt, st, sm);
      V3StageMlp<kS>(rt, st, sm);
    }
    save_out_X(st * kDtot);
    __syncthreads();
  }
  V3RunReadout<kS>(rt, sm);
}

template <int kS>
__global__ void __launch_bounds__(512, 1)
k_v3_coupled_cascade(const CoupledDevRuntime* __restrict__ rt,
                     const uint8_t* __restrict__ ct_all,
                     const float* __restrict__ init_S_all,
                     const __half* __restrict__ init_X_all,
                     float* __restrict__ out_S_all,
                     __half* __restrict__ out_X_all,
                     __half* __restrict__ u_stem_scratch,
                     float* __restrict__ logits_out,
                     float* __restrict__ val_out,
                     float* __restrict__ mar_out,
                     int B, int kp_ticks, int kc_pack, int is_warm, int map_opp, int softmax_out) {
  (void)u_stem_scratch;
  V3CoupledCascadeBody<kS, __half>(rt, ct_all, nullptr, nullptr, 0, init_S_all, init_X_all, out_S_all, out_X_all, logits_out, val_out, mar_out, B, kp_ticks, kc_pack, is_warm, map_opp, softmax_out);
}

template <int kS, typename PoolX>
__global__ void __launch_bounds__(512, 1)
k_v3_coupled_cascade_pool(const CoupledDevRuntime* __restrict__ rt,
                          const uint8_t* __restrict__ ct_all,
                          const PoolTaskV3* __restrict__ tasks,
                          uint8_t* __restrict__ pool_base,
                          size_t pool_slot_bytes,
                          float* __restrict__ logits_out,
                          float* __restrict__ val_out,
                          int B, int softmax_out) {
  V3CoupledCascadeBody<kS, PoolX>(rt, ct_all, tasks, pool_base, pool_slot_bytes, nullptr, nullptr, nullptr, nullptr, logits_out, val_out, nullptr, B, 0, 0, 0, 0, softmax_out);
}

inline void UploadPdeConstBank(const PdeConstBank& host_pde, const IrrepWarpSpanV3 host_ir[16]) {
  SPINOR_V3_CUDA_CHECK(cudaMemcpyToSymbol(c_pde, &host_pde, sizeof(PdeConstBank)));
  SPINOR_V3_CUDA_CHECK(cudaMemcpyToSymbol(c_irv3, host_ir, 16 * sizeof(IrrepWarpSpanV3)));
}
template <int kS>
inline void ConfigureKernelSmem() {
  int dev = 0, max_optin = 0;
  SPINOR_V3_CUDA_CHECK(cudaGetDevice(&dev));
  SPINOR_V3_CUDA_CHECK(cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  if (kEffectiveSmemBytes > max_optin) throw std::runtime_error("GPU opt-in SMEM insufficient");
  SPINOR_V3_CUDA_CHECK(cudaFuncSetAttribute(k_v3_coupled_cascade<kS>, cudaFuncAttributeMaxDynamicSharedMemorySize, kEffectiveSmemBytes));
}
template <int kS, typename PoolX>
inline void ConfigureKernelSmemPool() {
  int dev = 0, max_optin = 0;
  SPINOR_V3_CUDA_CHECK(cudaGetDevice(&dev));
  SPINOR_V3_CUDA_CHECK(cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  if (kEffectiveSmemBytes > max_optin) throw std::runtime_error("GPU opt-in SMEM insufficient");
  SPINOR_V3_CUDA_CHECK(cudaFuncSetAttribute(k_v3_coupled_cascade_pool<kS, PoolX>, cudaFuncAttributeMaxDynamicSharedMemorySize, kEffectiveSmemBytes));
  SPINOR_V3_CUDA_CHECK(cudaFuncSetAttribute(k_v3_coupled_cascade_pool<kS, PoolX>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
}
template <int kS>
inline void LaunchCoupled(const CoupledDevRuntime* d_rt, const uint8_t* d_ct, const float* d_init_S, const __half* d_init_X, float* d_out_S, __half* d_out_X, __half* d_u_scratch, float* d_logits, float* d_val, float* d_mar, int B, int kp_ticks, int kc_pack, bool is_warm, bool map_opp, bool softmax_out, cudaStream_t stream = nullptr) {
  k_v3_coupled_cascade<kS><<<B, kBlockThreads, kEffectiveSmemBytes, stream>>>(d_rt, d_ct, d_init_S, d_init_X, d_out_S, d_out_X, d_u_scratch, d_logits, d_val, d_mar, B, kp_ticks, kc_pack, is_warm ? 1 : 0, map_opp ? 1 : 0, softmax_out ? 1 : 0);
  SPINOR_V3_CUDA_CHECK(cudaGetLastError());
}
template <int kS, typename PoolX>
inline void LaunchCoupledPool(const CoupledDevRuntime* d_rt, const uint8_t* d_ct, const PoolTaskV3* d_tasks, uint8_t* d_pool, size_t pool_slot_bytes, float* d_logits, float* d_val, int B, bool softmax_out, cudaStream_t stream = nullptr) {
  k_v3_coupled_cascade_pool<kS, PoolX><<<B, kBlockThreads, kEffectiveSmemBytes, stream>>>(d_rt, d_ct, d_tasks, d_pool, pool_slot_bytes, d_logits, d_val, B, softmax_out ? 1 : 0);
  SPINOR_V3_CUDA_CHECK(cudaGetLastError());
}

}  // namespace sf3_s8_l2fp16_ptx
