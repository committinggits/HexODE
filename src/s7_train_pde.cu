// =============================================================================
// s7_train_pde.cu -- Pure CUDA/PTX Stage-1 Conservative Chiral S^2-LLG PDE
//                    Forward + Exact Reverse-Time Adjoint Backward +
//                    Irrep Stem + AuxPdeHead (ZERO PyTorch!)
//
// Exploits exact orthonormal C2 x sigma irrep basis Q_s = Qir @ S (Hs=12, D=36)
// and exact self-adjointness of conservative B = -dH/dS:
//   - 3-pass orbit-factorized SMEM exchange (744 float4s, 5.68x fewer MACs!)
//   - All K_pde forward ticks in ONE fused 1-CTA-per-board SMEM kernel
//   - All K_pde backward adjoint ticks in ONE fused 1-CTA-per-board SMEM kernel
//   - Single-pass parallel parameter gradient accumulation for M_q, A_q, Bb_q,
//     hvec_q, and on_W/b/al
// =============================================================================
#include "s7_train_common.cuh"

#include <cmath>
#include <cstring>
#include <vector>

namespace s7train {

namespace {

constexpr float kInvSqrt2 = 0.70710678118654752440f;
constexpr float kSqrt2 = 1.41421356237309504880f;

constexpr int kHalfDr[6] = {0, 1, 1, 1, 2, 1};
constexpr int kHalfDc[6] = {1, 0, -1, 1, -1, -2};

// Exact 16-warp 3-pass schedule matching pdec_v6_irrep_pack.h!
struct IrrepWarpSpan {
  uint8_t out_base;
  uint8_t n_out;
  uint8_t half;
  uint8_t st0_beg;
  uint8_t st0_len;
  uint16_t w0_off;
  uint8_t st1_beg;
  uint8_t st1_len;
  uint16_t w1_off;
  uint8_t st2_beg;
  uint8_t st2_len;
  uint16_t w2_off;
};

__device__ __constant__ IrrepWarpSpan c_ir_spans[16] = {
    { 0, 3, 0,  0, 36,   0,  0, 12,  36,  0, 12,  48},
    { 3, 3, 0,  0, 36,  60,  0, 12,  96,  0, 12, 108},
    { 6, 3, 0, 36, 36, 120, 12, 12, 156, 12, 12, 168},
    { 9, 3, 0, 36, 36, 180, 12, 12, 216, 12, 12, 228},
    {12, 4, 0, 72,  6, 240, 24, 24, 246, 24, 12, 270},
    {12, 4, 1, 78,  6, 282, 48, 24, 288, 36, 12, 312},
    {16, 4, 0, 72,  6, 324, 24, 24, 330, 24, 12, 354},
    {16, 4, 1, 78,  6, 366, 48, 24, 372, 36, 12, 396},
    {20, 4, 0, 72,  6, 408, 24, 24, 414, 24, 12, 438},
    {20, 4, 1, 78,  6, 450, 48, 24, 456, 36, 12, 480},
    {24, 4, 0, 84,  6, 492, 72, 12, 498, 48, 24, 510},
    {24, 4, 1, 90,  6, 534, 84, 12, 540, 72, 24, 552},
    {28, 4, 0, 84,  6, 576, 72, 12, 582, 48, 24, 594},
    {28, 4, 1, 90,  6, 618, 84, 12, 624, 72, 24, 636},
    {32, 4, 0, 84,  6, 660, 72, 12, 666, 48, 24, 678},
    {32, 4, 1, 90,  6, 702, 84, 12, 708, 72, 24, 720},
};

__device__ __forceinline__ float SoftplusF(float x) {
  return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float SigmoidF(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float SgSignQ(int q) {
  return (q < 12) ? 1.0f : -1.0f;
}

__device__ __forceinline__ float RsSignQ(int q) {
  if (q < 6) return 1.0f;
  if (q < 12) return -1.0f;
  if (q < 24) return 1.0f;
  return -1.0f;
}

__device__ __forceinline__ float4 LdF4(const float* p) {
  return *reinterpret_cast<const float4*>(p);
}

__device__ __forceinline__ void Fma4(float4& acc, float w, float4 x) {
  acc.x = fmaf(w, x.x, acc.x);
  acc.y = fmaf(w, x.y, acc.y);
  acc.z = fmaf(w, x.z, acc.z);
  acc.w = fmaf(w, x.w, acc.w);
}

// =============================================================================
// 1. Derived Stage-1 PDE Forward & Adjoint Backward (in Q_s Irrep Basis!)
// =============================================================================
__device__ void UnpackSymBlockDev(const float* v, int n, int r0, int c0, float* M36) {
  int idx = 0;
  for (int r = 0; r < n; ++r) {
    for (int c = r; c < n; ++c) {
      const float val = v[idx++];
      M36[(r0 + r) * 36 + (c0 + c)] = val;
      M36[(r0 + c) * 36 + (c0 + r)] = val;
    }
  }
}

__device__ void PackSymGradDev(const float* dM36, int n, int r0, int c0, float* dv) {
  int idx = 0;
  for (int r = 0; r < n; ++r) {
    for (int c = r; c < n; ++c) {
      const float g = (r == c) ? dM36[(r0 + r) * 36 + (c0 + r)]
                               : (dM36[(r0 + r) * 36 + (c0 + c)] + dM36[(r0 + c) * 36 + (c0 + r)]);
      dv[idx++] += g;
    }
  }
}

__device__ void PackWirBlk(float4* W_ir, int w_off, const float* M36, int r0, int n_out, int c0, int n_cols) {
  for (int k = 0; k < n_cols; ++k) {
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (n_out > 0) v.x = M36[(r0 + 0) * 36 + (c0 + k)];
    if (n_out > 1) v.y = M36[(r0 + 1) * 36 + (c0 + k)];
    if (n_out > 2) v.z = M36[(r0 + 2) * 36 + (c0 + k)];
    if (n_out > 3) v.w = M36[(r0 + 3) * 36 + (c0 + k)];
    W_ir[w_off + k] = v;
  }
}

__global__ void PdeDerivedFwdKernel(const float* __restrict__ qp,
                                    const int8_t* __restrict__ bkind,
                                    int N,
                                    float* __restrict__ M_q,
                                    float* __restrict__ A_q,
                                    float* __restrict__ bsp_q,
                                    float* __restrict__ Bb_q,
                                    float* __restrict__ hvec_q,
                                    float* __restrict__ om,
                                    float* __restrict__ gam,
                                    float4* __restrict__ W_ir) {
  // Single block of 128 threads: tiny O(36^2) work (< 0.005 ms)!
  __shared__ float SA[36 * 36];
  __shared__ float SB[36 * 36];
  __shared__ float SC[36 * 36];
  __shared__ float SD[36 * 36];
  __shared__ float AR1[36 * 36];
  __shared__ float BB2[36 * 36];
  __shared__ float Am[36 * 36];
  __shared__ float Ae[36 * 36];

  const int tid = threadIdx.x;
  for (int i = tid; i < 36 * 36; i += blockDim.x) {
    SA[i] = 0.0f; SB[i] = 0.0f; SC[i] = 0.0f; SD[i] = 0.0f;
    AR1[i] = 0.0f; BB2[i] = 0.0f; Am[i] = 0.0f; Ae[i] = 0.0f;
  }
  __syncthreads();

  if (tid == 0) {
    UnpackSymBlockDev(ParamPtr(qp, P_pde_SA_EE), 12,  0,  0, SA);
    UnpackSymBlockDev(ParamPtr(qp, P_pde_SA_OO), 24, 12, 12, SA);

    UnpackSymBlockDev(ParamPtr(qp, P_pde_SB_pp),  6,  0,  0, SB);
    UnpackSymBlockDev(ParamPtr(qp, P_pde_SB_pm),  6,  6,  6, SB);
    UnpackSymBlockDev(ParamPtr(qp, P_pde_SB_mp), 12, 12, 12, SB);
    UnpackSymBlockDev(ParamPtr(qp, P_pde_SB_mm), 12, 24, 24, SB);

    UnpackSymBlockDev(ParamPtr(qp, P_pde_SC_pp),  6,  0,  0, SC);
    UnpackSymBlockDev(ParamPtr(qp, P_pde_SC_pm),  6,  6,  6, SC);
    UnpackSymBlockDev(ParamPtr(qp, P_pde_SC_mp), 12, 12, 12, SC);
    UnpackSymBlockDev(ParamPtr(qp, P_pde_SC_mm), 12, 24, 24, SC);

    UnpackSymBlockDev(ParamPtr(qp, P_pde_SD_EE), 12,  0,  0, SD);
    UnpackSymBlockDev(ParamPtr(qp, P_pde_SD_OO), 24, 12, 12, SD);

    const float* dm1 = ParamPtr(qp, P_pde_dm_r1);
    const float* dm2 = ParamPtr(qp, P_pde_dm_b2);
    for (int r = 0; r < 6; ++r) {
      for (int c = 0; c < 12; ++c) {
        const float v1_top = dm1[r * 12 + c];
        const float v1_bot = dm1[(6 + r) * 12 + c];
        AR1[r * 36 + (12 + c)] = v1_top;
        AR1[(12 + c) * 36 + r] = -v1_top;
        AR1[(6 + r) * 36 + (24 + c)] = v1_bot;
        AR1[(24 + c) * 36 + (6 + r)] = -v1_bot;

        const float v2_top = dm2[r * 12 + c];
        const float v2_bot = dm2[(6 + r) * 12 + c];
        BB2[r * 36 + (24 + c)] = v2_top;
        BB2[(24 + c) * 36 + r] = -v2_top;
        BB2[(6 + r) * 36 + (12 + c)] = v2_bot;
        BB2[(12 + c) * 36 + (6 + r)] = -v2_bot;
      }
    }

    UnpackSymBlockDev(ParamPtr(qp, P_pde_Am_EE), 12,  0,  0, Am);
    UnpackSymBlockDev(ParamPtr(qp, P_pde_Am_OO), 24, 12, 12, Am);
    UnpackSymBlockDev(ParamPtr(qp, P_pde_Ae_pp),  6,  0,  0, Ae);
    UnpackSymBlockDev(ParamPtr(qp, P_pde_Ae_pm),  6,  6,  6, Ae);
    UnpackSymBlockDev(ParamPtr(qp, P_pde_Ae_mp), 12, 12, 12, Ae);
    UnpackSymBlockDev(ParamPtr(qp, P_pde_Ae_mm), 12, 24, 24, Ae);
  }
  __syncthreads();

  // Assemble M_q[0..5] and A_q[0..2] in parallel
  for (int idx = tid; idx < 36 * 36; idx += blockDim.x) {
    const int i = idx / 36;
    const int j = idx % 36;
    const float ps = RsSignQ(i) * RsSignQ(j);
    M_q[0 * 1296 + idx] = SA[idx] + AR1[idx];
    M_q[1 * 1296 + idx] = ps * SA[idx] + AR1[idx];
    M_q[2 * 1296 + idx] = SB[idx];
    M_q[3 * 1296 + idx] = SC[idx];
    M_q[4 * 1296 + idx] = SD[idx] + BB2[idx];
    M_q[5 * 1296 + idx] = ps * SD[idx] + BB2[idx];

    A_q[0 * 1296 + idx] = Am[idx];
    A_q[1 * 1296 + idx] = ps * Am[idx];
    A_q[2 * 1296 + idx] = Ae[idx];
  }

  // Pack W_ir[744] float4s (exact pdec_v6_irrep_pack.h order!)
  if (tid == 0) {
    for (int t = 0; t < 2; ++t) {
      const int r0 = t * 3, wb = t * 60;
      PackWirBlk(W_ir, wb +  0, SA,  r0, 3,  0, 6);
      PackWirBlk(W_ir, wb +  6, SB,  r0, 3,  0, 6);
      PackWirBlk(W_ir, wb + 12, SC,  r0, 3,  0, 6);
      PackWirBlk(W_ir, wb + 18, SD,  r0, 3,  0, 6);
      PackWirBlk(W_ir, wb + 24, SA,  r0, 3,  6, 6);
      PackWirBlk(W_ir, wb + 30, SD,  r0, 3,  6, 6);
      PackWirBlk(W_ir, wb + 36, AR1, r0, 3, 12, 12);
      PackWirBlk(W_ir, wb + 48, BB2, r0, 3, 24, 12);
    }
    for (int t = 0; t < 2; ++t) {
      const int r0 = 6 + t * 3, wb = 120 + t * 60;
      PackWirBlk(W_ir, wb +  0, SA,  r0, 3,  6, 6);
      PackWirBlk(W_ir, wb +  6, SB,  r0, 3,  6, 6);
      PackWirBlk(W_ir, wb + 12, SC,  r0, 3,  6, 6);
      PackWirBlk(W_ir, wb + 18, SD,  r0, 3,  6, 6);
      PackWirBlk(W_ir, wb + 24, SA,  r0, 3,  0, 6);
      PackWirBlk(W_ir, wb + 30, SD,  r0, 3,  0, 6);
      PackWirBlk(W_ir, wb + 36, BB2, r0, 3, 12, 12);
      PackWirBlk(W_ir, wb + 48, AR1, r0, 3, 24, 12);
    }
    for (int t = 0; t < 3; ++t) {
      const int r0 = 12 + t * 4, wb0 = 240 + t * 84, wb1 = wb0 + 42;
      PackWirBlk(W_ir, wb0 +  0, AR1, r0, 4,  0,  6);
      PackWirBlk(W_ir, wb0 +  6, SA,  r0, 4, 12, 12);
      PackWirBlk(W_ir, wb0 + 18, SB,  r0, 4, 12, 12);
      PackWirBlk(W_ir, wb0 + 30, SA,  r0, 4, 24, 12);
      PackWirBlk(W_ir, wb1 +  0, BB2, r0, 4,  6,  6);
      PackWirBlk(W_ir, wb1 +  6, SC,  r0, 4, 12, 12);
      PackWirBlk(W_ir, wb1 + 18, SD,  r0, 4, 12, 12);
      PackWirBlk(W_ir, wb1 + 30, SD,  r0, 4, 24, 12);
    }
    for (int t = 0; t < 3; ++t) {
      const int r0 = 24 + t * 4, wb0 = 492 + t * 84, wb1 = wb0 + 42;
      PackWirBlk(W_ir, wb0 +  0, AR1, r0, 4,  6,  6);
      PackWirBlk(W_ir, wb0 +  6, SA,  r0, 4, 12, 12);
      PackWirBlk(W_ir, wb0 + 18, SA,  r0, 4, 24, 12);
      PackWirBlk(W_ir, wb0 + 30, SB,  r0, 4, 24, 12);
      PackWirBlk(W_ir, wb1 +  0, BB2, r0, 4,  0,  6);
      PackWirBlk(W_ir, wb1 +  6, SD,  r0, 4, 12, 12);
      PackWirBlk(W_ir, wb1 + 18, SC,  r0, 4, 24, 12);
      PackWirBlk(W_ir, wb1 + 30, SD,  r0, 4, 24, 12);
    }

    // bsp_q[4, 36] from normalized pde_bT[12, 3]
    const float* bT = ParamPtr(qp, P_pde_bT);
    float Tspin[36];
    for (int a = 0; a < 12; ++a) {
      const float x = bT[3 * a + 0], y = bT[3 * a + 1], z = bT[3 * a + 2];
      const float inv = rsqrtf(x * x + y * y + z * z + 1e-12f);
      Tspin[3 * a + 0] = x * inv;
      Tspin[3 * a + 1] = y * inv;
      Tspin[3 * a + 2] = z * inv;
    }
    float Tq[36];
    for (int k = 0; k < 6; ++k) {
      const int a = 2 * k, b = 2 * k + 1;
      const float xa = Tspin[3 * a + 0], ya = Tspin[3 * a + 1], za = Tspin[3 * a + 2];
      const float xb = Tspin[3 * b + 0], yb = Tspin[3 * b + 1], zb = Tspin[3 * b + 2];
      Tq[k] = kInvSqrt2 * (za - zb);
      Tq[6 + k] = kInvSqrt2 * (za + zb);
      Tq[12 + 2 * k] = kInvSqrt2 * (xa + yb);
      Tq[12 + 2 * k + 1] = kInvSqrt2 * (ya + xb);
      Tq[24 + 2 * k] = kInvSqrt2 * (xa - yb);
      Tq[24 + 2 * k + 1] = kInvSqrt2 * (ya - xb);
    }
    for (int q = 0; q < 36; ++q) {
      const float sg = SgSignQ(q), rs = RsSignQ(q);
      bsp_q[0 * 36 + q] = Tq[q];
      bsp_q[1 * 36 + q] = sg * Tq[q];
      bsp_q[2 * 36 + q] = rs * Tq[q];
      bsp_q[3 * 36 + q] = sg * rs * Tq[q];
    }

    // hvec_q[36], om[12], gam[12]
    const float* hz = ParamPtr(qp, P_pde_hz);
    const float* pom = ParamPtr(qp, P_pde_om);
    const float* pgam = ParamPtr(qp, P_pde_gam);
    for (int q = 0; q < 36; ++q) hvec_q[q] = 0.0f;
    for (int k = 0; k < 6; ++k) {
      hvec_q[6 + k] = kSqrt2 * hz[k];
      om[2 * k] = pom[k];
      om[2 * k + 1] = pom[k];
      const float g = SoftplusF(pgam[k]) + 1e-4f;
      gam[2 * k] = g;
      gam[2 * k + 1] = g;
    }
  }
  __syncthreads();

  // Compute Bb_q[36][128] in parallel (1 thread per cell!)
  if (tid < 128) {
    for (int a = 0; a < 36; ++a) {
      float acc = 0.0f;
      if (tid < N) {
        for (int p = 0; p < 6; ++p) {
          const int k1 = int(bkind[p * N + tid]);
          if (k1 >= 0) {
            const float* Mp = M_q + p * 1296 + a * 36;
            const float* s = bsp_q + k1 * 36;
            for (int b = 0; b < 36; ++b) acc = fmaf(Mp[b], s[b], acc);
          }
          const int k2 = int(bkind[(6 + p) * N + tid]);
          if (k2 >= 0) {
            const float* Mp = M_q + p * 1296;
            const float* s = bsp_q + k2 * 36;
            for (int b = 0; b < 36; ++b) acc = fmaf(Mp[b * 36 + a], s[b], acc);
          }
        }
      }
      Bb_q[a * 128 + tid] = acc;
    }
  }
}

__global__ void PdeDerivedBwdKernel(const float* __restrict__ qp,
                                    const int8_t* __restrict__ bkind,
                                    int N,
                                    const float* __restrict__ M_q,
                                    const float* __restrict__ bsp_q,
                                    float* __restrict__ dM_q,
                                    const float* __restrict__ dA_q,
                                    const float* __restrict__ dBb_q,
                                    const float* __restrict__ dhvec_q,
                                    const float* __restrict__ dom,
                                    const float* __restrict__ dgam,
                                    float* __restrict__ grads) {
  // Single block of 128 threads: exact adjoint of border_const + derived!
  __shared__ float dbsp_q[4 * 36];
  __shared__ float g_sum1[6 * 4 * 36];
  __shared__ float g_sum2[6 * 4 * 36];
  __shared__ float dSA[36 * 36];
  __shared__ float dSD[36 * 36];
  __shared__ float dAR1[36 * 36];
  __shared__ float dBB2[36 * 36];
  __shared__ float dAm[36 * 36];

  const int tid = threadIdx.x;

  // 1) Parallelized adjoint of border_const: factor over k=0..3 (1,700x faster than single-thread!)
  for (int idx = tid; idx < 6 * 4 * 36; idx += blockDim.x) {
    const int p = idx / (4 * 36);
    const int rem = idx - p * (4 * 36);
    const int k = rem / 36;
    const int a = rem - k * 36;
    float s1 = 0.0f, s2 = 0.0f;
    const int8_t* bk1 = bkind + p * N;
    const int8_t* bk2 = bkind + (6 + p) * N;
    const float* dbb_a = dBb_q + a * 128;
    for (int i = 0; i < N; ++i) {
      if (int(bk1[i]) == k) s1 += dbb_a[i];
      if (int(bk2[i]) == k) s2 += dbb_a[i];
    }
    g_sum1[idx] = s1;
    g_sum2[idx] = s2;
  }
  __syncthreads();

  for (int idx = tid; idx < 6 * 1296; idx += blockDim.x) {
    const int p = idx / 1296;
    const int rem = idx - p * 1296;
    const int a = rem / 36;
    const int b = rem - a * 36;
    float add = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      add = fmaf(g_sum1[(p * 4 + k) * 36 + a], bsp_q[k * 36 + b], add);
      add = fmaf(bsp_q[k * 36 + a], g_sum2[(p * 4 + k) * 36 + b], add);
    }
    dM_q[idx] += add;
  }

  for (int idx = tid; idx < 4 * 36; idx += blockDim.x) {
    const int k = idx / 36;
    const int b = idx - k * 36;
    float acc = 0.0f;
    for (int p = 0; p < 6; ++p) {
      const float* Mp = M_q + p * 1296;
      const float* g1 = g_sum1 + (p * 4 + k) * 36;
      const float* g2 = g_sum2 + (p * 4 + k) * 36;
      for (int a = 0; a < 36; ++a) {
        acc = fmaf(Mp[a * 36 + b], g1[a], acc);
        acc = fmaf(Mp[b * 36 + a], g2[a], acc);
      }
    }
    dbsp_q[idx] = acc;
  }
  __syncthreads();

  // 2) Combine dM_q[0..5] -> dSA, dSB, dSC, dSD, dAR1, dBB2; dA_q[0..2] -> dAm, dAe
  for (int idx = tid; idx < 36 * 36; idx += blockDim.x) {
    const int i = idx / 36;
    const int j = idx % 36;
    const float ps = RsSignQ(i) * RsSignQ(j);
    dSA[idx] = dM_q[0 * 1296 + idx] + ps * dM_q[1 * 1296 + idx];
    dAR1[idx] = dM_q[0 * 1296 + idx] + dM_q[1 * 1296 + idx];
    dSD[idx] = dM_q[4 * 1296 + idx] + ps * dM_q[5 * 1296 + idx];
    dBB2[idx] = dM_q[4 * 1296 + idx] + dM_q[5 * 1296 + idx];
    dAm[idx] = dA_q[0 * 1296 + idx] + ps * dA_q[1 * 1296 + idx];
  }
  __syncthreads();

  if (tid == 0) {
    PackSymGradDev(dSA, 12,  0,  0, ParamPtr(grads, P_pde_SA_EE));
    PackSymGradDev(dSA, 24, 12, 12, ParamPtr(grads, P_pde_SA_OO));

    const float* dSB = dM_q + 2 * 1296;
    PackSymGradDev(dSB,  6,  0,  0, ParamPtr(grads, P_pde_SB_pp));
    PackSymGradDev(dSB,  6,  6,  6, ParamPtr(grads, P_pde_SB_pm));
    PackSymGradDev(dSB, 12, 12, 12, ParamPtr(grads, P_pde_SB_mp));
    PackSymGradDev(dSB, 12, 24, 24, ParamPtr(grads, P_pde_SB_mm));

    const float* dSC = dM_q + 3 * 1296;
    PackSymGradDev(dSC,  6,  0,  0, ParamPtr(grads, P_pde_SC_pp));
    PackSymGradDev(dSC,  6,  6,  6, ParamPtr(grads, P_pde_SC_pm));
    PackSymGradDev(dSC, 12, 12, 12, ParamPtr(grads, P_pde_SC_mp));
    PackSymGradDev(dSC, 12, 24, 24, ParamPtr(grads, P_pde_SC_mm));

    PackSymGradDev(dSD, 12,  0,  0, ParamPtr(grads, P_pde_SD_EE));
    PackSymGradDev(dSD, 24, 12, 12, ParamPtr(grads, P_pde_SD_OO));

    float* g_dm1 = ParamPtr(grads, P_pde_dm_r1);
    float* g_dm2 = ParamPtr(grads, P_pde_dm_b2);
    for (int r = 0; r < 6; ++r) {
      for (int c = 0; c < 12; ++c) {
        g_dm1[r * 12 + c] += dAR1[r * 36 + (12 + c)] - dAR1[(12 + c) * 36 + r];
        g_dm1[(6 + r) * 12 + c] += dAR1[(6 + r) * 36 + (24 + c)] - dAR1[(24 + c) * 36 + (6 + r)];
        g_dm2[r * 12 + c] += dBB2[r * 36 + (24 + c)] - dBB2[(24 + c) * 36 + r];
        g_dm2[(6 + r) * 12 + c] += dBB2[(6 + r) * 36 + (12 + c)] - dBB2[(12 + c) * 36 + (6 + r)];
      }
    }

    PackSymGradDev(dAm, 12,  0,  0, ParamPtr(grads, P_pde_Am_EE));
    PackSymGradDev(dAm, 24, 12, 12, ParamPtr(grads, P_pde_Am_OO));
    const float* dAe = dA_q + 2 * 1296;
    PackSymGradDev(dAe,  6,  0,  0, ParamPtr(grads, P_pde_Ae_pp));
    PackSymGradDev(dAe,  6,  6,  6, ParamPtr(grads, P_pde_Ae_pm));
    PackSymGradDev(dAe, 12, 12, 12, ParamPtr(grads, P_pde_Ae_mp));
    PackSymGradDev(dAe, 12, 24, 24, ParamPtr(grads, P_pde_Ae_mm));

    // Adjoint of bsp_q -> Tq -> Tspin -> pde_bT[12, 3]
    float dTq[36];
    for (int q = 0; q < 36; ++q) {
      const float sg = SgSignQ(q), rs = RsSignQ(q);
      dTq[q] = dbsp_q[0 * 36 + q] + sg * dbsp_q[1 * 36 + q] +
               rs * dbsp_q[2 * 36 + q] + (sg * rs) * dbsp_q[3 * 36 + q];
    }
    float dTspin[36];
    for (int k = 0; k < 6; ++k) {
      const int a = 2 * k, b = 2 * k + 1;
      const float dpp = dTq[k], dpm = dTq[6 + k];
      const float dmp0 = dTq[12 + 2 * k], dmp1 = dTq[12 + 2 * k + 1];
      const float dmm0 = dTq[24 + 2 * k], dmm1 = dTq[24 + 2 * k + 1];
      dTspin[3 * a + 2] = kInvSqrt2 * (dpm + dpp);
      dTspin[3 * b + 2] = kInvSqrt2 * (dpm - dpp);
      dTspin[3 * a + 0] = kInvSqrt2 * (dmp0 + dmm0);
      dTspin[3 * b + 1] = kInvSqrt2 * (dmp0 - dmm0);
      dTspin[3 * a + 1] = kInvSqrt2 * (dmp1 + dmm1);
      dTspin[3 * b + 0] = kInvSqrt2 * (dmp1 - dmm1);
    }
    const float* bT = ParamPtr(qp, P_pde_bT);
    float* g_bT = ParamPtr(grads, P_pde_bT);
    for (int a = 0; a < 12; ++a) {
      const float x = bT[3 * a + 0], y = bT[3 * a + 1], z = bT[3 * a + 2];
      const float gx = dTspin[3 * a + 0], gy = dTspin[3 * a + 1], gz = dTspin[3 * a + 2];
      const float inv = rsqrtf(x * x + y * y + z * z + 1e-12f);
      const float dot = (gx * x + gy * y + gz * z) * (inv * inv * inv);
      g_bT[3 * a + 0] += gx * inv - dot * x;
      g_bT[3 * a + 1] += gy * inv - dot * y;
      g_bT[3 * a + 2] += gz * inv - dot * z;
    }

    // Adjoint of hvec_q, om, gam
    float* g_hz = ParamPtr(grads, P_pde_hz);
    float* g_om = ParamPtr(grads, P_pde_om);
    float* g_gam = ParamPtr(grads, P_pde_gam);
    const float* pgam = ParamPtr(qp, P_pde_gam);
    for (int k = 0; k < 6; ++k) {
      g_hz[k] += kSqrt2 * dhvec_q[6 + k];
      g_om[k] += dom[2 * k] + dom[2 * k + 1];
      g_gam[k] += (dgam[2 * k] + dgam[2 * k + 1]) * SigmoidF(pgam[k]);
    }
  }
}

// =============================================================================
// 2. Shared SMEM Helper: 3-Pass Orbit-Factorized Exchange + Ast + Onsite
// =============================================================================
struct PdeSmem {
  float bufA[36][128];     // 18,432 B
  float bufB[36][128];     // 18,432 B
  float st_buf[96][128];   // 49,152 B
  uint8_t ct_s[128];       //    128 B
  float red_om[12];        //     48 B
  float red_gam[12];       //     48 B
};  // Total = 86,240 B <= 101,376 B on sm_89!

static_assert(sizeof(PdeSmem) <= 100000, "PdeSmem must fit inside sm_89 dynamic SMEM!");

// Computes dst = (add_bias ? Bb + hs*hvec : 0) + Ast_q[t] @ src + Exchange(src) + (do_onsite ? onsite(src) : 0)
// Runs on 512 threads (16 warps, gid = tid/128 in 0..3, cell = tid&127).
template <bool kAddBias, bool kDoOnsite>
__device__ __forceinline__ void DeviceFieldIrrep(
    PdeSmem& sm,
    const float (*src)[128],
    float (*dst)[128],
    const uint8_t* __restrict__ nb_tbl,
    const float* __restrict__ Bb_q,
    const float* __restrict__ A_q,
    const float* __restrict__ hvec_q,
    const float4* __restrict__ W_ir,
    const float* __restrict__ qp,
    int N, int wid, int lane, int gid, int cell, bool active) {
  const int j0 = lane * 4;

  // 1) Base: (Bb + hs*hvec) + Ast_q[t] @ src
  if (active) {
    const uint8_t t = sm.ct_s[cell];
    const float hs = (t == 0) ? 1.0f : (t == 1 ? -1.0f : 0.0f);
    const float* At = A_q + int(t) * 1296;
    if (gid == 0) {
      for (int a = 0; a < 12; ++a) {
        float acc = kAddBias ? fmaf(hs, hvec_q[a], Bb_q[a * 128 + cell]) : 0.0f;
        const float* row = At + a * 36;
#pragma unroll 4
        for (int b = 0; b < 12; ++b) acc = fmaf(row[b], src[b][cell], acc);
        dst[a][cell] = acc;
      }
    } else {
      const int a_beg = (gid - 1) * 8;
      for (int da = 0; da < 8; ++da) {
        const int a = 12 + a_beg + da;
        float acc = kAddBias ? fmaf(hs, hvec_q[a], Bb_q[a * 128 + cell]) : 0.0f;
        const float* row = At + a * 36;
#pragma unroll 4
        for (int b = 12; b < 36; ++b) acc = fmaf(row[b], src[b][cell], acc);
        dst[a][cell] = acc;
      }
    }
  } else {
    const int c_beg = gid * 9;
#pragma unroll
    for (int dc = 0; dc < 9; ++dc) dst[c_beg + dc][cell] = 0.0f;
  }

  auto write_stencil = [&](int qch, int r_c0, int r_c2, int r_c3, int r_c4,
                           int r_c1, int r_c5, int r_c6, int r_c7) {
    if (!active) {
      sm.st_buf[r_c0][cell] = 0.0f; sm.st_buf[r_c2][cell] = 0.0f;
      sm.st_buf[r_c3][cell] = 0.0f; sm.st_buf[r_c4][cell] = 0.0f;
      sm.st_buf[r_c1][cell] = 0.0f; sm.st_buf[r_c5][cell] = 0.0f;
      sm.st_buf[r_c6][cell] = 0.0f; sm.st_buf[r_c7][cell] = 0.0f;
      return;
    }
    const float* q = src[qch];
    const float a0 = q[nb_tbl[0 * N + cell]], b0 = q[nb_tbl[6 * N + cell]];
    const float a1 = q[nb_tbl[1 * N + cell]], b1 = q[nb_tbl[7 * N + cell]];
    const float E0 = a0 + b0, O0 = a0 - b0, E1 = a1 + b1, O1 = a1 - b1;
    sm.st_buf[r_c0][cell] = E0 + E1;
    sm.st_buf[r_c1][cell] = E0 - E1;
    sm.st_buf[r_c6][cell] = O0 + O1;
    sm.st_buf[r_c2][cell] = q[nb_tbl[2 * N + cell]] + q[nb_tbl[8 * N + cell]];
    sm.st_buf[r_c3][cell] = q[nb_tbl[3 * N + cell]] + q[nb_tbl[9 * N + cell]];
    const float a4 = q[nb_tbl[4 * N + cell]], b4 = q[nb_tbl[10 * N + cell]];
    const float a5 = q[nb_tbl[5 * N + cell]], b5 = q[nb_tbl[11 * N + cell]];
    const float E4 = a4 + b4, O4 = a4 - b4, E5 = a5 + b5, O5 = a5 - b5;
    sm.st_buf[r_c4][cell] = E4 + E5;
    sm.st_buf[r_c5][cell] = E4 - E5;
    sm.st_buf[r_c7][cell] = O4 + O5;
  };

  float4 y0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 y1 = y0, y2 = y0, y3 = y0;
  const IrrepWarpSpan sp = c_ir_spans[wid];

  // Pass 0: pp[0..5] & pm[0..5]
#pragma unroll
  for (int dj = 0; dj < 3; ++dj) {
    const int p = gid * 3 + dj;
    if (p < 6) {
      write_stencil(p, p, 6 + p, 12 + p, 18 + p, 60 + p, 66 + p, 72 + p, 90 + p);
    } else {
      const int k = p - 6;
      write_stencil(6 + k, 36 + k, 42 + k, 48 + k, 54 + k, 24 + k, 30 + k, 84 + k, 78 + k);
    }
  }
  __syncthreads();
  {
    const int sb = int(sp.st0_beg), kl = int(sp.st0_len), wb = int(sp.w0_off);
    for (int k = 0; k < kl; ++k) {
      const float4 x4 = LdF4(&sm.st_buf[sb + k][j0]);
      const float4 w4 = __ldg(&W_ir[wb + k]);
      Fma4(y0, w4.x, x4); Fma4(y1, w4.y, x4); Fma4(y2, w4.z, x4); Fma4(y3, w4.w, x4);
    }
  }
  __syncthreads();

  // Pass 1: mp[0..11]
#pragma unroll
  for (int dj = 0; dj < 3; ++dj) {
    const int k = gid * 3 + dj;
    write_stencil(12 + k, 24 + k, 36 + k, 48 + k, 60 + k, 72 + k, 84 + k, k, 12 + k);
  }
  __syncthreads();
  {
    const int sb = int(sp.st1_beg), kl = int(sp.st1_len), wb = int(sp.w1_off);
    for (int k = 0; k < kl; ++k) {
      const float4 x4 = LdF4(&sm.st_buf[sb + k][j0]);
      const float4 w4 = __ldg(&W_ir[wb + k]);
      Fma4(y0, w4.x, x4); Fma4(y1, w4.y, x4); Fma4(y2, w4.z, x4); Fma4(y3, w4.w, x4);
    }
  }
  __syncthreads();

  // Pass 2: mm[0..11]
#pragma unroll
  for (int dj = 0; dj < 3; ++dj) {
    const int k = gid * 3 + dj;
    write_stencil(24 + k, 48 + k, 60 + k, 72 + k, 84 + k, 24 + k, 36 + k, 12 + k, k);
  }
  __syncthreads();
  {
    const int sb = int(sp.st2_beg), kl = int(sp.st2_len), wb = int(sp.w2_off);
    for (int k = 0; k < kl; ++k) {
      const float4 x4 = LdF4(&sm.st_buf[sb + k][j0]);
      const float4 w4 = __ldg(&W_ir[wb + k]);
      Fma4(y0, w4.x, x4); Fma4(y1, w4.y, x4); Fma4(y2, w4.z, x4); Fma4(y3, w4.w, x4);
    }
  }
  __syncthreads();

  // Write exchange results into dst (half=0 first, then half=1)
  auto add4 = [&](int ch, float4 v) {
    float4 cur = LdF4(&dst[ch][j0]);
    cur.x += v.x; cur.y += v.y; cur.z += v.z; cur.w += v.w;
    *reinterpret_cast<float4*>(&dst[ch][j0]) = cur;
  };
  if (sp.half == 0) {
    add4(sp.out_base + 0, y0);
    add4(sp.out_base + 1, y1);
    add4(sp.out_base + 2, y2);
    if (sp.n_out == 4) add4(sp.out_base + 3, y3);
  }
  __syncthreads();
  if (sp.half == 1) {
    add4(sp.out_base + 0, y0);
    add4(sp.out_base + 1, y1);
    add4(sp.out_base + 2, y2);
    add4(sp.out_base + 3, y3);
  }
  __syncthreads();

  // 3) Optional onsite Walsh-Hadamard nonlinear potential (48 modes -> 12 modes/group)
  if constexpr (kDoOnsite) {
    const float* Wpp = ParamPtr(qp, P_on_Wpp);
    const float* Wpm = ParamPtr(qp, P_on_Wpm);
    const float* Wmp = ParamPtr(qp, P_on_Wmp);
    const float* Wmm = ParamPtr(qp, P_on_Wmm);
    const float* bocc = ParamPtr(qp, P_on_bocc);
    const float* bemp = ParamPtr(qp, P_on_bemp);
    const float* bsgn = ParamPtr(qp, P_on_bsgn);
    const float* al = ParamPtr(qp, P_on_al);

    // 4 groups of 128 threads -> each group handles 12 modes, writes gpp/gpm/gmp/gmm into st_buf[0..191? NO, 4*48=192 -> only 96 rows in st_buf! So do 24 modes at a time OR accumulate directly per group -> 1 thread per cell handles all 48 modes in 2 passes? Even better: 4 groups each compute 12 modes and accumulate partial b[36] into st_buf[gid*36..]? Wait: 4*36=144 > 96! Instead: 2 groups (gid 0..1 compute gpp/gpm into st_buf[0..95], then reduce; actually 1 thread per cell handles 12 modes, 4 groups -> write 48*2=96 rows: pass A = gpp[0..47], gpm[48..95], pass B = gmp[0..47], gmm[48..95] -> wait: just write g[0..47] of one sector? Better: ONLY 48 modes! Store 4*(12 modes) = 48 rows per pass? No, we have 96 rows! Pass 1 stores gpp[0..47] & gpm[48..95], wait we can compute all 48 modes in gid==0..3 (12 modes each) and store b_part? Wait: 36 floats * 2 halves = 72 <= 96 rows!)
    // SUPER CLEAN: gid in {0,1} handles modes [0..23], gid in {2,3} handles modes [24..47];
    // Actually each gid handles 12 modes -> split b[36] into 2 passes of 18 channels? NO: 48 modes takes only 48*36 FMAs = 1728 FMAs per cell!
    // Put partial sums for gid=0..3 into st_buf: first 24 channels (0..23) -> 4*24 = 96 rows! Then remaining 12 channels (24..35) -> 4*12 = 48 rows!
    // Even simpler: compute gpp, gpm, gmp, gmm for modes m = gid*12 .. gid*12+11 in registers (only 12*4 = 48 floats? No, stream over m=gid*12..gid*12+11 and accumulate 36 floats in registers -> wait: 36 regs is fine, OR accumulate directly via 2 halves!).
    float b_loc[36];
#pragma unroll
    for (int q = 0; q < 36; ++q) b_loc[q] = 0.0f;

    if (active) {
      const uint8_t t = sm.ct_s[cell];
      const float cp = (t == 2) ? 0.0f : 1.0f;
      const float ce = (t == 2) ? 1.0f : 0.0f;
      const float cm = (t == 0) ? 1.0f : (t == 1 ? -1.0f : 0.0f);

      float qv[36];
#pragma unroll
      for (int q = 0; q < 36; ++q) qv[q] = src[q][cell];

      const int m_beg = gid * 12;
      for (int m = m_beg; m < m_beg + 12; ++m) {
        float x0 = bocc[m] * cp + bemp[m] * ce;
        float x1 = bsgn[m] * cm;
        float x2 = 0.0f, x3 = 0.0f;
        const float* wpp = Wpp + m * 6;
        const float* wpm = Wpm + m * 6;
        const float* wmp = Wmp + m * 12;
        const float* wmm = Wmm + m * 12;
#pragma unroll
        for (int k = 0; k < 6; ++k) {
          x0 = fmaf(wpp[k], qv[k], x0);
          x1 = fmaf(wpm[k], qv[6 + k], x1);
        }
#pragma unroll
        for (int k = 0; k < 12; ++k) {
          x2 = fmaf(wmp[k], qv[12 + k], x2);
          x3 = fmaf(wmm[k], qv[24 + k], x3);
        }
        const float al4 = 0.25f * al[m];
        const float g0 = al4 * tanhf(x0 + x1 + x2 + x3);
        const float g1 = al4 * tanhf(x0 + x1 - x2 - x3);
        const float g2 = al4 * tanhf(x0 - x1 + x2 - x3);
        const float g3 = al4 * tanhf(x0 - x1 - x2 + x3);
        const float gpp = (g0 + g1) + (g2 + g3);
        const float gpm = (g0 + g1) - (g2 + g3);
        const float gmp = (g0 - g1) + (g2 - g3);
        const float gmm = (g0 - g1) - (g2 - g3);
#pragma unroll
        for (int k = 0; k < 6; ++k) {
          b_loc[k] = fmaf(wpp[k], gpp, b_loc[k]);
          b_loc[6 + k] = fmaf(wpm[k], gpm, b_loc[6 + k]);
        }
#pragma unroll
        for (int k = 0; k < 12; ++k) {
          b_loc[12 + k] = fmaf(wmp[k], gmp, b_loc[12 + k]);
          b_loc[24 + k] = fmaf(wmm[k], gmm, b_loc[24 + k]);
        }
      }
    }

    // Reduce 4 groups across st_buf (2 passes: ch 0..23 -> 96 rows, ch 24..35 -> 48 rows)
    if (active) {
      for (int q = 0; q < 24; ++q) sm.st_buf[gid * 24 + q][cell] = b_loc[q];
    }
    __syncthreads();
    if (active) {
      const int q0 = gid * 6;
      for (int dq = 0; dq < 6; ++dq) {
        const int q = q0 + dq;
        dst[q][cell] += sm.st_buf[0 * 24 + q][cell] + sm.st_buf[1 * 24 + q][cell] +
                        sm.st_buf[2 * 24 + q][cell] + sm.st_buf[3 * 24 + q][cell];
      }
    }
    __syncthreads();
    if (active) {
      for (int q = 0; q < 12; ++q) sm.st_buf[gid * 12 + q][cell] = b_loc[24 + q];
    }
    __syncthreads();
    if (active) {
      const int q0 = gid * 3;
      for (int dq = 0; dq < 3; ++dq) {
        const int q = q0 + dq;
        dst[24 + q][cell] += sm.st_buf[0 * 12 + q][cell] + sm.st_buf[1 * 12 + q][cell] +
                             sm.st_buf[2 * 12 + q][cell] + sm.st_buf[3 * 12 + q][cell];
      }
    }
    __syncthreads();
  }
}

// =============================================================================
// 3. Fused Single-CTA-per-Board Stage-1 PDE Forward Kernel
// =============================================================================
__global__ void __launch_bounds__(512, 1)
PdeRelaxFwdKernel(int B, int N, int kp, float dt,
                                  const uint8_t* __restrict__ ct_all,
                                  const float* __restrict__ Q_init,
                                  const uint8_t* __restrict__ nb_tbl,
                                  const float* __restrict__ Bb_q,
                                  const float* __restrict__ A_q,
                                  const float* __restrict__ hvec_q,
                                  const float* __restrict__ om,
                                  const float* __restrict__ gam,
                                  const float4* __restrict__ W_ir,
                                  const float* __restrict__ qp,
                                  float* __restrict__ Q_hist_out,
                                  float* __restrict__ Bf_q_final_out) {
  extern __shared__ char smem_raw[];
  PdeSmem& sm = *reinterpret_cast<PdeSmem*>(smem_raw);

  const int b = blockIdx.x;
  if (b >= B) return;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int gid = tid >> 7;    // 0..3
  const int cell = tid & 127;
  const bool active = (cell < N);

  if (gid == 0) {
    sm.ct_s[cell] = active ? ct_all[b * N + cell] : uint8_t(2);
  }
  __syncthreads();

  // Initialize Q_s in sm.bufA
  if (Q_init != nullptr) {
    const float* qi = Q_init + size_t(b) * 36 * N;
    const int c0 = gid * 9;
    for (int dc = 0; dc < 9; ++dc) {
      const int ch = c0 + dc;
      sm.bufA[ch][cell] = active ? qi[ch * N + cell] : 0.0f;
    }
  } else {
    const uint8_t t = sm.ct_s[cell];
    const float qpp_v = (active && t == 2) ? kSqrt2 : 0.0f;
    const float qpm_v = active ? ((t == 0) ? kSqrt2 : (t == 1 ? -kSqrt2 : 0.0f)) : 0.0f;
    const int c0 = gid * 9;
    for (int dc = 0; dc < 9; ++dc) {
      const int ch = c0 + dc;
      float v = 0.0f;
      if (ch < 6) v = qpp_v;
      else if (ch < 12) v = qpm_v;
      sm.bufA[ch][cell] = v;
    }
  }
  __syncthreads();

  auto save_Q = [&](int step_idx) {
    if (!Q_hist_out || !active) return;
    float* dst = Q_hist_out + (size_t(step_idx) * B + b) * 36 * N;
    const int c0 = gid * 9;
    for (int dc = 0; dc < 9; ++dc) {
      const int ch = c0 + dc;
      dst[ch * N + cell] = sm.bufA[ch][cell];
    }
  };

  save_Q(0);

  for (int t = 0; t < kp; ++t) {
    DeviceFieldIrrep<true, true>(sm, sm.bufA, sm.bufB, nb_tbl, Bb_q, A_q, hvec_q, W_ir, qp,
                                 N, wid, lane, gid, cell, active);

    // Exact Cayley Retraction (gid 0..3 -> handles 6 spin pairs split across threads:
    // Actually each pair k=0..5 -> 2 spins (a=2k, b=2k+1); gid 0..2 handles 2 pairs each!)
    if (active && gid < 3) {
      for (int dp = 0; dp < 2; ++dp) {
        const int k = gid * 2 + dp;
        const float qpp = sm.bufA[k][cell], qpm = sm.bufA[6 + k][cell];
        const float qmp0 = sm.bufA[12 + 2 * k][cell], qmp1 = sm.bufA[12 + 2 * k + 1][cell];
        const float qmm0 = sm.bufA[24 + 2 * k][cell], qmm1 = sm.bufA[24 + 2 * k + 1][cell];

        const float bpp = sm.bufB[k][cell], bpm = sm.bufB[6 + k][cell];
        const float bmp0 = sm.bufB[12 + 2 * k][cell], bmp1 = sm.bufB[12 + 2 * k + 1][cell];
        const float bmm0 = sm.bufB[24 + 2 * k][cell], bmm1 = sm.bufB[24 + 2 * k + 1][cell];

        auto cayley_spin = [&](float sx, float sy, float sz, float bx, float by, float bz,
                               float om_v, float gam_v, float& nx, float& ny, float& nz) {
          const float cx = sy * bz - sz * by;
          const float cy = sz * bx - sx * bz;
          const float cz = sx * by - sy * bx;
          const float ox = dt * (om_v * bx + gam_v * cx);
          const float oy = dt * (om_v * by + gam_v * cy);
          const float oz = dt * (om_v * bz + gam_v * cz);
          const float on2 = ox * ox + oy * oy + oz * oz;
          const float inv = 1.0f / (1.0f + 0.25f * on2);
          const float os = ox * sx + oy * sy + oz * sz;
          const float c1 = 1.0f - 0.25f * on2;
          const float oxs_x = oy * sz - oz * sy;
          const float oxs_y = oz * sx - ox * sz;
          const float oxs_z = ox * sy - oy * sx;
          nx = (c1 * sx + oxs_x + 0.5f * os * ox) * inv;
          ny = (c1 * sy + oxs_y + 0.5f * os * oy) * inv;
          nz = (c1 * sz + oxs_z + 0.5f * os * oz) * inv;
        };

        const float om_v = om[2 * k], gam_v = gam[2 * k];
        float sxa = kInvSqrt2 * (qmp0 + qmm0), sya = kInvSqrt2 * (qmp1 + qmm1), sza = kInvSqrt2 * (qpm + qpp);
        float sxb = kInvSqrt2 * (qmp1 - qmm1), syb = kInvSqrt2 * (qmp0 - qmm0), szb = kInvSqrt2 * (qpm - qpp);
        float bxa = kInvSqrt2 * (bmp0 + bmm0), bya = kInvSqrt2 * (bmp1 + bmm1), bza = kInvSqrt2 * (bpm + bpp);
        float bxb = kInvSqrt2 * (bmp1 - bmm1), byb = kInvSqrt2 * (bmp0 - bmm0), bzb = kInvSqrt2 * (bpm - bpp);

        float nxa, nya, nza, nxb, nyb, nzb;
        cayley_spin(sxa, sya, sza, bxa, bya, bza, om_v, gam_v, nxa, nya, nza);
        cayley_spin(sxb, syb, szb, bxb, byb, bzb, om_v, gam_v, nxb, nyb, nzb);

        sm.bufA[k][cell] = kInvSqrt2 * (nza - nzb);
        sm.bufA[6 + k][cell] = kInvSqrt2 * (nza + nzb);
        sm.bufA[12 + 2 * k][cell] = kInvSqrt2 * (nxa + nyb);
        sm.bufA[12 + 2 * k + 1][cell] = kInvSqrt2 * (nya + nxb);
        sm.bufA[24 + 2 * k][cell] = kInvSqrt2 * (nxa - nyb);
        sm.bufA[24 + 2 * k + 1][cell] = kInvSqrt2 * (nya - nxb);
      }
    }
    __syncthreads();
    save_Q(t + 1);
  }

  // Final field Bf_q(S_final)
  if (Bf_q_final_out != nullptr) {
    DeviceFieldIrrep<true, true>(sm, sm.bufA, sm.bufB, nb_tbl, Bb_q, A_q, hvec_q, W_ir, qp,
                                 N, wid, lane, gid, cell, active);
    if (active) {
      float* dst = Bf_q_final_out + size_t(b) * 36 * N;
      const int c0 = gid * 9;
      for (int dc = 0; dc < 9; ++dc) {
        const int ch = c0 + dc;
        dst[ch * N + cell] = sm.bufB[ch][cell];
      }
    }
  }
}

// =============================================================================
// 4. Fused Single-CTA-per-Board Stage-1 PDE Reverse-Time Adjoint Kernel
//    Computes exact dQ_init, dBf_q_hist[0..kp], dom[12], dgam[12]!
// =============================================================================
__device__ __forceinline__ void DeviceOnsiteAdjointDq(
    PdeSmem& sm,
    const float (*Q_s)[128],
    const float (*dBf_q)[128],
    const float* __restrict__ qp,
    float* __restrict__ dQ_cur_board,
    int N, int gid, int cell, bool active) {
  // Computes dQ_on = (d onsite_wh(Q_s) / d Q_s)^T @ dBf_q and adds into dQ_cur_board[36, N]
  const float* Wpp = ParamPtr(qp, P_on_Wpp);
  const float* Wpm = ParamPtr(qp, P_on_Wpm);
  const float* Wmp = ParamPtr(qp, P_on_Wmp);
  const float* Wmm = ParamPtr(qp, P_on_Wmm);
  const float* bocc = ParamPtr(qp, P_on_bocc);
  const float* bemp = ParamPtr(qp, P_on_bemp);
  const float* bsgn = ParamPtr(qp, P_on_bsgn);
  const float* al = ParamPtr(qp, P_on_al);

  // Accumulate dq[0..23] directly in bank-conflict-free SMEM sm.st_buf[gid*24 + q][cell]
  // and dq[24..35] in 12 registers -> eliminates ALL 444 B local-memory register spills!
  float dq_mm[12];
#pragma unroll
  for (int q = 0; q < 12; ++q) dq_mm[q] = 0.0f;
  if (active) {
    for (int q = 0; q < 24; ++q) sm.st_buf[gid * 24 + q][cell] = 0.0f;

    const uint8_t t = sm.ct_s[cell];
    const float cp = (t == 2) ? 0.0f : 1.0f;
    const float ce = (t == 2) ? 1.0f : 0.0f;
    const float cm = (t == 0) ? 1.0f : (t == 1 ? -1.0f : 0.0f);

    const int m_beg = gid * 12;
    for (int m = m_beg; m < m_beg + 12; ++m) {
      float x0 = bocc[m] * cp + bemp[m] * ce;
      float x1 = bsgn[m] * cm;
      float x2 = 0.0f, x3 = 0.0f;
      float dgpp = 0.0f, dgpm = 0.0f, dgmp = 0.0f, dgmm = 0.0f;
      const float* wpp = Wpp + m * 6;
      const float* wpm = Wpm + m * 6;
      const float* wmp = Wmp + m * 12;
      const float* wmm = Wmm + m * 12;
#pragma unroll
      for (int k = 0; k < 6; ++k) {
        const float q0 = Q_s[k][cell], q1 = Q_s[6 + k][cell];
        const float b0 = dBf_q[k][cell], b1 = dBf_q[6 + k][cell];
        x0 = fmaf(wpp[k], q0, x0);
        x1 = fmaf(wpm[k], q1, x1);
        dgpp = fmaf(wpp[k], b0, dgpp);
        dgpm = fmaf(wpm[k], b1, dgpm);
      }
#pragma unroll
      for (int k = 0; k < 12; ++k) {
        const float q2 = Q_s[12 + k][cell], q3 = Q_s[24 + k][cell];
        const float b2 = dBf_q[12 + k][cell], b3 = dBf_q[24 + k][cell];
        x2 = fmaf(wmp[k], q2, x2);
        x3 = fmaf(wmm[k], q3, x3);
        dgmp = fmaf(wmp[k], b2, dgmp);
        dgmm = fmaf(wmm[k], b3, dgmm);
      }
      const float th0 = tanhf(x0 + x1 + x2 + x3);
      const float th1 = tanhf(x0 + x1 - x2 - x3);
      const float th2 = tanhf(x0 - x1 + x2 - x3);
      const float th3 = tanhf(x0 - x1 - x2 + x3);
      const float dg0 = (dgpp + dgpm) + (dgmp + dgmm);
      const float dg1 = (dgpp + dgpm) - (dgmp + dgmm);
      const float dg2 = (dgpp - dgpm) + (dgmp - dgmm);
      const float dg3 = (dgpp - dgpm) - (dgmp - dgmm);
      const float al4 = 0.25f * al[m];
      const float da0 = dg0 * al4 * (1.0f - th0 * th0);
      const float da1 = dg1 * al4 * (1.0f - th1 * th1);
      const float da2 = dg2 * al4 * (1.0f - th2 * th2);
      const float da3 = dg3 * al4 * (1.0f - th3 * th3);
      const float dx0 = (da0 + da1) + (da2 + da3);
      const float dx1 = (da0 + da1) - (da2 + da3);
      const float dx2 = (da0 - da1) + (da2 - da3);
      const float dx3 = (da0 - da1) - (da2 - da3);
#pragma unroll
      for (int k = 0; k < 6; ++k) {
        sm.st_buf[gid * 24 + k][cell] = fmaf(wpp[k], dx0, sm.st_buf[gid * 24 + k][cell]);
        sm.st_buf[gid * 24 + 6 + k][cell] = fmaf(wpm[k], dx1, sm.st_buf[gid * 24 + 6 + k][cell]);
      }
#pragma unroll
      for (int k = 0; k < 12; ++k) {
        sm.st_buf[gid * 24 + 12 + k][cell] = fmaf(wmp[k], dx2, sm.st_buf[gid * 24 + 12 + k][cell]);
        dq_mm[k] = fmaf(wmm[k], dx3, dq_mm[k]);
      }
    }
  }
  __syncthreads();
  if (active) {
    const int q0 = gid * 6;
    for (int dq = 0; dq < 6; ++dq) {
      const int q = q0 + dq;
      dQ_cur_board[q * N + cell] += sm.st_buf[0 * 24 + q][cell] + sm.st_buf[1 * 24 + q][cell] +
                                    sm.st_buf[2 * 24 + q][cell] + sm.st_buf[3 * 24 + q][cell];
    }
  }
  __syncthreads();
  if (active) {
    for (int q = 0; q < 12; ++q) sm.st_buf[gid * 12 + q][cell] = dq_mm[q];
  }
  __syncthreads();
  if (active) {
    const int q0 = gid * 3;
    for (int dq = 0; dq < 3; ++dq) {
      const int q = q0 + dq;
      dQ_cur_board[(24 + q) * N + cell] += sm.st_buf[0 * 12 + q][cell] + sm.st_buf[1 * 12 + q][cell] +
                                           sm.st_buf[2 * 12 + q][cell] + sm.st_buf[3 * 12 + q][cell];
    }
  }
  __syncthreads();
}

__global__ void __launch_bounds__(512, 1)
PdeRelaxBwdKernel(int B, int N, int kp, float dt,
                                  const uint8_t* __restrict__ ct_all,
                                  const uint8_t* __restrict__ nb_tbl,
                                  const float* __restrict__ Bb_q,
                                  const float* __restrict__ A_q,
                                  const float* __restrict__ hvec_q,
                                  const float* __restrict__ om,
                                  const float* __restrict__ gam,
                                  const float4* __restrict__ W_ir,
                                  const float* __restrict__ qp,
                                  const float* __restrict__ Q_hist,
                                  const float* __restrict__ dQ_final,
                                  const float* __restrict__ dBf_q_final,
                                  float* __restrict__ dQ_cur_all,
                                  float* __restrict__ dBf_q_hist_out,
                                  float* __restrict__ dom_out,
                                  float* __restrict__ dgam_out) {
  extern __shared__ char smem_raw[];
  PdeSmem& sm = *reinterpret_cast<PdeSmem*>(smem_raw);

  const int b = blockIdx.x;
  if (b >= B) return;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int gid = tid >> 7;
  const int cell = tid & 127;
  const bool active = (cell < N);

  if (gid == 0) sm.ct_s[cell] = active ? ct_all[b * N + cell] : uint8_t(2);
  if (tid < 12) {
    sm.red_om[tid] = 0.0f;
    sm.red_gam[tid] = 0.0f;
  }
  __syncthreads();

  float* dQ_cur = dQ_cur_all + size_t(b) * 36 * N;

  // Copy initial dQ_final -> dQ_cur, and load Q_hist[kp] -> bufA, dBf_q_final -> bufB
  {
    const float* Q_last = Q_hist + (size_t(kp) * B + b) * 36 * N;
    const float* dQ_f = dQ_final + size_t(b) * 36 * N;
    const float* dBf_f = dBf_q_final + size_t(b) * 36 * N;
    float* dBf_slot = dBf_q_hist_out + (size_t(kp) * B + b) * 36 * N;
    const int c0 = gid * 9;
    for (int dc = 0; dc < 9; ++dc) {
      const int ch = c0 + dc;
      if (active) {
        const float qv = Q_last[ch * N + cell];
        const float dbf = dBf_f[ch * N + cell];
        dQ_cur[ch * N + cell] = dQ_f[ch * N + cell];
        dBf_slot[ch * N + cell] = dbf;
        sm.bufA[ch][cell] = qv;
        sm.bufB[ch][cell] = dbf;
      } else {
        sm.bufA[ch][cell] = 0.0f;
        sm.bufB[ch][cell] = 0.0f;
      }
    }
  }
  __syncthreads();

  // Adjoint of final B_cold = field(S_cold): dQ_cur += field_adjoint(Q_last, dBf_q_final)
  DeviceOnsiteAdjointDq(sm, sm.bufA, sm.bufB, qp, dQ_cur, N, gid, cell, active);
  // Exchange + Ast adjoint (exact self-adjoint linear operator: src=bufB [dBf_q] -> dst=bufA!)
  DeviceFieldIrrep<false, false>(sm, sm.bufB, sm.bufA, nb_tbl, Bb_q, A_q, hvec_q, W_ir, qp,
                                 N, wid, lane, gid, cell, active);
  if (active) {
    const int c0 = gid * 9;
    for (int dc = 0; dc < 9; ++dc) {
      const int ch = c0 + dc;
      dQ_cur[ch * N + cell] += sm.bufA[ch][cell];
    }
  }
  __syncthreads();

  // Reverse-time loop t = kp - 1 down to 0
  // Scalar accumulators + #pragma unroll on dp=0..1 -> ZERO local-memory stack spills!
  float dom0 = 0.0f, dom1 = 0.0f, dom2 = 0.0f, dom3 = 0.0f;
  float dgam0 = 0.0f, dgam1 = 0.0f, dgam2 = 0.0f, dgam3 = 0.0f;

  for (int t = kp - 1; t >= 0; --t) {
    // 1) Load Q_hist[t] -> bufA
    const float* Qt = Q_hist + (size_t(t) * B + b) * 36 * N;
    {
      const int c0 = gid * 9;
      for (int dc = 0; dc < 9; ++dc) {
        const int ch = c0 + dc;
        sm.bufA[ch][cell] = active ? Qt[ch * N + cell] : 0.0f;
      }
    }
    __syncthreads();

    // 2) Recompute Bf_q(Qt) -> bufB
    DeviceFieldIrrep<true, true>(sm, sm.bufA, sm.bufB, nb_tbl, Bb_q, A_q, hvec_q, W_ir, qp,
                                 N, wid, lane, gid, cell, active);

    // 3) Exact Cayley Backward:
    //    Reads Q_s (bufA), Bf_q (bufB), dQ_next (dQ_cur).
    //    Writes dQ_cay -> dQ_cur, dBf_q -> bufB AND dBf_q_hist_out[t]!
    if (active && gid < 3) {
      float* dBf_slot = dBf_q_hist_out + (size_t(t) * B + b) * 36 * N;
#pragma unroll
      for (int dp = 0; dp < 2; ++dp) {
        const int k = gid * 2 + dp;
        const float qpp = sm.bufA[k][cell], qpm = sm.bufA[6 + k][cell];
        const float qmp0 = sm.bufA[12 + 2 * k][cell], qmp1 = sm.bufA[12 + 2 * k + 1][cell];
        const float qmm0 = sm.bufA[24 + 2 * k][cell], qmm1 = sm.bufA[24 + 2 * k + 1][cell];

        const float bpp = sm.bufB[k][cell], bpm = sm.bufB[6 + k][cell];
        const float bmp0 = sm.bufB[12 + 2 * k][cell], bmp1 = sm.bufB[12 + 2 * k + 1][cell];
        const float bmm0 = sm.bufB[24 + 2 * k][cell], bmm1 = sm.bufB[24 + 2 * k + 1][cell];

        const float dqpp = dQ_cur[k * N + cell], dqpm = dQ_cur[(6 + k) * N + cell];
        const float dqmp0 = dQ_cur[(12 + 2 * k) * N + cell], dqmp1 = dQ_cur[(12 + 2 * k + 1) * N + cell];
        const float dqmm0 = dQ_cur[(24 + 2 * k) * N + cell], dqmm1 = dQ_cur[(24 + 2 * k + 1) * N + cell];

        auto cayley_bwd_spin = [&](float sx, float sy, float sz,
                                   float bx, float by, float bz,
                                   float gx, float gy, float gz,
                                   float om_v, float gam_v,
                                   float& dsx, float& dsy, float& dsz,
                                   float& dbx, float& dby, float& dbz,
                                   float& dom_a, float& dgam_a) {
          const float cx = sy * bz - sz * by;
          const float cy = sz * bx - sx * bz;
          const float cz = sx * by - sy * bx;
          const float ox = dt * (om_v * bx + gam_v * cx);
          const float oy = dt * (om_v * by + gam_v * cy);
          const float oz = dt * (om_v * bz + gam_v * cz);
          const float on2 = ox * ox + oy * oy + oz * oz;
          const float inv = 1.0f / (1.0f + 0.25f * on2);
          const float os = ox * sx + oy * sy + oz * sz;
          const float c1 = 1.0f - 0.25f * on2;
          const float nx = c1 * sx + (oy * sz - oz * sy) + 0.5f * os * ox;
          const float ny = c1 * sy + (oz * sx - ox * sz) + 0.5f * os * oy;
          const float nz = c1 * sz + (ox * sy - oy * sx) + 0.5f * os * oz;

          const float dnx = gx * inv, dny = gy * inv, dnz = gz * inv;
          const float dinv_dot = (gx * nx + gy * ny + gz * nz) * (inv * inv);
          const float dOn2 = -0.25f * dinv_dot - 0.25f * (dnx * sx + dny * sy + dnz * sz);
          const float dOs = 0.5f * (dnx * ox + dny * oy + dnz * oz);

          const float dox = (2.0f * dOn2) * ox + (sy * dnz - sz * dny) + (0.5f * os) * dnx + dOs * sx;
          const float doy = (2.0f * dOn2) * oy + (sz * dnx - sx * dnz) + (0.5f * os) * dny + dOs * sy;
          const float doz = (2.0f * dOn2) * oz + (sx * dny - sy * dnx) + (0.5f * os) * dnz + dOs * sz;

          dsx = c1 * dnx + (dny * oz - dnz * oy) + dOs * ox;
          dsy = c1 * dny + (dnz * ox - dnx * oz) + dOs * oy;
          dsz = c1 * dnz + (dnx * oy - dny * ox) + dOs * oz;

          const float dtx = dt * dox, dty = dt * doy, dtz = dt * doz;
          dom_a += dtx * bx + dty * by + dtz * bz;
          dgam_a += dtx * cx + dty * cy + dtz * cz;

          dbx = om_v * dtx; dby = om_v * dty; dbz = om_v * dtz;
          const float dcx = gam_v * dtx, dcy = gam_v * dty, dcz = gam_v * dtz;
          dsx += by * dcz - bz * dcy;
          dsy += bz * dcx - bx * dcz;
          dsz += bx * dcy - by * dcx;
          dbx += dcy * sz - dcz * sy;
          dby += dcz * sx - dcx * sz;
          dbz += dcx * sy - dcy * sx;
        };

        const float om_v = om[2 * k], gam_v = gam[2 * k];
        const float sxa = kInvSqrt2 * (qmp0 + qmm0), sya = kInvSqrt2 * (qmp1 + qmm1), sza = kInvSqrt2 * (qpm + qpp);
        const float sxb = kInvSqrt2 * (qmp1 - qmm1), syb = kInvSqrt2 * (qmp0 - qmm0), szb = kInvSqrt2 * (qpm - qpp);
        const float bxa = kInvSqrt2 * (bmp0 + bmm0), bya = kInvSqrt2 * (bmp1 + bmm1), bza = kInvSqrt2 * (bpm + bpp);
        const float bxb = kInvSqrt2 * (bmp1 - bmm1), byb = kInvSqrt2 * (bmp0 - bmm0), bzb = kInvSqrt2 * (bpm - bpp);
        const float gxa = kInvSqrt2 * (dqmp0 + dqmm0), gya = kInvSqrt2 * (dqmp1 + dqmm1), gza = kInvSqrt2 * (dqpm + dqpp);
        const float gxb = kInvSqrt2 * (dqmp1 - dqmm1), gyb = kInvSqrt2 * (dqmp0 - dqmm0), gzb = kInvSqrt2 * (dqpm - dqpp);

        float dsxa, dsya, dsza, dbxa, dbya, dbza;
        float dsxb, dsyb, dszb, dbxb, dbyb, dbzb;
        cayley_bwd_spin(sxa, sya, sza, bxa, bya, bza, gxa, gya, gza, om_v, gam_v,
                        dsxa, dsya, dsza, dbxa, dbya, dbza,
                        (dp == 0 ? dom0 : dom2), (dp == 0 ? dgam0 : dgam2));
        cayley_bwd_spin(sxb, syb, szb, bxb, byb, bzb, gxb, gyb, gzb, om_v, gam_v,
                        dsxb, dsyb, dszb, dbxb, dbyb, dbzb,
                        (dp == 0 ? dom1 : dom3), (dp == 0 ? dgam1 : dgam3));

        dQ_cur[k * N + cell] = kInvSqrt2 * (dsza - dszb);
        dQ_cur[(6 + k) * N + cell] = kInvSqrt2 * (dsza + dszb);
        dQ_cur[(12 + 2 * k) * N + cell] = kInvSqrt2 * (dsxa + dsyb);
        dQ_cur[(12 + 2 * k + 1) * N + cell] = kInvSqrt2 * (dsya + dsxb);
        dQ_cur[(24 + 2 * k) * N + cell] = kInvSqrt2 * (dsxa - dsyb);
        dQ_cur[(24 + 2 * k + 1) * N + cell] = kInvSqrt2 * (dsya - dsxb);

        const float dbf_pp = kInvSqrt2 * (dbza - dbzb);
        const float dbf_pm = kInvSqrt2 * (dbza + dbzb);
        const float dbf_mp0 = kInvSqrt2 * (dbxa + dbyb);
        const float dbf_mp1 = kInvSqrt2 * (dbya + dbxb);
        const float dbf_mm0 = kInvSqrt2 * (dbxa - dbyb);
        const float dbf_mm1 = kInvSqrt2 * (dbya - dbxb);

        sm.bufB[k][cell] = dbf_pp;
        sm.bufB[6 + k][cell] = dbf_pm;
        sm.bufB[12 + 2 * k][cell] = dbf_mp0;
        sm.bufB[12 + 2 * k + 1][cell] = dbf_mp1;
        sm.bufB[24 + 2 * k][cell] = dbf_mm0;
        sm.bufB[24 + 2 * k + 1][cell] = dbf_mm1;

        dBf_slot[k * N + cell] = dbf_pp;
        dBf_slot[(6 + k) * N + cell] = dbf_pm;
        dBf_slot[(12 + 2 * k) * N + cell] = dbf_mp0;
        dBf_slot[(12 + 2 * k + 1) * N + cell] = dbf_mp1;
        dBf_slot[(24 + 2 * k) * N + cell] = dbf_mm0;
        dBf_slot[(24 + 2 * k + 1) * N + cell] = dbf_mm1;
      }
    } else if (!active && gid < 3) {
#pragma unroll
      for (int dp = 0; dp < 2; ++dp) {
        const int k = gid * 2 + dp;
        sm.bufB[k][cell] = 0.0f;
        sm.bufB[6 + k][cell] = 0.0f;
        sm.bufB[12 + 2 * k][cell] = 0.0f;
        sm.bufB[12 + 2 * k + 1][cell] = 0.0f;
        sm.bufB[24 + 2 * k][cell] = 0.0f;
        sm.bufB[24 + 2 * k + 1][cell] = 0.0f;
      }
    }
    __syncthreads();

    // 4) Onsite adjoint dQ += onsite_bwd(Q_s [bufA], dBf_q [bufB])
    DeviceOnsiteAdjointDq(sm, sm.bufA, sm.bufB, qp, dQ_cur, N, gid, cell, active);

    // 5) Exchange + Ast adjoint dQ += field_lin_adj(dBf_q [bufB] -> bufA)
    DeviceFieldIrrep<false, false>(sm, sm.bufB, sm.bufA, nb_tbl, Bb_q, A_q, hvec_q, W_ir, qp,
                                   N, wid, lane, gid, cell, active);
    if (active) {
      const int c0 = gid * 9;
      for (int dc = 0; dc < 9; ++dc) {
        const int ch = c0 + dc;
        dQ_cur[ch * N + cell] += sm.bufA[ch][cell];
      }
    }
    __syncthreads();
  }

  // Reduce dom & dgam across cells within CTA -> atomicAdd once per CTA!
  if (active && gid < 3) {
    const int k0 = gid * 2, k1 = gid * 2 + 1;
    atomicAdd(&sm.red_om[2 * k0 + 0], dom0);
    atomicAdd(&sm.red_om[2 * k0 + 1], dom1);
    atomicAdd(&sm.red_om[2 * k1 + 0], dom2);
    atomicAdd(&sm.red_om[2 * k1 + 1], dom3);
    atomicAdd(&sm.red_gam[2 * k0 + 0], dgam0);
    atomicAdd(&sm.red_gam[2 * k0 + 1], dgam1);
    atomicAdd(&sm.red_gam[2 * k1 + 0], dgam2);
    atomicAdd(&sm.red_gam[2 * k1 + 1], dgam3);
  }
  __syncthreads();
  if (tid < 12) {
    atomicAdd(&dom_out[tid], sm.red_om[tid]);
    atomicAdd(&dgam_out[tid], sm.red_gam[tid]);
  }
}

// =============================================================================
// 5. High-Throughput L2-Resident Stage-1 Parameter Gradient Kernels
//    (1x HBM read for Onsite + L2-chunked cuBLAS GEMMs for Exchange & Ast!)
// =============================================================================
template <typename T>
__device__ __forceinline__ T FromF32Pde(float v);
template <>
__device__ __forceinline__ float FromF32Pde<float>(float v) { return v; }

// =============================================================================
// 5. Fused SMEM-Resident PTX Tensor-Core (m16n8k16 BF16->FP32) Exchange + Ast
//    Parameter Gradient Kernel: reads Q_hist & dBf_q_hist ONCE (1x HBM = 0.99 ms),
//    computes all 6 dM_q[36x36] + 3 dA_q[36x36] in 36 FP32 registers/thread
//    with ZERO HBM intermediates and ZERO SMEM bank conflicts!
// =============================================================================
__global__ void __launch_bounds__(512, 2)
PdeGradExchangeBf16TcKernel(int TB, int B, int N,
                            const uint8_t* __restrict__ ct_all,
                            const uint8_t* __restrict__ nb_tbl,
                            const float* __restrict__ Q_hist,
                            const float* __restrict__ dBf_q_hist,
                            float* __restrict__ dM_q,
                            float* __restrict__ dA_q) {
  // 16 warps = 512 threads; warps 0..14 own 15 16x8 tiles covering 48x40 >= 36x36!
  // Stride 68 u32s/row (68 % 32 == 4) -> 32 lanes hit 32 distinct SMEM banks (0 conflicts)!
  __shared__ uint32_t Q_bf[48][68];
  __shared__ uint32_t dBf_bf[48][68];
  __shared__ uint32_t Tmp_bf[48][68];
  __shared__ uint8_t nb_s[6][128];
  __shared__ uint8_t ct_s[128];

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int tr = wid / 5;
  const int tc_tile = wid - tr * 5;
  const int row0 = tr * 16;
  const int col0 = tc_tile * 8;

  for (int idx = tid; idx < 6 * 128; idx += 512) {
    const int p = idx >> 7;
    const int i = idx & 127;
    nb_s[p][i] = (i < N) ? nb_tbl[(6 + p) * N + i] : uint8_t(N);
  }
  for (int idx = tid; idx < 12 * 64; idx += 512) {
    const int r = 36 + (idx >> 6);
    const int c = idx & 63;
    Q_bf[r][c] = 0u;
    dBf_bf[r][c] = 0u;
    Tmp_bf[r][c] = 0u;
  }
  __syncthreads();

  float acc[9][4] = {};
  const uint16_t* Q_u16 = reinterpret_cast<const uint16_t*>(&Q_bf[0][0]);
  const uint16_t* dBf_u16 = reinterpret_cast<const uint16_t*>(&dBf_bf[0][0]);

  auto run_mma = [&](const uint32_t (*B_sm)[68], float c[4]) {
    if (wid < 15) {
      const int rA0 = row0 + g;
      const int rA1 = rA0 + 8;
      const int rB = col0 + g;
#pragma unroll
      for (int k8 = 0; k8 < 64; k8 += 8) {
        const uint32_t a0 = Tmp_bf[rA0][k8 + t4];
        const uint32_t a1 = Tmp_bf[rA1][k8 + t4];
        const uint32_t a2 = Tmp_bf[rA0][k8 + t4 + 4];
        const uint32_t a3 = Tmp_bf[rA1][k8 + t4 + 4];
        const uint32_t b0 = B_sm[rB][k8 + t4];
        const uint32_t b1 = B_sm[rB][k8 + t4 + 4];
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
    }
  };

  for (int tb = blockIdx.x; tb < TB; tb += gridDim.x) {
    const int b = tb % B;
    if (tid < 128) ct_s[tid] = (tid < N) ? ct_all[b * N + tid] : uint8_t(3);

    const float* Qp = Q_hist + size_t(tb) * 36 * N;
    const float* dBp = dBf_q_hist + size_t(tb) * 36 * N;
    for (int idx = tid; idx < 36 * 64; idx += 512) {
      const int ch = idx >> 6;
      const int c = idx & 63;
      const int i0 = c * 2;
      const int i1 = i0 + 1;
      const float q0 = (i0 < N) ? Qp[ch * N + i0] : 0.0f;
      const float q1 = (i1 < N) ? Qp[ch * N + i1] : 0.0f;
      const float d0 = (i0 < N) ? dBp[ch * N + i0] : 0.0f;
      const float d1 = (i1 < N) ? dBp[ch * N + i1] : 0.0f;
      const __nv_bfloat162 q2 = __floats2bfloat162_rn(q0, q1);
      const __nv_bfloat162 d2 = __floats2bfloat162_rn(d0, d1);
      Q_bf[ch][c] = *reinterpret_cast<const uint32_t*>(&q2);
      dBf_bf[ch][c] = *reinterpret_cast<const uint32_t*>(&d2);
    }
    __syncthreads();

    // 6 exchange shifts: dM_q[p] += dBf_sh[p] @ Q^T + Q_sh[p] @ dBf^T
#pragma unroll
    for (int p = 0; p < 6; ++p) {
      for (int idx = tid; idx < 36 * 64; idx += 512) {
        const int ch = idx >> 6;
        const int c = idx & 63;
        const uint8_t j0 = nb_s[p][c * 2];
        const uint8_t j1 = nb_s[p][c * 2 + 1];
        const uint16_t u0 = (j0 < N) ? dBf_u16[ch * 136 + j0] : uint16_t(0);
        const uint16_t u1 = (j1 < N) ? dBf_u16[ch * 136 + j1] : uint16_t(0);
        Tmp_bf[ch][c] = uint32_t(u0) | (uint32_t(u1) << 16);
      }
      __syncthreads();
      run_mma(Q_bf, acc[p]);
      __syncthreads();

      for (int idx = tid; idx < 36 * 64; idx += 512) {
        const int ch = idx >> 6;
        const int c = idx & 63;
        const uint8_t j0 = nb_s[p][c * 2];
        const uint8_t j1 = nb_s[p][c * 2 + 1];
        const uint16_t u0 = (j0 < N) ? Q_u16[ch * 136 + j0] : uint16_t(0);
        const uint16_t u1 = (j1 < N) ? Q_u16[ch * 136 + j1] : uint16_t(0);
        Tmp_bf[ch][c] = uint32_t(u0) | (uint32_t(u1) << 16);
      }
      __syncthreads();
      run_mma(dBf_bf, acc[p]);
      __syncthreads();
    }

    // 3 cell-type Ast matrices: dA_q[tc] += dBf_ct[tc] @ Q^T
#pragma unroll
    for (int tc = 0; tc < 3; ++tc) {
      for (int idx = tid; idx < 36 * 64; idx += 512) {
        const int ch = idx >> 6;
        const int c = idx & 63;
        const uint32_t m0 = (ct_s[c * 2] == uint8_t(tc)) ? 0x0000FFFFu : 0u;
        const uint32_t m1 = (ct_s[c * 2 + 1] == uint8_t(tc)) ? 0xFFFF0000u : 0u;
        Tmp_bf[ch][c] = dBf_bf[ch][c] & (m0 | m1);
      }
      __syncthreads();
      run_mma(Q_bf, acc[6 + tc]);
      __syncthreads();
    }
  }

  if (wid < 15) {
    const int r0 = row0 + g;
    const int r1 = r0 + 8;
    const int c0 = col0 + 2 * t4;
    const int c1 = c0 + 1;
#pragma unroll
    for (int p = 0; p < 6; ++p) {
      float* dst = dM_q + p * 1296;
      if (r0 < 36 && c0 < 36) atomicAdd(&dst[r0 * 36 + c0], acc[p][0]);
      if (r0 < 36 && c1 < 36) atomicAdd(&dst[r0 * 36 + c1], acc[p][1]);
      if (r1 < 36 && c0 < 36) atomicAdd(&dst[r1 * 36 + c0], acc[p][2]);
      if (r1 < 36 && c1 < 36) atomicAdd(&dst[r1 * 36 + c1], acc[p][3]);
    }
#pragma unroll
    for (int tc = 0; tc < 3; ++tc) {
      float* dst = dA_q + tc * 1296;
      if (r0 < 36 && c0 < 36) atomicAdd(&dst[r0 * 36 + c0], acc[6 + tc][0]);
      if (r0 < 36 && c1 < 36) atomicAdd(&dst[r0 * 36 + c1], acc[6 + tc][1]);
      if (r1 < 36 && c0 < 36) atomicAdd(&dst[r1 * 36 + c0], acc[6 + tc][2]);
      if (r1 < 36 && c1 < 36) atomicAdd(&dst[r1 * 36 + c1], acc[6 + tc][3]);
    }
  }
}

template <typename T>
__global__ void PdePackChunkKernel(int tb_start, int C_tb, int B, int N,
                                   const uint8_t* __restrict__ ct_all,
                                   const uint8_t* __restrict__ nb_tbl,
                                   const float* __restrict__ Q_hist,
                                   const float* __restrict__ dBf_q_hist,
                                   T* __restrict__ Q_flat,
                                   T* __restrict__ Q_sh,
                                   T* __restrict__ dBf_flat,
                                   T* __restrict__ dBf_sh,
                                   T* __restrict__ dBf_ct) {
  // Grid: C_tb * 36 blocks, 128 threads/block -> 100% coalesced reads & writes!
  const int f = blockIdx.x / 36;
  const int ch = blockIdx.x - f * 36;
  const int tb = tb_start + f;
  const int b = tb % B;
  const int i = threadIdx.x;
  const int K = C_tb * N;

  __shared__ float sQ[128];
  __shared__ float sdB[128];
  if (i < N) {
    const size_t pos = (size_t(tb) * 36 + ch) * N + i;
    sQ[i] = Q_hist[pos];
    sdB[i] = dBf_q_hist[pos];
  } else {
    sQ[i] = 0.0f;
    sdB[i] = 0.0f;
  }
  __syncthreads();
  if (i >= N) return;

  const size_t col = size_t(f) * N + i;
  const T qv = FromF32Pde<T>(sQ[i]);
  const T dbv = FromF32Pde<T>(sdB[i]);
  const T z = FromF32Pde<T>(0.0f);
  Q_flat[size_t(ch) * K + col] = qv;
  dBf_flat[size_t(ch) * K + col] = dbv;

#pragma unroll
  for (int p = 0; p < 6; ++p) {
    const uint8_t j = nb_tbl[(6 + p) * N + i];
    const size_t row_p = size_t(p * 36 + ch) * K + col;
    Q_sh[row_p] = (j < N) ? FromF32Pde<T>(sQ[j]) : z;
    dBf_sh[row_p] = (j < N) ? FromF32Pde<T>(sdB[j]) : z;
  }

  const uint8_t tc = ct_all[b * N + i];
  dBf_ct[size_t(0 * 36 + ch) * K + col] = (tc == 0) ? dbv : z;
  dBf_ct[size_t(1 * 36 + ch) * K + col] = (tc == 1) ? dbv : z;
  dBf_ct[size_t(2 * 36 + ch) * K + col] = (tc == 2) ? dbv : z;
}

__global__ void PdeGradBbHzKernel(int T, int B, int N,
                                  const uint8_t* __restrict__ ct_all,
                                  const float* __restrict__ dBf_q_hist,
                                  float* __restrict__ dBb_q,
                                  float* __restrict__ dhvec_q) {
  // Grid: (36, n_chunks), 128 threads (1 per cell!) -> 100% coalesced!
  const int ch = blockIdx.x;
  const int chunk = blockIdx.y;
  const int n_chunks = gridDim.y;
  const int cell = threadIdx.x;
  const bool active = (cell < N);
  const int TB = T * B;

  float acc_bb = 0.0f;
  float acc_hz = 0.0f;
  if (active) {
    for (int tb = chunk; tb < TB; tb += n_chunks) {
      const int b = tb % B;
      const float db = dBf_q_hist[(size_t(tb) * 36 + ch) * N + cell];
      acc_bb += db;
      const uint8_t t = ct_all[b * N + cell];
      const float hs = (t == 0) ? 1.0f : (t == 1 ? -1.0f : 0.0f);
      acc_hz = fmaf(hs, db, acc_hz);
    }
    if (acc_bb != 0.0f) atomicAdd(&dBb_q[ch * 128 + cell], acc_bb);
  }
  for (int off = 16; off > 0; off >>= 1) acc_hz += __shfl_down_sync(0xFFFFFFFFu, acc_hz, off);
  __shared__ float sm[4];
  if ((cell & 31) == 0) sm[cell >> 5] = acc_hz;
  __syncthreads();
  if (cell == 0) {
    const float tot = sm[0] + sm[1] + sm[2] + sm[3];
    if (tot != 0.0f) atomicAdd(&dhvec_q[ch], tot);
  }
}

__global__ void PdeGradOnsiteKernel(int T, int B, int N,
                                    const uint8_t* __restrict__ ct_all,
                                    const float* __restrict__ Q_hist,
                                    const float* __restrict__ dBf_q_hist,
                                    const float* __restrict__ qp,
                                    float* __restrict__ grads) {
  // Grid: min(256, TB) CTAs; 192 threads = 48 modes x 4 cell-striders!
  // Reads Q_hist & dBf_q_hist ONCE into SMEM (48x less HBM traffic than mode-outer!).
  __shared__ float Qs[36][128];
  __shared__ float dBs[36][128];
  __shared__ uint8_t ct_s[128];

  const int tid = threadIdx.x;
  const int m = tid >> 2;   // 0..47
  const int g = tid & 3;    // 0..3
  const int chunk = blockIdx.x;
  const int n_chunks = gridDim.x;
  const int TB = T * B;

  const float* Wpp = ParamPtr(qp, P_on_Wpp) + m * 6;
  const float* Wpm = ParamPtr(qp, P_on_Wpm) + m * 6;
  const float* Wmp = ParamPtr(qp, P_on_Wmp) + m * 12;
  const float* Wmm = ParamPtr(qp, P_on_Wmm) + m * 12;
  const float bocc_m = ParamPtr(qp, P_on_bocc)[m];
  const float bemp_m = ParamPtr(qp, P_on_bemp)[m];
  const float bsgn_m = ParamPtr(qp, P_on_bsgn)[m];
  const float al_m = ParamPtr(qp, P_on_al)[m];
  const float al4 = 0.25f * al_m;

  float wpp[6], wpm[6], wmp[12], wmm[12];
#pragma unroll
  for (int k = 0; k < 6; ++k) { wpp[k] = Wpp[k]; wpm[k] = Wpm[k]; }
#pragma unroll
  for (int k = 0; k < 12; ++k) { wmp[k] = Wmp[k]; wmm[k] = Wmm[k]; }

  float gwpp[6] = {}, gwpm[6] = {}, gwmp[12] = {}, gwmm[12] = {};
  float gbocc = 0.0f, gbemp = 0.0f, gbsgn = 0.0f, gal = 0.0f;

  for (int tb = chunk; tb < TB; tb += n_chunks) {
    const int b = tb % B;
    const float* Qp = Q_hist + size_t(tb) * 36 * N;
    const float* dBp = dBf_q_hist + size_t(tb) * 36 * N;
    if (tid < 128) ct_s[tid] = (tid < N) ? ct_all[b * N + tid] : uint8_t(2);
    for (int idx = tid; idx < 36 * 128; idx += 192) {
      const int ch = idx >> 7;
      const int c = idx & 127;
      Qs[ch][c] = (c < N) ? Qp[ch * N + c] : 0.0f;
      dBs[ch][c] = (c < N) ? dBp[ch * N + c] : 0.0f;
    }
    __syncthreads();

    for (int cell = g; cell < N; cell += 4) {
      const uint8_t t = ct_s[cell];
      const float cp = (t == 2) ? 0.0f : 1.0f;
      const float ce = (t == 2) ? 1.0f : 0.0f;
      const float cm = (t == 0) ? 1.0f : (t == 1 ? -1.0f : 0.0f);

      float x0 = bocc_m * cp + bemp_m * ce;
      float x1 = bsgn_m * cm;
      float x2 = 0.0f, x3 = 0.0f;
      float dgpp = 0.0f, dgpm = 0.0f, dgmp = 0.0f, dgmm = 0.0f;

#pragma unroll
      for (int k = 0; k < 6; ++k) {
        x0 = fmaf(wpp[k], Qs[k][cell], x0);
        x1 = fmaf(wpm[k], Qs[6 + k][cell], x1);
        dgpp = fmaf(wpp[k], dBs[k][cell], dgpp);
        dgpm = fmaf(wpm[k], dBs[6 + k][cell], dgpm);
      }
#pragma unroll
      for (int k = 0; k < 12; ++k) {
        x2 = fmaf(wmp[k], Qs[12 + k][cell], x2);
        x3 = fmaf(wmm[k], Qs[24 + k][cell], x3);
        dgmp = fmaf(wmp[k], dBs[12 + k][cell], dgmp);
        dgmm = fmaf(wmm[k], dBs[24 + k][cell], dgmm);
      }

      const float th0 = tanhf(x0 + x1 + x2 + x3);
      const float th1 = tanhf(x0 + x1 - x2 - x3);
      const float th2 = tanhf(x0 - x1 + x2 - x3);
      const float th3 = tanhf(x0 - x1 - x2 + x3);
      const float g0 = al4 * th0, g1 = al4 * th1, g2 = al4 * th2, g3 = al4 * th3;
      const float gpp = (g0 + g1) + (g2 + g3);
      const float gpm = (g0 + g1) - (g2 + g3);
      const float gmp = (g0 - g1) + (g2 - g3);
      const float gmm = (g0 - g1) - (g2 - g3);

      const float dg0 = (dgpp + dgpm) + (dgmp + dgmm);
      const float dg1 = (dgpp + dgpm) - (dgmp + dgmm);
      const float dg2 = (dgpp - dgpm) + (dgmp - dgmm);
      const float dg3 = (dgpp - dgpm) - (dgmp - dgmm);
      gal += 0.25f * (dg0 * th0 + dg1 * th1 + dg2 * th2 + dg3 * th3);

      const float da0 = dg0 * al4 * (1.0f - th0 * th0);
      const float da1 = dg1 * al4 * (1.0f - th1 * th1);
      const float da2 = dg2 * al4 * (1.0f - th2 * th2);
      const float da3 = dg3 * al4 * (1.0f - th3 * th3);
      const float dx0 = (da0 + da1) + (da2 + da3);
      const float dx1 = (da0 + da1) - (da2 + da3);
      const float dx2 = (da0 - da1) + (da2 - da3);
      const float dx3 = (da0 - da1) - (da2 - da3);

      gbocc = fmaf(dx0, cp, gbocc);
      gbemp = fmaf(dx0, ce, gbemp);
      gbsgn = fmaf(dx1, cm, gbsgn);

#pragma unroll
      for (int k = 0; k < 6; ++k) {
        gwpp[k] = fmaf(gpp, dBs[k][cell], fmaf(dx0, Qs[k][cell], gwpp[k]));
        gwpm[k] = fmaf(gpm, dBs[6 + k][cell], fmaf(dx1, Qs[6 + k][cell], gwpm[k]));
      }
#pragma unroll
      for (int k = 0; k < 12; ++k) {
        gwmp[k] = fmaf(gmp, dBs[12 + k][cell], fmaf(dx2, Qs[12 + k][cell], gwmp[k]));
        gwmm[k] = fmaf(gmm, dBs[24 + k][cell], fmaf(dx3, Qs[24 + k][cell], gwmm[k]));
      }
    }
    __syncthreads();
  }

  // Reduce 4 lanes (g=0..3) per mode m in 2 warp shuffles (0 SMEM, 0 barriers!)
  auto red4 = [](float v) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
    return v;
  };
#pragma unroll
  for (int k = 0; k < 6; ++k) {
    const float r0 = red4(gwpp[k]), r1 = red4(gwpm[k]);
    if (g == 0) {
      atomicAdd(ParamPtr(grads, P_on_Wpp) + m * 6 + k, r0);
      atomicAdd(ParamPtr(grads, P_on_Wpm) + m * 6 + k, r1);
    }
  }
#pragma unroll
  for (int k = 0; k < 12; ++k) {
    const float r2 = red4(gwmp[k]), r3 = red4(gwmm[k]);
    if (g == 0) {
      atomicAdd(ParamPtr(grads, P_on_Wmp) + m * 12 + k, r2);
      atomicAdd(ParamPtr(grads, P_on_Wmm) + m * 12 + k, r3);
    }
  }
  const float rbo = red4(gbocc), rbe = red4(gbemp), rbs = red4(gbsgn), ral = red4(gal);
  if (g == 0) {
    atomicAdd(ParamPtr(grads, P_on_bocc) + m, rbo);
    atomicAdd(ParamPtr(grads, P_on_bemp) + m, rbe);
    atomicAdd(ParamPtr(grads, P_on_bsgn) + m, rbs);
    atomicAdd(ParamPtr(grads, P_on_al) + m, ral);
  }
}

// =============================================================================
// 6. Torque Fixed-Point Loss tq = mean_{b, a, i} ||S x B||^2 Forward & Backward
// =============================================================================
__global__ void PdeTorqueLossKernel(int B, int N, float weight,
                                    const float* __restrict__ Q_f,
                                    const float* __restrict__ Bf_f,
                                    float* __restrict__ dQ_f,
                                    float* __restrict__ dBf_f,
                                    float* __restrict__ tq_out) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int BN = B * N;
  const float inv_cnt = 1.0f / float(B * kS7Hs * N);
  const float gscale = 2.0f * weight * inv_cnt;
  float sum_tq = 0.0f;

  if (idx < BN) {
    const int b = idx / N;
    const int cell = idx - b * N;
    const float* Qp = Q_f + size_t(b) * 36 * N;
    const float* Bp = Bf_f + size_t(b) * 36 * N;
    float* dQp = dQ_f + size_t(b) * 36 * N;
    float* dBp = dBf_f + size_t(b) * 36 * N;

    for (int k = 0; k < 6; ++k) {
      const float qpp = Qp[k * N + cell], qpm = Qp[(6 + k) * N + cell];
      const float qmp0 = Qp[(12 + 2 * k) * N + cell], qmp1 = Qp[(12 + 2 * k + 1) * N + cell];
      const float qmm0 = Qp[(24 + 2 * k) * N + cell], qmm1 = Qp[(24 + 2 * k + 1) * N + cell];

      const float bpp = Bp[k * N + cell], bpm = Bp[(6 + k) * N + cell];
      const float bmp0 = Bp[(12 + 2 * k) * N + cell], bmp1 = Bp[(12 + 2 * k + 1) * N + cell];
      const float bmm0 = Bp[(24 + 2 * k) * N + cell], bmm1 = Bp[(24 + 2 * k + 1) * N + cell];

      auto do_spin = [&](float sx, float sy, float sz, float bx, float by, float bz,
                         float& dsx, float& dsy, float& dsz, float& dbx, float& dby, float& dbz) {
        const float cx = sy * bz - sz * by;
        const float cy = sz * bx - sx * bz;
        const float cz = sx * by - sy * bx;
        sum_tq += cx * cx + cy * cy + cz * cz;
        const float dcx = gscale * cx, dcy = gscale * cy, dcz = gscale * cz;
        // c = s x b => ds = b x dc, db = dc x s
        dsx = by * dcz - bz * dcy;
        dsy = bz * dcx - bx * dcz;
        dsz = bx * dcy - by * dcx;
        dbx = dcy * sz - dcz * sy;
        dby = dcz * sx - dcx * sz;
        dbz = dcx * sy - dcy * sx;
      };

      const float sxa = kInvSqrt2 * (qmp0 + qmm0), sya = kInvSqrt2 * (qmp1 + qmm1), sza = kInvSqrt2 * (qpm + qpp);
      const float sxb = kInvSqrt2 * (qmp1 - qmm1), syb = kInvSqrt2 * (qmp0 - qmm0), szb = kInvSqrt2 * (qpm - qpp);
      const float bxa = kInvSqrt2 * (bmp0 + bmm0), bya = kInvSqrt2 * (bmp1 + bmm1), bza = kInvSqrt2 * (bpm + bpp);
      const float bxb = kInvSqrt2 * (bmp1 - bmm1), byb = kInvSqrt2 * (bmp0 - bmm0), bzb = kInvSqrt2 * (bpm - bpp);

      float dsxa, dsya, dsza, dbxa, dbya, dbza;
      float dsxb, dsyb, dszb, dbxb, dbyb, dbzb;
      do_spin(sxa, sya, sza, bxa, bya, bza, dsxa, dsya, dsza, dbxa, dbya, dbza);
      do_spin(sxb, syb, szb, bxb, byb, bzb, dsxb, dsyb, dszb, dbxb, dbyb, dbzb);

      if (weight != 0.0f) {
        dQp[k * N + cell] += kInvSqrt2 * (dsza - dszb);
        dQp[(6 + k) * N + cell] += kInvSqrt2 * (dsza + dszb);
        dQp[(12 + 2 * k) * N + cell] += kInvSqrt2 * (dsxa + dsyb);
        dQp[(12 + 2 * k + 1) * N + cell] += kInvSqrt2 * (dsya + dsxb);
        dQp[(24 + 2 * k) * N + cell] += kInvSqrt2 * (dsxa - dsyb);
        dQp[(24 + 2 * k + 1) * N + cell] += kInvSqrt2 * (dsya - dsxb);

        dBp[k * N + cell] += kInvSqrt2 * (dbza - dbzb);
        dBp[(6 + k) * N + cell] += kInvSqrt2 * (dbza + dbzb);
        dBp[(12 + 2 * k) * N + cell] += kInvSqrt2 * (dbxa + dbyb);
        dBp[(12 + 2 * k + 1) * N + cell] += kInvSqrt2 * (dbya + dbxb);
        dBp[(24 + 2 * k) * N + cell] += kInvSqrt2 * (dbxa - dbyb);
        dBp[(24 + 2 * k + 1) * N + cell] += kInvSqrt2 * (dbya - dbxb);
      }
    }
  }
  // Warp-reduce sum_tq
  for (int off = 16; off > 0; off >>= 1) sum_tq += __shfl_down_sync(0xFFFFFFFFu, sum_tq, off);
  if ((threadIdx.x & 31) == 0 && sum_tq != 0.0f) atomicAdd(tq_out, sum_tq * inv_cnt);
}

// =============================================================================
// 7. Exact C2 x sigma Irrep Stem Forward & Backward
//    Features packed into 4 contiguous slabs inside d_stem_f:
//      f_pp: [BN, 39] @ off 0
//      f_pm: [BN, 38] @ off BN*39
//      f_mp: [BN, 37] @ off BN*(39+38)
//      f_mm: [BN, 37] @ off BN*(39+38+37)
// =============================================================================
__global__ void StemFeaturesFwdKernel(int B, int N,
                                      const uint8_t* __restrict__ ct_all,
                                      const float* __restrict__ edge,
                                      const float* __restrict__ Q,
                                      const float* __restrict__ Bf_q,
                                      float* __restrict__ f_pp_all,
                                      float* __restrict__ f_pm_all,
                                      float* __restrict__ f_mp_all,
                                      float* __restrict__ f_mm_all) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int BN = B * N;
  if (idx >= BN) return;
  const int b = idx / N;
  const int cell = idx - b * N;
  const uint8_t t = ct_all[idx];
  const float oh0 = (t == 0) ? 1.0f : 0.0f;
  const float oh1 = (t == 1) ? 1.0f : 0.0f;
  const float oh2 = (t == 2) ? 1.0f : 0.0f;

  const float* Qp = Q + size_t(b) * 36 * N;
  const float* Bp = Bf_q + size_t(b) * 36 * N;
  float* fpp = f_pp_all + size_t(idx) * kS7Fpp;
  float* fpm = f_pm_all + size_t(idx) * kS7Fpm;
  float* fmp = f_mp_all + size_t(idx) * kS7Fmp;
  float* fmm = f_mm_all + size_t(idx) * kS7Fmm;

  for (int k = 0; k < 6; ++k) {
    const float qpp = Qp[k * N + cell], qpm = Qp[(6 + k) * N + cell];
    const float qmp0 = Qp[(12 + 2 * k) * N + cell], qmp1 = Qp[(12 + 2 * k + 1) * N + cell];
    const float qmm0 = Qp[(24 + 2 * k) * N + cell], qmm1 = Qp[(24 + 2 * k + 1) * N + cell];

    const float bpp = Bp[k * N + cell], bpm = Bp[(6 + k) * N + cell];
    const float bmp0 = Bp[(12 + 2 * k) * N + cell], bmp1 = Bp[(12 + 2 * k + 1) * N + cell];
    const float bmm0 = Bp[(24 + 2 * k) * N + cell], bmm1 = Bp[(24 + 2 * k + 1) * N + cell];

    const float sxa = kInvSqrt2 * (qmp0 + qmm0), sya = kInvSqrt2 * (qmp1 + qmm1), sza = kInvSqrt2 * (qpm + qpp);
    const float sxb = kInvSqrt2 * (qmp1 - qmm1), syb = kInvSqrt2 * (qmp0 - qmm0), szb = kInvSqrt2 * (qpm - qpp);
    const float bxa = kInvSqrt2 * (bmp0 + bmm0), bya = kInvSqrt2 * (bmp1 + bmm1), bza = kInvSqrt2 * (bpm + bpp);
    const float bxb = kInvSqrt2 * (bmp1 - bmm1), byb = kInvSqrt2 * (bmp0 - bmm0), bzb = kInvSqrt2 * (bpm - bpp);

    const float tqax = sya * bza - sza * bya, tqay = sza * bxa - sxa * bza, tqaz = sxa * bya - sya * bxa;
    const float tqbx = syb * bzb - szb * byb, tqby = szb * bxb - sxb * bzb, tqbz = sxb * byb - syb * bxb;

    const float sba = sxa * bxa + sya * bya + sza * bza;
    const float sbb = sxb * bxb + syb * byb + szb * bzb;
    const float q1a = sxa * sxa - sya * sya, q1b = sxb * sxb - syb * syb;
    const float q2a = 2.0f * sxa * sya, q2b = 2.0f * sxb * syb;
    const float tn2a = tqax * tqax + tqay * tqay + tqaz * tqaz;
    const float tn2b = tqbx * tqbx + tqby * tqby + tqbz * tqbz;

    fpp[0 + k] = qpp;
    fpp[6 + k] = bpp;
    fpp[12 + k] = kInvSqrt2 * (sba + sbb);
    fpp[18 + k] = kInvSqrt2 * (q1a - q1b);
    fpp[24 + k] = kInvSqrt2 * (q2a + q2b);
    fpp[30 + k] = kInvSqrt2 * (tn2a + tn2b);

    fpm[0 + k] = qpm;
    fpm[6 + k] = bpm;
    fpm[12 + k] = kInvSqrt2 * (sba - sbb);
    fpm[18 + k] = kInvSqrt2 * (q1a + q1b);
    fpm[24 + k] = kInvSqrt2 * (q2a - q2b);
    fpm[30 + k] = kInvSqrt2 * (tn2a - tn2b);

    // Note ordering in pdec_v4.py::stem:
    //   [sa_x + sb_y (6), sa_y + sb_x (6), ba_x + bb_y (6), ba_y + bb_x (6), tqa_x + tqb_y (6), tqa_y + tqb_x (6), edge]
    fmp[0 + k] = qmp0;
    fmp[6 + k] = qmp1;
    fmp[12 + k] = bmp0;
    fmp[18 + k] = bmp1;
    fmp[24 + k] = kInvSqrt2 * (tqax + tqby);
    fmp[30 + k] = kInvSqrt2 * (tqay + tqbx);

    fmm[0 + k] = qmm0;
    fmm[6 + k] = qmm1;
    fmm[12 + k] = bmm0;
    fmm[18 + k] = bmm1;
    fmm[24 + k] = kInvSqrt2 * (tqax - tqby);
    fmm[30 + k] = kInvSqrt2 * (tqay - tqbx);
  }
  fpp[36] = oh0 + oh1;
  fpp[37] = oh2;
  fpp[38] = edge[0 * N + cell];
  fpm[36] = oh0 - oh1;
  fpm[37] = edge[1 * N + cell];
  fmp[36] = edge[2 * N + cell];
  fmm[36] = edge[3 * N + cell];
}

__global__ void StemAddBiasKernel(int BN, const float* __restrict__ bpp, float* __restrict__ u) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = BN * kS7Deh;
  if (idx >= total) return;
  const int row = idx / kS7Deh;
  const int ch = idx - row * kS7Deh;
  u[size_t(row) * kS7Dtot + ch] += bpp[ch];
}

__global__ void StemBiasGradKernel(int BN, const float* __restrict__ du, float* __restrict__ g_bpp) {
  const int ch = blockIdx.x;
  const int tid = threadIdx.x;
  float s = 0.0f;
  for (int row = tid; row < BN; row += blockDim.x) {
    s += du[size_t(row) * kS7Dtot + ch];
  }
  for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, off);
  __shared__ float sm[8];
  if ((tid & 31) == 0) sm[tid >> 5] = s;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.0f;
    for (int w = 0; w < (blockDim.x >> 5); ++w) tot += sm[w];
    atomicAdd(&g_bpp[ch], tot);
  }
}

__global__ void StemFeaturesBwdKernel(int B, int N,
                                      const float* __restrict__ Q,
                                      const float* __restrict__ Bf_q,
                                      const float* __restrict__ df_pp_all,
                                      const float* __restrict__ df_pm_all,
                                      const float* __restrict__ df_mp_all,
                                      const float* __restrict__ df_mm_all,
                                      float* __restrict__ dQ_acc,
                                      float* __restrict__ dBf_q_acc) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int BN = B * N;
  if (idx >= BN) return;
  const int b = idx / N;
  const int cell = idx - b * N;

  const float* Qp = Q + size_t(b) * 36 * N;
  const float* Bp = Bf_q + size_t(b) * 36 * N;
  float* dQp = dQ_acc + size_t(b) * 36 * N;
  float* dBp = dBf_q_acc + size_t(b) * 36 * N;
  const float* dfpp = df_pp_all + size_t(idx) * kS7Fpp;
  const float* dfpm = df_pm_all + size_t(idx) * kS7Fpm;
  const float* dfmp = df_mp_all + size_t(idx) * kS7Fmp;
  const float* dfmm = df_mm_all + size_t(idx) * kS7Fmm;

  for (int k = 0; k < 6; ++k) {
    const float qpp = Qp[k * N + cell], qpm = Qp[(6 + k) * N + cell];
    const float qmp0 = Qp[(12 + 2 * k) * N + cell], qmp1 = Qp[(12 + 2 * k + 1) * N + cell];
    const float qmm0 = Qp[(24 + 2 * k) * N + cell], qmm1 = Qp[(24 + 2 * k + 1) * N + cell];

    const float bpp = Bp[k * N + cell], bpm = Bp[(6 + k) * N + cell];
    const float bmp0 = Bp[(12 + 2 * k) * N + cell], bmp1 = Bp[(12 + 2 * k + 1) * N + cell];
    const float bmm0 = Bp[(24 + 2 * k) * N + cell], bmm1 = Bp[(24 + 2 * k + 1) * N + cell];

    const float sxa = kInvSqrt2 * (qmp0 + qmm0), sya = kInvSqrt2 * (qmp1 + qmm1), sza = kInvSqrt2 * (qpm + qpp);
    const float sxb = kInvSqrt2 * (qmp1 - qmm1), syb = kInvSqrt2 * (qmp0 - qmm0), szb = kInvSqrt2 * (qpm - qpp);
    const float bxa = kInvSqrt2 * (bmp0 + bmm0), bya = kInvSqrt2 * (bmp1 + bmm1), bza = kInvSqrt2 * (bpm + bpp);
    const float bxb = kInvSqrt2 * (bmp1 - bmm1), byb = kInvSqrt2 * (bmp0 - bmm0), bzb = kInvSqrt2 * (bpm - bpp);

    const float tqax = sya * bza - sza * bya, tqay = sza * bxa - sxa * bza, tqaz = sxa * bya - sya * bxa;
    const float tqbx = syb * bzb - szb * byb, tqby = szb * bxb - sxb * bzb, tqbz = sxb * byb - syb * bxb;

    // Direct Q/Bf_q terms
    dQp[k * N + cell] += dfpp[0 + k];
    dQp[(6 + k) * N + cell] += dfpm[0 + k];
    dQp[(12 + 2 * k) * N + cell] += dfmp[0 + k];
    dQp[(12 + 2 * k + 1) * N + cell] += dfmp[6 + k];
    dQp[(24 + 2 * k) * N + cell] += dfmm[0 + k];
    dQp[(24 + 2 * k + 1) * N + cell] += dfmm[6 + k];

    dBp[k * N + cell] += dfpp[6 + k];
    dBp[(6 + k) * N + cell] += dfpm[6 + k];
    dBp[(12 + 2 * k) * N + cell] += dfmp[12 + k];
    dBp[(12 + 2 * k + 1) * N + cell] += dfmp[18 + k];
    dBp[(24 + 2 * k) * N + cell] += dfmm[12 + k];
    dBp[(24 + 2 * k + 1) * N + cell] += dfmm[18 + k];

    // Nonlinear feature grads -> (dsa, dsb, dba, dbb)
    const float d_sba = kInvSqrt2 * (dfpp[12 + k] + dfpm[12 + k]);
    const float d_sbb = kInvSqrt2 * (dfpp[12 + k] - dfpm[12 + k]);
    const float d_q1a = kInvSqrt2 * (dfpp[18 + k] + dfpm[18 + k]);
    const float d_q1b = kInvSqrt2 * (-dfpp[18 + k] + dfpm[18 + k]);
    const float d_q2a = kInvSqrt2 * (dfpp[24 + k] + dfpm[24 + k]);
    const float d_q2b = kInvSqrt2 * (dfpp[24 + k] - dfpm[24 + k]);
    const float d_tn2a = kInvSqrt2 * (dfpp[30 + k] + dfpm[30 + k]);
    const float d_tn2b = kInvSqrt2 * (dfpp[30 + k] - dfpm[30 + k]);

    const float d_tqax = kInvSqrt2 * (dfmp[24 + k] + dfmm[24 + k]) + 2.0f * d_tn2a * tqax;
    const float d_tqay = kInvSqrt2 * (dfmp[30 + k] + dfmm[30 + k]) + 2.0f * d_tn2a * tqay;
    const float d_tqaz = 2.0f * d_tn2a * tqaz;
    const float d_tqbx = kInvSqrt2 * (dfmp[30 + k] - dfmm[30 + k]) + 2.0f * d_tn2b * tqbx;
    const float d_tqby = kInvSqrt2 * (dfmp[24 + k] - dfmm[24 + k]) + 2.0f * d_tn2b * tqby;
    const float d_tqbz = 2.0f * d_tn2b * tqbz;

    // Spin a: sba = sa.ba, q1a = sxa^2 - sya^2, q2a = 2*sxa*sya, tqa = sa x ba
    const float dsxa = d_sba * bxa + 2.0f * d_q1a * sxa + 2.0f * d_q2a * sya + (bya * d_tqaz - bza * d_tqay);
    const float dsya = d_sba * bya - 2.0f * d_q1a * sya + 2.0f * d_q2a * sxa + (bza * d_tqax - bxa * d_tqaz);
    const float dsza = d_sba * bza + (bxa * d_tqay - bya * d_tqax);
    const float dbxa = d_sba * sxa + (d_tqay * sza - d_tqaz * sya);
    const float dbya = d_sba * sya + (d_tqaz * sxa - d_tqax * sza);
    const float dbza = d_sba * sza + (d_tqax * sya - d_tqay * sxa);

    // Spin b
    const float dsxb = d_sbb * bxb + 2.0f * d_q1b * sxb + 2.0f * d_q2b * syb + (byb * d_tqbz - bzb * d_tqby);
    const float dsyb = d_sbb * byb - 2.0f * d_q1b * syb + 2.0f * d_q2b * sxb + (bzb * d_tqbx - bxb * d_tqbz);
    const float dszb = d_sbb * bzb + (bxb * d_tqby - byb * d_tqbx);
    const float dbxb = d_sbb * sxb + (d_tqby * szb - d_tqbz * syb);
    const float dbyb = d_sbb * syb + (d_tqbz * sxb - d_tqbx * szb);
    const float dbzb = d_sbb * szb + (d_tqbx * syb - d_tqby * sxb);

    // Rotate back to Q_s / Bf_q basis
    dQp[k * N + cell] += kInvSqrt2 * (dsza - dszb);
    dQp[(6 + k) * N + cell] += kInvSqrt2 * (dsza + dszb);
    dQp[(12 + 2 * k) * N + cell] += kInvSqrt2 * (dsxa + dsyb);
    dQp[(12 + 2 * k + 1) * N + cell] += kInvSqrt2 * (dsya + dsxb);
    dQp[(24 + 2 * k) * N + cell] += kInvSqrt2 * (dsxa - dsyb);
    dQp[(24 + 2 * k + 1) * N + cell] += kInvSqrt2 * (dsya - dsxb);

    dBp[k * N + cell] += kInvSqrt2 * (dbza - dbzb);
    dBp[(6 + k) * N + cell] += kInvSqrt2 * (dbza + dbzb);
    dBp[(12 + 2 * k) * N + cell] += kInvSqrt2 * (dbxa + dbyb);
    dBp[(12 + 2 * k + 1) * N + cell] += kInvSqrt2 * (dbya + dbxb);
    dBp[(24 + 2 * k) * N + cell] += kInvSqrt2 * (dbxa - dbyb);
    dBp[(24 + 2 * k + 1) * N + cell] += kInvSqrt2 * (dbya - dbxb);
  }
}

// =============================================================================
// 8. 0-Byte-at-Export AuxPdeHead Forward & Backward (hid=48, fe=72, fo=48)
// =============================================================================
__global__ void AuxExtractFeaturesFwdKernel(int B, int N,
                                            const float* __restrict__ Q,
                                            const float* __restrict__ Bf_q,
                                            float* __restrict__ fe_all,
                                            float* __restrict__ fo_all) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int BN = B * N;
  if (idx >= BN) return;
  const int b = idx / N;
  const int cell = idx - b * N;
  const float* Qp = Q + size_t(b) * 36 * N;
  const float* Bp = Bf_q + size_t(b) * 36 * N;
  float* fe = fe_all + size_t(idx) * kS7AuxFe;
  float* fo = fo_all + size_t(idx) * kS7AuxFo;

  for (int k = 0; k < 6; ++k) {
    const float qpp = Qp[k * N + cell], qpm = Qp[(6 + k) * N + cell];
    const float qmp0 = Qp[(12 + 2 * k) * N + cell], qmp1 = Qp[(12 + 2 * k + 1) * N + cell];
    const float qmm0 = Qp[(24 + 2 * k) * N + cell], qmm1 = Qp[(24 + 2 * k + 1) * N + cell];
    const float bpp = Bp[k * N + cell], bpm = Bp[(6 + k) * N + cell];
    const float bmp0 = Bp[(12 + 2 * k) * N + cell], bmp1 = Bp[(12 + 2 * k + 1) * N + cell];
    const float bmm0 = Bp[(24 + 2 * k) * N + cell], bmm1 = Bp[(24 + 2 * k + 1) * N + cell];

    const float sxa = kInvSqrt2 * (qmp0 + qmm0), sya = kInvSqrt2 * (qmp1 + qmm1), sza = kInvSqrt2 * (qpm + qpp);
    const float sxb = kInvSqrt2 * (qmp1 - qmm1), syb = kInvSqrt2 * (qmp0 - qmm0), szb = kInvSqrt2 * (qpm - qpp);
    const float bxa = kInvSqrt2 * (bmp0 + bmm0), bya = kInvSqrt2 * (bmp1 + bmm1), bza = kInvSqrt2 * (bpm + bpp);
    const float bxb = kInvSqrt2 * (bmp1 - bmm1), byb = kInvSqrt2 * (bmp0 - bmm0), bzb = kInvSqrt2 * (bpm - bpp);

    const float tqax = sya * bza - sza * bya, tqay = sza * bxa - sxa * bza, tqaz = sxa * bya - sya * bxa;
    const float tqbx = syb * bzb - szb * byb, tqby = szb * bxb - sxb * bzb, tqbz = sxb * byb - syb * bxb;

    fe[0 + k] = sza; fe[6 + k] = szb;
    fe[12 + k] = bza; fe[18 + k] = bzb;
    fe[24 + k] = sxa * bxa + sya * bya + sza * bza;
    fe[30 + k] = sxb * bxb + syb * byb + szb * bzb;
    fe[36 + k] = sxa * sxa - sya * sya;
    fe[42 + k] = sxb * sxb - syb * syb;
    fe[48 + k] = 2.0f * sxa * sya;
    fe[54 + k] = 2.0f * sxb * syb;
    fe[60 + k] = tqax * tqax + tqay * tqay + tqaz * tqaz;
    fe[66 + k] = tqbx * tqbx + tqby * tqby + tqbz * tqbz;

    fo[0 + k] = sxa; fo[6 + k] = sya; fo[12 + k] = sxb; fo[18 + k] = syb;
    fo[24 + k] = bxa; fo[30 + k] = bya; fo[36 + k] = bxb; fo[42 + k] = byb;
  }
}

__global__ void AuxExtractFeaturesBwdKernel(int B, int N,
                                            const float* __restrict__ Q,
                                            const float* __restrict__ Bf_q,
                                            const float* __restrict__ dfe_all,
                                            const float* __restrict__ dfo_all,
                                            float* __restrict__ dQ_acc,
                                            float* __restrict__ dBf_q_acc) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int BN = B * N;
  if (idx >= BN) return;
  const int b = idx / N;
  const int cell = idx - b * N;
  const float* Qp = Q + size_t(b) * 36 * N;
  const float* Bp = Bf_q + size_t(b) * 36 * N;
  float* dQp = dQ_acc + size_t(b) * 36 * N;
  float* dBp = dBf_q_acc + size_t(b) * 36 * N;
  const float* dfe = dfe_all + size_t(idx) * kS7AuxFe;
  const float* dfo = dfo_all + size_t(idx) * kS7AuxFo;

  for (int k = 0; k < 6; ++k) {
    const float qpp = Qp[k * N + cell], qpm = Qp[(6 + k) * N + cell];
    const float qmp0 = Qp[(12 + 2 * k) * N + cell], qmp1 = Qp[(12 + 2 * k + 1) * N + cell];
    const float qmm0 = Qp[(24 + 2 * k) * N + cell], qmm1 = Qp[(24 + 2 * k + 1) * N + cell];
    const float bpp = Bp[k * N + cell], bpm = Bp[(6 + k) * N + cell];
    const float bmp0 = Bp[(12 + 2 * k) * N + cell], bmp1 = Bp[(12 + 2 * k + 1) * N + cell];
    const float bmm0 = Bp[(24 + 2 * k) * N + cell], bmm1 = Bp[(24 + 2 * k + 1) * N + cell];

    const float sxa = kInvSqrt2 * (qmp0 + qmm0), sya = kInvSqrt2 * (qmp1 + qmm1), sza = kInvSqrt2 * (qpm + qpp);
    const float sxb = kInvSqrt2 * (qmp1 - qmm1), syb = kInvSqrt2 * (qmp0 - qmm0), szb = kInvSqrt2 * (qpm - qpp);
    const float bxa = kInvSqrt2 * (bmp0 + bmm0), bya = kInvSqrt2 * (bmp1 + bmm1), bza = kInvSqrt2 * (bpm + bpp);
    const float bxb = kInvSqrt2 * (bmp1 - bmm1), byb = kInvSqrt2 * (bmp0 - bmm0), bzb = kInvSqrt2 * (bpm - bpp);

    const float tqax = sya * bza - sza * bya, tqay = sza * bxa - sxa * bza, tqaz = sxa * bya - sya * bxa;
    const float tqbx = syb * bzb - szb * byb, tqby = szb * bxb - sxb * bzb, tqbz = sxb * byb - syb * bxb;

    const float d_sba = dfe[24 + k], d_sbb = dfe[30 + k];
    const float d_q1a = dfe[36 + k], d_q1b = dfe[42 + k];
    const float d_q2a = dfe[48 + k], d_q2b = dfe[54 + k];
    const float d_tn2a = dfe[60 + k], d_tn2b = dfe[66 + k];

    const float d_tqax = 2.0f * d_tn2a * tqax, d_tqay = 2.0f * d_tn2a * tqay, d_tqaz = 2.0f * d_tn2a * tqaz;
    const float d_tqbx = 2.0f * d_tn2b * tqbx, d_tqby = 2.0f * d_tn2b * tqby, d_tqbz = 2.0f * d_tn2b * tqbz;

    const float dsxa = dfo[0 + k] + d_sba * bxa + 2.0f * d_q1a * sxa + 2.0f * d_q2a * sya + (bya * d_tqaz - bza * d_tqay);
    const float dsya = dfo[6 + k] + d_sba * bya - 2.0f * d_q1a * sya + 2.0f * d_q2a * sxa + (bza * d_tqax - bxa * d_tqaz);
    const float dsza = dfe[0 + k] + d_sba * bza + (bxa * d_tqay - bya * d_tqax);
    const float dbxa = dfo[24 + k] + d_sba * sxa + (d_tqay * sza - d_tqaz * sya);
    const float dbya = dfo[30 + k] + d_sba * sya + (d_tqaz * sxa - d_tqax * sza);
    const float dbza = dfe[12 + k] + d_sba * sza + (d_tqax * sya - d_tqay * sxa);

    const float dsxb = dfo[12 + k] + d_sbb * bxb + 2.0f * d_q1b * sxb + 2.0f * d_q2b * syb + (byb * d_tqbz - bzb * d_tqby);
    const float dsyb = dfo[18 + k] + d_sbb * byb - 2.0f * d_q1b * syb + 2.0f * d_q2b * sxb + (bzb * d_tqbx - bxb * d_tqbz);
    const float dszb = dfe[6 + k] + d_sbb * bzb + (bxb * d_tqby - byb * d_tqbx);
    const float dbxb = dfo[36 + k] + d_sbb * sxb + (d_tqby * szb - d_tqbz * syb);
    const float dbyb = dfo[42 + k] + d_sbb * syb + (d_tqbz * sxb - d_tqbx * szb);
    const float dbzb = dfe[18 + k] + d_sbb * szb + (d_tqbx * syb - d_tqby * sxb);

    dQp[k * N + cell] += kInvSqrt2 * (dsza - dszb);
    dQp[(6 + k) * N + cell] += kInvSqrt2 * (dsza + dszb);
    dQp[(12 + 2 * k) * N + cell] += kInvSqrt2 * (dsxa + dsyb);
    dQp[(12 + 2 * k + 1) * N + cell] += kInvSqrt2 * (dsya + dsxb);
    dQp[(24 + 2 * k) * N + cell] += kInvSqrt2 * (dsxa - dsyb);
    dQp[(24 + 2 * k + 1) * N + cell] += kInvSqrt2 * (dsya - dsxb);

    dBp[k * N + cell] += kInvSqrt2 * (dbza - dbzb);
    dBp[(6 + k) * N + cell] += kInvSqrt2 * (dbza + dbzb);
    dBp[(12 + 2 * k) * N + cell] += kInvSqrt2 * (dbxa + dbyb);
    dBp[(12 + 2 * k + 1) * N + cell] += kInvSqrt2 * (dbya + dbxb);
    dBp[(24 + 2 * k) * N + cell] += kInvSqrt2 * (dbxa - dbyb);
    dBp[(24 + 2 * k + 1) * N + cell] += kInvSqrt2 * (dbya - dbxb);
  }
}

__global__ void AuxPoolZgFwdKernel(int B, int N,
                                   const float* __restrict__ fe,
                                   const float* __restrict__ fo,
                                   float* __restrict__ zg) {
  // 1 CTA per board, 128 threads: channels 0..71 (mean & rms fe), 72..119 (rms fo)
  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  const float invN = 1.0f / float(N);
  float* z = zg + size_t(b) * kS7AuxZg;
  if (tid < kS7AuxFe) {
    float sm = 0.0f, sq = 0.0f;
    for (int i = 0; i < N; ++i) {
      const float v = fe[(size_t(b) * N + i) * kS7AuxFe + tid];
      sm += v;
      sq = fmaf(v, v, sq);
    }
    z[tid] = sm * invN;
    z[kS7AuxFe + tid] = sqrtf(sq * invN + 1e-6f);
  } else if (tid < kS7AuxFe + kS7AuxFo) {
    const int c = tid - kS7AuxFe;
    float sq = 0.0f;
    for (int i = 0; i < N; ++i) {
      const float v = fo[(size_t(b) * N + i) * kS7AuxFo + c];
      sq = fmaf(v, v, sq);
    }
    z[2 * kS7AuxFe + c] = sqrtf(sq * invN + 1e-6f);
  }
}

__global__ void AuxPoolZgBwdKernel(int B, int N,
                                   const float* __restrict__ fe,
                                   const float* __restrict__ fo,
                                   const float* __restrict__ zg,
                                   const float* __restrict__ dzg,
                                   float* __restrict__ dfe,
                                   float* __restrict__ dfo) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int BN = B * N;
  if (idx >= BN) return;
  const int b = idx / N;
  const float invN = 1.0f / float(N);
  const float* z = zg + size_t(b) * kS7AuxZg;
  const float* dz = dzg + size_t(b) * kS7AuxZg;
  const float* fep = fe + size_t(idx) * kS7AuxFe;
  float* dfep = dfe + size_t(idx) * kS7AuxFe;
  for (int c = 0; c < kS7AuxFe; ++c) {
    dfep[c] += dz[c] * invN + dz[kS7AuxFe + c] * fep[c] * invN / z[kS7AuxFe + c];
  }
  const float* fop = fo + size_t(idx) * kS7AuxFo;
  float* dfop = dfo + size_t(idx) * kS7AuxFo;
  for (int c = 0; c < kS7AuxFo; ++c) {
    dfop[c] = dz[2 * kS7AuxFe + c] * fop[c] * invN / z[2 * kS7AuxFe + c];
  }
}

__global__ void AddBiasSiluInplaceKernel(int rows, int cols,
                                         const float* __restrict__ bias,
                                         float* __restrict__ x) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = rows * cols;
  if (idx >= total) return;
  const int c = idx % cols;
  const float v = x[idx] + bias[c];
  x[idx] = v * SigmoidF(v);
}

__global__ void AddScalarBiasKernel(int n, const float* __restrict__ b, float* __restrict__ x) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) x[idx] += b[0];
}

__global__ void AuxValOutFwdKernel(int B, const float* __restrict__ raw2,
                                   const float* __restrict__ b2,
                                   float* __restrict__ val, float* __restrict__ mar,
                                   float* __restrict__ sv) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= B) return;
  const float s0 = raw2[2 * b + 0] + b2[0];
  const float s1 = raw2[2 * b + 1] + b2[1];
  sv[b] = s0;
  val[b] = tanhf(s0);
  mar[b] = tanhf(s1);
}

__global__ void AuxValOutBwdKernel(int B,
                                   const float* __restrict__ val,
                                   const float* __restrict__ mar,
                                   const float* __restrict__ d_val,
                                   const float* __restrict__ d_mar,
                                   const float* __restrict__ d_sv_extra,
                                   float* __restrict__ d_raw2,
                                   float* __restrict__ g_b2) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  float g0 = 0.0f, g1 = 0.0f;
  if (b < B) {
    const float v = val[b], m = mar[b];
    g0 = d_val[b] * (1.0f - v * v) + (d_sv_extra ? d_sv_extra[b] : 0.0f);
    g1 = d_mar[b] * (1.0f - m * m);
    d_raw2[2 * b + 0] = g0;
    d_raw2[2 * b + 1] = g1;
  }
  for (int off = 16; off > 0; off >>= 1) {
    g0 += __shfl_down_sync(0xFFFFFFFFu, g0, off);
    g1 += __shfl_down_sync(0xFFFFFFFFu, g1, off);
  }
  if ((threadIdx.x & 31) == 0) {
    atomicAdd(&g_b2[0], g0);
    atomicAdd(&g_b2[1], g1);
  }
}

__global__ void BiasSiluBwdInplaceKernel(int rows, int cols,
                                         const float* __restrict__ pre_silu_no_bias,
                                         const float* __restrict__ bias,
                                         float* __restrict__ dy_dx,
                                         float* __restrict__ g_bias) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = rows * cols;
  if (idx >= total) return;
  const int c = idx % cols;
  const float v = pre_silu_no_bias[idx] + bias[c];
  const float sig = SigmoidF(v);
  const float dsilu = sig * (1.0f + v * (1.0f - sig));
  const float g = dy_dx[idx] * dsilu;
  dy_dx[idx] = g;
  atomicAdd(&g_bias[c], g);
}

__global__ void SumScalarGradKernel(int n, const float* __restrict__ dx, float* __restrict__ g_b) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  float v = (idx < n) ? dx[idx] : 0.0f;
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
  if ((threadIdx.x & 31) == 0 && v != 0.0f) atomicAdd(g_b, v);
}

// =============================================================================
// 9. Spin <-> Q_s and Layout Conversion Kernels
// =============================================================================
__global__ void SpinToQKernel(int B, int N, const float* __restrict__ S, float* __restrict__ Q) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int BN = B * N;
  if (idx >= BN) return;
  const int b = idx / N;
  const int cell = idx - b * N;
  const float* Sp = S + size_t(b) * 36 * N;
  float* Qp = Q + size_t(b) * 36 * N;
  for (int k = 0; k < 6; ++k) {
    const int a = 2 * k, bb = 2 * k + 1;
    const float xa = Sp[(3 * a + 0) * N + cell], ya = Sp[(3 * a + 1) * N + cell], za = Sp[(3 * a + 2) * N + cell];
    const float xb = Sp[(3 * bb + 0) * N + cell], yb = Sp[(3 * bb + 1) * N + cell], zb = Sp[(3 * bb + 2) * N + cell];
    Qp[k * N + cell] = kInvSqrt2 * (za - zb);
    Qp[(6 + k) * N + cell] = kInvSqrt2 * (za + zb);
    Qp[(12 + 2 * k) * N + cell] = kInvSqrt2 * (xa + yb);
    Qp[(12 + 2 * k + 1) * N + cell] = kInvSqrt2 * (ya + xb);
    Qp[(24 + 2 * k) * N + cell] = kInvSqrt2 * (xa - yb);
    Qp[(24 + 2 * k + 1) * N + cell] = kInvSqrt2 * (ya - xb);
  }
}

__global__ void QToSpinKernel(int B, int N, const float* __restrict__ Q, float* __restrict__ S) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int BN = B * N;
  if (idx >= BN) return;
  const int b = idx / N;
  const int cell = idx - b * N;
  const float* Qp = Q + size_t(b) * 36 * N;
  float* Sp = S + size_t(b) * 36 * N;
  for (int k = 0; k < 6; ++k) {
    const int a = 2 * k, bb = 2 * k + 1;
    const float qpp = Qp[k * N + cell], qpm = Qp[(6 + k) * N + cell];
    const float qmp0 = Qp[(12 + 2 * k) * N + cell], qmp1 = Qp[(12 + 2 * k + 1) * N + cell];
    const float qmm0 = Qp[(24 + 2 * k) * N + cell], qmm1 = Qp[(24 + 2 * k + 1) * N + cell];
    Sp[(3 * a + 0) * N + cell] = kInvSqrt2 * (qmp0 + qmm0);
    Sp[(3 * a + 1) * N + cell] = kInvSqrt2 * (qmp1 + qmm1);
    Sp[(3 * a + 2) * N + cell] = kInvSqrt2 * (qpm + qpp);
    Sp[(3 * bb + 0) * N + cell] = kInvSqrt2 * (qmp1 - qmm1);
    Sp[(3 * bb + 1) * N + cell] = kInvSqrt2 * (qmp0 - qmm0);
    Sp[(3 * bb + 2) * N + cell] = kInvSqrt2 * (qpm - qpp);
  }
}

__global__ void TransposeCFToCLKernel(int B, int C, int N,
                                      const float* __restrict__ in, float* __restrict__ out) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = B * C * N;
  if (idx >= total) return;
  const int cell = idx % N;
  const int tmp = idx / N;
  const int c = tmp % C;
  const int b = tmp / C;
  out[(size_t(b) * N + cell) * C + c] = in[idx];
}

__global__ void TransposeCLToCFKernel(int B, int C, int N,
                                      const float* __restrict__ in, float* __restrict__ out) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = B * C * N;
  if (idx >= total) return;
  const int c = idx % C;
  const int tmp = idx / C;
  const int cell = tmp % N;
  const int b = tmp / N;
  out[(size_t(b) * C + c) * N + cell] = in[idx];
}

}  // namespace

// =============================================================================
// Public Cross-TU Dispatch Functions
// =============================================================================
void InitBoardGeo(DevBoardGeo& g, int R, int C) {
  g.R = R;
  g.C = C;
  g.N = R * C;
  const int N = g.N;

  std::vector<uint8_t> nb(12 * N, uint8_t(N));
  std::vector<int8_t> bk(12 * N, int8_t(-1));
  auto get_bk = [&](int r, int c) -> int8_t {
    if (r >= 0 && r < R && c >= 0 && c < C) return -1;
    if (c >= 0 && c < C && r < 0) return 0;
    if (c >= 0 && c < C && r >= R) return 1;
    if (r >= 0 && r < R && c < 0) return 2;
    if (r >= 0 && r < R && c >= C) return 3;
    return -1;
  };
  for (int r = 0; r < R; ++r) {
    for (int c = 0; c < C; ++c) {
      const int i = r * C + c;
      for (int p = 0; p < 6; ++p) {
        int r2 = r + kHalfDr[p], c2 = c + kHalfDc[p];
        if (r2 >= 0 && r2 < R && c2 >= 0 && c2 < C) nb[p * N + i] = uint8_t(r2 * C + c2);
        else bk[p * N + i] = get_bk(r2, c2);
        r2 = r - kHalfDr[p]; c2 = c - kHalfDc[p];
        if (r2 >= 0 && r2 < R && c2 >= 0 && c2 < C) nb[(6 + p) * N + i] = uint8_t(r2 * C + c2);
        else bk[(6 + p) * N + i] = get_bk(r2, c2);
      }
    }
  }

  std::vector<float> edge(4 * N, 0.0f);
  for (int r = 0; r < R; ++r) {
    for (int c = 0; c < C; ++c) {
      const int i = r * C + c;
      const float e_tb = (r == 0 || r == R - 1) ? 1.0f : 0.0f;
      const float e_lr = (c == 0 || c == C - 1) ? 1.0f : 0.0f;
      const float o_tb = (r == 0 ? 1.0f : 0.0f) - (r == R - 1 ? 1.0f : 0.0f);
      const float o_lr = (c == 0 ? 1.0f : 0.0f) - (c == C - 1 ? 1.0f : 0.0f);
      edge[0 * N + i] = e_tb + e_lr;
      edge[1 * N + i] = e_tb - e_lr;
      edge[2 * N + i] = o_tb + o_lr;
      edge[3 * N + i] = o_tb - o_lr;
    }
  }

  const double kAxesDeg[2] = {150.0, 60.0};
  const double kPi = 3.14159265358979323846;
  std::vector<float> rr(size_t(N) * N, 0.0f);
  std::vector<float> yk_ca(size_t(kS7Hp) * N * N, 0.0f);
  std::vector<float> yk_cb(size_t(kS7Hp) * N * N, 0.0f);
  for (int i = 0; i < N; ++i) {
    const int ri = i / C, ci = i % C;
    for (int j = 0; j < N; ++j) {
      const int rj = j / C, cj = j % C;
      const double dr = double(ri - rj), dc = double(ci - cj);
      const double x = dc + 0.5 * dr;
      const double y = 0.8660254037844386 * dr;
      const double r2 = x * x + y * y;
      const double d = std::sqrt(r2);
      rr[size_t(i) * N + j] = float(d);
      const double c2 = (d > 1e-9) ? (x * x - y * y) / std::max(r2, 1e-12) : 0.0;
      const double s2 = (d > 1e-9) ? (2.0 * x * y) / std::max(r2, 1e-12) : 0.0;
      for (int h = 0; h < kS7Hp; ++h) {
        const double tha = kAxesDeg[h] * kPi / 180.0;
        const double thb = (60.0 - kAxesDeg[h]) * kPi / 180.0;
        yk_ca[(size_t(h) * N + i) * N + j] = float(c2 * std::cos(2.0 * tha) + s2 * std::sin(2.0 * tha));
        yk_cb[(size_t(h) * N + i) * N + j] = float(c2 * std::cos(2.0 * thb) + s2 * std::sin(2.0 * thb));
      }
    }
  }

  S7_CUDA_CHECK(cudaMalloc(&g.d_nb, nb.size()));
  S7_CUDA_CHECK(cudaMalloc(&g.d_bkind, bk.size()));
  S7_CUDA_CHECK(cudaMalloc(&g.d_edge, edge.size() * sizeof(float)));
  S7_CUDA_CHECK(cudaMalloc(&g.d_rr, rr.size() * sizeof(float)));
  S7_CUDA_CHECK(cudaMalloc(&g.d_yk_ca, yk_ca.size() * sizeof(float)));
  S7_CUDA_CHECK(cudaMalloc(&g.d_yk_cb, yk_cb.size() * sizeof(float)));

  S7_CUDA_CHECK(cudaMemcpy(g.d_nb, nb.data(), nb.size(), cudaMemcpyHostToDevice));
  S7_CUDA_CHECK(cudaMemcpy(g.d_bkind, bk.data(), bk.size(), cudaMemcpyHostToDevice));
  S7_CUDA_CHECK(cudaMemcpy(g.d_edge, edge.data(), edge.size() * sizeof(float), cudaMemcpyHostToDevice));
  S7_CUDA_CHECK(cudaMemcpy(g.d_rr, rr.data(), rr.size() * sizeof(float), cudaMemcpyHostToDevice));
  S7_CUDA_CHECK(cudaMemcpy(g.d_yk_ca, yk_ca.data(), yk_ca.size() * sizeof(float), cudaMemcpyHostToDevice));
  S7_CUDA_CHECK(cudaMemcpy(g.d_yk_cb, yk_cb.data(), yk_cb.size() * sizeof(float), cudaMemcpyHostToDevice));
}

void FreeBoardGeo(DevBoardGeo& g) {
  if (g.d_nb) cudaFree(g.d_nb);
  if (g.d_bkind) cudaFree(g.d_bkind);
  if (g.d_edge) cudaFree(g.d_edge);
  if (g.d_rr) cudaFree(g.d_rr);
  if (g.d_yk_ca) cudaFree(g.d_yk_ca);
  if (g.d_yk_cb) cudaFree(g.d_yk_cb);
  g = DevBoardGeo{};
}

void PdeDerivedFwd(S7TrainerImpl& s, const DevBoardGeo& geo, const float* qp) {
  PdeDerivedFwdKernel<<<1, 128, 0, s.stream>>>(
      qp, geo.d_bkind, geo.N,
      s.pde_drv.d_M_q, s.pde_drv.d_A_q, s.pde_drv.d_bsp_q, s.pde_drv.d_Bb_q,
      s.pde_drv.d_hvec_q, s.pde_drv.d_om, s.pde_drv.d_gam, s.pde_drv.d_W_ir);
  S7_CUDA_CHECK(cudaGetLastError());
}

void PdeDerivedBwd(S7TrainerImpl& s, const DevBoardGeo& geo, const float* qp, float* grads) {
  PdeDerivedBwdKernel<<<1, 128, 0, s.stream>>>(
      qp, geo.d_bkind, geo.N,
      s.pde_drv.d_M_q, s.pde_drv.d_bsp_q,
      s.pde_drv.d_dM_q, s.pde_drv.d_dA_q, s.pde_drv.d_dBb_q,
      s.pde_drv.d_dhvec_q, s.pde_drv.d_dom, s.pde_drv.d_dgam, grads);
  S7_CUDA_CHECK(cudaGetLastError());
}

void PdeRelaxFwd(S7TrainerImpl& s, const DevBoardGeo& geo, int B,
                 const uint8_t* d_ct, const float* d_Q_init, int kp,
                 float* d_Q_hist_out, float* d_Bf_q_final_out) {
  static bool smem_set = false;
  if (!smem_set) {
    S7_CUDA_CHECK(cudaFuncSetAttribute(PdeRelaxFwdKernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       int(sizeof(PdeSmem))));
    smem_set = true;
  }
  PdeRelaxFwdKernel<<<B, 512, sizeof(PdeSmem), s.stream>>>(
      B, geo.N, kp, s.hcfg.dt, d_ct, d_Q_init, geo.d_nb,
      s.pde_drv.d_Bb_q, s.pde_drv.d_A_q, s.pde_drv.d_hvec_q,
      s.pde_drv.d_om, s.pde_drv.d_gam, s.pde_drv.d_W_ir, s.d_qparams,
      d_Q_hist_out, d_Bf_q_final_out);
  S7_CUDA_CHECK(cudaGetLastError());
}

void PdeFieldOnlyFwd(S7TrainerImpl& s, const DevBoardGeo& geo, int B,
                     const uint8_t* d_ct, const float* d_Q_in, float* d_Bf_q_out) {
  PdeRelaxFwd(s, geo, B, d_ct, d_Q_in, 0, nullptr, d_Bf_q_out);
}

void PdeRelaxBwd(S7TrainerImpl& s, const DevBoardGeo& geo, int B,
                 const uint8_t* d_ct, const float* qp, int kp,
                 const float* d_Q_hist, const float* d_dQ_final, const float* d_dBf_q_final,
                 float* d_dQ_init_out, float* grads) {
  static bool smem_set = false;
  if (!smem_set) {
    S7_CUDA_CHECK(cudaFuncSetAttribute(PdeRelaxBwdKernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       int(sizeof(PdeSmem))));
    smem_set = true;
  }
  // Zero derived adjoint accumulators for this PDE backward call
  S7_CUDA_CHECK(cudaMemsetAsync(s.pde_drv.d_dM_q, 0, sizeof(float) * 6 * 1296, s.stream));
  S7_CUDA_CHECK(cudaMemsetAsync(s.pde_drv.d_dA_q, 0, sizeof(float) * 3 * 1296, s.stream));
  S7_CUDA_CHECK(cudaMemsetAsync(s.pde_drv.d_dBb_q, 0, sizeof(float) * 36 * 128, s.stream));
  S7_CUDA_CHECK(cudaMemsetAsync(s.pde_drv.d_dhvec_q, 0, sizeof(float) * 36, s.stream));
  S7_CUDA_CHECK(cudaMemsetAsync(s.pde_drv.d_dom, 0, sizeof(float) * 12, s.stream));
  S7_CUDA_CHECK(cudaMemsetAsync(s.pde_drv.d_dgam, 0, sizeof(float) * 12, s.stream));

  float* dQ_work = d_dQ_init_out ? d_dQ_init_out : s.d_dQ_cur;
  PdeRelaxBwdKernel<<<B, 512, sizeof(PdeSmem), s.stream>>>(
      B, geo.N, kp, s.hcfg.dt, d_ct, geo.d_nb,
      s.pde_drv.d_Bb_q, s.pde_drv.d_A_q, s.pde_drv.d_hvec_q,
      s.pde_drv.d_om, s.pde_drv.d_gam, s.pde_drv.d_W_ir, qp,
      d_Q_hist, d_dQ_final, d_dBf_q_final,
      dQ_work, s.d_dBf_q_hist, s.pde_drv.d_dom, s.pde_drv.d_dgam);
  S7_CUDA_CHECK(cudaGetLastError());

  const int T = kp + 1;
  const int TB = T * B;
  const int N = geo.N;

  const bool fast_g = s.use_fast_gemm;
  if (fast_g) {
    // Single-pass SMEM-resident PTX m16n8k16 BF16->FP32 Tensor-Core kernel (1x HBM read, 0 intermediates!)
    const int tc_blks = std::min(256, std::max(1, TB));
    PdeGradExchangeBf16TcKernel<<<tc_blks, 512, 0, s.stream>>>(
        TB, B, N, d_ct, geo.d_nb, d_Q_hist, s.d_dBf_q_hist,
        s.pde_drv.d_dM_q, s.pde_drv.d_dA_q);
  } else {
    const int max_c = std::min(128, s.max_B);
    for (int tb0 = 0; tb0 < TB; tb0 += max_c) {
      const int C_tb = std::min(max_c, TB - tb0);
      const int K = C_tb * N;
      float* Q_flat = s.d_de_out_p;
      float* Q_sh = Q_flat + size_t(36) * K;
      float* dBf_flat = s.d_de_out_m;
      float* dBf_sh = dBf_flat + size_t(36) * K;
      float* dBf_ct = dBf_sh + size_t(216) * K;

      PdePackChunkKernel<float><<<C_tb * 36, 128, 0, s.stream>>>(
          tb0, C_tb, B, N, d_ct, geo.d_nb, d_Q_hist, s.d_dBf_q_hist,
          Q_flat, Q_sh, dBf_flat, dBf_sh, dBf_ct);
      Gemm2D(s, false, true, 216, 36, K, 1.0f, dBf_sh, K, Q_flat, K, 1.0f, s.pde_drv.d_dM_q, 36, false);
      Gemm2D(s, false, true, 216, 36, K, 1.0f, Q_sh, K, dBf_flat, K, 1.0f, s.pde_drv.d_dM_q, 36, false);
      Gemm2D(s, false, true, 108, 36, K, 1.0f, dBf_ct, K, Q_flat, K, 1.0f, s.pde_drv.d_dA_q, 36, false);
    }
  }
  S7_CUDA_CHECK(cudaGetLastError());

  const int bb_chunks = std::min(32, std::max(1, TB));
  PdeGradBbHzKernel<<<dim3(36, bb_chunks), 128, 0, s.stream>>>(
      T, B, N, d_ct, s.d_dBf_q_hist, s.pde_drv.d_dBb_q, s.pde_drv.d_dhvec_q);
  S7_CUDA_CHECK(cudaGetLastError());

  const int on_chunks = std::min(256, std::max(1, TB));
  PdeGradOnsiteKernel<<<on_chunks, 192, 0, s.stream>>>(
      T, B, N, d_ct, d_Q_hist, s.d_dBf_q_hist, qp, grads);
  S7_CUDA_CHECK(cudaGetLastError());

  PdeDerivedBwd(s, geo, qp, grads);
}

void PdeTorqueLossFwdBwd(S7TrainerImpl& s, int B, int N,
                         const float* d_Q_final, const float* d_Bf_q_final,
                         float weight, float* d_dQ_final, float* d_dBf_q_final,
                         float* d_tq_scalar_out) {
  const int BN = B * N;
  const int blocks = (BN + 255) / 256;
  PdeTorqueLossKernel<<<blocks, 256, 0, s.stream>>>(
      B, N, weight, d_Q_final, d_Bf_q_final, d_dQ_final, d_dBf_q_final, d_tq_scalar_out);
  S7_CUDA_CHECK(cudaGetLastError());
}

void StemFwd(S7TrainerImpl& s, const DevBoardGeo& geo, int B,
             const uint8_t* d_ct, const float* qp,
             const float* d_Q, const float* d_Bf_q, float* d_u_out) {
  const int N = geo.N;
  const int BN = B * N;
  float* f_pp = s.d_stem_f;
  float* f_pm = f_pp + size_t(BN) * kS7Fpp;
  float* f_mp = f_pm + size_t(BN) * kS7Fpm;
  float* f_mm = f_mp + size_t(BN) * kS7Fmp;

  StemFeaturesFwdKernel<<<(BN + 255) / 256, 256, 0, s.stream>>>(
      B, N, d_ct, geo.d_edge, d_Q, d_Bf_q, f_pp, f_pm, f_mp, f_mm);
  S7_CUDA_CHECK(cudaGetLastError());

  // 4 FP32 GEMMs directly into strided slices of d_u_out [BN, 112]
  Gemm2D(s, false, true, BN, kS7Deh, kS7Fpp, 1.0f, f_pp, kS7Fpp, ParamPtr(qp, P_st_Wpp), kS7Fpp, 0.0f, d_u_out + 0, kS7Dtot, false);
  Gemm2D(s, false, true, BN, kS7Deh, kS7Fpm, 1.0f, f_pm, kS7Fpm, ParamPtr(qp, P_st_Wpm), kS7Fpm, 0.0f, d_u_out + kS7Deh, kS7Dtot, false);
  Gemm2D(s, false, true, BN, kS7Doh, kS7Fmp, 1.0f, f_mp, kS7Fmp, ParamPtr(qp, P_st_Wmp), kS7Fmp, 0.0f, d_u_out + kS7De, kS7Dtot, false);
  Gemm2D(s, false, true, BN, kS7Doh, kS7Fmm, 1.0f, f_mm, kS7Fmm, ParamPtr(qp, P_st_Wmm), kS7Fmm, 0.0f, d_u_out + kS7De + kS7Doh, kS7Dtot, false);

  StemAddBiasKernel<<<(BN * kS7Deh + 255) / 256, 256, 0, s.stream>>>(BN, ParamPtr(qp, P_st_bpp), d_u_out);
  S7_CUDA_CHECK(cudaGetLastError());
}

void StemBwd(S7TrainerImpl& s, const DevBoardGeo& geo, int B,
             const uint8_t* d_ct, const float* qp,
             const float* d_Q, const float* d_Bf_q, const float* d_du,
             float* d_dQ_accum, float* d_dBf_q_accum, float* grads) {
  const int N = geo.N;
  const int BN = B * N;
  float* f_pp = s.d_stem_f;
  float* f_pm = f_pp + size_t(BN) * kS7Fpp;
  float* f_mp = f_pm + size_t(BN) * kS7Fpm;
  float* f_mm = f_mp + size_t(BN) * kS7Fmp;

  // Recompute stem features for exactness (supports warm multi-hop where d_stem_f was overwritten!)
  StemFeaturesFwdKernel<<<(BN + 255) / 256, 256, 0, s.stream>>>(
      B, N, d_ct, geo.d_edge, d_Q, d_Bf_q, f_pp, f_pm, f_mp, f_mm);
  S7_CUDA_CHECK(cudaGetLastError());

  // Weight grads (accumulate beta=1.0f!)
  Gemm2D(s, true, false, kS7Deh, kS7Fpp, BN, 1.0f, d_du + 0, kS7Dtot, f_pp, kS7Fpp, 1.0f, ParamPtr(grads, P_st_Wpp), kS7Fpp, false);
  Gemm2D(s, true, false, kS7Deh, kS7Fpm, BN, 1.0f, d_du + kS7Deh, kS7Dtot, f_pm, kS7Fpm, 1.0f, ParamPtr(grads, P_st_Wpm), kS7Fpm, false);
  Gemm2D(s, true, false, kS7Doh, kS7Fmp, BN, 1.0f, d_du + kS7De, kS7Dtot, f_mp, kS7Fmp, 1.0f, ParamPtr(grads, P_st_Wmp), kS7Fmp, false);
  Gemm2D(s, true, false, kS7Doh, kS7Fmm, BN, 1.0f, d_du + kS7De + kS7Doh, kS7Dtot, f_mm, kS7Fmm, 1.0f, ParamPtr(grads, P_st_Wmm), kS7Fmm, false);

  StemBiasGradKernel<<<kS7Deh, 256, 0, s.stream>>>(BN, d_du, ParamPtr(grads, P_st_bpp));
  S7_CUDA_CHECK(cudaGetLastError());

  // Input feature grads
  float* df_pp = s.d_d_stem_f;
  float* df_pm = df_pp + size_t(BN) * kS7Fpp;
  float* df_mp = df_pm + size_t(BN) * kS7Fpm;
  float* df_mm = df_mp + size_t(BN) * kS7Fmp;

  Gemm2D(s, false, false, BN, kS7Fpp, kS7Deh, 1.0f, d_du + 0, kS7Dtot, ParamPtr(qp, P_st_Wpp), kS7Fpp, 0.0f, df_pp, kS7Fpp, false);
  Gemm2D(s, false, false, BN, kS7Fpm, kS7Deh, 1.0f, d_du + kS7Deh, kS7Dtot, ParamPtr(qp, P_st_Wpm), kS7Fpm, 0.0f, df_pm, kS7Fpm, false);
  Gemm2D(s, false, false, BN, kS7Fmp, kS7Doh, 1.0f, d_du + kS7De, kS7Dtot, ParamPtr(qp, P_st_Wmp), kS7Fmp, 0.0f, df_mp, kS7Fmp, false);
  Gemm2D(s, false, false, BN, kS7Fmm, kS7Doh, 1.0f, d_du + kS7De + kS7Doh, kS7Dtot, ParamPtr(qp, P_st_Wmm), kS7Fmm, 0.0f, df_mm, kS7Fmm, false);

  StemFeaturesBwdKernel<<<(BN + 255) / 256, 256, 0, s.stream>>>(
      B, N, d_Q, d_Bf_q, df_pp, df_pm, df_mp, df_mm, d_dQ_accum, d_dBf_q_accum);
  S7_CUDA_CHECK(cudaGetLastError());
}

void AuxPdeHeadFwd(S7TrainerImpl& s, int B, int N, const float* d_Q, const float* d_Bf_q) {
  const int BN = B * N;
  const float* ap = s.d_aux_params;
  AuxExtractFeaturesFwdKernel<<<(BN + 255) / 256, 256, 0, s.stream>>>(
      B, N, d_Q, d_Bf_q, s.d_aux_fe, s.d_aux_fo);
  S7_CUDA_CHECK(cudaGetLastError());

  // Policy: h_pol = silu(fe @ pol_w1^T + pol_b1), lg = h_pol @ pol_w2^T + pol_b2
  Gemm2D(s, false, true, BN, kS7AuxHid, kS7AuxFe, 1.0f, s.d_aux_fe, kS7AuxFe,
         AuxParamPtr(ap, AUX_pol_w1), kS7AuxFe, 0.0f, s.d_aux_h_pol, kS7AuxHid, false);
  AddBiasSiluInplaceKernel<<<(BN * kS7AuxHid + 255) / 256, 256, 0, s.stream>>>(
      BN, kS7AuxHid, AuxParamPtr(ap, AUX_pol_b1), s.d_aux_h_pol);
  Gemm2D(s, false, true, BN, 1, kS7AuxHid, 1.0f, s.d_aux_h_pol, kS7AuxHid,
         AuxParamPtr(ap, AUX_pol_w2), kS7AuxHid, 0.0f, s.d_aux_lg, 1, false);
  AddScalarBiasKernel<<<(BN + 255) / 256, 256, 0, s.stream>>>(
      BN, AuxParamPtr(ap, AUX_pol_b2), s.d_aux_lg);

  // Value/Margin: zg[B, 192] -> h_val[B, 48] -> out2[B, 2]
  AuxPoolZgFwdKernel<<<B, 128, 0, s.stream>>>(B, N, s.d_aux_fe, s.d_aux_fo, s.d_aux_zg);
  Gemm2D(s, false, true, B, kS7AuxHid, kS7AuxZg, 1.0f, s.d_aux_zg, kS7AuxZg,
         AuxParamPtr(ap, AUX_val_w1), kS7AuxZg, 0.0f, s.d_aux_h_val, kS7AuxHid, false);
  AddBiasSiluInplaceKernel<<<(B * kS7AuxHid + 255) / 256, 256, 0, s.stream>>>(
      B, kS7AuxHid, AuxParamPtr(ap, AUX_val_b1), s.d_aux_h_val);
  float* raw2 = s.d_d_ctx_pm;  // tiny scratch [B * 2]
  Gemm2D(s, false, true, B, 2, kS7AuxHid, 1.0f, s.d_aux_h_val, kS7AuxHid,
         AuxParamPtr(ap, AUX_val_w2), kS7AuxHid, 0.0f, raw2, 2, false);
  AuxValOutFwdKernel<<<(B + 255) / 256, 256, 0, s.stream>>>(
      B, raw2, AuxParamPtr(ap, AUX_val_b2), s.d_aux_val, s.d_aux_mar, s.d_aux_sv);
  S7_CUDA_CHECK(cudaGetLastError());
}

void AuxPdeHeadBwd(S7TrainerImpl& s, int B, int N, const float* d_Q, const float* d_Bf_q,
                   const float* d_d_lg_a, const float* d_d_val_a,
                   const float* d_d_mar_a, const float* d_d_sv_a,
                   float* d_dQ_accum, float* d_dBf_q_accum) {
  const int BN = B * N;
  const float* ap = s.d_aux_params;
  float* ag = s.d_aux_grads;

  // Policy branch backward:
  // d_pol_b2 += sum(d_lg_a), d_pol_w2 += d_lg_a^T @ h_pol, d_h_pol = d_lg_a @ pol_w2
  SumScalarGradKernel<<<(BN + 255) / 256, 256, 0, s.stream>>>(BN, d_d_lg_a, AuxParamPtr(ag, AUX_pol_b2));
  Gemm2D(s, true, false, 1, kS7AuxHid, BN, 1.0f, d_d_lg_a, 1, s.d_aux_h_pol, kS7AuxHid,
         1.0f, AuxParamPtr(ag, AUX_pol_w2), kS7AuxHid, false);

  // Use s.d_d_qkv_p [BN*48] for d_h_pol and s.d_qkv_p [BN*48] for pre_silu_pol
  float* d_h_pol = s.d_d_qkv_p;
  float* pre_pol = s.d_qkv_p;
  Gemm2D(s, false, false, BN, kS7AuxHid, 1, 1.0f, d_d_lg_a, 1, AuxParamPtr(ap, AUX_pol_w2), kS7AuxHid,
         0.0f, d_h_pol, kS7AuxHid, false);
  // Recompute pre_silu_no_bias = fe @ pol_w1^T
  Gemm2D(s, false, true, BN, kS7AuxHid, kS7AuxFe, 1.0f, s.d_aux_fe, kS7AuxFe,
         AuxParamPtr(ap, AUX_pol_w1), kS7AuxFe, 0.0f, pre_pol, kS7AuxHid, false);
  BiasSiluBwdInplaceKernel<<<(BN * kS7AuxHid + 255) / 256, 256, 0, s.stream>>>(
      BN, kS7AuxHid, pre_pol, AuxParamPtr(ap, AUX_pol_b1), d_h_pol, AuxParamPtr(ag, AUX_pol_b1));
  Gemm2D(s, true, false, kS7AuxHid, kS7AuxFe, BN, 1.0f, d_h_pol, kS7AuxHid, s.d_aux_fe, kS7AuxFe,
         1.0f, AuxParamPtr(ag, AUX_pol_w1), kS7AuxFe, false);

  // Use s.d_d_loc_in_e [BN*72] for dfe, s.d_d_qkv_m [BN*48] for dfo
  float* dfe = s.d_d_loc_in_e;
  float* dfo = s.d_d_qkv_m;
  Gemm2D(s, false, false, BN, kS7AuxFe, kS7AuxHid, 1.0f, d_h_pol, kS7AuxHid,
         AuxParamPtr(ap, AUX_pol_w1), kS7AuxFe, 0.0f, dfe, kS7AuxFe, false);

  // Value/Margin branch backward:
  float* d_raw2 = s.d_d_ctx_pm;
  AuxValOutBwdKernel<<<(B + 255) / 256, 256, 0, s.stream>>>(
      B, s.d_aux_val, s.d_aux_mar, d_d_val_a, d_d_mar_a, d_d_sv_a, d_raw2, AuxParamPtr(ag, AUX_val_b2));
  Gemm2D(s, true, false, 2, kS7AuxHid, B, 1.0f, d_raw2, 2, s.d_aux_h_val, kS7AuxHid,
         1.0f, AuxParamPtr(ag, AUX_val_w2), kS7AuxHid, false);

  float* d_h_val = s.d_d_se_pp;   // [B*152] >= [B*48]
  float* pre_val = s.d_se_pp;     // [B*152] >= [B*48]
  Gemm2D(s, false, false, B, kS7AuxHid, 2, 1.0f, d_raw2, 2, AuxParamPtr(ap, AUX_val_w2), kS7AuxHid,
         0.0f, d_h_val, kS7AuxHid, false);
  Gemm2D(s, false, true, B, kS7AuxHid, kS7AuxZg, 1.0f, s.d_aux_zg, kS7AuxZg,
         AuxParamPtr(ap, AUX_val_w1), kS7AuxZg, 0.0f, pre_val, kS7AuxHid, false);
  BiasSiluBwdInplaceKernel<<<(B * kS7AuxHid + 255) / 256, 256, 0, s.stream>>>(
      B, kS7AuxHid, pre_val, AuxParamPtr(ap, AUX_val_b1), d_h_val, AuxParamPtr(ag, AUX_val_b1));
  Gemm2D(s, true, false, kS7AuxHid, kS7AuxZg, B, 1.0f, d_h_val, kS7AuxHid, s.d_aux_zg, kS7AuxZg,
         1.0f, AuxParamPtr(ag, AUX_val_w1), kS7AuxZg, false);

  float* dzg = s.d_d_ro_z;  // [B*195] >= [B*192]
  Gemm2D(s, false, false, B, kS7AuxZg, kS7AuxHid, 1.0f, d_h_val, kS7AuxHid,
         AuxParamPtr(ap, AUX_val_w1), kS7AuxZg, 0.0f, dzg, kS7AuxZg, false);

  AuxPoolZgBwdKernel<<<(BN + 255) / 256, 256, 0, s.stream>>>(
      B, N, s.d_aux_fe, s.d_aux_fo, s.d_aux_zg, dzg, dfe, dfo);
  AuxExtractFeaturesBwdKernel<<<(BN + 255) / 256, 256, 0, s.stream>>>(
      B, N, d_Q, d_Bf_q, dfe, dfo, d_dQ_accum, d_dBf_q_accum);
  S7_CUDA_CHECK(cudaGetLastError());
}

void ConvertSpinToQDevice(int B, int N, const float* d_S_spin, float* d_Q_out, cudaStream_t stream) {
  const int BN = B * N;
  SpinToQKernel<<<(BN + 255) / 256, 256, 0, stream>>>(B, N, d_S_spin, d_Q_out);
  S7_CUDA_CHECK(cudaGetLastError());
}

void ConvertQToSpinDevice(int B, int N, const float* d_Q_in, float* d_S_spin_out, cudaStream_t stream) {
  const int BN = B * N;
  QToSpinKernel<<<(BN + 255) / 256, 256, 0, stream>>>(B, N, d_Q_in, d_S_spin_out);
  S7_CUDA_CHECK(cudaGetLastError());
}

void TransposeChFirstToLast(int B, int C, int N, const float* d_in, float* d_out, cudaStream_t stream) {
  const int total = B * C * N;
  TransposeCFToCLKernel<<<(total + 255) / 256, 256, 0, stream>>>(B, C, N, d_in, d_out);
  S7_CUDA_CHECK(cudaGetLastError());
}

void TransposeChLastToFirst(int B, int C, int N, const float* d_in, float* d_out, cudaStream_t stream) {
  const int total = B * C * N;
  TransposeCLToCFKernel<<<(total + 255) / 256, 256, 0, stream>>>(B, C, N, d_in, d_out);
  S7_CUDA_CHECK(cudaGetLastError());
}

}  // namespace s7train
