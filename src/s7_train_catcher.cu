// =============================================================================
// s7_train_catcher.cu -- Pure CUDA/PTX Stage-2 Dual-Stage Strip-7 Catcher (2A & 2B), Readout,
//                        Main/Aux/Warm Losses, & Warm Board Generator
//                        (ZERO PyTorch! Zero-Copy [B, N, C] Tensor-Core GEMMs!)
//
// Features:
//   - Unified Gemm2D (strict IEEE FP32 for exact parity/gradcheck/eval AND
//     sm_89 BF16 Tensor Cores with FP32 accumulate for blazing-fast training!)
//   - Fused Local 2-Ring Hex DW + Dirac Stencil Forward & Exact Adjoint Backward
//   - SMEM-resident FlashYukawa-2 Attention Forward & Backward (0 N*N VRAM!)
//   - Full C_pp=152 GlobalPool-SE + SE_Wpm (se_r=32, se_pm_r=16, pr=32) Fwd & Bwd
//   - Full Cubic Router (c1+c2) + Exact Variational Pseudo-Huber -grad Phi_4^Huber
//     (a=0.05, FP32 rsqrt!) + Odd*Odd Chiral Flux Fwd & Bwd
//   - Pruned Policy-Weighted Value Pooling Readout Fwd & Exact Softmax-Jacobian Bwd
// =============================================================================
#include "s7_train_common.cuh"

#include <cmath>
#include <algorithm>

namespace s7train {

namespace {

__device__ __forceinline__ float SigmoidF(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float SoftplusF(float x) {
  return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float BceLogitsF(float z, float y) {
  // Stable max(z, 0) - z*y + log(1 + exp(-|z|))
  const float az = fabsf(z);
  return fmaxf(z, 0.0f) - z * y + log1pf(expf(-az));
}

__device__ __forceinline__ uint64_t SplitMix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

__device__ __forceinline__ float RandUniform01(uint64_t seed, uint64_t idx) {
  const uint64_t h = SplitMix64(seed ^ (idx * 0x9E3779B97F4A7C15ULL));
  return float(h >> 40) * (1.0f / 16777216.0f);
}

template <typename T>
__device__ __forceinline__ float ToF32(T v);
template <>
__device__ __forceinline__ float ToF32<float>(float v) { return v; }
template <>
__device__ __forceinline__ float ToF32<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }

template <typename T>
__device__ __forceinline__ T FromF32(float v);
template <>
__device__ __forceinline__ float FromF32<float>(float v) { return v; }
template <>
__device__ __forceinline__ __nv_bfloat16 FromF32<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }

__global__ void CastF32ToBf16Kernel(int n, const float* __restrict__ src, __nv_bfloat16* __restrict__ dst) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) dst[idx] = __float2bfloat16_rn(src[idx]);
}

// =============================================================================
// 1. Pack / Unpack Fused Catcher Weight Slabs (FP32 + pre-packed BF16!) & Yukawa Bias
// =============================================================================
__global__ void PackCatcherWeightsKernel(int stage, const float* __restrict__ qp,
                                         float* __restrict__ W_qkv_p,
                                         float* __restrict__ W_qkv_m,
                                         float* __restrict__ W_e_in_p,
                                         float* __restrict__ W_e_in_m,
                                         float* __restrict__ W_o_in_p,
                                         float* __restrict__ W_o_in_m,
                                         float* __restrict__ W_e_out_p,
                                         float* __restrict__ W_e_out_m,
                                         float* __restrict__ W_o_out_p,
                                         float* __restrict__ W_o_out_m,
                                         __nv_bfloat16* __restrict__ W_bf16_slab) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const float* Wq = StageParamPtr(qp, stage, S2L_att_Wq);
  const float* Wk = StageParamPtr(qp, stage, S2L_att_Wk);
  const float* Wve = StageParamPtr(qp, stage, S2L_att_Wve);
  const float* Wge = StageParamPtr(qp, stage, S2L_cb_Wge);
  const float* Wue = StageParamPtr(qp, stage, S2L_cb_Wue);
  const float* Wgo = StageParamPtr(qp, stage, S2L_cb_Wgo);
  const float* Wuo = StageParamPtr(qp, stage, S2L_cb_Wuo);
  const float* Wde_pp = StageParamPtr(qp, stage, S2L_cb_Wde_pp);
  const float* Wde_pm = StageParamPtr(qp, stage, S2L_cb_Wde_pm);
  const float* Wdo_mp = StageParamPtr(qp, stage, S2L_cb_Wdo_mp);
  const float* Wdo_mm = StageParamPtr(qp, stage, S2L_cb_Wdo_mm);
  const float* Wo1 = StageParamPtr(qp, stage, S2L_oo_W1);
  const float* Wo2 = StageParamPtr(qp, stage, S2L_oo_W2);
  const float* Wopp = StageParamPtr(qp, stage, S2L_oo_Wpp);
  const float* Wopm = StageParamPtr(qp, stage, S2L_oo_Wpm);

  __nv_bfloat16* bf_ein_p = W_bf16_slab + 0;
  __nv_bfloat16* bf_ein_m = W_bf16_slab + 14720;
  __nv_bfloat16* bf_oin_p = W_bf16_slab + 29440;
  __nv_bfloat16* bf_oin_m = W_bf16_slab + 31232;
  __nv_bfloat16* bf_eout_p = W_bf16_slab + 33024;
  __nv_bfloat16* bf_eout_m = W_bf16_slab + 55424;
  __nv_bfloat16* bf_oout_p = W_bf16_slab + 77824;
  __nv_bfloat16* bf_oout_m = W_bf16_slab + 79360;
  __nv_bfloat16* bf_pw_pp = W_bf16_slab + 80896;
  __nv_bfloat16* bf_pw_pm = W_bf16_slab + 83776;
  __nv_bfloat16* bf_pw_mp = W_bf16_slab + 86656;
  __nv_bfloat16* bf_pw_mm = W_bf16_slab + 88192;
  __nv_bfloat16* bf_qkv_p = W_bf16_slab + 89728;
  __nv_bfloat16* bf_qkv_m = W_bf16_slab + 91648;
  __nv_bfloat16* bf_woe_pp = W_bf16_slab + 93568;
  __nv_bfloat16* bf_woe_pm = W_bf16_slab + 94848;

  // W_qkv_p/m: [48, 40] = 1920
  if (idx < 48 * 40) {
    const int r = idx / 40, c = idx - r * 40;
    float vp, vm;
    if (r < 8) { vp = Wq[r * 80 + c]; vm = Wq[r * 80 + 40 + c]; }
    else if (r < 16) { vp = Wk[(r - 8) * 80 + c]; vm = Wk[(r - 8) * 80 + 40 + c]; }
    else { vp = Wve[(r - 16) * 80 + c]; vm = Wve[(r - 16) * 80 + 40 + c]; }
    W_qkv_p[idx] = vp;
    W_qkv_m[idx] = vm;
    bf_qkv_p[idx] = __float2bfloat16_rn(vp);
    bf_qkv_m[idx] = __float2bfloat16_rn(vm);
  }
  if (idx < 40 * 72) {
    bf_pw_pp[idx] = __float2bfloat16_rn(StageParamPtr(qp, stage, S2L_pw_pp)[idx]);
    bf_pw_pm[idx] = __float2bfloat16_rn(StageParamPtr(qp, stage, S2L_pw_pm)[idx]);
  }
  if (idx < 16 * 96) {
    bf_pw_mp[idx] = __float2bfloat16_rn(StageParamPtr(qp, stage, S2L_pw_mp)[idx]);
    bf_pw_mm[idx] = __float2bfloat16_rn(StageParamPtr(qp, stage, S2L_pw_mm)[idx]);
  }
  if (idx < 40 * 32) {
    bf_woe_pp[idx] = __float2bfloat16_rn(StageParamPtr(qp, stage, S2L_att_Woe_pp)[idx]);
    bf_woe_pm[idx] = __float2bfloat16_rn(StageParamPtr(qp, stage, S2L_att_Woe_pm)[idx]);
  }
  // W_e_in_p/m: [368, 40] = 14720
  if (idx < 368 * 40) {
    const int r = idx / 40, c = idx - r * 40;
    float vp, vm;
    if (r < 160) { vp = Wge[r * 80 + c]; vm = Wge[r * 80 + 40 + c]; }
    else if (r < 320) { vp = Wue[(r - 160) * 80 + c]; vm = Wue[(r - 160) * 80 + 40 + c]; }
    else { vp = Wgo[(r - 320) * 80 + c]; vm = Wgo[(r - 320) * 80 + 40 + c]; }
    W_e_in_p[idx] = vp;
    W_e_in_m[idx] = vm;
    bf_ein_p[idx] = __float2bfloat16_rn(vp);
    bf_ein_m[idx] = __float2bfloat16_rn(vm);
  }
  // W_o_in_p/m: [112, 16] = 1792
  if (idx < 112 * 16) {
    const int r = idx / 16, c = idx - r * 16;
    float vp, vm;
    if (r < 48) { vp = Wuo[r * 32 + c]; vm = Wuo[r * 32 + 16 + c]; }
    else if (r < 80) { vp = Wo1[(r - 48) * 32 + c]; vm = Wo1[(r - 48) * 32 + 16 + c]; }
    else { vp = Wo2[(r - 80) * 32 + c]; vm = Wo2[(r - 80) * 32 + 16 + c]; }
    W_o_in_p[idx] = vp;
    W_o_in_m[idx] = vm;
    bf_oin_p[idx] = __float2bfloat16_rn(vp);
    bf_oin_m[idx] = __float2bfloat16_rn(vm);
  }
  // W_e_out_p/m: [40, 560] = 22400
  if (idx < 40 * 560) {
    const int r = idx / 560, c = idx - r * 560;
    float vp, vm;
    if (c < 160) { vp = Wde_pp[r * 160 + c]; vm = Wde_pm[r * 160 + c]; }
    else if (c < 320) { vp = Wue[(c - 160) * 80 + r]; vm = Wue[(c - 160) * 80 + 40 + r]; }
    else if (c < 480) { vp = Wge[(c - 320) * 80 + r]; vm = Wge[(c - 320) * 80 + 40 + r]; }
    else if (c < 528) { vp = Wgo[(c - 480) * 80 + r]; vm = Wgo[(c - 480) * 80 + 40 + r]; }
    else { vp = Wopp[r * 32 + (c - 528)]; vm = Wopm[r * 32 + (c - 528)]; }
    W_e_out_p[idx] = vp;
    W_e_out_m[idx] = vm;
    bf_eout_p[idx] = __float2bfloat16_rn(vp);
    bf_eout_m[idx] = __float2bfloat16_rn(vm);
  }
  // W_o_out_p/m: [16, 96] = 1536
  if (idx < 16 * 96) {
    const int r = idx / 96, c = idx - r * 96;
    float vp, vm;
    if (c < 48) { vp = Wdo_mp[r * 48 + c]; vm = Wdo_mm[r * 48 + c]; }
    else { vp = Wuo[(c - 48) * 32 + r]; vm = Wuo[(c - 48) * 32 + 16 + r]; }
    W_o_out_p[idx] = vp;
    W_o_out_m[idx] = vm;
    bf_oout_p[idx] = __float2bfloat16_rn(vp);
    bf_oout_m[idx] = __float2bfloat16_rn(vm);
  }
}

__global__ void ScatterQkvGradKernel(int stage, const float* __restrict__ dW_p,
                                     const float* __restrict__ dW_m,
                                     float* __restrict__ grads) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= 48 * 40) return;
  const int r = idx / 40, c = idx - r * 40;
  const float gp = dW_p[idx], gm = dW_m[idx];
  if (r < 8) {
    StageParamPtr(grads, stage, S2L_att_Wq)[r * 80 + c] += gp;
    StageParamPtr(grads, stage, S2L_att_Wq)[r * 80 + 40 + c] += gm;
  } else if (r < 16) {
    StageParamPtr(grads, stage, S2L_att_Wk)[(r - 8) * 80 + c] += gp;
    StageParamPtr(grads, stage, S2L_att_Wk)[(r - 8) * 80 + 40 + c] += gm;
  } else {
    StageParamPtr(grads, stage, S2L_att_Wve)[(r - 16) * 80 + c] += gp;
    StageParamPtr(grads, stage, S2L_att_Wve)[(r - 16) * 80 + 40 + c] += gm;
  }
}

__global__ void ScatterMlpInGradKernel(int stage, const float* __restrict__ dW_ep,
                                       const float* __restrict__ dW_em,
                                       const float* __restrict__ dW_op,
                                       const float* __restrict__ dW_om,
                                       float* __restrict__ grads) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < 368 * 40) {
    const int r = idx / 40, c = idx - r * 40;
    const float gp = dW_ep[idx], gm = dW_em[idx];
    if (r < 160) {
      StageParamPtr(grads, stage, S2L_cb_Wge)[r * 80 + c] += gp;
      StageParamPtr(grads, stage, S2L_cb_Wge)[r * 80 + 40 + c] += gm;
    } else if (r < 320) {
      StageParamPtr(grads, stage, S2L_cb_Wue)[(r - 160) * 80 + c] += gp;
      StageParamPtr(grads, stage, S2L_cb_Wue)[(r - 160) * 80 + 40 + c] += gm;
    } else {
      StageParamPtr(grads, stage, S2L_cb_Wgo)[(r - 320) * 80 + c] += gp;
      StageParamPtr(grads, stage, S2L_cb_Wgo)[(r - 320) * 80 + 40 + c] += gm;
    }
  }
  if (idx < 112 * 16) {
    const int r = idx / 16, c = idx - r * 16;
    const float gp = dW_op[idx], gm = dW_om[idx];
    if (r < 48) {
      StageParamPtr(grads, stage, S2L_cb_Wuo)[r * 32 + c] += gp;
      StageParamPtr(grads, stage, S2L_cb_Wuo)[r * 32 + 16 + c] += gm;
    } else if (r < 80) {
      StageParamPtr(grads, stage, S2L_oo_W1)[(r - 48) * 32 + c] += gp;
      StageParamPtr(grads, stage, S2L_oo_W1)[(r - 48) * 32 + 16 + c] += gm;
    } else {
      StageParamPtr(grads, stage, S2L_oo_W2)[(r - 80) * 32 + c] += gp;
      StageParamPtr(grads, stage, S2L_oo_W2)[(r - 80) * 32 + 16 + c] += gm;
    }
  }
}

__global__ void ScatterMlpOutGradKernel(int stage, const float* __restrict__ dW_ep,
                                        const float* __restrict__ dW_em,
                                        const float* __restrict__ dW_op,
                                        const float* __restrict__ dW_om,
                                        float* __restrict__ grads) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < 40 * 560) {
    const int r = idx / 560, c = idx - r * 560;
    const float gp = dW_ep[idx], gm = dW_em[idx];
    if (c < 160) {
      StageParamPtr(grads, stage, S2L_cb_Wde_pp)[r * 160 + c] += gp;
      StageParamPtr(grads, stage, S2L_cb_Wde_pm)[r * 160 + c] += gm;
    } else if (c < 320) {
      StageParamPtr(grads, stage, S2L_cb_Wue)[(c - 160) * 80 + r] += gp;
      StageParamPtr(grads, stage, S2L_cb_Wue)[(c - 160) * 80 + 40 + r] += gm;
    } else if (c < 480) {
      StageParamPtr(grads, stage, S2L_cb_Wge)[(c - 320) * 80 + r] += gp;
      StageParamPtr(grads, stage, S2L_cb_Wge)[(c - 320) * 80 + 40 + r] += gm;
    } else if (c < 528) {
      StageParamPtr(grads, stage, S2L_cb_Wgo)[(c - 480) * 80 + r] += gp;
      StageParamPtr(grads, stage, S2L_cb_Wgo)[(c - 480) * 80 + 40 + r] += gm;
    } else {
      StageParamPtr(grads, stage, S2L_oo_Wpp)[r * 32 + (c - 528)] += gp;
      StageParamPtr(grads, stage, S2L_oo_Wpm)[r * 32 + (c - 528)] += gm;
    }
  }
  if (idx < 16 * 96) {
    const int r = idx / 96, c = idx - r * 96;
    const float gp = dW_op[idx], gm = dW_om[idx];
    if (c < 48) {
      StageParamPtr(grads, stage, S2L_cb_Wdo_mp)[r * 48 + c] += gp;
      StageParamPtr(grads, stage, S2L_cb_Wdo_mm)[r * 48 + c] += gm;
    } else {
      StageParamPtr(grads, stage, S2L_cb_Wuo)[(c - 48) * 32 + r] += gp;
      StageParamPtr(grads, stage, S2L_cb_Wuo)[(c - 48) * 32 + 16 + r] += gm;
    }
  }
}

__global__ void BuildYukawaBiasKernel(int stage, int N, const float* __restrict__ qp,
                                      const float* __restrict__ rr,
                                      const float* __restrict__ yk_ca,
                                      const float* __restrict__ yk_cb,
                                      float* __restrict__ bias_ab) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = kS7Hp * N * N;
  if (idx >= total) return;
  const int h = idx / (N * N);
  const int ij = idx - h * N * N;
  const float bh = StageParamPtr(qp, stage, S2L_att_yk_b)[h];
  const float xih = SoftplusF(StageParamPtr(qp, stage, S2L_att_yk_xi)[h]) + 0.25f;
  const float e_raw = expf(-rr[ij] / xih);
  const float env = bh * e_raw;
  bias_ab[0 * total + idx] = env * yk_ca[idx];
  bias_ab[1 * total + idx] = env * yk_cb[idx];
  bias_ab[2 * total + idx] = e_raw;
}

// =============================================================================
// 3. Damping, RMSNorm (112-ch & Even-Only 80-ch!), & Residual Helpers
// =============================================================================
__global__ void DampFwdKernel(int BN, float eta_min, float eta_max,
                              const float* __restrict__ cat_eta,
                              const float* __restrict__ x_in,
                              const float* __restrict__ u,
                              float* __restrict__ x0) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = BN * kS7Dtot;
  if (idx >= total) return;
  const int c = idx % kS7Dtot;
  const float eta = eta_min + (eta_max - eta_min) * SigmoidF(cat_eta[c]);
  x0[idx] = (1.0f - eta) * x_in[idx] + eta * u[idx];
}

__global__ void DampBwdKernel(int BN, float eta_min, float eta_max,
                              const float* __restrict__ cat_eta,
                              const float* __restrict__ x_in,
                              const float* __restrict__ u,
                              float* __restrict__ dX_inout,
                              float* __restrict__ du_acc,
                              float* __restrict__ g_cat_eta) {
  // 100% coalesced, in-place dX_inout: threadIdx.x == channel c (0..111), blockIdx.x stripes rows!
  const int c = threadIdx.x;
  if (c >= kS7Dtot) return;
  const float sig = SigmoidF(cat_eta[c]);
  const float eta = eta_min + (eta_max - eta_min) * sig;
  const float one_m = 1.0f - eta;
  float g_eta = 0.0f;
  for (int row = blockIdx.x; row < BN; row += gridDim.x) {
    const size_t pos = size_t(row) * kS7Dtot + c;
    const float g = dX_inout[pos];
    const float xv = x_in[pos], uv = u[pos];
    dX_inout[pos] = one_m * g;
    du_acc[pos] += eta * g;
    g_eta = fmaf(g, uv - xv, g_eta);
  }
  if (g_eta != 0.0f) atomicAdd(&g_cat_eta[c], g_eta * (eta_max - eta_min) * sig * (1.0f - sig));
}

// RMSNorm Forward: 1 warp per row (BN warps total!), 100% coalesced!
// M_out = 112 (rms_all) or 80 (even-only cat_g3 using FULL 112-ch RMS!)
template <int kMout>
__global__ void RmsNormFwdKernel(int BN, const float* __restrict__ x,
                                 const float* __restrict__ g,
                                 float* __restrict__ nx_out,
                                 float* __restrict__ inv_rms_out) {
  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (warp_id >= BN) return;
  const float* xr = x + size_t(warp_id) * kS7Dtot;
  float* yr = nx_out + size_t(warp_id) * kMout;

  float sq = 0.0f;
  for (int c = lane; c < kS7Dtot; c += 32) {
    const float v = xr[c];
    sq = fmaf(v, v, sq);
  }
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
  const float r = rsqrtf(sq * (1.0f / float(kS7Dtot)) + 1e-6f);
  if (lane == 0) inv_rms_out[warp_id] = r;

  for (int c = lane; c < kMout; c += 32) {
    yr[c] = xr[c] * r * g[c];
  }
}

template <int kMout>
__global__ void RmsNormBwdKernel(int BN, const float* __restrict__ x,
                                 const float* __restrict__ g,
                                 const float* __restrict__ inv_rms,
                                 const float* __restrict__ d_nx,
                                 float* __restrict__ dx_acc) {
  // 1 warp per row for exact dx_acc; block-level reduction for g_gamma
  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (warp_id >= BN) return;
  const float* xr = x + size_t(warp_id) * kS7Dtot;
  const float* dyr = d_nx + size_t(warp_id) * kMout;
  float* dxr = dx_acc + size_t(warp_id) * kS7Dtot;
  const float r = inv_rms[warp_id];

  float dot = 0.0f;
  for (int c = lane; c < kMout; c += 32) {
    dot = fmaf(dyr[c] * g[c], xr[c], dot);
  }
  for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
  const float coeff = -(r * r * r) * (1.0f / float(kS7Dtot)) * dot;

  for (int c = lane; c < kS7Dtot; c += 32) {
    float dv = coeff * xr[c];
    if (c < kMout) {
      dv = fmaf(dyr[c] * r, g[c], dv);
    }
    dxr[c] += dv;
  }
}

template <int kMout>
__global__ void RmsGammaGradKernel(int BN, const float* __restrict__ x,
                                   const float* __restrict__ inv_rms,
                                   const float* __restrict__ d_nx,
                                   float* __restrict__ g_gamma) {
  // 100% coalesced: threadIdx.x == channel c (0..kMout-1), blockIdx.x stripes rows!
  const int c = threadIdx.x;
  if (c >= kMout) return;
  float s = 0.0f;
  for (int row = blockIdx.x; row < BN; row += gridDim.x) {
    s = fmaf(d_nx[size_t(row) * kMout + c] * x[size_t(row) * kS7Dtot + c], inv_rms[row], s);
  }
  if (s != 0.0f) atomicAdd(&g_gamma[c], s);
}

// =============================================================================
// 4. Local Hex 2-Ring DW + Dirac Stencil Forward & Exact Adjoint Backward
// =============================================================================
template <typename T>
__global__ void LocalStencilFwdKernel(int stage, int B, int N,
                                      const uint8_t* __restrict__ nb_tbl,
                                      const float* __restrict__ nx,
                                      const float* __restrict__ qp,
                                      float* __restrict__ c_dw,
                                      T* __restrict__ in_pp,
                                      T* __restrict__ in_pm,
                                      T* __restrict__ in_mp,
                                      T* __restrict__ in_mm) {
  // 1 block per (b, cell), 112 threads (1 thread per channel c=0..111!) -> 100% coalesced!
  const int row = blockIdx.x;
  const int c = threadIdx.x;
  if (row >= B * N || c >= kS7Dtot) return;
  const int b = row / N;
  const int cell = row - b * N;
  const float* base_b = nx + size_t(b) * N * kS7Dtot;

  auto ld_nb = [&](int d) -> float {
    const uint8_t j = nb_tbl[d * N + cell];
    return (j < N) ? base_b[size_t(j) * kS7Dtot + c] : 0.0f;
  };
  const float ctr = base_b[size_t(cell) * kS7Dtot + c];
  const float a0 = ld_nb(0), b0 = ld_nb(6);
  const float a1 = ld_nb(1), b1 = ld_nb(7);
  const float a2 = ld_nb(2), b2 = ld_nb(8);
  const float a3 = ld_nb(3), b3 = ld_nb(9);
  const float a4 = ld_nb(4), b4 = ld_nb(10);
  const float a5 = ld_nb(5), b5 = ld_nb(11);

  const float S0 = a0 + b0, S1 = a1 + b1, S2 = a2 + b2, S3 = a3 + b3, S4 = a4 + b4, S5 = a5 + b5;
  const float D0 = a0 - b0, D1 = a1 - b1, D2 = a2 - b2, D3 = a3 - b3, D4 = a4 - b4, D5 = a5 - b5;

  const float spp0 = S0 + S1, spp1 = S2, spp2 = S3, spp3 = S4 + S5;
  const float dmp0 = D0 + D1, dmp1 = D3, dmp2 = D4 - D5;
  const float dmm0 = D0 - D1, dmm1 = D2, dmm2 = D4 + D5;

  const float* dw_p = nullptr;
  const float* dr_mp = nullptr;
  const float* dr_mm = nullptr;
  if (c < 40) {
    dw_p = StageParamPtr(qp, stage, S2L_dw_pp) + c * 5;
    dr_mp = StageParamPtr(qp, stage, S2L_dr_mp_e) + c * 3;
    dr_mm = StageParamPtr(qp, stage, S2L_dr_mm_e) + c * 3;
  } else if (c < 80) {
    const int k = c - 40;
    dw_p = StageParamPtr(qp, stage, S2L_dw_pm) + k * 5;
    dr_mp = StageParamPtr(qp, stage, S2L_dr_mp_e) + (40 + k) * 3;
    dr_mm = StageParamPtr(qp, stage, S2L_dr_mm_e) + (40 + k) * 3;
  } else if (c < 96) {
    const int k = c - 80;
    dw_p = StageParamPtr(qp, stage, S2L_dw_mp) + k * 5;
    dr_mp = StageParamPtr(qp, stage, S2L_dr_mp_o) + k * 3;
    dr_mm = StageParamPtr(qp, stage, S2L_dr_mm_o) + k * 3;
  } else {
    const int k = c - 96;
    dw_p = StageParamPtr(qp, stage, S2L_dw_mm) + k * 5;
    dr_mp = StageParamPtr(qp, stage, S2L_dr_mp_o) + (16 + k) * 3;
    dr_mm = StageParamPtr(qp, stage, S2L_dr_mm_o) + (16 + k) * 3;
  }

  const float cv = dw_p[0] * ctr + dw_p[1] * spp0 + dw_p[2] * spp1 + dw_p[3] * spp2 + dw_p[4] * spp3;
  const float g_mp = dr_mp[0] * dmp0 + dr_mp[1] * dmp1 + dr_mp[2] * dmp2;
  const float g_mm = dr_mm[0] * dmm0 + dr_mm[1] * dmm1 + dr_mm[2] * dmm2;

  c_dw[size_t(row) * kS7Dtot + c] = cv;
  const T cv_t = FromF32<T>(cv), gmp_t = FromF32<T>(g_mp), gmm_t = FromF32<T>(g_mm);
  if (c < 40) {
    in_pp[size_t(row) * kS7InPwE + c] = cv_t;
    in_mp[size_t(row) * kS7InPwO + 16 + c] = gmp_t;
    in_mm[size_t(row) * kS7InPwO + 56 + c] = gmm_t;
  } else if (c < 80) {
    const int k = c - 40;
    in_pm[size_t(row) * kS7InPwE + k] = cv_t;
    in_mm[size_t(row) * kS7InPwO + 16 + k] = gmp_t;
    in_mp[size_t(row) * kS7InPwO + 56 + k] = gmm_t;
  } else if (c < 96) {
    const int k = c - 80;
    in_mp[size_t(row) * kS7InPwO + k] = cv_t;
    in_pp[size_t(row) * kS7InPwE + 40 + k] = gmp_t;
    in_pm[size_t(row) * kS7InPwE + 56 + k] = gmm_t;
  } else {
    const int k = c - 96;
    in_mm[size_t(row) * kS7InPwO + k] = cv_t;
    in_pm[size_t(row) * kS7InPwE + 40 + k] = gmp_t;
    in_pp[size_t(row) * kS7InPwE + 56 + k] = gmm_t;
  }
}

__global__ void LocalDiagResFwdKernel(int stage, int BN, const float* __restrict__ qp,
                                      const float* __restrict__ x0,
                                      const float* __restrict__ c_dw,
                                      float* __restrict__ y_loc,
                                      float* __restrict__ x1) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = BN * kS7Dtot;
  if (idx >= total) return;
  const int c = idx % kS7Dtot;
  const float dt_c = 1.25f * SigmoidF(StageParamPtr(qp, stage, S2L_cat_dtc)[c]);
  const float s1 = dt_c * tanhf(StageParamPtr(qp, stage, S2L_ls1)[c]);
  const float yl = y_loc[idx] + StageParamPtr(qp, stage, S2L_pw_diag)[c] * c_dw[idx];
  y_loc[idx] = yl;
  x1[idx] = x0[idx] + s1 * yl;
}

__global__ void LocalDiagResBwdKernel(int stage, int BN, const float* __restrict__ qp,
                                      const float* __restrict__ c_dw,
                                      const float* __restrict__ y_loc,
                                      const float* __restrict__ dx1,
                                      float* __restrict__ dy_loc,
                                      float* __restrict__ g_pw_diag,
                                      float* __restrict__ g_ls1,
                                      float* __restrict__ g_cat_dtc) {
  // 100% coalesced: threadIdx.x == channel c (0..111), blockIdx.x stripes rows!
  const int c = threadIdx.x;
  if (c >= kS7Dtot) return;
  const float sig_dt = SigmoidF(StageParamPtr(qp, stage, S2L_cat_dtc)[c]);
  const float dt_c = 1.25f * sig_dt;
  const float th1 = tanhf(StageParamPtr(qp, stage, S2L_ls1)[c]);
  const float s1 = dt_c * th1;
  float gs1 = 0.0f, gpdiag = 0.0f;
  for (int row = blockIdx.x; row < BN; row += gridDim.x) {
    const size_t pos = size_t(row) * kS7Dtot + c;
    const float g = dx1[pos];
    gs1 = fmaf(g, y_loc[pos], gs1);
    const float dy = g * s1;
    dy_loc[pos] = dy;
    gpdiag = fmaf(dy, c_dw[pos], gpdiag);
  }
  if (gpdiag != 0.0f) atomicAdd(&g_pw_diag[c], gpdiag);
  if (gs1 != 0.0f) {
    atomicAdd(&g_ls1[c], gs1 * dt_c * (1.0f - th1 * th1));
    atomicAdd(&g_cat_dtc[c], gs1 * th1 * 1.25f * sig_dt * (1.0f - sig_dt));
  }
}

template <typename T>
__global__ void LocalAddDiagToDinKernel(int BN, const float* __restrict__ pw_diag,
                                        const float* __restrict__ dy_loc,
                                        T* __restrict__ din_pp,
                                        T* __restrict__ din_pm,
                                        T* __restrict__ din_mp,
                                        T* __restrict__ din_mm) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= BN * kS7Dtot) return;
  const int row = idx / kS7Dtot;
  const int c = idx - row * kS7Dtot;
  const float addv = dy_loc[idx] * pw_diag[c];
  if (c < 40) {
    T& dst = din_pp[size_t(row) * kS7InPwE + c];
    dst = FromF32<T>(ToF32(dst) + addv);
  } else if (c < 80) {
    T& dst = din_pm[size_t(row) * kS7InPwE + (c - 40)];
    dst = FromF32<T>(ToF32(dst) + addv);
  } else if (c < 96) {
    T& dst = din_mp[size_t(row) * kS7InPwO + (c - 80)];
    dst = FromF32<T>(ToF32(dst) + addv);
  } else {
    T& dst = din_mm[size_t(row) * kS7InPwO + (c - 96)];
    dst = FromF32<T>(ToF32(dst) + addv);
  }
}

template <typename T>
__global__ void LocalStencilBwdKernel(int stage, int B, int N,
                                      const uint8_t* __restrict__ nb_tbl,
                                      const float* __restrict__ nx,
                                      const float* __restrict__ qp,
                                      const T* __restrict__ din_pp,
                                      const T* __restrict__ din_pm,
                                      const T* __restrict__ din_mp,
                                      const T* __restrict__ din_mm,
                                      float* __restrict__ d_nx,
                                      float* __restrict__ grads) {
  // 100% COALESCED: threadIdx.x == channel c (0..111), blockIdx.x stripes rows (b, cell)!
  // T = __nv_bfloat16 in BF16 training (37.5% less neighbor memory traffic!), float in FP32!
  const int c = threadIdx.x;
  if (c >= kS7Dtot) return;

  const float* dw_p = nullptr;
  const float* dr_mp = nullptr;
  const float* dr_mm = nullptr;
  float* g_dw = nullptr;
  float* g_drmp = nullptr;
  float* g_drmm = nullptr;

  const T* arr_dc = nullptr; int s_dc = 0, col_dc = 0;
  const T* arr_mp = nullptr; int s_mp = 0, col_mp = 0;
  const T* arr_mm = nullptr; int s_mm = 0, col_mm = 0;

  if (c < 40) {
    dw_p = StageParamPtr(qp, stage, S2L_dw_pp) + c * 5; g_dw = StageParamPtr(grads, stage, S2L_dw_pp) + c * 5;
    dr_mp = StageParamPtr(qp, stage, S2L_dr_mp_e) + c * 3; g_drmp = StageParamPtr(grads, stage, S2L_dr_mp_e) + c * 3;
    dr_mm = StageParamPtr(qp, stage, S2L_dr_mm_e) + c * 3; g_drmm = StageParamPtr(grads, stage, S2L_dr_mm_e) + c * 3;
    arr_dc = din_pp; s_dc = kS7InPwE; col_dc = c;
    arr_mp = din_mp; s_mp = kS7InPwO; col_mp = 16 + c;
    arr_mm = din_mm; s_mm = kS7InPwO; col_mm = 56 + c;
  } else if (c < 80) {
    const int k = c - 40;
    dw_p = StageParamPtr(qp, stage, S2L_dw_pm) + k * 5; g_dw = StageParamPtr(grads, stage, S2L_dw_pm) + k * 5;
    dr_mp = StageParamPtr(qp, stage, S2L_dr_mp_e) + (40 + k) * 3; g_drmp = StageParamPtr(grads, stage, S2L_dr_mp_e) + (40 + k) * 3;
    dr_mm = StageParamPtr(qp, stage, S2L_dr_mm_e) + (40 + k) * 3; g_drmm = StageParamPtr(grads, stage, S2L_dr_mm_e) + (40 + k) * 3;
    arr_dc = din_pm; s_dc = kS7InPwE; col_dc = k;
    arr_mp = din_mm; s_mp = kS7InPwO; col_mp = 16 + k;
    arr_mm = din_mp; s_mm = kS7InPwO; col_mm = 56 + k;
  } else if (c < 96) {
    const int k = c - 80;
    dw_p = StageParamPtr(qp, stage, S2L_dw_mp) + k * 5; g_dw = StageParamPtr(grads, stage, S2L_dw_mp) + k * 5;
    dr_mp = StageParamPtr(qp, stage, S2L_dr_mp_o) + k * 3; g_drmp = StageParamPtr(grads, stage, S2L_dr_mp_o) + k * 3;
    dr_mm = StageParamPtr(qp, stage, S2L_dr_mm_o) + k * 3; g_drmm = StageParamPtr(grads, stage, S2L_dr_mm_o) + k * 3;
    arr_dc = din_mp; s_dc = kS7InPwO; col_dc = k;
    arr_mp = din_pp; s_mp = kS7InPwE; col_mp = 40 + k;
    arr_mm = din_pm; s_mm = kS7InPwE; col_mm = 56 + k;
  } else {
    const int k = c - 96;
    dw_p = StageParamPtr(qp, stage, S2L_dw_mm) + k * 5; g_dw = StageParamPtr(grads, stage, S2L_dw_mm) + k * 5;
    dr_mp = StageParamPtr(qp, stage, S2L_dr_mp_o) + (16 + k) * 3; g_drmp = StageParamPtr(grads, stage, S2L_dr_mp_o) + (16 + k) * 3;
    dr_mm = StageParamPtr(qp, stage, S2L_dr_mm_o) + (16 + k) * 3; g_drmm = StageParamPtr(grads, stage, S2L_dr_mm_o) + (16 + k) * 3;
    arr_dc = din_mm; s_dc = kS7InPwO; col_dc = k;
    arr_mp = din_pm; s_mp = kS7InPwE; col_mp = 40 + k;
    arr_mm = din_pp; s_mm = kS7InPwE; col_mm = 56 + k;
  }

  float dw[5], dmp_w[3], dmm_w[3];
#pragma unroll
  for (int i = 0; i < 5; ++i) dw[i] = dw_p[i];
#pragma unroll
  for (int i = 0; i < 3; ++i) { dmp_w[i] = dr_mp[i]; dmm_w[i] = dr_mm[i]; }

  float acc_dw[5] = {}, acc_mp[3] = {}, acc_mm[3] = {};
  const int BN = B * N;

  for (int row = blockIdx.x; row < BN; row += gridDim.x) {
    const int b = row / N;
    const int cell = row - b * N;
    const size_t b_off = size_t(b) * N;

    const uint8_t n0 = nb_tbl[0 * N + cell], m0 = nb_tbl[6 * N + cell];
    const uint8_t n1 = nb_tbl[1 * N + cell], m1 = nb_tbl[7 * N + cell];
    const uint8_t n2 = nb_tbl[2 * N + cell], m2 = nb_tbl[8 * N + cell];
    const uint8_t n3 = nb_tbl[3 * N + cell], m3 = nb_tbl[9 * N + cell];
    const uint8_t n4 = nb_tbl[4 * N + cell], m4 = nb_tbl[10 * N + cell];
    const uint8_t n5 = nb_tbl[5 * N + cell], m5 = nb_tbl[11 * N + cell];

    auto ld_nx = [&](uint8_t j) -> float { return (j < N) ? nx[(b_off + j) * kS7Dtot + c] : 0.0f; };
    auto ld_dc = [&](uint8_t j) -> float { return (j < N) ? ToF32(arr_dc[(b_off + j) * s_dc + col_dc]) : 0.0f; };
    auto ld_mp = [&](uint8_t j) -> float { return (j < N) ? ToF32(arr_mp[(b_off + j) * s_mp + col_mp]) : 0.0f; };
    auto ld_mm = [&](uint8_t j) -> float { return (j < N) ? ToF32(arr_mm[(b_off + j) * s_mm + col_mm]) : 0.0f; };

    const float xn0 = ld_nx(n0), xm0 = ld_nx(m0);
    const float xn1 = ld_nx(n1), xm1 = ld_nx(m1);
    const float xn2 = ld_nx(n2), xm2 = ld_nx(m2);
    const float xn3 = ld_nx(n3), xm3 = ld_nx(m3);
    const float xn4 = ld_nx(n4), xm4 = ld_nx(m4);
    const float xn5 = ld_nx(n5), xm5 = ld_nx(m5);

    const float S0 = xn0 + xm0, S1 = xn1 + xm1, S2 = xn2 + xm2, S3 = xn3 + xm3, S4 = xn4 + xm4, S5 = xn5 + xm5;
    const float D0 = xn0 - xm0, D1 = xn1 - xm1, D2 = xn2 - xm2, D3 = xn3 - xm3, D4 = xn4 - xm4, D5 = xn5 - xm5;

    const float dc = ToF32(arr_dc[size_t(row) * s_dc + col_dc]);
    const float dmp = ToF32(arr_mp[size_t(row) * s_mp + col_mp]);
    const float dmm = ToF32(arr_mm[size_t(row) * s_mm + col_mm]);

    acc_dw[0] = fmaf(dc, nx[size_t(row) * kS7Dtot + c], acc_dw[0]);
    acc_dw[1] = fmaf(dc, S0 + S1, acc_dw[1]);
    acc_dw[2] = fmaf(dc, S2, acc_dw[2]);
    acc_dw[3] = fmaf(dc, S3, acc_dw[3]);
    acc_dw[4] = fmaf(dc, S4 + S5, acc_dw[4]);

    acc_mp[0] = fmaf(dmp, D0 + D1, acc_mp[0]);
    acc_mp[1] = fmaf(dmp, D3, acc_mp[1]);
    acc_mp[2] = fmaf(dmp, D4 - D5, acc_mp[2]);

    acc_mm[0] = fmaf(dmm, D0 - D1, acc_mm[0]);
    acc_mm[1] = fmaf(dmm, D2, acc_mm[1]);
    acc_mm[2] = fmaf(dmm, D4 + D5, acc_mm[2]);

    const float gS0 = ld_dc(n0) + ld_dc(m0), gS1 = ld_dc(n1) + ld_dc(m1);
    const float gS2 = ld_dc(n2) + ld_dc(m2), gS3 = ld_dc(n3) + ld_dc(m3);
    const float gS4 = ld_dc(n4) + ld_dc(m4), gS5 = ld_dc(n5) + ld_dc(m5);

    const float mpD0 = ld_mp(m0) - ld_mp(n0), mpD1 = ld_mp(m1) - ld_mp(n1);
    const float mpD3 = ld_mp(m3) - ld_mp(n3);
    const float mpD4 = ld_mp(m4) - ld_mp(n4), mpD5 = ld_mp(m5) - ld_mp(n5);

    const float mmD0 = ld_mm(m0) - ld_mm(n0), mmD1 = ld_mm(m1) - ld_mm(n1);
    const float mmD2 = ld_mm(m2) - ld_mm(n2);
    const float mmD4 = ld_mm(m4) - ld_mm(n4), mmD5 = ld_mm(m5) - ld_mm(n5);

    float gnx = dw[0] * dc + dw[1] * (gS0 + gS1) + dw[2] * gS2 + dw[3] * gS3 + dw[4] * (gS4 + gS5);
    gnx += dmp_w[0] * (mpD0 + mpD1) + dmp_w[1] * mpD3 + dmp_w[2] * (mpD4 - mpD5);
    gnx += dmm_w[0] * (mmD0 - mmD1) + dmm_w[1] * mmD2 + dmm_w[2] * (mmD4 + mmD5);
    d_nx[size_t(row) * kS7Dtot + c] = gnx;
  }

#pragma unroll
  for (int i = 0; i < 5; ++i) if (acc_dw[i] != 0.0f) atomicAdd(&g_dw[i], acc_dw[i]);
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    if (acc_mp[i] != 0.0f) atomicAdd(&g_drmp[i], acc_mp[i]);
    if (acc_mm[i] != 0.0f) atomicAdd(&g_drmm[i], acc_mm[i]);
  }
}

// =============================================================================
// 5. SMEM-Resident FlashYukawa-2 Attention Forward & Backward (0 N*N VRAM!)
//    Hp=2, dh=4, dve=16, dvo=0 -> 1 CTA per (b, h), 128 threads (1/cell!)
// =============================================================================
__global__ void FlashYukawaFwdKernel(int B, int N,
                                     const float* __restrict__ qkv_p,
                                     const float* __restrict__ qkv_m,
                                     const float* __restrict__ bias_ab,
                                     float* __restrict__ o_sum,
                                     float* __restrict__ o_dif,
                                     float* __restrict__ lse_ab) {
  const int bh = blockIdx.x;
  const int b = bh / kS7Hp;
  const int h = bh - b * kS7Hp;
  const int i = threadIdx.x;
  const bool active = (i < N);
  const float isd = 0.5f;  // 1 / sqrt(dh=4)

  // Odd strides (5, 17) -> ZERO SMEM bank conflicts across all 32 lanes!
  __shared__ float Qa[128][5], Qb[128][5];
  __shared__ float Ka[128][5], Kb[128][5];
  __shared__ float Va[128][17], Vb[128][17];

  if (active) {
    const float* qp = qkv_p + (size_t(b) * N + i) * 48;
    const float* qm = qkv_m + (size_t(b) * N + i) * 48;
    for (int d = 0; d < 4; ++d) {
      const float p_q = qp[h * 4 + d], m_q = qm[h * 4 + d];
      const float p_k = qp[8 + h * 4 + d], m_k = qm[8 + h * 4 + d];
      Qa[i][d] = p_q + m_q; Qb[i][d] = p_q - m_q;
      Ka[i][d] = p_k + m_k; Kb[i][d] = p_k - m_k;
    }
    for (int d = 0; d < 16; ++d) {
      const float p_v = qp[16 + h * 16 + d], m_v = qm[16 + h * 16 + d];
      Va[i][d] = p_v + m_v; Vb[i][d] = p_v - m_v;
    }
  }
  __syncthreads();
  if (!active) return;

  const int total_b = kS7Hp * N * N;
  // Exploit exact symmetry bias_ab[h, i, j] == bias_ab[h, j, i]:
  // thread i reads ba_h[j * N + i] -> 100% COALESCED across warp (32x less L1/L2 traffic!)
  const float* ba_h = bias_ab + (0 * total_b + h * N * N);
  const float* bb_h = bias_ab + (1 * total_b + h * N * N);

  float qai[4], qbi[4];
#pragma unroll
  for (int d = 0; d < 4; ++d) { qai[d] = Qa[i][d] * isd; qbi[d] = Qb[i][d] * isd; }

  // Pass 1: exact max
  float mxa = -1e30f, mxb = -1e30f;
  for (int j = 0; j < N; ++j) {
    const float sa = qai[0] * Ka[j][0] + qai[1] * Ka[j][1] + qai[2] * Ka[j][2] + qai[3] * Ka[j][3] + __ldg(&ba_h[j * N + i]);
    const float sb = qbi[0] * Kb[j][0] + qbi[1] * Kb[j][1] + qbi[2] * Kb[j][2] + qbi[3] * Kb[j][3] + __ldg(&bb_h[j * N + i]);
    mxa = fmaxf(mxa, sa);
    mxb = fmaxf(mxb, sb);
  }

  // Pass 2: exact IEEE expf + weighted sum
  float suma = 0.0f, sumb = 0.0f;
  float oa[16] = {}, ob[16] = {};
  for (int j = 0; j < N; ++j) {
    const float sa = qai[0] * Ka[j][0] + qai[1] * Ka[j][1] + qai[2] * Ka[j][2] + qai[3] * Ka[j][3] + __ldg(&ba_h[j * N + i]);
    const float sb = qbi[0] * Kb[j][0] + qbi[1] * Kb[j][1] + qbi[2] * Kb[j][2] + qbi[3] * Kb[j][3] + __ldg(&bb_h[j * N + i]);
    const float wa = expf(sa - mxa);
    const float wb = expf(sb - mxb);
    suma += wa;
    sumb += wb;
#pragma unroll
    for (int d = 0; d < 16; ++d) {
      oa[d] = fmaf(wa, Va[j][d], oa[d]);
      ob[d] = fmaf(wb, Vb[j][d], ob[d]);
    }
  }
  const float inva = 1.0f / suma, invb = 1.0f / sumb;
  float* os = o_sum + (size_t(b) * N + i) * 32 + h * 16;
  float* od = o_dif + (size_t(b) * N + i) * 32 + h * 16;
#pragma unroll
  for (int d = 0; d < 16; ++d) {
    const float va = oa[d] * inva, vb = ob[d] * invb;
    os[d] = va + vb;
    od[d] = va - vb;
  }
  const int lse_stride = B * kS7Hp * N;
  lse_ab[0 * lse_stride + bh * N + i] = mxa + logf(suma);
  lse_ab[1 * lse_stride + bh * N + i] = mxb + logf(sumb);
}

__global__ void FlashYukawaBwdKernel(int stage, int B, int N,
                                     const float* __restrict__ qp,
                                     const float* __restrict__ rr,
                                     const float* __restrict__ yk_ca,
                                     const float* __restrict__ yk_cb,
                                     const float* __restrict__ bias_ab,
                                     const float* __restrict__ qkv_p,
                                     const float* __restrict__ qkv_m,
                                     const float* __restrict__ o_sum,
                                     const float* __restrict__ o_dif,
                                     const float* __restrict__ lse_ab,
                                     const float* __restrict__ d_o_sum,
                                     const float* __restrict__ d_o_dif,
                                     float* __restrict__ d_qkv_p,
                                     float* __restrict__ d_qkv_m,
                                     float* __restrict__ g_yk_b,
                                     float* __restrict__ g_yk_xi) {
  // 1 CTA per (b, h), 128 threads -> 0 atomics for dQ/dK/dV, exact Yukawa grads!
  const int bh = blockIdx.x;
  const int b = bh / kS7Hp;
  const int h = bh - b * kS7Hp;
  const int t = threadIdx.x;
  const bool active = (t < N);
  const float isd = 0.5f;

  // Odd strides (5, 17) eliminate ALL 16-way & 4-way SMEM bank conflicts (46.0 KiB < 48 KiB -> 2 CTAs/SM!)
  __shared__ float Qa[128][5], Qb[128][5];
  __shared__ float Ka[128][5], Kb[128][5];
  __shared__ float Va[128][17], Vb[128][17];
  __shared__ float dOa[128][17], dOb[128][17];
  __shared__ float Da[128], Db[128];
  __shared__ float Lsea[128], Lseb[128];
  __shared__ float red_b_w[4], red_xi_w[4];

  const int lse_stride = B * kS7Hp * N;
  if (active) {
    const float* qpp = qkv_p + (size_t(b) * N + t) * 48;
    const float* qmp = qkv_m + (size_t(b) * N + t) * 48;
    const float* os = o_sum + (size_t(b) * N + t) * 32 + h * 16;
    const float* od = o_dif + (size_t(b) * N + t) * 32 + h * 16;
    const float* dos = d_o_sum + (size_t(b) * N + t) * 32 + h * 16;
    const float* dod = d_o_dif + (size_t(b) * N + t) * 32 + h * 16;

    for (int d = 0; d < 4; ++d) {
      const float p_q = qpp[h * 4 + d], m_q = qmp[h * 4 + d];
      const float p_k = qpp[8 + h * 4 + d], m_k = qmp[8 + h * 4 + d];
      Qa[t][d] = p_q + m_q; Qb[t][d] = p_q - m_q;
      Ka[t][d] = p_k + m_k; Kb[t][d] = p_k - m_k;
    }
    float da_dot = 0.0f, db_dot = 0.0f;
    for (int d = 0; d < 16; ++d) {
      const float p_v = qpp[16 + h * 16 + d], m_v = qmp[16 + h * 16 + d];
      Va[t][d] = p_v + m_v; Vb[t][d] = p_v - m_v;
      const float doa = dos[d] + dod[d], dob = dos[d] - dod[d];
      const float oa = 0.5f * (os[d] + od[d]), ob = 0.5f * (os[d] - od[d]);
      dOa[t][d] = doa; dOb[t][d] = dob;
      da_dot = fmaf(doa, oa, da_dot);
      db_dot = fmaf(dob, ob, db_dot);
    }
    Da[t] = da_dot;
    Db[t] = db_dot;
    Lsea[t] = lse_ab[0 * lse_stride + bh * N + t];
    Lseb[t] = lse_ab[1 * lse_stride + bh * N + t];
  }
  __syncthreads();

  const int total_b = kS7Hp * N * N;
  const float yk_bh = StageParamPtr(qp, stage, S2L_att_yk_b)[h];
  const float raw_xi = StageParamPtr(qp, stage, S2L_att_yk_xi)[h];
  const float xih = SoftplusF(raw_xi) + 0.25f;
  const float inv_xi = 1.0f / xih;
  const float dxi_draw = SigmoidF(raw_xi);

  float dqa[4] = {}, dqb[4] = {};
  float dka[4] = {}, dkb[4] = {};
  float dva[16] = {}, dvb[16] = {};
  float gb_loc = 0.0f, gxi_loc = 0.0f;

  if (active) {
    // 100% COALESCED via exact symmetry M[i, j] == M[j, i] across ba, bb, env, rr, ca, cb!
    // Adjacent threads t and t+1 read consecutive addresses [j*N + t] and [j*N + t + 1] (32x less L1/L2 traffic!)
    const int i = t;
    const float* ba_h = bias_ab + (0 * total_b + h * N * N);
    const float* bb_h = bias_ab + (1 * total_b + h * N * N);
    const float* env_h = bias_ab + (2 * total_b + h * N * N);
    const float* ca_h = yk_ca + h * N * N;
    const float* cb_h = yk_cb + h * N * N;
    const float lsea = Lsea[i], lseb = Lseb[i];
    const float dai = Da[i], dbi = Db[i];
    const float yk_xi_coeff = yk_bh * inv_xi * inv_xi;

    const float qai0 = Qa[i][0] * isd, qai1 = Qa[i][1] * isd, qai2 = Qa[i][2] * isd, qai3 = Qa[i][3] * isd;
    const float qbi0 = Qb[i][0] * isd, qbi1 = Qb[i][1] * isd, qbi2 = Qb[i][2] * isd, qbi3 = Qb[i][3] * isd;

    for (int j = 0; j < N; ++j) {
      const int idx_ji = j * N + i;
      const float sa = qai0 * Ka[j][0] + qai1 * Ka[j][1] + qai2 * Ka[j][2] + qai3 * Ka[j][3] + __ldg(&ba_h[idx_ji]);
      const float sb = qbi0 * Kb[j][0] + qbi1 * Kb[j][1] + qbi2 * Kb[j][2] + qbi3 * Kb[j][3] + __ldg(&bb_h[idx_ji]);
      const float pa = expf(sa - lsea);
      const float pb = expf(sb - lseb);
      float dpa = 0.0f, dpb = 0.0f;
#pragma unroll
      for (int d = 0; d < 16; ++d) {
        dpa = fmaf(dOa[i][d], Va[j][d], dpa);
        dpb = fmaf(dOb[i][d], Vb[j][d], dpb);
      }
      const float dsa = pa * (dpa - dai);
      const float dsb = pb * (dpb - dbi);
      const float dsa_s = dsa * isd, dsb_s = dsb * isd;
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        dqa[d] = fmaf(dsa_s, Ka[j][d], dqa[d]);
        dqb[d] = fmaf(dsb_s, Kb[j][d], dqb[d]);
      }
      const float env = __ldg(&env_h[idx_ji]);
      const float comb = dsa * __ldg(&ca_h[idx_ji]) + dsb * __ldg(&cb_h[idx_ji]);
      gb_loc = fmaf(env, comb, gb_loc);
      gxi_loc = fmaf(yk_xi_coeff * env * __ldg(&rr[idx_ji]), comb, gxi_loc);
    }

    // Pass 2: thread t == key/value index j -> reads ba_h[i2 * N + j] (100% COALESCED!)
    const int j = t;
    const float kaj0 = Ka[j][0] * isd, kaj1 = Ka[j][1] * isd, kaj2 = Ka[j][2] * isd, kaj3 = Ka[j][3] * isd;
    const float kbj0 = Kb[j][0] * isd, kbj1 = Kb[j][1] * isd, kbj2 = Kb[j][2] * isd, kbj3 = Kb[j][3] * isd;
    for (int i2 = 0; i2 < N; ++i2) {
      const int idx_i2j = i2 * N + j;
      const float sa = Qa[i2][0] * kaj0 + Qa[i2][1] * kaj1 + Qa[i2][2] * kaj2 + Qa[i2][3] * kaj3 + __ldg(&ba_h[idx_i2j]);
      const float sb = Qb[i2][0] * kbj0 + Qb[i2][1] * kbj1 + Qb[i2][2] * kbj2 + Qb[i2][3] * kbj3 + __ldg(&bb_h[idx_i2j]);
      const float pa = expf(sa - Lsea[i2]);
      const float pb = expf(sb - Lseb[i2]);
      float dpa = 0.0f, dpb = 0.0f;
#pragma unroll
      for (int d = 0; d < 16; ++d) {
        const float doa = dOa[i2][d], dob = dOb[i2][d];
        dva[d] = fmaf(pa, doa, dva[d]);
        dvb[d] = fmaf(pb, dob, dvb[d]);
        dpa = fmaf(doa, Va[j][d], dpa);
        dpb = fmaf(dob, Vb[j][d], dpb);
      }
      const float dsa_s = pa * (dpa - Da[i2]) * isd;
      const float dsb_s = pb * (dpb - Db[i2]) * isd;
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        dka[d] = fmaf(dsa_s, Qa[i2][d], dka[d]);
        dkb[d] = fmaf(dsb_s, Qb[i2][d], dkb[d]);
      }
    }

    // Write d_qkv_p / d_qkv_m: qa = qp + qm, qb = qp - qm => dqp = dqa + dqb, dqm = dqa - dqb
    float* dqpp = d_qkv_p + (size_t(b) * N + t) * 48;
    float* dqmp = d_qkv_m + (size_t(b) * N + t) * 48;
#pragma unroll
    for (int d = 0; d < 4; ++d) {
      dqpp[h * 4 + d] = dqa[d] + dqb[d];
      dqmp[h * 4 + d] = dqa[d] - dqb[d];
      dqpp[8 + h * 4 + d] = dka[d] + dkb[d];
      dqmp[8 + h * 4 + d] = dka[d] - dkb[d];
    }
#pragma unroll
    for (int d = 0; d < 16; ++d) {
      dqpp[16 + h * 16 + d] = dva[d] + dvb[d];
      dqmp[16 + h * 16 + d] = dva[d] - dvb[d];
    }
  }
  // Warp-shuffle + 4-float SMEM reduce (eliminates 121-way SMEM atomicAdd contention!)
  for (int off = 16; off > 0; off >>= 1) {
    gb_loc += __shfl_down_sync(0xFFFFFFFFu, gb_loc, off);
    gxi_loc += __shfl_down_sync(0xFFFFFFFFu, gxi_loc, off);
  }
  if ((t & 31) == 0) {
    red_b_w[t >> 5] = gb_loc;
    red_xi_w[t >> 5] = gxi_loc;
  }
  __syncthreads();
  if (t == 0) {
    const float tb = red_b_w[0] + red_b_w[1] + red_b_w[2] + red_b_w[3];
    const float txi = red_xi_w[0] + red_xi_w[1] + red_xi_w[2] + red_xi_w[3];
    atomicAdd(&g_yk_b[h], tb);
    atomicAdd(&g_yk_xi[h], txi * dxi_draw);
  }
}

__global__ void AttResFwdKernel(int stage, int B, int N, const float* __restrict__ qp,
                                const float* __restrict__ att_mask,
                                const float* __restrict__ x1,
                                const float* __restrict__ y_att,
                                float* __restrict__ x2) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = B * N * kS7Dtot;
  if (idx >= total) return;
  const int row = idx / kS7Dtot;
  const int c = idx - row * kS7Dtot;
  float v = x1[idx];
  if (c < kS7De) {
    const int b = row / N;
    const float dt_c = 1.25f * SigmoidF(StageParamPtr(qp, stage, S2L_cat_dtc)[c]);
    const float s3 = dt_c * tanhf(StageParamPtr(qp, stage, S2L_ls3)[c]);
    const float m = att_mask ? att_mask[b] : 1.0f;
    v = fmaf(s3 * m, y_att[size_t(row) * kS7De + c], v);
  }
  x2[idx] = v;
}

__global__ void AttResBwdKernel(int stage, int B, int N, const float* __restrict__ qp,
                                const float* __restrict__ att_mask,
                                const float* __restrict__ y_att,
                                const float* __restrict__ dx2,
                                float* __restrict__ dy_att,
                                float* __restrict__ g_ls3,
                                float* __restrict__ g_cat_dtc) {
  // 100% coalesced: threadIdx.x == even channel c (0..79), blockIdx.x stripes rows!
  const int c = threadIdx.x;
  if (c >= kS7De) return;
  const int BN = B * N;
  const float sig_dt = SigmoidF(StageParamPtr(qp, stage, S2L_cat_dtc)[c]);
  const float dt_c = 1.25f * sig_dt;
  const float th3 = tanhf(StageParamPtr(qp, stage, S2L_ls3)[c]);
  const float s3 = dt_c * th3;
  float gs3 = 0.0f;
  for (int row = blockIdx.x; row < BN; row += gridDim.x) {
    const int b = row / N;
    const float m = att_mask ? att_mask[b] : 1.0f;
    const float g = dx2[size_t(row) * kS7Dtot + c];
    const float ya = y_att[size_t(row) * kS7De + c] * m;
    gs3 = fmaf(g, ya, gs3);
    dy_att[size_t(row) * kS7De + c] = g * s3 * m;
  }
  if (gs3 != 0.0f) {
    atomicAdd(&g_ls3[c], gs3 * dt_c * (1.0f - th3 * th3));
    atomicAdd(&g_cat_dtc[c], gs3 * th3 * 1.25f * sig_dt * (1.0f - sig_dt));
  }
}

// =============================================================================
// 6. GlobalPool-SE (C_pp=152, se_r=32, se_pm_r=16, pr=32) Forward & Backward
// =============================================================================
__global__ void SePoolFwdKernel(int B, int N, const float* __restrict__ nx2,
                                float* __restrict__ ctx_pp, float* __restrict__ ctx_pm) {
  // 1 CTA per board, 112 threads (1 per channel!)
  const int b = blockIdx.x;
  const int c = threadIdx.x;
  if (b >= B || c >= kS7Dtot) return;
  const float invN = 1.0f / float(N);
  float sm = 0.0f, sq = 0.0f;
  for (int i = 0; i < N; ++i) {
    const float v = nx2[(size_t(b) * N + i) * kS7Dtot + c];
    sm += v;
    sq = fmaf(v, v, sq);
  }
  const float mean = sm * invN;
  const float rms = sqrtf(sq * invN + 1e-6f);
  float* cpp = ctx_pp + size_t(b) * kS7Cpp;
  if (c < 40) {
    cpp[c] = mean;
    cpp[40 + c] = rms;
  } else if (c < 80) {
    const int k = c - 40;
    ctx_pm[size_t(b) * 40 + k] = mean;
    cpp[80 + k] = rms;
  } else if (c < 96) {
    cpp[120 + (c - 80)] = rms;
  } else {
    cpp[136 + (c - 96)] = rms;
  }
}

__global__ void SeAddBiasFwdKernel(int B,
                                   const float* __restrict__ se_bpp,
                                   float* __restrict__ se_pp) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < B * kS7Cpp) {
    const int c = idx % kS7Cpp;
    se_pp[idx] += se_bpp[c];
  }
}

__global__ void SeApplyScaleFwdKernel(int B, int N,
                                      const float* __restrict__ se_pp,
                                      const float* __restrict__ se_pm,
                                      const float* __restrict__ nx2,
                                      float* __restrict__ x_se) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = B * N * kS7Dtot;
  if (idx >= total) return;
  const int row = idx / kS7Dtot;
  const int c = idx - row * kS7Dtot;
  const int b = row / N;
  const float* spp = se_pp + size_t(b) * kS7Cpp;
  const float* spm = se_pm + size_t(b) * 40;
  const float v = nx2[idx];
  float out;
  if (c < 40) out = v * (1.0f + spp[c]) + spp[80 + c];
  else if (c < 80) out = v * (1.0f + spp[c]) + spm[c - 40];
  else out = v * (1.0f + spp[40 + c]);  // c=80..95 -> 120..135; c=96..111 -> 136..151
  x_se[idx] = out;
}

__global__ void SeApplyScaleBwdKernel(int B, int N,
                                      const float* __restrict__ se_pp,
                                      const float* __restrict__ nx2,
                                      const float* __restrict__ d_x_se,
                                      float* __restrict__ d_se_pp,
                                      float* __restrict__ d_se_pm,
                                      float* __restrict__ d_nx2) {
  // 1 CTA per board, 112 threads -> zero contention!
  const int b = blockIdx.x;
  const int c = threadIdx.x;
  if (b >= B || c >= kS7Dtot) return;
  const float* spp = se_pp + size_t(b) * kS7Cpp;
  float* dspp = d_se_pp + size_t(b) * kS7Cpp;
  float* dspm = d_se_pm + size_t(b) * 40;

  const float scale = (c < 80) ? (1.0f + spp[c]) : (1.0f + spp[40 + c]);
  float gs = 0.0f, gb = 0.0f;
  for (int i = 0; i < N; ++i) {
    const size_t pos = (size_t(b) * N + i) * kS7Dtot + c;
    const float g = d_x_se[pos];
    d_nx2[pos] = g * scale;
    gs = fmaf(g, nx2[pos], gs);
    gb += g;
  }
  if (c < 40) {
    dspp[c] = gs;
    dspp[80 + c] = gb;
  } else if (c < 80) {
    dspp[c] = gs;
    dspm[c - 40] = gb;
  } else {
    dspp[40 + c] = gs;
  }
}

__global__ void SeBiasGradKernel(int B, const float* __restrict__ d_se_pp, float* __restrict__ g_se_bpp) {
  const int c = blockIdx.x;
  const int tid = threadIdx.x;
  float s = 0.0f;
  for (int b = tid; b < B; b += blockDim.x) s += d_se_pp[size_t(b) * kS7Cpp + c];
  for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, off);
  __shared__ float sm[8];
  if ((tid & 31) == 0) sm[tid >> 5] = s;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.0f;
    for (int w = 0; w < (blockDim.x >> 5); ++w) tot += sm[w];
    atomicAdd(&g_se_bpp[c], tot);
  }
}

__global__ void SePoolBwdKernel(int B, int N,
                                const float* __restrict__ nx2,
                                const float* __restrict__ ctx_pp,
                                const float* __restrict__ d_ctx_pp,
                                const float* __restrict__ d_ctx_pm,
                                float* __restrict__ d_nx2_acc) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = B * N * kS7Dtot;
  if (idx >= total) return;
  const int row = idx / kS7Dtot;
  const int c = idx - row * kS7Dtot;
  const int b = row / N;
  const float invN = 1.0f / float(N);
  const float v = nx2[idx];
  const float* cpp = ctx_pp + size_t(b) * kS7Cpp;
  const float* dcpp = d_ctx_pp + size_t(b) * kS7Cpp;
  const float* dcpm = d_ctx_pm + size_t(b) * 40;

  float addv = 0.0f;
  if (c < 40) {
    addv = dcpp[c] * invN + dcpp[40 + c] * v * invN / cpp[40 + c];
  } else if (c < 80) {
    const int k = c - 40;
    addv = dcpm[k] * invN + dcpp[80 + k] * v * invN / cpp[80 + k];
  } else {
    addv = dcpp[40 + c] * v * invN / cpp[40 + c];
  }
  d_nx2_acc[idx] += addv;
}

// =============================================================================
// 7. Full Cubic Router (c1+c2) + Exact Variational Pseudo-Huber -grad Phi_4^Huber
//    + Odd*Odd Chiral Flux Fused Pointwise Forward & Backward (Exact FP32!)
// =============================================================================
template <typename T>
__global__ void MlpPointwiseFwdKernel(int stage, int BN, float huber_a,
                                      const float* __restrict__ qp,
                                      const T* __restrict__ e_in_p,
                                      const T* __restrict__ e_in_m,
                                      const T* __restrict__ o_in_p,
                                      const T* __restrict__ o_in_m,
                                      T* __restrict__ e_out_p,
                                      T* __restrict__ e_out_m,
                                      T* __restrict__ o_out_p,
                                      T* __restrict__ o_out_m) {
  // 1 block per site row, 256 threads: exact FP32 compute, T (FP32 or BF16) storage!
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  if (row >= BN) return;

  const T* eip = e_in_p + size_t(row) * 368;
  const T* eim = e_in_m + size_t(row) * 368;
  const T* oip = o_in_p + size_t(row) * 112;
  const T* oim = o_in_m + size_t(row) * 112;
  T* eop = e_out_p + size_t(row) * 560;
  T* eom = e_out_m + size_t(row) * 560;
  T* oop = o_out_p + size_t(row) * 96;
  T* oom = o_out_m + size_t(row) * 96;

  if (tid < kS7Me) {
    const int m = tid;
    const float gp = ToF32(eip[m]), gm = ToF32(eim[m]);
    const float up = ToF32(eip[160 + m]), um = ToF32(eim[160 + m]);
    const float ga = gp + gm, gb = gp - gm;
    const float ua = up + um, ub = up - um;
    const float c1 = StageParamPtr(qp, stage, S2L_cb_ce)[2 * m + 0];
    const float c2 = StageParamPtr(qp, stage, S2L_cb_ce)[2 * m + 1];
    const float ga2 = ga * ga, gb2 = gb * gb;
    const float ua2 = ua * ua, ub2 = ub * ub;
    const float ha = (c1 * ga + c2 * ga2) * ua;
    const float hb = (c1 * gb + c2 * gb2) * ub;

    const float kap = SoftplusF(StageParamPtr(qp, stage, S2L_cb_kap_e)[m]);
    const float ak = huber_a * kap;
    const float wea = (ak > 0.0f) ? rsqrtf(fmaf(ak, ga2 * ua2, 1.0f)) : 1.0f;
    const float web = (ak > 0.0f) ? rsqrtf(fmaf(ak, gb2 * ub2, 1.0f)) : 1.0f;
    const float mke4 = -0.25f * kap;
    const float eua = (wea * ga2) * ua, eub = (web * gb2) * ub;
    const float ega = (wea * ua2) * ga, egb = (web * ub2) * gb;

    eop[m] = FromF32<T>(ha + hb);
    eom[m] = FromF32<T>(ha - hb);
    eop[160 + m] = FromF32<T>(mke4 * (eua + eub));
    eom[160 + m] = FromF32<T>(mke4 * (eua - eub));
    eop[320 + m] = FromF32<T>(mke4 * (ega + egb));
    eom[320 + m] = FromF32<T>(mke4 * (ega - egb));
  } else if (tid < kS7Me + kS7Mo) {
    const int m = tid - kS7Me;
    const float gop = ToF32(eip[320 + m]), gom = ToF32(eim[320 + m]);
    const float uop = ToF32(oip[m]), uom = ToF32(oim[m]);
    const float goa = gop + gom, gob = gop - gom;
    const float uoa = uop + uom, uob = uop - uom;
    const float c1 = StageParamPtr(qp, stage, S2L_cb_co)[2 * m + 0];
    const float c2 = StageParamPtr(qp, stage, S2L_cb_co)[2 * m + 1];
    const float goa2 = goa * goa, gob2 = gob * gob;
    const float uoa2 = uoa * uoa, uob2 = uob * uob;
    const float hoa = (c1 * goa + c2 * goa2) * uoa;
    const float hob = (c1 * gob + c2 * gob2) * uob;

    const float kap = SoftplusF(StageParamPtr(qp, stage, S2L_cb_kap_o)[m]);
    const float ak = huber_a * kap;
    const float woa = (ak > 0.0f) ? rsqrtf(fmaf(ak, goa2 * uoa2, 1.0f)) : 1.0f;
    const float wob = (ak > 0.0f) ? rsqrtf(fmaf(ak, gob2 * uob2, 1.0f)) : 1.0f;
    const float mko4 = -0.25f * kap;
    const float oua = (woa * goa2) * uoa, oub = (wob * gob2) * uob;
    const float oga = (woa * uoa2) * goa, ogb = (wob * uob2) * gob;

    oop[m] = FromF32<T>(hoa + hob);
    oom[m] = FromF32<T>(hoa - hob);
    oop[48 + m] = FromF32<T>(mko4 * (oua + oub));
    oom[48 + m] = FromF32<T>(mko4 * (oua - oub));
    eop[480 + m] = FromF32<T>(mko4 * (oga + ogb));
    eom[480 + m] = FromF32<T>(mko4 * (oga - ogb));
  } else if (tid < kS7Me + kS7Mo + kS7Moo) {
    const int m = tid - (kS7Me + kS7Mo);
    const float p1p = ToF32(oip[48 + m]), p1m = ToF32(oim[48 + m]);
    const float p2p = ToF32(oip[80 + m]), p2m = ToF32(oim[80 + m]);
    const float ooa = (p1p + p1m) * (p2p + p2m);
    const float oob = (p1p - p1m) * (p2p - p2m);
    eop[528 + m] = FromF32<T>(ooa + oob);
    eom[528 + m] = FromF32<T>(ooa - oob);
  }
}

template <typename T>
__global__ void MlpPointwiseBwdKernel(int stage, int BN, float huber_a,
                                      const float* __restrict__ qp,
                                      const T* e_in_p,
                                      const T* e_in_m,
                                      const T* o_in_p,
                                      const T* o_in_m,
                                      const T* __restrict__ de_out_p,
                                      const T* __restrict__ de_out_m,
                                      const T* __restrict__ do_out_p,
                                      const T* __restrict__ do_out_m,
                                      T* de_in_p,
                                      T* de_in_m,
                                      T* do_in_p,
                                      T* do_in_m,
                                      float* __restrict__ g_cb_ce,
                                      float* __restrict__ g_cb_co,
                                      float* __restrict__ g_cb_kap_e,
                                      float* __restrict__ g_cb_kap_o) {
  // 100% COALESCED: threadIdx.x == mode (0..159 even, 160..207 odd, 208..239 oo),
  // blockIdx.x stripes rows! Exact FP32 math, T (FP32 or BF16) storage!
  const int tid = threadIdx.x;
  if (tid >= kS7Me + kS7Mo + kS7Moo) return;

  auto bwd_cubic_huber = [&](float g, float u, float c1, float c2, float kap,
                             float dh, float deu, float deg,
                             float& dg, float& du, float& dc1, float& dc2, float& dkap) {
    const float g2 = g * g, u2 = u * u;
    dc1 = fmaf(dh, g * u, dc1);
    dc2 = fmaf(dh, g2 * u, dc2);
    float dg_t = dh * (c1 + 2.0f * c2 * g) * u;
    float du_t = dh * (c1 * g + c2 * g2);

    const float ak = huber_a * kap;
    const float w = (ak > 0.0f) ? rsqrtf(fmaf(ak, g2 * u2, 1.0f)) : 1.0f;
    const float A = -0.25f * kap;
    const float fu = g2 * u, fg = u2 * g;
    const float term = deu * fu + deg * fg;
    const float dD = (huber_a > 0.0f) ? (-0.5f * w * w * w * A * term) : 0.0f;

    dkap = fmaf(-0.25f * w, term, fmaf(dD, huber_a * g2 * u2, dkap));
    dg_t += (A * w) * (deu * (2.0f * g * u) + deg * u2) + dD * (2.0f * ak * g * u2);
    du_t += (A * w) * (deu * g2 + deg * (2.0f * g * u)) + dD * (2.0f * ak * g2 * u);
    dg = dg_t;
    du = du_t;
  };

  if (tid < kS7Me) {
    const int m = tid;
    const float c1 = StageParamPtr(qp, stage, S2L_cb_ce)[2 * m + 0];
    const float c2 = StageParamPtr(qp, stage, S2L_cb_ce)[2 * m + 1];
    const float raw_k = StageParamPtr(qp, stage, S2L_cb_kap_e)[m];
    const float kap = SoftplusF(raw_k);
    const float dkap_draw = SigmoidF(raw_k);
    float dc1 = 0.0f, dc2 = 0.0f, dkap = 0.0f;

    for (int row = blockIdx.x; row < BN; row += gridDim.x) {
      const T* eip = e_in_p + size_t(row) * 368;
      const T* eim = e_in_m + size_t(row) * 368;
      const T* deop = de_out_p + size_t(row) * 560;
      const T* deom = de_out_m + size_t(row) * 560;

      const float gp = ToF32(eip[m]), gm = ToF32(eim[m]);
      const float up = ToF32(eip[160 + m]), um = ToF32(eim[160 + m]);
      const float ga = gp + gm, gb = gp - gm;
      const float ua = up + um, ub = up - um;

      const float dop0 = ToF32(deop[m]), dom0 = ToF32(deom[m]);
      const float dop1 = ToF32(deop[160 + m]), dom1 = ToF32(deom[160 + m]);
      const float dop2 = ToF32(deop[320 + m]), dom2 = ToF32(deom[320 + m]);
      const float dha = dop0 + dom0, dhb = dop0 - dom0;
      const float deua = dop1 + dom1, deub = dop1 - dom1;
      const float dega = dop2 + dom2, degb = dop2 - dom2;

      float dga, dua, dgb, dub;
      bwd_cubic_huber(ga, ua, c1, c2, kap, dha, deua, dega, dga, dua, dc1, dc2, dkap);
      bwd_cubic_huber(gb, ub, c1, c2, kap, dhb, deub, degb, dgb, dub, dc1, dc2, dkap);

      T* deip = de_in_p + size_t(row) * 368;
      T* deim = de_in_m + size_t(row) * 368;
      deip[m] = FromF32<T>(dga + dgb);
      deim[m] = FromF32<T>(dga - dgb);
      deip[160 + m] = FromF32<T>(dua + dub);
      deim[160 + m] = FromF32<T>(dua - dub);
    }

    if (dc1 != 0.0f) atomicAdd(&g_cb_ce[2 * m + 0], dc1);
    if (dc2 != 0.0f) atomicAdd(&g_cb_ce[2 * m + 1], dc2);
    if (dkap != 0.0f) atomicAdd(&g_cb_kap_e[m], dkap * dkap_draw);
  } else if (tid < kS7Me + kS7Mo) {
    const int m = tid - kS7Me;
    const float c1 = StageParamPtr(qp, stage, S2L_cb_co)[2 * m + 0];
    const float c2 = StageParamPtr(qp, stage, S2L_cb_co)[2 * m + 1];
    const float raw_k = StageParamPtr(qp, stage, S2L_cb_kap_o)[m];
    const float kap = SoftplusF(raw_k);
    const float dkap_draw = SigmoidF(raw_k);
    float dc1 = 0.0f, dc2 = 0.0f, dkap = 0.0f;

    for (int row = blockIdx.x; row < BN; row += gridDim.x) {
      const T* eip = e_in_p + size_t(row) * 368;
      const T* eim = e_in_m + size_t(row) * 368;
      const T* oip = o_in_p + size_t(row) * 112;
      const T* oim = o_in_m + size_t(row) * 112;
      const T* deop = de_out_p + size_t(row) * 560;
      const T* deom = de_out_m + size_t(row) * 560;
      const T* doop = do_out_p + size_t(row) * 96;
      const T* doom = do_out_m + size_t(row) * 96;

      const float gop = ToF32(eip[320 + m]), gom = ToF32(eim[320 + m]);
      const float uop = ToF32(oip[m]), uom = ToF32(oim[m]);
      const float goa = gop + gom, gob = gop - gom;
      const float uoa = uop + uom, uob = uop - uom;

      const float dh0p = ToF32(doop[m]), dh0m = ToF32(doom[m]);
      const float du0p = ToF32(doop[48 + m]), du0m = ToF32(doom[48 + m]);
      const float dg0p = ToF32(deop[480 + m]), dg0m = ToF32(deom[480 + m]);
      const float dhoa = dh0p + dh0m, dhob = dh0p - dh0m;
      const float doua = du0p + du0m, doub = du0p - du0m;
      const float doga = dg0p + dg0m, dogb = dg0p - dg0m;

      float dgoa, duoa, dgob, duob;
      bwd_cubic_huber(goa, uoa, c1, c2, kap, dhoa, doua, doga, dgoa, duoa, dc1, dc2, dkap);
      bwd_cubic_huber(gob, uob, c1, c2, kap, dhob, doub, dogb, dgob, duob, dc1, dc2, dkap);

      de_in_p[size_t(row) * 368 + 320 + m] = FromF32<T>(dgoa + dgob);
      de_in_m[size_t(row) * 368 + 320 + m] = FromF32<T>(dgoa - dgob);
      do_in_p[size_t(row) * 112 + m] = FromF32<T>(duoa + duob);
      do_in_m[size_t(row) * 112 + m] = FromF32<T>(duoa - duob);
    }

    if (dc1 != 0.0f) atomicAdd(&g_cb_co[2 * m + 0], dc1);
    if (dc2 != 0.0f) atomicAdd(&g_cb_co[2 * m + 1], dc2);
    if (dkap != 0.0f) atomicAdd(&g_cb_kap_o[m], dkap * dkap_draw);
  } else {
    const int m = tid - (kS7Me + kS7Mo);
    for (int row = blockIdx.x; row < BN; row += gridDim.x) {
      const T* oip = o_in_p + size_t(row) * 112;
      const T* oim = o_in_m + size_t(row) * 112;
      const float p1p = ToF32(oip[48 + m]), p1m = ToF32(oim[48 + m]);
      const float p2p = ToF32(oip[80 + m]), p2m = ToF32(oim[80 + m]);
      const float a1 = p1p + p1m, b1 = p1p - p1m;
      const float a2 = p2p + p2m, b2 = p2p - p2m;
      const float dos = ToF32(de_out_p[size_t(row) * 560 + 528 + m]);
      const float dod = ToF32(de_out_m[size_t(row) * 560 + 528 + m]);
      const float dooa = dos + dod, doob = dos - dod;
      const float da1 = dooa * a2, db1 = doob * b2;
      const float da2 = dooa * a1, db2 = doob * b1;
      do_in_p[size_t(row) * 112 + 48 + m] = FromF32<T>(da1 + db1);
      do_in_m[size_t(row) * 112 + 48 + m] = FromF32<T>(da1 - db1);
      do_in_p[size_t(row) * 112 + 80 + m] = FromF32<T>(da2 + db2);
      do_in_m[size_t(row) * 112 + 80 + m] = FromF32<T>(da2 - db2);
    }
  }
}

__global__ void MlpResFwdKernel(int stage, int BN, float ls2_cap, const float* __restrict__ qp,
                                const float* __restrict__ x2,
                                const float* __restrict__ y_mlp,
                                float* __restrict__ x_out) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= BN * kS7Dtot) return;
  const int c = idx % kS7Dtot;
  const float dt_c = 1.25f * SigmoidF(StageParamPtr(qp, stage, S2L_cat_dtc)[c]);
  const float s2 = ls2_cap * tanhf((dt_c * StageParamPtr(qp, stage, S2L_ls2)[c]) / ls2_cap);
  x_out[idx] = x2[idx] + s2 * y_mlp[idx];
}

__global__ void MlpResBwdKernel(int stage, int BN, float ls2_cap, const float* __restrict__ qp,
                                const float* __restrict__ y_mlp,
                                const float* __restrict__ dx_out,
                                float* __restrict__ dy_mlp,
                                float* __restrict__ g_ls2,
                                float* __restrict__ g_cat_dtc) {
  // 100% coalesced: threadIdx.x == channel c (0..111), blockIdx.x stripes rows!
  const int c = threadIdx.x;
  if (c >= kS7Dtot) return;
  const float sig_dt = SigmoidF(StageParamPtr(qp, stage, S2L_cat_dtc)[c]);
  const float dt_c = 1.25f * sig_dt;
  const float ls2v = StageParamPtr(qp, stage, S2L_ls2)[c];
  const float th2 = tanhf((dt_c * ls2v) / ls2_cap);
  const float s2 = ls2_cap * th2;
  float gs2 = 0.0f;
  for (int row = blockIdx.x; row < BN; row += gridDim.x) {
    const size_t pos = size_t(row) * kS7Dtot + c;
    const float g = dx_out[pos];
    gs2 = fmaf(g, y_mlp[pos], gs2);
    dy_mlp[pos] = g * s2;
  }
  if (gs2 != 0.0f) {
    const float d_arg = gs2 * (1.0f - th2 * th2);
    atomicAdd(&g_ls2[c], d_arg * dt_c);
    atomicAdd(&g_cat_dtc[c], d_arg * ls2v * 1.25f * sig_dt * (1.0f - sig_dt));
  }
}

// =============================================================================
// 8. Pruned Policy-Weighted Value Pooling Readout Forward & Backward
// =============================================================================
__global__ void ReadoutPoolZFwdKernel(int B, int N,
                                      const uint8_t* __restrict__ ct,
                                      const float* __restrict__ nx,
                                      float* __restrict__ z_all) {
  // 1 CTA per board, 128 threads: 0..79 even, 80..111 odd, 112..114 oh mean
  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  const float invN = 1.0f / float(N);
  float* z = z_all + size_t(b) * kS7Z;
  if (tid < kS7De) {
    float sm = 0.0f, sq = 0.0f;
    for (int i = 0; i < N; ++i) {
      const float v = nx[(size_t(b) * N + i) * kS7Dtot + tid];
      sm += v; sq = fmaf(v, v, sq);
    }
    z[tid] = sm * invN;
    z[kS7De + tid] = sqrtf(sq * invN + 1e-6f);
  } else if (tid < kS7Dtot) {
    const int k = tid - kS7De;
    float sq = 0.0f;
    for (int i = 0; i < N; ++i) {
      const float v = nx[(size_t(b) * N + i) * kS7Dtot + tid];
      sq = fmaf(v, v, sq);
    }
    z[2 * kS7De + k] = sqrtf(sq * invN + 1e-6f);
  } else if (tid < kS7Dtot + 3) {
    const uint8_t tgt = uint8_t(tid - kS7Dtot);
    int cnt = 0;
    for (int i = 0; i < N; ++i) cnt += (ct[b * N + i] == tgt) ? 1 : 0;
    z[2 * kS7De + kS7Do + (tid - kS7Dtot)] = float(cnt) * invN;
  }
}

__global__ void ReadoutLogitsAndValFwdKernel(int B, int N,
                                             const uint8_t* __restrict__ ct,
                                             const float* __restrict__ qp,
                                             const float* __restrict__ nx,
                                             const float* __restrict__ z_all,
                                             const float* __restrict__ vz_all,
                                             const float* __restrict__ une_all,
                                             float val_drop, uint64_t rng_seed,
                                             float* __restrict__ lg_out,
                                             float* __restrict__ pp_out,
                                             float* __restrict__ zval_out,
                                             float* __restrict__ drop_out,
                                             float* __restrict__ val_out,
                                             float* __restrict__ mar_out,
                                             float* __restrict__ sv_out,
                                             float* __restrict__ sm_out) {
  // 1 CTA per board, 128 threads -> 1 thread per cell i=0..N-1 for logits & softmax,
  // then threads 0..159 (in 2 passes of 128) for z_val, dropout, sv, sm!
  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  const float* p_w = ParamPtr(qp, P_p_w);
  const float p_b = ParamPtr(qp, P_p_b)[0];
  const float* vz = vz_all + size_t(b) * kS7Pr;

  __shared__ float s_lg[128];
  __shared__ uint8_t s_mask[128];
  __shared__ float s_pp[128];
  __shared__ int any_emp;

  if (tid == 0) any_emp = 0;
  __syncthreads();

  if (tid < N) {
    const size_t row = size_t(b) * N + tid;
    const float* ne = nx + row * kS7Dtot;
    const float* une = une_all + row * kS7Pr;
    float acc = p_b;
    for (int c = 0; c < kS7De; ++c) acc = fmaf(p_w[c], ne[c], acc);
    for (int r = 0; r < kS7Pr; ++r) acc = fmaf(une[r], vz[r], acc);
    lg_out[row] = acc;
    s_lg[tid] = acc;
    const uint8_t is_emp = (ct[row] == 2) ? 1 : 0;
    s_mask[tid] = is_emp;
    if (is_emp) atomicOr(&any_emp, 1);
  }
  __syncthreads();

  // Masked softmax over cells
  if (tid == 0) {
    const bool use_emp = (any_emp != 0);
    float mx = -1e30f;
    for (int i = 0; i < N; ++i) {
      if (!use_emp || s_mask[i]) mx = fmaxf(mx, s_lg[i]);
    }
    float sm = 0.0f;
    for (int i = 0; i < N; ++i) {
      const float w = (!use_emp || s_mask[i]) ? expf(s_lg[i] - mx) : 0.0f;
      s_pp[i] = w;
      sm += w;
    }
    const float inv = 1.0f / fmaxf(sm, 1e-12f);
    for (int i = 0; i < N; ++i) {
      const float p = s_pp[i] * inv;
      s_pp[i] = p;
      pp_out[size_t(b) * N + i] = p;
    }
  }
  __syncthreads();

  // Compute z_val[160] = [mean_e(80), pol_e(80)], apply optional val_drop, dot with h_wv/h_wm
  __shared__ float s_zv[160];
  const float* z = z_all + size_t(b) * kS7Z;
  if (tid < kS7De) {
    // mean_e[tid]
    s_zv[tid] = z[tid];
    // pol_e[tid] = sum_i pp[i] * ne[i, tid]
    float pe = 0.0f;
    for (int i = 0; i < N; ++i) {
      pe = fmaf(s_pp[i], nx[(size_t(b) * N + i) * kS7Dtot + tid], pe);
    }
    s_zv[kS7De + tid] = pe;
  }
  __syncthreads();

  const float keep_scale = (val_drop > 0.0f) ? (1.0f / (1.0f - val_drop)) : 1.0f;
  for (int c = tid; c < kS7Zval; c += 128) {
    float dm = 1.0f;
    if (val_drop > 0.0f) {
      const float u = RandUniform01(rng_seed, uint64_t(b) * kS7Zval + c);
      dm = (u >= val_drop) ? keep_scale : 0.0f;
    }
    const float zv = s_zv[c] * dm;
    drop_out[size_t(b) * kS7Zval + c] = dm;
    zval_out[size_t(b) * kS7Zval + c] = zv;
    s_zv[c] = zv;
  }
  __syncthreads();

  if (tid == 0) {
    const float* hwv = ParamPtr(qp, P_h_wv);
    const float* hwm = ParamPtr(qp, P_h_wm);
    float sv = ParamPtr(qp, P_h_bv)[0];
    float sm = ParamPtr(qp, P_h_bm)[0];
    for (int c = 0; c < kS7Zval; ++c) {
      sv = fmaf(s_zv[c], hwv[c], sv);
      sm = fmaf(s_zv[c], hwm[c], sm);
    }
    sv_out[b] = sv;
    sm_out[b] = sm;
    val_out[b] = tanhf(sv);
    mar_out[b] = tanhf(sm);
  }
}

__global__ void ReadoutHeadsBwdKernel(int B, int N,
                                      const float* __restrict__ qp,
                                      const float* __restrict__ val,
                                      const float* __restrict__ mar,
                                      const float* __restrict__ zval,
                                      const float* __restrict__ drop_mask,
                                      const float* __restrict__ pp,
                                      const float* __restrict__ nx,
                                      const float* __restrict__ d_val,
                                      const float* __restrict__ d_mar,
                                      const float* __restrict__ d_sv_extra,
                                      const float* __restrict__ d_lg_in,
                                      float* __restrict__ d_lg_tot,
                                      float* __restrict__ d_zval_out,
                                      float* __restrict__ g_hwv,
                                      float* __restrict__ g_hbv,
                                      float* __restrict__ g_hwm,
                                      float* __restrict__ g_hbm) {
  // 1 CTA per board, 128 threads:
  // Computes exact d_sv, d_sm, d_z_val, softmax Jacobian d_pp -> d_lg_tot!
  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  const float v = val[b], m = mar[b];
  const float dsv = d_val[b] * (1.0f - v * v) + (d_sv_extra ? d_sv_extra[b] : 0.0f);
  const float dsm = d_mar[b] * (1.0f - m * m);

  if (tid == 0) {
    atomicAdd(g_hbv, dsv);
    atomicAdd(g_hbm, dsm);
  }

  __shared__ float s_d_pole[80];
  const float* hwv = ParamPtr(qp, P_h_wv);
  const float* hwm = ParamPtr(qp, P_h_wm);
  for (int c = tid; c < kS7Zval; c += 128) {
    const float zv = zval[size_t(b) * kS7Zval + c];
    atomicAdd(&g_hwv[c], dsv * zv);
    atomicAdd(&g_hwm[c], dsm * zv);
    const float dzv = (dsv * hwv[c] + dsm * hwm[c]) * drop_mask[size_t(b) * kS7Zval + c];
    d_zval_out[size_t(b) * kS7Zval + c] = dzv;
    if (c >= kS7De) s_d_pole[c - kS7De] = dzv;
  }
  __syncthreads();

  // d_pp[i] = sum_{c=0..79} d_pol_e[c] * ne[i, c]; softmax Jacobian -> d_lg_tot[i]
  __shared__ float s_dpp[128];
  __shared__ float s_pp[128];
  if (tid < N) {
    const size_t row = size_t(b) * N + tid;
    const float* ne = nx + row * kS7Dtot;
    float acc = 0.0f;
    for (int c = 0; c < kS7De; ++c) acc = fmaf(s_d_pole[c], ne[c], acc);
    s_dpp[tid] = acc;
    s_pp[tid] = pp[row];
  } else {
    s_dpp[tid] = 0.0f;
    s_pp[tid] = 0.0f;
  }
  __syncthreads();

  // Compute dot = sum_i pp[i] * d_pp[i]
  __shared__ float s_dot;
  if (tid == 0) {
    float dot = 0.0f;
    for (int i = 0; i < N; ++i) dot = fmaf(s_pp[i], s_dpp[i], dot);
    s_dot = dot;
  }
  __syncthreads();

  if (tid < N) {
    const size_t row = size_t(b) * N + tid;
    // Note: for masked-out cells s_pp[tid] == 0.0f so adding s_pp*(s_dpp - s_dot) is exact 0!
    d_lg_tot[row] = d_lg_in[row] + s_pp[tid] * (s_dpp[tid] - s_dot);
  }
}

__global__ void ReadoutLogitsBwdKernel(int B, int N,
                                       const float* __restrict__ qp,
                                       const float* __restrict__ nx,
                                       const float* __restrict__ vz_all,
                                       const float* __restrict__ une_all,
                                       const float* __restrict__ pp_all,
                                       const float* __restrict__ d_lg_tot,
                                       const float* __restrict__ d_zval,
                                       float* __restrict__ d_une_out,
                                       float* __restrict__ d_vz_out,
                                       float* __restrict__ d_nx_out,
                                       float* __restrict__ g_pw,
                                       float* __restrict__ g_pb) {
  // 1 CTA per board, 128 threads:
  // Computes d_une[b, i, 0..15], d_vz[b, 0..15], initial d_nx (from p_w & pol_e), and g_pw, g_pb!
  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  const float* p_w = ParamPtr(qp, P_p_w);
  const float* vz = vz_all + size_t(b) * kS7Pr;
  const float* d_pole = d_zval + size_t(b) * kS7Zval + kS7De;

  __shared__ float s_dlg[128];
  __shared__ float s_pp[128];
  if (tid < N) {
    const size_t row = size_t(b) * N + tid;
    const float g = d_lg_tot[row];
    s_dlg[tid] = g;
    s_pp[tid] = pp_all[row];
    float* dune = d_une_out + row * kS7Pr;
    for (int r = 0; r < kS7Pr; ++r) dune[r] = g * vz[r];
    float* dnx = d_nx_out + row * kS7Dtot;
    for (int c = 0; c < kS7De; ++c) dnx[c] = g * p_w[c] + s_pp[tid] * d_pole[c];
    for (int c = kS7De; c < kS7Dtot; ++c) dnx[c] = 0.0f;
  } else {
    s_dlg[tid] = 0.0f;
  }
  __syncthreads();

  if (tid < kS7Pr) {
    float dvz = 0.0f;
    for (int i = 0; i < N; ++i) {
      dvz = fmaf(s_dlg[i], une_all[(size_t(b) * N + i) * kS7Pr + tid], dvz);
    }
    d_vz_out[size_t(b) * kS7Pr + tid] = dvz;
  }
  if (tid < kS7De) {
    float gpw = 0.0f;
    for (int i = 0; i < N; ++i) {
      gpw = fmaf(s_dlg[i], nx[(size_t(b) * N + i) * kS7Dtot + tid], gpw);
    }
    atomicAdd(&g_pw[tid], gpw);
  }
  if (tid == 0) {
    float gpb = 0.0f;
    for (int i = 0; i < N; ++i) gpb += s_dlg[i];
    atomicAdd(g_pb, gpb);
  }
}

__global__ void ReadoutPoolZBwdKernel(int B, int N,
                                      const float* __restrict__ nx,
                                      const float* __restrict__ z_all,
                                      const float* __restrict__ dz_all,
                                      const float* __restrict__ d_zval,
                                      float* __restrict__ d_nx_acc) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = B * N * kS7Dtot;
  if (idx >= total) return;
  const int row = idx / kS7Dtot;
  const int c = idx - row * kS7Dtot;
  const int b = row / N;
  const float invN = 1.0f / float(N);
  const float v = nx[idx];
  const float* z = z_all + size_t(b) * kS7Z;
  const float* dz = dz_all + size_t(b) * kS7Z;
  const float* d_me_val = d_zval + size_t(b) * kS7Zval;

  float addv = 0.0f;
  if (c < kS7De) {
    addv = (dz[c] + d_me_val[c]) * invN + dz[kS7De + c] * v * invN / z[kS7De + c];
  } else {
    const int k = c - kS7De;
    addv = dz[2 * kS7De + k] * v * invN / z[2 * kS7De + k];
  }
  d_nx_acc[idx] += addv;
}

// =============================================================================
// 9. Loss Kernels (Cold Main, Aux, Warm + Consistency) & Warm Board Generator
// =============================================================================
__global__ void MainLossFwdBwdKernel(int B, int N,
                                     const uint8_t* __restrict__ ct,
                                     const uint16_t* __restrict__ pol_f16,
                                     const float* __restrict__ val_t,
                                     const float* __restrict__ vraw_t,
                                     const float* __restrict__ mar_t,
                                     const float* __restrict__ sw,
                                     const float* __restrict__ lg,
                                     const float* __restrict__ val,
                                     const float* __restrict__ mar,
                                     const float* __restrict__ sv,
                                     float loss_scale, float lam_mar, float lam_vbce, float lam_leg,
                                     float* __restrict__ d_lg,
                                     float* __restrict__ d_val,
                                     float* __restrict__ d_mar,
                                     float* __restrict__ d_sv,
                                     float* __restrict__ loss_acc) {
  // 1 CTA per board, 128 threads
  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  if (b >= B) return;
  const float wb = sw[b];
  const float invB = 1.0f / float(B);
  const float invBN = 1.0f / float(B * N);

  __shared__ float s_lg[128], s_p[128];
  __shared__ float s_mx, s_sum_e, s_sum_p;
  if (tid < N) {
    const size_t pos = size_t(b) * N + tid;
    s_lg[tid] = lg[pos];
    const __half h = *reinterpret_cast<const __half*>(&pol_f16[pos]);
    s_p[tid] = __half2float(h);
  }
  __syncthreads();

  if (tid == 0) {
    float mx = -1e30f;
    for (int i = 0; i < N; ++i) mx = fmaxf(mx, s_lg[i]);
    float se = 0.0f, sp = 0.0f;
    for (int i = 0; i < N; ++i) {
      se += expf(s_lg[i] - mx);
      sp += s_p[i];
    }
    s_mx = mx;
    s_sum_e = se;
    s_sum_p = sp;
  }
  __syncthreads();

  const float lse = s_mx + logf(s_sum_e);
  const float inv_se = 1.0f / s_sum_e;

  float kl_loc = 0.0f, leg_loc = 0.0f;
  if (tid < N) {
    const size_t pos = size_t(b) * N + tid;
    const float lgi = s_lg[tid];
    const float pi = s_p[tid];
    const float q = expf(lgi - s_mx) * inv_se;
    const float lsm = lgi - lse;
    kl_loc = -pi * lsm;

    float g = (loss_scale * wb * invB) * (q * s_sum_p - pi);
    if (lam_leg > 0.0f && ct != nullptr) {
      const float y_emp = (ct[pos] == 2) ? 1.0f : 0.0f;
      leg_loc = BceLogitsF(lgi, y_emp);
      g += (loss_scale * lam_leg * invBN) * (SigmoidF(lgi) - y_emp);
    }
    d_lg[pos] = g;
  }
  // Warp/CTA reduce kl_loc and leg_loc
  for (int off = 16; off > 0; off >>= 1) {
    kl_loc += __shfl_down_sync(0xFFFFFFFFu, kl_loc, off);
    leg_loc += __shfl_down_sync(0xFFFFFFFFu, leg_loc, off);
  }
  __shared__ float r_kl[4], r_leg[4];
  if ((tid & 31) == 0) { r_kl[tid >> 5] = kl_loc; r_leg[tid >> 5] = leg_loc; }
  __syncthreads();

  if (tid == 0) {
    const float kl_b = (r_kl[0] + r_kl[1] + r_kl[2] + r_kl[3]) * wb * invB;
    const float leg_b = (r_leg[0] + r_leg[1] + r_leg[2] + r_leg[3]) * invBN;
    const float dv = val[b] - val_t[b];
    const float dm = mar[b] - mar_t[b];
    float lv_b = 1.5f * dv * dv * wb * invB;
    const float lm_b = lam_mar * dm * dm * wb * invB;

    d_val[b] = loss_scale * (3.0f * dv * wb * invB);
    d_mar[b] = loss_scale * (2.0f * lam_mar * dm * wb * invB);

    float dsv_b = 0.0f;
    if (lam_vbce > 0.0f) {
      const float wr = fminf(fmaxf(0.5f * (vraw_t[b] + 1.0f), 0.005f), 0.995f);
      const float z = 7.0f * sv[b];
      lv_b += lam_vbce * BceLogitsF(z, wr) * wb * invB;
      dsv_b = loss_scale * (lam_vbce * 7.0f * (SigmoidF(z) - wr) * wb * invB);
    }
    d_sv[b] = dsv_b;

    if (loss_acc) {
      atomicAdd(&loss_acc[0], kl_b);
      atomicAdd(&loss_acc[1], lv_b);
      atomicAdd(&loss_acc[2], lm_b);
      atomicAdd(&loss_acc[3], leg_b);
    }
  }
}

__global__ void WarmLossFwdBwdKernel(int nw, int N,
                                     const uint16_t* __restrict__ pol_f16,
                                     const float* __restrict__ val_t,
                                     const float* __restrict__ vraw_t,
                                     const float* __restrict__ mar_t,
                                     const float* __restrict__ sw_in,
                                     const uint8_t* __restrict__ ok,
                                     const float* __restrict__ lg_w,
                                     const float* __restrict__ val_w,
                                     const float* __restrict__ mar_w,
                                     const float* __restrict__ sv_w,
                                     const float* __restrict__ Q_w,
                                     const float* __restrict__ XA_w,
                                     const float* __restrict__ X_w,
                                     const float* __restrict__ lg_c_ref,
                                     const float* __restrict__ v_c_ref,
                                     const float* __restrict__ Q_c_ref,
                                     const float* __restrict__ XA_c_ref,
                                     const float* __restrict__ X_c_ref,
                                     float inv_denom, float loss_scale,
                                     float lam_mar, float lam_vbce,
                                     float w_warm, float w_cons,
                                     float* __restrict__ d_lg_w,
                                     float* __restrict__ d_val_w,
                                     float* __restrict__ d_mar_w,
                                     float* __restrict__ d_sv_w,
                                     float* __restrict__ dQ_w,
                                     float* __restrict__ dXA_w,
                                     float* __restrict__ dX_w,
                                     float* __restrict__ loss_out) {
  // 1 CTA per warm sample b in 0..nw-1, 128 threads
  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  if (b >= nw) return;
  const float okf = ok[b] ? 1.0f : 0.0f;
  const float wb = (sw_in != nullptr) ? sw_in[b] : 1.0f;
  const float w_inv = wb * inv_denom;

  // Zero dQ_w, dXA_w and dX_w if !ok
  if (okf == 0.0f) {
    if (tid < N) d_lg_w[size_t(b) * N + tid] = 0.0f;
    if (tid == 0) { d_val_w[b] = 0.0f; d_mar_w[b] = 0.0f; d_sv_w[b] = 0.0f; }
    for (int i = tid; i < 36 * N; i += 128) dQ_w[size_t(b) * 36 * N + i] = 0.0f;
    for (int i = tid; i < N * kS7Dtot; i += 128) {
      dXA_w[size_t(b) * N * kS7Dtot + i] = 0.0f;
      dX_w[size_t(b) * N * kS7Dtot + i] = 0.0f;
    }
    return;
  }

  __shared__ float s_lgw[128], s_lgc[128], s_p[128];
  __shared__ float mxw, sew, mxc, sec, sump;
  if (tid < N) {
    const size_t pos = size_t(b) * N + tid;
    s_lgw[tid] = lg_w[pos];
    s_lgc[tid] = lg_c_ref[pos];
    const __half h = *reinterpret_cast<const __half*>(&pol_f16[pos]);
    s_p[tid] = __half2float(h);
  }
  __syncthreads();
  if (tid == 0) {
    float mw = -1e30f, mc = -1e30f;
    for (int i = 0; i < N; ++i) { mw = fmaxf(mw, s_lgw[i]); mc = fmaxf(mc, s_lgc[i]); }
    float sw = 0.0f, sc = 0.0f, sp = 0.0f;
    for (int i = 0; i < N; ++i) {
      sw += expf(s_lgw[i] - mw);
      sc += expf(s_lgc[i] - mc);
      sp += s_p[i];
    }
    mxw = mw; sew = sw; mxc = mc; sec = sc; sump = sp;
  }
  __syncthreads();

  const float lsew = mxw + logf(sew);
  const float inv_sew = 1.0f / sew;
  const float inv_sec = 1.0f / sec;

  float kl_loc = 0.0f, ckl_loc = 0.0f;
  if (tid < N) {
    const size_t pos = size_t(b) * N + tid;
    const float qw = expf(s_lgw[tid] - mxw) * inv_sew;
    const float lsmw = s_lgw[tid] - lsew;
    const float pc = expf(s_lgc[tid] - mxc) * inv_sec;
    kl_loc = -s_p[tid] * lsmw;
    ckl_loc = pc * (logf(fmaxf(pc, 1e-12f)) - lsmw);
    const float g_kl = (w_warm * w_inv) * (qw * sump - s_p[tid]);
    const float g_ckl = (w_cons * w_inv) * (qw - pc);
    d_lg_w[pos] = loss_scale * (g_kl + g_ckl);
  }

  // cons_S and symmetric ExactXAXB cons_XA + cons_XB (same 0.5*w_cons total X budget!)
  const float coeff_S  = w_cons * 0.8f  * w_inv / float(36 * N);
  const float coeff_XA = w_cons * 0.25f * w_inv / float(N * kS7Dtot);
  const float coeff_XB = w_cons * 0.25f * w_inv / float(N * kS7Dtot);
  float cS_loc = 0.0f, cXA_loc = 0.0f, cXB_loc = 0.0f;
  for (int i = tid; i < 36 * N; i += 128) {
    const size_t pos = size_t(b) * 36 * N + i;
    const float d = Q_w[pos] - Q_c_ref[pos];
    cS_loc = fmaf(d, d, cS_loc);
    dQ_w[pos] = loss_scale * (2.0f * coeff_S * d);
  }
  for (int i = tid; i < N * kS7Dtot; i += 128) {
    const size_t pos = size_t(b) * N * kS7Dtot + i;
    const float da = XA_w[pos] - XA_c_ref[pos];
    cXA_loc = fmaf(da, da, cXA_loc);
    dXA_w[pos] = loss_scale * (2.0f * coeff_XA * da);
    const float db = X_w[pos] - X_c_ref[pos];
    cXB_loc = fmaf(db, db, cXB_loc);
    dX_w[pos] = loss_scale * (2.0f * coeff_XB * db);
  }

  float tot_l = w_warm * kl_loc * w_inv + w_cons * ckl_loc * w_inv +
                coeff_S * cS_loc + coeff_XA * cXA_loc + coeff_XB * cXB_loc;
  for (int off = 16; off > 0; off >>= 1) tot_l += __shfl_down_sync(0xFFFFFFFFu, tot_l, off);
  __shared__ float rl[4];
  if ((tid & 31) == 0) rl[tid >> 5] = tot_l;
  __syncthreads();

  if (tid == 0) {
    float lb = rl[0] + rl[1] + rl[2] + rl[3];
    const float dv = val_w[b] - val_t[b];
    const float dm = mar_w[b] - mar_t[b];
    const float dvc = val_w[b] - v_c_ref[b];

    lb += w_warm * (1.5f * dv * dv + lam_mar * dm * dm) * w_inv;
    lb += w_cons * (2.0f * dvc * dvc) * w_inv;

    d_val_w[b] = loss_scale * ((w_warm * 3.0f * dv + w_cons * 4.0f * dvc) * w_inv);
    d_mar_w[b] = loss_scale * (w_warm * 2.0f * lam_mar * dm * w_inv);

    float dsv = 0.0f;
    if (lam_vbce > 0.0f) {
      const float wr = fminf(fmaxf(0.5f * (vraw_t[b] + 1.0f), 0.005f), 0.995f);
      const float z = 7.0f * sv_w[b];
      lb += w_warm * lam_vbce * BceLogitsF(z, wr) * w_inv;
      dsv = loss_scale * (w_warm * lam_vbce * 7.0f * (SigmoidF(z) - wr) * w_inv);
    }
    d_sv_w[b] = dsv;
    if (loss_out) atomicAdd(loss_out, lb);
  }
}

__global__ void GenerateWarmBoardsKernel(int B, int N, int hops, uint64_t seed,
                                         const uint8_t* __restrict__ ct_in,
                                         uint8_t* __restrict__ boards_out,
                                         uint8_t* __restrict__ ok_out) {
  // 1 thread per board b (B <= 1024 -> instant < 0.01 ms!)
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= B) return;
  uint8_t cur[121];
  for (int i = 0; i < N; ++i) {
    const uint8_t v = ct_in[b * N + i];
    cur[i] = v;
    boards_out[(size_t(hops) * B + b) * N + i] = v;  // reversed order: boards[hops] == ct_in!
  }
  uint8_t ok = 1;
  for (int h = 0; h < hops; ++h) {
    const uint8_t colr = (h % 2 == 0) ? 1 : 0;
    int pick = -1;
    float best_r = -2.0f;
    int cnt = 0;
    for (int i = 0; i < N; ++i) {
      if (cur[i] == colr) {
        ++cnt;
        const float r = RandUniform01(seed + uint64_t(h) * 104729ULL, uint64_t(b) * 128 + i);
        if (r > best_r) { best_r = r; pick = i; }
      }
    }
    if (cnt == 0) {
      ok = 0;
    } else if (pick >= 0) {
      cur[pick] = 2;
    }
    const int dst_slot = hops - 1 - h;
    for (int i = 0; i < N; ++i) {
      boards_out[(size_t(dst_slot) * B + b) * N + i] = cur[i];
    }
  }
  ok_out[b] = ok;
}

__global__ void CountOkKernel(int nw, const uint8_t* __restrict__ ok, int* __restrict__ count_out) {
  int c = 0;
  for (int i = threadIdx.x; i < nw; i += blockDim.x) c += ok[i] ? 1 : 0;
  for (int off = 16; off > 0; off >>= 1) c += __shfl_down_sync(0xFFFFFFFFu, c, off);
  __shared__ int sm[8];
  if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = c;
  __syncthreads();
  if (threadIdx.x == 0) {
    int tot = 0;
    for (int w = 0; w < (blockDim.x >> 5); ++w) tot += sm[w];
    *count_out = tot;
  }
}

__global__ void CfpTileLossFwdBwdKernel(int tile_elems, int total_elems, int elems_per_board,
                                        float weight, const float* __restrict__ sw_tile,
                                        const float* __restrict__ X_next_tile,
                                        const float* __restrict__ X_cold_tile,
                                        float* __restrict__ d_diff_tile,
                                        float* __restrict__ dX_cur_tile,
                                        float* __restrict__ cfp_scalar_out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const float inv = 1.0f / float(total_elems);
  float d2 = 0.0f;
  if (i < tile_elems) {
    const float wb = (sw_tile != nullptr) ? sw_tile[i / elems_per_board] : 1.0f;
    const float d = X_next_tile[i] - X_cold_tile[i];
    d2 = wb * d * d;
    const float g = (2.0f * weight * wb * inv) * d;
    d_diff_tile[i] = g;
    dX_cur_tile[i] -= g;
  }
  for (int off = 16; off > 0; off >>= 1) d2 += __shfl_down_sync(0xFFFFFFFFu, d2, off);
  if ((threadIdx.x & 31) == 0 && d2 != 0.0f && cfp_scalar_out) atomicAdd(cfp_scalar_out, d2 * inv);
}

// =============================================================================
// Exact Power-Iterated Spectral Contraction Hinge Kernels (--cfp-target)
// =============================================================================
constexpr float kRhoFdEps = 1e-2f;

__global__ void InitRhoVecKernel(int B_rho, int per_b,
                                 const float* __restrict__ X_cold,
                                 const float* __restrict__ X_prev,
                                 uint64_t seed, float* __restrict__ V_out) {
  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  if (b >= B_rho) return;
  const size_t base = size_t(b) * per_b;
  __shared__ double sm[256];

  double n2_dx = 0.0;
  if (X_prev != nullptr) {
    for (int i = tid; i < per_b; i += 256) {
      const double d = double(X_cold[base + i]) - double(X_prev[base + i]);
      n2_dx += d * d;
    }
  }
  sm[tid] = n2_dx;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) sm[tid] += sm[tid + s];
    __syncthreads();
  }
  const bool use_dx = (X_prev != nullptr && sm[0] > 1e-12);
  const float inv_dx = use_dx ? float(1.0 / sqrt(sm[0])) : 0.0f;
  const float inv_rn = rsqrtf(float(per_b));

  double n2_v = 0.0;
  for (int i = tid; i < per_b; i += 256) {
    const float r = (RandUniform01(seed, uint64_t(b) * uint64_t(per_b) + uint64_t(i)) >= 0.5f) ? 1.0f : -1.0f;
    float v = r * inv_rn;
    if (use_dx) {
      v = (X_cold[base + i] - X_prev[base + i]) * inv_dx + 0.5f * v;
    }
    V_out[base + i] = v;
    n2_v += double(v) * double(v);
  }
  sm[tid] = n2_v;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) sm[tid] += sm[tid + s];
    __syncthreads();
  }
  const float inv_v = (sm[0] > 1e-18) ? float(1.0 / sqrt(sm[0])) : 0.0f;
  for (int i = tid; i < per_b; i += 256) {
    V_out[base + i] *= inv_v;
  }
}

__global__ void AddScaledPairKernel(int n, const float* __restrict__ base,
                                    const float* __restrict__ dir, float eps,
                                    float* __restrict__ out_plus,
                                    float* __restrict__ out_minus) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float b = base[i];
  const float ev = eps * dir[i];
  out_plus[i] = b + ev;
  if (out_minus != nullptr) out_minus[i] = b - ev;
}

__global__ void RhoPowerStepNormKernel(int B_rho, int per_b,
                                       const float* __restrict__ Y_pert,
                                       const float* __restrict__ Y0,
                                       float* __restrict__ V_out) {
  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  if (b >= B_rho) return;
  const size_t base = size_t(b) * per_b;
  __shared__ double sm[256];

  double n2 = 0.0;
  for (int i = tid; i < per_b; i += 256) {
    const float d = Y_pert[base + i] - Y0[base + i];
    V_out[base + i] = d;
    n2 += double(d) * double(d);
  }
  sm[tid] = n2;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) sm[tid] += sm[tid + s];
    __syncthreads();
  }
  const float inv = (sm[0] > 1e-18) ? float(1.0 / sqrt(sm[0])) : 0.0f;
  for (int i = tid; i < per_b; i += 256) {
    V_out[base + i] *= inv;
  }
}

__global__ void RhoCentralHingeGradKernel(int B_rho, int per_b, float eps,
                                          float weight, float target,
                                          const float* __restrict__ sw_in,
                                          const float* __restrict__ Y_plus,
                                          const float* __restrict__ Y_minus,
                                          float* __restrict__ dY_plus,
                                          float* __restrict__ dY_minus,
                                          float* __restrict__ rho_loss_out,
                                          float* __restrict__ rho_max_out) {
  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  if (b >= B_rho) return;
  const size_t base = size_t(b) * per_b;
  __shared__ double sm[256];
  __shared__ float s_coeff;

  double n2 = 0.0;
  for (int i = tid; i < per_b; i += 256) {
    const double d = double(Y_plus[base + i]) - double(Y_minus[base + i]);
    n2 += d * d;
  }
  sm[tid] = n2;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) sm[tid] += sm[tid + s];
    __syncthreads();
  }

  if (tid == 0) {
    const double norm_d = sqrt(sm[0]);
    const double two_eps = 2.0 * double(eps);
    const double rho_b = norm_d / two_eps;
    if (rho_max_out != nullptr) {
      const float rho_f = float(rho_b);
      if (rho_f >= 0.0f) {
        atomicMax(reinterpret_cast<int*>(rho_max_out), __float_as_int(rho_f));
      }
    }
    const double wb = (sw_in != nullptr) ? double(sw_in[b]) : 1.0;
    if (rho_b > double(target) && norm_d > 1e-12) {
      const double exc = rho_b - double(target);
      if (rho_loss_out != nullptr) {
        atomicAdd(rho_loss_out, float((wb * exc * exc) / double(B_rho)));
      }
      s_coeff = float((2.0 * double(weight) * wb * exc) / (double(B_rho) * two_eps * norm_d));
    } else {
      s_coeff = 0.0f;
    }
  }
  __syncthreads();

  const float c = s_coeff;
  for (int i = tid; i < per_b; i += 256) {
    const float g = (c != 0.0f) ? (c * (Y_plus[base + i] - Y_minus[base + i])) : 0.0f;
    dY_plus[base + i] = g;
    dY_minus[base + i] = -g;
  }
}

__global__ void AddSliceArraysKernel(int n, const float* __restrict__ src, float* __restrict__ dst) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] += src[i];
}

void Gemm2DBf16Batched2(S7TrainerImpl& s, bool transA, bool transB, int M, int N, int K,
                        float alpha,
                        const __nv_bfloat16* A, int lda, long long strideA,
                        const __nv_bfloat16* B, int ldb, long long strideB,
                        float beta,
                        void* C, int ldc, long long strideC, bool out_is_bf16) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  const size_t c_bytes = out_is_bf16 ? sizeof(__nv_bfloat16) : sizeof(float);
  char* C_ptr = reinterpret_cast<char*>(C);
  Gemm2DBf16(s, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C_ptr, ldc, out_is_bf16);
  Gemm2DBf16(s, transA, transB, M, N, K, alpha, A + strideA, lda, B + strideB, ldb, beta,
             C_ptr + size_t(strideC) * c_bytes, ldc, out_is_bf16);
}

// Stages 0..3 (Damp -> Local -> Attn -> SE) for cb <= 256 boards into s.d_x0..s.d_x_se!
void CatcherPreMlpFwd(S7TrainerImpl& s, const DevBoardGeo& geo, int B,
                      const float* qp, int stage, const float* d_X_in, const float* d_u,
                      const float* d_att_mask, bool use_bf16) {
  const int N = geo.N;
  const int BN = B * N;
  const int n_warps_per_blk = 4;
  const int rms_blocks = (BN + n_warps_per_blk - 1) / n_warps_per_blk;

  DampFwdKernel<<<(BN * kS7Dtot + 255) / 256, 256, 0, s.stream>>>(
      BN, s.hcfg.eta_min, s.hcfg.eta_max, StageParamPtr(qp, stage, S2L_cat_eta), d_X_in, d_u, s.d_x0);

  RmsNormFwdKernel<kS7Dtot><<<rms_blocks, n_warps_per_blk * 32, 0, s.stream>>>(
      BN, s.d_x0, StageParamPtr(qp, stage, S2L_cat_g1), s.d_nx, s.d_inv_rms);

  float* qkv_p = s.d_qkv_p;
  float* qkv_m = s.d_qkv_p + size_t(BN) * 48;
  float* o_sum = s.d_att_o_sum;
  float* o_dif = s.d_att_o_sum + size_t(BN) * 32;

  if (use_bf16) {
    __nv_bfloat16* in_pp = reinterpret_cast<__nv_bfloat16*>(s.d_loc_in_e);
    __nv_bfloat16* in_pm = in_pp + size_t(BN) * kS7InPwE;
    __nv_bfloat16* in_mp = reinterpret_cast<__nv_bfloat16*>(s.d_loc_in_o);
    __nv_bfloat16* in_mm = in_mp + size_t(BN) * kS7InPwO;
    LocalStencilFwdKernel<__nv_bfloat16><<<BN, 128, 0, s.stream>>>(
        stage, B, N, geo.d_nb, s.d_nx, qp, s.d_c_dw, in_pp, in_pm, in_mp, in_mm);

    const __nv_bfloat16* bf_pw_e = s.stg[stage].d_bf16_w + 80896;
    const __nv_bfloat16* bf_pw_o = s.stg[stage].d_bf16_w + 86656;
    const __nv_bfloat16* bf_qkv = s.stg[stage].d_bf16_w + 89728;
    const __nv_bfloat16* bf_woe = s.stg[stage].d_bf16_w + 93568;

    Gemm2DBf16Batched2(s, false, true, BN, kS7Deh, kS7InPwE, 1.0f,
                       in_pp, kS7InPwE, int64_t(BN) * kS7InPwE,
                       bf_pw_e, kS7InPwE, 40LL * kS7InPwE,
                       0.0f, s.d_y_loc + 0, kS7Dtot, 40LL, false);
    Gemm2DBf16Batched2(s, false, true, BN, kS7Doh, kS7InPwO, 1.0f,
                       in_mp, kS7InPwO, int64_t(BN) * kS7InPwO,
                       bf_pw_o, kS7InPwO, 16LL * kS7InPwO,
                       0.0f, s.d_y_loc + 80, kS7Dtot, 16LL, false);

    LocalDiagResFwdKernel<<<(BN * kS7Dtot + 255) / 256, 256, 0, s.stream>>>(
        stage, BN, qp, s.d_x0, s.d_c_dw, s.d_y_loc, s.d_x1);

    RmsNormFwdKernel<kS7De><<<rms_blocks, n_warps_per_blk * 32, 0, s.stream>>>(
        BN, s.d_x1, StageParamPtr(qp, stage, S2L_cat_g3), s.d_nx_e, s.d_inv_rms3);

    CastF32ToBf16Kernel<<<(BN * kS7De + 255) / 256, 256, 0, s.stream>>>(BN * kS7De, s.d_nx_e, s.d_bf16_b);
    Gemm2DBf16Batched2(s, false, true, BN, 48, 40, 1.0f,
                       s.d_bf16_b, kS7De, 40LL,
                       bf_qkv, 40, 48LL * 40,
                       0.0f, qkv_p, 48, int64_t(BN) * 48, false);

    FlashYukawaFwdKernel<<<B * kS7Hp, 128, 0, s.stream>>>(
        B, N, qkv_p, qkv_m, s.stg[stage].d_att_bias, o_sum, o_dif, s.d_att_lse);

    CastF32ToBf16Kernel<<<(2 * BN * 32 + 255) / 256, 256, 0, s.stream>>>(2 * BN * 32, o_sum, s.d_bf16_b);
    Gemm2DBf16Batched2(s, false, true, BN, 40, 32, 1.0f,
                       s.d_bf16_b, 32, int64_t(BN) * 32,
                       bf_woe, 32, 40LL * 32,
                       0.0f, s.d_y_att + 0, kS7De, 40LL, false);
  } else {
    float* in_pp = s.d_loc_in_e;
    float* in_pm = in_pp + size_t(BN) * kS7InPwE;
    float* in_mp = s.d_loc_in_o;
    float* in_mm = in_mp + size_t(BN) * kS7InPwO;
    LocalStencilFwdKernel<float><<<BN, 128, 0, s.stream>>>(
        stage, B, N, geo.d_nb, s.d_nx, qp, s.d_c_dw, in_pp, in_pm, in_mp, in_mm);

    Gemm2D(s, false, true, BN, kS7Deh, kS7InPwE, 1.0f, in_pp, kS7InPwE, StageParamPtr(qp, stage, S2L_pw_pp), kS7InPwE, 0.0f, s.d_y_loc + 0, kS7Dtot, false);
    Gemm2D(s, false, true, BN, kS7Deh, kS7InPwE, 1.0f, in_pm, kS7InPwE, StageParamPtr(qp, stage, S2L_pw_pm), kS7InPwE, 0.0f, s.d_y_loc + 40, kS7Dtot, false);
    Gemm2D(s, false, true, BN, kS7Doh, kS7InPwO, 1.0f, in_mp, kS7InPwO, StageParamPtr(qp, stage, S2L_pw_mp), kS7InPwO, 0.0f, s.d_y_loc + 80, kS7Dtot, false);
    Gemm2D(s, false, true, BN, kS7Doh, kS7InPwO, 1.0f, in_mm, kS7InPwO, StageParamPtr(qp, stage, S2L_pw_mm), kS7InPwO, 0.0f, s.d_y_loc + 96, kS7Dtot, false);

    LocalDiagResFwdKernel<<<(BN * kS7Dtot + 255) / 256, 256, 0, s.stream>>>(
        stage, BN, qp, s.d_x0, s.d_c_dw, s.d_y_loc, s.d_x1);

    RmsNormFwdKernel<kS7De><<<rms_blocks, n_warps_per_blk * 32, 0, s.stream>>>(
        BN, s.d_x1, StageParamPtr(qp, stage, S2L_cat_g3), s.d_nx_e, s.d_inv_rms3);

    Gemm2D(s, false, true, BN, 48, 40, 1.0f, s.d_nx_e + 0, kS7De, s.stg[stage].d_W_qkv_p, 40, 0.0f, qkv_p, 48, false);
    Gemm2D(s, false, true, BN, 48, 40, 1.0f, s.d_nx_e + 40, kS7De, s.stg[stage].d_W_qkv_m, 40, 0.0f, qkv_m, 48, false);

    FlashYukawaFwdKernel<<<B * kS7Hp, 128, 0, s.stream>>>(
        B, N, qkv_p, qkv_m, s.stg[stage].d_att_bias, o_sum, o_dif, s.d_att_lse);

    Gemm2D(s, false, true, BN, 40, 32, 1.0f, o_sum, 32, StageParamPtr(qp, stage, S2L_att_Woe_pp), 32, 0.0f, s.d_y_att + 0, kS7De, false);
    Gemm2D(s, false, true, BN, 40, 32, 1.0f, o_dif, 32, StageParamPtr(qp, stage, S2L_att_Woe_pm), 32, 0.0f, s.d_y_att + 40, kS7De, false);
  }

  AttResFwdKernel<<<(BN * kS7Dtot + 255) / 256, 256, 0, s.stream>>>(
      stage, B, N, qp, d_att_mask, s.d_x1, s.d_y_att, s.d_x2);

  RmsNormFwdKernel<kS7Dtot><<<rms_blocks, n_warps_per_blk * 32, 0, s.stream>>>(
      BN, s.d_x2, StageParamPtr(qp, stage, S2L_cat_g2), s.d_nx2, s.d_inv_rms2);
  SePoolFwdKernel<<<B, 112, 0, s.stream>>>(B, N, s.d_nx2, s.d_ctx_pp, s.d_ctx_pm);

  Gemm2D(s, false, true, B, kS7SeR, kS7Cpp, 1.0f, s.d_ctx_pp, kS7Cpp, StageParamPtr(qp, stage, S2L_se_W1pp), kS7Cpp, 0.0f, s.d_se_hpp, kS7SeR, false);
  Gemm2D(s, false, true, B, kS7Cpp, kS7SeR, 1.0f, s.d_se_hpp, kS7SeR, StageParamPtr(qp, stage, S2L_se_W2pp), kS7SeR, 0.0f, s.d_se_pp, kS7Cpp, false);
  Gemm2D(s, false, true, B, kS7SePmR, 40, 1.0f, s.d_ctx_pm, 40, StageParamPtr(qp, stage, S2L_se_W1pm), 40, 0.0f, s.d_se_hpm, kS7SePmR, false);
  Gemm2D(s, false, true, B, 40, kS7SePmR, 1.0f, s.d_se_hpm, kS7SePmR, StageParamPtr(qp, stage, S2L_se_W2pm), kS7SePmR, 0.0f, s.d_se_pm, 40, false);

  SeAddBiasFwdKernel<<<(B * kS7Cpp + 255) / 256, 256, 0, s.stream>>>(
      B, StageParamPtr(qp, stage, S2L_se_bpp), s.d_se_pp);
  SeApplyScaleFwdKernel<<<(BN * kS7Dtot + 255) / 256, 256, 0, s.stream>>>(
      B, N, s.d_se_pp, s.d_se_pm, s.d_nx2, s.d_x_se);
  S7_CUDA_CHECK(cudaGetLastError());
}

// Single L2-resident MLP sub-tile forward (sb <= 128 -> BF16 e_in+e_out = 57.5 MB < 72 MiB L2!)
void CatcherMlpSubFwd(S7TrainerImpl& s, int sBN, const float* qp, int stage, bool use_bf16,
                      const float* x_se_sub, float* y_mlp_out) {
  if (use_bf16) {
    // Pack both (p, m) contiguously inside s.d_*_p (2B BF16 fits 2x inside 4B float alloc!)
    __nv_bfloat16* xse_bf = s.d_bf16_a;
    __nv_bfloat16* ein_p = reinterpret_cast<__nv_bfloat16*>(s.d_e_in_p);
    __nv_bfloat16* ein_m = ein_p + size_t(sBN) * 368;
    __nv_bfloat16* oin_p = reinterpret_cast<__nv_bfloat16*>(s.d_o_in_p);
    __nv_bfloat16* oin_m = oin_p + size_t(sBN) * 112;
    __nv_bfloat16* eout_p = reinterpret_cast<__nv_bfloat16*>(s.d_e_out_p);
    __nv_bfloat16* eout_m = eout_p + size_t(sBN) * 560;
    __nv_bfloat16* oout_p = reinterpret_cast<__nv_bfloat16*>(s.d_o_out_p);
    __nv_bfloat16* oout_m = oout_p + size_t(sBN) * 96;
    const __nv_bfloat16* bf_ein_p = s.stg[stage].d_bf16_w + 0;
    const __nv_bfloat16* bf_oin_p = s.stg[stage].d_bf16_w + 29440;
    const __nv_bfloat16* bf_eout_p = s.stg[stage].d_bf16_w + 33024;
    const __nv_bfloat16* bf_oout_p = s.stg[stage].d_bf16_w + 77824;

    CastF32ToBf16Kernel<<<(sBN * kS7Dtot + 255) / 256, 256, 0, s.stream>>>(sBN * kS7Dtot, x_se_sub, xse_bf);
    Gemm2DBf16Batched2(s, false, true, sBN, 368, 40, 1.0f,
                       xse_bf + 0, kS7Dtot, 40LL,
                       bf_ein_p, 40, 14720LL,
                       0.0f, ein_p, 368, int64_t(sBN) * 368, true);
    Gemm2DBf16Batched2(s, false, true, sBN, 112, 16, 1.0f,
                       xse_bf + 80, kS7Dtot, 16LL,
                       bf_oin_p, 16, 1792LL,
                       0.0f, oin_p, 112, int64_t(sBN) * 112, true);

    MlpPointwiseFwdKernel<__nv_bfloat16><<<sBN, 256, 0, s.stream>>>(
        stage, sBN, s.hcfg.phi4_huber_a, qp, ein_p, ein_m, oin_p, oin_m, eout_p, eout_m, oout_p, oout_m);

    Gemm2DBf16Batched2(s, false, true, sBN, 40, 560, 1.0f,
                       eout_p, 560, int64_t(sBN) * 560,
                       bf_eout_p, 560, 22400LL,
                       0.0f, y_mlp_out + 0, kS7Dtot, 40LL, false);
    Gemm2DBf16Batched2(s, false, true, sBN, 16, 96, 1.0f,
                       oout_p, 96, int64_t(sBN) * 96,
                       bf_oout_p, 96, 1536LL,
                       0.0f, y_mlp_out + 80, kS7Dtot, 16LL, false);
  } else {
    Gemm2D(s, false, true, sBN, 368, 40, 1.0f, x_se_sub + 0, kS7Dtot, s.stg[stage].d_W_e_in_p, 40, 0.0f, s.d_e_in_p, 368, false);
    Gemm2D(s, false, true, sBN, 368, 40, 1.0f, x_se_sub + 40, kS7Dtot, s.stg[stage].d_W_e_in_m, 40, 0.0f, s.d_e_in_m, 368, false);
    Gemm2D(s, false, true, sBN, 112, 16, 1.0f, x_se_sub + 80, kS7Dtot, s.stg[stage].d_W_o_in_p, 16, 0.0f, s.d_o_in_p, 112, false);
    Gemm2D(s, false, true, sBN, 112, 16, 1.0f, x_se_sub + 96, kS7Dtot, s.stg[stage].d_W_o_in_m, 16, 0.0f, s.d_o_in_m, 112, false);

    MlpPointwiseFwdKernel<float><<<sBN, 256, 0, s.stream>>>(
        stage, sBN, s.hcfg.phi4_huber_a, qp,
        s.d_e_in_p, s.d_e_in_m, s.d_o_in_p, s.d_o_in_m,
        s.d_e_out_p, s.d_e_out_m, s.d_o_out_p, s.d_o_out_m);

    Gemm2D(s, false, true, sBN, 40, 560, 1.0f, s.d_e_out_p, 560, s.stg[stage].d_W_e_out_p, 560, 0.0f, y_mlp_out + 0, kS7Dtot, false);
    Gemm2D(s, false, true, sBN, 40, 560, 1.0f, s.d_e_out_m, 560, s.stg[stage].d_W_e_out_m, 560, 0.0f, y_mlp_out + 40, kS7Dtot, false);
    Gemm2D(s, false, true, sBN, 16, 96, 1.0f, s.d_o_out_p, 96, s.stg[stage].d_W_o_out_p, 96, 0.0f, y_mlp_out + 80, kS7Dtot, false);
    Gemm2D(s, false, true, sBN, 16, 96, 1.0f, s.d_o_out_m, 96, s.stg[stage].d_W_o_out_m, 96, 0.0f, y_mlp_out + 96, kS7Dtot, false);
  }
}

// Single L2-resident MLP sub-tile backward:
//   - Accumulates dW into s.d_dW_slab[0..81023] with beta=1.0f (scattered ONCE per RelaxBwd!)
//   - Overwrites ein/oin IN-PLACE with dein/doin -> peak live L2 set = 57.5 MB < 72 MiB at sb=128!
void CatcherMlpSubBwd(S7TrainerImpl& s, int sBN, const float* qp, int stage, bool use_bf16,
                      const float* x_se_sub, const float* y_mlp_sub, const float* dX_cur_sub,
                      float* d_x_se_out, float* grads) {
  const int row_blks = std::min(512, sBN);
  float* dy_mlp = s.d_dx_tmp;
  MlpResBwdKernel<<<row_blks, kS7Dtot, 0, s.stream>>>(
      stage, sBN, s.hcfg.ls2_cap, qp, y_mlp_sub, dX_cur_sub, dy_mlp,
      StageParamPtr(grads, stage, S2L_ls2), StageParamPtr(grads, stage, S2L_cat_dtc));

  float* dW_ep = s.d_dW_slab + 0;
  float* dW_em = dW_ep + 40 * 560;
  float* dW_op = dW_em + 40 * 560;
  float* dW_om = dW_op + 16 * 96;

  float* dWi_ep = s.d_dW_slab + 48000;
  float* dWi_em = dWi_ep + 368 * 40;
  float* dWi_op = dWi_em + 368 * 40;
  float* dWi_om = dWi_op + 112 * 16;

  if (use_bf16) {
    const __nv_bfloat16* xse_bf = s.d_bf16_a;
    __nv_bfloat16* dym_bf = s.d_bf16_b;
    __nv_bfloat16* ein_p = reinterpret_cast<__nv_bfloat16*>(s.d_e_in_p);
    __nv_bfloat16* ein_m = ein_p + size_t(sBN) * 368;
    __nv_bfloat16* oin_p = reinterpret_cast<__nv_bfloat16*>(s.d_o_in_p);
    __nv_bfloat16* oin_m = oin_p + size_t(sBN) * 112;
    const __nv_bfloat16* eout_p = reinterpret_cast<const __nv_bfloat16*>(s.d_e_out_p);
    const __nv_bfloat16* oout_p = reinterpret_cast<const __nv_bfloat16*>(s.d_o_out_p);
    __nv_bfloat16* deout_p = reinterpret_cast<__nv_bfloat16*>(s.d_de_out_p);
    __nv_bfloat16* deout_m = deout_p + size_t(sBN) * 560;
    __nv_bfloat16* doout_p = reinterpret_cast<__nv_bfloat16*>(s.d_do_out_p);
    __nv_bfloat16* doout_m = doout_p + size_t(sBN) * 96;
    const __nv_bfloat16* bf_ein_p = s.stg[stage].d_bf16_w + 0;
    const __nv_bfloat16* bf_oin_p = s.stg[stage].d_bf16_w + 29440;
    const __nv_bfloat16* bf_eout_p = s.stg[stage].d_bf16_w + 33024;
    const __nv_bfloat16* bf_oout_p = s.stg[stage].d_bf16_w + 77824;

    CastF32ToBf16Kernel<<<(sBN * kS7Dtot + 255) / 256, 256, 0, s.stream>>>(sBN * kS7Dtot, dy_mlp, dym_bf);
    Gemm2DBf16Batched2(s, true, false, 40, 560, sBN, 1.0f,
                       dym_bf + 0, kS7Dtot, 40LL,
                       eout_p, 560, int64_t(sBN) * 560,
                       1.0f, dW_ep, 560, 22400LL, false);
    Gemm2DBf16Batched2(s, false, false, sBN, 560, 40, 1.0f,
                       dym_bf + 0, kS7Dtot, 40LL,
                       bf_eout_p, 560, 22400LL,
                       0.0f, deout_p, 560, int64_t(sBN) * 560, true);

    Gemm2DBf16Batched2(s, true, false, 16, 96, sBN, 1.0f,
                       dym_bf + 80, kS7Dtot, 16LL,
                       oout_p, 96, int64_t(sBN) * 96,
                       1.0f, dW_op, 96, 1536LL, false);
    Gemm2DBf16Batched2(s, false, false, sBN, 96, 16, 1.0f,
                       dym_bf + 80, kS7Dtot, 16LL,
                       bf_oout_p, 96, 1536LL,
                       0.0f, doout_p, 96, int64_t(sBN) * 96, true);

    // IN-PLACE into ein_p/m & oin_p/m -> 57.5 MB peak L2 footprint at sb=128!
    MlpPointwiseBwdKernel<__nv_bfloat16><<<row_blks, kS7Me + kS7Mo + kS7Moo, 0, s.stream>>>(
        stage, sBN, s.hcfg.phi4_huber_a, qp,
        ein_p, ein_m, oin_p, oin_m, deout_p, deout_m, doout_p, doout_m,
        ein_p, ein_m, oin_p, oin_m,
        StageParamPtr(grads, stage, S2L_cb_ce), StageParamPtr(grads, stage, S2L_cb_co),
        StageParamPtr(grads, stage, S2L_cb_kap_e), StageParamPtr(grads, stage, S2L_cb_kap_o));

    Gemm2DBf16Batched2(s, true, false, 368, 40, sBN, 1.0f,
                       ein_p, 368, int64_t(sBN) * 368,
                       xse_bf + 0, kS7Dtot, 40LL,
                       1.0f, dWi_ep, 40, 14720LL, false);
    Gemm2DBf16Batched2(s, true, false, 112, 16, sBN, 1.0f,
                       oin_p, 112, int64_t(sBN) * 112,
                       xse_bf + 80, kS7Dtot, 16LL,
                       1.0f, dWi_op, 16, 1792LL, false);

    Gemm2DBf16Batched2(s, false, false, sBN, 40, 368, 1.0f,
                       ein_p, 368, int64_t(sBN) * 368,
                       bf_ein_p, 40, 14720LL,
                       0.0f, d_x_se_out + 0, kS7Dtot, 40LL, false);
    Gemm2DBf16Batched2(s, false, false, sBN, 16, 112, 1.0f,
                       oin_p, 112, int64_t(sBN) * 112,
                       bf_oin_p, 16, 1792LL,
                       0.0f, d_x_se_out + 80, kS7Dtot, 16LL, false);
  } else {
    Gemm2D(s, true, false, 40, 560, sBN, 1.0f, dy_mlp + 0, kS7Dtot, s.d_e_out_p, 560, 1.0f, dW_ep, 560, false);
    Gemm2D(s, true, false, 40, 560, sBN, 1.0f, dy_mlp + 40, kS7Dtot, s.d_e_out_m, 560, 1.0f, dW_em, 560, false);
    Gemm2D(s, false, false, sBN, 560, 40, 1.0f, dy_mlp + 0, kS7Dtot, s.stg[stage].d_W_e_out_p, 560, 0.0f, s.d_de_out_p, 560, false);
    Gemm2D(s, false, false, sBN, 560, 40, 1.0f, dy_mlp + 40, kS7Dtot, s.stg[stage].d_W_e_out_m, 560, 0.0f, s.d_de_out_m, 560, false);

    Gemm2D(s, true, false, 16, 96, sBN, 1.0f, dy_mlp + 80, kS7Dtot, s.d_o_out_p, 96, 1.0f, dW_op, 96, false);
    Gemm2D(s, true, false, 16, 96, sBN, 1.0f, dy_mlp + 96, kS7Dtot, s.d_o_out_m, 96, 1.0f, dW_om, 96, false);
    Gemm2D(s, false, false, sBN, 96, 16, 1.0f, dy_mlp + 80, kS7Dtot, s.stg[stage].d_W_o_out_p, 96, 0.0f, s.d_do_out_p, 96, false);
    Gemm2D(s, false, false, sBN, 96, 16, 1.0f, dy_mlp + 96, kS7Dtot, s.stg[stage].d_W_o_out_m, 96, 0.0f, s.d_do_out_m, 96, false);

    MlpPointwiseBwdKernel<float><<<row_blks, kS7Me + kS7Mo + kS7Moo, 0, s.stream>>>(
        stage, sBN, s.hcfg.phi4_huber_a, qp,
        s.d_e_in_p, s.d_e_in_m, s.d_o_in_p, s.d_o_in_m,
        s.d_de_out_p, s.d_de_out_m, s.d_do_out_p, s.d_do_out_m,
        s.d_de_in_p, s.d_de_in_m, s.d_do_in_p, s.d_do_in_m,
        StageParamPtr(grads, stage, S2L_cb_ce), StageParamPtr(grads, stage, S2L_cb_co),
        StageParamPtr(grads, stage, S2L_cb_kap_e), StageParamPtr(grads, stage, S2L_cb_kap_o));

    Gemm2D(s, true, false, 368, 40, sBN, 1.0f, s.d_de_in_p, 368, x_se_sub + 0, kS7Dtot, 1.0f, dWi_ep, 40, false);
    Gemm2D(s, true, false, 368, 40, sBN, 1.0f, s.d_de_in_m, 368, x_se_sub + 40, kS7Dtot, 1.0f, dWi_em, 40, false);
    Gemm2D(s, true, false, 112, 16, sBN, 1.0f, s.d_do_in_p, 112, x_se_sub + 80, kS7Dtot, 1.0f, dWi_op, 16, false);
    Gemm2D(s, true, false, 112, 16, sBN, 1.0f, s.d_do_in_m, 112, x_se_sub + 96, kS7Dtot, 1.0f, dWi_om, 16, false);

    Gemm2D(s, false, false, sBN, 40, 368, 1.0f, s.d_de_in_p, 368, s.stg[stage].d_W_e_in_p, 40, 0.0f, d_x_se_out + 0, kS7Dtot, false);
    Gemm2D(s, false, false, sBN, 40, 368, 1.0f, s.d_de_in_m, 368, s.stg[stage].d_W_e_in_m, 40, 0.0f, d_x_se_out + 40, kS7Dtot, false);
    Gemm2D(s, false, false, sBN, 16, 112, 1.0f, s.d_do_in_p, 112, s.stg[stage].d_W_o_in_p, 16, 0.0f, d_x_se_out + 80, kS7Dtot, false);
    Gemm2D(s, false, false, sBN, 16, 112, 1.0f, s.d_do_in_m, 112, s.stg[stage].d_W_o_in_m, 16, 0.0f, d_x_se_out + 96, kS7Dtot, false);
  }
}

// Stages 3..0 backward (SE -> Attn -> Local -> Damp) for cb <= 256 boards!
// Accumulates dW_qkv into s.d_dW_slab[82000..85839] with beta=1.0f (scattered ONCE!).
void CatcherPostMlpBwd(S7TrainerImpl& s, const DevBoardGeo& geo, int cb,
                       const float* qp, int stage, const float* X_in, const float* u_sub,
                       const float* m_sub, bool use_bf16, float* d_x_se,
                       float* dX_cur, float* du_sub, float* grads) {
  const int N = geo.N;
  const int BN = cb * N;
  const int n_warps_per_blk = 4;
  const int rms_blocks = (BN + n_warps_per_blk - 1) / n_warps_per_blk;
  const int row_blks = std::min(512, BN);
  const int row_blks_st = std::min(1024, BN);

  // 3) GlobalPool-SE + RMSNorm(cat_g2)
  float* d_nx2 = d_x_se;
  SeApplyScaleBwdKernel<<<cb, 112, 0, s.stream>>>(
      cb, N, s.d_se_pp, s.d_nx2, d_x_se, s.d_d_se_pp, s.d_d_se_pm, d_nx2);
  SeBiasGradKernel<<<kS7Cpp, 256, 0, s.stream>>>(cb, s.d_d_se_pp, StageParamPtr(grads, stage, S2L_se_bpp));

  Gemm2D(s, true, false, kS7Cpp, kS7SeR, cb, 1.0f, s.d_d_se_pp, kS7Cpp, s.d_se_hpp, kS7SeR, 1.0f, StageParamPtr(grads, stage, S2L_se_W2pp), kS7SeR, false);
  Gemm2D(s, false, false, cb, kS7SeR, kS7Cpp, 1.0f, s.d_d_se_pp, kS7Cpp, StageParamPtr(qp, stage, S2L_se_W2pp), kS7SeR, 0.0f, s.d_d_se_hpp, kS7SeR, false);
  Gemm2D(s, true, false, kS7SeR, kS7Cpp, cb, 1.0f, s.d_d_se_hpp, kS7SeR, s.d_ctx_pp, kS7Cpp, 1.0f, StageParamPtr(grads, stage, S2L_se_W1pp), kS7Cpp, false);
  Gemm2D(s, false, false, cb, kS7Cpp, kS7SeR, 1.0f, s.d_d_se_hpp, kS7SeR, StageParamPtr(qp, stage, S2L_se_W1pp), kS7Cpp, 0.0f, s.d_d_ctx_pp, kS7Cpp, false);

  Gemm2D(s, true, false, 40, kS7SePmR, cb, 1.0f, s.d_d_se_pm, 40, s.d_se_hpm, kS7SePmR, 1.0f, StageParamPtr(grads, stage, S2L_se_W2pm), kS7SePmR, false);
  Gemm2D(s, false, false, cb, kS7SePmR, 40, 1.0f, s.d_d_se_pm, 40, StageParamPtr(qp, stage, S2L_se_W2pm), kS7SePmR, 0.0f, s.d_d_se_hpm, kS7SePmR, false);
  Gemm2D(s, true, false, kS7SePmR, 40, cb, 1.0f, s.d_d_se_hpm, kS7SePmR, s.d_ctx_pm, 40, 1.0f, StageParamPtr(grads, stage, S2L_se_W1pm), 40, false);
  Gemm2D(s, false, false, cb, 40, kS7SePmR, 1.0f, s.d_d_se_hpm, kS7SePmR, StageParamPtr(qp, stage, S2L_se_W1pm), 40, 0.0f, s.d_d_ctx_pm, 40, false);

  SePoolBwdKernel<<<(BN * kS7Dtot + 255) / 256, 256, 0, s.stream>>>(
      cb, N, s.d_nx2, s.d_ctx_pp, s.d_d_ctx_pp, s.d_d_ctx_pm, d_nx2);

  RmsGammaGradKernel<kS7Dtot><<<row_blks, kS7Dtot, 0, s.stream>>>(
      BN, s.d_x2, s.d_inv_rms2, d_nx2, StageParamPtr(grads, stage, S2L_cat_g2));
  RmsNormBwdKernel<kS7Dtot><<<rms_blocks, n_warps_per_blk * 32, 0, s.stream>>>(
      BN, s.d_x2, StageParamPtr(qp, stage, S2L_cat_g2), s.d_inv_rms2, d_nx2, dX_cur);

  // 2) Even-Only Yukawa Attention + RMSNorm(cat_g3)
  float* dy_att = s.d_y_att;
  AttResBwdKernel<<<row_blks, kS7De, 0, s.stream>>>(
      stage, cb, N, qp, m_sub, s.d_y_att, dX_cur, dy_att,
      StageParamPtr(grads, stage, S2L_ls3), StageParamPtr(grads, stage, S2L_cat_dtc));

  const float* qkv_p = s.d_qkv_p;
  const float* qkv_m = s.d_qkv_p + size_t(BN) * 48;
  const float* o_sum = s.d_att_o_sum;
  const float* o_dif = s.d_att_o_sum + size_t(BN) * 32;
  float* d_o_sum = s.d_de_in_p;
  float* d_o_dif = s.d_de_in_p + size_t(BN) * 32;
  float* dqkv_p = s.d_d_qkv_p;
  float* dqkv_m = s.d_d_qkv_p + size_t(BN) * 48;
  float* dW_qp = s.d_dW_slab + 82000;
  float* dW_qm = dW_qp + 48 * 40;
  float* d_nx_e = s.d_nx_e;

  if (use_bf16) {
    const __nv_bfloat16* bf_pw_e = s.stg[stage].d_bf16_w + 80896;
    const __nv_bfloat16* bf_pw_o = s.stg[stage].d_bf16_w + 86656;
    const __nv_bfloat16* bf_qkv = s.stg[stage].d_bf16_w + 89728;
    const __nv_bfloat16* bf_woe = s.stg[stage].d_bf16_w + 93568;

    CastF32ToBf16Kernel<<<(BN * kS7De + 255) / 256, 256, 0, s.stream>>>(BN * kS7De, dy_att, s.d_bf16_a);
    CastF32ToBf16Kernel<<<(2 * BN * 32 + 255) / 256, 256, 0, s.stream>>>(2 * BN * 32, o_sum, s.d_bf16_b);
    Gemm2DBf16Batched2(s, true, false, 40, 32, BN, 1.0f,
                       s.d_bf16_a, kS7De, 40LL,
                       s.d_bf16_b, 32, int64_t(BN) * 32,
                       1.0f, StageParamPtr(grads, stage, S2L_att_Woe_pp), 32, 40LL * 32, false);
    Gemm2DBf16Batched2(s, false, false, BN, 32, 40, 1.0f,
                       s.d_bf16_a, kS7De, 40LL,
                       bf_woe, 32, 40LL * 32,
                       0.0f, d_o_sum, 32, int64_t(BN) * 32, false);

    FlashYukawaBwdKernel<<<cb * kS7Hp, 128, 0, s.stream>>>(
        stage, cb, N, qp, geo.d_rr, geo.d_yk_ca, geo.d_yk_cb, s.stg[stage].d_att_bias,
        qkv_p, qkv_m, o_sum, o_dif, s.d_att_lse,
        d_o_sum, d_o_dif, dqkv_p, dqkv_m,
        StageParamPtr(grads, stage, S2L_att_yk_b), StageParamPtr(grads, stage, S2L_att_yk_xi));

    CastF32ToBf16Kernel<<<(2 * BN * 48 + 255) / 256, 256, 0, s.stream>>>(2 * BN * 48, dqkv_p, s.d_bf16_a);
    CastF32ToBf16Kernel<<<(BN * kS7De + 255) / 256, 256, 0, s.stream>>>(BN * kS7De, s.d_nx_e, s.d_bf16_b);
    Gemm2DBf16Batched2(s, true, false, 48, 40, BN, 1.0f,
                       s.d_bf16_a, 48, int64_t(BN) * 48,
                       s.d_bf16_b, kS7De, 40LL,
                       1.0f, dW_qp, 40, 48LL * 40, false);
    Gemm2DBf16Batched2(s, false, false, BN, 40, 48, 1.0f,
                       s.d_bf16_a, 48, int64_t(BN) * 48,
                       bf_qkv, 40, 48LL * 40,
                       0.0f, d_nx_e + 0, kS7De, 40LL, false);

    RmsGammaGradKernel<kS7De><<<row_blks, kS7De, 0, s.stream>>>(
        BN, s.d_x1, s.d_inv_rms3, d_nx_e, StageParamPtr(grads, stage, S2L_cat_g3));
    RmsNormBwdKernel<kS7De><<<rms_blocks, n_warps_per_blk * 32, 0, s.stream>>>(
        BN, s.d_x1, StageParamPtr(qp, stage, S2L_cat_g3), s.d_inv_rms3, d_nx_e, dX_cur);

    // 1) Local DW + Dirac + PW + pw_diag + ls1 (native BF16 batched!)
    float* dy_loc = s.d_dx_tmp;
    LocalDiagResBwdKernel<<<row_blks, kS7Dtot, 0, s.stream>>>(
        stage, BN, qp, s.d_c_dw, s.d_y_loc, dX_cur, dy_loc,
        StageParamPtr(grads, stage, S2L_pw_diag), StageParamPtr(grads, stage, S2L_ls1), StageParamPtr(grads, stage, S2L_cat_dtc));

    const __nv_bfloat16* in_pp = reinterpret_cast<const __nv_bfloat16*>(s.d_loc_in_e);
    const __nv_bfloat16* in_mp = reinterpret_cast<const __nv_bfloat16*>(s.d_loc_in_o);
    __nv_bfloat16* din_pp = reinterpret_cast<__nv_bfloat16*>(s.d_d_loc_in_e);
    __nv_bfloat16* din_pm = din_pp + size_t(BN) * kS7InPwE;
    __nv_bfloat16* din_mp = reinterpret_cast<__nv_bfloat16*>(s.d_d_loc_in_o);
    __nv_bfloat16* din_mm = din_mp + size_t(BN) * kS7InPwO;

    CastF32ToBf16Kernel<<<(BN * kS7Dtot + 255) / 256, 256, 0, s.stream>>>(BN * kS7Dtot, dy_loc, s.d_bf16_a);
    Gemm2DBf16Batched2(s, true, false, kS7Deh, kS7InPwE, BN, 1.0f,
                       s.d_bf16_a + 0, kS7Dtot, 40LL,
                       in_pp, kS7InPwE, int64_t(BN) * kS7InPwE,
                       1.0f, StageParamPtr(grads, stage, S2L_pw_pp), kS7InPwE, 40LL * kS7InPwE, false);
    Gemm2DBf16Batched2(s, true, false, kS7Doh, kS7InPwO, BN, 1.0f,
                       s.d_bf16_a + 80, kS7Dtot, 16LL,
                       in_mp, kS7InPwO, int64_t(BN) * kS7InPwO,
                       1.0f, StageParamPtr(grads, stage, S2L_pw_mp), kS7InPwO, 16LL * kS7InPwO, false);

    Gemm2DBf16Batched2(s, false, false, BN, kS7InPwE, kS7Deh, 1.0f,
                       s.d_bf16_a + 0, kS7Dtot, 40LL,
                       bf_pw_e, kS7InPwE, 40LL * kS7InPwE,
                       0.0f, din_pp, kS7InPwE, int64_t(BN) * kS7InPwE, true);
    Gemm2DBf16Batched2(s, false, false, BN, kS7InPwO, kS7Doh, 1.0f,
                       s.d_bf16_a + 80, kS7Dtot, 16LL,
                       bf_pw_o, kS7InPwO, 16LL * kS7InPwO,
                       0.0f, din_mp, kS7InPwO, int64_t(BN) * kS7InPwO, true);

    LocalAddDiagToDinKernel<__nv_bfloat16><<<(BN * kS7Dtot + 255) / 256, 256, 0, s.stream>>>(
        BN, StageParamPtr(qp, stage, S2L_pw_diag), dy_loc, din_pp, din_pm, din_mp, din_mm);

    float* d_nx = s.d_dx_tmp;
    LocalStencilBwdKernel<__nv_bfloat16><<<row_blks_st, kS7Dtot, 0, s.stream>>>(
        stage, cb, N, geo.d_nb, s.d_nx, qp, din_pp, din_pm, din_mp, din_mm, d_nx, grads);
  } else {
    Gemm2D(s, true, false, 40, 32, BN, 1.0f, dy_att + 0, kS7De, o_sum, 32, 1.0f, StageParamPtr(grads, stage, S2L_att_Woe_pp), 32, false);
    Gemm2D(s, true, false, 40, 32, BN, 1.0f, dy_att + 40, kS7De, o_dif, 32, 1.0f, StageParamPtr(grads, stage, S2L_att_Woe_pm), 32, false);
    Gemm2D(s, false, false, BN, 32, 40, 1.0f, dy_att + 0, kS7De, StageParamPtr(qp, stage, S2L_att_Woe_pp), 32, 0.0f, d_o_sum, 32, false);
    Gemm2D(s, false, false, BN, 32, 40, 1.0f, dy_att + 40, kS7De, StageParamPtr(qp, stage, S2L_att_Woe_pm), 32, 0.0f, d_o_dif, 32, false);

    FlashYukawaBwdKernel<<<cb * kS7Hp, 128, 0, s.stream>>>(
        stage, cb, N, qp, geo.d_rr, geo.d_yk_ca, geo.d_yk_cb, s.stg[stage].d_att_bias,
        qkv_p, qkv_m, o_sum, o_dif, s.d_att_lse,
        d_o_sum, d_o_dif, dqkv_p, dqkv_m,
        StageParamPtr(grads, stage, S2L_att_yk_b), StageParamPtr(grads, stage, S2L_att_yk_xi));

    Gemm2D(s, true, false, 48, 40, BN, 1.0f, dqkv_p, 48, s.d_nx_e + 0, kS7De, 1.0f, dW_qp, 40, false);
    Gemm2D(s, true, false, 48, 40, BN, 1.0f, dqkv_m, 48, s.d_nx_e + 40, kS7De, 1.0f, dW_qm, 40, false);

    Gemm2D(s, false, false, BN, 40, 48, 1.0f, dqkv_p, 48, s.stg[stage].d_W_qkv_p, 40, 0.0f, d_nx_e + 0, kS7De, false);
    Gemm2D(s, false, false, BN, 40, 48, 1.0f, dqkv_m, 48, s.stg[stage].d_W_qkv_m, 40, 0.0f, d_nx_e + 40, kS7De, false);

    RmsGammaGradKernel<kS7De><<<row_blks, kS7De, 0, s.stream>>>(
        BN, s.d_x1, s.d_inv_rms3, d_nx_e, StageParamPtr(grads, stage, S2L_cat_g3));
    RmsNormBwdKernel<kS7De><<<rms_blocks, n_warps_per_blk * 32, 0, s.stream>>>(
        BN, s.d_x1, StageParamPtr(qp, stage, S2L_cat_g3), s.d_inv_rms3, d_nx_e, dX_cur);

    // 1) Local DW + Dirac + PW + pw_diag + ls1 (strict FP32!)
    float* dy_loc = s.d_dx_tmp;
    LocalDiagResBwdKernel<<<row_blks, kS7Dtot, 0, s.stream>>>(
        stage, BN, qp, s.d_c_dw, s.d_y_loc, dX_cur, dy_loc,
        StageParamPtr(grads, stage, S2L_pw_diag), StageParamPtr(grads, stage, S2L_ls1), StageParamPtr(grads, stage, S2L_cat_dtc));

    const float* in_pp = s.d_loc_in_e;
    const float* in_pm = in_pp + size_t(BN) * kS7InPwE;
    const float* in_mp = s.d_loc_in_o;
    const float* in_mm = in_mp + size_t(BN) * kS7InPwO;
    float* din_pp = s.d_d_loc_in_e;
    float* din_pm = din_pp + size_t(BN) * kS7InPwE;
    float* din_mp = s.d_d_loc_in_o;
    float* din_mm = din_mp + size_t(BN) * kS7InPwO;

    Gemm2D(s, true, false, kS7Deh, kS7InPwE, BN, 1.0f, dy_loc + 0, kS7Dtot, in_pp, kS7InPwE, 1.0f, StageParamPtr(grads, stage, S2L_pw_pp), kS7InPwE, false);
    Gemm2D(s, true, false, kS7Deh, kS7InPwE, BN, 1.0f, dy_loc + 40, kS7Dtot, in_pm, kS7InPwE, 1.0f, StageParamPtr(grads, stage, S2L_pw_pm), kS7InPwE, false);
    Gemm2D(s, true, false, kS7Doh, kS7InPwO, BN, 1.0f, dy_loc + 80, kS7Dtot, in_mp, kS7InPwO, 1.0f, StageParamPtr(grads, stage, S2L_pw_mp), kS7InPwO, false);
    Gemm2D(s, true, false, kS7Doh, kS7InPwO, BN, 1.0f, dy_loc + 96, kS7Dtot, in_mm, kS7InPwO, 1.0f, StageParamPtr(grads, stage, S2L_pw_mm), kS7InPwO, false);

    Gemm2D(s, false, false, BN, kS7InPwE, kS7Deh, 1.0f, dy_loc + 0, kS7Dtot, StageParamPtr(qp, stage, S2L_pw_pp), kS7InPwE, 0.0f, din_pp, kS7InPwE, false);
    Gemm2D(s, false, false, BN, kS7InPwE, kS7Deh, 1.0f, dy_loc + 40, kS7Dtot, StageParamPtr(qp, stage, S2L_pw_pm), kS7InPwE, 0.0f, din_pm, kS7InPwE, false);
    Gemm2D(s, false, false, BN, kS7InPwO, kS7Doh, 1.0f, dy_loc + 80, kS7Dtot, StageParamPtr(qp, stage, S2L_pw_mp), kS7InPwO, 0.0f, din_mp, kS7InPwO, false);
    Gemm2D(s, false, false, BN, kS7InPwO, kS7Doh, 1.0f, dy_loc + 96, kS7Dtot, StageParamPtr(qp, stage, S2L_pw_mm), kS7InPwO, 0.0f, din_mm, kS7InPwO, false);

    LocalAddDiagToDinKernel<float><<<(BN * kS7Dtot + 255) / 256, 256, 0, s.stream>>>(
        BN, StageParamPtr(qp, stage, S2L_pw_diag), dy_loc, din_pp, din_pm, din_mp, din_mm);

    float* d_nx = s.d_dx_tmp;
    LocalStencilBwdKernel<float><<<row_blks_st, kS7Dtot, 0, s.stream>>>(
        stage, cb, N, geo.d_nb, s.d_nx, qp, din_pp, din_pm, din_mp, din_mm, d_nx, grads);
  }

  float* d_nx = s.d_dx_tmp;
  RmsGammaGradKernel<kS7Dtot><<<row_blks, kS7Dtot, 0, s.stream>>>(
      BN, s.d_x0, s.d_inv_rms, d_nx, StageParamPtr(grads, stage, S2L_cat_g1));
  RmsNormBwdKernel<kS7Dtot><<<rms_blocks, n_warps_per_blk * 32, 0, s.stream>>>(
      BN, s.d_x0, StageParamPtr(qp, stage, S2L_cat_g1), s.d_inv_rms, d_nx, dX_cur);

  // 0) Damping backward IN-PLACE (zero cudaMemcpyAsync!)
  DampBwdKernel<<<row_blks, kS7Dtot, 0, s.stream>>>(
      BN, s.hcfg.eta_min, s.hcfg.eta_max, StageParamPtr(qp, stage, S2L_cat_eta),
      X_in, u_sub, dX_cur, du_sub, StageParamPtr(grads, stage, S2L_cat_eta));
  S7_CUDA_CHECK(cudaGetLastError());
}

void FlushCatcherDwSlab(S7TrainerImpl& s, int stage, float* grads) {
  const float* dW_ep = s.d_dW_slab + 0;
  const float* dW_em = dW_ep + 40 * 560;
  const float* dW_op = dW_em + 40 * 560;
  const float* dW_om = dW_op + 16 * 96;
  const float* dWi_ep = s.d_dW_slab + 48000;
  const float* dWi_em = dWi_ep + 368 * 40;
  const float* dWi_op = dWi_em + 368 * 40;
  const float* dWi_om = dWi_op + 112 * 16;
  const float* dW_qp = s.d_dW_slab + 82000;
  const float* dW_qm = dW_qp + 48 * 40;
  ScatterMlpOutGradKernel<<<(40 * 560 + 255) / 256, 256, 0, s.stream>>>(stage, dW_ep, dW_em, dW_op, dW_om, grads);
  ScatterMlpInGradKernel<<<(368 * 40 + 255) / 256, 256, 0, s.stream>>>(stage, dWi_ep, dWi_em, dWi_op, dWi_om, grads);
  ScatterQkvGradKernel<<<(48 * 40 + 255) / 256, 256, 0, s.stream>>>(stage, dW_qp, dW_qm, grads);
  S7_CUDA_CHECK(cudaGetLastError());
}

}  // namespace

// =============================================================================
// Public Cross-TU Dispatch Functions
// =============================================================================
void Gemm2D(S7TrainerImpl& s, bool transA, bool transB, int M, int N, int K,
            float alpha, const float* A, int lda, const float* B, int ldb,
            float beta, float* C, int ldc, bool use_bf16) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  const cublasOperation_t op_a = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t op_b = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
  S7_CUBLAS_CHECK(cublasGemmEx(
      s.cublas, op_b, op_a, N, M, K,
      &alpha, B, CUDA_R_32F, ldb,
      A, CUDA_R_32F, lda,
      &beta, C, CUDA_R_32F, ldc,
      use_bf16 ? CUBLAS_COMPUTE_32F_FAST_16BF : CUBLAS_COMPUTE_32F_PEDANTIC,
      use_bf16 ? CUBLAS_GEMM_DEFAULT_TENSOR_OP : CUBLAS_GEMM_DEFAULT));
}

void Gemm2DBf16(S7TrainerImpl& s, bool transA, bool transB, int M, int N, int K,
                float alpha, const __nv_bfloat16* A, int lda,
                const __nv_bfloat16* B, int ldb,
                float beta, void* C, int ldc, bool out_is_bf16) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  const cublasOperation_t op_a = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t op_b = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
  S7_CUBLAS_CHECK(cublasGemmEx(
      s.cublas, op_b, op_a, N, M, K,
      &alpha, B, CUDA_R_16BF, ldb,
      A, CUDA_R_16BF, lda,
      &beta, C, out_is_bf16 ? CUDA_R_16BF : CUDA_R_32F, ldc,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

void PrepareCatcherWeights(S7TrainerImpl& s, const DevBoardGeo& geo, const float* qp, int stage) {
  const int max_n = 40 * 560;
  PackCatcherWeightsKernel<<<(max_n + 255) / 256, 256, 0, s.stream>>>(
      stage, qp, s.stg[stage].d_W_qkv_p, s.stg[stage].d_W_qkv_m,
      s.stg[stage].d_W_e_in_p, s.stg[stage].d_W_e_in_m, s.stg[stage].d_W_o_in_p, s.stg[stage].d_W_o_in_m,
      s.stg[stage].d_W_e_out_p, s.stg[stage].d_W_e_out_m, s.stg[stage].d_W_o_out_p, s.stg[stage].d_W_o_out_m,
      s.stg[stage].d_bf16_w);
  const int nb = kS7Hp * geo.N * geo.N;
  BuildYukawaBiasKernel<<<(nb + 255) / 256, 256, 0, s.stream>>>(
      stage, geo.N, qp, geo.d_rr, geo.d_yk_ca, geo.d_yk_cb, s.stg[stage].d_att_bias);
  S7_CUDA_CHECK(cudaGetLastError());
}

void CatcherRelaxFwd(S7TrainerImpl& s, const DevBoardGeo& geo, int B, const float* qp, int stage,
                     const float* d_X_init, const float* d_u, const float* d_att_mask,
                     int kc, bool use_bf16, float* d_X_hist_out) {
  const int N = geo.N;
  const size_t stride = size_t(B) * N * kS7Dtot;
  if (d_X_hist_out != d_X_init) {
    S7_CUDA_CHECK(cudaMemcpyAsync(d_X_hist_out, d_X_init, stride * sizeof(float),
                                  cudaMemcpyDeviceToDevice, s.stream));
  }
  constexpr int kTileB = 512;
  constexpr int kMlpTileB = 128;  // BF16 e_in+e_out = 57.5 MB < 72 MiB L2!
  for (int t = 0; t < kc; ++t) {
    const float* X_in_t = d_X_hist_out + size_t(t) * stride;
    float* X_out_t = d_X_hist_out + size_t(t + 1) * stride;
    for (int b0 = 0; b0 < B; b0 += kTileB) {
      const int cb = std::min(kTileB, B - b0);
      const size_t off = size_t(b0) * N * kS7Dtot;
      CatcherPreMlpFwd(s, geo, cb, qp, stage, X_in_t + off, d_u + off,
                       d_att_mask ? (d_att_mask + b0) : nullptr, use_bf16);
      for (int s0 = 0; s0 < cb; s0 += kMlpTileB) {
        const int sb = std::min(kMlpTileB, cb - s0);
        const int sBN = sb * N;
        const size_t soff = size_t(s0) * N * kS7Dtot;
        CatcherMlpSubFwd(s, sBN, qp, stage, use_bf16, s.d_x_se + soff, s.d_y_mlp);
        MlpResFwdKernel<<<(sBN * kS7Dtot + 255) / 256, 256, 0, s.stream>>>(
            stage, sBN, s.hcfg.ls2_cap, qp, s.d_x2 + soff, s.d_y_mlp, X_out_t + off + soff);
      }
    }
  }
  S7_CUDA_CHECK(cudaGetLastError());
}

void CatcherRelaxBwd(S7TrainerImpl& s, const DevBoardGeo& geo, int B, const float* qp, int stage,
                     const float* d_X_hist, const float* d_u, const float* d_att_mask,
                     int kc, bool use_bf16, const float* d_dX_final,
                     float* d_dX_init_out, float* d_du_accum, float* grads) {
  const int N = geo.N;
  const size_t stride = size_t(B) * N * kS7Dtot;

  float* dX_cur_all = d_dX_init_out ? d_dX_init_out : s.d_dX_cur;
  if (dX_cur_all != d_dX_final) {
    S7_CUDA_CHECK(cudaMemcpyAsync(dX_cur_all, d_dX_final, stride * sizeof(float),
                                  cudaMemcpyDeviceToDevice, s.stream));
  }
  if (kc <= 0) return;
  S7_CUDA_CHECK(cudaMemsetAsync(s.d_dW_slab, 0, 86000 * sizeof(float), s.stream));

  // Outer tile cb=256 halves launch overhead for Local/Attn/SE;
  // Inner MLP sub-tile sb=128 + IN-PLACE dein keeps peak BF16 live set (57.5 MB) inside 72 MiB L2!
  constexpr int kTileB = 512;
  constexpr int kMlpTileB = 128;
  for (int t = kc - 1; t >= 0; --t) {
    const float* X_in_t = d_X_hist + size_t(t) * stride;
    for (int b0 = 0; b0 < B; b0 += kTileB) {
      const int cb = std::min(kTileB, B - b0);
      const size_t off = size_t(b0) * N * kS7Dtot;
      const float* X_in = X_in_t + off;
      const float* u_sub = d_u + off;
      const float* m_sub = d_att_mask ? (d_att_mask + b0) : nullptr;
      float* dX_cur = dX_cur_all + off;
      float* du_sub = d_du_accum + off;

      CatcherPreMlpFwd(s, geo, cb, qp, stage, X_in, u_sub, m_sub, use_bf16);

      for (int s0 = 0; s0 < cb; s0 += kMlpTileB) {
        const int sb = std::min(kMlpTileB, cb - s0);
        const int sBN = sb * N;
        const size_t soff = size_t(s0) * N * kS7Dtot;
        CatcherMlpSubFwd(s, sBN, qp, stage, use_bf16, s.d_x_se + soff, s.d_y_mlp);
        CatcherMlpSubBwd(s, sBN, qp, stage, use_bf16, s.d_x_se + soff, s.d_y_mlp,
                         dX_cur + soff, s.d_x_se + soff, grads);
      }

      CatcherPostMlpBwd(s, geo, cb, qp, stage, X_in, u_sub, m_sub, use_bf16, s.d_x_se, dX_cur, du_sub, grads);
    }
  }
  FlushCatcherDwSlab(s, stage, grads);
}

void CatcherCfpFwdBwd(S7TrainerImpl& s, const DevBoardGeo& geo, int B, const float* qp, int stage,
                      const float* d_X_cold, const float* d_u, const float* d_sw,
                      float weight, bool use_bf16,
                      float* d_dX_cur_accum, float* d_du_accum, float* grads,
                      float* d_cfp_scalar_out, float* d_X_next_out) {
  // ZERO-RECOMPUTE fused 1-tick Catcher Fixed-Point forward + loss + backward!
  const int N = geo.N;
  const int per_b = N * kS7Dtot;
  const int total_elems = B * per_b;
  constexpr int kTileB = 512;
  constexpr int kMlpTileB = 128;

  S7_CUDA_CHECK(cudaMemsetAsync(s.d_dW_slab, 0, 86000 * sizeof(float), s.stream));
  for (int b0 = 0; b0 < B; b0 += kTileB) {
    const int cb = std::min(kTileB, B - b0);
    const int cb_elems = cb * per_b;
    const size_t off = size_t(b0) * per_b;
    const float* X_in = d_X_cold + off;
    const float* u_sub = d_u + off;
    float* dX_cfp_tile = s.d_cfp_xnext;  // [cb * N * 112]

    CatcherPreMlpFwd(s, geo, cb, qp, stage, X_in, u_sub, nullptr, use_bf16);

    for (int s0 = 0; s0 < cb; s0 += kMlpTileB) {
      const int sb = std::min(kMlpTileB, cb - s0);
      const int sBN = sb * N;
      const int s_elems = sBN * kS7Dtot;
      const size_t soff = size_t(s0) * per_b;
      float* X_next_sub = d_X_next_out ? (d_X_next_out + off + soff) : s.d_dx_tmp;

      CatcherMlpSubFwd(s, sBN, qp, stage, use_bf16, s.d_x_se + soff, s.d_y_mlp);
      MlpResFwdKernel<<<(s_elems + 255) / 256, 256, 0, s.stream>>>(
          stage, sBN, s.hcfg.ls2_cap, qp, s.d_x2 + soff, s.d_y_mlp, X_next_sub);
      CfpTileLossFwdBwdKernel<<<(s_elems + 255) / 256, 256, 0, s.stream>>>(
          s_elems, total_elems, per_b, weight,
          d_sw ? (d_sw + b0 + s0) : nullptr,
          X_next_sub, X_in + soff,
          dX_cfp_tile + soff, d_dX_cur_accum + off + soff, d_cfp_scalar_out);
      CatcherMlpSubBwd(s, sBN, qp, stage, use_bf16, s.d_x_se + soff, s.d_y_mlp,
                       dX_cfp_tile + soff, s.d_x_se + soff, grads);
    }

    CatcherPostMlpBwd(s, geo, cb, qp, stage, X_in, u_sub, nullptr, use_bf16, s.d_x_se,
                      dX_cfp_tile, d_du_accum + off, grads);
    AddSliceArraysKernel<<<(cb_elems + 255) / 256, 256, 0, s.stream>>>(
        cb_elems, dX_cfp_tile, d_dX_cur_accum + off);
  }
  FlushCatcherDwSlab(s, stage, grads);
  S7_CUDA_CHECK(cudaGetLastError());
}

void CatcherRhoHingeFwdBwd(S7TrainerImpl& s, const DevBoardGeo& geo, int B_rho, const float* qp, int stage,
                           const float* d_X_cold, const float* d_X_prev, const float* d_u,
                           const float* d_sw, float weight, float target, uint64_t rng_seed,
                           int power_iters, const float* d_v_fixed, float* grads,
                           float* d_rho_loss_out, float* d_rho_max_out,
                           double* h_fp64_loss_out) {
  if (B_rho <= 0 || target <= 0.0f) return;
  const int per_b = geo.N * kS7Dtot;
  const size_t stride_r = size_t(B_rho) * per_b;
  const int total_r = int(stride_r);

  // Uses 9/10 scratch slots inside s.d_warm_u_save + 2 slots inside s.d_warm_XA_save (both 100% free during Cold!).
  float* buf_Y0      = s.d_warm_u_save + 0 * stride_r;  // reused as buf_Yplus after power iter!
  float* buf_V       = s.d_warm_u_save + 1 * stride_r;
  float* buf_Xplus   = s.d_warm_u_save + 2 * stride_r;
  float* buf_Xminus  = s.d_warm_u_save + 3 * stride_r;
  float* buf_Yminus  = s.d_warm_u_save + 4 * stride_r;
  float* buf_dYplus  = s.d_warm_u_save + 5 * stride_r;
  float* buf_dYminus = s.d_warm_u_save + 6 * stride_r;
  float* buf_dX_ig   = s.d_warm_u_save + 7 * stride_r;
  float* buf_du_ig   = s.d_warm_u_save + 8 * stride_r;
  float* hist_tmp    = s.d_warm_XA_save;  // 2 slots [0..1] for 1-tick CatcherRelaxFwd

  const float* v_dir = buf_V;
  if (d_v_fixed != nullptr) {
    v_dir = d_v_fixed;
  } else {
    // 1) Seed unit direction from (X_cold - X_prev) + isotropic Rademacher, then power-iterate in strict FP32!
    InitRhoVecKernel<<<B_rho, 256, 0, s.stream>>>(B_rho, per_b, d_X_cold, d_X_prev, rng_seed, buf_V);
    if (power_iters > 0) {
      CatcherRelaxFwd(s, geo, B_rho, qp, stage, d_X_cold, d_u, nullptr, 1, /*use_bf16=*/false, hist_tmp);
      S7_CUDA_CHECK(cudaMemcpyAsync(buf_Y0, hist_tmp + stride_r, stride_r * sizeof(float),
                                    cudaMemcpyDeviceToDevice, s.stream));
      for (int it = 0; it < power_iters; ++it) {
        AddScaledPairKernel<<<(total_r + 255) / 256, 256, 0, s.stream>>>(
            total_r, d_X_cold, buf_V, kRhoFdEps, buf_Xplus, nullptr);
        CatcherRelaxFwd(s, geo, B_rho, qp, stage, buf_Xplus, d_u, nullptr, 1, /*use_bf16=*/false, hist_tmp);
        RhoPowerStepNormKernel<<<B_rho, 256, 0, s.stream>>>(B_rho, per_b, hist_tmp + stride_r, buf_Y0, buf_V);
      }
    }
  }

  // 2) Exact Differentiable Central-Difference Contraction Hinge in strict FP32:
  //    rho_b = ||F(X_cold + eps*v; u) - F(X_cold - eps*v; u)||_2 / (2*eps), L = mean_b(w_b * max(0, rho_b - target)^2)
  float* buf_Yplus = buf_Y0;
  AddScaledPairKernel<<<(total_r + 255) / 256, 256, 0, s.stream>>>(
      total_r, d_X_cold, v_dir, kRhoFdEps, buf_Xplus, buf_Xminus);

  CatcherRelaxFwd(s, geo, B_rho, qp, stage, buf_Xplus, d_u, nullptr, 1, /*use_bf16=*/false, hist_tmp);
  S7_CUDA_CHECK(cudaMemcpyAsync(buf_Yplus, hist_tmp + stride_r, stride_r * sizeof(float),
                                cudaMemcpyDeviceToDevice, s.stream));
  CatcherRelaxFwd(s, geo, B_rho, qp, stage, buf_Xminus, d_u, nullptr, 1, /*use_bf16=*/false, hist_tmp);
  S7_CUDA_CHECK(cudaMemcpyAsync(buf_Yminus, hist_tmp + stride_r, stride_r * sizeof(float),
                                cudaMemcpyDeviceToDevice, s.stream));

  RhoCentralHingeGradKernel<<<B_rho, 256, 0, s.stream>>>(
      B_rho, per_b, kRhoFdEps, weight, target, d_sw,
      buf_Yplus, buf_Yminus, buf_dYplus, buf_dYminus,
      d_rho_loss_out, d_rho_max_out);

  if (h_fp64_loss_out != nullptr) {
    std::vector<float> h_yp(stride_r), h_ym(stride_r), h_sw(size_t(B_rho), 1.0f);
    S7_CUDA_CHECK(cudaMemcpyAsync(h_yp.data(), buf_Yplus, stride_r * sizeof(float), cudaMemcpyDeviceToHost, s.stream));
    S7_CUDA_CHECK(cudaMemcpyAsync(h_ym.data(), buf_Yminus, stride_r * sizeof(float), cudaMemcpyDeviceToHost, s.stream));
    if (d_sw != nullptr) {
      S7_CUDA_CHECK(cudaMemcpyAsync(h_sw.data(), d_sw, size_t(B_rho) * sizeof(float), cudaMemcpyDeviceToHost, s.stream));
    }
    S7_CUDA_CHECK(cudaStreamSynchronize(s.stream));
    double loss_sum = 0.0;
    for (int b = 0; b < B_rho; ++b) {
      double n2 = 0.0;
      for (int i = 0; i < per_b; ++i) {
        const double d = double(h_yp[size_t(b) * per_b + i]) - double(h_ym[size_t(b) * per_b + i]);
        n2 += d * d;
      }
      const double rho_b = std::sqrt(n2) / (2.0 * double(kRhoFdEps));
      if (rho_b > double(target)) {
        const double exc = rho_b - double(target);
        loss_sum += double(h_sw[b]) * exc * exc;
      }
    }
    *h_fp64_loss_out = double(weight) * loss_sum / double(B_rho);
  }

  // Exact operator backward wrt ALL 49 stage parameters via audited CatcherRelaxBwd (kc=1, strict FP32!)
  S7_CUDA_CHECK(cudaMemsetAsync(buf_du_ig, 0, stride_r * sizeof(float), s.stream));
  CatcherRelaxBwd(s, geo, B_rho, qp, stage, buf_Xplus, d_u, nullptr, 1, /*use_bf16=*/false,
                  buf_dYplus, buf_dX_ig, buf_du_ig, grads);
  CatcherRelaxBwd(s, geo, B_rho, qp, stage, buf_Xminus, d_u, nullptr, 1, /*use_bf16=*/false,
                  buf_dYminus, buf_dX_ig, buf_du_ig, grads);
  S7_CUDA_CHECK(cudaGetLastError());
}

void ReadoutFwd(S7TrainerImpl& s, int B, int N, const uint8_t* d_ct, const float* qp,
                const float* d_X, float val_drop, uint64_t rng_seed,
                float* d_lg_out, float* d_val_out, float* d_mar_out,
                float* d_sv_out, float* d_sm_out) {
  const int BN = B * N;
  const int n_warps = 4;
  RmsNormFwdKernel<kS7Dtot><<<(BN + n_warps - 1) / n_warps, n_warps * 32, 0, s.stream>>>(
      BN, d_X, ParamPtr(qp, P_gf), s.d_ro_nx, s.d_ro_inv_rms);
  ReadoutPoolZFwdKernel<<<B, 128, 0, s.stream>>>(B, N, d_ct, s.d_ro_nx, s.d_ro_z);

  Gemm2D(s, false, true, B, kS7Pr, kS7Z, 1.0f, s.d_ro_z, kS7Z, ParamPtr(qp, P_p_V), kS7Z, 0.0f, s.d_ro_vz, kS7Pr, false);
  Gemm2D(s, false, true, BN, kS7Pr, kS7De, 1.0f, s.d_ro_nx, kS7Dtot, ParamPtr(qp, P_p_U), kS7De, 0.0f, s.d_ro_une, kS7Pr, false);

  ReadoutLogitsAndValFwdKernel<<<B, 128, 0, s.stream>>>(
      B, N, d_ct, qp, s.d_ro_nx, s.d_ro_z, s.d_ro_vz, s.d_ro_une,
      val_drop, rng_seed, d_lg_out, s.d_ro_pp, s.d_ro_zval, s.d_ro_drop,
      d_val_out, d_mar_out, d_sv_out, d_sm_out);
  S7_CUDA_CHECK(cudaGetLastError());
}

void ReadoutBwd(S7TrainerImpl& s, int B, int N, const uint8_t* d_ct, const float* qp,
                const float* d_X, const float* d_d_lg, const float* d_d_val,
                const float* d_d_mar, const float* d_d_sv_extra,
                float* d_dX_out, float* grads) {
  (void)d_ct;
  const int BN = B * N;
  const int n_warps = 4;
  // Note: uses s.d_ro_nx, s.d_ro_inv_rms, s.d_ro_z, s.d_ro_vz, s.d_ro_une, s.d_ro_pp, s.d_ro_zval, s.d_ro_drop, s.d_val, s.d_mar
  // saved by the immediately preceding ReadoutFwd call!
  float* d_lg_tot = s.d_de_in_p;  // scratch [BN]
  ReadoutHeadsBwdKernel<<<B, 128, 0, s.stream>>>(
      B, N, qp, s.d_val, s.d_mar, s.d_ro_zval, s.d_ro_drop, s.d_ro_pp, s.d_ro_nx,
      d_d_val, d_d_mar, d_d_sv_extra, d_d_lg, d_lg_tot, s.d_d_ro_zval,
      ParamPtr(grads, P_h_wv), ParamPtr(grads, P_h_bv),
      ParamPtr(grads, P_h_wm), ParamPtr(grads, P_h_bm));

  float* d_nx = s.d_dx_tmp;  // [BN, 112]
  ReadoutLogitsBwdKernel<<<B, 128, 0, s.stream>>>(
      B, N, qp, s.d_ro_nx, s.d_ro_vz, s.d_ro_une, s.d_ro_pp, d_lg_tot, s.d_d_ro_zval,
      s.d_d_ro_une, s.d_d_ro_vz, d_nx, ParamPtr(grads, P_p_w), ParamPtr(grads, P_p_b));

  // p_U and p_V grads + input grads
  Gemm2D(s, true, false, kS7Pr, kS7De, BN, 1.0f, s.d_d_ro_une, kS7Pr, s.d_ro_nx, kS7Dtot, 1.0f, ParamPtr(grads, P_p_U), kS7De, false);
  Gemm2D(s, false, false, BN, kS7De, kS7Pr, 1.0f, s.d_d_ro_une, kS7Pr, ParamPtr(qp, P_p_U), kS7De, 1.0f, d_nx, kS7Dtot, false);

  Gemm2D(s, true, false, kS7Pr, kS7Z, B, 1.0f, s.d_d_ro_vz, kS7Pr, s.d_ro_z, kS7Z, 1.0f, ParamPtr(grads, P_p_V), kS7Z, false);
  Gemm2D(s, false, false, B, kS7Z, kS7Pr, 1.0f, s.d_d_ro_vz, kS7Pr, ParamPtr(qp, P_p_V), kS7Z, 0.0f, s.d_d_ro_z, kS7Z, false);

  ReadoutPoolZBwdKernel<<<(BN * kS7Dtot + 255) / 256, 256, 0, s.stream>>>(
      B, N, s.d_ro_nx, s.d_ro_z, s.d_d_ro_z, s.d_d_ro_zval, d_nx);

  S7_CUDA_CHECK(cudaMemsetAsync(d_dX_out, 0, size_t(BN) * kS7Dtot * sizeof(float), s.stream));
  RmsGammaGradKernel<kS7Dtot><<<std::min(256, BN), kS7Dtot, 0, s.stream>>>(
      BN, d_X, s.d_ro_inv_rms, d_nx, ParamPtr(grads, P_gf));
  RmsNormBwdKernel<kS7Dtot><<<(BN + n_warps - 1) / n_warps, n_warps * 32, 0, s.stream>>>(
      BN, d_X, ParamPtr(qp, P_gf), s.d_ro_inv_rms, d_nx, d_dX_out);
  S7_CUDA_CHECK(cudaGetLastError());
}

void ComputeMainLossesFwdBwd(S7TrainerImpl& s, int B, int N,
                             const uint8_t* d_ct, const uint16_t* d_pol_f16,
                             const float* d_val_t, const float* d_vraw_t,
                             const float* d_mar_t, const float* d_sw,
                             const float* d_lg, const float* d_val,
                             const float* d_mar, const float* d_sv,
                             float loss_scale, float lam_mar, float lam_vbce, float lam_leg,
                             float* d_d_lg, float* d_d_val, float* d_d_mar, float* d_d_sv,
                             float* d_loss_acc) {
  MainLossFwdBwdKernel<<<B, 128, 0, s.stream>>>(
      B, N, d_ct, d_pol_f16, d_val_t, d_vraw_t, d_mar_t, d_sw,
      d_lg, d_val, d_mar, d_sv, loss_scale, lam_mar, lam_vbce, lam_leg,
      d_d_lg, d_d_val, d_d_mar, d_d_sv, d_loss_acc);
  S7_CUDA_CHECK(cudaGetLastError());
}

void ComputeAuxLossesFwdBwd(S7TrainerImpl& s, int B, int N,
                            const uint16_t* d_pol_f16, const float* d_val_t,
                            const float* d_vraw_t, const float* d_mar_t, const float* d_sw,
                            float weight, float lam_mar, float lam_vbce,
                            float* d_d_lg_a, float* d_d_val_a,
                            float* d_d_mar_a, float* d_d_sv_a, float* d_aux_kl_acc) {
  MainLossFwdBwdKernel<<<B, 128, 0, s.stream>>>(
      B, N, nullptr, d_pol_f16, d_val_t, d_vraw_t, d_mar_t, d_sw,
      s.d_aux_lg, s.d_aux_val, s.d_aux_mar, s.d_aux_sv,
      weight, lam_mar, lam_vbce, 0.0f,
      d_d_lg_a, d_d_val_a, d_d_mar_a, d_d_sv_a, d_aux_kl_acc);
  S7_CUDA_CHECK(cudaGetLastError());
}

void ComputeWarmLossesFwdBwd(S7TrainerImpl& s, int nw, int N,
                             const uint16_t* d_pol_f16, const float* d_val_t,
                             const float* d_vraw_t, const float* d_mar_t,
                             const float* d_sw, const uint8_t* d_ok,
                             const float* d_lg_w, const float* d_val_w,
                             const float* d_mar_w, const float* d_sv_w,
                             const float* d_Q_w, const float* d_XA_w, const float* d_X_w,
                             const ColdDetachedCache& ref,
                             float loss_scale, float lam_mar, float lam_vbce,
                             float w_warm, float w_cons,
                             float* d_d_lg_w, float* d_d_val_w,
                             float* d_d_mar_w, float* d_d_sv_w,
                             float* d_dQ_w, float* d_dXA_w, float* d_dX_w, float* d_loss_out) {
  // Count valid ok samples to compute exact 1 / max(1, sum(ok))
  int* d_cnt = reinterpret_cast<int*>(s.d_loss_acc + 12);
  CountOkKernel<<<1, 256, 0, s.stream>>>(nw, d_ok, d_cnt);
  int h_cnt = 1;
  S7_CUDA_CHECK(cudaMemcpyAsync(&h_cnt, d_cnt, sizeof(int), cudaMemcpyDeviceToHost, s.stream));
  S7_CUDA_CHECK(cudaStreamSynchronize(s.stream));
  const float inv_denom = 1.0f / float(std::max(1, h_cnt));

  WarmLossFwdBwdKernel<<<nw, 128, 0, s.stream>>>(
      nw, N, d_pol_f16, d_val_t, d_vraw_t, d_mar_t, d_sw, d_ok,
      d_lg_w, d_val_w, d_mar_w, d_sv_w, d_Q_w, d_XA_w, d_X_w,
      ref.d_lg_c, ref.d_v_c, ref.d_Q_c, ref.d_XA_c, ref.d_X_c,
      inv_denom, loss_scale, lam_mar, lam_vbce, w_warm, w_cons,
      d_d_lg_w, d_d_val_w, d_d_mar_w, d_d_sv_w, d_dQ_w, d_dXA_w, d_dX_w, d_loss_out);
  S7_CUDA_CHECK(cudaGetLastError());
}

void GenerateWarmBoardsDevice(int B, int N, const uint8_t* d_ct, int hops,
                              uint64_t seed, uint8_t* d_boards_out, uint8_t* d_ok_out,
                              cudaStream_t stream) {
  GenerateWarmBoardsKernel<<<(B + 127) / 128, 128, 0, stream>>>(
      B, N, hops, seed, d_ct, d_boards_out, d_ok_out);
  S7_CUDA_CHECK(cudaGetLastError());
}

}  // namespace s7train
