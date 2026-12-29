// =============================================================================
// s7_train_optim.cu -- Pure CUDA/PTX 38/38 QLoRA_NF4 (g=32, 4-step MSE-opt s*)
//                      + INT8/FP16-Readout STE QAT + 60-Mat Pure CUDA Muon (NS5)
//                      + Fused AdamW + EMA + S7CudaTrainer Dual-Stage Cascade
//                      Orchestration (ZERO PyTorch!)
// =============================================================================
#include "s7_train_common.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace s7train {

namespace {

// Exact Dettmers QLoRA NF4 codebook & midpoints in constant memory
__device__ __constant__ float c_nf4_lut[16] = {
    -1.0f,
    -0.6961928009986877f,
    -0.5250730514526367f,
    -0.39491748809814453f,
    -0.28444138169288635f,
    -0.18477343022823334f,
    -0.09105003625154495f,
     0.0f,
     0.07958029955625534f,
     0.16093020141124725f,
     0.24611230194568634f,
     0.33791524171829224f,
     0.44070982933044434f,
     0.5626170039176941f,
     0.7229568362236023f,
     1.0f,
};

__device__ __constant__ float c_nf4_mid[15] = {
    -0.8480964004993439f,
    -0.6106329262256622f,
    -0.4599952697753906f,
    -0.33967943489551544f,
    -0.23460740996045985f,
    -0.13791173323988914f,
    -0.045525018125772476f,
     0.03979014977812767f,
     0.1202552504837513f,
     0.2035212516784668f,
     0.2920137718319893f,
     0.3893125355243683f,
     0.5016634166240692f,
     0.6427869200706482f,
     0.8614784181118011f,
};

// =============================================================================
// 1. Pure CUDA QLoRA_NF4 (1 warp = 32 lanes == 1 NF4 group!), INT8, & FP16 QAT
// =============================================================================
__device__ __forceinline__ int Nf4Bucketize(float x) {
  int lo = 0, hi = 15;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (x > c_nf4_mid[mid]) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

__global__ void QuantNf4WarpKernel(const float* __restrict__ src,
                                   float* __restrict__ dst,
                                   int n_groups, int n_opt_steps) {
  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (warp_id >= n_groups) return;

  const int pos = warp_id * 32 + lane;
  const float w = src[pos];

  float s = fabsf(w);
  for (int off = 16; off > 0; off >>= 1) {
    s = fmaxf(s, __shfl_xor_sync(0xFFFFFFFFu, s, off));
  }

  for (int it = 0; it < n_opt_steps; ++it) {
    const float s_nz = fmaxf(s, 1e-7f);
    const float inv_s = __fdiv_rn(1.0f, s_nz);
    const int idx = Nf4Bucketize(w * inv_s);
    const float q = c_nf4_lut[idx];
    const float prod_wq = w * q;
    const float prod_qq = q * q;
    float num = 0.0f, den = 0.0f;
    for (int k = 0; k < 32; ++k) {
      const float wqk = __shfl_sync(0xFFFFFFFFu, prod_wq, k);
      const float qqk = __shfl_sync(0xFFFFFFFFu, prod_qq, k);
      if (lane == 0) { num += wqk; den += qqk; }
    }
    if (lane == 0) s = fmaxf(num / fmaxf(den, 1e-12f), 0.0f);
    s = __shfl_sync(0xFFFFFFFFu, s, 0);
  }

  const __half s_h = __float2half_rn(s);
  const float s_deq = __half2float(s_h);
  if (s_deq == 0.0f) {
    dst[pos] = 0.0f;
  } else {
    const float s_nz = fmaxf(s_deq, 1e-7f);
    const float inv_s = __fdiv_rn(1.0f, s_nz);
    const int idx = Nf4Bucketize(w * inv_s);
    dst[pos] = c_nf4_lut[idx] * s_deq;
  }
}

__global__ void QuantInt8RowKernel(const float* __restrict__ src,
                                   float* __restrict__ dst,
                                   int rows, int cols) {
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  if (r >= rows) return;
  const float* sr = src + size_t(r) * cols;
  float* dr = dst + size_t(r) * cols;

  float mx = 0.0f;
  for (int c = tid; c < cols; c += blockDim.x) {
    mx = fmaxf(mx, fabsf(sr[c]));
  }
  for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xFFFFFFFFu, mx, off));
  __shared__ float sm[4];
  if ((tid & 31) == 0) sm[tid >> 5] = mx;
  __syncthreads();
  __shared__ float s_val;
  if (tid == 0) {
    const float amax = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    const float s_raw = fmaxf(amax / 127.0f, 1e-8f);
    const float s16 = __half2float(__float2half_rn(s_raw));
    s_val = fmaxf(s16, 1e-8f);
  }
  __syncthreads();

  const float s = s_val;
  for (int c = tid; c < cols; c += blockDim.x) {
    const float v = __fdiv_rn(sr[c], s);
    const float q = fminf(fmaxf(rintf(v), -127.0f), 127.0f);
    dr[c] = q * s;
  }
}

__global__ void QuantFp16Kernel(const float* __restrict__ src,
                                float* __restrict__ dst, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __half2float(__float2half_rn(src[i]));
}

// =============================================================================
// 2. Pure CUDA Global Grad-Norm, Clip, 60-Mat Muon (NS5), Fused AdamW, & EMA
// =============================================================================
__global__ void SumSqKernel(int n, const float* __restrict__ g, float* __restrict__ acc) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  float v = (idx < n) ? g[idx] : 0.0f;
  float s = v * v;
  for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, off);
  if ((threadIdx.x & 31) == 0 && s != 0.0f) atomicAdd(acc, s);
}

__global__ void ScaleVecKernel(int n, float scale, float* __restrict__ g) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) g[idx] *= scale;
}

__global__ void AdamWSliceKernel(int n, float* __restrict__ p,
                                 const float* __restrict__ g,
                                 float* __restrict__ m,
                                 float* __restrict__ v,
                                 float lr, float wd, float bc1_inv, float bc2_inv) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float gi = g[i];
  const float mi = 0.9f * m[i] + 0.1f * gi;
  const float vi = 0.99f * v[i] + 0.01f * gi * gi;
  m[i] = mi;
  v[i] = vi;
  float pi = p[i];
  if (wd > 0.0f) pi *= (1.0f - lr * wd);
  const float mhat = mi * bc1_inv;
  const float vhat = vi * bc2_inv;
  pi -= lr * mhat / (sqrtf(vhat) + 1e-8f);
  p[i] = pi;
}

struct MuonMatDesc {
  int offset;
  int rows;
  int cols;
};

__global__ void MuonNs5AllMatsKernel(int n_mats,
                                     const MuonMatDesc* __restrict__ descs,
                                     float* __restrict__ params,
                                     const float* __restrict__ grads,
                                     float* __restrict__ bufs,
                                     float* __restrict__ work_all,
                                     float lr_muon, float wd, float beta_m) {
  // 1 CTA per Muon matrix (60 CTAs total!), 256 threads/CTA!
  // Max R_eff = min(rows, cols) <= 80, max C_eff = max(rows, cols) <= 195!
  const int mid = blockIdx.x;
  if (mid >= n_mats) return;
  const int tid = threadIdx.x;

  const int off = descs[mid].offset;
  const int rows = descs[mid].rows;
  const int cols = descs[mid].cols;
  const bool trans = (rows > cols);
  const int R = trans ? cols : rows;
  const int C = trans ? rows : cols;
  const int RC = R * C;

  float* p = params + off;
  const float* g = grads + off;
  float* buf = bufs + off;
  float* X = work_all + size_t(mid) * 32768;
  float* Xn = X + 16384;

  extern __shared__ float smem[];
  float* A = smem;            // [80 * 80]
  float* Bmat = smem + 6400;  // [80 * 80]

  float sq = 0.0f;
  for (int idx = tid; idx < RC; idx += blockDim.x) {
    const int r = idx / C, c = idx - r * C;
    const int p_idx = trans ? (c * cols + r) : (r * cols + c);
    const float gi = g[p_idx];
    const float bi = beta_m * buf[p_idx] + gi;
    buf[p_idx] = bi;
    const float xv = gi + beta_m * bi;
    X[idx] = xv;
    sq = fmaf(xv, xv, sq);
  }
  for (int o = 16; o > 0; o >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, o);
  __shared__ float s_red[8];
  if ((tid & 31) == 0) s_red[tid >> 5] = sq;
  __syncthreads();
  __shared__ float s_nrm;
  if (tid == 0) {
    float tot = 0.0f;
    for (int w = 0; w < 8; ++w) tot += s_red[w];
    s_nrm = sqrtf(tot);
  }
  __syncthreads();

  if (s_nrm < 1e-12f) {
    if (wd > 0.0f) {
      const float decay = 1.0f - lr_muon * wd;
      for (int i = tid; i < RC; i += blockDim.x) p[i] *= decay;
    }
    return;
  }

  const float inv_nrm = 1.0f / (s_nrm + 1e-7f);
  for (int i = tid; i < RC; i += blockDim.x) X[i] *= inv_nrm;
  __syncthreads();

  constexpr float a_ns = 3.4445f;
  constexpr float b_ns = -4.7750f;
  constexpr float c_ns = 2.0315f;

  for (int st = 0; st < 5; ++st) {
    for (int idx = tid; idx < R * R; idx += blockDim.x) {
      const int i = idx / R, j = idx - i * R;
      const float* xi = X + i * C;
      const float* xj = X + j * C;
      float s = 0.0f;
      for (int k = 0; k < C; ++k) s = fmaf(xi[k], xj[k], s);
      A[idx] = s;
    }
    __syncthreads();

    for (int idx = tid; idx < R * R; idx += blockDim.x) {
      const int i = idx / R, j = idx - i * R;
      float a2 = 0.0f;
      for (int k = 0; k < R; ++k) a2 = fmaf(A[i * R + k], A[k * R + j], a2);
      Bmat[idx] = fmaf(b_ns, A[idx], c_ns * a2);
    }
    __syncthreads();

    for (int idx = tid; idx < RC; idx += blockDim.x) {
      const int i = idx / C, j = idx - i * C;
      float bx = 0.0f;
      const float* bi = Bmat + i * R;
      for (int k = 0; k < R; ++k) bx = fmaf(bi[k], X[k * C + j], bx);
      Xn[idx] = fmaf(a_ns, X[idx], bx);
    }
    __syncthreads();
    for (int idx = tid; idx < RC; idx += blockDim.x) X[idx] = Xn[idx];
    __syncthreads();
  }

  const float sc = 0.2f * sqrtf(fmaxf(1.0f, float(rows) / float(cols)));
  const float step_sz = lr_muon * sc;
  const float decay = (wd > 0.0f) ? (1.0f - lr_muon * wd) : 1.0f;
  for (int idx = tid; idx < RC; idx += blockDim.x) {
    const int r = idx / C, c = idx - r * C;
    const int p_idx = trans ? (c * cols + r) : (r * cols + c);
    p[p_idx] = p[p_idx] * decay - step_sz * X[idx];
  }
}

__global__ void EmaUpdateKernel(int n, float decay, const float* __restrict__ p, float* __restrict__ ema) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) ema[i] = decay * ema[i] + (1.0f - decay) * p[i];
}

__global__ void FillAttMaskKernel(int B, float att_drop, uint64_t seed, float* __restrict__ mask) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= B) return;
  if (att_drop <= 0.0f) {
    mask[b] = 1.0f;
  } else {
    uint64_t x = seed ^ (uint64_t(b + 1) * 0x9E3779B97F4A7C15ULL);
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x = x ^ (x >> 31);
    const float u = float(x >> 40) * (1.0f / 16777216.0f);
    mask[b] = (u >= att_drop) ? 1.0f : 0.0f;
  }
}

__global__ void AddArraysKernel(int n, const float* __restrict__ src, float* __restrict__ dst) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] += src[i];
}

__global__ void ScaleCopyKernel(int n, float s, const float* __restrict__ src, float* __restrict__ dst) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = s * src[i];
}

// Pack / unpack ExactXAXB [B, 224, N] (ch-first: [XA(112,N), XB(112,N)] per board)
// <-> separate device tensors d_XA[B, N, 112] & d_XB[B, N, 112] (ch-last)
__global__ void UnpackXaxbChFirstToLastKernel(int B, int N, const float* __restrict__ src_224,
                                              float* __restrict__ dst_XA, float* __restrict__ dst_XB) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = B * N * kS7Dtot;
  if (idx >= total) return;
  const int c = idx % kS7Dtot;
  const int rem = idx / kS7Dtot;
  const int cell = rem % N;
  const int b = rem / N;
  const float* sb = src_224 + size_t(b) * (2 * kS7Dtot) * N;
  dst_XA[idx] = sb[size_t(c) * N + cell];
  dst_XB[idx] = sb[size_t(kS7Dtot + c) * N + cell];
}

__global__ void PackXaxbChLastToFirstKernel(int B, int N, const float* __restrict__ src_XA,
                                            const float* __restrict__ src_XB, float* __restrict__ dst_224) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = B * N * kS7Dtot;
  if (idx >= total) return;
  const int c = idx % kS7Dtot;
  const int rem = idx / kS7Dtot;
  const int cell = rem % N;
  const int b = rem / N;
  float* db = dst_224 + size_t(b) * (2 * kS7Dtot) * N;
  db[size_t(c) * N + cell] = src_XA[idx];
  db[size_t(kS7Dtot + c) * N + cell] = src_XB[idx];
}

// Helper: Run ExactXAXB Coupled Fixed-Point Warm Forward Step:
//   X_A_out = Stage2A(init = X_A_in, anchor = u_h, kc_a)
//   X_B_out = Stage2B(init = X_B_in, anchor = (kc_a > 0 ? X_A_out : u_h), kc_b)
// Safe even when d_XA_out == d_XA_in and/or d_XB_out == d_XB_in!
void DualStageWarmFwdStep(S7TrainerImpl& s, const DevBoardGeo& geo, int B, const float* qp,
                          const float* d_XA_in, const float* d_XB_in, const float* d_u,
                          int kc_a, int kc_b, bool use_bf16, float* d_XA_out, float* d_XB_out) {
  const size_t stride = size_t(B) * geo.N * kS7Dtot;
  const float* anchor_2b = d_u;
  if (kc_a > 0) {
    CatcherRelaxFwd(s, geo, B, qp, 0, d_XA_in, d_u, nullptr, kc_a, use_bf16, s.d_X_hist);
    const float* xa_src = s.d_X_hist + size_t(kc_a) * stride;
    if (d_XA_out) {
      S7_CUDA_CHECK(cudaMemcpyAsync(d_XA_out, xa_src, stride * sizeof(float),
                                    cudaMemcpyDeviceToDevice, s.stream));
      anchor_2b = d_XA_out;
    } else {
      S7_CUDA_CHECK(cudaMemcpyAsync(s.d_cfp_xnext, xa_src, stride * sizeof(float),
                                    cudaMemcpyDeviceToDevice, s.stream));
      anchor_2b = s.d_cfp_xnext;
    }
  } else if (d_XA_out && d_XA_out != d_XA_in) {
    S7_CUDA_CHECK(cudaMemcpyAsync(d_XA_out, d_XA_in, stride * sizeof(float),
                                  cudaMemcpyDeviceToDevice, s.stream));
  }
  if (kc_b > 0) {
    CatcherRelaxFwd(s, geo, B, qp, 1, d_XB_in, anchor_2b, nullptr, kc_b, use_bf16, s.d_X_hist);
    S7_CUDA_CHECK(cudaMemcpyAsync(d_XB_out, s.d_X_hist + size_t(kc_b) * stride,
                                  stride * sizeof(float), cudaMemcpyDeviceToDevice, s.stream));
  } else if (kc_a > 0) {
    if (d_XB_out != anchor_2b) {
      S7_CUDA_CHECK(cudaMemcpyAsync(d_XB_out, anchor_2b, stride * sizeof(float),
                                    cudaMemcpyDeviceToDevice, s.stream));
    }
  } else {
    if (d_XB_out != d_XB_in) {
      S7_CUDA_CHECK(cudaMemcpyAsync(d_XB_out, d_XB_in, stride * sizeof(float),
                                    cudaMemcpyDeviceToDevice, s.stream));
    }
  }
}

// Helper: Exact Lower-Triangular ExactXAXB Coupled Adjoint for ONE warm hop h!
//   In:  s.d_dX_cur == dL/dX_B_out, s.d_dXA_cur == dL/dX_A_out (from future hops + cons_XA)
//   Out: s.d_dX_cur == dL/dX_B_in,  s.d_dXA_cur == dL/dX_A_in, s.d_du == dL/du_h!
void DualStageWarmBwdStep(S7TrainerImpl& s, const DevBoardGeo& geo, int B, const float* qp,
                          const float* d_XA_in, const float* d_XB_in, const float* d_u_h,
                          const float* d_XA_out, int kw_2a, int kw_2b, bool use_bf16, float* grads) {
  const int BN = B * geo.N;
  const size_t stride = size_t(BN) * kS7Dtot;
  S7_CUDA_CHECK(cudaMemsetAsync(s.d_du, 0, stride * sizeof(float), s.stream));

  if (kw_2b > 0) {
    const float* anchor_2b = (kw_2a > 0) ? d_XA_out : d_u_h;
    float* d_anchor_2b = (kw_2a > 0) ? s.d_dXA_cur : s.d_du;
    const float* X_hist_2b = d_XB_in;
    if (kw_2b > 1) {
      CatcherRelaxFwd(s, geo, B, qp, 1, d_XB_in, anchor_2b, nullptr, kw_2b, use_bf16, s.d_X_hist);
      X_hist_2b = s.d_X_hist;
    }
    CatcherRelaxBwd(s, geo, B, qp, 1, X_hist_2b, anchor_2b, nullptr, kw_2b, use_bf16,
                    s.d_dX_cur, s.d_dX_cur, d_anchor_2b, grads);
  }
  if (kw_2a > 0) {
    const float* in_grad_2a = (kw_2b > 0) ? s.d_dXA_cur : s.d_dX_cur;
    const float* X_hist_2a = d_XA_in;
    if (kw_2a > 1) {
      CatcherRelaxFwd(s, geo, B, qp, 0, d_XA_in, d_u_h, nullptr, kw_2a, use_bf16, s.d_X_hist);
      X_hist_2a = s.d_X_hist;
    }
    CatcherRelaxBwd(s, geo, B, qp, 0, X_hist_2a, d_u_h, nullptr, kw_2a, use_bf16,
                    in_grad_2a, s.d_dXA_cur, s.d_du, grads);
  }
}

}  // namespace

// =============================================================================
// Public Cross-TU Quantization & Optimizer Functions
// =============================================================================
void QuantizeAllParamsDevice(S7TrainerImpl& s, bool qat_all, bool qat_nf4) {
  if (!qat_all && !qat_nf4) {
    S7_CUDA_CHECK(cudaMemcpyAsync(s.d_qparams, s.d_params,
                                  sizeof(float) * kS7TotalParams,
                                  cudaMemcpyDeviceToDevice, s.stream));
    return;
  }
  if (!qat_all) {
    S7_CUDA_CHECK(cudaMemcpyAsync(s.d_qparams, s.d_params,
                                  sizeof(float) * kS7TotalParams,
                                  cudaMemcpyDeviceToDevice, s.stream));
  }
  for (int id = 0; id < P_COUNT; ++id) {
    const auto& sp = S7Param(static_cast<ParamId>(id));
    const float* src = s.d_params + sp.offset;
    float* dst = s.d_qparams + sp.offset;
    if (sp.is_nf4 && (qat_nf4 || qat_all)) {
      const int ng = sp.numel / kS7Nf4Group;
      const int warps_per_blk = 4;
      QuantNf4WarpKernel<<<(ng + warps_per_blk - 1) / warps_per_blk, warps_per_blk * 32, 0, s.stream>>>(
          src, dst, ng, s.hcfg.nf4_opt_steps);
    } else if (qat_all) {
      if (sp.store_kind == SK_F16) {
        QuantFp16Kernel<<<(sp.numel + 255) / 256, 256, 0, s.stream>>>(src, dst, sp.numel);
      } else {
        const int rows = (sp.store_kind == SK_ROW_I8) ? sp.rows : 1;
        const int cols = sp.numel / rows;
        QuantInt8RowKernel<<<rows, 128, 0, s.stream>>>(src, dst, rows, cols);
      }
    }
  }
  S7_CUDA_CHECK(cudaGetLastError());
}

float ClipGradNormAndOptimizerStep(S7TrainerImpl& s, float max_norm,
                                   float lr_muon, float lr_adam, float wd,
                                   float lr_scale, float ema_decay,
                                   bool update_ema, bool step_aux) {
  S7_CUDA_CHECK(cudaMemsetAsync(s.d_norm_sq, 0, sizeof(float), s.stream));
  SumSqKernel<<<(kS7TotalParams + 255) / 256, 256, 0, s.stream>>>(kS7TotalParams, s.d_grads, s.d_norm_sq);
  if (step_aux) {
    SumSqKernel<<<(kS7TotalAuxParams + 255) / 256, 256, 0, s.stream>>>(kS7TotalAuxParams, s.d_aux_grads, s.d_norm_sq);
  }
  float h_nsq = 0.0f;
  S7_CUDA_CHECK(cudaMemcpyAsync(&h_nsq, s.d_norm_sq, sizeof(float), cudaMemcpyDeviceToHost, s.stream));
  S7_CUDA_CHECK(cudaStreamSynchronize(s.stream));
  const float gnorm = std::sqrt(h_nsq);
  if (!std::isfinite(gnorm)) {
    throw std::runtime_error("Non-finite gradient norm detected!");
  }
  if (max_norm > 0.0f && gnorm > max_norm) {
    const float sc = max_norm / (gnorm + 1e-6f);
    ScaleVecKernel<<<(kS7TotalParams + 255) / 256, 256, 0, s.stream>>>(kS7TotalParams, sc, s.d_grads);
    if (step_aux) {
      ScaleVecKernel<<<(kS7TotalAuxParams + 255) / 256, 256, 0, s.stream>>>(kS7TotalAuxParams, sc, s.d_aux_grads);
    }
  }

  s.adam_step += 1;
  const float bc1_inv = 1.0f / (1.0f - std::pow(0.9f, float(s.adam_step)));
  const float bc2_inv = 1.0f / (1.0f - std::pow(0.99f, float(s.adam_step)));
  const float lr_a = lr_adam * lr_scale;
  const float lr_m = lr_muon * lr_scale;

  static MuonMatDesc* d_muon_descs = nullptr;
  static int n_muon_mats = 0;
  if (!d_muon_descs) {
    std::vector<MuonMatDesc> h_descs;
    for (int id = 0; id < P_COUNT; ++id) {
      const auto& sp = S7Param(static_cast<ParamId>(id));
      if (sp.opt_group == OG_MUON) {
        h_descs.push_back(MuonMatDesc{sp.offset, sp.rows, sp.cols});
      }
    }
    n_muon_mats = int(h_descs.size());
    S7_CUDA_CHECK(cudaMalloc(&d_muon_descs, h_descs.size() * sizeof(MuonMatDesc)));
    S7_CUDA_CHECK(cudaMemcpy(d_muon_descs, h_descs.data(), h_descs.size() * sizeof(MuonMatDesc), cudaMemcpyHostToDevice));
    S7_CUDA_CHECK(cudaFuncSetAttribute(MuonNs5AllMatsKernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       2 * 6400 * int(sizeof(float))));
  }

  for (int id = 0; id < P_COUNT; ++id) {
    const auto& sp = S7Param(static_cast<ParamId>(id));
    if (sp.opt_group == OG_MUON) continue;
    const float wdi = (sp.opt_group == OG_ADAM_DECAY) ? wd : 0.0f;
    AdamWSliceKernel<<<(sp.numel + 255) / 256, 256, 0, s.stream>>>(
        sp.numel, s.d_params + sp.offset, s.d_grads + sp.offset,
        s.d_adam_m + sp.offset, s.d_adam_v + sp.offset,
        lr_a, wdi, bc1_inv, bc2_inv);
  }
  if (step_aux) {
    for (int aid = 0; aid < AUX_COUNT; ++aid) {
      const auto& sp = S7AuxParam(static_cast<AuxParamId>(aid));
      const float wdi = sp.weight_decay ? wd : 0.0f;
      AdamWSliceKernel<<<(sp.numel + 255) / 256, 256, 0, s.stream>>>(
          sp.numel, s.d_aux_params + sp.offset, s.d_aux_grads + sp.offset,
          s.d_aux_adam_m + sp.offset, s.d_aux_adam_v + sp.offset,
          lr_a, wdi, bc1_inv, bc2_inv);
    }
  }

  MuonNs5AllMatsKernel<<<n_muon_mats, 256, 2 * 6400 * sizeof(float), s.stream>>>(
      n_muon_mats, d_muon_descs, s.d_params, s.d_grads, s.d_muon_buf,
      s.d_muon_work, lr_m, wd, 0.95f);

  if (update_ema && ema_decay > 0.0f) {
    if (!s.ema_initialized) {
      S7_CUDA_CHECK(cudaMemcpyAsync(s.d_ema, s.d_params, sizeof(float) * kS7TotalParams,
                                    cudaMemcpyDeviceToDevice, s.stream));
      s.ema_initialized = true;
    } else {
      EmaUpdateKernel<<<(kS7TotalParams + 255) / 256, 256, 0, s.stream>>>(
          kS7TotalParams, ema_decay, s.d_params, s.d_ema);
    }
  }
  S7_CUDA_CHECK(cudaGetLastError());
  return gnorm;
}

// =============================================================================
// 3. S7CudaTrainer Class Allocation & Full Dual-Stage Orchestration
// =============================================================================
S7CudaTrainer::S7CudaTrainer(int max_batch, const S7HyperCfg& hcfg)
    : impl_(std::make_unique<S7TrainerImpl>()) {
  auto& s = *impl_;
  s.max_B = std::max(1, max_batch);
  s.hcfg = hcfg;

  S7_CUDA_CHECK(cudaStreamCreate(&s.stream));
  S7_CUBLAS_CHECK(cublasCreate(&s.cublas));
  S7_CUBLAS_CHECK(cublasSetStream(s.cublas, s.stream));

  InitBoardGeo(s.geo11, 11, 11);
  InitBoardGeo(s.geo9, 9, 9);

  auto alloc_f = [](float*& ptr, size_t n) {
    S7_CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(float)));
    S7_CUDA_CHECK(cudaMemset(ptr, 0, n * sizeof(float)));
  };

  // Derived Stage-1 PDE buffers
  alloc_f(s.pde_drv.d_M_q, 6 * 1296);
  alloc_f(s.pde_drv.d_A_q, 3 * 1296);
  alloc_f(s.pde_drv.d_bsp_q, 4 * 36);
  alloc_f(s.pde_drv.d_Bb_q, 36 * 128);
  alloc_f(s.pde_drv.d_hvec_q, 36);
  alloc_f(s.pde_drv.d_om, 12);
  alloc_f(s.pde_drv.d_gam, 12);
  S7_CUDA_CHECK(cudaMalloc(&s.pde_drv.d_W_ir, 744 * sizeof(float4)));
  alloc_f(s.pde_drv.d_dM_q, 6 * 1296);
  alloc_f(s.pde_drv.d_dA_q, 3 * 1296);
  alloc_f(s.pde_drv.d_dbsp_q, 4 * 36);
  alloc_f(s.pde_drv.d_dBb_q, 36 * 128);
  alloc_f(s.pde_drv.d_dhvec_q, 36);
  alloc_f(s.pde_drv.d_dom, 12);
  alloc_f(s.pde_drv.d_dgam, 12);

  // Parameters, grads, EMA, optimizer (60 Muon mats -> 64 * 32768 floats = 8 MiB)
  alloc_f(s.d_params, kS7TotalParams);
  alloc_f(s.d_qparams, kS7TotalParams);
  alloc_f(s.d_grads, kS7TotalParams);
  alloc_f(s.d_ema, kS7TotalParams);
  alloc_f(s.d_aux_params, kS7TotalAuxParams);
  alloc_f(s.d_aux_grads, kS7TotalAuxParams);
  alloc_f(s.d_muon_buf, kS7TotalParams);
  alloc_f(s.d_adam_m, kS7TotalParams);
  alloc_f(s.d_adam_v, kS7TotalParams);
  alloc_f(s.d_aux_adam_m, kS7TotalAuxParams);
  alloc_f(s.d_aux_adam_v, kS7TotalAuxParams);
  alloc_f(s.d_muon_work, size_t(64) * 32768);
  alloc_f(s.d_norm_sq, 4);

  const size_t B = size_t(s.max_B);
  const size_t N = size_t(S7TrainerImpl::kMaxN);
  const size_t BN = B * N;

  // Stage-1 PDE & Stem & Aux
  alloc_f(s.d_Q_hist, size_t(S7TrainerImpl::kMaxKp + 1) * B * 36 * N);
  alloc_f(s.d_Bf_q_final, B * 36 * N);
  alloc_f(s.d_dBf_q_hist, size_t(S7TrainerImpl::kMaxKp + 1) * B * 36 * N);
  alloc_f(s.d_dQ_cur, B * 36 * N);
  alloc_f(s.d_dBf_q_cur, B * 36 * N);
  alloc_f(s.d_stem_f, BN * (kS7Fpp + kS7Fpm + kS7Fmp + kS7Fmm));
  alloc_f(s.d_d_stem_f, BN * (kS7Fpp + kS7Fpm + kS7Fmp + kS7Fmm));

  alloc_f(s.d_aux_fe, BN * kS7AuxFe);
  alloc_f(s.d_aux_fo, BN * kS7AuxFo);
  alloc_f(s.d_aux_h_pol, BN * kS7AuxHid);
  alloc_f(s.d_aux_zg, B * kS7AuxZg);
  alloc_f(s.d_aux_h_val, B * kS7AuxHid);
  alloc_f(s.d_aux_lg, BN);
  alloc_f(s.d_aux_val, B);
  alloc_f(s.d_aux_mar, B);
  alloc_f(s.d_aux_sv, B);

  // Dual-Stage Catcher saved states & single-tick scratch
  alloc_f(s.d_u, BN * kS7Dtot);
  alloc_f(s.d_du, BN * kS7Dtot);
  alloc_f(s.d_X_hist, size_t(S7TrainerImpl::kMaxKc + 1) * BN * kS7Dtot);
  alloc_f(s.d_dX_cur, BN * kS7Dtot);
  alloc_f(s.d_dXA_cur, BN * kS7Dtot);
  alloc_f(s.d_att_mask, B);

  alloc_f(s.d_x0, BN * kS7Dtot);
  alloc_f(s.d_nx, BN * kS7Dtot);
  alloc_f(s.d_inv_rms, BN);
  alloc_f(s.d_c_dw, BN * kS7Dtot);
  alloc_f(s.d_loc_in_e, 2 * BN * kS7InPwE);
  alloc_f(s.d_loc_in_o, 2 * BN * kS7InPwO);
  alloc_f(s.d_y_loc, BN * kS7Dtot);
  alloc_f(s.d_x1, BN * kS7Dtot);
  alloc_f(s.d_nx_e, BN * kS7De);
  alloc_f(s.d_inv_rms3, BN);
  alloc_f(s.d_qkv_p, 2 * BN * 48);
  s.d_qkv_m = s.d_qkv_p + BN * 48;
  alloc_f(s.d_att_o_sum, 2 * BN * 32);
  s.d_att_o_dif = s.d_att_o_sum + BN * 32;
  alloc_f(s.d_att_lse, 2 * B * kS7Hp * N);
  alloc_f(s.d_y_att, BN * kS7De);
  alloc_f(s.d_x2, BN * kS7Dtot);
  alloc_f(s.d_nx2, BN * kS7Dtot);
  alloc_f(s.d_inv_rms2, BN);
  alloc_f(s.d_ctx_pp, B * kS7Cpp);
  alloc_f(s.d_ctx_pm, B * 40);
  alloc_f(s.d_se_hpp, B * kS7SeR);
  alloc_f(s.d_se_pp, B * kS7Cpp);
  alloc_f(s.d_se_hpm, B * kS7SePmR);
  alloc_f(s.d_se_pm, B * 40);
  alloc_f(s.d_x_se, BN * kS7Dtot);
  alloc_f(s.d_e_in_p, BN * 368);
  alloc_f(s.d_e_in_m, BN * 368);
  alloc_f(s.d_o_in_p, BN * 112);
  alloc_f(s.d_o_in_m, BN * 112);
  alloc_f(s.d_e_out_p, BN * 560);
  alloc_f(s.d_e_out_m, BN * 560);
  alloc_f(s.d_o_out_p, BN * 96);
  alloc_f(s.d_o_out_m, BN * 96);
  alloc_f(s.d_y_mlp, BN * kS7Dtot);

  // Gradients scratch
  alloc_f(s.d_dx_tmp, BN * kS7Dtot);
  alloc_f(s.d_de_out_p, BN * 560);
  alloc_f(s.d_de_out_m, BN * 560);
  alloc_f(s.d_do_out_p, BN * 96);
  alloc_f(s.d_do_out_m, BN * 96);
  alloc_f(s.d_de_in_p, BN * 368);
  alloc_f(s.d_de_in_m, BN * 368);
  alloc_f(s.d_do_in_p, BN * 112);
  alloc_f(s.d_do_in_m, BN * 112);
  alloc_f(s.d_d_qkv_p, 2 * BN * 48);
  s.d_d_qkv_m = s.d_d_qkv_p + BN * 48;
  alloc_f(s.d_d_loc_in_e, 2 * BN * kS7InPwE);
  alloc_f(s.d_d_loc_in_o, 2 * BN * kS7InPwO);
  alloc_f(s.d_d_ctx_pp, B * kS7Cpp);
  alloc_f(s.d_d_ctx_pm, B * 40);
  alloc_f(s.d_d_se_pp, B * kS7Cpp);
  alloc_f(s.d_d_se_pm, B * 40);
  alloc_f(s.d_d_se_hpp, B * kS7SeR);
  alloc_f(s.d_d_se_hpm, B * kS7SePmR);

  // Per-stage packed Catcher weight slabs & Yukawa bias (stage 0 = 2A, stage 1 = 2B)
  for (int st = 0; st < kS7NumStages; ++st) {
    auto& sl = s.stg[st];
    alloc_f(sl.d_att_bias, 3 * kS7Hp * N * N);
    alloc_f(sl.d_W_qkv_p, 48 * 40);
    alloc_f(sl.d_W_qkv_m, 48 * 40);
    alloc_f(sl.d_W_e_in_p, 368 * 40);
    alloc_f(sl.d_W_e_in_m, 368 * 40);
    alloc_f(sl.d_W_o_in_p, 112 * 16);
    alloc_f(sl.d_W_o_in_m, 112 * 16);
    alloc_f(sl.d_W_e_out_p, 40 * 560);
    alloc_f(sl.d_W_e_out_m, 40 * 560);
    alloc_f(sl.d_W_o_out_p, 16 * 96);
    alloc_f(sl.d_W_o_out_m, 16 * 96);
    S7_CUDA_CHECK(cudaMalloc(&sl.d_bf16_w, 100000 * sizeof(__nv_bfloat16)));
  }
  alloc_f(s.d_dW_slab, 96000);

  // BF16 activation staging buffers
  S7_CUDA_CHECK(cudaMalloc(&s.d_bf16_a, BN * 560 * sizeof(__nv_bfloat16)));
  S7_CUDA_CHECK(cudaMalloc(&s.d_bf16_b, BN * 560 * sizeof(__nv_bfloat16)));

  // Upgraded Readout (pr=32!) & losses
  alloc_f(s.d_ro_nx, BN * kS7Dtot);
  alloc_f(s.d_ro_inv_rms, BN);
  alloc_f(s.d_ro_z, B * kS7Z);
  alloc_f(s.d_ro_vz, B * kS7Pr);
  alloc_f(s.d_ro_une, BN * kS7Pr);
  alloc_f(s.d_ro_pp, BN);
  alloc_f(s.d_ro_zval, B * kS7Zval);
  alloc_f(s.d_ro_drop, B * kS7Zval);
  alloc_f(s.d_lg, BN);
  alloc_f(s.d_val, B);
  alloc_f(s.d_mar, B);
  alloc_f(s.d_sv, B);
  alloc_f(s.d_sm, B);
  alloc_f(s.d_d_lg, BN);
  alloc_f(s.d_d_val, B);
  alloc_f(s.d_d_mar, B);
  alloc_f(s.d_d_sv, B);
  alloc_f(s.d_d_ro_z, B * kS7Z);
  alloc_f(s.d_d_ro_vz, B * kS7Pr);
  alloc_f(s.d_d_ro_une, BN * kS7Pr);
  alloc_f(s.d_d_ro_zval, B * kS7Zval);

  // Warm rollout & probe buffers (includes d_warm_XA_save for exact warm fork adjoint!)
  S7_CUDA_CHECK(cudaMalloc(&s.d_warm_boards, size_t(S7TrainerImpl::kMaxWarmHops + 1) * BN));
  S7_CUDA_CHECK(cudaMalloc(&s.d_warm_ok, B));
  alloc_f(s.d_warm_Q_save, size_t(S7TrainerImpl::kMaxWarmHops) * B * 36 * N);
  alloc_f(s.d_warm_X_save, size_t(S7TrainerImpl::kMaxWarmHops) * BN * kS7Dtot);
  alloc_f(s.d_warm_u_save, size_t(S7TrainerImpl::kMaxWarmHops) * BN * kS7Dtot);
  alloc_f(s.d_warm_XA_save, size_t(S7TrainerImpl::kMaxWarmHops) * BN * kS7Dtot);
  alloc_f(s.d_warm_Bf_save, size_t(S7TrainerImpl::kMaxWarmHops) * B * 36 * N);

  alloc_f(s.d_loss_acc, 16);
  S7_CUDA_CHECK(cudaMalloc(&s.d_ct_tmp, BN));
  alloc_f(s.d_probe_w_lg, BN);
  alloc_f(s.d_probe_w_v, B);
  alloc_f(s.d_probe_w_m, B);
  alloc_f(s.d_cfp_xnext, BN * kS7Dtot);

  alloc_f(s.cold_cache.d_lg_c, BN);
  alloc_f(s.cold_cache.d_v_c, B);
  alloc_f(s.cold_cache.d_Q_c, B * 36 * N);
  alloc_f(s.cold_cache.d_XA_c, BN * kS7Dtot);
  alloc_f(s.cold_cache.d_X_c, BN * kS7Dtot);
}

S7CudaTrainer::~S7CudaTrainer() {
  if (!impl_) return;
  auto& s = *impl_;
  cudaStreamSynchronize(s.stream);
  FreeBoardGeo(s.geo11);
  FreeBoardGeo(s.geo9);
  auto fr = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
  fr(s.pde_drv.d_M_q); fr(s.pde_drv.d_A_q); fr(s.pde_drv.d_bsp_q); fr(s.pde_drv.d_Bb_q);
  fr(s.pde_drv.d_hvec_q); fr(s.pde_drv.d_om); fr(s.pde_drv.d_gam); fr(s.pde_drv.d_W_ir);
  fr(s.pde_drv.d_dM_q); fr(s.pde_drv.d_dA_q); fr(s.pde_drv.d_dbsp_q); fr(s.pde_drv.d_dBb_q);
  fr(s.pde_drv.d_dhvec_q); fr(s.pde_drv.d_dom); fr(s.pde_drv.d_dgam);
  fr(s.d_params); fr(s.d_qparams); fr(s.d_grads); fr(s.d_ema);
  fr(s.d_aux_params); fr(s.d_aux_grads);
  fr(s.d_muon_buf); fr(s.d_adam_m); fr(s.d_adam_v); fr(s.d_aux_adam_m); fr(s.d_aux_adam_v);
  fr(s.d_muon_work); fr(s.d_norm_sq);
  fr(s.d_Q_hist); fr(s.d_Bf_q_final); fr(s.d_dBf_q_hist); fr(s.d_dQ_cur); fr(s.d_dBf_q_cur);
  fr(s.d_stem_f); fr(s.d_d_stem_f);
  fr(s.d_aux_fe); fr(s.d_aux_fo); fr(s.d_aux_h_pol); fr(s.d_aux_zg); fr(s.d_aux_h_val);
  fr(s.d_aux_lg); fr(s.d_aux_val); fr(s.d_aux_mar); fr(s.d_aux_sv);
  fr(s.d_u); fr(s.d_du); fr(s.d_X_hist); fr(s.d_dX_cur); fr(s.d_dXA_cur); fr(s.d_att_mask);
  fr(s.d_x0); fr(s.d_nx); fr(s.d_inv_rms); fr(s.d_c_dw); fr(s.d_loc_in_e); fr(s.d_loc_in_o);
  fr(s.d_y_loc); fr(s.d_x1); fr(s.d_nx_e); fr(s.d_inv_rms3); fr(s.d_qkv_p); s.d_qkv_m = nullptr;
  fr(s.d_att_o_sum); s.d_att_o_dif = nullptr; fr(s.d_att_lse); fr(s.d_y_att);
  fr(s.d_x2); fr(s.d_nx2); fr(s.d_inv_rms2); fr(s.d_ctx_pp); fr(s.d_ctx_pm);
  fr(s.d_se_hpp); fr(s.d_se_pp); fr(s.d_se_hpm); fr(s.d_se_pm); fr(s.d_x_se);
  fr(s.d_e_in_p); fr(s.d_e_in_m); fr(s.d_o_in_p); fr(s.d_o_in_m);
  fr(s.d_e_out_p); fr(s.d_e_out_m); fr(s.d_o_out_p); fr(s.d_o_out_m); fr(s.d_y_mlp);
  fr(s.d_dx_tmp); fr(s.d_de_out_p); fr(s.d_de_out_m); fr(s.d_do_out_p); fr(s.d_do_out_m);
  fr(s.d_de_in_p); fr(s.d_de_in_m); fr(s.d_do_in_p); fr(s.d_do_in_m);
  fr(s.d_d_qkv_p); s.d_d_qkv_m = nullptr; fr(s.d_d_loc_in_e); fr(s.d_d_loc_in_o);
  fr(s.d_d_ctx_pp); fr(s.d_d_ctx_pm); fr(s.d_d_se_pp); fr(s.d_d_se_pm);
  fr(s.d_d_se_hpp); fr(s.d_d_se_hpm);
  for (int st = 0; st < kS7NumStages; ++st) {
    auto& sl = s.stg[st];
    fr(sl.d_att_bias); fr(sl.d_W_qkv_p); fr(sl.d_W_qkv_m);
    fr(sl.d_W_e_in_p); fr(sl.d_W_e_in_m); fr(sl.d_W_o_in_p); fr(sl.d_W_o_in_m);
    fr(sl.d_W_e_out_p); fr(sl.d_W_e_out_m); fr(sl.d_W_o_out_p); fr(sl.d_W_o_out_m);
    fr(sl.d_bf16_w);
  }
  fr(s.d_dW_slab);
  fr(s.d_bf16_a); fr(s.d_bf16_b);
  fr(s.d_ro_nx); fr(s.d_ro_inv_rms); fr(s.d_ro_z); fr(s.d_ro_vz); fr(s.d_ro_une);
  fr(s.d_ro_pp); fr(s.d_ro_zval); fr(s.d_ro_drop);
  fr(s.d_lg); fr(s.d_val); fr(s.d_mar); fr(s.d_sv); fr(s.d_sm);
  fr(s.d_d_lg); fr(s.d_d_val); fr(s.d_d_mar); fr(s.d_d_sv);
  fr(s.d_d_ro_z); fr(s.d_d_ro_vz); fr(s.d_d_ro_une); fr(s.d_d_ro_zval);
  fr(s.d_warm_boards); fr(s.d_warm_ok); fr(s.d_warm_Q_save); fr(s.d_warm_X_save);
  fr(s.d_warm_u_save); fr(s.d_warm_XA_save); fr(s.d_warm_Bf_save);
  fr(s.d_loss_acc); fr(s.d_ct_tmp); fr(s.d_probe_w_lg); fr(s.d_probe_w_v); fr(s.d_probe_w_m);
  fr(s.d_cfp_xnext);
  fr(s.cold_cache.d_lg_c); fr(s.cold_cache.d_v_c); fr(s.cold_cache.d_Q_c); fr(s.cold_cache.d_XA_c); fr(s.cold_cache.d_X_c);
  if (s.cublas) cublasDestroy(s.cublas);
  if (s.stream) cudaStreamDestroy(s.stream);
}

int S7CudaTrainer::MaxBatch() const { return impl_->max_B; }
const S7HyperCfg& S7CudaTrainer::Config() const { return impl_->hcfg; }
S7TrainerImpl* S7CudaTrainer::Impl() { return impl_.get(); }

void S7CudaTrainer::UploadParams(const float* h_params) {
  S7_CUDA_CHECK(cudaMemcpyAsync(impl_->d_params, h_params, sizeof(float) * kS7TotalParams,
                                cudaMemcpyHostToDevice, impl_->stream));
}
void S7CudaTrainer::DownloadParams(float* h_params) const {
  S7_CUDA_CHECK(cudaMemcpyAsync(h_params, impl_->d_params, sizeof(float) * kS7TotalParams,
                                cudaMemcpyDeviceToHost, impl_->stream));
  S7_CUDA_CHECK(cudaStreamSynchronize(impl_->stream));
}
void S7CudaTrainer::UploadEmaParams(const float* h_ema) {
  S7_CUDA_CHECK(cudaMemcpyAsync(impl_->d_ema, h_ema, sizeof(float) * kS7TotalParams,
                                cudaMemcpyHostToDevice, impl_->stream));
  impl_->ema_initialized = true;
}
void S7CudaTrainer::DownloadEmaParams(float* h_ema) const {
  S7_CUDA_CHECK(cudaMemcpyAsync(h_ema, impl_->d_ema, sizeof(float) * kS7TotalParams,
                                cudaMemcpyDeviceToHost, impl_->stream));
  S7_CUDA_CHECK(cudaStreamSynchronize(impl_->stream));
}
bool S7CudaTrainer::HasEma() const { return impl_->ema_initialized; }
void S7CudaTrainer::SwapParamsWithEma() { std::swap(impl_->d_params, impl_->d_ema); }

void S7CudaTrainer::UploadAuxParams(const float* h_aux) {
  S7_CUDA_CHECK(cudaMemcpyAsync(impl_->d_aux_params, h_aux, sizeof(float) * kS7TotalAuxParams,
                                cudaMemcpyHostToDevice, impl_->stream));
}
void S7CudaTrainer::DownloadAuxParams(float* h_aux) const {
  S7_CUDA_CHECK(cudaMemcpyAsync(h_aux, impl_->d_aux_params, sizeof(float) * kS7TotalAuxParams,
                                cudaMemcpyDeviceToHost, impl_->stream));
  S7_CUDA_CHECK(cudaStreamSynchronize(impl_->stream));
}
void S7CudaTrainer::DownloadGrads(float* h_grads) const {
  S7_CUDA_CHECK(cudaMemcpyAsync(h_grads, impl_->d_grads, sizeof(float) * kS7TotalParams,
                                cudaMemcpyDeviceToHost, impl_->stream));
  S7_CUDA_CHECK(cudaStreamSynchronize(impl_->stream));
}
void S7CudaTrainer::DownloadAuxGrads(float* h_aux_grads) const {
  S7_CUDA_CHECK(cudaMemcpyAsync(h_aux_grads, impl_->d_aux_grads, sizeof(float) * kS7TotalAuxParams,
                                cudaMemcpyDeviceToHost, impl_->stream));
  S7_CUDA_CHECK(cudaStreamSynchronize(impl_->stream));
}

void S7CudaTrainer::ResetOptimizer() {
  auto& s = *impl_;
  s.adam_step = 0;
  s.ema_initialized = false;
  S7_CUDA_CHECK(cudaMemsetAsync(s.d_muon_buf, 0, sizeof(float) * kS7TotalParams, s.stream));
  S7_CUDA_CHECK(cudaMemsetAsync(s.d_adam_m, 0, sizeof(float) * kS7TotalParams, s.stream));
  S7_CUDA_CHECK(cudaMemsetAsync(s.d_adam_v, 0, sizeof(float) * kS7TotalParams, s.stream));
  S7_CUDA_CHECK(cudaMemsetAsync(s.d_aux_adam_m, 0, sizeof(float) * kS7TotalAuxParams, s.stream));
  S7_CUDA_CHECK(cudaMemsetAsync(s.d_aux_adam_v, 0, sizeof(float) * kS7TotalAuxParams, s.stream));
}

void S7CudaTrainer::ZeroGrads() {
  auto& s = *impl_;
  S7_CUDA_CHECK(cudaMemsetAsync(s.d_grads, 0, sizeof(float) * kS7TotalParams, s.stream));
  S7_CUDA_CHECK(cudaMemsetAsync(s.d_aux_grads, 0, sizeof(float) * kS7TotalAuxParams, s.stream));
}

void S7CudaTrainer::QuantizeParams(bool qat_all, bool qat_nf4) {
  QuantizeAllParamsDevice(*impl_, qat_all, qat_nf4);
}

void S7CudaTrainer::Sync() {
  S7_CUDA_CHECK(cudaStreamSynchronize(impl_->stream));
}

void S7CudaTrainer::ForwardEval(int R, int C, int B, const uint8_t* h_ct, int kp, int kc_a, int kc_b,
                                bool use_bf16, bool qat_all, bool qat_nf4,
                                float* h_logits, float* h_val, float* h_mar,
                                const float* h_S_init, const float* h_X_init,
                                float* h_S_out, float* h_X_out) {
  auto& s = *impl_;
  if (B > s.max_B) throw std::runtime_error("ForwardEval: B > max_B");
  const DevBoardGeo& geo = (R == 11 && C == 11) ? s.geo11 : s.geo9;
  const int N = geo.N;
  const size_t stride = size_t(B) * N * kS7Dtot;

  S7_CUDA_CHECK(cudaMemcpyAsync(s.d_ct_tmp, h_ct, size_t(B) * N, cudaMemcpyHostToDevice, s.stream));
  QuantizeAllParamsDevice(s, qat_all, qat_nf4);
  PdeDerivedFwd(s, geo, s.d_qparams);
  PrepareCatcherWeights(s, geo, s.d_qparams, 0);
  PrepareCatcherWeights(s, geo, s.d_qparams, 1);

  const float* d_Q_init = nullptr;
  if (h_S_init) {
    S7_CUDA_CHECK(cudaMemcpyAsync(s.d_dQ_cur, h_S_init, size_t(B) * 36 * N * sizeof(float),
                                  cudaMemcpyHostToDevice, s.stream));
    ConvertSpinToQDevice(B, N, s.d_dQ_cur, s.d_Q_hist, s.stream);
    d_Q_init = s.d_Q_hist;
  }

  PdeRelaxFwd(s, geo, B, s.d_ct_tmp, d_Q_init, kp, s.d_Q_hist, s.d_Bf_q_final);
  const float* d_Q_final = s.d_Q_hist + size_t(kp) * B * 36 * N;
  StemFwd(s, geo, B, s.d_ct_tmp, s.d_qparams, d_Q_final, s.d_Bf_q_final, s.d_u);

  const float* d_XA_final = nullptr;
  const float* d_XB_final = nullptr;
  if (h_X_init) {
    // ExactXAXB Warm Cascade: 2A(init=X_A_parent, anchor=u) -> X_A_child; 2B(init=X_B_parent, anchor=X_A_child) -> X_B_child!
    // h_X_init layout is [B, 224, N] = [X_A(112,N), X_B(112,N)] per board!
    S7_CUDA_CHECK(cudaMemcpyAsync(s.d_e_in_p, h_X_init, 2 * stride * sizeof(float),
                                  cudaMemcpyHostToDevice, s.stream));
    UnpackXaxbChFirstToLastKernel<<<(int(stride) + 255) / 256, 256, 0, s.stream>>>(
        B, N, s.d_e_in_p, s.d_warm_XA_save, s.d_warm_X_save);
    float* d_XA_out = s.d_warm_XA_save + stride;
    float* d_XB_out = s.d_warm_X_save + stride;
    DualStageWarmFwdStep(s, geo, B, s.d_qparams, s.d_warm_XA_save, s.d_warm_X_save, s.d_u,
                         kc_a, kc_b, use_bf16, d_XA_out, d_XB_out);
    d_XA_final = d_XA_out;
    d_XB_final = d_XB_out;
  } else {
    // Cold Cascade: 2A(init=u, anchor=u) -> X_A; 2B(init=X_A, anchor=X_A) -> X_B
    const float* d_XA = s.d_u;
    if (kc_a > 0) {
      CatcherRelaxFwd(s, geo, B, s.d_qparams, 0, s.d_u, s.d_u, nullptr, kc_a, use_bf16, s.d_X_hist);
      d_XA = s.d_X_hist + size_t(kc_a) * stride;
    }
    d_XA_final = d_XA;
    if (kc_b > 0) {
      CatcherRelaxFwd(s, geo, B, s.d_qparams, 1, d_XA, d_XA, nullptr, kc_b, use_bf16,
                      s.d_X_hist + size_t(kc_a) * stride);
      d_XB_final = s.d_X_hist + size_t(kc_a + kc_b) * stride;
    } else {
      d_XB_final = d_XA;
    }
  }

  ReadoutFwd(s, B, N, s.d_ct_tmp, s.d_qparams, d_XB_final, 0.0f, 0ULL,
             s.d_lg, s.d_val, s.d_mar, s.d_sv, s.d_sm);

  if (h_logits) S7_CUDA_CHECK(cudaMemcpyAsync(h_logits, s.d_lg, size_t(B) * N * sizeof(float), cudaMemcpyDeviceToHost, s.stream));
  if (h_val) S7_CUDA_CHECK(cudaMemcpyAsync(h_val, s.d_val, size_t(B) * sizeof(float), cudaMemcpyDeviceToHost, s.stream));
  if (h_mar) S7_CUDA_CHECK(cudaMemcpyAsync(h_mar, s.d_mar, size_t(B) * sizeof(float), cudaMemcpyDeviceToHost, s.stream));
  if (h_S_out) {
    ConvertQToSpinDevice(B, N, d_Q_final, s.d_dQ_cur, s.stream);
    S7_CUDA_CHECK(cudaMemcpyAsync(h_S_out, s.d_dQ_cur, size_t(B) * 36 * N * sizeof(float), cudaMemcpyDeviceToHost, s.stream));
  }
  if (h_X_out) {
    // Pack ExactXAXB [B, 224, N] = [X_A(112,N), X_B(112,N)] per board!
    PackXaxbChLastToFirstKernel<<<(int(stride) + 255) / 256, 256, 0, s.stream>>>(
        B, N, d_XA_final, d_XB_final, s.d_e_in_p);
    S7_CUDA_CHECK(cudaMemcpyAsync(h_X_out, s.d_e_in_p, 2 * stride * sizeof(float), cudaMemcpyDeviceToHost, s.stream));
  }
  S7_CUDA_CHECK(cudaStreamSynchronize(s.stream));
}

void S7CudaTrainer::ForwardEvalDevice(int R, int C, int B, const uint8_t* d_ct, int kp, int kc_a, int kc_b,
                                      bool use_bf16, bool qat_all, bool qat_nf4,
                                      float* h_logits, float* h_val, float* h_mar) {
  auto& s = *impl_;
  const DevBoardGeo& geo = (R == 11 && C == 11) ? s.geo11 : s.geo9;
  const int N = geo.N;
  const size_t stride = size_t(B) * N * kS7Dtot;

  QuantizeAllParamsDevice(s, qat_all, qat_nf4);
  PdeDerivedFwd(s, geo, s.d_qparams);
  PrepareCatcherWeights(s, geo, s.d_qparams, 0);
  PrepareCatcherWeights(s, geo, s.d_qparams, 1);

  PdeRelaxFwd(s, geo, B, d_ct, nullptr, kp, s.d_Q_hist, s.d_Bf_q_final);
  const float* d_Q_final = s.d_Q_hist + size_t(kp) * B * 36 * N;
  StemFwd(s, geo, B, d_ct, s.d_qparams, d_Q_final, s.d_Bf_q_final, s.d_u);

  const float* d_XA = s.d_u;
  if (kc_a > 0) {
    CatcherRelaxFwd(s, geo, B, s.d_qparams, 0, s.d_u, s.d_u, nullptr, kc_a, use_bf16, s.d_X_hist);
    d_XA = s.d_X_hist + size_t(kc_a) * stride;
  }
  const float* d_X_final = d_XA;
  if (kc_b > 0) {
    CatcherRelaxFwd(s, geo, B, s.d_qparams, 1, d_XA, d_XA, nullptr, kc_b, use_bf16,
                    s.d_X_hist + size_t(kc_a) * stride);
    d_X_final = s.d_X_hist + size_t(kc_a + kc_b) * stride;
  }
  ReadoutFwd(s, B, N, d_ct, s.d_qparams, d_X_final, 0.0f, 0ULL,
             s.d_lg, s.d_val, s.d_mar, s.d_sv, s.d_sm);

  if (h_logits) S7_CUDA_CHECK(cudaMemcpyAsync(h_logits, s.d_lg, size_t(B) * N * sizeof(float), cudaMemcpyDeviceToHost, s.stream));
  if (h_val) S7_CUDA_CHECK(cudaMemcpyAsync(h_val, s.d_val, size_t(B) * sizeof(float), cudaMemcpyDeviceToHost, s.stream));
  if (h_mar) S7_CUDA_CHECK(cudaMemcpyAsync(h_mar, s.d_mar, size_t(B) * sizeof(float), cudaMemcpyDeviceToHost, s.stream));
  S7_CUDA_CHECK(cudaStreamSynchronize(s.stream));
}

void S7CudaTrainer::ForwardWarmEvalDevice(int R, int C, int B, const uint8_t* d_ct, int hops,
                                          int kw_p, int kw_2a, int kw_2b, uint64_t seed,
                                          bool qat_all, bool qat_nf4,
                                          float* h_logits, float* h_val, float* h_mar, uint8_t* h_ok) {
  auto& s = *impl_;
  const DevBoardGeo& geo = (R == 11 && C == 11) ? s.geo11 : s.geo9;
  const int N = geo.N;
  const size_t stride = size_t(B) * N * kS7Dtot;

  GenerateWarmBoardsDevice(B, N, d_ct, hops, seed, s.d_warm_boards, s.d_warm_ok, s.stream);
  QuantizeAllParamsDevice(s, qat_all, qat_nf4);
  PdeDerivedFwd(s, geo, s.d_qparams);
  PrepareCatcherWeights(s, geo, s.d_qparams, 0);
  PrepareCatcherWeights(s, geo, s.d_qparams, 1);

  // Cold start on boards[0]
  const uint8_t* ct0 = s.d_warm_boards;
  PdeRelaxFwd(s, geo, B, ct0, nullptr, s.hcfg.K_pde, s.d_Q_hist, s.d_Bf_q_final);
  const float* Q_cur = s.d_Q_hist + size_t(s.hcfg.K_pde) * B * 36 * N;
  StemFwd(s, geo, B, ct0, s.d_qparams, Q_cur, s.d_Bf_q_final, s.d_u);
  CatcherRelaxFwd(s, geo, B, s.d_qparams, 0, s.d_u, s.d_u, nullptr, s.hcfg.K_2a, false, s.d_X_hist);
  const float* d_XA0 = s.d_X_hist + size_t(s.hcfg.K_2a) * stride;
  CatcherRelaxFwd(s, geo, B, s.d_qparams, 1, d_XA0, d_XA0, nullptr, s.hcfg.K_2b, false,
                  s.d_X_hist + size_t(s.hcfg.K_2a) * stride);

  float* Q_state = s.d_warm_Q_save;
  float* XA_state = s.d_warm_XA_save;
  float* XB_state = s.d_warm_X_save;
  S7_CUDA_CHECK(cudaMemcpyAsync(Q_state, Q_cur, size_t(B) * 36 * N * sizeof(float), cudaMemcpyDeviceToDevice, s.stream));
  S7_CUDA_CHECK(cudaMemcpyAsync(XA_state, d_XA0, stride * sizeof(float), cudaMemcpyDeviceToDevice, s.stream));
  S7_CUDA_CHECK(cudaMemcpyAsync(XB_state, s.d_X_hist + size_t(s.hcfg.K_2a + s.hcfg.K_2b) * stride,
                                stride * sizeof(float), cudaMemcpyDeviceToDevice, s.stream));

  for (int j = 1; j <= hops; ++j) {
    const uint8_t* ctj = s.d_warm_boards + size_t(j) * B * N;
    PdeRelaxFwd(s, geo, B, ctj, Q_state, kw_p, s.d_Q_hist, s.d_Bf_q_final);
    S7_CUDA_CHECK(cudaMemcpyAsync(Q_state, s.d_Q_hist + size_t(kw_p) * B * 36 * N,
                                  size_t(B) * 36 * N * sizeof(float), cudaMemcpyDeviceToDevice, s.stream));
    StemFwd(s, geo, B, ctj, s.d_qparams, Q_state, s.d_Bf_q_final, s.d_u);
    DualStageWarmFwdStep(s, geo, B, s.d_qparams, XA_state, XB_state, s.d_u, kw_2a, kw_2b, false,
                         XA_state, XB_state);
  }

  const uint8_t* ct_last = s.d_warm_boards + size_t(hops) * B * N;
  ReadoutFwd(s, B, N, ct_last, s.d_qparams, XB_state, 0.0f, 0ULL,
             s.d_lg, s.d_val, s.d_mar, s.d_sv, s.d_sm);

  if (h_logits) S7_CUDA_CHECK(cudaMemcpyAsync(h_logits, s.d_lg, size_t(B) * N * sizeof(float), cudaMemcpyDeviceToHost, s.stream));
  if (h_val) S7_CUDA_CHECK(cudaMemcpyAsync(h_val, s.d_val, size_t(B) * sizeof(float), cudaMemcpyDeviceToHost, s.stream));
  if (h_mar) S7_CUDA_CHECK(cudaMemcpyAsync(h_mar, s.d_mar, size_t(B) * sizeof(float), cudaMemcpyDeviceToHost, s.stream));
  if (h_ok) S7_CUDA_CHECK(cudaMemcpyAsync(h_ok, s.d_warm_ok, size_t(B), cudaMemcpyDeviceToHost, s.stream));
  S7_CUDA_CHECK(cudaStreamSynchronize(s.stream));
}

void S7CudaTrainer::ForwardBackwardCold(
    int B, const uint8_t* d_ct, const uint16_t* d_pol_f16,
    const float* d_val_t, const float* d_vraw_t, const float* d_mar_t, const float* d_sw,
    int kp, int kc_a, int kc_b, float loss_scale, bool use_bf16, bool qat_all, bool qat_nf4,
    float lam_mar, float lam_vbce, float lam_leg, float lam_fp, float lam_cfp, float lam_aux,
    float att_drop, float val_drop, uint64_t rng_seed,
    int nw_cache_for_warm, ColdLossBreakdown* out_loss,
    float cfp_target, float lam_rho) {
  auto& s = *impl_;
  const DevBoardGeo& geo = s.geo11;
  const int N = geo.N;
  const int BN = B * N;
  const size_t stride = size_t(BN) * kS7Dtot;
  s.use_fast_gemm = use_bf16;

  if (out_loss) S7_CUDA_CHECK(cudaMemsetAsync(s.d_loss_acc, 0, 16 * sizeof(float), s.stream));

  // 1) Quantize & prepare weights for BOTH Stage 2A & Stage 2B ONCE per step!
  QuantizeAllParamsDevice(s, qat_all, qat_nf4);
  PdeDerivedFwd(s, geo, s.d_qparams);
  PrepareCatcherWeights(s, geo, s.d_qparams, 0);
  PrepareCatcherWeights(s, geo, s.d_qparams, 1);

  // 2) Stage-1 PDE Forward + Stem
  PdeRelaxFwd(s, geo, B, d_ct, nullptr, kp, s.d_Q_hist, s.d_Bf_q_final);
  const float* d_Q_final = s.d_Q_hist + size_t(kp) * B * 36 * N;
  StemFwd(s, geo, B, d_ct, s.d_qparams, d_Q_final, s.d_Bf_q_final, s.d_u);

  // 3) Dual-Stage Catcher Hierarchical Forward: Stage 2A (init=u, anchor=u) -> Stage 2B (init=X_A, anchor=X_A)
  FillAttMaskKernel<<<(B + 127) / 128, 128, 0, s.stream>>>(B, att_drop, rng_seed ^ 0x1111ULL, s.d_att_mask);
  const float* d_XA = s.d_u;
  if (kc_a > 0) {
    CatcherRelaxFwd(s, geo, B, s.d_qparams, 0, s.d_u, s.d_u, s.d_att_mask, kc_a, use_bf16, s.d_X_hist);
    d_XA = s.d_X_hist + size_t(kc_a) * stride;
  }
  const float* d_X_final = d_XA;
  if (kc_b > 0) {
    CatcherRelaxFwd(s, geo, B, s.d_qparams, 1, d_XA, d_XA, s.d_att_mask, kc_b, use_bf16,
                    s.d_X_hist + size_t(kc_a) * stride);
    d_X_final = s.d_X_hist + size_t(kc_a + kc_b) * stride;
  }

  // 4) Readout Forward
  ReadoutFwd(s, B, N, d_ct, s.d_qparams, d_X_final, val_drop, rng_seed ^ 0x2222ULL,
             s.d_lg, s.d_val, s.d_mar, s.d_sv, s.d_sm);

  // Cache detached cold outputs for warm consistency BEFORE overwriting buffers
  if (nw_cache_for_warm > 0) {
    s.cold_cache.nw = nw_cache_for_warm;
    s.cold_cache.N = N;
    S7_CUDA_CHECK(cudaMemcpyAsync(s.cold_cache.d_lg_c, s.d_lg, size_t(nw_cache_for_warm) * N * sizeof(float), cudaMemcpyDeviceToDevice, s.stream));
    S7_CUDA_CHECK(cudaMemcpyAsync(s.cold_cache.d_v_c, s.d_val, size_t(nw_cache_for_warm) * sizeof(float), cudaMemcpyDeviceToDevice, s.stream));
    S7_CUDA_CHECK(cudaMemcpyAsync(s.cold_cache.d_Q_c, d_Q_final, size_t(nw_cache_for_warm) * 36 * N * sizeof(float), cudaMemcpyDeviceToDevice, s.stream));
    S7_CUDA_CHECK(cudaMemcpyAsync(s.cold_cache.d_XA_c, d_XA, size_t(nw_cache_for_warm) * N * kS7Dtot * sizeof(float), cudaMemcpyDeviceToDevice, s.stream));
    S7_CUDA_CHECK(cudaMemcpyAsync(s.cold_cache.d_X_c, d_X_final, size_t(nw_cache_for_warm) * N * kS7Dtot * sizeof(float), cudaMemcpyDeviceToDevice, s.stream));
  }

  // 5) Main losses & Readout Backward -> dX_cur (= dL/dX_B)
  ComputeMainLossesFwdBwd(s, B, N, d_ct, d_pol_f16, d_val_t, d_vraw_t, d_mar_t, d_sw,
                          s.d_lg, s.d_val, s.d_mar, s.d_sv,
                          loss_scale, lam_mar, lam_vbce, lam_leg,
                          s.d_d_lg, s.d_d_val, s.d_d_mar, s.d_d_sv,
                          out_loss ? s.d_loss_acc : nullptr);
  ReadoutBwd(s, B, N, d_ct, s.d_qparams, d_X_final, s.d_d_lg, s.d_d_val, s.d_d_mar, s.d_d_sv,
             s.d_dX_cur, s.d_grads);

  S7_CUDA_CHECK(cudaMemsetAsync(s.d_du, 0, stride * sizeof(float), s.stream));
  S7_CUDA_CHECK(cudaMemsetAsync(s.d_dXA_cur, 0, stride * sizeof(float), s.stream));

  // 6 & 7) Dual-Stage Backward with Symmetric 0.5*Cfp_A + 0.5*Cfp_B (+ optional spectral contraction hinge!)
  const float cfp_frac = (kc_a > 0 && kc_b > 0) ? 0.5f : 1.0f;
  const float w_cfp_b = cfp_frac * lam_cfp * loss_scale;
  const float w_cfp_a = cfp_frac * lam_cfp * loss_scale;
  const bool do_rho = (cfp_target > 0.0f && lam_rho > 0.0f);
  const int B_rho = std::min(B, 32);
  const float w_rho_b = cfp_frac * lam_rho * loss_scale;
  const float w_rho_a = cfp_frac * lam_rho * loss_scale;

  if (kc_b > 0) {
    float* d_anchor_b = (kc_a > 0) ? s.d_dXA_cur : s.d_du;
    if (lam_cfp > 0.0f) {
      CatcherCfpFwdBwd(s, geo, B, s.d_qparams, 1, d_X_final, d_XA, d_sw, w_cfp_b, use_bf16,
                       s.d_dX_cur, d_anchor_b, s.d_grads,
                       out_loss ? (s.d_loss_acc + 5) : (s.d_loss_acc + 15), nullptr);
    }
    if (do_rho) {
      const float* d_xb_prev = s.d_X_hist + size_t(kc_a + kc_b - 1) * stride;
      CatcherRhoHingeFwdBwd(s, geo, B_rho, s.d_qparams, 1, d_X_final, d_xb_prev, d_XA, d_sw,
                            w_rho_b, cfp_target, rng_seed ^ 0x7711ULL, /*power_iters=*/12,
                            nullptr, s.d_grads,
                            out_loss ? (s.d_loss_acc + 9) : nullptr,
                            out_loss ? (s.d_loss_acc + 11) : nullptr);
    }
    CatcherRelaxBwd(s, geo, B, s.d_qparams, 1, s.d_X_hist + size_t(kc_a) * stride, d_XA,
                    s.d_att_mask, kc_b, use_bf16, s.d_dX_cur, s.d_dX_cur, d_anchor_b, s.d_grads);
    // Cold start: Stage 2B X_0 == d_XA, so add dX_B0 into d_anchor_b!
    AddArraysKernel<<<(BN * kS7Dtot + 255) / 256, 256, 0, s.stream>>>(BN * kS7Dtot, s.d_dX_cur, d_anchor_b);
  }
  if (kc_a > 0) {
    float* d_xa_in = (kc_b > 0) ? s.d_dXA_cur : s.d_dX_cur;
    if (lam_cfp > 0.0f) {
      CatcherCfpFwdBwd(s, geo, B, s.d_qparams, 0, d_XA, s.d_u, d_sw, w_cfp_a, use_bf16,
                       d_xa_in, s.d_du, s.d_grads,
                       out_loss ? (s.d_loss_acc + 7) : (s.d_loss_acc + 15), nullptr);
    }
    if (do_rho) {
      const float* d_xa_prev = s.d_X_hist + size_t(kc_a - 1) * stride;
      CatcherRhoHingeFwdBwd(s, geo, B_rho, s.d_qparams, 0, d_XA, d_xa_prev, s.d_u, d_sw,
                            w_rho_a, cfp_target, rng_seed ^ 0x7722ULL, /*power_iters=*/12,
                            nullptr, s.d_grads,
                            out_loss ? (s.d_loss_acc + 9) : nullptr,
                            out_loss ? (s.d_loss_acc + 10) : nullptr);
    }
    CatcherRelaxBwd(s, geo, B, s.d_qparams, 0, s.d_X_hist, s.d_u,
                    s.d_att_mask, kc_a, use_bf16, d_xa_in, s.d_dX_cur, s.d_du, s.d_grads);
    // Cold start: Stage 2A X_0 == u_stem, so add dX_A0 into s.d_du!
    AddArraysKernel<<<(BN * kS7Dtot + 255) / 256, 256, 0, s.stream>>>(BN * kS7Dtot, s.d_dX_cur, s.d_du);
  } else if (kc_b == 0) {
    AddArraysKernel<<<(BN * kS7Dtot + 255) / 256, 256, 0, s.stream>>>(BN * kS7Dtot, s.d_dX_cur, s.d_du);
  }

  // 8) Stage-1 Grads from Stem + AuxPdeHead + Torque tq -> PdeRelaxBwd!
  S7_CUDA_CHECK(cudaMemsetAsync(s.d_dQ_cur, 0, size_t(B) * 36 * N * sizeof(float), s.stream));
  S7_CUDA_CHECK(cudaMemsetAsync(s.d_dBf_q_cur, 0, size_t(B) * 36 * N * sizeof(float), s.stream));

  StemBwd(s, geo, B, d_ct, s.d_qparams, d_Q_final, s.d_Bf_q_final, s.d_du,
          s.d_dQ_cur, s.d_dBf_q_cur, s.d_grads);

  if (lam_aux > 0.0f) {
    AuxPdeHeadFwd(s, B, N, d_Q_final, s.d_Bf_q_final);
    ComputeAuxLossesFwdBwd(s, B, N, d_pol_f16, d_val_t, d_vraw_t, d_mar_t, d_sw,
                           lam_aux * loss_scale, lam_mar, lam_vbce,
                           s.d_d_lg, s.d_d_val, s.d_d_mar, s.d_d_sv,
                           out_loss ? (s.d_loss_acc + 6) : nullptr);
    AuxPdeHeadBwd(s, B, N, d_Q_final, s.d_Bf_q_final,
                  s.d_d_lg, s.d_d_val, s.d_d_mar, s.d_d_sv,
                  s.d_dQ_cur, s.d_dBf_q_cur);
  }

  if (lam_fp > 0.0f || out_loss != nullptr) {
    PdeTorqueLossFwdBwd(s, B, N, d_Q_final, s.d_Bf_q_final,
                        lam_fp * loss_scale, s.d_dQ_cur, s.d_dBf_q_cur,
                        out_loss ? (s.d_loss_acc + 4) : (s.d_loss_acc + 15));
  }

  PdeRelaxBwd(s, geo, B, d_ct, s.d_qparams, kp, s.d_Q_hist, s.d_dQ_cur, s.d_dBf_q_cur,
              s.d_warm_Q_save, s.d_grads);

  if (out_loss) {
    float h_l[12];
    S7_CUDA_CHECK(cudaMemcpyAsync(h_l, s.d_loss_acc, sizeof(h_l), cudaMemcpyDeviceToHost, s.stream));
    S7_CUDA_CHECK(cudaStreamSynchronize(s.stream));
    out_loss->kl = h_l[0];
    out_loss->lv = h_l[1];
    out_loss->lm = h_l[2];
    out_loss->l_leg = h_l[3];
    out_loss->tq = h_l[4];
    out_loss->cfp = (kc_a > 0 && kc_b > 0) ? (0.5f * (h_l[5] + h_l[7])) : (h_l[5] + h_l[7]);
    out_loss->aux_kl = h_l[6];
    out_loss->rho_loss = cfp_frac * h_l[9];
    out_loss->rho_2a = h_l[10];
    out_loss->rho_2b = h_l[11];
    out_loss->total = h_l[0] + h_l[1] + h_l[2] + lam_leg * h_l[3] + lam_fp * h_l[4] +
                      lam_cfp * out_loss->cfp + (do_rho ? lam_rho * out_loss->rho_loss : 0.0f);
  }
}

float S7CudaTrainer::ForwardBackwardWarm(
    int nw, const uint8_t* d_ct, const uint16_t* d_pol_f16,
    const float* d_val_t, const float* d_vraw_t, const float* d_mar_t, const float* d_sw,
    int hops, int kw_p, int kw_2a, int kw_2b, int grad_hops,
    float loss_scale, bool use_bf16, bool qat_all, bool qat_nf4,
    float lam_mar, float lam_vbce, float w_warm, float w_cons,
    float val_drop, uint64_t rng_seed) {
  auto& s = *impl_;
  const DevBoardGeo& geo = s.geo11;
  const int N = geo.N;
  const int BN = nw * N;
  const size_t stride = size_t(BN) * kS7Dtot;
  const int gh = std::max(1, std::min(hops, grad_hops));
  const int n_nograd = hops - gh;
  s.use_fast_gemm = use_bf16;

  GenerateWarmBoardsDevice(nw, N, d_ct, hops, rng_seed ^ 0x3333ULL, s.d_warm_boards, s.d_warm_ok, s.stream);

  QuantizeAllParamsDevice(s, qat_all, qat_nf4);
  PdeDerivedFwd(s, geo, s.d_qparams);
  PrepareCatcherWeights(s, geo, s.d_qparams, 0);
  PrepareCatcherWeights(s, geo, s.d_qparams, 1);

  // 2) No-grad prefix: cold start boards[0] + n_nograd warm hops
  const uint8_t* ct0 = s.d_warm_boards;
  PdeRelaxFwd(s, geo, nw, ct0, nullptr, s.hcfg.K_pde, s.d_Q_hist, s.d_Bf_q_final);
  const float* Q_c0 = s.d_Q_hist + size_t(s.hcfg.K_pde) * nw * 36 * N;
  StemFwd(s, geo, nw, ct0, s.d_qparams, Q_c0, s.d_Bf_q_final, s.d_u);
  CatcherRelaxFwd(s, geo, nw, s.d_qparams, 0, s.d_u, s.d_u, nullptr, s.hcfg.K_2a, use_bf16, s.d_X_hist);
  const float* d_XA0 = s.d_X_hist + size_t(s.hcfg.K_2a) * stride;
  CatcherRelaxFwd(s, geo, nw, s.d_qparams, 1, d_XA0, d_XA0, nullptr, s.hcfg.K_2b, use_bf16,
                  s.d_X_hist + size_t(s.hcfg.K_2a) * stride);

  float* Q_det = s.d_warm_Q_save;
  float* XA_det = s.d_warm_XA_save;
  float* XB_det = s.d_warm_X_save;
  S7_CUDA_CHECK(cudaMemcpyAsync(Q_det, Q_c0, size_t(nw) * 36 * N * sizeof(float), cudaMemcpyDeviceToDevice, s.stream));
  S7_CUDA_CHECK(cudaMemcpyAsync(XA_det, d_XA0, stride * sizeof(float), cudaMemcpyDeviceToDevice, s.stream));
  S7_CUDA_CHECK(cudaMemcpyAsync(XB_det, s.d_X_hist + size_t(s.hcfg.K_2a + s.hcfg.K_2b) * stride,
                                stride * sizeof(float), cudaMemcpyDeviceToDevice, s.stream));

  for (int j = 1; j <= n_nograd; ++j) {
    const uint8_t* ctj = s.d_warm_boards + size_t(j) * BN;
    PdeRelaxFwd(s, geo, nw, ctj, Q_det, kw_p, s.d_Q_hist, s.d_Bf_q_final);
    S7_CUDA_CHECK(cudaMemcpyAsync(Q_det, s.d_Q_hist + size_t(kw_p) * nw * 36 * N,
                                  size_t(nw) * 36 * N * sizeof(float), cudaMemcpyDeviceToDevice, s.stream));
    StemFwd(s, geo, nw, ctj, s.d_qparams, Q_det, s.d_Bf_q_final, s.d_u);
    DualStageWarmFwdStep(s, geo, nw, s.d_qparams, XA_det, XB_det, s.d_u, kw_2a, kw_2b, use_bf16,
                         XA_det, XB_det);
  }

  // 3) Differentiable suffix: gh ExactXAXB warm hops (saves XA[0..gh] & XB[0..gh]!)
  const bool save_q_full = (gh * kw_p + 1 <= S7TrainerImpl::kMaxWarmHops);
  const int start_j = 1 + n_nograd;
  for (int h = 0; h < gh; ++h) {
    const int j = start_j + h;
    const uint8_t* ctj = s.d_warm_boards + size_t(j) * BN;
    float* u_h = s.d_warm_u_save + size_t(h) * stride;
    float* Bf_h = s.d_warm_Bf_save + size_t(h) * nw * 36 * N;

    float* Q_out = nullptr;
    if (save_q_full) {
      float* Q_hist_h = s.d_warm_Q_save + size_t(h * kw_p) * nw * 36 * N;
      Q_out = Q_hist_h + size_t(kw_p) * nw * 36 * N;
      PdeRelaxFwd(s, geo, nw, ctj, Q_hist_h, kw_p, Q_hist_h, Bf_h);
    } else {
      float* Q_in = s.d_warm_Q_save + size_t(h) * nw * 36 * N;
      Q_out = s.d_warm_Q_save + size_t(h + 1) * nw * 36 * N;
      PdeRelaxFwd(s, geo, nw, ctj, Q_in, kw_p, s.d_Q_hist, Bf_h);
      S7_CUDA_CHECK(cudaMemcpyAsync(Q_out, s.d_Q_hist + size_t(kw_p) * nw * 36 * N,
                                    size_t(nw) * 36 * N * sizeof(float), cudaMemcpyDeviceToDevice, s.stream));
    }

    StemFwd(s, geo, nw, ctj, s.d_qparams, Q_out, Bf_h, u_h);

    const float* XA_in = s.d_warm_XA_save + size_t(h) * stride;
    float* XA_out = s.d_warm_XA_save + size_t(h + 1) * stride;
    const float* XB_in = s.d_warm_X_save + size_t(h) * stride;
    float* XB_out = s.d_warm_X_save + size_t(h + 1) * stride;
    DualStageWarmFwdStep(s, geo, nw, s.d_qparams, XA_in, XB_in, u_h, kw_2a, kw_2b, use_bf16, XA_out, XB_out);
  }

  const float* Q_w = s.d_warm_Q_save + size_t(save_q_full ? (gh * kw_p) : gh) * nw * 36 * N;
  const float* XA_w = s.d_warm_XA_save + size_t(gh) * stride;
  const float* XB_w = s.d_warm_X_save + size_t(gh) * stride;
  const uint8_t* ct_last = s.d_warm_boards + size_t(hops) * BN;

  // 4) Readout + Warm/Consistency Loss (symmetric 0.25*cons_XA + 0.25*cons_XB!)
  ReadoutFwd(s, nw, N, ct_last, s.d_qparams, XB_w, val_drop, rng_seed ^ 0x4444ULL,
             s.d_lg, s.d_val, s.d_mar, s.d_sv, s.d_sm);
  S7_CUDA_CHECK(cudaMemsetAsync(s.d_loss_acc + 8, 0, sizeof(float), s.stream));
  ComputeWarmLossesFwdBwd(s, nw, N, d_pol_f16, d_val_t, d_vraw_t, d_mar_t, d_sw, s.d_warm_ok,
                          s.d_lg, s.d_val, s.d_mar, s.d_sv, Q_w, XA_w, XB_w, s.cold_cache,
                          loss_scale, lam_mar, lam_vbce, w_warm, w_cons,
                          s.d_d_lg, s.d_d_val, s.d_d_mar, s.d_d_sv,
                          s.d_dQ_cur, s.d_dXA_cur, s.d_dX_cur, s.d_loss_acc + 8);

  ReadoutBwd(s, nw, N, ct_last, s.d_qparams, XB_w, s.d_d_lg, s.d_d_val, s.d_d_mar, s.d_d_sv,
             s.d_cfp_xnext, s.d_grads);
  AddArraysKernel<<<(BN * kS7Dtot + 255) / 256, 256, 0, s.stream>>>(BN * kS7Dtot, s.d_cfp_xnext, s.d_dX_cur);

  // 5) Reverse-time BPTT through h = gh - 1 down to 0 (exact ExactXAXB lower-triangular adjoint!)
  for (int h = gh - 1; h >= 0; --h) {
    const int j = start_j + h;
    const uint8_t* ctj = s.d_warm_boards + size_t(j) * BN;
    const float* XA_in = s.d_warm_XA_save + size_t(h) * stride;
    const float* XA_out = s.d_warm_XA_save + size_t(h + 1) * stride;
    const float* XB_in = s.d_warm_X_save + size_t(h) * stride;
    const float* u_h = s.d_warm_u_save + size_t(h) * stride;
    const float* Bf_h = s.d_warm_Bf_save + size_t(h) * nw * 36 * N;

    DualStageWarmBwdStep(s, geo, nw, s.d_qparams, XA_in, XB_in, u_h, XA_out, kw_2a, kw_2b, use_bf16, s.d_grads);

    const float* Q_out = s.d_warm_Q_save + size_t(save_q_full ? ((h + 1) * kw_p) : (h + 1)) * nw * 36 * N;
    S7_CUDA_CHECK(cudaMemsetAsync(s.d_dBf_q_cur, 0, size_t(nw) * 36 * N * sizeof(float), s.stream));
    StemBwd(s, geo, nw, ctj, s.d_qparams, Q_out, Bf_h, s.d_du, s.d_dQ_cur, s.d_dBf_q_cur, s.d_grads);

    const float* Q_hist_h = nullptr;
    if (save_q_full) {
      Q_hist_h = s.d_warm_Q_save + size_t(h * kw_p) * nw * 36 * N;
    } else {
      const float* Q_in = s.d_warm_Q_save + size_t(h) * nw * 36 * N;
      PdeRelaxFwd(s, geo, nw, ctj, Q_in, kw_p, s.d_Q_hist, nullptr);
      Q_hist_h = s.d_Q_hist;
    }
    PdeRelaxBwd(s, geo, nw, ctj, s.d_qparams, kw_p, Q_hist_h, s.d_dQ_cur, s.d_dBf_q_cur,
                s.d_Bf_q_final, s.d_grads);
    S7_CUDA_CHECK(cudaMemcpyAsync(s.d_dQ_cur, s.d_Bf_q_final, size_t(nw) * 36 * N * sizeof(float),
                                  cudaMemcpyDeviceToDevice, s.stream));
  }

  float h_lw = 0.0f;
  S7_CUDA_CHECK(cudaMemcpyAsync(&h_lw, s.d_loss_acc + 8, sizeof(float), cudaMemcpyDeviceToHost, s.stream));
  S7_CUDA_CHECK(cudaStreamSynchronize(s.stream));
  return h_lw;
}

double S7CudaTrainer::ForwardBackwardProbe(
    int R, int C, int B, const uint8_t* h_ct, int kp, int kc_a, int kc_b,
    const float* h_w_lg, const float* h_w_v, const float* h_w_m,
    bool use_bf16, bool qat_all, bool qat_nf4,
    float lam_fp, float lam_cfp, float lam_aux) {
  auto& s = *impl_;
  const DevBoardGeo& geo = (R == 11 && C == 11) ? s.geo11 : s.geo9;
  const int N = geo.N;
  const int BN = B * N;
  const size_t stride = size_t(BN) * kS7Dtot;
  s.use_fast_gemm = use_bf16;

  ZeroGrads();
  S7_CUDA_CHECK(cudaMemsetAsync(s.d_loss_acc, 0, 16 * sizeof(float), s.stream));
  S7_CUDA_CHECK(cudaMemcpyAsync(s.d_ct_tmp, h_ct, size_t(BN), cudaMemcpyHostToDevice, s.stream));
  S7_CUDA_CHECK(cudaMemcpyAsync(s.d_probe_w_lg, h_w_lg, size_t(BN) * sizeof(float), cudaMemcpyHostToDevice, s.stream));
  S7_CUDA_CHECK(cudaMemcpyAsync(s.d_probe_w_v, h_w_v, size_t(B) * sizeof(float), cudaMemcpyHostToDevice, s.stream));
  S7_CUDA_CHECK(cudaMemcpyAsync(s.d_probe_w_m, h_w_m, size_t(B) * sizeof(float), cudaMemcpyHostToDevice, s.stream));

  QuantizeAllParamsDevice(s, qat_all, qat_nf4);
  PdeDerivedFwd(s, geo, s.d_qparams);
  PrepareCatcherWeights(s, geo, s.d_qparams, 0);
  PrepareCatcherWeights(s, geo, s.d_qparams, 1);

  // Stage-1 PDE + Stem
  PdeRelaxFwd(s, geo, B, s.d_ct_tmp, nullptr, kp, s.d_Q_hist, s.d_Bf_q_final);
  const float* d_Q_final = s.d_Q_hist + size_t(kp) * B * 36 * N;
  StemFwd(s, geo, B, s.d_ct_tmp, s.d_qparams, d_Q_final, s.d_Bf_q_final, s.d_u);

  // Dual-Stage Catcher + Readout
  const float* d_XA = s.d_u;
  if (kc_a > 0) {
    CatcherRelaxFwd(s, geo, B, s.d_qparams, 0, s.d_u, s.d_u, nullptr, kc_a, use_bf16, s.d_X_hist);
    d_XA = s.d_X_hist + size_t(kc_a) * stride;
  }
  const float* d_X_final = d_XA;
  if (kc_b > 0) {
    CatcherRelaxFwd(s, geo, B, s.d_qparams, 1, d_XA, d_XA, nullptr, kc_b, use_bf16,
                    s.d_X_hist + size_t(kc_a) * stride);
    d_X_final = s.d_X_hist + size_t(kc_a + kc_b) * stride;
  }
  ReadoutFwd(s, B, N, s.d_ct_tmp, s.d_qparams, d_X_final, 0.0f, 0ULL,
             s.d_lg, s.d_val, s.d_mar, s.d_sv, s.d_sm);

  std::vector<float> h_lg(BN), h_v(B), h_m(B);
  S7_CUDA_CHECK(cudaMemcpyAsync(h_lg.data(), s.d_lg, size_t(BN) * sizeof(float), cudaMemcpyDeviceToHost, s.stream));
  S7_CUDA_CHECK(cudaMemcpyAsync(h_v.data(), s.d_val, size_t(B) * sizeof(float), cudaMemcpyDeviceToHost, s.stream));
  S7_CUDA_CHECK(cudaMemcpyAsync(h_m.data(), s.d_mar, size_t(B) * sizeof(float), cudaMemcpyDeviceToHost, s.stream));

  ReadoutBwd(s, B, N, s.d_ct_tmp, s.d_qparams, d_X_final,
             s.d_probe_w_lg, s.d_probe_w_v, s.d_probe_w_m, nullptr,
             s.d_dX_cur, s.d_grads);

  S7_CUDA_CHECK(cudaMemsetAsync(s.d_du, 0, stride * sizeof(float), s.stream));
  S7_CUDA_CHECK(cudaMemsetAsync(s.d_dXA_cur, 0, stride * sizeof(float), s.stream));

  // Symmetric 0.5*Cfp_A + 0.5*Cfp_B (with exact FP64 scalar accumulation for FD parity!)
  const float cfp_frac = (kc_a > 0 && kc_b > 0) ? 0.5f : 1.0f;
  const int tot_x = BN * kS7Dtot;
  float* d_X_next_slot = s.d_X_hist + size_t(kc_a + kc_b + 1) * stride;
  double cfp_val = 0.0;

  auto eval_cfp_fp64 = [&](const float* d_xn, const float* d_xc) -> double {
    std::vector<float> h_xn(tot_x), h_xc(tot_x);
    S7_CUDA_CHECK(cudaMemcpyAsync(h_xn.data(), d_xn, size_t(tot_x) * sizeof(float), cudaMemcpyDeviceToHost, s.stream));
    S7_CUDA_CHECK(cudaMemcpyAsync(h_xc.data(), d_xc, size_t(tot_x) * sizeof(float), cudaMemcpyDeviceToHost, s.stream));
    S7_CUDA_CHECK(cudaStreamSynchronize(s.stream));
    double acc = 0.0;
    for (int i = 0; i < tot_x; ++i) {
      const double d = double(h_xn[i]) - double(h_xc[i]);
      acc += d * d;
    }
    return acc / double(tot_x);
  };

  if (kc_b > 0) {
    float* d_anchor_b = (kc_a > 0) ? s.d_dXA_cur : s.d_du;
    if (lam_cfp > 0.0f) {
      CatcherCfpFwdBwd(s, geo, B, s.d_qparams, 1, d_X_final, d_XA, nullptr, cfp_frac * lam_cfp, use_bf16,
                       s.d_dX_cur, d_anchor_b, s.d_grads, s.d_loss_acc + 5, d_X_next_slot);
      cfp_val += double(cfp_frac) * eval_cfp_fp64(d_X_next_slot, d_X_final);
    }
    CatcherRelaxBwd(s, geo, B, s.d_qparams, 1, s.d_X_hist + size_t(kc_a) * stride, d_XA,
                    nullptr, kc_b, use_bf16, s.d_dX_cur, s.d_dX_cur, d_anchor_b, s.d_grads);
    AddArraysKernel<<<(tot_x + 255) / 256, 256, 0, s.stream>>>(tot_x, s.d_dX_cur, d_anchor_b);
  }
  if (kc_a > 0) {
    float* d_xa_in = (kc_b > 0) ? s.d_dXA_cur : s.d_dX_cur;
    if (lam_cfp > 0.0f) {
      CatcherCfpFwdBwd(s, geo, B, s.d_qparams, 0, d_XA, s.d_u, nullptr, cfp_frac * lam_cfp, use_bf16,
                       d_xa_in, s.d_du, s.d_grads, s.d_loss_acc + 7, d_X_next_slot);
      cfp_val += double(cfp_frac) * eval_cfp_fp64(d_X_next_slot, d_XA);
    }
    CatcherRelaxBwd(s, geo, B, s.d_qparams, 0, s.d_X_hist, s.d_u,
                    nullptr, kc_a, use_bf16, d_xa_in, s.d_dX_cur, s.d_du, s.d_grads);
    AddArraysKernel<<<(tot_x + 255) / 256, 256, 0, s.stream>>>(tot_x, s.d_dX_cur, s.d_du);
  } else if (kc_b == 0) {
    AddArraysKernel<<<(tot_x + 255) / 256, 256, 0, s.stream>>>(tot_x, s.d_dX_cur, s.d_du);
  }

  // Stage-1 Grads from Stem + Aux + Torque
  S7_CUDA_CHECK(cudaMemsetAsync(s.d_dQ_cur, 0, size_t(B) * 36 * N * sizeof(float), s.stream));
  S7_CUDA_CHECK(cudaMemsetAsync(s.d_dBf_q_cur, 0, size_t(B) * 36 * N * sizeof(float), s.stream));

  StemBwd(s, geo, B, s.d_ct_tmp, s.d_qparams, d_Q_final, s.d_Bf_q_final, s.d_du,
          s.d_dQ_cur, s.d_dBf_q_cur, s.d_grads);

  double aux_loss = 0.0;
  if (lam_aux > 0.0f) {
    AuxPdeHeadFwd(s, B, N, d_Q_final, s.d_Bf_q_final);
    std::vector<float> h_lga(BN), h_va(B), h_ma(B);
    S7_CUDA_CHECK(cudaMemcpyAsync(h_lga.data(), s.d_aux_lg, size_t(BN) * sizeof(float), cudaMemcpyDeviceToHost, s.stream));
    S7_CUDA_CHECK(cudaMemcpyAsync(h_va.data(), s.d_aux_val, size_t(B) * sizeof(float), cudaMemcpyDeviceToHost, s.stream));
    S7_CUDA_CHECK(cudaMemcpyAsync(h_ma.data(), s.d_aux_mar, size_t(B) * sizeof(float), cudaMemcpyDeviceToHost, s.stream));
    ScaleCopyKernel<<<(BN + 255) / 256, 256, 0, s.stream>>>(BN, lam_aux, s.d_probe_w_lg, s.d_d_lg);
    ScaleCopyKernel<<<(B + 255) / 256, 256, 0, s.stream>>>(B, lam_aux, s.d_probe_w_v, s.d_d_val);
    ScaleCopyKernel<<<(B + 255) / 256, 256, 0, s.stream>>>(B, lam_aux, s.d_probe_w_m, s.d_d_mar);
    AuxPdeHeadBwd(s, B, N, d_Q_final, s.d_Bf_q_final, s.d_d_lg, s.d_d_val, s.d_d_mar, nullptr,
                  s.d_dQ_cur, s.d_dBf_q_cur);
    S7_CUDA_CHECK(cudaStreamSynchronize(s.stream));
    for (int i = 0; i < BN; ++i) aux_loss += double(h_w_lg[i]) * double(h_lga[i]);
    for (int b = 0; b < B; ++b) aux_loss += double(h_w_v[b]) * double(h_va[b]) + double(h_w_m[b]) * double(h_ma[b]);
  }

  double tq_val = 0.0;
  if (lam_fp > 0.0f) {
    PdeTorqueLossFwdBwd(s, B, N, d_Q_final, s.d_Bf_q_final, lam_fp, s.d_dQ_cur, s.d_dBf_q_cur, s.d_loss_acc + 4);
    std::vector<float> h_Q(size_t(B) * 36 * N), h_Bf(size_t(B) * 36 * N);
    S7_CUDA_CHECK(cudaMemcpyAsync(h_Q.data(), d_Q_final, h_Q.size() * sizeof(float), cudaMemcpyDeviceToHost, s.stream));
    S7_CUDA_CHECK(cudaMemcpyAsync(h_Bf.data(), s.d_Bf_q_final, h_Bf.size() * sizeof(float), cudaMemcpyDeviceToHost, s.stream));
    S7_CUDA_CHECK(cudaStreamSynchronize(s.stream));
    const double inv_s2 = 0.70710678118654752440;
    for (int b = 0; b < B; ++b) {
      const float* Qp = h_Q.data() + size_t(b) * 36 * N;
      const float* Bp = h_Bf.data() + size_t(b) * 36 * N;
      for (int cell = 0; cell < N; ++cell) {
        for (int k = 0; k < 6; ++k) {
          const double qpp = Qp[k * N + cell], qpm = Qp[(6 + k) * N + cell];
          const double qmp0 = Qp[(12 + 2 * k) * N + cell], qmp1 = Qp[(12 + 2 * k + 1) * N + cell];
          const double qmm0 = Qp[(24 + 2 * k) * N + cell], qmm1 = Qp[(24 + 2 * k + 1) * N + cell];
          const double bpp = Bp[k * N + cell], bpm = Bp[(6 + k) * N + cell];
          const double bmp0 = Bp[(12 + 2 * k) * N + cell], bmp1 = Bp[(12 + 2 * k + 1) * N + cell];
          const double bmm0 = Bp[(24 + 2 * k) * N + cell], bmm1 = Bp[(24 + 2 * k + 1) * N + cell];
          const double sxa = inv_s2 * (qmp0 + qmm0), sya = inv_s2 * (qmp1 + qmm1), sza = inv_s2 * (qpm + qpp);
          const double sxb = inv_s2 * (qmp1 - qmm1), syb = inv_s2 * (qmp0 - qmm0), szb = inv_s2 * (qpm - qpp);
          const double bxa = inv_s2 * (bmp0 + bmm0), bya = inv_s2 * (bmp1 + bmm1), bza = inv_s2 * (bpm + bpp);
          const double bxb = inv_s2 * (bmp1 - bmm1), byb = inv_s2 * (bmp0 - bmm0), bzb = inv_s2 * (bpm - bpp);
          const double cax = sya * bza - sza * bya, cay = sza * bxa - sxa * bza, caz = sxa * bya - sya * bxa;
          const double cbx = syb * bzb - szb * byb, cby = szb * bxb - sxb * bzb, cbz = sxb * byb - syb * bxb;
          tq_val += (cax * cax + cay * cay + caz * caz) + (cbx * cbx + cby * cby + cbz * cbz);
        }
      }
    }
    tq_val /= double(B * kS7Hs * N);
  }

  PdeRelaxBwd(s, geo, B, s.d_ct_tmp, s.d_qparams, kp, s.d_Q_hist, s.d_dQ_cur, s.d_dBf_q_cur,
              s.d_warm_Q_save, s.d_grads);
  S7_CUDA_CHECK(cudaStreamSynchronize(s.stream));

  double total = double(lam_fp) * tq_val + double(lam_cfp) * cfp_val + double(lam_aux) * aux_loss;
  for (int i = 0; i < BN; ++i) total += double(h_w_lg[i]) * double(h_lg[i]);
  for (int b = 0; b < B; ++b) total += double(h_w_v[b]) * double(h_v[b]) + double(h_w_m[b]) * double(h_m[b]);
  return total;
}

double S7CudaTrainer::ForwardBackwardWarmProbe(
    int R, int C, int B, const uint8_t* h_boards_seq,
    int n_boards, int kw_p, int kw_2a, int kw_2b, int grad_hops,
    const float* h_w_lg, const float* h_w_v, const float* h_w_m,
    bool use_bf16,
    const float* h_S_init,
    const float* h_X_init) {
  auto& s = *impl_;
  const DevBoardGeo& geo = (R == 11 && C == 11) ? s.geo11 : s.geo9;
  const int N = geo.N;
  const int BN = B * N;
  const size_t stride = size_t(BN) * kS7Dtot;
  const bool fixed_prefix = (h_S_init != nullptr && h_X_init != nullptr);
  const int hops = fixed_prefix ? n_boards : (n_boards - 1);
  const int gh = std::max(1, std::min(hops, grad_hops));
  const int n_nograd = fixed_prefix ? 0 : (hops - gh);
  s.use_fast_gemm = use_bf16;

  ZeroGrads();
  S7_CUDA_CHECK(cudaMemcpyAsync(s.d_warm_boards, h_boards_seq, size_t(n_boards) * BN,
                                cudaMemcpyHostToDevice, s.stream));
  S7_CUDA_CHECK(cudaMemcpyAsync(s.d_probe_w_lg, h_w_lg, size_t(BN) * sizeof(float), cudaMemcpyHostToDevice, s.stream));
  S7_CUDA_CHECK(cudaMemcpyAsync(s.d_probe_w_v, h_w_v, size_t(B) * sizeof(float), cudaMemcpyHostToDevice, s.stream));
  S7_CUDA_CHECK(cudaMemcpyAsync(s.d_probe_w_m, h_w_m, size_t(B) * sizeof(float), cudaMemcpyHostToDevice, s.stream));

  QuantizeAllParamsDevice(s, false, false);
  PdeDerivedFwd(s, geo, s.d_qparams);
  PrepareCatcherWeights(s, geo, s.d_qparams, 0);
  PrepareCatcherWeights(s, geo, s.d_qparams, 1);

  float* Q_det = s.d_warm_Q_save;
  float* XA_det = s.d_warm_XA_save;
  float* XB_det = s.d_warm_X_save;
  if (fixed_prefix) {
    S7_CUDA_CHECK(cudaMemcpyAsync(s.d_dQ_cur, h_S_init, size_t(B) * 36 * N * sizeof(float),
                                  cudaMemcpyHostToDevice, s.stream));
    ConvertSpinToQDevice(B, N, s.d_dQ_cur, Q_det, s.stream);
    S7_CUDA_CHECK(cudaMemcpyAsync(s.d_e_in_p, h_X_init, 2 * stride * sizeof(float),
                                  cudaMemcpyHostToDevice, s.stream));
    UnpackXaxbChFirstToLastKernel<<<(int(stride) + 255) / 256, 256, 0, s.stream>>>(
        B, N, s.d_e_in_p, XA_det, XB_det);
  } else {
    const uint8_t* ct0 = s.d_warm_boards;
    PdeRelaxFwd(s, geo, B, ct0, nullptr, s.hcfg.K_pde, s.d_Q_hist, s.d_Bf_q_final);
    const float* Q_c0 = s.d_Q_hist + size_t(s.hcfg.K_pde) * B * 36 * N;
    StemFwd(s, geo, B, ct0, s.d_qparams, Q_c0, s.d_Bf_q_final, s.d_u);
    CatcherRelaxFwd(s, geo, B, s.d_qparams, 0, s.d_u, s.d_u, nullptr, s.hcfg.K_2a, use_bf16, s.d_X_hist);
    const float* d_XA0 = s.d_X_hist + size_t(s.hcfg.K_2a) * stride;
    CatcherRelaxFwd(s, geo, B, s.d_qparams, 1, d_XA0, d_XA0, nullptr, s.hcfg.K_2b, use_bf16,
                    s.d_X_hist + size_t(s.hcfg.K_2a) * stride);

    S7_CUDA_CHECK(cudaMemcpyAsync(Q_det, Q_c0, size_t(B) * 36 * N * sizeof(float), cudaMemcpyDeviceToDevice, s.stream));
    S7_CUDA_CHECK(cudaMemcpyAsync(XA_det, d_XA0, stride * sizeof(float), cudaMemcpyDeviceToDevice, s.stream));
    S7_CUDA_CHECK(cudaMemcpyAsync(XB_det, s.d_X_hist + size_t(s.hcfg.K_2a + s.hcfg.K_2b) * stride,
                                  stride * sizeof(float), cudaMemcpyDeviceToDevice, s.stream));

    for (int j = 1; j <= n_nograd; ++j) {
      const uint8_t* ctj = s.d_warm_boards + size_t(j) * BN;
      PdeRelaxFwd(s, geo, B, ctj, Q_det, kw_p, s.d_Q_hist, s.d_Bf_q_final);
      S7_CUDA_CHECK(cudaMemcpyAsync(Q_det, s.d_Q_hist + size_t(kw_p) * B * 36 * N,
                                    size_t(B) * 36 * N * sizeof(float), cudaMemcpyDeviceToDevice, s.stream));
      StemFwd(s, geo, B, ctj, s.d_qparams, Q_det, s.d_Bf_q_final, s.d_u);
      DualStageWarmFwdStep(s, geo, B, s.d_qparams, XA_det, XB_det, s.d_u, kw_2a, kw_2b, use_bf16,
                           XA_det, XB_det);
    }
  }

  // Differentiable suffix: gh ExactXAXB warm hops
  const bool save_q_full = (gh * kw_p + 1 <= S7TrainerImpl::kMaxWarmHops);
  const int start_j = fixed_prefix ? 0 : (1 + n_nograd);
  for (int h = 0; h < gh; ++h) {
    const int j = start_j + h;
    const uint8_t* ctj = s.d_warm_boards + size_t(j) * BN;
    float* u_h = s.d_warm_u_save + size_t(h) * stride;
    float* Bf_h = s.d_warm_Bf_save + size_t(h) * B * 36 * N;

    float* Q_out = nullptr;
    if (save_q_full) {
      float* Q_hist_h = s.d_warm_Q_save + size_t(h * kw_p) * B * 36 * N;
      Q_out = Q_hist_h + size_t(kw_p) * B * 36 * N;
      PdeRelaxFwd(s, geo, B, ctj, Q_hist_h, kw_p, Q_hist_h, Bf_h);
    } else {
      float* Q_in = s.d_warm_Q_save + size_t(h) * B * 36 * N;
      Q_out = s.d_warm_Q_save + size_t(h + 1) * B * 36 * N;
      PdeRelaxFwd(s, geo, B, ctj, Q_in, kw_p, s.d_Q_hist, Bf_h);
      S7_CUDA_CHECK(cudaMemcpyAsync(Q_out, s.d_Q_hist + size_t(kw_p) * B * 36 * N,
                                    size_t(B) * 36 * N * sizeof(float), cudaMemcpyDeviceToDevice, s.stream));
    }
    StemFwd(s, geo, B, ctj, s.d_qparams, Q_out, Bf_h, u_h);

    const float* XA_in = s.d_warm_XA_save + size_t(h) * stride;
    float* XA_out = s.d_warm_XA_save + size_t(h + 1) * stride;
    const float* XB_in = s.d_warm_X_save + size_t(h) * stride;
    float* XB_out = s.d_warm_X_save + size_t(h + 1) * stride;
    DualStageWarmFwdStep(s, geo, B, s.d_qparams, XA_in, XB_in, u_h, kw_2a, kw_2b, use_bf16, XA_out, XB_out);
  }

  const float* XB_w = s.d_warm_X_save + size_t(gh) * stride;
  const uint8_t* ct_last = s.d_warm_boards + size_t(start_j + gh - 1) * BN;
  ReadoutFwd(s, B, N, ct_last, s.d_qparams, XB_w, 0.0f, 0ULL,
             s.d_lg, s.d_val, s.d_mar, s.d_sv, s.d_sm);

  std::vector<float> h_lg(BN), h_v(B), h_m(B);
  S7_CUDA_CHECK(cudaMemcpyAsync(h_lg.data(), s.d_lg, size_t(BN) * sizeof(float), cudaMemcpyDeviceToHost, s.stream));
  S7_CUDA_CHECK(cudaMemcpyAsync(h_v.data(), s.d_val, size_t(B) * sizeof(float), cudaMemcpyDeviceToHost, s.stream));
  S7_CUDA_CHECK(cudaMemcpyAsync(h_m.data(), s.d_mar, size_t(B) * sizeof(float), cudaMemcpyDeviceToHost, s.stream));

  // Reverse-time BPTT through gh hops (exact ExactXAXB lower-triangular adjoint!)
  ReadoutBwd(s, B, N, ct_last, s.d_qparams, XB_w, s.d_probe_w_lg, s.d_probe_w_v, s.d_probe_w_m, nullptr,
             s.d_dX_cur, s.d_grads);
  S7_CUDA_CHECK(cudaMemsetAsync(s.d_dXA_cur, 0, stride * sizeof(float), s.stream));
  S7_CUDA_CHECK(cudaMemsetAsync(s.d_dQ_cur, 0, size_t(B) * 36 * N * sizeof(float), s.stream));

  for (int h = gh - 1; h >= 0; --h) {
    const int j = start_j + h;
    const uint8_t* ctj = s.d_warm_boards + size_t(j) * BN;
    const float* XA_in = s.d_warm_XA_save + size_t(h) * stride;
    const float* XA_out = s.d_warm_XA_save + size_t(h + 1) * stride;
    const float* XB_in = s.d_warm_X_save + size_t(h) * stride;
    const float* u_h = s.d_warm_u_save + size_t(h) * stride;
    const float* Bf_h = s.d_warm_Bf_save + size_t(h) * B * 36 * N;

    DualStageWarmBwdStep(s, geo, B, s.d_qparams, XA_in, XB_in, u_h, XA_out, kw_2a, kw_2b, use_bf16, s.d_grads);

    const float* Q_out = s.d_warm_Q_save + size_t(save_q_full ? ((h + 1) * kw_p) : (h + 1)) * B * 36 * N;
    S7_CUDA_CHECK(cudaMemsetAsync(s.d_dBf_q_cur, 0, size_t(B) * 36 * N * sizeof(float), s.stream));
    StemBwd(s, geo, B, ctj, s.d_qparams, Q_out, Bf_h, s.d_du, s.d_dQ_cur, s.d_dBf_q_cur, s.d_grads);

    const float* Q_hist_h = nullptr;
    if (save_q_full) {
      Q_hist_h = s.d_warm_Q_save + size_t(h * kw_p) * B * 36 * N;
    } else {
      const float* Q_in = s.d_warm_Q_save + size_t(h) * B * 36 * N;
      PdeRelaxFwd(s, geo, B, ctj, Q_in, kw_p, s.d_Q_hist, nullptr);
      Q_hist_h = s.d_Q_hist;
    }
    PdeRelaxBwd(s, geo, B, ctj, s.d_qparams, kw_p, Q_hist_h, s.d_dQ_cur, s.d_dBf_q_cur,
                s.d_Bf_q_final, s.d_grads);
    S7_CUDA_CHECK(cudaMemcpyAsync(s.d_dQ_cur, s.d_Bf_q_final, size_t(B) * 36 * N * sizeof(float),
                                  cudaMemcpyDeviceToDevice, s.stream));
  }

  S7_CUDA_CHECK(cudaStreamSynchronize(s.stream));
  double total = 0.0;
  for (int i = 0; i < BN; ++i) total += double(h_w_lg[i]) * double(h_lg[i]);
  for (int b = 0; b < B; ++b) total += double(h_w_v[b]) * double(h_v[b]) + double(h_w_m[b]) * double(h_m[b]);
  return total;
}

double S7CudaTrainer::ForwardBackwardRhoProbe(
    int R, int C, int B, int stage,
    const float* h_X_cold, const float* h_u,
    const float* h_v_fixed, const float* h_sw,
    float cfp_target, float weight, float* out_rho_max) {
  auto& s = *impl_;
  const DevBoardGeo& geo = (R == 11 && C == 11) ? s.geo11 : s.geo9;
  const size_t stride = size_t(B) * geo.N * kS7Dtot;
  ZeroGrads();
  S7_CUDA_CHECK(cudaMemsetAsync(s.d_loss_acc, 0, 16 * sizeof(float), s.stream));
  QuantizeAllParamsDevice(s, false, false);
  PrepareCatcherWeights(s, geo, s.d_qparams, stage);

  // Stage host inputs into non-aliasing buffers (d_X_hist[0], d_u, d_warm_X_save[0], d_att_mask)
  S7_CUDA_CHECK(cudaMemcpyAsync(s.d_X_hist, h_X_cold, stride * sizeof(float), cudaMemcpyHostToDevice, s.stream));
  S7_CUDA_CHECK(cudaMemcpyAsync(s.d_u, h_u, stride * sizeof(float), cudaMemcpyHostToDevice, s.stream));
  const float* d_vf = nullptr;
  if (h_v_fixed != nullptr) {
    S7_CUDA_CHECK(cudaMemcpyAsync(s.d_warm_X_save, h_v_fixed, stride * sizeof(float), cudaMemcpyHostToDevice, s.stream));
    d_vf = s.d_warm_X_save;
  }
  const float* d_sw_p = nullptr;
  if (h_sw != nullptr) {
    S7_CUDA_CHECK(cudaMemcpyAsync(s.d_att_mask, h_sw, size_t(B) * sizeof(float), cudaMemcpyHostToDevice, s.stream));
    d_sw_p = s.d_att_mask;
  }

  double exact_loss = 0.0;
  CatcherRhoHingeFwdBwd(s, geo, B, s.d_qparams, stage,
                        s.d_X_hist, nullptr, s.d_u, d_sw_p,
                        weight, cfp_target, 12345ULL, /*power_iters=*/0, d_vf,
                        s.d_grads, s.d_loss_acc + 9, s.d_loss_acc + 10, &exact_loss);
  if (out_rho_max != nullptr) {
    S7_CUDA_CHECK(cudaMemcpyAsync(out_rho_max, s.d_loss_acc + 10, sizeof(float), cudaMemcpyDeviceToHost, s.stream));
  }
  S7_CUDA_CHECK(cudaStreamSynchronize(s.stream));
  return exact_loss;
}

float S7CudaTrainer::ClipAndStep(float max_norm, float lr_muon, float lr_adam, float wd,
                                 float lr_scale, float ema_decay, bool update_ema, bool step_aux) {
  return ClipGradNormAndOptimizerStep(*impl_, max_norm, lr_muon, lr_adam, wd, lr_scale,
                                      ema_decay, update_ema, step_aux);
}

void S7CudaTrainer::MeasureDiagnostics(int R, int C, const uint8_t* d_ct_128,
                                       float& out_xi_k24, float& out_xi_k64,
                                       float& out_r10_r0_k24, float& out_p2_d1, float& out_p2_d2,
                                       float& out_rho_mean, float& out_rho_max, float& out_rel_fp,
                                       StageRhoStats* out_s2a, StageRhoStats* out_s2b) {
  auto& s = *impl_;
  const DevBoardGeo& geo = (R == 11 && C == 11) ? s.geo11 : s.geo9;
  const int N = geo.N;
  const int nb = std::min(128, s.max_B);

  QuantizeAllParamsDevice(s, false, false);
  PdeDerivedFwd(s, geo, s.d_qparams);
  PrepareCatcherWeights(s, geo, s.d_qparams, 0);
  PrepareCatcherWeights(s, geo, s.d_qparams, 1);

  std::vector<uint8_t> ct0(size_t(nb) * N), ct1(size_t(nb) * N);
  S7_CUDA_CHECK(cudaMemcpy(ct0.data(), d_ct_128, ct0.size(), cudaMemcpyDeviceToHost));
  ct1 = ct0;
  for (int b = 0; b < nb; ++b) {
    uint8_t& c = ct1[size_t(b) * N + 5];
    c = (c == 2) ? 0 : 2;
  }

  auto run_reach = [&](int K, float& xi_out, float& r10_r0_out) {
    std::vector<float> Q0(size_t(nb) * 36 * N), Q1(size_t(nb) * 36 * N);
    auto run_k = [&](const std::vector<uint8_t>& ct, std::vector<float>& Q_out) {
      S7_CUDA_CHECK(cudaMemcpy(s.d_ct_tmp, ct.data(), ct.size(), cudaMemcpyHostToDevice));
      int rem = K;
      const float* Q_in = nullptr;
      while (rem > 0) {
        const int chunk = std::min(rem, 32);
        PdeRelaxFwd(s, geo, nb, s.d_ct_tmp, Q_in, chunk, s.d_Q_hist, nullptr);
        S7_CUDA_CHECK(cudaMemcpy(s.d_dQ_cur, s.d_Q_hist + size_t(chunk) * nb * 36 * N,
                                 size_t(nb) * 36 * N * sizeof(float), cudaMemcpyDeviceToDevice));
        Q_in = s.d_dQ_cur;
        rem -= chunk;
      }
      S7_CUDA_CHECK(cudaMemcpy(Q_out.data(), s.d_dQ_cur, Q_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    };
    run_k(ct0, Q0);
    run_k(ct1, Q1);
    double r_rms[11] = {};
    for (int b = 0; b < nb; ++b) {
      for (int ch = 0; ch < 36; ++ch) {
        for (int r = 0; r < R; ++r) {
          for (int c = 0; c < C; ++c) {
            const size_t pos = (size_t(b) * 36 + ch) * N + r * C + c;
            const double d = double(Q1[pos]) - double(Q0[pos]);
            r_rms[r] += d * d;
          }
        }
      }
    }
    for (int r = 0; r < R; ++r) r_rms[r] = std::sqrt(r_rms[r] / double(nb * 36 * C));
    r10_r0_out = float(r_rms[R - 1] / std::max(1e-12, r_rms[0]));
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    const int npts = R - 2;
    for (int r = 2; r < R; ++r) {
      const double x = double(r);
      const double y = std::log(std::max(r_rms[r], 1e-12) / std::max(1e-12, r_rms[0]));
      sx += x; sy += y; sxx += x * x; sxy += x * y;
    }
    const double slope = (npts * sxy - sx * sy) / std::max(1e-12, npts * sxx - sx * sx);
    xi_out = (slope < -1e-4) ? float(-1.0 / slope) : 99.0f;
  };

  float r10_64 = 0.0f;
  run_reach(s.hcfg.K_pde, out_xi_k24, out_r10_r0_k24);
  run_reach(64, out_xi_k64, r10_64);

  // Period-2 Cayley check at K=62,63,64 on 64 boards
  const int nb64 = std::min(64, nb);
  S7_CUDA_CHECK(cudaMemcpy(s.d_ct_tmp, ct0.data(), size_t(nb64) * N, cudaMemcpyHostToDevice));
  PdeRelaxFwd(s, geo, nb64, s.d_ct_tmp, nullptr, 31, s.d_Q_hist, nullptr);
  S7_CUDA_CHECK(cudaMemcpy(s.d_dQ_cur, s.d_Q_hist + size_t(31) * nb64 * 36 * N,
                           size_t(nb64) * 36 * N * sizeof(float), cudaMemcpyDeviceToDevice));
  PdeRelaxFwd(s, geo, nb64, s.d_ct_tmp, s.d_dQ_cur, 31, s.d_Q_hist, nullptr);
  std::vector<float> q62(size_t(nb64) * 36 * N), q63(q62.size()), q64(q62.size());
  S7_CUDA_CHECK(cudaMemcpy(s.d_dQ_cur, s.d_Q_hist + size_t(31) * nb64 * 36 * N, q62.size() * sizeof(float), cudaMemcpyDeviceToDevice));
  S7_CUDA_CHECK(cudaMemcpy(q62.data(), s.d_dQ_cur, q62.size() * sizeof(float), cudaMemcpyDeviceToHost));
  PdeRelaxFwd(s, geo, nb64, s.d_ct_tmp, s.d_dQ_cur, 2, s.d_Q_hist, nullptr);
  S7_CUDA_CHECK(cudaMemcpy(q63.data(), s.d_Q_hist + size_t(1) * nb64 * 36 * N, q63.size() * sizeof(float), cudaMemcpyDeviceToHost));
  S7_CUDA_CHECK(cudaMemcpy(q64.data(), s.d_Q_hist + size_t(2) * nb64 * 36 * N, q64.size() * sizeof(float), cudaMemcpyDeviceToHost));
  double d1_sq = 0.0, d2_sq = 0.0;
  for (size_t i = 0; i < q62.size(); ++i) {
    const double a = double(q64[i]) - double(q63[i]);
    const double b = double(q64[i]) - double(q62[i]);
    d1_sq += a * a; d2_sq += b * b;
  }
  out_p2_d1 = float(std::sqrt(d1_sq / double(q62.size())));
  out_p2_d2 = float(std::sqrt(d2_sq / double(q62.size())));

  // Dual-Stage Catcher spectral radius rho (25-step FD power iteration on BOTH Stage 2A & Stage 2B!)
  const int nb16 = std::min(16, nb);
  const int B16N = nb16 * N;
  const int Xsz = B16N * kS7Dtot;
  const int per_b = N * kS7Dtot;

  S7_CUDA_CHECK(cudaMemcpy(s.d_ct_tmp, ct0.data(), size_t(B16N), cudaMemcpyHostToDevice));
  PdeRelaxFwd(s, geo, nb16, s.d_ct_tmp, nullptr, s.hcfg.K_pde, s.d_Q_hist, s.d_Bf_q_final);
  StemFwd(s, geo, nb16, s.d_ct_tmp, s.d_qparams, s.d_Q_hist + size_t(s.hcfg.K_pde) * nb16 * 36 * N, s.d_Bf_q_final, s.d_u);

  CatcherRelaxFwd(s, geo, nb16, s.d_qparams, 0, s.d_u, s.d_u, nullptr, s.hcfg.K_2a, false, s.d_X_hist);
  S7_CUDA_CHECK(cudaMemcpy(s.d_warm_XA_save, s.d_X_hist + size_t(s.hcfg.K_2a) * Xsz,
                           size_t(Xsz) * sizeof(float), cudaMemcpyDeviceToDevice));
  CatcherRelaxFwd(s, geo, nb16, s.d_qparams, 1, s.d_warm_XA_save, s.d_warm_XA_save, nullptr, s.hcfg.K_2b, false, s.d_X_hist);
  S7_CUDA_CHECK(cudaMemcpy(s.d_warm_X_save, s.d_X_hist + size_t(s.hcfg.K_2b) * Xsz,
                           size_t(Xsz) * sizeof(float), cudaMemcpyDeviceToDevice));

  auto measure_stage_rho = [&](int stage, const float* d_x_star, const float* d_anchor,
                               StageRhoStats& out_st) {
    std::vector<float> h_x(Xsz), h_tx(Xsz), h_v(Xsz), h_xp(Xsz), h_xm(Xsz), h_tp(Xsz), h_tm(Xsz);
    S7_CUDA_CHECK(cudaMemcpy(h_x.data(), d_x_star, size_t(Xsz) * sizeof(float), cudaMemcpyDeviceToHost));
    CatcherRelaxFwd(s, geo, nb16, s.d_qparams, stage, d_x_star, d_anchor, nullptr, 1, false, s.d_X_hist);
    S7_CUDA_CHECK(cudaMemcpy(h_tx.data(), s.d_X_hist + Xsz, size_t(Xsz) * sizeof(float), cudaMemcpyDeviceToHost));

    double rel_fp_sum = 0.0;
    for (int b = 0; b < nb16; ++b) {
      double dn = 0.0, xn = 0.0;
      for (int i = 0; i < per_b; ++i) {
        const double xv = h_x[b * per_b + i], d = h_tx[b * per_b + i] - xv;
        dn += d * d; xn += xv * xv;
      }
      rel_fp_sum += std::sqrt(dn) / std::max(1e-9, std::sqrt(xn));
    }
    out_st.rel_fp = float(rel_fp_sum / double(nb16));

    std::mt19937_64 rng(777ULL + uint64_t(stage) * 131ULL);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int b = 0; b < nb16; ++b) {
      double n2 = 0.0;
      for (int i = 0; i < per_b; ++i) { float rv = nd(rng); h_v[b * per_b + i] = rv; n2 += double(rv) * rv; }
      const float inv = float(1.0 / std::max(1e-9, std::sqrt(n2)));
      for (int i = 0; i < per_b; ++i) h_v[b * per_b + i] *= inv;
    }

    std::vector<double> rhos(nb16, 0.0);
    const float eps = 1e-3f;
    for (int it = 0; it < 25; ++it) {
      for (int i = 0; i < Xsz; ++i) { h_xp[i] = h_x[i] + eps * h_v[i]; h_xm[i] = h_x[i] - eps * h_v[i]; }
      S7_CUDA_CHECK(cudaMemcpy(s.d_X_hist, h_xp.data(), size_t(Xsz) * sizeof(float), cudaMemcpyHostToDevice));
      CatcherRelaxFwd(s, geo, nb16, s.d_qparams, stage, s.d_X_hist, d_anchor, nullptr, 1, false, s.d_X_hist);
      S7_CUDA_CHECK(cudaMemcpy(h_tp.data(), s.d_X_hist + Xsz, size_t(Xsz) * sizeof(float), cudaMemcpyDeviceToHost));
      S7_CUDA_CHECK(cudaMemcpy(s.d_X_hist, h_xm.data(), size_t(Xsz) * sizeof(float), cudaMemcpyHostToDevice));
      CatcherRelaxFwd(s, geo, nb16, s.d_qparams, stage, s.d_X_hist, d_anchor, nullptr, 1, false, s.d_X_hist);
      S7_CUDA_CHECK(cudaMemcpy(h_tm.data(), s.d_X_hist + Xsz, size_t(Xsz) * sizeof(float), cudaMemcpyDeviceToHost));
      for (int b = 0; b < nb16; ++b) {
        double n2 = 0.0;
        for (int i = 0; i < per_b; ++i) {
          const float jv = (h_tp[b * per_b + i] - h_tm[b * per_b + i]) / (2.0f * eps);
          h_v[b * per_b + i] = jv;
          n2 += double(jv) * jv;
        }
        rhos[b] = std::sqrt(n2);
        const float inv = float(1.0 / std::max(1e-12, rhos[b]));
        for (int i = 0; i < per_b; ++i) h_v[b * per_b + i] *= inv;
      }
    }
    double r_sum = 0.0, r_mx = 0.0;
    int ge90 = 0;
    for (double rv : rhos) {
      r_sum += rv;
      r_mx = std::max(r_mx, rv);
      if (rv >= 0.90) ++ge90;
    }
    out_st.rho_mean = float(r_sum / double(nb16));
    out_st.rho_max = float(r_mx);
    out_st.n_ge90 = ge90;
    out_st.n_total = nb16;
  };

  StageRhoStats st_a{}, st_b{};
  measure_stage_rho(0, s.d_warm_XA_save, s.d_u, st_a);
  measure_stage_rho(1, s.d_warm_X_save, s.d_warm_XA_save, st_b);
  out_rho_mean = std::max(st_a.rho_mean, st_b.rho_mean);
  out_rho_max = std::max(st_a.rho_max, st_b.rho_max);
  out_rel_fp = std::max(st_a.rel_fp, st_b.rel_fp);
  if (out_s2a) *out_s2a = st_a;
  if (out_s2b) *out_s2b = st_b;
}

}  // namespace s7train
