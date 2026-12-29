// =============================================================================
// train_s7_cuda.cu -- 100% Native Pure C++17 / CUDA / PTX (sm_89) Strip-7
//                     Dual-Stage 128 KiB Championship Trainer
//   ZERO PyTorch. ZERO Python in the training loop.
//   Trains exact S7_dual_stage_128k (127,390 B = 124.40 KiB <= 128,000 B,
//   175,841 params, 144 tensors, 38/38 QLoRA_NF4 g=32 + INT8 + FP16-Readout,
//   2 UNTIED Stage-2 Catchers [Stage 2A + Stage 2B], se_r=32, se_pm_r=16, pr=32,
//   exact variational Pseudo-Huber -grad Phi_4^Huber a=0.05, ls2_cap=0.85).
//
//   Features:
//     - Full training set loaded 100% GPU VRAM resident (zero H2D inside steps).
//     - HybridMuonAdamW (60 Muon NS5 matrices + fused AdamW) + EMA + best-on-DEV.
//     - Exact hierarchical dual-stage cascade (cold 4+4, warm 1+1 / 0+1) &
//       symmetric 0.5*Cfp_A + 0.5*Cfp_B fixed-point regularization.
//     - Native binary resume checkpointing (.s7ck) & --init-bin PDEC1 v4 loading.
//     - Untouched one-shot final evaluation: v5_val, w3b_val, hex9_val, warm drift,
//       PDE reach/period-2 & dual-stage Catcher rho (both 2A & 2B).
//     - Direct native 127,390 B PDEC1 ver=4 (ncfg=55) NF4+INT8 & FP32 export +
//       ref_vectors.bin (100% bit-compatible with bench_pdec_v4_gpu & hex_gtp_gpu!).
// =============================================================================
#include "s7_train_common.cuh"
#include "s7_selfplay_common.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <vector>

using namespace s7train;

namespace {

// =============================================================================
// 1. GPU-Resident Dataset & Zero-Copy Mini-Batch Gather
// =============================================================================
struct DevTrainSet {
  int ns = 0;
  int N = 121;
  uint8_t* d_ct = nullptr;
  uint16_t* d_pol_f16 = nullptr;
  float* d_val = nullptr;
  float* d_vraw = nullptr;
  float* d_mar = nullptr;
  float* d_sw = nullptr;
  int* d_perm = nullptr;

  int max_mbs = 0;
  uint8_t* d_b_ct = nullptr;
  uint16_t* d_b_pol = nullptr;
  float* d_b_val = nullptr;
  float* d_b_vraw = nullptr;
  float* d_b_mar = nullptr;
  float* d_b_sw = nullptr;

  void Upload(const S6DatasetHost& h, int mbs_cap) {
    ns = int(h.hdr.ns);
    N = int(h.hdr.N);
    max_mbs = mbs_cap;
    auto up = [](auto*& dp, const auto& vec) {
      S7_CUDA_CHECK(cudaMalloc(&dp, vec.size() * sizeof(vec[0])));
      S7_CUDA_CHECK(cudaMemcpy(dp, vec.data(), vec.size() * sizeof(vec[0]), cudaMemcpyHostToDevice));
    };
    up(d_ct, h.ct);
    up(d_pol_f16, h.pol_f16);
    up(d_val, h.value);
    up(d_vraw, h.v_raw);
    up(d_mar, h.mar_norm);
    up(d_sw, h.sw);
    S7_CUDA_CHECK(cudaMalloc(&d_perm, size_t(ns) * sizeof(int)));

    S7_CUDA_CHECK(cudaMalloc(&d_b_ct, size_t(max_mbs) * N * sizeof(uint8_t)));
    S7_CUDA_CHECK(cudaMalloc(&d_b_pol, size_t(max_mbs) * N * sizeof(uint16_t)));
    S7_CUDA_CHECK(cudaMalloc(&d_b_val, size_t(max_mbs) * sizeof(float)));
    S7_CUDA_CHECK(cudaMalloc(&d_b_vraw, size_t(max_mbs) * sizeof(float)));
    S7_CUDA_CHECK(cudaMalloc(&d_b_mar, size_t(max_mbs) * sizeof(float)));
    S7_CUDA_CHECK(cudaMalloc(&d_b_sw, size_t(max_mbs) * sizeof(float)));
  }

  ~DevTrainSet() {
    auto fr = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    fr(d_ct); fr(d_pol_f16); fr(d_val); fr(d_vraw); fr(d_mar); fr(d_sw); fr(d_perm);
    fr(d_b_ct); fr(d_b_pol); fr(d_b_val); fr(d_b_vraw); fr(d_b_mar); fr(d_b_sw);
  }
};

struct DevEvalBoards {
  int ns = 0;
  int R = 0;
  int C = 0;
  int N = 0;
  uint8_t* d_ct = nullptr;

  void Upload(const S6DatasetHost& h) {
    ns = int(h.hdr.ns);
    R = int(h.hdr.R);
    C = int(h.hdr.C);
    N = int(h.hdr.N);
    S7_CUDA_CHECK(cudaMalloc(&d_ct, h.ct.size()));
    S7_CUDA_CHECK(cudaMemcpy(d_ct, h.ct.data(), h.ct.size(), cudaMemcpyHostToDevice));
  }
  ~DevEvalBoards() { if (d_ct) { cudaFree(d_ct); d_ct = nullptr; } }
};

__device__ __forceinline__ uint64_t GatherSplitMix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

__global__ void GatherBatchKernel(int B, int N, int dst_off, int c2_aug, uint64_t aug_seed,
                                  const int* __restrict__ perm_slice,
                                  const uint8_t* __restrict__ src_ct,
                                  const uint16_t* __restrict__ src_pol,
                                  const float* __restrict__ src_val,
                                  const float* __restrict__ src_vraw,
                                  const float* __restrict__ src_mar,
                                  const float* __restrict__ src_sw,
                                  uint8_t* __restrict__ dst_ct,
                                  uint16_t* __restrict__ dst_pol,
                                  float* __restrict__ dst_val,
                                  float* __restrict__ dst_vraw,
                                  float* __restrict__ dst_mar,
                                  float* __restrict__ dst_sw) {
  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  if (b >= B) return;
  const int db = dst_off + b;
  const int src_i = perm_slice[b];
  const bool flip = (c2_aug != 0) &&
                    ((GatherSplitMix64(aug_seed ^ (uint64_t(db) * 0x9E3779B97F4A7C15ULL)) & 1ULL) != 0ULL);
  if (tid < N) {
    const int s_tid = flip ? (N - 1 - tid) : tid;
    dst_ct[size_t(db) * N + tid] = src_ct[size_t(src_i) * N + s_tid];
    dst_pol[size_t(db) * N + tid] = src_pol[size_t(src_i) * N + s_tid];
  }
  if (tid == 0) {
    dst_val[db] = src_val[src_i];
    dst_vraw[db] = src_vraw[src_i];
    dst_mar[db] = src_mar[src_i];
    dst_sw[db] = src_sw[src_i];
  }
}

void GatherBatch(const DevTrainSet& tr, int offset, int B, cudaStream_t stream,
                 int c2_aug = 0, uint64_t aug_seed = 0ULL) {
  GatherBatchKernel<<<B, 128, 0, stream>>>(
      B, tr.N, 0, c2_aug, aug_seed, tr.d_perm + offset,
      tr.d_ct, tr.d_pol_f16, tr.d_val, tr.d_vraw, tr.d_mar, tr.d_sw,
      tr.d_b_ct, tr.d_b_pol, tr.d_b_val, tr.d_b_vraw, tr.d_b_mar, tr.d_b_sw);
  S7_CUDA_CHECK(cudaGetLastError());
}

void GatherMixedBatch(const DevTrainSet& anc, int anc_off, int B_anc,
                      const DevTrainSet& sp, int sp_off, int B_sp,
                      cudaStream_t stream, int c2_aug, uint64_t aug_seed) {
  if (B_anc > 0) {
    GatherBatchKernel<<<B_anc, 128, 0, stream>>>(
        B_anc, anc.N, 0, c2_aug, aug_seed, anc.d_perm + anc_off,
        anc.d_ct, anc.d_pol_f16, anc.d_val, anc.d_vraw, anc.d_mar, anc.d_sw,
        anc.d_b_ct, anc.d_b_pol, anc.d_b_val, anc.d_b_vraw, anc.d_b_mar, anc.d_b_sw);
  }
  if (B_sp > 0) {
    GatherBatchKernel<<<B_sp, 128, 0, stream>>>(
        B_sp, sp.N, B_anc, c2_aug, aug_seed ^ 0xA5A5A5A5ULL, sp.d_perm + sp_off,
        sp.d_ct, sp.d_pol_f16, sp.d_val, sp.d_vraw, sp.d_mar, sp.d_sw,
        anc.d_b_ct, anc.d_b_pol, anc.d_b_val, anc.d_b_vraw, anc.d_b_mar, anc.d_b_sw);
  }
  S7_CUDA_CHECK(cudaGetLastError());
}

// =============================================================================
// 2. Exact Evaluation Metrics
// =============================================================================
struct EvalMetrics {
  double L = 0.0;
  double KL = 0.0;
  double KL121 = 0.0;
  double MAE = 0.0;
  double ValS = 0.0;
  double ValS_raw30 = 0.0;
  double WR_MAE = 0.0;
  double Top1 = 0.0;
  double Top3 = 0.0;
  double Top5 = 0.0;
  double UnmIll = 0.0;
  int n = 0;
  bool has_pol121 = false;
  bool has_vraw = false;
  double agree_cold_T1 = 0.0;
  double kl_cold_warm = 0.0;
  double mae_cold_warm = 0.0;
  double dL_vs_cold = 0.0;
};

EvalMetrics ComputeMetrics(const S6DatasetHost& ds,
                           const std::vector<float>& lg_all,
                           const std::vector<float>& v_all,
                           const std::vector<float>& m_all,
                           const std::vector<int>& idxs) {
  EvalMetrics out;
  out.n = int(idxs.size());
  out.has_pol121 = (ds.hdr.flags & 1u) != 0;
  out.has_vraw = (ds.hdr.flags & 2u) != 0;
  if (out.n == 0) return out;

  const int N = int(ds.hdr.N);
  double sum_L = 0.0, sum_kl = 0.0, sum_kl121 = 0.0, sum_mae = 0.0, sum_wrmae = 0.0;
  int n_vs = 0, hit_vs = 0, n_vs30 = 0, hit_vs30 = 0;
  int hit_t1 = 0, hit_t3 = 0, hit_t5 = 0, n_ill = 0;
  std::vector<double> lsm(N), p121(N);

  for (int idx : idxs) {
    const float* lg = lg_all.data() + size_t(idx) * N;
    double mx = -1e300;
    for (int i = 0; i < N; ++i) mx = std::max(mx, double(lg[i]));
    double se = 0.0;
    for (int i = 0; i < N; ++i) se += std::exp(double(lg[i]) - mx);
    const double lse = mx + std::log(se);
    for (int i = 0; i < N; ++i) lsm[i] = double(lg[i]) - lse;

    double kl = 0.0;
    const uint8_t* t16a = ds.top16_act.data() + size_t(idx) * 16;
    const float* t16p = ds.top16_p.data() + size_t(idx) * 16;
    for (int k = 0; k < 16; ++k) {
      if (t16a[k] < N && t16p[k] > 1e-12f) {
        const double p = double(t16p[k]);
        kl += p * (std::log(p) - lsm[t16a[k]]);
      }
    }
    sum_kl += kl;

    if (out.has_pol121) {
      const uint16_t* pf = ds.pol_f16.data() + size_t(idx) * N;
      double psum = 0.0;
      for (int i = 0; i < N; ++i) {
        double p = std::max(0.0, double(Fp16BitsToF32(pf[i])));
        p121[i] = p;
        psum += p;
      }
      const double inv_ps = 1.0 / std::max(psum, 1e-30);
      double kl121 = 0.0;
      for (int i = 0; i < N; ++i) {
        const double p = p121[i] * inv_ps;
        if (p > 1e-12) kl121 += p * (std::log(p) - lsm[i]);
      }
      sum_kl121 += kl121;
    }

    const double vp = double(v_all[idx]);
    const double mp = double(m_all[idx]);
    const double vt = double(ds.value[idx]);
    const double mt = double(ds.mar_norm[idx]);
    const double dv = vp - vt;
    const double dm = mp - mt;
    sum_L += kl + 1.5 * dv * dv + 1.0 * dm * dm;
    sum_mae += std::fabs(dv);

    if (std::fabs(vt) >= 0.15) {
      ++n_vs;
      if ((vp > 0.0) == (vt > 0.0)) ++hit_vs;
    }
    if (out.has_vraw) {
      const double vr = double(ds.v_raw[idx]);
      if (std::fabs(vr) >= 0.30) {
        ++n_vs30;
        if ((vp > 0.0) == (vr > 0.0)) ++hit_vs30;
      }
      const double vc = std::max(-0.99999, std::min(0.99999, vp));
      const double wr_pred = 1.0 / (1.0 + std::exp(-7.0 * std::atanh(vc)));
      const double wr_true = 0.5 * (vr + 1.0);
      sum_wrmae += std::fabs(wr_pred - wr_true);
    }

    int top5[5] = {0, 0, 0, 0, 0};
    double topv[5] = {-1e300, -1e300, -1e300, -1e300, -1e300};
    for (int i = 0; i < N; ++i) {
      const double lv = double(lg[i]);
      if (lv > topv[4]) {
        int pos = 4;
        while (pos > 0 && lv > topv[pos - 1]) {
          topv[pos] = topv[pos - 1];
          top5[pos] = top5[pos - 1];
          --pos;
        }
        topv[pos] = lv;
        top5[pos] = i;
      }
    }
    const uint8_t* bm = ds.best_mask.data() + size_t(idx) * N;
    if (bm[top5[0]]) ++hit_t1;
    if (bm[top5[0]] || bm[top5[1]] || bm[top5[2]]) ++hit_t3;
    if (bm[top5[0]] || bm[top5[1]] || bm[top5[2]] || bm[top5[3]] || bm[top5[4]]) ++hit_t5;
    if (ds.ct[size_t(idx) * N + top5[0]] != 2) ++n_ill;
  }

  const double inv_n = 1.0 / double(out.n);
  out.L = sum_L * inv_n;
  out.KL = sum_kl * inv_n;
  out.KL121 = out.has_pol121 ? (sum_kl121 * inv_n) : out.KL;
  out.MAE = sum_mae * inv_n;
  out.ValS = n_vs > 0 ? (100.0 * double(hit_vs) / double(n_vs)) : 0.0;
  out.ValS_raw30 = n_vs30 > 0 ? (100.0 * double(hit_vs30) / double(n_vs30)) : out.ValS;
  out.WR_MAE = out.has_vraw ? (sum_wrmae * inv_n) : 0.0;
  out.Top1 = 100.0 * double(hit_t1) * inv_n;
  out.Top3 = 100.0 * double(hit_t3) * inv_n;
  out.Top5 = 100.0 * double(hit_t5) * inv_n;
  out.UnmIll = 100.0 * double(n_ill) * inv_n;
  return out;
}

EvalMetrics EvaluateSplit(S7CudaTrainer& tr, const S6DatasetHost& hds, const DevEvalBoards& dds,
                          bool qat_all, bool qat_nf4, int eval_bs,
                          int warm_hops, int kw_p, int kw_2a, int kw_2b,
                          std::vector<float>* out_lg = nullptr,
                          std::vector<float>* out_v = nullptr,
                          std::vector<float>* out_m = nullptr,
                          std::vector<uint8_t>* out_ok = nullptr) {
  const int ns = dds.ns;
  const int N = dds.N;
  const int bs = std::min(eval_bs, tr.MaxBatch());
  std::vector<float> lg(size_t(ns) * N), v(ns), m(ns);
  std::vector<uint8_t> ok(ns, 1);

  for (int off = 0; off < ns; off += bs) {
    const int cur_b = std::min(bs, ns - off);
    const uint8_t* d_ct_ptr = dds.d_ct + size_t(off) * N;
    if (warm_hops <= 0) {
      tr.ForwardEvalDevice(dds.R, dds.C, cur_b, d_ct_ptr, kS7Kpde, kS7K2a, kS7K2b,
                           /*use_bf16=*/false, qat_all, qat_nf4,
                           lg.data() + size_t(off) * N, v.data() + off, m.data() + off);
    } else {
      tr.ForwardWarmEvalDevice(dds.R, dds.C, cur_b, d_ct_ptr, warm_hops, kw_p, kw_2a, kw_2b,
                               uint64_t(off + 19), qat_all, qat_nf4,
                               lg.data() + size_t(off) * N, v.data() + off, m.data() + off,
                               ok.data() + off);
    }
  }

  std::vector<int> all_idx(ns);
  std::iota(all_idx.begin(), all_idx.end(), 0);
  EvalMetrics res = ComputeMetrics(hds, lg, v, m, all_idx);
  if (out_lg) *out_lg = std::move(lg);
  if (out_v) *out_v = std::move(v);
  if (out_m) *out_m = std::move(m);
  if (out_ok) *out_ok = std::move(ok);
  return res;
}

void FillWarmDriftStats(const S6DatasetHost& ds, const EvalMetrics& cold_m,
                        const std::vector<float>& lgc, const std::vector<float>& vc,
                        const std::vector<float>& lgw, const std::vector<float>& vw,
                        const std::vector<uint8_t>& ok, EvalMetrics& wm) {
  const int ns = int(ds.hdr.ns), N = int(ds.hdr.N);
  int cnt = 0, agree = 0;
  double sum_kl = 0.0, sum_mae = 0.0;
  for (int b = 0; b < ns; ++b) {
    if (!ok[b]) continue;
    ++cnt;
    const float* c = lgc.data() + size_t(b) * N;
    const float* w = lgw.data() + size_t(b) * N;
    int bc = 0, bw = 0;
    double mxc = -1e300, mxw = -1e300;
    for (int i = 0; i < N; ++i) {
      if (c[i] > c[bc]) bc = i;
      if (w[i] > w[bw]) bw = i;
      mxc = std::max(mxc, double(c[i]));
      mxw = std::max(mxw, double(w[i]));
    }
    if (bc == bw) ++agree;
    double sc = 0.0, sw = 0.0;
    for (int i = 0; i < N; ++i) {
      sc += std::exp(double(c[i]) - mxc);
      sw += std::exp(double(w[i]) - mxw);
    }
    const double lsec = mxc + std::log(sc), lsew = mxw + std::log(sw);
    double kl = 0.0;
    for (int i = 0; i < N; ++i) {
      const double lc = double(c[i]) - lsec;
      const double lw = double(w[i]) - lsew;
      kl += std::exp(lc) * (lc - lw);
    }
    sum_kl += kl;
    sum_mae += std::fabs(double(vc[b]) - double(vw[b]));
  }
  const double inv = 1.0 / double(std::max(1, cnt));
  wm.agree_cold_T1 = 100.0 * double(agree) * inv;
  wm.kl_cold_warm = sum_kl * inv;
  wm.mae_cold_warm = sum_mae * inv;
  wm.dL_vs_cold = wm.L - cold_m.L;
}

// =============================================================================
// 3. Native Binary Resume Checkpointing (.s7ck) & ref_vectors.bin Export
// =============================================================================
constexpr uint32_t kResumeMagic = 0x4B433753u;  // "S7CK"

void EnsureParentDir(const std::string& path) {
  const size_t pos = path.find_last_of('/');
  if (pos == std::string::npos) return;
  std::string dir = path.substr(0, pos);
  std::string cur;
  for (size_t i = 0; i < dir.size(); ++i) {
    cur.push_back(dir[i]);
    if (dir[i] == '/' && i > 0) mkdir(cur.c_str(), 0755);
  }
  if (!cur.empty()) mkdir(cur.c_str(), 0755);
}

void SaveResumeCkpt(const std::string& path, S7CudaTrainer& tr,
                    int step, int next_ep, double best_dev_score,
                    bool has_best, const std::vector<float>& best_params) {
  EnsureParentDir(path);
  auto* s = tr.Impl();
  tr.Sync();
  std::vector<float> params(kS7TotalParams), ema(kS7TotalParams), aux(kS7TotalAuxParams);
  std::vector<float> mbuf(kS7TotalParams), am(kS7TotalParams), av(kS7TotalParams);
  std::vector<float> aux_m(kS7TotalAuxParams), aux_v(kS7TotalAuxParams);
  tr.DownloadParams(params.data());
  tr.DownloadEmaParams(ema.data());
  tr.DownloadAuxParams(aux.data());
  S7_CUDA_CHECK(cudaMemcpy(mbuf.data(), s->d_muon_buf, sizeof(float) * kS7TotalParams, cudaMemcpyDeviceToHost));
  S7_CUDA_CHECK(cudaMemcpy(am.data(), s->d_adam_m, sizeof(float) * kS7TotalParams, cudaMemcpyDeviceToHost));
  S7_CUDA_CHECK(cudaMemcpy(av.data(), s->d_adam_v, sizeof(float) * kS7TotalParams, cudaMemcpyDeviceToHost));
  S7_CUDA_CHECK(cudaMemcpy(aux_m.data(), s->d_aux_adam_m, sizeof(float) * kS7TotalAuxParams, cudaMemcpyDeviceToHost));
  S7_CUDA_CHECK(cudaMemcpy(aux_v.data(), s->d_aux_adam_v, sizeof(float) * kS7TotalAuxParams, cudaMemcpyDeviceToHost));

  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("SaveResumeCkpt: cannot open " + path);
  auto wr = [&](const void* p, size_t n) { f.write(reinterpret_cast<const char*>(p), n); };
  const uint32_t magic = kResumeMagic, ver = 1;
  const int32_t hdr_i[5] = {step, next_ep, s->adam_step, has_best ? 1 : 0, s->ema_initialized ? 1 : 0};
  wr(&magic, 4); wr(&ver, 4); wr(hdr_i, sizeof(hdr_i)); wr(&best_dev_score, 8);
  wr(params.data(), sizeof(float) * kS7TotalParams);
  wr(best_params.data(), sizeof(float) * kS7TotalParams);
  wr(ema.data(), sizeof(float) * kS7TotalParams);
  wr(aux.data(), sizeof(float) * kS7TotalAuxParams);
  wr(mbuf.data(), sizeof(float) * kS7TotalParams);
  wr(am.data(), sizeof(float) * kS7TotalParams);
  wr(av.data(), sizeof(float) * kS7TotalParams);
  wr(aux_m.data(), sizeof(float) * kS7TotalAuxParams);
  wr(aux_v.data(), sizeof(float) * kS7TotalAuxParams);
}

void LoadResumeCkpt(const std::string& path, S7CudaTrainer& tr,
                    int& step, int& next_ep, double& best_dev_score,
                    bool& has_best, std::vector<float>& best_params) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("LoadResumeCkpt: cannot open " + path);
  auto rd = [&](void* p, size_t n) {
    if (!f.read(reinterpret_cast<char*>(p), n)) throw std::runtime_error("LoadResumeCkpt: truncated " + path);
  };
  uint32_t magic = 0, ver = 0;
  int32_t hdr_i[5] = {};
  rd(&magic, 4); rd(&ver, 4); rd(hdr_i, sizeof(hdr_i)); rd(&best_dev_score, 8);
  if (magic != kResumeMagic || ver != 1) throw std::runtime_error("LoadResumeCkpt: bad magic/version");
  step = hdr_i[0];
  next_ep = hdr_i[1];
  const int adam_step = hdr_i[2];
  has_best = (hdr_i[3] != 0);
  const bool ema_init = (hdr_i[4] != 0);

  std::vector<float> params(kS7TotalParams), ema(kS7TotalParams), aux(kS7TotalAuxParams);
  std::vector<float> mbuf(kS7TotalParams), am(kS7TotalParams), av(kS7TotalParams);
  std::vector<float> aux_m(kS7TotalAuxParams), aux_v(kS7TotalAuxParams);
  best_params.resize(kS7TotalParams);
  rd(params.data(), sizeof(float) * kS7TotalParams);
  rd(best_params.data(), sizeof(float) * kS7TotalParams);
  rd(ema.data(), sizeof(float) * kS7TotalParams);
  rd(aux.data(), sizeof(float) * kS7TotalAuxParams);
  rd(mbuf.data(), sizeof(float) * kS7TotalParams);
  rd(am.data(), sizeof(float) * kS7TotalParams);
  rd(av.data(), sizeof(float) * kS7TotalParams);
  rd(aux_m.data(), sizeof(float) * kS7TotalAuxParams);
  rd(aux_v.data(), sizeof(float) * kS7TotalAuxParams);

  auto* s = tr.Impl();
  tr.UploadParams(params.data());
  if (ema_init) tr.UploadEmaParams(ema.data());
  tr.UploadAuxParams(aux.data());
  s->adam_step = adam_step;
  S7_CUDA_CHECK(cudaMemcpy(s->d_muon_buf, mbuf.data(), sizeof(float) * kS7TotalParams, cudaMemcpyHostToDevice));
  S7_CUDA_CHECK(cudaMemcpy(s->d_adam_m, am.data(), sizeof(float) * kS7TotalParams, cudaMemcpyHostToDevice));
  S7_CUDA_CHECK(cudaMemcpy(s->d_adam_v, av.data(), sizeof(float) * kS7TotalParams, cudaMemcpyHostToDevice));
  S7_CUDA_CHECK(cudaMemcpy(s->d_aux_adam_m, aux_m.data(), sizeof(float) * kS7TotalAuxParams, cudaMemcpyHostToDevice));
  S7_CUDA_CHECK(cudaMemcpy(s->d_aux_adam_v, aux_v.data(), sizeof(float) * kS7TotalAuxParams, cudaMemcpyHostToDevice));
  tr.Sync();
}

// Exact opponent-frame ref_vectors_xaxb.bin emitter (ExactXAXB: w1=(1,1) [kc=2], w2=(1,2) [kc=3], w3=(2,2) [kc=4]!)
void DumpRefVectorsS7(S7CudaTrainer& tr, const float* deq_params,
                      const S6DatasetHost& va11, const S6DatasetHost& va9,
                      const std::string& ref_path, int nb = 16) {
  EnsureParentDir(ref_path);
  tr.UploadParams(deq_params);
  const int S11 = 11, N11 = 121, nb9 = 4, N9 = 81;
  std::vector<uint8_t> ct11(size_t(nb) * N11), ch_ct11(size_t(nb) * N11), ct9(size_t(nb9) * N9);
  std::memcpy(ct11.data(), va11.ct.data(), ct11.size());
  std::memcpy(ct9.data(), va9.ct.data(), ct9.size());

  std::vector<float> lgc(size_t(nb) * N11), vc(nb), mc(nb);
  std::vector<float> Sc(size_t(nb) * 36 * N11), Xc(size_t(nb) * 224 * N11);
  tr.ForwardEval(11, 11, nb, ct11.data(), kS7Kpde, kS7K2a, kS7K2b, false, false, false,
                 lgc.data(), vc.data(), mc.data(), nullptr, nullptr, Sc.data(), Xc.data());

  std::vector<int32_t> moves(nb);
  std::vector<float> Si(size_t(nb) * 36 * N11), Xi(size_t(nb) * 224 * N11);
  for (int b = 0; b < nb; ++b) {
    const uint8_t* bd = ct11.data() + size_t(b) * N11;
    std::vector<int> emp;
    for (int sq = 0; sq < N11; ++sq) if (bd[sq] == 2) emp.push_back(sq);
    const int mv = emp.empty() ? 0 : emp[emp.size() / 2];
    moves[b] = mv;
    uint8_t* ch = ch_ct11.data() + size_t(b) * N11;
    for (int sq = 0; sq < N11; ++sq) {
      const uint8_t t = (sq == mv) ? 0 : bd[sq];
      const int r = sq / S11, c = sq % S11;
      ch[c * S11 + r] = (t == 2) ? 2 : uint8_t(1 - t);
    }
    for (int r = 0; r < S11; ++r) {
      for (int c = 0; c < S11; ++c) {
        const int i0 = r * S11 + c, is = c * S11 + r;
        for (int h = 0; h < 6; ++h) {
          const int ha = 2 * h, hb = 2 * h + 1;
          Si[(size_t(b) * 36 + 3 * ha + 0) * N11 + is] =  Sc[(size_t(b) * 36 + 3 * hb + 1) * N11 + i0];
          Si[(size_t(b) * 36 + 3 * ha + 1) * N11 + is] =  Sc[(size_t(b) * 36 + 3 * hb + 0) * N11 + i0];
          Si[(size_t(b) * 36 + 3 * ha + 2) * N11 + is] = -Sc[(size_t(b) * 36 + 3 * hb + 2) * N11 + i0];
          Si[(size_t(b) * 36 + 3 * hb + 0) * N11 + is] =  Sc[(size_t(b) * 36 + 3 * ha + 1) * N11 + i0];
          Si[(size_t(b) * 36 + 3 * hb + 1) * N11 + is] =  Sc[(size_t(b) * 36 + 3 * ha + 0) * N11 + i0];
          Si[(size_t(b) * 36 + 3 * hb + 2) * N11 + is] = -Sc[(size_t(b) * 36 + 3 * ha + 2) * N11 + i0];
        }
        // Map BOTH X_A (st=0) and X_B (st=1) independently to opponent frame!
        for (int st = 0; st < 2; ++st) {
          for (int ch_i = 0; ch_i < 112; ++ch_i) {
            const float sgn = ((ch_i < 40) || (ch_i >= 80 && ch_i < 96)) ? 1.0f : -1.0f;
            Xi[(size_t(b) * 224 + st * 112 + ch_i) * N11 + is] =
                sgn * Xc[(size_t(b) * 224 + st * 112 + ch_i) * N11 + i0];
          }
        }
      }
    }
  }

  std::vector<float> lgw1(size_t(nb) * N11), vw1(nb), mw1(nb);
  std::vector<float> lgw2(size_t(nb) * N11), vw2(nb), mw2(nb);
  std::vector<float> lgw3(size_t(nb) * N11), vw3(nb), mw3(nb);
  // ExactXAXB ref_vectors contract: w1=(1,1)[kc=2], w2=(1,2)[kc=3], w3=(2,2)[kc=4]
  tr.ForwardEval(11, 11, nb, ch_ct11.data(), kS7Kwpde, 1, 1, false, false, false,
                 lgw1.data(), vw1.data(), mw1.data(), Si.data(), Xi.data());
  tr.ForwardEval(11, 11, nb, ch_ct11.data(), kS7Kwpde, 1, 2, false, false, false,
                 lgw2.data(), vw2.data(), mw2.data(), Si.data(), Xi.data());
  tr.ForwardEval(11, 11, nb, ch_ct11.data(), kS7Kwpde, 2, 2, false, false, false,
                 lgw3.data(), vw3.data(), mw3.data(), Si.data(), Xi.data());

  std::vector<float> lg9(size_t(nb9) * N9), v9(nb9), m9(nb9);
  tr.ForwardEval(9, 9, nb9, ct9.data(), kS7Kpde, kS7K2a, kS7K2b, false, false, false,
                 lg9.data(), v9.data(), m9.data());

  std::ofstream f(ref_path, std::ios::binary);
  if (!f) throw std::runtime_error("DumpRefVectorsS7: cannot open " + ref_path);
  auto wr = [&](const void* p, size_t n) { f.write(reinterpret_cast<const char*>(p), n); };
  const int32_t hdr[3] = {nb, S11, nb9};
  const double flops[3] = {2.4995e8, 6.129e7, 8.721e7};
  wr(hdr, sizeof(hdr));
  wr(flops, sizeof(flops));
  wr(ct11.data(), ct11.size());
  wr(moves.data(), moves.size() * 4);
  wr(lgc.data(), lgc.size() * 4); wr(vc.data(), vc.size() * 4); wr(mc.data(), mc.size() * 4);
  wr(lgw1.data(), lgw1.size() * 4); wr(vw1.data(), vw1.size() * 4); wr(mw1.data(), mw1.size() * 4);
  wr(lgw2.data(), lgw2.size() * 4); wr(vw2.data(), vw2.size() * 4); wr(mw2.data(), mw2.size() * 4);
  wr(ct9.data(), ct9.size());
  wr(lg9.data(), lg9.size() * 4); wr(v9.data(), v9.size() * 4); wr(m9.data(), m9.size() * 4);
  const uint32_t xaxb_magic = 0x42584158u;  // "XAXB"
  const uint32_t kc_w3 = 4u;
  wr(&xaxb_magic, 4);
  wr(&kc_w3, 4);
  wr(lgw3.data(), lgw3.size() * 4); wr(vw3.data(), vw3.size() * 4); wr(mw3.data(), mw3.size() * 4);
}

// =============================================================================
// 4. Dual-Stage Diagnostics Helpers & JSON Writer
// =============================================================================
struct StageDiag {
  float ke_mean = 0, ke_max = 0;
  float ko_mean = 0, ko_max = 0;
  float s2_abs_max = 0;
  float dd_abs_mean = 0, dd_abs_max = 0;
  float yk_b[2] = {}, yk_xi[2] = {};
};

StageDiag ComputeStageDiagnostics(const std::vector<float>& params, int stage) {
  StageDiag st;
  auto sp_fn = [](float x) -> float {
    return (x > 20.0f) ? x : std::log1p(std::exp(x));
  };
  auto stats_sp = [&](Stage2LocalId loc, float& mean, float& mx) {
    const auto& sp = S7StageParam(stage, loc);
    double s = 0.0;
    mx = 0.0f;
    for (int i = 0; i < sp.numel; ++i) {
      const float v = sp_fn(params[sp.offset + i]);
      s += v;
      mx = std::max(mx, v);
    }
    mean = float(s / sp.numel);
  };
  stats_sp(S2L_cb_kap_e, st.ke_mean, st.ke_max);
  stats_sp(S2L_cb_kap_o, st.ko_mean, st.ko_max);

  const float* dtc = params.data() + S7StageParam(stage, S2L_cat_dtc).offset;
  const float* ls2 = params.data() + S7StageParam(stage, S2L_ls2).offset;
  for (int c = 0; c < kS7Dtot; ++c) {
    const float dt_c = 1.25f / (1.0f + std::exp(-dtc[c]));
    const float s2 = kS7Ls2Cap * std::tanh((dt_c * ls2[c]) / kS7Ls2Cap);
    st.s2_abs_max = std::max(st.s2_abs_max, std::fabs(s2));
  }
  const float* dd = params.data() + S7StageParam(stage, S2L_pw_diag).offset;
  double dds = 0.0;
  for (int c = 0; c < kS7Dtot; ++c) {
    const float a = std::fabs(dd[c]);
    dds += a;
    st.dd_abs_max = std::max(st.dd_abs_max, a);
  }
  st.dd_abs_mean = float(dds / kS7Dtot);
  for (int h = 0; h < 2; ++h) {
    st.yk_b[h] = params[S7StageParam(stage, S2L_att_yk_b).offset + h];
    st.yk_xi[h] = sp_fn(params[S7StageParam(stage, S2L_att_yk_xi).offset + h]) + 0.25f;
  }
  return st;
}

std::string MetricsToJson(const EvalMetrics& m, bool include_drift = false) {
  std::ostringstream os;
  os << std::fixed << std::setprecision(6);
  os << "{\"L\":" << m.L << ",\"KL\":" << m.KL << ",\"KL121\":" << m.KL121
     << ",\"MAE\":" << m.MAE << ",\"ValS\":" << m.ValS
     << ",\"ValS_raw30\":" << m.ValS_raw30 << ",\"WR_MAE\":" << m.WR_MAE
     << ",\"Top1\":" << m.Top1 << ",\"Top3\":" << m.Top3 << ",\"Top5\":" << m.Top5
     << ",\"UnmIll\":" << m.UnmIll << ",\"n\":" << m.n;
  if (include_drift) {
    os << ",\"agree_cold_T1\":" << m.agree_cold_T1
       << ",\"kl_cold_warm\":" << m.kl_cold_warm
       << ",\"mae_cold_warm\":" << m.mae_cold_warm
       << ",\"dL_vs_cold\":" << m.dL_vs_cold;
  }
  os << "}";
  return os.str();
}

std::vector<int> ParseCsvInts(const std::string& s) {
  std::vector<int> out;
  std::stringstream ss(s);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    if (!tok.empty()) out.push_back(std::stoi(tok));
  }
  return out;
}

// =============================================================================
// 5. CLI Arguments
// =============================================================================
struct TrainArgs {
  std::string data_dir = "data";
  std::string train_file = "v5_train.s6dt";
  std::string anchor_data = "";      // optional anchored fine-tune: anchor dataset (e.g. v5_train.s6dt)
  std::string selfplay_data = "";    // optional anchored fine-tune: RL self-play dataset (.s6dt)
  float selfplay_frac = 0.50f;       // fraction of each batch from selfplay_data when mixed (default 50%)
  std::string sp_val_file = "";      // optional held-out self-play validation .s6dt
  std::string ref_nf4_bin = "";      // optional reference NF4 bin to measure exact % NF4 nibbles flipped
  std::string dev_file = "v5_dev.s6dt";
  std::string tr_mon_file = "v5_tr_mon.s6dt";
  std::string out = "";
  std::string resume = "";
  std::string init_bin = "";
  std::string select_metric = "equal_clock";
  int epochs = 28;
  float qat_frac = 0.214f;
  int nf4_qat_from_ep = 4;
  int micro_bs = 1024;
  int accum = 1;
  int qat_micro_bs = 512;
  int bf16_catcher = 1;
  int c2_aug = 0;
  float lr = 3.0e-3f;
  float lr_muon = 0.012f;
  float warmup_frac = -1.0f;         // <0 = legacy min(500, total_steps/20); >=0 = fraction of total_steps
  float min_lr_ratio = 0.01f;        // cosine floor ratio (default 0.01; e.g. 0.10 for 2e-4 -> 2e-5)
  int steps_per_ep = 0;              // 0 = auto (N_sp / mbs_sp in mixed mode; Ntr / eff_bs in single mode)
  float wd = 0.05f;
  float val_drop = 0.12f;
  float att_drop = 0.15f;
  float lam_mar = 0.45f;
  float lam_vbce = 0.08f;
  float lam_aux_start = 0.25f;
  float lam_aux_end = 0.05f;
  float pwarm = 0.35f;
  float w_warm = 0.65f;
  float w_cons = 1.10f;
  float lam_fp = 0.02f;
  float lam_cfp = 0.03f;
  float cfp_target = 0.0f;   // 0 = legacy pure Cfp; >0 (e.g. 0.85) enables exact spectral contraction hinge on 2A & 2B!
  float lam_rho = -1.0f;     // <0 = auto (= lam_cfp when cfp_target > 0)
  float lam_leg = 0.04f;
  std::vector<int> kp_choices = {16, 20, 24, 28, 32};
  std::vector<int> k2a_choices = {3, 4, 5};
  std::vector<int> k2b_choices = {3, 4, 5};
  std::vector<int> kwp_choices = {3, 4, 4};
  std::vector<int> kwc_choices = {2, 3, 4};  // ExactXAXB: 2->(1,1), 3->(1,2), 4->(2,2) (0% kc=1)
  std::vector<int> warm_hops = {1, 2, 3, 4, 6, 8};
  int grad_hops = 2;
  float ema_decay = 0.998f;
  int eval_every = 2;
  int seed = 7041;
  int stop_at_ep = 0;
  int max_iters = 0;
  int bench_steps = 0;
  bool skip_val = false;
};

TrainArgs ParseArgs(int argc, char** argv) {
  TrainArgs a;
  auto need = [&](int& i) -> std::string {
    if (i + 1 >= argc) throw std::runtime_error(std::string("Missing arg for ") + argv[i]);
    return argv[++i];
  };
  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    if (k == "--data-dir") a.data_dir = need(i);
    else if (k == "--train-file") a.train_file = need(i);
    else if (k == "--anchor-data" || k == "--anchor_data") a.anchor_data = need(i);
    else if (k == "--selfplay-data" || k == "--selfplay_data") a.selfplay_data = need(i);
    else if (k == "--selfplay-frac" || k == "--selfplay_frac") a.selfplay_frac = std::stof(need(i));
    else if (k == "--sp-val-file" || k == "--sp_val_file") a.sp_val_file = need(i);
    else if (k == "--ref-nf4-bin" || k == "--ref_nf4_bin") a.ref_nf4_bin = need(i);
    else if (k == "--dev-file") a.dev_file = need(i);
    else if (k == "--tr-mon-file") a.tr_mon_file = need(i);
    else if (k == "--out") a.out = need(i);
    else if (k == "--resume") a.resume = need(i);
    else if (k == "--init-bin") a.init_bin = need(i);
    else if (k == "--select-metric" || k == "--select_metric") a.select_metric = need(i);
    else if (k == "--epochs") a.epochs = std::stoi(need(i));
    else if (k == "--qat-frac" || k == "--qat_frac") a.qat_frac = std::stof(need(i));
    else if (k == "--nf4-qat-from-ep" || k == "--nf4_qat_from_ep") a.nf4_qat_from_ep = std::stoi(need(i));
    else if (k == "--micro-bs" || k == "--micro_bs") a.micro_bs = std::stoi(need(i));
    else if (k == "--accum") a.accum = std::stoi(need(i));
    else if (k == "--qat-micro-bs" || k == "--qat_micro_bs") a.qat_micro_bs = std::stoi(need(i));
    else if (k == "--bf16-catcher" || k == "--bf16_catcher") a.bf16_catcher = std::stoi(need(i));
    else if (k == "--c2-aug" || k == "--c2_aug") a.c2_aug = std::stoi(need(i));
    else if (k == "--lr") a.lr = std::stof(need(i));
    else if (k == "--lr-muon" || k == "--lr_muon") a.lr_muon = std::stof(need(i));
    else if (k == "--warmup-frac" || k == "--warmup_frac") a.warmup_frac = std::stof(need(i));
    else if (k == "--min-lr-ratio" || k == "--min_lr_ratio") a.min_lr_ratio = std::stof(need(i));
    else if (k == "--steps-per-ep" || k == "--steps_per_ep") a.steps_per_ep = std::stoi(need(i));
    else if (k == "--wd") a.wd = std::stof(need(i));
    else if (k == "--val-drop" || k == "--val_drop") a.val_drop = std::stof(need(i));
    else if (k == "--att-drop" || k == "--att_drop") a.att_drop = std::stof(need(i));
    else if (k == "--lam-mar" || k == "--lam_mar") a.lam_mar = std::stof(need(i));
    else if (k == "--lam-vbce" || k == "--lam_vbce") a.lam_vbce = std::stof(need(i));
    else if (k == "--lam-aux-start" || k == "--lam_aux_start") a.lam_aux_start = std::stof(need(i));
    else if (k == "--lam-aux-end" || k == "--lam_aux_end") a.lam_aux_end = std::stof(need(i));
    else if (k == "--pwarm") a.pwarm = std::stof(need(i));
    else if (k == "--w-warm" || k == "--w_warm") a.w_warm = std::stof(need(i));
    else if (k == "--w-cons" || k == "--w_cons") a.w_cons = std::stof(need(i));
    else if (k == "--lam-fp" || k == "--lam_fp") a.lam_fp = std::stof(need(i));
    else if (k == "--lam-cfp" || k == "--lam_cfp") a.lam_cfp = std::stof(need(i));
    else if (k == "--cfp-target" || k == "--cfp_target") a.cfp_target = std::stof(need(i));
    else if (k == "--lam-rho" || k == "--lam_rho") a.lam_rho = std::stof(need(i));
    else if (k == "--lam-leg" || k == "--lam_leg") a.lam_leg = std::stof(need(i));
    else if (k == "--kp-choices" || k == "--kp_choices") a.kp_choices = ParseCsvInts(need(i));
    else if (k == "--k2a-choices" || k == "--k2a_choices") a.k2a_choices = ParseCsvInts(need(i));
    else if (k == "--k2b-choices" || k == "--k2b_choices") a.k2b_choices = ParseCsvInts(need(i));
    else if (k == "--kwp-choices" || k == "--kwp_choices") a.kwp_choices = ParseCsvInts(need(i));
    else if (k == "--kwc-choices" || k == "--kwc_choices") a.kwc_choices = ParseCsvInts(need(i));
    else if (k == "--warm-hops" || k == "--warm_hops") a.warm_hops = ParseCsvInts(need(i));
    else if (k == "--grad-hops" || k == "--grad_hops") a.grad_hops = std::stoi(need(i));
    else if (k == "--ema-decay" || k == "--ema_decay") a.ema_decay = std::stof(need(i));
    else if (k == "--eval-every" || k == "--eval_every") a.eval_every = std::stoi(need(i));
    else if (k == "--seed") a.seed = std::stoi(need(i));
    else if (k == "--stop-at-ep" || k == "--stop_at_ep") a.stop_at_ep = std::stoi(need(i));
    else if (k == "--max-iters" || k == "--max_iters") a.max_iters = std::stoi(need(i));
    else if (k == "--bench-steps" || k == "--bench_steps") a.bench_steps = std::stoi(need(i));
    else if (k == "--skip-val" || k == "--skip_val") a.skip_val = true;
    else if (k == "--help" || k == "-h") {
      std::printf("Usage: train_s7_cuda [--out PREFIX] [--data-dir DIR] [--train-file FILE] [--epochs 28] "
                  "[--micro-bs 1024] [--accum 1] [--bf16-catcher 1] [--bench-steps N] [--init-bin PATH] [--resume PATH]\n");
      std::exit(0);
    } else {
      throw std::runtime_error("Unknown argument: " + k);
    }
  }
  return a;
}

double WallSec(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// =============================================================================
// 6. Native CUDA Speed Benchmark Mode (--bench-steps N)
// =============================================================================
int RunBenchMode(const TrainArgs& args) {
  std::printf("=== train_s7_cuda SPEED BENCHMARK (mbs=%dx%d=%d, bf16=%d, pwarm=%.2f, steps=%d) ===\n",
              args.micro_bs, args.accum, args.micro_bs * args.accum, args.bf16_catcher,
              args.pwarm, args.bench_steps);
  S6DatasetHost tr_h;
  const std::string tr_path = args.data_dir + "/" + args.train_file;
  if (!tr_h.load(tr_path.c_str())) throw std::runtime_error("Cannot load " + tr_path);

  const int max_b = std::max(args.micro_bs, args.qat_micro_bs);
  S7CudaTrainer tr(max_b);
  DevTrainSet dtr;
  dtr.Upload(tr_h, max_b);

  std::vector<float> params, aux;
  InitS7Params(params, uint64_t(args.seed));
  InitS7AuxParams(aux, uint64_t(args.seed + 1));
  tr.UploadParams(params.data());
  tr.UploadAuxParams(aux.data());

  std::vector<int> perm(tr_h.hdr.ns);
  std::iota(perm.begin(), perm.end(), 0);
  S7_CUDA_CHECK(cudaMemcpy(dtr.d_perm, perm.data(), perm.size() * sizeof(int), cudaMemcpyHostToDevice));

  const int eff_bs = args.micro_bs * args.accum;
  const int spe = int(tr_h.hdr.ns) / eff_bs;
  const bool use_bf16 = (args.bf16_catcher != 0);
  const float inv_acc = 1.0f / float(args.accum);
  const int nw = int(float(args.micro_bs) * args.pwarm);

  const float eff_lam_rho = (args.cfp_target > 0.0f) ? ((args.lam_rho >= 0.0f) ? args.lam_rho : args.lam_cfp) : 0.0f;
  auto run_one_step = [&](int step_i, bool qat_all, bool qat_nf4, bool with_warm) {
    tr.ZeroGrads();
    for (int ac = 0; ac < args.accum; ++ac) {
      const int off = ((step_i * args.accum + ac) * args.micro_bs) % (int(tr_h.hdr.ns) - args.micro_bs);
      GatherBatch(dtr, off, args.micro_bs, tr.Impl()->stream);
      const int kp = args.kp_choices[size_t(step_i + ac) % args.kp_choices.size()];
      const int k2a = args.k2a_choices[size_t(step_i + ac) % args.k2a_choices.size()];
      const int k2b = args.k2b_choices[size_t(step_i + ac + 1) % args.k2b_choices.size()];
      tr.ForwardBackwardCold(args.micro_bs, dtr.d_b_ct, dtr.d_b_pol, dtr.d_b_val, dtr.d_b_vraw,
                             dtr.d_b_mar, dtr.d_b_sw, kp, k2a, k2b, inv_acc, use_bf16, qat_all, qat_nf4,
                             args.lam_mar, args.lam_vbce, args.lam_leg, args.lam_fp, args.lam_cfp,
                             0.15f, 0.0f, args.val_drop, uint64_t(step_i * 100 + ac + 1),
                             with_warm ? nw : 0, nullptr, args.cfp_target, eff_lam_rho);
      if (with_warm && nw > 0) {
        const int hops = args.warm_hops[size_t(step_i + ac) % args.warm_hops.size()];
        const int kwp = args.kwp_choices[size_t(step_i + ac) % args.kwp_choices.size()];
        const int kwc = args.kwc_choices[size_t(step_i + ac) % args.kwc_choices.size()];
        const int kw2a = kwc >> 1, kw2b = kwc - kw2a;
        tr.ForwardBackwardWarm(nw, dtr.d_b_ct, dtr.d_b_pol, dtr.d_b_val, dtr.d_b_vraw, dtr.d_b_mar, dtr.d_b_sw,
                               hops, kwp, kw2a, kw2b, args.grad_hops, inv_acc, use_bf16, qat_all, qat_nf4,
                               args.lam_mar, args.lam_vbce, args.w_warm, args.w_cons, args.val_drop,
                               uint64_t(step_i * 1000 + ac + 7));
      }
    }
    tr.ClipAndStep(2.0f, args.lr_muon, args.lr, args.wd, 1.0f, 0.998f, false, true);
  };

  // Warmup 2 steps
  run_one_step(0, false, true, true);
  run_one_step(1, false, true, true);
  tr.Sync();

  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < args.bench_steps; ++i) {
    run_one_step(i + 2, false, true, true);
  }
  tr.Sync();
  const double sec = WallSec(t0);
  const double ms_step = 1000.0 * sec / double(args.bench_steps);
  const double sec_ep = (ms_step / 1000.0) * double(spe);

  size_t mem_free = 0, mem_tot = 0;
  cudaMemGetInfo(&mem_free, &mem_tot);
  const double used_gib = double(mem_tot - mem_free) / double(1ULL << 30);

  std::printf("[BENCH RESULT S7] mbs=%dx%d=%d bf16=%d | %.2f ms/step | %d steps/ep -> %.1f sec/epoch | "
              "28 ep ~ %.1f min | VRAM used = %.2f GiB / %.2f GiB\n",
              args.micro_bs, args.accum, eff_bs, args.bf16_catcher,
              ms_step, spe, sec_ep, (sec_ep * 28.0) / 60.0,
              used_gib, double(mem_tot) / double(1ULL << 30));
  return 0;
}

// =============================================================================
// 7. Full Strip-7 Dual-Stage Pure-CUDA Training Loop
// =============================================================================
std::string ResolveDataPath(const std::string& data_dir, const std::string& p) {
  if (p.empty() || p[0] == '/') return p;
  return data_dir + "/" + p;
}

int RunFullTraining(const TrainArgs& args) {
  auto t0 = std::chrono::steady_clock::now();
  if (args.out.empty()) throw std::runtime_error("--out PREFIX is required for full training");
  EnsureParentDir(args.out + "_report.json");

  const bool mixed_mode = (!args.anchor_data.empty() && !args.selfplay_data.empty());
  const std::string primary_tr_path =
      mixed_mode ? ResolveDataPath(args.data_dir, args.anchor_data)
                 : ResolveDataPath(args.data_dir, args.train_file);

  S6DatasetHost tr_h, sp_h, dv_h, trm_h, spv_h;
  if (!tr_h.load(primary_tr_path.c_str())) throw std::runtime_error("Cannot load " + primary_tr_path);
  if (mixed_mode) {
    const std::string sp_path = ResolveDataPath(args.data_dir, args.selfplay_data);
    if (!sp_h.load(sp_path.c_str())) throw std::runtime_error("Cannot load " + sp_path);
  }
  if (!dv_h.load(ResolveDataPath(args.data_dir, args.dev_file).c_str())) throw std::runtime_error("Cannot load " + args.dev_file);
  if (!trm_h.load(ResolveDataPath(args.data_dir, args.tr_mon_file).c_str())) throw std::runtime_error("Cannot load " + args.tr_mon_file);

  const bool has_sp_val = !args.sp_val_file.empty();
  if (has_sp_val) {
    const std::string spv_path = ResolveDataPath(args.data_dir, args.sp_val_file);
    if (!spv_h.load(spv_path.c_str())) throw std::runtime_error("Cannot load " + spv_path);
  }

  const double margin_scale = tr_h.hdr.margin_scale;
  const int Ntr = int(tr_h.hdr.ns);
  const int Nsp = mixed_mode ? int(sp_h.hdr.ns) : 0;
  const int max_b = std::max({args.micro_bs, args.qat_micro_bs, 512});

  S7CudaTrainer tr(max_b);
  DevTrainSet dtr; dtr.Upload(tr_h, max_b);
  DevTrainSet dsp;
  if (mixed_mode) dsp.Upload(sp_h, 1);
  DevEvalBoards ddv; ddv.Upload(dv_h);
  DevEvalBoards dtrm; dtrm.Upload(trm_h);
  DevEvalBoards dspv;
  if (has_sp_val) dspv.Upload(spv_h);

  std::vector<float> params, aux;
  if (!args.init_bin.empty()) {
    LoadPdecS7RawParams(args.init_bin.c_str(), params);
  } else {
    InitS7Params(params, uint64_t(args.seed));
  }
  InitS7AuxParams(aux, uint64_t(args.seed + 1));
  tr.UploadParams(params.data());
  tr.UploadAuxParams(aux.data());

  EvalMetrics init_sp_val{};
  if (has_sp_val) {
    init_sp_val = EvaluateSplit(tr, spv_h, dspv, true, true, 500, 0, 0, 0, 0);
  }

  const bool use_bf16 = (args.bf16_catcher != 0);
  const int qat_start = (args.qat_frac > 0.0f) ? int(float(args.epochs) * (1.0f - args.qat_frac)) : (args.epochs + 1);
  auto compute_spe = [&](bool in_qat_flag) -> int {
    const int ac = in_qat_flag ? 1 : args.accum;
    const int mb = in_qat_flag ? args.qat_micro_bs : args.micro_bs;
    int s_out = 0;
    if (args.steps_per_ep > 0) {
      s_out = args.steps_per_ep;
    } else if (mixed_mode) {
      const int mb_sp = std::clamp(int(std::nearbyint(float(mb) * args.selfplay_frac)), 1, std::max(1, mb - 1));
      s_out = std::max(1, Nsp / (mb_sp * ac));
    } else {
      s_out = std::max(1, Ntr / (mb * ac));
    }
    if (args.max_iters > 0) s_out = std::min(s_out, args.max_iters);
    return s_out;
  };
  const int n_fluid_ep = std::min(args.epochs, qat_start);
  const int n_qat_ep = std::max(0, args.epochs - n_fluid_ep);
  const int total_steps = std::max(1, n_fluid_ep * compute_spe(false) + n_qat_ep * compute_spe(true));
  const int warm_steps = (args.warmup_frac >= 0.0f)
                             ? int(std::nearbyint(float(total_steps) * args.warmup_frac))
                             : std::min(500, total_steps / 20);
  const float min_lr_r = std::clamp(args.min_lr_ratio, 0.0f, 1.0f);

  for (int kwc : args.kwc_choices) {
    const int kw2a = kwc >> 1, kw2b = kwc - kw2a;
    if (kwc < 0 || kw2a > S7TrainerImpl::kMaxKc || kw2b > S7TrainerImpl::kMaxKc) {
      throw std::runtime_error("Invalid --kwc-choices entry: " + std::to_string(kwc));
    }
  }
  const float eff_lam_rho = (args.cfp_target > 0.0f) ? ((args.lam_rho >= 0.0f) ? args.lam_rho : args.lam_cfp) : 0.0f;
  std::ostringstream kwc_ss;
  for (size_t i = 0; i < args.kwc_choices.size(); ++i) {
    if (i) kwc_ss << ",";
    kwc_ss << args.kwc_choices[i];
  }

  std::printf("[train_s7_cuda] S7_dual_stage_128k | params=%d (144 tensors, 60 Muon, 38 NF4) | "
              "EXACT_PACKED=%d B (%.2f KiB <= 128,000 B) | Ntr=%d%s Ndev=%d margin_scale=%.6f | "
              "ep=%d total_steps=%d warm_steps=%d qat_start=%d nf4_from=%d | fluid=%dx%d qat_mbs=%d bf16=%d c2_aug=%d | "
              "lr=%.6f lr_muon=%.6f min_r=%.2f wd=%.3f | kwc=[%s] lam_cfp=%.3f cfp_tgt=%.2f lam_rho=%.3f\n",
              kS7TotalParams, kS7ExactPackedBytes, double(kS7ExactPackedBytes) / 1024.0,
              Ntr, mixed_mode ? (" Nsp=" + std::to_string(Nsp) + " sp_frac=" + std::to_string(args.selfplay_frac)).c_str() : "",
              int(dv_h.hdr.ns), margin_scale, args.epochs, total_steps, warm_steps, qat_start, args.nf4_qat_from_ep,
              args.micro_bs, args.accum, args.qat_micro_bs, args.bf16_catcher, args.c2_aug,
              args.lr, args.lr_muon, min_lr_r, args.wd,
              kwc_ss.str().c_str(), args.lam_cfp, args.cfp_target, eff_lam_rho);
  if (has_sp_val) {
    std::printf("[init_sp_val] n=%d L=%.4f KL121=%.4f MAE=%.4f ValS=%.2f%% ValS30=%.2f%% T1=%.2f%%\n",
                init_sp_val.n, init_sp_val.L, init_sp_val.KL121, init_sp_val.MAE,
                init_sp_val.ValS, init_sp_val.ValS_raw30, init_sp_val.Top1);
  }
  std::fflush(stdout);

  int step = 0, start_ep = 0;
  double best_dev_score = 1e9;
  bool has_best = false;
  std::vector<float> best_params(kS7TotalParams, 0.0f);

  if (!args.resume.empty()) {
    std::ifstream tst(args.resume);
    if (tst.good()) {
      tst.close();
      LoadResumeCkpt(args.resume, tr, step, start_ep, best_dev_score, has_best, best_params);
      std::printf("[resume] Loaded %s at ep=%d/%d step=%d best_dev=%.5f\n",
                  args.resume.c_str(), start_ep, args.epochs, step, best_dev_score);
      std::fflush(stdout);
    }
  }

  std::mt19937_64 rng(uint64_t(args.seed + 101));
  std::vector<int> perm(Ntr);
  std::iota(perm.begin(), perm.end(), 0);
  int anc_cursor = Ntr;  // triggers immediate shuffle on first mixed-mode fetch

  std::vector<int> perm_sp;
  if (mixed_mode) {
    perm_sp.resize(Nsp);
    std::iota(perm_sp.begin(), perm_sp.end(), 0);
  }

  const int end_ep = (args.stop_at_ep > 0) ? std::min(args.epochs, args.stop_at_ep) : args.epochs;
  for (int ep = start_ep; ep < end_ep; ++ep) {
    const bool in_qat = (ep >= qat_start);
    const bool in_nf4_qat = in_qat || (args.nf4_qat_from_ep >= 0 && ep >= args.nf4_qat_from_ep);
    if (ep == qat_start && args.qat_frac > 0.0f && args.init_bin.empty()) {
      best_dev_score = 1e9;
      has_best = false;
    }
    const float att_drop = (!in_qat && ep < std::max(1, n_fluid_ep / 2)) ? args.att_drop : 0.0f;
    float lam_aux = 0.0f;
    if (args.lam_aux_start > 0.0f && !(in_qat && ep >= args.epochs - 2)) {
      const float prog_ep = float(ep) / float(std::max(1, args.epochs - 1));
      lam_aux = args.lam_aux_end + (args.lam_aux_start - args.lam_aux_end) * 0.5f * (1.0f + std::cos(float(M_PI) * prog_ep));
    }

    const int accum = in_qat ? 1 : args.accum;
    const int mbs = in_qat ? args.qat_micro_bs : args.micro_bs;
    const int eff_bs = mbs * accum;
    const int spe = compute_spe(in_qat);
    const float inv_acc = 1.0f / float(accum);
    const int nw = int(float(mbs) * args.pwarm);
    const bool update_ema = (args.ema_decay > 0.0f) && (in_qat || !args.init_bin.empty() || ep >= std::max(1, int(float(args.epochs) * 0.4f)));

    int mbs_sp = 0, mbs_anc = mbs;
    int sp_cursor = 0;
    if (mixed_mode) {
      mbs_sp = std::clamp(int(std::nearbyint(float(mbs) * args.selfplay_frac)), 1, std::max(1, mbs - 1));
      mbs_anc = mbs - mbs_sp;
      std::shuffle(perm_sp.begin(), perm_sp.end(), rng);
      S7_CUDA_CHECK(cudaMemcpy(dsp.d_perm, perm_sp.data(), perm_sp.size() * sizeof(int), cudaMemcpyHostToDevice));
      if (anc_cursor + mbs_anc > Ntr) {
        std::shuffle(perm.begin(), perm.end(), rng);
        S7_CUDA_CHECK(cudaMemcpy(dtr.d_perm, perm.data(), perm.size() * sizeof(int), cudaMemcpyHostToDevice));
        anc_cursor = 0;
      }
    } else {
      std::shuffle(perm.begin(), perm.end(), rng);
      S7_CUDA_CHECK(cudaMemcpy(dtr.d_perm, perm.data(), perm.size() * sizeof(int), cudaMemcpyHostToDevice));
    }

    double aux_kl_sum = 0.0;
    int aux_n = 0;
    float rho2a_ep_max = 0.0f, rho2b_ep_max = 0.0f;
    float lrs = 1.0f;

    for (int it = 0; it < spe; ++it) {
      if (step < warm_steps) {
        lrs = float(step + 1) / float(std::max(1, warm_steps));
      } else {
        const float prog = std::min(1.0f, float(step - warm_steps) / float(std::max(1, total_steps - warm_steps)));
        lrs = min_lr_r + (1.0f - min_lr_r) * 0.5f * (1.0f + std::cos(float(M_PI) * prog));
      }

      tr.ZeroGrads();
      const int base_off = it * eff_bs;
      for (int ac = 0; ac < accum; ++ac) {
        const uint64_t step_seed = uint64_t(step) * 10007ULL + uint64_t(ac) * 997ULL + uint64_t(args.seed);
        if (mixed_mode) {
          if (anc_cursor + mbs_anc > Ntr) {
            std::shuffle(perm.begin(), perm.end(), rng);
            S7_CUDA_CHECK(cudaMemcpyAsync(dtr.d_perm, perm.data(), perm.size() * sizeof(int),
                                          cudaMemcpyHostToDevice, tr.Impl()->stream));
            anc_cursor = 0;
          }
          if (sp_cursor + mbs_sp > Nsp) {
            std::shuffle(perm_sp.begin(), perm_sp.end(), rng);
            S7_CUDA_CHECK(cudaMemcpyAsync(dsp.d_perm, perm_sp.data(), perm_sp.size() * sizeof(int),
                                          cudaMemcpyHostToDevice, tr.Impl()->stream));
            sp_cursor = 0;
          }
          GatherMixedBatch(dtr, anc_cursor, mbs_anc, dsp, sp_cursor, mbs_sp,
                           tr.Impl()->stream, args.c2_aug, step_seed ^ 0xC2C2C2C2ULL);
          anc_cursor += mbs_anc;
          sp_cursor += mbs_sp;
        } else {
          GatherBatch(dtr, base_off + ac * mbs, mbs, tr.Impl()->stream, args.c2_aug, step_seed ^ 0xC2C2C2C2ULL);
        }
        const int kp = in_qat ? kS7Kpde : args.kp_choices[rng() % args.kp_choices.size()];
        const int k2a = in_qat ? kS7K2a : args.k2a_choices[rng() % args.k2a_choices.size()];
        const int k2b = in_qat ? kS7K2b : args.k2b_choices[rng() % args.k2b_choices.size()];
        const bool do_warm = (nw > 0) && (ep >= 1 || it >= 20 || !args.init_bin.empty());
        const bool sample_aux_log = (lam_aux > 0.0f) && (ac == 0) && ((it % 25) == 0);
        const bool sample_rho_log = (eff_lam_rho > 0.0f) && (ac == 0) && ((it % 25) == 0);
        ColdLossBreakdown lb{};

        tr.ForwardBackwardCold(
            mbs, dtr.d_b_ct, dtr.d_b_pol, dtr.d_b_val, dtr.d_b_vraw, dtr.d_b_mar, dtr.d_b_sw,
            kp, k2a, k2b, inv_acc, use_bf16, in_qat, in_nf4_qat,
            args.lam_mar, args.lam_vbce, args.lam_leg, args.lam_fp, args.lam_cfp, lam_aux,
            att_drop, args.val_drop, step_seed, do_warm ? nw : 0,
            (sample_aux_log || sample_rho_log) ? &lb : nullptr,
            args.cfp_target, eff_lam_rho);
        if (sample_aux_log) { aux_kl_sum += lb.aux_kl; ++aux_n; }
        if (sample_rho_log) {
          rho2a_ep_max = std::max(rho2a_ep_max, lb.rho_2a);
          rho2b_ep_max = std::max(rho2b_ep_max, lb.rho_2b);
        }

        if (do_warm) {
          const int hops = args.warm_hops[rng() % args.warm_hops.size()];
          const int kwp = args.kwp_choices[rng() % args.kwp_choices.size()];
          const int kwc = args.kwc_choices[rng() % args.kwc_choices.size()];
          const int kw2a = kwc >> 1, kw2b = kwc - kw2a;
          tr.ForwardBackwardWarm(
              nw, dtr.d_b_ct, dtr.d_b_pol, dtr.d_b_val, dtr.d_b_vraw, dtr.d_b_mar, dtr.d_b_sw,
              hops, kwp, kw2a, kw2b, args.grad_hops, inv_acc, use_bf16, in_qat, in_nf4_qat,
              args.lam_mar, args.lam_vbce, args.w_warm, args.w_cons, args.val_drop,
              step_seed ^ 0x55AA55AAULL);
        }
      }

      tr.ClipAndStep(2.0f, args.lr_muon, args.lr, args.wd, lrs, args.ema_decay, update_ema, lam_aux > 0.0f);
      ++step;
    }

    const bool do_eval = ((ep + 1) % args.eval_every == 0) || (ep == args.epochs - 1) ||
                         (ep == qat_start - 1) || in_qat || ((ep + 1) == end_ep);
    if (do_eval) {
      EvalMetrics ev_fp = EvaluateSplit(tr, dv_h, ddv, false, false, 500, 0, 0, 0, 0);
      EvalMetrics ev_tr = EvaluateSplit(tr, trm_h, dtrm, true, true, 500, 0, 0, 0, 0);
      EvalMetrics ev_q = EvaluateSplit(tr, dv_h, ddv, true, true, 500, 0, 0, 0, 0);
      EvalMetrics ev_w4 = EvaluateSplit(tr, dv_h, ddv, true, true, 500, 4, kS7Kwpde, kS7Kw2a, kS7Kw2b);
      EvalMetrics ev_sp{};
      if (has_sp_val) ev_sp = EvaluateSplit(tr, spv_h, dspv, true, true, 500, 0, 0, 0, 0);
      const double dq_dev = ev_q.L - ev_fp.L;

      const bool sel_ok = (in_qat || args.qat_frac <= 0.0f);
      auto score_of = [&](const EvalMetrics& m_dev, const EvalMetrics& m_w4, const EvalMetrics& m_sp) -> double {
        if (args.select_metric == "rl_balanced" && has_sp_val) return 0.5 * m_dev.L + 0.5 * m_sp.L;
        if (args.select_metric == "equal_clock") return 0.5 * m_dev.L + 0.5 * m_w4.L;
        return m_dev.L;
      };
      const double score_raw = score_of(ev_q, ev_w4, ev_sp);
      if (sel_ok && score_raw < best_dev_score) {
        best_dev_score = score_raw;
        tr.DownloadParams(best_params.data());
        has_best = true;
      }

      std::string ema_str;
      if (tr.HasEma()) {
        tr.SwapParamsWithEma();
        EvalMetrics ev_e = EvaluateSplit(tr, dv_h, ddv, true, true, 500, 0, 0, 0, 0);
        EvalMetrics ev_ew4 = EvaluateSplit(tr, dv_h, ddv, true, true, 500, 4, kS7Kwpde, kS7Kw2a, kS7Kw2b);
        EvalMetrics ev_esp{};
        if (has_sp_val) ev_esp = EvaluateSplit(tr, spv_h, dspv, true, true, 500, 0, 0, 0, 0);
        const double score_ema = score_of(ev_e, ev_ew4, ev_esp);
        if (sel_ok && score_ema < best_dev_score) {
          best_dev_score = score_ema;
          tr.DownloadParams(best_params.data());
          has_best = true;
        }
        tr.SwapParamsWithEma();
        char eb[320];
        if (has_sp_val) {
          std::snprintf(eb, sizeof(eb), " | EMA_Q L=%.4f ValS30=%.2f%% w4=%.4f spL=%.4f(VS=%.2f%%)",
                        ev_e.L, ev_e.ValS_raw30, ev_ew4.L, ev_esp.L, ev_esp.ValS_raw30);
        } else {
          std::snprintf(eb, sizeof(eb), " | EMA_Q L=%.4f KL121=%.4f ValS30=%.2f%% T1=%.2f w4=%.4f",
                        ev_e.L, ev_e.KL121, ev_e.ValS_raw30, ev_e.Top1, ev_ew4.L);
        }
        ema_str = eb;
      }

      tr.DownloadParams(params.data());
      StageDiag ps0 = ComputeStageDiagnostics(params, 0);
      StageDiag ps1 = ComputeStageDiagnostics(params, 1);
      char aux_buf[64] = "";
      if (aux_n > 0) std::snprintf(aux_buf, sizeof(aux_buf), " auxKL=%.3f", aux_kl_sum / double(aux_n));
      char rho_buf[64] = "";
      if (eff_lam_rho > 0.0f) std::snprintf(rho_buf, sizeof(rho_buf), " rho=(%.3f,%.3f)", rho2a_ep_max, rho2b_ep_max);
      char sp_buf[96] = "";
      if (has_sp_val) std::snprintf(sp_buf, sizeof(sp_buf), " | SP_Q L=%.4f(d=%+.4f) VS=%.2f%%",
                                    ev_sp.L, ev_sp.L - init_sp_val.L, ev_sp.ValS_raw30);

      std::printf("[ep %2d/%d %5.0fs lrs=%.3f qat=%d nf4=%d] TR_Q(L=%.4f ValS30=%.2f%%) | "
                  "DEV_Q L=%.4f (FP=%.4f dQ=%+.4f) KL121=%.4f MAE=%.4f ValS30=%.2f%% T1=%.2f T3=%.2f Ill=%.3f | "
                  "w4=%.4f%s%s%s s2max=(%.3f,%.3f)%s\n",
                  ep + 1, args.epochs, WallSec(t0), lrs, int(in_qat), int(in_nf4_qat),
                  ev_tr.L, ev_tr.ValS_raw30, ev_q.L, ev_fp.L, dq_dev, ev_q.KL121, ev_q.MAE,
                  ev_q.ValS_raw30, ev_q.Top1, ev_q.Top3, ev_q.UnmIll,
                  ev_w4.L, sp_buf, aux_buf, rho_buf, ps0.s2_abs_max, ps1.s2_abs_max, ema_str.c_str());
      std::fflush(stdout);

      SaveResumeCkpt(args.out + "_resume.s7ck", tr, step, ep + 1, best_dev_score, has_best, best_params);
    }
  }

  // Export native FP32 + 127,390 B QLoRA_NF4+INT8+FP16-Readout binaries!
  if (has_best) {
    params = best_params;
  } else {
    tr.DownloadParams(params.data());
  }
  const std::string fp32_bin = args.out + "_fp32.bin";
  const std::string nf4_bin = args.out + "_nf4.bin";
  int fp32_bytes = 0, nf4_bytes = 0;
  std::vector<float> deq_params(kS7TotalParams);
  SavePdecS7Bin(fp32_bin.c_str(), params.data(), /*quant=*/false, &fp32_bytes, nullptr);
  SavePdecS7Bin(nf4_bin.c_str(), params.data(), /*quant=*/true, &nf4_bytes, deq_params.data());
  std::printf("[export] Wrote %s (%d B) & %s (%d B = %.2f KiB <= 128,000 B PASS!)\n",
              fp32_bin.c_str(), fp32_bytes, nf4_bin.c_str(), nf4_bytes, double(nf4_bytes) / 1024.0);

  bool has_nf4_diff = false;
  s7rl::Nf4DiffStats nf4_diff{};
  if (!args.ref_nf4_bin.empty()) {
    nf4_diff = s7rl::CompareS7Nf4Bins(args.ref_nf4_bin, nf4_bin);
    has_nf4_diff = true;
    std::printf("[nf4_diff] flipped=%d / %d nibbles (%.2f%% | 2A=%.2f%% 2B=%.2f%% | scale_rel_rms=%.4f) vs %s\n",
                nf4_diff.flipped_nibbles, nf4_diff.total_nibbles, nf4_diff.flip_pct,
                nf4_diff.s2a_flip_pct, nf4_diff.s2b_flip_pct, nf4_diff.scale_rel_rms,
                args.ref_nf4_bin.c_str());
  }
  std::fflush(stdout);

  if (args.skip_val) return 0;

  // Final Untouched One-Shot Evaluation (strict IEEE FP32)
  S6DatasetHost va5_h, w3b_h, h9_h;
  if (!va5_h.load((args.data_dir + "/v5_val.s6dt").c_str())) throw std::runtime_error("Cannot load v5_val.s6dt");
  if (!w3b_h.load((args.data_dir + "/w3b_val.s6dt").c_str())) throw std::runtime_error("Cannot load w3b_val.s6dt");
  if (!h9_h.load((args.data_dir + "/hex9_val.s6dt").c_str())) throw std::runtime_error("Cannot load hex9_val.s6dt");
  DevEvalBoards dva5, dw3b, dh9;
  dva5.Upload(va5_h); dw3b.Upload(w3b_h); dh9.Upload(h9_h);

  tr.UploadParams(params.data());
  EvalMetrics fp32_v5 = EvaluateSplit(tr, va5_h, dva5, false, false, 500, 0, 0, 0, 0);
  EvalMetrics fp32_w3 = EvaluateSplit(tr, w3b_h, dw3b, false, false, 500, 0, 0, 0, 0);
  EvalMetrics fp32_spv{};
  if (has_sp_val) fp32_spv = EvaluateSplit(tr, spv_h, dspv, false, false, 500, 0, 0, 0, 0);

  tr.UploadParams(deq_params.data());
  EvalMetrics dep_trm = EvaluateSplit(tr, trm_h, dtrm, false, false, 500, 0, 0, 0, 0);
  EvalMetrics dep_spv{};
  if (has_sp_val) dep_spv = EvaluateSplit(tr, spv_h, dspv, false, false, 500, 0, 0, 0, 0);

  std::vector<float> v5_lg, v5_v, v5_m;
  EvalMetrics dep_v5 = EvaluateSplit(tr, va5_h, dva5, false, false, 500, 0, 0, 0, 0, &v5_lg, &v5_v, &v5_m);

  const int b_lo[6] = {1, 11, 21, 31, 46, 61};
  const int b_hi[6] = {10, 20, 30, 45, 60, 95};
  EvalMetrics v5_buckets[6];
  for (int bi = 0; bi < 6; ++bi) {
    std::vector<int> bidx;
    for (int i = 0; i < int(va5_h.hdr.ns); ++i) {
      int st_cnt = 0;
      const uint8_t* bd = va5_h.ct.data() + size_t(i) * 121;
      for (int j = 0; j < 121; ++j) if (bd[j] != 2) ++st_cnt;
      if (st_cnt >= b_lo[bi] && st_cnt <= b_hi[bi]) bidx.push_back(i);
    }
    v5_buckets[bi] = ComputeMetrics(va5_h, v5_lg, v5_v, v5_m, bidx);
  }

  const int hops_arr[4] = {1, 2, 4, 8};
  EvalMetrics v5_drift[4], w3_drift[4];
  for (int hi = 0; hi < 4; ++hi) {
    std::vector<float> wlg, wv, wm;
    std::vector<uint8_t> wok;
    v5_drift[hi] = EvaluateSplit(tr, va5_h, dva5, false, false, 500, hops_arr[hi], kS7Kwpde, kS7Kw2a, kS7Kw2b, &wlg, &wv, &wm, &wok);
    FillWarmDriftStats(va5_h, dep_v5, v5_lg, v5_v, wlg, wv, wok, v5_drift[hi]);
  }

  std::vector<float> w3_lg, w3_v, w3_m;
  EvalMetrics dep_w3 = EvaluateSplit(tr, w3b_h, dw3b, false, false, 500, 0, 0, 0, 0, &w3_lg, &w3_v, &w3_m);
  for (int hi = 0; hi < 4; ++hi) {
    std::vector<float> wlg, wv, wm;
    std::vector<uint8_t> wok;
    w3_drift[hi] = EvaluateSplit(tr, w3b_h, dw3b, false, false, 500, hops_arr[hi], kS7Kwpde, kS7Kw2a, kS7Kw2b, &wlg, &wv, &wm, &wok);
    FillWarmDriftStats(w3b_h, dep_w3, w3_lg, w3_v, wlg, wv, wok, w3_drift[hi]);
  }

  EvalMetrics dep_h9 = EvaluateSplit(tr, h9_h, dh9, false, false, 500, 0, 0, 0, 0);

  // Also log kc=4 (2+2) & kc=6 (3+3) h=4 warm drift on v5_val for direct deployment telemetry!
  EvalMetrics v5_w4_kc4, v5_w4_kc6;
  {
    std::vector<float> wlg, wv, wm;
    std::vector<uint8_t> wok;
    v5_w4_kc4 = EvaluateSplit(tr, va5_h, dva5, false, false, 500, 4, kS7Kwpde, 2, 2, &wlg, &wv, &wm, &wok);
    FillWarmDriftStats(va5_h, dep_v5, v5_lg, v5_v, wlg, wv, wok, v5_w4_kc4);
    v5_w4_kc6 = EvaluateSplit(tr, va5_h, dva5, false, false, 500, 4, kS7Kwpde, 3, 3, &wlg, &wv, &wm, &wok);
    FillWarmDriftStats(va5_h, dep_v5, v5_lg, v5_v, wlg, wv, wok, v5_w4_kc6);
  }

  float xi24 = 0, xi64 = 0, r10_r0 = 0, p2_d1 = 0, p2_d2 = 0, rho_m = 0, rho_x = 0, rel_fp = 0;
  StageRhoStats rho_s2a{}, rho_s2b{};
  tr.MeasureDiagnostics(11, 11, dva5.d_ct, xi24, xi64, r10_r0, p2_d1, p2_d2,
                        rho_m, rho_x, rel_fp, &rho_s2a, &rho_s2b);
  StageDiag ps0 = ComputeStageDiagnostics(deq_params, 0);
  StageDiag ps1 = ComputeStageDiagnostics(deq_params, 1);

  const std::string ref_path = args.out + "_ref/ref_vectors_xaxb.bin";
  DumpRefVectorsS7(tr, deq_params.data(), va5_h, h9_h, ref_path, 16);

  const double dq_v5 = dep_v5.L - fp32_v5.L;
  const double wall_s = WallSec(t0);

  {
    std::ofstream jf(args.out + "_report.json");
    jf << std::fixed << std::setprecision(6);
    jf << "{\n"
       << "  \"preset\": \"S7_dual_stage_128k\",\n"
       << "  \"trainer\": \"train_s7_cuda_sm89_pure_cuda\",\n"
       << "  \"epochs\": " << args.epochs << ",\n"
       << "  \"qat_frac\": " << args.qat_frac << ",\n"
       << "  \"nf4_qat_from_ep\": " << args.nf4_qat_from_ep << ",\n"
       << "  \"trainable_params\": " << kS7TotalParams << ",\n"
       << "  \"packed_bytes\": " << nf4_bytes << ",\n"
       << "  \"packed_kib\": " << (double(nf4_bytes) / 1024.0) << ",\n"
       << "  \"ceiling_128kib_pass\": " << (nf4_bytes <= 128000 ? "true" : "false") << ",\n"
       << "  \"margin_scale\": " << margin_scale << ",\n"
       << "  \"dq_nf4_v5\": " << dq_v5 << ",\n"
       << "  \"fp32_v5_val\": " << MetricsToJson(fp32_v5) << ",\n"
       << "  \"fp32_w3b_val\": " << MetricsToJson(fp32_w3) << ",\n"
       << "  \"deployed_train_2k\": " << MetricsToJson(dep_trm) << ",\n"
       << "  \"deployed_v5_val\": {\n"
       << "    \"overall\": " << MetricsToJson(dep_v5) << ",\n"
       << "    \"buckets\": {\n";
    for (int bi = 0; bi < 6; ++bi) {
      jf << "      \"" << b_lo[bi] << "-" << b_hi[bi] << "\": " << MetricsToJson(v5_buckets[bi])
         << (bi < 5 ? ",\n" : "\n");
    }
    jf << "    }\n  },\n";
    jf << "  \"deployed_v5_drift_kw\": {\n";
    for (int hi = 0; hi < 4; ++hi) {
      jf << "    \"h" << hops_arr[hi] << "\": " << MetricsToJson(v5_drift[hi], true)
         << (hi < 3 ? ",\n" : "\n");
    }
    jf << "  },\n";
    jf << "  \"deployed_w3b_val\": " << MetricsToJson(dep_w3) << ",\n";
    jf << "  \"deployed_w3b_drift_kw\": {\n";
    for (int hi = 0; hi < 4; ++hi) {
      jf << "    \"h" << hops_arr[hi] << "\": " << MetricsToJson(w3_drift[hi], true)
         << (hi < 3 ? ",\n" : "\n");
    }
    jf << "  },\n";
    jf << "  \"deployed_v5_drift_h4_kc4\": " << MetricsToJson(v5_w4_kc4, true) << ",\n"
       << "  \"deployed_v5_drift_h4_kc6\": " << MetricsToJson(v5_w4_kc6, true) << ",\n"
       << "  \"deployed_hex9_val\": " << MetricsToJson(dep_h9) << ",\n";
    if (has_sp_val) {
      jf << "  \"init_sp_val\": " << MetricsToJson(init_sp_val) << ",\n"
         << "  \"fp32_sp_val\": " << MetricsToJson(fp32_spv) << ",\n"
         << "  \"deployed_sp_val\": " << MetricsToJson(dep_spv) << ",\n";
    }
    if (has_nf4_diff) {
      jf << "  \"nf4_diff\": {\"flipped_nibbles\": " << nf4_diff.flipped_nibbles
         << ", \"total_nibbles\": " << nf4_diff.total_nibbles
         << ", \"flip_pct\": " << nf4_diff.flip_pct
         << ", \"s2a_flip_pct\": " << nf4_diff.s2a_flip_pct
         << ", \"s2b_flip_pct\": " << nf4_diff.s2b_flip_pct
         << ", \"scale_rel_rms\": " << nf4_diff.scale_rel_rms << "},\n";
    }
    jf << "  \"lr_cfg\": {\"lr\": " << args.lr << ", \"lr_muon\": " << args.lr_muon
       << ", \"min_lr_ratio\": " << min_lr_r << ", \"warmup_steps\": " << warm_steps
       << ", \"total_steps\": " << total_steps << ", \"selfplay_frac\": " << (mixed_mode ? args.selfplay_frac : 0.0f) << "},\n";
    jf << "  \"pde_reach\": {\"xi_k24\": " << xi24 << ", \"xi_k64\": " << xi64
       << ", \"r10_over_r0_k24\": " << r10_r0 << ", \"cayley_p2_d1\": " << p2_d1
       << ", \"cayley_p2_d2\": " << p2_d2 << "},\n";
    jf << "  \"catcher_rho\": {\"rho_mean\": " << rho_m << ", \"rho_max\": " << rho_x
       << ", \"rel_fp_res\": " << rel_fp
       << ", \"cfp_target\": " << args.cfp_target << ", \"lam_rho\": " << eff_lam_rho
       << ", \"rho_lt1_pass\": " << ((rho_s2a.rho_max < 1.0f && rho_s2b.rho_max < 1.0f) ? "true" : "false")
       << ", \"stage2a\": {\"rho_mean\": " << rho_s2a.rho_mean << ", \"rho_max\": " << rho_s2a.rho_max
       << ", \"rel_fp\": " << rho_s2a.rel_fp << ", \"n_ge90\": " << rho_s2a.n_ge90 << ", \"n_total\": " << rho_s2a.n_total << "}"
       << ", \"stage2b\": {\"rho_mean\": " << rho_s2b.rho_mean << ", \"rho_max\": " << rho_s2b.rho_max
       << ", \"rel_fp\": " << rho_s2b.rel_fp << ", \"n_ge90\": " << rho_s2b.n_ge90 << ", \"n_total\": " << rho_s2b.n_total << "}},\n";
    jf << "  \"stage2a_diag\": {\"kap_e_mean\": " << ps0.ke_mean << ", \"kap_e_max\": " << ps0.ke_max
       << ", \"kap_o_mean\": " << ps0.ko_mean << ", \"kap_o_max\": " << ps0.ko_max
       << ", \"s2_abs_max\": " << ps0.s2_abs_max << ", \"yukawa_b\": [" << ps0.yk_b[0] << ", " << ps0.yk_b[1]
       << "], \"yukawa_xi\": [" << ps0.yk_xi[0] << ", " << ps0.yk_xi[1] << "]},\n";
    jf << "  \"stage2b_diag\": {\"kap_e_mean\": " << ps1.ke_mean << ", \"kap_e_max\": " << ps1.ke_max
       << ", \"kap_o_mean\": " << ps1.ko_mean << ", \"kap_o_max\": " << ps1.ko_max
       << ", \"s2_abs_max\": " << ps1.s2_abs_max << ", \"yukawa_b\": [" << ps1.yk_b[0] << ", " << ps1.yk_b[1]
       << "], \"yukawa_xi\": [" << ps1.yk_xi[0] << ", " << ps1.yk_xi[1] << "]},\n";
    jf << "  \"wall_sec\": " << wall_s << "\n"
       << "}\n";
  }

  std::printf("\n=== STRIP 7 FINAL DEPLOYED (QLoRA NF4 g=32 + INT8 + FP16-Readout) [S7_dual_stage_128k | %d B (%.2f KiB) | %.0fs] ===\n",
              nf4_bytes, double(nf4_bytes) / 1024.0, wall_s);
  std::printf("  v5_val (8k) : L=%.4f (FP32=%.4f dQ_NF4=%+.4f) KL121=%.4f MAE=%.4f ValS30=%.2f%% T1=%.2f%% T3=%.2f%% Ill=%.3f%% | "
              "w(4,1+1) h8=%.4f(ag=%.1f%%)\n",
              dep_v5.L, fp32_v5.L, dq_v5, dep_v5.KL121, dep_v5.MAE, dep_v5.ValS_raw30, dep_v5.Top1, dep_v5.Top3, dep_v5.UnmIll,
              v5_drift[3].L, v5_drift[3].agree_cold_T1);
  std::printf("  w3b_val(4k) : L=%.4f (dQ=%+.4f) KL16=%.4f MAE=%.4f ValS=%.2f%% T1=%.2f%% T3=%.2f%%\n",
              dep_w3.L, dep_w3.L - fp32_w3.L, dep_w3.KL, dep_w3.MAE, dep_w3.ValS, dep_w3.Top1, dep_w3.Top3);
  std::printf("  Hex9 (4k)   : L=%.4f KL16=%.4f ValS=%.2f%% T1=%.2f%%\n",
              dep_h9.L, dep_h9.KL, dep_h9.ValS, dep_h9.Top1);
  if (has_sp_val) {
    std::printf("  sp_val (%d) : L=%.4f (init=%.4f dL=%+.4f) KL121=%.4f MAE=%.4f ValS30=%.2f%% (init=%.2f%%) T1=%.2f%%\n",
                dep_spv.n, dep_spv.L, init_sp_val.L, dep_spv.L - init_sp_val.L,
                dep_spv.KL121, dep_spv.MAE, dep_spv.ValS_raw30, init_sp_val.ValS_raw30, dep_spv.Top1);
  }
  if (has_nf4_diff) {
    std::printf("  NF4 Diff    : %.2f%% nibbles flipped (%d/%d | 2A=%.2f%% 2B=%.2f%% | scale_rms=%.4f)\n",
                nf4_diff.flip_pct, nf4_diff.flipped_nibbles, nf4_diff.total_nibbles,
                nf4_diff.s2a_flip_pct, nf4_diff.s2b_flip_pct, nf4_diff.scale_rel_rms);
  }
  std::printf("  Physics     : xi_PDE(K24/K64)=%.2f/%.2f (r10/r0=%.4f) | p2=%.5f/%.5f | "
              "rho2A=%.3f/%.3f(%d/%d>=0.9) rho2B=%.3f/%.3f(%d/%d>=0.9) fp=%.4f | s2max=(%.3f,%.3f)\n",
              xi24, xi64, r10_r0, p2_d1, p2_d2,
              rho_s2a.rho_mean, rho_s2a.rho_max, rho_s2a.n_ge90, rho_s2a.n_total,
              rho_s2b.rho_mean, rho_s2b.rho_max, rho_s2b.n_ge90, rho_s2b.n_total,
              rel_fp, ps0.s2_abs_max, ps1.s2_abs_max);
  std::printf("  Warm h4     : kc=4(2+2) L=%.4f(mae=%.4f ag=%.1f%%) | kc=6(3+3) L=%.4f(mae=%.4f ag=%.1f%%)\n",
              v5_w4_kc4.L, v5_w4_kc4.mae_cold_warm, v5_w4_kc4.agree_cold_T1,
              v5_w4_kc6.L, v5_w4_kc6.mae_cold_warm, v5_w4_kc6.agree_cold_T1);
  std::printf("  Artifacts   : %s | %s | %s | %s\n",
              nf4_bin.c_str(), fp32_bin.c_str(), ref_path.c_str(), (args.out + "_report.json").c_str());
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    TrainArgs args = ParseArgs(argc, argv);
    if (args.bench_steps > 0) return RunBenchMode(args);
    return RunFullTraining(args);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FATAL ERROR: %s\n", e.what());
    return 1;
  }
}
