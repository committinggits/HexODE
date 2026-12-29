#pragma once
// =============================================================================
// pdec_s7_fused.cuh -- Dedicated sm_89 Fused Single-CTA FP32-ODE + Dual-Stage
//                      FP16 Tensor-Core (mma.sync.aligned.m16n8k16) Backend
//                      for Strip-7 Dual-Stage Championship Architecture
//                      (`S7_dual_stage_128k`: 127,390 B = 124.40 KiB <= 128,000 B,
//                       175,841 params = 2.03x S6 / 2.09x v6-Wide, 144 tensors):
//   - Stage 1: Exact S6 Chiral S^2-LLG PDE (Hs=12, D=36, M_on=48, K=24 / Kw=4)
//   - Stage 2A (Local/Tactical, K_2a=4 / Kw_2a=1) & Stage 2B (Global Arbiter,
//     K_2b=4 / Kw_2b=1) UNTIED 112-ch (40,16) Catcher stages running back-to-back
//     in ONE single-CTA kernel with ZERO extra SMEM (99,184 B <= 101,376 B) and
//     ZERO global roundtrips between 2A & 2B!
//   - Un-saturated warp-aligned GlobalPool-SE: se_r=32, se_pm_r=16 (INT8)
//   - Exact Variational Pseudo-Huber -grad Phi_4^Huber (a=0.05) + 38/38 NF4 (g=32)
//   - Upgraded Readout: pr=32, h_wv / h_wm / p_w ALL in FP16!
//   - Independent TU (pdec_s7_fused.cu) with its own 64 KiB cmem[3] (52.4 KiB used).
// =============================================================================
#include <cstdint>
#include <memory>
#include <string>

#include "pdec_v4_fused.cuh"

namespace pdec4gpu {

constexpr int kS7D = 36;
constexpr int kS7Dtot = 112;
constexpr int kS7StateChannels = kS7D + 2 * kS7Dtot;  // 260 = S[36] + X_A[112] + X_B[112] (ExactXAXB!)

// Fast header peek (does not load full tensors) to detect PDEC1 ver=4 S7 Dual-Stage bins
bool IsStrip7DualStageBin(const std::string& model_path);

class PdecS7GpuBackend final : public IGpuBatchEvaluator {
 public:
  explicit PdecS7GpuBackend(const std::string& model_path, int max_batch = 1024);
  ~PdecS7GpuBackend() override;

  PdecS7GpuBackend(const PdecS7GpuBackend&) = delete;
  PdecS7GpuBackend& operator=(const PdecS7GpuBackend&) = delete;

  const ModelMeta& Meta() const override { return meta_; }
  int StateFloats(int S = 11) const override { return kS7StateChannels * S * S; }

  // Hybrid Zero-Drift ExactXAXB Pool:
  //   use_fp16_pool == false : FP32 S (36*121) + FP32 [X_A,X_B] (224*121) = 125,840 B/node
  //   use_fp16_pool == true  : FP32 S (36*121) + FP16 [X_A,X_B] (224*121) =  71,632 B/node (0 ODE drift!)
  void AllocStatePool(int max_states, bool use_fp16_pool = false) override;
  int PoolCapacity() const { return pool_cap_; }
  bool PoolIsFp16() const { return pool_fp16_; }

  void CopyPoolSlot(int dst_sid, int src_sid);
  void DownloadPoolState(int sid, float* host_state_out) override;
  void UploadPoolState(int sid, const float* host_state_in) override;

  // Single-kc interface (splits kc -> kc_a = kc >> 1, kc_b = kc - kc_a:
  //   8->(4,4), 2->(1,1), 3->(1,2), 4->(2,2), 1->(0,1))
  void EvalBatch(int S, int B, const uint8_t* ct_batch, const float* init_states,
                 float* out_states, float* logits_out, float* values_out, float* margins_out,
                 int kp, int kc, bool is_warm, bool map_opp = false);

  // Explicit dual-stage (kc_a, kc_b) interface
  void EvalBatchDual(int S, int B, const uint8_t* ct_batch, const float* init_states,
                     float* out_states, float* logits_out, float* values_out, float* margins_out,
                     int kp, int kc_a, int kc_b, bool is_warm, bool map_opp = false);

  void EvalTreeBatch(int B, const uint8_t* ct_batch, const BatchTask* tasks,
                     float* logits_out, float* values_out, bool softmax_out = false);

  uint8_t* GetSlotCtBuf(int slot) override;
  BatchTask* GetSlotTaskBuf(int slot) override;
  const float* GetSlotLogitsBuf(int slot) const override;
  const float* GetSlotValuesBuf(int slot) const override;
  void SubmitTreeBatchAsync(int slot, int B, bool softmax_out = true) override;
  void WaitTreeBatch(int slot) override;

  double BenchKernelUs(int S, int B, int kp, int kc, bool is_warm, bool use_pool, int reps, int warmup = 20);
  double BenchTreeE2eUs(int B, int kp, int kc, bool is_warm, int reps, int warmup = 20);
  void Sync();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  ModelMeta meta_;
  int pool_cap_ = 0;
  bool pool_fp16_ = false;
};

}  // namespace pdec4gpu
