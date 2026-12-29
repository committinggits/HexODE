#pragma once
// =============================================================================
// pdec_v4_fused.cuh -- Common Batched Evaluator Interface (`IGpuBatchEvaluator`),
//                      `BatchTask`, and `ModelMeta` shared by HexODE S7
//                      (`PdecS7GpuBackend`), S8 SpinorFlow (`S8GpuEngine`),
//                      `GpuMctsEngine`, and CPU-only unit test harnesses.
// =============================================================================
#include <cstdint>
#include <memory>
#include <string>

namespace pdec4gpu {

constexpr int kMaxCells = 121;
constexpr int kD = 24;
constexpr int kDtot = 56;
constexpr int kStateChannels = kD + kDtot;  // 80 (legacy default; S7/S8 use 260)

struct BatchTask {
  int32_t parent_sid;  // >= 0: load init_state from GPU pool[parent_sid]; < 0: cold
  int32_t dst_sid;     // >= 0: store converged state into GPU pool[dst_sid]; < 0: skip store
  uint8_t kp;          // PDE ticks (e.g. 24 cold, 4 warm)
  uint8_t kc;          // Catcher ticks (e.g. 8 cold, 2/3/4/6 warm)
  uint8_t is_warm;     // 0 = cold, 1 = warm
  uint8_t map_opp;     // 0 = same frame, 1 = apply MapStateToOpponentFrame on parent_sid
};

struct ModelMeta {
  int n_bytes_file = 0;
  int n_params = 0;
  int K_pde = 24;
  int K_cat = 8;
  int Kw_pde = 4;
  int Kw_cat = 2;
  int hs = 12;
  int dh = 4;
  int d_pde = 36;
  int d_tot = 112;
  int state_channels = 260;
  int yukawa_attn = 1;
  int val_pol_pool = 1;
  int exact_grad_phi4 = 1;
  int strip5_flags = 0;
  double flops_cold_11 = 0.0;
  double flops_w21_11 = 0.0;
  double flops_w22_11 = 0.0;
};

// Lightweight 2-slot async batched evaluator interface used by GpuMctsEngine.
// Implemented by PdecS7GpuBackend and S8GpuEngine on sm_89 GPUs AND by CPU
// reference evaluators for 100%-CPU soundness & integration testing!
class IGpuBatchEvaluator {
 public:
  virtual ~IGpuBatchEvaluator() = default;
  virtual const ModelMeta& Meta() const = 0;
  virtual int StateFloats(int S = 11) const = 0;
  virtual void AllocStatePool(int max_states, bool use_fp16_pool = false) = 0;
  virtual void DownloadPoolState(int sid, float* host_state_out) = 0;
  virtual void UploadPoolState(int sid, const float* host_state_in) = 0;
  virtual uint8_t* GetSlotCtBuf(int slot) = 0;
  virtual BatchTask* GetSlotTaskBuf(int slot) = 0;
  virtual const float* GetSlotLogitsBuf(int slot) const = 0;
  virtual const float* GetSlotValuesBuf(int slot) const = 0;
  virtual void SubmitTreeBatchAsync(int slot, int B, bool softmax_out = true) = 0;
  virtual void WaitTreeBatch(int slot) = 0;
};

}  // namespace pdec4gpu
