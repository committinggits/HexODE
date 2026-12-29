#pragma once
// =============================================================================
// s8_gpu_infer.cuh -- Production RTX 4090 (sm_89) GPU Inference Backend for
//                     Strip-8 SpinorFlow v3 (`S8_spinorflow_128k`)
//
//   Wraps the SpinorFlow v3 compiler-generated zero-spill sm_89 inline-PTX
//   header (`generated/s8_spinorflow_ptx.cuh`, `sf3_s8_ptx::k_v3_coupled_cascade`)
//   behind `pdec4gpu::IGpuBatchEvaluator` with:
//     - Exact in-register NF3_LM_G16_U8 + NF4_G32 + FP16 MMA Tensor Cores
//       (`0.000e+00` bit-exact weight unpacking straight from PDEC1 v4 ncfg=60!)
//     - Exact `u_stem -> Stage 2B` direct skip anchor + collinear `r=2` `dw2`
//       19-tap Hex stencil + 3-head Yukawa FlashAttention (`[150, 60, 30 deg]`)
//     - Hybrid Zero-Drift ExactXAXB GPU State Pool (FP32 S[36*N] + FP16/FP32
//       [X_A, X_B][224*N], 260 channels, 71,632 B/node in FP16 pool!)
//     - 2-slot pinned async CPU/GPU pipeline overlap for live `hex_gtp_gpu` MCTS!
// =============================================================================
#include <cstdint>
#include <memory>
#include <string>

#include "pdec_v4_fused.cuh"

namespace s8gpu {

constexpr int kS8D             = 36;
constexpr int kS8Dtot          = 112;
constexpr int kS8StateChannels = kS8D + 2 * kS8Dtot;  // 260 = S[36] + X_A[112] + X_B[112]

// Fast header peek (does not load full tensors) to detect PDEC1 ver=4 ncfg=60 Strip-8 bins
bool IsStrip8SpinorFlowBin(const std::string& model_path);

class S8GpuEngine final : public pdec4gpu::IGpuBatchEvaluator {
 public:
  explicit S8GpuEngine(const std::string& model_path, int max_batch = 1024);
  ~S8GpuEngine() override;

  S8GpuEngine(const S8GpuEngine&) = delete;
  S8GpuEngine& operator=(const S8GpuEngine&) = delete;

  const pdec4gpu::ModelMeta& Meta() const override { return meta_; }
  int StateFloats(int S = 11) const override { return kS8StateChannels * S * S; }

  // Hybrid Zero-Drift ExactXAXB Pool:
  //   use_fp16_pool == false : FP32 S (36*121) + FP32 [X_A,X_B] (224*121) = 125,840 B/node
  //   use_fp16_pool == true  : FP32 S (36*121) + FP16 [X_A,X_B] (224*121) =  71,632 B/node
  void AllocStatePool(int max_states, bool use_fp16_pool = true) override;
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

  void EvalTreeBatch(int B, const uint8_t* ct_batch, const pdec4gpu::BatchTask* tasks,
                     float* logits_out, float* values_out, bool softmax_out = false);

  uint8_t* GetSlotCtBuf(int slot) override;
  pdec4gpu::BatchTask* GetSlotTaskBuf(int slot) override;
  const float* GetSlotLogitsBuf(int slot) const override;
  const float* GetSlotValuesBuf(int slot) const override;
  void SubmitTreeBatchAsync(int slot, int B, bool softmax_out = true) override;
  void WaitTreeBatch(int slot) override;

  double BenchKernelUs(int S, int B, int kp, int kc, bool is_warm, bool use_pool,
                       int reps, int warmup = 20);
  double BenchTreeE2eUs(int B, int kp, int kc, bool is_warm, int reps, int warmup = 20);
  void Sync();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  pdec4gpu::ModelMeta meta_{};
  int pool_cap_ = 0;
  bool pool_fp16_ = true;
};

}  // namespace s8gpu
