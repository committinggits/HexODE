#pragma once
// =============================================================================
// s7_train_common.cuh -- Pure C++17 / CUDA / PTX (sm_89) Strip-7 Dual-Stage Trainer
//   ZERO PyTorch. ZERO Python in the training loop.
//   Implements exact audited S7_dual_stage_128k (127,390 B = 124.40 KiB <= 128,000 B):
//     - Stage-1 Conservative Chiral S^2-LLG PDE (Hs=12, D=36, M_on=48, FP32)
//       with 3-pass C2 x sigma orbit-factorized SMEM forward + PTX m16n8k16 BF16 TC
//       gradient exchange + exact reverse-time adjoint backward.
//     - Stem (exact S6, 5 tensors).
//     - 2 UNTIED Stage-2 Catchers (Stage 2A + Stage 2B, 49 tensors each, stride 79,116):
//       De_h=40, Do_h=16, Dtot=112, Me=160, Mo=48, Moo=32, SeR=32, se_pm_r=16,
//       Hp=2, dh=4, dve=16, dvo=0, phi4_huber=1 [a=0.05], ls2_cap=0.85!
//       Locked ExactXAXB Coupled Cascade:
//         * Cold: X_A = Stage2A(init=u_stem, anchor=u_stem, K_2a=4) ->
//                 X_B = Stage2B(init=X_A, anchor=X_A, K_2b=4)
//         * Warm: X_A = Stage2A(init=X_A_parent, anchor=u_stem, Kw_2a) ->
//                 X_B = Stage2B(init=X_B_parent, anchor=X_A, Kw_2b) (exact lower-triangular adjoint!)
//         * Cfp:  0.5 * Cfp_A(X_A, u_stem) + 0.5 * Cfp_B(X_B, X_A)
//     - Upgraded Readout (9 tensors, pr=32, h_wv / h_wm / p_w ALL FP16!).
//     - 0-byte-at-export AuxPdeHead (hid=48) + Pure CUDA 38/38 QLoRA_NF4 (g=32, 4-step
//       MSE-opt) + INT8/FP16 STE QAT + 60-matrix Pure CUDA Muon (NS5) + AdamW + EMA.
// =============================================================================
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "s6_dataset.h"
#include "s7_param_spec.h"

namespace s7train {

#define S7_CUDA_CHECK(expr)                                                           \
  do {                                                                                \
    cudaError_t err__ = (expr);                                                       \
    if (err__ != cudaSuccess) {                                                       \
      throw std::runtime_error(std::string("CUDA error at ") + __FILE__ + ":" +       \
                               std::to_string(__LINE__) + ": " +                      \
                               cudaGetErrorString(err__));                            \
    }                                                                                 \
  } while (0)

#define S7_CUBLAS_CHECK(expr)                                                         \
  do {                                                                                \
    cublasStatus_t st__ = (expr);                                                     \
    if (st__ != CUBLAS_STATUS_SUCCESS) {                                              \
      throw std::runtime_error(std::string("cuBLAS error at ") + __FILE__ + ":" +     \
                               std::to_string(__LINE__) + ": code=" +                 \
                               std::to_string(int(st__)));                            \
    }                                                                                 \
  } while (0)

// Exact Strip-7 Dual-Stage physics & architecture hyperparameters
struct S7HyperCfg {
  float dt = kS7Dt;
  float eta_min = kS7EtaMin;
  float eta_max = kS7EtaMax;
  float ls2_cap = kS7Ls2Cap;
  float phi4_huber_a = kS7HuberA;
  int K_pde = kS7Kpde;
  int Kw_pde = kS7Kwpde;
  int K_2a = kS7K2a;
  int K_2b = kS7K2b;
  int Kw_2a = kS7Kw2a;
  int Kw_2b = kS7Kw2b;
  int nf4_group_size = kS7Nf4Group;
  int nf4_opt_steps = kS7Nf4OptSteps;
};

struct ColdLossBreakdown {
  float total = 0.0f;
  float kl = 0.0f;
  float lv = 0.0f;
  float lm = 0.0f;
  float l_leg = 0.0f;
  float tq = 0.0f;
  float cfp = 0.0f;
  float aux_kl = 0.0f;
  float rho_loss = 0.0f;
  float rho_2a = 0.0f;
  float rho_2b = 0.0f;
};

struct StageRhoStats {
  float rho_mean = 0.0f;
  float rho_max = 0.0f;
  float rel_fp = 0.0f;
  int n_ge90 = 0;
  int n_total = 0;
};

struct ColdDetachedCache {
  int nw = 0;
  int N = 0;
  float* d_lg_c = nullptr;  // [nw, N]
  float* d_v_c = nullptr;   // [nw]
  float* d_Q_c = nullptr;   // [nw, 36, N]
  float* d_XA_c = nullptr;  // [nw, N, 112]
  float* d_X_c = nullptr;   // [nw, N, 112]
};

struct DevBoardGeo {
  int R = 0;
  int C = 0;
  int N = 0;
  uint8_t* d_nb = nullptr;     // [12 * N]
  int8_t* d_bkind = nullptr;   // [12 * N]
  float* d_edge = nullptr;     // [4 * N]
  float* d_rr = nullptr;       // [N * N]
  float* d_yk_ca = nullptr;    // [Hp * N * N]
  float* d_yk_cb = nullptr;    // [Hp * N * N]
};

struct DevPdeDerived {
  float* d_M_q = nullptr;       // [6, 36, 36]
  float* d_A_q = nullptr;       // [3, 36, 36]
  float* d_bsp_q = nullptr;     // [4, 36]
  float* d_Bb_q = nullptr;      // [36, 128]
  float* d_hvec_q = nullptr;    // [36]
  float* d_om = nullptr;        // [12]
  float* d_gam = nullptr;       // [12]
  float4* d_W_ir = nullptr;     // [744]
  float* d_dM_q = nullptr;      // [6, 36, 36]
  float* d_dA_q = nullptr;      // [3, 36, 36]
  float* d_dbsp_q = nullptr;    // [4, 36]
  float* d_dBb_q = nullptr;     // [36, 128]
  float* d_dhvec_q = nullptr;   // [36]
  float* d_dom = nullptr;       // [12]
  float* d_dgam = nullptr;      // [12]
};

// Packed Catcher weight slabs + precomputed Yukawa attention bias per stage (2 stages < 1.6 MiB!)
struct S7StageSlabs {
  float* d_att_bias = nullptr;    // [2 * kS7Hp * kMaxN * kMaxN]
  float* d_W_qkv_p = nullptr;     // [48 * 40]
  float* d_W_qkv_m = nullptr;     // [48 * 40]
  float* d_W_e_in_p = nullptr;    // [368 * 40]
  float* d_W_e_in_m = nullptr;    // [368 * 40]
  float* d_W_o_in_p = nullptr;    // [112 * 16]
  float* d_W_o_in_m = nullptr;    // [112 * 16]
  float* d_W_e_out_p = nullptr;   // [40 * 560]
  float* d_W_e_out_m = nullptr;   // [40 * 560]
  float* d_W_o_out_p = nullptr;   // [16 * 96]
  float* d_W_o_out_m = nullptr;   // [16 * 96]
  __nv_bfloat16* d_bf16_w = nullptr;  // [100000] pre-packed BF16 weights for this stage
};

// Internal GPU workspace shared across s7_train_pde.cu, s7_train_catcher.cu, s7_train_optim.cu
struct S7TrainerImpl {
  static constexpr int kMaxKp = 34;   // supports K_pde up to 32
  static constexpr int kMaxKc = 10;   // supports K_2a + K_2b up to 10 (default 4+4=8)
  static constexpr int kMaxN = 121;
  static constexpr int kMaxWarmHops = 10;

  int max_B = 1024;
  bool use_fast_gemm = false;
  S7HyperCfg hcfg{};
  cublasHandle_t cublas = nullptr;
  cudaStream_t stream = nullptr;

  DevBoardGeo geo11{};
  DevBoardGeo geo9{};
  DevPdeDerived pde_drv{};

  // Master model parameters, QAT-quantized forward copy, gradients, EMA (all 175,841 floats)
  float* d_params = nullptr;
  float* d_qparams = nullptr;
  float* d_grads = nullptr;
  float* d_ema = nullptr;
  bool ema_initialized = false;

  // AuxPdeHead parameters & grads (12,915 floats)
  float* d_aux_params = nullptr;
  float* d_aux_grads = nullptr;

  // Optimizer states (60 Muon matrices + AdamW m/v for model & aux)
  float* d_muon_buf = nullptr;     // [kS7TotalParams]
  float* d_adam_m = nullptr;       // [kS7TotalParams]
  float* d_adam_v = nullptr;       // [kS7TotalParams]
  float* d_aux_adam_m = nullptr;   // [kS7TotalAuxParams]
  float* d_aux_adam_v = nullptr;   // [kS7TotalAuxParams]
  float* d_muon_work = nullptr;    // [64 * 32768] floats = 8 MiB (60 Muon mats!)
  float* d_norm_sq = nullptr;      // scalar accumulator for global grad norm
  int adam_step = 0;

  // Stage-1 PDE activation & adjoint buffers
  float* d_Q_hist = nullptr;       // [(kMaxKp + 1) * max_B * 36 * kMaxN]
  float* d_Bf_q_final = nullptr;   // [max_B * 36 * kMaxN]
  float* d_dBf_q_hist = nullptr;   // [(kMaxKp + 1) * max_B * 36 * kMaxN]
  float* d_dQ_cur = nullptr;       // [max_B * 36 * kMaxN]
  float* d_dBf_q_cur = nullptr;    // [max_B * 36 * kMaxN]
  float* d_stem_f = nullptr;       // [max_B * kMaxN * 151]
  float* d_d_stem_f = nullptr;     // [max_B * kMaxN * 151]

  // AuxPdeHead activations
  float* d_aux_fe = nullptr;       // [max_B * kMaxN * 72]
  float* d_aux_fo = nullptr;       // [max_B * kMaxN * 48]
  float* d_aux_h_pol = nullptr;    // [max_B * kMaxN * 48]
  float* d_aux_zg = nullptr;       // [max_B * 192]
  float* d_aux_h_val = nullptr;    // [max_B * 48]
  float* d_aux_lg = nullptr;       // [max_B * kMaxN]
  float* d_aux_val = nullptr;      // [max_B]
  float* d_aux_mar = nullptr;      // [max_B]
  float* d_aux_sv = nullptr;       // [max_B]

  // Dual-Stage Catcher saved per-tick states
  // Cold: X_hist[0..K_2a] = Stage2A trajectory (X_0=u, X_{K_2a}=X_A),
  //       X_hist[K_2a..K_2a+K_2b] = Stage2B trajectory (X_{K_2a}=X_A, X_{K_2a+K_2b}=X_B)!
  float* d_u = nullptr;            // [max_B * kMaxN * 112]
  float* d_du = nullptr;           // [max_B * kMaxN * 112]
  float* d_X_hist = nullptr;       // [(kMaxKc + 1) * max_B * kMaxN * 112]
  float* d_dX_cur = nullptr;       // [max_B * kMaxN * 112]
  float* d_dXA_cur = nullptr;      // [max_B * kMaxN * 112] (adjoint wrt X_A / fork scratch)
  float* d_att_mask = nullptr;     // [max_B]

  // Stage-2 Single-tick scratch buffers (shared across 2A & 2B via per-tick recompute!)
  float* d_x0 = nullptr;           // [max_B * kMaxN * 112]
  float* d_nx = nullptr;           // [max_B * kMaxN * 112]
  float* d_inv_rms = nullptr;      // [max_B * kMaxN]
  float* d_c_dw = nullptr;         // [max_B * kMaxN * 112]
  float* d_loc_in_e = nullptr;     // [2 * max_B * kMaxN * 72]
  float* d_loc_in_o = nullptr;     // [2 * max_B * kMaxN * 96]
  float* d_y_loc = nullptr;        // [max_B * kMaxN * 112]
  float* d_x1 = nullptr;           // [max_B * kMaxN * 112]
  float* d_nx_e = nullptr;         // [max_B * kMaxN * 80]
  float* d_inv_rms3 = nullptr;     // [max_B * kMaxN]
  float* d_qkv_p = nullptr;        // [max_B * kMaxN * 48]
  float* d_qkv_m = nullptr;        // [max_B * kMaxN * 48]
  float* d_att_o_sum = nullptr;    // [max_B * kMaxN * 32]
  float* d_att_o_dif = nullptr;    // [max_B * kMaxN * 32]
  float* d_att_lse = nullptr;      // [2 * max_B * kS7Hp * kMaxN]
  float* d_y_att = nullptr;        // [max_B * kMaxN * 80]
  float* d_x2 = nullptr;           // [max_B * kMaxN * 112]
  float* d_nx2 = nullptr;          // [max_B * kMaxN * 112]
  float* d_inv_rms2 = nullptr;     // [max_B * kMaxN]
  float* d_ctx_pp = nullptr;       // [max_B * 152]
  float* d_ctx_pm = nullptr;       // [max_B * 40]
  float* d_se_hpp = nullptr;       // [max_B * kS7SeR] (32!)
  float* d_se_pp = nullptr;        // [max_B * 152]
  float* d_se_hpm = nullptr;       // [max_B * kS7SePmR] (16!)
  float* d_se_pm = nullptr;        // [max_B * 40]
  float* d_x_se = nullptr;         // [max_B * kMaxN * 112]
  float* d_e_in_p = nullptr;       // [max_B * kMaxN * 368]
  float* d_e_in_m = nullptr;       // [max_B * kMaxN * 368]
  float* d_o_in_p = nullptr;       // [max_B * kMaxN * 112]
  float* d_o_in_m = nullptr;       // [max_B * kMaxN * 112]
  float* d_e_out_p = nullptr;      // [max_B * kMaxN * 560]
  float* d_e_out_m = nullptr;      // [max_B * kMaxN * 560]
  float* d_o_out_p = nullptr;      // [max_B * kMaxN * 96]
  float* d_o_out_m = nullptr;      // [max_B * kMaxN * 96]
  float* d_y_mlp = nullptr;        // [max_B * kMaxN * 112]

  // Gradient scratch buffers
  float* d_dx_tmp = nullptr;       // [max_B * kMaxN * 112]
  float* d_de_out_p = nullptr;     // [max_B * kMaxN * 560]
  float* d_de_out_m = nullptr;     // [max_B * kMaxN * 560]
  float* d_do_out_p = nullptr;     // [max_B * kMaxN * 96]
  float* d_do_out_m = nullptr;     // [max_B * kMaxN * 96]
  float* d_de_in_p = nullptr;      // [max_B * kMaxN * 368]
  float* d_de_in_m = nullptr;      // [max_B * kMaxN * 368]
  float* d_do_in_p = nullptr;      // [max_B * kMaxN * 112]
  float* d_do_in_m = nullptr;      // [max_B * kMaxN * 112]
  float* d_d_qkv_p = nullptr;      // [max_B * kMaxN * 48]
  float* d_d_qkv_m = nullptr;      // [max_B * kMaxN * 48]
  float* d_d_loc_in_e = nullptr;   // [2 * max_B * kMaxN * 72]
  float* d_d_loc_in_o = nullptr;   // [2 * max_B * kMaxN * 96]
  float* d_d_ctx_pp = nullptr;     // [max_B * 152]
  float* d_d_ctx_pm = nullptr;     // [max_B * 40]
  float* d_d_se_pp = nullptr;      // [max_B * 152]
  float* d_d_se_pm = nullptr;      // [max_B * 40]
  float* d_d_se_hpp = nullptr;     // [max_B * kS7SeR] (32!)
  float* d_d_se_hpm = nullptr;     // [max_B * kS7SePmR] (16!)

  // Packed per-stage Catcher weight slabs & Yukawa bias (stage 0 = 2A, stage 1 = 2B)
  S7StageSlabs stg[kS7NumStages]{};
  float* d_dW_slab = nullptr;      // scratch [max(40*560, 368*40) * 2]

  // BF16 staging buffers for BF16 Tensor-Core GEMMs
  __nv_bfloat16* d_bf16_a = nullptr;  // [max_B * kMaxN * 560]
  __nv_bfloat16* d_bf16_b = nullptr;  // [max_B * kMaxN * 560]

  // Upgraded Readout (pr=32!) & loss buffers
  float* d_ro_nx = nullptr;        // [max_B * kMaxN * 112]
  float* d_ro_inv_rms = nullptr;   // [max_B * kMaxN]
  float* d_ro_z = nullptr;         // [max_B * 195]
  float* d_ro_vz = nullptr;        // [max_B * kS7Pr] (32!)
  float* d_ro_une = nullptr;       // [max_B * kMaxN * kS7Pr] (32!)
  float* d_ro_pp = nullptr;        // [max_B * kMaxN]
  float* d_ro_zval = nullptr;      // [max_B * 160]
  float* d_ro_drop = nullptr;      // [max_B * 160]
  float* d_lg = nullptr;           // [max_B * kMaxN]
  float* d_val = nullptr;          // [max_B]
  float* d_mar = nullptr;          // [max_B]
  float* d_sv = nullptr;           // [max_B]
  float* d_sm = nullptr;           // [max_B]
  float* d_d_lg = nullptr;         // [max_B * kMaxN]
  float* d_d_val = nullptr;        // [max_B]
  float* d_d_mar = nullptr;        // [max_B]
  float* d_d_sv = nullptr;         // [max_B]
  float* d_d_ro_z = nullptr;       // [max_B * 195]
  float* d_d_ro_vz = nullptr;      // [max_B * kS7Pr] (32!)
  float* d_d_ro_une = nullptr;     // [max_B * kMaxN * kS7Pr] (32!)
  float* d_d_ro_zval = nullptr;    // [max_B * 160]

  // Warm-start rollout temporary buffers (saves X_A per grad-hop for exact fork adjoint!)
  uint8_t* d_warm_boards = nullptr;  // [(kMaxWarmHops + 1) * max_B * kMaxN]
  uint8_t* d_warm_ok = nullptr;      // [max_B]
  float* d_warm_Q_save = nullptr;    // [kMaxWarmHops * max_B * 36 * kMaxN]
  float* d_warm_X_save = nullptr;    // [kMaxWarmHops * max_B * kMaxN * 112]
  float* d_warm_u_save = nullptr;    // [kMaxWarmHops * max_B * kMaxN * 112]
  float* d_warm_XA_save = nullptr;   // [kMaxWarmHops * max_B * kMaxN * 112]
  float* d_warm_Bf_save = nullptr;   // [kMaxWarmHops * max_B * 36 * kMaxN]

  // Probe / scalar reduction buffers
  float* d_loss_acc = nullptr;     // [16]
  uint8_t* d_ct_tmp = nullptr;     // [max_B * kMaxN]
  float* d_probe_w_lg = nullptr;   // [max_B * kMaxN]
  float* d_probe_w_v = nullptr;    // [max_B]
  float* d_probe_w_m = nullptr;    // [max_B]
  float* d_cfp_xnext = nullptr;    // [max_B * kMaxN * 112]

  ColdDetachedCache cold_cache{};
};

// Pure compile-time integer constant offsets (host + device safe!)
template <ParamId kId>
struct ParamOffC {
  static constexpr int value = detail::kBuiltSpecs.specs[int(kId)].offset;
};
template <Stage2LocalId kLoc>
struct StageLocalOffC {
  static constexpr int value =
      detail::kBuiltSpecs.specs[kS7Stage0FirstId + int(kLoc)].offset - kS7Stage0BaseOffset;
};
template <AuxParamId kId>
struct AuxOffC {
  static constexpr int value = detail::kBuiltAux.specs[int(kId)].offset;
};

__host__ __device__ __forceinline__ constexpr int ParamOffsetHD(ParamId id) {
#define S7_POFF_CASE(X) case X: return ParamOffC<X>::value
  switch (id) {
    S7_POFF_CASE(P_pde_SA_EE); S7_POFF_CASE(P_pde_SA_OO);
    S7_POFF_CASE(P_pde_SB_pp); S7_POFF_CASE(P_pde_SB_pm); S7_POFF_CASE(P_pde_SB_mp); S7_POFF_CASE(P_pde_SB_mm);
    S7_POFF_CASE(P_pde_SC_pp); S7_POFF_CASE(P_pde_SC_pm); S7_POFF_CASE(P_pde_SC_mp); S7_POFF_CASE(P_pde_SC_mm);
    S7_POFF_CASE(P_pde_SD_EE); S7_POFF_CASE(P_pde_SD_OO);
    S7_POFF_CASE(P_pde_dm_r1); S7_POFF_CASE(P_pde_dm_b2);
    S7_POFF_CASE(P_pde_Am_EE); S7_POFF_CASE(P_pde_Am_OO);
    S7_POFF_CASE(P_pde_Ae_pp); S7_POFF_CASE(P_pde_Ae_pm); S7_POFF_CASE(P_pde_Ae_mp); S7_POFF_CASE(P_pde_Ae_mm);
    S7_POFF_CASE(P_pde_hz); S7_POFF_CASE(P_pde_bT); S7_POFF_CASE(P_pde_om); S7_POFF_CASE(P_pde_gam);
    S7_POFF_CASE(P_on_Wpp); S7_POFF_CASE(P_on_Wpm); S7_POFF_CASE(P_on_Wmp); S7_POFF_CASE(P_on_Wmm);
    S7_POFF_CASE(P_on_bocc); S7_POFF_CASE(P_on_bemp); S7_POFF_CASE(P_on_bsgn); S7_POFF_CASE(P_on_al);
    S7_POFF_CASE(P_st_Wpp); S7_POFF_CASE(P_st_bpp); S7_POFF_CASE(P_st_Wpm); S7_POFF_CASE(P_st_Wmp); S7_POFF_CASE(P_st_Wmm);
    S7_POFF_CASE(P_gf); S7_POFF_CASE(P_h_wv); S7_POFF_CASE(P_h_bv); S7_POFF_CASE(P_h_wm); S7_POFF_CASE(P_h_bm);
    S7_POFF_CASE(P_p_w); S7_POFF_CASE(P_p_U); S7_POFF_CASE(P_p_V); S7_POFF_CASE(P_p_b);
    default: return 0;
  }
#undef S7_POFF_CASE
}

__host__ __device__ __forceinline__ constexpr int StageLocalOffsetHD(Stage2LocalId loc) {
#define S7_SLOFF_CASE(X) case X: return StageLocalOffC<X>::value
  switch (loc) {
    S7_SLOFF_CASE(S2L_cat_eta); S7_SLOFF_CASE(S2L_cat_dtc); S7_SLOFF_CASE(S2L_cat_g1);
    S7_SLOFF_CASE(S2L_dw_pp); S7_SLOFF_CASE(S2L_dw_pm); S7_SLOFF_CASE(S2L_dw_mp); S7_SLOFF_CASE(S2L_dw_mm);
    S7_SLOFF_CASE(S2L_dr_mp_e); S7_SLOFF_CASE(S2L_dr_mm_e); S7_SLOFF_CASE(S2L_dr_mp_o); S7_SLOFF_CASE(S2L_dr_mm_o);
    S7_SLOFF_CASE(S2L_pw_pp); S7_SLOFF_CASE(S2L_pw_pm); S7_SLOFF_CASE(S2L_pw_mp); S7_SLOFF_CASE(S2L_pw_mm);
    S7_SLOFF_CASE(S2L_pw_diag); S7_SLOFF_CASE(S2L_ls1);
    S7_SLOFF_CASE(S2L_cat_g3); S7_SLOFF_CASE(S2L_att_Wq); S7_SLOFF_CASE(S2L_att_Wk); S7_SLOFF_CASE(S2L_att_Wve);
    S7_SLOFF_CASE(S2L_att_Woe_pp); S7_SLOFF_CASE(S2L_att_Woe_pm); S7_SLOFF_CASE(S2L_att_yk_b); S7_SLOFF_CASE(S2L_att_yk_xi); S7_SLOFF_CASE(S2L_ls3);
    S7_SLOFF_CASE(S2L_cat_g2); S7_SLOFF_CASE(S2L_se_W1pp); S7_SLOFF_CASE(S2L_se_W2pp); S7_SLOFF_CASE(S2L_se_bpp);
    S7_SLOFF_CASE(S2L_se_W1pm); S7_SLOFF_CASE(S2L_se_W2pm);
    S7_SLOFF_CASE(S2L_cb_Wge); S7_SLOFF_CASE(S2L_cb_Wue); S7_SLOFF_CASE(S2L_cb_ce); S7_SLOFF_CASE(S2L_cb_Wde_pp); S7_SLOFF_CASE(S2L_cb_Wde_pm);
    S7_SLOFF_CASE(S2L_cb_Wgo); S7_SLOFF_CASE(S2L_cb_Wuo); S7_SLOFF_CASE(S2L_cb_co); S7_SLOFF_CASE(S2L_cb_Wdo_mp); S7_SLOFF_CASE(S2L_cb_Wdo_mm);
    S7_SLOFF_CASE(S2L_oo_W1); S7_SLOFF_CASE(S2L_oo_W2); S7_SLOFF_CASE(S2L_oo_Wpp); S7_SLOFF_CASE(S2L_oo_Wpm); S7_SLOFF_CASE(S2L_ls2);
    S7_SLOFF_CASE(S2L_cb_kap_e); S7_SLOFF_CASE(S2L_cb_kap_o);
    default: return 0;
  }
#undef S7_SLOFF_CASE
}

__host__ __device__ __forceinline__ constexpr int StageParamOffsetHD(int stage, Stage2LocalId loc) {
  return kS7Stage0BaseOffset + stage * kS7StageParamStride + StageLocalOffsetHD(loc);
}

__host__ __device__ __forceinline__ constexpr int AuxOffsetHD(AuxParamId id) {
#define S7_AOFF_CASE(X) case X: return AuxOffC<X>::value
  switch (id) {
    S7_AOFF_CASE(AUX_pol_w1); S7_AOFF_CASE(AUX_pol_b1);
    S7_AOFF_CASE(AUX_pol_w2); S7_AOFF_CASE(AUX_pol_b2);
    S7_AOFF_CASE(AUX_val_w1); S7_AOFF_CASE(AUX_val_b1);
    S7_AOFF_CASE(AUX_val_w2); S7_AOFF_CASE(AUX_val_b2);
    default: return 0;
  }
#undef S7_AOFF_CASE
}

__host__ __device__ __forceinline__ float* ParamPtr(float* base, ParamId id) {
  return base + ParamOffsetHD(id);
}
__host__ __device__ __forceinline__ const float* ParamPtr(const float* base, ParamId id) {
  return base + ParamOffsetHD(id);
}
__host__ __device__ __forceinline__ float* StageParamPtr(float* base, int stage, Stage2LocalId loc) {
  return base + StageParamOffsetHD(stage, loc);
}
__host__ __device__ __forceinline__ const float* StageParamPtr(const float* base, int stage, Stage2LocalId loc) {
  return base + StageParamOffsetHD(stage, loc);
}
__host__ __device__ __forceinline__ float* AuxParamPtr(float* base, AuxParamId id) {
  return base + AuxOffsetHD(id);
}
__host__ __device__ __forceinline__ const float* AuxParamPtr(const float* base, AuxParamId id) {
  return base + AuxOffsetHD(id);
}

// =============================================================================
// Public High-Level Strip-7 Dual-Stage Trainer Class
// =============================================================================
class S7CudaTrainer {
 public:
  explicit S7CudaTrainer(int max_batch = 1024, const S7HyperCfg& hcfg = S7HyperCfg{});
  ~S7CudaTrainer();

  S7CudaTrainer(const S7CudaTrainer&) = delete;
  S7CudaTrainer& operator=(const S7CudaTrainer&) = delete;

  int MaxBatch() const;
  const S7HyperCfg& Config() const;
  S7TrainerImpl* Impl();

  void UploadParams(const float* h_params);
  void DownloadParams(float* h_params) const;
  void UploadEmaParams(const float* h_ema);
  void DownloadEmaParams(float* h_ema) const;
  bool HasEma() const;
  void SwapParamsWithEma();

  void UploadAuxParams(const float* h_aux);
  void DownloadAuxParams(float* h_aux) const;
  void DownloadGrads(float* h_grads) const;
  void DownloadAuxGrads(float* h_aux_grads) const;

  void ResetOptimizer();
  void ZeroGrads();

  // Quantize d_params -> d_qparams on GPU (38/38 NF4 + INT8 + FP16-Readout STE QAT)
  void QuantizeParams(bool qat_all, bool qat_nf4);

  // Full Forward Evaluation (supports 11x11 & 9x9, cold or warm ExactXAXB, explicit kc_a & kc_b)
  // Note: h_X_init / h_X_out use ExactXAXB [B, 224, N] layout = [X_A(112,N), X_B(112,N)] per board!
  void ForwardEval(int R, int C, int B, const uint8_t* h_ct, int kp, int kc_a, int kc_b,
                   bool use_bf16, bool qat_all, bool qat_nf4,
                   float* h_logits, float* h_val, float* h_mar,
                   const float* h_S_init = nullptr, const float* h_X_init = nullptr,
                   float* h_S_out = nullptr, float* h_X_out = nullptr);

  // Device-resident fast eval
  void ForwardEvalDevice(int R, int C, int B, const uint8_t* d_ct, int kp, int kc_a, int kc_b,
                         bool use_bf16, bool qat_all, bool qat_nf4,
                         float* h_logits, float* h_val, float* h_mar);

  // Warm-start evaluation (depth-h chained stone removal rollout)
  void ForwardWarmEvalDevice(int R, int C, int B, const uint8_t* d_ct, int hops,
                             int kw_p, int kw_2a, int kw_2b, uint64_t seed,
                             bool qat_all, bool qat_nf4,
                             float* h_logits, float* h_val, float* h_mar, uint8_t* h_ok);

  // Exact Cold Forward + Loss (incl. symmetric 0.5*Cfp_A + 0.5*Cfp_B & optional spectral contraction hinge) + Backward
  void ForwardBackwardCold(int B, const uint8_t* d_ct, const uint16_t* d_pol_f16,
                           const float* d_val_t, const float* d_vraw_t,
                           const float* d_mar_t, const float* d_sw,
                           int kp, int kc_a, int kc_b, float loss_scale,
                           bool use_bf16, bool qat_all, bool qat_nf4,
                           float lam_mar, float lam_vbce, float lam_leg,
                           float lam_fp, float lam_cfp, float lam_aux,
                           float att_drop, float val_drop, uint64_t rng_seed,
                           int nw_cache_for_warm, ColdLossBreakdown* out_loss = nullptr,
                           float cfp_target = 0.0f, float lam_rho = 0.0f);

  // Exact Multi-Hop Dual-Stage Warm Rollout Forward + Loss + Backward (fork adjoint + d_sw weighting!)
  float ForwardBackwardWarm(int nw, const uint8_t* d_ct, const uint16_t* d_pol_f16,
                            const float* d_val_t, const float* d_vraw_t,
                            const float* d_mar_t, const float* d_sw,
                            int hops, int kw_p, int kw_2a, int kw_2b, int grad_hops,
                            float loss_scale, bool use_bf16, bool qat_all, bool qat_nf4,
                            float lam_mar, float lam_vbce, float w_warm, float w_cons,
                            float val_drop, uint64_t rng_seed);

  // Clean Probe Entry Point for test_s7_gradcheck.cu (144/144 model + 8/8 aux FD!)
  double ForwardBackwardProbe(int R, int C, int B, const uint8_t* h_ct,
                              int kp, int kc_a, int kc_b,
                              const float* h_w_lg, const float* h_w_v, const float* h_w_m,
                              bool use_bf16, bool qat_all, bool qat_nf4,
                              float lam_fp, float lam_cfp, float lam_aux);

  // Clean Multi-Hop Dual-Stage Warm Rollout Probe for test_s7_gradcheck.cu!
  double ForwardBackwardWarmProbe(int R, int C, int B, const uint8_t* h_boards_seq,
                                  int n_boards, int kw_p, int kw_2a, int kw_2b, int grad_hops,
                                  const float* h_w_lg, const float* h_w_v, const float* h_w_m,
                                  bool use_bf16,
                                  const float* h_S_init = nullptr,
                                  const float* h_X_init = nullptr);

  // Clean Fixed-Direction Spectral Contraction Hinge Probe for test_s7_gradcheck.cu!
  double ForwardBackwardRhoProbe(int R, int C, int B, int stage,
                                 const float* h_X_cold, const float* h_u,
                                 const float* h_v_fixed, const float* h_sw,
                                 float cfp_target, float weight,
                                 float* out_rho_max = nullptr);

  // Global grad-norm clipping + 60-mat Pure CUDA Muon (NS5) + Fused AdamW + EMA!
  float ClipAndStep(float max_norm, float lr_muon, float lr_adam, float wd,
                    float lr_scale, float ema_decay, bool update_ema, bool step_aux);

  // Measure PDE opposite-edge reach + Cayley bounce + BOTH Stage-2A & Stage-2B spectral radii
  void MeasureDiagnostics(int R, int C, const uint8_t* d_ct_128,
                          float& out_xi_k24, float& out_xi_k64,
                          float& out_r10_r0_k24, float& out_p2_d1, float& out_p2_d2,
                          float& out_rho_mean, float& out_rho_max, float& out_rel_fp,
                          StageRhoStats* out_s2a = nullptr, StageRhoStats* out_s2b = nullptr);

  void Sync();

 private:
  std::unique_ptr<S7TrainerImpl> impl_;
};

// =============================================================================
// Internal Cross-TU Kernel Dispatch Declarations
// =============================================================================
void InitBoardGeo(DevBoardGeo& g, int R, int C);
void FreeBoardGeo(DevBoardGeo& g);

// Stage-1 PDE + Stem + AuxPdeHead (s7_train_pde.cu)
void PdeDerivedFwd(S7TrainerImpl& s, const DevBoardGeo& geo, const float* qp);
void PdeDerivedBwd(S7TrainerImpl& s, const DevBoardGeo& geo, const float* qp, float* grads);
void PdeRelaxFwd(S7TrainerImpl& s, const DevBoardGeo& geo, int B,
                 const uint8_t* d_ct, const float* d_Q_init, int kp,
                 float* d_Q_hist_out, float* d_Bf_q_final_out);
void PdeFieldOnlyFwd(S7TrainerImpl& s, const DevBoardGeo& geo, int B,
                     const uint8_t* d_ct, const float* d_Q_in, float* d_Bf_q_out);
void PdeRelaxBwd(S7TrainerImpl& s, const DevBoardGeo& geo, int B,
                 const uint8_t* d_ct, const float* qp, int kp,
                 const float* d_Q_hist, const float* d_dQ_final, const float* d_dBf_q_final,
                 float* d_dQ_init_out, float* grads);
void PdeTorqueLossFwdBwd(S7TrainerImpl& s, int B, int N,
                         const float* d_Q_final, const float* d_Bf_q_final,
                         float weight, float* d_dQ_final, float* d_dBf_q_final,
                         float* d_tq_scalar_out);
void StemFwd(S7TrainerImpl& s, const DevBoardGeo& geo, int B,
             const uint8_t* d_ct, const float* qp,
             const float* d_Q, const float* d_Bf_q, float* d_u_out);
void StemBwd(S7TrainerImpl& s, const DevBoardGeo& geo, int B,
             const uint8_t* d_ct, const float* qp,
             const float* d_Q, const float* d_Bf_q, const float* d_du,
             float* d_dQ_accum, float* d_dBf_q_accum, float* grads);
void AuxPdeHeadFwd(S7TrainerImpl& s, int B, int N, const float* d_Q, const float* d_Bf_q);
void AuxPdeHeadBwd(S7TrainerImpl& s, int B, int N, const float* d_Q, const float* d_Bf_q,
                   const float* d_d_lg_a, const float* d_d_val_a,
                   const float* d_d_mar_a, const float* d_d_sv_a,
                   float* d_dQ_accum, float* d_dBf_q_accum);
void ConvertSpinToQDevice(int B, int N, const float* d_S_spin, float* d_Q_out, cudaStream_t stream);
void ConvertQToSpinDevice(int B, int N, const float* d_Q_in, float* d_S_spin_out, cudaStream_t stream);
void TransposeChFirstToLast(int B, int C, int N, const float* d_in, float* d_out, cudaStream_t stream);
void TransposeChLastToFirst(int B, int C, int N, const float* d_in, float* d_out, cudaStream_t stream);

// Stage-2 Dual-Stage Catcher (stage=0 -> 2A, stage=1 -> 2B) + Readout + Losses (s7_train_catcher.cu)
void Gemm2D(S7TrainerImpl& s, bool transA, bool transB, int M, int N, int K,
            float alpha, const float* A, int lda, const float* B, int ldb,
            float beta, float* C, int ldc, bool use_bf16);
void Gemm2DBf16(S7TrainerImpl& s, bool transA, bool transB, int M, int N, int K,
                float alpha, const __nv_bfloat16* A, int lda,
                const __nv_bfloat16* B, int ldb,
                float beta, void* C, int ldc, bool out_is_bf16);
void PrepareCatcherWeights(S7TrainerImpl& s, const DevBoardGeo& geo, const float* qp, int stage);
void CatcherRelaxFwd(S7TrainerImpl& s, const DevBoardGeo& geo, int B, const float* qp, int stage,
                     const float* d_X_init, const float* d_u, const float* d_att_mask,
                     int kc, bool use_bf16, float* d_X_hist_out);
void CatcherRelaxBwd(S7TrainerImpl& s, const DevBoardGeo& geo, int B, const float* qp, int stage,
                     const float* d_X_hist, const float* d_u, const float* d_att_mask,
                     int kc, bool use_bf16, const float* d_dX_final,
                     float* d_dX_init_out, float* d_du_accum, float* grads);
void CatcherCfpFwdBwd(S7TrainerImpl& s, const DevBoardGeo& geo, int B, const float* qp, int stage,
                      const float* d_X_cold, const float* d_u, const float* d_sw,
                      float weight, bool use_bf16,
                      float* d_dX_cur_accum, float* d_du_accum, float* grads,
                      float* d_cfp_scalar_out, float* d_X_next_out = nullptr);
void CatcherRhoHingeFwdBwd(S7TrainerImpl& s, const DevBoardGeo& geo, int B_rho, const float* qp, int stage,
                           const float* d_X_cold, const float* d_X_prev, const float* d_u,
                           const float* d_sw, float weight, float target, uint64_t rng_seed,
                           int power_iters, const float* d_v_fixed, float* grads,
                           float* d_rho_loss_out, float* d_rho_max_out,
                           double* h_fp64_loss_out = nullptr);
void ReadoutFwd(S7TrainerImpl& s, int B, int N, const uint8_t* d_ct, const float* qp,
                const float* d_X, float val_drop, uint64_t rng_seed,
                float* d_lg_out, float* d_val_out, float* d_mar_out,
                float* d_sv_out, float* d_sm_out);
void ReadoutBwd(S7TrainerImpl& s, int B, int N, const uint8_t* d_ct, const float* qp,
                const float* d_X, const float* d_d_lg, const float* d_d_val,
                const float* d_d_mar, const float* d_d_sv_extra,
                float* d_dX_out, float* grads);
void ComputeMainLossesFwdBwd(S7TrainerImpl& s, int B, int N,
                             const uint8_t* d_ct, const uint16_t* d_pol_f16,
                             const float* d_val_t, const float* d_vraw_t,
                             const float* d_mar_t, const float* d_sw,
                             const float* d_lg, const float* d_val,
                             const float* d_mar, const float* d_sv,
                             float loss_scale, float lam_mar, float lam_vbce, float lam_leg,
                             float* d_d_lg, float* d_d_val, float* d_d_mar, float* d_d_sv,
                             float* d_loss_acc);
void ComputeAuxLossesFwdBwd(S7TrainerImpl& s, int B, int N,
                            const uint16_t* d_pol_f16, const float* d_val_t,
                            const float* d_vraw_t, const float* d_mar_t, const float* d_sw,
                            float weight, float lam_mar, float lam_vbce,
                            float* d_d_lg_a, float* d_d_val_a,
                            float* d_d_mar_a, float* d_d_sv_a, float* d_aux_kl_acc);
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
                             float* d_dQ_w, float* d_dXA_w, float* d_dX_w, float* d_loss_out);
void GenerateWarmBoardsDevice(int B, int N, const uint8_t* d_ct, int hops,
                              uint64_t seed, uint8_t* d_boards_out, uint8_t* d_ok_out,
                              cudaStream_t stream);

// Pure CUDA Quantization + 60-mat Muon + AdamW + EMA (s7_train_optim.cu)
void QuantizeAllParamsDevice(S7TrainerImpl& s, bool qat_all, bool qat_nf4);
float ClipGradNormAndOptimizerStep(S7TrainerImpl& s, float max_norm,
                                   float lr_muon, float lr_adam, float wd,
                                   float lr_scale, float ema_decay,
                                   bool update_ema, bool step_aux);

}  // namespace s7train
