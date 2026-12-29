// =============================================================================
// pdec_s7_fused.cu -- 100%-Fused Single-CTA-per-Board sm_89 FP32-ODE +
//                     Dual-Stage FP16 Tensor-Core (mma.sync.aligned.m16n8k16)
//                     Kernel for Strip-7 Dual-Stage Championship Architecture
//                     (`S7_dual_stage_128k`: 127,390 B = 124.40 KiB <= 128,000 B,
//                      175,841 params, 144 tensors, 38/38 QLoRA_NF4 g=32).
//
// Microarchitecture Highlights (RTX 4090 sm_89, 512 threads = 16 warps/CTA):
//   - SMEM Footprint: 99,184 B (96.86 KiB) <= 101,376 B (99.0 KiB) dynamic SMEM!
//     (Stage 2A & Stage 2B reuse the EXACT same X_s/u_s/scr buffers -> 0 B extra SMEM!)
//   - Constant Cache: ~53.6 KiB <= 64.0 KiB (independent TU cmem[3] bank holds
//     Stage-1 PDE + BOTH Stage-2A & Stage-2B stencils/coeffs/Huber + Readout!)
//   - L2-Hot DevWeights: ~704 KiB = 0.95% of RTX 4090 72 MiB L2 cache!
//   - Raw sm_89 Inline PTX:
//       * mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 Tensor Cores
//       * rsqrt.approx.f32 (MUFU.RSQ) for RMSNorm & Pseudo-Huber -grad Phi_4^Huber
//       * tanh.approx.f32 & ex2.approx.ftz.f32 (MUFU.TANH / MUFU.EX2)
//   - Warp-Aligned SE (se_r=32, se_pm_r=16) & Readout (pr=32) -> 100% warp fill!
//   - ExactXAXB Coupled Fixed-Point Cascade:
//       * Cold: X_A = 2A(init=u_stem, anchor=u_stem, kc_a) -> X_B = 2B(init=X_A, anchor=X_A, kc_b)
//       * Warm: X_A = 2A(init=X_A_parent, anchor=u_stem, kc_a) -> X_B = 2B(init=X_B_parent, anchor=X_A, kc_b)
//       * Pool/Flat state layout: [S(36*N), X_A(112*N), X_B(112*N)] (map_opp applied independently to X_A & X_B!)
// =============================================================================
#include "pdec_s7_fused.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

#include "pdec_v6_irrep_pack.h"
#include "s7_param_spec.h"

namespace pdec4gpu {

bool IsStrip7DualStageBin(const std::string& model_path) {
  std::ifstream f(model_path, std::ios::binary);
  if (!f) return false;
  char magic[8] = {};
  uint32_t ver = 0, ncfg = 0;
  f.read(magic, 8);
  f.read(reinterpret_cast<char*>(&ver), 4);
  f.read(reinterpret_cast<char*>(&ncfg), 4);
  if (!f || std::memcmp(magic, "PDEC1\0\0\0", 8) != 0 || ver != 4 || ncfg < 55) return false;
  std::vector<int32_t> iv(ncfg);
  f.read(reinterpret_cast<char*>(iv.data()), size_t(ncfg) * 4);
  if (!f) return false;
  return (iv[0] == s7train::kS7Hs && iv[4] == s7train::kS7Deh && iv[5] == s7train::kS7Doh &&
          iv[6] == s7train::kS7Me && iv[7] == s7train::kS7Mo && iv[8] == s7train::kS7Moo &&
          iv[10] == s7train::kS7SeR && iv[17] == s7train::kS7Pr && iv[37] == s7train::P_COUNT &&
          iv[42] == s7train::kS7SePmR && (iv[46] & (1 << 4)) != 0 && iv[50] == s7train::kS7NumStages);
}

namespace {

constexpr int kHs = s7train::kS7Hs;          // 12
constexpr int kP = s7train::kS7P;            // 6
constexpr int kD = s7train::kS7D;            // 36
constexpr int kMon = s7train::kS7Mon;        // 48

constexpr int kDeh = s7train::kS7Deh;        // 40
constexpr int kDoh = s7train::kS7Doh;        // 16
constexpr int kDe = s7train::kS7De;          // 80
constexpr int kDo = s7train::kS7Do;          // 32
constexpr int kDtot = s7train::kS7Dtot;      // 112

constexpr int kMe = s7train::kS7Me;          // 160
constexpr int kMo = s7train::kS7Mo;          // 48
constexpr int kMoo = s7train::kS7Moo;        // 32
constexpr int kSeR = s7train::kS7SeR;        // 32 (warp-aligned!)
constexpr int kSePmR = s7train::kS7SePmR;    // 16 (half-warp aligned!)
constexpr int kCpp = s7train::kS7Cpp;        // 152
constexpr int kHp = s7train::kS7Hp;          // 2
constexpr int kDh = s7train::kS7Dh;          // 4
constexpr int kDve = s7train::kS7Dve;        // 16
constexpr int kPr = s7train::kS7Pr;          // 32 (warp-aligned!)
constexpr int kZ = s7train::kS7Z;            // 195
constexpr int kZval = s7train::kS7Zval;      // 160
constexpr int kFpp = s7train::kS7Fpp;        // 39
constexpr int kFpm = s7train::kS7Fpm;        // 38
constexpr int kFmp = s7train::kS7Fmp;        // 37
constexpr int kFmm = s7train::kS7Fmm;        // 37

constexpr float kInvSqrt2 = 0.70710678118654752440f;
constexpr float kLog2E = 1.44269504088896340736f;

#define CUDA_CHECK_S7(expr)                                                            \
  do {                                                                                 \
    cudaError_t err__ = (expr);                                                        \
    if (err__ != cudaSuccess) {                                                        \
      throw std::runtime_error(std::string("CUDA error at ") + __FILE__ + ":" +        \
                               std::to_string(__LINE__) + ": " +                       \
                               cudaGetErrorString(err__));                             \
    }                                                                                  \
  } while (0)

__device__ __forceinline__ float FastTanh(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(HEXODE_PTX_PORTABLE_FALLBACK)
  float y;
  asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
#else
  return tanhf(x);
#endif
}

__device__ __forceinline__ float FastExp2(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(HEXODE_PTX_PORTABLE_FALLBACK)
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
#else
  return exp2f(x);
#endif
}

__device__ __forceinline__ float FastRsqrt(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(HEXODE_PTX_PORTABLE_FALLBACK)
  float y;
  asm("rsqrt.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
#else
  return rsqrtf(x);
#endif
}

__device__ __forceinline__ float4 LdF4(const float* p) {
  return *reinterpret_cast<const float4*>(p);
}

__device__ __forceinline__ void StF4(float* p, float4 v) {
  *reinterpret_cast<float4*>(p) = v;
}

__device__ __forceinline__ void Fma4(float4& acc, float w, float4 x) {
  acc.x = fmaf(w, x.x, acc.x);
  acc.y = fmaf(w, x.y, acc.y);
  acc.z = fmaf(w, x.z, acc.z);
  acc.w = fmaf(w, x.w, acc.w);
}

__device__ __forceinline__ float4 MakeF4(float v) { return make_float4(v, v, v, v); }

__device__ __forceinline__ uint32_t PackH2(float lo, float hi) {
  const __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t PackH2Clamp(float lo, float hi) {
  const float a = fminf(fmaxf(lo, -65000.0f), 65000.0f);
  const float b = fminf(fmaxf(hi, -65000.0f), 65000.0f);
  return PackH2(a, b);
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

// Inline PTX sm_89 FP16 Tensor-Core MMA: D[16,8] = A[16,16] @ B[8,16]^T + C[16,8]
__device__ __forceinline__ void PtxMmaM16N8K16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, "
      "{%8, %9}, "
      "{%10, %11, %12, %13};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

// Zero-overhead 0-way bank-conflict swizzles (32/32 banks!)
__device__ __forceinline__ int SwizH2(int row, int col_h2) { return col_h2 ^ (row & 4); }
__device__ __forceinline__ int SwizH(int row, int col) { return col ^ ((row & 4) << 1); }
__device__ __forceinline__ int SwizVH2(int d, int j_h2) { return j_h2 ^ ((d & 7) << 2); }
__device__ __forceinline__ int SwizVH(int d, int j) { return j ^ ((d & 7) << 3); }

template <typename T>
__device__ __forceinline__ float LoadElem(const T* p);
template <>
__device__ __forceinline__ float LoadElem<float>(const float* p) { return __ldg(p); }
template <>
__device__ __forceinline__ float LoadElem<__half>(const __half* p) { return __half2float(__ldg(p)); }

template <typename T>
__device__ __forceinline__ void StoreElem(T* p, float v);
template <>
__device__ __forceinline__ void StoreElem<float>(float* p, float v) { *p = v; }
template <>
__device__ __forceinline__ void StoreElem<__half>(__half* p, float v) { *p = __float2half_rn(v); }

// =============================================================================
// Constant Memory (~52.4 KiB <= 64 KiB hardware constant cache on sm_89!)
// =============================================================================
struct ConstStage2S7 {
  float dw_all[kDtot][5];
  float dr_mp_all[kDtot][3];
  float dr_mm_all[kDtot][3];
  float cat_alpha[kDtot];
  float cat_g1[kDtot];
  float cat_g2[kDtot];
  float cat_g3[kDe];
  float ls1[kDtot];
  float ls2[kDtot];
  float ls3[kDe];
  float cb_ce[kMe][2];
  float cb_co[kMo][2];
  float cb_mke4[kMe];
  float cb_mko4[kMo];
  float cb_ake[kMe];
  float cb_ako[kMo];
};

struct ConstWeightsS7 {
  // Stage-1 PDE Irrep Core (~28.5 KiB)
  float4 W_ir[kV6WirRows];
  float Ast_q_ee[3][12][12];
  float Ast_q_oo[3][24][24];
  float hvec_q[kD];
  float on_Wpp[kMon][kP];
  float on_Wpm[kMon][kP];
  float on_Wmp[kMon][2 * kP];
  float on_Wmm[kMon][2 * kP];
  float on_bocc[kMon];
  float on_bemp[kMon];
  float on_bsgn[kMon];
  float on_al4[kMon];
  float wa[kHs];
  float ga[kHs];

  // BOTH Untied Stage-2 Catcher Stages (2 x 11,136 B = 22,272 B = 21.75 KiB!)
  ConstStage2S7 stg[2];

  // Readout (~2.01 KiB)
  float gf[kDtot];
  float h_wv[kZval];
  float h_wm[kZval];
  float p_w[kDe];
  float h_bv;
  float h_bm;
  float p_b;
};

static_assert(sizeof(ConstWeightsS7) <= 65536, "ConstWeightsS7 must fit inside 64 KiB cmem[3]!");

__constant__ ConstWeightsS7 c_ws7;

__device__ __constant__ IrrepWarpSpanV6 c_irs7[16] = {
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

// =============================================================================
// Device L1/L2-Hot Read-Only Weights (~704 KiB = 0.95% of 72 MiB L2!)
// =============================================================================
struct alignas(16) DevStage2S7 {
  float bias_lut[2][kHp][21][21];  // pre-scaled by kLog2E

  // Local PW (drop_fl=1, pw_diag pre-folded!) pre-permuted into [0..111] order
  __half pw_pp_h[kDeh][kDtot];
  __half pw_pm_h[kDeh][kDtot];
  __half pw_mp_h[kDoh][kDtot];
  __half pw_mm_h[kDoh][kDtot];

  // Even-Only Yukawa Attention (dh=4, dve=16, dvo=0; cat_g3 & q_scale pre-folded!)
  __half att_qkv_e_h[kHp][24][kDe];
  __half att_Woe_pp_h[kDeh][32];
  __half att_Woe_pm_h[kDeh][32];

  // Un-saturated Warp-Aligned GlobalPool-SE (se_r=32, se_pm_r=16, FP32)
  float se_W1pp[kSeR][kCpp];
  float se_W2pp[kCpp][kSeR];
  float se_bpp[kCpp];
  float se_W1pm[kSePmR][kDeh];
  float se_W2pm[kDeh][kSePmR];

  // Full Cubic Router (c_1 + c_2) + Exact Variational Pseudo-Huber -grad Phi_4 + O*O
  __half cb_Wge_h[kMe][kDe];
  __half cb_Wue_h[kMe][kDe];
  __half cb_Wde_pp_h[kDeh][kMe];
  __half cb_Wde_pm_h[kDeh][kMe];
  __half phi4_Wue_pp_h[kDeh][kMe];
  __half phi4_Wue_pm_h[kDeh][kMe];
  __half phi4_Wge_pp_h[kDeh][kMe];
  __half phi4_Wge_pm_h[kDeh][kMe];

  __half cb_Wgo_h[kMo][kDe];
  __half cb_Wuo_h[kMo][kDo];
  __half cb_Wdo_mp_h[kDoh][kMo];
  __half cb_Wdo_mm_h[kDoh][kMo];
  __half phi4_Wgo_pp_h[kDeh][kMo];
  __half phi4_Wgo_pm_h[kDeh][kMo];
  __half phi4_Wuo_mp_h[kDoh][kMo];
  __half phi4_Wuo_mm_h[kDoh][kMo];

  __half oo_W1_h[kMoo][kDo];
  __half oo_W2_h[kMoo][kDo];
  __half oo_Wpp_h[kDeh][kMoo];
  __half oo_Wpm_h[kDeh][kMoo];
};

struct alignas(16) DevWeightsS7 {
  uint8_t nb11[12][128];
  uint8_t nb9[12][128];

  float Bb11_q[kD][128];
  float Bb9_q[kD][128];

  // Stem (FP32, executed once per board)
  float st_Wpp[kDeh][kFpp];
  float st_bpp[kDeh];
  float st_Wpm[kDeh][kFpm];
  float st_Wmp[kDoh][kFmp];
  float st_Wmm[kDoh][kFmm];

  // Untied Dual-Stage Catchers (2A = stg[0], 2B = stg[1])
  DevStage2S7 stg[2];

  // Upgraded Readout rank-32 policy conditioning (FP32)
  float p_U[kPr][kDe];
  float p_V[kPr][kZ];
};

// =============================================================================
// Shared Memory Layout (99,184 B = 96.86 KiB <= 101,376 B on RTX 4090 sm_89!)
// =============================================================================
template <int kS>
struct SmemLayoutS7 {
  static constexpr int kNs = 128;

  // Persistent metadata: 4,976 B (exact 16B aligned)
  uint8_t ct_s[128];         //   128 B
  float inv_rms[128];        //   512 B
  float rms_part[4][128];    // 2,048 B
  float ctx_pp[160];         //   640 B (C_pp = 152)
  float ctx_pm[48];          //   192 B (De_h = 40)
  float se_h[32];            //   128 B (se_r = 32!)
  float se_h_pm[16];         //    64 B (se_pm_r = 16!)
  float se_s[kDtot];         //   448 B (112)
  float se_b[kDe];           //   320 B (80)
  float p_eff[kDe];          //   320 B (80)
  float vz_s[32];            //   128 B (pr = 32!)
  // Uniform per-CTA task pointers & counters in SMEM (t_kc packs kc_a | (kc_b << 8)!)
  const float* t_init_S;     //     8 B
  const void*  t_init_X;     //     8 B
  float*       t_out_S;      //     8 B
  void*        t_out_X;      //     8 B
  int          t_kp;         //     4 B
  int          t_kc;         //     4 B (low 8 bits: kc_a, next 8 bits: kc_b)
  int          t_is_warm;    //     4 B
  int          t_map_opp;    //     4 B

  union PhaseMem {
    // Phase 1: 100% FP32 Q_s-only PDE (86,016 B = 84.0 KiB)
    struct PdeMem {
      float Q_s[kD][kNs];       // 18,432 B
      float Bf_q[kD][kNs];      // 18,432 B
      union Ws {
        float st_buf[96][kNs];  // 49,152 B
        float stem_f[78][kNs];  // 39,936 B
      } ws;
    } pde;

    // Phase 2: FP16 Tensor-Core Dual-Stage Catcher (94,208 B = 92.0 KiB, SHARED by 2A & 2B!)
    struct CatMem {
      __half X_s[kNs][kDtot];   // 28,672 B (swizzled!)
      __half u_s[kNs][kDtot];   // 28,672 B (swizzled! holds u_stem in 2A, X_A in 2B!)
      union ScrMem {
        struct LocalScr {
          __half s_v[4][kNs][16];  // 16,384 B (swizzled!)
        } loc;
        struct AttScr {
          __half Q_s[4][kNs][4];   //  4,096 B
          __half K_s[4][kNs][4];   //  4,096 B
          __half V_s[4][16][kNs];  // 16,384 B (Ve[0..15], SwizVH!)
        } att;                     // 24,576 B
        struct AttOutScr {
          __half O_e[2][kNs][48];  // 24,576 B
        } att_o;
        struct MlpScr {
          __half X_se[kNs][kDtot]; // 28,672 B (swizzled!)
          float merge[kNs][16];    //  8,192 B (FP32 branch a +/- b merge!)
        } mlp;                     // 36,864 B
        struct ReadoutScr {
          float z_s[208];          //    832 B
          float pol_p[kNs];        //    512 B
        } ro;
      } scr;
    } cat;
  } u;
};

static_assert(sizeof(SmemLayoutS7<11>) == 99184, "SmemLayoutS7 must fit cleanly inside 99 KiB (<= 101,376 B)!");

// =============================================================================
// Device Helper: Exact C2 x sigma 3-Pass Orbit-Factorized PDE Field (Hs=12, D=36)
// =============================================================================
template <int kS>
__device__ __forceinline__ void DevicePdeFieldIrrepS7(
    const DevWeightsS7* __restrict__ w,
    SmemLayoutS7<kS>& sm,
    int wid, int lane, int gid, int cell, bool active) {
  const uint8_t (*nb_tbl)[128] = (kS == 11) ? w->nb11 : w->nb9;
  const float (*Bb_q_tbl)[128] = (kS == 11) ? w->Bb11_q : w->Bb9_q;
  const int j0 = lane * 4;

  // 1) Bf_q = Bb_q + hs * hvec_q + Ast_q[t] @ Q_s
  if (active) {
    const uint8_t t = sm.ct_s[cell];
    const float hs = (t == 0) ? 1.0f : (t == 1 ? -1.0f : 0.0f);
    if (gid == 0) {
#pragma unroll 1
      for (int a = 0; a < 12; ++a) {
        float acc = fmaf(hs, c_ws7.hvec_q[a], __ldg(&Bb_q_tbl[a][cell]));
#pragma unroll
        for (int b = 0; b < 12; ++b) acc = fmaf(c_ws7.Ast_q_ee[t][a][b], sm.u.pde.Q_s[b][cell], acc);
        sm.u.pde.Bf_q[a][cell] = acc;
      }
    } else {
      const int a_beg = (gid - 1) * 8;
#pragma unroll 1
      for (int da = 0; da < 8; ++da) {
        const int a = a_beg + da;
        float acc = fmaf(hs, c_ws7.hvec_q[12 + a], __ldg(&Bb_q_tbl[12 + a][cell]));
#pragma unroll 4
        for (int b = 0; b < 24; ++b) acc = fmaf(c_ws7.Ast_q_oo[t][a][b], sm.u.pde.Q_s[12 + b][cell], acc);
        sm.u.pde.Bf_q[12 + a][cell] = acc;
      }
    }
  } else {
    const int c_beg = gid * 9;
#pragma unroll
    for (int dc = 0; dc < 9; ++dc) sm.u.pde.Bf_q[c_beg + dc][cell] = 0.0f;
  }

  auto write_stencil = [&](int qch, int r_c0, int r_c2, int r_c3, int r_c4,
                           int r_c1, int r_c5, int r_c6, int r_c7) {
    if (!active) {
      sm.u.pde.ws.st_buf[r_c0][cell] = 0.0f; sm.u.pde.ws.st_buf[r_c2][cell] = 0.0f;
      sm.u.pde.ws.st_buf[r_c3][cell] = 0.0f; sm.u.pde.ws.st_buf[r_c4][cell] = 0.0f;
      sm.u.pde.ws.st_buf[r_c1][cell] = 0.0f; sm.u.pde.ws.st_buf[r_c5][cell] = 0.0f;
      sm.u.pde.ws.st_buf[r_c6][cell] = 0.0f; sm.u.pde.ws.st_buf[r_c7][cell] = 0.0f;
      return;
    }
    const float* q = sm.u.pde.Q_s[qch];
    const float a0 = q[__ldg(&nb_tbl[0][cell])], b0 = q[__ldg(&nb_tbl[6][cell])];
    const float a1 = q[__ldg(&nb_tbl[1][cell])], b1 = q[__ldg(&nb_tbl[7][cell])];
    const float E0 = a0 + b0, O0 = a0 - b0, E1 = a1 + b1, O1 = a1 - b1;
    sm.u.pde.ws.st_buf[r_c0][cell] = E0 + E1;
    sm.u.pde.ws.st_buf[r_c1][cell] = E0 - E1;
    sm.u.pde.ws.st_buf[r_c6][cell] = O0 + O1;
    sm.u.pde.ws.st_buf[r_c2][cell] = q[__ldg(&nb_tbl[2][cell])] + q[__ldg(&nb_tbl[8][cell])];
    sm.u.pde.ws.st_buf[r_c3][cell] = q[__ldg(&nb_tbl[3][cell])] + q[__ldg(&nb_tbl[9][cell])];
    const float a4 = q[__ldg(&nb_tbl[4][cell])], b4 = q[__ldg(&nb_tbl[10][cell])];
    const float a5 = q[__ldg(&nb_tbl[5][cell])], b5 = q[__ldg(&nb_tbl[11][cell])];
    const float E4 = a4 + b4, O4 = a4 - b4, E5 = a5 + b5, O5 = a5 - b5;
    sm.u.pde.ws.st_buf[r_c4][cell] = E4 + E5;
    sm.u.pde.ws.st_buf[r_c5][cell] = E4 - E5;
    sm.u.pde.ws.st_buf[r_c7][cell] = O4 + O5;
  };

  float4 y0 = MakeF4(0.0f), y1 = MakeF4(0.0f), y2 = MakeF4(0.0f), y3 = MakeF4(0.0f);
  const IrrepWarpSpanV6 sp = c_irs7[wid];

  // 2A) Pass 0: pp[0..5] & pm[0..5]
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
#pragma unroll 2
    for (int k = 0; k < kl; ++k) {
      const float4 x4 = LdF4(&sm.u.pde.ws.st_buf[sb + k][j0]);
      const float4 w4 = c_ws7.W_ir[wb + k];
      Fma4(y0, w4.x, x4); Fma4(y1, w4.y, x4); Fma4(y2, w4.z, x4); Fma4(y3, w4.w, x4);
    }
  }
  __syncthreads();

  // 2B) Pass 1: mp[0..11]
#pragma unroll
  for (int dj = 0; dj < 3; ++dj) {
    const int k = gid * 3 + dj;
    write_stencil(12 + k, 24 + k, 36 + k, 48 + k, 60 + k, 72 + k, 84 + k, k, 12 + k);
  }
  __syncthreads();
  {
    const int sb = int(sp.st1_beg), kl = int(sp.st1_len), wb = int(sp.w1_off);
#pragma unroll 2
    for (int k = 0; k < kl; ++k) {
      const float4 x4 = LdF4(&sm.u.pde.ws.st_buf[sb + k][j0]);
      const float4 w4 = c_ws7.W_ir[wb + k];
      Fma4(y0, w4.x, x4); Fma4(y1, w4.y, x4); Fma4(y2, w4.z, x4); Fma4(y3, w4.w, x4);
    }
  }
  __syncthreads();

  // 2C) Pass 2: mm[0..11]
#pragma unroll
  for (int dj = 0; dj < 3; ++dj) {
    const int k = gid * 3 + dj;
    write_stencil(24 + k, 48 + k, 60 + k, 72 + k, 84 + k, 24 + k, 36 + k, 12 + k, k);
  }
  __syncthreads();
  {
    const int sb = int(sp.st2_beg), kl = int(sp.st2_len), wb = int(sp.w2_off);
#pragma unroll 2
    for (int k = 0; k < kl; ++k) {
      const float4 x4 = LdF4(&sm.u.pde.ws.st_buf[sb + k][j0]);
      const float4 w4 = c_ws7.W_ir[wb + k];
      Fma4(y0, w4.x, x4); Fma4(y1, w4.y, x4); Fma4(y2, w4.z, x4); Fma4(y3, w4.w, x4);
    }
    auto add4 = [&](int ch, float4 v) {
      float4 b4 = LdF4(&sm.u.pde.Bf_q[ch][j0]);
      b4.x += v.x; b4.y += v.y; b4.z += v.z; b4.w += v.w;
      StF4(&sm.u.pde.Bf_q[ch][j0], b4);
    };
    if (sp.half == 0) {
      const int c0 = int(sp.out_base);
      add4(c0 + 0, y0); add4(c0 + 1, y1); add4(c0 + 2, y2);
      if (sp.n_out == 4) add4(c0 + 3, y3);
    }
  }
  __syncthreads();
  if (sp.half == 1) {
    const int c0 = int(sp.out_base);
    auto add4 = [&](int ch, float4 v) {
      float4 b4 = LdF4(&sm.u.pde.Bf_q[ch][j0]);
      b4.x += v.x; b4.y += v.y; b4.z += v.z; b4.w += v.w;
      StF4(&sm.u.pde.Bf_q[ch][j0], b4);
    };
    add4(c0 + 0, y0); add4(c0 + 1, y1); add4(c0 + 2, y2); add4(c0 + 3, y3);
  }
  __syncthreads();

  // 3) Walsh-Hadamard V_on (M_on=48, P=6)
  float bpp[6] = {}, bpm[6] = {}, bmp[12] = {}, bmm[12] = {};
  if (active) {
    const uint8_t t = sm.ct_s[cell];
    const float sgn_f = (t == 0) ? 1.0f : (t == 1 ? -1.0f : 0.0f);
    const int r_beg = gid * 12;
#pragma unroll 1
    for (int dr = 0; dr < 12; ++dr) {
      const int r = r_beg + dr;
      int cv = cell;
      asm volatile("" : "+r"(cv));
      float v0 = (t == 2) ? c_ws7.on_bemp[r] : c_ws7.on_bocc[r];
      float v1 = sgn_f * c_ws7.on_bsgn[r];
      float v2 = 0.0f, v3 = 0.0f;
#pragma unroll
      for (int k = 0; k < kP; ++k) {
        v0 = fmaf(c_ws7.on_Wpp[r][k], sm.u.pde.Q_s[0 + k][cv], v0);
        v1 = fmaf(c_ws7.on_Wpm[r][k], sm.u.pde.Q_s[6 + k][cv], v1);
      }
#pragma unroll
      for (int k = 0; k < 2 * kP; ++k) {
        v2 = fmaf(c_ws7.on_Wmp[r][k], sm.u.pde.Q_s[12 + k][cv], v2);
        v3 = fmaf(c_ws7.on_Wmm[r][k], sm.u.pde.Q_s[24 + k][cv], v3);
      }
      const float al4 = c_ws7.on_al4[r];
      const float g0 = al4 * FastTanh(v0 + v1 + v2 + v3);
      const float g1 = al4 * FastTanh(v0 + v1 - v2 - v3);
      const float g2 = al4 * FastTanh(v0 - v1 + v2 - v3);
      const float g3 = al4 * FastTanh(v0 - v1 - v2 + v3);
      const float gpp = (g0 + g1) + (g2 + g3);
      const float gpm = (g0 + g1) - (g2 + g3);
      const float gmp = (g0 - g1) + (g2 - g3);
      const float gmm = (g0 - g1) - (g2 - g3);
#pragma unroll
      for (int k = 0; k < kP; ++k) {
        bpp[k] = fmaf(c_ws7.on_Wpp[r][k], gpp, bpp[k]);
        bpm[k] = fmaf(c_ws7.on_Wpm[r][k], gpm, bpm[k]);
      }
#pragma unroll
      for (int k = 0; k < 2 * kP; ++k) {
        bmp[k] = fmaf(c_ws7.on_Wmp[r][k], gmp, bmp[k]);
        bmm[k] = fmaf(c_ws7.on_Wmm[r][k], gmm, bmm[k]);
      }
    }
  }
#pragma unroll
  for (int turn = 0; turn < 4; ++turn) {
    if (active && gid == turn) {
#pragma unroll
      for (int k = 0; k < kP; ++k) {
        sm.u.pde.Bf_q[0 + k][cell] += bpp[k];
        sm.u.pde.Bf_q[6 + k][cell] += bpm[k];
      }
#pragma unroll
      for (int k = 0; k < 2 * kP; ++k) {
        sm.u.pde.Bf_q[12 + k][cell] += bmp[k];
        sm.u.pde.Bf_q[24 + k][cell] += bmm[k];
      }
    }
    __syncthreads();
  }
}

// =============================================================================
// Device Helper: Compute inv_rms[0..127] over swizzled FP16 X_s[128][112]
// =============================================================================
template <int kS>
__device__ __forceinline__ void DeviceComputeInvRmsS7(
    SmemLayoutS7<kS>& sm, int gid, int cell, bool active) {
  float s = 0.0f;
  if (active) {
    const int h2_beg = gid * 14;
    const uint32_t* row_u32 = reinterpret_cast<const uint32_t*>(sm.u.cat.X_s[cell]);
#pragma unroll 2
    for (int i = 0; i < 14; ++i) {
      const float2 v = UnpackH2(row_u32[SwizH2(cell, h2_beg + i)]);
      s = fmaf(v.x, v.x, fmaf(v.y, v.y, s));
    }
  }
  sm.rms_part[gid][cell] = s;
  __syncthreads();
  if (gid == 0) {
    constexpr float kInvD = 1.0f / float(kDtot);
    const float tot = sm.rms_part[0][cell] + sm.rms_part[1][cell] +
                      sm.rms_part[2][cell] + sm.rms_part[3][cell];
    sm.inv_rms[cell] = active ? FastRsqrt(fmaf(tot, kInvD, 1e-6f)) : 0.0f;
  }
  __syncthreads();
}

__device__ __forceinline__ void LoadMmaASwiz(
    const __half* base, int stride_h2, int sq0, int k0_h2, int gid_m, int tg_m,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  const uint32_t* u32 = reinterpret_cast<const uint32_t*>(base);
  const int r0 = sq0 + gid_m;
  const int r1 = r0 + 8;
  const int sw = gid_m & 4;
  const int c0 = k0_h2 + (tg_m ^ sw);
  const int c1 = k0_h2 + ((tg_m + 4) ^ sw);
  a0 = u32[r0 * stride_h2 + c0];
  a1 = u32[r1 * stride_h2 + c0];
  a2 = u32[r0 * stride_h2 + c1];
  a3 = u32[r1 * stride_h2 + c1];
}

// =============================================================================
// Device Helper: Run ONE Stage-2 Catcher Stage (stg_id in {0, 1}) for `n_ticks`
//   Shared zero-duplication code for Stage 2A & Stage 2B -> 1/2 I-cache, 0 spills!
// =============================================================================
template <int kS>
__device__ __forceinline__ void DeviceRunCatcherStageS7(
    const DevWeightsS7* __restrict__ w,
    SmemLayoutS7<kS>& sm,
    int stg_id, int n_ticks, bool tether_t0,
    int tid, int wid, int lane, int gid, int cell, bool active) {
  constexpr int kN = kS * kS;
  const int gid_m = lane >> 2;
  const int tg_m = lane & 3;
  const int mt = wid & 7;
  const int sq0 = mt * 16;
  const int ng = wid >> 3;

  const ConstStage2S7& cw = c_ws7.stg[stg_id];
  const DevStage2S7* wstg = &w->stg[stg_id];

#pragma unroll 1
  for (int tick = 0; tick < n_ticks; ++tick) {
    // 4.0) Pre-tick stem/anchor tether
    if (tether_t0 || tick > 0) {
      const int c_h2 = tid & 63;
      const int r_off = tid >> 6;
      if (c_h2 < 56) {
        const int c0 = c_h2 * 2;
        const float a0 = cw.cat_alpha[c0 + 0], a1 = cw.cat_alpha[c0 + 1];
#pragma unroll 1
        for (int r = r_off; r < kN; r += 8) {
          const int sw = SwizH2(r, c_h2);
          uint32_t* xp = reinterpret_cast<uint32_t*>(sm.u.cat.X_s[r]) + sw;
          const uint32_t* up = reinterpret_cast<const uint32_t*>(sm.u.cat.u_s[r]) + sw;
          const float2 xv = UnpackH2(*xp);
          const float2 uv = UnpackH2(*up);
          *xp = PackH2(fmaf(1.0f - a0, xv.x, a0 * uv.x),
                       fmaf(1.0f - a1, xv.y, a1 * uv.y));
        }
      }
      __syncthreads();
    }

    // -------------------------------------------------------------------------
    // 4.1) Local 2-Ring Hex DW + DR (drop_fl=1, pw_diag pre-folded!) + TC PW!
    // -------------------------------------------------------------------------
    DeviceComputeInvRmsS7<kS>(sm, gid, cell, active);
    {
      const DevStage2S7* wl = wstg;
      const uint8_t (*nb_l)[128] = (kS == 11) ? w->nb11 : w->nb9;
      asm volatile("" : "+l"(wl));
      float acc_e[5][4]{};
      float acc_o[2][4]{};

#pragma unroll 1
      for (int sl = 0; sl < 7; ++sl) {
        const int c_base = sl * 16;
#pragma unroll 1
        for (int dc = 0; dc < 4; ++dc) {
          const int loc_k = gid * 4 + dc;
          const int xch = c_base + loc_k;
          const int sw_dst = SwizH(cell, loc_k);
          if (!active) {
            const __half hz = __float2half_rn(0.0f);
            sm.u.cat.scr.loc.s_v[0][cell][sw_dst] = hz;
            sm.u.cat.scr.loc.s_v[1][cell][sw_dst] = hz;
            sm.u.cat.scr.loc.s_v[2][cell][sw_dst] = hz;
            sm.u.cat.scr.loc.s_v[3][cell][sw_dst] = hz;
            continue;
          }
          const int kind = (xch < kDeh) ? 0 : (xch < kDe ? 1 : (xch < kDe + kDoh ? 2 : 3));
          const float g = cw.cat_g1[xch];
          auto ld_nx = [&](int nb_c) -> float {
            return __half2float(sm.u.cat.X_s[nb_c][SwizH(nb_c, xch)]) * sm.inv_rms[nb_c];
          };
          int cl = cell;
          asm volatile("" : "+r"(cl));
          float ys = cw.dw_all[xch][0] * ld_nx(cl);
          float ymp = 0.0f, ymm = 0.0f;
          {
            const float vp0 = ld_nx(int(__ldg(&nb_l[0][cl]))), vm0 = ld_nx(int(__ldg(&nb_l[6][cl])));
            const float vp1 = ld_nx(int(__ldg(&nb_l[1][cl]))), vm1 = ld_nx(int(__ldg(&nb_l[7][cl])));
            const float s0 = vp0 + vm0, d0 = vp0 - vm0, s1 = vp1 + vm1, d1 = vp1 - vm1;
            ys = fmaf(cw.dw_all[xch][1], s0 + s1, ys);
            ymp = fmaf(cw.dr_mp_all[xch][0], d0 + d1, ymp);
            ymm = fmaf(cw.dr_mm_all[xch][0], d0 - d1, ymm);
          }
          {
            const float vp2 = ld_nx(int(__ldg(&nb_l[2][cl]))), vm2 = ld_nx(int(__ldg(&nb_l[8][cl])));
            const float vp3 = ld_nx(int(__ldg(&nb_l[3][cl]))), vm3 = ld_nx(int(__ldg(&nb_l[9][cl])));
            ys = fmaf(cw.dw_all[xch][2], vp2 + vm2, fmaf(cw.dw_all[xch][3], vp3 + vm3, ys));
            ymp = fmaf(cw.dr_mp_all[xch][1], vp3 - vm3, ymp);
            ymm = fmaf(cw.dr_mm_all[xch][1], vp2 - vm2, ymm);
          }
          {
            const float vp4 = ld_nx(int(__ldg(&nb_l[4][cl]))), vm4 = ld_nx(int(__ldg(&nb_l[10][cl])));
            const float vp5 = ld_nx(int(__ldg(&nb_l[5][cl]))), vm5 = ld_nx(int(__ldg(&nb_l[11][cl])));
            const float s4 = vp4 + vm4, d4 = vp4 - vm4, s5 = vp5 + vm5, d5 = vp5 - vm5;
            ys = g * fmaf(cw.dw_all[xch][4], s4 + s5, ys);
            ymp = g * fmaf(cw.dr_mp_all[xch][2], d4 - d5, ymp);
            ymm = g * fmaf(cw.dr_mm_all[xch][2], d4 + d5, ymm);
          }
          float vpp, vpm, vmp, vmm;
          if (kind == 0)      { vpp = ys;   vpm = 0.0f; vmp = ymp;  vmm = ymm;  }
          else if (kind == 1) { vpp = 0.0f; vpm = ys;   vmp = ymm;  vmm = ymp;  }
          else if (kind == 2) { vpp = ymp;  vpm = ymm;  vmp = ys;   vmm = 0.0f; }
          else                { vpp = ymm;  vpm = ymp;  vmp = 0.0f; vmm = ys;   }
          sm.u.cat.scr.loc.s_v[0][cell][sw_dst] = __float2half_rn(vpp);
          sm.u.cat.scr.loc.s_v[1][cell][sw_dst] = __float2half_rn(vpm);
          sm.u.cat.scr.loc.s_v[2][cell][sw_dst] = __float2half_rn(vmp);
          sm.u.cat.scr.loc.s_v[3][cell][sw_dst] = __float2half_rn(vmm);
        }
        __syncthreads();

        const int ng_l = threadIdx.x >> 8;
        if ((ng_l == 0) ? (sl != 3 && sl != 4) : (sl != 0 && sl != 1)) {
          const __half (*pw_e_h)[kDtot] = (ng_l == 0) ? wl->pw_pp_h : wl->pw_pm_h;
          uint32_t ae0, ae1, ae2, ae3;
          LoadMmaASwiz(&sm.u.cat.scr.loc.s_v[ng_l][0][0], 8, sq0, 0, gid_m, tg_m, ae0, ae1, ae2, ae3);
#pragma unroll
          for (int nb = 0; nb < 5; ++nb) {
            const uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(&pw_e_h[nb * 8 + gid_m][c_base + tg_m * 2]));
            const uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(&pw_e_h[nb * 8 + gid_m][c_base + tg_m * 2 + 8]));
            PtxMmaM16N8K16(acc_e[nb][0], acc_e[nb][1], acc_e[nb][2], acc_e[nb][3],
                           ae0, ae1, ae2, ae3, b0, b1,
                           acc_e[nb][0], acc_e[nb][1], acc_e[nb][2], acc_e[nb][3]);
          }
        }
        if ((ng_l == 0) ? (sl != 6) : (sl != 5)) {
          const __half (*pw_o_h)[kDtot] = (ng_l == 0) ? wl->pw_mp_h : wl->pw_mm_h;
          uint32_t ao0, ao1, ao2, ao3;
          LoadMmaASwiz(&sm.u.cat.scr.loc.s_v[2 + ng_l][0][0], 8, sq0, 0, gid_m, tg_m, ao0, ao1, ao2, ao3);
#pragma unroll
          for (int nb = 0; nb < 2; ++nb) {
            const uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(&pw_o_h[nb * 8 + gid_m][c_base + tg_m * 2]));
            const uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(&pw_o_h[nb * 8 + gid_m][c_base + tg_m * 2 + 8]));
            PtxMmaM16N8K16(acc_o[nb][0], acc_o[nb][1], acc_o[nb][2], acc_o[nb][3],
                           ao0, ao1, ao2, ao3, b0, b1,
                           acc_o[nb][0], acc_o[nb][1], acc_o[nb][2], acc_o[nb][3]);
          }
        }
        __syncthreads();
      }

      int r_lo = sq0 + gid_m, r_hi = r_lo + 8;
      int e_h2 = (ng == 0) ? 0 : 20;
      int o_h2 = (ng == 0) ? 40 : 48;
      asm volatile("" : "+r"(r_lo), "+r"(r_hi), "+r"(e_h2), "+r"(o_h2));
      auto res_add_tile = [&](int ch_h2_base, float (&acc)[4], const float* ls_tbl) {
        const int c_h2 = ch_h2_base + tg_m;
        const int c0 = c_h2 * 2;
        const float l0 = ls_tbl[c0 + 0], l1 = ls_tbl[c0 + 1];
        if (r_lo < kN) {
          uint32_t* p = reinterpret_cast<uint32_t*>(sm.u.cat.X_s[r_lo]) + SwizH2(r_lo, c_h2);
          const float2 x = UnpackH2(*p);
          *p = PackH2(fmaf(l0, acc[0], x.x), fmaf(l1, acc[1], x.y));
        }
        if (r_hi < kN) {
          uint32_t* p = reinterpret_cast<uint32_t*>(sm.u.cat.X_s[r_hi]) + SwizH2(r_hi, c_h2);
          const float2 x = UnpackH2(*p);
          *p = PackH2(fmaf(l0, acc[2], x.x), fmaf(l1, acc[3], x.y));
        }
      };
#pragma unroll
      for (int nb = 0; nb < 5; ++nb) res_add_tile(e_h2 + nb * 4, acc_e[nb], cw.ls1);
#pragma unroll
      for (int nb = 0; nb < 2; ++nb) res_add_tile(o_h2 + nb * 4, acc_o[nb], cw.ls1);
      __syncthreads();
    }

    // -------------------------------------------------------------------------
    // 4.2) Exact sigma-paired Even-Only Yukawa Attention (dh=4, dve=16, dvo=0)
    // -------------------------------------------------------------------------
    DeviceComputeInvRmsS7<kS>(sm, gid, cell, active);
    {
      const DevStage2S7* wa = wstg;
      asm volatile("" : "+l"(wa));
      const int br_qkv = ng;
      const uint32_t sgn_mask = (br_qkv == 1) ? 0x80008000u : 0u;
      const int r_lo = sq0 + gid_m, r_hi = r_lo + 8;
      const float ir_lo = (r_lo < kN) ? sm.inv_rms[r_lo] : 0.0f;
      const float ir_hi = (r_hi < kN) ? sm.inv_rms[r_hi] : 0.0f;

      float qkv_e[2][3][4]{};
#pragma unroll 1
      for (int kc_i = 0; kc_i < 5; ++kc_i) {
        const int k0 = kc_i * 16;
        uint32_t a0, a1, a2, a3;
        LoadMmaASwiz(&sm.u.cat.X_s[0][0], 56, sq0, k0 >> 1, gid_m, tg_m, a0, a1, a2, a3);
        if (kc_i == 2) { a2 ^= sgn_mask; a3 ^= sgn_mask; }
        else if (kc_i >= 3) { a0 ^= sgn_mask; a1 ^= sgn_mask; a2 ^= sgn_mask; a3 ^= sgn_mask; }
#pragma unroll
        for (int h = 0; h < kHp; ++h) {
#pragma unroll
          for (int nb = 0; nb < 3; ++nb) {
            const uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(&wa->att_qkv_e_h[h][nb * 8 + gid_m][k0 + tg_m * 2]));
            const uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(&wa->att_qkv_e_h[h][nb * 8 + gid_m][k0 + tg_m * 2 + 8]));
            PtxMmaM16N8K16(qkv_e[h][nb][0], qkv_e[h][nb][1], qkv_e[h][nb][2], qkv_e[h][nb][3],
                           a0, a1, a2, a3, b0, b1,
                           qkv_e[h][nb][0], qkv_e[h][nb][1], qkv_e[h][nb][2], qkv_e[h][nb][3]);
          }
        }
      }
#pragma unroll
      for (int h = 0; h < kHp; ++h) {
        const int head_id = br_qkv * 2 + h;
        if (tg_m < 2) {
          *reinterpret_cast<uint32_t*>(&sm.u.cat.scr.att.Q_s[head_id][r_lo][tg_m * 2]) =
              PackH2(qkv_e[h][0][0] * ir_lo, qkv_e[h][0][1] * ir_lo);
          *reinterpret_cast<uint32_t*>(&sm.u.cat.scr.att.Q_s[head_id][r_hi][tg_m * 2]) =
              PackH2(qkv_e[h][0][2] * ir_hi, qkv_e[h][0][3] * ir_hi);
        } else {
          const int k_c = (tg_m - 2) * 2;
          *reinterpret_cast<uint32_t*>(&sm.u.cat.scr.att.K_s[head_id][r_lo][k_c]) =
              PackH2(qkv_e[h][0][0] * ir_lo, qkv_e[h][0][1] * ir_lo);
          *reinterpret_cast<uint32_t*>(&sm.u.cat.scr.att.K_s[head_id][r_hi][k_c]) =
              PackH2(qkv_e[h][0][2] * ir_hi, qkv_e[h][0][3] * ir_hi);
        }
        {
          const int d0 = tg_m * 2;
          sm.u.cat.scr.att.V_s[head_id][d0 + 0][SwizVH(d0 + 0, r_lo)] = __float2half_rn(qkv_e[h][1][0] * ir_lo);
          sm.u.cat.scr.att.V_s[head_id][d0 + 1][SwizVH(d0 + 1, r_lo)] = __float2half_rn(qkv_e[h][1][1] * ir_lo);
          sm.u.cat.scr.att.V_s[head_id][d0 + 0][SwizVH(d0 + 0, r_hi)] = __float2half_rn(qkv_e[h][1][2] * ir_hi);
          sm.u.cat.scr.att.V_s[head_id][d0 + 1][SwizVH(d0 + 1, r_hi)] = __float2half_rn(qkv_e[h][1][3] * ir_hi);
        }
        {
          const int d0 = 8 + tg_m * 2;
          sm.u.cat.scr.att.V_s[head_id][d0 + 0][SwizVH(d0 + 0, r_lo)] = __float2half_rn(qkv_e[h][2][0] * ir_lo);
          sm.u.cat.scr.att.V_s[head_id][d0 + 1][SwizVH(d0 + 1, r_lo)] = __float2half_rn(qkv_e[h][2][1] * ir_lo);
          sm.u.cat.scr.att.V_s[head_id][d0 + 0][SwizVH(d0 + 0, r_hi)] = __float2half_rn(qkv_e[h][2][2] * ir_hi);
          sm.u.cat.scr.att.V_s[head_id][d0 + 1][SwizVH(d0 + 1, r_hi)] = __float2half_rn(qkv_e[h][2][3] * ir_hi);
        }
      }
      __syncthreads();

      // 16-Warp Online Tensor-Core FlashAttention-2
      const int head_id = wid >> 2;
      const int br_fa = head_id >> 1;
      const int h_fa = head_id & 1;
      const int q_grp = wid & 3;
      uint32_t s00 = 0u, s01 = 0u, s02 = 0u, s03 = 0u;
      uint32_t s10 = 0u, s11 = 0u, s12 = 0u, s13 = 0u;

#pragma unroll 1
      for (int qi = 0; qi < 2; ++qi) {
        const int q_sq0 = (q_grp * 2 + qi) * 16;
        const int q_lo = q_sq0 + gid_m;
        const int q_hi = q_lo + 8;
        const int r_ql = (q_lo < kN) ? (q_lo / kS) : 0, c_ql = (q_lo < kN) ? (q_lo % kS) : 0;
        const int r_qh = (q_hi < kN) ? (q_hi / kS) : 0, c_qh = (q_hi < kN) ? (q_hi % kS) : 0;

        const uint2 ql_u = *reinterpret_cast<const uint2*>(&sm.u.cat.scr.att.Q_s[head_id][q_lo][0]);
        const uint2 qh_u = *reinterpret_cast<const uint2*>(&sm.u.cat.scr.att.Q_s[head_id][q_hi][0]);
        const float2 ql01 = UnpackH2(ql_u.x), ql23 = UnpackH2(ql_u.y);
        const float2 qh01 = UnpackH2(qh_u.x), qh23 = UnpackH2(qh_u.y);

        float mx_lo = -1e30f, mx_hi = -1e30f;
        float zs_lo = 0.0f, zs_hi = 0.0f;
        float o0[4]{}, o1[4]{};

#pragma unroll 1
        for (int kb = 0; kb < kN; kb += 16) {
          const int j0 = kb + tg_m * 2 + 0;
          const int j1 = kb + tg_m * 2 + 1;
          const int j2 = kb + tg_m * 2 + 8;
          const int j3 = kb + tg_m * 2 + 9;

          auto score_key = [&](int j, float& sl, float& sh) {
            if (j < kN) {
              const uint2 ku = *reinterpret_cast<const uint2*>(&sm.u.cat.scr.att.K_s[head_id][j][0]);
              const float2 k01 = UnpackH2(ku.x), k23 = UnpackH2(ku.y);
              const int jr = j / kS, jc = j % kS;
              const float bl = __ldg(&wa->bias_lut[br_fa][h_fa][r_ql - jr + 10][c_ql - jc + 10]);
              const float bh = __ldg(&wa->bias_lut[br_fa][h_fa][r_qh - jr + 10][c_qh - jc + 10]);
              sl = fmaf(ql01.x, k01.x, fmaf(ql01.y, k01.y, fmaf(ql23.x, k23.x, fmaf(ql23.y, k23.y, bl))));
              sh = fmaf(qh01.x, k01.x, fmaf(qh01.y, k01.y, fmaf(qh23.x, k23.x, fmaf(qh23.y, k23.y, bh))));
            } else {
              sl = -1e30f;
              sh = -1e30f;
            }
          };

          float sl0, sh0, sl1, sh1, sl2, sh2, sl3, sh3;
          score_key(j0, sl0, sh0); score_key(j1, sl1, sh1);
          score_key(j2, sl2, sh2); score_key(j3, sl3, sh3);

          float bmx_lo = fmaxf(fmaxf(sl0, sl1), fmaxf(sl2, sl3));
          float bmx_hi = fmaxf(fmaxf(sh0, sh1), fmaxf(sh2, sh3));
          bmx_lo = fmaxf(bmx_lo, __shfl_xor_sync(0xFFFFFFFFu, bmx_lo, 1));
          bmx_lo = fmaxf(bmx_lo, __shfl_xor_sync(0xFFFFFFFFu, bmx_lo, 2));
          bmx_hi = fmaxf(bmx_hi, __shfl_xor_sync(0xFFFFFFFFu, bmx_hi, 1));
          bmx_hi = fmaxf(bmx_hi, __shfl_xor_sync(0xFFFFFFFFu, bmx_hi, 2));

          const float nmx_lo = fmaxf(mx_lo, bmx_lo);
          const float nmx_hi = fmaxf(mx_hi, bmx_hi);
          if (kb > 0) {
            const float sc_lo = FastExp2(mx_lo - nmx_lo);
            const float sc_hi = FastExp2(mx_hi - nmx_hi);
            zs_lo *= sc_lo; zs_hi *= sc_hi;
            o0[0] *= sc_lo; o0[1] *= sc_lo; o0[2] *= sc_hi; o0[3] *= sc_hi;
            o1[0] *= sc_lo; o1[1] *= sc_lo; o1[2] *= sc_hi; o1[3] *= sc_hi;
          }
          mx_lo = nmx_lo; mx_hi = nmx_hi;

          const float pl0 = (j0 < kN) ? FastExp2(sl0 - mx_lo) : 0.0f;
          const float pl1 = (j1 < kN) ? FastExp2(sl1 - mx_lo) : 0.0f;
          const float pl2 = (j2 < kN) ? FastExp2(sl2 - mx_lo) : 0.0f;
          const float pl3 = (j3 < kN) ? FastExp2(sl3 - mx_lo) : 0.0f;
          const float ph0 = (j0 < kN) ? FastExp2(sh0 - mx_hi) : 0.0f;
          const float ph1 = (j1 < kN) ? FastExp2(sh1 - mx_hi) : 0.0f;
          const float ph2 = (j2 < kN) ? FastExp2(sh2 - mx_hi) : 0.0f;
          const float ph3 = (j3 < kN) ? FastExp2(sh3 - mx_hi) : 0.0f;

          float bzs_lo = (pl0 + pl1) + (pl2 + pl3);
          float bzs_hi = (ph0 + ph1) + (ph2 + ph3);
          bzs_lo += __shfl_xor_sync(0xFFFFFFFFu, bzs_lo, 1);
          bzs_lo += __shfl_xor_sync(0xFFFFFFFFu, bzs_lo, 2);
          bzs_hi += __shfl_xor_sync(0xFFFFFFFFu, bzs_hi, 1);
          bzs_hi += __shfl_xor_sync(0xFFFFFFFFu, bzs_hi, 2);
          zs_lo += bzs_lo; zs_hi += bzs_hi;

          const uint32_t a0 = PackH2(pl0, pl1);
          const uint32_t a1 = PackH2(ph0, ph1);
          const uint32_t a2 = PackH2(pl2, pl3);
          const uint32_t a3 = PackH2(ph2, ph3);

          const int jh2_0 = SwizVH2(gid_m, (kb >> 1) + tg_m);
          const int jh2_1 = SwizVH2(gid_m, (kb >> 1) + tg_m + 4);
          auto mma_v = [&](int nb, float (&ov)[4]) {
            const uint32_t* vp = reinterpret_cast<const uint32_t*>(sm.u.cat.scr.att.V_s[head_id][nb * 8 + gid_m]);
            PtxMmaM16N8K16(ov[0], ov[1], ov[2], ov[3], a0, a1, a2, a3, vp[jh2_0], vp[jh2_1],
                           ov[0], ov[1], ov[2], ov[3]);
          };
          mma_v(0, o0); mma_v(1, o1);
        }

        const float inv_lo = (q_lo < kN) ? (1.0f / fmaxf(zs_lo, 1e-12f)) : 0.0f;
        const float inv_hi = (q_hi < kN) ? (1.0f / fmaxf(zs_hi, 1e-12f)) : 0.0f;
        const uint32_t p0 = PackH2(o0[0] * inv_lo, o0[1] * inv_lo);
        const uint32_t p1 = PackH2(o0[2] * inv_hi, o0[3] * inv_hi);
        const uint32_t p2 = PackH2(o1[0] * inv_lo, o1[1] * inv_lo);
        const uint32_t p3 = PackH2(o1[2] * inv_hi, o1[3] * inv_hi);
        if (qi == 0) { s00 = p0; s01 = p1; s02 = p2; s03 = p3; }
        else         { s10 = p0; s11 = p1; s12 = p2; s13 = p3; }
      }
      __syncthreads();

      {
        auto dump_q = [&](int qi_c, uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3) {
          const int q_sq0 = (q_grp * 2 + qi_c) * 16;
          const int q_lo = q_sq0 + gid_m, q_hi = q_lo + 8;
          uint32_t* oel = reinterpret_cast<uint32_t*>(sm.u.cat.scr.att_o.O_e[br_fa][q_lo]);
          uint32_t* oeh = reinterpret_cast<uint32_t*>(sm.u.cat.scr.att_o.O_e[br_fa][q_hi]);
          oel[SwizH2(q_lo, h_fa * 8 + tg_m)]     = p0;
          oeh[SwizH2(q_hi, h_fa * 8 + tg_m)]     = p1;
          oel[SwizH2(q_lo, h_fa * 8 + 4 + tg_m)] = p2;
          oeh[SwizH2(q_hi, h_fa * 8 + 4 + tg_m)] = p3;
        };
        dump_q(0, s00, s01, s02, s03);
        dump_q(1, s10, s11, s12, s13);
      }
      __syncthreads();

      // Even-Only Tensor-Core Output Projection (W_oe: 32->40)
      float out_e[5][4]{};
      const __half (*woe_h)[32] = (ng == 0) ? wa->att_Woe_pp_h : wa->att_Woe_pm_h;

#pragma unroll
      for (int kc_i = 0; kc_i < 2; ++kc_i) {
        const int k0 = kc_i * 16;
        uint32_t a0, a1, a2, a3, b0_a, b1_a, b2_a, b3_a;
        LoadMmaASwiz(&sm.u.cat.scr.att_o.O_e[0][0][0], 24, sq0, k0 >> 1, gid_m, tg_m, a0, a1, a2, a3);
        LoadMmaASwiz(&sm.u.cat.scr.att_o.O_e[1][0][0], 24, sq0, k0 >> 1, gid_m, tg_m, b0_a, b1_a, b2_a, b3_a);
        if (ng == 0) {
          a0 = HAdd2U32(a0, b0_a); a1 = HAdd2U32(a1, b1_a);
          a2 = HAdd2U32(a2, b2_a); a3 = HAdd2U32(a3, b3_a);
        } else {
          a0 = HSub2U32(a0, b0_a); a1 = HSub2U32(a1, b1_a);
          a2 = HSub2U32(a2, b2_a); a3 = HSub2U32(a3, b3_a);
        }
#pragma unroll
        for (int nb = 0; nb < 5; ++nb) {
          const uint32_t wb0 = __ldg(reinterpret_cast<const uint32_t*>(&woe_h[nb * 8 + gid_m][k0 + tg_m * 2]));
          const uint32_t wb1 = __ldg(reinterpret_cast<const uint32_t*>(&woe_h[nb * 8 + gid_m][k0 + tg_m * 2 + 8]));
          PtxMmaM16N8K16(out_e[nb][0], out_e[nb][1], out_e[nb][2], out_e[nb][3],
                         a0, a1, a2, a3, wb0, wb1,
                         out_e[nb][0], out_e[nb][1], out_e[nb][2], out_e[nb][3]);
        }
      }

      const int e_h2 = (ng == 0) ? 0 : 20;
#pragma unroll
      for (int nb = 0; nb < 5; ++nb) {
        const int c_h2 = e_h2 + nb * 4 + tg_m;
        const int c0 = c_h2 * 2;
        const float l0 = cw.ls3[c0 + 0], l1 = cw.ls3[c0 + 1];
        if (r_lo < kN) {
          uint32_t* p = reinterpret_cast<uint32_t*>(sm.u.cat.X_s[r_lo]) + SwizH2(r_lo, c_h2);
          const float2 x = UnpackH2(*p);
          *p = PackH2(fmaf(l0, out_e[nb][0], x.x), fmaf(l1, out_e[nb][1], x.y));
        }
        if (r_hi < kN) {
          uint32_t* p = reinterpret_cast<uint32_t*>(sm.u.cat.X_s[r_hi]) + SwizH2(r_hi, c_h2);
          const float2 x = UnpackH2(*p);
          *p = PackH2(fmaf(l0, out_e[nb][2], x.x), fmaf(l1, out_e[nb][3], x.y));
        }
      }
      __syncthreads();
    }

    // -------------------------------------------------------------------------
    // 4.3) Un-saturated Warp-Aligned GlobalPool-SE (se_r=32, se_pm_r=16) +
    //      Full Cubic Router (c1+c2) + Variational Pseudo-Huber -grad Phi_4 + O*O!
    // -------------------------------------------------------------------------
    DeviceComputeInvRmsS7<kS>(sm, gid, cell, active);
    {
      const DevStage2S7* wm = wstg;
      asm volatile("" : "+l"(wm));
      constexpr float kInvN = 1.0f / float(kN);
      const int j0 = lane * 4;
      const float4 r4 = LdF4(&sm.inv_rms[j0]);

#pragma unroll 1
      for (int c = wid; c < kDtot; c += 16) {
        const float g = cw.cat_g2[c];
        const float v0 = (j0 + 0 < kN) ? (__half2float(sm.u.cat.X_s[j0 + 0][SwizH(j0 + 0, c)]) * r4.x * g) : 0.0f;
        const float v1 = (j0 + 1 < kN) ? (__half2float(sm.u.cat.X_s[j0 + 1][SwizH(j0 + 1, c)]) * r4.y * g) : 0.0f;
        const float v2 = (j0 + 2 < kN) ? (__half2float(sm.u.cat.X_s[j0 + 2][SwizH(j0 + 2, c)]) * r4.z * g) : 0.0f;
        const float v3 = (j0 + 3 < kN) ? (__half2float(sm.u.cat.X_s[j0 + 3][SwizH(j0 + 3, c)]) * r4.w * g) : 0.0f;
        float s1 = (v0 + v1) + (v2 + v3);
        float s2 = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          s1 += __shfl_down_sync(0xFFFFFFFFu, s1, off);
          s2 += __shfl_down_sync(0xFFFFFFFFu, s2, off);
        }
        if (lane == 0) {
          if (c < kDeh) {
            sm.ctx_pp[c] = s1 * kInvN;
            sm.ctx_pp[kDeh + c] = sqrtf(s2 * kInvN + 1e-6f);
          } else if (c < kDe) {
            sm.ctx_pm[c - kDeh] = s1 * kInvN;
            sm.ctx_pp[2 * kDeh + (c - kDeh)] = sqrtf(s2 * kInvN + 1e-6f);
          } else {
            sm.ctx_pp[3 * kDeh + (c - kDe)] = sqrtf(s2 * kInvN + 1e-6f);
          }
        }
      }
      __syncthreads();

      // SE Step 1: full warp 0 computes se_h[0..31]; warp 1 lanes 0..15 compute se_h_pm[0..15]!
      if (tid < kSeR) {
        float acc = 0.0f;
#pragma unroll 4
        for (int c = 0; c < kCpp; ++c) acc = fmaf(__ldg(&wm->se_W1pp[tid][c]), sm.ctx_pp[c], acc);
        sm.se_h[tid] = acc;
      } else if (tid >= 32 && tid < 32 + kSePmR) {
        const int r = tid - 32;
        float acc = 0.0f;
#pragma unroll 4
        for (int c = 0; c < kDeh; ++c) acc = fmaf(__ldg(&wm->se_W1pm[r][c]), sm.ctx_pm[c], acc);
        sm.se_h_pm[r] = acc;
      }
      __syncthreads();

      // SE Step 2: expand to exact se_s[112] & se_b[80]
      if (tid < kCpp) {
        float acc = __ldg(&wm->se_bpp[tid]);
#pragma unroll 4
        for (int c = 0; c < kSeR; ++c) acc = fmaf(__ldg(&wm->se_W2pp[tid][c]), sm.se_h[c], acc);
        if (tid < 2 * kDeh) {
          sm.se_s[tid] = (1.0f + acc) * cw.cat_g2[tid];
        } else if (tid < 3 * kDeh) {
          sm.se_b[tid - 2 * kDeh] = acc;
        } else {
          const int xch = kDe + (tid - 3 * kDeh);
          sm.se_s[xch] = (1.0f + acc) * cw.cat_g2[xch];
        }
      } else if (tid >= 160 && tid < 160 + kDeh) {
        const int r = tid - 160;
        float acc = 0.0f;
#pragma unroll 4
        for (int c = 0; c < kSePmR; ++c) acc = fmaf(__ldg(&wm->se_W2pm[r][c]), sm.se_h_pm[c], acc);
        sm.se_b[kDeh + r] = acc;
      }
      __syncthreads();

      // Materialize swizzled FP16 X_se[128][112] ONCE
      {
        const int c_h2 = tid & 63;
        const int r_off = tid >> 6;
        if (c_h2 < 56) {
          const int c0 = c_h2 * 2;
          const float s0 = sm.se_s[c0 + 0], s1 = sm.se_s[c0 + 1];
          const float b0 = (c0 < kDe) ? sm.se_b[c0 + 0] : 0.0f;
          const float b1 = (c0 < kDe) ? sm.se_b[c0 + 1] : 0.0f;
#pragma unroll 1
          for (int r = r_off; r < 128; r += 8) {
            const int sw = SwizH2(r, c_h2);
            uint32_t* dp = reinterpret_cast<uint32_t*>(sm.u.cat.scr.mlp.X_se[r]) + sw;
            if (r < kN) {
              const float ir = sm.inv_rms[r];
              const float2 xv = UnpackH2(*(reinterpret_cast<const uint32_t*>(sm.u.cat.X_s[r]) + sw));
              *dp = PackH2Clamp(fmaf(xv.x * ir, s0, b0), fmaf(xv.y * ir, s1, b1));
            } else {
              *dp = 0u;
            }
          }
        }
      }
      __syncthreads();

      const uint32_t sgn_mask = (ng == 1) ? 0x80008000u : 0u;
      const int r_lo = sq0 + gid_m, r_hi = r_lo + 8;

      // (a) Odd Full Cubic Router + Odd Variational Pseudo-Huber -grad Phi_4^Huber
      uint32_t og0 = 0u, og1 = 0u, og2 = 0u, og3 = 0u;
      uint32_t og4 = 0u, og5 = 0u, og6 = 0u, og7 = 0u;
      uint32_t og8 = 0u, og9 = 0u, og10 = 0u, og11 = 0u;
      {
        const DevStage2S7* wo = wstg;
        asm volatile("" : "+l"(wo));
        float res_mp[2][4]{}, res_mm[2][4]{};

#pragma unroll 1
        for (int mc = 0; mc < 3; ++mc) {
          const int m0 = mc * 16;
          auto eval_half_o = [&](int m_off, uint32_t& ho_lo, uint32_t& ho_hi,
                                 uint32_t& ou_lo, uint32_t& ou_hi,
                                 uint32_t& og_lo, uint32_t& og_hi) {
            float gv[4]{}, uv[4]{};
#pragma unroll 1
            for (int kc_i = 0; kc_i < 5; ++kc_i) {
              const int k0 = kc_i * 16;
              uint32_t a0, a1, a2, a3;
              LoadMmaASwiz(&sm.u.cat.scr.mlp.X_se[0][0], 56, sq0, k0 >> 1, gid_m, tg_m, a0, a1, a2, a3);
              if (kc_i == 2) { a2 ^= sgn_mask; a3 ^= sgn_mask; }
              else if (kc_i >= 3) { a0 ^= sgn_mask; a1 ^= sgn_mask; a2 ^= sgn_mask; a3 ^= sgn_mask; }
              const uint32_t wg0 = __ldg(reinterpret_cast<const uint32_t*>(&wo->cb_Wgo_h[m_off + gid_m][k0 + tg_m * 2]));
              const uint32_t wg1 = __ldg(reinterpret_cast<const uint32_t*>(&wo->cb_Wgo_h[m_off + gid_m][k0 + tg_m * 2 + 8]));
              PtxMmaM16N8K16(gv[0], gv[1], gv[2], gv[3], a0, a1, a2, a3, wg0, wg1, gv[0], gv[1], gv[2], gv[3]);
            }
#pragma unroll
            for (int kc_i = 0; kc_i < 2; ++kc_i) {
              const int k0 = kc_i * 16;
              uint32_t a0, a1, a2, a3;
              LoadMmaASwiz(&sm.u.cat.scr.mlp.X_se[0][0], 56, sq0, (kDe + k0) >> 1, gid_m, tg_m, a0, a1, a2, a3);
              if (kc_i == 1) { a0 ^= sgn_mask; a1 ^= sgn_mask; a2 ^= sgn_mask; a3 ^= sgn_mask; }
              const uint32_t wu0 = __ldg(reinterpret_cast<const uint32_t*>(&wo->cb_Wuo_h[m_off + gid_m][k0 + tg_m * 2]));
              const uint32_t wu1 = __ldg(reinterpret_cast<const uint32_t*>(&wo->cb_Wuo_h[m_off + gid_m][k0 + tg_m * 2 + 8]));
              PtxMmaM16N8K16(uv[0], uv[1], uv[2], uv[3], a0, a1, a2, a3, wu0, wu1, uv[0], uv[1], uv[2], uv[3]);
            }
            const int m_a = m_off + tg_m * 2 + 0, m_b = m_off + tg_m * 2 + 1;
            const float ca1 = cw.cb_co[m_a][0], ca2 = cw.cb_co[m_a][1];
            const float cb1 = cw.cb_co[m_b][0], cb2 = cw.cb_co[m_b][1];
            const float ka = cw.cb_mko4[m_a], kb = cw.cb_mko4[m_b];
            const float aka = cw.cb_ako[m_a], akb = cw.cb_ako[m_b];
            const float g02 = gv[0] * gv[0], g12 = gv[1] * gv[1], g22 = gv[2] * gv[2], g32 = gv[3] * gv[3];
            const float u02 = uv[0] * uv[0], u12 = uv[1] * uv[1], u22 = uv[2] * uv[2], u32 = uv[3] * uv[3];
            const float w0 = ka * FastRsqrt(fmaf(aka, g02 * u02, 1.0f));
            const float w1 = kb * FastRsqrt(fmaf(akb, g12 * u12, 1.0f));
            const float w2 = ka * FastRsqrt(fmaf(aka, g22 * u22, 1.0f));
            const float w3 = kb * FastRsqrt(fmaf(akb, g32 * u32, 1.0f));
            ho_lo = PackH2Clamp((gv[0] * fmaf(ca2, gv[0], ca1)) * uv[0],
                                (gv[1] * fmaf(cb2, gv[1], cb1)) * uv[1]);
            ho_hi = PackH2Clamp((gv[2] * fmaf(ca2, gv[2], ca1)) * uv[2],
                                (gv[3] * fmaf(cb2, gv[3], cb1)) * uv[3]);
            ou_lo = PackH2Clamp((w0 * g02) * uv[0], (w1 * g12) * uv[1]);
            ou_hi = PackH2Clamp((w2 * g22) * uv[2], (w3 * g32) * uv[3]);
            og_lo = PackH2Clamp((w0 * u02) * gv[0], (w1 * u12) * gv[1]);
            og_hi = PackH2Clamp((w2 * u22) * gv[2], (w3 * u32) * gv[3]);
          };
          uint32_t ha0, ha1, ha2, ha3, ou0, ou1, ou2, ou3, g0, g1, g2, g3;
          eval_half_o(m0 + 0, ha0, ha1, ou0, ou1, g0, g1);
          eval_half_o(m0 + 8, ha2, ha3, ou2, ou3, g2, g3);
          if (mc == 0)      { og0 = g0; og1 = g1; og2  = g2; og3  = g3; }
          else if (mc == 1) { og4 = g0; og5 = g1; og6  = g2; og7  = g3; }
          else              { og8 = g0; og9 = g1; og10 = g2; og11 = g3; }

#pragma unroll
          for (int nb = 0; nb < 2; ++nb) {
            const uint32_t bp0 = __ldg(reinterpret_cast<const uint32_t*>(&wo->cb_Wdo_mp_h[nb * 8 + gid_m][m0 + tg_m * 2]));
            const uint32_t bp1 = __ldg(reinterpret_cast<const uint32_t*>(&wo->cb_Wdo_mp_h[nb * 8 + gid_m][m0 + tg_m * 2 + 8]));
            PtxMmaM16N8K16(res_mp[nb][0], res_mp[nb][1], res_mp[nb][2], res_mp[nb][3],
                           ha0, ha1, ha2, ha3, bp0, bp1,
                           res_mp[nb][0], res_mp[nb][1], res_mp[nb][2], res_mp[nb][3]);
            const uint32_t bm0 = __ldg(reinterpret_cast<const uint32_t*>(&wo->cb_Wdo_mm_h[nb * 8 + gid_m][m0 + tg_m * 2]));
            const uint32_t bm1 = __ldg(reinterpret_cast<const uint32_t*>(&wo->cb_Wdo_mm_h[nb * 8 + gid_m][m0 + tg_m * 2 + 8]));
            PtxMmaM16N8K16(res_mm[nb][0], res_mm[nb][1], res_mm[nb][2], res_mm[nb][3],
                           ha0, ha1, ha2, ha3, bm0, bm1,
                           res_mm[nb][0], res_mm[nb][1], res_mm[nb][2], res_mm[nb][3]);
            const uint32_t up0 = __ldg(reinterpret_cast<const uint32_t*>(&wo->phi4_Wuo_mp_h[nb * 8 + gid_m][m0 + tg_m * 2]));
            const uint32_t up1 = __ldg(reinterpret_cast<const uint32_t*>(&wo->phi4_Wuo_mp_h[nb * 8 + gid_m][m0 + tg_m * 2 + 8]));
            PtxMmaM16N8K16(res_mp[nb][0], res_mp[nb][1], res_mp[nb][2], res_mp[nb][3],
                           ou0, ou1, ou2, ou3, up0, up1,
                           res_mp[nb][0], res_mp[nb][1], res_mp[nb][2], res_mp[nb][3]);
            const uint32_t um0 = __ldg(reinterpret_cast<const uint32_t*>(&wo->phi4_Wuo_mm_h[nb * 8 + gid_m][m0 + tg_m * 2]));
            const uint32_t um1 = __ldg(reinterpret_cast<const uint32_t*>(&wo->phi4_Wuo_mm_h[nb * 8 + gid_m][m0 + tg_m * 2 + 8]));
            PtxMmaM16N8K16(res_mm[nb][0], res_mm[nb][1], res_mm[nb][2], res_mm[nb][3],
                           ou0, ou1, ou2, ou3, um0, um1,
                           res_mm[nb][0], res_mm[nb][1], res_mm[nb][2], res_mm[nb][3]);
          }
        }

        auto merge_odd = [&](int ch_h2_base, bool is_sub, float (&t0)[4], float (&t1)[4]) {
          if (ng == 0) {
            sm.u.cat.scr.mlp.merge[r_lo][0 + tg_m * 2 + 0] = t0[0];
            sm.u.cat.scr.mlp.merge[r_lo][0 + tg_m * 2 + 1] = t0[1];
            sm.u.cat.scr.mlp.merge[r_hi][0 + tg_m * 2 + 0] = t0[2];
            sm.u.cat.scr.mlp.merge[r_hi][0 + tg_m * 2 + 1] = t0[3];
            sm.u.cat.scr.mlp.merge[r_lo][8 + tg_m * 2 + 0] = t1[0];
            sm.u.cat.scr.mlp.merge[r_lo][8 + tg_m * 2 + 1] = t1[1];
            sm.u.cat.scr.mlp.merge[r_hi][8 + tg_m * 2 + 0] = t1[2];
            sm.u.cat.scr.mlp.merge[r_hi][8 + tg_m * 2 + 1] = t1[3];
          }
          __syncthreads();
          if (ng == 1) {
            auto apply_one = [&](int slab_off, int c_h2, const float (&tb)[4]) {
              const int c0 = c_h2 * 2;
              const float l0 = cw.ls2[c0 + 0], l1 = cw.ls2[c0 + 1];
              if (r_lo < kN) {
                const float a0 = sm.u.cat.scr.mlp.merge[r_lo][slab_off + tg_m * 2 + 0];
                const float a1 = sm.u.cat.scr.mlp.merge[r_lo][slab_off + tg_m * 2 + 1];
                const float d0 = is_sub ? (a0 - tb[0]) : (a0 + tb[0]);
                const float d1 = is_sub ? (a1 - tb[1]) : (a1 + tb[1]);
                uint32_t* p = reinterpret_cast<uint32_t*>(sm.u.cat.X_s[r_lo]) + SwizH2(r_lo, c_h2);
                const float2 x = UnpackH2(*p);
                *p = PackH2(fmaf(l0, d0, x.x), fmaf(l1, d1, x.y));
              }
              if (r_hi < kN) {
                const float a2 = sm.u.cat.scr.mlp.merge[r_hi][slab_off + tg_m * 2 + 0];
                const float a3 = sm.u.cat.scr.mlp.merge[r_hi][slab_off + tg_m * 2 + 1];
                const float d2 = is_sub ? (a2 - tb[2]) : (a2 + tb[2]);
                const float d3 = is_sub ? (a3 - tb[3]) : (a3 + tb[3]);
                uint32_t* p = reinterpret_cast<uint32_t*>(sm.u.cat.X_s[r_hi]) + SwizH2(r_hi, c_h2);
                const float2 x = UnpackH2(*p);
                *p = PackH2(fmaf(l0, d2, x.x), fmaf(l1, d3, x.y));
              }
            };
            apply_one(0, ch_h2_base + 0 + tg_m, t0);
            apply_one(8, ch_h2_base + 4 + tg_m, t1);
          }
          __syncthreads();
        };
        merge_odd(40, false, res_mp[0], res_mp[1]);
        merge_odd(48, true,  res_mm[0], res_mm[1]);
      }

      // (b) Even Back-Reaction + Even Full Cubic Router + Variational Pseudo-Huber + O*O
      {
        const DevStage2S7* wc = wstg;
        asm volatile("" : "+l"(wc));
        float res_pp[5][4]{}, res_pm[5][4]{};

        auto accum_og = [&](int m0, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
#pragma unroll
          for (int nb = 0; nb < 5; ++nb) {
            const uint32_t bp0 = __ldg(reinterpret_cast<const uint32_t*>(&wc->phi4_Wgo_pp_h[nb * 8 + gid_m][m0 + tg_m * 2]));
            const uint32_t bp1 = __ldg(reinterpret_cast<const uint32_t*>(&wc->phi4_Wgo_pp_h[nb * 8 + gid_m][m0 + tg_m * 2 + 8]));
            PtxMmaM16N8K16(res_pp[nb][0], res_pp[nb][1], res_pp[nb][2], res_pp[nb][3],
                           a0, a1, a2, a3, bp0, bp1,
                           res_pp[nb][0], res_pp[nb][1], res_pp[nb][2], res_pp[nb][3]);
            const uint32_t bm0 = __ldg(reinterpret_cast<const uint32_t*>(&wc->phi4_Wgo_pm_h[nb * 8 + gid_m][m0 + tg_m * 2]));
            const uint32_t bm1 = __ldg(reinterpret_cast<const uint32_t*>(&wc->phi4_Wgo_pm_h[nb * 8 + gid_m][m0 + tg_m * 2 + 8]));
            PtxMmaM16N8K16(res_pm[nb][0], res_pm[nb][1], res_pm[nb][2], res_pm[nb][3],
                           a0, a1, a2, a3, bm0, bm1,
                           res_pm[nb][0], res_pm[nb][1], res_pm[nb][2], res_pm[nb][3]);
          }
        };
        accum_og( 0, og0, og1, og2,  og3);
        accum_og(16, og4, og5, og6,  og7);
        accum_og(32, og8, og9, og10, og11);

#pragma unroll 1
        for (int mc = 0; mc < 10; ++mc) {
          const int m0 = mc * 16;
          auto eval_half_e = [&](int m_off, uint32_t& h_lo, uint32_t& h_hi,
                                 uint32_t& eu_lo, uint32_t& eu_hi,
                                 uint32_t& eg_lo, uint32_t& eg_hi) {
            float gv[4]{}, uv[4]{};
#pragma unroll 1
            for (int kc_i = 0; kc_i < 5; ++kc_i) {
              const int k0 = kc_i * 16;
              uint32_t a0, a1, a2, a3;
              LoadMmaASwiz(&sm.u.cat.scr.mlp.X_se[0][0], 56, sq0, k0 >> 1, gid_m, tg_m, a0, a1, a2, a3);
              if (kc_i == 2) { a2 ^= sgn_mask; a3 ^= sgn_mask; }
              else if (kc_i >= 3) { a0 ^= sgn_mask; a1 ^= sgn_mask; a2 ^= sgn_mask; a3 ^= sgn_mask; }
              const uint32_t wg0 = __ldg(reinterpret_cast<const uint32_t*>(&wc->cb_Wge_h[m_off + gid_m][k0 + tg_m * 2]));
              const uint32_t wg1 = __ldg(reinterpret_cast<const uint32_t*>(&wc->cb_Wge_h[m_off + gid_m][k0 + tg_m * 2 + 8]));
              PtxMmaM16N8K16(gv[0], gv[1], gv[2], gv[3], a0, a1, a2, a3, wg0, wg1, gv[0], gv[1], gv[2], gv[3]);
              const uint32_t wu0 = __ldg(reinterpret_cast<const uint32_t*>(&wc->cb_Wue_h[m_off + gid_m][k0 + tg_m * 2]));
              const uint32_t wu1 = __ldg(reinterpret_cast<const uint32_t*>(&wc->cb_Wue_h[m_off + gid_m][k0 + tg_m * 2 + 8]));
              PtxMmaM16N8K16(uv[0], uv[1], uv[2], uv[3], a0, a1, a2, a3, wu0, wu1, uv[0], uv[1], uv[2], uv[3]);
            }
            const int m_a = m_off + tg_m * 2 + 0, m_b = m_off + tg_m * 2 + 1;
            const float ca1 = cw.cb_ce[m_a][0], ca2 = cw.cb_ce[m_a][1];
            const float cb1 = cw.cb_ce[m_b][0], cb2 = cw.cb_ce[m_b][1];
            const float ka = cw.cb_mke4[m_a], kb = cw.cb_mke4[m_b];
            const float aka = cw.cb_ake[m_a], akb = cw.cb_ake[m_b];
            const float g02 = gv[0] * gv[0], g12 = gv[1] * gv[1], g22 = gv[2] * gv[2], g32 = gv[3] * gv[3];
            const float u02 = uv[0] * uv[0], u12 = uv[1] * uv[1], u22 = uv[2] * uv[2], u32 = uv[3] * uv[3];
            const float w0 = ka * FastRsqrt(fmaf(aka, g02 * u02, 1.0f));
            const float w1 = kb * FastRsqrt(fmaf(akb, g12 * u12, 1.0f));
            const float w2 = ka * FastRsqrt(fmaf(aka, g22 * u22, 1.0f));
            const float w3 = kb * FastRsqrt(fmaf(akb, g32 * u32, 1.0f));
            h_lo  = PackH2Clamp((gv[0] * fmaf(ca2, gv[0], ca1)) * uv[0],
                                (gv[1] * fmaf(cb2, gv[1], cb1)) * uv[1]);
            h_hi  = PackH2Clamp((gv[2] * fmaf(ca2, gv[2], ca1)) * uv[2],
                                (gv[3] * fmaf(cb2, gv[3], cb1)) * uv[3]);
            eu_lo = PackH2Clamp((w0 * g02) * uv[0], (w1 * g12) * uv[1]);
            eu_hi = PackH2Clamp((w2 * g22) * uv[2], (w3 * g32) * uv[3]);
            eg_lo = PackH2Clamp((w0 * u02) * gv[0], (w1 * u12) * gv[1]);
            eg_hi = PackH2Clamp((w2 * u22) * gv[2], (w3 * u32) * gv[3]);
          };
          uint32_t ha0, ha1, ha2, ha3, eu0, eu1, eu2, eu3, eg0, eg1, eg2, eg3;
          eval_half_e(m0 + 0, ha0, ha1, eu0, eu1, eg0, eg1);
          eval_half_e(m0 + 8, ha2, ha3, eu2, eu3, eg2, eg3);

          auto down_e = [&](const __half (*wp_h)[kMe], const __half (*wm_h)[kMe],
                            uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
#pragma unroll
            for (int nb = 0; nb < 5; ++nb) {
              const uint32_t bp0 = __ldg(reinterpret_cast<const uint32_t*>(&wp_h[nb * 8 + gid_m][m0 + tg_m * 2]));
              const uint32_t bp1 = __ldg(reinterpret_cast<const uint32_t*>(&wp_h[nb * 8 + gid_m][m0 + tg_m * 2 + 8]));
              PtxMmaM16N8K16(res_pp[nb][0], res_pp[nb][1], res_pp[nb][2], res_pp[nb][3],
                             a0, a1, a2, a3, bp0, bp1,
                             res_pp[nb][0], res_pp[nb][1], res_pp[nb][2], res_pp[nb][3]);
              const uint32_t bm0 = __ldg(reinterpret_cast<const uint32_t*>(&wm_h[nb * 8 + gid_m][m0 + tg_m * 2]));
              const uint32_t bm1 = __ldg(reinterpret_cast<const uint32_t*>(&wm_h[nb * 8 + gid_m][m0 + tg_m * 2 + 8]));
              PtxMmaM16N8K16(res_pm[nb][0], res_pm[nb][1], res_pm[nb][2], res_pm[nb][3],
                             a0, a1, a2, a3, bm0, bm1,
                             res_pm[nb][0], res_pm[nb][1], res_pm[nb][2], res_pm[nb][3]);
            }
          };
          down_e(wc->cb_Wde_pp_h,   wc->cb_Wde_pm_h,   ha0, ha1, ha2, ha3);
          down_e(wc->phi4_Wue_pp_h, wc->phi4_Wue_pm_h, eu0, eu1, eu2, eu3);
          down_e(wc->phi4_Wge_pp_h, wc->phi4_Wge_pm_h, eg0, eg1, eg2, eg3);
        }

        // Fused Odd x Odd Chiral Flux (Moo=32 -> 2 chunks of 16!)
#pragma unroll 1
        for (int mc = 0; mc < 2; ++mc) {
          const int m0 = mc * 16;
          auto eval_half_oo = [&](int m_off, uint32_t& out_lo, uint32_t& out_hi) {
            float pv[4]{}, qv[4]{};
#pragma unroll
            for (int kc_i = 0; kc_i < 2; ++kc_i) {
              const int k0 = kc_i * 16;
              uint32_t a0, a1, a2, a3;
              LoadMmaASwiz(&sm.u.cat.scr.mlp.X_se[0][0], 56, sq0, (kDe + k0) >> 1, gid_m, tg_m, a0, a1, a2, a3);
              if (kc_i == 1) { a0 ^= sgn_mask; a1 ^= sgn_mask; a2 ^= sgn_mask; a3 ^= sgn_mask; }
              const uint32_t w10 = __ldg(reinterpret_cast<const uint32_t*>(&wc->oo_W1_h[m_off + gid_m][k0 + tg_m * 2]));
              const uint32_t w11 = __ldg(reinterpret_cast<const uint32_t*>(&wc->oo_W1_h[m_off + gid_m][k0 + tg_m * 2 + 8]));
              PtxMmaM16N8K16(pv[0], pv[1], pv[2], pv[3], a0, a1, a2, a3, w10, w11, pv[0], pv[1], pv[2], pv[3]);
              const uint32_t w20 = __ldg(reinterpret_cast<const uint32_t*>(&wc->oo_W2_h[m_off + gid_m][k0 + tg_m * 2]));
              const uint32_t w21 = __ldg(reinterpret_cast<const uint32_t*>(&wc->oo_W2_h[m_off + gid_m][k0 + tg_m * 2 + 8]));
              PtxMmaM16N8K16(qv[0], qv[1], qv[2], qv[3], a0, a1, a2, a3, w20, w21, qv[0], qv[1], qv[2], qv[3]);
            }
            out_lo = PackH2Clamp(pv[0] * qv[0], pv[1] * qv[1]);
            out_hi = PackH2Clamp(pv[2] * qv[2], pv[3] * qv[3]);
          };
          uint32_t oa0, oa1, oa2, oa3;
          eval_half_oo(m0 + 0, oa0, oa1);
          eval_half_oo(m0 + 8, oa2, oa3);
#pragma unroll
          for (int nb = 0; nb < 5; ++nb) {
            const uint32_t bp0 = __ldg(reinterpret_cast<const uint32_t*>(&wc->oo_Wpp_h[nb * 8 + gid_m][m0 + tg_m * 2]));
            const uint32_t bp1 = __ldg(reinterpret_cast<const uint32_t*>(&wc->oo_Wpp_h[nb * 8 + gid_m][m0 + tg_m * 2 + 8]));
            PtxMmaM16N8K16(res_pp[nb][0], res_pp[nb][1], res_pp[nb][2], res_pp[nb][3],
                           oa0, oa1, oa2, oa3, bp0, bp1,
                           res_pp[nb][0], res_pp[nb][1], res_pp[nb][2], res_pp[nb][3]);
            const uint32_t bm0 = __ldg(reinterpret_cast<const uint32_t*>(&wc->oo_Wpm_h[nb * 8 + gid_m][m0 + tg_m * 2]));
            const uint32_t bm1 = __ldg(reinterpret_cast<const uint32_t*>(&wc->oo_Wpm_h[nb * 8 + gid_m][m0 + tg_m * 2 + 8]));
            PtxMmaM16N8K16(res_pm[nb][0], res_pm[nb][1], res_pm[nb][2], res_pm[nb][3],
                           oa0, oa1, oa2, oa3, bm0, bm1,
                           res_pm[nb][0], res_pm[nb][1], res_pm[nb][2], res_pm[nb][3]);
          }
        }

        auto merge_slab2 = [&](int ch_h2_base, bool is_sub, float (&t0)[4], float (&t1)[4], bool has_t1) {
          if (ng == 0) {
            sm.u.cat.scr.mlp.merge[r_lo][0 + tg_m * 2 + 0] = t0[0];
            sm.u.cat.scr.mlp.merge[r_lo][0 + tg_m * 2 + 1] = t0[1];
            sm.u.cat.scr.mlp.merge[r_hi][0 + tg_m * 2 + 0] = t0[2];
            sm.u.cat.scr.mlp.merge[r_hi][0 + tg_m * 2 + 1] = t0[3];
            if (has_t1) {
              sm.u.cat.scr.mlp.merge[r_lo][8 + tg_m * 2 + 0] = t1[0];
              sm.u.cat.scr.mlp.merge[r_lo][8 + tg_m * 2 + 1] = t1[1];
              sm.u.cat.scr.mlp.merge[r_hi][8 + tg_m * 2 + 0] = t1[2];
              sm.u.cat.scr.mlp.merge[r_hi][8 + tg_m * 2 + 1] = t1[3];
            }
          }
          __syncthreads();
          if (ng == 1) {
            auto apply_one = [&](int slab_off, int c_h2, const float (&tb)[4]) {
              const int c0 = c_h2 * 2;
              const float l0 = cw.ls2[c0 + 0], l1 = cw.ls2[c0 + 1];
              if (r_lo < kN) {
                const float a0 = sm.u.cat.scr.mlp.merge[r_lo][slab_off + tg_m * 2 + 0];
                const float a1 = sm.u.cat.scr.mlp.merge[r_lo][slab_off + tg_m * 2 + 1];
                const float d0 = is_sub ? (a0 - tb[0]) : (a0 + tb[0]);
                const float d1 = is_sub ? (a1 - tb[1]) : (a1 + tb[1]);
                uint32_t* p = reinterpret_cast<uint32_t*>(sm.u.cat.X_s[r_lo]) + SwizH2(r_lo, c_h2);
                const float2 x = UnpackH2(*p);
                *p = PackH2(fmaf(l0, d0, x.x), fmaf(l1, d1, x.y));
              }
              if (r_hi < kN) {
                const float a2 = sm.u.cat.scr.mlp.merge[r_hi][slab_off + tg_m * 2 + 0];
                const float a3 = sm.u.cat.scr.mlp.merge[r_hi][slab_off + tg_m * 2 + 1];
                const float d2 = is_sub ? (a2 - tb[2]) : (a2 + tb[2]);
                const float d3 = is_sub ? (a3 - tb[3]) : (a3 + tb[3]);
                uint32_t* p = reinterpret_cast<uint32_t*>(sm.u.cat.X_s[r_hi]) + SwizH2(r_hi, c_h2);
                const float2 x = UnpackH2(*p);
                *p = PackH2(fmaf(l0, d2, x.x), fmaf(l1, d3, x.y));
              }
            };
            apply_one(0, ch_h2_base + 0 + tg_m, t0);
            if (has_t1) apply_one(8, ch_h2_base + 4 + tg_m, t1);
          }
          __syncthreads();
        };

        merge_slab2( 0, false, res_pp[0], res_pp[1], true);
        merge_slab2( 8, false, res_pp[2], res_pp[3], true);
        merge_slab2(16, false, res_pp[4], res_pp[4], false);
        merge_slab2(20, true,  res_pm[0], res_pm[1], true);
        merge_slab2(28, true,  res_pm[2], res_pm[3], true);
        merge_slab2(36, true,  res_pm[4], res_pm[4], false);
      }
    }
  }
}

// =============================================================================
// 100%-Fused Single-CTA-per-Board sm_89 Kernel: k_pdec_s7_fused<kS, PoolX>
//   512 threads (16 warps), FP32-ODE + Dual-Stage FP16 Tensor-Core Catcher!
// =============================================================================
template <int kS, typename PoolX>
__global__ __launch_bounds__(512, 1) void k_pdec_s7_fused(
    const DevWeightsS7* __restrict__ w,
    const uint8_t* __restrict__ ct_batch,
    const BatchTask* __restrict__ tasks,
    uint8_t* __restrict__ pool_bytes_base,
    size_t pool_slot_bytes,
    const float* __restrict__ init_states_flat,
    float* __restrict__ out_states_flat,
    float* __restrict__ logits_out,
    float* __restrict__ values_out,
    float* __restrict__ margins_out,
    int kp_def, int kc_pack_def, int warm_def, int map_def, int softmax_out = 0) {
  constexpr int kN = kS * kS;
  constexpr size_t kSBytes = size_t(kD) * kN * sizeof(float);
  constexpr size_t kFlatFloats = size_t(kS7StateChannels) * kN;

  extern __shared__ __align__(16) uint8_t smem_raw[];
  SmemLayoutS7<kS>& sm = *reinterpret_cast<SmemLayoutS7<kS>*>(smem_raw);

  const int bid = blockIdx.x;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int gid = tid >> 7;
  const int cell = tid & 127;
  const bool active = (cell < kN);

  if (tid == 0) {
    int kp_l = kp_def, kc_pk = kc_pack_def;
    int warm_l = (warm_def != 0) ? 1 : 0, map_l = (map_def != 0) ? 1 : 0;
    const float* iS = nullptr;
    const void* iX = nullptr;
    float* oS = nullptr;
    void* oX = nullptr;
    if (tasks != nullptr) {
      const BatchTask tk = tasks[bid];
      kp_l = int(tk.kp);
      const int kc_tot = int(tk.kc);
      const int ka = kc_tot >> 1;
      const int kb = kc_tot - ka;
      kc_pk = (ka & 0xFF) | ((kb & 0xFF) << 8);
      warm_l = (tk.is_warm != 0 && tk.parent_sid >= 0) ? 1 : 0;
      map_l = (tk.map_opp != 0) ? 1 : 0;
      if (warm_l && pool_bytes_base != nullptr) {
        const uint8_t* p = pool_bytes_base + size_t(tk.parent_sid) * pool_slot_bytes;
        iS = reinterpret_cast<const float*>(p);
        iX = p + kSBytes;
      }
      if (tk.dst_sid >= 0 && pool_bytes_base != nullptr) {
        uint8_t* p = pool_bytes_base + size_t(tk.dst_sid) * pool_slot_bytes;
        oS = reinterpret_cast<float*>(p);
        oX = p + kSBytes;
      }
    } else {
      if (warm_l && init_states_flat != nullptr) {
        iS = init_states_flat + size_t(bid) * kFlatFloats;
        iX = iS + size_t(kD) * kN;
      }
      if (out_states_flat != nullptr) {
        oS = out_states_flat + size_t(bid) * kFlatFloats;
        oX = oS + size_t(kD) * kN;
      }
    }
    sm.t_kp = kp_l;
    sm.t_kc = kc_pk;
    sm.t_is_warm = warm_l;
    sm.t_map_opp = map_l;
    sm.t_init_S = iS;
    sm.t_init_X = iX;
    sm.t_out_S = oS;
    sm.t_out_X = oX;
  }

  // ---------------------------------------------------------------------------
  // 0. Stage ct[N] and initialize Q_s[36][128]
  // ---------------------------------------------------------------------------
  const uint8_t* ct_g = ct_batch + size_t(bid) * kN;
  if (gid == 0) {
    sm.ct_s[cell] = active ? __ldg(ct_g + cell) : uint8_t(2);
  }
  __syncthreads();

  if (active) {
    const int r_c = cell / kS, c_c = cell % kS;
    const bool is_warm = (sm.t_is_warm != 0);
    const bool map_opp = (sm.t_map_opp != 0);
    const float* init_S = sm.t_init_S;
    const int s_cell = map_opp ? (c_c * kS + r_c) : cell;
    for (int k = gid; k < kP; k += 4) {
      const int a = 2 * k, b = 2 * k + 1;
      float xa, ya, za, xb, yb, zb;
      if (!is_warm) {
        const uint8_t t = sm.ct_s[cell];
        xa = 0.0f; ya = 0.0f; za = (t == 0) ? 1.0f : (t == 1 ? -1.0f : 1.0f);
        xb = 0.0f; yb = 0.0f; zb = (t == 0) ? 1.0f : (t == 1 ? -1.0f : -1.0f);
      } else if (!map_opp) {
        xa = __ldg(init_S + (3 * a + 0) * kN + cell);
        ya = __ldg(init_S + (3 * a + 1) * kN + cell);
        za = __ldg(init_S + (3 * a + 2) * kN + cell);
        xb = __ldg(init_S + (3 * b + 0) * kN + cell);
        yb = __ldg(init_S + (3 * b + 1) * kN + cell);
        zb = __ldg(init_S + (3 * b + 2) * kN + cell);
      } else {
        xa =  __ldg(init_S + (3 * b + 1) * kN + s_cell);
        ya =  __ldg(init_S + (3 * b + 0) * kN + s_cell);
        za = -__ldg(init_S + (3 * b + 2) * kN + s_cell);
        xb =  __ldg(init_S + (3 * a + 1) * kN + s_cell);
        yb =  __ldg(init_S + (3 * a + 0) * kN + s_cell);
        zb = -__ldg(init_S + (3 * a + 2) * kN + s_cell);
      }
      sm.u.pde.Q_s[0 + k][cell]          = kInvSqrt2 * (za - zb);
      sm.u.pde.Q_s[6 + k][cell]          = kInvSqrt2 * (za + zb);
      sm.u.pde.Q_s[12 + 2 * k + 0][cell] = kInvSqrt2 * (xa + yb);
      sm.u.pde.Q_s[12 + 2 * k + 1][cell] = kInvSqrt2 * (ya + xb);
      sm.u.pde.Q_s[24 + 2 * k + 0][cell] = kInvSqrt2 * (xa - yb);
      sm.u.pde.Q_s[24 + 2 * k + 1][cell] = kInvSqrt2 * (ya - xb);
    }
  } else {
    const int c_beg = gid * 9;
#pragma unroll
    for (int dc = 0; dc < 9; ++dc) sm.u.pde.Q_s[c_beg + dc][cell] = 0.0f;
  }
  __syncthreads();

  // ---------------------------------------------------------------------------
  // 1. Stage 1 FP32 Conservative Chiral S^2-LLG PDE (kp ticks, Q_s-only!)
  // ---------------------------------------------------------------------------
#pragma unroll 1
  for (int tick = 0; tick < sm.t_kp; ++tick) {
    const DevWeightsS7* wp = w;
    asm volatile("" : "+l"(wp));
    DevicePdeFieldIrrepS7<kS>(wp, sm, wid, lane, gid, cell, active);

    if (active) {
      for (int k = gid; k < kP; k += 4) {
        const int a = 2 * k, b = 2 * k + 1;
        const float qpp = sm.u.pde.Q_s[0 + k][cell];
        const float qpm = sm.u.pde.Q_s[6 + k][cell];
        const float qmp0 = sm.u.pde.Q_s[12 + 2 * k + 0][cell];
        const float qmp1 = sm.u.pde.Q_s[12 + 2 * k + 1][cell];
        const float qmm0 = sm.u.pde.Q_s[24 + 2 * k + 0][cell];
        const float qmm1 = sm.u.pde.Q_s[24 + 2 * k + 1][cell];
        const float bpp = sm.u.pde.Bf_q[0 + k][cell];
        const float bpm = sm.u.pde.Bf_q[6 + k][cell];
        const float bmp0 = sm.u.pde.Bf_q[12 + 2 * k + 0][cell];
        const float bmp1 = sm.u.pde.Bf_q[12 + 2 * k + 1][cell];
        const float bmm0 = sm.u.pde.Bf_q[24 + 2 * k + 0][cell];
        const float bmm1 = sm.u.pde.Bf_q[24 + 2 * k + 1][cell];

        auto cayley = [&](int sp, float x, float y, float z, float Bx, float By, float Bz,
                          float& nx, float& ny, float& nz) {
          const float cx = y * Bz - z * By;
          const float cy = z * Bx - x * Bz;
          const float cz = x * By - y * Bx;
          const float wa = c_ws7.wa[sp], ga = c_ws7.ga[sp];
          const float Ox = wa * Bx + ga * cx;
          const float Oy = wa * By + ga * cy;
          const float Oz = wa * Bz + ga * cz;
          const float On2 = Ox * Ox + Oy * Oy + Oz * Oz;
          const float inv = 1.0f / (1.0f + 0.25f * On2);
          const float Os = Ox * x + Oy * y + Oz * z;
          const float k1 = 1.0f - 0.25f * On2;
          nx = (k1 * x + (Oy * z - Oz * y) + 0.5f * Os * Ox) * inv;
          ny = (k1 * y + (Oz * x - Ox * z) + 0.5f * Os * Oy) * inv;
          nz = (k1 * z + (Ox * y - Oy * x) + 0.5f * Os * Oz) * inv;
        };
        float nxa, nya, nza, nxb, nyb, nzb;
        cayley(a, kInvSqrt2 * (qmp0 + qmm0), kInvSqrt2 * (qmp1 + qmm1), kInvSqrt2 * (qpm + qpp),
               kInvSqrt2 * (bmp0 + bmm0), kInvSqrt2 * (bmp1 + bmm1), kInvSqrt2 * (bpm + bpp),
               nxa, nya, nza);
        cayley(b, kInvSqrt2 * (qmp1 - qmm1), kInvSqrt2 * (qmp0 - qmm0), kInvSqrt2 * (qpm - qpp),
               kInvSqrt2 * (bmp1 - bmm1), kInvSqrt2 * (bmp0 - bmm0), kInvSqrt2 * (bpm - bpp),
               nxb, nyb, nzb);
        sm.u.pde.Q_s[0 + k][cell]          = kInvSqrt2 * (nza - nzb);
        sm.u.pde.Q_s[6 + k][cell]          = kInvSqrt2 * (nza + nzb);
        sm.u.pde.Q_s[12 + 2 * k + 0][cell] = kInvSqrt2 * (nxa + nyb);
        sm.u.pde.Q_s[12 + 2 * k + 1][cell] = kInvSqrt2 * (nya + nxb);
        sm.u.pde.Q_s[24 + 2 * k + 0][cell] = kInvSqrt2 * (nxa - nyb);
        sm.u.pde.Q_s[24 + 2 * k + 1][cell] = kInvSqrt2 * (nya - nxb);
      }
    }
    __syncthreads();
  }

  // Save converged FP32 S* to out_S
  if (sm.t_out_S != nullptr && active) {
    float* out_S = sm.t_out_S;
    for (int k = gid; k < kP; k += 4) {
      const int a = 2 * k, b = 2 * k + 1;
      const float qpp = sm.u.pde.Q_s[0 + k][cell], qpm = sm.u.pde.Q_s[6 + k][cell];
      const float qmp0 = sm.u.pde.Q_s[12 + 2 * k + 0][cell], qmp1 = sm.u.pde.Q_s[12 + 2 * k + 1][cell];
      const float qmm0 = sm.u.pde.Q_s[24 + 2 * k + 0][cell], qmm1 = sm.u.pde.Q_s[24 + 2 * k + 1][cell];
      out_S[(3 * a + 0) * kN + cell] = kInvSqrt2 * (qmp0 + qmm0);
      out_S[(3 * a + 1) * kN + cell] = kInvSqrt2 * (qmp1 + qmm1);
      out_S[(3 * a + 2) * kN + cell] = kInvSqrt2 * (qpm + qpp);
      out_S[(3 * b + 0) * kN + cell] = kInvSqrt2 * (qmp1 - qmm1);
      out_S[(3 * b + 1) * kN + cell] = kInvSqrt2 * (qmp0 - qmm0);
      out_S[(3 * b + 2) * kN + cell] = kInvSqrt2 * (qpm - qpp);
    }
  }

  // Final Field(S*) -> Bf_q
  {
    const DevWeightsS7* wp = w;
    asm volatile("" : "+l"(wp));
    DevicePdeFieldIrrepS7<kS>(wp, sm, wid, lane, gid, cell, active);
  }

  // ---------------------------------------------------------------------------
  // 2. Exact C2 x sigma Stem (De_h=40 -> 20/thread, Do_h=16 -> 8/thread!)
  // ---------------------------------------------------------------------------
  float u_e[20] = {};
  float u_o[8] = {};
  {
    const DevWeightsS7* ws = w;
    asm volatile("" : "+l"(ws));
    if (active && gid < 2) {
      const int r_c = cell / kS, c_c = cell % kS;
      const uint8_t t = sm.ct_s[cell];
      const float e_tb = (r_c == 0 || r_c == kS - 1) ? 1.0f : 0.0f;
      const float e_lr = (c_c == 0 || c_c == kS - 1) ? 1.0f : 0.0f;
      const int fbase = gid * kFpp;
#pragma unroll 1
      for (int k = 0; k < kP; ++k) {
        const float qpp = sm.u.pde.Q_s[0 + k][cell], qpm = sm.u.pde.Q_s[6 + k][cell];
        const float qmp0 = sm.u.pde.Q_s[12 + 2 * k + 0][cell], qmp1 = sm.u.pde.Q_s[12 + 2 * k + 1][cell];
        const float qmm0 = sm.u.pde.Q_s[24 + 2 * k + 0][cell], qmm1 = sm.u.pde.Q_s[24 + 2 * k + 1][cell];
        const float bpp = sm.u.pde.Bf_q[0 + k][cell], bpm = sm.u.pde.Bf_q[6 + k][cell];
        const float bmp0 = sm.u.pde.Bf_q[12 + 2 * k + 0][cell], bmp1 = sm.u.pde.Bf_q[12 + 2 * k + 1][cell];
        const float bmm0 = sm.u.pde.Bf_q[24 + 2 * k + 0][cell], bmm1 = sm.u.pde.Bf_q[24 + 2 * k + 1][cell];
        const float sa_x = kInvSqrt2 * (qmp0 + qmm0), sa_y = kInvSqrt2 * (qmp1 + qmm1), sa_z = kInvSqrt2 * (qpm + qpp);
        const float sb_x = kInvSqrt2 * (qmp1 - qmm1), sb_y = kInvSqrt2 * (qmp0 - qmm0), sb_z = kInvSqrt2 * (qpm - qpp);
        const float ba_x = kInvSqrt2 * (bmp0 + bmm0), ba_y = kInvSqrt2 * (bmp1 + bmm1), ba_z = kInvSqrt2 * (bpm + bpp);
        const float bb_x = kInvSqrt2 * (bmp1 - bmm1), bb_y = kInvSqrt2 * (bmp0 - bmm0), bb_z = kInvSqrt2 * (bpm - bpp);
        const float tqa_x = sa_y * ba_z - sa_z * ba_y, tqa_y = sa_z * ba_x - sa_x * ba_z, tqa_z = sa_x * ba_y - sa_y * ba_x;
        const float tqb_x = sb_y * bb_z - sb_z * bb_y, tqb_y = sb_z * bb_x - sb_x * bb_z, tqb_z = sb_x * bb_y - sb_y * bb_x;
        const float sba = sa_x * ba_x + sa_y * ba_y + sa_z * ba_z;
        const float sbb = sb_x * bb_x + sb_y * bb_y + sb_z * bb_z;
        const float q1a = sa_x * sa_x - sa_y * sa_y, q1b = sb_x * sb_x - sb_y * sb_y;
        const float q2a = 2.0f * sa_x * sa_y, q2b = 2.0f * sb_x * sb_y;
        const float tn2a = tqa_x * tqa_x + tqa_y * tqa_y + tqa_z * tqa_z;
        const float tn2b = tqb_x * tqb_x + tqb_y * tqb_y + tqb_z * tqb_z;
        if (gid == 0) {
          sm.u.pde.ws.stem_f[fbase + 0 * kP + k][cell] = qpp;
          sm.u.pde.ws.stem_f[fbase + 1 * kP + k][cell] = bpp;
          sm.u.pde.ws.stem_f[fbase + 2 * kP + k][cell] = kInvSqrt2 * (sba + sbb);
          sm.u.pde.ws.stem_f[fbase + 3 * kP + k][cell] = kInvSqrt2 * (q1a - q1b);
          sm.u.pde.ws.stem_f[fbase + 4 * kP + k][cell] = kInvSqrt2 * (q2a + q2b);
          sm.u.pde.ws.stem_f[fbase + 5 * kP + k][cell] = kInvSqrt2 * (tn2a + tn2b);
        } else {
          sm.u.pde.ws.stem_f[fbase + 0 * kP + k][cell] = qpm;
          sm.u.pde.ws.stem_f[fbase + 1 * kP + k][cell] = bpm;
          sm.u.pde.ws.stem_f[fbase + 2 * kP + k][cell] = kInvSqrt2 * (sba - sbb);
          sm.u.pde.ws.stem_f[fbase + 3 * kP + k][cell] = kInvSqrt2 * (q1a + q1b);
          sm.u.pde.ws.stem_f[fbase + 4 * kP + k][cell] = kInvSqrt2 * (q2a - q2b);
          sm.u.pde.ws.stem_f[fbase + 5 * kP + k][cell] = kInvSqrt2 * (tn2a - tn2b);
        }
      }
      if (gid == 0) {
        sm.u.pde.ws.stem_f[fbase + 36][cell] = (t != 2) ? 1.0f : 0.0f;
        sm.u.pde.ws.stem_f[fbase + 37][cell] = (t == 2) ? 1.0f : 0.0f;
        sm.u.pde.ws.stem_f[fbase + 38][cell] = e_tb + e_lr;
      } else {
        sm.u.pde.ws.stem_f[fbase + 36][cell] = (t == 0) ? 1.0f : (t == 1 ? -1.0f : 0.0f);
        sm.u.pde.ws.stem_f[fbase + 37][cell] = e_tb - e_lr;
      }
    }
    __syncthreads();

    if (active) {
      const int o_base = (gid & 1) * 20;
      if (gid < 2) {
#pragma unroll
        for (int o = 0; o < 20; ++o) u_e[o] = __ldg(&ws->st_bpp[o_base + o]);
#pragma unroll 1
        for (int k = 0; k < kFpp; ++k) {
          const float fk = sm.u.pde.ws.stem_f[k][cell];
#pragma unroll
          for (int o = 0; o < 20; ++o) u_e[o] = fmaf(__ldg(&ws->st_Wpp[o_base + o][k]), fk, u_e[o]);
        }
      } else {
#pragma unroll 1
        for (int k = 0; k < kFpm; ++k) {
          const float fk = sm.u.pde.ws.stem_f[kFpp + k][cell];
#pragma unroll
          for (int o = 0; o < 20; ++o) u_e[o] = fmaf(__ldg(&ws->st_Wpm[o_base + o][k]), fk, u_e[o]);
        }
      }
    }
    __syncthreads();

    if (active && gid < 2) {
      const int r_c = cell / kS, c_c = cell % kS;
      const float o_tb = float(r_c == 0) - float(r_c == kS - 1);
      const float o_lr = float(c_c == 0) - float(c_c == kS - 1);
      const int fbase = gid * kFmp;
#pragma unroll 1
      for (int k = 0; k < kP; ++k) {
        const float qpp = sm.u.pde.Q_s[0 + k][cell], qpm = sm.u.pde.Q_s[6 + k][cell];
        const float qmp0 = sm.u.pde.Q_s[12 + 2 * k + 0][cell], qmp1 = sm.u.pde.Q_s[12 + 2 * k + 1][cell];
        const float qmm0 = sm.u.pde.Q_s[24 + 2 * k + 0][cell], qmm1 = sm.u.pde.Q_s[24 + 2 * k + 1][cell];
        const float bpp = sm.u.pde.Bf_q[0 + k][cell], bpm = sm.u.pde.Bf_q[6 + k][cell];
        const float bmp0 = sm.u.pde.Bf_q[12 + 2 * k + 0][cell], bmp1 = sm.u.pde.Bf_q[12 + 2 * k + 1][cell];
        const float bmm0 = sm.u.pde.Bf_q[24 + 2 * k + 0][cell], bmm1 = sm.u.pde.Bf_q[24 + 2 * k + 1][cell];
        const float sa_x = kInvSqrt2 * (qmp0 + qmm0), sa_y = kInvSqrt2 * (qmp1 + qmm1), sa_z = kInvSqrt2 * (qpm + qpp);
        const float sb_x = kInvSqrt2 * (qmp1 - qmm1), sb_y = kInvSqrt2 * (qmp0 - qmm0), sb_z = kInvSqrt2 * (qpm - qpp);
        const float ba_x = kInvSqrt2 * (bmp0 + bmm0), ba_y = kInvSqrt2 * (bmp1 + bmm1), ba_z = kInvSqrt2 * (bpm + bpp);
        const float bb_x = kInvSqrt2 * (bmp1 - bmm1), bb_y = kInvSqrt2 * (bmp0 - bmm0), bb_z = kInvSqrt2 * (bpm - bpp);
        const float tqa_x = sa_y * ba_z - sa_z * ba_y, tqa_y = sa_z * ba_x - sa_x * ba_z;
        const float tqb_x = sb_y * bb_z - sb_z * bb_y, tqb_y = sb_z * bb_x - sb_x * bb_z;
        if (gid == 0) {
          sm.u.pde.ws.stem_f[fbase + 0 * kP + k][cell] = qmp0;
          sm.u.pde.ws.stem_f[fbase + 1 * kP + k][cell] = qmp1;
          sm.u.pde.ws.stem_f[fbase + 2 * kP + k][cell] = bmp0;
          sm.u.pde.ws.stem_f[fbase + 3 * kP + k][cell] = bmp1;
          sm.u.pde.ws.stem_f[fbase + 4 * kP + k][cell] = kInvSqrt2 * (tqa_x + tqb_y);
          sm.u.pde.ws.stem_f[fbase + 5 * kP + k][cell] = kInvSqrt2 * (tqa_y + tqb_x);
        } else {
          sm.u.pde.ws.stem_f[fbase + 0 * kP + k][cell] = qmm0;
          sm.u.pde.ws.stem_f[fbase + 1 * kP + k][cell] = qmm1;
          sm.u.pde.ws.stem_f[fbase + 2 * kP + k][cell] = bmm0;
          sm.u.pde.ws.stem_f[fbase + 3 * kP + k][cell] = bmm1;
          sm.u.pde.ws.stem_f[fbase + 4 * kP + k][cell] = kInvSqrt2 * (tqa_x - tqb_y);
          sm.u.pde.ws.stem_f[fbase + 5 * kP + k][cell] = kInvSqrt2 * (tqa_y - tqb_x);
        }
      }
      sm.u.pde.ws.stem_f[fbase + 36][cell] = (gid == 0) ? (o_tb + o_lr) : (o_tb - o_lr);
    }
    __syncthreads();

    if (active) {
      const int o_base = (gid & 1) * 8;
      if (gid < 2) {
#pragma unroll 1
        for (int k = 0; k < kFmp; ++k) {
          const float fk = sm.u.pde.ws.stem_f[k][cell];
#pragma unroll
          for (int o = 0; o < 8; ++o) u_o[o] = fmaf(__ldg(&ws->st_Wmp[o_base + o][k]), fk, u_o[o]);
        }
      } else {
#pragma unroll 1
        for (int k = 0; k < kFmm; ++k) {
          const float fk = sm.u.pde.ws.stem_f[kFmp + k][cell];
#pragma unroll
          for (int o = 0; o < 8; ++o) u_o[o] = fmaf(__ldg(&ws->st_Wmm[o_base + o][k]), fk, u_o[o]);
        }
      }
    }
  }
  __syncthreads();  // PdeMem is now 100% DEAD -> switch union to FP16 CatMem!

  // Helper lambdas to load/store ExactXAXB warm state (x_ch_off = 0 -> X_A, kDtot -> X_B)
  auto load_warm_init_X = [&](int x_ch_off) {
    const int br_g = gid >> 1;
    const int half_g = gid & 1;
    const int e_ch = br_g * kDeh + half_g * 20;
    const int o_ch = kDe + br_g * kDoh + half_g * 8;
    if (active) {
      const int r_c = cell / kS, c_c = cell % kS;
      const bool map_opp = (sm.t_map_opp != 0);
      const PoolX* init_X = reinterpret_cast<const PoolX*>(sm.t_init_X) + size_t(x_ch_off) * kN;
      const int s_cell = map_opp ? (c_c * kS + r_c) : cell;
      const float sgn = (map_opp && br_g == 1) ? -1.0f : 1.0f;
#pragma unroll
      for (int i = 0; i < 20; ++i) {
        const int sw = SwizH(cell, e_ch + i);
        sm.u.cat.X_s[cell][sw] = __float2half_rn(sgn * LoadElem(init_X + (e_ch + i) * kN + s_cell));
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int sw = SwizH(cell, o_ch + i);
        sm.u.cat.X_s[cell][sw] = __float2half_rn(sgn * LoadElem(init_X + (o_ch + i) * kN + s_cell));
      }
    }
  };
  auto save_out_X = [&](int x_ch_off) {
    if (sm.t_out_X != nullptr && active) {
      PoolX* out_X = reinterpret_cast<PoolX*>(sm.t_out_X) + size_t(x_ch_off) * kN;
      const int c_beg = gid * 28;
#pragma unroll 1
      for (int dc = 0; dc < 28; ++dc) {
        const int ch = c_beg + dc;
        StoreElem(out_X + size_t(ch) * kN + cell, __half2float(sm.u.cat.X_s[cell][SwizH(cell, ch)]));
      }
    }
  };

  // ---------------------------------------------------------------------------
  // 3. Initialize swizzled FP16 X_s[128][112] & u_s[128][112]
  // ---------------------------------------------------------------------------
  {
    const int br_g = gid >> 1;
    const int half_g = gid & 1;
    const int e_ch = br_g * kDeh + half_g * 20;
    const int o_ch = kDe + br_g * kDoh + half_g * 8;
    if (active) {
      if (sm.t_is_warm == 0) {
#pragma unroll
        for (int i = 0; i < 20; ++i) {
          const __half hv = __float2half_rn(u_e[i]);
          const int sw = SwizH(cell, e_ch + i);
          sm.u.cat.u_s[cell][sw] = hv;
          sm.u.cat.X_s[cell][sw] = hv;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const __half hv = __float2half_rn(u_o[i]);
          const int sw = SwizH(cell, o_ch + i);
          sm.u.cat.u_s[cell][sw] = hv;
          sm.u.cat.X_s[cell][sw] = hv;
        }
      } else {
#pragma unroll
        for (int i = 0; i < 20; ++i) {
          sm.u.cat.u_s[cell][SwizH(cell, e_ch + i)] = __float2half_rn(u_e[i]);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          sm.u.cat.u_s[cell][SwizH(cell, o_ch + i)] = __float2half_rn(u_o[i]);
        }
        load_warm_init_X(0);  // Stage 2A starts from X_A_parent!
      }
    } else {
      uint32_t* xu = reinterpret_cast<uint32_t*>(sm.u.cat.X_s[cell]);
      uint32_t* uu = reinterpret_cast<uint32_t*>(sm.u.cat.u_s[cell]);
      const int h2_beg = gid * 14;
#pragma unroll
      for (int i = 0; i < 14; ++i) {
        xu[h2_beg + i] = 0u;
        uu[h2_beg + i] = 0u;
      }
    }
  }
  __syncthreads();

  // ---------------------------------------------------------------------------
  // 4. Dual-Stage Untied ExactXAXB Coupled Cascade (Stage 2A -> Stage 2B, 0 extra SMEM!)
  // ---------------------------------------------------------------------------
  {
    const int kc_a = sm.t_kc & 0xFF;
    const int kc_b = (sm.t_kc >> 8) & 0xFF;
    const bool is_warm = (sm.t_is_warm != 0);

    // Stage 2A: init = u_stem (cold) / X_A_parent (warm), anchor = u_stem -> X_A_child
    if (kc_a > 0) {
      DeviceRunCatcherStageS7<kS>(w, sm, 0, kc_a, is_warm, tid, wid, lane, gid, cell, active);
    }
    // Save converged X_A_child into out_X[0 .. 112*kN) (ExactXAXB!)
    save_out_X(0);

    // Cascade Transition:
    //   1) Copy X_A_child into u_s as Stage 2B's anchor (when kc_a > 0 && kc_b > 0)
    //   2) On warm start, load X_B_parent (from L2/pool offset +112*kN!) into X_s!
    //      On cold start, X_s is ALREADY X_A_child == u_s!
    if (kc_a > 0 && kc_b > 0) {
      const int c_h2 = tid & 63;
      const int r_off = tid >> 6;
      if (c_h2 < 56) {
#pragma unroll 1
        for (int r = r_off; r < kN; r += 8) {
          const int sw = SwizH2(r, c_h2);
          reinterpret_cast<uint32_t*>(sm.u.cat.u_s[r])[sw] =
              reinterpret_cast<const uint32_t*>(sm.u.cat.X_s[r])[sw];
        }
      }
      if (is_warm) {
        __syncthreads();
        load_warm_init_X(kDtot);  // Stage 2B starts from X_B_parent!
      }
      __syncthreads();
    } else if (kc_a == 0 && kc_b > 0 && is_warm) {
      load_warm_init_X(kDtot);
      __syncthreads();
    }

    // Stage 2B:
    //   Cold: init=X_A_child, anchor=X_A_child (skip tether at t=0!)
    //   Warm: init=X_B_parent, anchor=X_A_child (tether all t>=0!)
    if (kc_b > 0) {
      DeviceRunCatcherStageS7<kS>(w, sm, 1, kc_b, is_warm, tid, wid, lane, gid, cell, active);
    }
    // Save converged X_B_child into out_X[112*kN .. 224*kN) (ExactXAXB!)
    save_out_X(kDtot);
  }

  // ---------------------------------------------------------------------------
  // 5. Final RmsNorm & Upgraded Pruned Readout (Pr=32, FP16 h_wv/h_wm/p_w!)
  // ---------------------------------------------------------------------------
  DeviceComputeInvRmsS7<kS>(sm, gid, cell, active);
  {
    const DevWeightsS7* wr = w;
    asm volatile("" : "+l"(wr));
    constexpr float kInvN = 1.0f / float(kN);
    const int j0 = lane * 4;
    float* z_s = sm.u.cat.scr.ro.z_s;

    {
      const float4 r4 = LdF4(&sm.inv_rms[j0]);
#pragma unroll 1
      for (int c = wid; c < kDtot; c += 16) {
        const float g = c_ws7.gf[c];
        const float v0 = (j0 + 0 < kN) ? (__half2float(sm.u.cat.X_s[j0 + 0][SwizH(j0 + 0, c)]) * r4.x * g) : 0.0f;
        const float v1 = (j0 + 1 < kN) ? (__half2float(sm.u.cat.X_s[j0 + 1][SwizH(j0 + 1, c)]) * r4.y * g) : 0.0f;
        const float v2 = (j0 + 2 < kN) ? (__half2float(sm.u.cat.X_s[j0 + 2][SwizH(j0 + 2, c)]) * r4.z * g) : 0.0f;
        const float v3 = (j0 + 3 < kN) ? (__half2float(sm.u.cat.X_s[j0 + 3][SwizH(j0 + 3, c)]) * r4.w * g) : 0.0f;
        float s1 = (v0 + v1) + (v2 + v3);
        float s2 = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          s1 += __shfl_down_sync(0xFFFFFFFFu, s1, off);
          s2 += __shfl_down_sync(0xFFFFFFFFu, s2, off);
        }
        if (lane == 0) {
          if (c < kDe) {
            z_s[c] = s1 * kInvN;
            z_s[kDe + c] = sqrtf(s2 * kInvN + 1e-6f);
          } else {
            z_s[2 * kDe + (c - kDe)] = sqrtf(s2 * kInvN + 1e-6f);
          }
        }
      }
    }
    if (wid == 15) {
      float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        if (j0 + s < kN) {
          const uint8_t t = sm.ct_s[j0 + s];
          c0 += (t == 0) ? 1.0f : 0.0f;
          c1 += (t == 1) ? 1.0f : 0.0f;
          c2 += (t == 2) ? 1.0f : 0.0f;
        }
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        c0 += __shfl_down_sync(0xFFFFFFFFu, c0, off);
        c1 += __shfl_down_sync(0xFFFFFFFFu, c1, off);
        c2 += __shfl_down_sync(0xFFFFFFFFu, c2, off);
      }
      if (lane == 0) {
        z_s[2 * kDe + kDo + 0] = c0 * kInvN;
        z_s[2 * kDe + kDo + 1] = c1 * kInvN;
        z_s[2 * kDe + kDo + 2] = c2 * kInvN;
      }
    }
    __syncthreads();

    // Full warp 0 computes vz_s[0..31] (100% warp occupancy!)
    if (tid < kPr) {
      float acc = 0.0f;
      for (int c = 0; c < kZ; ++c) acc = fmaf(__ldg(&wr->p_V[tid][c]), z_s[c], acc);
      sm.vz_s[tid] = acc;
    }
    __syncthreads();

    if (tid < kDe) {
      float acc = c_ws7.p_w[tid];
#pragma unroll 4
      for (int r = 0; r < kPr; ++r) acc = fmaf(sm.vz_s[r], __ldg(&wr->p_U[r][tid]), acc);
      sm.p_eff[tid] = acc * c_ws7.gf[tid];
    }
    __syncthreads();

    if (gid == 0) {
      float lg = 0.0f;
      if (active) {
        const uint32_t* xu = reinterpret_cast<const uint32_t*>(sm.u.cat.X_s[cell]);
#pragma unroll 1
        for (int h2 = 0; h2 < kDe / 2; ++h2) {
          const float2 xv = UnpackH2(xu[SwizH2(cell, h2)]);
          lg = fmaf(sm.p_eff[h2 * 2 + 0], xv.x, fmaf(sm.p_eff[h2 * 2 + 1], xv.y, lg));
        }
        lg = fmaf(lg, sm.inv_rms[cell], c_ws7.p_b);
        if (!softmax_out) {
          logits_out[size_t(bid) * kN + cell] = lg;
        }
      }
      sm.u.cat.scr.ro.pol_p[cell] = lg;
    }
    __syncthreads();

    if (wid == 0) {
      const float4 lg4 = LdF4(&sm.u.cat.scr.ro.pol_p[j0]);
      const bool any_emp = (z_s[2 * kDe + kDo + 2] > 0.0f);
      const bool e0 = (j0 + 0 < kN) && (!any_emp || sm.ct_s[j0 + 0] == 2);
      const bool e1 = (j0 + 1 < kN) && (!any_emp || sm.ct_s[j0 + 1] == 2);
      const bool e2 = (j0 + 2 < kN) && (!any_emp || sm.ct_s[j0 + 2] == 2);
      const bool e3 = (j0 + 3 < kN) && (!any_emp || sm.ct_s[j0 + 3] == 2);
      float mx = -1e30f;
      if (e0) mx = fmaxf(mx, lg4.x);
      if (e1) mx = fmaxf(mx, lg4.y);
      if (e2) mx = fmaxf(mx, lg4.z);
      if (e3) mx = fmaxf(mx, lg4.w);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
      const float p0 = e0 ? FastExp2((lg4.x - mx) * kLog2E) : 0.0f;
      const float p1 = e1 ? FastExp2((lg4.y - mx) * kLog2E) : 0.0f;
      const float p2 = e2 ? FastExp2((lg4.z - mx) * kLog2E) : 0.0f;
      const float p3 = e3 ? FastExp2((lg4.w - mx) * kLog2E) : 0.0f;
      float zsum = (p0 + p1) + (p2 + p3);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) zsum += __shfl_xor_sync(0xFFFFFFFFu, zsum, off);
      const float inv = 1.0f / fmaxf(zsum, 1e-12f);
      const float n0 = p0 * inv, n1 = p1 * inv, n2 = p2 * inv, n3 = p3 * inv;
      if (softmax_out) {
        float* lg_out = logits_out + size_t(bid) * kN;
        if (j0 + 0 < kN) lg_out[j0 + 0] = n0;
        if (j0 + 1 < kN) lg_out[j0 + 1] = n1;
        if (j0 + 2 < kN) lg_out[j0 + 2] = n2;
        if (j0 + 3 < kN) lg_out[j0 + 3] = n3;
      }
      StF4(&sm.u.cat.scr.ro.pol_p[j0], make_float4(n0, n1, n2, n3));
    }
    __syncthreads();

    {
      const float4 p4 = LdF4(&sm.u.cat.scr.ro.pol_p[j0]);
      const float4 r4p = LdF4(&sm.inv_rms[j0]);
      const float pr0 = p4.x * r4p.x, pr1 = p4.y * r4p.y, pr2 = p4.z * r4p.z, pr3 = p4.w * r4p.w;
#pragma unroll 1
      for (int c = wid; c < kDe; c += 16) {
        const float x0 = (j0 + 0 < kN) ? __half2float(sm.u.cat.X_s[j0 + 0][SwizH(j0 + 0, c)]) : 0.0f;
        const float x1 = (j0 + 1 < kN) ? __half2float(sm.u.cat.X_s[j0 + 1][SwizH(j0 + 1, c)]) : 0.0f;
        const float x2 = (j0 + 2 < kN) ? __half2float(sm.u.cat.X_s[j0 + 2][SwizH(j0 + 2, c)]) : 0.0f;
        const float x3 = (j0 + 3 < kN) ? __half2float(sm.u.cat.X_s[j0 + 3][SwizH(j0 + 3, c)]) : 0.0f;
        float s = c_ws7.gf[c] * (pr0 * x0 + pr1 * x1 + pr2 * x2 + pr3 * x3);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, off);
        if (lane == 0) z_s[kDe + c] = s;
      }
    }
    __syncthreads();

    if (tid == 32) {
      float sv = c_ws7.h_bv;
      for (int c = 0; c < kZval; ++c) sv = fmaf(c_ws7.h_wv[c], z_s[c], sv);
      values_out[bid] = FastTanh(sv);
    } else if (tid == 64 && margins_out != nullptr) {
      float sm_ = c_ws7.h_bm;
      for (int c = 0; c < kZval; ++c) sm_ = fmaf(c_ws7.h_wm[c], z_s[c], sm_);
      margins_out[bid] = FastTanh(sm_);
    }
  }
}

void BuildNbTableS7(int S, uint8_t (&dst_nb)[12][128]) {
  const int N = S * S;
  for (int d = 0; d < 12; ++d)
    for (int i = 0; i < 128; ++i) dst_nb[d][i] = uint8_t(N);
  for (int p = 0; p < pdec3::kHalf; ++p) {
    for (int r = 0; r < S; ++r) {
      for (int c = 0; c < S; ++c) {
        const int i = r * S + c;
        int r2 = r + pdec3::kDr[p], c2 = c + pdec3::kDc[p];
        if (r2 >= 0 && r2 < S && c2 >= 0 && c2 < S) dst_nb[p][i] = uint8_t(r2 * S + c2);
        r2 = r - pdec3::kDr[p]; c2 = c - pdec3::kDc[p];
        if (r2 >= 0 && r2 < S && c2 >= 0 && c2 < S) dst_nb[6 + p][i] = uint8_t(r2 * S + c2);
      }
    }
  }
}

// Reconstruct Stage-1 PDE pdec3::Model directly from s7train flat params (zero loader dependency!)
void BuildStage1ModelFromS7Params(const std::vector<float>& params, pdec3::Model& mdl) {
  mdl = pdec3::Model{};
  mdl.cfg.hs = kHs;
  mdl.cfg.m_on = kMon;
  mdl.cfg.dt = s7train::kS7Dt;

  auto get_vec = [&](s7train::ParamId id) {
    const auto& sp = s7train::S7Param(id);
    return std::vector<float>(params.begin() + sp.offset, params.begin() + sp.offset + sp.numel);
  };

  std::vector<double> sg(kD), Rs(size_t(kD) * kD, 0.0);
  for (int a = 0; a < kHs; ++a) {
    sg[3 * a + 0] = -1.0; sg[3 * a + 1] = -1.0; sg[3 * a + 2] = 1.0;
  }
  for (int k = 0; k < kP; ++k) {
    const int a = 2 * k, b = 2 * k + 1;
    Rs[size_t(3 * a + 0) * kD + 3 * b + 1] = 1.0;
    Rs[size_t(3 * a + 1) * kD + 3 * b + 0] = 1.0;
    Rs[size_t(3 * a + 2) * kD + 3 * b + 2] = -1.0;
    Rs[size_t(3 * b + 0) * kD + 3 * a + 1] = 1.0;
    Rs[size_t(3 * b + 1) * kD + 3 * a + 0] = 1.0;
    Rs[size_t(3 * b + 2) * kD + 3 * a + 2] = -1.0;
  }
  auto Ps = [&](const std::vector<double>& X) {
    std::vector<double> T(size_t(kD) * kD, 0.0), Out(size_t(kD) * kD, 0.0);
    for (int i = 0; i < kD; ++i)
      for (int k = 0; k < kD; ++k) if (Rs[size_t(i) * kD + k] != 0.0)
        for (int j = 0; j < kD; ++j) T[size_t(i) * kD + j] += Rs[size_t(i) * kD + k] * X[size_t(k) * kD + j];
    for (int i = 0; i < kD; ++i)
      for (int k = 0; k < kD; ++k) if (T[size_t(i) * kD + k] != 0.0)
        for (int j = 0; j < kD; ++j) Out[size_t(i) * kD + j] += T[size_t(i) * kD + k] * Rs[size_t(k) * kD + j];
    return Out;
  };
  const auto Qir = pdec4load::BuildSpinIrrepQ(kHs);

  auto SA = pdec4load::AssembleSymC2(Qir, kP, kD, get_vec(s7train::P_pde_SA_EE), get_vec(s7train::P_pde_SA_OO));
  auto SB = pdec4load::AssembleSymC2S(Qir, kP, kD, get_vec(s7train::P_pde_SB_pp), get_vec(s7train::P_pde_SB_pm),
                                      get_vec(s7train::P_pde_SB_mp), get_vec(s7train::P_pde_SB_mm));
  auto SC = pdec4load::AssembleSymC2S(Qir, kP, kD, get_vec(s7train::P_pde_SC_pp), get_vec(s7train::P_pde_SC_pm),
                                      get_vec(s7train::P_pde_SC_mp), get_vec(s7train::P_pde_SC_mm));
  auto SD = pdec4load::AssembleSymC2(Qir, kP, kD, get_vec(s7train::P_pde_SD_EE), get_vec(s7train::P_pde_SD_OO));
  auto AR1 = pdec4load::AssembleDM(Qir, kP, kD, get_vec(s7train::P_pde_dm_r1), false);
  auto BB2 = pdec4load::AssembleDM(Qir, kP, kD, get_vec(s7train::P_pde_dm_b2), true);
  auto add = [](const std::vector<double>& A, const std::vector<double>& B) {
    std::vector<double> R(A.size());
    for (size_t i = 0; i < A.size(); ++i) R[i] = A[i] + B[i];
    return R;
  };
  mdl.W.assign(size_t(6) * kD * kD, 0.0f);
  auto store_W = [&](int idx, const std::vector<double>& M) {
    float* dst = &mdl.W[size_t(idx) * kD * kD];
    for (int i = 0; i < kD * kD; ++i) dst[i] = float(M[i]);
  };
  store_W(0, add(SA, AR1));
  store_W(1, add(Ps(SA), AR1));
  store_W(2, SB);
  store_W(3, SC);
  store_W(4, add(SD, BB2));
  store_W(5, add(Ps(SD), BB2));

  auto Am = pdec4load::AssembleSymC2(Qir, kP, kD, get_vec(s7train::P_pde_Am_EE), get_vec(s7train::P_pde_Am_OO));
  auto Ao = Ps(Am);
  auto Ae = pdec4load::AssembleSymC2S(Qir, kP, kD, get_vec(s7train::P_pde_Ae_pp), get_vec(s7train::P_pde_Ae_pm),
                                      get_vec(s7train::P_pde_Ae_mp), get_vec(s7train::P_pde_Ae_mm));
  mdl.Ast.assign(size_t(3) * kD * kD, 0.0f);
  auto store_A = [&](int idx, const std::vector<double>& M) {
    float* dst = &mdl.Ast[size_t(idx) * kD * kD];
    for (int i = 0; i < kD * kD; ++i) dst[i] = float(M[i]);
  };
  store_A(0, Am); store_A(1, Ao); store_A(2, Ae);

  auto bT = get_vec(s7train::P_pde_bT);
  std::vector<double> T(kD, 0.0);
  for (int a = 0; a < kHs; ++a) {
    const double x = bT[3 * a + 0], y = bT[3 * a + 1], z = bT[3 * a + 2];
    const double inv = 1.0 / std::sqrt(x * x + y * y + z * z + 1e-12);
    T[3 * a + 0] = x * inv; T[3 * a + 1] = y * inv; T[3 * a + 2] = z * inv;
  }
  mdl.bsp.assign(size_t(4) * kD, 0.0f);
  for (int i = 0; i < kD; ++i) {
    mdl.bsp[0 * kD + i] = float(T[i]);
    mdl.bsp[1 * kD + i] = float(sg[i] * T[i]);
    double li = 0.0;
    for (int j = 0; j < kD; ++j) li += Rs[size_t(i) * kD + j] * T[j];
    mdl.bsp[2 * kD + i] = float(li);
    mdl.bsp[3 * kD + i] = float(sg[i] * li);
  }
  auto hz = get_vec(s7train::P_pde_hz);
  auto om = get_vec(s7train::P_pde_om);
  auto gam = get_vec(s7train::P_pde_gam);
  mdl.hvec.assign(kD, 0.0f);
  mdl.om.resize(kHs);
  mdl.gam.resize(kHs);
  for (int k = 0; k < kP; ++k) {
    mdl.hvec[3 * (2 * k) + 2] = hz[k];
    mdl.hvec[3 * (2 * k + 1) + 2] = hz[k];
    mdl.om[2 * k] = mdl.om[2 * k + 1] = om[k];
    const float g = float(pdec4load::Softplus64(double(gam[k])) + 1e-4);
    mdl.gam[2 * k] = mdl.gam[2 * k + 1] = g;
  }
}

double FlopsStrip7(int R, int C, int K_pde, int K_cat_tot) {
  const double N = double(R * C);
  const double irrep_macs = 2.0 * kP * (11.0 * kP) + 2.0 * (2.0 * kP) * (16.0 * kP);
  const double wh_macs = 2.0 * kMon * (6.0 * kP);
  const double pde_total = double(K_pde + 1) * 2.0 * N * (irrep_macs + wh_macs + 24.0 * kHs);
  const double stem_total = 2.0 * N * (kDeh * (kFpp + kFpm) + kDoh * (kFmp + kFmm) + 18.0 * kP) +
                            2.0 * N * 18.0 * kHs;
  const double in_pw_e = double(kDeh + kDo);
  const double in_pw_o = double(kDoh + kDe);
  const double loc_macs = N * (kDtot * 11.0 + 2.0 * kDeh * in_pw_e + 2.0 * kDoh * in_pw_o);
  const double att_proj = N * (2.0 * kHp * kDh * kDe + kHp * kDve * kDe + kDe * kHp * kDve);
  const double att_core = 2.0 * kHp * N * N * (kDh + kDve);
  const double se_macs = 2.0 * double(kSeR) * kCpp + 2.0 * kSePmR * kDeh;
  const double mlp_even = N * (3.0 * kMe * kDe);
  const double mlp_odd = N * (kMo * kDe + 2.0 * kMo * kDo);
  const double mlp_oo = N * (2.0 * kMoo * kDo + kMoo * kDe);
  const double mlp_phi4 = N * (2.0 * kMe * kDe + kMo * kDe + kMo * kDo);
  const double cat_total = 2.0 * double(K_cat_tot) * (loc_macs + att_proj + att_core +
                                                      se_macs + mlp_even + mlp_odd + mlp_oo + mlp_phi4);
  const double rd_total = 2.0 * (N * kDe + kPr * (kDe + kZ) + N * kDe);
  return pde_total + stem_total + cat_total + rd_total;
}

__global__ void k_s7_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2half_rn(src[i]);
}
__global__ void k_s7_f16_to_f32(const __half* __restrict__ src, float* __restrict__ dst, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __half2float(src[i]);
}

}  // namespace

// =============================================================================
// PdecS7GpuBackend::Impl
// =============================================================================
struct PdecS7GpuBackend::Impl {
  int max_batch = 1024;
  cudaStream_t stream = nullptr;
  DevWeightsS7* d_w = nullptr;

  uint8_t* d_ct[2] = {};
  uint8_t* h_ct[2] = {};
  BatchTask* d_tasks[2] = {};
  BatchTask* h_tasks[2] = {};
  float* d_logits[2] = {};
  float* h_logits[2] = {};
  float* d_values[2] = {};
  float* h_values[2] = {};
  cudaEvent_t done_ev[2] = {};
  float* d_margins = nullptr;
  float* h_margins = nullptr;

  float* d_init_flat = nullptr;
  float* d_out_flat = nullptr;
  int flat_state_cap = 0;

  uint8_t* d_pool = nullptr;
  size_t pool_slot_bytes = 0;
  float* d_tmp_x_f32 = nullptr;

  ~Impl() {
    for (int s = 0; s < 2; ++s) {
      if (done_ev[s]) cudaEventDestroy(done_ev[s]);
      if (d_ct[s]) cudaFree(d_ct[s]);
      if (h_ct[s]) cudaFreeHost(h_ct[s]);
      if (d_tasks[s]) cudaFree(d_tasks[s]);
      if (h_tasks[s]) cudaFreeHost(h_tasks[s]);
      if (d_logits[s]) cudaFree(d_logits[s]);
      if (h_logits[s]) cudaFreeHost(h_logits[s]);
      if (d_values[s]) cudaFree(d_values[s]);
      if (h_values[s]) cudaFreeHost(h_values[s]);
    }
    if (stream) cudaStreamDestroy(stream);
    if (d_w) cudaFree(d_w);
    if (d_margins) cudaFree(d_margins);
    if (h_margins) cudaFreeHost(h_margins);
    if (d_init_flat) cudaFree(d_init_flat);
    if (d_out_flat) cudaFree(d_out_flat);
    if (d_pool) cudaFree(d_pool);
    if (d_tmp_x_f32) cudaFree(d_tmp_x_f32);
  }
};

PdecS7GpuBackend::PdecS7GpuBackend(const std::string& model_path, int max_batch)
    : impl_(std::make_unique<Impl>()) {
  impl_->max_batch = std::max(1, max_batch);

  // Read file size + header floats cleanly + unpack ALL 144 tensors via s7train::LoadPdecS7RawParams!
  std::vector<float> params;
  s7train::LoadPdecS7RawParams(model_path.c_str(), params);

  int n_bytes_file = 0;
  float fc[8] = {s7train::kS7Dt, s7train::kS7EtaMin, s7train::kS7EtaMax, s7train::kS7Ls2Cap, s7train::kS7HuberA, 0, 0, 0};
  int32_t K_pde = s7train::kS7Kpde, Kw_pde = s7train::kS7Kwpde;
  int32_t K_cat = s7train::kS7Kcat, Kw_cat = s7train::kS7Kwcat;
  {
    std::ifstream f(model_path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("PdecS7GpuBackend: cannot reopen " + model_path);
    const std::streampos fsz = f.tellg();
    if (fsz < 16) throw std::runtime_error("PdecS7GpuBackend: truncated header in " + model_path);
    n_bytes_file = int(fsz);
    f.seekg(12);
    uint32_t ncfg = 0;
    f.read(reinterpret_cast<char*>(&ncfg), 4);
    if (!f || ncfg < 13u || ncfg > 4096u || size_t(ncfg) * 4 + 16 + sizeof(fc) > size_t(fsz)) {
      throw std::runtime_error("PdecS7GpuBackend: invalid header ncfg in " + model_path);
    }
    std::vector<int32_t> iv(ncfg);
    f.read(reinterpret_cast<char*>(iv.data()), std::streamsize(size_t(ncfg) * 4));
    f.read(reinterpret_cast<char*>(fc), sizeof(fc));
    if (!f) throw std::runtime_error("PdecS7GpuBackend: failed reading header in " + model_path);
    K_pde = iv[1]; Kw_pde = iv[2]; K_cat = iv[11]; Kw_cat = iv[12];
  }

  meta_.n_bytes_file = n_bytes_file;
  meta_.n_params = s7train::kS7TotalParams;
  meta_.K_pde = K_pde;
  meta_.K_cat = K_cat;
  meta_.Kw_pde = Kw_pde;
  meta_.Kw_cat = Kw_cat;
  meta_.hs = kHs;
  meta_.dh = kDh;
  meta_.d_pde = kS7D;
  meta_.d_tot = kS7Dtot;
  meta_.state_channels = kS7StateChannels;
  meta_.yukawa_attn = 1;
  meta_.val_pol_pool = 1;
  meta_.exact_grad_phi4 = 1;
  meta_.strip5_flags = s7train::kS7HeaderFlags;  // 26 (0b11010: bit4 = dual_stage_catcher!)
  meta_.flops_cold_11 = FlopsStrip7(11, 11, K_pde, K_cat);
  meta_.flops_w21_11 = FlopsStrip7(11, 11, Kw_pde, 2);  // warm(4, 1+1) [kc=2]
  meta_.flops_w22_11 = FlopsStrip7(11, 11, Kw_pde, 3);  // warm(4, 1+2) [kc=3]

  auto cw = std::make_unique<ConstWeightsS7>();
  std::memset(cw.get(), 0, sizeof(ConstWeightsS7));
  auto dw = std::make_unique<DevWeightsS7>();
  std::memset(dw.get(), 0, sizeof(DevWeightsS7));

  auto ptr = [&](s7train::ParamId id) -> const float* {
    return params.data() + s7train::S7Param(id).offset;
  };
  auto sptr = [&](int st, s7train::Stage2LocalId lid) -> const float* {
    return params.data() + s7train::S7StageParam(st, lid).offset;
  };

  // Stage-1 PDE Irrep packing
  pdec3::Model pde_mdl;
  BuildStage1ModelFromS7Params(params, pde_mdl);
  {
    IrrepPdePackedV6 ir;
    PackIrrepPdeWeightsV6(pde_mdl, ir);
    std::memcpy(cw->hvec_q, ir.hvec_q, sizeof(cw->hvec_q));
    std::memcpy(cw->Ast_q_ee, ir.Ast_q_ee, sizeof(cw->Ast_q_ee));
    std::memcpy(cw->Ast_q_oo, ir.Ast_q_oo, sizeof(cw->Ast_q_oo));
    for (int k = 0; k < kV6WirRows; ++k) {
      cw->W_ir[k] = make_float4(ir.W_ir[k][0], ir.W_ir[k][1], ir.W_ir[k][2], ir.W_ir[k][3]);
    }
  }
  const float dt = fc[0];
  for (int a = 0; a < kHs; ++a) {
    cw->wa[a] = dt * pde_mdl.om[a];
    cw->ga[a] = dt * pde_mdl.gam[a];
  }
  std::memcpy(cw->on_Wpp, ptr(s7train::P_on_Wpp), sizeof(cw->on_Wpp));
  std::memcpy(cw->on_Wpm, ptr(s7train::P_on_Wpm), sizeof(cw->on_Wpm));
  std::memcpy(cw->on_Wmp, ptr(s7train::P_on_Wmp), sizeof(cw->on_Wmp));
  std::memcpy(cw->on_Wmm, ptr(s7train::P_on_Wmm), sizeof(cw->on_Wmm));
  std::memcpy(cw->on_bocc, ptr(s7train::P_on_bocc), sizeof(cw->on_bocc));
  std::memcpy(cw->on_bemp, ptr(s7train::P_on_bemp), sizeof(cw->on_bemp));
  std::memcpy(cw->on_bsgn, ptr(s7train::P_on_bsgn), sizeof(cw->on_bsgn));
  const float* on_al = ptr(s7train::P_on_al);
  for (int r = 0; r < kMon; ++r) cw->on_al4[r] = 0.25f * on_al[r];

  BuildNbTableS7(11, dw->nb11);
  BuildNbTableS7(9, dw->nb9);
  BuildBbIrrepV6(pde_mdl, 11, dw->Bb11_q);
  BuildBbIrrepV6(pde_mdl, 9, dw->Bb9_q);

  // Stem
  std::memcpy(dw->st_Wpp, ptr(s7train::P_st_Wpp), sizeof(dw->st_Wpp));
  std::memcpy(dw->st_bpp, ptr(s7train::P_st_bpp), sizeof(dw->st_bpp));
  std::memcpy(dw->st_Wpm, ptr(s7train::P_st_Wpm), sizeof(dw->st_Wpm));
  std::memcpy(dw->st_Wmp, ptr(s7train::P_st_Wmp), sizeof(dw->st_Wmp));
  std::memcpy(dw->st_Wmm, ptr(s7train::P_st_Wmm), sizeof(dw->st_Wmm));

  // Unpack BOTH Untied Stage-2 Catcher Stages (st=0: 2A, st=1: 2B)
  const double eta_min = double(fc[1]);
  const double eta_max = double(fc[2]);
  const double ls2_cap = double(fc[3]);
  const double hub_a = double(fc[4]);
  const float q_scale = kLog2E / std::sqrt(float(kDh));
  constexpr int kInPwE = kDeh + kDo;  // 72
  constexpr int kInPwO = kDoh + kDe;  // 96
  const double sq3_2 = 0.8660254037844386;
  constexpr double kLockedAxesDeg[4] = {150.0, 60.0, 150.0, 30.0};
  constexpr double kPi = 3.14159265358979323846;

  for (int st = 0; st < 2; ++st) {
    ConstStage2S7& cs = cw->stg[st];
    DevStage2S7& ds = dw->stg[st];

    // Damping & dt_c & layer scales (damped_catcher == 2)
    double dt_c[s7train::kS7Dtot];
    const float* raw_eta = sptr(st, s7train::S2L_cat_eta);
    const float* raw_dtc = sptr(st, s7train::S2L_cat_dtc);
    const float* raw_ls1 = sptr(st, s7train::S2L_ls1);
    const float* raw_ls2 = sptr(st, s7train::S2L_ls2);
    const float* raw_ls3 = sptr(st, s7train::S2L_ls3);
    for (int c = 0; c < s7train::kS7Dtot; ++c) {
      cs.cat_alpha[c] = float(eta_min + (eta_max - eta_min) * pdec4load::Sigmoid64(double(raw_eta[c])));
      dt_c[c] = 1.25 * pdec4load::Sigmoid64(double(raw_dtc[c]));
      cs.ls1[c] = float(dt_c[c] * std::tanh(double(raw_ls1[c])));
      cs.ls2[c] = (ls2_cap > 0.0)
                      ? float(ls2_cap * std::tanh((dt_c[c] * double(raw_ls2[c])) / ls2_cap))
                      : float(dt_c[c] * std::tanh(double(raw_ls2[c])));
      if (c < kDe) cs.ls3[c] = float(dt_c[c] * std::tanh(double(raw_ls3[c])));
    }

    std::memcpy(cs.cat_g1, sptr(st, s7train::S2L_cat_g1), sizeof(cs.cat_g1));
    std::memcpy(cs.cat_g2, sptr(st, s7train::S2L_cat_g2), sizeof(cs.cat_g2));
    std::memcpy(cs.cat_g3, sptr(st, s7train::S2L_cat_g3), sizeof(cs.cat_g3));

    // DW / DR stencils
    const float* dw_pp = sptr(st, s7train::S2L_dw_pp);
    const float* dw_pm = sptr(st, s7train::S2L_dw_pm);
    const float* dw_mp = sptr(st, s7train::S2L_dw_mp);
    const float* dw_mm = sptr(st, s7train::S2L_dw_mm);
    const float* dr_mpe = sptr(st, s7train::S2L_dr_mp_e);
    const float* dr_mme = sptr(st, s7train::S2L_dr_mm_e);
    const float* dr_mpo = sptr(st, s7train::S2L_dr_mp_o);
    const float* dr_mmo = sptr(st, s7train::S2L_dr_mm_o);
    for (int i = 0; i < kDeh; ++i) {
      std::memcpy(cs.dw_all[i], dw_pp + size_t(i) * 5, 5 * sizeof(float));
      std::memcpy(cs.dw_all[kDeh + i], dw_pm + size_t(i) * 5, 5 * sizeof(float));
      std::memcpy(cs.dr_mp_all[i], dr_mpe + size_t(i) * 3, 3 * sizeof(float));
      std::memcpy(cs.dr_mp_all[kDeh + i], dr_mpe + size_t(kDeh + i) * 3, 3 * sizeof(float));
      std::memcpy(cs.dr_mm_all[i], dr_mme + size_t(i) * 3, 3 * sizeof(float));
      std::memcpy(cs.dr_mm_all[kDeh + i], dr_mme + size_t(kDeh + i) * 3, 3 * sizeof(float));
    }
    for (int i = 0; i < kDoh; ++i) {
      std::memcpy(cs.dw_all[kDe + i], dw_mp + size_t(i) * 5, 5 * sizeof(float));
      std::memcpy(cs.dw_all[kDe + kDoh + i], dw_mm + size_t(i) * 5, 5 * sizeof(float));
      std::memcpy(cs.dr_mp_all[kDe + i], dr_mpo + size_t(i) * 3, 3 * sizeof(float));
      std::memcpy(cs.dr_mp_all[kDe + kDoh + i], dr_mpo + size_t(kDoh + i) * 3, 3 * sizeof(float));
      std::memcpy(cs.dr_mm_all[kDe + i], dr_mmo + size_t(i) * 3, 3 * sizeof(float));
      std::memcpy(cs.dr_mm_all[kDe + kDoh + i], dr_mmo + size_t(kDoh + i) * 3, 3 * sizeof(float));
    }

    // PW weights with pw_diag pre-folded!
    const float* pw_pp = sptr(st, s7train::S2L_pw_pp);
    const float* pw_pm = sptr(st, s7train::S2L_pw_pm);
    const float* pw_mp = sptr(st, s7train::S2L_pw_mp);
    const float* pw_mm = sptr(st, s7train::S2L_pw_mm);
    const float* pw_diag = sptr(st, s7train::S2L_pw_diag);
    for (int o = 0; o < kDeh; ++o) {
      for (int i = 0; i < kDeh; ++i) {
        const float vpp = pw_pp[size_t(o) * kInPwE + i] + ((o == i) ? pw_diag[o] : 0.0f);
        const float vpm = pw_pm[size_t(o) * kInPwE + i] + ((o == i) ? pw_diag[kDeh + o] : 0.0f);
        ds.pw_pp_h[o][i]        = __float2half_rn(vpp);
        ds.pw_pm_h[o][kDeh + i] = __float2half_rn(vpm);
      }
      for (int i = 0; i < kDoh; ++i) {
        ds.pw_pp_h[o][kDe + i]        = __float2half_rn(pw_pp[size_t(o) * kInPwE + kDeh + i]);
        ds.pw_pp_h[o][kDe + kDoh + i] = __float2half_rn(pw_pp[size_t(o) * kInPwE + kDeh + kDoh + i]);
        ds.pw_pm_h[o][kDe + i]        = __float2half_rn(pw_pm[size_t(o) * kInPwE + kDeh + kDoh + i]);
        ds.pw_pm_h[o][kDe + kDoh + i] = __float2half_rn(pw_pm[size_t(o) * kInPwE + kDeh + i]);
      }
    }
    for (int o = 0; o < kDoh; ++o) {
      for (int i = 0; i < kDeh; ++i) {
        ds.pw_mp_h[o][i]        = __float2half_rn(pw_mp[size_t(o) * kInPwO + kDoh + i]);
        ds.pw_mp_h[o][kDeh + i] = __float2half_rn(pw_mp[size_t(o) * kInPwO + kDoh + kDeh + i]);
        ds.pw_mm_h[o][i]        = __float2half_rn(pw_mm[size_t(o) * kInPwO + kDoh + kDeh + i]);
        ds.pw_mm_h[o][kDeh + i] = __float2half_rn(pw_mm[size_t(o) * kInPwO + kDoh + i]);
      }
      for (int i = 0; i < kDoh; ++i) {
        const float vmp = pw_mp[size_t(o) * kInPwO + i] + ((o == i) ? pw_diag[kDe + o] : 0.0f);
        const float vmm = pw_mm[size_t(o) * kInPwO + i] + ((o == i) ? pw_diag[kDe + kDoh + o] : 0.0f);
        ds.pw_mp_h[o][kDe + i]        = __float2half_rn(vmp);
        ds.pw_mm_h[o][kDe + kDoh + i] = __float2half_rn(vmm);
      }
    }

    // Yukawa bias LUT (pre-scaled by kLog2E)
    const float* yk_b_p = sptr(st, s7train::S2L_att_yk_b);
    const float* yk_xi_p = sptr(st, s7train::S2L_att_yk_xi);
    double yk_b[kHp] = {}, yk_inv_xi[kHp] = {};
    double yk_c2a[kHp] = {}, yk_s2a[kHp] = {}, yk_c2b[kHp] = {}, yk_s2b[kHp] = {};
    for (int h = 0; h < kHp; ++h) {
      yk_b[h] = double(yk_b_p[h]);
      const double xi = pdec4load::Softplus64(double(yk_xi_p[h])) + 0.25;
      yk_inv_xi[h] = 1.0 / xi;
      const double deg = kLockedAxesDeg[h % 4];
      const double tha = deg * (kPi / 180.0);
      const double thb = (60.0 - deg) * (kPi / 180.0);
      yk_c2a[h] = std::cos(2.0 * tha); yk_s2a[h] = std::sin(2.0 * tha);
      yk_c2b[h] = std::cos(2.0 * thb); yk_s2b[h] = std::sin(2.0 * thb);
    }
    for (int dr = -10; dr <= 10; ++dr) {
      for (int dc = -10; dc <= 10; ++dc) {
        const double x = double(dc) + 0.5 * double(dr);
        const double y = sq3_2 * double(dr);
        const double rr = std::sqrt(x * x + y * y);
        const double r2 = std::max(x * x + y * y, 1e-12);
        const double c2 = (rr > 1e-9) ? (x * x - y * y) / r2 : 0.0;
        const double s2 = (rr > 1e-9) ? (2.0 * x * y) / r2 : 0.0;
        for (int h = 0; h < kHp; ++h) {
          const double env = yk_b[h] * std::exp(-rr * yk_inv_xi[h]);
          ds.bias_lut[0][h][dr + 10][dc + 10] = float(env * (c2 * yk_c2a[h] + s2 * yk_s2a[h])) * kLog2E;
          ds.bias_lut[1][h][dr + 10][dc + 10] = float(env * (c2 * yk_c2b[h] + s2 * yk_s2b[h])) * kLog2E;
        }
      }
    }

    // Even-Only Attention QKV & OutProj
    const float* att_Wq = sptr(st, s7train::S2L_att_Wq);
    const float* att_Wk = sptr(st, s7train::S2L_att_Wk);
    const float* att_Wve = sptr(st, s7train::S2L_att_Wve);
    const float* att_Woe_pp = sptr(st, s7train::S2L_att_Woe_pp);
    const float* att_Woe_pm = sptr(st, s7train::S2L_att_Woe_pm);
    for (int h = 0; h < kHp; ++h) {
      for (int c = 0; c < kDe; ++c) {
        const float g = cs.cat_g3[c];
        for (int d = 0; d < kDh; ++d) {
          ds.att_qkv_e_h[h][0 + d][c] = __float2half_rn(att_Wq[size_t(h * kDh + d) * kDe + c] * g * q_scale);
          ds.att_qkv_e_h[h][4 + d][c] = __float2half_rn(att_Wk[size_t(h * kDh + d) * kDe + c] * g);
        }
        for (int d = 0; d < kDve; ++d) {
          ds.att_qkv_e_h[h][8 + d][c] = __float2half_rn(att_Wve[size_t(h * kDve + d) * kDe + c] * g);
        }
      }
    }
    for (int o = 0; o < kDeh; ++o) {
      for (int h = 0; h < kHp; ++h) {
        for (int d = 0; d < kDve; ++d) {
          ds.att_Woe_pp_h[o][h * 16 + d] = __float2half_rn(att_Woe_pp[size_t(o) * (kHp * kDve) + h * kDve + d]);
          ds.att_Woe_pm_h[o][h * 16 + d] = __float2half_rn(att_Woe_pm[size_t(o) * (kHp * kDve) + h * kDve + d]);
        }
      }
    }

    // SE (se_r=32, se_pm_r=16)
    std::memcpy(ds.se_W1pp, sptr(st, s7train::S2L_se_W1pp), sizeof(ds.se_W1pp));
    std::memcpy(ds.se_W2pp, sptr(st, s7train::S2L_se_W2pp), sizeof(ds.se_W2pp));
    std::memcpy(ds.se_bpp,  sptr(st, s7train::S2L_se_bpp),  sizeof(ds.se_bpp));
    std::memcpy(ds.se_W1pm, sptr(st, s7train::S2L_se_W1pm), sizeof(ds.se_W1pm));
    std::memcpy(ds.se_W2pm, sptr(st, s7train::S2L_se_W2pm), sizeof(ds.se_W2pm));

    // Cubic + Variational Pseudo-Huber -grad Phi_4 + Odd*Odd
    const float* cb_ce = sptr(st, s7train::S2L_cb_ce);
    const float* cb_co = sptr(st, s7train::S2L_cb_co);
    const float* cb_kap_e = sptr(st, s7train::S2L_cb_kap_e);
    const float* cb_kap_o = sptr(st, s7train::S2L_cb_kap_o);
    for (int m = 0; m < kMe; ++m) {
      cs.cb_ce[m][0] = cb_ce[2 * m + 0];
      cs.cb_ce[m][1] = cb_ce[2 * m + 1];
      const double ke = pdec4load::Softplus64(double(cb_kap_e[m]));
      cs.cb_mke4[m] = float(-0.25 * ke);
      cs.cb_ake[m]  = float(hub_a * ke);
    }
    for (int m = 0; m < kMo; ++m) {
      cs.cb_co[m][0] = cb_co[2 * m + 0];
      cs.cb_co[m][1] = cb_co[2 * m + 1];
      const double ko = pdec4load::Softplus64(double(cb_kap_o[m]));
      cs.cb_mko4[m] = float(-0.25 * ko);
      cs.cb_ako[m]  = float(hub_a * ko);
    }

    const float* cb_Wge = sptr(st, s7train::S2L_cb_Wge);
    const float* cb_Wue = sptr(st, s7train::S2L_cb_Wue);
    const float* cb_Wde_pp = sptr(st, s7train::S2L_cb_Wde_pp);
    const float* cb_Wde_pm = sptr(st, s7train::S2L_cb_Wde_pm);
    for (int m = 0; m < kMe; ++m) {
      for (int c = 0; c < kDe; ++c) {
        const float wg = cb_Wge[size_t(m) * kDe + c];
        const float wu = cb_Wue[size_t(m) * kDe + c];
        ds.cb_Wge_h[m][c] = __float2half_rn(wg);
        ds.cb_Wue_h[m][c] = __float2half_rn(wu);
        if (c < kDeh) {
          ds.phi4_Wge_pp_h[c][m] = __float2half_rn(wg);
          ds.phi4_Wue_pp_h[c][m] = __float2half_rn(wu);
        } else {
          ds.phi4_Wge_pm_h[c - kDeh][m] = __float2half_rn(wg);
          ds.phi4_Wue_pm_h[c - kDeh][m] = __float2half_rn(wu);
        }
      }
    }
    for (int o = 0; o < kDeh; ++o) {
      for (int m = 0; m < kMe; ++m) {
        ds.cb_Wde_pp_h[o][m] = __float2half_rn(cb_Wde_pp[size_t(o) * kMe + m]);
        ds.cb_Wde_pm_h[o][m] = __float2half_rn(cb_Wde_pm[size_t(o) * kMe + m]);
      }
    }

    const float* cb_Wgo = sptr(st, s7train::S2L_cb_Wgo);
    const float* cb_Wuo = sptr(st, s7train::S2L_cb_Wuo);
    const float* cb_Wdo_mp = sptr(st, s7train::S2L_cb_Wdo_mp);
    const float* cb_Wdo_mm = sptr(st, s7train::S2L_cb_Wdo_mm);
    for (int m = 0; m < kMo; ++m) {
      for (int c = 0; c < kDe; ++c) {
        const float wg = cb_Wgo[size_t(m) * kDe + c];
        ds.cb_Wgo_h[m][c] = __float2half_rn(wg);
        if (c < kDeh) ds.phi4_Wgo_pp_h[c][m] = __float2half_rn(wg);
        else          ds.phi4_Wgo_pm_h[c - kDeh][m] = __float2half_rn(wg);
      }
      for (int c = 0; c < kDo; ++c) {
        const float wu = cb_Wuo[size_t(m) * kDo + c];
        ds.cb_Wuo_h[m][c] = __float2half_rn(wu);
        if (c < kDoh) ds.phi4_Wuo_mp_h[c][m] = __float2half_rn(wu);
        else          ds.phi4_Wuo_mm_h[c - kDoh][m] = __float2half_rn(wu);
      }
    }
    for (int o = 0; o < kDoh; ++o) {
      for (int m = 0; m < kMo; ++m) {
        ds.cb_Wdo_mp_h[o][m] = __float2half_rn(cb_Wdo_mp[size_t(o) * kMo + m]);
        ds.cb_Wdo_mm_h[o][m] = __float2half_rn(cb_Wdo_mm[size_t(o) * kMo + m]);
      }
    }

    const float* oo_W1 = sptr(st, s7train::S2L_oo_W1);
    const float* oo_W2 = sptr(st, s7train::S2L_oo_W2);
    const float* oo_Wpp = sptr(st, s7train::S2L_oo_Wpp);
    const float* oo_Wpm = sptr(st, s7train::S2L_oo_Wpm);
    for (int m = 0; m < kMoo; ++m) {
      for (int c = 0; c < kDo; ++c) {
        ds.oo_W1_h[m][c] = __float2half_rn(oo_W1[size_t(m) * kDo + c]);
        ds.oo_W2_h[m][c] = __float2half_rn(oo_W2[size_t(m) * kDo + c]);
      }
    }
    for (int o = 0; o < kDeh; ++o) {
      for (int m = 0; m < kMoo; ++m) {
        ds.oo_Wpp_h[o][m] = __float2half_rn(oo_Wpp[size_t(o) * kMoo + m]);
        ds.oo_Wpm_h[o][m] = __float2half_rn(oo_Wpm[size_t(o) * kMoo + m]);
      }
    }
  }

  // Readout
  std::memcpy(cw->gf,   ptr(s7train::P_gf),   sizeof(cw->gf));
  std::memcpy(cw->h_wv, ptr(s7train::P_h_wv), sizeof(cw->h_wv));
  std::memcpy(cw->h_wm, ptr(s7train::P_h_wm), sizeof(cw->h_wm));
  std::memcpy(cw->p_w,  ptr(s7train::P_p_w),  sizeof(cw->p_w));
  cw->h_bv = ptr(s7train::P_h_bv)[0];
  cw->h_bm = ptr(s7train::P_h_bm)[0];
  cw->p_b  = ptr(s7train::P_p_b)[0];
  std::memcpy(dw->p_U,  ptr(s7train::P_p_U),  sizeof(dw->p_U));
  std::memcpy(dw->p_V,  ptr(s7train::P_p_V),  sizeof(dw->p_V));

  CUDA_CHECK_S7(cudaStreamCreateWithFlags(&impl_->stream, cudaStreamNonBlocking));
  CUDA_CHECK_S7(cudaMemcpyToSymbol(c_ws7, cw.get(), sizeof(ConstWeightsS7)));
  CUDA_CHECK_S7(cudaMalloc(&impl_->d_w, sizeof(DevWeightsS7)));
  CUDA_CHECK_S7(cudaMemcpy(impl_->d_w, dw.get(), sizeof(DevWeightsS7), cudaMemcpyHostToDevice));

  const int smem11 = int(sizeof(SmemLayoutS7<11>));
  const int smem9 = int(sizeof(SmemLayoutS7<9>));
  auto cfg_fn = [&](auto fn, int smem_sz) {
    CUDA_CHECK_S7(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_sz));
    CUDA_CHECK_S7(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
  };
  cfg_fn(k_pdec_s7_fused<11, float>, smem11);
  cfg_fn(k_pdec_s7_fused<11, __half>, smem11);
  cfg_fn(k_pdec_s7_fused<9, float>, smem9);

  const size_t mb = size_t(impl_->max_batch);
  for (int s = 0; s < 2; ++s) {
    CUDA_CHECK_S7(cudaEventCreateWithFlags(&impl_->done_ev[s], cudaEventDisableTiming));
    CUDA_CHECK_S7(cudaMalloc(&impl_->d_ct[s], mb * kMaxCells));
    CUDA_CHECK_S7(cudaMallocHost(&impl_->h_ct[s], mb * kMaxCells));
    CUDA_CHECK_S7(cudaMalloc(&impl_->d_tasks[s], mb * sizeof(BatchTask)));
    CUDA_CHECK_S7(cudaMallocHost(&impl_->h_tasks[s], mb * sizeof(BatchTask)));
    CUDA_CHECK_S7(cudaMalloc(&impl_->d_logits[s], mb * kMaxCells * sizeof(float)));
    CUDA_CHECK_S7(cudaMallocHost(&impl_->h_logits[s], mb * kMaxCells * sizeof(float)));
    CUDA_CHECK_S7(cudaMalloc(&impl_->d_values[s], mb * sizeof(float)));
    CUDA_CHECK_S7(cudaMallocHost(&impl_->h_values[s], mb * sizeof(float)));
  }
  CUDA_CHECK_S7(cudaMalloc(&impl_->d_margins, mb * sizeof(float)));
  CUDA_CHECK_S7(cudaMallocHost(&impl_->h_margins, mb * sizeof(float)));
  CUDA_CHECK_S7(cudaMalloc(&impl_->d_tmp_x_f32, size_t(2 * kS7Dtot * kMaxCells) * sizeof(float)));
}

PdecS7GpuBackend::~PdecS7GpuBackend() = default;

void PdecS7GpuBackend::AllocStatePool(int max_states, bool use_fp16_pool) {
  if (impl_->d_pool) {
    CUDA_CHECK_S7(cudaFree(impl_->d_pool));
    impl_->d_pool = nullptr;
  }
  pool_cap_ = max_states;
  pool_fp16_ = use_fp16_pool;
  if (max_states <= 0) return;
  const size_t s_bytes = size_t(kS7D * kMaxCells) * sizeof(float);
  const size_t x_bytes = size_t(2 * kS7Dtot * kMaxCells) * (use_fp16_pool ? sizeof(__half) : sizeof(float));
  impl_->pool_slot_bytes = s_bytes + x_bytes;
  CUDA_CHECK_S7(cudaMalloc(&impl_->d_pool, size_t(max_states) * impl_->pool_slot_bytes));
}

void PdecS7GpuBackend::CopyPoolSlot(int dst_sid, int src_sid) {
  if (!impl_->d_pool || dst_sid < 0 || src_sid < 0 || dst_sid >= pool_cap_ || src_sid >= pool_cap_) return;
  CUDA_CHECK_S7(cudaMemcpyAsync(impl_->d_pool + size_t(dst_sid) * impl_->pool_slot_bytes,
                                impl_->d_pool + size_t(src_sid) * impl_->pool_slot_bytes,
                                impl_->pool_slot_bytes, cudaMemcpyDeviceToDevice, impl_->stream));
}

void PdecS7GpuBackend::DownloadPoolState(int sid, float* host_state_out) {
  if (!impl_->d_pool || sid < 0 || sid >= pool_cap_) {
    throw std::runtime_error("PdecS7GpuBackend::DownloadPoolState: sid out of bounds");
  }
  const int n_s = kS7D * kMaxCells;
  const int n_x = 2 * kS7Dtot * kMaxCells;
  const uint8_t* p = impl_->d_pool + size_t(sid) * impl_->pool_slot_bytes;
  CUDA_CHECK_S7(cudaMemcpyAsync(host_state_out, p, size_t(n_s) * sizeof(float), cudaMemcpyDeviceToHost, impl_->stream));
  if (!pool_fp16_) {
    CUDA_CHECK_S7(cudaMemcpyAsync(host_state_out + n_s, p + size_t(n_s) * sizeof(float),
                                  size_t(n_x) * sizeof(float), cudaMemcpyDeviceToHost, impl_->stream));
  } else {
    const __half* hx = reinterpret_cast<const __half*>(p + size_t(n_s) * sizeof(float));
    k_s7_f16_to_f32<<<(n_x + 255) / 256, 256, 0, impl_->stream>>>(hx, impl_->d_tmp_x_f32, n_x);
    CUDA_CHECK_S7(cudaGetLastError());
    CUDA_CHECK_S7(cudaMemcpyAsync(host_state_out + n_s, impl_->d_tmp_x_f32,
                                  size_t(n_x) * sizeof(float), cudaMemcpyDeviceToHost, impl_->stream));
  }
  CUDA_CHECK_S7(cudaStreamSynchronize(impl_->stream));
}

void PdecS7GpuBackend::UploadPoolState(int sid, const float* host_state_in) {
  if (!impl_->d_pool || sid < 0 || sid >= pool_cap_) {
    throw std::runtime_error("PdecS7GpuBackend::UploadPoolState: sid out of bounds");
  }
  const int n_s = kS7D * kMaxCells;
  const int n_x = 2 * kS7Dtot * kMaxCells;
  uint8_t* p = impl_->d_pool + size_t(sid) * impl_->pool_slot_bytes;
  CUDA_CHECK_S7(cudaMemcpyAsync(p, host_state_in, size_t(n_s) * sizeof(float), cudaMemcpyHostToDevice, impl_->stream));
  if (!pool_fp16_) {
    CUDA_CHECK_S7(cudaMemcpyAsync(p + size_t(n_s) * sizeof(float), host_state_in + n_s,
                                  size_t(n_x) * sizeof(float), cudaMemcpyHostToDevice, impl_->stream));
  } else {
    __half* hx = reinterpret_cast<__half*>(p + size_t(n_s) * sizeof(float));
    CUDA_CHECK_S7(cudaMemcpyAsync(impl_->d_tmp_x_f32, host_state_in + n_s,
                                  size_t(n_x) * sizeof(float), cudaMemcpyHostToDevice, impl_->stream));
    k_s7_f32_to_f16<<<(n_x + 255) / 256, 256, 0, impl_->stream>>>(impl_->d_tmp_x_f32, hx, n_x);
    CUDA_CHECK_S7(cudaGetLastError());
  }
  CUDA_CHECK_S7(cudaStreamSynchronize(impl_->stream));
}

void PdecS7GpuBackend::EvalBatch(int S, int B, const uint8_t* ct_batch, const float* init_states,
                                 float* out_states, float* logits_out, float* values_out, float* margins_out,
                                 int kp, int kc, bool is_warm, bool map_opp) {
  const int kc_a = kc >> 1;
  const int kc_b = kc - kc_a;
  EvalBatchDual(S, B, ct_batch, init_states, out_states, logits_out, values_out, margins_out,
                kp, kc_a, kc_b, is_warm, map_opp);
}

void PdecS7GpuBackend::EvalBatchDual(int S, int B, const uint8_t* ct_batch, const float* init_states,
                                     float* out_states, float* logits_out, float* values_out, float* margins_out,
                                     int kp, int kc_a, int kc_b, bool is_warm, bool map_opp) {
  if (B <= 0 || B > impl_->max_batch) throw std::runtime_error("PdecS7GpuBackend::EvalBatch: invalid B");
  if (S != 11 && S != 9) throw std::runtime_error("PdecS7GpuBackend::EvalBatch: S must be 11 or 9");
  const int N = S * S;
  const int sf = kS7StateChannels * N;

  if ((init_states || out_states) && B > impl_->flat_state_cap) {
    if (impl_->d_init_flat) { CUDA_CHECK_S7(cudaFree(impl_->d_init_flat)); impl_->d_init_flat = nullptr; }
    if (impl_->d_out_flat) { CUDA_CHECK_S7(cudaFree(impl_->d_out_flat)); impl_->d_out_flat = nullptr; }
    impl_->flat_state_cap = 0;
    const size_t sz = size_t(B) * size_t(kS7StateChannels * kMaxCells) * sizeof(float);
    CUDA_CHECK_S7(cudaMalloc(&impl_->d_init_flat, sz));
    CUDA_CHECK_S7(cudaMalloc(&impl_->d_out_flat, sz));
    impl_->flat_state_cap = B;
  }

  std::memcpy(impl_->h_ct[0], ct_batch, size_t(B) * N);
  CUDA_CHECK_S7(cudaMemcpyAsync(impl_->d_ct[0], impl_->h_ct[0], size_t(B) * N, cudaMemcpyHostToDevice, impl_->stream));
  if (is_warm && init_states) {
    CUDA_CHECK_S7(cudaMemcpyAsync(impl_->d_init_flat, init_states, size_t(B) * sf * sizeof(float), cudaMemcpyHostToDevice, impl_->stream));
  }

  const int kc_pack = (kc_a & 0xFF) | ((kc_b & 0xFF) << 8);
  float* d_mar = margins_out ? impl_->d_margins : nullptr;
  if (S == 11) {
    k_pdec_s7_fused<11, float><<<B, 512, sizeof(SmemLayoutS7<11>), impl_->stream>>>(
        impl_->d_w, impl_->d_ct[0], nullptr, nullptr, 0,
        (is_warm && init_states) ? impl_->d_init_flat : nullptr,
        out_states ? impl_->d_out_flat : nullptr,
        impl_->d_logits[0], impl_->d_values[0], d_mar,
        kp, kc_pack, is_warm ? 1 : 0, map_opp ? 1 : 0, 0);
  } else {
    k_pdec_s7_fused<9, float><<<B, 512, sizeof(SmemLayoutS7<9>), impl_->stream>>>(
        impl_->d_w, impl_->d_ct[0], nullptr, nullptr, 0,
        (is_warm && init_states) ? impl_->d_init_flat : nullptr,
        out_states ? impl_->d_out_flat : nullptr,
        impl_->d_logits[0], impl_->d_values[0], d_mar,
        kp, kc_pack, is_warm ? 1 : 0, map_opp ? 1 : 0, 0);
  }
  CUDA_CHECK_S7(cudaGetLastError());

  CUDA_CHECK_S7(cudaMemcpyAsync(impl_->h_logits[0], impl_->d_logits[0], size_t(B) * N * sizeof(float), cudaMemcpyDeviceToHost, impl_->stream));
  CUDA_CHECK_S7(cudaMemcpyAsync(impl_->h_values[0], impl_->d_values[0], size_t(B) * sizeof(float), cudaMemcpyDeviceToHost, impl_->stream));
  if (margins_out) {
    CUDA_CHECK_S7(cudaMemcpyAsync(impl_->h_margins, impl_->d_margins, size_t(B) * sizeof(float), cudaMemcpyDeviceToHost, impl_->stream));
  }
  if (out_states) {
    CUDA_CHECK_S7(cudaMemcpyAsync(out_states, impl_->d_out_flat, size_t(B) * sf * sizeof(float), cudaMemcpyDeviceToHost, impl_->stream));
  }
  CUDA_CHECK_S7(cudaStreamSynchronize(impl_->stream));

  std::memcpy(logits_out, impl_->h_logits[0], size_t(B) * N * sizeof(float));
  std::memcpy(values_out, impl_->h_values[0], size_t(B) * sizeof(float));
  if (margins_out) std::memcpy(margins_out, impl_->h_margins, size_t(B) * sizeof(float));
}

uint8_t* PdecS7GpuBackend::GetSlotCtBuf(int slot) { return impl_->h_ct[slot & 1]; }
BatchTask* PdecS7GpuBackend::GetSlotTaskBuf(int slot) { return impl_->h_tasks[slot & 1]; }
const float* PdecS7GpuBackend::GetSlotLogitsBuf(int slot) const { return impl_->h_logits[slot & 1]; }
const float* PdecS7GpuBackend::GetSlotValuesBuf(int slot) const { return impl_->h_values[slot & 1]; }

void PdecS7GpuBackend::SubmitTreeBatchAsync(int slot, int B, bool softmax_out) {
  const int s = slot & 1;
  if (B <= 0 || B > impl_->max_batch) throw std::runtime_error("PdecS7GpuBackend::SubmitTreeBatchAsync: invalid B");
  CUDA_CHECK_S7(cudaMemcpyAsync(impl_->d_ct[s], impl_->h_ct[s], size_t(B) * kMaxCells, cudaMemcpyHostToDevice, impl_->stream));
  CUDA_CHECK_S7(cudaMemcpyAsync(impl_->d_tasks[s], impl_->h_tasks[s], size_t(B) * sizeof(BatchTask), cudaMemcpyHostToDevice, impl_->stream));

  if (!pool_fp16_) {
    k_pdec_s7_fused<11, float><<<B, 512, sizeof(SmemLayoutS7<11>), impl_->stream>>>(
        impl_->d_w, impl_->d_ct[s], impl_->d_tasks[s], impl_->d_pool, impl_->pool_slot_bytes,
        nullptr, nullptr, impl_->d_logits[s], impl_->d_values[s], nullptr,
        0, 0, 0, 0, softmax_out ? 1 : 0);
  } else {
    k_pdec_s7_fused<11, __half><<<B, 512, sizeof(SmemLayoutS7<11>), impl_->stream>>>(
        impl_->d_w, impl_->d_ct[s], impl_->d_tasks[s], impl_->d_pool, impl_->pool_slot_bytes,
        nullptr, nullptr, impl_->d_logits[s], impl_->d_values[s], nullptr,
        0, 0, 0, 0, softmax_out ? 1 : 0);
  }
  CUDA_CHECK_S7(cudaGetLastError());

  CUDA_CHECK_S7(cudaMemcpyAsync(impl_->h_logits[s], impl_->d_logits[s], size_t(B) * kMaxCells * sizeof(float), cudaMemcpyDeviceToHost, impl_->stream));
  CUDA_CHECK_S7(cudaMemcpyAsync(impl_->h_values[s], impl_->d_values[s], size_t(B) * sizeof(float), cudaMemcpyDeviceToHost, impl_->stream));
  CUDA_CHECK_S7(cudaEventRecord(impl_->done_ev[s], impl_->stream));
}

void PdecS7GpuBackend::WaitTreeBatch(int slot) {
  CUDA_CHECK_S7(cudaEventSynchronize(impl_->done_ev[slot & 1]));
}

void PdecS7GpuBackend::EvalTreeBatch(int B, const uint8_t* ct_batch, const BatchTask* tasks,
                                     float* logits_out, float* values_out, bool softmax_out) {
  if (B <= 0 || B > impl_->max_batch) throw std::runtime_error("PdecS7GpuBackend::EvalTreeBatch: invalid B");
  std::memcpy(impl_->h_ct[0], ct_batch, size_t(B) * kMaxCells);
  std::memcpy(impl_->h_tasks[0], tasks, size_t(B) * sizeof(BatchTask));
  SubmitTreeBatchAsync(0, B, softmax_out);
  WaitTreeBatch(0);
  std::memcpy(logits_out, impl_->h_logits[0], size_t(B) * kMaxCells * sizeof(float));
  std::memcpy(values_out, impl_->h_values[0], size_t(B) * sizeof(float));
}

double PdecS7GpuBackend::BenchKernelUs(int S, int B, int kp, int kc, bool is_warm, bool use_pool, int reps, int warmup) {
  if (B <= 0 || B > impl_->max_batch) throw std::runtime_error("PdecS7GpuBackend::BenchKernelUs: invalid B");
  if (reps <= 0) throw std::runtime_error("PdecS7GpuBackend::BenchKernelUs: reps must be > 0");
  if (use_pool && (!impl_->d_pool || pool_cap_ < 2 * B)) {
    throw std::runtime_error("PdecS7GpuBackend::BenchKernelUs: state pool too small");
  }
  if (!use_pool && B > impl_->flat_state_cap) {
    if (impl_->d_init_flat) { CUDA_CHECK_S7(cudaFree(impl_->d_init_flat)); impl_->d_init_flat = nullptr; }
    if (impl_->d_out_flat) { CUDA_CHECK_S7(cudaFree(impl_->d_out_flat)); impl_->d_out_flat = nullptr; }
    impl_->flat_state_cap = 0;
    const size_t sz = size_t(B) * size_t(kS7StateChannels * kMaxCells) * sizeof(float);
    CUDA_CHECK_S7(cudaMalloc(&impl_->d_init_flat, sz));
    CUDA_CHECK_S7(cudaMalloc(&impl_->d_out_flat, sz));
    CUDA_CHECK_S7(cudaMemset(impl_->d_init_flat, 0, sz));
    impl_->flat_state_cap = B;
  }
  const int N = (S == 9) ? 81 : kMaxCells;
  CUDA_CHECK_S7(cudaMemsetAsync(impl_->d_ct[0], 2, size_t(B) * size_t(N), impl_->stream));

  const int kc_a = kc >> 1;
  const int kc_b = kc - kc_a;
  const int kc_pack = (kc_a & 0xFF) | ((kc_b & 0xFF) << 8);
  if (use_pool) {
    for (int i = 0; i < B; ++i) {
      impl_->h_tasks[0][i] = BatchTask{is_warm ? i : -1, B + i, uint8_t(kp), uint8_t(kc),
                                       uint8_t(is_warm ? 1 : 0), uint8_t(is_warm ? 1 : 0)};
    }
    CUDA_CHECK_S7(cudaMemcpyAsync(impl_->d_tasks[0], impl_->h_tasks[0], size_t(B) * sizeof(BatchTask), cudaMemcpyHostToDevice, impl_->stream));
  }

  auto launch = [&]() {
    if (use_pool) {
      if (!pool_fp16_) {
        k_pdec_s7_fused<11, float><<<B, 512, sizeof(SmemLayoutS7<11>), impl_->stream>>>(
            impl_->d_w, impl_->d_ct[0], impl_->d_tasks[0], impl_->d_pool, impl_->pool_slot_bytes,
            nullptr, nullptr, impl_->d_logits[0], impl_->d_values[0], nullptr, 0, 0, 0, 0, 0);
      } else {
        k_pdec_s7_fused<11, __half><<<B, 512, sizeof(SmemLayoutS7<11>), impl_->stream>>>(
            impl_->d_w, impl_->d_ct[0], impl_->d_tasks[0], impl_->d_pool, impl_->pool_slot_bytes,
            nullptr, nullptr, impl_->d_logits[0], impl_->d_values[0], nullptr, 0, 0, 0, 0, 0);
      }
    } else if (S == 11) {
      k_pdec_s7_fused<11, float><<<B, 512, sizeof(SmemLayoutS7<11>), impl_->stream>>>(
          impl_->d_w, impl_->d_ct[0], nullptr, nullptr, 0,
          is_warm ? impl_->d_init_flat : nullptr, impl_->d_out_flat,
          impl_->d_logits[0], impl_->d_values[0], nullptr, kp, kc_pack, is_warm ? 1 : 0, is_warm ? 1 : 0, 0);
    } else {
      k_pdec_s7_fused<9, float><<<B, 512, sizeof(SmemLayoutS7<9>), impl_->stream>>>(
          impl_->d_w, impl_->d_ct[0], nullptr, nullptr, 0,
          is_warm ? impl_->d_init_flat : nullptr, impl_->d_out_flat,
          impl_->d_logits[0], impl_->d_values[0], nullptr, kp, kc_pack, is_warm ? 1 : 0, is_warm ? 1 : 0, 0);
    }
  };

  for (int i = 0; i < warmup; ++i) launch();
  CUDA_CHECK_S7(cudaStreamSynchronize(impl_->stream));

  cudaEvent_t ev0, ev1;
  CUDA_CHECK_S7(cudaEventCreate(&ev0));
  CUDA_CHECK_S7(cudaEventCreate(&ev1));
  CUDA_CHECK_S7(cudaEventRecord(ev0, impl_->stream));
  for (int i = 0; i < reps; ++i) launch();
  CUDA_CHECK_S7(cudaEventRecord(ev1, impl_->stream));
  CUDA_CHECK_S7(cudaEventSynchronize(ev1));
  float ms = 0.0f;
  CUDA_CHECK_S7(cudaEventElapsedTime(&ms, ev0, ev1));
  CUDA_CHECK_S7(cudaEventDestroy(ev0));
  CUDA_CHECK_S7(cudaEventDestroy(ev1));
  return (double(ms) * 1000.0) / double(reps);
}

double PdecS7GpuBackend::BenchTreeE2eUs(int B, int kp, int kc, bool is_warm, int reps, int warmup) {
  if (B <= 0 || B > impl_->max_batch) throw std::runtime_error("PdecS7GpuBackend::BenchTreeE2eUs: invalid B");
  if (reps <= 0) throw std::runtime_error("PdecS7GpuBackend::BenchTreeE2eUs: reps must be > 0");
  if (!impl_->d_pool || pool_cap_ < 2 * B) {
    throw std::runtime_error("PdecS7GpuBackend::BenchTreeE2eUs: state pool too small");
  }
  std::vector<uint8_t> ct(static_cast<size_t>(B) * kMaxCells, 2);
  std::vector<BatchTask> tk(static_cast<size_t>(B));
  for (int i = 0; i < B; ++i) {
    tk[i] = BatchTask{is_warm ? i : -1, B + i, uint8_t(kp), uint8_t(kc),
                      uint8_t(is_warm ? 1 : 0), uint8_t(is_warm ? 1 : 0)};
  }
  std::vector<float> lg(static_cast<size_t>(B) * kMaxCells), val(static_cast<size_t>(B));
  for (int i = 0; i < warmup; ++i) EvalTreeBatch(B, ct.data(), tk.data(), lg.data(), val.data());

  cudaEvent_t ev0, ev1;
  CUDA_CHECK_S7(cudaEventCreate(&ev0));
  CUDA_CHECK_S7(cudaEventCreate(&ev1));
  CUDA_CHECK_S7(cudaEventRecord(ev0, impl_->stream));
  for (int i = 0; i < reps; ++i) EvalTreeBatch(B, ct.data(), tk.data(), lg.data(), val.data());
  CUDA_CHECK_S7(cudaEventRecord(ev1, impl_->stream));
  CUDA_CHECK_S7(cudaEventSynchronize(ev1));
  float ms = 0.0f;
  CUDA_CHECK_S7(cudaEventElapsedTime(&ms, ev0, ev1));
  CUDA_CHECK_S7(cudaEventDestroy(ev0));
  CUDA_CHECK_S7(cudaEventDestroy(ev1));
  return (double(ms) * 1000.0) / double(reps);
}

void PdecS7GpuBackend::Sync() {
  CUDA_CHECK_S7(cudaStreamSynchronize(impl_->stream));
}

}  // namespace pdec4gpu
