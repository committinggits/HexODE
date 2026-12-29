#pragma once
/*
 * Exact Strip-8 SpinorFlow v3 Championship Parameter Spec, Mixed-Precision
 * Quantization (NF3_G16_U8 + NF4_G32 + INT8 + FP16), Flat Buffer Layout,
 * Initialization, and Native PDEC1 ver=4 (ncfg=60) Reader/Writer
 * (`peel_log/strip8/s8_spec.h`).
 *
 * Pure C++17 (ZERO PyTorch dependency!), host+device safe constexpr tables.
 * Designed from real per-tensor sensitivity probing on trained S7_xaxb_128k_28ep
 * (`s8_sensitivity_bitalloc.py`, v5_val B=128/256):
 *   - 154 deployed parameter tensors, 223,333 trainable deployed parameters
 *     (+27.0% over S7's 175,841; MORE params than every <=128 KiB standard challenger!)
 *   - EXACT DEPLOYED PAYLOAD = 126,726 B (123.76 KiB <= 127,390 B S7 cap!)
 *   - FULL DISK FILE SIZE    = 128,862 B (125.84 KiB <= 129,386 B S7 disk <= 131,072 B!)
 *   - sm_89 SMEM FOOTPRINT   =  99,184 B (96.86 KiB <= 101,376 B; 0 B extra SMEM!)
 *   - sm_89 cmem[3] BUDGET   =  58,764 B (57.39 KiB <=  65,536 B; 6.6 KiB margin!)
 *
 * All Five S8 Architectural Upgrades (100% Exact C_2 x sigma & Variational Physics):
 *   1. Stage 1 (u_stem) -> Stage 2B Direct Skip Anchor (448 B < 2 KiB, 0 B SMEM):
 *        anchor_2B[c] = (1 - beta_u[c]) * X_A[c] + beta_u[c] * (s1_skip_u_scale[c] * u_stem[c]),
 *        beta_u = 0.5 * sigmoid(s1_skip_u_gate) in (0, 0.5). Blended in-place into u_s once at 2A->2B!
 *   2. Exact C_2 x sigma-Equivariant Radius-2 (r=2) 19-Tap Hex Stencil Coupling (464 B < 0.5 KiB):
 *        s{0,1}_dw2_{pp,pm,mp,mm} (VEC_I8, 2 taps/ch) on the 6 collinear r=2 offsets
 *        +/-{(0,2), (2,0), (2,-2)} completing the full 19-tap d_hex <= 2 Hex ball:
 *          Tap 0 (++): [x(0,+2)+x(0,-2)] + [x(+2,0)+x(-2,0)]
 *          Tap 1 (++): x(+2,-2) + x(-2,+2)  (2-step short-diag ladder/edge template)
 *   3. Sensitivity-Optimal Mixed-Precision Packing (223,333 params in 126,726 B):
 *        - 24/24 flat-MP Cubic+OO matrices (152,064 p, 68.2% of model): NF3_LM_G16_U8 (kind=4,
 *          8-level Symmetric Lloyd-Max Gaussian codebook, g=16, FP16 tensor scale + uint8 sub-scale
 *          = 2 + 7*(n/16) B = 0.4375 B/p). Scales Me: 160->224, Mo: 48->64, Moo: 32->48!
 *        - 23/23 sensitive matrices (pw[8], att_Wve/Woe[6], se[8], p_U[1]; 57,728 p): NF4_G32 (kind=3).
 *        - Upgrades Yukawa Attention Hp: 2 -> 3 heads across all 3 Hex crystal axes [150, 60, 30 deg]
 *          (dh=4, dve=16, Hp*dve=48; AttScr=36,864 B == MlpScr -> 0 B extra SMEM!).
 *        - 34 small/high-sensitivity matrices (PDE, Stem, dw/dr/dw2, att_Wq/Wk, p_V): ROW_I8 / VEC_I8.
 *        - 73 scalars/norms/readout vectors (h_wv, h_wm, p_w, cb_ce/co/kap, skip): FP16.
 *   4. Training-Only 121-Cell Auxiliary Spatial Connectivity/Ownership Head (+0 B deployed!):
 *        aux_own_w[De_h=40] (NO bias!) reading nx_pm (exact C_2=+1, sigma=-1 subspace of X_B):
 *          own_pred[i] = tanh(dot(aux_own_w, nx_pm[:, i])) -> exact C_2 x sigma match to own_d2b[121]!
 *        Auto-DCE'd at export (+0 B deployed).
 *   5. Exact Complex-Step FP64 Invariants:
 *        Stage-1 B=-dH/dS & ||S||-1 (<=1e-15), Stage-2A/2B -grad Phi_4^Huber & J=J^T (<=1e-15),
 *        Cold & Warm ExactXAXB C_2 x sigma equivariance on 11x11 & 9x9 (<=1e-14).
 */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace s8train {

// ============================================================================
// 1. Exact Strip-8 SpinorFlow v3 Architecture & Mixed-Precision Constants
// ============================================================================
constexpr int kS8Hs          = 12;
constexpr int kS8P           = 6;
constexpr int kS8D           = 36;
constexpr int kS8Mon         = 48;
constexpr int kS8NumStages   = 2;
constexpr int kS8Deh         = 40;
constexpr int kS8Doh         = 16;
constexpr int kS8De          = 80;
constexpr int kS8Do          = 32;
constexpr int kS8Dtot        = 112;  // Exact SMEM-optimal width: 99,184 B <= 101,376 B!
constexpr int kS8Me          = 224;  // +40% over S7 (14 x 16 Tensor-Core aligned)
constexpr int kS8Mo          = 64;   // +33% over S7 ( 4 x 16 Tensor-Core aligned)
constexpr int kS8Moo         = 48;   // +50% over S7 ( 3 x 16 Tensor-Core aligned)
constexpr int kS8SeR         = 32;   // Warp-aligned, NF4_G32
constexpr int kS8SePmR       = 16;   // Half-warp aligned, NF4_G32
constexpr int kS8Cpp         = 152;  // 3 * De_h + 2 * Do_h
constexpr int kS8Hp          = 3;    // 3 Yukawa heads across all 3 Hex axes [150, 60, 30 deg]!
constexpr int kS8Dh          = 4;
constexpr int kS8Dve         = 16;   // Hp * dve = 48 (exact fit in O_e[2][128][48] & 36,864 B AttScr!)
constexpr int kS8Dvo         = 0;
constexpr int kS8Pr          = 32;
constexpr int kS8Z           = 195;  // 2 * De + Do + 3
constexpr int kS8Zval        = 160;  // 2 * De (dead_rd_pruned=1)
constexpr int kS8Fpp         = 39;   // 6 * P + 3
constexpr int kS8Fpm         = 38;   // 6 * P + 2
constexpr int kS8Fmp         = 37;   // 6 * P + 1
constexpr int kS8Fmm         = 37;   // 6 * P + 1
constexpr int kS8InPwE       = 72;   // De_h + 2 * Do_h (drop_fl=1)
constexpr int kS8InPwO       = 96;   // Do_h + 2 * De_h (drop_fl=1)
constexpr int kS8R2Taps      = 2;    // Collinear r=2 orbits: [S2_0+S2_1, S2_2]
constexpr int kS8Kpde        = 24;
constexpr int kS8Kwpde       = 4;
constexpr int kS8K2a         = 4;
constexpr int kS8K2b         = 4;
constexpr int kS8Kcat        = kS8K2a + kS8K2b;  // 8 total cold ticks
constexpr int kS8Kw2a        = 1;
constexpr int kS8Kw2b        = 1;
constexpr int kS8Kwcat       = kS8Kw2a + kS8Kw2b;
constexpr float kS8Dt        = 0.18f;
constexpr float kS8EtaMin    = 0.20f;
constexpr float kS8EtaMax    = 0.85f;
constexpr float kS8Ls2Cap    = 0.85f;
constexpr float kS8HuberA    = 0.05f;
constexpr float kS8KapInit   = -3.5f;
constexpr float kS8SkipGateInit = -2.2f;  // beta_u = 0.5 * sigmoid(-2.2) ~= 0.0499

// Training-only Aux Heads (+0 B deployed!): AuxPdeHead (12,915 p) + AuxOwn121 (40 p) = 12,955 p
constexpr int kS8AuxHid      = 48;
constexpr int kS8AuxFe       = 72;   // 12 * P
constexpr int kS8AuxFo       = 48;   // 8 * P
constexpr int kS8AuxZg       = 192;  // 2 * Fe + Fo
constexpr int kS8AuxOwnDim   = kS8Deh;  // 40 (exact C_2=+1, sigma=-1 subspace nx_pm; NO bias!)

constexpr int kS8Nf4Group    = 32;
constexpr int kS8Nf4OptSteps = 4;
constexpr int kS8Nf3Group    = 16;
constexpr int kS8Nf3OptSteps = 4;
constexpr int kS8Nf3Mode     = 2;  // 2 = Symmetric Lloyd-Max 8-level Gaussian + uint8 sub-scale (kind=4)

// Exact locked Yukawa crystal axes (degrees) for Hp=3 heads: covers all 3 Hex symmetry directions!
constexpr float kS8YukawaAxesDeg[kS8Hp] = {150.0f, 60.0f, 30.0f};

// Exact 6 collinear radius-2 offsets (+/- {(0,2), (2,0), (2,-2)}) completing the 19-tap d_hex <= 2 ball
constexpr int kS8R2HalfDR[3] = {0, 2, 2};
constexpr int kS8R2HalfDC[3] = {2, 0, -2};

// Header flag bits in iv[46]:
//   bit1=drop_att_vo_odd, bit3=phi4_huber, bit4=dual_stage_catcher,
//   bit5=r2_collinear_dw2, bit6=u_to_2b_skip
constexpr int kS8HeaderFlags = (1 << 1) | (1 << 3) | (1 << 4) | (1 << 5) | (1 << 6);  // 122 (0b1111010)
constexpr int kS8HeaderNcfg  = 60;
constexpr int kS8SpecVersion = 1;

// Exact 16-level Dettmers QLoRA NF4 codebook in [-1, +1] (0 stored codebook bytes!)
constexpr float kQloraNf4Lut[16] = {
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

constexpr float kQloraNf4Mid[15] = {
    0.5f * (kQloraNf4Lut[0]  + kQloraNf4Lut[1]),
    0.5f * (kQloraNf4Lut[1]  + kQloraNf4Lut[2]),
    0.5f * (kQloraNf4Lut[2]  + kQloraNf4Lut[3]),
    0.5f * (kQloraNf4Lut[3]  + kQloraNf4Lut[4]),
    0.5f * (kQloraNf4Lut[4]  + kQloraNf4Lut[5]),
    0.5f * (kQloraNf4Lut[5]  + kQloraNf4Lut[6]),
    0.5f * (kQloraNf4Lut[6]  + kQloraNf4Lut[7]),
    0.5f * (kQloraNf4Lut[7]  + kQloraNf4Lut[8]),
    0.5f * (kQloraNf4Lut[8]  + kQloraNf4Lut[9]),
    0.5f * (kQloraNf4Lut[9]  + kQloraNf4Lut[10]),
    0.5f * (kQloraNf4Lut[10] + kQloraNf4Lut[11]),
    0.5f * (kQloraNf4Lut[11] + kQloraNf4Lut[12]),
    0.5f * (kQloraNf4Lut[12] + kQloraNf4Lut[13]),
    0.5f * (kQloraNf4Lut[13] + kQloraNf4Lut[14]),
    0.5f * (kQloraNf4Lut[14] + kQloraNf4Lut[15]),
};

// Exact 8-level Symmetric Lloyd-Max Optimal N(0,1) Quantizer normalized to [-1, +1]
// (Empirically verified on trained S7_xaxb_128k_28ep: beats asymmetric NF3_Z0 by -0.031 L!)
// Sign-symmetric: kQloraNf3Lut[7 - q] == -kQloraNf3Lut[q] (0 stored codebook bytes!)
constexpr float kQloraNf3Lut[8] = {
    -1.0000000000000000f,
    -0.6245087004971314f,
    -0.3513122541179007f,
    -0.1138941218785230f,
     0.1138941218785230f,
     0.3513122541179007f,
     0.6245087004971314f,
     1.0000000000000000f,
};

constexpr float kQloraNf3Mid[7] = {
    0.5f * (kQloraNf3Lut[0] + kQloraNf3Lut[1]),
    0.5f * (kQloraNf3Lut[1] + kQloraNf3Lut[2]),
    0.5f * (kQloraNf3Lut[2] + kQloraNf3Lut[3]),
    0.0f,  // exact 0.0 midpoint by symmetry
    0.5f * (kQloraNf3Lut[4] + kQloraNf3Lut[5]),
    0.5f * (kQloraNf3Lut[5] + kQloraNf3Lut[6]),
    0.5f * (kQloraNf3Lut[6] + kQloraNf3Lut[7]),
};

// ============================================================================
// 2. Exact 154-Tensor Parameter Descriptor Table (PDEC1 ver=4 ncfg=60 Order!)
// ============================================================================
enum StoreKind : int {
    SK_ROW_I8     = 0,  // kind=1: rows FP16 scales + n int8
    SK_VEC_I8     = 1,  // kind=1: 1 FP16 scale + n int8
    SK_F16        = 2,  // kind=2: n FP16
    SK_NF4_G32    = 3,  // kind=3: (n/32) FP16 scales + (n/2) packed lo/hi nibbles
    SK_NF3_G16_U8 = 4,  // kind=4: 1 FP16 macro-scale + (n/16) uint8 sub-scales + 6*(n/16) 48-bit LSB bitstreams
};

enum OptGroup : int {
    OG_MUON         = 0,  // 2D, min(r,c) >= 6, non-pde_
    OG_ADAM_DECAY   = 1,  // remaining matrices (pde_*, dw*, dr*, h_wv, h_wm, p_w)
    OG_ADAM_NODECAY = 2,  // biases, norms, scalars, pde_hz/bT/om/gam, on_b*/al, cb_ce/co/kap, skip_*
};

// Contiguous 53-tensor Catcher stage local ID (identical layout on Stage 2A & Stage 2B!)
enum Stage2LocalId : int {
    S2L_cat_eta = 0,
    S2L_cat_dtc,
    S2L_cat_g1,
    S2L_dw_pp,
    S2L_dw_pm,
    S2L_dw_mp,
    S2L_dw_mm,
    S2L_dr_mp_e,
    S2L_dr_mm_e,
    S2L_dr_mp_o,
    S2L_dr_mm_o,
    // NEW S8 Upgrade #2: Exact C_2 x sigma collinear r=2 stencil (4 tensors, VEC_I8, 232 B/stage)
    S2L_dw2_pp,
    S2L_dw2_pm,
    S2L_dw2_mp,
    S2L_dw2_mm,
    S2L_pw_pp,
    S2L_pw_pm,
    S2L_pw_mp,
    S2L_pw_mm,
    S2L_pw_diag,
    S2L_ls1,
    S2L_cat_g3,
    S2L_att_Wq,
    S2L_att_Wk,
    S2L_att_Wve,
    S2L_att_Woe_pp,
    S2L_att_Woe_pm,
    S2L_att_yk_b,
    S2L_att_yk_xi,
    S2L_ls3,
    S2L_cat_g2,
    S2L_se_W1pp,
    S2L_se_W2pp,
    S2L_se_bpp,
    S2L_se_W1pm,
    S2L_se_W2pm,
    S2L_cb_Wge,
    S2L_cb_Wue,
    S2L_cb_ce,
    S2L_cb_Wde_pp,
    S2L_cb_Wde_pm,
    S2L_cb_Wgo,
    S2L_cb_Wuo,
    S2L_cb_co,
    S2L_cb_Wdo_mp,
    S2L_cb_Wdo_mm,
    S2L_oo_W1,
    S2L_oo_W2,
    S2L_oo_Wpp,
    S2L_oo_Wpm,
    S2L_ls2,
    S2L_cb_kap_e,
    S2L_cb_kap_o,
    S2L_COUNT = 53,
};
using StageLocalId = Stage2LocalId;
constexpr int SP_COUNT = S2L_COUNT;

enum ParamId : int {
    // Stage-1 PDE (32 tensors: 0..31)
    P_pde_SA_EE = 0,
    P_pde_SA_OO,
    P_pde_SB_pp,
    P_pde_SB_pm,
    P_pde_SB_mp,
    P_pde_SB_mm,
    P_pde_SC_pp,
    P_pde_SC_pm,
    P_pde_SC_mp,
    P_pde_SC_mm,
    P_pde_SD_EE,
    P_pde_SD_OO,
    P_pde_dm_r1,
    P_pde_dm_b2,
    P_pde_Am_EE,
    P_pde_Am_OO,
    P_pde_Ae_pp,
    P_pde_Ae_pm,
    P_pde_Ae_mp,
    P_pde_Ae_mm,
    P_pde_hz,
    P_pde_bT,
    P_pde_om,
    P_pde_gam,
    P_on_Wpp,
    P_on_Wpm,
    P_on_Wmp,
    P_on_Wmm,
    P_on_bocc,
    P_on_bemp,
    P_on_bsgn,
    P_on_al,
    // Stem (5 tensors: 32..36)
    P_st_Wpp,
    P_st_bpp,
    P_st_Wpm,
    P_st_Wmp,
    P_st_Wmm,
    // Stage 2A Catcher (53 tensors: 37..89)
    P_s0_cat_eta,
    P_s0_cat_dtc,
    P_s0_cat_g1,
    P_s0_dw_pp,
    P_s0_dw_pm,
    P_s0_dw_mp,
    P_s0_dw_mm,
    P_s0_dr_mp_e,
    P_s0_dr_mm_e,
    P_s0_dr_mp_o,
    P_s0_dr_mm_o,
    P_s0_dw2_pp,
    P_s0_dw2_pm,
    P_s0_dw2_mp,
    P_s0_dw2_mm,
    P_s0_pw_pp,
    P_s0_pw_pm,
    P_s0_pw_mp,
    P_s0_pw_mm,
    P_s0_pw_diag,
    P_s0_ls1,
    P_s0_cat_g3,
    P_s0_att_Wq,
    P_s0_att_Wk,
    P_s0_att_Wve,
    P_s0_att_Woe_pp,
    P_s0_att_Woe_pm,
    P_s0_att_yk_b,
    P_s0_att_yk_xi,
    P_s0_ls3,
    P_s0_cat_g2,
    P_s0_se_W1pp,
    P_s0_se_W2pp,
    P_s0_se_bpp,
    P_s0_se_W1pm,
    P_s0_se_W2pm,
    P_s0_cb_Wge,
    P_s0_cb_Wue,
    P_s0_cb_ce,
    P_s0_cb_Wde_pp,
    P_s0_cb_Wde_pm,
    P_s0_cb_Wgo,
    P_s0_cb_Wuo,
    P_s0_cb_co,
    P_s0_cb_Wdo_mp,
    P_s0_cb_Wdo_mm,
    P_s0_oo_W1,
    P_s0_oo_W2,
    P_s0_oo_Wpp,
    P_s0_oo_Wpm,
    P_s0_ls2,
    P_s0_cb_kap_e,
    P_s0_cb_kap_o,
    // Stage 2B Catcher (53 tensors: 90..142)
    P_s1_cat_eta,
    P_s1_cat_dtc,
    P_s1_cat_g1,
    P_s1_dw_pp,
    P_s1_dw_pm,
    P_s1_dw_mp,
    P_s1_dw_mm,
    P_s1_dr_mp_e,
    P_s1_dr_mm_e,
    P_s1_dr_mp_o,
    P_s1_dr_mm_o,
    P_s1_dw2_pp,
    P_s1_dw2_pm,
    P_s1_dw2_mp,
    P_s1_dw2_mm,
    P_s1_pw_pp,
    P_s1_pw_pm,
    P_s1_pw_mp,
    P_s1_pw_mm,
    P_s1_pw_diag,
    P_s1_ls1,
    P_s1_cat_g3,
    P_s1_att_Wq,
    P_s1_att_Wk,
    P_s1_att_Wve,
    P_s1_att_Woe_pp,
    P_s1_att_Woe_pm,
    P_s1_att_yk_b,
    P_s1_att_yk_xi,
    P_s1_ls3,
    P_s1_cat_g2,
    P_s1_se_W1pp,
    P_s1_se_W2pp,
    P_s1_se_bpp,
    P_s1_se_W1pm,
    P_s1_se_W2pm,
    P_s1_cb_Wge,
    P_s1_cb_Wue,
    P_s1_cb_ce,
    P_s1_cb_Wde_pp,
    P_s1_cb_Wde_pm,
    P_s1_cb_Wgo,
    P_s1_cb_Wuo,
    P_s1_cb_co,
    P_s1_cb_Wdo_mp,
    P_s1_cb_Wdo_mm,
    P_s1_oo_W1,
    P_s1_oo_W2,
    P_s1_oo_Wpp,
    P_s1_oo_Wpm,
    P_s1_ls2,
    P_s1_cb_kap_e,
    P_s1_cb_kap_o,
    // NEW S8 Upgrade #1: Stage 1 (u_stem) -> Stage 2B Direct Skip Anchor (2 tensors: 143..144)
    P_s1_skip_u_gate,
    P_s1_skip_u_scale,
    // Upgraded Readout (9 tensors: 145..153; p_U in NF4_G32, p_V in ROW_I8, h_wv/h_wm/p_w in FP16)
    P_gf,
    P_h_wv,
    P_h_bv,
    P_h_wm,
    P_h_bm,
    P_p_w,
    P_p_U,
    P_p_V,
    P_p_b,
    P_COUNT = 154,
};

constexpr int kS8Stage0FirstId = static_cast<int>(P_s0_cat_eta);  // 37
constexpr int kS8Stage1FirstId = static_cast<int>(P_s1_cat_eta);  // 90
static_assert(kS8Stage0FirstId == 37 && kS8Stage1FirstId == 37 + S2L_COUNT,
              "Stage 2A and Stage 2B must occupy contiguous 53-tensor blocks");

constexpr ParamId StageParamId(int stage, Stage2LocalId local) {
    return static_cast<ParamId>(kS8Stage0FirstId + stage * S2L_COUNT + static_cast<int>(local));
}

struct ParamSpec {
    const char* name;
    int rows;
    int cols;
    int numel;
    int offset;
    StoreKind store_kind;
    bool is_nf4;
    bool is_nf3;
    OptGroup opt_group;
};

namespace detail {
struct RawSpec {
    const char* name;
    int rows;
    int cols;
    StoreKind store_kind;
    OptGroup opt_group;
};

constexpr int Tri(int n) { return n * (n + 1) / 2; }

#define S8_STAGE_SPECS(PFX) \
    {PFX "cat_eta",   1,             kS8Dtot,          SK_F16,        OG_ADAM_NODECAY}, \
    {PFX "cat_dtc",   1,             kS8Dtot,          SK_F16,        OG_ADAM_NODECAY}, \
    {PFX "cat_g1",    1,             kS8Dtot,          SK_F16,        OG_ADAM_NODECAY}, \
    {PFX "dw_pp",     kS8Deh,        5,                SK_ROW_I8,     OG_ADAM_DECAY},   \
    {PFX "dw_pm",     kS8Deh,        5,                SK_ROW_I8,     OG_ADAM_DECAY},   \
    {PFX "dw_mp",     kS8Doh,        5,                SK_ROW_I8,     OG_ADAM_DECAY},   \
    {PFX "dw_mm",     kS8Doh,        5,                SK_ROW_I8,     OG_ADAM_DECAY},   \
    {PFX "dr_mp_e",   kS8De,         3,                SK_ROW_I8,     OG_ADAM_DECAY},   \
    {PFX "dr_mm_e",   kS8De,         3,                SK_ROW_I8,     OG_ADAM_DECAY},   \
    {PFX "dr_mp_o",   kS8Do,         3,                SK_ROW_I8,     OG_ADAM_DECAY},   \
    {PFX "dr_mm_o",   kS8Do,         3,                SK_ROW_I8,     OG_ADAM_DECAY},   \
    {PFX "dw2_pp",    kS8Deh,        kS8R2Taps,        SK_VEC_I8,     OG_ADAM_DECAY},   \
    {PFX "dw2_pm",    kS8Deh,        kS8R2Taps,        SK_VEC_I8,     OG_ADAM_DECAY},   \
    {PFX "dw2_mp",    kS8Doh,        kS8R2Taps,        SK_VEC_I8,     OG_ADAM_DECAY},   \
    {PFX "dw2_mm",    kS8Doh,        kS8R2Taps,        SK_VEC_I8,     OG_ADAM_DECAY},   \
    {PFX "pw_pp",     kS8Deh,        kS8InPwE,         SK_NF4_G32,    OG_MUON},         \
    {PFX "pw_pm",     kS8Deh,        kS8InPwE,         SK_NF4_G32,    OG_MUON},         \
    {PFX "pw_mp",     kS8Doh,        kS8InPwO,         SK_NF4_G32,    OG_MUON},         \
    {PFX "pw_mm",     kS8Doh,        kS8InPwO,         SK_NF4_G32,    OG_MUON},         \
    {PFX "pw_diag",   1,             kS8Dtot,          SK_F16,        OG_ADAM_NODECAY}, \
    {PFX "ls1",       1,             kS8Dtot,          SK_F16,        OG_ADAM_NODECAY}, \
    {PFX "cat_g3",    1,             kS8De,            SK_F16,        OG_ADAM_NODECAY}, \
    {PFX "att_Wq",    kS8Hp * kS8Dh, kS8De,            SK_ROW_I8,     OG_MUON},         \
    {PFX "att_Wk",    kS8Hp * kS8Dh, kS8De,            SK_ROW_I8,     OG_MUON},         \
    {PFX "att_Wve",   kS8Hp * kS8Dve,kS8De,            SK_NF4_G32,    OG_MUON},         \
    {PFX "att_Woe_pp",kS8Deh,        kS8Hp * kS8Dve,   SK_NF4_G32,    OG_MUON},         \
    {PFX "att_Woe_pm",kS8Deh,        kS8Hp * kS8Dve,   SK_NF4_G32,    OG_MUON},         \
    {PFX "att_yk_b",  1,             kS8Hp,            SK_F16,        OG_ADAM_NODECAY}, \
    {PFX "att_yk_xi", 1,             kS8Hp,            SK_F16,        OG_ADAM_NODECAY}, \
    {PFX "ls3",       1,             kS8De,            SK_F16,        OG_ADAM_NODECAY}, \
    {PFX "cat_g2",    1,             kS8Dtot,          SK_F16,        OG_ADAM_NODECAY}, \
    {PFX "se_W1pp",   kS8SeR,        kS8Cpp,           SK_NF4_G32,    OG_MUON},         \
    {PFX "se_W2pp",   kS8Cpp,        kS8SeR,           SK_NF4_G32,    OG_MUON},         \
    {PFX "se_bpp",    1,             kS8Cpp,           SK_F16,        OG_ADAM_NODECAY}, \
    {PFX "se_W1pm",   kS8SePmR,      kS8Deh,           SK_NF4_G32,    OG_MUON},         \
    {PFX "se_W2pm",   kS8Deh,        kS8SePmR,         SK_NF4_G32,    OG_MUON},         \
    {PFX "cb_Wge",    kS8Me,         kS8De,            SK_NF3_G16_U8, OG_MUON},         \
    {PFX "cb_Wue",    kS8Me,         kS8De,            SK_NF3_G16_U8, OG_MUON},         \
    {PFX "cb_ce",     kS8Me,         2,                SK_F16,        OG_ADAM_NODECAY}, \
    {PFX "cb_Wde_pp", kS8Deh,        kS8Me,            SK_NF3_G16_U8, OG_MUON},         \
    {PFX "cb_Wde_pm", kS8Deh,        kS8Me,            SK_NF3_G16_U8, OG_MUON},         \
    {PFX "cb_Wgo",    kS8Mo,         kS8De,            SK_NF3_G16_U8, OG_MUON},         \
    {PFX "cb_Wuo",    kS8Mo,         kS8Do,            SK_NF3_G16_U8, OG_MUON},         \
    {PFX "cb_co",     kS8Mo,         2,                SK_F16,        OG_ADAM_NODECAY}, \
    {PFX "cb_Wdo_mp", kS8Doh,        kS8Mo,            SK_NF3_G16_U8, OG_MUON},         \
    {PFX "cb_Wdo_mm", kS8Doh,        kS8Mo,            SK_NF3_G16_U8, OG_MUON},         \
    {PFX "oo_W1",     kS8Moo,        kS8Do,            SK_NF3_G16_U8, OG_MUON},         \
    {PFX "oo_W2",     kS8Moo,        kS8Do,            SK_NF3_G16_U8, OG_MUON},         \
    {PFX "oo_Wpp",    kS8Deh,        kS8Moo,           SK_NF3_G16_U8, OG_MUON},         \
    {PFX "oo_Wpm",    kS8Deh,        kS8Moo,           SK_NF3_G16_U8, OG_MUON},         \
    {PFX "ls2",       1,             kS8Dtot,          SK_F16,        OG_ADAM_NODECAY}, \
    {PFX "cb_kap_e",  1,             kS8Me,            SK_F16,        OG_ADAM_NODECAY}, \
    {PFX "cb_kap_o",  1,             kS8Mo,            SK_F16,        OG_ADAM_NODECAY}

constexpr RawSpec kRawSpecs[P_COUNT] = {
    // Stage-1 PDE (0..31) — Exact S6/S7 Chiral S^2-LLG Hamiltonian Core (4,704 B)
    {"pde_SA_EE", 1, Tri(2 * kS8P),   SK_VEC_I8, OG_ADAM_DECAY},
    {"pde_SA_OO", 1, Tri(4 * kS8P),   SK_VEC_I8, OG_ADAM_DECAY},
    {"pde_SB_pp", 1, Tri(kS8P),       SK_VEC_I8, OG_ADAM_DECAY},
    {"pde_SB_pm", 1, Tri(kS8P),       SK_VEC_I8, OG_ADAM_DECAY},
    {"pde_SB_mp", 1, Tri(2 * kS8P),   SK_VEC_I8, OG_ADAM_DECAY},
    {"pde_SB_mm", 1, Tri(2 * kS8P),   SK_VEC_I8, OG_ADAM_DECAY},
    {"pde_SC_pp", 1, Tri(kS8P),       SK_VEC_I8, OG_ADAM_DECAY},
    {"pde_SC_pm", 1, Tri(kS8P),       SK_VEC_I8, OG_ADAM_DECAY},
    {"pde_SC_mp", 1, Tri(2 * kS8P),   SK_VEC_I8, OG_ADAM_DECAY},
    {"pde_SC_mm", 1, Tri(2 * kS8P),   SK_VEC_I8, OG_ADAM_DECAY},
    {"pde_SD_EE", 1, Tri(2 * kS8P),   SK_VEC_I8, OG_ADAM_DECAY},
    {"pde_SD_OO", 1, Tri(4 * kS8P),   SK_VEC_I8, OG_ADAM_DECAY},
    {"pde_dm_r1", 2 * kS8P, 2 * kS8P, SK_ROW_I8, OG_ADAM_DECAY},
    {"pde_dm_b2", 2 * kS8P, 2 * kS8P, SK_ROW_I8, OG_ADAM_DECAY},
    {"pde_Am_EE", 1, Tri(2 * kS8P),   SK_VEC_I8, OG_ADAM_DECAY},
    {"pde_Am_OO", 1, Tri(4 * kS8P),   SK_VEC_I8, OG_ADAM_DECAY},
    {"pde_Ae_pp", 1, Tri(kS8P),       SK_VEC_I8, OG_ADAM_DECAY},
    {"pde_Ae_pm", 1, Tri(kS8P),       SK_VEC_I8, OG_ADAM_DECAY},
    {"pde_Ae_mp", 1, Tri(2 * kS8P),   SK_VEC_I8, OG_ADAM_DECAY},
    {"pde_Ae_mm", 1, Tri(2 * kS8P),   SK_VEC_I8, OG_ADAM_DECAY},
    {"pde_hz",    1, kS8P,            SK_F16,    OG_ADAM_NODECAY},
    {"pde_bT",    kS8Hs, 3,           SK_F16,    OG_ADAM_NODECAY},
    {"pde_om",    1, kS8P,            SK_F16,    OG_ADAM_NODECAY},
    {"pde_gam",   1, kS8P,            SK_F16,    OG_ADAM_NODECAY},
    {"on_Wpp",    kS8Mon, kS8P,       SK_ROW_I8, OG_MUON},
    {"on_Wpm",    kS8Mon, kS8P,       SK_ROW_I8, OG_MUON},
    {"on_Wmp",    kS8Mon, 2 * kS8P,   SK_ROW_I8, OG_MUON},
    {"on_Wmm",    kS8Mon, 2 * kS8P,   SK_ROW_I8, OG_MUON},
    {"on_bocc",   1, kS8Mon,          SK_F16,    OG_ADAM_NODECAY},
    {"on_bemp",   1, kS8Mon,          SK_F16,    OG_ADAM_NODECAY},
    {"on_bsgn",   1, kS8Mon,          SK_F16,    OG_ADAM_NODECAY},
    {"on_al",     1, kS8Mon,          SK_F16,    OG_ADAM_NODECAY},
    // Stem (32..36) — 4,568 B
    {"st_Wpp",    kS8Deh, kS8Fpp,     SK_ROW_I8, OG_MUON},
    {"st_bpp",    1, kS8Deh,          SK_F16,    OG_ADAM_NODECAY},
    {"st_Wpm",    kS8Deh, kS8Fpm,     SK_ROW_I8, OG_MUON},
    {"st_Wmp",    kS8Doh, kS8Fmp,     SK_ROW_I8, OG_MUON},
    {"st_Wmm",    kS8Doh, kS8Fmm,     SK_ROW_I8, OG_MUON},
    // Stage 2A Catcher (37..89)
    S8_STAGE_SPECS("s0_"),
    // Stage 2B Catcher (90..142)
    S8_STAGE_SPECS("s1_"),
    // Stage 1 (u_stem) -> Stage 2B Direct Skip Anchor (143..144) — 448 B (< 2 KiB!)
    {"s1_skip_u_gate",  1, kS8Dtot,   SK_F16,    OG_ADAM_NODECAY},
    {"s1_skip_u_scale", 1, kS8Dtot,   SK_F16,    OG_ADAM_NODECAY},
    // Readout (145..153) — p_U in NF4_G32, p_V in ROW_I8, h_wv/h_wm/p_w in FP16
    {"gf",        1, kS8Dtot,         SK_F16,    OG_ADAM_NODECAY},
    {"h_wv",      1, kS8Zval,         SK_F16,    OG_ADAM_DECAY},
    {"h_bv",      1, 1,               SK_F16,    OG_ADAM_NODECAY},
    {"h_wm",      1, kS8Zval,         SK_F16,    OG_ADAM_DECAY},
    {"h_bm",      1, 1,               SK_F16,    OG_ADAM_NODECAY},
    {"p_w",       1, kS8De,           SK_F16,    OG_ADAM_DECAY},
    {"p_U",       kS8Pr, kS8De,       SK_NF4_G32,OG_MUON},
    {"p_V",       kS8Pr, kS8Z,        SK_ROW_I8, OG_MUON},
    {"p_b",       1, 1,               SK_F16,    OG_ADAM_NODECAY},
};
#undef S8_STAGE_SPECS

struct SpecTable {
    ParamSpec specs[P_COUNT];
    int total_params;
    int stage_param_stride;
    int exact_packed_bytes;
    int nf4_count;
    int nf3_count;
    int muon_count;
    int adam_d_count;
    int adam_nd_count;
    bool nf4_all_div32;
    bool nf3_all_div16;
    bool stages_identical_layout;
};

constexpr SpecTable BuildSpecTable() {
    SpecTable t{};
    int off = 0;
    int bytes = 0;
    int nf4_c = 0, nf3_c = 0;
    int mc = 0, adc = 0, andc = 0;
    bool div32 = true, div16 = true;
    for (int i = 0; i < P_COUNT; ++i) {
        const auto& r = kRawSpecs[i];
        const int n = r.rows * r.cols;
        const bool is4 = (r.store_kind == SK_NF4_G32);
        const bool is3 = (r.store_kind == SK_NF3_G16_U8);
        t.specs[i] = ParamSpec{r.name, r.rows, r.cols, n, off, r.store_kind, is4, is3, r.opt_group};
        off += n;
        if (r.opt_group == OG_MUON) ++mc;
        else if (r.opt_group == OG_ADAM_DECAY) ++adc;
        else ++andc;
        if (is3) {
            ++nf3_c;
            if ((n % kS8Nf3Group) != 0) div16 = false;
            const int ng = n / kS8Nf3Group;
            bytes += 2 + ng + 6 * ng;  // 2 B FP16 macro-scale + ng u8 sub-scales + 6*ng 48-bit bitstreams
        } else if (is4) {
            ++nf4_c;
            if ((n % kS8Nf4Group) != 0) div32 = false;
            bytes += (n / 2) + 2 * (n / kS8Nf4Group);
        } else if (r.store_kind == SK_ROW_I8) {
            bytes += n + 2 * r.rows;
        } else if (r.store_kind == SK_VEC_I8) {
            bytes += n + 2;
        } else {
            bytes += 2 * n;
        }
    }
    t.total_params = off;
    t.stage_param_stride = t.specs[kS8Stage1FirstId].offset - t.specs[kS8Stage0FirstId].offset;
    t.exact_packed_bytes = bytes;
    t.nf4_count = nf4_c;
    t.nf3_count = nf3_c;
    t.muon_count = mc;
    t.adam_d_count = adc;
    t.adam_nd_count = andc;
    t.nf4_all_div32 = div32;
    t.nf3_all_div16 = div16;
    bool same = true;
    for (int k = 0; k < SP_COUNT; ++k) {
        const auto& a = t.specs[kS8Stage0FirstId + k];
        const auto& b = t.specs[kS8Stage1FirstId + k];
        if (b.offset - a.offset != t.stage_param_stride || a.numel != b.numel ||
            a.rows != b.rows || a.cols != b.cols || a.store_kind != b.store_kind) {
            same = false;
        }
    }
    t.stages_identical_layout = same;
    return t;
}

constexpr SpecTable kBuiltSpecs = BuildSpecTable();
}  // namespace detail

constexpr int kS8TotalParams       = detail::kBuiltSpecs.total_params;
constexpr int kS8StageParamStride  = detail::kBuiltSpecs.stage_param_stride;
constexpr int kS8ExactPackedBytes  = detail::kBuiltSpecs.exact_packed_bytes;
constexpr int kS8Nf4TensorCount    = detail::kBuiltSpecs.nf4_count;
constexpr int kS8Nf3TensorCount    = detail::kBuiltSpecs.nf3_count;
constexpr int kS8ExactDiskBytes    = 8 + 8 + kS8HeaderNcfg * 4 + 32 + P_COUNT * 12 + kS8ExactPackedBytes;

static_assert(P_COUNT == 154, "Strip 8 must have exactly 154 deployed parameter tensors");
static_assert(kS8TotalParams == 223333, "Strip 8 must have exactly 223,333 trainable deployed parameters (+27.0% vs S7)");
static_assert(kS8ExactPackedBytes == 126726, "Strip 8 exact packed payload must be 126,726 B (123.76 KiB <= 127,390 B)");
static_assert(kS8ExactPackedBytes <= 127390, "Strip 8 payload must stay strictly <= S7 127,390 B cap");
static_assert(kS8ExactDiskBytes == 128862 && kS8ExactDiskBytes <= 129386, "Strip 8 full disk file must stay <= 129,386 B");
static_assert(kS8Nf3TensorCount == 24, "Strip 8 must have 24 NF3_G16_U8 flat-MP matrices (12 per stage)");
static_assert(kS8Nf4TensorCount == 23, "Strip 8 must have 23 NF4_G32 sensitive matrices (11 per stage + p_U)");
static_assert(detail::kBuiltSpecs.nf3_all_div16, "All 24/24 NF3_G16_U8 matrices must satisfy numel % 16 == 0");
static_assert(detail::kBuiltSpecs.nf4_all_div32, "All 23/23 NF4_G32 matrices must satisfy numel % 32 == 0");
static_assert(detail::kBuiltSpecs.stages_identical_layout, "Stage 2A and Stage 2B must have identical 53-tensor stride");
static_assert(detail::kBuiltSpecs.muon_count == 60 && detail::kBuiltSpecs.adam_d_count == 47 &&
              detail::kBuiltSpecs.adam_nd_count == 47, "OptGroup split must be 60 Muon / 47 AdamD / 47 AdamND");

// Inline constexpr accessors (host + device safe)
constexpr const ParamSpec& S8Param(ParamId id) {
    return detail::kBuiltSpecs.specs[static_cast<int>(id)];
}
constexpr const ParamSpec& S8StageParam(int stage, Stage2LocalId local) {
    return detail::kBuiltSpecs.specs[kS8Stage0FirstId + stage * S2L_COUNT + static_cast<int>(local)];
}
constexpr const ParamSpec* S8AllParams() {
    return detail::kBuiltSpecs.specs;
}
constexpr int S8StageLocalOffset(Stage2LocalId local) {
    return detail::kBuiltSpecs.specs[kS8Stage0FirstId + static_cast<int>(local)].offset -
           detail::kBuiltSpecs.specs[kS8Stage0FirstId].offset;
}
constexpr int kS8Stage0BaseOffset = detail::kBuiltSpecs.specs[kS8Stage0FirstId].offset;
constexpr int kS8Stage1BaseOffset = detail::kBuiltSpecs.specs[kS8Stage1FirstId].offset;
constexpr int kS8Stage2Offset[kS8NumStages] = {kS8Stage0BaseOffset, kS8Stage1BaseOffset};

// ============================================================================
// 3. Training-Only 0-Byte-at-Export Aux Heads (AuxPdeHead + 121-Cell AuxOwn)
// ============================================================================
// AuxPdeHead (8 tensors, 12,915 params) + AuxOwn (1 tensor: aux_own_w[40], NO bias!)
// aux_own_w reads nx_pm (exact C_2=+1, sigma=-1 subspace of final RMS-normed X_B):
//   own_pred[i] = tanh(dot(aux_own_w, nx_pm[:, i])) -> bit-exact C_2 x sigma match to own_d2b[121]!
// Auto-pruned at deployment (+0 B deployed!).
enum AuxParamId : int {
    AUX_pol_w1 = 0,  // [48, 72]
    AUX_pol_b1,      // [48]
    AUX_pol_w2,      // [1, 48]
    AUX_pol_b2,      // [1]
    AUX_val_w1,      // [48, 192]
    AUX_val_b1,      // [48]
    AUX_val_w2,      // [2, 48]
    AUX_val_b2,      // [2]
    AUX_own_w,       // [1, 40] (reads nx_pm[0..39], NO bias -> exact C_2=+1, sigma=-1!)
    AUX_COUNT = 9,
};

struct AuxSpec {
    const char* name;
    int rows;
    int cols;
    int numel;
    int offset;
    bool weight_decay;
};

namespace detail {
struct RawAux {
    const char* name;
    int rows;
    int cols;
    bool weight_decay;
};
constexpr RawAux kRawAux[AUX_COUNT] = {
    {"aux_pol_w1", kS8AuxHid, kS8AuxFe,    true},
    {"aux_pol_b1", 1,         kS8AuxHid,   false},
    {"aux_pol_w2", 1,         kS8AuxHid,   true},
    {"aux_pol_b2", 1,         1,           false},
    {"aux_val_w1", kS8AuxHid, kS8AuxZg,    true},
    {"aux_val_b1", 1,         kS8AuxHid,   false},
    {"aux_val_w2", 2,         kS8AuxHid,   true},
    {"aux_val_b2", 1,         2,           false},
    {"aux_own_w",  1,         kS8AuxOwnDim,true},
};
struct AuxTable {
    AuxSpec specs[AUX_COUNT];
    int total;
};
constexpr AuxTable BuildAuxTable() {
    AuxTable t{};
    int off = 0;
    for (int i = 0; i < AUX_COUNT; ++i) {
        const auto& r = kRawAux[i];
        const int n = r.rows * r.cols;
        t.specs[i] = AuxSpec{r.name, r.rows, r.cols, n, off, r.weight_decay};
        off += n;
    }
    t.total = off;
    return t;
}
constexpr AuxTable kBuiltAux = BuildAuxTable();
}  // namespace detail

constexpr int kS8TotalAuxParams = detail::kBuiltAux.total;
static_assert(kS8TotalAuxParams == 12955, "AuxPdeHead (12,915) + AuxOwn121 (40) must total 12,955 training-only params");

constexpr const AuxSpec& S8AuxParam(AuxParamId id) {
    return detail::kBuiltAux.specs[static_cast<int>(id)];
}
constexpr const AuxSpec* S8AllAuxParams() {
    return detail::kBuiltAux.specs;
}

// ============================================================================
// 4. Exact IEEE-754 FP16 Conversion (Host Bit-Exact Round-to-Nearest-Even)
// ============================================================================
inline uint16_t F32ToFp16Bits(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int exp = int((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (((u >> 23) & 0xFFu) == 0xFFu) {
        return uint16_t(sign | 0x7C00u | (mant ? (0x0200u | (mant >> 13)) : 0u));
    }
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant |= 0x800000u;
        const int shift = 14 - exp;
        uint32_t half_m = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t half_bit = 1u << (shift - 1);
        if (rem > half_bit || (rem == half_bit && (half_m & 1u))) ++half_m;
        return uint16_t(sign | half_m);
    }
    if (exp >= 31) return uint16_t(sign | 0x7C00u);
    uint32_t half_m = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_m & 1u))) {
        ++half_m;
        if (half_m == 0x0400u) {
            half_m = 0;
            ++exp;
            if (exp >= 31) return uint16_t(sign | 0x7C00u);
        }
    }
    return uint16_t(sign | (uint32_t(exp) << 10) | half_m);
}

inline float Fp16BitsToF32(uint16_t h) {
    const uint32_t s = uint32_t(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t f = 0;
    if (e == 0) {
        if (m == 0) {
            f = s;
        } else {
            e = 1;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            m &= 0x3FFu;
            f = s | ((e + 127 - 15) << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 127 - 15) << 23) | (m << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, 4);
    return out;
}

// ============================================================================
// 5. Exact Host Quantizers: QLoRA NF4_G32 (kind=3) & NF3_LM_G16_U8 (kind=4)
// ============================================================================
inline uint8_t Nf4Bucketize(float z) {
    uint8_t lo = 0, hi = 15;
    while (lo < hi) {
        const uint8_t mid = uint8_t((lo + hi) >> 1);
        if (z > kQloraNf4Mid[mid]) lo = uint8_t(mid + 1);
        else hi = mid;
    }
    return lo;
}

inline uint8_t Nf3Bucketize(float z) {
    uint8_t lo = 0, hi = 7;
    while (lo < hi) {
        const uint8_t mid = uint8_t((lo + hi) >> 1);
        if (z > kQloraNf3Mid[mid]) lo = uint8_t(mid + 1);
        else hi = mid;
    }
    return lo;
}

inline void PackQloraNf4Host(const float* src, int numel, int group_size, int opt_steps,
                             std::vector<uint16_t>& out_scales_f16,
                             std::vector<uint8_t>& out_packed_u8,
                             float* out_deq = nullptr) {
    if (group_size <= 0 || (numel % group_size) != 0 || (numel & 1) != 0) {
        throw std::runtime_error("PackQloraNf4Host: invalid numel/group_size");
    }
    const int n_groups = numel / group_size;
    out_scales_f16.resize(static_cast<size_t>(n_groups));
    out_packed_u8.assign(static_cast<size_t>(numel / 2), 0u);

    for (int g = 0; g < n_groups; ++g) {
        const float* wg = src + size_t(g) * group_size;
        float s = 0.0f;
        for (int k = 0; k < group_size; ++k) s = std::max(s, std::fabs(wg[k]));
        const int steps = std::max(1, opt_steps);
        for (int st = 0; st < steps; ++st) {
            const float inv_s = 1.0f / std::max(s, 1e-7f);
            float num = 0.0f, den = 0.0f;
            for (int k = 0; k < group_size; ++k) {
                const uint8_t qid = Nf4Bucketize(wg[k] * inv_s);
                const float qv = kQloraNf4Lut[qid];
                num += wg[k] * qv;
                den += qv * qv;
            }
            if (opt_steps > 0) s = std::max(0.0f, num / std::max(den, 1e-12f));
        }
        const uint16_t s16 = F32ToFp16Bits(s);
        const float s_deq = Fp16BitsToF32(s16);
        out_scales_f16[static_cast<size_t>(g)] = s16;
        const float inv_s = 1.0f / std::max(s_deq, 1e-7f);
        const size_t base = size_t(g) * group_size;
        for (int k = 0; k < group_size; ++k) {
            const uint8_t qid = (s16 == 0) ? 7u : Nf4Bucketize(wg[k] * inv_s);
            const size_t pos = base + size_t(k);
            if ((pos & 1u) == 0u) out_packed_u8[pos >> 1] |= (qid & 0x0Fu);
            else                  out_packed_u8[pos >> 1] |= uint8_t((qid & 0x0Fu) << 4);
            if (out_deq) out_deq[pos] = (s16 == 0) ? 0.0f : (kQloraNf4Lut[qid] * s_deq);
        }
    }
}

// Double-quantized NF3_LM_G16_U8 (kind=4):
//   - 1 FP16 macro-scale S_T (2 B)
//   - ng uint8 group sub-scales q_g in [0..255]: s_g = S_T * (q_g / 255.0f) (ng B)
//   - 6*ng packed bytes: each 16-element group packs 16 x 3b = 48 bits LSB-first into 6 bytes!
//     bit_pos = 3 * k; qid = (u48 >> (3*k)) & 7u.
//   Exact packed bytes = 2 + 7 * (numel / 16).
inline void PackQloraNf3U8Host(const float* src, int numel, int group_size, int opt_steps,
                               uint16_t& out_tensor_scale_f16,
                               std::vector<uint8_t>& out_group_scales_u8,
                               std::vector<uint8_t>& out_packed_u8,
                               float* out_deq = nullptr) {
    if (group_size != 16 || (numel % 16) != 0) {
        throw std::runtime_error("PackQloraNf3U8Host: requires group_size=16 and numel%16==0");
    }
    const int n_groups = numel / 16;
    std::vector<float> s_opt(static_cast<size_t>(n_groups), 0.0f);
    float s_max = 0.0f;

    for (int g = 0; g < n_groups; ++g) {
        const float* wg = src + size_t(g) * 16;
        float s = 0.0f;
        for (int k = 0; k < 16; ++k) s = std::max(s, std::fabs(wg[k]));
        const int steps = std::max(1, opt_steps);
        for (int st = 0; st < steps; ++st) {
            const float inv_s = 1.0f / std::max(s, 1e-7f);
            float num = 0.0f, den = 0.0f;
            for (int k = 0; k < 16; ++k) {
                const uint8_t qid = Nf3Bucketize(wg[k] * inv_s);
                const float qv = kQloraNf3Lut[qid];
                num += wg[k] * qv;
                den += qv * qv;
            }
            if (opt_steps > 0) s = std::max(0.0f, num / std::max(den, 1e-12f));
        }
        s_opt[static_cast<size_t>(g)] = s;
        s_max = std::max(s_max, s);
    }

    out_tensor_scale_f16 = F32ToFp16Bits(std::max(s_max, 1e-7f));
    const float s_T = Fp16BitsToF32(out_tensor_scale_f16);
    out_group_scales_u8.resize(static_cast<size_t>(n_groups));
    out_packed_u8.assign(static_cast<size_t>(n_groups) * 6u, 0u);

    for (int g = 0; g < n_groups; ++g) {
        const float* wg = src + size_t(g) * 16;
        int qg = int(std::nearbyint((s_opt[static_cast<size_t>(g)] / std::max(s_T, 1e-12f)) * 255.0f));
        qg = std::max(0, std::min(255, qg));
        out_group_scales_u8[static_cast<size_t>(g)] = uint8_t(qg);
        const float s_deq = s_T * (float(qg) * (1.0f / 255.0f));
        const float inv_s = 1.0f / std::max(s_deq, 1e-7f);

        uint64_t bits48 = 0ull;
        const size_t base = size_t(g) * 16u;
        for (int k = 0; k < 16; ++k) {
            const uint8_t qid = (qg == 0) ? 3u : Nf3Bucketize(wg[k] * inv_s);
            bits48 |= (uint64_t(qid & 7u) << (3 * k));
            if (out_deq) out_deq[base + size_t(k)] = (qg == 0) ? 0.0f : (kQloraNf3Lut[qid] * s_deq);
        }
        for (int b = 0; b < 6; ++b) {
            out_packed_u8[size_t(g) * 6u + size_t(b)] = uint8_t((bits48 >> (8 * b)) & 0xFFu);
        }
    }
}

// ============================================================================
// 6. Native Host Parameter Initialization (Contractive Dual-Stage + S8 Upgrades)
// ============================================================================
inline void InitS8Params(std::vector<float>& params, uint64_t seed = 8081) {
    params.assign(kS8TotalParams, 0.0f);
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    auto fill_n = [&](ParamId id, double std_dev) {
        const auto& sp = S8Param(id);
        float* dst = params.data() + sp.offset;
        for (int i = 0; i < sp.numel; ++i) dst[i] = float(nd(rng) * std_dev);
    };
    auto fill_c = [&](ParamId id, float v) {
        const auto& sp = S8Param(id);
        float* dst = params.data() + sp.offset;
        for (int i = 0; i < sp.numel; ++i) dst[i] = v;
    };

    // 1. Stage-1 PDE (identical exact C_2 x sigma spin-irrep initialization to S6/S7)
    constexpr int Hs = kS8Hs, P = kS8P, D = kS8D;
    constexpr double inv_s2 = 0.70710678118654752440;
    std::vector<double> sg(D, 1.0), Rs(D * D, 0.0), Q(D * D, 0.0);
    for (int a = 0; a < Hs; ++a) { sg[3 * a] = -1.0; sg[3 * a + 1] = -1.0; sg[3 * a + 2] = 1.0; }
    for (int k = 0; k < P; ++k) {
        int a = 2 * k, b = 2 * k + 1;
        Rs[(3 * a + 0) * D + 3 * b + 1] = 1.0; Rs[(3 * a + 1) * D + 3 * b + 0] = 1.0; Rs[(3 * a + 2) * D + 3 * b + 2] = -1.0;
        Rs[(3 * b + 0) * D + 3 * a + 1] = 1.0; Rs[(3 * b + 1) * D + 3 * a + 0] = 1.0; Rs[(3 * b + 2) * D + 3 * a + 2] = -1.0;
    }
    int row = 0;
    for (int k = 0; k < P; ++k) { int a = 2 * k, b = 2 * k + 1; Q[row * D + 3 * a + 2] = inv_s2; Q[row * D + 3 * b + 2] = -inv_s2; ++row; }
    for (int k = 0; k < P; ++k) { int a = 2 * k, b = 2 * k + 1; Q[row * D + 3 * a + 2] = inv_s2; Q[row * D + 3 * b + 2] = inv_s2;  ++row; }
    for (int k = 0; k < P; ++k) {
        int a = 2 * k, b = 2 * k + 1;
        Q[row * D + 3 * a + 0] = inv_s2; Q[row * D + 3 * b + 1] = inv_s2; ++row;
        Q[row * D + 3 * a + 1] = inv_s2; Q[row * D + 3 * b + 0] = inv_s2; ++row;
    }
    for (int k = 0; k < P; ++k) {
        int a = 2 * k, b = 2 * k + 1;
        Q[row * D + 3 * a + 0] = inv_s2; Q[row * D + 3 * b + 1] = -inv_s2; ++row;
        Q[row * D + 3 * a + 1] = inv_s2; Q[row * D + 3 * b + 0] = -inv_s2; ++row;
    }
    auto matmul = [&](const std::vector<double>& A, const std::vector<double>& B, bool transB) {
        std::vector<double> C(D * D, 0.0);
        for (int i = 0; i < D; ++i)
            for (int k = 0; k < D; ++k) {
                double aik = A[i * D + k];
                if (aik == 0.0) continue;
                for (int j = 0; j < D; ++j)
                    C[i * D + j] += aik * (transB ? B[j * D + k] : B[k * D + j]);
            }
        return C;
    };
    auto proj_sym = [&](const std::vector<double>& M, bool sig_even) {
        std::vector<double> S(D * D, 0.0);
        for (int i = 0; i < D; ++i)
            for (int j = 0; j < D; ++j) {
                double s = 0.5 * (M[i * D + j] + M[j * D + i]);
                S[i * D + j] = 0.5 * (s + sg[i] * sg[j] * s);
            }
        if (sig_even) {
            auto T1 = matmul(Rs, S, false);
            auto T2 = matmul(T1, Rs, false);
            for (int i = 0; i < D * D; ++i) S[i] = 0.5 * (S[i] + T2[i]);
        }
        auto QS = matmul(Q, S, false);
        return matmul(QS, Q, true);
    };
    auto pack_triu = [&](ParamId id, const std::vector<double>& M, int r0, int n) {
        float* dst = params.data() + S8Param(id).offset;
        int idx = 0;
        for (int r = 0; r < n; ++r)
            for (int c = r; c < n; ++c)
                dst[idx++] = float(M[(r0 + r) * D + (r0 + c)]);
    };

    double diag_add[4] = {0.45, 0.25, 0.18, 0.0};
    std::vector<double> Mraw[4];
    for (int m = 0; m < 4; ++m) {
        Mraw[m].resize(D * D);
        for (int i = 0; i < D * D; ++i) Mraw[m][i] = nd(rng) * (0.10 / std::sqrt(double(Hs)));
        for (int i = 0; i < D; ++i) Mraw[m][i * D + i] += diag_add[m];
    }
    auto SA = proj_sym(Mraw[0], false);
    pack_triu(P_pde_SA_EE, SA, 0, 2 * P); pack_triu(P_pde_SA_OO, SA, 2 * P, 4 * P);
    auto SB = proj_sym(Mraw[1], true);
    pack_triu(P_pde_SB_pp, SB, 0, P); pack_triu(P_pde_SB_pm, SB, P, P);
    pack_triu(P_pde_SB_mp, SB, 2 * P, 2 * P); pack_triu(P_pde_SB_mm, SB, 4 * P, 2 * P);
    auto SC = proj_sym(Mraw[2], true);
    pack_triu(P_pde_SC_pp, SC, 0, P); pack_triu(P_pde_SC_pm, SC, P, P);
    pack_triu(P_pde_SC_mp, SC, 2 * P, 2 * P); pack_triu(P_pde_SC_mm, SC, 4 * P, 2 * P);
    auto SD = proj_sym(Mraw[3], false);
    pack_triu(P_pde_SD_EE, SD, 0, 2 * P); pack_triu(P_pde_SD_OO, SD, 2 * P, 4 * P);
    fill_n(P_pde_dm_r1, 0.07 / std::sqrt(double(Hs)));
    fill_n(P_pde_dm_b2, 0.07 / std::sqrt(double(Hs)));

    std::vector<double> A0(D * D), A1(D * D);
    for (int i = 0; i < D * D; ++i) { A0[i] = nd(rng) * 0.04; A1[i] = nd(rng) * 0.04; }
    auto Am = proj_sym(A0, false);
    pack_triu(P_pde_Am_EE, Am, 0, 2 * P); pack_triu(P_pde_Am_OO, Am, 2 * P, 4 * P);
    auto Ae = proj_sym(A1, true);
    pack_triu(P_pde_Ae_pp, Ae, 0, P); pack_triu(P_pde_Ae_pm, Ae, P, P);
    pack_triu(P_pde_Ae_mp, Ae, 2 * P, 2 * P); pack_triu(P_pde_Ae_mm, Ae, 4 * P, 2 * P);

    for (int k = 0; k < P; ++k) params[S8Param(P_pde_hz).offset + k] = float(1.0 + nd(rng) * 0.1);
    for (int a = 0; a < Hs; ++a) {
        float* p = params.data() + S8Param(P_pde_bT).offset + 3 * a;
        p[0] = float(nd(rng) * 0.1);
        p[1] = float(1.0 + nd(rng) * 0.1);
        p[2] = float(0.55 + nd(rng) * 0.1);
    }
    for (int k = 0; k < P; ++k) params[S8Param(P_pde_om).offset + k] = (k % 2 == 0) ? 0.35f : -0.35f;
    fill_c(P_pde_gam, 0.65f);
    fill_n(P_on_Wpp, 0.5 / std::sqrt(double(P)));
    fill_n(P_on_Wpm, 0.5 / std::sqrt(double(P)));
    fill_n(P_on_Wmp, 0.5 / std::sqrt(double(2 * P)));
    fill_n(P_on_Wmm, 0.5 / std::sqrt(double(2 * P)));
    fill_n(P_on_bocc, 0.1); fill_n(P_on_bemp, 0.1); fill_n(P_on_bsgn, 0.1); fill_n(P_on_al, 0.15);

    // 2. Stem
    fill_n(P_st_Wpp, 1.0 / std::sqrt(double(kS8Fpp)));
    fill_c(P_st_bpp, 0.0f);
    fill_n(P_st_Wpm, 1.0 / std::sqrt(double(kS8Fpm)));
    fill_n(P_st_Wmp, 1.0 / std::sqrt(double(kS8Fmp)));
    fill_n(P_st_Wmm, 1.0 / std::sqrt(double(kS8Fmm)));

    // 3. Dual Untied Stage-2 Catcher Stages (2A local/mid, 2B global/cut; Hp=3 multi-scale xi init!)
    const double rs = 1.0 / std::sqrt(double(2 * kS8Kcat));
    const double p0 = std::min(0.95, std::max(0.05, (0.55 - kS8EtaMin) / (kS8EtaMax - kS8EtaMin)));
    const float eta_init = float(std::log(p0 / (1.0 - p0)));
    const float ls_init = float(std::atanh(0.75));
    const double yk_xi_init[kS8NumStages][kS8Hp] = {
        {2.0, 3.2, 5.0},  // Stage 2A: sharp local cut, mid bridge, global feeler
        {3.0, 5.2, 7.5},  // Stage 2B: tactical cut, mid-global bridge, full-board wall-to-wall!
    };

    for (int st = 0; st < kS8NumStages; ++st) {
        auto sid = [&](Stage2LocalId l) { return StageParamId(st, l); };
        fill_c(sid(S2L_cat_eta), eta_init);
        fill_c(sid(S2L_cat_dtc), 1.10f);
        fill_c(sid(S2L_cat_g1), 1.0f);
        for (Stage2LocalId l : {S2L_dw_pp, S2L_dw_pm, S2L_dw_mp, S2L_dw_mm}) {
            const ParamId pid = sid(l);
            fill_n(pid, 0.22);
            const auto& sp = S8Param(pid);
            for (int r = 0; r < sp.rows; ++r) params[sp.offset + r * 5] += 0.5f;
        }
        fill_n(sid(S2L_dr_mp_e), 0.18); fill_n(sid(S2L_dr_mm_e), 0.18);
        fill_n(sid(S2L_dr_mp_o), 0.18); fill_n(sid(S2L_dr_mm_o), 0.18);
        // S8 r=2 collinear stencil init (small smooth coupling)
        fill_n(sid(S2L_dw2_pp), 0.10); fill_n(sid(S2L_dw2_pm), 0.10);
        fill_n(sid(S2L_dw2_mp), 0.10); fill_n(sid(S2L_dw2_mm), 0.10);

        fill_n(sid(S2L_pw_pp), rs / std::sqrt(double(kS8InPwE)));
        fill_n(sid(S2L_pw_pm), rs / std::sqrt(double(kS8InPwE)));
        fill_n(sid(S2L_pw_mp), rs / std::sqrt(double(kS8InPwO)));
        fill_n(sid(S2L_pw_mm), rs / std::sqrt(double(kS8InPwO)));
        fill_c(sid(S2L_pw_diag), float(0.25 * rs));
        fill_c(sid(S2L_ls1), ls_init);

        fill_c(sid(S2L_cat_g3), 1.0f);
        fill_n(sid(S2L_att_Wq),  1.0 / std::sqrt(double(kS8De)));
        fill_n(sid(S2L_att_Wk),  1.0 / std::sqrt(double(kS8De)));
        fill_n(sid(S2L_att_Wve), 1.0 / std::sqrt(double(kS8De)));
        fill_n(sid(S2L_att_Woe_pp), rs / std::sqrt(double(kS8Hp * kS8Dve)));
        fill_n(sid(S2L_att_Woe_pm), rs / std::sqrt(double(kS8Hp * kS8Dve)));
        fill_c(sid(S2L_att_yk_b), 1.2f);
        for (int h = 0; h < kS8Hp; ++h) {
            params[S8Param(sid(S2L_att_yk_xi)).offset + h] = float(std::log(std::expm1(yk_xi_init[st][h] - 0.25)));
        }
        fill_c(sid(S2L_ls3), ls_init);

        fill_c(sid(S2L_cat_g2), 1.0f);
        fill_n(sid(S2L_se_W1pp), 1.0 / std::sqrt(double(kS8Cpp)));
        fill_n(sid(S2L_se_W2pp), 0.05 / std::sqrt(double(kS8SeR)));
        fill_c(sid(S2L_se_bpp), 0.0f);
        fill_n(sid(S2L_se_W1pm), 1.0 / std::sqrt(double(kS8Deh)));
        fill_n(sid(S2L_se_W2pm), 0.05 / std::sqrt(double(kS8SePmR)));

        fill_n(sid(S2L_cb_Wge), 1.0 / std::sqrt(double(kS8De)));
        fill_n(sid(S2L_cb_Wue), 1.0 / std::sqrt(double(kS8De)));
        for (int m = 0; m < kS8Me; ++m) {
            params[S8Param(sid(S2L_cb_ce)).offset + 2 * m + 0] = 0.75f;
            params[S8Param(sid(S2L_cb_ce)).offset + 2 * m + 1] = 0.35f;
        }
        fill_n(sid(S2L_cb_Wde_pp), rs / std::sqrt(double(2 * kS8Me)));
        fill_n(sid(S2L_cb_Wde_pm), rs / std::sqrt(double(2 * kS8Me)));

        fill_n(sid(S2L_cb_Wgo), 1.0 / std::sqrt(double(kS8De)));
        fill_n(sid(S2L_cb_Wuo), 1.0 / std::sqrt(double(kS8Do)));
        for (int m = 0; m < kS8Mo; ++m) {
            params[S8Param(sid(S2L_cb_co)).offset + 2 * m + 0] = 0.75f;
            params[S8Param(sid(S2L_cb_co)).offset + 2 * m + 1] = 0.35f;
        }
        fill_n(sid(S2L_cb_Wdo_mp), rs / std::sqrt(double(2 * kS8Mo)));
        fill_n(sid(S2L_cb_Wdo_mm), rs / std::sqrt(double(2 * kS8Mo)));

        fill_n(sid(S2L_oo_W1), 1.0 / std::sqrt(double(kS8Do)));
        fill_n(sid(S2L_oo_W2), 1.0 / std::sqrt(double(kS8Do)));
        fill_n(sid(S2L_oo_Wpp), rs / std::sqrt(double(2 * kS8Moo)));
        fill_n(sid(S2L_oo_Wpm), rs / std::sqrt(double(2 * kS8Moo)));
        fill_c(sid(S2L_ls2), ls_init);

        fill_c(sid(S2L_cb_kap_e), kS8KapInit);
        fill_c(sid(S2L_cb_kap_o), kS8KapInit);
    }

    // 4. Stage 1 (u_stem) -> Stage 2B Direct Skip Anchor
    fill_c(P_s1_skip_u_gate, kS8SkipGateInit);
    fill_c(P_s1_skip_u_scale, 1.0f);

    // 5. Readout
    fill_c(P_gf, 1.0f);
    fill_n(P_h_wv, 0.3 / std::sqrt(double(kS8Zval)));
    fill_c(P_h_bv, 0.0f);
    fill_n(P_h_wm, 0.3 / std::sqrt(double(kS8Zval)));
    fill_c(P_h_bm, 0.0f);
    fill_n(P_p_w, 1.0 / std::sqrt(double(kS8De)));
    fill_n(P_p_U, 0.4 / std::sqrt(double(kS8De)));
    fill_n(P_p_V, 0.4 / std::sqrt(double(kS8Z)));
    fill_c(P_p_b, 0.0f);
}

inline void InitS8AuxParams(std::vector<float>& aux, uint64_t seed = 8082) {
    aux.assign(kS8TotalAuxParams, 0.0f);
    std::mt19937_64 rng(seed);
    auto fill_u = [&](AuxParamId id, int fan_in) {
        const auto& sp = S8AuxParam(id);
        const double b = 1.0 / std::sqrt(double(fan_in));
        std::uniform_real_distribution<double> ud(-b, b);
        float* dst = aux.data() + sp.offset;
        for (int i = 0; i < sp.numel; ++i) dst[i] = float(ud(rng));
    };
    fill_u(AUX_pol_w1, kS8AuxFe);  fill_u(AUX_pol_b1, kS8AuxFe);
    fill_u(AUX_pol_w2, kS8AuxHid); fill_u(AUX_pol_b2, kS8AuxHid);
    fill_u(AUX_val_w1, kS8AuxZg);  fill_u(AUX_val_b1, kS8AuxZg);
    fill_u(AUX_val_w2, kS8AuxHid); fill_u(AUX_val_b2, kS8AuxHid);
    fill_u(AUX_own_w,  kS8AuxOwnDim);
}

// ============================================================================
// 7. Native PDEC1 ver=4 (ncfg=60) Binary Reader & Writer for Strip-8 SpinorFlow
// ============================================================================
inline bool IsStrip8SpinorFlowBin(const char* path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char magic[8] = {};
    uint32_t ver = 0, ncfg = 0;
    f.read(magic, 8);
    f.read(reinterpret_cast<char*>(&ver), 4);
    f.read(reinterpret_cast<char*>(&ncfg), 4);
    if (!f || std::memcmp(magic, "PDEC1\0\0\0", 8) != 0 || ver != 4 ||
        ncfg < uint32_t(kS8HeaderNcfg) || ncfg > 4096u) {
        return false;
    }
    std::vector<int32_t> iv(ncfg);
    f.read(reinterpret_cast<char*>(iv.data()), std::streamsize(size_t(ncfg) * 4));
    if (!f) return false;
    return (iv[0] == kS8Hs && iv[4] == kS8Deh && iv[5] == kS8Doh && iv[6] == kS8Me &&
            iv[7] == kS8Mo && iv[8] == kS8Moo && iv[13] == kS8Hp && iv[37] == P_COUNT &&
            (iv[46] & (1 << 5)) != 0 && (iv[46] & (1 << 6)) != 0 && iv[59] == kS8SpecVersion);
}

inline void LoadPdecS8RawParams(const char* path, std::vector<float>& params) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error(std::string("LoadPdecS8RawParams: cannot open ") + path);
    std::vector<char> buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    size_t off = 0;
    auto rd = [&](void* dst, size_t n) {
        if (off + n > buf.size()) throw std::runtime_error("LoadPdecS8RawParams: truncated file");
        std::memcpy(dst, buf.data() + off, n);
        off += n;
    };
    char magic[8]; rd(magic, 8);
    if (std::memcmp(magic, "PDEC1\0\0\0", 8) != 0) throw std::runtime_error("LoadPdecS8RawParams: bad magic");
    uint32_t ver = 0, ncfg = 0;
    rd(&ver, 4); rd(&ncfg, 4);
    if (ver != 4 || ncfg < uint32_t(kS8HeaderNcfg) || ncfg > 4096u || size_t(ncfg) * 4 > buf.size() - off) {
        throw std::runtime_error("LoadPdecS8RawParams: requires PDEC1 ver=4 valid ncfg>=60");
    }
    std::vector<int32_t> iv(ncfg);
    rd(iv.data(), size_t(ncfg) * 4);
    float fc[8];
    rd(fc, sizeof(fc));

    if (iv[0] != kS8Hs || iv[4] != kS8Deh || iv[5] != kS8Doh || iv[6] != kS8Me ||
        iv[7] != kS8Mo || iv[8] != kS8Moo || iv[10] != kS8SeR || iv[13] != kS8Hp ||
        iv[14] != kS8Dh || iv[15] != kS8Dve || iv[16] != kS8Dvo || iv[17] != kS8Pr ||
        iv[37] != P_COUNT || iv[42] != kS8SePmR || (iv[46] & kS8HeaderFlags) != kS8HeaderFlags ||
        iv[50] != kS8NumStages || iv[57] != kS8R2Taps || iv[58] != 1 || iv[59] != kS8SpecVersion) {
        throw std::runtime_error("LoadPdecS8RawParams: checkpoint header does not match Strip-8 SpinorFlow spec");
    }
    const int nf4_g = iv[48];
    const int nf3_g = iv[55];
    params.assign(kS8TotalParams, 0.0f);

    for (int i = 0; i < P_COUNT; ++i) {
        const auto& sp = S8Param(static_cast<ParamId>(i));
        uint32_t kind = 0, rows = 0, cols = 0;
        rd(&kind, 4); rd(&rows, 4); rd(&cols, 4);
        const uint64_t n64 = uint64_t(rows) * uint64_t(cols);
        if (n64 != uint64_t(sp.numel)) {
            throw std::runtime_error(std::string("LoadPdecS8RawParams: size mismatch on ") + sp.name);
        }
        const int n = sp.numel;
        float* dst = params.data() + sp.offset;
        if (kind == 0) {
            rd(dst, size_t(n) * 4);
        } else if (kind == 2) {
            std::vector<uint16_t> h(static_cast<size_t>(n));
            rd(h.data(), size_t(n) * 2);
            for (int j = 0; j < n; ++j) dst[j] = Fp16BitsToF32(h[static_cast<size_t>(j)]);
        } else if (kind == 1) {
            if (rows == 0 || cols == 0) {
                throw std::runtime_error(std::string("LoadPdecS8RawParams: zero shape on ") + sp.name);
            }
            std::vector<uint16_t> sh(static_cast<size_t>(rows));
            std::vector<int8_t> q(static_cast<size_t>(n));
            rd(sh.data(), size_t(rows) * 2);
            rd(q.data(), size_t(n));
            for (uint32_t r = 0; r < rows; ++r) {
                const float s = Fp16BitsToF32(sh[static_cast<size_t>(r)]);
                for (uint32_t c = 0; c < cols; ++c) dst[size_t(r) * cols + c] = float(q[size_t(r) * cols + c]) * s;
            }
        } else if (kind == 3) {
            const int g = (nf4_g > 0) ? nf4_g : kS8Nf4Group;
            if (g <= 0 || (n % g) != 0 || (n & 1) != 0) {
                throw std::runtime_error(std::string("LoadPdecS8RawParams: bad NF4 shape/group on ") + sp.name);
            }
            const int ng = n / g;
            std::vector<uint16_t> sh(static_cast<size_t>(ng));
            std::vector<uint8_t> pk(static_cast<size_t>(n / 2));
            rd(sh.data(), size_t(ng) * 2);
            rd(pk.data(), size_t(n / 2));
            for (int gr = 0; gr < ng; ++gr) {
                const float s = Fp16BitsToF32(sh[static_cast<size_t>(gr)]);
                const int base = gr * g;
                for (int k = 0; k < g; ++k) {
                    const int pos = base + k;
                    const uint8_t b = pk[static_cast<size_t>(pos >> 1)];
                    const uint8_t nib = (pos & 1) ? (b >> 4) : (b & 0x0Fu);
                    dst[pos] = kQloraNf4Lut[nib] * s;
                }
            }
        } else if (kind == 4) {
            const int g = (nf3_g > 0) ? nf3_g : kS8Nf3Group;
            if (g != 16 || (n % 16) != 0) throw std::runtime_error("LoadPdecS8RawParams: bad NF3 group size");
            const int ng = n / 16;
            uint16_t sT_f16 = 0;
            rd(&sT_f16, 2);
            const float s_T = Fp16BitsToF32(sT_f16);
            std::vector<uint8_t> sg(static_cast<size_t>(ng));
            std::vector<uint8_t> pk(static_cast<size_t>(ng) * 6u);
            rd(sg.data(), size_t(ng));
            rd(pk.data(), size_t(ng) * 6u);
            for (int gr = 0; gr < ng; ++gr) {
                const uint8_t qg = sg[static_cast<size_t>(gr)];
                const float s_deq = s_T * (float(qg) * (1.0f / 255.0f));
                uint64_t bits48 = 0ull;
                for (int b = 0; b < 6; ++b) {
                    bits48 |= (uint64_t(pk[size_t(gr) * 6u + size_t(b)]) << (8 * b));
                }
                const int base = gr * 16;
                for (int k = 0; k < 16; ++k) {
                    const uint8_t qid = uint8_t((bits48 >> (3 * k)) & 7u);
                    dst[base + k] = (qg == 0) ? 0.0f : (kQloraNf3Lut[qid] * s_deq);
                }
            }
        } else {
            throw std::runtime_error("LoadPdecS8RawParams: unknown tensor kind");
        }
    }
    if (off != buf.size()) throw std::runtime_error("LoadPdecS8RawParams: trailing bytes in file");
}

inline void SavePdecS8Bin(const char* path, const float* params, bool quant,
                          int* out_payload_bytes = nullptr, float* out_deq_params = nullptr) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error(std::string("SavePdecS8Bin: cannot open ") + path);
    auto wr = [&](const void* p, size_t n) { f.write(reinterpret_cast<const char*>(p), n); };

    const char magic[8] = {'P','D','E','C','1','\0','\0','\0'};
    const uint32_t ver = 4, ncfg = kS8HeaderNcfg;
    wr(magic, 8); wr(&ver, 4); wr(&ncfg, 4);

    // Exact 60-int backwards-compatible PDEC1 ver=4 header!
    const int32_t iv[kS8HeaderNcfg] = {
        kS8Hs, kS8Kpde, kS8Kwpde, kS8Mon,
        kS8Deh, kS8Doh, kS8Me, kS8Mo, kS8Moo, 0, kS8SeR,
        kS8Kcat, kS8Kwcat, kS8Hp, kS8Dh, kS8Dve, kS8Dvo, kS8Pr,
        1, 1, 1, 2,                // crystal_dm=1, pack_pde_A=1, yukawa_attn=1, damped_catcher=2
        0, 0, 40961, 1,            // freeze_cubic_in=0, reservoir_mode=0, bulk_seed=40961, bulk_ortho=1
        4, 2, 4, 2, 4, 2, 2, 4,    // unused legacy adapter ranks
        0, 1,                      // shared_cubic_poly=0, int8_stencils=1
        quant ? 1 : 0, P_COUNT,    // iv[36]=quant, iv[37]=154
        1, 1, 1, 1, kS8SePmR, 1,   // val_pol_pool=1, drop_fl=1, drop_c0=1, diag_dw_pw=1, se_pm_r=16, dead_rd_pruned=1
        1, 0,                      // exact_grad_phi4=1, lg4_explicit=0
        kS8HeaderFlags, 0,         // iv[46]=122 (bit1|bit3|bit4|bit5|bit6), iv[47]=0
        quant ? kS8Nf4Group : 0,   // iv[48]=32 when quant
        quant ? 1 : 0,             // iv[49]=1 (QLoRA NF4) when quant
        kS8NumStages,              // iv[50]=2 (n_cat_stages)
        kS8K2a,                    // iv[51]=4 (K_2a cold ticks)
        kS8K2b,                    // iv[52]=4 (K_2b cold ticks)
        kS8Kw2a,                   // iv[53]=1 (Kw_2a warm ticks)
        kS8Kw2b,                   // iv[54]=1 (Kw_2b warm ticks)
        quant ? kS8Nf3Group : 0,   // iv[55]=16 (NF3_G16_U8 group size)
        quant ? kS8Nf3Mode : 0,    // iv[56]=2  (Symmetric Lloyd-Max 8-level + uint8 sub-scale)
        kS8R2Taps,                 // iv[57]=2  (r=2 collinear taps per channel)
        1,                         // iv[58]=1  (has_u_to_2b_skip: s1_skip_u_gate + s1_skip_u_scale)
        kS8SpecVersion,            // iv[59]=1  (S8 SpinorFlow v3 spec version)
    };
    wr(iv, sizeof(iv));
    const float fc[8] = {kS8Dt, kS8EtaMin, kS8EtaMax, kS8Ls2Cap, kS8HuberA, 0.0f, 0.0f, 0.0f};
    wr(fc, sizeof(fc));

    int payload_bytes = 0;
    for (int i = 0; i < P_COUNT; ++i) {
        const auto& sp = S8Param(static_cast<ParamId>(i));
        const float* src = params + sp.offset;
        float* deq = out_deq_params ? (out_deq_params + sp.offset) : nullptr;
        const bool is_row_mat = (sp.store_kind == SK_ROW_I8 || sp.store_kind == SK_NF4_G32 || sp.store_kind == SK_NF3_G16_U8);
        const uint32_t rows = is_row_mat ? uint32_t(sp.rows) : 1u;
        const uint32_t cols = uint32_t(sp.numel / int(rows));

        if (!quant) {
            const uint32_t rec[3] = {0u, rows, cols};
            wr(rec, 12);
            wr(src, size_t(sp.numel) * 4);
            payload_bytes += sp.numel * 4;
            if (deq) std::memcpy(deq, src, size_t(sp.numel) * 4);
        } else if (sp.store_kind == SK_NF3_G16_U8) {
            uint16_t sT_f16 = 0;
            std::vector<uint8_t> sg, pk;
            PackQloraNf3U8Host(src, sp.numel, kS8Nf3Group, kS8Nf3OptSteps, sT_f16, sg, pk, deq);
            const uint32_t rec[3] = {4u, rows, cols};
            wr(rec, 12);
            wr(&sT_f16, 2);
            wr(sg.data(), sg.size());
            wr(pk.data(), pk.size());
            payload_bytes += int(2 + sg.size() + pk.size());
        } else if (sp.store_kind == SK_NF4_G32) {
            std::vector<uint16_t> sc;
            std::vector<uint8_t> pk;
            PackQloraNf4Host(src, sp.numel, kS8Nf4Group, kS8Nf4OptSteps, sc, pk, deq);
            const uint32_t rec[3] = {3u, rows, cols};
            wr(rec, 12);
            wr(sc.data(), sc.size() * 2);
            wr(pk.data(), pk.size());
            payload_bytes += int(sc.size() * 2 + pk.size());
        } else if (sp.store_kind == SK_F16) {
            std::vector<uint16_t> h(static_cast<size_t>(sp.numel));
            for (int j = 0; j < sp.numel; ++j) {
                h[static_cast<size_t>(j)] = F32ToFp16Bits(src[j]);
                if (deq) deq[j] = Fp16BitsToF32(h[static_cast<size_t>(j)]);
            }
            const uint32_t rec[3] = {2u, rows, cols};
            wr(rec, 12);
            wr(h.data(), size_t(sp.numel) * 2);
            payload_bytes += sp.numel * 2;
        } else {
            // SK_ROW_I8 or SK_VEC_I8 -> kind == 1
            std::vector<uint16_t> sh(static_cast<size_t>(rows));
            std::vector<int8_t> q(static_cast<size_t>(sp.numel));
            for (uint32_t r = 0; r < rows; ++r) {
                float mx = 0.0f;
                for (uint32_t c = 0; c < cols; ++c) mx = std::max(mx, std::fabs(src[size_t(r) * cols + c]));
                const float s_raw = std::max(mx / 127.0f, 1e-8f);
                const uint16_t s16 = F32ToFp16Bits(s_raw);
                const float s = std::max(Fp16BitsToF32(s16), 1e-8f);
                sh[static_cast<size_t>(r)] = s16;
                for (uint32_t c = 0; c < cols; ++c) {
                    const float v = src[size_t(r) * cols + c] / s;
                    int qi = int(std::nearbyint(v));
                    qi = std::max(-127, std::min(127, qi));
                    q[size_t(r) * cols + c] = int8_t(qi);
                    if (deq) deq[size_t(r) * cols + c] = float(qi) * s;
                }
            }
            const uint32_t rec[3] = {1u, rows, cols};
            wr(rec, 12);
            wr(sh.data(), size_t(rows) * 2);
            wr(q.data(), size_t(sp.numel));
            payload_bytes += int(rows * 2 + sp.numel);
        }
    }
    if (quant && payload_bytes != kS8ExactPackedBytes) {
        throw std::runtime_error("SavePdecS8Bin: payload byte count mismatch!");
    }
    if (out_payload_bytes) *out_payload_bytes = payload_bytes;
}

}  // namespace s8train
