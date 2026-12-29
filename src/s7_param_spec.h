#pragma once
/*
 * Exact Strip-7 Dual-Stage Parameter Spec, Flat Buffer Layout, Initialization,
 * QLoRA NF4 / INT8 / FP16 Quantization, and Native PDEC1 ver=4 (ncfg=55)
 * Binary Reader/Writer (`cuda_fused/s7_param_spec.h`).
 *
 * Pure C++17 (ZERO PyTorch dependency!), host+device safe constexpr tables.
 * Matches mcts/pdec_v4_loader.h, mcts/pdec_v3_fast.h, and cuda_fused/pdec_s7_fused.cu bit-for-bit!
 *
 * Exact Strip-7 (`S7_dual_stage_128k` — <= 128 KiB Final Championship Architecture):
 *   - 144 parameter tensors, 175,841 trainable parameters (0 PRNG; 2.03x S6, 2.09x v6-Wide!)
 *   - Stage-1 PDE: Exact S6 (Hs=12, P=6, D=36, M_on=48, 32 tensors, 4,704 B)
 *   - Stem: Exact S6 (5 tensors, 4,568 B)
 *   - Stage-2A & Stage-2B: 2 UNTIED contiguous 49-tensor Catcher stages with identical relative
 *     offsets (stride = 79,116 floats):
 *       * Dtot=112 (De_h=40, Do_h=16), Me=160, Mo=48, Moo=32, Hp=2, dh=4, dve=16, dvo=0
 *       * Un-saturated warp-aligned GlobalPool-SE: se_r=32, se_pm_r=16 (INT8)
 *       * Exact variational Pseudo-Huber -grad Phi_4^Huber (a=0.05), full c1+c2, pw_diag, drop_fl
 *       * 19/19 QLoRA_NF4 (g=32, kind=3, 100% numel%32==0) Core matrices per stage (38/38 total!)
 *       * Cold: K_2a=4 (anchored to u_stem) -> K_2b=4 (anchored to X_A);
 *         Warm: Kw_2a=1 (init=X_parent, anchor=u_stem) -> Kw_2b=1 (init=X_parent, anchor=X_A)
 *   - Upgraded Readout (9 tensors, 9,958 B): pr=32, h_wv / h_wm / p_w ALL in FP16!
 *   - EXACT DEPLOYED PAYLOAD = 127,390 B (124.40 KiB <= 128,000 B <= 131,072 B hard cap!)
 *   - Full disk file size    = 129,386 B (126.35 KiB <= 131,072 B even including all headers!)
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

namespace s7train {

// ============================================================================
// 1. Exact Strip-7 Dual-Stage Architecture & Quantization Constants
// ============================================================================
constexpr int kS7Hs          = 12;
constexpr int kS7P           = 6;
constexpr int kS7D           = 36;
constexpr int kS7Mon         = 48;
constexpr int kS7NumStages   = 2;
constexpr int kS7Deh         = 40;
constexpr int kS7Doh         = 16;
constexpr int kS7De          = 80;
constexpr int kS7Do          = 32;
constexpr int kS7Dtot        = 112;
constexpr int kS7Me          = 160;
constexpr int kS7Mo          = 48;
constexpr int kS7Moo         = 32;
constexpr int kS7SeR         = 32;
constexpr int kS7SePmR       = 16;
constexpr int kS7Cpp         = 152;  // 3 * De_h + 2 * Do_h
constexpr int kS7Hp          = 2;
constexpr int kS7Dh          = 4;
constexpr int kS7Dve         = 16;
constexpr int kS7Dvo         = 0;
constexpr int kS7Pr          = 32;
constexpr int kS7Z           = 195;  // 2 * De + Do + 3
constexpr int kS7Zval        = 160;  // 2 * De (dead_rd_pruned=1)
constexpr int kS7Fpp         = 39;   // 6 * P + 3
constexpr int kS7Fpm         = 38;   // 6 * P + 2
constexpr int kS7Fmp         = 37;   // 6 * P + 1
constexpr int kS7Fmm         = 37;   // 6 * P + 1
constexpr int kS7InPwE       = 72;   // De_h + 2 * Do_h (drop_fl=1)
constexpr int kS7InPwO       = 96;   // Do_h + 2 * De_h (drop_fl=1)
constexpr int kS7Kpde        = 24;
constexpr int kS7Kwpde       = 4;
constexpr int kS7K2a         = 4;
constexpr int kS7K2b         = 4;
constexpr int kS7Kcat        = kS7K2a + kS7K2b;  // 8 total cold ticks
constexpr int kS7Kw2a        = 1;
constexpr int kS7Kw2b        = 1;
constexpr int kS7Kwcat       = kS7Kw2a + kS7Kw2b;  // 2 total warm ticks (== S6 warm FLOPs!)
constexpr float kS7Dt        = 0.18f;
constexpr float kS7EtaMin    = 0.20f;
constexpr float kS7EtaMax    = 0.85f;
constexpr float kS7Ls2Cap    = 0.85f;
constexpr float kS7HuberA    = 0.05f;
constexpr float kS7KapInit   = -3.5f;

constexpr int kS7AuxHid      = 48;
constexpr int kS7AuxFe       = 72;   // 12 * P
constexpr int kS7AuxFo       = 48;   // 8 * P
constexpr int kS7AuxZg       = 192;  // 2 * Fe + Fo

constexpr int kS7Nf4Group    = 32;
constexpr int kS7Nf4OptSteps = 4;

// Header flag bits in iv[46] (bit1=drop_att_vo_odd, bit3=phi4_huber, bit4=dual_stage_catcher)
constexpr int kS7HeaderFlags = (1 << 1) | (1 << 3) | (1 << 4);  // 26 (0b11010)
constexpr int kS7HeaderNcfg  = 55;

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

// ============================================================================
// 2. Exact 144-Tensor Parameter Descriptor Table (Exact PDEC1 ver=4 ncfg=55 Order!)
// ============================================================================
enum StoreKind : int {
    SK_ROW_I8 = 0,
    SK_VEC_I8 = 1,
    SK_F16    = 2,
};

enum OptGroup : int {
    OG_MUON         = 0,  // 2D, min(r,c) >= 6, SK_ROW_I8, non-pde_
    OG_ADAM_DECAY   = 1,  // remaining SK_ROW_I8, pde_S*, pde_A*, h_wv, h_wm, p_w
    OG_ADAM_NODECAY = 2,  // biases, norms, scalars, pde_hz/bT/om/gam, on_b*/al, cb_ce/co/kap
};

// Contiguous 49-tensor Catcher stage local ID (shared by Stage 2A & Stage 2B!)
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
    S2L_COUNT = 49,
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
    // Stage 2A Catcher (49 tensors: 37..85)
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
    // Stage 2B Catcher (49 tensors: 86..134)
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
    // Upgraded Readout (9 tensors: 135..143)
    P_gf,
    P_h_wv,
    P_h_bv,
    P_h_wm,
    P_h_bm,
    P_p_w,
    P_p_U,
    P_p_V,
    P_p_b,
    P_COUNT = 144,
};

constexpr int kS7Stage0FirstId = static_cast<int>(P_s0_cat_eta);  // 37
constexpr int kS7Stage1FirstId = static_cast<int>(P_s1_cat_eta);  // 86
static_assert(kS7Stage0FirstId == 37 && kS7Stage1FirstId == 37 + S2L_COUNT,
              "Stage 2A and Stage 2B must occupy contiguous 49-tensor blocks");

constexpr ParamId StageParamId(int stage, Stage2LocalId local) {
    return static_cast<ParamId>(kS7Stage0FirstId + stage * S2L_COUNT + static_cast<int>(local));
}

struct ParamSpec {
    const char* name;
    int rows;
    int cols;
    int numel;
    int offset;
    StoreKind store_kind;
    bool is_nf4;
    OptGroup opt_group;
};

namespace detail {
struct RawSpec {
    const char* name;
    int rows;
    int cols;
    StoreKind store_kind;
    bool is_nf4;
    OptGroup opt_group;
};

constexpr int Tri(int n) { return n * (n + 1) / 2; }

#define S7_STAGE_SPECS(PFX) \
    {PFX "cat_eta",   1,             kS7Dtot,          SK_F16,    false, OG_ADAM_NODECAY}, \
    {PFX "cat_dtc",   1,             kS7Dtot,          SK_F16,    false, OG_ADAM_NODECAY}, \
    {PFX "cat_g1",    1,             kS7Dtot,          SK_F16,    false, OG_ADAM_NODECAY}, \
    {PFX "dw_pp",     kS7Deh,        5,                SK_ROW_I8, false, OG_ADAM_DECAY},   \
    {PFX "dw_pm",     kS7Deh,        5,                SK_ROW_I8, false, OG_ADAM_DECAY},   \
    {PFX "dw_mp",     kS7Doh,        5,                SK_ROW_I8, false, OG_ADAM_DECAY},   \
    {PFX "dw_mm",     kS7Doh,        5,                SK_ROW_I8, false, OG_ADAM_DECAY},   \
    {PFX "dr_mp_e",   kS7De,         3,                SK_ROW_I8, false, OG_ADAM_DECAY},   \
    {PFX "dr_mm_e",   kS7De,         3,                SK_ROW_I8, false, OG_ADAM_DECAY},   \
    {PFX "dr_mp_o",   kS7Do,         3,                SK_ROW_I8, false, OG_ADAM_DECAY},   \
    {PFX "dr_mm_o",   kS7Do,         3,                SK_ROW_I8, false, OG_ADAM_DECAY},   \
    {PFX "pw_pp",     kS7Deh,        kS7InPwE,         SK_ROW_I8, true,  OG_MUON},         \
    {PFX "pw_pm",     kS7Deh,        kS7InPwE,         SK_ROW_I8, true,  OG_MUON},         \
    {PFX "pw_mp",     kS7Doh,        kS7InPwO,         SK_ROW_I8, true,  OG_MUON},         \
    {PFX "pw_mm",     kS7Doh,        kS7InPwO,         SK_ROW_I8, true,  OG_MUON},         \
    {PFX "pw_diag",   1,             kS7Dtot,          SK_F16,    false, OG_ADAM_NODECAY}, \
    {PFX "ls1",       1,             kS7Dtot,          SK_F16,    false, OG_ADAM_NODECAY}, \
    {PFX "cat_g3",    1,             kS7De,            SK_F16,    false, OG_ADAM_NODECAY}, \
    {PFX "att_Wq",    kS7Hp * kS7Dh, kS7De,            SK_ROW_I8, false, OG_MUON},         \
    {PFX "att_Wk",    kS7Hp * kS7Dh, kS7De,            SK_ROW_I8, false, OG_MUON},         \
    {PFX "att_Wve",   kS7Hp * kS7Dve,kS7De,            SK_ROW_I8, true,  OG_MUON},         \
    {PFX "att_Woe_pp",kS7Deh,        kS7Hp * kS7Dve,   SK_ROW_I8, true,  OG_MUON},         \
    {PFX "att_Woe_pm",kS7Deh,        kS7Hp * kS7Dve,   SK_ROW_I8, true,  OG_MUON},         \
    {PFX "att_yk_b",  1,             kS7Hp,            SK_F16,    false, OG_ADAM_NODECAY}, \
    {PFX "att_yk_xi", 1,             kS7Hp,            SK_F16,    false, OG_ADAM_NODECAY}, \
    {PFX "ls3",       1,             kS7De,            SK_F16,    false, OG_ADAM_NODECAY}, \
    {PFX "cat_g2",    1,             kS7Dtot,          SK_F16,    false, OG_ADAM_NODECAY}, \
    {PFX "se_W1pp",   kS7SeR,        kS7Cpp,           SK_ROW_I8, false, OG_MUON},         \
    {PFX "se_W2pp",   kS7Cpp,        kS7SeR,           SK_ROW_I8, false, OG_MUON},         \
    {PFX "se_bpp",    1,             kS7Cpp,           SK_F16,    false, OG_ADAM_NODECAY}, \
    {PFX "se_W1pm",   kS7SePmR,      kS7Deh,           SK_ROW_I8, false, OG_MUON},         \
    {PFX "se_W2pm",   kS7Deh,        kS7SePmR,         SK_ROW_I8, false, OG_MUON},         \
    {PFX "cb_Wge",    kS7Me,         kS7De,            SK_ROW_I8, true,  OG_MUON},         \
    {PFX "cb_Wue",    kS7Me,         kS7De,            SK_ROW_I8, true,  OG_MUON},         \
    {PFX "cb_ce",     kS7Me,         2,                SK_F16,    false, OG_ADAM_NODECAY}, \
    {PFX "cb_Wde_pp", kS7Deh,        kS7Me,            SK_ROW_I8, true,  OG_MUON},         \
    {PFX "cb_Wde_pm", kS7Deh,        kS7Me,            SK_ROW_I8, true,  OG_MUON},         \
    {PFX "cb_Wgo",    kS7Mo,         kS7De,            SK_ROW_I8, true,  OG_MUON},         \
    {PFX "cb_Wuo",    kS7Mo,         kS7Do,            SK_ROW_I8, true,  OG_MUON},         \
    {PFX "cb_co",     kS7Mo,         2,                SK_F16,    false, OG_ADAM_NODECAY}, \
    {PFX "cb_Wdo_mp", kS7Doh,        kS7Mo,            SK_ROW_I8, true,  OG_MUON},         \
    {PFX "cb_Wdo_mm", kS7Doh,        kS7Mo,            SK_ROW_I8, true,  OG_MUON},         \
    {PFX "oo_W1",     kS7Moo,        kS7Do,            SK_ROW_I8, true,  OG_MUON},         \
    {PFX "oo_W2",     kS7Moo,        kS7Do,            SK_ROW_I8, true,  OG_MUON},         \
    {PFX "oo_Wpp",    kS7Deh,        kS7Moo,           SK_ROW_I8, true,  OG_MUON},         \
    {PFX "oo_Wpm",    kS7Deh,        kS7Moo,           SK_ROW_I8, true,  OG_MUON},         \
    {PFX "ls2",       1,             kS7Dtot,          SK_F16,    false, OG_ADAM_NODECAY}, \
    {PFX "cb_kap_e",  1,             kS7Me,            SK_F16,    false, OG_ADAM_NODECAY}, \
    {PFX "cb_kap_o",  1,             kS7Mo,            SK_F16,    false, OG_ADAM_NODECAY}

constexpr RawSpec kRawSpecs[P_COUNT] = {
    // Stage-1 PDE (0..31)
    {"pde_SA_EE", 1, Tri(2 * kS7P), SK_VEC_I8, false, OG_ADAM_DECAY},
    {"pde_SA_OO", 1, Tri(4 * kS7P), SK_VEC_I8, false, OG_ADAM_DECAY},
    {"pde_SB_pp", 1, Tri(kS7P),     SK_VEC_I8, false, OG_ADAM_DECAY},
    {"pde_SB_pm", 1, Tri(kS7P),     SK_VEC_I8, false, OG_ADAM_DECAY},
    {"pde_SB_mp", 1, Tri(2 * kS7P), SK_VEC_I8, false, OG_ADAM_DECAY},
    {"pde_SB_mm", 1, Tri(2 * kS7P), SK_VEC_I8, false, OG_ADAM_DECAY},
    {"pde_SC_pp", 1, Tri(kS7P),     SK_VEC_I8, false, OG_ADAM_DECAY},
    {"pde_SC_pm", 1, Tri(kS7P),     SK_VEC_I8, false, OG_ADAM_DECAY},
    {"pde_SC_mp", 1, Tri(2 * kS7P), SK_VEC_I8, false, OG_ADAM_DECAY},
    {"pde_SC_mm", 1, Tri(2 * kS7P), SK_VEC_I8, false, OG_ADAM_DECAY},
    {"pde_SD_EE", 1, Tri(2 * kS7P), SK_VEC_I8, false, OG_ADAM_DECAY},
    {"pde_SD_OO", 1, Tri(4 * kS7P), SK_VEC_I8, false, OG_ADAM_DECAY},
    {"pde_dm_r1", 2 * kS7P, 2 * kS7P, SK_ROW_I8, false, OG_ADAM_DECAY},
    {"pde_dm_b2", 2 * kS7P, 2 * kS7P, SK_ROW_I8, false, OG_ADAM_DECAY},
    {"pde_Am_EE", 1, Tri(2 * kS7P), SK_VEC_I8, false, OG_ADAM_DECAY},
    {"pde_Am_OO", 1, Tri(4 * kS7P), SK_VEC_I8, false, OG_ADAM_DECAY},
    {"pde_Ae_pp", 1, Tri(kS7P),     SK_VEC_I8, false, OG_ADAM_DECAY},
    {"pde_Ae_pm", 1, Tri(kS7P),     SK_VEC_I8, false, OG_ADAM_DECAY},
    {"pde_Ae_mp", 1, Tri(2 * kS7P), SK_VEC_I8, false, OG_ADAM_DECAY},
    {"pde_Ae_mm", 1, Tri(2 * kS7P), SK_VEC_I8, false, OG_ADAM_DECAY},
    {"pde_hz",    1, kS7P,          SK_F16,    false, OG_ADAM_NODECAY},
    {"pde_bT",    kS7Hs, 3,         SK_F16,    false, OG_ADAM_NODECAY},
    {"pde_om",    1, kS7P,          SK_F16,    false, OG_ADAM_NODECAY},
    {"pde_gam",   1, kS7P,          SK_F16,    false, OG_ADAM_NODECAY},
    {"on_Wpp",    kS7Mon, kS7P,     SK_ROW_I8, false, OG_MUON},
    {"on_Wpm",    kS7Mon, kS7P,     SK_ROW_I8, false, OG_MUON},
    {"on_Wmp",    kS7Mon, 2 * kS7P, SK_ROW_I8, false, OG_MUON},
    {"on_Wmm",    kS7Mon, 2 * kS7P, SK_ROW_I8, false, OG_MUON},
    {"on_bocc",   1, kS7Mon,        SK_F16,    false, OG_ADAM_NODECAY},
    {"on_bemp",   1, kS7Mon,        SK_F16,    false, OG_ADAM_NODECAY},
    {"on_bsgn",   1, kS7Mon,        SK_F16,    false, OG_ADAM_NODECAY},
    {"on_al",     1, kS7Mon,        SK_F16,    false, OG_ADAM_NODECAY},
    // Stem (32..36)
    {"st_Wpp",    kS7Deh, kS7Fpp,   SK_ROW_I8, false, OG_MUON},
    {"st_bpp",    1, kS7Deh,        SK_F16,    false, OG_ADAM_NODECAY},
    {"st_Wpm",    kS7Deh, kS7Fpm,   SK_ROW_I8, false, OG_MUON},
    {"st_Wmp",    kS7Doh, kS7Fmp,   SK_ROW_I8, false, OG_MUON},
    {"st_Wmm",    kS7Doh, kS7Fmm,   SK_ROW_I8, false, OG_MUON},
    // Stage 2A Catcher (37..85)
    S7_STAGE_SPECS("s0_"),
    // Stage 2B Catcher (86..134)
    S7_STAGE_SPECS("s1_"),
    // Upgraded Readout (135..143) -- pr=32, h_wv/h_wm/p_w ALL FP16!
    {"gf",        1, kS7Dtot,       SK_F16,    false, OG_ADAM_NODECAY},
    {"h_wv",      1, kS7Zval,       SK_F16,    false, OG_ADAM_DECAY},
    {"h_bv",      1, 1,             SK_F16,    false, OG_ADAM_NODECAY},
    {"h_wm",      1, kS7Zval,       SK_F16,    false, OG_ADAM_DECAY},
    {"h_bm",      1, 1,             SK_F16,    false, OG_ADAM_NODECAY},
    {"p_w",       1, kS7De,         SK_F16,    false, OG_ADAM_DECAY},
    {"p_U",       kS7Pr, kS7De,     SK_ROW_I8, false, OG_MUON},
    {"p_V",       kS7Pr, kS7Z,      SK_ROW_I8, false, OG_MUON},
    {"p_b",       1, 1,             SK_F16,    false, OG_ADAM_NODECAY},
};
#undef S7_STAGE_SPECS

struct SpecTable {
    ParamSpec specs[P_COUNT];
    int total_params;
    int stage_param_stride;
    int exact_packed_bytes;
    int nf4_count;
    int muon_count;
    int adam_d_count;
    int adam_nd_count;
    bool nf4_all_div32;
    bool stages_identical_layout;
};

constexpr SpecTable BuildSpecTable() {
    SpecTable t{};
    int off = 0;
    int bytes = 0;
    int nf4_c = 0;
    int mc = 0, adc = 0, andc = 0;
    bool div32 = true;
    for (int i = 0; i < P_COUNT; ++i) {
        const auto& r = kRawSpecs[i];
        const int n = r.rows * r.cols;
        t.specs[i] = ParamSpec{r.name, r.rows, r.cols, n, off, r.store_kind, r.is_nf4, r.opt_group};
        off += n;
        if (r.opt_group == OG_MUON) ++mc;
        else if (r.opt_group == OG_ADAM_DECAY) ++adc;
        else ++andc;
        if (r.is_nf4) {
            ++nf4_c;
            if ((n % kS7Nf4Group) != 0) div32 = false;
            bytes += (n / 2) + 2 * (n / kS7Nf4Group);
        } else if (r.store_kind == SK_ROW_I8) {
            bytes += n + 2 * r.rows;
        } else if (r.store_kind == SK_VEC_I8) {
            bytes += n + 2;
        } else {
            bytes += 2 * n;
        }
    }
    t.total_params = off;
    t.stage_param_stride = t.specs[kS7Stage1FirstId].offset - t.specs[kS7Stage0FirstId].offset;
    t.exact_packed_bytes = bytes;
    t.nf4_count = nf4_c;
    t.muon_count = mc;
    t.adam_d_count = adc;
    t.adam_nd_count = andc;
    t.nf4_all_div32 = div32;
    bool same = true;
    for (int k = 0; k < SP_COUNT; ++k) {
        const auto& a = t.specs[kS7Stage0FirstId + k];
        const auto& b = t.specs[kS7Stage1FirstId + k];
        if (b.offset - a.offset != t.stage_param_stride || a.numel != b.numel ||
            a.rows != b.rows || a.cols != b.cols || a.store_kind != b.store_kind ||
            a.is_nf4 != b.is_nf4) {
            same = false;
        }
    }
    t.stages_identical_layout = same;
    return t;
}

constexpr SpecTable kBuiltSpecs = BuildSpecTable();
}  // namespace detail

constexpr int kS7TotalParams       = detail::kBuiltSpecs.total_params;
constexpr int kS7StageParamStride  = detail::kBuiltSpecs.stage_param_stride;
constexpr int kS7ExactPackedBytes  = detail::kBuiltSpecs.exact_packed_bytes;
constexpr int kS7Nf4TensorCount    = detail::kBuiltSpecs.nf4_count;
constexpr int kS7ExactDiskBytes    = 8 + 8 + kS7HeaderNcfg * 4 + 32 + P_COUNT * 12 + kS7ExactPackedBytes;

static_assert(P_COUNT == 144, "Strip 7 must have exactly 144 parameter tensors");
static_assert(kS7StageParamStride == 79116, "Each Strip-7 Catcher stage must have exactly 79,116 params");
static_assert(kS7TotalParams == 175841, "Strip 7 must have exactly 175,841 trainable parameters");
static_assert(kS7ExactPackedBytes == 127390, "Strip 7 exact packed payload must be 127,390 B (124.40 KiB <= 128,000 B)");
static_assert(kS7ExactPackedBytes <= 128000, "Strip 7 payload must stay <= 128,000 B target");
static_assert(kS7ExactDiskBytes == 129386 && kS7ExactDiskBytes <= 131072, "Strip 7 full disk file must stay <= 128 KiB");
static_assert(kS7Nf4TensorCount == 38, "Strip 7 must have exactly 38 Stage-2 Core QLoRA NF4 matrices (19 per stage)");
static_assert(detail::kBuiltSpecs.nf4_all_div32, "All 38/38 NF4 matrices must satisfy numel % 32 == 0");
static_assert(detail::kBuiltSpecs.stages_identical_layout, "Stage 2A and Stage 2B must have identical relative offsets");
static_assert(detail::kBuiltSpecs.muon_count == 60 && detail::kBuiltSpecs.adam_d_count == 39 &&
              detail::kBuiltSpecs.adam_nd_count == 45, "OptGroup split must be 60 Muon / 39 AdamD / 45 AdamND");

// Inline constexpr accessors (host + device safe)
constexpr const ParamSpec& S7Param(ParamId id) {
    return detail::kBuiltSpecs.specs[static_cast<int>(id)];
}
constexpr const ParamSpec& S7StageParam(int stage, Stage2LocalId local) {
    return detail::kBuiltSpecs.specs[kS7Stage0FirstId + stage * S2L_COUNT + static_cast<int>(local)];
}
constexpr const ParamSpec* S7AllParams() {
    return detail::kBuiltSpecs.specs;
}
constexpr int S7StageLocalOffset(Stage2LocalId local) {
    return detail::kBuiltSpecs.specs[kS7Stage0FirstId + static_cast<int>(local)].offset -
           detail::kBuiltSpecs.specs[kS7Stage0FirstId].offset;
}
constexpr int kS7Stage0BaseOffset = detail::kBuiltSpecs.specs[kS7Stage0FirstId].offset;
constexpr int kS7Stage1BaseOffset = detail::kBuiltSpecs.specs[kS7Stage1FirstId].offset;
constexpr int kS7Stage2Offset[kS7NumStages] = {kS7Stage0BaseOffset, kS7Stage1BaseOffset};

// ============================================================================
// 3. 0-Byte-at-Export AuxPdeHead Parameter Table (8 Tensors, 12,915 Params)
// ============================================================================
enum AuxParamId : int {
    AUX_pol_w1 = 0,  // [48, 72]
    AUX_pol_b1,      // [48]
    AUX_pol_w2,      // [1, 48]
    AUX_pol_b2,      // [1]
    AUX_val_w1,      // [48, 192]
    AUX_val_b1,      // [48]
    AUX_val_w2,      // [2, 48]
    AUX_val_b2,      // [2]
    AUX_COUNT = 8,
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
    {"aux_pol_w1", kS7AuxHid, kS7AuxFe, true},
    {"aux_pol_b1", 1,         kS7AuxHid, false},
    {"aux_pol_w2", 1,         kS7AuxHid, true},
    {"aux_pol_b2", 1,         1,         false},
    {"aux_val_w1", kS7AuxHid, kS7AuxZg, true},
    {"aux_val_b1", 1,         kS7AuxHid, false},
    {"aux_val_w2", 2,         kS7AuxHid, true},
    {"aux_val_b2", 1,         2,         false},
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

constexpr int kS7TotalAuxParams = detail::kBuiltAux.total;
static_assert(kS7TotalAuxParams == 12915, "AuxPdeHead(Hs=12, hid=48) must have exactly 12,915 params");

constexpr const AuxSpec& S7AuxParam(AuxParamId id) {
    return detail::kBuiltAux.specs[static_cast<int>(id)];
}
constexpr const AuxSpec* S7AllAuxParams() {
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
// 5. Exact Host Quantizers (Dettmers QLoRA NF4 g=32 + INT8 + FP16)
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

inline void PackQloraNf4Host(const float* src, int numel, int group_size, int opt_steps,
                             std::vector<uint16_t>& out_scales_f16,
                             std::vector<uint8_t>& out_packed_u8,
                             float* out_deq = nullptr) {
    if (group_size <= 0 || (numel % group_size) != 0 || (numel & 1) != 0) {
        throw std::runtime_error("PackQloraNf4Host: invalid numel/group_size");
    }
    const int n_groups = numel / group_size;
    out_scales_f16.resize(n_groups);
    out_packed_u8.assign(numel / 2, 0u);

    for (int g = 0; g < n_groups; ++g) {
        const float* wg = src + size_t(g) * group_size;
        float s = 0.0f;
        for (int k = 0; k < group_size; ++k) s = std::max(s, std::fabs(wg[k]));
        const int steps = std::max(1, opt_steps);
        for (int st = 0; st < steps; ++st) {
            const float s_nz = std::max(s, 1e-7f);
            const float inv_s = 1.0f / s_nz;
            float num = 0.0f, den = 0.0f;
            for (int k = 0; k < group_size; ++k) {
                const uint8_t qid = Nf4Bucketize(wg[k] * inv_s);
                const float qv = kQloraNf4Lut[qid];
                num += wg[k] * qv;
                den += qv * qv;
            }
            if (opt_steps > 0) {
                s = std::max(0.0f, num / std::max(den, 1e-12f));
            }
        }
        const uint16_t s16 = F32ToFp16Bits(s);
        const float s_deq = Fp16BitsToF32(s16);
        out_scales_f16[g] = s16;
        const float s_nz = std::max(s_deq, 1e-7f);
        const float inv_s = 1.0f / s_nz;
        const size_t base = size_t(g) * group_size;
        for (int k = 0; k < group_size; ++k) {
            const uint8_t qid = (s16 == 0) ? 7u : Nf4Bucketize(wg[k] * inv_s);
            const size_t pos = base + k;
            if ((pos & 1u) == 0u) out_packed_u8[pos >> 1] |= (qid & 0x0Fu);
            else                  out_packed_u8[pos >> 1] |= uint8_t((qid & 0x0Fu) << 4);
            if (out_deq) out_deq[pos] = (s16 == 0) ? 0.0f : (kQloraNf4Lut[qid] * s_deq);
        }
    }
}

// ============================================================================
// 6. Native Host Parameter Initialization (Dual-Stage Cascade, Contractive Init!)
// ============================================================================
inline void InitS7Params(std::vector<float>& params, uint64_t seed = 7071) {
    params.assign(kS7TotalParams, 0.0f);
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    auto fill_n = [&](ParamId id, double std_dev) {
        const auto& sp = S7Param(id);
        float* dst = params.data() + sp.offset;
        for (int i = 0; i < sp.numel; ++i) dst[i] = float(nd(rng) * std_dev);
    };
    auto fill_c = [&](ParamId id, float v) {
        const auto& sp = S7Param(id);
        float* dst = params.data() + sp.offset;
        for (int i = 0; i < sp.numel; ++i) dst[i] = v;
    };

    // Build exact spin-irrep matrix Q [36 x 36] & symmetry sg / Rs for Stage-1 init
    constexpr int Hs = kS7Hs, P = kS7P, D = kS7D;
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
        float* dst = params.data() + S7Param(id).offset;
        int idx = 0;
        for (int r = 0; r < n; ++r)
            for (int c = r; c < n; ++c)
                dst[idx++] = float(M[(r0 + r) * D + (r0 + c)]);
    };

    // 1. Stage-1 PDE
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

    for (int k = 0; k < P; ++k) params[S7Param(P_pde_hz).offset + k] = float(1.0 + nd(rng) * 0.1);
    for (int a = 0; a < Hs; ++a) {
        float* p = params.data() + S7Param(P_pde_bT).offset + 3 * a;
        p[0] = float(nd(rng) * 0.1);
        p[1] = float(1.0 + nd(rng) * 0.1);
        p[2] = float(0.55 + nd(rng) * 0.1);
    }
    for (int k = 0; k < P; ++k) params[S7Param(P_pde_om).offset + k] = (k % 2 == 0) ? 0.35f : -0.35f;
    fill_c(P_pde_gam, 0.65f);
    fill_n(P_on_Wpp, 0.5 / std::sqrt(double(P)));
    fill_n(P_on_Wpm, 0.5 / std::sqrt(double(P)));
    fill_n(P_on_Wmp, 0.5 / std::sqrt(double(2 * P)));
    fill_n(P_on_Wmm, 0.5 / std::sqrt(double(2 * P)));
    fill_n(P_on_bocc, 0.1); fill_n(P_on_bemp, 0.1); fill_n(P_on_bsgn, 0.1); fill_n(P_on_al, 0.15);

    // 2. Stem
    fill_n(P_st_Wpp, 1.0 / std::sqrt(double(kS7Fpp)));
    fill_c(P_st_bpp, 0.0f);
    fill_n(P_st_Wpm, 1.0 / std::sqrt(double(kS7Fpm)));
    fill_n(P_st_Wmp, 1.0 / std::sqrt(double(kS7Fmp)));
    fill_n(P_st_Wmm, 1.0 / std::sqrt(double(kS7Fmm)));

    // 3. Dual Untied Stage-2 Catcher Stages (2A local/tactical xi_0=2.4, 2B global cut xi_0=4.2!)
    const double rs = 1.0 / std::sqrt(double(2 * kS7Kcat));  // 1/sqrt(16) = 0.250
    const double p0 = std::min(0.95, std::max(0.05, (0.55 - kS7EtaMin) / (kS7EtaMax - kS7EtaMin)));
    const float eta_init = float(std::log(p0 / (1.0 - p0)));
    const float ls_init = float(std::atanh(0.75));
    const double yk_xi_init[kS7NumStages] = {2.4, 4.2};

    for (int st = 0; st < kS7NumStages; ++st) {
        auto sid = [&](Stage2LocalId l) { return StageParamId(st, l); };
        fill_c(sid(S2L_cat_eta), eta_init);
        fill_c(sid(S2L_cat_dtc), 1.10f);
        fill_c(sid(S2L_cat_g1), 1.0f);
        for (Stage2LocalId l : {S2L_dw_pp, S2L_dw_pm, S2L_dw_mp, S2L_dw_mm}) {
            const ParamId pid = sid(l);
            fill_n(pid, 0.22);
            const auto& sp = S7Param(pid);
            for (int r = 0; r < sp.rows; ++r) params[sp.offset + r * 5] += 0.5f;
        }
        fill_n(sid(S2L_dr_mp_e), 0.18); fill_n(sid(S2L_dr_mm_e), 0.18);
        fill_n(sid(S2L_dr_mp_o), 0.18); fill_n(sid(S2L_dr_mm_o), 0.18);
        fill_n(sid(S2L_pw_pp), rs / std::sqrt(double(kS7InPwE)));
        fill_n(sid(S2L_pw_pm), rs / std::sqrt(double(kS7InPwE)));
        fill_n(sid(S2L_pw_mp), rs / std::sqrt(double(kS7InPwO)));
        fill_n(sid(S2L_pw_mm), rs / std::sqrt(double(kS7InPwO)));
        fill_c(sid(S2L_pw_diag), float(0.25 * rs));
        fill_c(sid(S2L_ls1), ls_init);

        fill_c(sid(S2L_cat_g3), 1.0f);
        fill_n(sid(S2L_att_Wq),  1.0 / std::sqrt(double(kS7De)));
        fill_n(sid(S2L_att_Wk),  1.0 / std::sqrt(double(kS7De)));
        fill_n(sid(S2L_att_Wve), 1.0 / std::sqrt(double(kS7De)));
        fill_n(sid(S2L_att_Woe_pp), rs / std::sqrt(double(kS7Hp * kS7Dve)));
        fill_n(sid(S2L_att_Woe_pm), rs / std::sqrt(double(kS7Hp * kS7Dve)));
        fill_c(sid(S2L_att_yk_b), 1.2f);
        fill_c(sid(S2L_att_yk_xi), float(std::log(std::expm1(yk_xi_init[st] - 0.25))));
        fill_c(sid(S2L_ls3), ls_init);

        fill_c(sid(S2L_cat_g2), 1.0f);
        fill_n(sid(S2L_se_W1pp), 1.0 / std::sqrt(double(kS7Cpp)));
        fill_n(sid(S2L_se_W2pp), 0.05 / std::sqrt(double(kS7SeR)));
        fill_c(sid(S2L_se_bpp), 0.0f);
        fill_n(sid(S2L_se_W1pm), 1.0 / std::sqrt(double(kS7Deh)));
        fill_n(sid(S2L_se_W2pm), 0.05 / std::sqrt(double(kS7SePmR)));

        fill_n(sid(S2L_cb_Wge), 1.0 / std::sqrt(double(kS7De)));
        fill_n(sid(S2L_cb_Wue), 1.0 / std::sqrt(double(kS7De)));
        for (int m = 0; m < kS7Me; ++m) {
            params[S7Param(sid(S2L_cb_ce)).offset + 2 * m + 0] = 0.75f;
            params[S7Param(sid(S2L_cb_ce)).offset + 2 * m + 1] = 0.35f;
        }
        fill_n(sid(S2L_cb_Wde_pp), rs / std::sqrt(double(2 * kS7Me)));
        fill_n(sid(S2L_cb_Wde_pm), rs / std::sqrt(double(2 * kS7Me)));

        fill_n(sid(S2L_cb_Wgo), 1.0 / std::sqrt(double(kS7De)));
        fill_n(sid(S2L_cb_Wuo), 1.0 / std::sqrt(double(kS7Do)));
        for (int m = 0; m < kS7Mo; ++m) {
            params[S7Param(sid(S2L_cb_co)).offset + 2 * m + 0] = 0.75f;
            params[S7Param(sid(S2L_cb_co)).offset + 2 * m + 1] = 0.35f;
        }
        fill_n(sid(S2L_cb_Wdo_mp), rs / std::sqrt(double(2 * kS7Mo)));
        fill_n(sid(S2L_cb_Wdo_mm), rs / std::sqrt(double(2 * kS7Mo)));

        fill_n(sid(S2L_oo_W1), 1.0 / std::sqrt(double(kS7Do)));
        fill_n(sid(S2L_oo_W2), 1.0 / std::sqrt(double(kS7Do)));
        fill_n(sid(S2L_oo_Wpp), rs / std::sqrt(double(2 * kS7Moo)));
        fill_n(sid(S2L_oo_Wpm), rs / std::sqrt(double(2 * kS7Moo)));
        fill_c(sid(S2L_ls2), ls_init);

        fill_c(sid(S2L_cb_kap_e), kS7KapInit);
        fill_c(sid(S2L_cb_kap_o), kS7KapInit);
    }

    // 4. Upgraded Readout (pr=32, h_wv/h_wm/p_w FP16)
    fill_c(P_gf, 1.0f);
    fill_n(P_h_wv, 0.3 / std::sqrt(double(kS7Zval)));
    fill_c(P_h_bv, 0.0f);
    fill_n(P_h_wm, 0.3 / std::sqrt(double(kS7Zval)));
    fill_c(P_h_bm, 0.0f);
    fill_n(P_p_w, 1.0 / std::sqrt(double(kS7De)));
    fill_n(P_p_U, 0.4 / std::sqrt(double(kS7De)));
    fill_n(P_p_V, 0.4 / std::sqrt(double(kS7Z)));
    fill_c(P_p_b, 0.0f);
}

inline void InitS7AuxParams(std::vector<float>& aux, uint64_t seed = 7072) {
    aux.assign(kS7TotalAuxParams, 0.0f);
    std::mt19937_64 rng(seed);
    auto fill_u = [&](AuxParamId id, int fan_in) {
        const auto& sp = S7AuxParam(id);
        const double b = 1.0 / std::sqrt(double(fan_in));
        std::uniform_real_distribution<double> ud(-b, b);
        float* dst = aux.data() + sp.offset;
        for (int i = 0; i < sp.numel; ++i) dst[i] = float(ud(rng));
    };
    fill_u(AUX_pol_w1, kS7AuxFe);  fill_u(AUX_pol_b1, kS7AuxFe);
    fill_u(AUX_pol_w2, kS7AuxHid); fill_u(AUX_pol_b2, kS7AuxHid);
    fill_u(AUX_val_w1, kS7AuxZg);  fill_u(AUX_val_b1, kS7AuxZg);
    fill_u(AUX_val_w2, kS7AuxHid); fill_u(AUX_val_b2, kS7AuxHid);
}

// ============================================================================
// 7. Native PDEC1 ver=4 (ncfg=55) Binary Reader & Writer for Strip-7 Dual-Stage
// ============================================================================
inline void LoadPdecS7RawParams(const char* path, std::vector<float>& params) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error(std::string("LoadPdecS7RawParams: cannot open ") + path);
    std::vector<char> buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    size_t off = 0;
    auto rd = [&](void* dst, size_t n) {
        if (off + n > buf.size()) throw std::runtime_error("LoadPdecS7RawParams: truncated file");
        std::memcpy(dst, buf.data() + off, n);
        off += n;
    };
    char magic[8]; rd(magic, 8);
    if (std::memcmp(magic, "PDEC1\0\0\0", 8) != 0) throw std::runtime_error("LoadPdecS7RawParams: bad magic");
    uint32_t ver = 0, ncfg = 0;
    rd(&ver, 4); rd(&ncfg, 4);
    if (ver != 4 || ncfg < uint32_t(kS7HeaderNcfg) || ncfg > 4096u || size_t(ncfg) * 4 > buf.size() - off) {
        throw std::runtime_error("LoadPdecS7RawParams: requires PDEC1 ver=4 valid ncfg>=55");
    }
    std::vector<int32_t> iv(ncfg);
    rd(iv.data(), size_t(ncfg) * 4);
    float fc[8];
    rd(fc, sizeof(fc));

    if (iv[0] != kS7Hs || iv[4] != kS7Deh || iv[5] != kS7Doh || iv[6] != kS7Me ||
        iv[7] != kS7Mo || iv[8] != kS7Moo || iv[10] != kS7SeR || iv[14] != kS7Dh ||
        iv[15] != kS7Dve || iv[16] != kS7Dvo || iv[17] != kS7Pr || iv[37] != P_COUNT ||
        iv[42] != kS7SePmR || (iv[46] & (1 << 4)) == 0 || iv[50] != kS7NumStages) {
        throw std::runtime_error("LoadPdecS7RawParams: checkpoint header does not match Strip-7 Dual-Stage spec");
    }
    const int nf4_g = iv[48];
    params.assign(kS7TotalParams, 0.0f);

    for (int i = 0; i < P_COUNT; ++i) {
        const auto& sp = S7Param(static_cast<ParamId>(i));
        uint32_t kind = 0, rows = 0, cols = 0;
        rd(&kind, 4); rd(&rows, 4); rd(&cols, 4);
        const uint64_t n64 = uint64_t(rows) * uint64_t(cols);
        if (n64 != uint64_t(sp.numel)) {
            throw std::runtime_error(std::string("LoadPdecS7RawParams: size mismatch on ") + sp.name);
        }
        const int n = sp.numel;
        float* dst = params.data() + sp.offset;
        if (kind == 0) {
            rd(dst, size_t(n) * 4);
        } else if (kind == 2) {
            std::vector<uint16_t> h(static_cast<size_t>(n));
            rd(h.data(), size_t(n) * 2);
            for (int j = 0; j < n; ++j) dst[j] = Fp16BitsToF32(h[size_t(j)]);
        } else if (kind == 1) {
            if (rows == 0 || cols == 0) {
                throw std::runtime_error(std::string("LoadPdecS7RawParams: zero shape on ") + sp.name);
            }
            std::vector<uint16_t> sh(static_cast<size_t>(rows));
            std::vector<int8_t> q(static_cast<size_t>(n));
            rd(sh.data(), size_t(rows) * 2);
            rd(q.data(), size_t(n));
            for (uint32_t r = 0; r < rows; ++r) {
                const float s = Fp16BitsToF32(sh[size_t(r)]);
                for (uint32_t c = 0; c < cols; ++c) dst[size_t(r) * cols + c] = float(q[size_t(r) * cols + c]) * s;
            }
        } else if (kind == 3) {
            const uint64_t g64 = (nf4_g > 0) ? uint64_t(nf4_g) : uint64_t(cols);
            if (g64 == 0 || (uint64_t(n) % g64) != 0 || (n & 1) != 0) {
                throw std::runtime_error(std::string("LoadPdecS7RawParams: bad NF4 shape/group on ") + sp.name);
            }
            const int g = int(g64);
            const int ng = n / g;
            std::vector<uint16_t> sh(static_cast<size_t>(ng));
            std::vector<uint8_t> pk(static_cast<size_t>(n / 2));
            rd(sh.data(), size_t(ng) * 2);
            rd(pk.data(), size_t(n / 2));
            for (int gr = 0; gr < ng; ++gr) {
                const float s = Fp16BitsToF32(sh[size_t(gr)]);
                const int base = gr * g;
                for (int k = 0; k < g; ++k) {
                    const int pos = base + k;
                    const uint8_t b = pk[size_t(pos >> 1)];
                    const uint8_t nib = (pos & 1) ? (b >> 4) : (b & 0x0Fu);
                    dst[pos] = kQloraNf4Lut[nib] * s;
                }
            }
        } else {
            throw std::runtime_error("LoadPdecS7RawParams: unknown tensor kind");
        }
    }
    if (off != buf.size()) throw std::runtime_error("LoadPdecS7RawParams: trailing bytes in file");
}

inline void SavePdecS7Bin(const char* path, const float* params, bool quant,
                          int* out_payload_bytes = nullptr, float* out_deq_params = nullptr) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error(std::string("SavePdecS7Bin: cannot open ") + path);
    auto wr = [&](const void* p, size_t n) {
        f.write(reinterpret_cast<const char*>(p), std::streamsize(n));
        if (!f) throw std::runtime_error(std::string("SavePdecS7Bin: write failed for ") + path);
    };

    const char magic[8] = {'P','D','E','C','1','\0','\0','\0'};
    const uint32_t ver = 4, ncfg = kS7HeaderNcfg;
    wr(magic, 8); wr(&ver, 4); wr(&ncfg, 4);

    // Exact 55-int backwards-compatible PDEC1 ver=4 header!
    const int32_t iv[kS7HeaderNcfg] = {
        kS7Hs, kS7Kpde, kS7Kwpde, kS7Mon,
        kS7Deh, kS7Doh, kS7Me, kS7Mo, kS7Moo, 0, kS7SeR,
        kS7Kcat, kS7Kwcat, kS7Hp, kS7Dh, kS7Dve, kS7Dvo, kS7Pr,
        1, 1, 1, 2,                // crystal_dm=1, pack_pde_A=1, yukawa_attn=1, damped_catcher=2
        0, 0, 40961, 1,            // freeze_cubic_in=0, reservoir_mode=0, bulk_seed=40961, bulk_ortho=1
        4, 2, 4, 2, 4, 2, 2, 4,    // unused legacy adapter ranks
        0, 1,                      // shared_cubic_poly=0, int8_stencils=1
        quant ? 1 : 0, P_COUNT,    // iv[36]=quant, iv[37]=144
        1, 1, 1, 1, kS7SePmR, 1,   // val_pol_pool=1, drop_fl=1, drop_c0=1, diag_dw_pw=1, se_pm_r=16, dead_rd_pruned=1
        1, 0,                      // exact_grad_phi4=1, lg4_explicit=0
        kS7HeaderFlags, 0,         // iv[46]=26 (0b11010: drop_att_vo_odd | phi4_huber | dual_stage_catcher), iv[47]=0
        quant ? kS7Nf4Group : 0,   // iv[48]=32 when quant
        quant ? 1 : 0,             // iv[49]=1 (QLoRA NF4) when quant
        kS7NumStages,              // iv[50]=2 (n_cat_stages)
        kS7K2a,                    // iv[51]=4 (K_2a cold ticks)
        kS7K2b,                    // iv[52]=4 (K_2b cold ticks)
        kS7Kw2a,                   // iv[53]=1 (Kw_2a warm ticks)
        kS7Kw2b,                   // iv[54]=1 (Kw_2b warm ticks)
    };
    wr(iv, sizeof(iv));
    const float fc[8] = {kS7Dt, kS7EtaMin, kS7EtaMax, kS7Ls2Cap, kS7HuberA, 0.0f, 0.0f, 0.0f};
    wr(fc, sizeof(fc));

    int payload_bytes = 0;
    for (int i = 0; i < P_COUNT; ++i) {
        const auto& sp = S7Param(static_cast<ParamId>(i));
        const float* src = params + sp.offset;
        float* deq = out_deq_params ? (out_deq_params + sp.offset) : nullptr;
        const uint32_t rows = (sp.store_kind == SK_ROW_I8) ? uint32_t(sp.rows) : 1u;
        const uint32_t cols = uint32_t(sp.numel / int(rows));

        if (!quant) {
            const uint32_t rec[3] = {0u, rows, cols};
            wr(rec, 12);
            wr(src, size_t(sp.numel) * 4);
            payload_bytes += sp.numel * 4;
            if (deq) std::memcpy(deq, src, size_t(sp.numel) * 4);
        } else if (sp.is_nf4) {
            std::vector<uint16_t> sc;
            std::vector<uint8_t> pk;
            PackQloraNf4Host(src, sp.numel, kS7Nf4Group, kS7Nf4OptSteps, sc, pk, deq);
            const uint32_t rec[3] = {3u, rows, cols};
            wr(rec, 12);
            wr(sc.data(), sc.size() * 2);
            wr(pk.data(), pk.size());
            payload_bytes += int(sc.size() * 2 + pk.size());
        } else if (sp.store_kind == SK_F16) {
            std::vector<uint16_t> h(static_cast<size_t>(sp.numel));
            for (int j = 0; j < sp.numel; ++j) {
                h[size_t(j)] = F32ToFp16Bits(src[j]);
                if (deq) deq[j] = Fp16BitsToF32(h[size_t(j)]);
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
                sh[size_t(r)] = s16;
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
    f.flush();
    if (!f) throw std::runtime_error(std::string("SavePdecS7Bin: flush failed for ") + path);
    if (quant && payload_bytes != kS7ExactPackedBytes) {
        throw std::runtime_error("SavePdecS7Bin: payload byte count mismatch!");
    }
    if (out_payload_bytes) *out_payload_bytes = payload_bytes;
}

}  // namespace s7train
