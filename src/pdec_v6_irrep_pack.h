#pragma once
// =============================================================================
// pdec_v6_irrep_pack.h -- Exact C2 x sigma Orbit-Factorized PDE Packer
//                         for PDEC1 v6-Wide (Hs=12, P=6, D=36)
//
// Shared by pdec_v6_fused.cu (sm_89 FP32-ODE + FP16-Catcher Tensor-Core GPU
// kernel) and test_v6_cpu.cpp (100% CPU-only parity verifier).
//
// Factorizes dense 12-bond W_disp @ S (15,552 MACs/cell, 62.2 KiB FP32) into
// the exact orthonormal Qir irrep basis (pp[0..5], pm[6..11], mp[12..23], mm[24..35]):
//   - Exchange W_ir[744][4]: 2,736 real MACs/cell (5.68x cut!), 11,904 B in cmem!
//   - 3-Pass stencil schedule (12 ch/pass -> 96 contiguous rows in st_buf[96][128])
//     with all 16 warps busy (93.3% load balance: 720 vs 672 FMAs/lane)!
//   - On-site Ast_q_ee[3][12][12] + Ast_q_oo[3][24][24]: 720 vs 1,296 MACs/cell!
//   - Pre-transformed Bb_q[36][128] & hvec_q[36].
//   - Auto-verifies max algebraic reconstruction error < 1e-5 against raw W & Ast!
// =============================================================================
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wsign-compare"
#include "pdec_v4_loader.h"
#pragma GCC diagnostic pop

namespace pdec4gpu {

constexpr int kV6Hs = 12;
constexpr int kV6P = 6;
constexpr int kV6D = 36;
constexpr int kV6WirRows = 744;  // 4 * 60 (pp/pm) + 6 * 84 (mp/mm)

struct IrrepPdePackedV6 {
  float W_ir[kV6WirRows][4];      // 11,904 B (744 x float4, contiguous per warp & pass!)
  float Ast_q_ee[3][12][12];      //  1,728 B
  float Ast_q_oo[3][24][24];      //  6,912 B
  float hvec_q[kV6D];             //    144 B
  double max_equiv_err = 0.0;     // verified algebraic C2 x sigma reconstruction error
};

// 16-warp schedule metadata for 3-pass orbit-factorized exchange (Hs=12, D=36).
//   wid 0..1  : pp[0..2],   pp[3..5]   (n_out=3, half=0; P0=36, P1=12, P2=12)
//   wid 2..3  : pm[6..8],   pm[9..11]  (n_out=3, half=0; P0=36, P1=12, P2=12)
//   wid 4..9  : mp[12..15], mp[16..19], mp[20..23] (n_out=4, 2 K-halves; P0=6, P1=24, P2=12)
//   wid 10..15: mm[24..27], mm[28..31], mm[32..35] (n_out=4, 2 K-halves; P0=6, P1=12, P2=24)
struct IrrepWarpSpanV6 {
  uint8_t out_base;  // output channel start in Bf_q[0..35]
  uint8_t n_out;     // 3 for pp/pm tiles, 4 for mp/mm tiles
  uint8_t half;      // 0 = turn-0 write, 1 = turn-1 add
  uint8_t st0_beg;   // Pass 0 st_buf start row
  uint8_t st0_len;   // Pass 0 K-length
  uint16_t w0_off;   // Pass 0 W_ir start index
  uint8_t st1_beg;   // Pass 1 st_buf start row
  uint8_t st1_len;   // Pass 1 K-length
  uint16_t w1_off;   // Pass 1 W_ir start index
  uint8_t st2_beg;   // Pass 2 st_buf start row
  uint8_t st2_len;   // Pass 2 K-length
  uint16_t w2_off;   // Pass 2 W_ir start index
};

inline constexpr IrrepWarpSpanV6 kIrrepWarpSpansV6[16] = {
    // pp tiles (w_off = 0..119)
    { 0, 3, 0,  0, 36,   0,  0, 12,  36,  0, 12,  48},
    { 3, 3, 0,  0, 36,  60,  0, 12,  96,  0, 12, 108},
    // pm tiles (w_off = 120..239)
    { 6, 3, 0, 36, 36, 120, 12, 12, 156, 12, 12, 168},
    { 9, 3, 0, 36, 36, 180, 12, 12, 216, 12, 12, 228},
    // mp tiles (w_off = 240..491; 84 per tile = 42 half0 + 42 half1)
    {12, 4, 0, 72,  6, 240, 24, 24, 246, 24, 12, 270},
    {12, 4, 1, 78,  6, 282, 48, 24, 288, 36, 12, 312},
    {16, 4, 0, 72,  6, 324, 24, 24, 330, 24, 12, 354},
    {16, 4, 1, 78,  6, 366, 48, 24, 372, 36, 12, 396},
    {20, 4, 0, 72,  6, 408, 24, 24, 414, 24, 12, 438},
    {20, 4, 1, 78,  6, 450, 48, 24, 456, 36, 12, 480},
    // mm tiles (w_off = 492..743; 84 per tile = 42 half0 + 42 half1)
    {24, 4, 0, 84,  6, 492, 72, 12, 498, 48, 24, 510},
    {24, 4, 1, 90,  6, 534, 84, 12, 540, 72, 24, 552},
    {28, 4, 0, 84,  6, 576, 72, 12, 582, 48, 24, 594},
    {28, 4, 1, 90,  6, 618, 84, 12, 624, 72, 24, 636},
    {32, 4, 0, 84,  6, 660, 72, 12, 666, 48, 24, 678},
    {32, 4, 1, 90,  6, 702, 84, 12, 708, 72, 24, 720},
};

inline void PackIrrepPdeWeightsV6(const pdec3::Model& mdl, IrrepPdePackedV6& out) {
  out = IrrepPdePackedV6{};
  if (mdl.cfg.hs != kV6Hs || mdl.cfg.D() != kV6D) {
    throw std::runtime_error("PackIrrepPdeWeightsV6: requires Hs=12, D=36");
  }
  const auto Qir = pdec4load::BuildSpinIrrepQ(kV6Hs);
  auto to_q = [&](const float* M) {
    std::vector<double> T(size_t(kV6D) * kV6D, 0.0), Out(size_t(kV6D) * kV6D, 0.0);
    for (int i = 0; i < kV6D; ++i)
      for (int k = 0; k < kV6D; ++k) {
        const double qik = Qir[size_t(i) * kV6D + k];
        if (qik == 0.0) continue;
        for (int j = 0; j < kV6D; ++j) T[size_t(i) * kV6D + j] += qik * double(M[size_t(k) * kV6D + j]);
      }
    for (int i = 0; i < kV6D; ++i)
      for (int k = 0; k < kV6D; ++k) {
        const double tik = T[size_t(i) * kV6D + k];
        if (tik == 0.0) continue;
        for (int j = 0; j < kV6D; ++j) Out[size_t(i) * kV6D + j] += tik * Qir[size_t(j) * kV6D + k];
      }
    return Out;
  };

  auto blk_id = [](int idx) { return (idx < 6) ? 0 : (idx < 12 ? 1 : (idx < 24 ? 2 : 3)); };
  auto is_diag_blk = [&](int i, int j) { return blk_id(i) == blk_id(j); };
  auto is_off_eeoo = [&](int i, int j) {
    const int a = blk_id(i), b = blk_id(j);
    return (a == 0 && b == 1) || (a == 1 && b == 0) || (a == 2 && b == 3) || (a == 3 && b == 2);
  };
  auto is_ar1_blk = [&](int i, int j) {
    const int a = blk_id(i), b = blk_id(j);
    return (a == 0 && b == 2) || (a == 2 && b == 0) || (a == 1 && b == 3) || (a == 3 && b == 1);
  };
  auto is_bb2_blk = [&](int i, int j) {
    const int a = blk_id(i), b = blk_id(j);
    return (a == 0 && b == 3) || (a == 3 && b == 0) || (a == 1 && b == 2) || (a == 2 && b == 1);
  };

  std::vector<double> Wq[6], Aq[3];
  for (int p = 0; p < 6; ++p) Wq[p] = to_q(&mdl.W[size_t(p) * kV6D * kV6D]);
  for (int t = 0; t < 3; ++t) Aq[t] = to_q(&mdl.Ast[size_t(t) * kV6D * kV6D]);

  std::vector<double> SA(size_t(kV6D) * kV6D), AR1(size_t(kV6D) * kV6D);
  std::vector<double> SD(size_t(kV6D) * kV6D), BB2(size_t(kV6D) * kV6D);
  for (int i = 0; i < kV6D; ++i) {
    for (int j = 0; j < kV6D; ++j) {
      const size_t ij = size_t(i) * kV6D + j;
      const size_t ji = size_t(j) * kV6D + i;
      SA[ij]  = 0.5 * (Wq[0][ij] + Wq[0][ji]);
      AR1[ij] = 0.5 * (Wq[0][ij] - Wq[0][ji]);
      SD[ij]  = 0.5 * (Wq[4][ij] + Wq[4][ji]);
      BB2[ij] = 0.5 * (Wq[4][ij] - Wq[4][ji]);
    }
  }
  const auto& SB = Wq[2];
  const auto& SC = Wq[3];

  double max_err = 0.0;
  for (int i = 0; i < kV6D; ++i) {
    for (int j = 0; j < kV6D; ++j) {
      const size_t ij = size_t(i) * kV6D + j;
      const size_t ji = size_t(j) * kV6D + i;
      const double sa_e = is_diag_blk(i, j) ? SA[ij] : 0.0;
      const double sa_o = is_off_eeoo(i, j) ? SA[ij] : 0.0;
      const double ar1  = is_ar1_blk(i, j)  ? AR1[ij] : 0.0;
      const double sb   = is_diag_blk(i, j) ? SB[ij] : 0.0;
      const double sc   = is_diag_blk(i, j) ? SC[ij] : 0.0;
      const double sd_e = is_diag_blk(i, j) ? SD[ij] : 0.0;
      const double sd_o = is_off_eeoo(i, j) ? SD[ij] : 0.0;
      const double bb2  = is_bb2_blk(i, j)  ? BB2[ij] : 0.0;
      max_err = std::max(max_err, std::abs(Wq[0][ij] - (sa_e + sa_o + ar1)));
      max_err = std::max(max_err, std::abs(Wq[1][ij] - (sa_e - sa_o + ar1)));
      max_err = std::max(max_err, std::abs(SB[ij] - sb));
      max_err = std::max(max_err, std::abs(SB[ij] - SB[ji]));
      max_err = std::max(max_err, std::abs(SC[ij] - sc));
      max_err = std::max(max_err, std::abs(SC[ij] - SC[ji]));
      max_err = std::max(max_err, std::abs(Wq[4][ij] - (sd_e + sd_o + bb2)));
      max_err = std::max(max_err, std::abs(Wq[5][ij] - (sd_e - sd_o + bb2)));

      const double am_e = is_diag_blk(i, j) ? Aq[0][ij] : 0.0;
      const double am_o = is_off_eeoo(i, j) ? Aq[0][ij] : 0.0;
      const double ae_e = is_diag_blk(i, j) ? Aq[2][ij] : 0.0;
      max_err = std::max(max_err, std::abs(Aq[0][ij] - (am_e + am_o)));
      max_err = std::max(max_err, std::abs(Aq[1][ij] - (am_e - am_o)));
      max_err = std::max(max_err, std::abs(Aq[2][ij] - ae_e));
    }
  }
  out.max_equiv_err = max_err;
  if (max_err >= 1e-5) {
    throw std::runtime_error("PackIrrepPdeWeightsV6: model violates C2 x sigma irrep PDE (max_err=" +
                             std::to_string(max_err) + ")");
  }

  for (int t = 0; t < 3; ++t) {
    for (int a = 0; a < 12; ++a)
      for (int b = 0; b < 12; ++b)
        out.Ast_q_ee[t][a][b] = float(Aq[t][size_t(a) * kV6D + b]);
    for (int a = 0; a < 24; ++a)
      for (int b = 0; b < 24; ++b)
        out.Ast_q_oo[t][a][b] = float(Aq[t][size_t(12 + a) * kV6D + (12 + b)]);
  }
  for (int q = 0; q < kV6D; ++q) {
    double acc = 0.0;
    for (int a = 0; a < kV6D; ++a) acc += Qir[size_t(q) * kV6D + a] * double(mdl.hvec[a]);
    out.hvec_q[q] = float(acc);
  }

  // Helper: copy n_cols consecutive input columns [c0 .. c0+n_cols-1] for n_out rows [r0 .. r0+n_out-1]
  auto pack_blk = [&](int w_off, const std::vector<double>& M, int r0, int n_out, int c0, int n_cols) {
    for (int k = 0; k < n_cols; ++k) {
      for (int o = 0; o < 4; ++o) {
        out.W_ir[w_off + k][o] = (o < n_out) ? float(M[size_t(r0 + o) * kV6D + (c0 + k)]) : 0.0f;
      }
    }
  };

  // pp tiles (wid 0: rows 0..2 @ w_off=0; wid 1: rows 3..5 @ w_off=60)
  for (int t = 0; t < 2; ++t) {
    const int r0 = t * 3;
    const int wb = t * 60;
    // Pass 0 (st 0..35): pp.(c0,c2,c3,c4) [0..23] + pm.(c1,c5) [24..35]
    pack_blk(wb +  0, SA,  r0, 3,  0, 6);
    pack_blk(wb +  6, SB,  r0, 3,  0, 6);
    pack_blk(wb + 12, SC,  r0, 3,  0, 6);
    pack_blk(wb + 18, SD,  r0, 3,  0, 6);
    pack_blk(wb + 24, SA,  r0, 3,  6, 6);
    pack_blk(wb + 30, SD,  r0, 3,  6, 6);
    // Pass 1 (st 0..11): mp.c6 (AR1)
    pack_blk(wb + 36, AR1, r0, 3, 12, 12);
    // Pass 2 (st 0..11): mm.c7 (BB2)
    pack_blk(wb + 48, BB2, r0, 3, 24, 12);
  }

  // pm tiles (wid 2: rows 6..8 @ w_off=120; wid 3: rows 9..11 @ w_off=180)
  for (int t = 0; t < 2; ++t) {
    const int r0 = 6 + t * 3;
    const int wb = 120 + t * 60;
    // Pass 0 (st 36..71): pm.(c0,c2,c3,c4) [36..59] + pp.(c1,c5) [60..71]
    pack_blk(wb +  0, SA,  r0, 3,  6, 6);
    pack_blk(wb +  6, SB,  r0, 3,  6, 6);
    pack_blk(wb + 12, SC,  r0, 3,  6, 6);
    pack_blk(wb + 18, SD,  r0, 3,  6, 6);
    pack_blk(wb + 24, SA,  r0, 3,  0, 6);
    pack_blk(wb + 30, SD,  r0, 3,  0, 6);
    // Pass 1 (st 12..23): mp.c7 (BB2)
    pack_blk(wb + 36, BB2, r0, 3, 12, 12);
    // Pass 2 (st 12..23): mm.c6 (AR1)
    pack_blk(wb + 48, AR1, r0, 3, 24, 12);
  }

  // mp tiles (3 tiles of 4 rows: 12..15, 16..19, 20..23; w_off = 240 + t*84)
  for (int t = 0; t < 3; ++t) {
    const int r0 = 12 + t * 4;
    const int wb0 = 240 + t * 84;       // half 0 (42 entries)
    const int wb1 = 240 + t * 84 + 42;  // half 1 (42 entries)
    // Half 0: P0 st[72..77]=pp.c6 (AR1), P1 st[24..47]=mp.(c0,c2) (SA,SB), P2 st[24..35]=mm.c1 (SA)
    pack_blk(wb0 +  0, AR1, r0, 4,  0,  6);
    pack_blk(wb0 +  6, SA,  r0, 4, 12, 12);
    pack_blk(wb0 + 18, SB,  r0, 4, 12, 12);
    pack_blk(wb0 + 30, SA,  r0, 4, 24, 12);
    // Half 1: P0 st[78..83]=pm.c7 (BB2), P1 st[48..71]=mp.(c3,c4) (SC,SD), P2 st[36..47]=mm.c5 (SD)
    pack_blk(wb1 +  0, BB2, r0, 4,  6,  6);
    pack_blk(wb1 +  6, SC,  r0, 4, 12, 12);
    pack_blk(wb1 + 18, SD,  r0, 4, 12, 12);
    pack_blk(wb1 + 30, SD,  r0, 4, 24, 12);
  }

  // mm tiles (3 tiles of 4 rows: 24..27, 28..31, 32..35; w_off = 492 + t*84)
  for (int t = 0; t < 3; ++t) {
    const int r0 = 24 + t * 4;
    const int wb0 = 492 + t * 84;       // half 0 (42 entries)
    const int wb1 = 492 + t * 84 + 42;  // half 1 (42 entries)
    // Half 0: P0 st[84..89]=pm.c6 (AR1), P1 st[72..83]=mp.c1 (SA), P2 st[48..71]=mm.(c0,c2) (SA,SB)
    pack_blk(wb0 +  0, AR1, r0, 4,  6,  6);
    pack_blk(wb0 +  6, SA,  r0, 4, 12, 12);
    pack_blk(wb0 + 18, SA,  r0, 4, 24, 12);
    pack_blk(wb0 + 30, SB,  r0, 4, 24, 12);
    // Half 1: P0 st[90..95]=pp.c7 (BB2), P1 st[84..95]=mp.c5 (SD), P2 st[72..95]=mm.(c3,c4) (SC,SD)
    pack_blk(wb1 +  0, BB2, r0, 4,  0,  6);
    pack_blk(wb1 +  6, SD,  r0, 4, 12, 12);
    pack_blk(wb1 + 18, SC,  r0, 4, 24, 12);
    pack_blk(wb1 + 30, SD,  r0, 4, 24, 12);
  }
}

inline void BuildBbIrrepV6(const pdec3::Model& mdl, int S, float (&dst_bb_q)[kV6D][128]) {
  std::memset(dst_bb_q, 0, sizeof(dst_bb_q));
  float bb_raw[kV6D][128];
  std::memset(bb_raw, 0, sizeof(bb_raw));
  auto bkind = [&](int r, int c) -> int {
    if (r >= 0 && r < S && c >= 0 && c < S) return -1;
    if (c >= 0 && c < S && r < 0) return 0;
    if (c >= 0 && c < S && r >= S) return 1;
    if (r >= 0 && r < S && c < 0) return 2;
    if (r >= 0 && r < S && c >= S) return 3;
    return -1;
  };
  for (int r = 0; r < S; ++r) {
    for (int c = 0; c < S; ++c) {
      const int i = r * S + c;
      for (int p = 0; p < pdec3::kHalf; ++p) {
        const float* Wp = &mdl.W[size_t(p) * kV6D * kV6D];
        const int k1 = bkind(r + pdec3::kDr[p], c + pdec3::kDc[p]);
        if (k1 >= 0) {
          const float* s = &mdl.bsp[size_t(k1) * kV6D];
          for (int a = 0; a < kV6D; ++a) {
            float acc = 0.0f;
            for (int b = 0; b < kV6D; ++b) acc += Wp[size_t(a) * kV6D + b] * s[b];
            bb_raw[a][i] += acc;
          }
        }
        const int k2 = bkind(r - pdec3::kDr[p], c - pdec3::kDc[p]);
        if (k2 >= 0) {
          const float* s = &mdl.bsp[size_t(k2) * kV6D];
          for (int a = 0; a < kV6D; ++a) {
            float acc = 0.0f;
            for (int b = 0; b < kV6D; ++b) acc += Wp[size_t(b) * kV6D + a] * s[b];
            bb_raw[a][i] += acc;
          }
        }
      }
    }
  }
  const auto Qir = pdec4load::BuildSpinIrrepQ(kV6Hs);
  const int N = S * S;
  for (int i = 0; i < N; ++i) {
    for (int q = 0; q < kV6D; ++q) {
      double acc = 0.0;
      for (int a = 0; a < kV6D; ++a) acc += Qir[size_t(q) * kV6D + a] * double(bb_raw[a][i]);
      dst_bb_q[q][i] = float(acc);
    }
  }
}

}  // namespace pdec4gpu
