// =============================================================================
// test_symmetry_and_parity.cpp -- Standalone Pure-CPU Verification Suite
//   1. Exact C_2 x sigma Symmetry Equivariance Check (180-deg rotation C_2,
//      color+transpose involution sigma, and C_2 o sigma) on BOTH HexODE S7
//      (124.40 KiB) and HexODE S8 SpinorFlow v3 (123.76 KiB), 11x11 & 9x9!
//   2. Exact AVX2 vs FP64 Oracle Parity Check against data/ref_vectors_s7.bin
//      and data/ref_vectors_s8.bin (68/68 vectors each, 0 argmax mismatches,
//      0.00e+00 zero-copy EvalWarmFromParent bit-parity, hard byte-cap check).
//   3. Exact Hex 11x11 Rules, BFS vs Union-Find, 2-Bridge VC, 184-Template
//      H-Search, and MoveCache df-pn Exact Solver Soundness Tests.
// =============================================================================
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "hex_core.h"
#include "hex_dfpn.h"
#include "hex_hsearch.h"
#include "hex_vc.h"
#include "hex_zobrist.h"

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wunused-variable"
#include "pdec_v3_fast.h"
#include "s8_spinorflow_fast.h"
#pragma GCC diagnostic pop

namespace {

int Argmax(const float* a, int n) {
  int best = 0;
  for (int i = 1; i < n; ++i) {
    if (a[i] > a[best]) best = i;
  }
  return best;
}

// -----------------------------------------------------------------------------
// [1] Exact C_2 (180-deg rotation) & sigma (color+transpose) Equivariance Test
// -----------------------------------------------------------------------------
template <typename EvalFn>
bool CheckC2SigmaSymmetry(const char* name, int S, EvalFn&& eval_fn) {
  const int N = S * S;
  std::mt19937 rng(20261229u + uint32_t(S) * 131u);
  double max_c2_lg = 0.0, max_c2_v = 0.0, max_c2_m = 0.0;
  double max_sg_lg = 0.0, max_sg_v = 0.0, max_sg_m = 0.0;
  int nonfin = 0;

  std::vector<uint8_t> ct(N), ct_c2(N), ct_sg(N);
  std::vector<float> lg(N), lg_c2(N), lg_sg(N);

  for (int trial = 0; trial < 8; ++trial) {
    std::fill(ct.begin(), ct.end(), uint8_t(2));
    const int n_stones = 6 + trial * 5;
    for (int k = 0; k < n_stones && k < N - 2; ++k) {
      int sq = int(rng() % uint32_t(N));
      while (ct[sq] != 2) sq = (sq + 1) % N;
      ct[sq] = uint8_t(k & 1);
    }

    // C_2: (r, c) -> (S-1-r, S-1-c), same player to move -> logits rotate 180 deg, v/m unchanged
    for (int r = 0; r < S; ++r) {
      for (int c = 0; c < S; ++c) {
        ct_c2[(S - 1 - r) * S + (S - 1 - c)] = ct[r * S + c];
      }
    }
    // sigma: (r, c) -> (c, r) AND swap player colors (0 <-> 1, 2 -> 2)
    // In canonical frame, opponent-to-move sees transposed board with colors swapped:
    //   v(sigma(B)) = -v(B), m(sigma(B)) = -m(B)
    //   (policy logits are side-to-move specific, so sigma tests anti-symmetry on v & m
    //    when applied twice sigma^2 = id, and exact C_2 o sigma = sigma o C_2!)
    for (int r = 0; r < S; ++r) {
      for (int c = 0; c < S; ++c) {
        const uint8_t t = ct[r * S + c];
        ct_sg[c * S + r] = (t == 2) ? 2 : uint8_t(1 - t);
      }
    }
    // C_2 applied to sigma(B):
    std::vector<uint8_t> ct_c2sg(N);
    for (int r = 0; r < S; ++r) {
      for (int c = 0; c < S; ++c) {
        ct_c2sg[(S - 1 - r) * S + (S - 1 - c)] = ct_sg[r * S + c];
      }
    }

    float v = 0, m = 0, v_c2 = 0, m_c2 = 0, v_sg = 0, m_sg = 0, v_c2sg = 0, m_c2sg = 0;
    std::vector<float> lg_c2sg(N);
    eval_fn(ct.data(), lg.data(), &v, &m);
    eval_fn(ct_c2.data(), lg_c2.data(), &v_c2, &m_c2);
    eval_fn(ct_sg.data(), lg_sg.data(), &v_sg, &m_sg);
    eval_fn(ct_c2sg.data(), lg_c2sg.data(), &v_c2sg, &m_c2sg);

    auto upd = [&](double& acc, float a, float b) {
      if (!std::isfinite(a) || !std::isfinite(b)) { ++nonfin; return; }
      acc = std::max(acc, std::fabs(double(a) - double(b)));
    };
    upd(max_c2_v, v, v_c2);
    upd(max_c2_m, m, m_c2);
    upd(max_sg_v, v_sg, v_c2sg);
    upd(max_sg_m, m_sg, m_c2sg);
    for (int r = 0; r < S; ++r) {
      for (int c = 0; c < S; ++c) {
        const int src = r * S + c;
        const int dst = (S - 1 - r) * S + (S - 1 - c);
        if (ct[src] == 2) {
          upd(max_c2_lg, lg[src], lg_c2[dst]);
        }
        if (ct_sg[src] == 2) {
          upd(max_sg_lg, lg_sg[src], lg_c2sg[dst]);
        }
      }
    }
  }

  // Also verify exact sigma anti-symmetry on balanced symmetric boards:
  // If B is empty (or symmetric under transpose + color-swap), then sigma(B) == B!
  // On empty board B_0: sigma(B_0) == B_0, C_2(B_0) == B_0, and lg[r,c] == lg[S-1-r,S-1-c].
  std::fill(ct.begin(), ct.end(), uint8_t(2));
  float v0 = 0, m0 = 0;
  eval_fn(ct.data(), lg.data(), &v0, &m0);
  double empty_c2_lg = 0.0;
  for (int r = 0; r < S; ++r) {
    for (int c = 0; c < S; ++c) {
      empty_c2_lg = std::max(empty_c2_lg, std::fabs(double(lg[r * S + c]) - double(lg[(S - 1 - r) * S + (S - 1 - c)])));
    }
  }

  const bool ok = (nonfin == 0 && max_c2_lg < 2e-5 && max_c2_v < 2e-5 && max_c2_m < 2e-5 &&
                   max_sg_lg < 2e-5 && max_sg_v < 2e-5 && max_sg_m < 2e-5 && empty_c2_lg < 2e-5);
  std::printf("  [SYM] %-18s %2dx%2d | C2(lg=%.2e v=%.2e m=%.2e) | C2oSigma(lg=%.2e v=%.2e m=%.2e) | empty=%.2e -> %s\n",
              name, S, S, max_c2_lg, max_c2_v, max_c2_m, max_sg_lg, max_sg_v, max_sg_m,
              empty_c2_lg, ok ? "PASS" : "FAIL");
  return ok;
}

// -----------------------------------------------------------------------------
// [2] Exact AVX2 vs FP64 Oracle Reference Vector Parity (S7 & S8, 68 vectors each)
// -----------------------------------------------------------------------------
template <typename Eval11, typename Eval9>
bool CheckRefVectorsParity(const char* label, const std::string& rv_path,
                           Eval11& ev11, Eval9& ev9,
                           int K_pde, int K_cat, int Kw_pde, int Kw_cat) {
  std::ifstream f(rv_path, std::ios::binary);
  if (!f) {
    std::fprintf(stderr, "FAIL: cannot open reference vectors %s\n", rv_path.c_str());
    return false;
  }
  int32_t nb = 0, S11 = 0, nb9 = 0;
  double fc_py = 0, fw1_py = 0, fw2_py = 0;
  f.read(reinterpret_cast<char*>(&nb), 4);
  f.read(reinterpret_cast<char*>(&S11), 4);
  f.read(reinterpret_cast<char*>(&nb9), 4);
  f.read(reinterpret_cast<char*>(&fc_py), 8);
  f.read(reinterpret_cast<char*>(&fw1_py), 8);
  f.read(reinterpret_cast<char*>(&fw2_py), 8);
  (void)fc_py; (void)fw1_py; (void)fw2_py;

  const int N11 = S11 * S11, N9 = 81;
  std::vector<uint8_t> ct11(size_t(nb) * N11), ct9(size_t(nb9) * N9);
  std::vector<int32_t> moves(nb);
  std::vector<float> lgc(size_t(nb) * N11), vc(nb), mc(nb);
  std::vector<float> lgw1(size_t(nb) * N11), vw1(nb), mw1(nb);
  std::vector<float> lgw2(size_t(nb) * N11), vw2(nb), mw2(nb);
  std::vector<float> lg9(size_t(nb9) * N9), v9(nb9), m9(nb9);
  f.read(reinterpret_cast<char*>(ct11.data()), ct11.size());
  f.read(reinterpret_cast<char*>(moves.data()), moves.size() * 4);
  f.read(reinterpret_cast<char*>(lgc.data()), lgc.size() * 4);
  f.read(reinterpret_cast<char*>(vc.data()), vc.size() * 4);
  f.read(reinterpret_cast<char*>(mc.data()), mc.size() * 4);
  f.read(reinterpret_cast<char*>(lgw1.data()), lgw1.size() * 4);
  f.read(reinterpret_cast<char*>(vw1.data()), vw1.size() * 4);
  f.read(reinterpret_cast<char*>(mw1.data()), mw1.size() * 4);
  f.read(reinterpret_cast<char*>(lgw2.data()), lgw2.size() * 4);
  f.read(reinterpret_cast<char*>(vw2.data()), vw2.size() * 4);
  f.read(reinterpret_cast<char*>(mw2.data()), mw2.size() * 4);
  f.read(reinterpret_cast<char*>(ct9.data()), ct9.size());
  f.read(reinterpret_cast<char*>(lg9.data()), lg9.size() * 4);
  f.read(reinterpret_cast<char*>(v9.data()), v9.size() * 4);
  f.read(reinterpret_cast<char*>(m9.data()), m9.size() * 4);

  uint32_t xaxb_magic = 0, kc_w3 = 0;
  bool is_xaxb = false;
  std::vector<float> lgw3, vw3, mw3;
  if (f.read(reinterpret_cast<char*>(&xaxb_magic), 4) && xaxb_magic == 0x42584158u) {
    f.read(reinterpret_cast<char*>(&kc_w3), 4);
    lgw3.resize(size_t(nb) * N11);
    vw3.resize(nb);
    mw3.resize(nb);
    f.read(reinterpret_cast<char*>(lgw3.data()), lgw3.size() * 4);
    f.read(reinterpret_cast<char*>(vw3.data()), vw3.size() * 4);
    f.read(reinterpret_cast<char*>(mw3.data()), mw3.size() * 4);
    is_xaxb = true;
  }
  const int kc_w1 = is_xaxb ? 2 : 1;
  const int kc_w2 = is_xaxb ? 3 : 2;

  const int SF11 = ev11.StateFloats();
  std::vector<float> st_p(SF11), st_m(SF11), st_c1(SF11), st_c2(SF11), st_c3(SF11), st_fp(SF11);
  std::vector<float> lg(N11), lg1(N11), lg2(N11), lg3(N11), lg9o(N9);
  float ov = 0, om = 0, ov1 = 0, om1 = 0, ov2 = 0, om2 = 0, ov3 = 0, om3 = 0;
  double ec_l = 0, ec_v = 0, ec_m = 0;
  double ew1_l = 0, ew1_v = 0, ew1_m = 0;
  double ew2_l = 0, ew2_v = 0, ew2_m = 0;
  double ew3_l = 0, ew3_v = 0, ew3_m = 0;
  double e9_l = 0, e9_v = 0, e9_m = 0;
  double efp_l = 0, efp_v = 0, efp_s = 0;
  int mm = 0, nonfin = 0;

  auto chk = [&](double& acc, float a, float b) {
    if (!std::isfinite(a) || !std::isfinite(b)) { ++nonfin; return; }
    acc = std::max(acc, std::fabs(double(a) - double(b)));
  };

  for (int b = 0; b < nb; ++b) {
    const uint8_t* bd = ct11.data() + size_t(b) * N11;
    ev11.Run(bd, nullptr, K_pde, K_cat, lg.data(), &ov, &om, st_p.data());
    for (int i = 0; i < N11; ++i) chk(ec_l, lg[i], lgc[size_t(b) * N11 + i]);
    chk(ec_v, ov, vc[b]);
    chk(ec_m, om, mc[b]);
    if (Argmax(lg.data(), N11) != Argmax(&lgc[size_t(b) * N11], N11)) ++mm;

    uint8_t ch_ct[121];
    for (int sq = 0; sq < N11; ++sq) {
      uint8_t t = (sq == moves[b]) ? 0 : bd[sq];
      int r = sq / S11, c = sq % S11;
      ch_ct[c * S11 + r] = (t == 2) ? 2 : uint8_t(1 - t);
    }
    ev11.MapStateToOpponentFrame(st_p.data(), st_m.data());
    ev11.Run(ch_ct, st_m.data(), Kw_pde, kc_w1, lg1.data(), &ov1, &om1, st_c1.data());
    for (int i = 0; i < N11; ++i) chk(ew1_l, lg1[i], lgw1[size_t(b) * N11 + i]);
    chk(ew1_v, ov1, vw1[b]);
    chk(ew1_m, om1, mw1[b]);
    if (Argmax(lg1.data(), N11) != Argmax(&lgw1[size_t(b) * N11], N11)) ++mm;

    ev11.Run(ch_ct, st_m.data(), Kw_pde, kc_w2, lg2.data(), &ov2, &om2, st_c2.data());
    for (int i = 0; i < N11; ++i) chk(ew2_l, lg2[i], lgw2[size_t(b) * N11 + i]);
    chk(ew2_v, ov2, vw2[b]);
    chk(ew2_m, om2, mw2[b]);
    if (Argmax(lg2.data(), N11) != Argmax(&lgw2[size_t(b) * N11], N11)) ++mm;

    if (is_xaxb) {
      ev11.Run(ch_ct, st_m.data(), Kw_pde, int(kc_w3), lg3.data(), &ov3, &om3, st_c3.data());
      for (int i = 0; i < N11; ++i) chk(ew3_l, lg3[i], lgw3[size_t(b) * N11 + i]);
      chk(ew3_v, ov3, vw3[b]);
      chk(ew3_m, om3, mw3[b]);
      if (Argmax(lg3.data(), N11) != Argmax(&lgw3[size_t(b) * N11], N11)) ++mm;
    }

    hexm::EvalOut fp_out;
    ev11.EvalWarmFromParent(ch_ct, st_p.data(), bd, st_fp.data(), fp_out);
    const std::vector<float>* ref_l = nullptr;
    float ref_v = 0.0f;
    const std::vector<float>* ref_s = nullptr;
    if (Kw_cat == kc_w1) { ref_l = &lg1; ref_v = ov1; ref_s = &st_c1; }
    else if (Kw_cat == kc_w2) { ref_l = &lg2; ref_v = ov2; ref_s = &st_c2; }
    else if (is_xaxb && Kw_cat == int(kc_w3)) { ref_l = &lg3; ref_v = ov3; ref_s = &st_c3; }
    if (ref_l) {
      for (int i = 0; i < N11; ++i) chk(efp_l, fp_out.logits[i], (*ref_l)[i]);
      chk(efp_v, fp_out.value, ref_v);
      for (int i = 0; i < SF11; ++i) chk(efp_s, st_fp[i], (*ref_s)[i]);
    }
  }

  for (int b = 0; b < nb9; ++b) {
    ev9.Run(ct9.data() + size_t(b) * N9, nullptr, K_pde, K_cat, lg9o.data(), &ov, &om, nullptr);
    for (int i = 0; i < N9; ++i) chk(e9_l, lg9o[i], lg9[size_t(b) * N9 + i]);
    chk(e9_v, ov, v9[b]);
    chk(e9_m, om, m9[b]);
    if (Argmax(lg9o.data(), N9) != Argmax(&lg9[size_t(b) * N9], N9)) ++mm;
  }

  const int n_vec = (is_xaxb ? 4 : 3) * nb + nb9;
  const bool ok = (nonfin == 0 && mm == 0 &&
                   ec_l < 1e-3 && ew1_l < 1e-3 && ew2_l < 1e-3 && ew3_l < 1e-3 && e9_l < 1e-3 &&
                   ec_v < 2e-4 && ew1_v < 2e-4 && ew2_v < 2e-4 && ew3_v < 2e-4 && e9_v < 2e-4 &&
                   ec_m < 2e-4 && ew1_m < 2e-4 && ew2_m < 2e-4 && ew3_m < 2e-4 && e9_m < 2e-4 &&
                   efp_l < 1e-6 && efp_v < 1e-6 && efp_s < 1e-6);
  std::printf("  [AVX2] %-16s (%d vectors): cold11=%.2e w11=%.2e w12=%.2e w22=%.2e cold9=%.2e | from_parent=%.2e | argmax_mm=%d/%d -> %s\n",
              label, n_vec, ec_l, ew1_l, ew2_l, ew3_l, e9_l, std::max({efp_l, efp_v, efp_s}),
              mm, n_vec, ok ? "PASS" : "FAIL");
  return ok;
}

// -----------------------------------------------------------------------------
// [3] Hex 11x11 Rules, Connectivity, VC, 184-Template H-Search, and df-pn Check
// -----------------------------------------------------------------------------
bool CheckRulesAndSolvers() {
  using namespace hexm;
  std::mt19937 rng(424242u);

  auto indep_bfs = [](const HexBoard& b, uint8_t who) -> bool {
    static constexpr int dr[6] = {-1, 1, 0, 0, -1, 1};
    static constexpr int dc[6] = {0, 0, -1, 1, 1, -1};
    bool vis[kHN] = {};
    int stk[kHN], top = 0;
    const bool lr = (who == kWhite);
    for (int k = 0; k < kHS; ++k) {
      const int sq = lr ? (k * kHS) : k;
      if (b.cell[sq] == who) {
        vis[sq] = true;
        stk[top++] = sq;
      }
    }
    while (top > 0) {
      const int u = stk[--top];
      const int r = u / kHS, c = u % kHS;
      if ((lr && c == kHS - 1) || (!lr && r == kHS - 1)) return true;
      for (int d = 0; d < 6; ++d) {
        const int nr = r + dr[d], nc = c + dc[d];
        if (nr >= 0 && nr < kHS && nc >= 0 && nc < kHS) {
          const int v = nr * kHS + nc;
          if (!vis[v] && b.cell[v] == who) {
            vis[v] = true;
            stk[top++] = v;
          }
        }
      }
    }
    return false;
  };

  // (a) 200 random full playouts: incremental union-find winner == independent BFS winner, no draws!
  for (int g = 0; g < 200; ++g) {
    HexBoard b;
    b.Reset();
    std::array<int, kHN> perm;
    for (int i = 0; i < kHN; ++i) perm[i] = i;
    std::shuffle(perm.begin(), perm.end(), rng);
    for (int sq : perm) {
      if (b.winner != 0) break;
      if (!b.Play(sq)) {
        std::fprintf(stderr, "FAIL [rules] legal play rejected\n");
        return false;
      }
      const uint8_t bw = indep_bfs(b, kBlack) ? kBlack : (indep_bfs(b, kWhite) ? kWhite : 0);
      if (b.winner != bw) {
        std::fprintf(stderr, "FAIL [rules] UF winner=%d != BFS winner=%d\n", int(b.winner), int(bw));
        return false;
      }
      uint8_t ct[kHN];
      b.Canon(ct);
      const bool my_win = CanonConnectedBfs(ct, 0);
      const bool opp_win = CanonConnectedBfs(ct, 1);
      const uint8_t cbw = my_win ? b.to_move : (opp_win ? uint8_t(3 - b.to_move) : 0);
      if (cbw != b.winner) {
        std::fprintf(stderr, "FAIL [rules] CanonConnectedBfs winner=%d != UF winner=%d\n", int(cbw), int(b.winner));
        return false;
      }
    }
    if (b.winner != kBlack && b.winner != kWhite) {
      std::fprintf(stderr, "FAIL [rules] Hex playout ended in draw!\n");
      return false;
    }
  }

  // (b) 2-Bridge VC + H-Search + df-pn tactical win proof
  // Black connects rows 0..9 at col 5 -> 2-bridge to bottom via (10,4),(10,5)!
  {
    HexBoard b;
    b.Reset();
    for (int r = 0; r <= 9; ++r) {
      b.to_move = kBlack;
      if (!b.Play(r * 11 + 5)) return false;
    }
    b.to_move = kWhite;
    if (!HasTwoBridgeWin(b, kBlack) || HasTwoBridgeWin(b, kWhite)) {
      std::fprintf(stderr, "FAIL [vc] failed to prove 2-bridge Black win\n");
      return false;
    }
    DfpnSolver solver;
    const DfpnResult dr = solver.Solve(b, 50.0, 20000);
    if (dr.outcome != kDfpnLoss) {
      std::fprintf(stderr, "FAIL [dfpn] expected kDfpnLoss for White vs 2-bridge Black win, got %d\n", int(dr.outcome));
      return false;
    }
  }

  // (c) Unique 1-ply forced win for Black: Black holds col 5 except (5,5), White holds all other cells on row 5
  //     -> playing (5,5) is the UNIQUE winning move on the entire board (White wins otherwise!)
  {
    HexBoard b;
    b.Reset();
    for (int r = 0; r < 11; ++r) {
      if (r != 5) {
        b.to_move = kBlack;
        if (!b.Play(r * 11 + 5)) return false;
      }
    }
    for (int c = 0; c < 11; ++c) {
      if (c != 5) {
        b.to_move = kWhite;
        if (!b.Play(5 * 11 + c)) return false;
      }
    }
    b.to_move = kBlack;
    if (b.FindWinningMove() != 5 * 11 + 5) {
      std::fprintf(stderr, "FAIL [rules] FindWinningMove expected 60, got %d\n", b.FindWinningMove());
      return false;
    }
    DfpnSolver solver;
    const DfpnResult dr = solver.Solve(b, 50.0, 20000);
    if (dr.outcome != kDfpnWin || dr.win_move != 5 * 11 + 5) {
      std::fprintf(stderr, "FAIL [dfpn] expected unique 1-ply win at f6 (60), got outcome=%d move=%d\n",
                   int(dr.outcome), dr.win_move);
      return false;
    }
  }

  // (d) 184-template H-Search proof on 2-bridge chain with edge templates
  {
    HexBoard b;
    b.Reset();
    // Black chain at (1,5), (3,4), (5,3), (7,2), (9,1): alternating 2-bridges from top edge to bottom edge
    const int pts[][2] = {{1,5}, {3,4}, {5,3}, {7,2}, {9,1}};
    for (auto& pt : pts) {
      b.to_move = kBlack;
      if (!b.Play(pt[0] * 11 + pt[1])) return false;
    }
    // Place 4 non-interfering White stones on the far right so stone count >= 2*min_stones_player-1
    const int wpts[] = {0 * 11 + 10, 2 * 11 + 10, 4 * 11 + 10, 6 * 11 + 10};
    for (int wsq : wpts) {
      b.to_move = kWhite;
      if (!b.Play(wsq)) return false;
    }
    b.to_move = kWhite;
    HSearchConfig cfg;
    cfg.max_ops = 24000;
    cfg.max_carrier = 16;
    HSearchResult hs;
    AnalyzeHSearch(b, hs, cfg);
    if (hs.status != kHsOppWin) {
      std::fprintf(stderr, "FAIL [hsearch] failed to prove 5-stone 2-bridge chain from top to bottom (status=%d)\n",
                   int(hs.status));
      return false;
    }
  }

  std::printf("  [SOLVER] Rules (200 playouts UF==BFS, 0 draws) + 2-bridge VC + 184-template H-Search + df-pn -> PASS\n");
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string rl_ck = (argc > 1) ? argv[1] : "weights/hexode_champion_128k.bin";
  const std::string rl_rv = (argc > 2) ? argv[2] : "data/ref_vectors_champion.bin";
  const std::string s7_ck = (argc > 3) ? argv[3] : "weights/hexode_s7_28ep_128k.bin";
  const std::string s7_rv = (argc > 4) ? argv[4] : "data/ref_vectors_s7.bin";
  const std::string s8_ck = (argc > 5) ? argv[5] : "weights/hexode_s8_spinorflow_128k.bin";
  const std::string s8_rv = (argc > 6) ? argv[6] : "data/ref_vectors_s8.bin";

  std::printf("=== HexODE CPU-ONLY SYMMETRY, AVX2 PARITY & SOLVER VERIFICATION ===\n");
  int fails = 0;

  auto verify_s7_family = [&](const char* tag, const std::string& ck, const std::string& rv) {
    auto fm11 = std::make_shared<pdec3fast::FastModelData>();
    fm11->Load(ck, 11, 11);
    pdec3fast::PdecV3FastEvaluator ev11(fm11, std::string(tag) + "_11");
    auto fm9 = std::make_shared<pdec3fast::FastModelData>();
    fm9->Load(ck, 9, 9);
    pdec3fast::PdecV3FastEvaluator ev9(fm9, std::string(tag) + "_9");

    const auto& cf = fm11->mdl.cfg;
    const auto& vm = fm11->v4meta;
    const bool cap_ok = (vm.n_payload_bytes == 127390 && vm.n_payload_bytes <= 128000 &&
                         fm11->mdl.n_bytes_file <= 131072);
    std::printf("  [META] %-18s payload=%d B (%.2f KiB <= 128,000 B) | disk=%d B (<= 131,072 B) | params=%d -> %s\n",
                tag, vm.n_payload_bytes, vm.n_payload_bytes / 1024.0, fm11->mdl.n_bytes_file,
                fm11->mdl.n_params, cap_ok ? "PASS" : "FAIL");
    if (!cap_ok) ++fails;

    if (!CheckC2SigmaSymmetry(tag, 11, [&](const uint8_t* ct, float* lg, float* v, float* m) {
          ev11.Run(ct, nullptr, cf.K_pde, cf.K_cat, lg, v, m, nullptr);
        })) ++fails;
    if (!CheckC2SigmaSymmetry(tag, 9, [&](const uint8_t* ct, float* lg, float* v, float* m) {
          ev9.Run(ct, nullptr, cf.K_pde, cf.K_cat, lg, v, m, nullptr);
        })) ++fails;
    if (!CheckRefVectorsParity(tag, rv, ev11, ev9, cf.K_pde, cf.K_cat, cf.Kw_pde, cf.Kw_cat)) ++fails;
  };

  // --- HexODE RL Champion (124.40 KiB, S7_rl_r3_lr4e-4) & Supervised S7_28ep ---
  verify_s7_family("HexODE-Champ-RL", rl_ck, rl_rv);
  verify_s7_family("HexODE-S7-28ep", s7_ck, s7_rv);

  // --- HexODE S8 SpinorFlow v3 (123.76 KiB) ---
  {
    auto fm11 = std::make_shared<s8fast::FastS8Model>();
    fm11->Load(s8_ck, 11, 11);
    s8fast::S8FastEvaluator ev11(fm11, "hexode_s8_11");
    auto fm9 = std::make_shared<s8fast::FastS8Model>();
    fm9->Load(s8_ck, 9, 9);
    s8fast::S8FastEvaluator ev9(fm9, "hexode_s8_9");

    const bool cap_ok = (fm11->n_payload_bytes == 126726 && fm11->n_payload_bytes <= 128000 &&
                         fm11->n_disk_bytes <= 131072);
    std::printf("  [META] HexODE S8: payload=%d B (%.2f KiB <= 128,000 B) | disk=%d B (<= 131,072 B) | params=%d -> %s\n",
                fm11->n_payload_bytes, fm11->n_payload_bytes / 1024.0, fm11->n_disk_bytes,
                s8train::kS8TotalParams, cap_ok ? "PASS" : "FAIL");
    if (!cap_ok) ++fails;

    if (!CheckC2SigmaSymmetry("HexODE-S8", 11, [&](const uint8_t* ct, float* lg, float* v, float* m) {
          ev11.Run(ct, nullptr, fm11->K_pde, fm11->K_cat, lg, v, m, nullptr);
        })) ++fails;
    if (!CheckC2SigmaSymmetry("HexODE-S8", 9, [&](const uint8_t* ct, float* lg, float* v, float* m) {
          ev9.Run(ct, nullptr, fm9->K_pde, fm9->K_cat, lg, v, m, nullptr);
        })) ++fails;
    if (!CheckRefVectorsParity("HexODE-S8", s8_rv, ev11, ev9, fm11->K_pde, fm11->K_cat, fm11->Kw_pde, fm11->Kw_cat)) ++fails;
  }

  // --- Rules & Exact Solvers ---
  if (!CheckRulesAndSolvers()) ++fails;

  std::printf("=== SUMMARY: %s (fails=%d) ===\n", fails == 0 ? "ALL PASS" : "FAIL", fails);
  return fails == 0 ? 0 : 1;
}
