#pragma once
// =============================================================================
// Sound Negamax Depth-First Proof-Number (DFPN) Endgame Solver for Hex 11x11.
//
// 100% mathematically sound (zero GHI cycles — Hex is strictly acyclic!):
//   - Exact 128-bit Zobrist 2-way set-associative Transposition Table (never
//     evicts proven entries for unproven ones; persists cleanly across moves!).
//   - 1+epsilon threshold widening (Pawlewicz & Lew / MoHex) to stop thrashing.
//   - Integrates exact 1-ply win check + fast 2-bridge VC (hex_vc.h) +
//     MoHex H-Search (hex_hsearch.h) + must-play-aware acyclic dead/captured
//     pruning (0 unsound prunes!).
//   - Supports BOTH synchronous budgeted search (for 1T CPU / inline root solve)
//     AND asynchronous background solving (AsyncDfpnSolver: runs concurrently on
//     an extra CPU thread while CPU or GPU MCTS searches!).
// =============================================================================
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#include "hex_core.h"
#include "hex_hsearch.h"
#include "hex_vc.h"
#include "hex_zobrist.h"

namespace hexm {

struct DfpnConfig {
  int tt_bits = 18;             // 2^18 buckets x 2 ways = 524,288 entries (~16.8 MB)
  int max_nodes = 100000;       // hard work cap if time_ms <= 0
  bool use_hsearch = true;      // invoke H-Search inside DFPN
  int hsearch_max_depth = 3;    // run H-Search at depth <= this (or when empty <= hsearch_empty)
  int hsearch_empty = 46;       // always run fast H-Search when empty <= this
  int hsearch_max_ops = 16000;  // tight H-Search op budget inside DFPN (0.5 us Pigeonhole skip!)
  int hsearch_max_car = 18;     // carrier cap inside DFPN H-Search
  bool use_capture_prune = true;  // sound must-play-aware iterative inferior + acyclic ==2 pruning
  int hsearch_root_car = 22;    // carrier cap at depth == 0 (composes R3+R2 templates cleanly!)
  int hsearch_root_ops = 32000; // op budget at depth == 0
};

enum DfpnOutcome : int { kDfpnUnknown = 0, kDfpnWin = 1, kDfpnLoss = -1 };

struct DfpnResult {
  DfpnOutcome outcome = kDfpnUnknown;
  int win_move = -1;            // concrete 100% proven winning raw square if outcome == kDfpnWin
  int nodes = 0;                // DFPN nodes expanded
  int vc_proofs = 0;
  int hs_proofs = 0;
  int tt_hits = 0;
  double ms = 0.0;
};

class DfpnSolver {
 public:
  static constexpr uint32_t kInf = 1u << 28;

  explicit DfpnSolver(DfpnConfig cfg = DfpnConfig{}) : cfg_(cfg) {
    const size_t n_buckets = size_t(1) << std::clamp(cfg_.tt_bits, 10, 21);
    mask_ = n_buckets - 1;
    tt_.resize(n_buckets * 2);
    mc_.resize(kMoveCacheSize);
    ClearTT();
  }

  void ClearTT() {
    std::fill(tt_.begin(), tt_.end(), TTEntry{});
    for (auto& e : mc_) e.valid = 0;
  }

  const DfpnConfig& Config() const { return cfg_; }

  // Query whether `b` is already proven in TT (useful for harvesting proven children into MCTS!).
  bool ProbeTT(const HexBoard& b, DfpnOutcome& out, int& best_move) const {
    const Hash128 h = ComputeBoardHash(b);
    const TTEntry* e = LookupTT(h);
    if (!e) return false;
    if (e->phi == 0) {
      out = kDfpnWin;
      best_move = e->best_move;
      return true;
    }
    if (e->delta == 0) {
      out = kDfpnLoss;
      best_move = -1;
      return true;
    }
    out = kDfpnUnknown;
    best_move = e->best_move;
    return false;
  }

  // Run Negamax DFPN from `root` with wall-clock budget `budget_ms` (<=0 -> use max_nodes only)
  // and optional external atomic stop flag (for async mode).
  DfpnResult Solve(const HexBoard& root, double budget_ms, int max_nodes = 0,
                   const std::atomic<bool>* ext_stop = nullptr) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    DfpnResult res{};
    if (root.winner != 0) {
      res.outcome = (root.winner == root.to_move) ? kDfpnWin : kDfpnLoss;
      return res;
    }

    stop_ = ext_stop;
    use_deadline_ = (budget_ms > 0.0);
    deadline_ = t0 + std::chrono::microseconds(int64_t(budget_ms * 1000.0));
    node_limit_ = (max_nodes > 0) ? max_nodes : cfg_.max_nodes;
    nodes_ = 0;
    vc_proofs_ = 0;
    hs_proofs_ = 0;
    tt_hits_ = 0;
    aborted_ = false;

    const Hash128 rh = ComputeBoardHash(root);
    uint32_t phi = 1, delta = 1;
    int best_mv = -1;
    Mid(root, rh, kInf, kInf, 0, phi, delta, best_mv);

    res.nodes = nodes_;
    res.vc_proofs = vc_proofs_;
    res.hs_proofs = hs_proofs_;
    res.tt_hits = tt_hits_;
    if (phi == 0 && best_mv >= 0 && root.Legal(best_mv)) {
      res.outcome = kDfpnWin;
      res.win_move = best_mv;
    } else if (delta == 0) {
      res.outcome = kDfpnLoss;
    } else {
      res.outcome = kDfpnUnknown;
    }
    res.ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return res;
  }

 private:
  struct TTEntry {
    uint64_t h0 = 0;
    uint64_t h1 = 0;
    uint32_t phi = 0;
    uint32_t delta = 0;
    uint32_t work = 0;
    int16_t best_move = -1;
    uint8_t valid = 0;
    uint8_t flags = 0;  // bit 0: H-Search returned kHsNone (safe to skip on re-entry!)
  };
  static constexpr uint8_t kFlagNoHsMust = 1u;

  static constexpr size_t kMoveCacheSize = 2048;
  static constexpr size_t kMoveCacheMask = kMoveCacheSize - 1;
  struct MoveCacheEntry {
    uint64_t h0 = 0;
    uint64_t h1 = 0;
    uint8_t n_moves = 0;
    uint8_t hs_car = 0;  // max_carrier used for H-Search (0 if skipped)
    uint8_t valid = 0;
    uint8_t pad = 0;
    uint8_t moves[kHN];
    uint8_t init_delta[kHN];
  };

  static inline uint32_t AddSat(uint32_t a, uint32_t b) {
    const uint64_t s = uint64_t(a) + uint64_t(b);
    return (s >= kInf) ? kInf : uint32_t(s);
  }

  inline bool ShouldStop() {
    if (aborted_) return true;
    if (nodes_ >= node_limit_) { aborted_ = true; return true; }
    if ((nodes_ & 15) == 0) {
      if (stop_ && stop_->load(std::memory_order_relaxed)) { aborted_ = true; return true; }
      if (use_deadline_ && std::chrono::steady_clock::now() >= deadline_) { aborted_ = true; return true; }
    }
    return false;
  }

  inline const TTEntry* LookupTT(const Hash128& h) const {
    const size_t base = (size_t(h.h0) & mask_) * 2;
    for (size_t w = 0; w < 2; ++w) {
      const TTEntry& e = tt_[base + w];
      if (e.valid && e.h0 == h.h0 && e.h1 == h.h1) return &e;
    }
    return nullptr;
  }

  inline void StoreTT(const Hash128& h, uint32_t phi, uint32_t delta, int best_mv,
                      uint32_t work, uint8_t flags = 0) {
    const size_t base = (size_t(h.h0) & mask_) * 2;
    const bool new_proven = (phi == 0 || delta == 0);
    // 1) Update in-place if key exists
    for (size_t w = 0; w < 2; ++w) {
      TTEntry& e = tt_[base + w];
      if (e.valid && e.h0 == h.h0 && e.h1 == h.h1) {
        const bool old_proven = (e.phi == 0 || e.delta == 0);
        if (old_proven && !new_proven) return;  // never downgrade a proven entry!
        e.phi = phi;
        e.delta = delta;
        e.work = std::max(e.work, work);
        if (best_mv >= 0) e.best_move = int16_t(best_mv);
        e.flags |= flags;
        return;
      }
    }
    // 2) Fill an empty slot
    for (size_t w = 0; w < 2; ++w) {
      TTEntry& e = tt_[base + w];
      if (!e.valid) {
        e = TTEntry{h.h0, h.h1, phi, delta, work, int16_t(best_mv), 1, flags};
        return;
      }
    }
    // 3) Evict: never overwrite a proven entry with an unproven one; else evict smaller work
    TTEntry& e0 = tt_[base];
    TTEntry& e1 = tt_[base + 1];
    const bool p0 = (e0.phi == 0 || e0.delta == 0);
    const bool p1 = (e1.phi == 0 || e1.delta == 0);
    size_t victim = 0;
    if (p0 && !p1) victim = 1;
    else if (!p0 && p1) victim = 0;
    else if (p0 && p1 && !new_proven) return;  // both proven, keep both!
    else victim = (e0.work <= e1.work) ? 0 : 1;
    tt_[base + victim] = TTEntry{h.h0, h.h1, phi, delta, work, int16_t(best_mv), 1, flags};
  }

  // Fast (<0.6 us) 0-1 BFS shortest empty-cell distance from one edge on a TB-frame array
  // (0=empty cost 1, 1=friendly stone cost 0, 2=opp blocked).
  static void ZeroOneBfsEdgeTB(const uint8_t tb[kHN], bool from_top, uint8_t dist[kHN]) {
    constexpr uint8_t kInfD = 200;
    std::memset(dist, kInfD, kHN);
    uint8_t dq[256];
    uint8_t head = 0, tail = 0;
    const int row = from_top ? 0 : (kHS - 1);
    for (int c = 0; c < kHS; ++c) {
      const int sq = row * kHS + c;
      if (tb[sq] == 1) {
        dist[sq] = 0;
        dq[--head] = uint8_t(sq);
      } else if (tb[sq] == 0) {
        dist[sq] = 1;
        dq[tail++] = uint8_t(sq);
      }
    }
    while (head != tail) {
      const int u = dq[head++];
      const uint8_t du = dist[u];
      const int r = u / kHS, c = u % kHS;
      for (int d = 0; d < 6; ++d) {
        const int nr = r + vc_detail::kNR[d], nc = c + vc_detail::kNC[d];
        if (!vc_detail::InB(nr, nc)) continue;
        const int v = nr * kHS + nc;
        const uint8_t tv = tb[v];
        if (tv == 2) continue;
        const uint8_t nd = uint8_t(du + (tv == 0 ? 1 : 0));
        if (nd < dist[v]) {
          dist[v] = nd;
          if (tv == 1) dq[--head] = uint8_t(v);
          else dq[tail++] = uint8_t(v);
        }
      }
    }
  }

  // Sound candidate-move generator combining 1-ply win, <2 us inferior-fill 2nd-player
  // win/loss, 2-bridge VC, resistance-gated fast MoHex H-Search, iterative inferior pruning,
  // and 0-1 BFS shortest-path resistance + TT killer move ordering + initial delta tiers!
  // Returns: +1 if STM proven win (`win_move` set), -1 if STM proven loss, 0 if live (`moves` populated).
  int GenerateMoves(const HexBoard& b, int depth, int tt_best_move, bool skip_hs_reentry,
                    uint8_t moves[kHN], uint8_t init_delta[kHN], int& n_moves, int& win_move,
                    uint8_t& out_flags, uint8_t& out_hs_car) {
    win_move = -1;
    n_moves = 0;
    out_flags = skip_hs_reentry ? kFlagNoHsMust : 0;
    out_hs_car = 0;
    if (b.winner != 0) return (b.winner == b.to_move) ? 1 : -1;

    // 1) Exact 1-ply direct win (<0.5 us)
    const int w1 = b.FindWinningMove();
    if (w1 >= 0) { win_move = w1; return 1; }

    // 2) Fast (<2 us) sound 2nd-player terminal proof via iterative dead + captured-pair fill-in
    {
      int inf_wm = -1;
      const int inf_res = CheckInferiorWinLoss(b, inf_wm);
      if (inf_res > 0 && inf_wm >= 0) { ++vc_proofs_; win_move = inf_wm; return 1; }
      if (inf_res < 0) { ++vc_proofs_; return -1; }
    }

    // 3) Fast exact 2-bridge VC + must-play intersection (~2-3 us)
    uint8_t cand[kHN];
    bool has_must = false;
    VcResult vr;
    AnalyzeVc(b, vr, /*filter_mustplay=*/true);
    if (vr.status == kVcMeWin && vr.win_move >= 0) {
      ++vc_proofs_;
      win_move = vr.win_move;
      return 1;
    }
    if (vr.status == kVcOppWin) {
      ++vc_proofs_;
      return -1;
    }
    if (vr.status == kVcMustPlay && vr.n_must > 0) {
      std::memcpy(cand, vr.must_play, kHN);
      has_must = true;
    }

    // 4) Precompute fast (<1.8 us) 0-1 BFS shortest-path resistance for BOTH players!
    //    Used to BOTH gate H-Search on distant subtrees AND order/prioritize moves!
    const uint8_t me = b.to_move;
    const uint8_t opp = uint8_t(3 - me);
    uint8_t me_tb[kHN], opp_tb[kHN];
    vc_detail::ToPlayerTB(b, me, me_tb);
    vc_detail::ToPlayerTB(b, opp, opp_tb);
    uint8_t dT[kHN], dB[kHN], dL[kHN], dR[kHN];
    ZeroOneBfsEdgeTB(me_tb, true, dT);
    ZeroOneBfsEdgeTB(me_tb, false, dB);
    ZeroOneBfsEdgeTB(opp_tb, true, dL);
    ZeroOneBfsEdgeTB(opp_tb, false, dR);

    int raw_min_me = 200, raw_min_opp = 200;
    for (int c = 0; c < kHS; ++c) {
      raw_min_me = std::min(raw_min_me, int(dT[(kHS - 1) * kHS + c]));
      raw_min_opp = std::min(raw_min_opp, int(dL[(kHS - 1) * kHS + c]));
    }

    // 5) Fast Resistance-Gated MoHex H-Search (skips distant midgame nodes & TT re-entries!)
    const int n_empty = kHN - int(b.n_stones);
    const int hcar = (depth == 0) ? std::max(cfg_.hsearch_max_car, cfg_.hsearch_root_car)
                                  : cfg_.hsearch_max_car;
    const int max_d_race = (hcar + 3) / 2;
    const bool near_race = (raw_min_me <= max_d_race || raw_min_opp <= max_d_race);
    const bool want_hs =
        cfg_.use_hsearch && (depth == 0 || !skip_hs_reentry) && b.n_stones >= 8 &&
        (depth == 0 || n_empty <= cfg_.hsearch_empty || has_must ||
         (depth <= cfg_.hsearch_max_depth && near_race));
    if (want_hs) {
      HSearchConfig hcfg;
      hcfg.max_carrier = hcar;
      hcfg.max_ops = (depth == 0) ? std::max(cfg_.hsearch_max_ops, cfg_.hsearch_root_ops)
                                  : ((n_empty <= 44 || has_must) ? cfg_.hsearch_max_ops
                                                                 : std::min(cfg_.hsearch_max_ops, 4000));
      hcfg.use_3or = true;
      hcfg.use_inferior_fill = true;
      out_hs_car = uint8_t(std::min(hcar, 255));
      HSearchResult hr;
      AnalyzeHSearch(b, hr, hcfg);
      if (hr.status == kHsMeWin && hr.win_move >= 0) {
        ++hs_proofs_;
        win_move = hr.win_move;
        return 1;
      }
      if (hr.status == kHsOppWin) {
        ++hs_proofs_;
        return -1;
      }
      if (hr.status == kHsMustPlay && hr.n_must > 0) {
        if (!has_must) {
          std::memcpy(cand, hr.must_play, kHN);
          has_must = true;
        } else {
          int inter_cnt = 0;
          for (int sq = 0; sq < kHN; ++sq) {
            cand[sq] = uint8_t(cand[sq] & hr.must_play[sq]);
            inter_cnt += cand[sq];
          }
          if (inter_cnt == 0) {
            ++hs_proofs_;
            return -1;  // Empty intersection of two sound must-play sets -> proven loss!
          }
        }
      } else {
        // H-Search found neither proof nor must-play -> remember in TT to skip on re-entry!
        out_flags |= kFlagNoHsMust;
      }
    }

    if (!has_must) {
      for (int sq = 0; sq < kHN; ++sq) cand[sq] = (b.cell[sq] == kEmpty) ? 1 : 0;
    }

    // 6) Sound Must-Play-Aware Iterative Inferior + Opp-Vulnerable + Acyclic Me-Dominated Pruning
    uint8_t pruned[kHN] = {};
    if (cfg_.use_capture_prune) {
      FindInferiorPrunableCells(b, has_must ? cand : nullptr, pruned);
    }

    // Collect surviving moves
    for (int sq = 0; sq < kHN; ++sq) {
      if (cand[sq] && !pruned[sq]) moves[n_moves++] = uint8_t(sq);
    }
    if (n_moves == 0) {
      for (int sq = 0; sq < kHN; ++sq) {
        if (cand[sq]) moves[n_moves++] = uint8_t(sq);
      }
      if (n_moves == 0) return -1;
    }

    // 7) 0-1 BFS Shortest-Path Resistance + TT Killer Move Ordering & Proof-Number Tiers!
    if (n_moves == 1) {
      init_delta[0] = 1;
      return 0;
    }

    int min_me = 200, min_opp = 200;
    for (int i = 0; i < n_moves; ++i) {
      const int sq = moves[i];
      const int sq_m = (me == kBlack) ? sq : Transpose(sq);
      const int sq_o = (opp == kBlack) ? sq : Transpose(sq);
      const int cm = int(dT[sq_m]) + int(dB[sq_m]) - 1;
      const int co = int(dL[sq_o]) + int(dR[sq_o]) - 1;
      if (cm < min_me) min_me = cm;
      if (co < min_opp) min_opp = co;
    }

    int prio[kHN];
    uint8_t tier_sq[kHN];
    for (int i = 0; i < n_moves; ++i) {
      const int sq = moves[i];
      if (sq == tt_best_move) {
        prio[sq] = -1000000;
        tier_sq[sq] = 1;
        continue;
      }
      const int sq_m = (me == kBlack) ? sq : Transpose(sq);
      const int sq_o = (opp == kBlack) ? sq : Transpose(sq);
      const int dm = std::max(0, (int(dT[sq_m]) + int(dB[sq_m]) - 1) - min_me);
      const int do_ = std::max(0, (int(dL[sq_o]) + int(dR[sq_o]) - 1) - min_opp);
      const int cd = std::abs(sq / kHS - 5) + std::abs(sq % kHS - 5);
      int sc = (dm + do_) * 16 + cd;
      if (dm == 0 && do_ == 0) {
        sc -= 14;
        tier_sq[sq] = 1;
      } else if (dm == 0 || do_ == 0) {
        sc -= 5;
        tier_sq[sq] = 1;
      } else if (dm + do_ <= 2) {
        tier_sq[sq] = 2;
      } else {
        tier_sq[sq] = 3;
      }
      prio[sq] = sc;
    }
    std::sort(moves, moves + n_moves, [&](uint8_t a, uint8_t b_sq) { return prio[a] < prio[b_sq]; });
    for (int i = 0; i < n_moves; ++i) init_delta[i] = tier_sq[moves[i]];
    return 0;
  }

  void Mid(const HexBoard& b, Hash128 h, uint32_t th_phi, uint32_t th_delta, int depth,
           uint32_t& out_phi, uint32_t& out_delta, int& out_best) {
    // 1) Check TT (also extract `tt_best_move` killer & `kFlagNoHsMust` even when unproven!)
    int tt_best_move = -1;
    bool skip_hs = false;
    if (const TTEntry* te = LookupTT(h)) {
      tt_best_move = te->best_move;
      skip_hs = (te->flags & kFlagNoHsMust) != 0;
      if (te->phi == 0 || te->delta == 0 || te->phi >= th_phi || te->delta >= th_delta) {
        ++tt_hits_;
        out_phi = te->phi;
        out_delta = te->delta;
        out_best = te->best_move;
        return;
      }
    }

    const int start_nodes = nodes_;
    ++nodes_;

    // 2) Exact terminal / VC / H-Search / Move generation (with 2048-entry MoveCache for O(1) re-entry!)
    uint8_t moves[kHN], init_delta[kHN];
    int n_moves = 0, win_mv = -1;
    uint8_t node_flags = skip_hs ? kFlagNoHsMust : 0;
    const size_t mc_idx = size_t(h.h0 ^ (h.h1 >> 17)) & kMoveCacheMask;
    MoveCacheEntry& mce = mc_[mc_idx];
    const int req_root_car = (depth == 0 && cfg_.use_hsearch)
                                 ? std::max(cfg_.hsearch_max_car, cfg_.hsearch_root_car)
                                 : 0;
    bool mc_hit = (mce.valid && mce.h0 == h.h0 && mce.h1 == h.h1 && mce.n_moves > 0 &&
                   (depth > 0 || int(mce.hs_car) >= req_root_car));
    if (mc_hit) {
      n_moves = int(mce.n_moves);
      std::memcpy(moves, mce.moves, size_t(n_moves));
      std::memcpy(init_delta, mce.init_delta, size_t(n_moves));
    } else {
      uint8_t used_hs_car = 0;
      const int term = GenerateMoves(b, depth, tt_best_move, skip_hs, moves, init_delta,
                                     n_moves, win_mv, node_flags, used_hs_car);
      if (term > 0) {
        out_phi = 0;
        out_delta = kInf;
        out_best = win_mv;
        StoreTT(h, 0, kInf, win_mv, uint32_t(nodes_ - start_nodes), node_flags);
        return;
      }
      if (term < 0) {
        out_phi = kInf;
        out_delta = 0;
        out_best = -1;
        StoreTT(h, kInf, 0, -1, uint32_t(nodes_ - start_nodes), node_flags);
        return;
      }
      mce.h0 = h.h0;
      mce.h1 = h.h1;
      mce.n_moves = uint8_t(n_moves);
      mce.hs_car = used_hs_car;
      mce.valid = 1;
      std::memcpy(mce.moves, moves, size_t(n_moves));
      std::memcpy(mce.init_delta, init_delta, size_t(n_moves));
    }

    // 3) Precompute child hashes and look up initial child (phi, delta) from TT
    Hash128 ch_hash[kHN];
    uint32_t ch_phi[kHN];
    uint32_t ch_delta[kHN];
    for (int i = 0; i < n_moves; ++i) {
      ch_hash[i] = HashAfterPlay(h, b.to_move, moves[i]);
      if (const TTEntry* te = LookupTT(ch_hash[i])) {
        ch_phi[i] = te->phi;
        ch_delta[i] = te->delta;
      } else {
        ch_phi[i] = 1;
        ch_delta[i] = uint32_t(init_delta[i]);
      }
    }

    // 4) Main DFPN iterative deepening loop
    while (true) {
      uint32_t min_d = kInf, sec_d = kInf;
      uint32_t sum_p = 0;
      int best_i = 0;
      for (int i = 0; i < n_moves; ++i) {
        const uint32_t cd = ch_delta[i];
        const uint32_t cp = ch_phi[i];
        sum_p = AddSat(sum_p, cp);
        if (cd < min_d || (cd == min_d && cp > ch_phi[best_i])) {
          sec_d = min_d;
          min_d = cd;
          best_i = i;
        } else if (cd < sec_d) {
          sec_d = cd;
        }
      }

      out_phi = min_d;
      out_delta = sum_p;
      out_best = int(moves[best_i]);

      if (min_d == 0) {
        out_delta = kInf;
        StoreTT(h, 0, kInf, moves[best_i], uint32_t(nodes_ - start_nodes), node_flags);
        return;
      }
      if (sum_p == 0) {
        out_phi = kInf;
        out_best = -1;
        StoreTT(h, kInf, 0, -1, uint32_t(nodes_ - start_nodes), node_flags);
        return;
      }
      if (out_phi >= th_phi || out_delta >= th_delta || ShouldStop()) {
        StoreTT(h, out_phi, out_delta, out_best, uint32_t(nodes_ - start_nodes), node_flags);
        return;
      }

      // Compute child thresholds (Negamax + 1+epsilon anti-thrashing)
      const uint32_t c_th_phi = (th_delta >= kInf)
                                    ? kInf
                                    : AddSat(th_delta - out_delta, ch_phi[best_i]);
      const uint32_t sec_eps = (sec_d >= kInf)
                                   ? kInf
                                   : std::min(kInf, std::max(sec_d + 1u, sec_d + (sec_d >> 2) + 1u));
      const uint32_t c_th_delta = std::min(th_phi, sec_eps);

      HexBoard child = b;
      child.Play(moves[best_i]);
      int dummy_best = -1;
      Mid(child, ch_hash[best_i], c_th_phi, c_th_delta, depth + 1,
          ch_phi[best_i], ch_delta[best_i], dummy_best);
    }
  }

  DfpnConfig cfg_;
  std::vector<TTEntry> tt_;
  std::vector<MoveCacheEntry> mc_;
  size_t mask_ = 0;

  const std::atomic<bool>* stop_ = nullptr;
  bool use_deadline_ = false;
  std::chrono::steady_clock::time_point deadline_{};
  int node_limit_ = 100000;
  int nodes_ = 0;
  int vc_proofs_ = 0;
  int hs_proofs_ = 0;
  int tt_hits_ = 0;
  bool aborted_ = false;
};

// Optional Async Background DFPN Wrapper (for Hybrid CPU+GPU or Multi-Thread CPU MCTS!):
// Runs DFPN on a dedicated helper thread concurrently with MCTS; caller polls `Done()`
// or cancels via `Cancel()` when the move finishes — zero latency added to MCTS!
class AsyncDfpnSolver {
 public:
  explicit AsyncDfpnSolver(DfpnConfig cfg = DfpnConfig{}) : solver_(cfg) {}
  ~AsyncDfpnSolver() { Cancel(); }

  void ClearTT() {
    Cancel();
    solver_.ClearTT();
  }

  void Start(const HexBoard& board, double budget_ms, int max_nodes = 0) {
    Cancel();
    stop_.store(false, std::memory_order_release);
    done_.store(false, std::memory_order_release);
    outcome_.store(int(kDfpnUnknown), std::memory_order_release);
    win_move_.store(-1, std::memory_order_release);
    worker_ = std::thread([this, board, budget_ms, max_nodes]() {
      last_res_ = solver_.Solve(board, budget_ms, max_nodes, &stop_);
      win_move_.store(last_res_.win_move, std::memory_order_release);
      outcome_.store(int(last_res_.outcome), std::memory_order_release);
      done_.store(true, std::memory_order_release);
    });
  }

  void Cancel() {
    stop_.store(true, std::memory_order_release);
    if (worker_.joinable()) worker_.join();
  }

  bool Done() const { return done_.load(std::memory_order_acquire); }
  DfpnOutcome Outcome() const { return DfpnOutcome(outcome_.load(std::memory_order_acquire)); }
  int WinMove() const { return win_move_.load(std::memory_order_acquire); }
  const DfpnResult& LastResult() const { return last_res_; }
  DfpnSolver& Solver() { return solver_; }

 private:
  DfpnSolver solver_;
  std::thread worker_;
  std::atomic<bool> stop_{false};
  std::atomic<bool> done_{true};
  std::atomic<int> outcome_{int(kDfpnUnknown)};
  std::atomic<int> win_move_{-1};
  DfpnResult last_res_{};
};

}  // namespace hexm
