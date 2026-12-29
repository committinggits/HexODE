#pragma once
// =============================================================================
// Equal-clock PUCT MCTS for Hex 11x11 with:
//   - PDE warm-start (kWarmNone / kWarmGrand / kWarmParent + periodic refresh)
//   - Zero-copy O(1) free-list PDE state pool + DAG-safe subtree reuse
//   - Exact 2-bridge VC + must-play solver (--vc 0/1)
//   - Tier-1 KataHex-matched MCTS upgrades (all individually flag-gated):
//       * Acyclic-safe CAPTURE_TABLE==1/2 pre-softmax pruning (--capture-prune)
//       * Exact 128-bit Zobrist DAG transposition search + O(1) edge catch-up (--dag)
//       * Persistent cross-move FP32 nnCache (--nn-cache)
//       * Log + utility-stdev dynamic cPUCT (--dyn-cpuct)
//       * Visited-policy-weighted FPU (--katago-fpu)
//       * Value-weighted + noise-pruned backup (--weighted-backup)
//       * LCB root move selection (--lcb)
//   - Tier-2 Asymmetric Exact Hex Solvers (weapons KataHex-b28 LACKS!):
//       * Sound MoHex-style Bit128 H-Search at root + high-visit nodes (--hsearch)
//       * Sound Budgeted / Async Negamax DFPN Endgame Solver (--dfpn / --dfpn-async)
//   - Persistent single-thread & multi-thread virtual-loss parallel search
// =============================================================================
#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "eval_api.h"
#include "hex_core.h"
#include "hex_dfpn.h"
#include "hex_hsearch.h"
#include "hex_vc.h"
#include "hex_zobrist.h"

namespace hexm {

enum WarmMode : int { kWarmNone = 0, kWarmGrand = 1, kWarmParent = 2 };

struct MctsParams {
  // Core PUCT & warm-start parameters (exact backward-compatible defaults)
  float c_puct = 1.5f;
  float fpu_reduction = 0.25f;
  bool exact_win_check = true;
  bool use_vc = false;       // exact 2-bridge VC + must-play solver (--vc 0/1)
  WarmMode warm = kWarmNone;
  int warm_refresh = 0;      // 0 = never; D > 0 = force cold eval every D chained warm hops
  bool reuse_tree = false;   // reuse surviving MCTS subtree/DAG across moves
  float vloss = 1.0f;        // virtual loss for multi-thread PUCT
  int max_nodes = 400000;

  // Tier-1 KataHex-matched MCTS upgrades (all default OFF for 100% backward compatibility)
  bool use_capture_prune = false;     // acyclic-safe CAPTURE_TABLE==1/2 pre-softmax pruning
  bool use_dag = false;               // 128-bit Zobrist DAG transposition search + edge catch-up
  bool use_nn_cache = false;          // persistent cross-move FP32 NN/PDE eval cache
  int nn_cache_bits = 15;             // 2^15 = 32,768 entries (~16.5 MB)
  bool use_dyn_cpuct = false;         // KataHex log + stdev-scaled dynamic cPUCT
  float cpuct_log = 0.45f;            // KataHex setup.cpp default
  float cpuct_base = 500.0f;          // KataHex setup.cpp default
  float cpuct_stdev_scale = 0.40f;    // moderated for small-model Hex values (KataHex=0.85)
  float cpuct_stdev_prior = 0.40f;    // KataHex setup.cpp default
  float cpuct_stdev_prior_wt = 2.0f;  // KataHex setup.cpp default
  bool use_katago_fpu = false;        // KataHex visited-policy-weighted FPU
  float root_fpu_reduction = 0.25f;   // Hex-tuned (KataHex=0.10 over-explores on 26 KiB policy)
  float katago_fpu_reduction = 0.40f; // Hex-tuned (matches tuned PDEC1 v4 fpu=0.40)
  bool use_weighted_backup = false;   // KataHex recomputeNodeStats (valueWeightExp + noise pruning)
  float value_weight_exp = 0.25f;     // KataHex setup.cpp default
  bool use_noise_pruning = true;      // active when use_weighted_backup == true
  bool use_lcb = false;               // KataHex LCB root move selection
  float lcb_stdevs = 5.0f;            // KataHex setup.cpp default
  float lcb_min_visit_prop = 0.15f;   // KataHex setup.cpp default

  // Tier-2 Asymmetric Exact Hex Solvers (weapons KataHex-b28 LACKS!)
  bool use_hsearch = false;           // sound MoHex Bit128 H-Search at root + high-visit nodes
  int hsearch_min_visits = 8;         // trigger internal H-Search when N == this (0 = root only)
  int hsearch_max_ops = 12000;        // op budget for internal H-Search (root uses >=24000)
  int hsearch_max_car = 14;           // max carrier size (root uses >=16; 0.5 us Pigeonhole skip!)
  bool use_dfpn = false;              // exact Negamax DFPN endgame solver
  bool dfpn_async = false;            // run DFPN asynchronously on a helper thread
  int dfpn_max_empty = 68;            // trigger DFPN when empty <= this (or root must-play <= 12)
  float dfpn_budget_frac = 0.08f;     // sync DFPN slice of budget_ms (low overhead, tiered for >44 empty)
  float dfpn_max_ms = 16.0f;          // max sync DFPN ms per move
  int dfpn_max_nodes = 80000;         // DFPN node cap per move

  void EnableTier1() {
    use_capture_prune = true;
    use_dag = true;
    use_nn_cache = true;
    use_dyn_cpuct = true;
    use_katago_fpu = true;
    use_weighted_backup = true;
    use_lcb = true;
  }
  void EnableTier2() {
    use_vc = true;
    use_hsearch = true;
    use_dfpn = true;
  }
  void EnableFull() {
    EnableTier1();
    EnableTier2();
  }
};

struct SearchStats {
  int evals = 0, cold_evals = 0, warm_evals = 0, sims = 0, terminal_hits = 0, vc_proofs = 0;
  int dag_hits = 0, nn_cache_hits = 0, hs_proofs = 0, hs_must = 0, dfpn_solved = 0;
  double ms = 0;
  int best_visits = 0;
  float root_q = 0;
};

class MctsEngine {
 public:
  MctsEngine(std::unique_ptr<IEvaluator> ev, MctsParams p) : p_(p) {
    if (!ev->SupportsWarm()) p_.warm = kWarmNone;
    sf_ = ev->StateFloats();
    if (sf_ > 0) mapped_.resize(size_t(sf_));
    evs_.push_back(std::move(ev));
    InitCachesAndSolvers();
  }

  MctsEngine(std::vector<std::unique_ptr<IEvaluator>> evs, MctsParams p, std::vector<int> cpus = {})
      : evs_(std::move(evs)), p_(p), cpus_(std::move(cpus)) {
    if (evs_.empty()) std::abort();
    if (!evs_[0]->SupportsWarm()) p_.warm = kWarmNone;
    sf_ = evs_[0]->StateFloats();
    if (sf_ > 0) mapped_.resize(size_t(sf_));
    InitCachesAndSolvers();
    if (evs_.size() > 1) StartPool();
  }

  ~MctsEngine() {
    if (async_dfpn_) async_dfpn_->Cancel();
    StopPool();
  }

  MctsEngine(const MctsEngine&) = delete;
  MctsEngine& operator=(const MctsEngine&) = delete;

  const char* Name() const { return evs_[0]->Name(); }
  IEvaluator* Evaluator() { return evs_[0].get(); }
  int NumThreads() const { return int(evs_.size()); }
  const MctsParams& Params() const { return p_; }

  void NewGame() {
    if (async_dfpn_) async_dfpn_->Cancel();
    have_saved_ = false;
    have_tree_ = false;
    nodes_.clear();
    edges_.clear();
    n_states_ = 0;
    free_states_.clear();
    ClearDag();
    ClearNNCache();
    if (dfpn_) dfpn_->ClearTT();
    if (async_dfpn_) async_dfpn_->ClearTT();
  }

  // board: position to move from; prev: position before the opponent's last move
  // (nullptr at game start). Returns raw (absolute) square.
  int Search(const HexBoard& board, const HexBoard* prev, double budget_ms, SearchStats& st, int max_sims = 0) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    const auto deadline = t0 + std::chrono::microseconds(int64_t(budget_ms * 1000.0));
    st = SearchStats{};
    root_n_must_ = 0;

    bool reused = false;
    if (p_.reuse_tree && have_tree_ && !nodes_.empty()) {
      reused = TryReuseSubtree(board);
    }
    if (!reused) {
      nodes_.clear();
      edges_.clear();
      n_states_ = 0;
      free_states_.clear();
      ClearDag();
      if (nodes_.capacity() < 32768) { nodes_.reserve(32768); edges_.reserve(32768 * 64); }
      root_board_ = board;
      nodes_.push_back(Node{});
      nodes_[0].hash = ComputeBoardHash(root_board_);
      if (p_.use_dag) DagInsert(nodes_[0].hash, 0);

      int q_state = -1;
      if (p_.warm == kWarmGrand) {
        if (prev && have_saved_ && SameBoard(saved_board_, *prev)) {
          q_state = NewState();
          std::memcpy(StatePtr(q_state), saved_state_.data(), sizeof(float) * sf_);
          std::memcpy(CtPtr(q_state), saved_ct_, kN);
        } else if (prev && prev->winner == 0) {
          q_state = NewState();
          uint8_t ctq[kN]; prev->Canon(ctq);
          EvalOut o;
          evs_[0]->EvalWarm(ctq, nullptr, nullptr, StatePtr(q_state), o);
          std::memcpy(CtPtr(q_state), ctq, kN);
          ++st.evals; ++st.cold_evals;
        }
      }
      const float rv = ExpandSingle(0, root_board_, -1, -1, st, /*force_cold=*/true);
      nodes_[0].raw_v = rv;
      nodes_[0].gp_state_for_children = q_state;
      // Initialize root stats cleanly from its first eval when using KataHex stats
      if (p_.use_weighted_backup) {
        nodes_[0].N = 1;
        nodes_[0].W = rv;
        nodes_[0].W2 = rv * rv;
        nodes_[0].wsum = 1.0f;
        nodes_[0].wsq_sum = 1.0f;
      }
    } else {
      root_board_ = board;
      // If root was reused from an internal node, make sure root H-Search runs once if enabled!
      if (p_.use_hsearch && !nodes_[0].hs_done && nodes_[0].proven == 0) {
        RunRootHSearchOnReused(st);
      }
      if (p_.warm == kWarmParent && p_.warm_refresh > 0 && nodes_[0].warm_hops >= p_.warm_refresh && sf_ > 0) {
        uint8_t ct0[kN]; root_board_.Canon(ct0);
        EvalOut o;
        int sid = nodes_[0].state >= 0 ? nodes_[0].state : NewState();
        evs_[0]->EvalWarm(ct0, nullptr, nullptr, StatePtr(sid), o);
        std::memcpy(CtPtr(sid), ct0, kN);
        nodes_[0].state = sid;
        nodes_[0].warm_hops = 0;
        ++st.evals; ++st.cold_evals;
      }
    }

    // ---- Tier-2 DFPN Endgame Solver (Sync slice OR Async background thread!) ----
    bool async_started = false;
    if (p_.use_dfpn && nodes_[0].proven == 0 && root_board_.winner == 0) {
      const int n_empty = kHN - int(root_board_.n_stones);
      const bool should_dfpn = (n_empty <= p_.dfpn_max_empty) || (root_n_must_ > 0 && root_n_must_ <= 12);
      if (should_dfpn) {
        if (!p_.dfpn_async && dfpn_) {
          const bool tight_endgame = (n_empty <= 44) || (root_n_must_ > 0 && root_n_must_ <= 12);
          const double slice_ms =
              (max_sims > 0)
                  ? (tight_endgame ? double(p_.dfpn_max_ms) : std::min<double>(5.0, p_.dfpn_max_ms))
                  : (tight_endgame ? std::min<double>(p_.dfpn_max_ms, budget_ms * p_.dfpn_budget_frac)
                                   : std::min<double>(5.0, budget_ms * 0.03));
          const DfpnResult dr = dfpn_->Solve(root_board_, slice_ms, p_.dfpn_max_nodes);
          if (dr.outcome == kDfpnWin && dr.win_move >= 0 && root_board_.Legal(dr.win_move)) {
            ++st.dfpn_solved;
            st.best_visits = 1;
            st.root_q = 1.0f;
            have_saved_ = false;
            have_tree_ = false;
            st.ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            return dr.win_move;
          }
          if (dr.outcome == kDfpnLoss) {
            ++st.dfpn_solved;
          } else {
            // Harvest any individually proven-losing root moves from DFPN TT!
            HarvestDfpnRootTT(*dfpn_);
          }
        } else if (p_.dfpn_async && async_dfpn_) {
          const double a_ms = (max_sims > 0) ? 200.0 : std::max(1.0, budget_ms * 0.90);
          async_dfpn_->Start(root_board_, a_ms, p_.dfpn_max_nodes * 4);
          async_started = true;
        }
      }
    }

    int async_win_move = -1;
    if (nodes_[0].proven == 0) {
      if (evs_.size() == 1) {
        RunSingleThread(deadline, max_sims, st, async_started, async_win_move);
      } else {
        RunMultiThread(deadline, max_sims, st, async_started, async_win_move);
      }
    }

    if (async_started && async_dfpn_) {
      if (async_win_move < 0 && async_dfpn_->Done() && async_dfpn_->Outcome() == kDfpnWin) {
        const int wm = async_dfpn_->WinMove();
        if (wm >= 0 && root_board_.Legal(wm)) async_win_move = wm;
      }
      async_dfpn_->Cancel();
      if (async_win_move >= 0) {
        ++st.dfpn_solved;
        st.best_visits = std::max(1, st.best_visits);
        st.root_q = 1.0f;
        have_saved_ = false;
        have_tree_ = p_.reuse_tree;
        st.ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return async_win_move;
      }
      if (nodes_[0].proven == 0) HarvestDfpnRootTT(async_dfpn_->Solver());
    }

    // ---- Choose Move: Tier 2 (proven win) > Tier 1 (live: LCB or max visits) > Tier 0 (proven loss) ----
    if (nodes_[0].proven > 0 && nodes_[0].proven_win_move >= 0 &&
        root_board_.Legal(int(nodes_[0].proven_win_move))) {
      const int move = int(nodes_[0].proven_win_move);
      st.best_visits = std::max(1, nodes_[0].N);
      st.root_q = 1.0f;
      have_saved_ = false;
      have_tree_ = p_.reuse_tree;
      st.ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
      return move;
    }
    int best_edge = SelectRootMove(st.best_visits);
    const int move = (best_edge >= 0) ? int(edges_[best_edge].move) : FindFirstEmpty(root_board_);
    st.root_q = nodes_[0].MeanQ();

    have_saved_ = false;
    if (p_.warm == kWarmGrand && best_edge >= 0) {
      const int ch = edges_[best_edge].child;
      if (ch >= 0 && nodes_[ch].state >= 0) {
        saved_state_.assign(StatePtr(nodes_[ch].state), StatePtr(nodes_[ch].state) + sf_);
        std::memcpy(saved_ct_, CtPtr(nodes_[ch].state), kN);
        saved_board_ = root_board_;
        saved_board_.Play(move);
        have_saved_ = true;
      }
    }
    have_tree_ = p_.reuse_tree;
    st.ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return move;
  }

 private:
  struct Node {
    Hash128 hash{};
    int32_t first_edge = 0;
    int16_t n_edges = 0;
    uint8_t terminal = 0;
    int8_t proven = 0;     // +1: side to move wins, -1: side to move loses
    int32_t N = 0;
    float raw_v = 0.f;
    float W = 0.f;
    float W2 = 0.f;
    float wsum = 0.f;
    float wsq_sum = 0.f;
    int32_t state = -1;
    int32_t gp_state_for_children = -1;
    int16_t vloss_cnt = 0;
    int8_t warm_hops = 0;
    int8_t proven_win_move = -1;
    uint8_t expanding = 0;
    uint8_t hs_done = 0;

    inline float MeanQ() const {
      if (wsum > 0.f) return W / wsum;
      return (N > 0) ? (W / float(N)) : raw_v;
    }
    inline float MeanQ2() const {
      if (wsum > 0.f) return W2 / wsum;
      return (N > 0) ? (W2 / float(N)) : (raw_v * raw_v);
    }
  };

  struct Edge {
    float prior;
    int32_t child;
    int32_t edge_N;
    uint8_t move;
    uint8_t pruned;  // 1 if eliminated by sound H-Search must-play / DFPN TT
  };

  struct DagBucket {
    uint64_t h0 = 0;
    uint64_t h1 = 0;
    int32_t node = -1;
    uint32_t gen = 0;
  };

  struct NNCacheEntry {
    uint64_t h0 = 0;
    uint64_t h1 = 0;
    float value = 0.f;
    float logits[kN]{};
    uint32_t gen = 0;
  };

  static constexpr int kStateChunk = 256;
  static bool SameBoard(const HexBoard& a, const HexBoard& b) {
    return a.to_move == b.to_move && std::memcmp(a.cell, b.cell, kN) == 0;
  }
  static int FindFirstEmpty(const HexBoard& b) {
    for (int sq = 0; sq < kN; ++sq) if (b.cell[sq] == kEmpty) return sq;
    return 0;
  }

  void InitCachesAndSolvers() {
    if (p_.use_dag) {
      dag_buckets_.resize(65536);
      dag_mask_ = dag_buckets_.size() - 1;
      dag_gen_ = 1;
    }
    if (p_.use_nn_cache) {
      const size_t sz = size_t(1) << std::clamp(p_.nn_cache_bits, 10, 20);
      nn_cache_.resize(sz);
      nn_cache_mask_ = sz - 1;
      nn_cache_gen_ = 1;
    }
    if (p_.use_dfpn) {
      DfpnConfig dcfg;
      dcfg.tt_bits = 18;
      dcfg.max_nodes = p_.dfpn_max_nodes;
      dcfg.use_hsearch = true;
      dcfg.use_capture_prune = true;
      if (p_.dfpn_async) async_dfpn_ = std::make_unique<AsyncDfpnSolver>(dcfg);
      else dfpn_ = std::make_unique<DfpnSolver>(dcfg);
    }
  }

  // ---- O(1)-Clear Open-Addressing DAG Table ----
  void ClearDag() {
    if (!p_.use_dag) return;
    if (dag_buckets_.empty()) {
      dag_buckets_.resize(65536);
      dag_mask_ = dag_buckets_.size() - 1;
    }
    if (++dag_gen_ == 0) {
      for (auto& b : dag_buckets_) b.gen = 0;
      dag_gen_ = 1;
    }
    dag_count_ = 0;
  }

  void GrowDag() {
    const size_t new_sz = dag_buckets_.size() * 2;
    std::vector<DagBucket> nb(new_sz);
    const size_t nm = new_sz - 1;
    for (const auto& b : dag_buckets_) {
      if (b.gen != dag_gen_) continue;
      size_t idx = size_t(b.h0) & nm;
      while (nb[idx].gen == 1) idx = (idx + 1) & nm;
      nb[idx] = DagBucket{b.h0, b.h1, b.node, 1};
    }
    dag_buckets_.swap(nb);
    dag_mask_ = nm;
    dag_gen_ = 1;
  }

  int DagFind(const Hash128& h) const {
    if (!p_.use_dag || dag_buckets_.empty()) return -1;
    size_t idx = size_t(h.h0) & dag_mask_;
    while (dag_buckets_[idx].gen == dag_gen_) {
      if (dag_buckets_[idx].h0 == h.h0 && dag_buckets_[idx].h1 == h.h1) return dag_buckets_[idx].node;
      idx = (idx + 1) & dag_mask_;
    }
    return -1;
  }

  void DagInsert(const Hash128& h, int node_idx) {
    if (!p_.use_dag) return;
    if ((dag_count_ + 1) * 2 >= dag_buckets_.size()) GrowDag();
    size_t idx = size_t(h.h0) & dag_mask_;
    while (dag_buckets_[idx].gen == dag_gen_) {
      if (dag_buckets_[idx].h0 == h.h0 && dag_buckets_[idx].h1 == h.h1) {
        dag_buckets_[idx].node = node_idx;
        return;
      }
      idx = (idx + 1) & dag_mask_;
    }
    dag_buckets_[idx] = DagBucket{h.h0, h.h1, node_idx, dag_gen_};
    ++dag_count_;
  }

  // ---- Persistent Cross-Move Direct-Mapped FP32 nnCache ----
  void ClearNNCache() {
    if (!p_.use_nn_cache || nn_cache_.empty()) return;
    if (++nn_cache_gen_ == 0) {
      for (auto& e : nn_cache_) e.gen = 0;
      nn_cache_gen_ = 1;
    }
  }

  bool NNCacheLookup(const Hash128& ch, EvalOut& out) const {
    if (!p_.use_nn_cache || nn_cache_.empty()) return false;
    const NNCacheEntry& e = nn_cache_[size_t(ch.h0) & nn_cache_mask_];
    if (e.gen == nn_cache_gen_ && e.h0 == ch.h0 && e.h1 == ch.h1) {
      out.value = e.value;
      std::memcpy(out.logits, e.logits, sizeof(float) * kN);
      return true;
    }
    return false;
  }

  void NNCacheStore(const Hash128& ch, const EvalOut& out) {
    if (!p_.use_nn_cache || nn_cache_.empty()) return;
    NNCacheEntry& e = nn_cache_[size_t(ch.h0) & nn_cache_mask_];
    e.h0 = ch.h0;
    e.h1 = ch.h1;
    e.value = out.value;
    std::memcpy(e.logits, out.logits, sizeof(float) * kN);
    e.gen = nn_cache_gen_;
  }

  int NewState() {
    if (!free_states_.empty()) {
      const int id = free_states_.back();
      free_states_.pop_back();
      return id;
    }
    const int id = n_states_++;
    const size_t ci = size_t(id / kStateChunk);
    if (ci >= state_chunks_.size()) {
      state_chunks_.push_back(std::make_unique_for_overwrite<float[]>(size_t(kStateChunk) * size_t(std::max(1, sf_))));
      ct_chunks_.push_back(std::make_unique_for_overwrite<uint8_t[]>(size_t(kStateChunk) * kN));
    }
    return id;
  }
  float* StatePtr(int id) { return state_chunks_[id / kStateChunk].get() + size_t(id % kStateChunk) * sf_; }
  uint8_t* CtPtr(int id) { return ct_chunks_[id / kStateChunk].get() + size_t(id % kStateChunk) * kN; }

  // ---- Sound Must-Play-Aware Iterative Inferior + Opp-Vulnerable + Acyclic Me-Dominated Filter ----
  void ComputePruneMask(const HexBoard& b, const uint8_t* legal_mask, uint8_t pruned[kN], bool& any_pruned) const {
    any_pruned = false;
    if (!p_.use_capture_prune && !(p_.use_vc && !legal_mask)) return;
    if (!p_.use_capture_prune) {
      if (FindDeadCells(b, pruned) > 0) any_pruned = true;
      return;
    }
    if (FindInferiorPrunableCells(b, legal_mask, pruned) > 0) any_pruned = true;
  }

  // ---- KataHex Dynamic cPUCT + Visited-Policy FPU Helpers ----
  void ComputeExploreAndFpu(int ni, bool is_root, float& explore_scale, float& fpu) const {
    const Node& n = nodes_[ni];
    // Total child edge visits and visited policy mass
    float total_w = 0.f;
    float vis_pol = 0.f;
    const bool need_scan = p_.use_dyn_cpuct || p_.use_katago_fpu || p_.use_dag;
    if (need_scan) {
      for (int e = n.first_edge; e < n.first_edge + n.n_edges; ++e) {
        const Edge& ed = edges_[e];
        if (ed.pruned) continue;
        if (ed.child >= 0) {
          const Node& c = nodes_[ed.child];
          const float ew = float(ed.edge_N) + float(c.vloss_cnt) * p_.vloss;
          if (ew > 0.f) {
            total_w += ew;
            vis_pol += ed.prior;
          }
        }
      }
    } else {
      total_w = float(std::max(1, n.N));
    }

    const float q_parent = n.MeanQ();

    if (p_.use_dyn_cpuct) {
      const float cpuct_eff =
          p_.c_puct + p_.cpuct_log * std::log((total_w + p_.cpuct_base) / p_.cpuct_base);
      const float prior = p_.cpuct_stdev_prior;
      const float var_prior = prior * prior;
      const float pwt = p_.cpuct_stdev_prior_wt;
      float stdev = prior;
      if (n.wsum > 1.f) {
        const float q2 = q_parent * q_parent;
        const float u2_avg = std::max(n.MeanQ2(), q2);
        const float var = (var_prior * pwt + (u2_avg - q2) * n.wsum) / (pwt + n.wsum - 1.0f);
        stdev = std::sqrt(std::max(0.0f, var));
      }
      const float stdev_fac = 1.0f + p_.cpuct_stdev_scale * (stdev / prior - 1.0f);
      explore_scale = cpuct_eff * std::sqrt(total_w + 0.01f) * stdev_fac;
    } else {
      const float n_base = p_.use_dag ? std::max(1.0f, total_w) : float(std::max(1, n.N));
      explore_scale = p_.c_puct * std::sqrt(n_base);
    }

    if (p_.use_katago_fpu) {
      const float vp = std::min(1.0f, vis_pol);
      const float avg_w = vp * vp;  // fpuParentWeightByVisitedPolicyPow = 2.0
      const float base_u = avg_w * q_parent + (1.0f - avg_w) * n.raw_v;
      const float red_max = is_root ? p_.root_fpu_reduction : p_.katago_fpu_reduction;
      fpu = base_u - red_max * std::sqrt(vp);
    } else {
      fpu = q_parent - p_.fpu_reduction;
    }
  }

  int SelectEdge(int ni) const {
    const Node& n = nodes_[ni];
    float explore_scale = 0.f, fpu = 0.f;
    ComputeExploreAndFpu(ni, ni == 0, explore_scale, fpu);
    int best = -1;
    float bestS = -1e30f;
    for (int e = n.first_edge; e < n.first_edge + n.n_edges; ++e) {
      const Edge& ed = edges_[e];
      if (ed.pruned) continue;
      if (ed.child >= 0) {
        const int8_t cp = nodes_[ed.child].proven;
        if (cp < 0) return e;  // immediate proven winning child
        if (cp > 0) continue;  // skip proven losing child (MCTS-Solver)
      }
      float q, u;
      if (ed.child >= 0 && ed.edge_N > 0 && nodes_[ed.child].N > 0) {
        const Node& c = nodes_[ed.child];
        q = -c.MeanQ();
        u = explore_scale * ed.prior / (1.f + float(ed.edge_N));
      } else {
        q = fpu;
        u = explore_scale * ed.prior;
      }
      const float s = q + u;
      if (s > bestS) { bestS = s; best = e; }
    }
    return best;
  }

  // Parallel edge selector: skips expanding edges, pruned edges & proven-losing edges (-1 if none).
  int SelectEdgeMt(int ni) const {
    const Node& n = nodes_[ni];
    float explore_scale = 0.f, fpu = 0.f;
    ComputeExploreAndFpu(ni, ni == 0, explore_scale, fpu);
    int best = -1;
    float bestS = -1e30f;
    for (int e = n.first_edge; e < n.first_edge + n.n_edges; ++e) {
      const Edge& ed = edges_[e];
      if (ed.pruned) continue;
      if (ed.child >= 0) {
        const Node& c = nodes_[ed.child];
        if (c.expanding) continue;
        if (c.proven < 0) return e;  // immediate proven winning child
        if (c.proven > 0) continue;  // skip proven losing child
      }
      float q, u;
      if (ed.child >= 0 && (ed.edge_N > 0 || nodes_[ed.child].vloss_cnt > 0)) {
        const Node& c = nodes_[ed.child];
        float cw = float(ed.edge_N);
        q = (c.N > 0 && cw > 0.f) ? -c.MeanQ() : fpu;
        if (c.vloss_cnt > 0) {
          const float vlw = float(c.vloss_cnt) * p_.vloss;
          const float frac = vlw / (vlw + std::max(0.25f, cw));
          q = q + (-1.0f - q) * frac;
          cw += vlw;
        }
        u = explore_scale * ed.prior / (1.f + cw);
      } else {
        q = fpu;
        u = explore_scale * ed.prior;
      }
      const float s = q + u;
      if (s > bestS) { bestS = s; best = e; }
    }
    return best;
  }

  // ---- KataHex Value-Weighted + Noise-Pruned Backup (recomputeNodeStats) ----
  void RecomputeNodeStats(int ni) {
    Node& n = nodes_[ni];
    struct CStat {
      float self_u;
      float u2_avg;
      float c_wsum;
      float c_wsq;
      float w_adj;
      float prior;
    };
    CStat buf[kN];
    int ng = 0;
    float total_cw = 0.f;
    for (int e = n.first_edge; e < n.first_edge + n.n_edges; ++e) {
      const Edge& ed = edges_[e];
      if (ed.pruned || ed.child < 0 || ed.edge_N <= 0) continue;
      const Node& c = nodes_[ed.child];
      if (c.N <= 0 || c.wsum <= 0.f) continue;
      float su = -c.MeanQ();
      float u2 = c.MeanQ2();
      if (c.terminal || c.proven < 0) { su = 1.0f; u2 = 1.0f; }
      else if (c.proven > 0) { su = -1.0f; u2 = 1.0f; }
      const float cw = float(ed.edge_N);
      buf[ng++] = CStat{su, u2, c.wsum, c.wsq_sum, cw, std::max(1e-20f, ed.prior)};
      total_cw += cw;
    }

    float cur_tw = total_cw;
    // 1) KataHex noise pruning (downweight over-visited low-Q children)
    if (p_.use_noise_pruning && ng > 1 && cur_tw > 1e-5f) {
      // Sort descending by prior so leading moves establish baseline utility
      std::sort(buf, buf + ng, [](const CStat& a, const CStat& b) { return a.prior > b.prior; });
      float u_sum = 0.f, w_sum = 0.f, p_sum = 0.f;
      for (int i = 0; i < ng; ++i) {
        float nw = buf[i].w_adj;
        if (w_sum > 0.f && p_sum > 0.f) {
          const float gap = (u_sum / w_sum) - buf[i].self_u;
          if (gap > 0.f) {
            const float lenient = 2.0f * w_sum * buf[i].prior / p_sum;
            if (nw > lenient) {
              const float excess = nw - lenient;
              float sub = excess * (1.0f - std::exp(-gap / 0.15f));
              if (sub > 1e8f) sub = 1e8f;
              nw -= sub;
              buf[i].w_adj = nw;
            }
          }
        }
        u_sum += buf[i].self_u * nw;
        w_sum += nw;
        p_sum += buf[i].prior;
      }
      cur_tw = w_sum;
    }

    // 2) KataHex downweightBadChildrenAndNormalizeWeight (valueWeightExponent)
    if (p_.value_weight_exp > 0.f && ng > 1 && cur_tw > 1e-5f) {
      float simple_sum = 0.f;
      for (int i = 0; i < ng; ++i) simple_sum += buf[i].self_u * buf[i].w_adj;
      const float simple_mean = simple_sum / cur_tw;
      float unnorm = 0.f;
      for (int i = 0; i < ng; ++i) {
        const float w = buf[i].w_adj;
        if (w <= 0.f) continue;
        const float prec = 1.5f * std::sqrt(w);
        const float sd = std::sqrt(1e-8f + 1.0f / prec);
        const float z = (buf[i].self_u - simple_mean) / sd;
        const float cdf = 0.5f * std::erfc(-z * 0.70710678f) + 1e-4f;
        buf[i].w_adj = w * std::pow(cdf, p_.value_weight_exp);
        unnorm += buf[i].w_adj;
      }
      if (unnorm > 1e-12f) {
        const float fac = cur_tw / unnorm;
        for (int i = 0; i < ng; ++i) buf[i].w_adj *= fac;
      }
    }

    // 3) Combine weighted children + direct NN/PDE eval of this node (weight 1.0)
    float w_sum = 1.0f;
    float u_sum = n.raw_v;
    float u2_sum = n.raw_v * n.raw_v;
    float wsq_sum = 1.0f;
    for (int i = 0; i < ng; ++i) {
      const float dw = buf[i].w_adj;
      if (dw <= 0.f) continue;
      const float sc = dw / buf[i].c_wsum;
      w_sum += dw;
      u_sum += dw * buf[i].self_u;
      u2_sum += dw * buf[i].u2_avg;
      wsq_sum += sc * sc * buf[i].c_wsq;
    }
    n.W = u_sum;
    n.W2 = u2_sum;
    n.wsum = w_sum;
    n.wsq_sum = wsq_sum;
  }

  // Backup along `path` (node indices) & `path_edges` (edge index from path[i] -> path[i+1]).
  // If `update_leaf == true`, `path.back()` receives `leaf_v`; else `path.back()` is an
  // existing DAG node whose stats are NOT modified (only edges & ancestors update!).
  void BackupPath(const std::vector<int>& path, const std::vector<int>& path_edges,
                  float leaf_v, bool update_leaf) {
    int start = int(path.size()) - 1;
    float v = leaf_v;
    if (update_leaf) {
      Node& leaf = nodes_[path[start]];
      leaf.N += 1;
      leaf.W += v;
      leaf.W2 += v * v;
      leaf.wsum += 1.0f;
      leaf.wsq_sum += 1.0f;
    }
    v = -v;
    for (int i = start - 1; i >= 0; --i) {
      edges_[path_edges[i]].edge_N += 1;
      Node& n = nodes_[path[i]];
      n.N += 1;
      if (p_.use_weighted_backup) {
        RecomputeNodeStats(path[i]);
      } else {
        n.W += v;
        n.W2 += v * v;
        n.wsum += 1.0f;
        n.wsq_sum += 1.0f;
      }
      v = -v;
    }
  }

  // Exact MCTS-Solver propagation up `path` (skips pruned edges — 100% sound!).
  void PropagateProven(const std::vector<int>& path) {
    for (int i = int(path.size()) - 2; i >= 0; --i) {
      const int u = path[i];
      const int c = path[i + 1];
      if (nodes_[u].proven != 0) break;
      const int8_t cp = nodes_[c].proven;
      if (cp < 0) {
        nodes_[u].proven = 1;
        const Node& nu = nodes_[u];
        for (int e = nu.first_edge; e < nu.first_edge + nu.n_edges; ++e) {
          if (!edges_[e].pruned && edges_[e].child == c) {
            nodes_[u].proven_win_move = int8_t(edges_[e].move);
            break;
          }
        }
      } else if (cp > 0) {
        const Node& nu = nodes_[u];
        if (nu.n_edges <= 0) break;
        bool all_opp_win = true;
        int live_edges = 0;
        for (int e = nu.first_edge; e < nu.first_edge + nu.n_edges; ++e) {
          if (edges_[e].pruned) continue;
          ++live_edges;
          const int ch = edges_[e].child;
          if (ch < 0 || nodes_[ch].proven <= 0) { all_opp_win = false; break; }
        }
        if (live_edges > 0 && all_opp_win) nodes_[u].proven = -1;
        else break;
      } else {
        break;
      }
    }
  }

  // ---- KataHex LCB / Visit Root Move Selection ----
  int SelectRootMove(int& out_best_visits) const {
    const Node& r = nodes_[0];
    int best = -1, best_tier = -1, bestN = -1;
    float bestP = -1.f;
    // First pass: check tiers (Tier 2 = proven win ALWAYS wins immediately!)
    int n_tier1 = 0;
    float max_t1_w = 0.f;
    for (int e = r.first_edge; e < r.first_edge + r.n_edges; ++e) {
      const Edge& ed = edges_[e];
      if (ed.pruned) continue;
      const int ch = ed.child;
      const int n = (ch >= 0) ? ed.edge_N : 0;
      int tier = 1;
      if (ch >= 0) {
        if (nodes_[ch].terminal || nodes_[ch].proven < 0) tier = 2;
        else if (nodes_[ch].proven > 0) tier = 0;
      }
      if (tier == 1 && n > 0) {
        ++n_tier1;
        max_t1_w = std::max(max_t1_w, float(n));
      }
      if (tier > best_tier ||
          (tier == best_tier && (n > bestN || (n == bestN && ed.prior > bestP)))) {
        best = e; best_tier = tier; bestN = n; bestP = ed.prior;
      }
    }

    // If LCB is enabled and best move is Tier 1 with >= 2 visited live children, apply KataHex LCB!
    if (p_.use_lcb && best_tier == 1 && n_tier1 >= 2 && max_t1_w >= 4.f) {
      int t1_edges[kN];
      float t1_w[kN], t1_lcb[kN], t1_rad[kN];
      int m = 0;
      float best_lcb = -1e10f;
      int best_lcb_i = -1;
      for (int e = r.first_edge; e < r.first_edge + r.n_edges; ++e) {
        const Edge& ed = edges_[e];
        if (ed.pruned || ed.child < 0 || ed.edge_N <= 0) continue;
        const Node& c = nodes_[ed.child];
        if (c.terminal || c.proven != 0 || c.N <= 0 || c.wsum <= 0.f) continue;

        const float w = float(ed.edge_N);
        const float sc = w / c.wsum;
        float cw = w;
        float cwsq = std::max(1e-9f, sc * sc * c.wsq_sum);
        float ess = (cw * cw) / cwsq;
        const float u_avg = c.MeanQ();
        float u2_avg = std::max(c.MeanQ2(), u_avg * u_avg + 1e-8f);
        const float prior_w = cw / std::max(1e-9f, ess * ess * ess);
        u2_avg = (u2_avg * cw + (u2_avg + 1.0f) * prior_w) / (cw + prior_w);
        cw += prior_w;
        cwsq += prior_w * prior_w;
        ess = (cw * cw) / cwsq;
        const float var = std::max(0.f, u2_avg - u_avg * u_avg);
        const float rad = std::sqrt(var / std::max(1e-9f, ess)) * p_.lcb_stdevs;
        const float lcb = (-u_avg) - rad;

        t1_edges[m] = e;
        t1_w[m] = w;
        t1_lcb[m] = lcb;
        t1_rad[m] = rad;
        if (w >= p_.lcb_min_visit_prop * max_t1_w && lcb > best_lcb) {
          best_lcb = lcb;
          best_lcb_i = m;
        }
        ++m;
      }
      if (best_lcb_i >= 0) {
        float adj = t1_w[best_lcb_i];
        for (int i = 0; i < m; ++i) {
          if (i == best_lcb_i) continue;
          const float excess = best_lcb - t1_lcb[i];
          if (excess <= 0.f) continue;
          const float rfac = (t1_rad[i] + excess) / (t1_rad[i] + 0.20f * excess);
          adj = std::max(adj, rfac * rfac * t1_w[i]);
        }
        t1_w[best_lcb_i] = adj;
        int win_i = 0;
        for (int i = 1; i < m; ++i) {
          if (t1_w[i] > t1_w[win_i]) win_i = i;
        }
        best = t1_edges[win_i];
        bestN = edges_[best].edge_N;
      }
    }

    out_best_visits = bestN;
    return best;
  }

  // Harvest individually proven-losing root moves from DFPN TT (never prunes ALL root moves!)
  void HarvestDfpnRootTT(const DfpnSolver& solver) {
    Node& r = nodes_[0];
    int live = 0;
    int lose_edges[kN], n_lose = 0;
    for (int e = r.first_edge; e < r.first_edge + r.n_edges; ++e) {
      if (edges_[e].pruned) continue;
      ++live;
      HexBoard ch_b = root_board_;
      ch_b.Play(edges_[e].move);
      DfpnOutcome oc = kDfpnUnknown;
      int bm = -1;
      if (solver.ProbeTT(ch_b, oc, bm)) {
        if (oc == kDfpnLoss) {
          // Opponent loses after we play edges_[e].move -> WE WIN IMMEDIATELY!
          r.proven = 1;
          r.proven_win_move = int8_t(edges_[e].move);
          for (int k = r.first_edge; k < r.first_edge + r.n_edges; ++k) {
            edges_[k].pruned = (k == e) ? 0 : 1;
          }
          return;
        }
        if (oc == kDfpnWin) {
          lose_edges[n_lose++] = e;
        }
      }
    }
    if (n_lose > 0 && n_lose < live) {
      float sum = 0.f;
      for (int i = 0; i < n_lose; ++i) edges_[lose_edges[i]].pruned = 1;
      for (int e = r.first_edge; e < r.first_edge + r.n_edges; ++e) {
        if (!edges_[e].pruned) sum += edges_[e].prior;
      }
      if (sum > 1e-12f) {
        const float inv = 1.f / sum;
        for (int e = r.first_edge; e < r.first_edge + r.n_edges; ++e) {
          if (!edges_[e].pruned) edges_[e].prior *= inv;
        }
      }
    }
  }

  void RunRootHSearchOnReused(SearchStats& st) {
    nodes_[0].hs_done = 1;
    // Fast (<2 us) 2nd-player captured-pair terminal proof before running H-Search!
    if (p_.use_vc || p_.use_hsearch) {
      int inf_wm = -1;
      if (CheckInferiorWinLoss(root_board_, inf_wm) > 0 && inf_wm >= 0) {
        nodes_[0].proven = 1;
        nodes_[0].proven_win_move = int8_t(inf_wm);
        ++st.vc_proofs;
        for (int e = nodes_[0].first_edge; e < nodes_[0].first_edge + nodes_[0].n_edges; ++e) {
          edges_[e].pruned = (int(edges_[e].move) == inf_wm) ? 0 : 1;
        }
        return;
      }
    }
    HSearchConfig hcfg;
    hcfg.max_carrier = std::max(p_.hsearch_max_car, 16);
    hcfg.max_ops = std::max(p_.hsearch_max_ops * 2, 24000);
    HSearchResult hr;
    AnalyzeHSearch(root_board_, hr, hcfg);
    if (hr.status == kHsMeWin && hr.win_move >= 0) {
      nodes_[0].proven = 1;
      nodes_[0].proven_win_move = int8_t(hr.win_move);
      ++st.hs_proofs;
      for (int e = nodes_[0].first_edge; e < nodes_[0].first_edge + nodes_[0].n_edges; ++e) {
        if (int(edges_[e].move) == hr.win_move) {
          edges_[e].pruned = 0;
          if (edges_[e].child < 0) {
            const int cid = int(nodes_.size());
            nodes_.push_back(Node{});
            nodes_[cid].proven = -1;
            edges_[e].child = cid;
          } else {
            nodes_[edges_[e].child].proven = -1;
          }
        } else {
          edges_[e].pruned = 1;
        }
      }
    } else if (hr.status == kHsMustPlay && hr.n_must > 0) {
      root_n_must_ = hr.n_must;
      uint8_t inf_pr[kN] = {};
      if (p_.use_capture_prune) FindInferiorPrunableCells(root_board_, hr.must_play, inf_pr);
      int kept = 0;
      float sum = 0.f;
      for (int e = nodes_[0].first_edge; e < nodes_[0].first_edge + nodes_[0].n_edges; ++e) {
        if (!edges_[e].pruned && hr.must_play[edges_[e].move] && !inf_pr[edges_[e].move]) {
          ++kept; sum += edges_[e].prior;
        }
      }
      bool use_inf = (kept > 0);
      if (!use_inf) {
        kept = 0; sum = 0.f;
        for (int e = nodes_[0].first_edge; e < nodes_[0].first_edge + nodes_[0].n_edges; ++e) {
          if (!edges_[e].pruned && hr.must_play[edges_[e].move]) { ++kept; sum += edges_[e].prior; }
        }
      }
      if (kept > 0) {
        const float inv = (sum > 1e-12f) ? (1.f / sum) : (1.f / float(kept));
        for (int e = nodes_[0].first_edge; e < nodes_[0].first_edge + nodes_[0].n_edges; ++e) {
          if (!hr.must_play[edges_[e].move] || (use_inf && inf_pr[edges_[e].move])) edges_[e].pruned = 1;
          else if (!edges_[e].pruned) edges_[e].prior = (sum > 1e-12f) ? (edges_[e].prior * inv) : inv;
        }
        ++st.hs_must;
      }
    } else if (p_.use_capture_prune) {
      uint8_t inf_pr[kN] = {};
      if (FindInferiorPrunableCells(root_board_, nullptr, inf_pr) > 0) {
        int kept = 0;
        float sum = 0.f;
        for (int e = nodes_[0].first_edge; e < nodes_[0].first_edge + nodes_[0].n_edges; ++e) {
          if (!edges_[e].pruned && !inf_pr[edges_[e].move]) { ++kept; sum += edges_[e].prior; }
        }
        if (kept > 0) {
          const float inv = (sum > 1e-12f) ? (1.f / sum) : (1.f / float(kept));
          for (int e = nodes_[0].first_edge; e < nodes_[0].first_edge + nodes_[0].n_edges; ++e) {
            if (inf_pr[edges_[e].move]) edges_[e].pruned = 1;
            else if (!edges_[e].pruned) edges_[e].prior = (sum > 1e-12f) ? (edges_[e].prior * inv) : inv;
          }
        }
      }
    }
  }

  // Apply sound H-Search to a high-visit internal node `ni > 0` (at most ONCE per node!).
  void ApplyInternalHSearch(int ni, const HexBoard& b, const std::vector<int>& path, SearchStats& st) {
    nodes_[ni].hs_done = 1;
    HSearchConfig hcfg;
    hcfg.max_carrier = p_.hsearch_max_car;
    hcfg.max_ops = p_.hsearch_max_ops;
    HSearchResult hr;
    AnalyzeHSearch(b, hr, hcfg);
    if (hr.status == kHsMeWin && hr.win_move >= 0) {
      nodes_[ni].proven = 1;
      nodes_[ni].proven_win_move = int8_t(hr.win_move);
      ++st.hs_proofs;
      PropagateProven(path);
    } else if (hr.status == kHsOppWin) {
      nodes_[ni].terminal = 1;
      nodes_[ni].proven = -1;
      ++st.hs_proofs;
      PropagateProven(path);
    } else if (hr.status == kHsMustPlay && hr.n_must > 0) {
      Node& n = nodes_[ni];
      int kept = 0;
      float sum = 0.f;
      for (int e = n.first_edge; e < n.first_edge + n.n_edges; ++e) {
        if (!edges_[e].pruned && hr.must_play[edges_[e].move]) { ++kept; sum += edges_[e].prior; }
      }
      if (kept > 0) {
        const float inv = (sum > 1e-12f) ? (1.f / sum) : (1.f / float(kept));
        for (int e = n.first_edge; e < n.first_edge + n.n_edges; ++e) {
          if (!hr.must_play[edges_[e].move]) edges_[e].pruned = 1;
          else if (!edges_[e].pruned) edges_[e].prior = (sum > 1e-12f) ? (edges_[e].prior * inv) : inv;
        }
        ++st.hs_must;
        if (p_.use_weighted_backup) RecomputeNodeStats(ni);
      }
    }
  }

  int FindChildMove(int ni, int mv) const {
    const Node& n = nodes_[ni];
    for (int e = n.first_edge; e < n.first_edge + n.n_edges; ++e)
      if (!edges_[e].pruned && int(edges_[e].move) == mv) return edges_[e].child;
    return -1;
  }

  // DAG-safe zero-copy subtree reuse (handles shared transposed nodes cleanly!).
  bool TryReuseSubtree(const HexBoard& target) {
    const int d = int(target.n_stones) - int(root_board_.n_stones);
    if (d < 0 || d > 2) return false;
    int target_node = 0;
    if (d == 0) {
      if (!SameBoard(root_board_, target)) return false;
    } else if (d == 1) {
      if (target.to_move == root_board_.to_move) return false;
      int m1 = -1;
      for (int sq = 0; sq < kN; ++sq) {
        if (root_board_.cell[sq] == target.cell[sq]) continue;
        if (root_board_.cell[sq] == kEmpty && target.cell[sq] == root_board_.to_move && m1 < 0) m1 = sq;
        else return false;
      }
      if (m1 < 0) return false;
      target_node = FindChildMove(0, m1);
    } else {
      if (target.to_move != root_board_.to_move) return false;
      int m1 = -1, m2 = -1;
      const uint8_t p1 = root_board_.to_move, p2 = uint8_t(3 - p1);
      for (int sq = 0; sq < kN; ++sq) {
        if (root_board_.cell[sq] == target.cell[sq]) continue;
        if (root_board_.cell[sq] == kEmpty && target.cell[sq] == p1 && m1 < 0) m1 = sq;
        else if (root_board_.cell[sq] == kEmpty && target.cell[sq] == p2 && m2 < 0) m2 = sq;
        else return false;
      }
      if (m1 < 0 || m2 < 0) return false;
      const int c1 = FindChildMove(0, m1);
      if (c1 < 0) return false;
      target_node = FindChildMove(c1, m2);
    }
    if (target_node < 0) return false;
    const Node& tr = nodes_[target_node];
    if (tr.terminal || tr.expanding || tr.n_edges <= 0 || tr.proven < 0) return false;

    alt_nodes_.clear();
    alt_edges_.clear();
    reuse_q_.clear();
    if (alt_nodes_.capacity() < nodes_.capacity()) alt_nodes_.reserve(nodes_.capacity());
    if (alt_edges_.capacity() < edges_.capacity()) alt_edges_.reserve(edges_.capacity());
    used_state_.assign(size_t(n_states_), 0);
    old_to_new_.assign(nodes_.size(), -1);

    old_to_new_[target_node] = 0;
    reuse_q_.push_back(target_node);
    alt_nodes_.push_back(nodes_[target_node]);
    for (size_t qi = 0; qi < reuse_q_.size(); ++qi) {
      const int oi = reuse_q_[qi];
      const Node& on = nodes_[oi];
      alt_nodes_[qi].gp_state_for_children = -1;
      alt_nodes_[qi].expanding = 0;
      alt_nodes_[qi].vloss_cnt = 0;
      if (on.state >= 0 && sf_ > 0) {
        alt_nodes_[qi].state = on.state;  // ZERO-COPY state pool!
        used_state_[size_t(on.state)] = 1;
      } else {
        alt_nodes_[qi].state = -1;
      }
      alt_nodes_[qi].first_edge = int32_t(alt_edges_.size());
      for (int e = on.first_edge; e < on.first_edge + on.n_edges; ++e) {
        Edge ed = edges_[e];
        if (ed.child >= 0) {
          if (nodes_[ed.child].expanding) {
            ed.child = -1;
            ed.edge_N = 0;
          } else {
            int nid = old_to_new_[ed.child];
            if (nid < 0) {
              nid = int(alt_nodes_.size());
              old_to_new_[ed.child] = nid;
              reuse_q_.push_back(ed.child);
              alt_nodes_.push_back(nodes_[ed.child]);
            }
            ed.child = nid;
          }
        }
        alt_edges_.push_back(ed);
      }
    }
    free_states_.clear();
    for (int s = 0; s < n_states_; ++s) {
      if (!used_state_[size_t(s)]) free_states_.push_back(s);
    }
    nodes_.swap(alt_nodes_);
    edges_.swap(alt_edges_);

    // Rebuild DAG table from surviving nodes (< 0.2 ms)
    if (p_.use_dag) {
      ClearDag();
      for (int i = 0; i < int(nodes_.size()); ++i) {
        DagInsert(nodes_[i].hash, i);
      }
    }
    return true;
  }

  // ---- Single-Thread Zero-Lock Simulation Loop ----
  void RunSingleThread(std::chrono::steady_clock::time_point deadline, int max_sims,
                       SearchStats& st, bool async_dfpn, int& async_win_move) {
    using Clock = std::chrono::steady_clock;
    std::vector<int> path; path.reserve(128);
    std::vector<int> path_edges; path_edges.reserve(128);
    double sim_ema_us = 0.0;
    auto t_prev = Clock::now();
    while (true) {
      if (max_sims <= 0 && Clock::now() >= deadline) break;
      if (st.sims > 0) {
        if (async_dfpn && (st.sims & 15) == 0 && async_dfpn_->Done()) {
          if (async_dfpn_->Outcome() == kDfpnWin) {
            const int wm = async_dfpn_->WinMove();
            if (wm >= 0 && root_board_.Legal(wm)) { async_win_move = wm; break; }
          }
        }
        if (max_sims > 0) {
          if (st.sims >= max_sims) break;
        } else {
          const auto now = Clock::now();
          if (now + std::chrono::microseconds(int64_t(0.5 * sim_ema_us)) >= deadline) break;
        }
        if (int(nodes_.size()) >= p_.max_nodes) break;
      }
      if (nodes_[0].proven != 0) break;

      HexBoard b = root_board_;
      Hash128 cur_h = nodes_[0].hash;
      path.clear(); path.push_back(0);
      path_edges.clear();
      int cur = 0;
      float leaf_v = 0.f;
      bool update_leaf = true;

      while (true) {
        Node& n = nodes_[cur];
        if (n.terminal || n.proven != 0) {
          if (path.size() >= 2 && nodes_[path[path.size() - 2]].proven == 0) {
            PropagateProven(path);
          }
          leaf_v = (n.terminal || n.proven < 0) ? -1.0f : 1.0f;
          ++st.terminal_hits;
          break;
        }
        // High-visit internal H-Search trigger (amortized < 0.3% cost!)
        if (p_.use_hsearch && p_.hsearch_min_visits > 0 && cur > 0 &&
            !n.hs_done && n.N == p_.hsearch_min_visits) {
          ApplyInternalHSearch(cur, b, path, st);
          if (nodes_[cur].proven != 0) {
            leaf_v = (nodes_[cur].proven < 0) ? -1.0f : 1.0f;
            ++st.terminal_hits;
            break;
          }
        }

        const int e = SelectEdge(cur);
        if (e < 0) {
          // All unpruned children are proven > 0 (or zero unpruned edges) -> cur is a proven loss!
          nodes_[cur].proven = -1;
          PropagateProven(path);
          leaf_v = -1.0f;
          ++st.terminal_hits;
          break;
        }
        Edge& ed = edges_[e];
        const uint8_t mover = b.to_move;
        b.Play(ed.move);
        if (p_.use_dag) cur_h = HashAfterPlay(cur_h, mover, ed.move);
        path_edges.push_back(e);

        if (ed.child < 0) {
          // Check DAG transposition table BEFORE allocating/evaluating a new node!
          if (p_.use_dag) {
            const int existing = DagFind(cur_h);
            if (existing >= 0) {
              edges_[e].child = existing;
              path.push_back(existing);
              ++st.dag_hits;
              const Node& ex = nodes_[existing];
              if (ex.proven != 0) PropagateProven(path);
              leaf_v = (ex.terminal || ex.proven < 0) ? -1.0f : (ex.proven > 0 ? 1.0f : ex.MeanQ());
              update_leaf = false;  // catch-up: do NOT inflate existing.N!
              break;
            }
          }

          const int child = int(nodes_.size());
          nodes_.push_back(Node{});
          nodes_[child].hash = cur_h;
          edges_[e].child = child;
          if (p_.use_dag) DagInsert(cur_h, child);
          path.push_back(child);

          if (b.winner != 0) {
            nodes_[child].terminal = 1;
            nodes_[child].proven = -1;
            nodes_[child].raw_v = -1.0f;
            leaf_v = -1.0f;
            ++st.terminal_hits;
          } else {
            const int parent = cur;
            const int grand = path.size() >= 3 ? path[path.size() - 3] : -1;
            leaf_v = ExpandSingle(child, b, parent, grand, st, false);
            nodes_[child].raw_v = leaf_v;
          }
          if (nodes_[child].proven != 0) PropagateProven(path);
          break;
        }

        const int ch = ed.child;
        path.push_back(ch);
        // DAG Edge-Visit Catch-Up (KataHex maybeCatchUpEdgeVisits):
        // If this edge lags the transposed node's total visits, pull its Q in O(1) (0 us)!
        if (p_.use_dag && !nodes_[ch].terminal && nodes_[ch].proven == 0 && ed.edge_N < nodes_[ch].N) {
          ++st.dag_hits;
          leaf_v = nodes_[ch].MeanQ();
          update_leaf = false;
          break;
        }
        cur = ch;
      }

      BackupPath(path, path_edges, leaf_v, update_leaf);
      ++st.sims;
      const auto t_now = Clock::now();
      const double us = std::chrono::duration<double, std::micro>(t_now - t_prev).count();
      t_prev = t_now;
      sim_ema_us = (st.sims == 1) ? us : (0.8 * sim_ema_us + 0.2 * us);
    }
  }

  float ExpandSingle(int ni, const HexBoard& b, int parent, int grand, SearchStats& st, bool force_cold) {
    uint8_t ct[kN];
    b.Canon(ct);
    if (p_.exact_win_check) {
      const int wsq = b.FindWinningMove();
      if (wsq >= 0) {
        Node& n = nodes_[ni];
        n.proven = 1;
        n.proven_win_move = int8_t(wsq);
        n.first_edge = int(edges_.size());
        n.n_edges = 1;
        edges_.push_back(Edge{1.0f, -1, 0, uint8_t(wsq), 0});
        return 1.0f;
      }
    }

    uint8_t combined_must[kN];
    const uint8_t* legal_mask = nullptr;
    int must_cnt = 0;

    VcResult vr;
    if (p_.use_vc) {
      int inf_wm = -1;
      const int inf_res = CheckInferiorWinLoss(b, inf_wm);
      if (inf_res > 0 && inf_wm >= 0) {
        Node& n = nodes_[ni];
        n.proven = 1;
        n.proven_win_move = int8_t(inf_wm);
        n.first_edge = int(edges_.size());
        n.n_edges = 1;
        edges_.push_back(Edge{1.0f, -1, 0, uint8_t(inf_wm), 0});
        ++st.vc_proofs;
        return 1.0f;
      }
      if (inf_res < 0 && ni != 0) {
        nodes_[ni].terminal = 1;
        nodes_[ni].proven = -1;
        ++st.vc_proofs;
        return -1.0f;
      }
      AnalyzeVc(b, vr);
      if (vr.status == kVcMeWin && vr.win_move >= 0) {
        Node& n = nodes_[ni];
        n.proven = 1;
        n.proven_win_move = int8_t(vr.win_move);
        n.first_edge = int(edges_.size());
        n.n_edges = 1;
        edges_.push_back(Edge{1.0f, -1, 0, uint8_t(vr.win_move), 0});
        ++st.vc_proofs;
        return 1.0f;
      }
      if (vr.status == kVcOppWin && ni != 0) {
        nodes_[ni].terminal = 1;
        nodes_[ni].proven = -1;
        ++st.vc_proofs;
        return -1.0f;
      }
      if (vr.status == kVcMustPlay && vr.n_must > 0) {
        std::memcpy(combined_must, vr.must_play, kN);
        legal_mask = combined_must;
        must_cnt = vr.n_must;
      }
    }

    // Root MoHex H-Search (always runs once at root when enabled!)
    if (p_.use_hsearch && ni == 0) {
      nodes_[0].hs_done = 1;
      HSearchConfig hcfg;
      hcfg.max_carrier = std::max(p_.hsearch_max_car, 16);
      hcfg.max_ops = std::max(p_.hsearch_max_ops * 2, 24000);
      HSearchResult hr;
      AnalyzeHSearch(b, hr, hcfg);
      if (hr.status == kHsMeWin && hr.win_move >= 0) {
        Node& n = nodes_[0];
        n.proven = 1;
        n.proven_win_move = int8_t(hr.win_move);
        n.first_edge = int(edges_.size());
        n.n_edges = 1;
        edges_.push_back(Edge{1.0f, -1, 0, uint8_t(hr.win_move), 0});
        ++st.hs_proofs;
        return 1.0f;
      }
      if (hr.status == kHsMustPlay && hr.n_must > 0) {
        ++st.hs_must;
        if (!legal_mask) {
          std::memcpy(combined_must, hr.must_play, kN);
          legal_mask = combined_must;
          must_cnt = hr.n_must;
        } else {
          int ic = 0;
          for (int sq = 0; sq < kN; ++sq) {
            combined_must[sq] = uint8_t(combined_must[sq] & hr.must_play[sq]);
            ic += combined_must[sq];
          }
          if (ic > 0) must_cnt = ic;
          else legal_mask = nullptr;  // root proven loss -> keep all legal for practical resistance
        }
      }
    }
    if (ni == 0) root_n_must_ = must_cnt;

    uint8_t pruned[kN];
    bool use_pruned = false;
    ComputePruneMask(b, legal_mask, pruned, use_pruned);

    // Check persistent cross-move nnCache BEFORE evaluating NN/PDE!
    EvalOut out;
    bool hit_cache = false;
    Hash128 canon_h{};
    if (p_.use_nn_cache) {
      canon_h = ComputeCanonHash(ct);
      hit_cache = NNCacheLookup(canon_h, out);
      if (hit_cache) ++st.nn_cache_hits;
    }

    if (!hit_cache) {
      const int parent_hops = (parent >= 0) ? int(nodes_[parent].warm_hops) : 0;
      const bool hit_refresh = (!force_cold && p_.warm == kWarmParent && p_.warm_refresh > 0 &&
                                (parent_hops + 1) >= p_.warm_refresh);
      const bool do_cold = force_cold || hit_refresh;
      if (sf_ > 0 && p_.warm != kWarmNone) {
        const int sid = NewState();
        bool used_warm = false;
        if (!do_cold && p_.warm == kWarmParent && parent >= 0 && nodes_[parent].state >= 0) {
          const int ps = nodes_[parent].state;
          evs_[0]->EvalWarmFromParent(ct, StatePtr(ps), CtPtr(ps), StatePtr(sid), out);
          used_warm = true;
        } else {
          const float* init = nullptr;
          const uint8_t* init_ct = nullptr;
          if (!do_cold && p_.warm == kWarmGrand) {
            const int gs = (grand >= 0) ? nodes_[grand].state : (parent == 0 ? nodes_[0].gp_state_for_children : -1);
            if (gs >= 0) { init = StatePtr(gs); init_ct = CtPtr(gs); used_warm = true; }
          }
          evs_[0]->EvalWarm(ct, init, init_ct, StatePtr(sid), out);
        }
        std::memcpy(CtPtr(sid), ct, kN);
        nodes_[ni].state = sid;
        nodes_[ni].warm_hops = used_warm ? int8_t(std::min(120, parent_hops + 1)) : 0;
        if (used_warm) ++st.warm_evals; else ++st.cold_evals;
      } else {
        evs_[0]->Eval(ct, out);
        nodes_[ni].warm_hops = 0;
        ++st.cold_evals;
      }
      ++st.evals;
      if (p_.use_nn_cache) NNCacheStore(canon_h, out);
    } else {
      nodes_[ni].state = -1;
      nodes_[ni].warm_hops = 0;
    }

    Node& n = nodes_[ni];
    n.first_edge = int(edges_.size());
    float mx = -1e30f;
    int live_cnt = 0;
    for (int sq = 0; sq < kN; ++sq) {
      if (b.cell[sq] != kEmpty) continue;
      if (legal_mask && !legal_mask[sq]) continue;
      if (use_pruned && pruned[sq]) continue;
      mx = std::max(mx, out.logits[b.RawToCanon(sq)]);
      ++live_cnt;
    }
    if (live_cnt == 0) {
      use_pruned = false;
      for (int sq = 0; sq < kN; ++sq) {
        if (b.cell[sq] != kEmpty) continue;
        if (legal_mask && !legal_mask[sq]) continue;
        mx = std::max(mx, out.logits[b.RawToCanon(sq)]);
      }
    }
    float sum = 0.f;
    int cnt = 0;
    for (int sq = 0; sq < kN; ++sq) {
      if (b.cell[sq] != kEmpty) continue;
      if (legal_mask && !legal_mask[sq]) continue;
      if (use_pruned && pruned[sq]) continue;
      const float p = std::exp(out.logits[b.RawToCanon(sq)] - mx);
      edges_.push_back(Edge{p, -1, 0, uint8_t(sq), 0});
      sum += p; ++cnt;
    }
    if (cnt > 0) {
      if (sum > 0.f && std::isfinite(sum)) {
        const float inv = 1.f / sum;
        for (int e = n.first_edge; e < n.first_edge + cnt; ++e) edges_[e].prior *= inv;
      } else {
        const float uni = 1.f / float(cnt);
        for (int e = n.first_edge; e < n.first_edge + cnt; ++e) edges_[e].prior = uni;
      }
    }
    n.n_edges = int16_t(cnt);
    return out.value;
  }

  // ---- Persistent Multi-Thread Virtual-Loss PUCT Pool ----
  void StartPool() {
    pool_stop_ = false;
    pool_epoch_ = 0;
    pool_done_ = 0;
    workers_.reserve(evs_.size());
    for (size_t tid = 0; tid < evs_.size(); ++tid) {
      workers_.emplace_back(&MctsEngine::WorkerLoop, this, int(tid));
    }
  }

  void StopPool() {
    if (workers_.empty()) return;
    {
      std::lock_guard<std::mutex> lk(pool_mu_);
      pool_stop_ = true;
      ++pool_epoch_;
    }
    pool_cv_.notify_all();
    for (auto& w : workers_) if (w.joinable()) w.join();
    workers_.clear();
  }

  void RunMultiThread(std::chrono::steady_clock::time_point deadline, int max_sims,
                      SearchStats& st, bool async_dfpn, int& async_win_move) {
    {
      std::lock_guard<std::mutex> lk(pool_mu_);
      mt_deadline_ = deadline;
      mt_max_sims_ = max_sims;
      mt_stats_ = &st;
      mt_async_dfpn_ = async_dfpn;
      mt_async_win_move_.store(-1, std::memory_order_relaxed);
      pool_done_ = 0;
      ++pool_epoch_;
    }
    pool_cv_.notify_all();
    std::unique_lock<std::mutex> lk(pool_mu_);
    done_cv_.wait(lk, [&]() { return pool_done_ == int(workers_.size()); });
    async_win_move = mt_async_win_move_.load(std::memory_order_relaxed);
  }

  void WorkerLoop(int tid) {
    if (!cpus_.empty()) {
      const int cid = cpus_[size_t(tid) % cpus_.size()];
      if (cid >= 0 && cid < CPU_SETSIZE) {
        cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(cid, &cs);
        pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
      }
    }
    IEvaluator* ev = evs_[tid].get();
    std::vector<int> path; path.reserve(128);
    std::vector<int> path_edges; path_edges.reserve(128);
    uint8_t cur_ct[kN];
    std::vector<Edge> loc_edges; loc_edges.reserve(kN);
    uint64_t seen_epoch = 0;

    while (true) {
      {
        std::unique_lock<std::mutex> lk(pool_mu_);
        pool_cv_.wait(lk, [&]() { return pool_epoch_ != seen_epoch; });
        seen_epoch = pool_epoch_;
        if (pool_stop_) return;
      }

      using Clock = std::chrono::steady_clock;
      const auto deadline = mt_deadline_;
      const int max_sims = mt_max_sims_;
      SearchStats* st = mt_stats_;
      const bool use_async = mt_async_dfpn_;
      double eval_ema_us = 0.0;

      while (true) {
        HexBoard b;
        int child = -1;
        int parent_hops = 0;
        const float* parent_sp = nullptr;
        const uint8_t* parent_ct = nullptr;
        int out_sid = -1;
        float* out_sp = nullptr;
        uint8_t* out_ct = nullptr;
        bool do_cold = true;
        bool need_eval = false;
        bool need_hs_internal = false;
        int hs_node = -1;
        bool retry_busy = false;
        bool stop_now = false;

        {
          std::lock_guard<std::mutex> lk(tree_mu_);
          if (use_async && mt_async_win_move_.load(std::memory_order_relaxed) >= 0) {
            stop_now = true;
          } else if (use_async && (st->sims & 15) == 0 && async_dfpn_->Done() &&
                     async_dfpn_->Outcome() == kDfpnWin) {
            const int wm = async_dfpn_->WinMove();
            if (wm >= 0 && root_board_.Legal(wm)) {
              mt_async_win_move_.store(wm, std::memory_order_relaxed);
              stop_now = true;
            }
          }
          if (!stop_now && max_sims <= 0 && Clock::now() >= deadline) {
            stop_now = true;
          }
          if (!stop_now && st->sims > 0) {
            if (max_sims > 0) {
              if (st->sims >= max_sims) stop_now = true;
            } else {
              if (Clock::now() + std::chrono::microseconds(int64_t(0.5 * eval_ema_us)) >= deadline) stop_now = true;
            }
            if (int(nodes_.size()) >= p_.max_nodes) stop_now = true;
          }
          if (nodes_[0].proven != 0) stop_now = true;

          if (!stop_now) {
            b = root_board_;
            Hash128 cur_h = nodes_[0].hash;
            path.clear(); path.push_back(0);
            path_edges.clear();
            int cur = 0;
            int vloss_applied = 0;  // number of nodes in path[0..vloss_applied-1] with vloss_cnt += 1

            auto undo_vloss = [&]() {
              for (int i = 0; i < vloss_applied; ++i) nodes_[path[i]].vloss_cnt -= 1;
            };

            while (true) {
              Node& n = nodes_[cur];
              if (n.terminal || n.proven != 0) {
                if (path.size() >= 2 && nodes_[path[path.size() - 2]].proven == 0) {
                  PropagateProven(path);
                }
                const float lv = (n.terminal || n.proven < 0) ? -1.0f : 1.0f;
                undo_vloss();
                BackupPath(path, path_edges, lv, /*update_leaf=*/true);
                ++st->sims; ++st->terminal_hits;
                break;
              }
              if (p_.use_hsearch && p_.hsearch_min_visits > 0 && cur > 0 &&
                  !n.hs_done && n.N >= p_.hsearch_min_visits) {
                n.hs_done = 1;  // claim lock-free H-Search on this node!
                undo_vloss();
                hs_node = cur;
                need_hs_internal = true;
                break;
              }

              const int e = SelectEdgeMt(cur);
              if (e < 0) {
                bool any_expanding = false;
                for (int ke = n.first_edge; ke < n.first_edge + n.n_edges; ++ke) {
                  if (edges_[ke].pruned) continue;
                  const int ch = edges_[ke].child;
                  if (ch >= 0 && nodes_[ch].expanding) { any_expanding = true; break; }
                }
                if (any_expanding) {
                  undo_vloss();
                  retry_busy = true;
                  break;
                }
                // All unpruned children are proven > 0 (or zero unpruned edges) -> cur is a proven loss!
                nodes_[cur].proven = -1;
                PropagateProven(path);
                undo_vloss();
                BackupPath(path, path_edges, -1.0f, /*update_leaf=*/true);
                ++st->sims; ++st->terminal_hits;
                break;
              }
              n.vloss_cnt += 1;
              ++vloss_applied;
              Edge& ed = edges_[e];
              const uint8_t mover = b.to_move;
              b.Play(ed.move);
              if (p_.use_dag) cur_h = HashAfterPlay(cur_h, mover, ed.move);
              path_edges.push_back(e);

              if (ed.child < 0) {
                // DAG lookup before allocating new node
                if (p_.use_dag) {
                  const int existing = DagFind(cur_h);
                  if (existing >= 0) {
                    edges_[e].child = existing;
                    if (nodes_[existing].expanding) {
                      undo_vloss();
                      retry_busy = true;
                      break;
                    }
                    path.push_back(existing);
                    ++st->dag_hits;
                    const Node& ex = nodes_[existing];
                    if (ex.proven != 0) PropagateProven(path);
                    const float lv = (ex.terminal || ex.proven < 0) ? -1.0f : (ex.proven > 0 ? 1.0f : ex.MeanQ());
                    undo_vloss();
                    BackupPath(path, path_edges, lv, /*update_leaf=*/false);
                    ++st->sims;
                    break;
                  }
                }

                child = int(nodes_.size());
                nodes_.push_back(Node{});
                nodes_[child].hash = cur_h;
                edges_[e].child = child;
                if (p_.use_dag) DagInsert(cur_h, child);
                path.push_back(child);

                if (b.winner != 0) {
                  nodes_[child].terminal = 1;
                  nodes_[child].proven = -1;
                  nodes_[child].raw_v = -1.0f;
                  PropagateProven(path);
                  undo_vloss();
                  BackupPath(path, path_edges, -1.0f, /*update_leaf=*/true);
                  ++st->sims; ++st->terminal_hits;
                } else {
                  nodes_[child].expanding = 1;
                  nodes_[child].vloss_cnt = 1;
                  parent_hops = int(nodes_[cur].warm_hops);
                  const bool hit_ref = (p_.warm == kWarmParent && p_.warm_refresh > 0 &&
                                        (parent_hops + 1) >= p_.warm_refresh);
                  if (sf_ > 0 && p_.warm != kWarmNone) {
                    out_sid = NewState();
                    out_sp = StatePtr(out_sid);
                    out_ct = CtPtr(out_sid);
                  }
                  if (!hit_ref && p_.warm == kWarmParent && sf_ > 0 && nodes_[cur].state >= 0) {
                    parent_sp = StatePtr(nodes_[cur].state);
                    parent_ct = CtPtr(nodes_[cur].state);
                    do_cold = false;
                  } else if (!hit_ref && p_.warm == kWarmGrand && sf_ > 0) {
                    int gs = -1;
                    if (path.size() >= 3) gs = nodes_[path[path.size() - 3]].state;
                    else if (cur == 0) gs = nodes_[0].gp_state_for_children;
                    if (gs >= 0) {
                      parent_sp = StatePtr(gs);
                      parent_ct = CtPtr(gs);
                      do_cold = false;
                    }
                  }
                  need_eval = true;
                }
                break;
              }

              const int ch = ed.child;
              path.push_back(ch);
              // DAG edge-visit catch-up under tree_mu_!
              if (p_.use_dag && !nodes_[ch].terminal && nodes_[ch].proven == 0 &&
                  !nodes_[ch].expanding && ed.edge_N < nodes_[ch].N) {
                ++st->dag_hits;
                const float lv = nodes_[ch].MeanQ();
                undo_vloss();
                BackupPath(path, path_edges, lv, /*update_leaf=*/false);
                ++st->sims;
                break;
              }
              cur = ch;
            }
          }
        }  // release tree_mu_

        if (stop_now) break;
        if (retry_busy) { std::this_thread::yield(); continue; }

        // Lock-free internal H-Search for a claimed high-visit node
        if (need_hs_internal) {
          HSearchConfig hcfg;
          hcfg.max_carrier = p_.hsearch_max_car;
          hcfg.max_ops = p_.hsearch_max_ops;
          HSearchResult hr;
          AnalyzeHSearch(b, hr, hcfg);
          if (hr.status != kHsNone) {
            std::lock_guard<std::mutex> lk(tree_mu_);
            if (hs_node < int(nodes_.size()) && nodes_[hs_node].proven == 0) {
              if (hr.status == kHsMeWin && hr.win_move >= 0) {
                nodes_[hs_node].proven = 1;
                nodes_[hs_node].proven_win_move = int8_t(hr.win_move);
                ++st->hs_proofs;
                PropagateProven(path);
              } else if (hr.status == kHsOppWin) {
                nodes_[hs_node].terminal = 1;
                nodes_[hs_node].proven = -1;
                ++st->hs_proofs;
                PropagateProven(path);
              } else if (hr.status == kHsMustPlay && hr.n_must > 0) {
                Node& hn = nodes_[hs_node];
                int kept = 0;
                float sum = 0.f;
                for (int e = hn.first_edge; e < hn.first_edge + hn.n_edges; ++e) {
                  if (!edges_[e].pruned && hr.must_play[edges_[e].move]) { ++kept; sum += edges_[e].prior; }
                }
                if (kept > 0) {
                  const float inv = (sum > 1e-12f) ? (1.f / sum) : (1.f / float(kept));
                  for (int e = hn.first_edge; e < hn.first_edge + hn.n_edges; ++e) {
                    if (!hr.must_play[edges_[e].move]) edges_[e].pruned = 1;
                    else if (!edges_[e].pruned) edges_[e].prior = (sum > 1e-12f) ? (edges_[e].prior * inv) : inv;
                  }
                  ++st->hs_must;
                  if (p_.use_weighted_backup) RecomputeNodeStats(hs_node);
                }
              }
            }
          }
          continue;
        }

        if (!need_eval) continue;

        // ---- Lock-free parallel VC check + Neural / PDE evaluation ----
        const auto te0 = Clock::now();
        float leaf_v = 0.f;
        uint8_t ch_term = 0;
        int8_t ch_prov = 0;
        int8_t ch_win_mv = -1;
        bool did_eval = false, did_warm = false, did_vc = false, did_nncache = false;
        Hash128 canon_h{};
        EvalOut eval_out{};
        loc_edges.clear();

        if (p_.exact_win_check) {
          const int wsq = b.FindWinningMove();
          if (wsq >= 0) {
            ch_prov = 1;
            ch_win_mv = int8_t(wsq);
            loc_edges.push_back(Edge{1.0f, -1, 0, uint8_t(wsq), 0});
            leaf_v = 1.0f;
          }
        }
        const uint8_t* legal_mask = nullptr;
        VcResult vr;
        if (ch_prov == 0 && p_.use_vc) {
          int inf_wm = -1;
          const int inf_res = CheckInferiorWinLoss(b, inf_wm);
          if (inf_res > 0 && inf_wm >= 0) {
            ch_prov = 1;
            ch_win_mv = int8_t(inf_wm);
            loc_edges.push_back(Edge{1.0f, -1, 0, uint8_t(inf_wm), 0});
            leaf_v = 1.0f;
            did_vc = true;
          } else if (inf_res < 0) {
            ch_term = 1;
            ch_prov = -1;
            leaf_v = -1.0f;
            did_vc = true;
          } else {
            AnalyzeVc(b, vr);
            if (vr.status == kVcMeWin && vr.win_move >= 0) {
              ch_prov = 1;
              ch_win_mv = int8_t(vr.win_move);
              loc_edges.push_back(Edge{1.0f, -1, 0, uint8_t(vr.win_move), 0});
              leaf_v = 1.0f;
              did_vc = true;
            } else if (vr.status == kVcOppWin) {
              ch_term = 1;
              ch_prov = -1;
              leaf_v = -1.0f;
              did_vc = true;
            } else if (vr.status == kVcMustPlay && vr.n_must > 0) {
              legal_mask = vr.must_play;
            }
          }
        }
        uint8_t pruned[kN];
        bool use_pruned = false;
        if (ch_prov == 0 && ch_term == 0) {
          ComputePruneMask(b, legal_mask, pruned, use_pruned);
        }

        if (ch_prov == 0 && ch_term == 0) {
          b.Canon(cur_ct);
          if (p_.use_nn_cache) {
            canon_h = ComputeCanonHash(cur_ct);
            std::lock_guard<std::mutex> lk(nn_cache_mu_);
            did_nncache = NNCacheLookup(canon_h, eval_out);
          }
          if (!did_nncache) {
            if (sf_ > 0 && p_.warm != kWarmNone) {
              if (!do_cold && parent_sp && p_.warm == kWarmParent) {
                ev->EvalWarmFromParent(cur_ct, parent_sp, parent_ct, out_sp, eval_out);
                did_warm = true;
              } else {
                const float* init_p = (!do_cold && parent_sp) ? parent_sp : nullptr;
                const uint8_t* init_ctp = (!do_cold && parent_sp) ? parent_ct : nullptr;
                ev->EvalWarm(cur_ct, init_p, init_ctp, out_sp, eval_out);
                did_warm = (init_p != nullptr);
              }
              std::memcpy(out_ct, cur_ct, kN);
            } else {
              ev->Eval(cur_ct, eval_out);
            }
            did_eval = true;
            if (p_.use_nn_cache) {
              std::lock_guard<std::mutex> lk(nn_cache_mu_);
              NNCacheStore(canon_h, eval_out);
            }
          }
          leaf_v = eval_out.value;
          float mx = -1e30f;
          int live_cnt = 0;
          for (int sq = 0; sq < kN; ++sq) {
            if (b.cell[sq] != kEmpty) continue;
            if (legal_mask && !legal_mask[sq]) continue;
            if (use_pruned && pruned[sq]) continue;
            mx = std::max(mx, eval_out.logits[b.RawToCanon(sq)]);
            ++live_cnt;
          }
          if (live_cnt == 0) {
            use_pruned = false;
            for (int sq = 0; sq < kN; ++sq) {
              if (b.cell[sq] != kEmpty) continue;
              if (legal_mask && !legal_mask[sq]) continue;
              mx = std::max(mx, eval_out.logits[b.RawToCanon(sq)]);
            }
          }
          float sum = 0.f;
          for (int sq = 0; sq < kN; ++sq) {
            if (b.cell[sq] != kEmpty) continue;
            if (legal_mask && !legal_mask[sq]) continue;
            if (use_pruned && pruned[sq]) continue;
            const float pr = std::exp(eval_out.logits[b.RawToCanon(sq)] - mx);
            loc_edges.push_back(Edge{pr, -1, 0, uint8_t(sq), 0});
            sum += pr;
          }
          if (!loc_edges.empty()) {
            if (sum > 0.f && std::isfinite(sum)) {
              const float inv = 1.f / sum;
              for (auto& ed : loc_edges) ed.prior *= inv;
            } else {
              const float uni = 1.f / float(loc_edges.size());
              for (auto& ed : loc_edges) ed.prior = uni;
            }
          }
        }
        const double e_us = std::chrono::duration<double, std::micro>(Clock::now() - te0).count();
        eval_ema_us = (eval_ema_us == 0.0) ? e_us : (0.8 * eval_ema_us + 0.2 * e_us);

        // ---- Commit expanded node + backup under tree_mu_ ----
        {
          std::lock_guard<std::mutex> lk(tree_mu_);
          Node& ch = nodes_[child];
          ch.terminal = ch_term;
          ch.proven = ch_prov;
          ch.proven_win_move = ch_win_mv;
          ch.raw_v = leaf_v;
          ch.first_edge = int32_t(edges_.size());
          ch.n_edges = int16_t(loc_edges.size());
          edges_.insert(edges_.end(), loc_edges.begin(), loc_edges.end());
          if (out_sid >= 0) {
            if (did_eval) {
              nodes_[child].state = out_sid;
              nodes_[child].warm_hops = did_warm ? int8_t(std::min(120, parent_hops + 1)) : 0;
            } else {
              free_states_.push_back(out_sid);
            }
          }
          nodes_[child].expanding = 0;
          if (ch_prov != 0) PropagateProven(path);
          // Undo virtual loss on ALL nodes in path (including child) and apply real backup!
          for (int u : path) nodes_[u].vloss_cnt -= 1;
          BackupPath(path, path_edges, leaf_v, /*update_leaf=*/true);
          ++st->sims;
          if (did_eval) {
            ++st->evals;
            if (did_warm) ++st->warm_evals; else ++st->cold_evals;
          }
          if (did_nncache) ++st->nn_cache_hits;
          if (did_vc) ++st->vc_proofs;
        }
      }

      {
        std::lock_guard<std::mutex> lk(pool_mu_);
        if (++pool_done_ == int(workers_.size())) done_cv_.notify_one();
      }
    }
  }

  std::vector<std::unique_ptr<IEvaluator>> evs_;
  MctsParams p_;
  std::vector<int> cpus_;
  int sf_ = 0;
  HexBoard root_board_{};
  int root_n_must_ = 0;

  std::vector<Node> nodes_, alt_nodes_;
  std::vector<Edge> edges_, alt_edges_;
  std::vector<int> reuse_q_;
  std::vector<int32_t> old_to_new_;
  std::vector<std::unique_ptr<float[]>> state_chunks_;
  std::vector<std::unique_ptr<uint8_t[]>> ct_chunks_;
  std::vector<int32_t> free_states_;
  std::vector<uint8_t> used_state_;
  int n_states_ = 0;
  std::vector<float> mapped_;
  bool have_saved_ = false;
  bool have_tree_ = false;
  std::vector<float> saved_state_;
  uint8_t saved_ct_[kN] = {};
  HexBoard saved_board_{};

  // DAG table & persistent nnCache
  std::vector<DagBucket> dag_buckets_;
  size_t dag_mask_ = 0;
  uint32_t dag_gen_ = 1;
  size_t dag_count_ = 0;

  std::vector<NNCacheEntry> nn_cache_;
  size_t nn_cache_mask_ = 0;
  uint32_t nn_cache_gen_ = 1;
  std::mutex nn_cache_mu_;

  // Tier-2 DFPN endgame solvers
  std::unique_ptr<DfpnSolver> dfpn_;
  std::unique_ptr<AsyncDfpnSolver> async_dfpn_;

  // Parallel pool state (unused when evs_.size() == 1)
  std::mutex tree_mu_;
  std::mutex pool_mu_;
  std::condition_variable pool_cv_, done_cv_;
  std::vector<std::thread> workers_;
  bool pool_stop_ = false;
  uint64_t pool_epoch_ = 0;
  int pool_done_ = 0;
  std::chrono::steady_clock::time_point mt_deadline_{};
  int mt_max_sims_ = 0;
  SearchStats* mt_stats_ = nullptr;
  bool mt_async_dfpn_ = false;
  std::atomic<int> mt_async_win_move_{-1};
};

}  // namespace hexm
