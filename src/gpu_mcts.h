#pragma once
// =============================================================================
// gpu_mcts.h -- Ultra-Fast Hybrid CPU+GPU Batched PUCT MCTS for Hex 11x11
//
// Features:
//   - Segregated warm vs cold GPU batching + 2-slot async CPU/GPU pipeline overlap
//   - In-kernel GPU masked softmax (ZERO CPU expf() calls!)
//   - Zero-PCIe-state GPU-resident tree state pool (FP32 exact parity!) with
//     DAG-safe O(subtree) mark-and-sweep slot recycling on tree reuse
//   - Exact 1-ply win guard (n_stones >= 19) + exact ../mcts/hex_vc.h (2-bridge VC)
//   - Tier-1 KataHex-matched MCTS upgrades (all individually flag-gated, OFF by default):
//       * Must-play-aware acyclic CAPTURE_TABLE==1/2 pruning (--capture-prune)
//       * Exact 128-bit Zobrist DAG transposition search + O(1) edge catch-up (--dag)
//       * Persistent cross-move FP32 nnCache (--nn-cache)
//       * Log + utility-stdev dynamic cPUCT (--dyn-cpuct)
//       * Visited-policy-weighted FPU (--katago-fpu)
//       * Value-weighted + noise-pruned backup (--weighted-backup)
//       * LCB root move selection (--lcb)
//   - Tier-2 Asymmetric Exact Hex Solvers (weapons KataHex-b28 LACKS!):
//       * Sound MoHex Bit128 H-Search at root + high-visit PV nodes (--hsearch)
//       * Sound Sync OR Concurrent Background CPU Negamax DFPN (--dfpn / --dfpn-async)
//         running simultaneously on CPU while RTX 4090 crunches batched neural evals!
// =============================================================================
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "pdec_v4_fused.cuh"

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wsign-compare"
#include "hex_core.h"
#include "hex_dfpn.h"
#include "hex_hsearch.h"
#include "hex_vc.h"
#include "hex_zobrist.h"
#pragma GCC diagnostic pop

namespace pdec4gpu {

enum WarmMode : int { kWarmNone = 0, kWarmGrand = 1, kWarmParent = 2 };

struct GpuMctsParams {
  // Core PUCT & GPU batching parameters (backward-compatible defaults)
  float c_puct = 0.8f;
  float fpu_reduction = 0.4f;
  bool exact_win_check = true;
  bool use_vc = false;
  WarmMode warm = kWarmParent;
  int warm_refresh = 6;
  bool reuse_tree = true;
  float vloss = 1.0f;
  int batch_size = 64;
  int max_nodes = 600000;
  int pool_cap = 262144;  // 262,144 FP32 states = 10.15 GB VRAM (use 131072 = 5.07 GB alongside katahex-opencl)
  bool pool_fp16 = false;
  bool async_pipeline = true;  // double-buffered 2-slot async GPU/CPU overlap (:asyncpipe / :syncpipe)
  bool cold_depth1 = false;    // force exact cold (Kp_cold, Kc_cold) eval at depth <= 1 (:cold_d1 / :nocold_d1)
  int kp_warm = -1;
  int kc_warm = -1;
  int Kp_cold = -1;
  int Kc_cold = -1;

  // Tier-1 KataHex-matched MCTS upgrades (all default OFF for 100% backward compatibility)
  bool use_capture_prune = false;
  bool use_dag = false;
  bool use_nn_cache = false;
  int nn_cache_bits = 15;             // 2^15 = 32,768 entries (~16.5 MB)
  bool use_dyn_cpuct = false;
  float cpuct_log = 0.45f;
  float cpuct_base = 500.0f;
  float cpuct_stdev_scale = 0.40f;
  float cpuct_stdev_prior = 0.40f;
  float cpuct_stdev_prior_wt = 2.0f;
  bool use_katago_fpu = false;
  float root_fpu_reduction = 0.25f;
  float katago_fpu_reduction = 0.40f;
  bool use_weighted_backup = false;
  float value_weight_exp = 0.25f;
  bool use_noise_pruning = true;
  bool use_lcb = false;
  float lcb_stdevs = 5.0f;
  float lcb_min_visit_prop = 0.15f;

  // Tier-2 Asymmetric Exact Hex Solvers (weapons KataHex-b28 LACKS!)
  bool use_hsearch = false;
  int hsearch_min_visits = 16;        // trigger internal H-Search when N >= this (0 = root only)
  int hsearch_max_ops = 12000;        // 4.93x faster H-Search (root uses >=24000)
  int hsearch_max_car = 14;           // 184-template carrier cap (root uses >=16)
  bool use_dfpn = false;
  bool dfpn_async = false;            // concurrent CPU DFPN thread alongside RTX 4090 batches!
  int dfpn_max_empty = 68;            // trigger DFPN when empty <= this (tiered <=5ms >44 empty)
  float dfpn_budget_frac = 0.08f;
  float dfpn_max_ms = 16.0f;
  int dfpn_max_nodes = 80000;

  // Tier-3 Heterogeneous Multi-Core CPU + RTX 4090 Exact Solver Pool (opt-in, default OFF!)
  bool use_hetero = false;            // :hetero / :nohetero (default OFF = 100% bit-identical!)
  int hetero_threads = 6;             // idle P-core worker threads (:ht=6)
  int hetero_pv_children = 8;         // top unproved root children & PV grandchildren solved concurrently
  int hetero_dfpn_nodes = 16000;      // per-job focused df-pn node slice on PV children/grandchildren
  float hetero_dfpn_ms = 18.0f;       // per-job focused df-pn wall-clock cap (ms)

  // Self-Play Exploration Hooks (default OFF = 0.0f -> 100% bit-identical in match play!)
  float dirichlet_alpha = 0.0f;
  float dirichlet_eps = 0.0f;
  uint64_t noise_seed = 0;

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

struct GpuSearchStats {
  int evals = 0;
  int cold_evals = 0;
  int warm_evals = 0;
  int sims = 0;
  int terminal_hits = 0;
  int vc_proofs = 0;
  int dag_hits = 0;
  int nn_cache_hits = 0;
  int hs_proofs = 0;
  int hs_must = 0;
  int dfpn_solved = 0;
  int hetero_proofs = 0;
  int hetero_prunes = 0;
  int batches = 0;
  double ms = 0.0;
  int best_visits = 0;
  float root_q = 0.0f;
};

struct RootDebugStats {
  int N = 0;
  float raw_v = 0.0f;
  float W = 0.0f;
  float W2 = 0.0f;
  float wsum = 0.0f;
  float wsq_sum = 0.0f;
  float mean_q = 0.0f;
  float mean_q2 = 0.0f;
  int8_t proven = 0;
  int8_t proven_win_move = -1;
};

struct EdgeDebugStats {
  uint8_t move = 0;
  uint8_t pruned = 0;
  float prior = 0.0f;
  int32_t edge_N = 0;
  int32_t child = -1;
  int32_t child_N = 0;
  uint8_t child_terminal = 0;
  int8_t child_proven = 0;
  uint8_t child_expanding = 0;
  float child_mean_q = 0.0f;
  float child_mean_q2 = 0.0f;
  float child_wsum = 0.0f;
  float child_wsq_sum = 0.0f;
};

// Shared colon-separated engine spec parser used by both hex_gtp_gpu and CPU unit tests.
inline bool ParseGpuMctsSpec(const std::string& spec, GpuMctsParams& p,
                             std::string& kind, std::string& path, std::string& label,
                             std::string* err = nullptr) {
  std::vector<std::string> f;
  {
    std::stringstream ss(spec);
    std::string x;
    while (std::getline(ss, x, ':')) f.push_back(x);
  }
  if (f.size() < 2) {
    if (err) *err = "bad engine spec '" + spec + "'";
    return false;
  }
  kind = f[0];
  path = f[1];
  if (kind != "pdec4" && kind != "pdec3" && kind != "b128" && kind != "s8") {
    if (err) *err = "unsupported kind '" + kind + "' (expected pdec4, s8, or b128)";
    return false;
  }
  if (kind == "b128") {
    p.warm = kWarmNone;
    p.pool_cap = 0;
  }
  label.clear();
  for (size_t i = 2; i < f.size(); ++i) {
    const std::string& t = f[i];
    if (t == "cold") p.warm = kWarmNone;
    else if (t == "grand") p.warm = kWarmGrand;
    else if (t == "parent") p.warm = kWarmParent;
    else if (t == "reuse") p.reuse_tree = true;
    else if (t == "noreuse") p.reuse_tree = false;
    else if (t == "vc") p.use_vc = true;
    else if (t == "novc") p.use_vc = false;
    else if (t == "cap") p.use_capture_prune = true;
    else if (t == "nocap") p.use_capture_prune = false;
    else if (t == "dag") p.use_dag = true;
    else if (t == "nodag") p.use_dag = false;
    else if (t == "nncache") p.use_nn_cache = true;
    else if (t == "nonncache") p.use_nn_cache = false;
    else if (t == "dyncpuct") p.use_dyn_cpuct = true;
    else if (t == "nodyncpuct") p.use_dyn_cpuct = false;
    else if (t == "kfpu") p.use_katago_fpu = true;
    else if (t == "nokfpu") p.use_katago_fpu = false;
    else if (t == "wback") p.use_weighted_backup = true;
    else if (t == "nowback") p.use_weighted_backup = false;
    else if (t == "lcb") p.use_lcb = true;
    else if (t == "nolcb") p.use_lcb = false;
    else if (t == "hsearch") p.use_hsearch = true;
    else if (t == "nohsearch") p.use_hsearch = false;
    else if (t == "dfpn") p.use_dfpn = true;
    else if (t == "nodfpn") { p.use_dfpn = false; p.dfpn_async = false; }
    else if (t == "dfpn_async") { p.use_dfpn = true; p.dfpn_async = true; }
    else if (t == "tier1") p.EnableTier1();
    else if (t == "tier2") p.EnableTier2();
    else if (t == "full") p.EnableFull();
    else if (t == "fp16pool") p.pool_fp16 = true;
    else if (t == "fp32pool") p.pool_fp16 = false;
    else if (t == "asyncpipe") p.async_pipeline = true;
    else if (t == "syncpipe") p.async_pipeline = false;
    else if (t == "cold_d1") p.cold_depth1 = true;
    else if (t == "nocold_d1") p.cold_depth1 = false;
    else if (t == "hetero") p.use_hetero = true;
    else if (t == "nohetero") p.use_hetero = false;
    else if (t.rfind("ht=", 0) == 0) p.hetero_threads = std::atoi(t.c_str() + 3);
    else if (t.rfind("hpv=", 0) == 0) p.hetero_pv_children = std::atoi(t.c_str() + 4);
    else if (t.rfind("k=", 0) == 0) p.kp_warm = std::atoi(t.c_str() + 2);
    else if (t.rfind("K=", 0) == 0) p.Kp_cold = std::atoi(t.c_str() + 2);
    else if (t.rfind("kp=", 0) == 0) p.kp_warm = std::atoi(t.c_str() + 3);
    else if (t.rfind("kc=", 0) == 0) p.kc_warm = std::atoi(t.c_str() + 3);
    else if (t.rfind("Kp=", 0) == 0) p.Kp_cold = std::atoi(t.c_str() + 3);
    else if (t.rfind("Kc=", 0) == 0) p.Kc_cold = std::atoi(t.c_str() + 3);
    else if (t.rfind("ref=", 0) == 0) p.warm_refresh = std::atoi(t.c_str() + 4);
    else if (t.rfind("batch=", 0) == 0) p.batch_size = std::atoi(t.c_str() + 6);
    else if (t.rfind("pool=", 0) == 0) p.pool_cap = std::atoi(t.c_str() + 5);
    else if (t.rfind("vloss=", 0) == 0) p.vloss = float(std::atof(t.c_str() + 6));
    else if (t.rfind("vl=", 0) == 0) p.vloss = float(std::atof(t.c_str() + 3));
    else if (t.rfind("cpuct=", 0) == 0) p.c_puct = float(std::atof(t.c_str() + 6));
    else if (t.rfind("fpu=", 0) == 0) p.fpu_reduction = float(std::atof(t.c_str() + 4));
    else if (t.rfind("kfpu_red=", 0) == 0) p.katago_fpu_reduction = float(std::atof(t.c_str() + 9));
    else if (t.rfind("rfpu_red=", 0) == 0) p.root_fpu_reduction = float(std::atof(t.c_str() + 9));
    else if (t.rfind("lcb_sd=", 0) == 0) p.lcb_stdevs = float(std::atof(t.c_str() + 7));
    else if (t.rfind("wback_exp=", 0) == 0) p.value_weight_exp = float(std::atof(t.c_str() + 10));
    else if (t.rfind("hs_vis=", 0) == 0) p.hsearch_min_visits = std::atoi(t.c_str() + 7);
    else if (t.rfind("dfpn_emp=", 0) == 0) p.dfpn_max_empty = std::atoi(t.c_str() + 9);
    else if (t.rfind("name=", 0) == 0) label = t.substr(5);
    else {
      if (err) *err = "bad spec field '" + t + "'";
      return false;
    }
  }
  if (label.empty()) label = spec;
  return true;
}

class GpuMctsEngine {
 public:
  GpuMctsEngine(std::unique_ptr<IGpuBatchEvaluator> gpu, GpuMctsParams p, std::string name)
      : gpu_(std::move(gpu)), p_(p), name_(std::move(name)) {
    const auto& meta = gpu_->Meta();
    if (p_.Kp_cold <= 0) p_.Kp_cold = meta.K_pde;
    if (p_.Kc_cold <= 0) p_.Kc_cold = meta.K_cat;
    if (p_.kp_warm <= 0) p_.kp_warm = meta.Kw_pde;
    if (p_.kc_warm <= 0) p_.kc_warm = meta.Kw_cat;
    p_.batch_size = std::max(1, std::min(p_.batch_size, 512));
    p_.vloss = std::max(0.0f, p_.vloss);
    if (meta.state_channels > 148) {
      // Strip-7 ExactXAXB ([S, X_A, X_B] = 260 ch): X_A & X_B live in FP16 in SMEM ->
      // FP16 X pool has 0 extra error (71.6 KiB/node; cap 262k -> 131,072 = 8.74 GiB <= 24 GiB!).
      p_.pool_fp16 = true;
      if (p_.pool_cap > 131072) p_.pool_cap = 131072;
    }

    if (p_.warm != kWarmNone && p_.pool_cap > 0) {
      gpu_->AllocStatePool(p_.pool_cap, p_.pool_fp16);
      used_sid_.assign(static_cast<size_t>(p_.pool_cap), 0);
      free_sids_.reserve(static_cast<size_t>(p_.pool_cap));
    }

    // Pre-reserve tree storage ONCE to eliminate mid-move reallocations!
    const size_t n_res = std::min<size_t>(static_cast<size_t>(std::max(1024, p_.max_nodes)), 262144);
    const size_t e_res = std::min<size_t>(n_res * 60, 16000000);
    nodes_.reserve(n_res);
    edges_.reserve(e_res);
    if (p_.reuse_tree) {
      nn_tmp_.reserve(n_res);
      ne_tmp_.reserve(e_res);
      old_to_new_.reserve(n_res);
    }
    q_old_tmp_.reserve(n_res);
    if (p_.use_weighted_backup) {
      recomp_mark_.reserve(n_res);
      dirty_by_depth_.resize(128);
    }

    for (int s = 0; s < 2; ++s) {
      slot_leaves_[s].resize(static_cast<size_t>(p_.batch_size));
    }
    warm_q_.resize(static_cast<size_t>(p_.batch_size));
    cold_q_.resize(static_cast<size_t>(p_.batch_size));
    warm_cnt_ = 0;
    cold_cnt_ = 0;
    warm_ct_.resize(static_cast<size_t>(p_.batch_size) * hexm::kHN);
    cold_ct_.resize(static_cast<size_t>(p_.batch_size) * hexm::kHN);
    warm_tk_.resize(static_cast<size_t>(p_.batch_size));
    cold_tk_.resize(static_cast<size_t>(p_.batch_size));

    InitCachesAndSolvers();
    Warmup();
  }

  ~GpuMctsEngine() {
    if (async_dfpn_) async_dfpn_->Cancel();
    if (hetero_pool_) hetero_pool_->Shutdown();
  }

  GpuMctsEngine(const GpuMctsEngine&) = delete;
  GpuMctsEngine& operator=(const GpuMctsEngine&) = delete;

  const char* Name() const { return name_.c_str(); }
  const GpuMctsParams& Params() const { return p_; }
  IGpuBatchEvaluator* Gpu() { return gpu_.get(); }

  void ConfigureSelfPlayNoise(float alpha, float eps, uint64_t seed) {
    p_.dirichlet_alpha = alpha;
    p_.dirichlet_eps = eps;
    p_.noise_seed = seed;
  }

  struct RootSelfPlayInfo {
    float pi_canon[hexm::kHN]{};
    float q_root = 0.0f;
    int8_t proven = 0;          // +1 STM proven win, -1 STM proven loss, 0 unproven
    int8_t proven_win_move = -1;
    int root_visits = 0;
    int best_move = -1;
  };

  // Read-only self-play target extractor called immediately after Search().
  bool ExtractRootSelfPlayInfo(const hexm::HexBoard& board, int chosen_move,
                               RootSelfPlayInfo& out) const {
    out = RootSelfPlayInfo{};
    out.best_move = chosen_move;
    if (nodes_.empty()) return false;
    const Node& r = nodes_[0];
    int8_t prov = r.proven;
    int8_t prov_mv = r.proven_win_move;
    if (prov == 0 && last_root_exact_proved_ != 0) {
      prov = last_root_exact_proved_;
      if (prov > 0) prov_mv = last_root_exact_win_mv_;
    }
    out.proven = prov;
    out.proven_win_move = prov_mv;
    out.q_root = (prov > 0) ? 1.0f : ((prov < 0) ? -1.0f : std::clamp(r.MeanQ(), -1.0f, 1.0f));

    if (prov > 0) {
      const int wmv = (prov_mv >= 0 && board.Legal(int(prov_mv))) ? int(prov_mv) : chosen_move;
      if (wmv >= 0 && board.Legal(wmv)) {
        out.pi_canon[board.RawToCanon(wmv)] = 1.0f;
        out.root_visits = std::max(1, r.N);
        out.best_move = wmv;
        return true;
      }
    }

    // Collect visit distribution across live non-losing edges (fallback to all live visits, then priors).
    double sum_nonloss = 0.0, sum_all = 0.0;
    int tot_vis = 0;
    for (int e = r.first_edge; e < r.first_edge + r.n_edges; ++e) {
      const Edge& ed = edges_[static_cast<size_t>(e)];
      if (ed.pruned || !board.Legal(int(ed.move))) continue;
      if (ed.edge_N <= 0) continue;
      const int ch = ed.child;
      const bool opp_wins = (ch >= 0 && ch < int(nodes_.size()) && nodes_[static_cast<size_t>(ch)].proven > 0);
      sum_all += double(ed.edge_N);
      tot_vis += ed.edge_N;
      if (!opp_wins) sum_nonloss += double(ed.edge_N);
    }
    out.root_visits = (tot_vis > 0) ? tot_vis : std::max(1, r.N);

    if (sum_nonloss > 0.0 || sum_all > 0.0) {
      const bool skip_loss = (sum_nonloss > 0.0);
      const double inv = 1.0 / (skip_loss ? sum_nonloss : sum_all);
      for (int e = r.first_edge; e < r.first_edge + r.n_edges; ++e) {
        const Edge& ed = edges_[static_cast<size_t>(e)];
        if (ed.pruned || !board.Legal(int(ed.move)) || ed.edge_N <= 0) continue;
        const int ch = ed.child;
        const bool opp_wins = (ch >= 0 && ch < int(nodes_.size()) && nodes_[static_cast<size_t>(ch)].proven > 0);
        if (skip_loss && opp_wins) continue;
        out.pi_canon[board.RawToCanon(int(ed.move))] = float(double(ed.edge_N) * inv);
      }
      return true;
    }

    // Fallback: normalized legal priors (or chosen_move one-hot if empty).
    double psum = 0.0;
    for (int e = r.first_edge; e < r.first_edge + r.n_edges; ++e) {
      const Edge& ed = edges_[static_cast<size_t>(e)];
      if (ed.pruned || !board.Legal(int(ed.move))) continue;
      psum += double(std::max(0.0f, ed.prior));
    }
    if (psum > 1e-12) {
      const double inv = 1.0 / psum;
      for (int e = r.first_edge; e < r.first_edge + r.n_edges; ++e) {
        const Edge& ed = edges_[static_cast<size_t>(e)];
        if (ed.pruned || !board.Legal(int(ed.move))) continue;
        out.pi_canon[board.RawToCanon(int(ed.move))] = float(double(std::max(0.0f, ed.prior)) * inv);
      }
      return true;
    }
    if (chosen_move >= 0 && board.Legal(chosen_move)) {
      out.pi_canon[board.RawToCanon(chosen_move)] = 1.0f;
      return true;
    }
    return false;
  }

  // Temperature-scaled root move sampler for opening diversity (always plays proven win immediately!).
  int SampleRootMoveTemp(const hexm::HexBoard& board, float temp, uint64_t& rng_state,
                         int fallback_move) const {
    if (nodes_.empty() || temp <= 1e-3f) return fallback_move;
    const Node& r = nodes_[0];
    if (r.proven > 0 || last_root_exact_proved_ > 0) return fallback_move;
    int mvs[hexm::kHN];
    double wts[hexm::kHN];
    int cnt = 0;
    double wsum = 0.0;
    int max_n = 0;
    for (int e = r.first_edge; e < r.first_edge + r.n_edges; ++e) {
      const Edge& ed = edges_[static_cast<size_t>(e)];
      if (ed.pruned || ed.edge_N <= 0 || !board.Legal(int(ed.move))) continue;
      const int ch = ed.child;
      if (ch >= 0 && ch < int(nodes_.size())) {
        if (nodes_[static_cast<size_t>(ch)].terminal || nodes_[static_cast<size_t>(ch)].proven < 0) {
          return int(ed.move);  // immediate winning move!
        }
        if (nodes_[static_cast<size_t>(ch)].proven > 0) continue;  // never sample proven blunder!
      }
      if (ed.edge_N > max_n) max_n = ed.edge_N;
    }
    if (max_n <= 0) return fallback_move;
    const double inv_t = 1.0 / double(temp);
    for (int e = r.first_edge; e < r.first_edge + r.n_edges; ++e) {
      const Edge& ed = edges_[static_cast<size_t>(e)];
      if (ed.pruned || ed.edge_N <= 0 || !board.Legal(int(ed.move))) continue;
      const int ch = ed.child;
      if (ch >= 0 && ch < int(nodes_.size()) && nodes_[static_cast<size_t>(ch)].proven > 0) continue;
      const double w = std::pow(double(ed.edge_N) / double(max_n), inv_t);
      mvs[cnt] = int(ed.move);
      wts[cnt] = w;
      wsum += w;
      ++cnt;
    }
    if (cnt <= 1 || wsum <= 0.0) return fallback_move;
    rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
    const double u = double(rng_state >> 11) * (1.0 / 9007199254740992.0) * wsum;
    double acc = 0.0;
    for (int i = 0; i < cnt; ++i) {
      acc += wts[i];
      if (u <= acc) return mvs[i];
    }
    return mvs[cnt - 1];
  }

  void NewGame() {
    if (async_dfpn_) async_dfpn_->Cancel();
    if (hetero_pool_) {
      hetero_pool_->EndMove();
      hetero_pool_->ClearAllTT();
    }
    have_tree_ = false;
    have_saved_gp_ = false;
    nodes_.clear();
    edges_.clear();
    ResetPool();
    ResetProbSlots();
    ClearDag();
    ClearNNCache();
    if (dfpn_) dfpn_->ClearTT();
    if (async_dfpn_) async_dfpn_->ClearTT();
  }

  // Diagnostic invariant check (used by CPU soundness/integration tests).
  // Returns true iff zero vloss leaks, zero pool-slot leaks, and all stats are finite.
  bool VerifyPostSearchInvariants(std::string* err = nullptr) const {
    for (size_t i = 0; i < nodes_.size(); ++i) {
      const Node& n = nodes_[i];
      if (n.vloss_cnt != 0) {
        if (err) *err = "vloss_cnt != 0 at node " + std::to_string(i);
        return false;
      }
      if (!n.expanding) {
        if (!std::isfinite(n.raw_v) || !std::isfinite(n.W) || !std::isfinite(n.W2) ||
            !std::isfinite(n.wsum) || !std::isfinite(n.wsq_sum) ||
            n.wsum < 0.0f || n.wsq_sum < 0.0f) {
          if (err) *err = "non-finite or negative stats at node " + std::to_string(i);
          return false;
        }
        if (n.N > 0 && (n.wsum <= 0.0f || n.wsq_sum <= 0.0f)) {
          if (err) *err = "zero weight on visited node " + std::to_string(i);
          return false;
        }
        if (n.max_child_idx == -3) {
          if (n.n_edges != 0 || n.first_edge < 0 || n.first_edge >= next_pslot_) {
            if (err) *err = "invalid lazy leaf prob slot at node " + std::to_string(i);
            return false;
          }
        } else if (n.max_child_idx == -2) {
          for (int loc = 0; loc < int(n.n_edges); ++loc) {
            if (edges_[static_cast<size_t>(n.first_edge + loc)].child >= 0) {
              if (err) *err = "unsorted node has child at node " + std::to_string(i);
              return false;
            }
          }
        } else {
          float prev_p = 1e30f;
          for (int loc = 0; loc < int(n.n_edges); ++loc) {
            const Edge& ed = edges_[static_cast<size_t>(n.first_edge + loc)];
            if (ed.child >= 0 && loc > int(n.max_child_idx)) {
              if (err) *err = "max_child_idx invariant violated at node " + std::to_string(i);
              return false;
            }
            if (!ed.pruned) {
              if (ed.prior > prev_p + 1e-7f) {
                if (err) *err = "edges prior order invariant violated at node " + std::to_string(i);
                return false;
              }
              prev_p = ed.prior;
            }
          }
        }
      }
    }
    for (size_t e = 0; e < edges_.size(); ++e) {
      if (!std::isfinite(edges_[e].prior) || edges_[e].prior < 0.0f) {
        if (err) *err = "invalid prior at edge " + std::to_string(e);
        return false;
      }
    }
    if (p_.warm != kWarmNone && p_.pool_cap > 0 && next_sid_ > 0) {
      std::vector<uint8_t> seen(static_cast<size_t>(next_sid_), 0);
      int live = 0;
      for (const auto& n : nodes_) {
        if (n.expanding) continue;
        if (n.state >= 0) {
          if (n.state >= next_sid_ || seen[static_cast<size_t>(n.state)]) {
            if (err) *err = "duplicate or oob live sid " + std::to_string(n.state);
            return false;
          }
          seen[static_cast<size_t>(n.state)] = 1;
          ++live;
        }
        if (n.gp_state_for_children >= 0) {
          if (n.gp_state_for_children >= next_sid_ || seen[static_cast<size_t>(n.gp_state_for_children)]) {
            if (err) *err = "duplicate or oob gp sid";
            return false;
          }
          seen[static_cast<size_t>(n.gp_state_for_children)] = 1;
          ++live;
        }
      }
      for (int s : free_sids_) {
        if (s < 0 || s >= next_sid_ || seen[static_cast<size_t>(s)]) {
          if (err) *err = "duplicate or oob free sid " + std::to_string(s);
          return false;
        }
        seen[static_cast<size_t>(s)] = 1;
        ++live;
      }
      if (live != next_sid_) {
        if (err) *err = "pool slot leak: accounted=" + std::to_string(live) + " next_sid=" + std::to_string(next_sid_);
        return false;
      }
    }
    if (next_pslot_ > 0) {
      std::vector<uint8_t> seen_p(static_cast<size_t>(next_pslot_), 0);
      int live_p = 0;
      for (const auto& n : nodes_) {
        if (n.expanding || n.max_child_idx != -3) continue;
        if (n.first_edge < 0 || n.first_edge >= next_pslot_ || seen_p[static_cast<size_t>(n.first_edge)]) {
          if (err) *err = "duplicate or oob live pslot " + std::to_string(n.first_edge);
          return false;
        }
        seen_p[static_cast<size_t>(n.first_edge)] = 1;
        ++live_p;
      }
      for (int ps : free_pslots_) {
        if (ps < 0 || ps >= next_pslot_ || seen_p[static_cast<size_t>(ps)]) {
          if (err) *err = "duplicate or oob free pslot " + std::to_string(ps);
          return false;
        }
        seen_p[static_cast<size_t>(ps)] = 1;
        ++live_p;
      }
      if (live_p != next_pslot_) {
        if (err) *err = "lazy leaf pslot leak: accounted=" + std::to_string(live_p) + " next_pslot=" + std::to_string(next_pslot_);
        return false;
      }
    }
    return true;
  }

  // Read-only diagnostic accessors for exact unit testing of kfpu / wback / lcb.
  bool GetNodeDebugStats(int ni, RootDebugStats& out, std::vector<EdgeDebugStats>& edges_out) const {
    if (ni < 0 || ni >= int(nodes_.size())) return false;
    const Node& n = nodes_[static_cast<size_t>(ni)];
    out.N = n.N;
    out.raw_v = n.raw_v;
    out.W = n.W;
    out.W2 = n.W2;
    out.wsum = n.wsum;
    out.wsq_sum = n.wsq_sum;
    out.mean_q = n.MeanQ();
    out.mean_q2 = n.MeanQ2();
    out.proven = n.proven;
    out.proven_win_move = n.proven_win_move;
    edges_out.clear();
    edges_out.reserve(static_cast<size_t>(std::max<int16_t>(0, n.n_edges)));
    for (int e = n.first_edge; e < n.first_edge + n.n_edges; ++e) {
      const Edge& ed = edges_[static_cast<size_t>(e)];
      EdgeDebugStats es{};
      es.move = ed.move;
      es.pruned = ed.pruned;
      es.prior = ed.prior;
      es.edge_N = ed.edge_N;
      es.child = ed.child;
      if (ed.child >= 0 && ed.child < int(nodes_.size())) {
        const Node& c = nodes_[static_cast<size_t>(ed.child)];
        es.child_N = c.N;
        es.child_terminal = c.terminal;
        es.child_proven = c.proven;
        es.child_expanding = c.expanding;
        es.child_mean_q = c.MeanQ();
        es.child_mean_q2 = c.MeanQ2();
        es.child_wsum = c.wsum;
        es.child_wsq_sum = c.wsq_sum;
      }
      edges_out.push_back(es);
    }
    return true;
  }

  bool DebugComputeExploreAndFpu(int ni, float& explore_scale, float& fpu) const {
    if (ni < 0 || ni >= int(nodes_.size())) return false;
    ComputeExploreAndFpu(ni, ni == 0, explore_scale, fpu);
    return true;
  }

  int Search(const hexm::HexBoard& board, const hexm::HexBoard* prev,
             double budget_ms, GpuSearchStats& st, int max_sims = 0) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    // Reserve 1.5 ms margin so in-flight GPU drain + move choice finishes strictly <= budget_ms!
    const double safe_ms = (max_sims > 0) ? 1e9 : std::max(0.5, budget_ms - 1.5);
    const auto deadline = t0 + std::chrono::microseconds(static_cast<int64_t>(safe_ms * 1000.0));
    st = GpuSearchStats{};
    root_n_must_ = 0;
    last_root_exact_proved_ = 0;
    last_root_exact_win_mv_ = -1;

    bool reused = false;
    if (p_.reuse_tree && have_tree_ && !nodes_.empty()) {
      reused = TryReuseSubtree(board);
    }
    if (!reused) {
      nodes_.clear();
      edges_.clear();
      ResetPool();
      ResetProbSlots();
      ClearDag();
      root_board_ = board;
      nodes_.push_back(Node{});
      nodes_[0].hash = hexm::ComputeBoardHash(root_board_);
      if (p_.use_dag) DagInsert(nodes_[0].hash, 0);

      int q_state = -1;
      if (p_.warm == kWarmGrand && p_.pool_cap > 0) {
        if (prev && have_saved_gp_ && SameBoard(saved_gp_board_, *prev)) {
          q_state = AllocSid();
          if (q_state >= 0) gpu_->UploadPoolState(q_state, saved_gp_state_.data());
        } else if (prev && prev->winner == 0) {
          q_state = AllocSid();
          if (q_state >= 0) {
            prev->Canon(gpu_->GetSlotCtBuf(0));
            gpu_->GetSlotTaskBuf(0)[0] = BatchTask{-1, q_state, uint8_t(p_.Kp_cold), uint8_t(p_.Kc_cold), 0, 0};
            gpu_->SubmitTreeBatchAsync(0, 1, true);
            gpu_->WaitTreeBatch(0);
            ++st.evals;
            ++st.cold_evals;
            ++st.batches;
          }
        }
      }
      ExpandRoot(root_board_, st);
      nodes_[0].gp_state_for_children = q_state;
    } else {
      root_board_ = board;
      if (p_.use_hsearch && !(nodes_[0].hs_done & 0x01) && nodes_[0].proven == 0) {
        RunRootHSearchOnReused(st);
      }
      if (p_.cold_depth1 && nodes_[0].proven == 0 && !nodes_[0].terminal) {
        RefreshReusedColdDepth1(st);
      }
      if (p_.warm == kWarmParent && p_.warm_refresh > 0 &&
          nodes_[0].warm_hops >= p_.warm_refresh && p_.pool_cap > 0) {
        int sid = (nodes_[0].state >= 0) ? nodes_[0].state : AllocSid();
        if (sid >= 0) {
          root_board_.Canon(gpu_->GetSlotCtBuf(0));
          gpu_->GetSlotTaskBuf(0)[0] = BatchTask{-1, sid, uint8_t(p_.Kp_cold), uint8_t(p_.Kc_cold), 0, 0};
          gpu_->SubmitTreeBatchAsync(0, 1, true);
          gpu_->WaitTreeBatch(0);
          nodes_[0].state = sid;
          nodes_[0].warm_hops = 0;
          ++st.evals;
          ++st.cold_evals;
          ++st.batches;
        }
      }
    }

    if (p_.dirichlet_eps > 0.0f && p_.dirichlet_alpha > 0.0f &&
        nodes_[0].proven == 0 && !nodes_[0].terminal && nodes_[0].n_edges > 1) {
      ApplyRootDirichletNoise();
    }

    // ---- Tier-2 / Tier-3 Exact CPU Solvers (Sync/Async DFPN OR Multi-Core :hetero Pool!) ----
    bool async_started = false;
    bool hetero_started = false;
    if (p_.use_hetero && hetero_pool_ && nodes_[0].proven == 0 && root_board_.winner == 0) {
      ++hetero_move_gen_;
      std::memset(hetero_root_mv_sent_, 0, sizeof(hetero_root_mv_sent_));
      hetero_pv_sent_.clear();
      hetero_batches_since_pv_ = 0;
      hetero_pool_->BeginMove(hetero_move_gen_);
      hetero_started = true;
      const double h_rem_ms = (max_sims > 0) ? 200.0 : std::max(1.0, safe_ms * 0.90);
      DispatchInitialHeteroJobs(h_rem_ms);
    } else if (p_.use_dfpn && nodes_[0].proven == 0 && root_board_.winner == 0) {
      const int n_empty = hexm::kHN - int(root_board_.n_stones);
      const bool should_dfpn = (n_empty <= p_.dfpn_max_empty) || (root_n_must_ > 0 && root_n_must_ <= 12);
      if (should_dfpn) {
        if (!p_.dfpn_async && dfpn_) {
          const bool tight_endgame = (n_empty <= 44) || (root_n_must_ > 0 && root_n_must_ <= 12);
          const double slice_ms =
              (max_sims > 0)
                  ? (tight_endgame ? double(p_.dfpn_max_ms) : std::min<double>(5.0, double(p_.dfpn_max_ms)))
                  : (tight_endgame ? std::min<double>(p_.dfpn_max_ms, budget_ms * p_.dfpn_budget_frac)
                                   : std::min<double>(5.0, budget_ms * 0.03));
          const hexm::DfpnResult dr = dfpn_->Solve(root_board_, slice_ms, p_.dfpn_max_nodes);
          if (dr.outcome == hexm::kDfpnWin && dr.win_move >= 0 && root_board_.Legal(dr.win_move)) {
            last_root_exact_proved_ = 1;
            last_root_exact_win_mv_ = int8_t(dr.win_move);
            ++st.dfpn_solved;
            st.best_visits = 1;
            st.root_q = 1.0f;
            have_saved_gp_ = false;
            have_tree_ = false;
            st.ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            return dr.win_move;
          }
          if (dr.outcome == hexm::kDfpnLoss) {
            last_root_exact_proved_ = -1;
            ++st.dfpn_solved;
          } else {
            HarvestDfpnRootTT(*dfpn_);
          }
        } else if (p_.dfpn_async && async_dfpn_) {
          const double a_ms = (max_sims > 0) ? 200.0 : std::max(1.0, safe_ms * 0.92);
          async_dfpn_->Start(root_board_, a_ms, p_.dfpn_max_nodes * 4);
          async_started = true;
        }
      }
    }

    int async_win_move = -1;
    if (nodes_[0].proven == 0) {
      RunSegregatedBatchedLoop(deadline, max_sims, st, async_started, hetero_started, async_win_move);
    }

    if (hetero_started && hetero_pool_) {
      hetero_pool_->EndMove();
      HarvestHeteroResults(st, async_win_move);
      const int hw = hetero_pool_->RootWinMove();
      if (async_win_move < 0 && hw >= 0 && root_board_.Legal(hw)) async_win_move = hw;
      if (p_.use_weighted_backup) FlushDirtyWeightedStats();
      if (async_win_move >= 0 && root_board_.Legal(async_win_move)) {
        last_root_exact_proved_ = 1;
        last_root_exact_win_mv_ = int8_t(async_win_move);
        ++st.dfpn_solved;
        st.best_visits = std::max(1, st.best_visits);
        st.root_q = 1.0f;
        have_saved_gp_ = false;
        have_tree_ = p_.reuse_tree;
        st.ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return async_win_move;
      }
    }

    if (async_started && async_dfpn_) {
      if (async_win_move < 0 && async_dfpn_->Done() && async_dfpn_->Outcome() == hexm::kDfpnWin) {
        const int wm = async_dfpn_->WinMove();
        if (wm >= 0 && root_board_.Legal(wm)) async_win_move = wm;
      }
      async_dfpn_->Cancel();
      if (async_win_move >= 0) {
        last_root_exact_proved_ = 1;
        last_root_exact_win_mv_ = int8_t(async_win_move);
        ++st.dfpn_solved;
        st.best_visits = std::max(1, st.best_visits);
        st.root_q = 1.0f;
        have_saved_gp_ = false;
        have_tree_ = p_.reuse_tree;
        st.ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return async_win_move;
      }
      if (async_dfpn_->Done() && async_dfpn_->Outcome() == hexm::kDfpnLoss) {
        last_root_exact_proved_ = -1;
        ++st.dfpn_solved;
      }
      // Harvest any individually proven-winning or proven-losing root moves from background TT!
      if (nodes_[0].proven == 0) HarvestDfpnRootTT(async_dfpn_->Solver());
    }

    // ---- Choose Move: Tier 2 (proven win) > Tier 1 (live: LCB or max visits) > Tier 0 (proven loss) ----
    if (nodes_[0].proven > 0 && nodes_[0].proven_win_move >= 0 &&
        root_board_.Legal(int(nodes_[0].proven_win_move))) {
      const int move = int(nodes_[0].proven_win_move);
      st.best_visits = std::max(1, nodes_[0].N);
      st.root_q = 1.0f;
      have_saved_gp_ = false;
      have_tree_ = p_.reuse_tree;
      st.ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
      return move;
    }

    int best_visits = 0;
    const int best = SelectRootMove(best_visits);
    const int move = (best >= 0) ? int(edges_[best].move) : FindFirstEmpty(root_board_);
    st.best_visits = best_visits;
    st.root_q = nodes_[0].MeanQ();

    have_saved_gp_ = false;
    if (p_.warm == kWarmGrand && best >= 0) {
      const int ch = edges_[best].child;
      if (ch >= 0 && nodes_[ch].state >= 0) {
        saved_gp_state_.resize(static_cast<size_t>(gpu_->StateFloats(11)));
        gpu_->DownloadPoolState(nodes_[ch].state, saved_gp_state_.data());
        saved_gp_board_ = root_board_;
        saved_gp_board_.Play(move);
        have_saved_gp_ = true;
      }
    }
    have_tree_ = p_.reuse_tree;
    st.ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return move;
  }

 private:
  struct Node {
    hexm::Hash128 hash{};
    int32_t first_edge = 0;
    int16_t n_edges = 0;
    uint8_t terminal = 0;
    int8_t proven = 0;       // +1: STM wins, -1: STM loses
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
    int16_t max_child_idx = -1;  // fits existing 2B trailing pad -> exact 64B cache line!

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
    uint8_t pruned;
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
    float probs[hexm::kHN]{};
    uint32_t gen = 0;
  };

  struct PendingLeaf {
    int32_t child = -1;
    int32_t parent_edge = -1;
    int32_t dst_sid = -1;
    int16_t parent_hops = 0;
    uint8_t path_len = 0;
    uint8_t did_warm = 0;
    uint8_t use_mask = 0;
    uint8_t to_move = 0;
    hexm::Hash128 canon_h{};
    int32_t path[hexm::kHN + 1];
    int32_t path_edges[hexm::kHN];
    uint8_t cell[hexm::kHN];
    uint8_t mask[hexm::kHN];
  };

  static const uint8_t* TransTable() {
    static const struct Init {
      uint8_t t[hexm::kHN];
      Init() {
        for (int sq = 0; sq < hexm::kHN; ++sq) t[sq] = uint8_t(hexm::Transpose(sq));
      }
    } kInit;
    return kInit.t;
  }

  static inline void CanonFromCells(const uint8_t cell[hexm::kHN], uint8_t to_move, uint8_t ct[hexm::kHN]) {
    if (to_move == hexm::kBlack) {
      for (int sq = 0; sq < hexm::kHN; ++sq) {
        const uint8_t v = cell[sq];
        ct[sq] = (v == hexm::kEmpty) ? 2 : ((v == hexm::kBlack) ? 0 : 1);
      }
    } else {
      const uint8_t* __restrict tr = TransTable();
      for (int sq = 0; sq < hexm::kHN; ++sq) {
        const uint8_t v = cell[sq];
        ct[tr[sq]] = (v == hexm::kEmpty) ? 2 : ((v == hexm::kWhite) ? 0 : 1);
      }
    }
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
    if (p_.use_hetero) {
      const int ht = std::clamp(p_.hetero_threads, 1, 12);
      hexm::DfpnConfig dcfg;
      dcfg.tt_bits = 18;
      dcfg.max_nodes = p_.hetero_dfpn_nodes;
      dcfg.use_hsearch = true;
      dcfg.use_capture_prune = true;
      hetero_pool_ = std::make_unique<HeteroCpuSolverPool>(ht, dcfg);
    } else if (p_.use_dfpn) {
      hexm::DfpnConfig dcfg;
      dcfg.tt_bits = 18;
      dcfg.max_nodes = p_.dfpn_max_nodes;
      dcfg.use_hsearch = true;
      dcfg.use_capture_prune = true;
      if (p_.dfpn_async) async_dfpn_ = std::make_unique<hexm::AsyncDfpnSolver>(dcfg);
      else dfpn_ = std::make_unique<hexm::DfpnSolver>(dcfg);
    }
  }

  void Warmup() {
    std::memset(gpu_->GetSlotCtBuf(0), 2, hexm::kHN);
    gpu_->GetSlotTaskBuf(0)[0] = BatchTask{-1, -1, uint8_t(p_.kp_warm), uint8_t(p_.kc_warm), 0, 0};
    gpu_->SubmitTreeBatchAsync(0, 1, true);
    gpu_->WaitTreeBatch(0);
  }

  static bool SameBoard(const hexm::HexBoard& a, const hexm::HexBoard& b) {
    return a.to_move == b.to_move && std::memcmp(a.cell, b.cell, hexm::kHN) == 0;
  }

  static int FindFirstEmpty(const hexm::HexBoard& b) {
    for (int sq = 0; sq < hexm::kHN; ++sq) {
      if (b.cell[sq] == hexm::kEmpty) return sq;
    }
    return 0;
  }

  void ResetPool() {
    next_sid_ = 0;
    free_sids_.clear();
  }

  void ResetProbSlots() {
    next_pslot_ = 0;
    free_pslots_.clear();
  }

  int AllocProbSlot(const float* pr) {
    int id;
    if (!free_pslots_.empty()) {
      id = free_pslots_.back();
      free_pslots_.pop_back();
    } else {
      id = next_pslot_++;
      const size_t need = static_cast<size_t>(next_pslot_) * hexm::kHN;
      if (need > leaf_probs_.size()) {
        const size_t new_cap = std::max<size_t>(need, std::max<size_t>(leaf_probs_.size() * 2, 16384 * hexm::kHN));
        leaf_probs_.resize(new_cap);
      }
    }
    std::memcpy(leaf_probs_.data() + static_cast<size_t>(id) * hexm::kHN, pr, sizeof(float) * hexm::kHN);
    return id;
  }

  void FreeProbSlot(int id) {
    if (id >= 0) free_pslots_.push_back(id);
  }

  int AllocSid() {
    if (p_.warm == kWarmNone || p_.pool_cap <= 0) return -1;
    if (!free_sids_.empty()) {
      const int sid = free_sids_.back();
      free_sids_.pop_back();
      return sid;
    }
    if (next_sid_ < p_.pool_cap) return next_sid_++;
    return -1;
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

  int DagFind(const hexm::Hash128& h) const {
    if (!p_.use_dag || dag_buckets_.empty()) return -1;
    size_t idx = size_t(h.h0) & dag_mask_;
    while (dag_buckets_[idx].gen == dag_gen_) {
      if (dag_buckets_[idx].h0 == h.h0 && dag_buckets_[idx].h1 == h.h1) return dag_buckets_[idx].node;
      idx = (idx + 1) & dag_mask_;
    }
    return -1;
  }

  void DagInsert(const hexm::Hash128& h, int node_idx) {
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

  bool NNCacheLookup(const hexm::Hash128& ch, float& out_v, const float*& out_probs) const {
    if (!p_.use_nn_cache || nn_cache_.empty()) return false;
    const NNCacheEntry& e = nn_cache_[size_t(ch.h0) & nn_cache_mask_];
    if (e.gen == nn_cache_gen_ && e.h0 == ch.h0 && e.h1 == ch.h1) {
      out_v = e.value;
      out_probs = e.probs;
      return true;
    }
    return false;
  }

  void NNCacheStore(const hexm::Hash128& ch, float v, const float* probs) {
    if (!p_.use_nn_cache || nn_cache_.empty()) return;
    NNCacheEntry& e = nn_cache_[size_t(ch.h0) & nn_cache_mask_];
    e.h0 = ch.h0;
    e.h1 = ch.h1;
    e.value = v;
    std::memcpy(e.probs, probs, sizeof(float) * hexm::kHN);
    e.gen = nn_cache_gen_;
  }

  // ---- Sound Must-Play-Aware Iterative Inferior + Opp-Vulnerable + Acyclic Me-Dominated Filter ----
  void BuildAllowedMask(const hexm::HexBoard& b, const uint8_t* must_mask,
                        uint8_t out_mask[hexm::kHN], bool& use_mask) const {
    use_mask = (must_mask != nullptr);
    if (must_mask) std::memcpy(out_mask, must_mask, hexm::kHN);

    if (!p_.use_capture_prune && !(p_.use_vc && !must_mask)) return;

    uint8_t pruned[hexm::kHN] = {};
    int pruned_cnt = 0;
    if (!p_.use_capture_prune) {
      pruned_cnt = hexm::FindDeadCells(b, pruned);
    } else {
      pruned_cnt = hexm::FindInferiorPrunableCells(b, must_mask, pruned);
    }

    if (pruned_cnt > 0) {
      int live = 0;
      uint8_t tmp[hexm::kHN];
      for (int sq = 0; sq < hexm::kHN; ++sq) {
        const bool ok = (b.cell[sq] == hexm::kEmpty) && (!must_mask || must_mask[sq]) && !pruned[sq];
        tmp[sq] = ok ? 1 : 0;
        live += tmp[sq];
      }
      if (live > 0) {
        std::memcpy(out_mask, tmp, hexm::kHN);
        use_mask = true;
      }
    }
  }

  // Zero-expf edge population directly from GPU-computed masked probabilities.
  // Defers prior sorting until first SelectEdgeMt(ni) (max_child_idx == -2) so
  // the ~80% of nodes that remain leaves never pay sort overhead!
  static inline uint64_t PackPriorKey(float pr, uint8_t sq, uint8_t pruned) {
    const float p = (pr > 0.f) ? pr : 0.f;
    uint32_t bits = 0;
    std::memcpy(&bits, &p, 4);
    return (uint64_t(bits) << 32) | (uint64_t(255u - sq) << 8) | uint64_t(pruned);
  }

  void SortNodeEdges(int ni) {
    Node& n = nodes_[ni];
    const int cnt = int(n.n_edges);
    if (cnt > 1) {
      uint64_t keys[hexm::kHN];
      Edge* ep = edges_.data() + n.first_edge;
      for (int i = 0; i < cnt; ++i) {
        keys[i] = PackPriorKey(ep[i].prior, ep[i].move, ep[i].pruned);
      }
      std::sort(keys, keys + cnt, std::greater<uint64_t>());
      for (int i = 0; i < cnt; ++i) {
        const uint32_t bits = uint32_t(keys[i] >> 32);
        float pr = 0.f;
        std::memcpy(&pr, &bits, 4);
        const uint8_t sq = uint8_t(255u - ((keys[i] >> 8) & 0xFFu));
        const uint8_t pruned = uint8_t(keys[i] & 0xFFu);
        ep[i] = Edge{pr, -1, 0, sq, pruned};
      }
    }
    n.max_child_idx = -1;
  }

  void ApplyRootDirichletNoise() {
    Node& r = nodes_[0];
    const int cnt = int(r.n_edges);
    if (cnt <= 1) return;
    if (r.max_child_idx == -2) SortNodeEdges(0);
    Edge* ep = edges_.data() + r.first_edge;
    int live_idx[hexm::kHN];
    int n_live = 0;
    for (int i = 0; i < cnt; ++i) {
      if (!ep[i].pruned) live_idx[n_live++] = i;
    }
    if (n_live <= 1) return;

    std::mt19937_64 rng(p_.noise_seed ^ r.hash.h0 ^ (r.hash.h1 * 0x9E3779B97F4A7C15ULL));
    std::gamma_distribution<double> gam(double(p_.dirichlet_alpha), 1.0);
    double noise[hexm::kHN];
    double nsum = 0.0;
    for (int k = 0; k < n_live; ++k) {
      const double g = gam(rng);
      noise[k] = g;
      nsum += g;
    }
    if (nsum <= 1e-18) return;
    const double eps = std::clamp(double(p_.dirichlet_eps), 0.0, 1.0);
    const double keep = 1.0 - eps;
    double psum = 0.0;
    for (int k = 0; k < n_live; ++k) {
      const int idx = live_idx[k];
      ep[idx].prior = float(keep * double(ep[idx].prior) + eps * (noise[k] / nsum));
      psum += double(ep[idx].prior);
    }
    if (psum > 1e-12) {
      const float inv = float(1.0 / psum);
      for (int k = 0; k < n_live; ++k) ep[live_idx[k]].prior *= inv;
    }
    // Preserve exact descending-prior invariant across live edges (and update max_child_idx)!
    std::stable_sort(ep, ep + cnt, [](const Edge& a, const Edge& b) {
      if (a.pruned != b.pruned) return a.pruned < b.pruned;
      return a.prior > b.prior;
    });
    int16_t mci = -1;
    for (int i = 0; i < cnt; ++i) {
      if (ep[i].child >= 0) mci = int16_t(i);
    }
    r.max_child_idx = mci;
  }

  // Sound on-demand inferior-cell pruning on a node (safe even after some children are expanded:
  // only prunes unexpanded edges ed.child < 0, preserves >= 1 live edge, preserves descending prior order!).
  void ApplyLazyInferiorPrune(int ni, const hexm::HexBoard& b, int depth_for_wback = -1) {
    Node& n = nodes_[ni];
    n.hs_done |= 0x02;
    const int cnt = int(n.n_edges);
    if (cnt <= 1 || !(p_.use_capture_prune || p_.use_vc)) return;

    Edge* ep = edges_.data() + n.first_edge;
    uint8_t live_mask[hexm::kHN];
    std::memset(live_mask, 0, hexm::kHN);
    int live_cnt = 0;
    for (int i = 0; i < cnt; ++i) {
      if (!ep[i].pruned) {
        live_mask[ep[i].move] = 1;
        ++live_cnt;
      }
    }
    if (live_cnt <= 1) return;

    const int n_empty = hexm::kHN - int(b.n_stones);
    const uint8_t* must_ptr = (live_cnt < n_empty) ? live_mask : nullptr;
    uint8_t pruned[hexm::kHN] = {};
    int pruned_cnt = 0;
    if (p_.use_capture_prune) {
      pruned_cnt = hexm::FindInferiorPrunableCells(b, must_ptr, pruned);
    } else if (!must_ptr) {
      pruned_cnt = hexm::FindDeadCells(b, pruned);
    }
    if (pruned_cnt <= 0) return;

    int kept = 0, newly_pruned = 0;
    float sum = 0.f;
    for (int i = 0; i < cnt; ++i) {
      if (ep[i].pruned) continue;
      if (ep[i].child < 0 && pruned[ep[i].move]) {
        ++newly_pruned;
      } else {
        ++kept;
        sum += ep[i].prior;
      }
    }
    if (newly_pruned == 0 || kept == 0) return;

    const float inv = (sum > 1e-12f) ? (1.f / sum) : (1.f / float(kept));
    for (int i = 0; i < cnt; ++i) {
      if (ep[i].pruned) continue;
      if (ep[i].child < 0 && pruned[ep[i].move]) {
        ep[i].pruned = 1;
      } else {
        ep[i].prior = (sum > 1e-12f) ? (ep[i].prior * inv) : inv;
      }
    }
    if (p_.use_weighted_backup && depth_for_wback >= 0) {
      MarkDirtyWeighted(ni, depth_for_wback);
    }
  }

  void PopulateEdgesFromCells(int ni, const uint8_t cell[hexm::kHN], uint8_t to_move,
                              const float* __restrict probs,
                              const uint8_t* __restrict allowed_mask, bool use_mask) {
    const int e0 = int(edges_.size());
    const bool is_black = (to_move == hexm::kBlack);
    const uint8_t* __restrict tr = TransTable();
    Edge buf[hexm::kHN];
    int cnt = 0;
    if (!use_mask) {
      if (is_black) {
        for (int sq = 0; sq < hexm::kHN; ++sq) {
          if (cell[sq] == hexm::kEmpty) buf[cnt++] = Edge{probs[sq], -1, 0, uint8_t(sq), 0};
        }
      } else {
        for (int sq = 0; sq < hexm::kHN; ++sq) {
          if (cell[sq] == hexm::kEmpty) buf[cnt++] = Edge{probs[tr[sq]], -1, 0, uint8_t(sq), 0};
        }
      }
    } else {
      float sum = 0.f;
      for (int sq = 0; sq < hexm::kHN; ++sq) {
        if (cell[sq] != hexm::kEmpty || !allowed_mask[sq]) continue;
        const float pr = probs[is_black ? sq : int(tr[sq])];
        buf[cnt++] = Edge{pr, -1, 0, uint8_t(sq), 0};
        sum += pr;
      }
      if (cnt == 0) {
        for (int sq = 0; sq < hexm::kHN; ++sq) {
          if (cell[sq] != hexm::kEmpty) continue;
          buf[cnt++] = Edge{probs[is_black ? sq : int(tr[sq])], -1, 0, uint8_t(sq), 0};
        }
      } else if (sum > 0.f) {
        const float inv = 1.f / sum;
        for (int i = 0; i < cnt; ++i) buf[i].prior *= inv;
      } else {
        const float u = 1.f / float(cnt);
        for (int i = 0; i < cnt; ++i) buf[i].prior = u;
      }
    }
    edges_.insert(edges_.end(), buf, buf + cnt);
    nodes_[ni].first_edge = int32_t(e0);
    nodes_[ni].n_edges = int16_t(cnt);
    nodes_[ni].max_child_idx = (cnt > 1) ? -2 : -1;
  }

  void MaterializeLazyLeaf(int ni, const uint8_t cell[hexm::kHN], uint8_t to_move) {
    const int pslot = nodes_[ni].first_edge;
    const float* pr = leaf_probs_.data() + static_cast<size_t>(pslot) * hexm::kHN;
    PopulateEdgesFromCells(ni, cell, to_move, pr, nullptr, false);
    FreeProbSlot(pslot);
    SortNodeEdges(ni);
  }

  void PopulateEdgesFromProbs(int ni, const hexm::HexBoard& b, const float* probs,
                              const uint8_t* allowed_mask, bool use_mask) {
    PopulateEdgesFromCells(ni, b.cell, b.to_move, probs, allowed_mask, use_mask);
  }

  void ExpandRoot(const hexm::HexBoard& b, GpuSearchStats& st) {
    if (b.winner != 0) {
      nodes_[0].terminal = 1;
      nodes_[0].proven = -1;
      nodes_[0].raw_v = -1.f;
      nodes_[0].N = 1;
      nodes_[0].W = -1.f;
      nodes_[0].W2 = 1.f;
      nodes_[0].wsum = 1.f;
      nodes_[0].wsq_sum = 1.f;
      return;
    }
    if (p_.exact_win_check && b.n_stones >= 19) {
      const int wsq = b.FindWinningMove();
      if (wsq >= 0) {
        nodes_[0].proven = 1;
        nodes_[0].proven_win_move = int8_t(wsq);
        nodes_[0].first_edge = int32_t(edges_.size());
        nodes_[0].n_edges = 1;
        edges_.push_back(Edge{1.0f, -1, 0, uint8_t(wsq), 0});
        nodes_[0].raw_v = 1.f;
        nodes_[0].N = 1;
        nodes_[0].W = 1.f;
        nodes_[0].W2 = 1.f;
        nodes_[0].wsum = 1.f;
        nodes_[0].wsq_sum = 1.f;
        return;
      }
    }

    // Root visits==0 <2 us exact fill-in win proof (CheckInferiorWinLoss) before VC/H-Search/Batch 0!
    if ((p_.use_vc || p_.use_capture_prune) && b.n_stones >= 7) {
      int inf_wsq = -1;
      if (hexm::CheckInferiorWinLoss(b, inf_wsq) > 0 && inf_wsq >= 0 && b.Legal(inf_wsq)) {
        nodes_[0].proven = 1;
        nodes_[0].proven_win_move = int8_t(inf_wsq);
        nodes_[0].first_edge = int32_t(edges_.size());
        nodes_[0].n_edges = 1;
        edges_.push_back(Edge{1.0f, -1, 0, uint8_t(inf_wsq), 0});
        nodes_[0].raw_v = 1.f;
        nodes_[0].N = 1;
        nodes_[0].W = 1.f;
        nodes_[0].W2 = 1.f;
        nodes_[0].wsum = 1.f;
        nodes_[0].wsq_sum = 1.f;
        ++st.vc_proofs;
        return;
      }
    }

    uint8_t combined_must[hexm::kHN] = {};
    const uint8_t* must_ptr = nullptr;
    int must_cnt = 0;

    if (p_.use_vc) {
      hexm::VcResult vr;
      hexm::AnalyzeVc(b, vr);
      if (vr.status == hexm::kVcMeWin && vr.win_move >= 0) {
        nodes_[0].proven = 1;
        nodes_[0].proven_win_move = int8_t(vr.win_move);
        nodes_[0].first_edge = int32_t(edges_.size());
        nodes_[0].n_edges = 1;
        edges_.push_back(Edge{1.0f, -1, 0, uint8_t(vr.win_move), 0});
        nodes_[0].raw_v = 1.f;
        nodes_[0].N = 1;
        nodes_[0].W = 1.f;
        nodes_[0].W2 = 1.f;
        nodes_[0].wsum = 1.f;
        nodes_[0].wsq_sum = 1.f;
        ++st.vc_proofs;
        return;
      } else if (vr.status == hexm::kVcOppWin) {
        last_root_exact_proved_ = -1;
        ++st.vc_proofs;
      } else if (vr.status == hexm::kVcMustPlay && vr.n_must > 0) {
        std::memcpy(combined_must, vr.must_play, hexm::kHN);
        must_ptr = combined_must;
        must_cnt = vr.n_must;
      }
    }

    if (p_.use_hsearch) {
      nodes_[0].hs_done |= 0x01;
      hexm::HSearchConfig hcfg;
      hcfg.max_carrier = std::max(p_.hsearch_max_car, 16);
      hcfg.max_ops = std::max(p_.hsearch_max_ops * 2, 24000);
      hexm::HSearchResult hr;
      hexm::AnalyzeHSearch(b, hr, hcfg);
      if (hr.status == hexm::kHsMeWin && hr.win_move >= 0) {
        nodes_[0].proven = 1;
        nodes_[0].proven_win_move = int8_t(hr.win_move);
        nodes_[0].first_edge = int32_t(edges_.size());
        nodes_[0].n_edges = 1;
        edges_.push_back(Edge{1.0f, -1, 0, uint8_t(hr.win_move), 0});
        nodes_[0].raw_v = 1.f;
        nodes_[0].N = 1;
        nodes_[0].W = 1.f;
        nodes_[0].W2 = 1.f;
        nodes_[0].wsum = 1.f;
        nodes_[0].wsq_sum = 1.f;
        ++st.hs_proofs;
        return;
      } else if (hr.status == hexm::kHsOppWin) {
        last_root_exact_proved_ = -1;
        ++st.hs_proofs;
      } else if (hr.status == hexm::kHsMustPlay && hr.n_must > 0) {
        ++st.hs_must;
        if (!must_ptr) {
          std::memcpy(combined_must, hr.must_play, hexm::kHN);
          must_ptr = combined_must;
          must_cnt = hr.n_must;
        } else {
          int ic = 0;
          for (int sq = 0; sq < hexm::kHN; ++sq) {
            combined_must[sq] = uint8_t(combined_must[sq] & hr.must_play[sq]);
            ic += combined_must[sq];
          }
          if (ic > 0) must_cnt = ic;
          else must_ptr = nullptr;
        }
      }
    }
    root_n_must_ = must_cnt;

    uint8_t mask[hexm::kHN] = {};
    bool use_mask = false;
    BuildAllowedMask(b, must_ptr, mask, use_mask);

    // Always evaluate root on GPU to seed root's warm-start state (and populate nnCache)
    const int sid = AllocSid();
    uint8_t* ct0 = gpu_->GetSlotCtBuf(0);
    b.Canon(ct0);
    gpu_->GetSlotTaskBuf(0)[0] = BatchTask{-1, sid, uint8_t(p_.Kp_cold), uint8_t(p_.Kc_cold), 0, 0};
    gpu_->SubmitTreeBatchAsync(0, 1, true);
    gpu_->WaitTreeBatch(0);
    ++st.evals;
    ++st.cold_evals;
    ++st.batches;

    const float rv = gpu_->GetSlotValuesBuf(0)[0];
    const float* probs0 = gpu_->GetSlotLogitsBuf(0);
    if (p_.use_nn_cache) {
      NNCacheStore(hexm::ComputeCanonHash(ct0), rv, probs0);
    }

    nodes_[0].state = sid;
    nodes_[0].warm_hops = 0;
    nodes_[0].raw_v = rv;
    nodes_[0].hs_done |= 0x02;  // Root already pruned eagerly by BuildAllowedMask!
    PopulateEdgesFromProbs(0, b, probs0, mask, use_mask);
    SortNodeEdges(0);  // Root is already pruned by BuildAllowedMask; sort eagerly before Batch 0!
    nodes_[0].N = 1;
    nodes_[0].W = rv;
    nodes_[0].W2 = rv * rv;
    nodes_[0].wsum = 1.f;
    nodes_[0].wsq_sum = 1.f;
    ++st.sims;
  }

  // ---- KataHex Dynamic cPUCT + Visited-Policy FPU (O(max_child_idx) scan!) ----
  void ComputeExploreAndFpu(int ni, bool is_root, float& explore_scale, float& fpu) const {
    const Node& n = nodes_[ni];
    float total_w = 0.f;
    float vis_pol = 0.f;
    const bool need_scan = p_.use_dyn_cpuct || p_.use_katago_fpu || p_.use_dag;
    if (need_scan) {
      const int lim = std::min<int>(int(n.n_edges) - 1, int(n.max_child_idx));
      if (lim >= 0) {
        const Edge* __restrict ep = edges_.data() + n.first_edge;
        const Node* __restrict np = nodes_.data();
        const float vl = p_.vloss;
        for (int i = 0; i <= lim; ++i) {
          const Edge& ed = ep[i];
          if (ed.pruned || ed.child < 0) continue;
          const int c_vl = int(np[ed.child].vloss_cnt);
          const float ew = float(ed.edge_N) + float(c_vl) * vl;
          if (ew > 0.f) {
            total_w += ew;
            vis_pol += ed.prior;
          }
        }
      }
    } else {
      total_w = float(std::max(1, n.N + int(n.vloss_cnt)));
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
      const float n_base =
          p_.use_dag ? std::max(1.0f, total_w)
                     : std::max(1.0f, float(n.N) + float(n.vloss_cnt) * p_.vloss);
      explore_scale = p_.c_puct * std::sqrt(n_base);
    }

    if (p_.use_katago_fpu) {
      const float vp = std::min(1.0f, vis_pol);
      const float avg_w = vp * vp;
      const float base_u = avg_w * q_parent + (1.0f - avg_w) * n.raw_v;
      const float red_max = is_root ? p_.root_fpu_reduction : p_.katago_fpu_reduction;
      fpu = base_u - red_max * std::sqrt(vp);
    } else {
      fpu = q_parent - p_.fpu_reduction;
    }
  }

  int SelectEdgeMt(int ni) const {
    const Node& n = nodes_[ni];
    const Edge* __restrict ep = edges_.data() + n.first_edge;
    const Node* __restrict np = nodes_.data();
    const int ne = int(n.n_edges);
    const int mci = int(n.max_child_idx);
    const bool fast_mode = !(p_.use_dag || p_.use_dyn_cpuct || p_.use_katago_fpu || p_.use_weighted_backup);

    if (fast_mode) {
      const float n_eff = float(std::max(1, n.N + int(n.vloss_cnt)));
      const float cp_sq = p_.c_puct * std::sqrt(n_eff);
      const float q_par = (n.N > 0) ? (n.W / float(n.N)) : n.raw_v;
      const float fpu = q_par - p_.fpu_reduction;
      const float vl = p_.vloss;
      int best = -1;
      float bestS = -1e30f;
      for (int i = 0; i < ne; ++i) {
        if (ep[i].pruned) continue;
        const int ch = ep[i].child;
        float s;
        if (ch >= 0) {
          const Node& c = np[ch];
          if (c.expanding) continue;
          if (c.proven < 0) return n.first_edge + i;
          if (c.proven > 0) continue;
          const int cN = c.N;
          const int cVL = int(c.vloss_cnt);
          const float totN = float(cN) + float(cVL) * vl;
          if (totN > 0.0f) {
            const float q = -(c.W + float(cVL) * vl) / totN;
            s = q + cp_sq * ep[i].prior / (1.0f + totN);
          } else {
            s = fpu + cp_sq * ep[i].prior;
          }
        } else {
          s = fpu + cp_sq * ep[i].prior;
          if (s > bestS) { bestS = s; best = n.first_edge + i; }
          if (i > mci) break;  // all subsequent edges have child < 0 and prior <= ep[i].prior!
          continue;
        }
        if (s > bestS) { bestS = s; best = n.first_edge + i; }
      }
      return best;
    }

    float explore_scale = 0.f, fpu = 0.f;
    ComputeExploreAndFpu(ni, ni == 0, explore_scale, fpu);
    const float vl = p_.vloss;
    int best = -1;
    float bestS = -1e30f;
    for (int i = 0; i < ne; ++i) {
      const Edge& ed = ep[i];
      if (ed.pruned) continue;
      const int ch = ed.child;
      if (ch >= 0) {
        const Node& c = np[ch];
        if (c.expanding) continue;
        if (c.proven < 0) return n.first_edge + i;
        if (c.proven > 0) continue;
        float q, u;
        const int c_vl = int(c.vloss_cnt);
        if (__builtin_expect(c_vl == 0, 1)) {
          if (ed.edge_N > 0) {
            q = (c.N > 0) ? -c.MeanQ() : fpu;
            u = explore_scale * ed.prior / (1.f + float(ed.edge_N));
          } else {
            q = fpu;
            u = explore_scale * ed.prior;
          }
        } else {
          float cw = float(ed.edge_N);
          q = (c.N > 0 && cw > 0.f) ? -c.MeanQ() : fpu;
          const float vlw = float(c_vl) * vl;
          const float frac = vlw / (vlw + std::max(0.25f, cw));
          q = q + (-1.0f - q) * frac;
          cw += vlw;
          u = explore_scale * ed.prior / (1.f + cw);
        }
        const float s = q + u;
        if (s > bestS) { bestS = s; best = n.first_edge + i; }
      } else {
        const float s = fpu + explore_scale * ed.prior;
        if (s > bestS) { bestS = s; best = n.first_edge + i; }
        if (i > mci) break;  // edges sorted by prior descending -> exact global optimum!
      }
    }
    return best;
  }

  // Fast IEEE-754 range-reduced exp(x) for x <= 0 (max rel err < 7e-6, ~5 cycles, 0 libm calls!)
  static inline float FastExpNeg(float x) {
    if (x <= -87.0f) return 0.0f;
    const float kf = std::nearbyint(x * 1.4426950408889634f);
    const int k = int(kf);
    const float r = x - kf * 0.6931471805599453f;
    const float poly = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.04166667f + r * 0.00833333f))));
    const uint32_t bits = uint32_t(k + 127) << 23;
    float p2 = 0.0f;
    std::memcpy(&p2, &bits, 4);
    return p2 * poly;
  }

  // Abramowitz & Stegun 7.1.26 erfc(x) using FastExpNeg (max abs error < 2e-6, ~10x faster than libm!)
  static inline float FastErfc(float x) {
    const float ax = std::fabs(x);
    if (ax >= 6.0f) return (x > 0.0f) ? 0.0f : 2.0f;
    const float t = 1.0f / (1.0f + 0.3275911f * ax);
    const float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f +
                       t * (-1.453152027f + t * 1.061405429f))));
    const float r = poly * FastExpNeg(-ax * ax);
    return (x >= 0.0f) ? r : (2.0f - r);
  }

  // ---- KataHex Value-Weighted + Noise-Pruned Backup (O(max_child_idx), zero-sort, fast roots!) ----
  void RecomputeNodeStats(int ni) {
    Node& n = nodes_[ni];
    const int lim = std::min<int>(int(n.n_edges) - 1, int(n.max_child_idx));
    if (lim < 0) {
      n.W = n.raw_v;
      n.W2 = n.raw_v * n.raw_v;
      n.wsum = 1.0f;
      n.wsq_sum = 1.0f;
      return;
    }

    struct CStat {
      float self_u;
      float u2_avg;
      float c_wsum;
      float c_wsq;
      float w_adj;
      float prior;
    };
    CStat buf[hexm::kHN];
    int ng = 0;
    float total_cw = 0.f;
    const Edge* __restrict ep = edges_.data() + n.first_edge;
    const Node* __restrict np = nodes_.data();
    for (int i = 0; i <= lim; ++i) {
      const Edge& ed = ep[i];
      if (ed.pruned || ed.child < 0 || ed.edge_N <= 0) continue;
      const Node& c = np[ed.child];
      if (c.N <= 0 || c.wsum <= 0.f) continue;
      float su = -c.MeanQ();
      float u2 = c.MeanQ2();
      if (c.terminal || c.proven < 0) { su = 1.0f; u2 = 1.0f; }
      else if (c.proven > 0) { su = -1.0f; u2 = 1.0f; }
      const float cw = float(ed.edge_N);
      buf[ng++] = CStat{su, u2, c.wsum, c.wsq_sum, cw, std::max(1e-20f, ed.prior)};
      total_cw += cw;
    }

    // Fast path for ng == 0 or ng == 1 (~85% of internal nodes: 0 sort, 0 exp/erfc/pow!)
    if (ng == 0) {
      n.W = n.raw_v;
      n.W2 = n.raw_v * n.raw_v;
      n.wsum = 1.0f;
      n.wsq_sum = 1.0f;
      return;
    }
    if (ng == 1) {
      const float dw = buf[0].w_adj;
      const float sc = dw / buf[0].c_wsum;
      n.wsum = 1.0f + dw;
      n.W = n.raw_v + dw * buf[0].self_u;
      n.W2 = n.raw_v * n.raw_v + dw * buf[0].u2_avg;
      n.wsq_sum = 1.0f + sc * sc * buf[0].c_wsq;
      return;
    }

    // buf[0..ng-1] is ALREADY sorted by descending prior (exact invariant of PopulateEdgesFromProbs!)
    float cur_tw = total_cw;
    if (p_.use_noise_pruning && cur_tw > 1e-5f) {
      float u_sum = 0.f, w_sum = 0.f, p_sum = 0.f;
      for (int i = 0; i < ng; ++i) {
        float nw = buf[i].w_adj;
        if (w_sum > 0.f && p_sum > 0.f) {
          const float gap = (u_sum / w_sum) - buf[i].self_u;
          if (gap > 0.f) {
            const float lenient = 2.0f * w_sum * buf[i].prior / p_sum;
            if (nw > lenient) {
              const float excess = nw - lenient;
              float sub = excess * (1.0f - FastExpNeg(-gap * (1.0f / 0.15f)));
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

    const float vexp = p_.value_weight_exp;
    if (vexp > 0.f && cur_tw > 1e-5f) {
      float simple_sum = 0.f;
      for (int i = 0; i < ng; ++i) simple_sum += buf[i].self_u * buf[i].w_adj;
      const float simple_mean = simple_sum / cur_tw;
      const bool exp_qtr = (vexp == 0.25f);
      const bool exp_hlf = (vexp == 0.5f);
      const bool exp_one = (vexp == 1.0f);
      float unnorm = 0.f;
      for (int i = 0; i < ng; ++i) {
        const float w = buf[i].w_adj;
        if (w <= 0.f) continue;
        const float sd = std::sqrt(1e-8f + (1.0f / 1.5f) / std::sqrt(w));
        const float z = (buf[i].self_u - simple_mean) / sd;
        const float cdf = 0.5f * FastErfc(-z * 0.70710678f) + 1e-4f;
        const float pw = exp_qtr ? std::sqrt(std::sqrt(cdf))
                                 : (exp_hlf ? std::sqrt(cdf) : (exp_one ? cdf : std::pow(cdf, vexp)));
        buf[i].w_adj = w * pw;
        unnorm += buf[i].w_adj;
      }
      if (unnorm > 1e-12f) {
        const float fac = cur_tw / unnorm;
        for (int i = 0; i < ng; ++i) buf[i].w_adj *= fac;
      }
    }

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

  inline void MarkDirtyWeighted(int u, int d) {
    if (static_cast<size_t>(u) >= recomp_mark_.size()) {
      recomp_mark_.resize(std::max(nodes_.size(), static_cast<size_t>(u) + 1), uint32_t(0));
    }
    if (recomp_mark_[static_cast<size_t>(u)] != recomp_gen_) {
      recomp_mark_[static_cast<size_t>(u)] = recomp_gen_;
      if (static_cast<size_t>(d) >= dirty_by_depth_.size()) {
        dirty_by_depth_.resize(static_cast<size_t>(d) + 1);
      }
      dirty_by_depth_[static_cast<size_t>(d)].push_back(u);
      if (d > max_dirty_d_) max_dirty_d_ = d;
    }
  }

  void FlushDirtyWeightedStats() {
    if (max_dirty_d_ < 0) return;
    for (int d = max_dirty_d_; d >= 0; --d) {
      auto& bucket = dirty_by_depth_[static_cast<size_t>(d)];
      for (int u : bucket) RecomputeNodeStats(u);
      bucket.clear();
    }
    max_dirty_d_ = -1;
    if (++recomp_gen_ == 0) {
      std::fill(recomp_mark_.begin(), recomp_mark_.end(), uint32_t(0));
      recomp_gen_ = 1;
    }
  }

  void BackupPathArr(const int32_t* path, const int32_t* path_edges, int path_len,
                     float leaf_v, bool update_leaf) {
    const int start = path_len - 1;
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
    if (p_.use_weighted_backup) {
      for (int i = start - 1; i >= 0; --i) {
        edges_[path_edges[i]].edge_N += 1;
        const int u = path[i];
        Node& n = nodes_[u];
        n.N += 1;
        // O(1) incremental drift during batch; exact bottom-up RecomputeNodeStats flushed once per batch!
        n.W += v;
        n.W2 += v * v;
        n.wsum += 1.0f;
        n.wsq_sum += 1.0f;
        MarkDirtyWeighted(u, i);
        v = -v;
      }
    } else {
      for (int i = start - 1; i >= 0; --i) {
        edges_[path_edges[i]].edge_N += 1;
        Node& n = nodes_[path[i]];
        n.N += 1;
        n.W += v;
        n.W2 += v * v;
        n.wsum += 1.0f;
        n.wsq_sum += 1.0f;
        v = -v;
      }
    }
  }

  void PropagateProvenArr(const int32_t* path, int path_len) {
    for (int i = path_len - 2; i >= 0; --i) {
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
          if (ch < 0 || nodes_[ch].proven <= 0) {
            all_opp_win = false;
            break;
          }
        }
        if (live_edges > 0 && all_opp_win) nodes_[u].proven = -1;
        else break;
      } else {
        break;
      }
    }
  }

  int SelectRootMove(int& out_best_visits) const {
    const Node& r = nodes_[0];
    int best = -1, best_tier = -1, bestN = -1;
    float bestP = -1.f;
    int n_tier1 = 0;
    float max_t1_w = 0.f;
    for (int e = r.first_edge; e < r.first_edge + r.n_edges; ++e) {
      const Edge& ed = edges_[e];
      if (ed.pruned) continue;
      const int ch = ed.child;
      const bool ch_live = (ch >= 0 && !nodes_[ch].expanding);
      const int n = ch_live ? ed.edge_N : 0;
      int tier = 1;
      if (ch_live) {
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

    if (p_.use_lcb && best_tier == 1 && n_tier1 >= 2 && max_t1_w >= 4.f) {
      int t1_edges[hexm::kHN];
      float t1_w[hexm::kHN], t1_lcb[hexm::kHN], t1_rad[hexm::kHN];
      int m = 0;
      float best_lcb = -1e10f;
      int best_lcb_i = -1;
      for (int e = r.first_edge; e < r.first_edge + r.n_edges; ++e) {
        const Edge& ed = edges_[e];
        if (ed.pruned || ed.child < 0 || ed.edge_N <= 0) continue;
        const Node& c = nodes_[ed.child];
        if (c.expanding || c.terminal || c.proven != 0 || c.N <= 0 || c.wsum <= 0.f) continue;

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

  void HarvestDfpnRootTT(const hexm::DfpnSolver& solver) {
    Node& r = nodes_[0];
    int live = 0;
    int lose_edges[hexm::kHN], n_lose = 0;
    for (int e = r.first_edge; e < r.first_edge + r.n_edges; ++e) {
      if (edges_[e].pruned) continue;
      ++live;
      hexm::HexBoard ch_b = root_board_;
      ch_b.Play(edges_[e].move);
      hexm::DfpnOutcome oc = hexm::kDfpnUnknown;
      int bm = -1;
      if (solver.ProbeTT(ch_b, oc, bm)) {
        if (oc == hexm::kDfpnLoss) {
          r.proven = 1;
          r.proven_win_move = int8_t(edges_[e].move);
          for (int k = r.first_edge; k < r.first_edge + r.n_edges; ++k) {
            edges_[k].pruned = (k == e) ? 0 : 1;
          }
          return;
        }
        if (oc == hexm::kDfpnWin) lose_edges[n_lose++] = e;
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
      if (p_.use_weighted_backup && r.N > 1) RecomputeNodeStats(0);
    }
  }

  void RefreshReusedColdDepth1(GpuSearchStats& st) {
    // Cold-anchor reused depth <= 1 nodes that were previously evaluated warm (warm_hops > 0),
    // eliminating root-child warm drift across tree reuse in 1 batched cold GPU eval (< 0.6 ms).
    struct RefItem {
      int ni;
      int sid;
      hexm::Hash128 canon_h;
      uint8_t ct[hexm::kHN];
    };
    std::vector<RefItem> items;
    items.reserve(static_cast<size_t>(nodes_[0].n_edges) + 1);

    const bool need_root = (nodes_[0].warm_hops > 0) ||
                           (p_.warm != kWarmNone && p_.pool_cap > 0 && nodes_[0].state < 0);
    if (need_root) {
      RefItem it{};
      it.ni = 0;
      it.sid = (nodes_[0].state >= 0) ? nodes_[0].state : AllocSid();
      CanonFromCells(root_board_.cell, root_board_.to_move, it.ct);
      if (p_.use_nn_cache) it.canon_h = hexm::ComputeCanonHash(it.ct);
      items.push_back(it);
    }

    const int e0 = nodes_[0].first_edge;
    const int ne = nodes_[0].n_edges;
    const uint8_t root_stm = root_board_.to_move;
    const uint8_t opp_stm = uint8_t(3 - root_stm);
    uint8_t ch_cell[hexm::kHN];
    for (int e = e0; e < e0 + ne; ++e) {
      if (edges_[e].pruned) continue;
      const int ch = edges_[e].child;
      if (ch <= 0) continue;
      const Node& cn = nodes_[ch];
      if (cn.terminal || cn.proven != 0 || cn.expanding) continue;
      const bool need_ch = (cn.warm_hops > 0) ||
                           (p_.warm != kWarmNone && p_.pool_cap > 0 && cn.state < 0);
      if (!need_ch) continue;
      std::memcpy(ch_cell, root_board_.cell, hexm::kHN);
      ch_cell[edges_[e].move] = root_stm;
      RefItem it{};
      it.ni = ch;
      it.sid = (cn.state >= 0) ? cn.state : AllocSid();
      CanonFromCells(ch_cell, opp_stm, it.ct);
      if (p_.use_nn_cache) it.canon_h = hexm::ComputeCanonHash(it.ct);
      items.push_back(it);
    }
    if (items.empty()) return;

    const int max_b = std::max(1, p_.batch_size);
    bool touched_child = false;
    for (size_t off = 0; off < items.size(); off += static_cast<size_t>(max_b)) {
      const int cnt = int(std::min<size_t>(static_cast<size_t>(max_b), items.size() - off));
      uint8_t* ct_dst = gpu_->GetSlotCtBuf(0);
      BatchTask* tk_dst = gpu_->GetSlotTaskBuf(0);
      for (int i = 0; i < cnt; ++i) {
        const RefItem& it = items[off + static_cast<size_t>(i)];
        std::memcpy(ct_dst + static_cast<size_t>(i) * hexm::kHN, it.ct, hexm::kHN);
        tk_dst[i] = BatchTask{-1, it.sid, uint8_t(p_.Kp_cold), uint8_t(p_.Kc_cold), 0, 0};
      }
      gpu_->SubmitTreeBatchAsync(0, cnt, true);
      gpu_->WaitTreeBatch(0);
      const float* pr_all = gpu_->GetSlotLogitsBuf(0);
      const float* v_all = gpu_->GetSlotValuesBuf(0);
      ++st.batches;
      st.evals += cnt;
      st.cold_evals += cnt;

      for (int i = 0; i < cnt; ++i) {
        const RefItem& it = items[off + static_cast<size_t>(i)];
        Node& n = nodes_[it.ni];
        const float v_new = v_all[i];
        const float* pr = pr_all + static_cast<size_t>(i) * hexm::kHN;
        const float v_old = n.raw_v;
        n.state = it.sid;
        n.warm_hops = 0;
        n.raw_v = v_new;
        if (p_.use_nn_cache) NNCacheStore(it.canon_h, v_new, pr);
        if (n.max_child_idx == -3 && n.first_edge >= 0) {
          std::memcpy(leaf_probs_.data() + static_cast<size_t>(n.first_edge) * hexm::kHN,
                      pr, sizeof(float) * hexm::kHN);
        }
        if (p_.use_weighted_backup) {
          RecomputeNodeStats(it.ni);
        } else {
          n.W += (v_new - v_old);
          n.W2 += (v_new * v_new - v_old * v_old);
        }
        if (it.ni > 0) touched_child = true;
      }
    }
    if (touched_child && p_.use_weighted_backup && nodes_[0].N > 1) {
      RecomputeNodeStats(0);
    }
  }

  void RunRootHSearchOnReused(GpuSearchStats& st) {
    nodes_[0].hs_done |= 0x01;
    hexm::HSearchConfig hcfg;
    hcfg.max_carrier = std::max(p_.hsearch_max_car, 16);
    hcfg.max_ops = std::max(p_.hsearch_max_ops * 2, 24000);
    hexm::HSearchResult hr;
    hexm::AnalyzeHSearch(root_board_, hr, hcfg);
    if (hr.status == hexm::kHsMeWin && hr.win_move >= 0) {
      nodes_[0].proven = 1;
      nodes_[0].proven_win_move = int8_t(hr.win_move);
      ++st.hs_proofs;
      for (int e = nodes_[0].first_edge; e < nodes_[0].first_edge + nodes_[0].n_edges; ++e) {
        edges_[e].pruned = (int(edges_[e].move) == hr.win_move) ? 0 : 1;
      }
    } else if (hr.status == hexm::kHsMustPlay && hr.n_must > 0) {
      root_n_must_ = hr.n_must;
      int kept = 0;
      float sum = 0.f;
      for (int e = nodes_[0].first_edge; e < nodes_[0].first_edge + nodes_[0].n_edges; ++e) {
        if (!edges_[e].pruned && hr.must_play[edges_[e].move]) { ++kept; sum += edges_[e].prior; }
      }
      if (kept > 0) {
        const float inv = (sum > 1e-12f) ? (1.f / sum) : (1.f / float(kept));
        for (int e = nodes_[0].first_edge; e < nodes_[0].first_edge + nodes_[0].n_edges; ++e) {
          if (!hr.must_play[edges_[e].move]) edges_[e].pruned = 1;
          else if (!edges_[e].pruned) edges_[e].prior = (sum > 1e-12f) ? (edges_[e].prior * inv) : inv;
        }
        ++st.hs_must;
        if (p_.use_weighted_backup && nodes_[0].N > 1) RecomputeNodeStats(0);
      }
    }
  }

  void ApplyInternalHSearch(int ni, const hexm::HexBoard& b, const int32_t* path, int path_len, GpuSearchStats& st) {
    nodes_[ni].hs_done |= 0x01;
    // Fast <2 us CheckInferiorWinLoss short-circuit before 200 us H-Search!
    int inf_wsq = -1;
    const int inf_wl = hexm::CheckInferiorWinLoss(b, inf_wsq);
    if (inf_wl > 0 && inf_wsq >= 0 && b.Legal(inf_wsq)) {
      nodes_[ni].proven = 1;
      nodes_[ni].proven_win_move = int8_t(inf_wsq);
      ++st.vc_proofs;
      PropagateProvenArr(path, path_len);
      return;
    } else if (inf_wl < 0) {
      nodes_[ni].terminal = 1;
      nodes_[ni].proven = -1;
      ++st.vc_proofs;
      PropagateProvenArr(path, path_len);
      return;
    }

    hexm::HSearchConfig hcfg;
    hcfg.max_carrier = p_.hsearch_max_car;
    hcfg.max_ops = p_.hsearch_max_ops;
    hexm::HSearchResult hr;
    hexm::AnalyzeHSearch(b, hr, hcfg);
    if (hr.status == hexm::kHsMeWin && hr.win_move >= 0) {
      nodes_[ni].proven = 1;
      nodes_[ni].proven_win_move = int8_t(hr.win_move);
      ++st.hs_proofs;
      PropagateProvenArr(path, path_len);
    } else if (hr.status == hexm::kHsOppWin) {
      nodes_[ni].terminal = 1;
      nodes_[ni].proven = -1;
      ++st.hs_proofs;
      PropagateProvenArr(path, path_len);
    } else if (hr.status == hexm::kHsMustPlay && hr.n_must > 0) {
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
        if (p_.use_weighted_backup) MarkDirtyWeighted(ni, path_len - 1);
      }
    }
  }

  void CommitSlot(int slot, int count, GpuSearchStats& st) {
    gpu_->WaitTreeBatch(slot);
    const float* probs_all = gpu_->GetSlotLogitsBuf(slot);
    const float* vals_all = gpu_->GetSlotValuesBuf(slot);
    auto& leaves = slot_leaves_[slot];
    if (!p_.use_weighted_backup) {
      for (int i = 0; i < count; ++i) {
        const PendingLeaf& pl = leaves[static_cast<size_t>(i)];
        const int child = pl.child;
        const float* pr = probs_all + static_cast<size_t>(i) * hexm::kHN;
        const float v = vals_all[static_cast<size_t>(i)];
        if (p_.use_nn_cache) NNCacheStore(pl.canon_h, v, pr);

        if (pl.use_mask) {
          PopulateEdgesFromCells(child, pl.cell, pl.to_move, pr, pl.mask, true);
        } else {
          // Zero-loop lazy leaf: store raw 484 B GPU probs; only expand ~105 Edge structs if visited again!
          nodes_[child].first_edge = AllocProbSlot(pr);
          nodes_[child].n_edges = 0;
          nodes_[child].max_child_idx = -3;
        }
        nodes_[child].raw_v = v;
        nodes_[child].state = pl.dst_sid;
        nodes_[child].warm_hops = pl.did_warm ? int8_t(std::min(120, int(pl.parent_hops) + 1)) : 0;
        nodes_[child].expanding = 0;

        for (int k = 0; k < int(pl.path_len); ++k) nodes_[pl.path[k]].vloss_cnt -= 1;
        BackupPathArr(pl.path, pl.path_edges, int(pl.path_len), v, /*update_leaf=*/true);

        ++st.sims;
        ++st.evals;
        if (pl.did_warm) ++st.warm_evals;
        else ++st.cold_evals;
      }
      return;
    }

    // Batched bottom-up weighted backup (merges with any deferred DAG/cache/VC dirty nodes!):
    for (int i = 0; i < count; ++i) {
      const PendingLeaf& pl = leaves[static_cast<size_t>(i)];
      const int child = pl.child;
      const float* pr = probs_all + static_cast<size_t>(i) * hexm::kHN;
      const float v = vals_all[static_cast<size_t>(i)];
      if (p_.use_nn_cache) NNCacheStore(pl.canon_h, v, pr);

      if (pl.use_mask) {
        PopulateEdgesFromCells(child, pl.cell, pl.to_move, pr, pl.mask, true);
      } else {
        nodes_[child].first_edge = AllocProbSlot(pr);
        nodes_[child].n_edges = 0;
        nodes_[child].max_child_idx = -3;
      }
      nodes_[child].raw_v = v;
      nodes_[child].state = pl.dst_sid;
      nodes_[child].warm_hops = pl.did_warm ? int8_t(std::min(120, int(pl.parent_hops) + 1)) : 0;
      nodes_[child].expanding = 0;

      for (int k = 0; k < int(pl.path_len); ++k) nodes_[pl.path[k]].vloss_cnt -= 1;

      const int start = int(pl.path_len) - 1;
      Node& leaf = nodes_[pl.path[start]];
      leaf.N += 1;
      leaf.W += v;
      leaf.W2 += v * v;
      leaf.wsum += 1.0f;
      leaf.wsq_sum += 1.0f;

      for (int d = start - 1; d >= 0; --d) {
        edges_[pl.path_edges[d]].edge_N += 1;
        const int u = pl.path[d];
        nodes_[static_cast<size_t>(u)].N += 1;
        MarkDirtyWeighted(u, d);
      }

      ++st.sims;
      ++st.evals;
      if (pl.did_warm) ++st.warm_evals;
      else ++st.cold_evals;
    }
    FlushDirtyWeightedStats();
  }

  void SubmitQueue(int slot, bool is_cold, GpuSearchStats& st) {
    auto& q = is_cold ? cold_q_ : warm_q_;
    int& q_cnt = is_cold ? cold_cnt_ : warm_cnt_;
    const auto& q_ct = is_cold ? cold_ct_ : warm_ct_;
    const auto& q_tk = is_cold ? cold_tk_ : warm_tk_;
    const int n = q_cnt;
    std::memcpy(gpu_->GetSlotCtBuf(slot), q_ct.data(), static_cast<size_t>(n) * hexm::kHN);
    std::memcpy(gpu_->GetSlotTaskBuf(slot), q_tk.data(), static_cast<size_t>(n) * sizeof(BatchTask));
    slot_leaves_[slot].swap(q);
    q_cnt = 0;
    gpu_->SubmitTreeBatchAsync(slot, n, true);
    ++st.batches;
  }

  // ===========================================================================
  // Tier-3 Heterogeneous Multi-Core CPU Exact Solver Pool (:hetero[:ht=6])
  //   - Persistent P-core worker threads, each owning a private DfpnSolver TT
  //     (tt_bits=18, zero shared mutable TT locks, persists across moves!).
  //   - High-priority queue: offloaded internal H-Search + FindInferiorPrunableCells
  //     moved completely off the GPU feeder thread!
  //   - Solver queue: concurrent root DFPN + top 6-8 root children & PV grandchildren
  //     exact H-Search + focused DFPN proving wins & refuting blunders 2-6 plies early!
  //   - 100% value-copied jobs/results + 128-bit Zobrist + move_gen verification ->
  //     0 data races, 0 false proofs, < 0.3 ms clean move-boundary drain!
  // ===========================================================================
  struct HeteroJob {
    enum Kind : uint8_t {
      kInternalHSearch = 0,
      kInternalInferior = 1,
      kRootDfpn = 2,
      kRootMoveSolve = 3,
      kPvNodeSolve = 4,
    };
    uint64_t move_gen = 0;
    Kind kind = kInternalHSearch;
    int32_t node_idx = -1;
    int8_t root_move_sq = -1;
    uint8_t has_live_mask = 0;
    uint8_t do_hsearch = 0;
    uint8_t do_inferior = 0;
    uint8_t do_dfpn = 0;
    uint8_t path_len = 0;
    int16_t hsearch_max_car = 14;
    int32_t hsearch_max_ops = 12000;
    int32_t dfpn_max_nodes = 16000;
    double dfpn_ms = 18.0;
    hexm::Hash128 node_hash{};
    hexm::HexBoard board{};
    uint8_t live_mask[hexm::kHN]{};
    int32_t path[hexm::kHN + 1]{};
  };

  struct HeteroResult {
    uint64_t move_gen = 0;
    HeteroJob::Kind kind = HeteroJob::kInternalHSearch;
    int32_t node_idx = -1;
    int8_t root_move_sq = -1;
    int8_t proven = 0;       // +1: STM of job.board wins, -1: STM loses, 0: unknown
    int8_t win_move = -1;    // concrete legal winning square on job.board if proven == +1
    int8_t proof_src = 0;    // 1=vc/inf, 2=hsearch, 3=dfpn
    uint8_t has_must = 0;
    uint8_t has_pruned = 0;
    uint8_t path_len = 0;
    hexm::Hash128 node_hash{};
    uint8_t must_play[hexm::kHN]{};
    uint8_t pruned[hexm::kHN]{};
    int32_t path[hexm::kHN + 1]{};
  };

  class HeteroCpuSolverPool {
   public:
    HeteroCpuSolverPool(int n_threads, const hexm::DfpnConfig& dcfg)
        : n_threads_(std::max(1, n_threads)) {
      solvers_.reserve(static_cast<size_t>(n_threads_));
      for (int i = 0; i < n_threads_; ++i) {
        solvers_.push_back(std::make_unique<hexm::DfpnSolver>(dcfg));
      }
      workers_.reserve(static_cast<size_t>(n_threads_));
      for (int i = 0; i < n_threads_; ++i) {
        workers_.emplace_back([this, i]() { WorkerMain(i); });
      }
    }

    ~HeteroCpuSolverPool() { Shutdown(); }

    void Shutdown() {
      EndMove();
      {
        std::lock_guard<std::mutex> lk(mu_);
        if (shutdown_) return;
        shutdown_ = true;
      }
      cv_.notify_all();
      for (auto& th : workers_) {
        if (th.joinable()) th.join();
      }
      workers_.clear();
    }

    void BeginMove(uint64_t gen) {
      std::lock_guard<std::mutex> lk(mu_);
      hi_q_.clear();
      lo_q_.clear();
      done_q_.clear();
      hi_q_sz_.store(0, std::memory_order_relaxed);
      done_count_.store(0, std::memory_order_release);
      move_gen_.store(gen, std::memory_order_release);
      root_win_move_.store(-1, std::memory_order_release);
      stop_move_.store(false, std::memory_order_release);
    }

    void EndMove() {
      stop_move_.store(true, std::memory_order_release);
      std::unique_lock<std::mutex> lk(mu_);
      hi_q_.clear();
      lo_q_.clear();
      hi_q_sz_.store(0, std::memory_order_relaxed);
      done_cv_.wait(lk, [&]() { return active_workers_ == 0; });
    }

    void ClearAllTT() {
      // Caller must call EndMove() first so active_workers_ == 0!
      for (auto& s : solvers_) s->ClearTT();
    }

    bool PushHi(const HeteroJob& job) {
      if (hi_q_sz_.load(std::memory_order_relaxed) >= 64u) return false;
      {
        std::lock_guard<std::mutex> lk(mu_);
        if (shutdown_ || stop_move_.load(std::memory_order_relaxed)) return false;
        if (hi_q_.size() >= 64u) return false;
        hi_q_.push_back(job);
        hi_q_sz_.store(uint32_t(hi_q_.size()), std::memory_order_relaxed);
      }
      cv_.notify_one();
      return true;
    }

    bool PushLo(const HeteroJob& job) {
      {
        std::lock_guard<std::mutex> lk(mu_);
        if (shutdown_ || stop_move_.load(std::memory_order_relaxed)) return false;
        if (lo_q_.size() >= 48u) return false;
        lo_q_.push_back(job);
      }
      cv_.notify_one();
      return true;
    }

    void DrainDone(std::vector<HeteroResult>& out) {
      out.clear();
      if (done_count_.load(std::memory_order_acquire) == 0u) return;
      std::lock_guard<std::mutex> lk(mu_);
      if (!done_q_.empty()) done_q_.swap(out);
      done_count_.store(0u, std::memory_order_release);
    }

    int RootWinMove() const { return root_win_move_.load(std::memory_order_acquire); }
    int NumThreads() const { return n_threads_; }

   private:
    void ExecuteJob(int wid, const HeteroJob& job, HeteroResult& res) {
      res = HeteroResult{};
      res.move_gen = job.move_gen;
      res.kind = job.kind;
      res.node_idx = job.node_idx;
      res.root_move_sq = job.root_move_sq;
      res.node_hash = job.node_hash;
      res.path_len = job.path_len;
      if (job.path_len > 0) {
        std::memcpy(res.path, job.path, static_cast<size_t>(job.path_len) * sizeof(int32_t));
      }

      if (stop_move_.load(std::memory_order_acquire) ||
          job.move_gen != move_gen_.load(std::memory_order_acquire)) {
        return;
      }

      const hexm::HexBoard& b = job.board;
      if (job.kind == HeteroJob::kInternalInferior) {
        int inf_wsq = -1;
        const int inf_wl = hexm::CheckInferiorWinLoss(b, inf_wsq);
        if (inf_wl > 0 && inf_wsq >= 0 && b.Legal(inf_wsq)) {
          res.proven = 1;
          res.win_move = int8_t(inf_wsq);
          res.proof_src = 1;
          return;
        }
        if (inf_wl < 0) {
          res.proven = -1;
          res.proof_src = 1;
          return;
        }
        int cnt = 0;
        if (job.do_inferior) {
          cnt = hexm::FindInferiorPrunableCells(b, job.has_live_mask ? job.live_mask : nullptr, res.pruned);
        } else if (!job.has_live_mask) {
          cnt = hexm::FindDeadCells(b, res.pruned);
        }
        res.has_pruned = (cnt > 0) ? 1 : 0;
        return;
      }

      if (job.kind == HeteroJob::kInternalHSearch) {
        int inf_wsq = -1;
        const int inf_wl = hexm::CheckInferiorWinLoss(b, inf_wsq);
        if (inf_wl > 0 && inf_wsq >= 0 && b.Legal(inf_wsq)) {
          res.proven = 1;
          res.win_move = int8_t(inf_wsq);
          res.proof_src = 1;
          return;
        }
        if (inf_wl < 0) {
          res.proven = -1;
          res.proof_src = 1;
          return;
        }
        hexm::HSearchConfig hcfg;
        hcfg.max_carrier = int(job.hsearch_max_car);
        hcfg.max_ops = job.hsearch_max_ops;
        hexm::HSearchResult hr;
        hexm::AnalyzeHSearch(b, hr, hcfg);
        if (hr.status == hexm::kHsMeWin && hr.win_move >= 0 && b.Legal(hr.win_move)) {
          res.proven = 1;
          res.win_move = int8_t(hr.win_move);
          res.proof_src = 2;
        } else if (hr.status == hexm::kHsOppWin) {
          res.proven = -1;
          res.proof_src = 2;
        } else if (hr.status == hexm::kHsMustPlay && hr.n_must > 0) {
          std::memcpy(res.must_play, hr.must_play, hexm::kHN);
          res.has_must = 1;
        }
        return;
      }

      if (job.kind == HeteroJob::kRootDfpn) {
        const hexm::DfpnResult dr = solvers_[static_cast<size_t>(wid)]->Solve(
            b, job.dfpn_ms, job.dfpn_max_nodes, &stop_move_);
        if (dr.outcome == hexm::kDfpnWin && dr.win_move >= 0 && b.Legal(dr.win_move)) {
          res.proven = 1;
          res.win_move = int8_t(dr.win_move);
          res.proof_src = 3;
          root_win_move_.store(dr.win_move, std::memory_order_release);
        } else if (dr.outcome == hexm::kDfpnLoss) {
          res.proven = -1;
          res.proof_src = 3;
        }
        return;
      }

      // kRootMoveSolve (child of root: STM is OPP) OR kPvNodeSolve (PV grandchild / internal node)
      if (b.winner != 0) {
        res.proven = (b.winner == b.to_move) ? 1 : -1;
        res.proof_src = 1;
      } else {
        const int w1 = (b.n_stones >= 19) ? b.FindWinningMove() : -1;
        if (w1 >= 0 && b.Legal(w1)) {
          res.proven = 1;
          res.win_move = int8_t(w1);
          res.proof_src = 1;
        }
      }
      if (res.proven == 0 && b.n_stones >= 7) {
        int inf_wsq = -1;
        const int inf_wl = hexm::CheckInferiorWinLoss(b, inf_wsq);
        if (inf_wl > 0 && inf_wsq >= 0 && b.Legal(inf_wsq)) {
          res.proven = 1;
          res.win_move = int8_t(inf_wsq);
          res.proof_src = 1;
        } else if (inf_wl < 0) {
          res.proven = -1;
          res.proof_src = 1;
        }
      }
      if (res.proven == 0 && b.n_stones >= 7) {
        hexm::VcResult vr;
        hexm::AnalyzeVc(b, vr, /*filter_mustplay=*/true);
        if (vr.status == hexm::kVcMeWin && vr.win_move >= 0 && b.Legal(vr.win_move)) {
          res.proven = 1;
          res.win_move = int8_t(vr.win_move);
          res.proof_src = 1;
        } else if (vr.status == hexm::kVcOppWin) {
          res.proven = -1;
          res.proof_src = 1;
        } else if (vr.status == hexm::kVcMustPlay && vr.n_must > 0) {
          std::memcpy(res.must_play, vr.must_play, hexm::kHN);
          res.has_must = 1;
        }
      }
      if (res.proven == 0 && job.do_hsearch && b.n_stones >= 7 &&
          !stop_move_.load(std::memory_order_acquire)) {
        hexm::HSearchConfig hcfg;
        hcfg.max_carrier = int(job.hsearch_max_car);
        hcfg.max_ops = job.hsearch_max_ops;
        hexm::HSearchResult hr;
        hexm::AnalyzeHSearch(b, hr, hcfg);
        if (hr.status == hexm::kHsMeWin && hr.win_move >= 0 && b.Legal(hr.win_move)) {
          res.proven = 1;
          res.win_move = int8_t(hr.win_move);
          res.proof_src = 2;
        } else if (hr.status == hexm::kHsOppWin) {
          res.proven = -1;
          res.proof_src = 2;
        } else if (hr.status == hexm::kHsMustPlay && hr.n_must > 0) {
          if (!res.has_must) {
            std::memcpy(res.must_play, hr.must_play, hexm::kHN);
            res.has_must = 1;
          } else {
            int ic = 0;
            for (int sq = 0; sq < hexm::kHN; ++sq) {
              res.must_play[sq] = uint8_t(res.must_play[sq] & hr.must_play[sq]);
              ic += res.must_play[sq];
            }
            if (ic == 0) {
              res.proven = -1;
              res.proof_src = 2;
              res.has_must = 0;
            }
          }
        }
      }
      if (res.proven == 0 && job.do_inferior && !stop_move_.load(std::memory_order_acquire)) {
        const int cnt = hexm::FindInferiorPrunableCells(
            b, res.has_must ? res.must_play : nullptr, res.pruned);
        res.has_pruned = (cnt > 0) ? 1 : 0;
      }
      if (res.proven == 0 && job.do_dfpn && !stop_move_.load(std::memory_order_acquire)) {
        const hexm::DfpnResult dr = solvers_[static_cast<size_t>(wid)]->Solve(
            b, job.dfpn_ms, job.dfpn_max_nodes, &stop_move_);
        if (dr.outcome == hexm::kDfpnWin && dr.win_move >= 0 && b.Legal(dr.win_move)) {
          res.proven = 1;
          res.win_move = int8_t(dr.win_move);
          res.proof_src = 3;
        } else if (dr.outcome == hexm::kDfpnLoss) {
          res.proven = -1;
          res.proof_src = 3;
        }
      }
      if (job.kind == HeteroJob::kRootMoveSolve && res.proven < 0 && job.root_move_sq >= 0) {
        // Opponent loses after we play root_move_sq -> root wins immediately!
        root_win_move_.store(int(job.root_move_sq), std::memory_order_release);
      }
    }

    void WorkerMain(int wid) {
      while (true) {
        HeteroJob job;
        {
          std::unique_lock<std::mutex> lk(mu_);
          cv_.wait(lk, [&]() {
            if (shutdown_) return true;
            if (stop_move_.load(std::memory_order_acquire)) return false;
            return !hi_q_.empty() || !lo_q_.empty();
          });
          if (shutdown_) return;
          if (!hi_q_.empty()) {
            job = hi_q_.front();
            hi_q_.pop_front();
            hi_q_sz_.store(uint32_t(hi_q_.size()), std::memory_order_relaxed);
          } else if (!lo_q_.empty()) {
            job = lo_q_.front();
            lo_q_.pop_front();
          } else {
            continue;
          }
          ++active_workers_;
        }

        HeteroResult res;
        ExecuteJob(wid, job, res);

        const bool useful = (res.proven != 0 || res.has_must != 0 || res.has_pruned != 0);
        {
          std::lock_guard<std::mutex> lk(mu_);
          if (useful && res.move_gen == move_gen_.load(std::memory_order_acquire)) {
            done_q_.push_back(res);
            done_count_.store(uint32_t(done_q_.size()), std::memory_order_release);
          }
          if (--active_workers_ == 0) done_cv_.notify_all();
        }
      }
    }

    int n_threads_ = 1;
    std::vector<std::unique_ptr<hexm::DfpnSolver>> solvers_;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    std::deque<HeteroJob> hi_q_;
    std::deque<HeteroJob> lo_q_;
    std::vector<HeteroResult> done_q_;
    int active_workers_ = 0;
    bool shutdown_ = false;
    std::atomic<bool> stop_move_{true};
    std::atomic<uint64_t> move_gen_{0};
    std::atomic<int> root_win_move_{-1};
    std::atomic<uint32_t> done_count_{0};
    std::atomic<uint32_t> hi_q_sz_{0};
  };

  void ApplyMustPlayMaskToNode(int ni, int depth_for_wback, const uint8_t must_play[hexm::kHN],
                               GpuSearchStats& st) {
    Node& n = nodes_[ni];
    if (n.n_edges <= 1 || n.max_child_idx < -1) return;
    int kept = 0, newly_pruned = 0;
    float sum = 0.f;
    for (int e = n.first_edge; e < n.first_edge + n.n_edges; ++e) {
      if (edges_[e].pruned) continue;
      if (must_play[edges_[e].move]) {
        ++kept;
        sum += edges_[e].prior;
      } else {
        ++newly_pruned;
      }
    }
    if (newly_pruned == 0 || kept == 0) return;
    const float inv = (sum > 1e-12f) ? (1.f / sum) : (1.f / float(kept));
    for (int e = n.first_edge; e < n.first_edge + n.n_edges; ++e) {
      if (edges_[e].pruned) continue;
      if (!must_play[edges_[e].move]) edges_[e].pruned = 1;
      else edges_[e].prior = (sum > 1e-12f) ? (edges_[e].prior * inv) : inv;
    }
    ++st.hs_must;
    ++st.hetero_prunes;
    if (p_.use_weighted_backup && depth_for_wback >= 0) MarkDirtyWeighted(ni, depth_for_wback);
  }

  void ApplyPrunedMaskToNode(int ni, int depth_for_wback, const uint8_t pruned[hexm::kHN],
                             GpuSearchStats& st) {
    Node& n = nodes_[ni];
    if (n.n_edges <= 1 || n.max_child_idx < -1) return;
    int kept = 0, newly_pruned = 0;
    float sum = 0.f;
    for (int e = n.first_edge; e < n.first_edge + n.n_edges; ++e) {
      if (edges_[e].pruned) continue;
      if (edges_[e].child < 0 && pruned[edges_[e].move]) {
        ++newly_pruned;
      } else {
        ++kept;
        sum += edges_[e].prior;
      }
    }
    if (newly_pruned == 0 || kept == 0) return;
    const float inv = (sum > 1e-12f) ? (1.f / sum) : (1.f / float(kept));
    for (int e = n.first_edge; e < n.first_edge + n.n_edges; ++e) {
      if (edges_[e].pruned) continue;
      if (edges_[e].child < 0 && pruned[edges_[e].move]) edges_[e].pruned = 1;
      else edges_[e].prior = (sum > 1e-12f) ? (edges_[e].prior * inv) : inv;
    }
    ++st.hetero_prunes;
    if (p_.use_weighted_backup && depth_for_wback >= 0) MarkDirtyWeighted(ni, depth_for_wback);
  }

  bool ValidatePathLinks(const int32_t* path, int path_len, int expected_leaf) const {
    if (path_len < 1 || path[0] != 0 || path[path_len - 1] != expected_leaf) return false;
    for (int k = 0; k < path_len; ++k) {
      if (path[k] < 0 || path[k] >= int(nodes_.size())) return false;
    }
    for (int k = 0; k < path_len - 1; ++k) {
      const Node& nu = nodes_[path[k]];
      bool found = false;
      for (int e = nu.first_edge; e < nu.first_edge + nu.n_edges; ++e) {
        if (edges_[e].child == path[k + 1]) { found = true; break; }
      }
      if (!found) return false;
    }
    return true;
  }

  void DispatchInitialHeteroJobs(double rem_ms) {
    if (!hetero_pool_ || root_board_.n_stones < 6) return;
    const int n_empty = hexm::kHN - int(root_board_.n_stones);
    const bool allow_root_dfpn = p_.use_dfpn && ((n_empty <= p_.dfpn_max_empty) || (root_n_must_ > 0 && root_n_must_ <= 12));
    const bool allow_child_dfpn = p_.use_dfpn && ((n_empty <= p_.dfpn_max_empty + 6) || (root_n_must_ > 0 && root_n_must_ <= 14));

    if (allow_root_dfpn) {
      HeteroJob rj{};
      rj.move_gen = hetero_move_gen_;
      rj.kind = HeteroJob::kRootDfpn;
      rj.node_idx = 0;
      rj.node_hash = nodes_[0].hash;
      rj.board = root_board_;
      rj.do_dfpn = 1;
      rj.dfpn_ms = rem_ms;
      rj.dfpn_max_nodes = p_.dfpn_max_nodes * 4;
      hetero_pool_->PushLo(rj);
    }

    // Dispatch top K unproved root children immediately at t=0 (prior/visit sorted!)
    const Node& r = nodes_[0];
    int cands[hexm::kHN];
    int nc = 0;
    for (int e = r.first_edge; e < r.first_edge + r.n_edges; ++e) {
      const Edge& ed = edges_[e];
      if (ed.pruned) continue;
      if (ed.child >= 0 && nodes_[ed.child].proven != 0) continue;
      cands[nc++] = e;
    }
    std::stable_sort(cands, cands + nc, [&](int a, int b) {
      if (edges_[a].edge_N != edges_[b].edge_N) return edges_[a].edge_N > edges_[b].edge_N;
      return edges_[a].prior > edges_[b].prior;
    });

    const int max_ch = std::min(nc, std::max(1, p_.hetero_pv_children));
    const double child_ms = std::min(double(p_.hetero_dfpn_ms), std::max(2.0, rem_ms * 0.45));
    for (int i = 0; i < max_ch; ++i) {
      const Edge& ed = edges_[cands[i]];
      const int mv = int(ed.move);
      if (!root_board_.Legal(mv) || hetero_root_mv_sent_[mv]) continue;
      hetero_root_mv_sent_[mv] = 1;
      HeteroJob cj{};
      cj.move_gen = hetero_move_gen_;
      cj.kind = HeteroJob::kRootMoveSolve;
      cj.node_idx = ed.child;
      cj.root_move_sq = int8_t(mv);
      cj.node_hash = nodes_[0].hash;
      cj.board = root_board_;
      cj.board.Play(mv);
      cj.do_hsearch = p_.use_hsearch ? 1 : 0;
      cj.do_inferior = p_.use_capture_prune ? 1 : 0;
      cj.do_dfpn = allow_child_dfpn ? 1 : 0;
      cj.hsearch_max_car = int16_t(std::max(p_.hsearch_max_car, 16));
      cj.hsearch_max_ops = std::max(p_.hsearch_max_ops * 2, 24000);
      cj.dfpn_max_nodes = p_.hetero_dfpn_nodes;
      cj.dfpn_ms = child_ms;
      hetero_pool_->PushLo(cj);
    }
  }

  void DispatchPvGrandchildrenHeteroJobs(double rem_ms) {
    if (!hetero_pool_ || nodes_[0].proven != 0 || root_board_.n_stones < 6) return;
    const int n_empty = hexm::kHN - int(root_board_.n_stones);
    const bool allow_dfpn = p_.use_dfpn && ((n_empty <= p_.dfpn_max_empty + 8) || (root_n_must_ > 0 && root_n_must_ <= 16));
    const double gc_ms = std::min(double(p_.hetero_dfpn_ms) * 0.75, std::max(1.5, rem_ms * 0.35));

    // 1) Catch any newly rising top-8 root children not yet dispatched
    const Node& r = nodes_[0];
    int rcands[hexm::kHN];
    int nrc = 0;
    for (int e = r.first_edge; e < r.first_edge + r.n_edges; ++e) {
      const Edge& ed = edges_[e];
      if (ed.pruned || ed.child < 0) continue;
      const Node& cn = nodes_[ed.child];
      if (cn.expanding || cn.terminal || cn.proven != 0) continue;
      rcands[nrc++] = e;
    }
    std::stable_sort(rcands, rcands + nrc, [&](int a, int b) {
      if (edges_[a].edge_N != edges_[b].edge_N) return edges_[a].edge_N > edges_[b].edge_N;
      return edges_[a].prior > edges_[b].prior;
    });

    int sent = 0;
    const int top_r = std::min(nrc, std::max(1, p_.hetero_pv_children));
    for (int i = 0; i < top_r && sent < 4; ++i) {
      const Edge& ed = edges_[rcands[i]];
      const int mv = int(ed.move);
      if (!hetero_root_mv_sent_[mv] && root_board_.Legal(mv)) {
        hetero_root_mv_sent_[mv] = 1;
        HeteroJob cj{};
        cj.move_gen = hetero_move_gen_;
        cj.kind = HeteroJob::kRootMoveSolve;
        cj.node_idx = ed.child;
        cj.root_move_sq = int8_t(mv);
        cj.node_hash = nodes_[0].hash;
        cj.board = root_board_;
        cj.board.Play(mv);
        cj.do_hsearch = p_.use_hsearch ? 1 : 0;
        cj.do_inferior = p_.use_capture_prune ? 1 : 0;
        cj.do_dfpn = allow_dfpn ? 1 : 0;
        cj.hsearch_max_car = int16_t(std::max(p_.hsearch_max_car, 16));
        cj.hsearch_max_ops = std::max(p_.hsearch_max_ops * 2, 24000);
        cj.dfpn_max_nodes = p_.hetero_dfpn_nodes;
        cj.dfpn_ms = gc_ms;
        if (hetero_pool_->PushLo(cj)) ++sent;
      }
    }

    // 2) Dispatch top 2 PV grandchildren under top 3 root children!
    const int pv_r = std::min(nrc, 3);
    for (int i = 0; i < pv_r && sent < 6; ++i) {
      const Edge& red = edges_[rcands[i]];
      const int c = red.child;
      const Node& cn = nodes_[c];
      if (cn.N < 16 || cn.n_edges <= 0 || cn.max_child_idx < 0) continue;
      hexm::HexBoard cb = root_board_;
      if (!cb.Play(red.move) || cb.winner != 0) continue;

      int gc_edges[hexm::kHN];
      int ngc = 0;
      const int lim = std::min<int>(int(cn.n_edges) - 1, int(cn.max_child_idx));
      for (int loc = 0; loc <= lim; ++loc) {
        const Edge& ged = edges_[cn.first_edge + loc];
        if (ged.pruned || ged.child < 0) continue;
        const Node& gcn = nodes_[ged.child];
        if (gcn.expanding || gcn.terminal || gcn.proven != 0 || gcn.N < 8) continue;
        gc_edges[ngc++] = cn.first_edge + loc;
      }
      std::stable_sort(gc_edges, gc_edges + ngc, [&](int a, int b) {
        return edges_[a].edge_N > edges_[b].edge_N;
      });
      for (int j = 0; j < std::min(ngc, 2) && sent < 6; ++j) {
        const Edge& ged = edges_[gc_edges[j]];
        const int gc = ged.child;
        if (std::find(hetero_pv_sent_.begin(), hetero_pv_sent_.end(), gc) != hetero_pv_sent_.end()) continue;
        hexm::HexBoard gcb = cb;
        if (!gcb.Play(ged.move) || gcb.winner != 0) continue;
        hetero_pv_sent_.push_back(gc);
        HeteroJob gj{};
        gj.move_gen = hetero_move_gen_;
        gj.kind = HeteroJob::kPvNodeSolve;
        gj.node_idx = gc;
        gj.node_hash = nodes_[gc].hash;
        gj.board = gcb;
        gj.do_hsearch = p_.use_hsearch ? 1 : 0;
        gj.do_inferior = p_.use_capture_prune ? 1 : 0;
        gj.do_dfpn = allow_dfpn ? 1 : 0;
        gj.hsearch_max_car = int16_t(p_.hsearch_max_car);
        gj.hsearch_max_ops = p_.hsearch_max_ops;
        gj.dfpn_max_nodes = p_.hetero_dfpn_nodes;
        gj.dfpn_ms = gc_ms;
        gj.path_len = 3;
        gj.path[0] = 0;
        gj.path[1] = c;
        gj.path[2] = gc;
        if (hetero_pool_->PushLo(gj)) ++sent;
      }
    }
  }

  void EnqueueOffloadedInternalJob(HeteroJob::Kind kind, int ni, const hexm::HexBoard& b,
                                   const int32_t* path, int path_len) {
    if (!hetero_pool_ || path_len <= 0 || path_len > hexm::kHN + 1) return;
    HeteroJob j{};
    j.move_gen = hetero_move_gen_;
    j.kind = kind;
    j.node_idx = ni;
    j.node_hash = nodes_[ni].hash;
    j.board = b;
    j.path_len = uint8_t(path_len);
    std::memcpy(j.path, path, static_cast<size_t>(path_len) * sizeof(int32_t));
    if (kind == HeteroJob::kInternalHSearch) {
      j.do_hsearch = 1;
      j.hsearch_max_car = int16_t(p_.hsearch_max_car);
      j.hsearch_max_ops = p_.hsearch_max_ops;
    } else {
      j.do_inferior = p_.use_capture_prune ? 1 : 0;
      const Node& n = nodes_[ni];
      if (n.n_edges > 1 && n.max_child_idx >= -1) {
        int live_cnt = 0;
        for (int e = n.first_edge; e < n.first_edge + n.n_edges; ++e) {
          if (!edges_[e].pruned) {
            j.live_mask[edges_[e].move] = 1;
            ++live_cnt;
          }
        }
        const int n_empty = hexm::kHN - int(b.n_stones);
        if (live_cnt > 1 && live_cnt < n_empty) j.has_live_mask = 1;
      }
    }
    hetero_pool_->PushHi(j);
  }

  void HarvestHeteroResults(GpuSearchStats& st, int& async_win_move) {
    if (!hetero_pool_) return;
    hetero_pool_->DrainDone(hetero_harvest_tmp_);
    for (const HeteroResult& res : hetero_harvest_tmp_) {
      if (res.move_gen != hetero_move_gen_) continue;

      if (res.kind == HeteroJob::kRootDfpn) {
        if (nodes_[0].hash.h0 != res.node_hash.h0 || nodes_[0].hash.h1 != res.node_hash.h1) continue;
        if (res.proven > 0 && res.win_move >= 0 && root_board_.Legal(int(res.win_move))) {
          nodes_[0].proven = 1;
          nodes_[0].proven_win_move = res.win_move;
          async_win_move = int(res.win_move);
          ++st.hetero_proofs;
        } else if (res.proven < 0 && nodes_[0].proven == 0) {
          nodes_[0].proven = -1;
          ++st.hetero_proofs;
          ++st.dfpn_solved;
        }
        continue;
      }

      if (res.kind == HeteroJob::kRootMoveSolve) {
        if (nodes_[0].hash.h0 != res.node_hash.h0 || nodes_[0].hash.h1 != res.node_hash.h1) continue;
        const int mv = int(res.root_move_sq);
        if (mv < 0 || !root_board_.Legal(mv)) continue;
        // Find matching root edge
        int re = -1;
        const Node& r = nodes_[0];
        for (int e = r.first_edge; e < r.first_edge + r.n_edges; ++e) {
          if (int(edges_[e].move) == mv) { re = e; break; }
        }
        if (re < 0) continue;
        const int ch = edges_[re].child;

        if (res.proven < 0) {
          // Opponent loses after we play mv -> ROOT WINS IMMEDIATELY!
          nodes_[0].proven = 1;
          nodes_[0].proven_win_move = int8_t(mv);
          async_win_move = mv;
          if (ch >= 0 && !nodes_[ch].expanding) {
            nodes_[ch].proven = -1;
            nodes_[ch].terminal = 1;
          }
          ++st.hetero_proofs;
          if (res.proof_src == 1) ++st.vc_proofs;
          else if (res.proof_src == 2) ++st.hs_proofs;
          else if (res.proof_src == 3) ++st.dfpn_solved;
          continue;
        }
        if (res.proven > 0) {
          // Opponent has a forced win after we play mv -> mv is a refuted blunder!
          ++st.hetero_proofs;
          if (res.proof_src == 1) ++st.vc_proofs;
          else if (res.proof_src == 2) ++st.hs_proofs;
          else if (res.proof_src == 3) ++st.dfpn_solved;
          if (ch >= 0 && !nodes_[ch].expanding) {
            if (nodes_[ch].proven == 0) {
              nodes_[ch].proven = 1;
              if (res.win_move >= 0) nodes_[ch].proven_win_move = res.win_move;
              int32_t p2[2] = {0, ch};
              PropagateProvenArr(p2, 2);
              if (p_.use_weighted_backup) MarkDirtyWeighted(0, 0);
            }
          } else if (ch < 0 && !edges_[re].pruned) {
            int live = 0;
            float sum = 0.f;
            for (int e = r.first_edge; e < r.first_edge + r.n_edges; ++e) {
              if (!edges_[e].pruned && e != re) { ++live; sum += edges_[e].prior; }
            }
            if (live > 0) {
              edges_[re].pruned = 1;
              const float inv = (sum > 1e-12f) ? (1.f / sum) : (1.f / float(live));
              for (int e = r.first_edge; e < r.first_edge + r.n_edges; ++e) {
                if (!edges_[e].pruned) edges_[e].prior = (sum > 1e-12f) ? (edges_[e].prior * inv) : inv;
              }
              if (p_.use_weighted_backup) MarkDirtyWeighted(0, 0);
            }
          }
          continue;
        }
        // Unproven root child: apply exact H-Search must_play / inferior prune if expanded!
        if (ch >= 0 && !nodes_[ch].expanding && nodes_[ch].proven == 0) {
          if (res.has_must) ApplyMustPlayMaskToNode(ch, 1, res.must_play, st);
          if (res.has_pruned) ApplyPrunedMaskToNode(ch, 1, res.pruned, st);
        }
        continue;
      }

      // kInternalHSearch, kInternalInferior, kPvNodeSolve: verify node_idx & exact 128-bit hash!
      const int ni = res.node_idx;
      if (ni <= 0 || ni >= int(nodes_.size())) continue;
      Node& n = nodes_[ni];
      if (n.expanding || n.hash.h0 != res.node_hash.h0 || n.hash.h1 != res.node_hash.h1) continue;

      if (res.proven != 0) {
        if (n.proven == 0) {
          n.proven = res.proven;
          if (res.proven > 0 && res.win_move >= 0) n.proven_win_move = res.win_move;
          if (res.proven < 0) n.terminal = 1;
          ++st.hetero_proofs;
          if (res.proof_src == 1) ++st.vc_proofs;
          else if (res.proof_src == 2) ++st.hs_proofs;
          else if (res.proof_src == 3) ++st.dfpn_solved;
          if (ValidatePathLinks(res.path, int(res.path_len), ni)) {
            PropagateProvenArr(res.path, int(res.path_len));
            if (p_.use_weighted_backup) {
              for (int d = int(res.path_len) - 2; d >= 0; --d) MarkDirtyWeighted(res.path[d], d);
            }
            if (nodes_[0].proven > 0 && nodes_[0].proven_win_move >= 0 &&
                root_board_.Legal(int(nodes_[0].proven_win_move))) {
              async_win_move = int(nodes_[0].proven_win_move);
            }
          }
        }
        continue;
      }
      if (n.proven == 0) {
        const int d_wb = (res.path_len > 0) ? (int(res.path_len) - 1) : -1;
        if (res.has_must) ApplyMustPlayMaskToNode(ni, d_wb, res.must_play, st);
        if (res.has_pruned) ApplyPrunedMaskToNode(ni, d_wb, res.pruned, st);
      }
    }
  }

  void RunSegregatedBatchedLoop(std::chrono::steady_clock::time_point deadline, int max_sims,
                                GpuSearchStats& st, bool async_dfpn, bool hetero_active,
                                int& async_win_move) {
    using Clock = std::chrono::steady_clock;
    const int B = p_.batch_size;
    double batch_ema_us = 240.0;
    int32_t tmp_path[hexm::kHN + 1];
    int32_t tmp_edges[hexm::kHN];
    uint8_t path_moves[hexm::kHN];
    hexm::HexBoard b;

    warm_cnt_ = 0;
    cold_cnt_ = 0;
    max_dirty_d_ = -1;

    int inflight_cnt[2] = {0, 0};
    int cur_slot = 0;

    auto drain_slot = [&](int s) {
      if (inflight_cnt[s] > 0) {
        CommitSlot(s, inflight_cnt[s], st);
        inflight_cnt[s] = 0;
      }
    };

    while (true) {
      if (hetero_active && hetero_pool_) {
        HarvestHeteroResults(st, async_win_move);
        const int hw = hetero_pool_->RootWinMove();
        if (hw >= 0 && root_board_.Legal(hw)) {
          async_win_move = hw;
          break;
        }
        if (++hetero_batches_since_pv_ >= 4) {
          hetero_batches_since_pv_ = 0;
          const double rem_ms = (max_sims > 0)
                                    ? 100.0
                                    : std::max(0.5, std::chrono::duration<double, std::milli>(deadline - Clock::now()).count());
          if (rem_ms > 4.0) DispatchPvGrandchildrenHeteroJobs(rem_ms);
        }
      }
      if (async_dfpn && async_dfpn_->Done() && async_dfpn_->Outcome() == hexm::kDfpnWin) {
        const int wm = async_dfpn_->WinMove();
        if (wm >= 0 && root_board_.Legal(wm)) {
          async_win_move = wm;
          break;
        }
      }
      const int total_inflight = inflight_cnt[0] + inflight_cnt[1] + warm_cnt_ + cold_cnt_;
      if (async_win_move >= 0 || nodes_[0].proven != 0 || int(nodes_.size()) >= p_.max_nodes) break;
      if (max_sims > 0 && st.sims + total_inflight >= max_sims) break;
      if (max_sims <= 0) {
        const auto guard = (st.sims > 1)
                               ? std::chrono::microseconds(static_cast<int64_t>(0.95 * batch_ema_us))
                               : std::chrono::microseconds(0);
        if (Clock::now() + guard >= deadline) break;
      }

      const auto tb0 = Clock::now();
      const int sims_before = st.sims;
      int non_eval_guard = 0;
      int busy_hits = 0;
      bool hit_busy = false;
      const int cold_thresh = B;
      // Scale internal H-Search threshold with tree size: stays at p_.hsearch_min_visits (16) on
      // CPU-scale trees (N <= 1024), and focuses on top ~1.5% hottest PV nodes on 40k-sim GPU trees!
      const int eff_hs_min = (p_.hsearch_min_visits > 0)
                                 ? std::max(p_.hsearch_min_visits, nodes_[0].N >> 6)
                                 : 0;

      while (warm_cnt_ < B && cold_cnt_ < cold_thresh) {
        const int tot_pend = inflight_cnt[0] + inflight_cnt[1] + warm_cnt_ + cold_cnt_;
        if (nodes_[0].proven != 0 || int(nodes_.size()) >= p_.max_nodes) break;
        if (max_sims > 0 && st.sims + tot_pend >= max_sims) break;
        if (++non_eval_guard > B * 8 + 64) break;

        hexm::Hash128 cur_h = nodes_[0].hash;
        int path_len = 1;
        int depth = 0;
        tmp_path[0] = 0;
        int cur = 0;
        uint8_t cur_to_move = root_board_.to_move;
        int vloss_applied = 0;
        int synced_depth = -1;

        auto sync_board_full = [&](int target_depth) {
          if (synced_depth < 0) {
            b = root_board_;
            synced_depth = 0;
          }
          while (synced_depth < target_depth) {
            b.Play(path_moves[synced_depth]);
            ++synced_depth;
          }
        };

        auto undo_vloss = [&]() {
          for (int i = 0; i < vloss_applied; ++i) nodes_[tmp_path[i]].vloss_cnt -= 1;
        };

        while (true) {
          Node& n = nodes_[cur];
          if (n.terminal || n.proven != 0) {
            if (path_len >= 2 && nodes_[tmp_path[path_len - 2]].proven == 0) {
              PropagateProvenArr(tmp_path, path_len);
            }
            const float lv = (n.terminal || n.proven < 0) ? -1.0f : 1.0f;
            undo_vloss();
            BackupPathArr(tmp_path, tmp_edges, path_len, lv, /*update_leaf=*/true);
            ++st.sims;
            ++st.terminal_hits;
            break;
          }

          if (n.max_child_idx == -3) {
            if (synced_depth == depth) {
              MaterializeLazyLeaf(cur, b.cell, b.to_move);
            } else {
              uint8_t lcell[hexm::kHN];
              std::memcpy(lcell, root_board_.cell, hexm::kHN);
              uint8_t m = root_board_.to_move;
              for (int k = 0; k < depth; ++k) {
                lcell[path_moves[k]] = m;
                m = uint8_t(3 - m);
              }
              MaterializeLazyLeaf(cur, lcell, m);
            }
          } else if (n.max_child_idx == -2) {
            SortNodeEdges(cur);
          }

          if (p_.use_hsearch && eff_hs_min > 0 && cur > 0 && !(n.hs_done & 0x01) &&
              n.N >= eff_hs_min && (int(root_board_.n_stones) + depth) >= 7) {
            sync_board_full(depth);
            if (hetero_active && hetero_pool_) {
              n.hs_done |= 0x01;
              EnqueueOffloadedInternalJob(HeteroJob::kInternalHSearch, cur, b, tmp_path, path_len);
            } else {
              ApplyInternalHSearch(cur, b, tmp_path, path_len, st);
              if (nodes_[cur].proven != 0) {
                const float lv = (nodes_[cur].proven < 0) ? -1.0f : 1.0f;
                undo_vloss();
                BackupPathArr(tmp_path, tmp_edges, path_len, lv, /*update_leaf=*/true);
                ++st.sims;
                ++st.terminal_hits;
                break;
              }
            }
          }
          // Hoist internal FindInferiorPrunableCells to nodes reaching N >= 8 (root already pruned at N==0!):
          // avoids running expensive iterative fill-in on transient 1-3 visit leaves (~6x fewer calls!)
          if ((p_.use_capture_prune || p_.use_vc) && cur > 0 && !(n.hs_done & 0x02) && n.N >= 8) {
            sync_board_full(depth);
            if (hetero_active && hetero_pool_ && b.n_stones >= 12) {
              n.hs_done |= 0x02;
              EnqueueOffloadedInternalJob(HeteroJob::kInternalInferior, cur, b, tmp_path, path_len);
            } else {
              ApplyLazyInferiorPrune(cur, b, depth);
            }
          }
          const int e = SelectEdgeMt(cur);
          if (e < 0) {
            bool any_expanding = false;
            for (int k = n.first_edge; k < n.first_edge + n.n_edges; ++k) {
              if (edges_[k].pruned) continue;
              const int ch = edges_[k].child;
              if (ch >= 0 && nodes_[ch].expanding) { any_expanding = true; break; }
            }
            undo_vloss();
            if (!any_expanding) {
              nodes_[cur].proven = -1;
              PropagateProvenArr(tmp_path, path_len);
              BackupPathArr(tmp_path, tmp_edges, path_len, -1.0f, /*update_leaf=*/true);
              ++st.sims;
              ++st.terminal_hits;
            } else {
              hit_busy = true;
            }
            break;
          }

          n.vloss_cnt += 1;
          ++vloss_applied;
          const uint8_t mv = edges_[e].move;
          const uint8_t mover = cur_to_move;
          const int existing_ch = edges_[e].child;
          path_moves[depth] = mv;
          tmp_edges[depth] = e;
          ++depth;
          cur_to_move = uint8_t(3 - mover);
          if (p_.use_dag || p_.use_hetero) cur_h = hexm::HashAfterPlay(cur_h, mover, mv);

          if (existing_ch < 0) {
            const int16_t loc_e = int16_t(e - nodes_[cur].first_edge);
            if (p_.use_dag) {
              const int existing = DagFind(cur_h);
              if (existing >= 0) {
                edges_[e].child = existing;
                if (loc_e > nodes_[cur].max_child_idx) nodes_[cur].max_child_idx = loc_e;
                if (nodes_[existing].expanding) {
                  undo_vloss();
                  // Edge is now linked to `existing`, so SelectEdgeMt will skip it on retry!
                  if (++busy_hits >= 16) hit_busy = true;
                  break;
                }
                tmp_path[path_len++] = existing;
                ++st.dag_hits;
                const Node& ex = nodes_[existing];
                if (ex.proven != 0) PropagateProvenArr(tmp_path, path_len);
                const float lv = (ex.terminal || ex.proven < 0) ? -1.0f : (ex.proven > 0 ? 1.0f : ex.MeanQ());
                undo_vloss();
                BackupPathArr(tmp_path, tmp_edges, path_len, lv, /*update_leaf=*/false);
                ++st.sims;
                break;
              }
            }

            const int child = int(nodes_.size());
            nodes_.push_back(Node{});
            nodes_[child].hash = cur_h;
            edges_[e].child = child;
            if (loc_e > nodes_[cur].max_child_idx) nodes_[cur].max_child_idx = loc_e;
            if (p_.use_dag) DagInsert(cur_h, child);
            tmp_path[path_len++] = child;

            const int leaf_stones = int(root_board_.n_stones) + depth;
            if (leaf_stones >= 19 || synced_depth >= 0) {
              sync_board_full(depth);
            } else {
              // Fast <19-stone leaf cell stamp: 11x11 Hex cannot win or 1-ply win with <19 stones,
              // and neither AnalyzeVc nor CanonFromCells reads b.parent[] DSU!
              std::memcpy(b.cell, root_board_.cell, hexm::kHN);
              uint8_t m = root_board_.to_move;
              for (int k = 0; k < depth; ++k) {
                b.cell[path_moves[k]] = m;
                m = uint8_t(3 - m);
              }
              b.to_move = m;
              b.winner = 0;
              b.n_stones = uint8_t(leaf_stones);
            }

            if (b.winner != 0) {
              nodes_[child].terminal = 1;
              nodes_[child].proven = -1;
              nodes_[child].raw_v = -1.0f;
              PropagateProvenArr(tmp_path, path_len);
              undo_vloss();
              BackupPathArr(tmp_path, tmp_edges, path_len, -1.0f, /*update_leaf=*/true);
              ++st.sims;
              ++st.terminal_hits;
              break;
            }

            int8_t ch_prov = 0;
            uint8_t ch_term = 0;
            int win_mv = -1;
            bool did_vc = false;
            if (p_.exact_win_check && b.n_stones >= 19) {
              win_mv = b.FindWinningMove();
              if (win_mv >= 0) ch_prov = 1;
            }

            uint8_t must_buf[hexm::kHN];
            bool use_must = false;
            if (ch_prov == 0 && p_.use_vc && b.n_stones >= 7) {
              hexm::VcResult vr;
              hexm::AnalyzeVc(b, vr);
              if (vr.status == hexm::kVcMeWin && vr.win_move >= 0) {
                ch_prov = 1;
                win_mv = vr.win_move;
                did_vc = true;
              } else if (vr.status == hexm::kVcOppWin) {
                ch_term = 1;
                ch_prov = -1;
                did_vc = true;
              } else if (vr.status == hexm::kVcMustPlay && vr.n_must > 0) {
                std::memcpy(must_buf, vr.must_play, hexm::kHN);
                use_must = true;
              }
            }
            if (ch_prov != 0 || ch_term != 0) {
              nodes_[child].terminal = ch_term;
              nodes_[child].proven = ch_prov;
              nodes_[child].proven_win_move = int8_t(win_mv);
              nodes_[child].raw_v = (ch_prov > 0) ? 1.0f : -1.0f;
              if (ch_prov > 0 && win_mv >= 0) {
                nodes_[child].first_edge = int32_t(edges_.size());
                nodes_[child].n_edges = 1;
                edges_.push_back(Edge{1.0f, -1, 0, uint8_t(win_mv), 0});
              }
              PropagateProvenArr(tmp_path, path_len);
              undo_vloss();
              BackupPathArr(tmp_path, tmp_edges, path_len, nodes_[child].raw_v, /*update_leaf=*/true);
              ++st.sims;
              if (did_vc) ++st.vc_proofs;
              break;
            }

            uint8_t ct_leaf[hexm::kHN];
            CanonFromCells(b.cell, b.to_move, ct_leaf);
            const bool force_cold_d1 = (p_.cold_depth1 && depth <= 1);
            hexm::Hash128 canon_h{};
            if (p_.use_nn_cache) {
              canon_h = hexm::ComputeCanonHash(ct_leaf);
              if (!force_cold_d1) {
                float cv = 0.f;
                const float* cprobs = nullptr;
                if (NNCacheLookup(canon_h, cv, cprobs)) {
                  if (use_must) {
                    PopulateEdgesFromCells(child, b.cell, b.to_move, cprobs, must_buf, true);
                  } else {
                    nodes_[child].first_edge = AllocProbSlot(cprobs);
                    nodes_[child].n_edges = 0;
                    nodes_[child].max_child_idx = -3;
                  }
                  nodes_[child].raw_v = cv;
                  nodes_[child].state = -1;
                  nodes_[child].warm_hops = 0;
                  undo_vloss();
                  BackupPathArr(tmp_path, tmp_edges, path_len, cv, /*update_leaf=*/true);
                  ++st.nn_cache_hits;
                  ++st.sims;
                  break;
                }
              }
            }

            nodes_[child].expanding = 1;
            nodes_[child].vloss_cnt = 1;

            const int parent_hops = int(nodes_[cur].warm_hops);
            const bool hit_ref = force_cold_d1 || (p_.warm == kWarmParent && p_.warm_refresh > 0 &&
                                  (parent_hops + 1) >= p_.warm_refresh);
            int par_sid = -1;
            uint8_t map_opp = 0;
            if (!hit_ref && p_.warm == kWarmParent && nodes_[cur].state >= 0) {
              par_sid = nodes_[cur].state;
              map_opp = 1;
            } else if (!hit_ref && p_.warm == kWarmGrand) {
              if (path_len >= 3) par_sid = nodes_[tmp_path[path_len - 3]].state;
              else if (cur == 0) par_sid = nodes_[0].gp_state_for_children;
              map_opp = 0;
            }
            const bool is_warm = (par_sid >= 0);
            const int next_hops = is_warm ? std::min(120, parent_hops + 1) : 0;
            const bool skip_store = (p_.warm == kWarmParent && p_.warm_refresh > 0 &&
                                     next_hops >= p_.warm_refresh - 1);
            const int dst_sid = skip_store ? -1 : AllocSid();

            const int q_idx = is_warm ? warm_cnt_++ : cold_cnt_++;
            PendingLeaf& pl = is_warm ? warm_q_[static_cast<size_t>(q_idx)]
                                      : cold_q_[static_cast<size_t>(q_idx)];
            pl.child = child;
            pl.parent_edge = e;
            pl.dst_sid = dst_sid;
            pl.parent_hops = int16_t(parent_hops);
            pl.path_len = uint8_t(path_len);
            pl.did_warm = is_warm ? 1 : 0;
            pl.use_mask = use_must ? 1 : 0;
            pl.to_move = b.to_move;
            pl.canon_h = canon_h;
            std::memcpy(pl.path, tmp_path, static_cast<size_t>(path_len) * sizeof(int32_t));
            std::memcpy(pl.path_edges, tmp_edges, static_cast<size_t>(path_len - 1) * sizeof(int32_t));
            std::memcpy(pl.cell, b.cell, hexm::kHN);
            if (use_must) std::memcpy(pl.mask, must_buf, hexm::kHN);

            if (is_warm) {
              std::memcpy(warm_ct_.data() + static_cast<size_t>(q_idx) * hexm::kHN, ct_leaf, hexm::kHN);
              warm_tk_[static_cast<size_t>(q_idx)] =
                  BatchTask{par_sid, dst_sid, uint8_t(p_.kp_warm), uint8_t(p_.kc_warm), 1, map_opp};
            } else {
              std::memcpy(cold_ct_.data() + static_cast<size_t>(q_idx) * hexm::kHN, ct_leaf, hexm::kHN);
              cold_tk_[static_cast<size_t>(q_idx)] =
                  BatchTask{-1, dst_sid, uint8_t(p_.Kp_cold), uint8_t(p_.Kc_cold), 0, 0};
            }
            break;
          }

          tmp_path[path_len++] = existing_ch;
          // DAG edge-visit catch-up: pull Q from transposed node in O(1) (0 us)!
          if (p_.use_dag && !nodes_[existing_ch].terminal && nodes_[existing_ch].proven == 0 &&
              !nodes_[existing_ch].expanding && edges_[e].edge_N < nodes_[existing_ch].N) {
            ++st.dag_hits;
            const float lv = nodes_[existing_ch].MeanQ();
            undo_vloss();
            BackupPathArr(tmp_path, tmp_edges, path_len, lv, /*update_leaf=*/false);
            ++st.sims;
            break;
          }
          cur = existing_ch;
        }

        if (hit_busy) break;
      }

      if (p_.use_weighted_backup && max_dirty_d_ >= 0 && inflight_cnt[cur_slot ^ 1] == 0) {
        FlushDirtyWeightedStats();
      }

      // Avoid submitting a tiny partial batch if an inflight slot can be drained first to unlock tree!
      const int prev_slot = cur_slot ^ 1;
      if (hit_busy && inflight_cnt[prev_slot] > 0 && warm_cnt_ < (B >> 2) && cold_cnt_ < (B >> 1)) {
        drain_slot(prev_slot);
        continue;
      }

      const bool submit_warm = (warm_cnt_ > 0 && (warm_cnt_ >= B || hit_busy || cold_cnt_ == 0));
      const bool submit_cold = (!submit_warm && cold_cnt_ > 0);

      if (!submit_warm && !submit_cold) {
        if (inflight_cnt[0] > 0 || inflight_cnt[1] > 0) {
          drain_slot(prev_slot);
          drain_slot(cur_slot);
          continue;
        }
        if (st.sims > sims_before) continue;
        break;
      }

      drain_slot(cur_slot);
      if (submit_warm) {
        inflight_cnt[cur_slot] = warm_cnt_;
        SubmitQueue(cur_slot, false, st);
      } else {
        inflight_cnt[cur_slot] = cold_cnt_;
        SubmitQueue(cur_slot, true, st);
      }

      if (p_.async_pipeline) {
        drain_slot(prev_slot);
        cur_slot = prev_slot;
      } else {
        drain_slot(cur_slot);
      }

      const double b_us = std::chrono::duration<double, std::micro>(Clock::now() - tb0).count();
      batch_ema_us = 0.75 * batch_ema_us + 0.25 * b_us;
    }

    drain_slot(cur_slot ^ 1);
    drain_slot(cur_slot);
    auto cancel_queue = [&](std::vector<PendingLeaf>& q, int& q_cnt) {
      for (int i = 0; i < q_cnt; ++i) {
        const PendingLeaf& pl = q[static_cast<size_t>(i)];
        if (pl.parent_edge >= 0) edges_[pl.parent_edge].child = -1;
        // Leave nodes_[pl.child].expanding == 1 so SelectRootMove & TryReuseSubtree ignore it cleanly
        for (int k = 0; k < int(pl.path_len); ++k) nodes_[pl.path[k]].vloss_cnt -= 1;
        if (pl.dst_sid >= 0) free_sids_.push_back(pl.dst_sid);
      }
      q_cnt = 0;
    };
    const bool stop_early = (async_win_move >= 0) || (nodes_[0].proven != 0) ||
                            (max_sims <= 0 && Clock::now() >= deadline);
    if (stop_early) {
      cancel_queue(warm_q_, warm_cnt_);
      cancel_queue(cold_q_, cold_cnt_);
    } else {
      if (warm_cnt_ > 0) {
        const int n = warm_cnt_;
        SubmitQueue(0, false, st);
        CommitSlot(0, n, st);
      }
      if (cold_cnt_ > 0) {
        const int n = cold_cnt_;
        SubmitQueue(0, true, st);
        CommitSlot(0, n, st);
      }
    }
    if (p_.use_weighted_backup) FlushDirtyWeightedStats();
  }

  int FindChildMove(int ni, int mv) const {
    const Node& n = nodes_[ni];
    for (int e = n.first_edge; e < n.first_edge + n.n_edges; ++e) {
      if (!edges_[e].pruned && int(edges_[e].move) == mv) return edges_[e].child;
    }
    return -1;
  }

  // DAG-safe zero-copy GPU state pool subtree reuse!
  bool TryReuseSubtree(const hexm::HexBoard& target) {
    const int d = int(target.n_stones) - int(root_board_.n_stones);
    if (d < 0 || d > 2) return false;
    int target_node = 0;
    if (d == 0) {
      if (!SameBoard(root_board_, target)) return false;
    } else if (d == 1) {
      if (target.to_move == root_board_.to_move) return false;
      int m1 = -1;
      for (int sq = 0; sq < hexm::kHN; ++sq) {
        if (root_board_.cell[sq] == target.cell[sq]) continue;
        if (root_board_.cell[sq] == hexm::kEmpty && target.cell[sq] == root_board_.to_move && m1 < 0) m1 = sq;
        else return false;
      }
      if (m1 < 0) return false;
      target_node = FindChildMove(0, m1);
    } else {
      if (target.to_move != root_board_.to_move) return false;
      int m1 = -1, m2 = -1;
      const uint8_t p1 = root_board_.to_move, p2 = uint8_t(3 - p1);
      for (int sq = 0; sq < hexm::kHN; ++sq) {
        if (root_board_.cell[sq] == target.cell[sq]) continue;
        if (root_board_.cell[sq] == hexm::kEmpty && target.cell[sq] == p1 && m1 < 0) m1 = sq;
        else if (root_board_.cell[sq] == hexm::kEmpty && target.cell[sq] == p2 && m2 < 0) m2 = sq;
        else return false;
      }
      if (m1 < 0 || m2 < 0) return false;
      const int c1 = FindChildMove(0, m1);
      if (c1 < 0) return false;
      target_node = FindChildMove(c1, m2);
    }
    if (target_node < 0) return false;
    const Node& tr = nodes_[target_node];
    if (tr.terminal || tr.expanding || (tr.n_edges <= 0 && tr.max_child_idx != -3) || tr.proven < 0) return false;

    nn_tmp_.clear();
    ne_tmp_.clear();
    q_old_tmp_.clear();
    old_to_new_.assign(nodes_.size(), -1);
    if (p_.pool_cap > 0 && next_sid_ > 0) {
      std::memset(used_sid_.data(), 0, static_cast<size_t>(next_sid_));
    }
    if (next_pslot_ > 0) {
      used_pslot_.assign(static_cast<size_t>(next_pslot_), 0);
    }

    old_to_new_[target_node] = 0;
    nn_tmp_.push_back(tr);
    q_old_tmp_.push_back(target_node);
    if (tr.state >= 0 && tr.state < next_sid_) used_sid_[static_cast<size_t>(tr.state)] = 1;
    if (tr.max_child_idx == -3 && tr.first_edge >= 0 && tr.first_edge < next_pslot_) {
      used_pslot_[static_cast<size_t>(tr.first_edge)] = 1;
    }
    nn_tmp_[0].gp_state_for_children = -1;
    nn_tmp_[0].expanding = 0;
    nn_tmp_[0].vloss_cnt = 0;

    for (size_t qi = 0; qi < q_old_tmp_.size(); ++qi) {
      const int old_i = q_old_tmp_[qi];
      const Node& on = nodes_[old_i];
      if (on.max_child_idx == -3) {
        // Lazy leaf: zero edges to copy, preserve its leaf_probs_ slot!
        nn_tmp_[qi].first_edge = on.first_edge;
        nn_tmp_[qi].n_edges = 0;
        nn_tmp_[qi].max_child_idx = -3;
        continue;
      }
      const int e0 = int(ne_tmp_.size());
      int16_t mci = (on.max_child_idx == -2) ? -2 : -1;
      for (int e = on.first_edge; e < on.first_edge + on.n_edges; ++e) {
        Edge ed = edges_[e];
        if (ed.child >= 0) {
          const Node& oc = nodes_[ed.child];
          if (oc.expanding) {
            ed.child = -1;
            ed.edge_N = 0;
          } else {
            int ni = old_to_new_[ed.child];
            if (ni < 0) {
              ni = int(nn_tmp_.size());
              old_to_new_[ed.child] = ni;
              nn_tmp_.push_back(oc);
              nn_tmp_.back().gp_state_for_children = -1;
              nn_tmp_.back().expanding = 0;
              nn_tmp_.back().vloss_cnt = 0;
              if (oc.state >= 0 && oc.state < next_sid_) used_sid_[static_cast<size_t>(oc.state)] = 1;
              if (oc.max_child_idx == -3 && oc.first_edge >= 0 && oc.first_edge < next_pslot_) {
                used_pslot_[static_cast<size_t>(oc.first_edge)] = 1;
              }
              q_old_tmp_.push_back(ed.child);
            }
            ed.child = ni;
            mci = int16_t(int(ne_tmp_.size()) - e0);
          }
        }
        ne_tmp_.push_back(ed);
      }
      nn_tmp_[qi].first_edge = int32_t(e0);
      nn_tmp_[qi].n_edges = int16_t(int(ne_tmp_.size()) - e0);
      nn_tmp_[qi].max_child_idx = mci;
    }

    free_sids_.clear();
    if (p_.pool_cap > 0 && next_sid_ > 0) {
      int highest_live = 0;
      for (int s = 0; s < next_sid_; ++s) {
        if (used_sid_[static_cast<size_t>(s)]) highest_live = s + 1;
      }
      next_sid_ = highest_live;
      for (int s = 0; s < next_sid_; ++s) {
        if (!used_sid_[static_cast<size_t>(s)]) free_sids_.push_back(s);
      }
    }
    free_pslots_.clear();
    if (next_pslot_ > 0) {
      int highest_p = 0;
      for (int s = 0; s < next_pslot_; ++s) {
        if (used_pslot_[static_cast<size_t>(s)]) highest_p = s + 1;
      }
      next_pslot_ = highest_p;
      for (int s = 0; s < next_pslot_; ++s) {
        if (!used_pslot_[static_cast<size_t>(s)]) free_pslots_.push_back(s);
      }
    }

    nodes_.swap(nn_tmp_);
    edges_.swap(ne_tmp_);

    if (p_.use_dag) {
      ClearDag();
      for (int i = 0; i < int(nodes_.size()); ++i) {
        DagInsert(nodes_[i].hash, i);
      }
    }
    if (nodes_[0].max_child_idx == -3) MaterializeLazyLeaf(0, target.cell, target.to_move);
    else if (nodes_[0].max_child_idx == -2) SortNodeEdges(0);
    if ((p_.use_capture_prune || p_.use_vc) && !(nodes_[0].hs_done & 0x02)) {
      ApplyLazyInferiorPrune(0, target, -1);
    }
    return true;
  }

  std::unique_ptr<IGpuBatchEvaluator> gpu_;
  GpuMctsParams p_;
  std::string name_;
  hexm::HexBoard root_board_{};
  int root_n_must_ = 0;
  int8_t last_root_exact_proved_ = 0;
  int8_t last_root_exact_win_mv_ = -1;
  std::vector<Node> nodes_;
  std::vector<Edge> edges_;
  std::vector<Node> nn_tmp_;
  std::vector<Edge> ne_tmp_;
  std::vector<int> q_old_tmp_;
  std::vector<int> old_to_new_;

  int next_sid_ = 0;
  std::vector<int> free_sids_;
  std::vector<uint8_t> used_sid_;

  int next_pslot_ = 0;
  std::vector<float> leaf_probs_;
  std::vector<int> free_pslots_;
  std::vector<uint8_t> used_pslot_;

  std::vector<DagBucket> dag_buckets_;
  size_t dag_mask_ = 0;
  uint32_t dag_gen_ = 1;
  size_t dag_count_ = 0;

  std::vector<NNCacheEntry> nn_cache_;
  size_t nn_cache_mask_ = 0;
  uint32_t nn_cache_gen_ = 1;

  std::unique_ptr<hexm::DfpnSolver> dfpn_;
  std::unique_ptr<hexm::AsyncDfpnSolver> async_dfpn_;
  std::unique_ptr<HeteroCpuSolverPool> hetero_pool_;
  uint64_t hetero_move_gen_ = 0;
  uint8_t hetero_root_mv_sent_[hexm::kHN]{};
  std::vector<int32_t> hetero_pv_sent_;
  std::vector<HeteroResult> hetero_harvest_tmp_;
  int hetero_batches_since_pv_ = 0;

  std::vector<PendingLeaf> slot_leaves_[2];
  std::vector<PendingLeaf> warm_q_;
  std::vector<PendingLeaf> cold_q_;
  int warm_cnt_ = 0;
  int cold_cnt_ = 0;
  std::vector<uint8_t> warm_ct_;
  std::vector<uint8_t> cold_ct_;
  std::vector<BatchTask> warm_tk_;
  std::vector<BatchTask> cold_tk_;

  std::vector<uint32_t> recomp_mark_;
  uint32_t recomp_gen_ = 1;
  int max_dirty_d_ = -1;
  std::vector<std::vector<int>> dirty_by_depth_;

  bool have_tree_ = false;
  bool have_saved_gp_ = false;
  std::vector<float> saved_gp_state_;
  hexm::HexBoard saved_gp_board_{};
};

}  // namespace pdec4gpu
