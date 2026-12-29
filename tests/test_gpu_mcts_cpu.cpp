// =============================================================================
// test_gpu_mcts_cpu.cpp -- 100% CPU-Only Soundness & Integration Suite for
// src/gpu_mcts.h (Tier-1 KataHex MCTS + Tier-2 H-Search + Sync/Async DFPN +
// Tier-3 Heterogeneous CPU Solver Pool)
//
// Plugs the real HexODE CPU AVX2 evaluator (PdecV3FastEvaluator) behind
// IGpuBatchEvaluator so ZERO GPU calls occur while exercising 100% of
// GpuMctsEngine's 2-slot async batching, segregated cold/warm queues, GPU pool
// slot recycling, DAG transpositions, nnCache, acyclic CAPTURE_TABLE==2,
// dynamic cPUCT, KataGo FPU, weighted backup, LCB, H-Search, AsyncDfpnSolver,
// and persistent multi-core :hetero solver pool!
// =============================================================================
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "gpu_mcts.h"

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wunused-variable"
#include "pdec_v3_fast.h"
#pragma GCC diagnostic pop

namespace {

using namespace hexm;
using namespace pdec4gpu;

// Real HexODE S7 CPU-backed implementation of IGpuBatchEvaluator (ZERO GPU touch!)
class CpuPdecV4BatchEval final : public IGpuBatchEvaluator {
 public:
  CpuPdecV4BatchEval(std::shared_ptr<const pdec3fast::FastModelData> fm, int max_batch)
      : max_batch_(max_batch), ev_(std::move(fm), "hexode_cpu_mock", -1, -1, -1, -1) {
    const auto& mdl = ev_.RawModel();
    meta_.n_bytes_file = mdl.n_bytes_file;
    meta_.n_params = mdl.n_params;
    meta_.K_pde = mdl.cfg.K_pde;
    meta_.K_cat = mdl.cfg.K_cat;
    meta_.Kw_pde = mdl.cfg.Kw_pde;
    meta_.Kw_cat = mdl.cfg.Kw_cat;
    meta_.hs = mdl.cfg.hs;
    meta_.dh = mdl.cfg.dh;
    meta_.d_pde = mdl.cfg.D();
    meta_.d_tot = mdl.cfg.Dtot();
    meta_.state_channels = ev_.StateFloats() / kHN;
    for (int s = 0; s < 2; ++s) {
      ct_[s].resize(size_t(max_batch_) * kHN, 2);
      tk_[s].resize(size_t(max_batch_));
      lg_[s].resize(size_t(max_batch_) * kHN, 0.0f);
      val_[s].resize(size_t(max_batch_), 0.0f);
    }
    mapped_.resize(size_t(StateFloats(11)), 0.0f);
  }

  const ModelMeta& Meta() const override { return meta_; }
  int StateFloats(int S = 11) const override { return meta_.state_channels * S * S; }

  void AllocStatePool(int max_states, bool /*use_fp16_pool*/ = false) override {
    pool_cap_ = max_states;
    pool_.assign(size_t(std::max(0, max_states)) * size_t(StateFloats(11)), 0.0f);
  }

  void DownloadPoolState(int sid, float* host_state_out) override {
    const size_t sf = size_t(StateFloats(11));
    std::memcpy(host_state_out, pool_.data() + size_t(sid) * sf, sf * sizeof(float));
  }

  void UploadPoolState(int sid, const float* host_state_in) override {
    const size_t sf = size_t(StateFloats(11));
    std::memcpy(pool_.data() + size_t(sid) * sf, host_state_in, sf * sizeof(float));
  }

  uint8_t* GetSlotCtBuf(int slot) override { return ct_[slot & 1].data(); }
  BatchTask* GetSlotTaskBuf(int slot) override { return tk_[slot & 1].data(); }
  const float* GetSlotLogitsBuf(int slot) const override { return lg_[slot & 1].data(); }
  const float* GetSlotValuesBuf(int slot) const override { return val_[slot & 1].data(); }

  void SubmitTreeBatchAsync(int slot, int B, bool softmax_out = true) override {
    const int s = slot & 1;
    const size_t sf = size_t(StateFloats(11));
    for (int b = 0; b < B; ++b) {
      const uint8_t* ct = ct_[s].data() + size_t(b) * kHN;
      const BatchTask& t = tk_[s][static_cast<size_t>(b)];
      const float* init_p = nullptr;
      if (t.is_warm && t.parent_sid >= 0 && t.parent_sid < pool_cap_) {
        const float* raw_p = pool_.data() + size_t(t.parent_sid) * sf;
        if (t.map_opp) {
          ev_.MapStateToOpponentFrame(raw_p, mapped_.data());
          init_p = mapped_.data();
        } else {
          init_p = raw_p;
        }
      }
      float* out_p = (t.dst_sid >= 0 && t.dst_sid < pool_cap_)
                         ? (pool_.data() + size_t(t.dst_sid) * sf)
                         : nullptr;
      float* lg_out = lg_[s].data() + size_t(b) * kHN;
      float v_out = 0.0f;
      ev_.Run(ct, init_p, int(t.kp), int(t.kc), lg_out, &v_out, nullptr, out_p);
      val_[s][static_cast<size_t>(b)] = v_out;
      if (softmax_out) {
        float mx = -1e30f;
        for (int i = 0; i < kHN; ++i) if (ct[i] == 2) mx = std::max(mx, lg_out[i]);
        float sum = 0.0f;
        for (int i = 0; i < kHN; ++i) {
          if (ct[i] == 2) {
            lg_out[i] = std::exp(lg_out[i] - mx);
            sum += lg_out[i];
          } else {
            lg_out[i] = 0.0f;
          }
        }
        if (sum > 0.0f) {
          const float inv = 1.0f / sum;
          for (int i = 0; i < kHN; ++i) lg_out[i] *= inv;
        }
      }
    }
  }

  void WaitTreeBatch(int /*slot*/) override {}

 private:
  int max_batch_;
  pdec3fast::PdecV3FastEvaluator ev_;
  ModelMeta meta_{};
  std::vector<uint8_t> ct_[2];
  std::vector<BatchTask> tk_[2];
  std::vector<float> lg_[2];
  std::vector<float> val_[2];
  int pool_cap_ = 0;
  std::vector<float> pool_;
  std::vector<float> mapped_;
};

int GtpToSq(const std::string& tok) {
  if (tok.size() < 2 || tok[0] < 'a' || tok[0] > 'k') return -1;
  const int c = tok[0] - 'a';
  const int r = std::atoi(tok.c_str() + 1) - 1;
  if (r < 0 || r >= kHS) return -1;
  return r * kHS + c;
}

void RunFullGameTest(const char* label, std::shared_ptr<const pdec3fast::FastModelData> fm,
                     GpuMctsParams params, double budget_ms, int max_sims,
                     bool expect_dag, bool expect_nnc, bool expect_proof) {
  auto ev = std::make_unique<CpuPdecV4BatchEval>(fm, std::max(64, params.batch_size));
  GpuMctsEngine eng(std::move(ev), params, label);
  eng.NewGame();

  HexBoard b;
  b.Reset();
  b.Play(5 * 11 + 5);  // f6
  b.Play(4 * 11 + 6);  // g5
  std::vector<HexBoard> hist;
  hist.push_back(b);

  int tot_sims = 0, tot_evals = 0, tot_dag = 0, tot_nnc = 0, tot_vc = 0, tot_hs = 0, tot_dfpn = 0;
  double max_ms = 0.0;
  int plies = 0;
  while (b.winner == 0 && b.n_stones < kHN) {
    GpuSearchStats st;
    const HexBoard* prev = hist.size() >= 2 ? &hist[hist.size() - 2] : nullptr;
    const int mv = eng.Search(b, prev, budget_ms, st, max_sims);
    std::string inv_err;
    if (!eng.VerifyPostSearchInvariants(&inv_err)) {
      std::fprintf(stderr, "FAIL [%s] ply=%d invariant violated: %s\n", label, int(b.n_stones), inv_err.c_str());
      std::exit(1);
    }
    if (!b.Legal(mv)) {
      std::fprintf(stderr, "FAIL [%s] ply=%d illegal move %d\n", label, int(b.n_stones), mv);
      std::exit(1);
    }
    b.Play(mv);
    hist.push_back(b);
    tot_sims += st.sims;
    tot_evals += st.evals;
    tot_dag += st.dag_hits;
    tot_nnc += st.nn_cache_hits;
    tot_vc += st.vc_proofs;
    tot_hs += st.hs_proofs;
    tot_dfpn += st.dfpn_solved;
    max_ms = std::max(max_ms, st.ms);
    ++plies;
  }

  if (b.winner != kBlack && b.winner != kWhite) {
    std::fprintf(stderr, "FAIL [%s] game finished without valid BFS winner!\n", label);
    std::exit(1);
  }
  if (expect_dag && tot_dag == 0) {
    std::fprintf(stderr, "FAIL [%s] expected dag_hits > 0 but got 0!\n", label);
    std::exit(1);
  }
  if (expect_nnc && tot_nnc == 0) {
    std::fprintf(stderr, "FAIL [%s] expected nn_cache_hits > 0 but got 0!\n", label);
    std::exit(1);
  }
  if (expect_proof && (tot_vc + tot_hs + tot_dfpn) == 0) {
    std::fprintf(stderr, "FAIL [%s] expected solver proofs > 0 but got 0!\n", label);
    std::exit(1);
  }
  std::printf("  [PASS] %-24s | plies=%2d win=%d | sims=%5d evals=%5d dag=%4d nnc=%4d vc=%3d hs=%2d dfpn=%2d | max_ms=%.1f\n",
              label, plies, int(b.winner), tot_sims, tot_evals, tot_dag, tot_nnc, tot_vc, tot_hs, tot_dfpn, max_ms);
}

void RunMasterEndgameProofAudit(std::shared_ptr<const pdec3fast::FastModelData> fm, const std::string& csv_path) {
  std::ifstream f(csv_path);
  if (!f) {
    std::printf("  [SKIP] CSV not found: %s\n", csv_path.c_str());
    return;
  }
  std::string line;
  std::getline(f, line);  // header

  GpuMctsParams params;
  params.batch_size = 16;
  params.pool_cap = 4096;
  params.max_nodes = 16384;
  params.reuse_tree = false;
  params.EnableFull();
  params.dfpn_async = true;
  params.hsearch_min_visits = 16;

  auto ev = std::make_unique<CpuPdecV4BatchEval>(fm, 32);
  GpuMctsEngine eng(std::move(ev), params, "full_async_audit");
  DfpnSolver oracle;

  int checked = 0, proven_wins = 0, errors = 0;
  while (std::getline(f, line) && checked < 20) {
    // Last column is space-separated moves
    auto pos = line.rfind(',');
    if (pos == std::string::npos) continue;
    std::istringstream iss(line.substr(pos + 1));
    std::vector<int> mvs;
    std::string tok;
    while (iss >> tok) {
      int sq = GtpToSq(tok);
      if (sq >= 0) mvs.push_back(sq);
    }
    if (mvs.size() < 12) continue;

    // Test at -6 plies before end
    const size_t cut = mvs.size() - 6;
    HexBoard b;
    b.Reset();
    for (size_t i = 0; i < cut; ++i) b.Play(mvs[i]);
    if (b.winner != 0) continue;

    // Check independent oracle first
    DfpnResult or_res = oracle.Solve(b, 20.0, 100000);
    if (or_res.outcome != kDfpnWin) continue;

    eng.NewGame();
    GpuSearchStats st;
    const int mv = eng.Search(b, nullptr, 35.0, st, 0);
    std::string inv_err;
    if (!eng.VerifyPostSearchInvariants(&inv_err)) {
      std::fprintf(stderr, "FAIL [ENDGAME AUDIT] invariant violated: %s\n", inv_err.c_str());
      std::exit(1);
    }
    if (!b.Legal(mv)) {
      ++errors;
      continue;
    }
    // Verify that playing `mv` leaves opponent in a 100% proven LOSS!
    HexBoard after = b;
    after.Play(mv);
    bool ok = (after.winner == b.to_move);
    if (!ok) {
      DfpnResult opp_res = oracle.Solve(after, 20.0, 100000);
      ok = (opp_res.outcome == kDfpnLoss);
    }
    if (!ok) {
      std::fprintf(stderr, "FAIL [ENDGAME AUDIT] played non-winning move on proven winning board!\n");
      ++errors;
    } else {
      ++proven_wins;
    }
    ++checked;
  }
  if (errors > 0 || checked == 0) {
    std::fprintf(stderr, "FAIL [ENDGAME AUDIT] checked=%d proven_wins=%d errors=%d\n", checked, proven_wins, errors);
    std::exit(1);
  }
  std::printf("  [PASS] Master KataHex-b28 -6ply Endgame Proof Audit: %d/%d exact winning moves verified (0 errors!)\n",
              proven_wins, checked);
}

// Deterministic synthetic IGpuBatchEvaluator for exact mathematical unit tests
// of kfpu, wback, and lcb (ZERO GPU touch!).
class SyntheticBatchEval final : public IGpuBatchEvaluator {
 public:
  using EvalFn = std::function<void(const uint8_t* ct, float* probs, float& val)>;

  SyntheticBatchEval(int max_batch, EvalFn fn) : max_batch_(max_batch), fn_(std::move(fn)) {
    meta_.K_pde = 14;
    meta_.K_cat = 4;
    meta_.Kw_pde = 4;
    meta_.Kw_cat = 2;
    meta_.hs = 11;
    meta_.dh = 16;
    for (int s = 0; s < 2; ++s) {
      ct_[s].resize(size_t(max_batch_) * kHN, 2);
      tk_[s].resize(size_t(max_batch_));
      lg_[s].resize(size_t(max_batch_) * kHN, 0.0f);
      val_[s].resize(size_t(max_batch_), 0.0f);
    }
  }

  const ModelMeta& Meta() const override { return meta_; }
  int StateFloats(int S = 11) const override { return kStateChannels * S * S; }
  void AllocStatePool(int /*max_states*/, bool /*use_fp16_pool*/ = false) override {}
  void DownloadPoolState(int /*sid*/, float* /*host_state_out*/) override {}
  void UploadPoolState(int /*sid*/, const float* /*host_state_in*/) override {}
  uint8_t* GetSlotCtBuf(int slot) override { return ct_[slot & 1].data(); }
  BatchTask* GetSlotTaskBuf(int slot) override { return tk_[slot & 1].data(); }
  const float* GetSlotLogitsBuf(int slot) const override { return lg_[slot & 1].data(); }
  const float* GetSlotValuesBuf(int slot) const override { return val_[slot & 1].data(); }

  void SubmitTreeBatchAsync(int slot, int B, bool /*softmax_out*/ = true) override {
    const int s = slot & 1;
    for (int b = 0; b < B; ++b) {
      const uint8_t* ct = ct_[s].data() + size_t(b) * kHN;
      float* pr = lg_[s].data() + size_t(b) * kHN;
      std::fill(pr, pr + kHN, 0.0f);
      float v = 0.0f;
      fn_(ct, pr, v);
      // Normalize strictly over empty cells (ct[i] == 2)
      float sum = 0.0f;
      int n_emp = 0;
      for (int i = 0; i < kHN; ++i) {
        if (ct[i] == 2) {
          sum += pr[i];
          ++n_emp;
        } else {
          pr[i] = 0.0f;
        }
      }
      if (sum > 0.0f) {
        const float inv = 1.0f / sum;
        for (int i = 0; i < kHN; ++i) pr[i] *= inv;
      } else if (n_emp > 0) {
        const float u = 1.0f / float(n_emp);
        for (int i = 0; i < kHN; ++i) if (ct[i] == 2) pr[i] = u;
      }
      val_[s][static_cast<size_t>(b)] = v;
    }
  }

  void WaitTreeBatch(int /*slot*/) override {}

 private:
  int max_batch_;
  EvalFn fn_;
  ModelMeta meta_{};
  std::vector<uint8_t> ct_[2];
  std::vector<BatchTask> tk_[2];
  std::vector<float> lg_[2];
  std::vector<float> val_[2];
};

// Independent reference implementation of mcts/mcts.h RecomputeNodeStats for exact parity checks.
void RefRecomputeNodeStats(float raw_v, const std::vector<EdgeDebugStats>& edges,
                           bool use_noise_pruning, float value_weight_exp,
                           float& out_W, float& out_W2, float& out_wsum, float& out_wsq) {
  struct CStat {
    float self_u, u2_avg, c_wsum, c_wsq, w_adj, prior;
  };
  CStat buf[kHN];
  int ng = 0;
  float total_cw = 0.f;
  for (const auto& ed : edges) {
    if (ed.pruned || ed.child < 0 || ed.edge_N <= 0) continue;
    if (ed.child_N <= 0 || ed.child_wsum <= 0.f) continue;
    float su = -ed.child_mean_q;
    float u2 = ed.child_mean_q2;
    if (ed.child_terminal || ed.child_proven < 0) { su = 1.0f; u2 = 1.0f; }
    else if (ed.child_proven > 0) { su = -1.0f; u2 = 1.0f; }
    const float cw = float(ed.edge_N);
    buf[ng++] = CStat{su, u2, ed.child_wsum, ed.child_wsq_sum, cw, std::max(1e-20f, ed.prior)};
    total_cw += cw;
  }
  float cur_tw = total_cw;
  if (use_noise_pruning && ng > 1 && cur_tw > 1e-5f) {
    std::stable_sort(buf, buf + ng, [](const CStat& a, const CStat& b) { return a.prior > b.prior; });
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
  if (value_weight_exp > 0.f && ng > 1 && cur_tw > 1e-5f) {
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
      buf[i].w_adj = w * std::pow(cdf, value_weight_exp);
      unnorm += buf[i].w_adj;
    }
    if (unnorm > 1e-12f) {
      const float fac = cur_tw / unnorm;
      for (int i = 0; i < ng; ++i) buf[i].w_adj *= fac;
    }
  }
  float w_sum = 1.0f, u_sum = raw_v, u2_sum = raw_v * raw_v, wsq_sum = 1.0f;
  for (int i = 0; i < ng; ++i) {
    const float dw = buf[i].w_adj;
    if (dw <= 0.f) continue;
    const float sc = dw / buf[i].c_wsum;
    w_sum += dw;
    u_sum += dw * buf[i].self_u;
    u2_sum += dw * buf[i].u2_avg;
    wsq_sum += sc * sc * buf[i].c_wsq;
  }
  out_W = u_sum;
  out_W2 = u2_sum;
  out_wsum = w_sum;
  out_wsq = wsq_sum;
}

void TestSpecParser() {
  std::string kind, path, label, err;
  {
    GpuMctsParams p;
    const std::string spec =
        "pdec4:models/s7.bin:parent:kp=4:kc=2:ref=6:reuse:cap:dag:nncache:vc:hsearch:"
        "dfpn_async:kfpu:wback:lcb:batch=128:vl=0.5:fp16pool:cpuct=1.1:fpu=0.2";
    if (!ParseGpuMctsSpec(spec, p, kind, path, label, &err)) {
      std::fprintf(stderr, "FAIL [6_spec_parser] valid T2_opt spec failed: %s\n", err.c_str());
      std::exit(1);
    }
    if (kind != "pdec4" || path != "models/s7.bin" || p.warm != kWarmParent ||
        p.kp_warm != 4 || p.kc_warm != 2 || p.warm_refresh != 6 || !p.reuse_tree ||
        !p.use_capture_prune || !p.use_dag || !p.use_nn_cache || !p.use_vc ||
        !p.use_hsearch || !p.use_dfpn || !p.dfpn_async || !p.use_katago_fpu ||
        !p.use_weighted_backup || !p.use_lcb || p.use_dyn_cpuct || p.batch_size != 128 ||
        std::fabs(p.vloss - 0.5f) > 1e-6f || !p.pool_fp16 ||
        std::fabs(p.c_puct - 1.1f) > 1e-6f || std::fabs(p.fpu_reduction - 0.2f) > 1e-6f) {
      std::fprintf(stderr, "FAIL [6_spec_parser] T2_opt field mismatch!\n");
      std::exit(1);
    }
  }
  {
    GpuMctsParams p1, p2;
    if (!ParseGpuMctsSpec("pdec4:m.bin:vl=2.5:batch=32", p1, kind, path, label, &err) ||
        !ParseGpuMctsSpec("pdec4:m.bin:vloss=2.5:batch=32", p2, kind, path, label, &err) ||
        std::fabs(p1.vloss - p2.vloss) > 1e-6f || p1.batch_size != 32) {
      std::fprintf(stderr, "FAIL [6_spec_parser] :vl= vs :vloss= parity mismatch!\n");
      std::exit(1);
    }
  }
  {
    GpuMctsParams p;
    if (!ParseGpuMctsSpec("pdec4:m.bin:full:nodyncpuct:nolcb:nowback:nokfpu:nodfpn:nohsearch:nonncache:nodag:nocap:novc",
                          p, kind, path, label, &err)) {
      std::fprintf(stderr, "FAIL [6_spec_parser] negation tokens failed: %s\n", err.c_str());
      std::exit(1);
    }
    if (p.use_dyn_cpuct || p.use_lcb || p.use_weighted_backup || p.use_katago_fpu ||
        p.use_dfpn || p.dfpn_async || p.use_hsearch || p.use_nn_cache || p.use_dag ||
        p.use_capture_prune || p.use_vc) {
      std::fprintf(stderr, "FAIL [6_spec_parser] negation tokens did not clear flags!\n");
      std::exit(1);
    }
  }
  {
    GpuMctsParams p;
    if (!ParseGpuMctsSpec("b128:models/kata.b128:reuse:full:nonncache:asyncpipe:batch=128:vl=0.5:cpuct=0.8",
                          p, kind, path, label, &err)) {
      std::fprintf(stderr, "FAIL [6_spec_parser] valid b128 spec failed: %s\n", err.c_str());
      std::exit(1);
    }
    if (kind != "b128" || path != "models/kata.b128" || p.warm != kWarmNone || p.pool_cap != 0 ||
        !p.reuse_tree || !p.async_pipeline || p.use_nn_cache || p.batch_size != 128 ||
        std::fabs(p.vloss - 0.5f) > 1e-6f || std::fabs(p.c_puct - 0.8f) > 1e-6f) {
      std::fprintf(stderr, "FAIL [6_spec_parser] b128 field mismatch!\n");
      std::exit(1);
    }
  }
  {
    GpuMctsParams p;
    if (!ParseGpuMctsSpec("s8:models/s8_mixed.bin:parent:kp=4:kc=2:ref=6:reuse:tier1:tier2:batch=64",
                          p, kind, path, label, &err)) {
      std::fprintf(stderr, "FAIL [6_spec_parser] valid s8 spec failed: %s\n", err.c_str());
      std::exit(1);
    }
    if (kind != "s8" || path != "models/s8_mixed.bin" || p.warm != kWarmParent ||
        p.kp_warm != 4 || p.kc_warm != 2 || p.warm_refresh != 6 || !p.reuse_tree ||
        !p.use_dag || !p.use_hsearch || !p.use_dfpn || p.batch_size != 64) {
      std::fprintf(stderr, "FAIL [6_spec_parser] s8 field mismatch!\n");
      std::exit(1);
    }
  }
  {
    GpuMctsParams p;
    if (p.use_hetero || p.hetero_threads != 6 || p.hetero_pv_children != 8) {
      std::fprintf(stderr, "FAIL [6_spec_parser] hetero defaults mismatch!\n");
      std::exit(1);
    }
    if (!ParseGpuMctsSpec("s8:models/s8.bin:parent:kp=4:kc=6:ref=8:reuse:cold_d1:full:hetero:ht=4:hpv=6",
                          p, kind, path, label, &err) ||
        !p.use_hetero || p.hetero_threads != 4 || p.hetero_pv_children != 6 || !p.cold_depth1) {
      std::fprintf(stderr, "FAIL [6_spec_parser] :hetero/:ht=/:hpv= parse failed: %s\n", err.c_str());
      std::exit(1);
    }
    if (!ParseGpuMctsSpec("s8:models/s8.bin:hetero:nohetero", p, kind, path, label, &err) || p.use_hetero) {
      std::fprintf(stderr, "FAIL [6_spec_parser] :nohetero negation failed: %s\n", err.c_str());
      std::exit(1);
    }
  }
  {
    GpuMctsParams p;
    if (ParseGpuMctsSpec("pdec4:m.bin:bogus_token_xyz", p, kind, path, label, &err) || err.empty()) {
      std::fprintf(stderr, "FAIL [6_spec_parser] invalid token was not rejected!\n");
      std::exit(1);
    }
  }
  std::printf("  [PASS] 6_spec_parser            | T2_opt, s8:, b128:, :vl=/:vloss=, :batch=16..128, :hetero/:ht=/:hpv=, negations OK\n");
}

void TestKatagoFpuUnit() {
  // Synthetic evaluator:
  //   Root (0 stones, Black): val = +0.60; sq 60 prior=0.70, sq 61 prior=0.20, sq 59 prior=0.08
  //   Child sq 60 (1 stone, White STM -> ct has opp stone at Transpose(60)=60): val = +0.80 (Black Q = -0.80!)
  //   Child sq 61 (1 stone, White STM -> ct has opp stone at Transpose(61)=71): val = -0.50 (Black Q = +0.50!)
  //     and its top White reply is canonical sq 49 (prior 0.60), returning val = -0.30 (White Q = +0.30).
  const int kSq60 = 60;              // (5,5), Transpose(60) = 60
  const int kSq61 = 61;              // (5,6), Transpose(61) = 6*11+5 = 71
  const int kSq61T = Transpose(61);  // 71
  auto eval_fn = [&](const uint8_t* ct, float* pr, float& val) {
    int n_st = 0;
    for (int i = 0; i < kHN; ++i) if (ct[i] != 2) ++n_st;
    if (n_st == 0) {
      val = 0.60f;
      for (int i = 0; i < kHN; ++i) pr[i] = 0.02f / 118.0f;
      pr[kSq60] = 0.70f;
      pr[kSq61] = 0.20f;
      pr[59] = 0.08f;
      return;
    }
    if (n_st == 1) {
      // White STM: opponent (Black) stone is ct[sq] == 1
      if (ct[kSq60] == 1) {
        val = 0.80f;  // Root Q(60) = -0.80
      } else if (ct[kSq61T] == 1) {
        val = -0.50f;  // Root Q(61) = +0.50
      } else {
        val = 0.10f;
      }
      for (int i = 0; i < kHN; ++i) if (ct[i] == 2) pr[i] = 0.10f / 118.0f;
      if (ct[49] == 2) pr[49] = 0.60f;
      if (ct[50] == 2) pr[50] = 0.30f;
      return;
    }
    // Depth 2 (Black STM): return -0.30 so White's Q for its top reply is +0.30
    val = -0.30f;
    for (int i = 0; i < kHN; ++i) if (ct[i] == 2) pr[i] = 1.0f;
  };

  HexBoard b;
  b.Reset();

  // 1) Root FPU exact closed-form check after 2 sims (root + 1 visit on sq 60)
  GpuMctsParams p_kfpu;
  p_kfpu.warm = kWarmNone;
  p_kfpu.pool_cap = 0;
  p_kfpu.batch_size = 1;
  p_kfpu.c_puct = 1.1f;
  p_kfpu.fpu_reduction = 0.40f;
  p_kfpu.use_katago_fpu = true;
  p_kfpu.root_fpu_reduction = 0.25f;
  p_kfpu.katago_fpu_reduction = 0.40f;
  p_kfpu.exact_win_check = false;
  p_kfpu.reuse_tree = false;

  {
    GpuMctsEngine eng(std::make_unique<SyntheticBatchEval>(4, eval_fn), p_kfpu, "kfpu_root_test");
    GpuSearchStats st;
    eng.Search(b, nullptr, 1e6, st, 2);
    float exp_got = 0.f, fpu_got = 0.f;
    if (!eng.DebugComputeExploreAndFpu(0, exp_got, fpu_got)) {
      std::fprintf(stderr, "FAIL [7_kfpu] DebugComputeExploreAndFpu(0) failed!\n");
      std::exit(1);
    }
    // Root: raw_v=0.60, Q_parent=(0.60 - 0.80)/2 = -0.10, vp=0.70, avg_w=0.49
    const float vp = 0.70f;
    const float q_par = (0.60f - 0.80f) / 2.0f;
    const float base_u = (vp * vp) * q_par + (1.0f - vp * vp) * 0.60f;
    const float fpu_ref = base_u - 0.25f * std::sqrt(vp);
    const float exp_ref = 1.1f * std::sqrt(2.0f);
    if (std::fabs(fpu_got - fpu_ref) > 1e-5f || std::fabs(exp_got - exp_ref) > 1e-5f) {
      std::fprintf(stderr, "FAIL [7_kfpu] root formula mismatch: got fpu=%.6f ref=%.6f exp=%.6f ref=%.6f\n",
                   fpu_got, fpu_ref, exp_got, exp_ref);
      std::exit(1);
    }
    // Compare against legacy FPU (-0.10 - 0.40 = -0.50): kfpu must be much less pessimistic!
    const float legacy_fpu = q_par - 0.40f;
    if (!(fpu_got > legacy_fpu + 0.50f)) {
      std::fprintf(stderr, "FAIL [7_kfpu] expected kfpu (%.4f) >> legacy_fpu (%.4f)\n", fpu_got, legacy_fpu);
      std::exit(1);
    }
  }

  // 2) Internal node FPU check after 5 sims (accounting for 2-slot async pipeline):
  //    sim 1: root, sim 2: sq 60 (-0.80), sim 3: sq 61 (+0.50), sim 4: sq 59 (while sq 61 in-flight),
  //    sim 5: sq 61 -> top grandchild (canonical sq 49, prior 0.60)
  {
    GpuMctsEngine eng(std::make_unique<SyntheticBatchEval>(4, eval_fn), p_kfpu, "kfpu_internal_test");
    GpuSearchStats st;
    eng.Search(b, nullptr, 1e6, st, 5);
    RootDebugStats rs;
    std::vector<EdgeDebugStats> redges;
    eng.GetNodeDebugStats(0, rs, redges);
    int ch61 = -1;
    for (const auto& ed : redges) {
      if (ed.move == kSq61) {
        ch61 = ed.child;
        if (ed.edge_N != 2) {
          std::fprintf(stderr, "FAIL [7_kfpu] expected sq 61 edge_N==2 after 5 sims, got %d\n", ed.edge_N);
          std::exit(1);
        }
      }
    }
    if (ch61 <= 0) {
      std::fprintf(stderr, "FAIL [7_kfpu] child sq 61 not expanded!\n");
      std::exit(1);
    }
    float exp_i = 0.f, fpu_i = 0.f;
    eng.DebugComputeExploreAndFpu(ch61, exp_i, fpu_i);
    // Child 61: raw_v = -0.50, grandchild returned -0.30 -> child 61 backed up +0.30 -> MeanQ = (-0.50 + 0.30)/2 = -0.10
    // Grandchild prior = 0.60, internal katago_fpu_reduction = 0.40!
    const float vp = 0.60f;
    const float q_c = (-0.50f + 0.30f) / 2.0f;
    const float base_u = (vp * vp) * q_c + (1.0f - vp * vp) * (-0.50f);
    const float fpu_ref = base_u - 0.40f * std::sqrt(vp);
    if (std::fabs(fpu_i - fpu_ref) > 1e-5f) {
      std::fprintf(stderr, "FAIL [7_kfpu] internal formula mismatch: got=%.6f ref=%.6f\n", fpu_i, fpu_ref);
      std::exit(1);
    }
    std::string inv_err;
    if (!eng.VerifyPostSearchInvariants(&inv_err)) {
      std::fprintf(stderr, "FAIL [7_kfpu] invariant: %s\n", inv_err.c_str());
      std::exit(1);
    }
    std::printf("  [PASS] 7_kfpu_unit              | root (0.25) & internal (0.40) KataGo FPU exact < 1e-5 (fpu_i=%.4f)\n",
                fpu_i);
  }
}

void TestWeightedBackupUnit() {
  // Synthetic 2+ ply evaluator where root has 4 branches with sharply different values:
  //   sq 60 (prior 0.45): Black Q = +0.75 (strong)
  //   sq 61 (prior 0.30): Black Q = -0.85 (blunder)
  //   sq 59 (prior 0.15): Black Q = +0.20 (medium)
  //   sq 49 (prior 0.08): Black Q = -0.40 (poor)
  auto eval_fn = [](const uint8_t* ct, float* pr, float& val) {
    int n_st = 0;
    for (int i = 0; i < kHN; ++i) if (ct[i] != 2) ++n_st;
    if (n_st == 0) {
      val = 0.0f;
      for (int i = 0; i < kHN; ++i) pr[i] = 0.02f / 117.0f;
      pr[60] = 0.45f;
      pr[61] = 0.30f;
      pr[59] = 0.15f;
      pr[49] = 0.08f;
      return;
    }
    const bool black_stm = ((n_st & 1) == 0);
    // In canonical coords: if black_stm, Black stone is ct[sq]==0; if white_stm, Black stone is ct[Transpose(sq)]==1.
    auto has_black = [&](int raw_sq) -> bool {
      return black_stm ? (ct[raw_sq] == 0) : (ct[Transpose(raw_sq)] == 1);
    };
    float black_q = 0.0f;
    if (has_black(60)) black_q = 0.75f;
    else if (has_black(61)) black_q = -0.85f;
    else if (has_black(59)) black_q = 0.20f;
    else if (has_black(49)) black_q = -0.40f;
    else black_q = -0.10f;
    val = black_stm ? black_q : -black_q;
    for (int i = 0; i < kHN; ++i) if (ct[i] == 2) pr[i] = 1.0f;
  };

  HexBoard b;
  b.Reset();

  const int batches[] = {1, 16, 64};
  double max_err_all = 0.0;
  for (int use_dag = 0; use_dag <= 1; ++use_dag) {
    for (int B : batches) {
      GpuMctsParams p;
      p.warm = kWarmNone;
      p.pool_cap = 0;
      p.batch_size = B;
      p.c_puct = 1.1f;
      p.use_weighted_backup = true;
      p.use_dag = (use_dag != 0);
      p.exact_win_check = false;
      p.reuse_tree = false;

      GpuMctsEngine eng(std::make_unique<SyntheticBatchEval>(std::max(16, B), eval_fn), p, "wback_unit");
      GpuSearchStats st;
      eng.Search(b, nullptr, 1e6, st, 96);

      std::string inv_err;
      if (!eng.VerifyPostSearchInvariants(&inv_err)) {
        std::fprintf(stderr, "FAIL [8_wback] B=%d dag=%d invariant: %s\n", B, use_dag, inv_err.c_str());
        std::exit(1);
      }
      RootDebugStats rs;
      std::vector<EdgeDebugStats> redges;
      eng.GetNodeDebugStats(0, rs, redges);

      float ref_W = 0.f, ref_W2 = 0.f, ref_wsum = 0.f, ref_wsq = 0.f;
      RefRecomputeNodeStats(rs.raw_v, redges, p.use_noise_pruning, p.value_weight_exp,
                            ref_W, ref_W2, ref_wsum, ref_wsq);
      const double err = std::max({double(std::fabs(rs.W - ref_W)), double(std::fabs(rs.W2 - ref_W2)),
                                   double(std::fabs(rs.wsum - ref_wsum)), double(std::fabs(rs.wsq_sum - ref_wsq))});
      max_err_all = std::max(max_err_all, err);
      if (err > 1e-4) {
        std::fprintf(stderr, "FAIL [8_wback] B=%d dag=%d parity err=%.3e (W=%.5f/%.5f wsum=%.5f/%.5f)\n",
                     B, use_dag, err, rs.W, ref_W, rs.wsum, ref_wsum);
        std::exit(1);
      }

      // Compute naive unweighted child average and verify wback strictly downweights the -0.85 blunder!
      float u_sum = rs.raw_v;
      float n_sum = 1.0f;
      for (const auto& ed : redges) {
        if (!ed.pruned && ed.child >= 0 && ed.edge_N > 0 && ed.child_N > 0) {
          u_sum += float(ed.edge_N) * (-ed.child_mean_q);
          n_sum += float(ed.edge_N);
        }
      }
      const float naive_q = u_sum / n_sum;
      if (!(rs.mean_q > naive_q + 1e-3f)) {
        std::fprintf(stderr, "FAIL [8_wback] B=%d dag=%d wback mean_q=%.4f not > naive_q=%.4f!\n",
                     B, use_dag, rs.mean_q, naive_q);
        std::exit(1);
      }
    }
  }
  std::printf("  [PASS] 8_wback_unit             | B=1/16/64 (dag=0/1) batched bottom-up parity max_err=%.2e, bad-child downweighted OK\n",
              max_err_all);
}

void TestLcbUnit() {
  // Synthetic deterministic evaluator:
  //   sq 60 (prior 0.76): gets MORE visits (~26) with HIGH variance & mean Q ≈ +0.40
  //     (even replies give Black Q=+0.95, odd replies give Black Q=-0.15 -> large stdev -> low LCB!)
  //   sq 61 (prior 0.19): gets FEWER visits (~8 >= 0.15*26) with ZERO variance & Q = +0.38 -> HIGH LCB!
  //   sq 59 (prior 0.04): gets 1-2 visits (< 0.15*26) with ZERO variance & Q = +0.42 -> filtered by min_visit_prop!
  auto eval_fn = [](const uint8_t* ct, float* pr, float& val) {
    int n_st = 0;
    int stone_sum = 0;
    for (int i = 0; i < kHN; ++i) {
      if (ct[i] != 2) { ++n_st; stone_sum += i; }
    }
    if (n_st == 0) {
      val = 0.40f;
      for (int i = 0; i < kHN; ++i) pr[i] = 0.01f / 118.0f;
      pr[60] = 0.76f;
      pr[61] = 0.19f;
      pr[59] = 0.04f;
      return;
    }
    const bool black_stm = ((n_st & 1) == 0);
    auto has_black = [&](int raw_sq) -> bool {
      return black_stm ? (ct[raw_sq] == 0) : (ct[Transpose(raw_sq)] == 1);
    };
    float black_q = 0.0f;
    if (has_black(60)) {
      // Alternate +0.95 and -0.15 deterministically across replies -> high variance, mean ≈ +0.40
      black_q = ((stone_sum & 1) == 0) ? 0.95f : -0.15f;
    } else if (has_black(61)) {
      black_q = 0.38f;  // consistent, zero variance -> higher LCB than noisy sq 60!
    } else if (has_black(59)) {
      black_q = 0.42f;  // higher mean & zero variance, but too few visits (< 0.15*max_w)!
    } else {
      black_q = -0.30f;
    }
    val = black_stm ? black_q : -black_q;
    for (int i = 0; i < kHN; ++i) {
      if (ct[i] == 2) pr[i] = 1.0f + 0.001f * float(i);
    }
  };

  HexBoard b;
  b.Reset();

  GpuMctsParams p;
  p.warm = kWarmNone;
  p.pool_cap = 0;
  p.batch_size = 1;
  p.c_puct = 2.0f;
  p.fpu_reduction = 0.0f;
  p.exact_win_check = false;
  p.reuse_tree = false;

  p.use_lcb = false;
  GpuMctsEngine eng_no(std::make_unique<SyntheticBatchEval>(4, eval_fn), p, "lcb_off");
  GpuSearchStats st_no;
  const int mv_no = eng_no.Search(b, nullptr, 1e6, st_no, 40);

  p.use_lcb = true;
  GpuMctsEngine eng_yes(std::make_unique<SyntheticBatchEval>(4, eval_fn), p, "lcb_on");
  GpuSearchStats st_yes;
  const int mv_yes = eng_yes.Search(b, nullptr, 1e6, st_yes, 40);

  RootDebugStats rs;
  std::vector<EdgeDebugStats> redges;
  eng_yes.GetNodeDebugStats(0, rs, redges);
  int n60 = 0, n61 = 0, n59 = 0;
  for (const auto& ed : redges) {
    if (ed.move == 60) n60 = ed.edge_N;
    else if (ed.move == 61) n61 = ed.edge_N;
    else if (ed.move == 59) n59 = ed.edge_N;
  }
  if (mv_no != 60 || mv_yes != 61 || !(n60 > n61 && n61 >= int(std::ceil(0.15f * n60)) && n59 >= 1 && float(n59) < 0.15f * float(n60))) {
    std::fprintf(stderr, "FAIL [9_lcb] mv_no=%d (exp 60) mv_yes=%d (exp 61) visits=(60:%d, 61:%d, 59:%d)\n",
                 mv_no, mv_yes, n60, n61, n59);
    std::exit(1);
  }

  // Proven 1-ply win MUST override LCB (both via ExpandRoot exact_win_check AND via
  // SelectRootMove Tier-2 > Tier-1 when exact_win_check=false and search discovers terminal)!
  HexBoard win_b;
  win_b.Reset();
  for (int r = 0; r < 10; ++r) {
    win_b.Play(r * 11 + 5);  // Black col 5, rows 0..9
    win_b.Play(r * 11 + 2);  // White col 2, rows 0..9
  }
  for (int ewc = 0; ewc <= 1; ++ewc) {
    p.exact_win_check = (ewc != 0);
    p.use_lcb = true;
    auto win_eval = [](const uint8_t* ct, float* pr, float& val) {
      val = 0.0f;
      // Deliberately give a non-winning move huge prior so LCB/visits must be overridden by Tier-2 proof!
      for (int i = 0; i < kHN; ++i) if (ct[i] == 2) pr[i] = 0.001f;
      if (ct[114] == 2) pr[114] = 0.15f;  // (10,4) immediate Black win!
      if (ct[115] == 2) pr[115] = 0.15f;  // (10,5) immediate Black win!
      if (ct[50] == 2) pr[50] = 0.65f;    // non-winning decoy
    };
    GpuMctsEngine eng_win(std::make_unique<SyntheticBatchEval>(4, win_eval), p, "lcb_win_override");
    GpuSearchStats st_w;
    const int mv_win = eng_win.Search(win_b, nullptr, 1e6, st_w, 32);
    HexBoard check_w = win_b;
    check_w.Play(mv_win);
    if (check_w.winner != kBlack) {
      std::fprintf(stderr, "FAIL [9_lcb] ewc=%d LCB failed to pick immediate proven win (picked %d)!\n", ewc, mv_win);
      std::exit(1);
    }
  }
  std::printf("  [PASS] 9_lcb_unit               | LCB chose stable sq61(N=%d) over noisy sq60(N=%d), filtered sq59(N=%d), proven-win override OK\n",
              n61, n60, n59);
}

void TestDefaultInvariance(std::shared_ptr<const pdec3fast::FastModelData> fm) {
  auto run_6ply = [&](GpuMctsParams p, std::vector<int>& mvs, std::vector<int>& evals,
                      std::vector<int>& bvis, std::vector<float>& rqs) {
    GpuMctsEngine eng(std::make_unique<CpuPdecV4BatchEval>(fm, std::max(64, p.batch_size)), p, "inv_check");
    eng.NewGame();
    HexBoard b;
    b.Reset();
    b.Play(5 * 11 + 5);
    b.Play(4 * 11 + 6);
    std::vector<HexBoard> hist;
    hist.push_back(b);
    for (int ply = 0; ply < 6 && b.winner == 0; ++ply) {
      GpuSearchStats st;
      const HexBoard* prev = hist.size() >= 2 ? &hist[hist.size() - 2] : nullptr;
      const int mv = eng.Search(b, prev, 1e6, st, 128);
      std::string err;
      if (!eng.VerifyPostSearchInvariants(&err)) {
        std::fprintf(stderr, "FAIL [10_invariance] invariant: %s\n", err.c_str());
        std::exit(1);
      }
      mvs.push_back(mv);
      evals.push_back(st.evals);
      bvis.push_back(st.best_visits);
      rqs.push_back(st.root_q);
      b.Play(mv);
      hist.push_back(b);
    }
  };

  // Both legacy fast_mode (all Tier-1 OFF), default T2, AND synchronous mode (:syncpipe) must be 100% bit-deterministic!
  for (int mode = 0; mode < 3; ++mode) {
    GpuMctsParams p;
    p.batch_size = 64;
    p.pool_cap = 8192;
    p.max_nodes = 16384;
    p.reuse_tree = true;
    p.use_vc = true;
    if (mode >= 1) {
      p.use_capture_prune = true;
      p.use_dag = true;
      p.use_nn_cache = true;
      p.use_hsearch = true;
      p.use_dfpn = false;  // deterministic without wall-clock dfpn slice
    }
    if (mode == 2) p.async_pipeline = false;  // synchronous pipeline bit-determinism!
    std::vector<int> m1, e1, v1, m2, e2, v2;
    std::vector<float> q1, q2;
    run_6ply(p, m1, e1, v1, q1);
    run_6ply(p, m2, e2, v2, q2);
    if (m1 != m2 || e1 != e2 || v1 != v2 || q1 != q2) {
      std::fprintf(stderr, "FAIL [10_invariance] mode=%d non-deterministic default stats!\n", mode);
      std::exit(1);
    }
  }
  std::printf("  [PASS] 10_default_invariance    | fast_mode, default T2 & syncpipe 100%% bit-identical across 6 plies\n");
}

void TestTrack1aSolversIntegration() {
  // 1) Verify updated Track 1A defaults & spec overrides (:hs_vis=, :dfpn_emp=)
  {
    GpuMctsParams p;
    if (p.dfpn_max_empty != 68 || p.hsearch_min_visits != 16) {
      std::fprintf(stderr, "FAIL [12_track1a] expected dfpn_max_empty=68, hsearch_min_visits=16, got %d, %d\n",
                   p.dfpn_max_empty, p.hsearch_min_visits);
      std::exit(1);
    }
    std::string kind, path, label, err;
    if (!ParseGpuMctsSpec("pdec4:m.bin:full:hs_vis=64:dfpn_emp=54", p, kind, path, label, &err) ||
        p.hsearch_min_visits != 64 || p.dfpn_max_empty != 54) {
      std::fprintf(stderr, "FAIL [12_track1a] :hs_vis=/:dfpn_emp= spec parse failed (%s)\n", err.c_str());
      std::exit(1);
    }
  }

  // 2) Verify FindInferiorPrunableCells is wired into BuildAllowedMask (prunes Top Row-1
  //    edge 2-bridge captured pair {a1, b1} under a Black stone at (1,0)=a2 — old 1-pass missed
  //    filling both members of the captured pair!) AND preserves sum(prior) == 1.0!
  {
    HexBoard b;
    b.Reset();
    b.Play(1 * 11 + 0);  // Black a2 -> creates Black 2-bridge captured pair {(0,0)=a1, (0,1)=b1}
    b.Play(5 * 11 + 5);  // White f6 (Black to move)

    uint8_t ref_pruned[kHN] = {};
    const int ref_cnt = FindInferiorPrunableCells(b, nullptr, ref_pruned);
    if (ref_cnt < 2 || !ref_pruned[0] || !ref_pruned[1]) {
      std::fprintf(stderr, "FAIL [12_track1a] expected FindInferiorPrunableCells to prune a1 & b1 (cnt=%d)\n", ref_cnt);
      std::exit(1);
    }

    auto uni_eval = [](const uint8_t* ct, float* pr, float& val) {
      val = 0.0f;
      for (int i = 0; i < kHN; ++i) pr[i] = (ct[i] == 2) ? 1.0f : 0.0f;
    };
    GpuMctsParams p;
    p.warm = kWarmNone;
    p.pool_cap = 0;
    p.batch_size = 4;
    p.use_capture_prune = true;
    p.exact_win_check = false;
    p.reuse_tree = false;

    GpuMctsEngine eng(std::make_unique<SyntheticBatchEval>(8, uni_eval), p, "track1a_inf_prune");
    GpuSearchStats st;
    const int mv = eng.Search(b, nullptr, 1e6, st, 8);
    std::string inv_err;
    if (!b.Legal(mv) || !eng.VerifyPostSearchInvariants(&inv_err)) {
      std::fprintf(stderr, "FAIL [12_track1a] invariant: %s\n", inv_err.c_str());
      std::exit(1);
    }
    RootDebugStats rs;
    std::vector<EdgeDebugStats> redges;
    eng.GetNodeDebugStats(0, rs, redges);
    float psum = 0.0f;
    for (const auto& ed : redges) {
      if (ref_pruned[ed.move]) {
        std::fprintf(stderr, "FAIL [12_track1a] inferior cell %d was NOT pruned from root edges!\n", int(ed.move));
        std::exit(1);
      }
      psum += ed.prior;
    }
    const int exp_live = (kHN - int(b.n_stones)) - ref_cnt;
    if (int(redges.size()) != exp_live || std::fabs(psum - 1.0f) > 1e-4f) {
      std::fprintf(stderr, "FAIL [12_track1a] root edge count=%zu (exp %d) psum=%.6f\n",
                   redges.size(), exp_live, psum);
      std::exit(1);
    }

    // 3) Verify tiered sync DFPN activates cleanly in the widened 45..68 empty band (58 empty)
    //    Row 5 (c != 5) is White, Col 5 (r != 5) is Black -> (5,5)=sq 60 is the UNIQUE winning move!
    //    Construct strictly via Play() so HexBoard's incremental DSU stays 100% synchronized.
    HexBoard b58;
    b58.Reset();
    std::vector<int> b_mvs, w_mvs;
    for (int r = 0; r < 11; ++r) if (r != 5) b_mvs.push_back(r * 11 + 5);
    for (int c = 0; c < 11; ++c) if (c != 5) w_mvs.push_back(5 * 11 + c);
    for (int r = 0; r < 4 && int(w_mvs.size()) < 31; ++r)
      for (int c = 0; c < 5 && int(w_mvs.size()) < 31; ++c) w_mvs.push_back(r * 11 + c);
    for (int r = 7; r < 11 && int(w_mvs.size()) < 31; ++r) w_mvs.push_back(r * 11 + 0);
    for (int r = 0; r < 3 && int(b_mvs.size()) < 32; ++r)
      for (int c = 7; c < 11 && int(b_mvs.size()) < 32; ++c) b_mvs.push_back(r * 11 + c);
    for (int r = 8; r < 11 && int(b_mvs.size()) < 32; ++r)
      for (int c = 7; c < 11 && int(b_mvs.size()) < 32; ++c) b_mvs.push_back(r * 11 + c);
    for (size_t i = 0; i < 31; ++i) {
      b58.Play(b_mvs[i]);
      b58.Play(w_mvs[i]);
    }
    if (b58.winner != 0 || b58.to_move != kBlack || (kHN - int(b58.n_stones)) != 59) {
      std::fprintf(stderr, "FAIL [12_track1a] b58 setup invalid (win=%d stm=%d emp=%d)\n",
                   int(b58.winner), int(b58.to_move), kHN - int(b58.n_stones));
      std::exit(1);
    }

    GpuMctsParams pd;
    pd.warm = kWarmNone;
    pd.pool_cap = 0;
    pd.batch_size = 4;
    pd.exact_win_check = false;  // force DFPN (not 1-ply win guard!) to solve at 59 empty!
    pd.use_vc = false;
    pd.use_hsearch = false;
    pd.use_dfpn = true;
    pd.dfpn_async = false;
    pd.reuse_tree = false;

    GpuMctsEngine eng_d(std::make_unique<SyntheticBatchEval>(8, uni_eval), pd, "track1a_dfpn59");
    GpuSearchStats std_s;
    const int dmv = eng_d.Search(b58, nullptr, 50.0, std_s, 0);
    HexBoard after = b58;
    after.Play(dmv);
    if (std_s.dfpn_solved < 1 || dmv != 60 || after.winner != kBlack || !eng_d.VerifyPostSearchInvariants(&inv_err)) {
      std::fprintf(stderr, "FAIL [12_track1a] widened 59-empty DFPN failed: solved=%d win=%d mv=%d\n",
                   std_s.dfpn_solved, int(after.winner), dmv);
      std::exit(1);
    }
    std::printf("  [PASS] 12_track1a_solvers       | FindInferiorPrunableCells (%d pruned, sumP=1.0), defaults(68/16), 59-empty tiered DFPN solved sq60 OK\n",
                ref_cnt);
  }
}

// Multi-threaded mock RTX 4090 async backend to verify double-buffered GPU/CPU pipeline invariants & overlap!
class AsyncMockGpuEval final : public IGpuBatchEvaluator {
 public:
  AsyncMockGpuEval(int max_batch, double warm_us, double cold_us)
      : max_batch_(max_batch), warm_us_(warm_us), cold_us_(cold_us) {
    meta_.K_pde = 24;
    meta_.K_cat = 8;
    meta_.Kw_pde = 4;
    meta_.Kw_cat = 3;
    meta_.hs = 12;
    meta_.dh = 4;
    meta_.state_channels = 260;
    for (int s = 0; s < 2; ++s) {
      ct_[s].resize(size_t(max_batch_) * kHN, 2);
      tk_[s].resize(size_t(max_batch_));
      lg_[s].resize(size_t(max_batch_) * kHN, 0.0f);
      val_[s].resize(size_t(max_batch_), 0.0f);
      busy_[s] = false;
    }
    worker_ = std::thread([this]() { WorkerLoop(); });
  }
  ~AsyncMockGpuEval() override {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
  }
  const ModelMeta& Meta() const override { return meta_; }
  int StateFloats(int S = 11) const override { return 260 * S * S; }
  void AllocStatePool(int /*max_states*/, bool /*use_fp16_pool*/ = false) override {}
  void DownloadPoolState(int /*sid*/, float* /*host_state_out*/) override {}
  void UploadPoolState(int /*sid*/, const float* /*host_state_in*/) override {}
  uint8_t* GetSlotCtBuf(int slot) override { return ct_[slot & 1].data(); }
  BatchTask* GetSlotTaskBuf(int slot) override { return tk_[slot & 1].data(); }
  const float* GetSlotLogitsBuf(int slot) const override { return lg_[slot & 1].data(); }
  const float* GetSlotValuesBuf(int slot) const override { return val_[slot & 1].data(); }

  void SubmitTreeBatchAsync(int slot, int B, bool softmax_out = true) override {
    const int s = slot & 1;
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (busy_[s]) {
        std::fprintf(stderr, "FAIL [13_async_pipe] data race: slot %d re-submitted while busy!\n", s);
        std::exit(1);
      }
      busy_[s] = true;
      q_.push_back({s, B, softmax_out});
    }
    cv_.notify_one();
  }

  void WaitTreeBatch(int slot) override {
    const int s = slot & 1;
    std::unique_lock<std::mutex> lk(mu_);
    done_cv_.wait(lk, [&]() { return !busy_[s]; });
  }

 private:
  struct Job { int slot, B; bool sm; };
  void WorkerLoop() {
    while (true) {
      Job j{};
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&]() { return stop_ || !q_.empty(); });
        if (stop_ && q_.empty()) return;
        j = q_.front();
        q_.erase(q_.begin());
      }
      const auto t0 = std::chrono::steady_clock::now();
      const bool is_warm = (j.B > 0 && tk_[j.slot][0].is_warm != 0);
      const double tgt_us = is_warm ? warm_us_ : cold_us_;
      for (int b = 0; b < j.B; ++b) {
        const uint8_t* ct = ct_[j.slot].data() + size_t(b) * kHN;
        float* pr = lg_[j.slot].data() + size_t(b) * kHN;
        uint32_t h = 2166136261u;
        float sum = 0.0f;
        for (int i = 0; i < kHN; ++i) h = (h ^ uint32_t(ct[i] + 1)) * 16777619u;
        for (int r = 0, sq = 0; r < kHS; ++r) {
          const float dr2 = float((r - 5) * (r - 5));
          for (int c = 0; c < kHS; ++c, ++sq) {
            if (ct[sq] != 2) { pr[sq] = 0.0f; continue; }
            const uint32_t x = (h ^ uint32_t(sq * 2654435761u)) * 2246822519u;
            const float w = (0.5f + float(x & 1023u) * (1.5f / 1024.0f)) / (1.0f + 0.35f * (dr2 + float((c - 5) * (c - 5))));
            pr[sq] = w;
            sum += w;
          }
        }
        if (j.sm && sum > 0.0f) {
          const float inv = 1.0f / sum;
          for (int i = 0; i < kHN; ++i) pr[i] *= inv;
        }
        val_[j.slot][static_cast<size_t>(b)] = 0.4f * (float((h >> 8) & 1023u) * (1.0f / 512.0f) - 1.0f);
      }
      const auto tgt = t0 + std::chrono::nanoseconds(int64_t(tgt_us * 1000.0));
      while (std::chrono::steady_clock::now() < tgt) {}
      {
        std::lock_guard<std::mutex> lk(mu_);
        busy_[j.slot] = false;
      }
      done_cv_.notify_all();
    }
  }
  int max_batch_;
  double warm_us_, cold_us_;
  ModelMeta meta_{};
  std::vector<uint8_t> ct_[2];
  std::vector<BatchTask> tk_[2];
  std::vector<float> lg_[2];
  std::vector<float> val_[2];
  std::mutex mu_;
  std::condition_variable cv_, done_cv_;
  std::vector<Job> q_;
  bool busy_[2];
  bool stop_ = false;
  std::thread worker_;
};

void TestAsyncPipelineInvariants() {
  // Verify :syncpipe/:asyncpipe parser tokens + multi-threaded overlap + 0 races/leaks on B=128(476u) & B=64(250u)!
  {
    GpuMctsParams ps;
    std::string k, p, l, err;
    if (!ParseGpuMctsSpec("pdec4:m.bin:full:syncpipe", ps, k, p, l, &err) || ps.async_pipeline ||
        !ParseGpuMctsSpec("pdec4:m.bin:full:asyncpipe", ps, k, p, l, &err) || !ps.async_pipeline) {
      std::fprintf(stderr, "FAIL [13_async_pipe] :syncpipe/:asyncpipe parse failed\n");
      std::exit(1);
    }
  }
  auto run_pipe = [&](int B, double w_us, double c_us, bool async_on, double& out_nps, double& out_avgb) {
    GpuMctsParams p;
    p.EnableFull();
    p.use_dfpn = false;
    p.batch_size = B;
    p.vloss = 0.5f;
    p.c_puct = 0.8f;
    p.warm = kWarmParent;
    p.warm_refresh = 6;
    p.reuse_tree = true;
    p.async_pipeline = async_on;

    GpuMctsEngine eng(std::make_unique<AsyncMockGpuEval>(std::max(128, B), w_us, c_us), p, "async_pipe_test");
    eng.NewGame();
    HexBoard b;
    b.Reset();
    b.Play(5 * 11 + 5);
    b.Play(4 * 11 + 6);
    std::vector<HexBoard> hist{b};
    int tot_evals = 0, tot_batches = 0;
    double tot_ms = 0.0;
    for (int m = 0; m < 4 && b.winner == 0; ++m) {
      GpuSearchStats st;
      const HexBoard* prev = hist.size() >= 2 ? &hist[hist.size() - 2] : nullptr;
      const int mv = eng.Search(b, prev, 100.0, st, 0);
      std::string inv_err;
      if (!b.Legal(mv) || !eng.VerifyPostSearchInvariants(&inv_err)) {
        std::fprintf(stderr, "FAIL [13_async_pipe] B=%d async=%d m=%d err=%s\n", B, int(async_on), m, inv_err.c_str());
        std::exit(1);
      }
      b.Play(mv);
      hist.push_back(b);
      tot_evals += st.evals;
      tot_batches += st.batches;
      tot_ms += st.ms;
    }
    out_nps = tot_evals / (tot_ms / 1000.0);
    out_avgb = tot_batches > 0 ? double(tot_evals) / double(tot_batches) : 0.0;
  };

  double nps128_s = 0, avgb128_s = 0, nps128_a = 0, avgb128_a = 0;
  double nps64_s = 0, avgb64_s = 0, nps64_a = 0, avgb64_a = 0;
  run_pipe(128, 476.0, 1435.0, false, nps128_s, avgb128_s);
  run_pipe(128, 476.0, 1435.0, true,  nps128_a, avgb128_a);
  run_pipe(64,  250.0,  700.0, false, nps64_s,  avgb64_s);
  run_pipe(64,  250.0,  700.0, true,  nps64_a,  avgb64_a);

  if (!(nps128_a > nps128_s * 1.15 && nps64_a > nps64_s * 1.15 && avgb128_a >= 120.0 && avgb64_a >= 60.0)) {
    std::fprintf(stderr, "FAIL [13_async_pipe] overlap/fill too low: B128 sync=%.0f async=%.0f (avgB=%.1f) | B64 sync=%.0f async=%.0f (avgB=%.1f)\n",
                 nps128_s, nps128_a, avgb128_a, nps64_s, nps64_a, avgb64_a);
    std::exit(1);
  }
  std::printf("  [PASS] 13_async_pipeline        | B128(476u): %.0f->%.0f (+%.0f%%, avgB=%.1f) | B64(250u): %.0f->%.0f (+%.0f%%, avgB=%.1f) | 0 races/leaks\n",
              nps128_s, nps128_a, 100.0 * (nps128_a / nps128_s - 1.0), avgb128_a,
              nps64_s, nps64_a, 100.0 * (nps64_a / nps64_s - 1.0), avgb64_a);
}

// Instrumented evaluator recording every submitted BatchTask + board stone count to certify :cold_d1 & kc=6!
class RecordingMockEval final : public IGpuBatchEvaluator {
 public:
  struct RecTask {
    int stones;
    BatchTask tk;
  };
  explicit RecordingMockEval(int max_batch) : max_batch_(max_batch) {
    meta_.K_pde = 24;
    meta_.K_cat = 8;
    meta_.Kw_pde = 4;
    meta_.Kw_cat = 4;
    meta_.hs = 12;
    meta_.dh = 4;
    meta_.state_channels = 260;
    for (int s = 0; s < 2; ++s) {
      ct_[s].resize(size_t(max_batch_) * kHN, 2);
      tk_[s].resize(size_t(max_batch_));
      lg_[s].resize(size_t(max_batch_) * kHN, 0.0f);
      val_[s].resize(size_t(max_batch_), 0.0f);
    }
  }
  const ModelMeta& Meta() const override { return meta_; }
  int StateFloats(int S = 11) const override { return 260 * S * S; }
  void AllocStatePool(int /*max_states*/, bool /*use_fp16_pool*/ = false) override {}
  void DownloadPoolState(int /*sid*/, float* /*host_state_out*/) override {}
  void UploadPoolState(int /*sid*/, const float* /*host_state_in*/) override {}
  uint8_t* GetSlotCtBuf(int slot) override { return ct_[slot & 1].data(); }
  BatchTask* GetSlotTaskBuf(int slot) override { return tk_[slot & 1].data(); }
  const float* GetSlotLogitsBuf(int slot) const override { return lg_[slot & 1].data(); }
  const float* GetSlotValuesBuf(int slot) const override { return val_[slot & 1].data(); }

  void SubmitTreeBatchAsync(int slot, int B, bool softmax_out = true) override {
    const int s = slot & 1;
    for (int b = 0; b < B; ++b) {
      const uint8_t* ct = ct_[s].data() + size_t(b) * kHN;
      float* pr = lg_[s].data() + size_t(b) * kHN;
      int stones = 0;
      uint32_t h = 2166136261u;
      float sum = 0.0f;
      for (int i = 0; i < kHN; ++i) {
        if (ct[i] != 2) ++stones;
        h = (h ^ uint32_t(ct[i] + 1)) * 16777619u;
      }
      if (record_) log_.push_back({stones, tk_[s][static_cast<size_t>(b)]});
      for (int r = 0, sq = 0; r < kHS; ++r) {
        const float dr2 = float((r - 5) * (r - 5));
        for (int c = 0; c < kHS; ++c, ++sq) {
          if (ct[sq] != 2) { pr[sq] = 0.0f; continue; }
          const uint32_t x = (h ^ uint32_t(sq * 2654435761u)) * 2246822519u;
          const float w = (0.3f + float(x & 1023u) * (1.7f / 1024.0f)) /
                          (1.0f + 0.45f * (dr2 + float((c - 5) * (c - 5))));
          pr[sq] = w;
          sum += w;
        }
      }
      if (softmax_out && sum > 0.0f) {
        const float inv = 1.0f / sum;
        for (int i = 0; i < kHN; ++i) pr[i] *= inv;
      }
      val_[s][static_cast<size_t>(b)] = 0.35f * (float((h >> 8) & 1023u) * (1.0f / 512.0f) - 1.0f);
    }
  }
  void WaitTreeBatch(int /*slot*/) override {}

  void SetRecording(bool on) { record_ = on; }
  void ClearLog() { log_.clear(); }
  const std::vector<RecTask>& Log() const { return log_; }

 private:
  int max_batch_;
  bool record_ = false;
  ModelMeta meta_{};
  std::vector<uint8_t> ct_[2];
  std::vector<BatchTask> tk_[2];
  std::vector<float> lg_[2];
  std::vector<float> val_[2];
  std::vector<RecTask> log_;
};

void TestColdDepth1Anchor() {
  // 1) Parser verification for :cold_d1 / :nocold_d1 and :kc=6
  {
    GpuMctsParams p;
    if (p.cold_depth1) {
      std::fprintf(stderr, "FAIL [14_cold_d1] cold_depth1 must default to false!\n");
      std::exit(1);
    }
    std::string k, path, lbl, err;
    if (!ParseGpuMctsSpec("pdec4:m.bin:parent:kp=4:kc=6:ref=8:reuse:cold_d1:full", p, k, path, lbl, &err) ||
        !p.cold_depth1 || p.kc_warm != 6 || p.kp_warm != 4 || p.warm_refresh != 8) {
      std::fprintf(stderr, "FAIL [14_cold_d1] :cold_d1/:kc=6 parse failed (%s)\n", err.c_str());
      std::exit(1);
    }
    if (!ParseGpuMctsSpec("pdec4:m.bin:cold_d1:nocold_d1", p, k, path, lbl, &err) || p.cold_depth1) {
      std::fprintf(stderr, "FAIL [14_cold_d1] :nocold_d1 negation failed (%s)\n", err.c_str());
      std::exit(1);
    }
  }

  // 2) Verify :cold_d1 + kc=6 (3+3) on Move 1 (fresh tree) AND Move 2 (reused subtree 2 plies deeper!):
  //    - ALL depth <= 1 evaluations strictly COLD (is_warm==0, kp==24, kc==8, dst_sid>=0)
  //    - ALL depth >= 2 evaluations (< ref=8) WARM with exact kp==4, kc==6, par_sid>=0, map_opp==1
  //    - 0 leaks, 0 illegal moves, 0 warm evaluations at depth <= 1!
  GpuMctsParams p;
  p.EnableFull();
  p.use_dfpn = false;
  p.warm = kWarmParent;
  p.kp_warm = 4;
  p.kc_warm = 6;  // 3+3 dual-stage!
  p.warm_refresh = 8;
  p.reuse_tree = true;
  p.cold_depth1 = true;
  p.batch_size = 16;
  p.vloss = 0.5f;
  p.pool_cap = 16384;
  p.max_nodes = 32768;

  auto raw_ev = std::make_unique<RecordingMockEval>(64);
  RecordingMockEval* ev_ptr = raw_ev.get();
  GpuMctsEngine eng(std::move(raw_ev), p, "cold_d1_kc6_test");
  eng.NewGame();

  HexBoard b;
  b.Reset();
  b.Play(5 * 11 + 5);  // f6 (stone 1)
  b.Play(4 * 11 + 6);  // g5 (stone 2)

  // Move 1: fresh tree at root_stones = 2 -> depth 0 = 2 stones, depth 1 = 3 stones, depth >= 2 = >= 4 stones!
  ev_ptr->ClearLog();
  ev_ptr->SetRecording(true);
  GpuSearchStats st1;
  const int mv1 = eng.Search(b, nullptr, 1e6, st1, 600);
  ev_ptr->SetRecording(false);
  std::string inv_err;
  if (!b.Legal(mv1) || !eng.VerifyPostSearchInvariants(&inv_err)) {
    std::fprintf(stderr, "FAIL [14_cold_d1] move1 invariant: %s\n", inv_err.c_str());
    std::exit(1);
  }

  int d01_cold = 0, d01_warm = 0, d2_warm = 0, d2_bad_kc = 0, d01_bad_sid = 0;
  for (const auto& rt : ev_ptr->Log()) {
    const int d = rt.stones - int(b.n_stones);
    if (d <= 1) {
      if (rt.tk.is_warm != 0 || rt.tk.kp != 24 || rt.tk.kc != 8) ++d01_warm;
      else ++d01_cold;
      if (rt.tk.dst_sid < 0) ++d01_bad_sid;
    } else if (rt.tk.is_warm != 0) {
      ++d2_warm;
      if (rt.tk.kp != 4 || rt.tk.kc != 6 || rt.tk.parent_sid < 0 || rt.tk.map_opp != 1) ++d2_bad_kc;
    }
  }
  if (d01_cold < 2 || d01_warm != 0 || d01_bad_sid != 0 || d2_warm < 200 || d2_bad_kc != 0) {
    std::fprintf(stderr, "FAIL [14_cold_d1] move1 failed: d01_cold=%d d01_warm=%d d01_bad_sid=%d d2_warm=%d d2_bad_kc=%d\n",
                 d01_cold, d01_warm, d01_bad_sid, d2_warm, d2_bad_kc);
    std::exit(1);
  }

  // Advance 2 plies (our mv1 + opponent's most-visited reply in tree!) to exercise reused subtree cold_d1 refresh!
  RootDebugStats rs;
  std::vector<EdgeDebugStats> redges;
  eng.GetNodeDebugStats(0, rs, redges);
  int ch1 = -1;
  for (const auto& ed : redges) if (int(ed.move) == mv1) { ch1 = ed.child; break; }
  int opp_mv = -1;
  if (ch1 >= 0) {
    RootDebugStats rs1;
    std::vector<EdgeDebugStats> cedges;
    eng.GetNodeDebugStats(ch1, rs1, cedges);
    int best_n = -1;
    for (const auto& ed : cedges) {
      if (!ed.pruned && ed.child >= 0 && ed.edge_N > best_n) { best_n = ed.edge_N; opp_mv = int(ed.move); }
    }
  }
  HexBoard b2 = b;
  b2.Play(mv1);
  if (opp_mv < 0 || !b2.Legal(opp_mv)) {
    for (int sq = 0; sq < kHN; ++sq) if (b2.Legal(sq)) { opp_mv = sq; break; }
  }
  b2.Play(opp_mv);

  ev_ptr->ClearLog();
  ev_ptr->SetRecording(true);
  GpuSearchStats st2;
  const int mv2 = eng.Search(b2, &b, 1e6, st2, 600);
  ev_ptr->SetRecording(false);
  if (!b2.Legal(mv2) || !eng.VerifyPostSearchInvariants(&inv_err)) {
    std::fprintf(stderr, "FAIL [14_cold_d1] move2 reuse invariant: %s\n", inv_err.c_str());
    std::exit(1);
  }
  int m2_d01_cold = 0, m2_d01_warm = 0, m2_d2_warm = 0, m2_bad_kc = 0;
  for (const auto& rt : ev_ptr->Log()) {
    const int d = rt.stones - int(b2.n_stones);
    if (d <= 1) {
      if (rt.tk.is_warm != 0 || rt.tk.kp != 24 || rt.tk.kc != 8) ++m2_d01_warm;
      else ++m2_d01_cold;
    } else if (rt.tk.is_warm != 0) {
      ++m2_d2_warm;
      if (rt.tk.kp != 4 || rt.tk.kc != 6 || rt.tk.parent_sid < 0 || rt.tk.map_opp != 1) ++m2_bad_kc;
    }
  }
  if (m2_d01_cold < 1 || m2_d01_warm != 0 || m2_d2_warm < 150 || m2_bad_kc != 0) {
    std::fprintf(stderr, "FAIL [14_cold_d1] move2 reuse failed: d01_cold=%d d01_warm=%d d2_warm=%d bad_kc=%d\n",
                 m2_d01_cold, m2_d01_warm, m2_d2_warm, m2_bad_kc);
    std::exit(1);
  }

  std::printf("  [PASS] 14_cold_d1_anchor        | m1(d<=1 cold=%d warm=0, d>=2 kc=6 warm=%d) | m2_reuse(d<=1 cold=%d warm=0, d>=2 kc=6 warm=%d) | 0 leaks\n",
              d01_cold, d2_warm, m2_d01_cold, m2_d2_warm);
}

void TestHeteroSolverPool(std::shared_ptr<pdec3fast::FastModelData> fm, const std::string& csv_path) {
  // 1) Full multi-move real-model game + 20ms wall-clock cancellation stress under :hetero:ht=4
  {
    GpuMctsParams p;
    p.EnableFull();
    p.batch_size = 16;
    p.pool_cap = 8192;
    p.max_nodes = 16384;
    p.reuse_tree = true;
    p.cold_depth1 = true;
    p.use_hetero = true;
    p.hetero_threads = 4;
    p.hsearch_min_visits = 16;
    RunFullGameTest("15a_hetero_sims96", fm, p, 1e6, 96, true, true, true);
    p.batch_size = 4;
    RunFullGameTest("15b_hetero_wall120ms", fm, p, 120.0, 0, true, false, true);
  }

  // 2) Synthetic tactical 2-ply forced win + high-prior blunder refutation via HeteroCpuSolverPool!
  //    Black has (0,5)..(7,5), (9,5) [2-bridge (10,4)/(10,5) to Bottom], (0,0).
  //    White has (8,0)..(8,4) and (8,6)..(8,10) -> White wins in 1 ply on (8,5) if Black blunders!
  //    Root has 101 empty (> dfpn_max_empty) & use_vc=false at root -> ONLY parallel child solvers
  //    in HeteroCpuSolverPool prove w_sq=(8,5) winning & bad_sq=(4,4) (prior 0.90!) losing!
  {
    HexBoard b_tac;
    b_tac.Reset();
    const int b_mvs[10] = {0*11+5, 1*11+5, 2*11+5, 3*11+5, 4*11+5, 5*11+5, 6*11+5, 7*11+5, 9*11+5, 0*11+0};
    const int w_mvs[10] = {8*11+0, 8*11+1, 8*11+2, 8*11+3, 8*11+4, 8*11+6, 8*11+7, 8*11+8, 8*11+9, 8*11+10};
    for (int i = 0; i < 10; ++i) {
      b_tac.Play(b_mvs[i]);
      b_tac.Play(w_mvs[i]);
    }
    const int w_sq = 8 * 11 + 5;    // 93: unique winning move (3-ply unstoppable 2-bridge)
    const int bad_sq = 4 * 11 + 4;  // 48: 0.90-prior decoy blunder (White plays (8,5) -> instant loss!)
    if (b_tac.winner != 0 || b_tac.to_move != kBlack || b_tac.FindWinningMove() >= 0) {
      std::fprintf(stderr, "FAIL [15_hetero] b_tac setup invalid!\n");
      std::exit(1);
    }

    auto decoy_eval = [&](const uint8_t* ct, float* pr, float& val) {
      std::this_thread::sleep_for(std::chrono::microseconds(600));
      val = 0.0f;
      for (int i = 0; i < kHN; ++i) pr[i] = (ct[i] == 2) ? (0.02f / 99.0f) : 0.0f;
      if (ct[bad_sq] == 2) pr[bad_sq] = 0.90f;
      if (ct[w_sq] == 2) pr[w_sq] = 0.08f;
    };

    GpuMctsParams p;
    p.warm = kWarmNone;
    p.pool_cap = 0;
    p.batch_size = 4;
    p.exact_win_check = false;
    p.use_vc = false;       // disable root VC & root H-Search so ONLY HeteroCpuSolverPool
    p.use_hsearch = false;  // parallel child workers can supply the exact 2-ply proof!
    p.use_capture_prune = true;
    p.use_dag = true;
    p.use_dfpn = true;
    p.use_hetero = true;
    p.hetero_threads = 4;
    p.hetero_pv_children = 8;
    p.reuse_tree = false;

    GpuMctsEngine eng(std::make_unique<SyntheticBatchEval>(8, decoy_eval), p, "hetero_tactic_test");
    GpuSearchStats st;
    const int mv = eng.Search(b_tac, nullptr, 150.0, st, 0);
    std::string inv_err;
    if (mv != w_sq || st.hetero_proofs < 1 || !eng.VerifyPostSearchInvariants(&inv_err)) {
      std::fprintf(stderr, "FAIL [15_hetero] tactical 2-ply proof failed: mv=%d (exp %d) hetero_proofs=%d err=%s\n",
                   mv, w_sq, st.hetero_proofs, inv_err.c_str());
      std::exit(1);
    }
    std::printf("  [PASS] 15c_hetero_tactic_proof  | solved w_sq=%d over 0.90-prior blunder %d in %.1fms (htp=%d, 0 leaks)\n",
                mv, bad_sq, st.ms, st.hetero_proofs);
  }

  // 3) Real KataHex-b28 -6 ply master endgame exact proof soundness audit under :hetero:ht=4
  {
    std::ifstream f(csv_path);
    if (!f) {
      std::fprintf(stderr, "FAIL [15d_hetero_endgame] cannot open %s\n", csv_path.c_str());
      std::exit(1);
    }
    std::string line;
    std::getline(f, line);

    GpuMctsParams params;
    params.batch_size = 16;
    params.pool_cap = 8192;
    params.max_nodes = 16384;
    params.EnableFull();
    params.use_hetero = true;
    params.hetero_threads = 4;
    params.hsearch_min_visits = 16;

    GpuMctsEngine eng(std::make_unique<CpuPdecV4BatchEval>(fm, 32), params, "hetero_endgame_audit");
    DfpnSolver oracle;

    int checked = 0, proven_wins = 0, errors = 0, total_htp = 0;
    while (std::getline(f, line) && checked < 20) {
      auto pos = line.rfind(',');
      if (pos == std::string::npos) continue;
      std::istringstream iss(line.substr(pos + 1));
      std::vector<int> mvs;
      std::string tok;
      while (iss >> tok) {
        int sq = GtpToSq(tok);
        if (sq >= 0) mvs.push_back(sq);
      }
      if (mvs.size() < 12) continue;

      const size_t cut = mvs.size() - 6;
      HexBoard b;
      b.Reset();
      for (size_t i = 0; i < cut; ++i) b.Play(mvs[i]);
      if (b.winner != 0) continue;

      DfpnResult or_res = oracle.Solve(b, 20.0, 100000);
      if (or_res.outcome != kDfpnWin) continue;

      eng.NewGame();
      GpuSearchStats st;
      const int mv = eng.Search(b, nullptr, 35.0, st, 0);
      std::string inv_err;
      if (!eng.VerifyPostSearchInvariants(&inv_err)) {
        std::fprintf(stderr, "FAIL [15d_hetero_endgame] invariant violated: %s\n", inv_err.c_str());
        std::exit(1);
      }
      total_htp += st.hetero_proofs;
      if (!b.Legal(mv)) { ++errors; continue; }
      HexBoard after = b;
      after.Play(mv);
      bool ok = (after.winner == b.to_move);
      if (!ok) {
        DfpnResult opp_res = oracle.Solve(after, 20.0, 100000);
        ok = (opp_res.outcome == kDfpnLoss);
      }
      if (!ok) ++errors;
      else ++proven_wins;
      ++checked;
    }
    if (errors > 0 || checked == 0) {
      std::fprintf(stderr, "FAIL [15d_hetero_endgame] checked=%d proven_wins=%d errors=%d\n",
                   checked, proven_wins, errors);
      std::exit(1);
    }
    std::printf("  [PASS] 15d_hetero_endgame_audit | %d/%d exact KataHex-b28 -6ply proofs verified (htp=%d, 0 false proofs!)\n",
                proven_wins, checked, total_htp);
  }
}

}  // namespace

int main(int argc, char** argv) {
  const std::string ck = argc > 1 ? argv[1] : "weights/hexode_champion_128k.bin";
  const std::string csv = argc > 2 ? argv[2] : "data/sample_endgames.csv";

  auto fm = std::make_shared<pdec3fast::FastModelData>();
  fm->Load(ck, 11, 11);

  std::printf("=== GPU MCTS CPU-ONLY SOUNDNESS & INTEGRATION SUITE (0 GPU touch!) ===\n");

  // [1] Baseline VC=0 & VC=1
  {
    GpuMctsParams p;
    p.batch_size = 16; p.pool_cap = 8192; p.max_nodes = 16384; p.reuse_tree = true; p.use_vc = false;
    RunFullGameTest("1a_baseline_vc0", fm, p, 1e6, 96, false, false, false);
    p.use_vc = true;
    RunFullGameTest("1b_baseline_vc1", fm, p, 1e6, 96, false, false, true);
  }

  // [2] Tier-1 (DAG + nnCache + CAPTURE==2 + dyn-cPUCT + KataGo FPU + weighted backup + LCB)
  //     Includes DAG anti-livelock stress test (15ms/mv + reuse=true!)
  {
    GpuMctsParams p;
    p.batch_size = 16; p.pool_cap = 8192; p.max_nodes = 16384; p.reuse_tree = true;
    p.EnableTier1();
    RunFullGameTest("2a_tier1_sims96", fm, p, 1e6, 96, true, true, false);
    p.batch_size = 4;  // small batch so 50ms E-core CPU budget does deep multi-ply DAG transpositions on S7!
    RunFullGameTest("2b_tier1_repro50ms", fm, p, 50.0, 0, true, false, false);
  }

  // [3] Tier-2 Sync (VC + H-Search + Sync DFPN)
  {
    GpuMctsParams p;
    p.batch_size = 16; p.pool_cap = 8192; p.max_nodes = 16384; p.reuse_tree = true;
    p.EnableTier2();
    p.hsearch_min_visits = 24;
    RunFullGameTest("3_tier2_sync_dfpn", fm, p, 1e6, 96, false, false, true);
  }

  // [4] Full Hybrid Mode (Tier-1 + Tier-2 + Concurrent CPU AsyncDfpnSolver + deadline cancellations!)
  {
    GpuMctsParams p;
    p.batch_size = 16; p.pool_cap = 8192; p.max_nodes = 16384; p.reuse_tree = true;
    p.EnableFull();
    p.dfpn_async = true;
    p.hsearch_min_visits = 24;
    RunFullGameTest("4a_full_async_sims96", fm, p, 1e6, 96, true, true, true);
    p.batch_size = 4;
    RunFullGameTest("4b_full_async_wall60ms", fm, p, 60.0, 0, true, false, true);
  }

  // [4C] Explicit DAG All-Proven-Losing-Children Anti-Livelock Stress Test!
  {
    // Construct a 11x11 board with 5 empty cells where opponent has an unstoppable 1-ply win
    // (Black already has cols 0..9 across rows 0..10 except 2 parallel winning cells -> White to move loses!)
    HexBoard b;
    b.Reset();
    for (int r = 0; r < 11; ++r) {
      if (r != 5) b.cell[r * 11 + 5] = kBlack;
    }
    // Two separate Black connectors at (5,5) and (5,4)+(4,6) -> White cannot stop both!
    b.cell[4 * 11 + 6] = kBlack;
    b.cell[6 * 11 + 4] = kBlack;
    // Fill rest with White except 5 live cells around (5,5)
    for (int sq = 0; sq < kHN; ++sq) {
      if (b.cell[sq] == kEmpty && sq != 5 * 11 + 5 && sq != 5 * 11 + 4 &&
          sq != 5 * 11 + 6 && sq != 4 * 11 + 5 && sq != 6 * 11 + 5) {
        b.cell[sq] = kWhite;
      }
    }
    // Remove row 0..10 col 0/10 White connection so White hasn't already won!
    for (int r = 0; r < 11; ++r) {
      if (b.cell[r * 11 + 2] == kWhite) b.cell[r * 11 + 2] = kBlack;
    }
    // Re-verify board cleanly via Play/Rebuild: simplest is direct 2-bridge unstoppable Black win!
    b.Reset();
    for (int r = 0; r < 9; ++r) b.cell[r * 11 + 5] = kBlack;
    b.cell[9 * 11 + 5] = kBlack;  // row 9 col 5 -> touches bottom edge via (10,4) AND (10,5)!
    // Fill most cells with White on right side only (no L-R connection) so n_empty is small!
    int stones = 0;
    for (int r = 0; r < 11; ++r)
      for (int c = 0; c < 11; ++c)
        if (b.cell[r * 11 + c] == kBlack) ++stones;
    for (int r = 0; r < 11; ++r) {
      for (int c = 6; c < 11; ++c) {
        if (b.cell[r * 11 + c] == kEmpty) { b.cell[r * 11 + c] = kWhite; ++stones; }
      }
    }
    b.n_stones = uint8_t(stones);
    b.to_move = kWhite;
    b.winner = 0;
    GpuMctsParams p;
    p.batch_size = 8; p.pool_cap = 4096; p.max_nodes = 16384; p.reuse_tree = true;
    p.EnableTier1();
    p.use_vc = false;  // force pure MCTS+DAG to discover all children are proven > 0 (Black wins)!
    auto ev = std::make_unique<CpuPdecV4BatchEval>(fm, 16);
    GpuMctsEngine eng(std::move(ev), p, "4c_dag_livelock_test");
    GpuSearchStats st;
    const int mv = eng.Search(b, nullptr, 20.0, st, 0);
    std::string inv_err;
    if (!b.Legal(mv) || !eng.VerifyPostSearchInvariants(&inv_err) || st.ms > 60.0) {
      std::fprintf(stderr, "FAIL [4c_dag_livelock_test] mv=%d ms=%.1f err=%s\n", mv, st.ms, inv_err.c_str());
      std::exit(1);
    }
    // Also test max_sims mode on the same proven-loss position (MUST NOT hang!)
    eng.NewGame();
    const int mv2 = eng.Search(b, nullptr, 1e6, st, 256);
    if (!b.Legal(mv2) || !eng.VerifyPostSearchInvariants(&inv_err)) {
      std::fprintf(stderr, "FAIL [4c_dag_livelock_maxsims] mv=%d err=%s\n", mv2, inv_err.c_str());
      std::exit(1);
    }
    std::printf("  [PASS] 4c_dag_anti_livelock     | 0 hang on proven-loss root (wall=%.1fms, max_sims=256 exited cleanly!)\n", st.ms);
  }

  // [5] Real KataHex-b28 -6 ply master endgame exact proof verification
  RunMasterEndgameProofAudit(fm, csv);

  // [6] Shared engine spec parser unit tests (T2_opt, :vl=/:vloss=, :batch=, negations)
  TestSpecParser();

  // [7] Exact KataGo visited-policy FPU unit test (root 0.25 vs internal 0.40)
  TestKatagoFpuUnit();

  // [8] Exact weighted backup + batched bottom-up CommitSlot parity unit test (B=1/16/64, dag=0/1)
  TestWeightedBackupUnit();

  // [9] Exact LCB root selection + min-visit guard + proven-win override unit test
  TestLcbUnit();

  // [10] Strict default invariance test (fast_mode & default T2 bit-identical when kfpu/wback/lcb OFF)
  TestDefaultInvariance(fm);

  // [11] Full T2_opt (:cap:dag:nncache:vc:hsearch:dfpn:kfpu:wback:lcb --cpuct 1.1) across
  //      batch=16/32/64/128, vl=0.5/1.0/2.0, and dfpn_async=true on REAL PDEC1 v4 model!
  {
    auto make_t2opt = [](int B, float vl, bool async_dfpn) {
      GpuMctsParams p;
      p.warm = kWarmParent;
      p.kp_warm = 4;
      p.kc_warm = 2;
      p.warm_refresh = 6;
      p.reuse_tree = true;
      p.c_puct = 1.1f;
      p.batch_size = B;
      p.vloss = vl;
      p.pool_cap = 8192;
      p.max_nodes = 16384;
      p.use_capture_prune = true;
      p.use_dag = true;
      p.use_nn_cache = true;
      p.use_vc = true;
      p.use_hsearch = true;
      p.hsearch_min_visits = 32;
      p.use_dfpn = true;
      p.dfpn_async = async_dfpn;
      p.use_katago_fpu = true;
      p.use_weighted_backup = true;
      p.use_lcb = true;
      return p;
    };
    RunFullGameTest("11a_t2opt_B16_vl1.0", fm, make_t2opt(16, 1.0f, false), 1e6, 64, true, true, true);
    RunFullGameTest("11b_t2opt_B32_vl1.0", fm, make_t2opt(32, 1.0f, false), 1e6, 96, true, true, true);
    RunFullGameTest("11c_t2opt_B64_vl1.0", fm, make_t2opt(64, 1.0f, false), 1e6, 160, true, true, true);
    RunFullGameTest("11d_t2opt_B128_vl1.0", fm, make_t2opt(128, 1.0f, false), 1e6, 320, true, true, true);
    RunFullGameTest("11e_t2opt_B64_vl0.5", fm, make_t2opt(64, 0.5f, false), 1e6, 160, true, true, true);
    RunFullGameTest("11f_t2opt_B64_vl2.0", fm, make_t2opt(64, 2.0f, false), 1e6, 160, true, true, true);
    RunFullGameTest("11g_t2opt_B128_async", fm, make_t2opt(128, 1.0f, true), 1e6, 320, true, true, true);
  }

  // [12] Track 1A MoHex-Grade Solvers Integration (FindInferiorPrunableCells + widened 68-empty DFPN + hsearch=16)
  TestTrack1aSolversIntegration();

  // [13] Double-Buffered Async GPU/CPU Pipeline Invariant & Overlap Speedup Test (476u@B128 & 250u@B64)
  TestAsyncPipelineInvariants();

  // [14] Zero-Cost Root Cold-Anchor (:cold_d1) + kc=6 (3+3) + Reused-Subtree Cold Refresh Test
  TestColdDepth1Anchor();

  // [15] Opt-in Heterogeneous Multi-Core CPU Solver Pool (:hetero:ht=4) Full Game + Stress + Tactic + Endgame Audit
  TestHeteroSolverPool(fm, csv);

  std::printf("ALL GPU MCTS CPU-ONLY TESTS PASSED (0 invariant leaks, 0 illegal moves, 0 false proofs)!\n");
  return 0;
}
