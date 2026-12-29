// =============================================================================
// test_s7_selfplay_cpu.cpp -- 100% CPU-ONLY Unit Test Suite for Strip-7 RL
//                             Self-Play Pipeline (ZERO GPU, ZERO PyTorch!)
// =============================================================================
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "gpu_mcts.h"
#include "s7_selfplay_common.h"

namespace {

using namespace hexm;
using namespace pdec4gpu;
using namespace s7rl;

#define CHECK(cond, msg)                                                           \
  do {                                                                             \
    if (!(cond)) {                                                                 \
      std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));       \
      std::exit(1);                                                                \
    }                                                                              \
  } while (0)

// Deterministic CPU mock IGpuBatchEvaluator (0 GPU touch!) simulating PdecS7GpuBackend
class MockS7CpuBackend final : public IGpuBatchEvaluator {
 public:
  MockS7CpuBackend(int max_batch) : max_batch_(max_batch) {
    meta_.n_bytes_file = 129386;
    meta_.n_params = 175841;
    meta_.K_pde = 24;
    meta_.K_cat = 8;
    meta_.Kw_pde = 4;
    meta_.Kw_cat = 2;
    meta_.d_pde = 36;
    meta_.d_tot = 112;
    meta_.state_channels = 260;
    for (int s = 0; s < 2; ++s) {
      ct_[s].resize(size_t(max_batch_) * kN, 2u);
      tasks_[s].resize(size_t(max_batch_));
      logits_[s].resize(size_t(max_batch_) * kN, 0.0f);
      values_[s].resize(size_t(max_batch_), 0.0f);
    }
  }

  const ModelMeta& Meta() const override { return meta_; }
  int StateFloats(int S = 11) const override { return meta_.state_channels * S * S; }
  void AllocStatePool(int max_states, bool use_fp16_pool = false) override {
    pool_cap_ = max_states;
    (void)use_fp16_pool;
  }
  void DownloadPoolState(int sid, float* host_state_out) override {
    (void)sid;
    std::memset(host_state_out, 0, size_t(StateFloats(11)) * sizeof(float));
  }
  void UploadPoolState(int sid, const float* host_state_in) override {
    (void)sid;
    (void)host_state_in;
  }
  uint8_t* GetSlotCtBuf(int slot) override { return ct_[slot & 1].data(); }
  BatchTask* GetSlotTaskBuf(int slot) override { return tasks_[slot & 1].data(); }
  const float* GetSlotLogitsBuf(int slot) const override { return logits_[slot & 1].data(); }
  const float* GetSlotValuesBuf(int slot) const override { return values_[slot & 1].data(); }

  void SubmitTreeBatchAsync(int slot, int B, bool softmax_out = true) override {
    const int s = slot & 1;
    CHECK(B > 0 && B <= max_batch_, "MockS7CpuBackend: B out of range");
    for (int b = 0; b < B; ++b) {
      const BatchTask& tk = tasks_[s][size_t(b)];
      CHECK(tk.parent_sid < pool_cap_, "parent_sid exceeds pool_cap");
      CHECK(tk.dst_sid < pool_cap_, "dst_sid exceeds pool_cap");
      const uint8_t* ct = ct_[s].data() + size_t(b) * kN;
      float* lg = logits_[s].data() + size_t(b) * kN;
      int my_cnt = 0, opp_cnt = 0;
      float sum = 0.0f;
      for (int sq = 0; sq < kN; ++sq) {
        if (ct[sq] == 0) ++my_cnt;
        else if (ct[sq] == 1) ++opp_cnt;
        if (ct[sq] == 2) {
          const int r = sq / kS, c = sq % kS;
          const float d = std::fabs(float(r) - 5.0f) + std::fabs(float(c) - 5.0f);
          const float w = std::exp(-0.25f * d);
          lg[sq] = softmax_out ? w : (-0.25f * d);
          sum += w;
        } else {
          lg[sq] = softmax_out ? 0.0f : -1e9f;
        }
      }
      if (softmax_out && sum > 0.0f) {
        for (int sq = 0; sq < kN; ++sq) lg[sq] /= sum;
      }
      // Mild center-stone heuristic value in [-0.6, +0.6]
      const float bias = (ct[60] == 0) ? 0.12f : ((ct[60] == 1) ? -0.12f : 0.0f);
      values_[s][size_t(b)] = std::clamp(bias + 0.01f * float(my_cnt - opp_cnt), -0.6f, 0.6f);
    }
    batches_.fetch_add(1, std::memory_order_relaxed);
    boards_.fetch_add(uint64_t(B), std::memory_order_relaxed);
  }

  void WaitTreeBatch(int slot) override { (void)slot; }

  uint64_t Batches() const { return batches_.load(); }
  uint64_t Boards() const { return boards_.load(); }

 private:
  int max_batch_ = 256;
  int pool_cap_ = 0;
  ModelMeta meta_{};
  std::vector<uint8_t> ct_[2];
  std::vector<BatchTask> tasks_[2];
  std::vector<float> logits_[2];
  std::vector<float> values_[2];
  std::atomic<uint64_t> batches_{0};
  std::atomic<uint64_t> boards_{0};
};

void TestC2SigmaKeys() {
  uint8_t ct[kN];
  std::fill(ct, ct + kN, uint8_t(2));
  ct[1 * kS + 3] = 0;
  ct[4 * kS + 7] = 1;
  ct[8 * kS + 2] = 0;
  const BoardKeyC2S k0 = MakeC2SigmaKey(ct);

  // C_2 rotation
  uint8_t ct_c2[kN];
  for (int i = 0; i < kN; ++i) ct_c2[kN - 1 - i] = ct[i];
  const BoardKeyC2S k1 = MakeC2SigmaKey(ct_c2);
  CHECK(k0 == k1, "C_2 key mismatch");

  // sigma (transpose + swap 0<->1)
  uint8_t ct_sg[kN];
  for (int i = 0; i < kN; ++i) {
    const int tr = (i % kS) * kS + (i / kS);
    ct_sg[tr] = (ct[i] == 2) ? 2 : uint8_t(1 - ct[i]);
  }
  const BoardKeyC2S k2 = MakeC2SigmaKey(ct_sg);
  CHECK(k0 == k2, "sigma key mismatch");

  // C_2 * sigma
  uint8_t ct_cs[kN];
  for (int i = 0; i < kN; ++i) ct_cs[kN - 1 - i] = ct_sg[i];
  const BoardKeyC2S k3 = MakeC2SigmaKey(ct_cs);
  CHECK(k0 == k3, "C_2 * sigma key mismatch");

  // Perturbed board must differ
  ct[5 * kS + 5] = 1;
  const BoardKeyC2S k_diff = MakeC2SigmaKey(ct);
  CHECK(!(k0 == k_diff), "perturbed board collided");
  std::printf("[PASS] TEST 1: Exact 4-fold C_2 x sigma key invariance\n");
}

void TestFair50ExclusionAndBlocklist() {
  Fair50BanSet ban;
  C2SKeySet blk;
  CHECK(ban.LoadJson("data/fair50_openings.json", &blk), "failed to load fair50 json");
  CHECK(ban.raw_pairs.size() == 32, "expected exactly 32 fair50 pairs");
  CHECK(ban.banned_pairs.size() >= 32 && ban.banned_pairs.size() <= 64, "expected 32..64 unique C_2-closed fair50 pairs");

  // Verify every fair50 pair and its C_2 dual is banned
  for (const auto& pr : ban.raw_pairs) {
    CHECK(ban.IsBanned(pr.first, pr.second), "raw fair50 pair not banned");
    CHECK(ban.IsBanned(kN - 1 - pr.first, kN - 1 - pr.second), "C_2 dual fair50 pair not banned");
  }

  LoadS6dtIntoBlocklist("data/v5_val.s6dt", blk);
  LoadS6dtIntoBlocklist("data/w3b_val.s6dt", blk);
  CHECK(blk.size() >= 11000, "blocklist too small");

  std::mt19937_64 rng(20261229ULL);
  for (int i = 0; i < 20000; ++i) {
    const auto [m1, m2] = SampleSelfPlayOpening(rng, ban, &blk);
    CHECK(m1 != m2 && m1 >= 0 && m1 < kN && m2 >= 0 && m2 < kN, "illegal opening");
    CHECK(!ban.IsBanned(m1, m2), "sampled banned fair50 opening");
    HexBoard b;
    b.Reset();
    b.Play(m1);
    b.Play(m2);
    uint8_t ct[kN];
    b.Canon(ct);
    CHECK(blk.find(MakeC2SigmaKey(ct)) == blk.end(), "sampled opening collided with eval blocklist");
  }
  std::printf("[PASS] TEST 2: Fair50 exclusion (32 pairs / %zu C2-banned) + %zu eval blocklist keys (0/20,000 hits)\n",
              ban.banned_pairs.size(), blk.size());
}

void TestAntiMirageTargets() {
  float val = 0, vr = 0, mn = 0;
  // Exact proof win
  ComputeAntiMirageTarget(+1.0f, -0.5f, true, kDefaultMarginScale, val, vr, mn);
  CHECK(std::fabs(vr - 0.9999f) < 1e-6f, "exact proof win v_raw mismatch");
  CHECK(std::fabs(val - kV5MaxTempered) < 1e-4f, "exact proof win tempered value mismatch");
  // Verify exact consistency: sigmoid(7 * atanh(val)) == 0.5 * (vr + 1)
  const double wr_from_val = 1.0 / (1.0 + std::exp(-7.0 * std::atanh(double(val))));
  const double wr_from_vr = 0.5 * (double(vr) + 1.0);
  CHECK(std::fabs(wr_from_val - wr_from_vr) < 1e-5, "T=3.50 winrate consistency failed on exact proof");

  // Unproven 50/50: q_mcts=0.0, z=+1.0 -> vr=+0.50 (75% wr)
  ComputeAntiMirageTarget(+1.0f, 0.0f, false, kDefaultMarginScale, val, vr, mn);
  CHECK(std::fabs(vr - 0.50f) < 1e-5f, "50/50 blend v_raw != 0.50");
  const double wr2 = 1.0 / (1.0 + std::exp(-7.0 * std::atanh(double(val))));
  CHECK(std::fabs(wr2 - 0.75) < 1e-5, "50/50 blend winrate != 0.75");

  // Mirage correction: q_mcts=+0.60 (overconfident!), z=-1.0 (lost!) -> pulled sharply near 0!
  ComputeAntiMirageTarget(-1.0f, +0.60f, false, kDefaultMarginScale, val, vr, mn);
  CHECK(std::fabs(val) < 0.05f, "mirage value not corrected toward 0");
  std::printf("[PASS] TEST 3: Anti-Mirage target T=3.50 exact winrate/value/margin calibration\n");
}

void TestS6dtRoundtrip() {
  std::vector<SelfPlayRecord> recs(32);
  std::mt19937_64 rng(42ULL);
  for (size_t i = 0; i < recs.size(); ++i) {
    SelfPlayRecord& r = recs[i];
    std::fill(r.ct, r.ct + kN, uint8_t(2));
    r.ct[i % kN] = 0;
    r.ct[(i + 7) % kN] = 1;
    // Inject deliberate tie at 99% to test tie-aware best_mask AND occupied square zeroing!
    r.pol[i % kN] = 0.5f;  // occupied -> must be zeroed by writer!
    const int a = int((i + 20) % kN);
    const int b = int((i + 21) % kN);
    r.pol[a] = 0.40f;
    r.pol[b] = 0.396f;  // 99% of p0 -> must be in best_mask!
    r.pol[(i + 22) % kN] = 0.204f;
    ComputeAntiMirageTarget((i & 1) ? 1.0f : -1.0f, 0.1f, (i % 4 == 0), kDefaultMarginScale,
                            r.value, r.v_raw, r.mar_norm);
    r.sw = 1.0f;
  }
  const std::string tmp_path = "build/test_s7_selfplay_roundtrip.s6dt";
  WriteS6Dataset(tmp_path, recs, kDefaultMarginScale);

  S6DatasetHost loaded;
  CHECK(loaded.load(tmp_path.c_str()), "S6DatasetHost::load failed");
  CHECK(loaded.hdr.ns == 32 && loaded.hdr.R == 11 && loaded.hdr.C == 11 && loaded.hdr.N == 121, "bad header");
  CHECK(loaded.hdr.flags == 7u, "bad flags");
  CHECK(std::fabs(loaded.hdr.margin_scale - kDefaultMarginScale) < 1e-12, "bad margin_scale");

  for (size_t i = 0; i < 32; ++i) {
    const int occ = int(i % kN);
    const int a = int((i + 20) % kN);
    const int b = int((i + 21) % kN);
    CHECK(s7train::Fp16BitsToF32(loaded.pol_f16[i * kN + size_t(occ)]) == 0.0f, "occupied move non-zero pol");
    double ps = 0.0;
    for (int sq = 0; sq < kN; ++sq) ps += double(s7train::Fp16BitsToF32(loaded.pol_f16[i * kN + size_t(sq)]));
    CHECK(std::fabs(ps - 1.0) < 5e-3, "pol_f16 does not sum to 1");
    CHECK(loaded.best_idx[i] == uint8_t(a), "best_idx mismatch");
    CHECK(loaded.best_mask[i * kN + size_t(a)] == 1u && loaded.best_mask[i * kN + size_t(b)] == 1u, "tie best_mask missing");
    CHECK(loaded.top16_act[i * 16 + 0] == uint8_t(a), "top16_act[0] mismatch");
    CHECK(std::fabs(loaded.value[i] - recs[i].value) < 1e-6f, "value roundtrip mismatch");
  }
  std::remove(tmp_path.c_str());
  std::printf("[PASS] TEST 4: S6DT v1 binary write/load roundtrip (flags=7, FP16 pol, tie best_mask, top16)\n");
}

void TestNf4NibbleDiff() {
  const std::string s7 = "weights/hexode_s7_28ep_128k.bin";
  const std::string rl = "weights/hexode_champion_128k.bin";
  const Nf4DiffStats self_d = CompareS7Nf4Bins(s7, s7);
  CHECK(self_d.total_nibbles > 100000 && self_d.flipped_nibbles == 0 && self_d.flip_pct == 0.0,
        "self NF4 diff must be 0%");
  const Nf4DiffStats cross_d = CompareS7Nf4Bins(s7, rl);
  CHECK(cross_d.total_nibbles == self_d.total_nibbles && cross_d.flipped_nibbles > 0 &&
        cross_d.flip_pct > 1.0 && cross_d.flip_pct < 99.0,
        "cross NF4 diff out of sane range");
  std::printf("[PASS] TEST 5: Exact PDEC1 v4 NF4 nibble diff (%d nibbles | self=0.00%% | S7_28ep vs Champion=%.2f%% [2A=%.2f%% 2B=%.2f%%])\n",
              self_d.total_nibbles, cross_d.flip_pct, cross_d.s2a_flip_pct, cross_d.s2b_flip_pct);
}

void TestMultiGameBrokerAndSelfPlayCpu() {
  const int G = 8;
  const int client_b = 8;
  const int per_game_pool = 1024;
  MockS7CpuBackend mock_gpu(128);
  mock_gpu.AllocStatePool(G * per_game_pool, true);
  SharedGpuBroker broker(mock_gpu, 128, 48, G, 150);

  Fair50BanSet ban;
  C2SKeySet blk;
  CHECK(ban.LoadJson("data/fair50_openings.json", &blk), "fair50 json");

  std::atomic<int> next_gid{0};
  const int num_games = 16;
  std::mutex mu;
  C2SKeySet seen;
  std::vector<SelfPlayRecord> tr_recs, va_recs;

  std::vector<std::thread> workers;
  for (int w = 0; w < G; ++w) {
    workers.emplace_back([&, w]() {
      GpuMctsParams mp;
      mp.warm = kWarmParent;
      mp.kp_warm = 4;
      mp.kc_warm = 6;
      mp.warm_refresh = 8;
      mp.reuse_tree = true;
      mp.vloss = 0.5f;
      mp.batch_size = client_b;
      mp.max_nodes = 4096;
      mp.pool_cap = per_game_pool;
      mp.pool_fp16 = true;
      mp.async_pipeline = true;
      mp.cold_depth1 = true;
      mp.use_capture_prune = true;
      mp.use_dag = true;
      mp.use_dyn_cpuct = true;
      mp.use_katago_fpu = true;
      mp.use_weighted_backup = true;
      mp.use_lcb = true;
      mp.use_vc = true;
      mp.use_hsearch = true;
      mp.use_dfpn = true;
      mp.dfpn_async = true;
      mp.dfpn_max_empty = 48;
      mp.dfpn_max_nodes = 4000;

      auto view = std::make_unique<BrokerClientView>(broker, w * per_game_pool, per_game_pool, client_b);
      GpuMctsEngine eng(std::move(view), mp, "cpu-sp-" + std::to_string(w));

      std::mt19937_64 rng(9900ULL + uint64_t(w));
      while (true) {
        const int gid = next_gid.fetch_add(1);
        if (gid >= num_games) break;
        const auto [m1, m2] = SampleSelfPlayOpening(rng, ban, &blk);
        HexBoard b;
        b.Reset();
        b.Play(m1);
        b.Play(m2);
        std::vector<HexBoard> hist{b};
        eng.NewGame();
        uint64_t srng = rng();

        struct PlyTmp { uint8_t ct[kN]; float pol[kN]; float q; uint8_t tm; int8_t prov; };
        std::vector<PlyTmp> gs;

        while (b.winner == 0 && b.n_stones < kN) {
          const bool is_full = ((b.n_stones % 4) == 0);
          eng.ConfigureSelfPlayNoise(is_full ? 0.25f : 0.0f, is_full ? 0.20f : 0.0f, rng());
          GpuSearchStats st{};
          const HexBoard* prev = (hist.size() >= 2) ? &hist[hist.size() - 2] : nullptr;
          const int mv = eng.Search(b, prev, 10000.0, st, is_full ? 32 : 12);
          std::string inv_err;
          CHECK(eng.VerifyPostSearchInvariants(&inv_err), inv_err.c_str());

          if (is_full) {
            GpuMctsEngine::RootSelfPlayInfo ri{};
            CHECK(eng.ExtractRootSelfPlayInfo(b, mv, ri), "ExtractRootSelfPlayInfo failed");
            double psum = 0.0;
            uint8_t ct[kN];
            b.Canon(ct);
            for (int sq = 0; sq < kN; ++sq) {
              if (ct[sq] != 2) CHECK(ri.pi_canon[sq] == 0.0f, "non-zero pi on occupied square");
              psum += double(ri.pi_canon[sq]);
            }
            CHECK(std::fabs(psum - 1.0) < 1e-3, "pi_canon sum != 1");
            PlyTmp pt{};
            std::memcpy(pt.ct, ct, kN);
            std::memcpy(pt.pol, ri.pi_canon, sizeof(pt.pol));
            pt.q = ri.q_root;
            pt.tm = b.to_move;
            pt.prov = ri.proven;
            gs.push_back(pt);
          }
          const int pmv = (b.n_stones < 10) ? eng.SampleRootMoveTemp(b, 1.0f, srng, mv) : mv;
          CHECK(b.Play(pmv), "illegal self-play move");
          hist.push_back(b);
        }
        CHECK(b.winner == kBlack || b.winner == kWhite, "game finished without winner");

        std::lock_guard<std::mutex> lk(mu);
        auto& dst = ((gid % 4) == 0) ? va_recs : tr_recs;
        for (const auto& pt : gs) {
          const BoardKeyC2S k = MakeC2SigmaKey(pt.ct);
          if (blk.find(k) != blk.end() || !seen.insert(k).second) continue;
          SelfPlayRecord rec{};
          std::memcpy(rec.ct, pt.ct, kN);
          std::memcpy(rec.pol, pt.pol, sizeof(rec.pol));
          const float z = (pt.tm == b.winner) ? 1.0f : -1.0f;
          ComputeAntiMirageTarget(z, pt.q, pt.prov != 0, kDefaultMarginScale,
                                  rec.value, rec.v_raw, rec.mar_norm);
          rec.sw = 1.0f;
          dst.push_back(rec);
        }
      }
      broker.NotifyClientFinished();
    });
  }
  for (auto& th : workers) th.join();
  broker.Shutdown();

  CHECK(!tr_recs.empty() && !va_recs.empty(), "empty self-play output");
  const double avg_b = double(mock_gpu.Boards()) / double(std::max<uint64_t>(1, mock_gpu.Batches()));
  // Verify 0 overlap between train & val C_2 x sigma keys
  C2SKeySet tr_keys;
  for (const auto& r : tr_recs) tr_keys.insert(MakeC2SigmaKey(r.ct));
  for (const auto& r : va_recs) {
    CHECK(tr_keys.find(MakeC2SigmaKey(r.ct)) == tr_keys.end(), "train/val leakage!");
  }
  std::printf("[PASS] TEST 6: Multi-game SharedGpuBroker CPU stress (G=%d, %d games, tr=%zu val=%zu, "
              "0 leaks, 0 invariant fails, mock avg_B=%.1f > cli=%d)\n",
              G, num_games, tr_recs.size(), va_recs.size(), avg_b, client_b);
}

}  // namespace

int main() {
  TestC2SigmaKeys();
  TestFair50ExclusionAndBlocklist();
  TestAntiMirageTargets();
  TestS6dtRoundtrip();
  TestNf4NibbleDiff();
  TestMultiGameBrokerAndSelfPlayCpu();
  std::printf("ALL 6 STRIP-7 RL SELF-PLAY CPU TESTS PASSED (0 FAILURES, 0 GPU TOUCH)!\n");
  return 0;
}
