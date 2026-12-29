// =============================================================================
// s7_selfplay_gpu.cu -- High-Throughput Pure-CUDA Multi-Game Batched RL
//                       Self-Play Generator for 124.40 KiB HexODE (S7 Dual-Stage)
//
// ZERO PyTorch. ZERO Python. 100% Native C++17 / CUDA / PTX (sm_89).
//
// Features:
//   - Reuses fused 0-spill PdecS7GpuBackend (k_pdec_s7_fused<11, __half>) +
//     full GpuMctsEngine (kc=6, :dag:kfpu:wback:lcb:dyncpuct:vc:hsearch:dfpn_async,
//     warm parent FP16 ExactXAXB pool!).
//   - Runs G concurrent games (G=16..32) multiplexed onto ONE shared GPU backend
//     via SharedGpuBroker, coalescing double-buffered B=256..512 GPU batches!
//   - KataGo Playout Cap Randomization: 75% fast plies (128 evals, unrecorded) +
//     25% full-search plies (512 evals, recorded) + Dirichlet root noise
//     (alpha=0.25, eps=0.20 on full plies).
//   - Strict Anti-Leakage: excludes ALL 32 fair50 opening pairs (+ C_2 duals)
//     AND full 4-fold C_2 x sigma overlap vs v5_val, w3b_val, v5_dev!
//   - Anti-Mirage Value Target: exact 1.0 * z_outcome on VC/H-Search/df-pn proofs,
//     0.5 * z_outcome + 0.5 * q_mcts on unproven plies (T=3.50 scale-consistent
//     with v5_train.s6dt!), written directly to game-disjoint train & sp_val .s6dt!
//   - Live flushed progress (fflush(stdout)) every 100 games!
// =============================================================================
#include <pthread.h>
#include <sched.h>
#include <sys/stat.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "gpu_mcts.h"
#include "pdec_s7_fused.cuh"
#include "s7_selfplay_common.h"

namespace {

using namespace hexm;
using namespace pdec4gpu;
using namespace s7rl;

struct SelfPlayArgs {
  std::string model_path = "weights/hexode_champion_128k.bin";
  std::string out_train = "";
  std::string out_val = "";
  std::string summary_json = "";
  std::string fair50_json = "data/fair50_openings.json";
  std::string exclude_s6dt = "data/v5_val.s6dt,data/w3b_val.s6dt";
  int num_games = 4500;
  int games_parallel = 24;
  int gpu_batch = 512;
  int target_gpu_batch = 256;
  int client_batch = 16;
  int per_game_pool = 4096;
  int wait_window_us = 180;
  int kp_warm = 4;
  int kc_warm = 6;
  int warm_refresh = 8;
  int fast_sims = 128;
  int full_sims = 512;
  float p_full = 0.25f;
  float dir_alpha = 0.25f;
  float dir_eps = 0.20f;
  int temp_plies = 12;
  float temp_open = 1.0f;
  float val_frac = 0.05f;
  int dfpn_async = 1;
  int dfpn_max_empty = 58;
  int dfpn_max_nodes = 16000;
  int report_every = 100;
  double margin_scale = kDefaultMarginScale;
  uint64_t seed = 77001ULL;
  std::vector<int> cpus;
};

void EnsureParentDir(const std::string& path) {
  const size_t pos = path.find_last_of('/');
  if (pos == std::string::npos) return;
  std::string dir = path.substr(0, pos);
  std::string cur;
  for (size_t i = 0; i < dir.size(); ++i) {
    cur.push_back(dir[i]);
    if (dir[i] == '/' && i > 0) mkdir(cur.c_str(), 0755);
  }
  if (!cur.empty()) mkdir(cur.c_str(), 0755);
}

std::vector<std::string> SplitCsv(const std::string& s) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string x;
  while (std::getline(ss, x, ',')) {
    if (!x.empty()) out.push_back(x);
  }
  return out;
}

std::vector<int> ParseCpuList(const std::string& s) {
  std::vector<int> out;
  for (const auto& t : SplitCsv(s)) {
    const auto dash = t.find('-');
    if (dash != std::string::npos) {
      const int lo = std::atoi(t.substr(0, dash).c_str());
      const int hi = std::atoi(t.substr(dash + 1).c_str());
      for (int c = lo; c <= hi; ++c) out.push_back(c);
    } else {
      out.push_back(std::atoi(t.c_str()));
    }
  }
  return out;
}

SelfPlayArgs ParseArgs(int argc, char** argv) {
  SelfPlayArgs a;
  auto need = [&](int& i) -> std::string {
    if (i + 1 >= argc) throw std::runtime_error(std::string("Missing arg for ") + argv[i]);
    return argv[++i];
  };
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    if (k == "--model") a.model_path = need(i);
    else if (k == "--out-train") a.out_train = need(i);
    else if (k == "--out-val") a.out_val = need(i);
    else if (k == "--summary-json") a.summary_json = need(i);
    else if (k == "--fair50-json") a.fair50_json = need(i);
    else if (k == "--exclude-s6dt") a.exclude_s6dt = need(i);
    else if (k == "--games") a.num_games = std::stoi(need(i));
    else if (k == "--games-parallel" || k == "-G") a.games_parallel = std::stoi(need(i));
    else if (k == "--gpu-batch" || k == "-B") a.gpu_batch = std::stoi(need(i));
    else if (k == "--target-gpu-batch") a.target_gpu_batch = std::stoi(need(i));
    else if (k == "--client-batch") a.client_batch = std::stoi(need(i));
    else if (k == "--per-game-pool") a.per_game_pool = std::stoi(need(i));
    else if (k == "--wait-us") a.wait_window_us = std::stoi(need(i));
    else if (k == "--kp") a.kp_warm = std::stoi(need(i));
    else if (k == "--kc") a.kc_warm = std::stoi(need(i));
    else if (k == "--ref") a.warm_refresh = std::stoi(need(i));
    else if (k == "--fast-sims") a.fast_sims = std::stoi(need(i));
    else if (k == "--full-sims") a.full_sims = std::stoi(need(i));
    else if (k == "--p-full") a.p_full = std::stof(need(i));
    else if (k == "--dir-alpha") a.dir_alpha = std::stof(need(i));
    else if (k == "--dir-eps") a.dir_eps = std::stof(need(i));
    else if (k == "--temp-plies") a.temp_plies = std::stoi(need(i));
    else if (k == "--temp") a.temp_open = std::stof(need(i));
    else if (k == "--val-frac") a.val_frac = std::stof(need(i));
    else if (k == "--dfpn-async") a.dfpn_async = std::stoi(need(i));
    else if (k == "--dfpn-max-empty") a.dfpn_max_empty = std::stoi(need(i));
    else if (k == "--dfpn-max-nodes") a.dfpn_max_nodes = std::stoi(need(i));
    else if (k == "--report-every") a.report_every = std::stoi(need(i));
    else if (k == "--margin-scale") a.margin_scale = std::stod(need(i));
    else if (k == "--seed") a.seed = std::stoull(need(i));
    else if (k == "--cpus") a.cpus = ParseCpuList(need(i));
    else if (k == "--help" || k == "-h") {
      std::printf("Usage: s7_selfplay_gpu --model S7_nf4.bin --out-train sp_train.s6dt [--out-val sp_val.s6dt] "
                  "[--games 4500] [--games-parallel 24] [--gpu-batch 512] [--target-gpu-batch 256] "
                  "[--client-batch 16] [--fast-sims 128] [--full-sims 512] [--p-full 0.25]\n");
      std::exit(0);
    } else {
      throw std::runtime_error("Unknown arg: " + k);
    }
  }
  if (a.model_path.empty() || a.out_train.empty()) {
    throw std::runtime_error("--model and --out-train are required");
  }
  a.games_parallel = std::clamp(a.games_parallel, 1, 64);
  a.gpu_batch = std::clamp(a.gpu_batch, 16, 1024);
  a.target_gpu_batch = std::clamp(a.target_gpu_batch, 16, a.gpu_batch);
  a.client_batch = std::clamp(a.client_batch, 4, std::min(128, a.gpu_batch));
  return a;
}

struct PendingPlySample {
  uint8_t ct[kN]{};
  float pol[kN]{};
  float q_mcts = 0.0f;
  uint8_t to_move = 0;
  uint8_t ply = 0;
  int8_t proven = 0;
};

}  // namespace

int main(int argc, char** argv) {
  try {
    const auto t0_all = std::chrono::steady_clock::now();
    const SelfPlayArgs args = ParseArgs(argc, argv);

    if (!args.cpus.empty()) {
      cpu_set_t cs;
      CPU_ZERO(&cs);
      for (int c : args.cpus) CPU_SET(c, &cs);
      pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
    }

    // 1. Load anti-leakage blocklists (32 fair50 openings + all C_2 x sigma eval splits)
    Fair50BanSet fair50_ban;
    C2SKeySet eval_blocklist;
    if (!args.fair50_json.empty()) {
      if (!fair50_ban.LoadJson(args.fair50_json, &eval_blocklist)) {
        throw std::runtime_error("Failed to load fair50_openings.json from " + args.fair50_json);
      }
    }
    for (const auto& spath : SplitCsv(args.exclude_s6dt)) {
      LoadS6dtIntoBlocklist(spath, eval_blocklist);
    }

    // 2. Initialize ONE shared fused S7 GPU backend + partitioned FP16 ExactXAXB state pool
    const int total_pool_cap = args.games_parallel * args.per_game_pool;
    PdecS7GpuBackend backend(args.model_path, args.gpu_batch);
    backend.AllocStatePool(total_pool_cap, /*use_fp16_pool=*/true);

    SharedGpuBroker broker(backend, args.gpu_batch, args.target_gpu_batch,
                           args.games_parallel, args.wait_window_us);

    std::printf("[s7_selfplay_gpu] model=%s | G=%d B_gpu=%d (tgt=%d, cli=%d) pool=%d (%d/game FP16) | "
                "kc=%d kp=%d ref=%d | fast=%d full=%d p_full=%.2f dir=(%.2f,%.2f) dfpn_async=%d | "
                "games=%d val_frac=%.2f | fair50_banned=%zu (%zu pairs) eval_blocklist=%zu | seed=%llu\n",
                args.model_path.c_str(), args.games_parallel, args.gpu_batch, args.target_gpu_batch,
                args.client_batch, total_pool_cap, args.per_game_pool,
                args.kc_warm, args.kp_warm, args.warm_refresh,
                args.fast_sims, args.full_sims, args.p_full, args.dir_alpha, args.dir_eps, args.dfpn_async,
                args.num_games, args.val_frac, fair50_ban.banned_pairs.size(), fair50_ban.raw_pairs.size(),
                eval_blocklist.size(), static_cast<unsigned long long>(args.seed));
    std::fflush(stdout);

    // 3. Shared game counter, deduplication & progress aggregation
    std::atomic<int> next_game_id{0};
    std::atomic<int> games_done{0};
    std::atomic<uint64_t> tot_evals{0};
    std::atomic<uint64_t> tot_warm{0};
    std::atomic<uint64_t> tot_plies{0};
    std::atomic<uint64_t> tot_full_plies{0};
    std::atomic<uint64_t> tot_exact_proofs{0};
    std::atomic<uint64_t> tot_proof_disagree{0};
    std::atomic<uint64_t> tot_black_wins{0};
    std::atomic<uint64_t> tot_leak_drop{0};
    std::atomic<uint64_t> tot_dup_drop{0};

    std::mutex out_mu;
    C2SKeySet seen_selfplay;
    seen_selfplay.reserve(size_t(args.num_games) * 20);
    std::vector<SelfPlayRecord> train_recs;
    std::vector<SelfPlayRecord> val_recs;
    train_recs.reserve(size_t(args.num_games) * 16);
    val_recs.reserve(size_t(args.num_games) * 2);

    const int val_mod = (args.val_frac > 0.0f && !args.out_val.empty())
                            ? std::max(2, int(std::nearbyint(1.0f / args.val_frac)))
                            : 0;

    // 4. Spawn G concurrent self-play worker threads
    std::vector<std::thread> workers;
    workers.reserve(size_t(args.games_parallel));
    for (int wid = 0; wid < args.games_parallel; ++wid) {
      workers.emplace_back([&, wid]() {
        if (!args.cpus.empty()) {
          cpu_set_t cs;
          CPU_ZERO(&cs);
          for (int c : args.cpus) CPU_SET(c, &cs);
          pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
        }

        GpuMctsParams mp;
        mp.c_puct = 0.8f;
        mp.fpu_reduction = 0.4f;
        mp.exact_win_check = true;
        mp.warm = kWarmParent;
        mp.kp_warm = args.kp_warm;
        mp.kc_warm = args.kc_warm;
        mp.Kp_cold = 24;
        mp.Kc_cold = 8;
        mp.warm_refresh = args.warm_refresh;
        mp.reuse_tree = true;
        mp.vloss = 0.5f;
        mp.batch_size = args.client_batch;
        mp.max_nodes = 16384;
        mp.pool_cap = args.per_game_pool;
        mp.pool_fp16 = true;
        mp.async_pipeline = true;
        mp.cold_depth1 = true;
        mp.use_capture_prune = true;
        mp.use_dag = true;
        mp.use_nn_cache = false;
        mp.use_dyn_cpuct = true;
        mp.use_katago_fpu = true;
        mp.use_weighted_backup = true;
        mp.use_lcb = true;
        mp.use_vc = true;
        mp.use_hsearch = true;
        mp.use_dfpn = true;
        mp.dfpn_async = (args.dfpn_async != 0);
        mp.dfpn_max_empty = args.dfpn_max_empty;
        mp.dfpn_max_nodes = args.dfpn_max_nodes;
        mp.dfpn_max_ms = 8.0f;
        mp.use_hetero = false;

        auto view = std::make_unique<BrokerClientView>(
            broker, wid * args.per_game_pool, args.per_game_pool, args.client_batch);
        GpuMctsEngine eng(std::move(view), mp, "sp-" + std::to_string(wid));

        std::mt19937_64 rng(args.seed ^ (uint64_t(wid + 1) * 0x9E3779B97F4A7C15ULL));
        std::uniform_real_distribution<float> uf(0.0f, 1.0f);
        std::vector<PendingPlySample> game_samples;
        game_samples.reserve(64);
        std::vector<HexBoard> hist;
        hist.reserve(kN + 2);

        while (true) {
          const int gid = next_game_id.fetch_add(1, std::memory_order_relaxed);
          if (gid >= args.num_games) break;

          std::mt19937_64 grng(args.seed + uint64_t(gid) * 0xBF58476D1CE4E5B9ULL);
          const auto [m1, m2] = SampleSelfPlayOpening(grng, fair50_ban, &eval_blocklist);

          HexBoard b;
          b.Reset();
          b.Play(m1);
          b.Play(m2);
          hist.clear();
          hist.push_back(b);
          game_samples.clear();
          eng.NewGame();

          uint64_t g_evals = 0, g_warm = 0, g_full = 0, g_proofs = 0;
          uint64_t sample_rng = grng();

          while (b.winner == 0 && b.n_stones < kN) {
            const bool is_full = (uf(rng) < args.p_full);
            const int target_sims = is_full ? args.full_sims : args.fast_sims;

            if (is_full && args.dir_eps > 0.0f && args.dir_alpha > 0.0f) {
              eng.ConfigureSelfPlayNoise(args.dir_alpha, args.dir_eps, grng());
            } else {
              eng.ConfigureSelfPlayNoise(0.0f, 0.0f, 0ULL);
            }

            GpuSearchStats st{};
            const HexBoard* prev = (hist.size() >= 2) ? &hist[hist.size() - 2] : nullptr;
            const int best_mv = eng.Search(b, prev, /*budget_ms=*/10000.0, st, target_sims);
            g_evals += uint64_t(st.evals);
            g_warm += uint64_t(st.warm_evals);

            if (is_full) {
              GpuMctsEngine::RootSelfPlayInfo rinfo{};
              if (eng.ExtractRootSelfPlayInfo(b, best_mv, rinfo)) {
                PendingPlySample ps{};
                b.Canon(ps.ct);
                std::memcpy(ps.pol, rinfo.pi_canon, sizeof(ps.pol));
                ps.q_mcts = rinfo.q_root;
                ps.to_move = b.to_move;
                ps.ply = b.n_stones;
                ps.proven = rinfo.proven;
                game_samples.push_back(ps);
                ++g_full;
                if (rinfo.proven != 0) ++g_proofs;
              }
            }

            float mv_temp = 0.0f;
            if (int(b.n_stones) < args.temp_plies) mv_temp = args.temp_open;
            else if (int(b.n_stones) < args.temp_plies + 4) mv_temp = 0.25f;
            int play_mv = (mv_temp > 0.0f) ? eng.SampleRootMoveTemp(b, mv_temp, sample_rng, best_mv) : best_mv;
            if (!b.Legal(play_mv)) play_mv = best_mv;
            if (!b.Play(play_mv)) {
              // Defensive fallback: first legal square
              for (int sq = 0; sq < kN; ++sq) {
                if (b.Legal(sq)) { b.Play(sq); break; }
              }
            }
            hist.push_back(b);
          }

          const uint8_t winner = b.winner;
          if (winner == kBlack) tot_black_wins.fetch_add(1, std::memory_order_relaxed);
          tot_evals.fetch_add(g_evals, std::memory_order_relaxed);
          tot_warm.fetch_add(g_warm, std::memory_order_relaxed);
          tot_plies.fetch_add(uint64_t(b.n_stones), std::memory_order_relaxed);
          tot_full_plies.fetch_add(g_full, std::memory_order_relaxed);
          tot_exact_proofs.fetch_add(g_proofs, std::memory_order_relaxed);

          // Finalize game records with exact ground-truth z_outcome
          const bool is_val_game = (val_mod > 0) && ((gid % val_mod) == 0);
          std::vector<SelfPlayRecord> local_recs;
          local_recs.reserve(game_samples.size());
          uint64_t local_disagree = 0;

          for (const auto& ps : game_samples) {
            if (winner == 0) continue;
            const float z = (ps.to_move == winner) ? 1.0f : -1.0f;
            bool exact_p = (ps.proven != 0);
            if (exact_p && ((ps.proven > 0 && z < 0.0f) || (ps.proven < 0 && z > 0.0f))) {
              ++local_disagree;
            }
            SelfPlayRecord rec{};
            std::memcpy(rec.ct, ps.ct, kN);
            std::memcpy(rec.pol, ps.pol, sizeof(rec.pol));
            ComputeAntiMirageTarget(z, ps.q_mcts, exact_p, args.margin_scale,
                                    rec.value, rec.v_raw, rec.mar_norm);
            rec.sw = 1.0f;
            rec.game_id = uint32_t(gid);
            rec.ply = ps.ply;
            rec.exact_proved = exact_p ? 1u : 0u;
            local_recs.push_back(rec);
          }
          if (local_disagree > 0) {
            tot_proof_disagree.fetch_add(local_disagree, std::memory_order_relaxed);
          }

          int done_now = 0;
          {
            std::lock_guard<std::mutex> lk(out_mu);
            auto& dst_vec = is_val_game ? val_recs : train_recs;
            for (const auto& rec : local_recs) {
              const BoardKeyC2S key = MakeC2SigmaKey(rec.ct);
              if (eval_blocklist.find(key) != eval_blocklist.end()) {
                tot_leak_drop.fetch_add(1, std::memory_order_relaxed);
                continue;
              }
              if (!seen_selfplay.insert(key).second) {
                tot_dup_drop.fetch_add(1, std::memory_order_relaxed);
                continue;
              }
              dst_vec.push_back(rec);
            }
            done_now = games_done.fetch_add(1, std::memory_order_relaxed) + 1;
            if ((done_now % std::max(1, args.report_every) == 0) || (done_now == args.num_games)) {
              const double elap = std::chrono::duration<double>(
                                      std::chrono::steady_clock::now() - t0_all).count();
              const double gps = double(done_now) / std::max(1e-6, elap);
              const uint64_t ev = tot_evals.load(std::memory_order_relaxed);
              const uint64_t wm = tot_warm.load(std::memory_order_relaxed);
              const uint64_t fp = tot_full_plies.load(std::memory_order_relaxed);
              const uint64_t ep = tot_exact_proofs.load(std::memory_order_relaxed);
              const uint64_t bw = tot_black_wins.load(std::memory_order_relaxed);
              const uint64_t pl = tot_plies.load(std::memory_order_relaxed);
              const double avg_b = double(broker.TotalGpuBoards()) /
                                   double(std::max<uint64_t>(1, broker.TotalGpuBatches()));
              const double eta = double(args.num_games - done_now) / std::max(1e-6, gps);
              std::printf("[selfplay] games=%d/%d (%.2f g/s) | evals=%.2fM (%.1fk ev/s, warm=%.1f%%, avg_B=%.1f) | "
                          "rows=%zu (tr=%zu val=%zu dup=%llu leak=%llu) | avg_plies=%.1f | exact_proof=%.1f%% | "
                          "b_win=%.1f%% | elap=%.1fs ETA=%.0fs\n",
                          done_now, args.num_games, gps,
                          double(ev) / 1e6, (double(ev) / std::max(1e-6, elap)) / 1e3,
                          100.0 * double(wm) / double(std::max<uint64_t>(1, ev)), avg_b,
                          train_recs.size() + val_recs.size(), train_recs.size(), val_recs.size(),
                          static_cast<unsigned long long>(tot_dup_drop.load(std::memory_order_relaxed)),
                          static_cast<unsigned long long>(tot_leak_drop.load(std::memory_order_relaxed)),
                          double(pl) / double(std::max(1, done_now)),
                          100.0 * double(ep) / double(std::max<uint64_t>(1, fp)),
                          100.0 * double(bw) / double(std::max(1, done_now)),
                          elap, eta);
              std::fflush(stdout);
            }
          }
        }
        broker.NotifyClientFinished();
      });
    }

    for (auto& th : workers) th.join();
    broker.Shutdown();

    // 5. Final Zero-Leakage Self-Audit & Native S6DT v1 Export
    EnsureParentDir(args.out_train);
    WriteS6Dataset(args.out_train, train_recs, args.margin_scale);
    if (!args.out_val.empty()) {
      EnsureParentDir(args.out_val);
      WriteS6Dataset(args.out_val, val_recs, args.margin_scale);
    }

    const double total_sec = std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - t0_all).count();
    const uint64_t ev = tot_evals.load();
    const uint64_t wm = tot_warm.load();
    const uint64_t fp = tot_full_plies.load();
    const uint64_t ep = tot_exact_proofs.load();
    const double avg_b = double(broker.TotalGpuBoards()) /
                         double(std::max<uint64_t>(1, broker.TotalGpuBatches()));

    std::printf("[s7_selfplay_gpu DONE] games=%d wall=%.1fs (%.2f g/s) | evals=%llu (%.1fk ev/s, warm=%.1f%%, avg_B=%.1f) | "
                "train_rows=%zu val_rows=%zu | leak_drop=%llu dup_drop=%llu proof_disagree=%llu | "
                "exact_proof=%.2f%% | out=%s%s%s\n",
                args.num_games, total_sec, double(args.num_games) / std::max(1e-6, total_sec),
                static_cast<unsigned long long>(ev), (double(ev) / std::max(1e-6, total_sec)) / 1e3,
                100.0 * double(wm) / double(std::max<uint64_t>(1, ev)), avg_b,
                train_recs.size(), val_recs.size(),
                static_cast<unsigned long long>(tot_leak_drop.load()),
                static_cast<unsigned long long>(tot_dup_drop.load()),
                static_cast<unsigned long long>(tot_proof_disagree.load()),
                100.0 * double(ep) / double(std::max<uint64_t>(1, fp)),
                args.out_train.c_str(),
                args.out_val.empty() ? "" : " val=",
                args.out_val.empty() ? "" : args.out_val.c_str());
    std::fflush(stdout);

    if (!args.summary_json.empty()) {
      EnsureParentDir(args.summary_json);
      std::ofstream jf(args.summary_json);
      jf << std::fixed << std::setprecision(4)
         << "{\n"
         << "  \"model\": \"" << args.model_path << "\",\n"
         << "  \"games\": " << args.num_games << ",\n"
         << "  \"wall_sec\": " << total_sec << ",\n"
         << "  \"games_per_sec\": " << (double(args.num_games) / std::max(1e-6, total_sec)) << ",\n"
         << "  \"total_evals\": " << ev << ",\n"
         << "  \"evals_per_sec\": " << (double(ev) / std::max(1e-6, total_sec)) << ",\n"
         << "  \"warm_pct\": " << (100.0 * double(wm) / double(std::max<uint64_t>(1, ev))) << ",\n"
         << "  \"avg_gpu_batch\": " << avg_b << ",\n"
         << "  \"train_rows\": " << train_recs.size() << ",\n"
         << "  \"val_rows\": " << val_recs.size() << ",\n"
         << "  \"avg_plies\": " << (double(tot_plies.load()) / double(std::max(1, args.num_games))) << ",\n"
         << "  \"exact_proof_pct\": " << (100.0 * double(ep) / double(std::max<uint64_t>(1, fp))) << ",\n"
         << "  \"black_win_pct\": " << (100.0 * double(tot_black_wins.load()) / double(std::max(1, args.num_games))) << ",\n"
         << "  \"leak_drop\": " << tot_leak_drop.load() << ",\n"
         << "  \"dup_drop\": " << tot_dup_drop.load() << ",\n"
         << "  \"proof_disagree\": " << tot_proof_disagree.load() << ",\n"
         << "  \"out_train\": \"" << args.out_train << "\",\n"
         << "  \"out_val\": \"" << args.out_val << "\"\n"
         << "}\n";
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FATAL ERROR: %s\n", e.what());
    return 1;
  }
}
