// =============================================================================
// hexode_gpu.cpp -- Standalone Batched GPU MCTS GTP Engine for HexODE
//
// Supports BOTH flagship <= 128 KiB backends out of the box:
//   - HexODE RL Champion (`weights/hexode_champion_128k.bin`, 124.40 KiB, S7_rl_r3_lr4e-4)
//   - HexODE Supervised S7 (`weights/hexode_s7_28ep_128k.bin`, 124.40 KiB, S7_xaxb_128k_28ep)
//   - HexODE S8 SpinorFlow v3 (`weights/hexode_s8_spinorflow_128k.bin`, 123.76 KiB, l2_fp16)
//
// Usage:
//   ./hexode_gpu --engine pdec4:weights/hexode_s7_128k.bin:parent:kp=4:kc=6:ref=8:reuse:cold_d1:full:hetero:ht=6:batch=128:fp16pool:vl=0.5:cpuct=0.8
//                [--ms 200] [--sims 0] [--cpuct 0.8] [--fpu 0.4] [--refresh 6] [--cold-d1 0|1]
//                [--reuse] [--vc 0|1] [--katago-fpu 0|1] [--weighted-backup 0|1] [--lcb 0|1]
//                [--hetero 0|1] [--ht 6] [--dyn-cpuct 0|1] [--batch 128] [--pool 131072]
//                [--vl 0.5] [--fp16pool 1] [--cpus 0-15] [--bench-mcts N]
//
// Coordinates (matches KataHex / HexGui / MoHex bit-for-bit):
//   cols a..k (x = 0..10, NO skipping 'i'), rows 1..11 (y = 0..10)
//   Black ('b') connects Top (row 1, r=0) <-> Bottom (row 11, r=10)
//   White ('w') connects Left (col a, c=0) <-> Right (col k, c=10)
// =============================================================================
#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "gpu_mcts.h"
#include "pdec_s7_fused.cuh"
#include "s8_gpu_infer.cuh"

namespace {

using namespace hexm;
using namespace pdec4gpu;

std::vector<std::string> Split(const std::string& s, char c) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string x;
  while (std::getline(ss, x, c)) out.push_back(x);
  return out;
}

std::string ToLower(std::string s) {
  for (char& ch : s) ch = char(std::tolower(static_cast<unsigned char>(ch)));
  return s;
}

int GtpToSq(const std::string& tok) {
  std::string t = ToLower(tok);
  if (t.size() < 2 || t.size() > 3 || t[0] < 'a' || t[0] > 'k') return -1;
  int row_num = 0;
  for (size_t i = 1; i < t.size(); ++i) {
    const unsigned char d = static_cast<unsigned char>(t[i]);
    if (d < '0' || d > '9') return -1;
    row_num = row_num * 10 + int(d - '0');
  }
  const int c = t[0] - 'a';
  const int r = row_num - 1;
  if (r < 0 || r >= kHS) return -1;
  return r * kHS + c;
}

uint8_t ParseGtpColor(const std::string& col) {
  if (col == "b" || col == "black") return kBlack;
  if (col == "w" || col == "white") return kWhite;
  return 0;
}

bool ParseStrictNonNegInt(const std::string& s, int& out) {
  if (s.empty() || s.size() > 9) return false;
  int v = 0;
  for (char ch : s) {
    if (ch < '0' || ch > '9') return false;
    v = v * 10 + (ch - '0');
  }
  out = v;
  return true;
}

std::string SqToGtp(int sq) {
  char buf[16];
  std::snprintf(buf, sizeof(buf), "%c%d", 'a' + (sq % kHS), (sq / kHS) + 1);
  return std::string(buf);
}

std::unique_ptr<GpuMctsEngine> BuildGpuEngine(const std::string& spec, GpuMctsParams p) {
  std::string kind, path, label, err;
  if (!ParseGpuMctsSpec(spec, p, kind, path, label, &err)) {
    std::fprintf(stderr, "hexode_gpu: %s\n", err.c_str());
    std::exit(2);
  }
  p.batch_size = std::clamp(p.batch_size, 1, 512);
  const int backend_cap = std::max(512, p.batch_size);
  if (kind == "s8" || s8gpu::IsStrip8SpinorFlowBin(path)) {
    auto gpu = std::make_unique<s8gpu::S8GpuEngine>(path, backend_cap);
    return std::make_unique<GpuMctsEngine>(std::move(gpu), p, label);
  }
  if (pdec4gpu::IsStrip7DualStageBin(path)) {
    auto gpu = std::make_unique<pdec4gpu::PdecS7GpuBackend>(path, backend_cap);
    return std::make_unique<GpuMctsEngine>(std::move(gpu), p, label);
  }
  std::fprintf(stderr, "hexode_gpu: unsupported checkpoint format '%s' (expected HexODE S7 or S8 SpinorFlow bin)\n",
               path.c_str());
  std::exit(2);
}

void RunSelfBench(GpuMctsEngine& eng, double ms, int n_moves) {
  HexBoard b;
  b.Reset();
  b.Play(5 * 11 + 5);  // f6
  b.Play(4 * 11 + 6);  // g5
  std::vector<HexBoard> hist;
  hist.push_back(b);
  eng.NewGame();

  double tot_ms = 0.0;
  int tot_evals = 0, tot_warm = 0, tot_sims = 0, tot_vc = 0, tot_batches = 0;
  for (int m = 0; m < n_moves && b.winner == 0; ++m) {
    GpuSearchStats st;
    const HexBoard* prev = (hist.size() >= 2) ? &hist[hist.size() - 2] : nullptr;
    const int mv = eng.Search(b, prev, ms, st, 0);
    if (!b.Play(mv)) {
      std::fprintf(stderr, "hexode_gpu: RunSelfBench received illegal move %d\n", mv);
      break;
    }
    hist.push_back(b);
    tot_ms += st.ms;
    tot_evals += st.evals;
    tot_warm += st.warm_evals;
    tot_sims += st.sims;
    tot_vc += st.vc_proofs;
    tot_batches += st.batches;
    std::printf("  ply %2d mv=%-3s | sims=%6d evals=%6d (warm %4.1f%%) vc=%3d dag=%4d nnc=%4d hs=%2d dfpn=%d htp=%2d batches=%4d | ms=%6.2f | nps=%7.0f | q=%+.3f\n",
                int(b.n_stones), SqToGtp(mv).c_str(), st.sims, st.evals,
                100.0 * st.warm_evals / std::max(1, st.evals), st.vc_proofs, st.dag_hits, st.nn_cache_hits,
                st.hs_proofs, st.dfpn_solved, st.hetero_proofs, st.batches,
                st.ms, st.evals / std::max(1e-9, st.ms / 1000.0), st.root_q);
  }
  std::printf("  SUMMARY (%d moves @ %.0fms, B=%d, VC=%d, kfpu=%d, wback=%d, lcb=%d, hetero=%d, cpuct=%.2f, vl=%.2f): avg_ms=%.2f | eval_nps=%.0f | sim_nps=%.0f | warm=%.1f%% | avg_B=%.1f\n",
              n_moves, ms, eng.Params().batch_size, int(eng.Params().use_vc),
              int(eng.Params().use_katago_fpu), int(eng.Params().use_weighted_backup),
              int(eng.Params().use_lcb), int(eng.Params().use_hetero),
              eng.Params().c_puct, eng.Params().vloss,
              tot_ms / std::max(1, n_moves),
              tot_evals / std::max(1e-9, tot_ms / 1000.0),
              tot_sims / std::max(1e-9, tot_ms / 1000.0),
              100.0 * tot_warm / std::max(1, tot_evals),
              double(tot_evals) / std::max(1, tot_batches));
}

}  // namespace

int main(int argc, char** argv) {
  std::string spec = "pdec4:weights/hexode_champion_128k.bin:parent:kp=4:kc=6:ref=8:reuse:batch=128:vl=0.5:cpuct=0.8:pool=98304:fp16pool:asyncpipe:cold_d1:cap:dag:nonncache:vc:hsearch:dfpn_async:kfpu:wback:lcb:hetero:ht=6:dyncpuct";
  double ms = 200.0;
  int sims = 0, cpu = -1, bench_moves = 0;
  std::vector<int> cpus;
  GpuMctsParams base;
  base.c_puct = 0.8f;
  base.fpu_reduction = 0.4f;
  base.reuse_tree = false;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto nx = [&]() {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing arg for %s\n", a.c_str());
        std::exit(2);
      }
      return std::string(argv[++i]);
    };
    if (a == "--engine") spec = nx();
    else if (a == "--ms") ms = std::atof(nx().c_str());
    else if (a == "--sims") sims = std::atoi(nx().c_str());
    else if (a == "--cpuct") base.c_puct = float(std::atof(nx().c_str()));
    else if (a == "--fpu") base.fpu_reduction = float(std::atof(nx().c_str()));
    else if (a == "--refresh") base.warm_refresh = std::atoi(nx().c_str());
    else if (a == "--cold-d1") base.cold_depth1 = (std::atoi(nx().c_str()) != 0);
    else if (a == "--reuse") base.reuse_tree = true;
    else if (a == "--vc") base.use_vc = (std::atoi(nx().c_str()) != 0);
    else if (a == "--capture-prune") base.use_capture_prune = (std::atoi(nx().c_str()) != 0);
    else if (a == "--dag") base.use_dag = (std::atoi(nx().c_str()) != 0);
    else if (a == "--nn-cache") base.use_nn_cache = (std::atoi(nx().c_str()) != 0);
    else if (a == "--dyn-cpuct") base.use_dyn_cpuct = (std::atoi(nx().c_str()) != 0);
    else if (a == "--katago-fpu") base.use_katago_fpu = (std::atoi(nx().c_str()) != 0);
    else if (a == "--weighted-backup") base.use_weighted_backup = (std::atoi(nx().c_str()) != 0);
    else if (a == "--lcb") base.use_lcb = (std::atoi(nx().c_str()) != 0);
    else if (a == "--hsearch") base.use_hsearch = (std::atoi(nx().c_str()) != 0);
    else if (a == "--hsearch-min-visits") base.hsearch_min_visits = std::atoi(nx().c_str());
    else if (a == "--dfpn") base.use_dfpn = (std::atoi(nx().c_str()) != 0);
    else if (a == "--dfpn-async") { base.use_dfpn = true; base.dfpn_async = (std::atoi(nx().c_str()) != 0); }
    else if (a == "--hetero") base.use_hetero = (std::atoi(nx().c_str()) != 0);
    else if (a == "--hetero-threads" || a == "--ht") base.hetero_threads = std::atoi(nx().c_str());
    else if (a == "--dfpn-max-empty") base.dfpn_max_empty = std::atoi(nx().c_str());
    else if (a == "--dfpn-max-ms") base.dfpn_max_ms = float(std::atof(nx().c_str()));
    else if (a == "--tier1") { if (std::atoi(nx().c_str()) != 0) base.EnableTier1(); }
    else if (a == "--tier2") { if (std::atoi(nx().c_str()) != 0) base.EnableTier2(); }
    else if (a == "--full-solver") { if (std::atoi(nx().c_str()) != 0) base.EnableFull(); }
    else if (a == "--batch") base.batch_size = std::atoi(nx().c_str());
    else if (a == "--pool") base.pool_cap = std::atoi(nx().c_str());
    else if (a == "--vloss" || a == "--vl") base.vloss = float(std::atof(nx().c_str()));
    else if (a == "--kfpu-red") base.katago_fpu_reduction = float(std::atof(nx().c_str()));
    else if (a == "--rfpu-red") base.root_fpu_reduction = float(std::atof(nx().c_str()));
    else if (a == "--lcb-stdevs") base.lcb_stdevs = float(std::atof(nx().c_str()));
    else if (a == "--wback-exp") base.value_weight_exp = float(std::atof(nx().c_str()));
    else if (a == "--fp16pool") base.pool_fp16 = (std::atoi(nx().c_str()) != 0);
    else if (a == "--threads") { (void)nx(); }
    else if (a == "--cpu") {
      int cid = -1;
      if (!ParseStrictNonNegInt(nx(), cid) || cid >= CPU_SETSIZE) {
        std::fprintf(stderr, "hexode_gpu: invalid --cpu value (expected 0..%d)\n", CPU_SETSIZE - 1);
        return 2;
      }
      cpu = cid;
    } else if (a == "--cpus") {
      for (auto& t : Split(nx(), ',')) {
        if (t.empty()) continue;
        auto dash = t.find('-');
        if (dash != std::string::npos) {
          int lo = -1, hi = -1;
          if (!ParseStrictNonNegInt(t.substr(0, dash), lo) ||
              !ParseStrictNonNegInt(t.substr(dash + 1), hi) ||
              lo > hi || hi >= CPU_SETSIZE) {
            std::fprintf(stderr, "hexode_gpu: invalid --cpus range '%s' (expected 0..%d)\n", t.c_str(), CPU_SETSIZE - 1);
            return 2;
          }
          for (int c = lo; c <= hi; ++c) cpus.push_back(c);
        } else {
          int cid = -1;
          if (!ParseStrictNonNegInt(t, cid) || cid >= CPU_SETSIZE) {
            std::fprintf(stderr, "hexode_gpu: invalid --cpus id '%s' (expected 0..%d)\n", t.c_str(), CPU_SETSIZE - 1);
            return 2;
          }
          cpus.push_back(cid);
        }
      }
    } else if (a == "--bench-mcts") bench_moves = std::atoi(nx().c_str());
    else if (a == "--help" || a == "-h") {
      std::printf(
          "HexODE GPU MCTS GTP Engine (sm_89 Inline-PTX Tensor Cores + Exact Hex Solvers)\n"
          "Usage: hexode_gpu [--engine SPEC] [--ms 200] [--sims 0] [--bench-mcts N]\n"
          "                  [--hetero 0|1] [--ht 6] [--dyn-cpuct 0|1] [--batch 128] [--cpus 0-15]\n");
      return 0;
    } else {
      std::fprintf(stderr, "hexode_gpu: unknown arg %s\n", a.c_str());
      return 2;
    }
  }
  if (cpu >= 0 && cpus.empty()) cpus.push_back(cpu);
  if (!cpus.empty()) {
    cpu_set_t cs;
    CPU_ZERO(&cs);
    for (int c : cpus) {
      if (c >= 0 && c < CPU_SETSIZE) CPU_SET(c, &cs);
    }
    pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
  }

  auto eng = BuildGpuEngine(spec, base);
  if (bench_moves > 0) {
    RunSelfBench(*eng, ms, bench_moves);
    return 0;
  }

  HexBoard board;
  board.Reset();
  std::vector<HexBoard> hist;
  hist.push_back(board);
  GpuSearchStats last_st{};

  std::string line;
  while (std::getline(std::cin, line)) {
    auto hash = line.find('#');
    if (hash != std::string::npos) line = line.substr(0, hash);
    std::istringstream iss(line);
    std::vector<std::string> tok;
    std::string w;
    while (iss >> w) tok.push_back(w);
    if (tok.empty()) continue;

    std::string id;
    size_t idx = 0;
    if (!tok[0].empty() && std::isdigit(static_cast<unsigned char>(tok[0][0]))) {
      id = tok[0];
      idx = 1;
    }
    if (idx >= tok.size()) continue;
    std::string cmd = ToLower(tok[idx]);

    auto reply = [&](bool ok, const std::string& body) {
      std::cout << (ok ? "=" : "?") << id << (body.empty() ? "" : (" " + body)) << "\n\n" << std::flush;
    };

    if (cmd == "protocol_version") {
      reply(true, "2");
    } else if (cmd == "name") {
      reply(true, eng->Name());
    } else if (cmd == "version") {
      reply(true, "1.0-gpu");
    } else if (cmd == "list_commands") {
      reply(true, "protocol_version\nname\nversion\nlist_commands\nboardsize\nclear_board\nplay\ngenmove\nstats\nquit");
    } else if (cmd == "boardsize") {
      int sz = 11;
      if (idx + 1 < tok.size() && (!ParseStrictNonNegInt(tok[idx + 1], sz) || sz != 11)) {
        reply(false, "only boardsize 11 supported");
        continue;
      }
      board.Reset();
      hist.clear();
      hist.push_back(board);
      eng->NewGame();
      reply(true, "");
    } else if (cmd == "clear_board") {
      board.Reset();
      hist.clear();
      hist.push_back(board);
      eng->NewGame();
      reply(true, "");
    } else if (cmd == "play") {
      if (idx + 2 >= tok.size()) {
        reply(false, "syntax: play color coord");
        continue;
      }
      std::string col = ToLower(tok[idx + 1]);
      std::string mv = ToLower(tok[idx + 2]);
      if (mv == "swap" || mv == "swap-pieces") {
        reply(false, "swap not enabled");
        continue;
      }
      uint8_t side = ParseGtpColor(col);
      int sq = GtpToSq(mv);
      if (side == 0 || sq < 0) {
        reply(false, "invalid move");
        continue;
      }
      const uint8_t prev_to_move = board.to_move;
      board.to_move = side;
      if (!board.Play(sq)) {
        board.to_move = prev_to_move;
        reply(false, "illegal move");
        continue;
      }
      hist.push_back(board);
      reply(true, "");
    } else if (cmd == "genmove") {
      if (idx + 1 >= tok.size()) {
        reply(false, "syntax: genmove color");
        continue;
      }
      std::string col = ToLower(tok[idx + 1]);
      uint8_t side = ParseGtpColor(col);
      if (side == 0) {
        reply(false, "invalid color");
        continue;
      }
      if (board.winner != 0) {
        reply(true, "resign");
        continue;
      }
      board.to_move = side;
      const HexBoard* prev = hist.size() >= 2 ? &hist[hist.size() - 2] : nullptr;
      GpuSearchStats st;
      int mv = eng->Search(board, prev, ms, st, sims);
      last_st = st;
      if (!board.Play(mv)) {
        reply(false, "engine produced illegal move");
        continue;
      }
      hist.push_back(board);
      reply(true, SqToGtp(mv));
    } else if (cmd == "stats") {
      char buf[256];
      double nps = last_st.evals / std::max(1e-9, last_st.ms / 1000.0);
      std::snprintf(buf, sizeof(buf),
                    "evals=%d warm=%d cold=%d sims=%d vc=%d dag=%d nnc=%d hs=%d hmp=%d dfpn=%d htp=%d hpr=%d ms=%.2f nps=%.0f q=%.3f",
                    last_st.evals, last_st.warm_evals, last_st.cold_evals, last_st.sims, last_st.vc_proofs,
                    last_st.dag_hits, last_st.nn_cache_hits, last_st.hs_proofs, last_st.hs_must,
                    last_st.dfpn_solved, last_st.hetero_proofs, last_st.hetero_prunes, last_st.ms, nps, last_st.root_q);
      reply(true, buf);
    } else if (cmd == "quit") {
      reply(true, "");
      break;
    } else {
      reply(false, "unknown command");
    }
  }
  return 0;
}
