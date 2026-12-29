// =============================================================================
// test_hardening_cpu.cpp -- Pure-CPU Regression Suite for Audit Hardening Fixes
//
// Exercises malformed binary checkpoints/datasets, integer overflows, NF4 edge
// cases, JSON key-order resilience, non-finite policy targets, Bit128 shift
// bounds, GpuMctsEngine vloss==0 NaN prevention, and SharedGpuBroker shutdown
// & bounds safety. Zero GPU required.
// =============================================================================
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "gpu_mcts.h"
#include "hex_hsearch.h"
#include "pdec_v4_loader.h"
#include "s6_dataset.h"
#include "s7_param_spec.h"
#include "s7_selfplay_common.h"
#include "s8_spec.h"

namespace {

int g_fails = 0;

void Check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "  [FAIL] %s\n", msg);
    ++g_fails;
  }
}

std::string TempPath(const char* name) {
  return std::string("build/") + name;
}

void WriteBytes(const std::string& path, const std::vector<uint8_t>& bytes) {
  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot write " + path);
  f.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
}

void AppendU32(std::vector<uint8_t>& out, uint32_t v) {
  uint8_t b[4];
  std::memcpy(b, &v, 4);
  out.insert(out.end(), b, b + 4);
}

void AppendI32(std::vector<uint8_t>& out, int32_t v) {
  uint8_t b[4];
  std::memcpy(b, &v, 4);
  out.insert(out.end(), b, b + 4);
}

// Minimal CPU mock IGpuBatchEvaluator for GpuMctsEngine & SharedGpuBroker tests.
class MockBatchEval final : public pdec4gpu::IGpuBatchEvaluator {
 public:
  explicit MockBatchEval(int max_batch = 64) : max_batch_(max_batch) {
    meta_.n_bytes_file = 129386;
    meta_.n_params = 175841;
    meta_.K_pde = 24;
    meta_.K_cat = 8;
    meta_.Kw_pde = 4;
    meta_.Kw_cat = 2;
    meta_.state_channels = 260;
    for (int s = 0; s < 2; ++s) {
      ct_[s].resize(size_t(max_batch_) * 121, 2u);
      tk_[s].resize(size_t(max_batch_));
      lg_[s].resize(size_t(max_batch_) * 121, 0.0f);
      val_[s].resize(size_t(max_batch_), 0.0f);
    }
  }
  const pdec4gpu::ModelMeta& Meta() const override { return meta_; }
  int StateFloats(int S = 11) const override { return 260 * S * S; }
  void AllocStatePool(int max_states, bool = false) override { pool_cap_ = max_states; }
  void DownloadPoolState(int sid, float* out) override {
    if (sid < 0 || sid >= pool_cap_) throw std::runtime_error("mock oob download");
    std::memset(out, 0, size_t(StateFloats()) * sizeof(float));
  }
  void UploadPoolState(int sid, const float*) override {
    if (sid < 0 || sid >= pool_cap_) throw std::runtime_error("mock oob upload");
  }
  uint8_t* GetSlotCtBuf(int slot) override { return ct_[slot & 1].data(); }
  pdec4gpu::BatchTask* GetSlotTaskBuf(int slot) override { return tk_[slot & 1].data(); }
  const float* GetSlotLogitsBuf(int slot) const override { return lg_[slot & 1].data(); }
  const float* GetSlotValuesBuf(int slot) const override { return val_[slot & 1].data(); }
  void SubmitTreeBatchAsync(int slot, int B, bool softmax_out = true) override {
    const int s = slot & 1;
    if (B <= 0 || B > max_batch_) throw std::runtime_error("mock invalid B");
    for (int i = 0; i < B; ++i) {
      int n_emp = 0;
      for (int sq = 0; sq < 121; ++sq) {
        if (ct_[s][size_t(i) * 121 + sq] == 2u) ++n_emp;
      }
      const float uni = (n_emp > 0) ? (1.0f / float(n_emp)) : 0.0f;
      for (int sq = 0; sq < 121; ++sq) {
        const bool emp = (ct_[s][size_t(i) * 121 + sq] == 2u);
        lg_[s][size_t(i) * 121 + sq] = softmax_out ? (emp ? uni : 0.0f) : (emp ? 0.0f : -1e9f);
      }
      val_[s][size_t(i)] = 0.05f;
    }
  }
  void WaitTreeBatch(int) override {}

 private:
  int max_batch_ = 64;
  int pool_cap_ = 1024;
  pdec4gpu::ModelMeta meta_{};
  std::vector<uint8_t> ct_[2];
  std::vector<pdec4gpu::BatchTask> tk_[2];
  std::vector<float> lg_[2];
  std::vector<float> val_[2];
};

void TestHugeNcfgOomRejection() {
  const std::string p = TempPath("test_bad_ncfg.bin");
  std::vector<uint8_t> buf = {'P', 'D', 'E', 'C', '1', 0, 0, 0};
  AppendU32(buf, 4u);           // ver = 4
  AppendU32(buf, 0xFFFFFFFFu);  // huge ncfg -> must reject without OOM
  WriteBytes(p, buf);

  Check(!s8train::IsStrip8SpinorFlowBin(p.c_str()), "IsStrip8SpinorFlowBin must return false on huge ncfg");

  bool threw_s7 = false;
  try {
    std::vector<float> params;
    s7train::LoadPdecS7RawParams(p.c_str(), params);
  } catch (const std::runtime_error&) {
    threw_s7 = true;
  }
  Check(threw_s7, "LoadPdecS7RawParams must reject huge ncfg");

  bool threw_s8 = false;
  try {
    std::vector<float> params;
    s8train::LoadPdecS8RawParams(p.c_str(), params);
  } catch (const std::runtime_error&) {
    threw_s8 = true;
  }
  Check(threw_s8, "LoadPdecS8RawParams must reject huge ncfg");

  bool threw_v4 = false;
  try {
    pdec3::Model mdl;
    pdec4load::V4Meta meta;
    pdec4load::LoadPdecV4(p, mdl, meta);
  } catch (const std::runtime_error&) {
    threw_v4 = true;
  }
  Check(threw_v4, "LoadPdecV4 must reject huge ncfg");
  std::remove(p.c_str());
}

void TestS7RowsColsOverflowAndBadNf4() {
  // Craft a valid S7 header followed by tensor 0 with 32-bit overflow rows*cols == sp0.numel
  const std::string p = TempPath("test_s7_overflow.bin");
  const auto& sp0 = s7train::S7Param(static_cast<s7train::ParamId>(0));
  std::vector<uint8_t> buf = {'P', 'D', 'E', 'C', '1', 0, 0, 0};
  AppendU32(buf, 4u);
  AppendU32(buf, uint32_t(s7train::kS7HeaderNcfg));
  const int32_t iv[s7train::kS7HeaderNcfg] = {
      s7train::kS7Hs, s7train::kS7Kpde, s7train::kS7Kwpde, s7train::kS7Mon,
      s7train::kS7Deh, s7train::kS7Doh, s7train::kS7Me, s7train::kS7Mo, s7train::kS7Moo, 0, s7train::kS7SeR,
      s7train::kS7Kcat, s7train::kS7Kwcat, s7train::kS7Hp, s7train::kS7Dh, s7train::kS7Dve, s7train::kS7Dvo,
      s7train::kS7Pr, 1, 1, 1, 2, 0, 0, 40961, 1, 4, 2, 4, 2, 4, 2, 2, 4, 0, 1, 1, s7train::P_COUNT,
      1, 1, 1, 1, s7train::kS7SePmR, 1, 1, 0, s7train::kS7HeaderFlags, 0, 32, 1,
      s7train::kS7NumStages, s7train::kS7K2a, s7train::kS7K2b, s7train::kS7Kw2a, s7train::kS7Kw2b};
  for (int32_t v : iv) AppendI32(buf, v);
  for (int i = 0; i < 8; ++i) AppendU32(buf, 0u);  // fc[8]

  // 2 * (2^31 + sp0.numel / 2) wraps mod 2^32 to sp0.numel (when sp0.numel is even)
  const uint32_t rows = 2u;
  const uint32_t cols = 0x80000000u + uint32_t(sp0.numel / 2);
  AppendU32(buf, 1u);    // kind == 1
  AppendU32(buf, rows);
  AppendU32(buf, cols);
  buf.resize(buf.size() + 4 + size_t(sp0.numel), 0u);
  WriteBytes(p, buf);

  bool threw = false;
  try {
    std::vector<float> params;
    s7train::LoadPdecS7RawParams(p.c_str(), params);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  Check(threw, "LoadPdecS7RawParams must reject 32-bit rows*cols overflow");
  std::remove(p.c_str());

  // Also test CompareS7Nf4Bins on truncated files of identical size
  const std::string pa = TempPath("test_cmp_a.bin");
  WriteBytes(pa, buf);
  bool cmp_threw = false;
  try {
    (void)s7rl::CompareS7Nf4Bins(pa, pa);
  } catch (const std::runtime_error&) {
    cmp_threw = true;
  }
  Check(cmp_threw, "CompareS7Nf4Bins must reject truncated/corrupted payload");
  std::remove(pa.c_str());
}

void TestS6DatasetMalformedHeader() {
  const std::string p = TempPath("test_bad_s6dt.s6dt");
  S6DatasetHeader hdr{};
  hdr.magic = S6DT_MAGIC;
  hdr.version = 1;
  hdr.R = 11;
  hdr.C = 11;
  hdr.N = 121;
  hdr.ns = 0xFFFFFFFFu;  // huge sample count on 64-byte file -> must not OOM!
  std::vector<uint8_t> buf(sizeof(hdr));
  std::memcpy(buf.data(), &hdr, sizeof(hdr));
  WriteBytes(p, buf);

  S6DatasetHost ds;
  Check(!ds.load(p.c_str()), "S6DatasetHost::load must reject ns exceeding file size");
  Check(ds.ct.empty() && ds.hdr.ns == 0, "S6DatasetHost::load must clear state on failure");

  // Bad R*C != N
  hdr.ns = 0;
  hdr.R = 11;
  hdr.C = 11;
  hdr.N = 81;
  std::memcpy(buf.data(), &hdr, sizeof(hdr));
  WriteBytes(p, buf);
  Check(!ds.load(p.c_str()), "S6DatasetHost::load must reject R*C != N");
  std::remove(p.c_str());
}

void TestFair50ReversedKeyOrderAndParseGtp() {
  Check(s7rl::ParseGtpSquare("a1") == 0, "ParseGtpSquare valid a1");
  Check(s7rl::ParseGtpSquare("k11") == 120, "ParseGtpSquare valid k11");
  Check(s7rl::ParseGtpSquare("a1foo") == -1, "ParseGtpSquare rejects trailing garbage");
  Check(s7rl::ParseGtpSquare("a+1") == -1, "ParseGtpSquare rejects sign");
  Check(s7rl::ParseGtpSquare("a 5") == -1, "ParseGtpSquare rejects space");
  Check(s7rl::ParseGtpSquare("a12") == -1, "ParseGtpSquare rejects row 12");
  Check(s7rl::ParseGtpSquare("l1") == -1, "ParseGtpSquare rejects col l");

  const std::string p = TempPath("test_fair50_rev.json");
  {
    std::ofstream f(p);
    f << "[{\"open_w\":\"g5\",\"open_b\":\"f6\"},{\"open_w\":\"c4\",\"open_b\":\"k11\"}]\n";
  }
  s7rl::Fair50BanSet ban;
  Check(ban.LoadJson(p), "Fair50BanSet::LoadJson must parse reversed open_w/open_b key order");
  Check(ban.raw_pairs.size() == 2, "Fair50BanSet::LoadJson must load both pairs");
  Check(ban.IsBanned(s7rl::ParseGtpSquare("f6"), s7rl::ParseGtpSquare("g5")), "pair 0 banned");
  Check(ban.IsBanned(s7rl::ParseGtpSquare("k11"), s7rl::ParseGtpSquare("c4")), "pair 1 banned");
  std::remove(p.c_str());
}

void TestWriteS6DatasetEdgeCases() {
  const std::string p = TempPath("test_edge_sp.s6dt");
  std::vector<s7rl::SelfPlayRecord> recs(2);
  // Record 0: full board (0 empty cells)
  std::memset(recs[0].ct, 0, sizeof(recs[0].ct));
  std::memset(recs[0].pol, 0, sizeof(recs[0].pol));
  // Record 1: +Inf and NaN policy entries on empty board
  std::memset(recs[1].ct, 2, sizeof(recs[1].ct));
  std::memset(recs[1].pol, 0, sizeof(recs[1].pol));
  recs[1].pol[10] = std::numeric_limits<float>::infinity();
  recs[1].pol[11] = std::numeric_limits<float>::quiet_NaN();
  recs[1].pol[20] = 0.5f;

  s7rl::WriteS6Dataset(p, recs);
  S6DatasetHost ds;
  Check(ds.load(p.c_str()), "WriteS6Dataset edge-case file must reload cleanly");
  Check(ds.hdr.ns == 2, "reloaded ns == 2");
  Check(ds.pol_f16[0] == 0u && ds.best_mask[0] == 0u, "full board must not assign prob to occupied sq 0");
  Check(ds.best_idx[1] == 20u, "non-finite pol entries must be ignored in favor of finite sq 20");
  std::remove(p.c_str());
}

void TestBit128Bounds() {
  hexm::Bit128 b = hexm::Bit128::Single(-1);
  Check(b.Empty(), "Bit128::Single(-1) must be empty");
  b = hexm::Bit128::Single(128);
  Check(b.Empty(), "Bit128::Single(128) must be empty");
  b.Set(-5);
  b.Set(200);
  Check(b.Empty(), "Bit128::Set out-of-range must be no-op");
  Check(!b.Test(-1) && !b.Test(128), "Bit128::Test out-of-range must be false");
  b.Set(63);
  b.Set(120);
  Check(b.Test(63) && b.Test(120) && b.Count() == 2, "Bit128 valid bits preserved");
  b.Clear(-1);
  b.Clear(128);
  Check(b.Count() == 2, "Bit128::Clear out-of-range must be no-op");
}

void TestGpuMctsZeroVlossNoNan() {
  auto mock = std::make_unique<MockBatchEval>(64);
  pdec4gpu::GpuMctsParams params;
  params.batch_size = 16;
  params.pool_cap = 256;
  params.max_nodes = 1024;
  params.vloss = 0.0f;  // previously caused 0/0 NaN -> false proven loss in SelectEdgeMt
  params.use_dag = false;
  params.use_dyn_cpuct = false;
  params.use_katago_fpu = false;
  params.use_weighted_backup = false;
  params.use_vc = false;

  pdec4gpu::GpuMctsEngine eng(std::move(mock), params, "vloss0_test");
  hexm::HexBoard b;
  b.Reset();
  b.Play(60);
  pdec4gpu::GpuSearchStats st;
  const int mv = eng.Search(b, nullptr, 50.0, st, 64);
  Check(b.Legal(mv), "GpuMctsEngine with vloss=0 must return legal move");
  std::string err;
  Check(eng.VerifyPostSearchInvariants(&err), "GpuMctsEngine with vloss=0 post-search invariants");
}

void TestSharedGpuBrokerShutdownAndBounds() {
  MockBatchEval mock(32);
  mock.AllocStatePool(64, false);
  s7rl::SharedGpuBroker broker(mock, 32, 16, 1, 50);

  // Oversized client batch must throw in BrokerClientView ctor
  bool bad_batch_threw = false;
  try {
    s7rl::BrokerClientView bad_cli(broker, 0, 32, 64);
  } catch (const std::runtime_error&) {
    bad_batch_threw = true;
  }
  Check(bad_batch_threw, "BrokerClientView must reject max_local_batch > max_gpu_batch");

  // OOB sid in Download/Upload must throw
  s7rl::BrokerClientView cli(broker, 0, 16, 8);
  std::vector<float> tmp(size_t(mock.StateFloats()), 0.0f);
  bool oob_sid_threw = false;
  try {
    cli.DownloadPoolState(16, tmp.data());
  } catch (const std::runtime_error&) {
    oob_sid_threw = true;
  }
  Check(oob_sid_threw, "BrokerClientView must reject sid >= pool_cap");

  // Enqueue after Shutdown must throw immediately (no deadlock!)
  broker.Shutdown();
  bool post_shutdown_threw = false;
  try {
    cli.SubmitTreeBatchAsync(0, 1, true);
  } catch (const std::runtime_error&) {
    post_shutdown_threw = true;
  }
  Check(post_shutdown_threw, "SharedGpuBroker::Enqueue after Shutdown must throw instead of hanging");
}

}  // namespace

int main() {
  TestHugeNcfgOomRejection();
  TestS7RowsColsOverflowAndBadNf4();
  TestS6DatasetMalformedHeader();
  TestFair50ReversedKeyOrderAndParseGtp();
  TestWriteS6DatasetEdgeCases();
  TestBit128Bounds();
  TestGpuMctsZeroVlossNoNan();
  TestSharedGpuBrokerShutdownAndBounds();

  if (g_fails == 0) {
    std::printf("[test_hardening_cpu] ALL 8 HARDENING REGRESSION SUITES PASSED (0 FAILURES)!\n");
    return 0;
  }
  std::fprintf(stderr, "[test_hardening_cpu] FAILED (%d failure(s))\n", g_fails);
  return 1;
}
