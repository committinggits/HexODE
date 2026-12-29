#pragma once
// =============================================================================
// s7_selfplay_common.h -- Pure C++17 Self-Play Infrastructure (ZERO PyTorch,
//                         ZERO CUDA dependency — 100% CPU unit-testable!)
//
// Provides:
//   - Exact 4-fold C_2 x sigma canonical board key & zero-leakage blocklist
//   - Exact fair50_openings.json parser & C_2-invariant 2-ply opening ban filter
//   - Randomized diverse 2-ply opening generator (strictly excluding fair50)
//   - Scale-consistent Anti-Mirage value target calculator (exact T=3.50 match
//     with v5_train.s6dt + 1.0*z_outcome on exact VC/H-Search/df-pn proofs)
//   - Bit-exact S6DT v1 binary writer compatible with S6DatasetHost & train_s7_cuda
//   - Exact PDEC1 v4 NF4 nibble-flip diagnostic comparator across all 38 NF4 tensors
//   - High-throughput SharedGpuBroker + BrokerClientView (IGpuBatchEvaluator)
//     multiplexing G concurrent GpuMctsEngine threads onto shared B=256..512
//     double-buffered GPU batches with partitioned state pools.
// =============================================================================
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pdec_v4_fused.cuh"
#include "s6_dataset.h"
#include "s7_param_spec.h"

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wsign-compare"
#include "hex_core.h"
#pragma GCC diagnostic pop

namespace s7rl {

constexpr int kS = 11;
constexpr int kN = 121;
constexpr double kDefaultMarginScale = 1.9577907357349125;
constexpr float kV5ValueTemp = 3.50f;
constexpr float kV5MaxTempered = 0.88850427f;  // tanh(atanh(0.9999) / 3.50)

// =============================================================================
// 1. Exact 4-Fold C_2 x sigma Canonical Key (matches pack_s8_dataset.py 100%)
// =============================================================================
struct BoardKeyC2S {
  std::array<uint8_t, 2 * kN> bytes{};
  uint64_t hash = 0;

  bool operator==(const BoardKeyC2S& o) const {
    return hash == o.hash && bytes == o.bytes;
  }
};

struct BoardKeyC2SHash {
  size_t operator()(const BoardKeyC2S& k) const noexcept { return static_cast<size_t>(k.hash); }
};

inline uint64_t Fnv1aBytes(const uint8_t* p, size_t n) {
  uint64_t h = 14695981039346656037ULL;
  for (size_t i = 0; i < n; ++i) {
    h ^= uint64_t(p[i]);
    h *= 1099511628211ULL;
  }
  return h;
}

// Compute exact lex-min over {id, C_2, sigma, C_2*sigma} on STM-canonical ct[121] (0=my, 1=opp, 2=emp).
inline BoardKeyC2S MakeC2SigmaKey(const uint8_t ct[kN]) {
  std::array<uint8_t, 2 * kN> p[4];
  for (int i = 0; i < kN; ++i) {
    const uint8_t m = (ct[i] == 0) ? 1u : 0u;
    const uint8_t o = (ct[i] == 1) ? 1u : 0u;
    // p0: id
    p[0][i] = m;
    p[0][kN + i] = o;
    // p1: C_2 (reverse)
    const int rev = (kN - 1) - i;
    p[1][rev] = m;
    p[1][kN + rev] = o;
    // p2: sigma (transpose + swap 0<->1)
    const int tr = (i % kS) * kS + (i / kS);
    p[2][tr] = o;
    p[2][kN + tr] = m;
    // p3: C_2 * sigma
    const int tr_rev = (kN - 1) - tr;
    p[3][tr_rev] = o;
    p[3][kN + tr_rev] = m;
  }
  int best = 0;
  for (int k = 1; k < 4; ++k) {
    if (std::memcmp(p[k].data(), p[best].data(), 2 * kN) < 0) best = k;
  }
  BoardKeyC2S out;
  out.bytes = p[best];
  out.hash = Fnv1aBytes(out.bytes.data(), out.bytes.size());
  return out;
}

using C2SKeySet = std::unordered_set<BoardKeyC2S, BoardKeyC2SHash>;

inline int ParseGtpSquare(const std::string& tok) {
  if (tok.size() < 2 || tok.size() > 3) return -1;
  char ch = tok[0];
  if (ch >= 'A' && ch <= 'Z') ch = char(ch - 'A' + 'a');
  if (ch < 'a' || ch > 'k') return -1;
  int row_num = 0;
  for (size_t i = 1; i < tok.size(); ++i) {
    const unsigned char d = static_cast<unsigned char>(tok[i]);
    if (d < '0' || d > '9') return -1;
    row_num = row_num * 10 + int(d - '0');
  }
  const int c = ch - 'a';
  const int r = row_num - 1;
  if (r < 0 || r >= kS) return -1;
  return r * kS + c;
}

inline std::string SquareToGtp(int sq) {
  char buf[16];
  std::snprintf(buf, sizeof(buf), "%c%d", 'a' + (sq % kS), (sq / kS) + 1);
  return std::string(buf);
}

// =============================================================================
// 2. Fair50 Opening Ban Set & 4-Fold Blocklist Loader
// =============================================================================
struct Fair50BanSet {
  std::unordered_set<uint32_t> banned_pairs;  // (open_b << 8) | open_w, including C_2 dual!
  std::vector<std::pair<int, int>> raw_pairs;

  static inline uint32_t PackPair(int m1, int m2) {
    return (uint32_t(m1 & 0xFF) << 8) | uint32_t(m2 & 0xFF);
  }

  void AddPair(int m1, int m2) {
    raw_pairs.emplace_back(m1, m2);
    banned_pairs.insert(PackPair(m1, m2));
    banned_pairs.insert(PackPair((kN - 1) - m1, (kN - 1) - m2));
  }

  bool IsBanned(int m1, int m2) const {
    return banned_pairs.find(PackPair(m1, m2)) != banned_pairs.end();
  }

  bool LoadJson(const std::string& path, C2SKeySet* also_add_to_blocklist = nullptr) {
    std::ifstream f(path);
    if (!f) return false;
    std::string txt((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    auto find_str_in_obj = [](const std::string& obj, const std::string& key) -> std::string {
      const size_t k = obj.find(key);
      if (k == std::string::npos) return "";
      const size_t col = obj.find(':', k + key.size());
      if (col == std::string::npos) return "";
      const size_t q1 = obj.find('"', col + 1);
      if (q1 == std::string::npos) return "";
      const size_t q2 = obj.find('"', q1 + 1);
      if (q2 == std::string::npos) return "";
      return obj.substr(q1 + 1, q2 - q1 - 1);
    };
    size_t pos = 0;
    while (pos < txt.size()) {
      const size_t ob = txt.find('{', pos);
      if (ob == std::string::npos) break;
      const size_t cb = txt.find('}', ob + 1);
      if (cb == std::string::npos) break;
      pos = cb + 1;
      const std::string obj = txt.substr(ob, cb - ob + 1);
      const std::string sb = find_str_in_obj(obj, "\"open_b\"");
      const std::string sw = find_str_in_obj(obj, "\"open_w\"");
      if (sb.empty() || sw.empty()) continue;
      const int m1 = ParseGtpSquare(sb);
      const int m2 = ParseGtpSquare(sw);
      if (m1 >= 0 && m2 >= 0 && m1 != m2) {
        AddPair(m1, m2);
        if (also_add_to_blocklist) {
          hexm::HexBoard b;
          b.Reset();
          b.Play(m1);
          b.Play(m2);
          uint8_t ct[kN];
          b.Canon(ct);
          also_add_to_blocklist->insert(MakeC2SigmaKey(ct));
        }
      }
    }
    return !raw_pairs.empty();
  }
};

inline size_t LoadS6dtIntoBlocklist(const std::string& path, C2SKeySet& blocklist) {
  S6DatasetHost ds;
  if (!ds.load(path.c_str())) {
    throw std::runtime_error("LoadS6dtIntoBlocklist: cannot load " + path);
  }
  if (ds.hdr.N != kN) return 0;
  const size_t before = blocklist.size();
  for (uint32_t i = 0; i < ds.hdr.ns; ++i) {
    blocklist.insert(MakeC2SigmaKey(ds.ct.data() + size_t(i) * kN));
  }
  return blocklist.size() - before;
}

// Randomized 2-ply Hex 11x11 opening sampler strictly excluding all 32 fair50 pairs (+ C_2 duals).
// Mixes 50% balanced outer/offset openings (fair50-like regime), 35% interior openings, and 15%
// full-board random openings for broad tactical coverage without ever overlapping fair50!
inline std::pair<int, int> SampleSelfPlayOpening(std::mt19937_64& rng,
                                                 const Fair50BanSet& ban,
                                                 const C2SKeySet* blocklist = nullptr) {
  std::uniform_int_distribution<int> d_all(0, kN - 1);
  std::uniform_int_distribution<int> d_mode(0, 99);
  for (int tries = 0; tries < 2048; ++tries) {
    const int mode = d_mode(rng);
    int m1 = 0, m2 = 0;
    if (mode < 50) {
      // Balanced outer-ring Black + interior White (mirrors fair50 strategic distribution!)
      int r1 = 0, c1 = 0;
      do {
        m1 = d_all(rng);
        r1 = m1 / kS;
        c1 = m1 % kS;
      } while (!(r1 <= 1 || r1 >= kS - 2 || c1 <= 1 || c1 >= kS - 2));
      int r2 = 2 + int(rng() % 7);
      int c2 = 2 + int(rng() % 7);
      m2 = r2 * kS + c2;
    } else if (mode < 85) {
      // Interior tactical openings (cols c..i, rows 3..9)
      int r1 = 2 + int(rng() % 7), c1 = 2 + int(rng() % 7);
      int r2 = 2 + int(rng() % 7), c2 = 2 + int(rng() % 7);
      m1 = r1 * kS + c1;
      m2 = r2 * kS + c2;
    } else {
      // Full-board uniform 2-ply
      m1 = d_all(rng);
      m2 = d_all(rng);
    }
    if (m1 == m2) continue;
    if (ban.IsBanned(m1, m2)) continue;
    if (blocklist) {
      hexm::HexBoard b;
      b.Reset();
      b.Play(m1);
      b.Play(m2);
      uint8_t ct[kN];
      b.Canon(ct);
      if (blocklist->find(MakeC2SigmaKey(ct)) != blocklist->end()) continue;
    }
    return {m1, m2};
  }
  throw std::runtime_error("SampleSelfPlayOpening: failed to sample non-banned opening");
}

// =============================================================================
// 3. Anti-Mirage Value Target (100% T=3.50 Scale-Consistent with v5_train.s6dt!)
// =============================================================================
inline void ComputeAntiMirageTarget(float z_outcome, float q_mcts, bool exact_proved,
                                    double margin_scale,
                                    float& out_value, float& out_vraw, float& out_marnorm) {
  float vr = 0.0f;
  if (exact_proved) {
    vr = (z_outcome >= 0.0f) ? 0.9999f : -0.9999f;
  } else {
    // Map S7's T=3.50-tempered q_mcts back to signed winrate [-0.9999, +0.9999],
    // blend 0.5 * z_outcome + 0.5 * v_raw_q, then re-temper identically to v5_train!
    const float qc = std::clamp(q_mcts, -kV5MaxTempered, kV5MaxTempered);
    const float vr_q = std::tanh(kV5ValueTemp * std::atanh(qc));
    vr = std::clamp(0.5f * z_outcome + 0.5f * vr_q, -0.9999f, 0.9999f);
  }
  out_vraw = vr;
  out_value = std::tanh(std::atanh(vr) / kV5ValueTemp);
  out_marnorm = std::clamp(float(double(vr) / std::max(1e-6, margin_scale)), -0.98f, 0.98f);
}

// =============================================================================
// 4. Bit-Exact S6DT v1 Sample Struct & Binary Writer
// =============================================================================
struct SelfPlayRecord {
  uint8_t ct[kN]{};
  float pol[kN]{};
  float value = 0.0f;
  float v_raw = 0.0f;
  float mar_norm = 0.0f;
  float sw = 1.0f;
  uint32_t game_id = 0;
  uint8_t ply = 0;
  uint8_t exact_proved = 0;
};

inline void WriteS6Dataset(const std::string& path,
                           const std::vector<SelfPlayRecord>& recs,
                           double margin_scale = kDefaultMarginScale) {
  const size_t ns = recs.size();
  S6DatasetHeader hdr{};
  hdr.magic = S6DT_MAGIC;
  hdr.version = 1;
  hdr.R = kS;
  hdr.C = kS;
  hdr.N = kN;
  hdr.ns = uint32_t(ns);
  hdr.flags = 7u;  // bit0=has_pol121 | bit1=has_vraw | bit2=has_sw
  hdr.reserved = 0;
  hdr.margin_scale = margin_scale;
  hdr.margin_scale_f = float(margin_scale);

  std::vector<uint8_t> ct(ns * kN, 2u);
  std::vector<uint16_t> pol_f16(ns * kN, 0u);
  std::vector<float> value(ns, 0.0f);
  std::vector<float> v_raw(ns, 0.0f);
  std::vector<float> mar_norm(ns, 0.0f);
  std::vector<float> sw(ns, 1.0f);
  std::vector<uint8_t> best_idx(ns, 0u);
  std::vector<uint8_t> best_mask(ns * kN, 0u);
  std::vector<uint8_t> top16_act(ns * 16, 255u);
  std::vector<float> top16_p(ns * 16, 0.0f);

  std::array<std::pair<float, int>, kN> ord{};
  for (size_t i = 0; i < ns; ++i) {
    const SelfPlayRecord& r = recs[i];
    std::memcpy(ct.data() + i * kN, r.ct, kN);
    value[i] = r.value;
    v_raw[i] = r.v_raw;
    mar_norm[i] = r.mar_norm;
    sw[i] = r.sw;

    // Normalize policy over legal empty squares strictly
    double psum = 0.0;
    int first_emp = -1;
    for (int sq = 0; sq < kN; ++sq) {
      if (r.ct[sq] == 2u) {
        if (first_emp < 0) first_emp = sq;
        const float raw_p = r.pol[sq];
        const float p = (std::isfinite(raw_p) && raw_p > 0.0f) ? raw_p : 0.0f;
        ord[size_t(sq)] = {p, sq};
        psum += double(p);
      } else {
        ord[size_t(sq)] = {0.0f, sq};
      }
    }
    if (first_emp < 0) {
      // Full board (no empty squares): leave policy/top16 zeroed and best_idx=0
      best_idx[i] = 0u;
      continue;
    }
    if (psum <= 1e-12 || !std::isfinite(psum)) {
      for (int sq = 0; sq < kN; ++sq) ord[size_t(sq)] = {0.0f, sq};
      ord[size_t(first_emp)].first = 1.0f;
      psum = 1.0;
    }
    const double inv = 1.0 / psum;
    for (int sq = 0; sq < kN; ++sq) {
      const float pn = float(double(ord[size_t(sq)].first) * inv);
      ord[size_t(sq)].first = pn;
      pol_f16[i * kN + size_t(sq)] = s7train::F32ToFp16Bits(pn);
    }

    std::sort(ord.begin(), ord.end(), [](const auto& a, const auto& b) {
      if (a.first != b.first) return a.first > b.first;
      return a.second < b.second;
    });
    const float p0 = ord[0].first;
    best_idx[i] = uint8_t(ord[0].second);
    best_mask[i * kN + size_t(ord[0].second)] = 1u;
    for (int k = 1; k < kN; ++k) {
      if (ord[size_t(k)].first >= 0.98f * p0 && ord[size_t(k)].first > 0.0f) {
        best_mask[i * kN + size_t(ord[size_t(k)].second)] = 1u;
      } else {
        break;
      }
    }

    double t16_sum = 0.0;
    int t16_cnt = 0;
    for (int k = 0; k < 16; ++k) {
      if (ord[size_t(k)].first > 1e-12f && r.ct[ord[size_t(k)].second] == 2u) {
        top16_act[i * 16 + size_t(k)] = uint8_t(ord[size_t(k)].second);
        top16_p[i * 16 + size_t(k)] = ord[size_t(k)].first;
        t16_sum += double(ord[size_t(k)].first);
        ++t16_cnt;
      }
    }
    if (t16_cnt > 0 && t16_sum > 1e-12) {
      const double inv16 = 1.0 / t16_sum;
      for (int k = 0; k < t16_cnt; ++k) {
        top16_p[i * 16 + size_t(k)] = float(double(top16_p[i * 16 + size_t(k)]) * inv16);
      }
    }
  }

  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("WriteS6Dataset: cannot open " + path);
  auto wr = [&](const void* p, size_t n) { f.write(reinterpret_cast<const char*>(p), n); };
  wr(&hdr, sizeof(hdr));
  wr(ct.data(), ct.size() * sizeof(uint8_t));
  wr(pol_f16.data(), pol_f16.size() * sizeof(uint16_t));
  wr(value.data(), value.size() * sizeof(float));
  wr(v_raw.data(), v_raw.size() * sizeof(float));
  wr(mar_norm.data(), mar_norm.size() * sizeof(float));
  wr(sw.data(), sw.size() * sizeof(float));
  wr(best_idx.data(), best_idx.size() * sizeof(uint8_t));
  wr(best_mask.data(), best_mask.size() * sizeof(uint8_t));
  wr(top16_act.data(), top16_act.size() * sizeof(uint8_t));
  wr(top16_p.data(), top16_p.size() * sizeof(float));
  if (!f.good()) throw std::runtime_error("WriteS6Dataset: write error on " + path);
}

// =============================================================================
// 5. Exact PDEC1 v4 S7 NF4 Nibble-Flip Comparator (for LR Calibration)
// =============================================================================
struct Nf4DiffStats {
  int total_nibbles = 0;
  int flipped_nibbles = 0;
  int s2a_total = 0;
  int s2a_flipped = 0;
  int s2b_total = 0;
  int s2b_flipped = 0;
  double flip_pct = 0.0;
  double s2a_flip_pct = 0.0;
  double s2b_flip_pct = 0.0;
  double scale_rel_rms = 0.0;
};

inline Nf4DiffStats CompareS7Nf4Bins(const std::string& ref_path, const std::string& cand_path) {
  auto read_all = [](const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("CompareS7Nf4Bins: cannot open " + p);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  };
  const auto ba = read_all(ref_path);
  const auto bb = read_all(cand_path);
  if (ba.size() != bb.size() || ba.size() < 268) {
    throw std::runtime_error("CompareS7Nf4Bins: file size mismatch or truncated");
  }
  auto parse_hdr = [](const std::vector<uint8_t>& b, size_t& off, int& nf4_g, int& ntens) {
    if (std::memcmp(b.data(), "PDEC1\0\0\0", 8) != 0) throw std::runtime_error("bad magic");
    uint32_t ver = 0, ncfg = 0;
    std::memcpy(&ver, b.data() + 8, 4);
    std::memcpy(&ncfg, b.data() + 12, 4);
    if (ver != 4 || ncfg < 55 || ncfg > 4096u) throw std::runtime_error("requires PDEC1 v4 valid ncfg>=55");
    const size_t hdr_end = 16 + size_t(ncfg) * 4 + 32;
    if (hdr_end > b.size()) throw std::runtime_error("CompareS7Nf4Bins: truncated header");
    int32_t iv37 = 0, iv48 = 0;
    std::memcpy(&iv37, b.data() + 16 + 37 * 4, 4);
    std::memcpy(&iv48, b.data() + 16 + 48 * 4, 4);
    ntens = iv37;
    nf4_g = iv48;
    off = hdr_end;
  };
  size_t off_a = 0, off_b = 0;
  int ga = 0, gb = 0, na = 0, nb = 0;
  parse_hdr(ba, off_a, ga, na);
  parse_hdr(bb, off_b, gb, nb);
  if (na != nb || ga != gb || na != s7train::P_COUNT) {
    throw std::runtime_error("CompareS7Nf4Bins: incompatible S7 NF4 headers");
  }
  auto require_avail = [&](size_t bytes) {
    if (bytes > ba.size() - off_a || bytes > bb.size() - off_b) {
      throw std::runtime_error("CompareS7Nf4Bins: truncated tensor payload");
    }
  };

  Nf4DiffStats st{};
  double sc_num = 0.0, sc_den = 0.0;
  for (int i = 0; i < na; ++i) {
    require_avail(12);
    uint32_t ra[3], rb[3];
    std::memcpy(ra, ba.data() + off_a, 12); off_a += 12;
    std::memcpy(rb, bb.data() + off_b, 12); off_b += 12;
    if (ra[0] != rb[0] || ra[1] != rb[1] || ra[2] != rb[2]) {
      throw std::runtime_error("CompareS7Nf4Bins: tensor kind/shape mismatch at index " + std::to_string(i));
    }
    const uint64_t n64 = uint64_t(ra[1]) * uint64_t(ra[2]);
    if (n64 > uint64_t(ba.size()) * 2u) {
      throw std::runtime_error("CompareS7Nf4Bins: tensor shape exceeds file size");
    }
    const size_t n = static_cast<size_t>(n64);
    if (ra[0] == 0u) {
      require_avail(n * 4);
      off_a += n * 4; off_b += n * 4;
    } else if (ra[0] == 2u) {
      require_avail(n * 2);
      off_a += n * 2; off_b += n * 2;
    } else if (ra[0] == 1u) {
      const size_t sz = size_t(ra[1]) * 2 + n;
      require_avail(sz);
      off_a += sz; off_b += sz;
    } else if (ra[0] == 3u) {
      const uint64_t g64 = (ga > 0) ? uint64_t(ga) : uint64_t(ra[2]);
      if (g64 == 0 || (n64 % g64) != 0 || (n & 1u) != 0) {
        throw std::runtime_error("CompareS7Nf4Bins: invalid NF4 group/shape at index " + std::to_string(i));
      }
      const size_t ng = static_cast<size_t>(n64 / g64);
      const size_t pk_bytes = n / 2;
      require_avail(ng * 2 + pk_bytes);
      for (size_t k = 0; k < ng; ++k) {
        uint16_t h1 = 0, h2 = 0;
        std::memcpy(&h1, ba.data() + off_a + k * 2, 2);
        std::memcpy(&h2, bb.data() + off_b + k * 2, 2);
        const double s1 = double(s7train::Fp16BitsToF32(h1));
        const double s2 = double(s7train::Fp16BitsToF32(h2));
        const double d = s2 - s1;
        sc_num += d * d;
        sc_den += s1 * s1;
      }
      off_a += ng * 2; off_b += ng * 2;
      int flipped = 0;
      for (size_t k = 0; k < pk_bytes; ++k) {
        const uint8_t xr = ba[off_a + k] ^ bb[off_b + k];
        if (xr & 0x0Fu) ++flipped;
        if (xr & 0xF0u) ++flipped;
      }
      off_a += pk_bytes; off_b += pk_bytes;
      st.total_nibbles += int(n);
      st.flipped_nibbles += flipped;
      if (i >= int(s7train::P_s0_cat_eta) && i < int(s7train::P_s1_cat_eta)) {
        st.s2a_total += int(n);
        st.s2a_flipped += flipped;
      } else if (i >= int(s7train::P_s1_cat_eta) && i < int(s7train::P_gf)) {
        st.s2b_total += int(n);
        st.s2b_flipped += flipped;
      }
    } else {
      throw std::runtime_error("CompareS7Nf4Bins: unknown tensor kind");
    }
  }
  st.flip_pct = 100.0 * double(st.flipped_nibbles) / double(std::max(1, st.total_nibbles));
  st.s2a_flip_pct = 100.0 * double(st.s2a_flipped) / double(std::max(1, st.s2a_total));
  st.s2b_flip_pct = 100.0 * double(st.s2b_flipped) / double(std::max(1, st.s2b_total));
  st.scale_rel_rms = std::sqrt(sc_num / std::max(1e-18, sc_den));
  return st;
}

// =============================================================================
// 6. High-Throughput Shared Multi-Game Batched GPU Broker (IGpuBatchEvaluator)
//    Multiplexes G concurrent GpuMctsEngine threads onto ONE shared backend
//    with partitioned state pool + double-buffered B=256..512 coalesced launches!
// =============================================================================
class SharedGpuBroker {
 public:
  struct ClientSlotBuf {
    std::vector<uint8_t> ct;
    std::vector<pdec4gpu::BatchTask> tasks;
    std::vector<float> logits;
    std::vector<float> values;
    int pending_B = 0;
    bool softmax_out = true;
    std::mutex done_mu;
    std::condition_variable done_cv;
    bool done = true;
    std::string err;
  };

  struct PendingReq {
    ClientSlotBuf* buf = nullptr;
    int B = 0;
    bool softmax_out = true;
  };

  SharedGpuBroker(pdec4gpu::IGpuBatchEvaluator& backend,
                  int max_gpu_batch,
                  int target_gpu_batch,
                  int n_clients,
                  int wait_window_us = 180)
      : backend_(backend),
        max_gpu_batch_(std::max(1, max_gpu_batch)),
        target_gpu_batch_(std::clamp(target_gpu_batch, 1, std::max(1, max_gpu_batch))),
        wait_window_us_(std::max(10, wait_window_us)),
        active_clients_(n_clients) {
    dispatcher_ = std::thread([this]() { DispatchLoop(); });
  }

  ~SharedGpuBroker() { Shutdown(); }

  SharedGpuBroker(const SharedGpuBroker&) = delete;
  SharedGpuBroker& operator=(const SharedGpuBroker&) = delete;

  void Shutdown() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (stop_) return;
      stop_ = true;
    }
    cv_.notify_all();
    if (dispatcher_.joinable()) dispatcher_.join();
  }

  void NotifyClientFinished() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (active_clients_ > 0) --active_clients_;
    }
    cv_.notify_one();
  }

  const pdec4gpu::ModelMeta& Meta() const { return backend_.Meta(); }
  int StateFloats(int S = 11) const { return backend_.StateFloats(S); }
  int MaxGpuBatch() const { return max_gpu_batch_; }

  void Enqueue(ClientSlotBuf* buf, int B, bool softmax_out) {
    if (B <= 0 || B > max_gpu_batch_) {
      throw std::runtime_error("SharedGpuBroker::Enqueue: batch size exceeds max_gpu_batch");
    }
    {
      std::lock_guard<std::mutex> lk(buf->done_mu);
      buf->done = false;
      buf->err.clear();
    }
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (stop_) {
        std::lock_guard<std::mutex> dlk(buf->done_mu);
        buf->err = "SharedGpuBroker::Enqueue: broker already shut down";
        buf->done = true;
        buf->done_cv.notify_one();
        throw std::runtime_error(buf->err);
      }
      queue_.push_back(PendingReq{buf, B, softmax_out});
      queued_boards_ += B;
    }
    cv_.notify_one();
  }

  void Wait(ClientSlotBuf* buf) {
    std::unique_lock<std::mutex> lk(buf->done_mu);
    buf->done_cv.wait(lk, [&]() { return buf->done; });
    if (!buf->err.empty()) {
      const std::string msg = buf->err;
      buf->err.clear();
      throw std::runtime_error(msg);
    }
  }

  void DownloadPoolState(int sid, float* host_out) {
    std::lock_guard<std::mutex> lk(io_mu_);
    backend_.DownloadPoolState(sid, host_out);
  }
  void UploadPoolState(int sid, const float* host_in) {
    std::lock_guard<std::mutex> lk(io_mu_);
    backend_.UploadPoolState(sid, host_in);
  }

  uint64_t TotalGpuBatches() const { return total_batches_.load(std::memory_order_relaxed); }
  uint64_t TotalGpuBoards() const { return total_boards_.load(std::memory_order_relaxed); }

 private:
  struct InFlightBatch {
    std::vector<PendingReq> reqs;
    int total_B = 0;
  };

  void FailReqs(std::vector<PendingReq>& reqs, const std::string& msg) {
    for (const auto& r : reqs) {
      {
        std::lock_guard<std::mutex> lk(r.buf->done_mu);
        r.buf->err = msg;
        r.buf->done = true;
      }
      r.buf->done_cv.notify_one();
    }
    reqs.clear();
  }

  void DrainSlot(int gpu_slot, InFlightBatch& inf) {
    if (inf.total_B <= 0) return;
    try {
      {
        std::lock_guard<std::mutex> lk(io_mu_);
        backend_.WaitTreeBatch(gpu_slot);
      }
      const float* lg = backend_.GetSlotLogitsBuf(gpu_slot);
      const float* va = backend_.GetSlotValuesBuf(gpu_slot);
      int off = 0;
      for (const auto& r : inf.reqs) {
        std::memcpy(r.buf->logits.data(), lg + size_t(off) * kN, size_t(r.B) * kN * sizeof(float));
        std::memcpy(r.buf->values.data(), va + size_t(off), size_t(r.B) * sizeof(float));
        off += r.B;
        {
          std::lock_guard<std::mutex> lk(r.buf->done_mu);
          r.buf->done = true;
        }
        r.buf->done_cv.notify_one();
      }
      inf.reqs.clear();
      inf.total_B = 0;
    } catch (const std::exception& e) {
      FailReqs(inf.reqs, std::string("SharedGpuBroker::DrainSlot: ") + e.what());
      inf.total_B = 0;
    }
  }

  void DispatchLoop() {
    InFlightBatch inflight[2];
    int cur_slot = 0;

    while (true) {
      std::vector<PendingReq> batch;
      int batch_B = 0;
      bool batch_sm = true;

      {
        std::unique_lock<std::mutex> lk(mu_);
        if (queue_.empty()) {
          if (inflight[0].total_B > 0 || inflight[1].total_B > 0) {
            // Drain any in-flight GPU work immediately so clients never stall!
            lk.unlock();
            DrainSlot(1 - cur_slot, inflight[1 - cur_slot]);
            DrainSlot(cur_slot, inflight[cur_slot]);
            continue;
          }
          cv_.wait(lk, [&]() { return stop_ || !queue_.empty(); });
          if (stop_ && queue_.empty()) break;
        }

        // Brief coalescing window unless already at target_gpu_batch OR all active clients queued!
        const int live_c = std::max(1, active_clients_);
        if (queued_boards_ < target_gpu_batch_ && int(queue_.size()) < live_c && !stop_) {
          const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(wait_window_us_);
          cv_.wait_until(lk, until, [&]() {
            return stop_ || queued_boards_ >= target_gpu_batch_ || int(queue_.size()) >= std::max(1, active_clients_);
          });
        }
        if (queue_.empty()) continue;

        batch_sm = queue_.front().softmax_out;
        while (!queue_.empty()) {
          const PendingReq& r = queue_.front();
          if (batch_B > 0 && (batch_B + r.B > max_gpu_batch_ || r.softmax_out != batch_sm)) break;
          batch.push_back(r);
          batch_B += r.B;
          queued_boards_ -= r.B;
          queue_.pop_front();
        }
      }

      if (batch_B <= 0) continue;

      // Wait if this slot is still in flight from 2 steps ago
      DrainSlot(cur_slot, inflight[cur_slot]);

      try {
        uint8_t* dst_ct = backend_.GetSlotCtBuf(cur_slot);
        pdec4gpu::BatchTask* dst_tk = backend_.GetSlotTaskBuf(cur_slot);
        int off = 0;
        for (const auto& r : batch) {
          std::memcpy(dst_ct + size_t(off) * kN, r.buf->ct.data(), size_t(r.B) * kN);
          std::memcpy(dst_tk + size_t(off), r.buf->tasks.data(), size_t(r.B) * sizeof(pdec4gpu::BatchTask));
          off += r.B;
        }

        {
          std::lock_guard<std::mutex> lk(io_mu_);
          backend_.SubmitTreeBatchAsync(cur_slot, batch_B, batch_sm);
        }
        inflight[cur_slot].reqs = std::move(batch);
        inflight[cur_slot].total_B = batch_B;
        total_batches_.fetch_add(1, std::memory_order_relaxed);
        total_boards_.fetch_add(uint64_t(batch_B), std::memory_order_relaxed);
      } catch (const std::exception& e) {
        FailReqs(batch, std::string("SharedGpuBroker::Submit: ") + e.what());
        continue;
      }

      // Overlap: drain previous slot while cur_slot executes on GPU!
      const int prev_slot = 1 - cur_slot;
      if (inflight[prev_slot].total_B > 0) {
        DrainSlot(prev_slot, inflight[prev_slot]);
      }
      cur_slot = prev_slot;
    }

    DrainSlot(0, inflight[0]);
    DrainSlot(1, inflight[1]);
  }

  pdec4gpu::IGpuBatchEvaluator& backend_;
  int max_gpu_batch_ = 512;
  int target_gpu_batch_ = 256;
  int wait_window_us_ = 180;

  std::mutex mu_;
  std::mutex io_mu_;
  std::condition_variable cv_;
  std::deque<PendingReq> queue_;
  int queued_boards_ = 0;
  int active_clients_ = 0;
  bool stop_ = false;
  std::thread dispatcher_;
  std::atomic<uint64_t> total_batches_{0};
  std::atomic<uint64_t> total_boards_{0};
};

// Per-game view implementing IGpuBatchEvaluator with private pool slice [sid_base, sid_base + pool_cap).
class BrokerClientView final : public pdec4gpu::IGpuBatchEvaluator {
 public:
  BrokerClientView(SharedGpuBroker& broker, int sid_base, int pool_cap, int max_local_batch)
      : broker_(broker), sid_base_(sid_base), pool_cap_(pool_cap), max_local_batch_(max_local_batch) {
    if (max_local_batch_ <= 0 || max_local_batch_ > broker_.MaxGpuBatch()) {
      throw std::runtime_error("BrokerClientView: invalid max_local_batch");
    }
    for (int s = 0; s < 2; ++s) {
      slots_[s].ct.resize(size_t(max_local_batch_) * kN, 2u);
      slots_[s].tasks.resize(size_t(max_local_batch_));
      slots_[s].logits.resize(size_t(max_local_batch_) * kN, 0.0f);
      slots_[s].values.resize(size_t(max_local_batch_), 0.0f);
    }
  }

  const pdec4gpu::ModelMeta& Meta() const override { return broker_.Meta(); }
  int StateFloats(int S = 11) const override { return broker_.StateFloats(S); }
  void AllocStatePool(int max_states, bool use_fp16_pool = false) override {
    (void)use_fp16_pool;
    if (max_states > pool_cap_) {
      throw std::runtime_error("BrokerClientView: requested pool exceeds client slice");
    }
  }
  void DownloadPoolState(int sid, float* host_state_out) override {
    if (sid < 0 || sid >= pool_cap_) {
      throw std::runtime_error("BrokerClientView::DownloadPoolState: sid out of bounds");
    }
    broker_.DownloadPoolState(sid_base_ + sid, host_state_out);
  }
  void UploadPoolState(int sid, const float* host_state_in) override {
    if (sid < 0 || sid >= pool_cap_) {
      throw std::runtime_error("BrokerClientView::UploadPoolState: sid out of bounds");
    }
    broker_.UploadPoolState(sid_base_ + sid, host_state_in);
  }
  uint8_t* GetSlotCtBuf(int slot) override { return slots_[slot & 1].ct.data(); }
  pdec4gpu::BatchTask* GetSlotTaskBuf(int slot) override { return slots_[slot & 1].tasks.data(); }
  const float* GetSlotLogitsBuf(int slot) const override { return slots_[slot & 1].logits.data(); }
  const float* GetSlotValuesBuf(int slot) const override { return slots_[slot & 1].values.data(); }

  void SubmitTreeBatchAsync(int slot, int B, bool softmax_out = true) override {
    const int s = slot & 1;
    if (B <= 0 || B > max_local_batch_) {
      throw std::runtime_error("BrokerClientView::SubmitTreeBatchAsync: invalid B");
    }
    auto& tk = slots_[s].tasks;
    for (int i = 0; i < B; ++i) {
      if (tk[size_t(i)].parent_sid >= 0) {
        if (tk[size_t(i)].parent_sid >= pool_cap_) {
          throw std::runtime_error("BrokerClientView: parent_sid out of bounds");
        }
        tk[size_t(i)].parent_sid += sid_base_;
      }
      if (tk[size_t(i)].dst_sid >= 0) {
        if (tk[size_t(i)].dst_sid >= pool_cap_) {
          throw std::runtime_error("BrokerClientView: dst_sid out of bounds");
        }
        tk[size_t(i)].dst_sid += sid_base_;
      }
    }
    broker_.Enqueue(&slots_[s], B, softmax_out);
  }

  void WaitTreeBatch(int slot) override { broker_.Wait(&slots_[slot & 1]); }

 private:
  SharedGpuBroker& broker_;
  int sid_base_ = 0;
  int pool_cap_ = 0;
  int max_local_batch_ = 32;
  SharedGpuBroker::ClientSlotBuf slots_[2];
};

}  // namespace s7rl
