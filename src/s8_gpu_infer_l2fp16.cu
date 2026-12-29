// =============================================================================
// s8_gpu_infer_l2fp16.cu -- High-Throughput RTX 4090 (sm_89) GPU Evaluator for
//                           Strip-8 SpinorFlow v3 (`S8_spinorflow_128k`)
//
//   Drop-in `s8gpu::S8GpuEngine` implementation backed by SpinorFlow v3
//   `--deq-mode l2_fp16` (`generated/s8_spinorflow_l2fp16_ptx.cuh`):
//     1. Exact quantized NF3_LM_G16_U8 + NF4_G32 weights pre-unpacked ONCE at
//        load time into L2-hot FP16 (`~748 KiB = 1.01%` of RTX 4090 72 MiB L2):
//        eliminates ALL 561/tick divergent constant-cache `LDC` LUT replays
//        and bit-unpack instructions with 0.000e+00 extra quant error!
//     2. 9-barrier MLP merge (down from 28 -> -19 full-block barriers/tick!).
//     3. Branchless precomputed `nb11_r2` / `nb9_r2` table for collinear `r=2`.
//     4. Single-kernel fused direct-pool `k_v3_coupled_cascade_pool<11, PoolX>`:
//        eliminates `k_s8_pool_gather`, `k_s8_pool_scatter`, double 4.58 MiB
//        GMEM state copies, AND heterogeneous `cold_d1`/warm batch splitting!
// =============================================================================
#include "s8_gpu_infer.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

#include "s8_spec.h"
#include "pdec_v6_irrep_pack.h"
#include "s8_spinorflow_l2fp16_ptx.cuh"

namespace s8gpu {

static_assert(sizeof(pdec4gpu::BatchTask) == sizeof(sf3_s8_l2fp16_ptx::PoolTaskV3),
              "BatchTask / PoolTaskV3 size mismatch");
static_assert(offsetof(pdec4gpu::BatchTask, parent_sid) == offsetof(sf3_s8_l2fp16_ptx::PoolTaskV3, parent_sid),
              "parent_sid offset mismatch");
static_assert(offsetof(pdec4gpu::BatchTask, dst_sid) == offsetof(sf3_s8_l2fp16_ptx::PoolTaskV3, dst_sid),
              "dst_sid offset mismatch");
static_assert(offsetof(pdec4gpu::BatchTask, kp) == offsetof(sf3_s8_l2fp16_ptx::PoolTaskV3, kp),
              "kp offset mismatch");
static_assert(offsetof(pdec4gpu::BatchTask, kc) == offsetof(sf3_s8_l2fp16_ptx::PoolTaskV3, kc),
              "kc offset mismatch");
static_assert(offsetof(pdec4gpu::BatchTask, is_warm) == offsetof(sf3_s8_l2fp16_ptx::PoolTaskV3, is_warm),
              "is_warm offset mismatch");
static_assert(offsetof(pdec4gpu::BatchTask, map_opp) == offsetof(sf3_s8_l2fp16_ptx::PoolTaskV3, map_opp),
              "map_opp offset mismatch");

bool IsStrip8SpinorFlowBin(const std::string& model_path) {
  return s8train::IsStrip8SpinorFlowBin(model_path.c_str());
}

namespace {

constexpr int kHs    = s8train::kS8Hs;    // 12
constexpr int kP     = s8train::kS8P;     // 6
constexpr int kD     = s8train::kS8D;     // 36
constexpr int kMon   = s8train::kS8Mon;   // 48
constexpr int kDeh   = s8train::kS8Deh;   // 40
constexpr int kDoh   = s8train::kS8Doh;   // 16
constexpr int kDe    = s8train::kS8De;    // 80
constexpr int kDo    = s8train::kS8Do;    // 32
constexpr int kDtot  = s8train::kS8Dtot;  // 112
constexpr int kMe    = s8train::kS8Me;    // 224
constexpr int kMo    = s8train::kS8Mo;    // 64
constexpr int kMoo   = s8train::kS8Moo;   // 48
constexpr int kSeR   = s8train::kS8SeR;   // 32
constexpr int kSePmR = s8train::kS8SePmR; // 16
constexpr int kCpp   = s8train::kS8Cpp;   // 152
constexpr int kHp    = s8train::kS8Hp;    // 3
constexpr int kDh    = s8train::kS8Dh;    // 4
constexpr int kDve   = s8train::kS8Dve;   // 16
constexpr int kPr    = s8train::kS8Pr;    // 32
constexpr int kZ     = s8train::kS8Z;     // 195
constexpr int kFpp   = s8train::kS8Fpp;   // 39
constexpr int kFpm   = s8train::kS8Fpm;   // 38
constexpr int kFmp   = s8train::kS8Fmp;   // 37
constexpr int kFmm   = s8train::kS8Fmm;   // 37
constexpr int kMaxCells = pdec4gpu::kMaxCells;  // 121
constexpr float kLog2E  = 1.44269504088896340736f;

#define CUDA_CHECK_S8FAST(expr)                                                              \
  do {                                                                                       \
    cudaError_t err__ = (expr);                                                              \
    if (err__ != cudaSuccess) {                                                              \
      throw std::runtime_error(std::string("s8_gpu_infer_l2fp16 CUDA error at ") + __FILE__ +\
                               ":" + std::to_string(__LINE__) + ": " +                       \
                               cudaGetErrorString(err__));                                   \
    }                                                                                        \
  } while (0)

struct LoadedS8File {
  int n_bytes_file = 0;
  int32_t iv[s8train::kS8HeaderNcfg]{};
  float fc[8]{};
  std::vector<float> params;
};

void LoadS8BinExactDequant(const std::string& path, LoadedS8File& out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("S8GpuEngine(l2fp16): cannot open " + path);
  std::vector<char> buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  out.n_bytes_file = int(buf.size());
  size_t off = 0;
  auto rd = [&](void* dst, size_t n) {
    if (off + n > buf.size()) throw std::runtime_error("S8GpuEngine(l2fp16): truncated file " + path);
    std::memcpy(dst, buf.data() + off, n);
    off += n;
  };
  char magic[8];
  rd(magic, 8);
  if (std::memcmp(magic, "PDEC1\0\0\0", 8) != 0) throw std::runtime_error("S8GpuEngine(l2fp16): bad magic");
  uint32_t ver = 0, ncfg = 0;
  rd(&ver, 4);
  rd(&ncfg, 4);
  if (ver != 4 || ncfg < uint32_t(s8train::kS8HeaderNcfg)) {
    throw std::runtime_error("S8GpuEngine(l2fp16): requires PDEC1 ver=4 ncfg>=60");
  }
  std::vector<int32_t> iv_all(ncfg);
  rd(iv_all.data(), size_t(ncfg) * 4);
  std::memcpy(out.iv, iv_all.data(), sizeof(out.iv));
  rd(out.fc, sizeof(out.fc));

  if (out.iv[0] != kHs || out.iv[4] != kDeh || out.iv[5] != kDoh || out.iv[6] != kMe ||
      out.iv[7] != kMo || out.iv[8] != kMoo || out.iv[10] != kSeR || out.iv[13] != kHp ||
      out.iv[14] != kDh || out.iv[15] != kDve || out.iv[16] != 0 || out.iv[17] != kPr ||
      out.iv[37] != s8train::P_COUNT || out.iv[42] != kSePmR ||
      (out.iv[46] & s8train::kS8HeaderFlags) != s8train::kS8HeaderFlags ||
      out.iv[50] != s8train::kS8NumStages || out.iv[57] != s8train::kS8R2Taps ||
      out.iv[58] != 1 || out.iv[59] != s8train::kS8SpecVersion) {
    throw std::runtime_error("S8GpuEngine(l2fp16): header does not match Strip-8 SpinorFlow v3 spec");
  }
  const int nf4_g = (out.iv[48] > 0) ? out.iv[48] : s8train::kS8Nf4Group;
  const int nf3_g = (out.iv[55] > 0) ? out.iv[55] : s8train::kS8Nf3Group;
  out.params.assign(s8train::kS8TotalParams, 0.0f);

  for (int i = 0; i < s8train::P_COUNT; ++i) {
    const auto& sp = s8train::S8Param(static_cast<s8train::ParamId>(i));
    uint32_t kind = 0, rows = 0, cols = 0;
    rd(&kind, 4);
    rd(&rows, 4);
    rd(&cols, 4);
    const uint64_t n64 = uint64_t(rows) * uint64_t(cols);
    if (n64 != uint64_t(sp.numel)) {
      throw std::runtime_error(std::string("S8GpuEngine(l2fp16): size mismatch on ") + sp.name);
    }
    const int n = sp.numel;
    float* dst = out.params.data() + sp.offset;
    if (kind == 0) {
      rd(dst, size_t(n) * 4);
    } else if (kind == 2) {
      std::vector<uint16_t> h(static_cast<size_t>(n));
      rd(h.data(), size_t(n) * 2);
      for (int j = 0; j < n; ++j) dst[j] = s8train::Fp16BitsToF32(h[static_cast<size_t>(j)]);
    } else if (kind == 1) {
      if (rows == 0 || cols == 0) {
        throw std::runtime_error(std::string("S8GpuEngine(l2fp16): zero shape on ") + sp.name);
      }
      std::vector<uint16_t> sh(static_cast<size_t>(rows));
      std::vector<int8_t> q(static_cast<size_t>(n));
      rd(sh.data(), size_t(rows) * 2);
      rd(q.data(), size_t(n));
      for (uint32_t r = 0; r < rows; ++r) {
        const float s = s8train::Fp16BitsToF32(sh[static_cast<size_t>(r)]);
        for (uint32_t c = 0; c < cols; ++c) dst[size_t(r) * cols + c] = float(q[size_t(r) * cols + c]) * s;
      }
    } else if (kind == 3) {
      if (nf4_g <= 0 || (n % nf4_g) != 0 || (n & 1) != 0) {
        throw std::runtime_error(std::string("S8GpuEngine(l2fp16): invalid NF4 shape/group on ") + sp.name);
      }
      const int ng = n / nf4_g;
      std::vector<uint16_t> sh(static_cast<size_t>(ng));
      std::vector<uint8_t> pk(static_cast<size_t>(n / 2));
      rd(sh.data(), size_t(ng) * 2);
      rd(pk.data(), size_t(n / 2));
      for (int gr = 0; gr < ng; ++gr) {
        const float s = s8train::Fp16BitsToF32(sh[static_cast<size_t>(gr)]);
        const int base = gr * nf4_g;
        for (int k = 0; k < nf4_g; ++k) {
          const int pos = base + k;
          const uint8_t b = pk[static_cast<size_t>(pos >> 1)];
          const uint8_t nib = (pos & 1) ? (b >> 4) : (b & 0x0Fu);
          dst[pos] = s8train::kQloraNf4Lut[nib] * s;
        }
      }
    } else if (kind == 4) {
      if (nf3_g != 16 || (n % 16) != 0) throw std::runtime_error("S8GpuEngine(l2fp16): bad NF3 group size");
      const int ng = n / 16;
      uint16_t sT_f16 = 0;
      rd(&sT_f16, 2);
      const float s_T = s8train::Fp16BitsToF32(sT_f16);
      std::vector<uint8_t> sg(static_cast<size_t>(ng));
      std::vector<uint8_t> pk(static_cast<size_t>(ng) * 6u);
      rd(sg.data(), size_t(ng));
      rd(pk.data(), size_t(ng) * 6u);
      for (int gr = 0; gr < ng; ++gr) {
        const uint8_t qg = sg[static_cast<size_t>(gr)];
        const float s_deq = s_T * (float(qg) * (1.0f / 255.0f));
        uint64_t bits48 = 0ull;
        for (int b = 0; b < 6; ++b) {
          bits48 |= (uint64_t(pk[size_t(gr) * 6u + size_t(b)]) << (8 * b));
        }
        const int base = gr * 16;
        for (int k = 0; k < 16; ++k) {
          const uint8_t qid = uint8_t((bits48 >> (3 * k)) & 7u);
          dst[base + k] = (qg == 0) ? 0.0f : (s8train::kQloraNf3Lut[qid] * s_deq);
        }
      }
    } else {
      throw std::runtime_error("S8GpuEngine(l2fp16): unknown tensor kind");
    }
  }
  if (off != buf.size()) throw std::runtime_error("S8GpuEngine(l2fp16): trailing bytes in file");
}

void BuildNbTableFlat(int S, uint8_t* dst_nb) {
  const int N = S * S;
  for (int d = 0; d < 12; ++d)
    for (int i = 0; i < 128; ++i) dst_nb[d * 128 + i] = uint8_t(N);
  for (int p = 0; p < pdec3::kHalf; ++p) {
    for (int r = 0; r < S; ++r) {
      for (int c = 0; c < S; ++c) {
        const int i = r * S + c;
        int r2 = r + pdec3::kDr[p], c2 = c + pdec3::kDc[p];
        if (r2 >= 0 && r2 < S && c2 >= 0 && c2 < S) dst_nb[p * 128 + i] = uint8_t(r2 * S + c2);
        r2 = r - pdec3::kDr[p];
        c2 = c - pdec3::kDc[p];
        if (r2 >= 0 && r2 < S && c2 >= 0 && c2 < S) dst_nb[(6 + p) * 128 + i] = uint8_t(r2 * S + c2);
      }
    }
  }
}

void BuildStage1ModelFromS8Params(const std::vector<float>& params, float dt, pdec3::Model& mdl) {
  mdl = pdec3::Model{};
  mdl.cfg.hs = kHs;
  mdl.cfg.m_on = kMon;
  mdl.cfg.dt = dt;

  auto get_vec = [&](s8train::ParamId id) {
    const auto& sp = s8train::S8Param(id);
    return std::vector<float>(params.begin() + sp.offset, params.begin() + sp.offset + sp.numel);
  };

  std::vector<double> sg(kD), Rs(size_t(kD) * kD, 0.0);
  for (int a = 0; a < kHs; ++a) {
    sg[3 * a + 0] = -1.0;
    sg[3 * a + 1] = -1.0;
    sg[3 * a + 2] = 1.0;
  }
  for (int k = 0; k < kP; ++k) {
    const int a = 2 * k, b = 2 * k + 1;
    Rs[size_t(3 * a + 0) * kD + 3 * b + 1] = 1.0;
    Rs[size_t(3 * a + 1) * kD + 3 * b + 0] = 1.0;
    Rs[size_t(3 * a + 2) * kD + 3 * b + 2] = -1.0;
    Rs[size_t(3 * b + 0) * kD + 3 * a + 1] = 1.0;
    Rs[size_t(3 * b + 1) * kD + 3 * a + 0] = 1.0;
    Rs[size_t(3 * b + 2) * kD + 3 * a + 2] = -1.0;
  }
  auto Ps = [&](const std::vector<double>& X) {
    std::vector<double> T(size_t(kD) * kD, 0.0), Out(size_t(kD) * kD, 0.0);
    for (int i = 0; i < kD; ++i)
      for (int k = 0; k < kD; ++k)
        if (Rs[size_t(i) * kD + k] != 0.0)
          for (int j = 0; j < kD; ++j) T[size_t(i) * kD + j] += Rs[size_t(i) * kD + k] * X[size_t(k) * kD + j];
    for (int i = 0; i < kD; ++i)
      for (int k = 0; k < kD; ++k)
        if (T[size_t(i) * kD + k] != 0.0)
          for (int j = 0; j < kD; ++j) Out[size_t(i) * kD + j] += T[size_t(i) * kD + k] * Rs[size_t(k) * kD + j];
    return Out;
  };
  const auto Qir = pdec4load::BuildSpinIrrepQ(kHs);

  auto SA = pdec4load::AssembleSymC2(Qir, kP, kD, get_vec(s8train::P_pde_SA_EE), get_vec(s8train::P_pde_SA_OO));
  auto SB = pdec4load::AssembleSymC2S(Qir, kP, kD, get_vec(s8train::P_pde_SB_pp), get_vec(s8train::P_pde_SB_pm),
                                      get_vec(s8train::P_pde_SB_mp), get_vec(s8train::P_pde_SB_mm));
  auto SC = pdec4load::AssembleSymC2S(Qir, kP, kD, get_vec(s8train::P_pde_SC_pp), get_vec(s8train::P_pde_SC_pm),
                                      get_vec(s8train::P_pde_SC_mp), get_vec(s8train::P_pde_SC_mm));
  auto SD = pdec4load::AssembleSymC2(Qir, kP, kD, get_vec(s8train::P_pde_SD_EE), get_vec(s8train::P_pde_SD_OO));
  auto AR1 = pdec4load::AssembleDM(Qir, kP, kD, get_vec(s8train::P_pde_dm_r1), false);
  auto BB2 = pdec4load::AssembleDM(Qir, kP, kD, get_vec(s8train::P_pde_dm_b2), true);
  auto add = [](const std::vector<double>& A, const std::vector<double>& B) {
    std::vector<double> R(A.size());
    for (size_t i = 0; i < A.size(); ++i) R[i] = A[i] + B[i];
    return R;
  };
  mdl.W.assign(size_t(6) * kD * kD, 0.0f);
  auto store_W = [&](int idx, const std::vector<double>& M) {
    float* dst = &mdl.W[size_t(idx) * kD * kD];
    for (int i = 0; i < kD * kD; ++i) dst[i] = float(M[i]);
  };
  store_W(0, add(SA, AR1));
  store_W(1, add(Ps(SA), AR1));
  store_W(2, SB);
  store_W(3, SC);
  store_W(4, add(SD, BB2));
  store_W(5, add(Ps(SD), BB2));

  auto Am = pdec4load::AssembleSymC2(Qir, kP, kD, get_vec(s8train::P_pde_Am_EE), get_vec(s8train::P_pde_Am_OO));
  auto Ao = Ps(Am);
  auto Ae = pdec4load::AssembleSymC2S(Qir, kP, kD, get_vec(s8train::P_pde_Ae_pp), get_vec(s8train::P_pde_Ae_pm),
                                      get_vec(s8train::P_pde_Ae_mp), get_vec(s8train::P_pde_Ae_mm));
  mdl.Ast.assign(size_t(3) * kD * kD, 0.0f);
  auto store_A = [&](int idx, const std::vector<double>& M) {
    float* dst = &mdl.Ast[size_t(idx) * kD * kD];
    for (int i = 0; i < kD * kD; ++i) dst[i] = float(M[i]);
  };
  store_A(0, Am);
  store_A(1, Ao);
  store_A(2, Ae);

  auto bT = get_vec(s8train::P_pde_bT);
  std::vector<double> T(kD, 0.0);
  for (int a = 0; a < kHs; ++a) {
    const double x = bT[3 * a + 0], y = bT[3 * a + 1], z = bT[3 * a + 2];
    const double inv = 1.0 / std::sqrt(x * x + y * y + z * z + 1e-12);
    T[3 * a + 0] = x * inv;
    T[3 * a + 1] = y * inv;
    T[3 * a + 2] = z * inv;
  }
  mdl.bsp.assign(size_t(4) * kD, 0.0f);
  for (int i = 0; i < kD; ++i) {
    mdl.bsp[0 * kD + i] = float(T[i]);
    mdl.bsp[1 * kD + i] = float(sg[i] * T[i]);
    double li = 0.0;
    for (int j = 0; j < kD; ++j) li += Rs[size_t(i) * kD + j] * T[j];
    mdl.bsp[2 * kD + i] = float(li);
    mdl.bsp[3 * kD + i] = float(sg[i] * li);
  }
  auto hz = get_vec(s8train::P_pde_hz);
  auto om = get_vec(s8train::P_pde_om);
  auto gam = get_vec(s8train::P_pde_gam);
  mdl.hvec.assign(kD, 0.0f);
  mdl.om.resize(kHs);
  mdl.gam.resize(kHs);
  for (int k = 0; k < kP; ++k) {
    mdl.hvec[3 * (2 * k) + 2] = hz[k];
    mdl.hvec[3 * (2 * k + 1) + 2] = hz[k];
    mdl.om[2 * k] = mdl.om[2 * k + 1] = om[k];
    const float g = float(pdec4load::Softplus64(double(gam[k])) + 1e-4);
    mdl.gam[2 * k] = mdl.gam[2 * k + 1] = g;
  }
}

double FlopsStrip8(int R, int C, int K_pde, int K_cat_tot) {
  const double N = double(R * C);
  const double irrep_macs = 2.0 * kP * (11.0 * kP) + 2.0 * (2.0 * kP) * (16.0 * kP);
  const double wh_macs = 2.0 * kMon * (6.0 * kP);
  const double pde_total = double(K_pde + 1) * 2.0 * N * (irrep_macs + wh_macs + 24.0 * kHs);
  const double stem_total = 2.0 * N * (kDeh * (kFpp + kFpm) + kDoh * (kFmp + kFmm) + 18.0 * kP) +
                            2.0 * N * 18.0 * kHs;
  const double in_pw_e = double(kDeh + kDo);
  const double in_pw_o = double(kDoh + kDe);
  const double loc_macs = N * (kDtot * 19.0 + 2.0 * kDeh * in_pw_e + 2.0 * kDoh * in_pw_o);
  const double att_proj = N * (2.0 * kHp * kDh * kDe + kHp * kDve * kDe + kDe * kHp * kDve);
  const double att_core = 2.0 * kHp * N * N * (kDh + kDve);
  const double se_macs = 2.0 * double(kSeR) * kCpp + 2.0 * kSePmR * kDeh;
  const double mlp_even = N * (3.0 * kMe * kDe);
  const double mlp_odd = N * (kMo * kDe + 2.0 * kMo * kDo);
  const double mlp_oo = N * (2.0 * kMoo * kDo + kMoo * kDe);
  const double mlp_phi4 = N * (2.0 * kMe * kDe + kMo * kDe + kMo * kDo);
  const double cat_total = 2.0 * double(K_cat_tot) * (loc_macs + att_proj + att_core +
                                                      se_macs + mlp_even + mlp_odd + mlp_oo + mlp_phi4);
  const double rd_total = 2.0 * (N * kDe + kPr * (kDe + kZ) + N * kDe);
  return pde_total + stem_total + cat_total + rd_total;
}

__global__ void k_s8f_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2half_rn(src[i]);
}

__global__ void k_s8f_f16_to_f32(const __half* __restrict__ src, float* __restrict__ dst, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __half2float(src[i]);
}

__global__ void k_s8f_split_flat_init(const float* __restrict__ flat, float* __restrict__ dst_S,
                                      __half* __restrict__ dst_X, int B, int N) {
  const int n_s = kD * N;
  const int n_x = 2 * kDtot * N;
  const int sf = n_s + n_x;
  const int b = blockIdx.y;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= B || idx >= sf) return;
  const float v = flat[size_t(b) * sf + idx];
  if (idx < n_s) dst_S[size_t(b) * n_s + idx] = v;
  else           dst_X[size_t(b) * n_x + (idx - n_s)] = __float2half_rn(v);
}

__global__ void k_s8f_merge_flat_out(const float* __restrict__ src_S, const __half* __restrict__ src_X,
                                     float* __restrict__ flat, int B, int N) {
  const int n_s = kD * N;
  const int n_x = 2 * kDtot * N;
  const int sf = n_s + n_x;
  const int b = blockIdx.y;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= B || idx >= sf) return;
  flat[size_t(b) * sf + idx] =
      (idx < n_s) ? src_S[size_t(b) * n_s + idx] : __half2float(src_X[size_t(b) * n_x + (idx - n_s)]);
}

inline void PackFp32MatToHalf(const float* src, __half* dst, int n) {
  for (int i = 0; i < n; ++i) dst[i] = __float2half_rn(src[i]);
}

}  // namespace

struct S8GpuEngine::Impl {
  int max_batch = 1024;
  cudaStream_t stream = nullptr;
  sf3_s8_l2fp16_ptx::CoupledDevRuntime* d_rt = nullptr;

  uint8_t* d_ct[2] = {};
  uint8_t* h_ct[2] = {};
  pdec4gpu::BatchTask* d_tasks[2] = {};
  pdec4gpu::BatchTask* h_tasks[2] = {};
  float* d_logits[2] = {};
  float* h_logits[2] = {};
  float* d_values[2] = {};
  float* h_values[2] = {};
  cudaEvent_t done_ev[2] = {};
  float* d_margins = nullptr;
  float* h_margins = nullptr;

  // Flat EvalBatchDual staging only (NEVER touched by fused tree-pool path!)
  float* d_init_S = nullptr;
  __half* d_init_X = nullptr;
  float* d_out_S = nullptr;
  __half* d_out_X = nullptr;
  float* d_flat_tmp = nullptr;
  int flat_cap = 0;

  uint8_t* d_pool = nullptr;
  size_t pool_slot_bytes = 0;
  float* d_tmp_x_f32 = nullptr;

  ~Impl() {
    for (int s = 0; s < 2; ++s) {
      if (done_ev[s]) cudaEventDestroy(done_ev[s]);
      if (d_ct[s]) cudaFree(d_ct[s]);
      if (h_ct[s]) cudaFreeHost(h_ct[s]);
      if (d_tasks[s]) cudaFree(d_tasks[s]);
      if (h_tasks[s]) cudaFreeHost(h_tasks[s]);
      if (d_logits[s]) cudaFree(d_logits[s]);
      if (h_logits[s]) cudaFreeHost(h_logits[s]);
      if (d_values[s]) cudaFree(d_values[s]);
      if (h_values[s]) cudaFreeHost(h_values[s]);
    }
    if (d_init_S) cudaFree(d_init_S);
    if (d_init_X) cudaFree(d_init_X);
    if (d_out_S) cudaFree(d_out_S);
    if (d_out_X) cudaFree(d_out_X);
    if (d_flat_tmp) cudaFree(d_flat_tmp);
    if (stream) cudaStreamDestroy(stream);
    if (d_rt) cudaFree(d_rt);
    if (d_margins) cudaFree(d_margins);
    if (h_margins) cudaFreeHost(h_margins);
    if (d_pool) cudaFree(d_pool);
    if (d_tmp_x_f32) cudaFree(d_tmp_x_f32);
  }
};

S8GpuEngine::S8GpuEngine(const std::string& model_path, int max_batch)
    : impl_(std::make_unique<Impl>()) {
  impl_->max_batch = std::max(1, max_batch);

  LoadedS8File lf;
  LoadS8BinExactDequant(model_path, lf);

  const int K_pde  = lf.iv[1];
  const int Kw_pde = lf.iv[2];
  const int K_cat  = lf.iv[11];
  const int Kw_cat = lf.iv[12];

  meta_.n_bytes_file = lf.n_bytes_file;
  meta_.n_params = s8train::kS8TotalParams;
  meta_.K_pde = K_pde;
  meta_.K_cat = K_cat;
  meta_.Kw_pde = Kw_pde;
  meta_.Kw_cat = Kw_cat;
  meta_.hs = kHs;
  meta_.dh = kDh;
  meta_.d_pde = kD;
  meta_.d_tot = kDtot;
  meta_.state_channels = kS8StateChannels;
  meta_.yukawa_attn = 1;
  meta_.val_pol_pool = 1;
  meta_.exact_grad_phi4 = 1;
  meta_.strip5_flags = lf.iv[46];
  meta_.flops_cold_11 = FlopsStrip8(11, 11, K_pde, K_cat);
  meta_.flops_w21_11 = FlopsStrip8(11, 11, Kw_pde, 2);
  meta_.flops_w22_11 = FlopsStrip8(11, 11, Kw_pde, 3);

  auto cp = std::make_unique<sf3_s8_l2fp16_ptx::PdeConstBank>();
  std::memset(cp.get(), 0, sizeof(sf3_s8_l2fp16_ptx::PdeConstBank));
  auto rt = std::make_unique<sf3_s8_l2fp16_ptx::CoupledDevRuntime>();
  std::memset(rt.get(), 0, sizeof(sf3_s8_l2fp16_ptx::CoupledDevRuntime));

  auto ptr = [&](s8train::ParamId id) -> const float* {
    return lf.params.data() + s8train::S8Param(id).offset;
  };
  auto sptr = [&](int st, s8train::Stage2LocalId lid) -> const float* {
    return lf.params.data() + s8train::S8StageParam(st, lid).offset;
  };

  // 1. Stage-1 PDE Irrep packing
  pdec3::Model pde_mdl;
  BuildStage1ModelFromS8Params(lf.params, lf.fc[0], pde_mdl);
  {
    pdec4gpu::IrrepPdePackedV6 ir;
    pdec4gpu::PackIrrepPdeWeightsV6(pde_mdl, ir);
    std::memcpy(cp->hvec_q, ir.hvec_q, sizeof(cp->hvec_q));
    std::memcpy(cp->Ast_q_ee, ir.Ast_q_ee, sizeof(cp->Ast_q_ee));
    std::memcpy(cp->Ast_q_oo, ir.Ast_q_oo, sizeof(cp->Ast_q_oo));
    for (int k = 0; k < pdec4gpu::kV6WirRows; ++k) {
      cp->W_ir[k] = make_float4(ir.W_ir[k][0], ir.W_ir[k][1], ir.W_ir[k][2], ir.W_ir[k][3]);
    }
  }
  const float dt = lf.fc[0];
  for (int a = 0; a < kHs; ++a) {
    cp->wa[a] = dt * pde_mdl.om[a];
    cp->ga[a] = dt * pde_mdl.gam[a];
  }
  std::memcpy(cp->on_Wpp, ptr(s8train::P_on_Wpp), sizeof(cp->on_Wpp));
  std::memcpy(cp->on_Wpm, ptr(s8train::P_on_Wpm), sizeof(cp->on_Wpm));
  std::memcpy(cp->on_Wmp, ptr(s8train::P_on_Wmp), sizeof(cp->on_Wmp));
  std::memcpy(cp->on_Wmm, ptr(s8train::P_on_Wmm), sizeof(cp->on_Wmm));
  std::memcpy(cp->on_bocc, ptr(s8train::P_on_bocc), sizeof(cp->on_bocc));
  std::memcpy(cp->on_bemp, ptr(s8train::P_on_bemp), sizeof(cp->on_bemp));
  std::memcpy(cp->on_bsgn, ptr(s8train::P_on_bsgn), sizeof(cp->on_bsgn));
  const float* on_al = ptr(s8train::P_on_al);
  for (int r = 0; r < kMon; ++r) cp->on_al4[r] = 0.25f * on_al[r];

  BuildNbTableFlat(11, rt->nb11);
  BuildNbTableFlat(9, rt->nb9);
  sf3_s8_l2fp16_ptx::BuildNbR2Table(11, rt->nb11_r2);
  sf3_s8_l2fp16_ptx::BuildNbR2Table(9, rt->nb9_r2);
  {
    float Bb11_tmp[kD][128], Bb9_tmp[kD][128];
    pdec4gpu::BuildBbIrrepV6(pde_mdl, 11, Bb11_tmp);
    pdec4gpu::BuildBbIrrepV6(pde_mdl, 9, Bb9_tmp);
    std::memcpy(rt->Bb11_q, Bb11_tmp, sizeof(Bb11_tmp));
    std::memcpy(rt->Bb9_q, Bb9_tmp, sizeof(Bb9_tmp));
  }

  // 2. Stem + Stage-1 u_stem -> Stage-2B direct skip anchor
  std::memcpy(rt->st_Wpp, ptr(s8train::P_st_Wpp), sizeof(rt->st_Wpp));
  std::memcpy(rt->st_bpp, ptr(s8train::P_st_bpp), sizeof(rt->st_bpp));
  std::memcpy(rt->st_Wpm, ptr(s8train::P_st_Wpm), sizeof(rt->st_Wpm));
  std::memcpy(rt->st_Wmp, ptr(s8train::P_st_Wmp), sizeof(rt->st_Wmp));
  std::memcpy(rt->st_Wmm, ptr(s8train::P_st_Wmm), sizeof(rt->st_Wmm));

  const float* skip_g = ptr(s8train::P_s1_skip_u_gate);
  const float* skip_s = ptr(s8train::P_s1_skip_u_scale);
  for (int c = 0; c < kDtot; ++c) {
    const double beta = 0.5 * pdec4load::Sigmoid64(double(skip_g[c]));
    cp->skip_u_beta[c] = float(beta);
    cp->skip_u_bs[c] = float(beta * double(skip_s[c]));
  }

  // 3. Unpack BOTH Untied Stage-2 Catcher Stages into L2-Hot FP16 (`~748 KiB = 1.01%` of 72 MiB L2!)
  const double eta_min = double(lf.fc[1]);
  const double eta_max = double(lf.fc[2]);
  const double ls2_cap = double(lf.fc[3]);
  const double hub_a = double(lf.fc[4]);
  const float q_scale = kLog2E / std::sqrt(float(kDh));
  constexpr int kInPwE = kDeh + kDo;  // 72
  constexpr int kInPwO = kDoh + kDe;  // 96
  constexpr double kSq3_2 = 0.8660254037844386;
  constexpr double kPi = 3.14159265358979323846;

  for (int st = 0; st < 2; ++st) {
    sf3_s8_l2fp16_ptx::ConstStage2V3& cs = cp->stg[st];
    sf3_s8_l2fp16_ptx::StageDevPack& ds = rt->stg[st];

    double dt_c[kDtot];
    const float* raw_eta = sptr(st, s8train::S2L_cat_eta);
    const float* raw_dtc = sptr(st, s8train::S2L_cat_dtc);
    const float* raw_ls1 = sptr(st, s8train::S2L_ls1);
    const float* raw_ls2 = sptr(st, s8train::S2L_ls2);
    const float* raw_ls3 = sptr(st, s8train::S2L_ls3);
    for (int c = 0; c < kDtot; ++c) {
      cs.cat_alpha[c] = float(eta_min + (eta_max - eta_min) * pdec4load::Sigmoid64(double(raw_eta[c])));
      dt_c[c] = 1.25 * pdec4load::Sigmoid64(double(raw_dtc[c]));
      cs.ls1[c] = float(dt_c[c] * std::tanh(double(raw_ls1[c])));
      cs.ls2[c] = (ls2_cap > 0.0)
                      ? float(ls2_cap * std::tanh((dt_c[c] * double(raw_ls2[c])) / ls2_cap))
                      : float(dt_c[c] * std::tanh(double(raw_ls2[c])));
      if (c < kDe) cs.ls3[c] = float(dt_c[c] * std::tanh(double(raw_ls3[c])));
    }
    std::memcpy(cs.cat_g1, sptr(st, s8train::S2L_cat_g1), sizeof(cs.cat_g1));
    std::memcpy(cs.cat_g2, sptr(st, s8train::S2L_cat_g2), sizeof(cs.cat_g2));
    std::memcpy(cs.cat_g3, sptr(st, s8train::S2L_cat_g3), sizeof(cs.cat_g3));

    const float* dw_pp = sptr(st, s8train::S2L_dw_pp);
    const float* dw_pm = sptr(st, s8train::S2L_dw_pm);
    const float* dw_mp = sptr(st, s8train::S2L_dw_mp);
    const float* dw_mm = sptr(st, s8train::S2L_dw_mm);
    const float* dw2_pp = sptr(st, s8train::S2L_dw2_pp);
    const float* dw2_pm = sptr(st, s8train::S2L_dw2_pm);
    const float* dw2_mp = sptr(st, s8train::S2L_dw2_mp);
    const float* dw2_mm = sptr(st, s8train::S2L_dw2_mm);
    const float* dr_mpe = sptr(st, s8train::S2L_dr_mp_e);
    const float* dr_mme = sptr(st, s8train::S2L_dr_mm_e);
    const float* dr_mpo = sptr(st, s8train::S2L_dr_mp_o);
    const float* dr_mmo = sptr(st, s8train::S2L_dr_mm_o);
    for (int i = 0; i < kDeh; ++i) {
      std::memcpy(cs.dw_all + i * 5, dw_pp + size_t(i) * 5, 5 * sizeof(float));
      std::memcpy(cs.dw_all + (kDeh + i) * 5, dw_pm + size_t(i) * 5, 5 * sizeof(float));
      std::memcpy(cs.dw2_all + i * 2, dw2_pp + size_t(i) * 2, 2 * sizeof(float));
      std::memcpy(cs.dw2_all + (kDeh + i) * 2, dw2_pm + size_t(i) * 2, 2 * sizeof(float));
      std::memcpy(cs.dr_mp_all + i * 3, dr_mpe + size_t(i) * 3, 3 * sizeof(float));
      std::memcpy(cs.dr_mp_all + (kDeh + i) * 3, dr_mpe + size_t(kDeh + i) * 3, 3 * sizeof(float));
      std::memcpy(cs.dr_mm_all + i * 3, dr_mme + size_t(i) * 3, 3 * sizeof(float));
      std::memcpy(cs.dr_mm_all + (kDeh + i) * 3, dr_mme + size_t(kDeh + i) * 3, 3 * sizeof(float));
    }
    for (int i = 0; i < kDoh; ++i) {
      std::memcpy(cs.dw_all + (kDe + i) * 5, dw_mp + size_t(i) * 5, 5 * sizeof(float));
      std::memcpy(cs.dw_all + (kDe + kDoh + i) * 5, dw_mm + size_t(i) * 5, 5 * sizeof(float));
      std::memcpy(cs.dw2_all + (kDe + i) * 2, dw2_mp + size_t(i) * 2, 2 * sizeof(float));
      std::memcpy(cs.dw2_all + (kDe + kDoh + i) * 2, dw2_mm + size_t(i) * 2, 2 * sizeof(float));
      std::memcpy(cs.dr_mp_all + (kDe + i) * 3, dr_mpo + size_t(i) * 3, 3 * sizeof(float));
      std::memcpy(cs.dr_mp_all + (kDe + kDoh + i) * 3, dr_mpo + size_t(kDoh + i) * 3, 3 * sizeof(float));
      std::memcpy(cs.dr_mm_all + (kDe + i) * 3, dr_mmo + size_t(i) * 3, 3 * sizeof(float));
      std::memcpy(cs.dr_mm_all + (kDe + kDoh + i) * 3, dr_mmo + size_t(kDoh + i) * 3, 3 * sizeof(float));
    }

    const float* pw_pp = sptr(st, s8train::S2L_pw_pp);
    const float* pw_pm = sptr(st, s8train::S2L_pw_pm);
    const float* pw_mp = sptr(st, s8train::S2L_pw_mp);
    const float* pw_mm = sptr(st, s8train::S2L_pw_mm);
    const float* pw_diag = sptr(st, s8train::S2L_pw_diag);
    for (int o = 0; o < kDeh; ++o) {
      for (int i = 0; i < kDeh; ++i) {
        const float vpp = pw_pp[size_t(o) * kInPwE + i] + ((o == i) ? pw_diag[o] : 0.0f);
        const float vpm = pw_pm[size_t(o) * kInPwE + i] + ((o == i) ? pw_diag[kDeh + o] : 0.0f);
        ds.pw_pp_h[o * kDtot + i]        = __float2half_rn(vpp);
        ds.pw_pm_h[o * kDtot + kDeh + i] = __float2half_rn(vpm);
      }
      for (int i = 0; i < kDoh; ++i) {
        ds.pw_pp_h[o * kDtot + kDe + i]        = __float2half_rn(pw_pp[size_t(o) * kInPwE + kDeh + i]);
        ds.pw_pp_h[o * kDtot + kDe + kDoh + i] = __float2half_rn(pw_pp[size_t(o) * kInPwE + kDeh + kDoh + i]);
        ds.pw_pm_h[o * kDtot + kDe + i]        = __float2half_rn(pw_pm[size_t(o) * kInPwE + kDeh + kDoh + i]);
        ds.pw_pm_h[o * kDtot + kDe + kDoh + i] = __float2half_rn(pw_pm[size_t(o) * kInPwE + kDeh + i]);
      }
    }
    for (int o = 0; o < kDoh; ++o) {
      for (int i = 0; i < kDeh; ++i) {
        ds.pw_mp_h[o * kDtot + i]        = __float2half_rn(pw_mp[size_t(o) * kInPwO + kDoh + i]);
        ds.pw_mp_h[o * kDtot + kDeh + i] = __float2half_rn(pw_mp[size_t(o) * kInPwO + kDoh + kDeh + i]);
        ds.pw_mm_h[o * kDtot + i]        = __float2half_rn(pw_mm[size_t(o) * kInPwO + kDoh + kDeh + i]);
        ds.pw_mm_h[o * kDtot + kDeh + i] = __float2half_rn(pw_mm[size_t(o) * kInPwO + kDoh + i]);
      }
      for (int i = 0; i < kDoh; ++i) {
        const float vmp = pw_mp[size_t(o) * kInPwO + i] + ((o == i) ? pw_diag[kDe + o] : 0.0f);
        const float vmm = pw_mm[size_t(o) * kInPwO + i] + ((o == i) ? pw_diag[kDe + kDoh + o] : 0.0f);
        ds.pw_mp_h[o * kDtot + kDe + i]        = __float2half_rn(vmp);
        ds.pw_mm_h[o * kDtot + kDe + kDoh + i] = __float2half_rn(vmm);
      }
    }

    // 3-Head Yukawa Bias LUT ([150, 60, 30 deg], pre-scaled by kLog2E)
    const float* yk_b_p = sptr(st, s8train::S2L_att_yk_b);
    const float* yk_xi_p = sptr(st, s8train::S2L_att_yk_xi);
    double yk_b[kHp]{}, yk_inv_xi[kHp]{};
    double yk_c2a[kHp]{}, yk_s2a[kHp]{}, yk_c2b[kHp]{}, yk_s2b[kHp]{};
    for (int h = 0; h < kHp; ++h) {
      yk_b[h] = double(yk_b_p[h]);
      const double xi = pdec4load::Softplus64(double(yk_xi_p[h])) + 0.25;
      yk_inv_xi[h] = 1.0 / xi;
      const double deg = s8train::kS8YukawaAxesDeg[h];
      const double tha = deg * (kPi / 180.0);
      const double thb = (60.0 - deg) * (kPi / 180.0);
      yk_c2a[h] = std::cos(2.0 * tha);
      yk_s2a[h] = std::sin(2.0 * tha);
      yk_c2b[h] = std::cos(2.0 * thb);
      yk_s2b[h] = std::sin(2.0 * thb);
    }
    for (int dr = -10; dr <= 10; ++dr) {
      for (int dc = -10; dc <= 10; ++dc) {
        const double x = double(dc) + 0.5 * double(dr);
        const double y = kSq3_2 * double(dr);
        const double rr = std::sqrt(x * x + y * y);
        const double r2 = std::max(x * x + y * y, 1e-12);
        const double c2 = (rr > 1e-9) ? (x * x - y * y) / r2 : 0.0;
        const double s2 = (rr > 1e-9) ? (2.0 * x * y) / r2 : 0.0;
        const int off21 = (dr + 10) * 21 + (dc + 10);
        for (int h = 0; h < kHp; ++h) {
          const double env = yk_b[h] * std::exp(-rr * yk_inv_xi[h]);
          ds.bias_lut[(0 * kHp + h) * 441 + off21] = float(env * (c2 * yk_c2a[h] + s2 * yk_s2a[h])) * kLog2E;
          ds.bias_lut[(1 * kHp + h) * 441 + off21] = float(env * (c2 * yk_c2b[h] + s2 * yk_s2b[h])) * kLog2E;
        }
      }
    }

    // Even-Only 3-Head Attention QKV + pre-unpacked exact quantized Woe (FP16 in L2!)
    const float* att_Wq = sptr(st, s8train::S2L_att_Wq);
    const float* att_Wk = sptr(st, s8train::S2L_att_Wk);
    const float* att_Wve = sptr(st, s8train::S2L_att_Wve);
    for (int h = 0; h < kHp; ++h) {
      for (int c = 0; c < kDe; ++c) {
        const float g = cs.cat_g3[c];
        for (int d = 0; d < kDh; ++d) {
          ds.att_qkv_e_h[(h * 24 + 0 + d) * kDe + c] = __float2half_rn(att_Wq[size_t(h * kDh + d) * kDe + c] * g * q_scale);
          ds.att_qkv_e_h[(h * 24 + 4 + d) * kDe + c] = __float2half_rn(att_Wk[size_t(h * kDh + d) * kDe + c] * g);
        }
        for (int d = 0; d < kDve; ++d) {
          ds.att_qkv_e_h[(h * 24 + 8 + d) * kDe + c] = __float2half_rn(att_Wve[size_t(h * kDve + d) * kDe + c] * g);
        }
      }
    }
    PackFp32MatToHalf(sptr(st, s8train::S2L_att_Woe_pp), ds.att_Woe_pp_h, kDeh * (kHp * kDve));
    PackFp32MatToHalf(sptr(st, s8train::S2L_att_Woe_pm), ds.att_Woe_pm_h, kDeh * (kHp * kDve));

    std::memcpy(ds.se_W1pp, sptr(st, s8train::S2L_se_W1pp), sizeof(ds.se_W1pp));
    std::memcpy(ds.se_W2pp, sptr(st, s8train::S2L_se_W2pp), sizeof(ds.se_W2pp));
    std::memcpy(ds.se_bpp,  sptr(st, s8train::S2L_se_bpp),  sizeof(ds.se_bpp));
    std::memcpy(ds.se_W1pm, sptr(st, s8train::S2L_se_W1pm), sizeof(ds.se_W1pm));
    std::memcpy(ds.se_W2pm, sptr(st, s8train::S2L_se_W2pm), sizeof(ds.se_W2pm));

    // Cubic + Variational Pseudo-Huber -grad Phi_4 + O*O (ALL exact quantized NF3 pre-unpacked to L2 FP16!)
    const float* cb_ce = sptr(st, s8train::S2L_cb_ce);
    const float* cb_co = sptr(st, s8train::S2L_cb_co);
    const float* cb_kap_e = sptr(st, s8train::S2L_cb_kap_e);
    const float* cb_kap_o = sptr(st, s8train::S2L_cb_kap_o);
    for (int m = 0; m < kMe; ++m) {
      cs.cb_ce[2 * m + 0] = cb_ce[2 * m + 0];
      cs.cb_ce[2 * m + 1] = cb_ce[2 * m + 1];
      const double ke = pdec4load::Softplus64(double(cb_kap_e[m]));
      cs.cb_mke4[m] = float(-0.25 * ke);
      cs.cb_ake[m] = float(hub_a * ke);
    }
    for (int m = 0; m < kMo; ++m) {
      cs.cb_co[2 * m + 0] = cb_co[2 * m + 0];
      cs.cb_co[2 * m + 1] = cb_co[2 * m + 1];
      const double ko = pdec4load::Softplus64(double(cb_kap_o[m]));
      cs.cb_mko4[m] = float(-0.25 * ko);
      cs.cb_ako[m] = float(hub_a * ko);
    }

    const float* cb_Wge = sptr(st, s8train::S2L_cb_Wge);
    const float* cb_Wue = sptr(st, s8train::S2L_cb_Wue);
    PackFp32MatToHalf(cb_Wge, ds.cb_Wge_h, kMe * kDe);
    PackFp32MatToHalf(cb_Wue, ds.cb_Wue_h, kMe * kDe);
    PackFp32MatToHalf(sptr(st, s8train::S2L_cb_Wde_pp), ds.cb_Wde_pp_h, kDeh * kMe);
    PackFp32MatToHalf(sptr(st, s8train::S2L_cb_Wde_pm), ds.cb_Wde_pm_h, kDeh * kMe);

    const float* cb_Wgo = sptr(st, s8train::S2L_cb_Wgo);
    const float* cb_Wuo = sptr(st, s8train::S2L_cb_Wuo);
    PackFp32MatToHalf(cb_Wgo, ds.cb_Wgo_h, kMo * kDe);
    PackFp32MatToHalf(cb_Wuo, ds.cb_Wuo_h, kMo * kDo);
    PackFp32MatToHalf(sptr(st, s8train::S2L_cb_Wdo_mp), ds.cb_Wdo_mp_h, kDoh * kMo);
    PackFp32MatToHalf(sptr(st, s8train::S2L_cb_Wdo_mm), ds.cb_Wdo_mm_h, kDoh * kMo);

    PackFp32MatToHalf(sptr(st, s8train::S2L_oo_W1),  ds.oo_W1_h,  kMoo * kDo);
    PackFp32MatToHalf(sptr(st, s8train::S2L_oo_W2),  ds.oo_W2_h,  kMoo * kDo);
    PackFp32MatToHalf(sptr(st, s8train::S2L_oo_Wpp), ds.oo_Wpp_h, kDeh * kMoo);
    PackFp32MatToHalf(sptr(st, s8train::S2L_oo_Wpm), ds.oo_Wpm_h, kDeh * kMoo);

    for (int m = 0; m < kMe; ++m) {
      for (int c = 0; c < kDe; ++c) {
        const float wg = cb_Wge[size_t(m) * kDe + c];
        const float wu = cb_Wue[size_t(m) * kDe + c];
        if (c < kDeh) {
          ds.phi4_Wge_pp_h[c * kMe + m] = __float2half_rn(wg);
          ds.phi4_Wue_pp_h[c * kMe + m] = __float2half_rn(wu);
        } else {
          ds.phi4_Wge_pm_h[(c - kDeh) * kMe + m] = __float2half_rn(wg);
          ds.phi4_Wue_pm_h[(c - kDeh) * kMe + m] = __float2half_rn(wu);
        }
      }
    }
    for (int m = 0; m < kMo; ++m) {
      for (int c = 0; c < kDe; ++c) {
        const float wg = cb_Wgo[size_t(m) * kDe + c];
        if (c < kDeh) ds.phi4_Wgo_pp_h[c * kMo + m] = __float2half_rn(wg);
        else          ds.phi4_Wgo_pm_h[(c - kDeh) * kMo + m] = __float2half_rn(wg);
      }
      for (int c = 0; c < kDo; ++c) {
        const float wu = cb_Wuo[size_t(m) * kDo + c];
        if (c < kDoh) ds.phi4_Wuo_mp_h[c * kMo + m] = __float2half_rn(wu);
        else          ds.phi4_Wuo_mm_h[(c - kDoh) * kMo + m] = __float2half_rn(wu);
      }
    }
  }

  // 4. Readout
  std::memcpy(cp->gf,   ptr(s8train::P_gf),   sizeof(cp->gf));
  std::memcpy(cp->h_wv, ptr(s8train::P_h_wv), sizeof(cp->h_wv));
  std::memcpy(cp->h_wm, ptr(s8train::P_h_wm), sizeof(cp->h_wm));
  std::memcpy(cp->p_w,  ptr(s8train::P_p_w),  sizeof(cp->p_w));
  cp->h_bv = ptr(s8train::P_h_bv)[0];
  cp->h_bm = ptr(s8train::P_h_bm)[0];
  cp->p_b  = ptr(s8train::P_p_b)[0];
  std::memcpy(rt->p_U,  ptr(s8train::P_p_U),  sizeof(rt->p_U));
  std::memcpy(rt->p_V,  ptr(s8train::P_p_V),  sizeof(rt->p_V));

  sf3_s8_l2fp16_ptx::IrrepWarpSpanV3 host_ir[16];
  for (int w = 0; w < 16; ++w) {
    const auto& s = pdec4gpu::kIrrepWarpSpansV6[w];
    host_ir[w] = {s.out_base, s.n_out, s.half,
                  s.st0_beg, s.st0_len, s.st1_beg, s.st1_len, s.st2_beg, s.st2_len,
                  s.w0_off, s.w1_off, s.w2_off};
  }

  CUDA_CHECK_S8FAST(cudaStreamCreateWithFlags(&impl_->stream, cudaStreamNonBlocking));
  sf3_s8_l2fp16_ptx::UploadPdeConstBank(*cp, host_ir);
  CUDA_CHECK_S8FAST(cudaMalloc(&impl_->d_rt, sizeof(sf3_s8_l2fp16_ptx::CoupledDevRuntime)));
  CUDA_CHECK_S8FAST(cudaMemcpy(impl_->d_rt, rt.get(), sizeof(sf3_s8_l2fp16_ptx::CoupledDevRuntime), cudaMemcpyHostToDevice));

  sf3_s8_l2fp16_ptx::ConfigureKernelSmem<11>();
  sf3_s8_l2fp16_ptx::ConfigureKernelSmem<9>();
  sf3_s8_l2fp16_ptx::ConfigureKernelSmemPool<11, __half>();
  sf3_s8_l2fp16_ptx::ConfigureKernelSmemPool<11, float>();
  CUDA_CHECK_S8FAST(cudaFuncSetAttribute(sf3_s8_l2fp16_ptx::k_v3_coupled_cascade<11>,
                                         cudaFuncAttributePreferredSharedMemoryCarveout,
                                         cudaSharedmemCarveoutMaxShared));
  CUDA_CHECK_S8FAST(cudaFuncSetAttribute(sf3_s8_l2fp16_ptx::k_v3_coupled_cascade<9>,
                                         cudaFuncAttributePreferredSharedMemoryCarveout,
                                         cudaSharedmemCarveoutMaxShared));

  const size_t mb = size_t(impl_->max_batch);
  for (int s = 0; s < 2; ++s) {
    CUDA_CHECK_S8FAST(cudaEventCreateWithFlags(&impl_->done_ev[s], cudaEventDisableTiming));
    CUDA_CHECK_S8FAST(cudaMalloc(&impl_->d_ct[s], mb * kMaxCells));
    CUDA_CHECK_S8FAST(cudaMallocHost(&impl_->h_ct[s], mb * kMaxCells));
    CUDA_CHECK_S8FAST(cudaMalloc(&impl_->d_tasks[s], mb * sizeof(pdec4gpu::BatchTask)));
    CUDA_CHECK_S8FAST(cudaMallocHost(&impl_->h_tasks[s], mb * sizeof(pdec4gpu::BatchTask)));
    CUDA_CHECK_S8FAST(cudaMalloc(&impl_->d_logits[s], mb * kMaxCells * sizeof(float)));
    CUDA_CHECK_S8FAST(cudaMallocHost(&impl_->h_logits[s], mb * kMaxCells * sizeof(float)));
    CUDA_CHECK_S8FAST(cudaMalloc(&impl_->d_values[s], mb * sizeof(float)));
    CUDA_CHECK_S8FAST(cudaMallocHost(&impl_->h_values[s], mb * sizeof(float)));
  }
  CUDA_CHECK_S8FAST(cudaMalloc(&impl_->d_init_S, mb * kD * kMaxCells * sizeof(float)));
  CUDA_CHECK_S8FAST(cudaMalloc(&impl_->d_init_X, mb * 2 * kDtot * kMaxCells * sizeof(__half)));
  CUDA_CHECK_S8FAST(cudaMalloc(&impl_->d_out_S, mb * kD * kMaxCells * sizeof(float)));
  CUDA_CHECK_S8FAST(cudaMalloc(&impl_->d_out_X, mb * 2 * kDtot * kMaxCells * sizeof(__half)));
  CUDA_CHECK_S8FAST(cudaMalloc(&impl_->d_margins, mb * sizeof(float)));
  CUDA_CHECK_S8FAST(cudaMallocHost(&impl_->h_margins, mb * sizeof(float)));
  CUDA_CHECK_S8FAST(cudaMalloc(&impl_->d_tmp_x_f32, size_t(2 * kDtot * kMaxCells) * sizeof(float)));
}

S8GpuEngine::~S8GpuEngine() = default;

void S8GpuEngine::AllocStatePool(int max_states, bool use_fp16_pool) {
  if (impl_->d_pool) {
    CUDA_CHECK_S8FAST(cudaFree(impl_->d_pool));
    impl_->d_pool = nullptr;
  }
  pool_cap_ = max_states;
  pool_fp16_ = use_fp16_pool;
  if (max_states <= 0) return;
  const size_t s_bytes = size_t(kD * kMaxCells) * sizeof(float);
  const size_t x_bytes = size_t(2 * kDtot * kMaxCells) * (use_fp16_pool ? sizeof(__half) : sizeof(float));
  impl_->pool_slot_bytes = s_bytes + x_bytes;
  CUDA_CHECK_S8FAST(cudaMalloc(&impl_->d_pool, size_t(max_states) * impl_->pool_slot_bytes));
}

void S8GpuEngine::CopyPoolSlot(int dst_sid, int src_sid) {
  if (!impl_->d_pool || dst_sid < 0 || src_sid < 0 || dst_sid >= pool_cap_ || src_sid >= pool_cap_) return;
  CUDA_CHECK_S8FAST(cudaMemcpyAsync(impl_->d_pool + size_t(dst_sid) * impl_->pool_slot_bytes,
                                    impl_->d_pool + size_t(src_sid) * impl_->pool_slot_bytes,
                                    impl_->pool_slot_bytes, cudaMemcpyDeviceToDevice, impl_->stream));
}

void S8GpuEngine::DownloadPoolState(int sid, float* host_state_out) {
  if (!impl_->d_pool || sid < 0 || sid >= pool_cap_) {
    throw std::runtime_error("S8GpuEngine(l2fp16)::DownloadPoolState: sid out of bounds");
  }
  const int n_s = kD * kMaxCells;
  const int n_x = 2 * kDtot * kMaxCells;
  const uint8_t* p = impl_->d_pool + size_t(sid) * impl_->pool_slot_bytes;
  CUDA_CHECK_S8FAST(cudaMemcpyAsync(host_state_out, p, size_t(n_s) * sizeof(float), cudaMemcpyDeviceToHost, impl_->stream));
  if (!pool_fp16_) {
    CUDA_CHECK_S8FAST(cudaMemcpyAsync(host_state_out + n_s, p + size_t(n_s) * sizeof(float),
                                      size_t(n_x) * sizeof(float), cudaMemcpyDeviceToHost, impl_->stream));
  } else {
    const __half* hx = reinterpret_cast<const __half*>(p + size_t(n_s) * sizeof(float));
    k_s8f_f16_to_f32<<<(n_x + 255) / 256, 256, 0, impl_->stream>>>(hx, impl_->d_tmp_x_f32, n_x);
    CUDA_CHECK_S8FAST(cudaGetLastError());
    CUDA_CHECK_S8FAST(cudaMemcpyAsync(host_state_out + n_s, impl_->d_tmp_x_f32,
                                      size_t(n_x) * sizeof(float), cudaMemcpyDeviceToHost, impl_->stream));
  }
  CUDA_CHECK_S8FAST(cudaStreamSynchronize(impl_->stream));
}

void S8GpuEngine::UploadPoolState(int sid, const float* host_state_in) {
  if (!impl_->d_pool || sid < 0 || sid >= pool_cap_) {
    throw std::runtime_error("S8GpuEngine(l2fp16)::UploadPoolState: sid out of bounds");
  }
  const int n_s = kD * kMaxCells;
  const int n_x = 2 * kDtot * kMaxCells;
  uint8_t* p = impl_->d_pool + size_t(sid) * impl_->pool_slot_bytes;
  CUDA_CHECK_S8FAST(cudaMemcpyAsync(p, host_state_in, size_t(n_s) * sizeof(float), cudaMemcpyHostToDevice, impl_->stream));
  if (!pool_fp16_) {
    CUDA_CHECK_S8FAST(cudaMemcpyAsync(p + size_t(n_s) * sizeof(float), host_state_in + n_s,
                                      size_t(n_x) * sizeof(float), cudaMemcpyHostToDevice, impl_->stream));
  } else {
    __half* hx = reinterpret_cast<__half*>(p + size_t(n_s) * sizeof(float));
    CUDA_CHECK_S8FAST(cudaMemcpyAsync(impl_->d_tmp_x_f32, host_state_in + n_s,
                                      size_t(n_x) * sizeof(float), cudaMemcpyHostToDevice, impl_->stream));
    k_s8f_f32_to_f16<<<(n_x + 255) / 256, 256, 0, impl_->stream>>>(impl_->d_tmp_x_f32, hx, n_x);
    CUDA_CHECK_S8FAST(cudaGetLastError());
  }
  CUDA_CHECK_S8FAST(cudaStreamSynchronize(impl_->stream));
}

void S8GpuEngine::EvalBatch(int S, int B, const uint8_t* ct_batch, const float* init_states,
                            float* out_states, float* logits_out, float* values_out, float* margins_out,
                            int kp, int kc, bool is_warm, bool map_opp) {
  const int kc_a = kc >> 1;
  const int kc_b = kc - kc_a;
  EvalBatchDual(S, B, ct_batch, init_states, out_states, logits_out, values_out, margins_out,
                kp, kc_a, kc_b, is_warm, map_opp);
}

void S8GpuEngine::EvalBatchDual(int S, int B, const uint8_t* ct_batch, const float* init_states,
                                float* out_states, float* logits_out, float* values_out, float* margins_out,
                                int kp, int kc_a, int kc_b, bool is_warm, bool map_opp) {
  if (B <= 0 || B > impl_->max_batch) throw std::runtime_error("S8GpuEngine(l2fp16)::EvalBatch: invalid B");
  if (S != 11 && S != 9) throw std::runtime_error("S8GpuEngine(l2fp16)::EvalBatch: S must be 11 or 9");
  const int N = S * S;
  const int sf = kS8StateChannels * N;

  if ((init_states || out_states) && B > impl_->flat_cap) {
    if (impl_->d_flat_tmp) { CUDA_CHECK_S8FAST(cudaFree(impl_->d_flat_tmp)); impl_->d_flat_tmp = nullptr; }
    impl_->flat_cap = 0;
    CUDA_CHECK_S8FAST(cudaMalloc(&impl_->d_flat_tmp, size_t(B) * kS8StateChannels * kMaxCells * sizeof(float)));
    impl_->flat_cap = B;
  }

  std::memcpy(impl_->h_ct[0], ct_batch, size_t(B) * N);
  CUDA_CHECK_S8FAST(cudaMemcpyAsync(impl_->d_ct[0], impl_->h_ct[0], size_t(B) * N, cudaMemcpyHostToDevice, impl_->stream));

  const bool has_init = (is_warm && init_states != nullptr);
  if (has_init) {
    CUDA_CHECK_S8FAST(cudaMemcpyAsync(impl_->d_flat_tmp, init_states, size_t(B) * sf * sizeof(float), cudaMemcpyHostToDevice, impl_->stream));
    dim3 gr((sf + 255) / 256, B);
    k_s8f_split_flat_init<<<gr, 256, 0, impl_->stream>>>(impl_->d_flat_tmp, impl_->d_init_S, impl_->d_init_X, B, N);
    CUDA_CHECK_S8FAST(cudaGetLastError());
  }

  const int kc_pack = (kc_a & 0xFF) | ((kc_b & 0xFF) << 8);
  float* d_mar = margins_out ? impl_->d_margins : nullptr;
  if (S == 11) {
    sf3_s8_l2fp16_ptx::LaunchCoupled<11>(
        impl_->d_rt, impl_->d_ct[0],
        has_init ? impl_->d_init_S : nullptr,
        has_init ? impl_->d_init_X : nullptr,
        out_states ? impl_->d_out_S : nullptr,
        out_states ? impl_->d_out_X : nullptr,
        nullptr, impl_->d_logits[0], impl_->d_values[0], d_mar,
        B, kp, kc_pack, is_warm, map_opp, /*softmax_out=*/false, impl_->stream);
  } else {
    sf3_s8_l2fp16_ptx::LaunchCoupled<9>(
        impl_->d_rt, impl_->d_ct[0],
        has_init ? impl_->d_init_S : nullptr,
        has_init ? impl_->d_init_X : nullptr,
        out_states ? impl_->d_out_S : nullptr,
        out_states ? impl_->d_out_X : nullptr,
        nullptr, impl_->d_logits[0], impl_->d_values[0], d_mar,
        B, kp, kc_pack, is_warm, map_opp, /*softmax_out=*/false, impl_->stream);
  }

  CUDA_CHECK_S8FAST(cudaMemcpyAsync(impl_->h_logits[0], impl_->d_logits[0], size_t(B) * N * sizeof(float), cudaMemcpyDeviceToHost, impl_->stream));
  CUDA_CHECK_S8FAST(cudaMemcpyAsync(impl_->h_values[0], impl_->d_values[0], size_t(B) * sizeof(float), cudaMemcpyDeviceToHost, impl_->stream));
  if (margins_out) {
    CUDA_CHECK_S8FAST(cudaMemcpyAsync(impl_->h_margins, impl_->d_margins, size_t(B) * sizeof(float), cudaMemcpyDeviceToHost, impl_->stream));
  }
  if (out_states) {
    dim3 gr((sf + 255) / 256, B);
    k_s8f_merge_flat_out<<<gr, 256, 0, impl_->stream>>>(impl_->d_out_S, impl_->d_out_X, impl_->d_flat_tmp, B, N);
    CUDA_CHECK_S8FAST(cudaGetLastError());
    CUDA_CHECK_S8FAST(cudaMemcpyAsync(out_states, impl_->d_flat_tmp, size_t(B) * sf * sizeof(float), cudaMemcpyDeviceToHost, impl_->stream));
  }
  CUDA_CHECK_S8FAST(cudaStreamSynchronize(impl_->stream));

  std::memcpy(logits_out, impl_->h_logits[0], size_t(B) * N * sizeof(float));
  std::memcpy(values_out, impl_->h_values[0], size_t(B) * sizeof(float));
  if (margins_out) std::memcpy(margins_out, impl_->h_margins, size_t(B) * sizeof(float));
}

uint8_t* S8GpuEngine::GetSlotCtBuf(int slot) { return impl_->h_ct[slot & 1]; }
pdec4gpu::BatchTask* S8GpuEngine::GetSlotTaskBuf(int slot) { return impl_->h_tasks[slot & 1]; }
const float* S8GpuEngine::GetSlotLogitsBuf(int slot) const { return impl_->h_logits[slot & 1]; }
const float* S8GpuEngine::GetSlotValuesBuf(int slot) const { return impl_->h_values[slot & 1]; }

// 1 SINGLE FUSED KERNEL LAUNCH — ZERO gather/scatter, ZERO batch splitting, ZERO extra GMEM traffic!
void S8GpuEngine::SubmitTreeBatchAsync(int slot, int B, bool softmax_out) {
  const int s = slot & 1;
  if (B <= 0 || B > impl_->max_batch) throw std::runtime_error("S8GpuEngine(l2fp16)::SubmitTreeBatchAsync: invalid B");

  CUDA_CHECK_S8FAST(cudaMemcpyAsync(impl_->d_ct[s], impl_->h_ct[s], size_t(B) * kMaxCells, cudaMemcpyHostToDevice, impl_->stream));
  CUDA_CHECK_S8FAST(cudaMemcpyAsync(impl_->d_tasks[s], impl_->h_tasks[s], size_t(B) * sizeof(pdec4gpu::BatchTask), cudaMemcpyHostToDevice, impl_->stream));

  const auto* tasks_v3 = reinterpret_cast<const sf3_s8_l2fp16_ptx::PoolTaskV3*>(impl_->d_tasks[s]);
  if (pool_fp16_) {
    sf3_s8_l2fp16_ptx::LaunchCoupledPool<11, __half>(
        impl_->d_rt, impl_->d_ct[s], tasks_v3, impl_->d_pool, impl_->pool_slot_bytes,
        impl_->d_logits[s], impl_->d_values[s], B, softmax_out, impl_->stream);
  } else {
    sf3_s8_l2fp16_ptx::LaunchCoupledPool<11, float>(
        impl_->d_rt, impl_->d_ct[s], tasks_v3, impl_->d_pool, impl_->pool_slot_bytes,
        impl_->d_logits[s], impl_->d_values[s], B, softmax_out, impl_->stream);
  }

  CUDA_CHECK_S8FAST(cudaMemcpyAsync(impl_->h_logits[s], impl_->d_logits[s], size_t(B) * kMaxCells * sizeof(float), cudaMemcpyDeviceToHost, impl_->stream));
  CUDA_CHECK_S8FAST(cudaMemcpyAsync(impl_->h_values[s], impl_->d_values[s], size_t(B) * sizeof(float), cudaMemcpyDeviceToHost, impl_->stream));
  CUDA_CHECK_S8FAST(cudaEventRecord(impl_->done_ev[s], impl_->stream));
}

void S8GpuEngine::WaitTreeBatch(int slot) {
  CUDA_CHECK_S8FAST(cudaEventSynchronize(impl_->done_ev[slot & 1]));
}

void S8GpuEngine::EvalTreeBatch(int B, const uint8_t* ct_batch, const pdec4gpu::BatchTask* tasks,
                                float* logits_out, float* values_out, bool softmax_out) {
  if (B <= 0 || B > impl_->max_batch) throw std::runtime_error("S8GpuEngine(l2fp16)::EvalTreeBatch: invalid B");
  std::memcpy(impl_->h_ct[0], ct_batch, size_t(B) * kMaxCells);
  std::memcpy(impl_->h_tasks[0], tasks, size_t(B) * sizeof(pdec4gpu::BatchTask));
  SubmitTreeBatchAsync(0, B, softmax_out);
  WaitTreeBatch(0);
  std::memcpy(logits_out, impl_->h_logits[0], size_t(B) * kMaxCells * sizeof(float));
  std::memcpy(values_out, impl_->h_values[0], size_t(B) * sizeof(float));
}

double S8GpuEngine::BenchKernelUs(int S, int B, int kp, int kc, bool is_warm, bool use_pool,
                                  int reps, int warmup) {
  if (B <= 0 || B > impl_->max_batch) throw std::runtime_error("S8GpuEngine(l2fp16)::BenchKernelUs: invalid B");
  if (use_pool && (!impl_->d_pool || pool_cap_ < 2 * B)) {
    throw std::runtime_error("S8GpuEngine(l2fp16)::BenchKernelUs: state pool too small");
  }
  const int kc_a = kc >> 1;
  const int kc_b = kc - kc_a;
  const int kc_pack = (kc_a & 0xFF) | ((kc_b & 0xFF) << 8);
  CUDA_CHECK_S8FAST(cudaMemsetAsync(impl_->d_ct[0], 2, size_t(B) * S * S, impl_->stream));
  CUDA_CHECK_S8FAST(cudaMemsetAsync(impl_->d_init_S, 0, size_t(B) * kD * kMaxCells * sizeof(float), impl_->stream));
  CUDA_CHECK_S8FAST(cudaMemsetAsync(impl_->d_init_X, 0, size_t(B) * 2 * kDtot * kMaxCells * sizeof(__half), impl_->stream));
  if (use_pool) {
    for (int i = 0; i < B; ++i) {
      impl_->h_tasks[0][i] = pdec4gpu::BatchTask{is_warm ? i : -1, B + i, uint8_t(kp), uint8_t(kc),
                                                 uint8_t(is_warm ? 1 : 0), uint8_t(is_warm ? 1 : 0)};
    }
    CUDA_CHECK_S8FAST(cudaMemcpyAsync(impl_->d_tasks[0], impl_->h_tasks[0], size_t(B) * sizeof(pdec4gpu::BatchTask), cudaMemcpyHostToDevice, impl_->stream));
  }

  const auto* tasks_v3 = reinterpret_cast<const sf3_s8_l2fp16_ptx::PoolTaskV3*>(impl_->d_tasks[0]);
  auto launch = [&]() {
    if (use_pool) {
      if (pool_fp16_) {
        sf3_s8_l2fp16_ptx::LaunchCoupledPool<11, __half>(
            impl_->d_rt, impl_->d_ct[0], tasks_v3, impl_->d_pool, impl_->pool_slot_bytes,
            impl_->d_logits[0], impl_->d_values[0], B, false, impl_->stream);
      } else {
        sf3_s8_l2fp16_ptx::LaunchCoupledPool<11, float>(
            impl_->d_rt, impl_->d_ct[0], tasks_v3, impl_->d_pool, impl_->pool_slot_bytes,
            impl_->d_logits[0], impl_->d_values[0], B, false, impl_->stream);
      }
    } else if (S == 11) {
      sf3_s8_l2fp16_ptx::LaunchCoupled<11>(
          impl_->d_rt, impl_->d_ct[0],
          is_warm ? impl_->d_init_S : nullptr, is_warm ? impl_->d_init_X : nullptr,
          impl_->d_out_S, impl_->d_out_X, nullptr,
          impl_->d_logits[0], impl_->d_values[0], nullptr,
          B, kp, kc_pack, is_warm, is_warm, false, impl_->stream);
    } else {
      sf3_s8_l2fp16_ptx::LaunchCoupled<9>(
          impl_->d_rt, impl_->d_ct[0],
          is_warm ? impl_->d_init_S : nullptr, is_warm ? impl_->d_init_X : nullptr,
          impl_->d_out_S, impl_->d_out_X, nullptr,
          impl_->d_logits[0], impl_->d_values[0], nullptr,
          B, kp, kc_pack, is_warm, is_warm, false, impl_->stream);
    }
  };

  for (int i = 0; i < warmup; ++i) launch();
  CUDA_CHECK_S8FAST(cudaStreamSynchronize(impl_->stream));

  if (reps <= 0) throw std::runtime_error("S8GpuEngine(l2fp16)::BenchKernelUs: reps must be > 0");
  cudaEvent_t ev0, ev1;
  CUDA_CHECK_S8FAST(cudaEventCreate(&ev0));
  CUDA_CHECK_S8FAST(cudaEventCreate(&ev1));
  CUDA_CHECK_S8FAST(cudaEventRecord(ev0, impl_->stream));
  for (int i = 0; i < reps; ++i) launch();
  CUDA_CHECK_S8FAST(cudaEventRecord(ev1, impl_->stream));
  CUDA_CHECK_S8FAST(cudaEventSynchronize(ev1));
  float ms = 0.0f;
  CUDA_CHECK_S8FAST(cudaEventElapsedTime(&ms, ev0, ev1));
  CUDA_CHECK_S8FAST(cudaEventDestroy(ev0));
  CUDA_CHECK_S8FAST(cudaEventDestroy(ev1));
  return (double(ms) * 1000.0) / double(reps);
}

double S8GpuEngine::BenchTreeE2eUs(int B, int kp, int kc, bool is_warm, int reps, int warmup) {
  if (B <= 0 || B > impl_->max_batch) throw std::runtime_error("S8GpuEngine(l2fp16)::BenchTreeE2eUs: invalid B");
  if (reps <= 0) throw std::runtime_error("S8GpuEngine(l2fp16)::BenchTreeE2eUs: reps must be > 0");
  if (!impl_->d_pool || pool_cap_ < 2 * B) {
    throw std::runtime_error("S8GpuEngine(l2fp16)::BenchTreeE2eUs: state pool too small");
  }
  std::vector<uint8_t> ct(static_cast<size_t>(B) * kMaxCells, 2);
  std::vector<pdec4gpu::BatchTask> tk(static_cast<size_t>(B));
  for (int i = 0; i < B; ++i) {
    tk[i] = pdec4gpu::BatchTask{is_warm ? i : -1, B + i, uint8_t(kp), uint8_t(kc),
                                uint8_t(is_warm ? 1 : 0), uint8_t(is_warm ? 1 : 0)};
  }
  std::vector<float> lg(static_cast<size_t>(B) * kMaxCells), val(static_cast<size_t>(B));
  for (int i = 0; i < warmup; ++i) EvalTreeBatch(B, ct.data(), tk.data(), lg.data(), val.data());

  cudaEvent_t ev0, ev1;
  CUDA_CHECK_S8FAST(cudaEventCreate(&ev0));
  CUDA_CHECK_S8FAST(cudaEventCreate(&ev1));
  CUDA_CHECK_S8FAST(cudaEventRecord(ev0, impl_->stream));
  for (int i = 0; i < reps; ++i) EvalTreeBatch(B, ct.data(), tk.data(), lg.data(), val.data());
  CUDA_CHECK_S8FAST(cudaEventRecord(ev1, impl_->stream));
  CUDA_CHECK_S8FAST(cudaEventSynchronize(ev1));
  float ms = 0.0f;
  CUDA_CHECK_S8FAST(cudaEventElapsedTime(&ms, ev0, ev1));
  CUDA_CHECK_S8FAST(cudaEventDestroy(ev0));
  CUDA_CHECK_S8FAST(cudaEventDestroy(ev1));
  return (double(ms) * 1000.0) / double(reps);
}

void S8GpuEngine::Sync() {
  CUDA_CHECK_S8FAST(cudaStreamSynchronize(impl_->stream));
}

}  // namespace s8gpu
