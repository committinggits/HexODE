#pragma once
// =============================================================================
// pdec_v4_loader.h -- Exact bit-compatible loader for PDEC1 v4 checkpoints
//   (R0/R1/R2/R4_r1_r2/R4_champ: 4-scalar Yukawa attention, 30°/120° crystal DM,
//    irreducible C2 x sigma PDE packing, Rank-8 shear Q^T K dh=2, decoupled
//    contractive damping eta/dt_c, pure cubic zero-SiLU Catcher).
//
// Unpacks PDEC1 version=4 binary directly into pdec3::Model + Yukawa metadata,
// so pdec3fast::PdecV3FastEvaluator runs BOTH v3 and v4 at 100% AVX2/FMA speed!
// =============================================================================
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "pdec_v3_ref.h"

namespace pdec4load {

struct V4Meta {
  bool is_v4 = false;
  int crystal_dm = 0;
  int pack_pde_A = 0;
  int yukawa_attn = 0;
  int damped_catcher = 0;
  int val_pol_pool = 0;     // cfg[38]: 0 = standard Z (99), 1 = Z + pol_pool(e, |o|, H, p_max) (157 / 309)
  int drop_fl = 0;          // cfg[39]: 1 = no fl_* stencils, narrower pw_*
  int drop_c0 = 0;          // cfg[40]: 1 = cb_ce/cb_co store [c1, c2] only (c0 == 0)
  int diag_dw_pw = 0;       // cfg[41]: 1 = explicit diagonal diffusion pw_diag[Dtot] (folded into pw_*)
  int se_pm_r = 0;          // cfg[42]: >0 = factorized SE_Wpm (se_W1pm[r,De_h], se_W2pm[De_h,r])
  int dead_rd_pruned = 0;   // cfg[43]: 1 = pruned value readout Z_val = 2*De ([mean_e, pol_e])
  int exact_grad_phi4 = 0;  // cfg[44]: 1 = Strip-4 exact 2-term variational -grad Phi_4(x_e, x_o)
  int lg4_explicit = 0;     // cfg[45]: 1 = Strip-3 explicit -W_ue^T diag(lam_e) h_e
  int router_pure_quad = 0; // cfg[46] bit 0: 1 = cb_ce/cb_co 1D FP16 (c0=c2=0 in router; 100% quartic in -grad Phi_4)
  int drop_att_vo_odd = 0;  // cfg[46] bit 1: 1 = Attn_VO_odd dropped (dvo=0, trimmed cat_g3/ls3 [De])
  int se_phys_thermostat = 0; // cfg[46] bit 2: 1 = se_W1pp [se_r, f_phys_tot] reading 40 macroscopic physical scalars
  int phi4_huber = 0;       // cfg[46] bit 3: 1 = Strip-6 exact variational Pseudo-Huber -grad Phi_4^Huber
  int dual_stage_catcher = 0; // cfg[46] bit 4: 1 = Strip-7 Dual-Stage (2 untied 49-tensor Catcher stages)
  int f_phys_tot = 0;       // cfg[47]: 40 when se_phys_thermostat=1, else 0
  int nf4_group_size = 0;   // cfg[48]: flat NF4 group size (32 or 16; 0 on pure INT8)
  int s2_quant_mode = 0;    // cfg[49]: 0 = INT8, 1 = Dettmers QLoRA NF4 (kind == 3)
  int n_cat_stages = 1;     // cfg[50]: 2 on Strip-7 Dual-Stage, 1 otherwise
  int K_2a = 0, K_2b = 0;   // cfg[51..52]: cold tick split (4, 4) on Strip-7
  int Kw_2a = 0, Kw_2b = 0; // cfg[53..54]: warm tick split (1, 1) on Strip-7
  float ls2_cap = 0.0f;     // fc[3]: >0 = smooth Lyapunov guard s2 = cap * tanh((dt_c * ls2) / cap)
  float phi4_huber_a = 0.0f; // fc[4]: Pseudo-Huber curvature parameter a (0.05f on Strip 6/7)
  int n_payload_bytes = 0;  // exact stored tensor payload bytes (excluding file/tensor headers)
  int n_nf4_tensors = 0;    // count of kind == 3 QLoRA NF4 tensors loaded
  std::vector<float> att_yk_b;
  std::vector<float> att_yk_xi;
  std::vector<float> se_W1pm;
  std::vector<float> se_W2pm;
  std::vector<float> cb_lam_e;
  std::vector<float> cb_kap_e;
  std::vector<float> cb_kap_o;

  // Additional untied Catcher stages (Stage 2B on Strip-7 Dual-Stage; empty on single-stage models!)
  struct Stage2Raw {
    std::vector<float> cat_teth, cat_alpha;
    std::vector<float> cat_g1, dw_pp, dw_pm, dw_mp, dw_mm, fl_pp, fl_pm, fl_mp, fl_mm;
    std::vector<float> dr_mp_e, dr_mm_e, dr_mp_o, dr_mm_o, pw_pp, pw_pm, pw_mp, pw_mm, ls1;
    std::vector<float> cat_g3, att_Wq, att_Wk, att_Wve, att_Wvo, att_Woe_pp, att_Woe_pm, att_Woo_mp, att_Woo_mm;
    std::vector<float> att_cmp_e, att_cmp_o, att_yk_b, att_yk_xi, ls3;
    std::vector<float> cat_g2, se_W1pp, se_W2pp, se_Wpp, se_bpp, se_Wpm, se_W1pm, se_W2pm;
    std::vector<float> cb_Wge, cb_Wue, cb_ce, cb_lam_e, cb_Wde_pp, cb_Wde_pm;
    std::vector<float> cb_Wgo, cb_Wuo, cb_co, cb_Wdo_mp, cb_Wdo_mm;
    std::vector<float> oo_W1, oo_W2, oo_Wpp, oo_Wpm, ls2;
    std::vector<float> cb_kap_e, cb_kap_o;
  };
  std::vector<Stage2Raw> extra_stages;
};

// Exact 16-level Dettmers QLoRA NF4 codebook in [-1, +1] matching peel_log/strip6/nf4_quant.py bit-for-bit!
static constexpr float kQloraNf4Lut[16] = {
    -1.0f,
    -0.6961928009986877f,
    -0.5250730514526367f,
    -0.39491748809814453f,
    -0.28444138169288635f,
    -0.18477343022823334f,
    -0.09105003625154495f,
    0.0f,
    0.07958029955625534f,
    0.16093020141124725f,
    0.24611230194568634f,
    0.33791524171829224f,
    0.44070982933044434f,
    0.5626170039176941f,
    0.7229568362236023f,
    1.0f,
};

static inline double Softplus64(double x) {
  return (x > 20.0) ? x : std::log1p(std::exp(x));
}

static inline double Sigmoid64(double x) {
  return 1.0 / (1.0 + std::exp(-x));
}

// Build exact orthonormal spin irrep matrix Q [D x D] matching pdec_v4.py::build_spin_irrep_Q
static inline std::vector<double> BuildSpinIrrepQ(int Hs) {
  const int P = Hs / 2, D = 3 * Hs;
  const double inv_s2 = 0.70710678118654752440;
  std::vector<double> Q(size_t(D) * D, 0.0);
  int row = 0;
  for (int k = 0; k < P; ++k) {
    const int a = 2 * k, b = 2 * k + 1;
    Q[size_t(row) * D + 3 * a + 2] = inv_s2;
    Q[size_t(row) * D + 3 * b + 2] = -inv_s2;
    ++row;
  }
  for (int k = 0; k < P; ++k) {
    const int a = 2 * k, b = 2 * k + 1;
    Q[size_t(row) * D + 3 * a + 2] = inv_s2;
    Q[size_t(row) * D + 3 * b + 2] = inv_s2;
    ++row;
  }
  for (int k = 0; k < P; ++k) {
    const int a = 2 * k, b = 2 * k + 1;
    Q[size_t(row) * D + 3 * a + 0] = inv_s2;
    Q[size_t(row) * D + 3 * b + 1] = inv_s2;
    ++row;
    Q[size_t(row) * D + 3 * a + 1] = inv_s2;
    Q[size_t(row) * D + 3 * b + 0] = inv_s2;
    ++row;
  }
  for (int k = 0; k < P; ++k) {
    const int a = 2 * k, b = 2 * k + 1;
    Q[size_t(row) * D + 3 * a + 0] = inv_s2;
    Q[size_t(row) * D + 3 * b + 1] = -inv_s2;
    ++row;
    Q[size_t(row) * D + 3 * a + 1] = inv_s2;
    Q[size_t(row) * D + 3 * b + 0] = -inv_s2;
    ++row;
  }
  return Q;
}

static inline std::vector<double> QtMQ(const std::vector<double>& Q, const std::vector<double>& M, int D) {
  std::vector<double> T(size_t(D) * D, 0.0), Out(size_t(D) * D, 0.0);
  // T = M @ Q
  for (int i = 0; i < D; ++i)
    for (int k = 0; k < D; ++k) {
      const double mik = M[size_t(i) * D + k];
      if (mik == 0.0) continue;
      for (int j = 0; j < D; ++j) T[size_t(i) * D + j] += mik * Q[size_t(k) * D + j];
    }
  // Out = Q^T @ T
  for (int i = 0; i < D; ++i)
    for (int k = 0; k < D; ++k) {
      const double qki = Q[size_t(k) * D + i];
      if (qki == 0.0) continue;
      for (int j = 0; j < D; ++j) Out[size_t(i) * D + j] += qki * T[size_t(k) * D + j];
    }
  return Out;
}

static inline void UnpackSymBlock(const std::vector<float>& v, int n, int r0, int c0,
                                  std::vector<double>& M, int D) {
  int idx = 0;
  for (int r = 0; r < n; ++r) {
    for (int c = r; c < n; ++c) {
      const double val = double(v[idx++]);
      M[size_t(r0 + r) * D + (c0 + c)] = val;
      M[size_t(r0 + c) * D + (c0 + r)] = val;
    }
  }
}

static inline std::vector<double> AssembleSymC2(const std::vector<double>& Q, int P, int D,
                                                const std::vector<float>& vEE, const std::vector<float>& vOO) {
  std::vector<double> M(size_t(D) * D, 0.0);
  UnpackSymBlock(vEE, 2 * P, 0, 0, M, D);
  UnpackSymBlock(vOO, 4 * P, 2 * P, 2 * P, M, D);
  return QtMQ(Q, M, D);
}

static inline std::vector<double> AssembleSymC2S(const std::vector<double>& Q, int P, int D,
                                                 const std::vector<float>& vpp, const std::vector<float>& vpm,
                                                 const std::vector<float>& vmp, const std::vector<float>& vmm) {
  std::vector<double> M(size_t(D) * D, 0.0);
  UnpackSymBlock(vpp, P, 0, 0, M, D);
  UnpackSymBlock(vpm, P, P, P, M, D);
  UnpackSymBlock(vmp, 2 * P, 2 * P, 2 * P, M, D);
  UnpackSymBlock(vmm, 2 * P, 4 * P, 4 * P, M, D);
  return QtMQ(Q, M, D);
}

static inline std::vector<double> AssembleDM(const std::vector<double>& Q, int P, int D,
                                             const std::vector<float>& Kraw, bool sigma_odd) {
  std::vector<double> M(size_t(D) * D, 0.0);
  const int w = 2 * P;
  for (int r = 0; r < P; ++r) {
    for (int c = 0; c < 2 * P; ++c) {
      const double v0 = double(Kraw[size_t(r) * w + c]);
      const double v1 = double(Kraw[size_t(P + r) * w + c]);
      if (!sigma_odd) {
        // top P rows: pp x mp; bot P rows: pm x mm
        M[size_t(r) * D + (2 * P + c)] = v0;
        M[size_t(2 * P + c) * D + r] = -v0;
        M[size_t(P + r) * D + (4 * P + c)] = v1;
        M[size_t(4 * P + c) * D + (P + r)] = -v1;
      } else {
        // top P rows: pp x mm; bot P rows: pm x mp
        M[size_t(r) * D + (4 * P + c)] = v0;
        M[size_t(4 * P + c) * D + r] = -v0;
        M[size_t(P + r) * D + (2 * P + c)] = v1;
        M[size_t(2 * P + c) * D + (P + r)] = -v1;
      }
    }
  }
  return QtMQ(Q, M, D);
}

// Peek version field of a PDEC1 binary file (returns 3 or 4, throws on bad magic)
static inline uint32_t PeekPdecVersion(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("pdec: cannot open " + path);
  char magic[8];
  uint32_t ver = 0;
  f.read(magic, 8);
  f.read(reinterpret_cast<char*>(&ver), 4);
  if (!f || std::memcmp(magic, "PDEC1\0\0\0", 8) != 0)
    throw std::runtime_error("pdec: bad magic in " + path);
  return ver;
}

// Load PDEC1 version=4 binary into `pdec3::Model` + `V4Meta`
static inline void LoadPdecV4(const std::string& path, pdec3::Model& mdl, V4Meta& meta) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("pdec4: cannot open " + path);
  std::vector<char> buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  mdl.n_bytes_file = int(buf.size());
  size_t off = 0;
  auto rd = [&](void* dst, size_t n) {
    if (off + n > buf.size()) throw std::runtime_error("pdec4: truncated file");
    std::memcpy(dst, buf.data() + off, n);
    off += n;
  };
  char magic[8];
  rd(magic, 8);
  if (std::memcmp(magic, "PDEC1\0\0\0", 8) != 0) throw std::runtime_error("pdec4: bad magic");
  uint32_t ver = 0, ncfg = 0;
  rd(&ver, 4);
  rd(&ncfg, 4);
  if (ver != 4 || ncfg < 38 || ncfg > 4096u || size_t(ncfg) * 4 > buf.size() - off) {
    throw std::runtime_error("pdec4: unsupported version/ncfg");
  }
  std::vector<int32_t> iv(ncfg);
  rd(iv.data(), size_t(ncfg) * 4);
  float fc[8];
  rd(fc, sizeof(fc));

  auto& cf = mdl.cfg;
  cf.hs = iv[0]; cf.K_pde = iv[1]; cf.Kw_pde = iv[2]; cf.m_on = iv[3];
  cf.de_h = iv[4]; cf.do_h = iv[5]; cf.me = iv[6]; cf.mo = iv[7]; cf.moo = iv[8];
  cf.tied_cubic = iv[9]; cf.se_r = iv[10];
  cf.K_cat = iv[11]; cf.Kw_cat = iv[12]; cf.Hp = iv[13]; cf.dh = iv[14];
  cf.dve = iv[15]; cf.dvo = iv[16]; cf.pr = iv[17];
  const int crystal_dm = iv[18];
  const int pack_pde_A = iv[19];
  const int yukawa_attn = iv[20];
  const int damped_catcher = iv[21];
  const int freeze_cubic_in = iv[22];
  const int reservoir_mode = iv[23];
  const int shared_cubic_poly = iv[34];
  cf.quant = iv[36];
  const int n_tensors = iv[37];
  const int val_pol_pool = (ncfg > 38) ? iv[38] : 0;
  const int drop_fl = (ncfg > 39) ? iv[39] : 0;
  const int drop_c0 = (ncfg > 40) ? iv[40] : 0;
  const int diag_dw_pw = (ncfg > 41) ? iv[41] : 0;
  const int se_pm_r = (ncfg > 42) ? iv[42] : 0;
  const int dead_rd_pruned = (ncfg > 43) ? iv[43] : 0;
  const int exact_grad_phi4 = (ncfg > 44) ? iv[44] : 0;
  const int lg4_explicit = (ncfg > 45) ? iv[45] : 0;
  const int strip5_flags = (ncfg > 46) ? iv[46] : 0;
  const int router_pure_quad = (strip5_flags & 1) ? 1 : 0;
  const int drop_att_vo_odd = (strip5_flags & 2) ? 1 : 0;
  const int se_phys_thermostat = (strip5_flags & 4) ? 1 : 0;
  const int phi4_huber = (strip5_flags & 8) ? 1 : 0;
  const int dual_stage_catcher = (strip5_flags & 16) ? 1 : 0;
  const int f_phys_tot = (ncfg > 47) ? iv[47] : 0;
  const int nf4_group_size = (ncfg > 48) ? iv[48] : 0;
  const int s2_quant_mode = (ncfg > 49) ? iv[49] : 0;
  const int n_cat_stages = (dual_stage_catcher && ncfg > 50) ? iv[50] : 1;
  const int K_2a  = (dual_stage_catcher && ncfg > 51) ? iv[51] : cf.K_cat;
  const int K_2b  = (dual_stage_catcher && ncfg > 52) ? iv[52] : 0;
  const int Kw_2a = (dual_stage_catcher && ncfg > 53) ? iv[53] : cf.Kw_cat;
  const int Kw_2b = (dual_stage_catcher && ncfg > 54) ? iv[54] : 0;
  cf.dt = fc[0];
  const double eta_min = double(fc[1]);
  const double eta_max = double(fc[2]);
  const float ls2_cap = fc[3];
  const float phi4_huber_a = fc[4];

  if (cf.hs <= 0 || (cf.hs & 1) != 0 || cf.hs > 256 || cf.m_on < 0 || cf.m_on > 4096 ||
      cf.de_h < 0 || cf.de_h > 4096 || cf.do_h < 0 || cf.do_h > 4096 ||
      cf.me < 0 || cf.me > 8192 || cf.mo < 0 || cf.mo > 8192 || cf.moo < 0 || cf.moo > 8192 ||
      cf.se_r < 0 || cf.se_r > 4096 || se_pm_r < 0 || se_pm_r > 4096 ||
      cf.Hp < 0 || cf.Hp > 256 || cf.dh < 0 || cf.dh > 256 ||
      cf.dve < 0 || cf.dve > 1024 || cf.dvo < 0 || cf.dvo > 1024 ||
      cf.pr < 0 || cf.pr > 4096 || n_tensors < 0 || n_tensors > 4096) {
    throw std::runtime_error("pdec4: invalid header dimensions");
  }
  if (freeze_cubic_in || reservoir_mode) {
    throw std::runtime_error("pdec4: frozen-bulk reservoir checkpoints not supported in fast MCTS loader");
  }
  if (se_phys_thermostat && f_phys_tot != (2 + 4 * cf.P() + 2 + 12)) {
    throw std::runtime_error("pdec4: unsupported f_phys_tot=" + std::to_string(f_phys_tot));
  }
  if (s2_quant_mode != 0 && s2_quant_mode != 1) {
    throw std::runtime_error("pdec4: unsupported s2_quant_mode=" + std::to_string(s2_quant_mode));
  }
  if (dual_stage_catcher && n_cat_stages != 2) {
    throw std::runtime_error("pdec4: dual_stage_catcher requires n_cat_stages==2, got " + std::to_string(n_cat_stages));
  }

  meta.is_v4 = true;
  meta.crystal_dm = crystal_dm;
  meta.pack_pde_A = pack_pde_A;
  meta.yukawa_attn = yukawa_attn;
  meta.damped_catcher = damped_catcher;
  meta.val_pol_pool = val_pol_pool;
  meta.drop_fl = drop_fl;
  meta.drop_c0 = drop_c0;
  meta.diag_dw_pw = diag_dw_pw;
  meta.se_pm_r = se_pm_r;
  meta.dead_rd_pruned = dead_rd_pruned;
  meta.exact_grad_phi4 = exact_grad_phi4;
  meta.lg4_explicit = lg4_explicit;
  meta.router_pure_quad = router_pure_quad;
  meta.drop_att_vo_odd = drop_att_vo_odd;
  meta.se_phys_thermostat = se_phys_thermostat;
  meta.phi4_huber = phi4_huber;
  meta.dual_stage_catcher = dual_stage_catcher;
  meta.f_phys_tot = f_phys_tot;
  meta.nf4_group_size = nf4_group_size;
  meta.s2_quant_mode = s2_quant_mode;
  meta.n_cat_stages = n_cat_stages;
  meta.K_2a = K_2a;
  meta.K_2b = K_2b;
  meta.Kw_2a = Kw_2a;
  meta.Kw_2b = Kw_2b;
  meta.ls2_cap = ls2_cap;
  meta.phi4_huber_a = phi4_huber_a;
  meta.n_payload_bytes = 0;
  meta.n_nf4_tensors = 0;
  meta.att_yk_b.clear();
  meta.att_yk_xi.clear();
  meta.se_W1pm.clear();
  meta.se_W2pm.clear();
  meta.cb_lam_e.clear();
  meta.cb_kap_e.clear();
  meta.cb_kap_o.clear();
  meta.extra_stages.clear();

  int n_read = 0;
  mdl.n_params = 0;
  auto rd_t = [&](std::vector<float>& dst, int expect_n) {
    if (expect_n < 0) {
      throw std::runtime_error("pdec4: negative expected tensor size at #" + std::to_string(n_read));
    }
    uint32_t kind = 0, rows = 0, cols = 0;
    rd(&kind, 4); rd(&rows, 4); rd(&cols, 4);
    const uint64_t n64 = uint64_t(rows) * uint64_t(cols);
    if (n64 != uint64_t(expect_n))
      throw std::runtime_error("pdec4: tensor size mismatch at #" + std::to_string(n_read) +
                               " (got " + std::to_string(n64) + ", expect " + std::to_string(expect_n) + ")");
    const size_t n = static_cast<size_t>(n64);
    dst.resize(n);
    if (kind == 0) {
      rd(dst.data(), n * 4);
      meta.n_payload_bytes += int(n * 4);
    } else if (kind == 2) {
      std::vector<uint16_t> h(n);
      rd(h.data(), n * 2);
      meta.n_payload_bytes += int(n * 2);
      for (size_t i = 0; i < n; ++i) dst[i] = pdec3::Fp16ToF32(h[i]);
    } else if (kind == 1) {
      if (size_t(rows) * 2 > buf.size() - off) {
        throw std::runtime_error("pdec4: truncated scale header at #" + std::to_string(n_read));
      }
      std::vector<uint16_t> sh(rows);
      std::vector<int8_t> q(n);
      rd(sh.data(), size_t(rows) * 2);
      rd(q.data(), n);
      meta.n_payload_bytes += int(size_t(rows) * 2 + n);
      for (uint32_t r = 0; r < rows; ++r) {
        const float s = pdec3::Fp16ToF32(sh[r]);
        for (uint32_t c = 0; c < cols; ++c) dst[size_t(r) * cols + c] = float(q[size_t(r) * cols + c]) * s;
      }
    } else if (kind == 3) {
      // Dettmers QLoRA NF4 flat-grouped (g=32): fp16 scales[n_groups] + packed nibbles[n/2]
      const size_t g = (nf4_group_size > 0) ? size_t(nf4_group_size) : size_t(cols);
      if (g == 0 || (n % g) != 0 || (n & 1u) != 0)
        throw std::runtime_error("pdec4: invalid NF4 shape/group at #" + std::to_string(n_read));
      const size_t n_groups = n / g;
      const size_t n_bytes = n / 2;
      std::vector<uint16_t> sh(n_groups);
      std::vector<uint8_t> pk(n_bytes);
      rd(sh.data(), n_groups * 2);
      rd(pk.data(), n_bytes);
      meta.n_payload_bytes += int(n_groups * 2 + n_bytes);
      ++meta.n_nf4_tensors;
      for (size_t grp = 0; grp < n_groups; ++grp) {
        const float s = pdec3::Fp16ToF32(sh[grp]);
        const size_t base = grp * g;
        for (size_t k = 0; k < g; ++k) {
          const size_t idx = base + k;
          const uint8_t b = pk[idx >> 1];
          const uint8_t nib = (idx & 1u) ? (b >> 4) : (b & 0x0Fu);
          dst[idx] = kQloraNf4Lut[nib] * s;
        }
      }
    } else {
      throw std::runtime_error("pdec4: bad tensor kind " + std::to_string(kind));
    }
    ++n_read;
    mdl.n_params += int(n);
  };

  const int Hs = cf.hs, P = cf.P(), D = cf.D(), M = cf.m_on;
  const int De_h = cf.de_h, Do_h = cf.do_h, De = cf.De(), Do = cf.Do(), Dtot = cf.Dtot();
  const int Hp = cf.Hp, dh = cf.dh, dve = cf.dve, dvo = cf.dvo;
  auto tri = [](int n) { return n * (n + 1) / 2; };

  // Build symmetry maps sg[D] and Rs_idx[D] / Rs_sgn[D]
  std::vector<double> sg(D), Rs(size_t(D) * D, 0.0);
  for (int a = 0; a < Hs; ++a) {
    sg[3 * a + 0] = -1.0; sg[3 * a + 1] = -1.0; sg[3 * a + 2] = 1.0;
  }
  for (int k = 0; k < P; ++k) {
    const int a = 2 * k, b = 2 * k + 1;
    Rs[size_t(3 * a + 0) * D + 3 * b + 1] = 1.0;
    Rs[size_t(3 * a + 1) * D + 3 * b + 0] = 1.0;
    Rs[size_t(3 * a + 2) * D + 3 * b + 2] = -1.0;
    Rs[size_t(3 * b + 0) * D + 3 * a + 1] = 1.0;
    Rs[size_t(3 * b + 1) * D + 3 * a + 0] = 1.0;
    Rs[size_t(3 * b + 2) * D + 3 * a + 2] = -1.0;
  }
  auto Ps = [&](const std::vector<double>& X) {
    std::vector<double> T(size_t(D) * D, 0.0), Out(size_t(D) * D, 0.0);
    for (int i = 0; i < D; ++i)
      for (int k = 0; k < D; ++k) if (Rs[size_t(i) * D + k] != 0.0)
        for (int j = 0; j < D; ++j) T[size_t(i) * D + j] += Rs[size_t(i) * D + k] * X[size_t(k) * D + j];
    for (int i = 0; i < D; ++i)
      for (int k = 0; k < D; ++k) if (T[size_t(i) * D + k] != 0.0)
        for (int j = 0; j < D; ++j) Out[size_t(i) * D + j] += T[size_t(i) * D + k] * Rs[size_t(k) * D + j];
    return Out;
  };
  auto Pc = [&](const std::vector<double>& X) {
    std::vector<double> Out(size_t(D) * D, 0.0);
    for (int i = 0; i < D; ++i)
      for (int j = 0; j < D; ++j) Out[size_t(i) * D + j] = sg[i] * sg[j] * X[size_t(j) * D + i];
    return Out;
  };
  auto Pst = [&](const std::vector<double>& X) {
    std::vector<double> XT(size_t(D) * D, 0.0);
    for (int i = 0; i < D; ++i)
      for (int j = 0; j < D; ++j) XT[size_t(i) * D + j] = X[size_t(j) * D + i];
    return Ps(XT);
  };
  const auto Qir = BuildSpinIrrepQ(Hs);

  // ---- 1. PDE Core ----
  mdl.W.assign(size_t(6) * D * D, 0.0f);
  auto store_W = [&](int p_idx, const std::vector<double>& Mat) {
    float* dst = &mdl.W[size_t(p_idx) * D * D];
    for (int i = 0; i < D * D; ++i) dst[i] = float(Mat[i]);
  };
  if (!crystal_dm) {
    rd_t(mdl.pde_M, 4 * D * D);
    auto sliceM = [&](int m_idx) {
      std::vector<double> X(size_t(D) * D);
      for (int i = 0; i < D * D; ++i) X[i] = double(mdl.pde_M[size_t(m_idx) * D * D + i]);
      return X;
    };
    auto avg = [&](const std::vector<double>& A, const std::vector<double>& B) {
      std::vector<double> R(A.size());
      for (size_t i = 0; i < A.size(); ++i) R[i] = 0.5 * (A[i] + B[i]);
      return R;
    };
    auto MA = sliceM(0), MB = sliceM(1), MC = sliceM(2), MD = sliceM(3);
    auto WA1 = avg(MA, Pc(MA)), WA2 = Ps(WA1);
    auto tB = avg(MB, Pc(MB)), WB = avg(tB, Pst(tB));
    auto tC = avg(MC, Pc(MC)), WC = avg(tC, Ps(tC));
    auto WD1 = avg(MD, Pc(MD)), WD2 = Pst(WD1);
    store_W(0, WA1); store_W(1, WA2); store_W(2, WB);
    store_W(3, WC);  store_W(4, WD1); store_W(5, WD2);
  } else {
    std::vector<float> sA_EE, sA_OO, sB_pp, sB_pm, sB_mp, sB_mm, sC_pp, sC_pm, sC_mp, sC_mm, sD_EE, sD_OO;
    std::vector<float> dm_r1, dm_b2;
    rd_t(sA_EE, tri(2 * P)); rd_t(sA_OO, tri(4 * P));
    rd_t(sB_pp, tri(P)); rd_t(sB_pm, tri(P)); rd_t(sB_mp, tri(2 * P)); rd_t(sB_mm, tri(2 * P));
    rd_t(sC_pp, tri(P)); rd_t(sC_pm, tri(P)); rd_t(sC_mp, tri(2 * P)); rd_t(sC_mm, tri(2 * P));
    rd_t(sD_EE, tri(2 * P)); rd_t(sD_OO, tri(4 * P));
    rd_t(dm_r1, 4 * P * P); rd_t(dm_b2, 4 * P * P);

    auto SA = AssembleSymC2(Qir, P, D, sA_EE, sA_OO);
    auto SB = AssembleSymC2S(Qir, P, D, sB_pp, sB_pm, sB_mp, sB_mm);
    auto SC = AssembleSymC2S(Qir, P, D, sC_pp, sC_pm, sC_mp, sC_mm);
    auto SD = AssembleSymC2(Qir, P, D, sD_EE, sD_OO);
    auto AR1 = AssembleDM(Qir, P, D, dm_r1, false);
    auto BB2 = AssembleDM(Qir, P, D, dm_b2, true);
    auto add = [&](const std::vector<double>& A, const std::vector<double>& B) {
      std::vector<double> R(A.size());
      for (size_t i = 0; i < A.size(); ++i) R[i] = A[i] + B[i];
      return R;
    };
    store_W(0, add(SA, AR1));
    store_W(1, add(Ps(SA), AR1));
    store_W(2, SB);
    store_W(3, SC);
    store_W(4, add(SD, BB2));
    store_W(5, add(Ps(SD), BB2));
  }

  mdl.Ast.assign(size_t(3) * D * D, 0.0f);
  auto store_A = [&](int t_idx, const std::vector<double>& Mat) {
    float* dst = &mdl.Ast[size_t(t_idx) * D * D];
    for (int i = 0; i < D * D; ++i) dst[i] = float(Mat[i]);
  };
  if (!pack_pde_A) {
    rd_t(mdl.pde_A, 2 * D * D);
    auto sym = [&](int idx) {
      std::vector<double> A(size_t(D) * D);
      for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j)
          A[size_t(i) * D + j] = 0.5 * (mdl.pde_A[(size_t(idx) * D + i) * D + j] +
                                        mdl.pde_A[(size_t(idx) * D + j) * D + i]);
      for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j)
          A[size_t(i) * D + j] = 0.5 * (A[size_t(i) * D + j] + sg[i] * sg[j] * A[size_t(i) * D + j]);
      return A;
    };
    auto Am = sym(0), Ao = Ps(Am), Ae0 = sym(1), AeP = Ps(Ae0);
    std::vector<double> Ae(size_t(D) * D);
    for (int i = 0; i < D * D; ++i) Ae[i] = 0.5 * (Ae0[i] + AeP[i]);
    store_A(0, Am); store_A(1, Ao); store_A(2, Ae);
  } else {
    std::vector<float> am_EE, am_OO, ae_pp, ae_pm, ae_mp, ae_mm;
    rd_t(am_EE, tri(2 * P)); rd_t(am_OO, tri(4 * P));
    rd_t(ae_pp, tri(P)); rd_t(ae_pm, tri(P)); rd_t(ae_mp, tri(2 * P)); rd_t(ae_mm, tri(2 * P));
    auto Am = AssembleSymC2(Qir, P, D, am_EE, am_OO);
    auto Ao = Ps(Am);
    auto Ae = AssembleSymC2S(Qir, P, D, ae_pp, ae_pm, ae_mp, ae_mm);
    store_A(0, Am); store_A(1, Ao); store_A(2, Ae);
  }

  rd_t(mdl.pde_hz, P);
  rd_t(mdl.pde_bT, Hs * 3);
  rd_t(mdl.pde_om, P);
  rd_t(mdl.pde_gam, P);
  rd_t(mdl.on_Wpp, M * P); rd_t(mdl.on_Wpm, M * P);
  rd_t(mdl.on_Wmp, M * 2 * P); rd_t(mdl.on_Wmm, M * 2 * P);
  rd_t(mdl.on_bocc, M); rd_t(mdl.on_bemp, M); rd_t(mdl.on_bsgn, M); rd_t(mdl.on_al, M);

  // Derived bsp, hvec, om, gam (exact match to pdec_v4.py::derived)
  mdl.bsp.assign(size_t(4) * D, 0.0f);
  std::vector<double> T(D, 0.0);
  for (int a = 0; a < Hs; ++a) {
    const double x = mdl.pde_bT[3 * a + 0], y = mdl.pde_bT[3 * a + 1], z = mdl.pde_bT[3 * a + 2];
    const double inv = 1.0 / std::sqrt(x * x + y * y + z * z + 1e-12);
    T[3 * a + 0] = x * inv; T[3 * a + 1] = y * inv; T[3 * a + 2] = z * inv;
  }
  for (int i = 0; i < D; ++i) {
    mdl.bsp[0 * D + i] = float(T[i]);
    mdl.bsp[1 * D + i] = float(sg[i] * T[i]);
    double li = 0.0;
    for (int j = 0; j < D; ++j) li += Rs[size_t(i) * D + j] * T[j];
    mdl.bsp[2 * D + i] = float(li);
    mdl.bsp[3 * D + i] = float(sg[i] * li);
  }
  mdl.hvec.assign(D, 0.0f);
  mdl.om.resize(Hs); mdl.gam.resize(Hs);
  for (int k = 0; k < P; ++k) {
    mdl.hvec[3 * (2 * k) + 2] = mdl.pde_hz[k];
    mdl.hvec[3 * (2 * k + 1) + 2] = mdl.pde_hz[k];
    mdl.om[2 * k] = mdl.om[2 * k + 1] = mdl.pde_om[k];
    const float g = float(Softplus64(double(mdl.pde_gam[k])) + 1e-4);
    mdl.gam[2 * k] = mdl.gam[2 * k + 1] = g;
  }

  // ---- 2. Stem ----
  rd_t(mdl.st_Wpp, De_h * cf.Fpp()); rd_t(mdl.st_bpp, De_h);
  rd_t(mdl.st_Wpm, De_h * cf.Fpm()); rd_t(mdl.st_Wmp, Do_h * cf.Fmp()); rd_t(mdl.st_Wmm, Do_h * cf.Fmm());

  // ---- 3. Catcher (1 stage on v4-S6; 2 untied 49-tensor stages with inline cb_kap on S7!) ----
  auto read_catcher_stage = [&](auto& dst, auto& dst_meta, bool read_kap_inline) {
    std::vector<double> dt_c(Dtot, 1.0);
    dst.cat_alpha.resize(Dtot);
    if (!damped_catcher) {
      rd_t(dst.cat_teth, Dtot);
      for (int c = 0; c < Dtot; ++c) dst.cat_alpha[c] = float(Sigmoid64(double(dst.cat_teth[c])));
    } else {
      std::vector<float> cat_eta, cat_dtc;
      rd_t(cat_eta, Dtot);
      rd_t(cat_dtc, Dtot);
      for (int c = 0; c < Dtot; ++c) {
        const double eta = eta_min + (eta_max - eta_min) * Sigmoid64(double(cat_eta[c]));
        dst.cat_alpha[c] = float(eta);
        dt_c[c] = (damped_catcher == 1)
                      ? (eta * (0.25 + 1.0 * Sigmoid64(double(cat_dtc[c]))))
                      : (1.25 * Sigmoid64(double(cat_dtc[c])));
      }
    }
    auto apply_ls = [&](std::vector<float>& ls) {
      if (damped_catcher) {
        for (int c = 0; c < Dtot; ++c) ls[c] = float(dt_c[c] * std::tanh(double(ls[c])));
      }
    };

    // (a) Local
    rd_t(dst.cat_g1, Dtot);
    rd_t(dst.dw_pp, De_h * 5); rd_t(dst.dw_pm, De_h * 5);
    rd_t(dst.dw_mp, Do_h * 5); rd_t(dst.dw_mm, Do_h * 5);
    if (!drop_fl) {
      rd_t(dst.fl_pp, De_h * 2); rd_t(dst.fl_pm, De_h * 2);
      rd_t(dst.fl_mp, Do_h * 2); rd_t(dst.fl_mm, Do_h * 2);
    } else {
      dst.fl_pp.clear(); dst.fl_pm.clear(); dst.fl_mp.clear(); dst.fl_mm.clear();
    }
    rd_t(dst.dr_mp_e, De_h * 2 * 3); rd_t(dst.dr_mm_e, De_h * 2 * 3);
    rd_t(dst.dr_mp_o, Do_h * 2 * 3); rd_t(dst.dr_mm_o, Do_h * 2 * 3);
    const int in_pw_e = drop_fl ? (De_h + Do) : Dtot;
    const int in_pw_o = drop_fl ? (Do_h + De) : Dtot;
    rd_t(dst.pw_pp, De_h * in_pw_e); rd_t(dst.pw_pm, De_h * in_pw_e);
    rd_t(dst.pw_mp, Do_h * in_pw_o); rd_t(dst.pw_mm, Do_h * in_pw_o);
    if (diag_dw_pw) {
      std::vector<float> pw_diag;
      rd_t(pw_diag, Dtot);
      // Exact zero-cost fusion: fold pw_diag * [c_pp, c_pm, c_mp, c_mm] into pw_* diagonal before ls1 scaling!
      for (int ch = 0; ch < De_h; ++ch) {
        dst.pw_pp[size_t(ch) * in_pw_e + ch] += pw_diag[ch];
        dst.pw_pm[size_t(ch) * in_pw_e + ch] += pw_diag[De_h + ch];
      }
      for (int ch = 0; ch < Do_h; ++ch) {
        dst.pw_mp[size_t(ch) * in_pw_o + ch] += pw_diag[De + ch];
        dst.pw_mm[size_t(ch) * in_pw_o + ch] += pw_diag[De + Do_h + ch];
      }
    }
    rd_t(dst.ls1, Dtot);
    apply_ls(dst.ls1);

    // (b) Attention
    if (drop_att_vo_odd) {
      rd_t(dst.cat_g3, De);
      rd_t(dst.att_Wq, Hp * dh * De); rd_t(dst.att_Wk, Hp * dh * De);
      rd_t(dst.att_Wve, Hp * dve * De);
      dst.att_Wvo.clear();
      rd_t(dst.att_Woe_pp, De_h * Hp * dve); rd_t(dst.att_Woe_pm, De_h * Hp * dve);
      dst.att_Woo_mp.clear(); dst.att_Woo_mm.clear();
    } else {
      rd_t(dst.cat_g3, Dtot);
      rd_t(dst.att_Wq, Hp * dh * De); rd_t(dst.att_Wk, Hp * dh * De);
      rd_t(dst.att_Wve, Hp * dve * De); rd_t(dst.att_Wvo, Hp * dvo * Do);
      rd_t(dst.att_Woe_pp, De_h * Hp * dve); rd_t(dst.att_Woe_pm, De_h * Hp * dve);
      rd_t(dst.att_Woo_mp, Do_h * Hp * dvo); rd_t(dst.att_Woo_mm, Do_h * Hp * dvo);
    }
    if (!yukawa_attn) {
      rd_t(dst.att_cmp_e, Hp * 8); rd_t(dst.att_cmp_o, Hp * 4);
    } else {
      rd_t(dst_meta.att_yk_b, Hp); rd_t(dst_meta.att_yk_xi, Hp);
      dst.att_cmp_e.assign(size_t(Hp) * 8, 0.0f);
      dst.att_cmp_o.assign(size_t(Hp) * 4, 0.0f);
    }
    if (drop_att_vo_odd) {
      rd_t(dst.ls3, De);
      if (damped_catcher) {
        for (int c = 0; c < De; ++c) dst.ls3[c] = float(dt_c[c] * std::tanh(double(dst.ls3[c])));
      }
    } else {
      rd_t(dst.ls3, Dtot);
      apply_ls(dst.ls3);
    }

    // (c) SE + Pure-Cubic MLP + Odd x Odd
    rd_t(dst.cat_g2, Dtot);
    const int Cpp = cf.Cpp();
    const int se_in = se_phys_thermostat ? f_phys_tot : Cpp;
    if (cf.se_r > 0) {
      rd_t(dst.se_W1pp, cf.se_r * se_in); rd_t(dst.se_W2pp, Cpp * cf.se_r);
    } else {
      rd_t(dst.se_Wpp, Cpp * se_in);
    }
    rd_t(dst.se_bpp, Cpp);
    if (se_pm_r > 0) {
      rd_t(dst_meta.se_W1pm, se_pm_r * De_h);
      rd_t(dst_meta.se_W2pm, De_h * se_pm_r);
      dst.se_Wpm.clear();
    } else {
      rd_t(dst.se_Wpm, De_h * De_h);
    }

    rd_t(dst.cb_Wge, cf.me * De);
    if (!cf.tied_cubic) rd_t(dst.cb_Wue, cf.me * De);
    if (router_pure_quad) {
      std::vector<float> ce1;
      rd_t(ce1, cf.me);
      dst.cb_ce.resize(size_t(cf.me) * 3);
      for (int m = 0; m < cf.me; ++m) {
        dst.cb_ce[size_t(m) * 3 + 0] = 0.0f;
        dst.cb_ce[size_t(m) * 3 + 1] = ce1[m];
        dst.cb_ce[size_t(m) * 3 + 2] = 0.0f;
      }
    } else if (drop_c0) {
      std::vector<float> ce2;
      rd_t(ce2, cf.me * 2);
      dst.cb_ce.resize(size_t(cf.me) * 3);
      for (int m = 0; m < cf.me; ++m) {
        dst.cb_ce[size_t(m) * 3 + 0] = 0.0f;
        dst.cb_ce[size_t(m) * 3 + 1] = ce2[size_t(m) * 2 + 0];
        dst.cb_ce[size_t(m) * 3 + 2] = ce2[size_t(m) * 2 + 1];
      }
    } else if (!shared_cubic_poly) {
      rd_t(dst.cb_ce, cf.me * 3);
    } else {
      std::vector<float> ce3; rd_t(ce3, 3);
      dst.cb_ce.resize(size_t(cf.me) * 3);
      for (int m = 0; m < cf.me; ++m) for (int k = 0; k < 3; ++k) dst.cb_ce[size_t(m) * 3 + k] = ce3[k];
    }
    if (lg4_explicit) {
      rd_t(dst_meta.cb_lam_e, cf.me);
    }
    rd_t(dst.cb_Wde_pp, De_h * cf.me); rd_t(dst.cb_Wde_pm, De_h * cf.me);

    rd_t(dst.cb_Wgo, cf.mo * De); rd_t(dst.cb_Wuo, cf.mo * Do);
    if (router_pure_quad) {
      std::vector<float> co1;
      rd_t(co1, cf.mo);
      dst.cb_co.resize(size_t(cf.mo) * 3);
      for (int m = 0; m < cf.mo; ++m) {
        dst.cb_co[size_t(m) * 3 + 0] = 0.0f;
        dst.cb_co[size_t(m) * 3 + 1] = co1[m];
        dst.cb_co[size_t(m) * 3 + 2] = 0.0f;
      }
    } else if (drop_c0) {
      std::vector<float> co2;
      rd_t(co2, cf.mo * 2);
      dst.cb_co.resize(size_t(cf.mo) * 3);
      for (int m = 0; m < cf.mo; ++m) {
        dst.cb_co[size_t(m) * 3 + 0] = 0.0f;
        dst.cb_co[size_t(m) * 3 + 1] = co2[size_t(m) * 2 + 0];
        dst.cb_co[size_t(m) * 3 + 2] = co2[size_t(m) * 2 + 1];
      }
    } else if (!shared_cubic_poly) {
      rd_t(dst.cb_co, cf.mo * 3);
    } else {
      std::vector<float> co3; rd_t(co3, 3);
      dst.cb_co.resize(size_t(cf.mo) * 3);
      for (int m = 0; m < cf.mo; ++m) for (int k = 0; k < 3; ++k) dst.cb_co[size_t(m) * 3 + k] = co3[k];
    }
    rd_t(dst.cb_Wdo_mp, Do_h * cf.mo); rd_t(dst.cb_Wdo_mm, Do_h * cf.mo);

    rd_t(dst.oo_W1, cf.moo * Do); rd_t(dst.oo_W2, cf.moo * Do);
    rd_t(dst.oo_Wpp, De_h * cf.moo); rd_t(dst.oo_Wpm, De_h * cf.moo);
    rd_t(dst.ls2, Dtot);
    if (damped_catcher) {
      if (ls2_cap > 0.0f) {
        const double cap = double(ls2_cap);
        for (int c = 0; c < Dtot; ++c)
          dst.ls2[c] = float(cap * std::tanh((dt_c[c] * double(dst.ls2[c])) / cap));
      } else {
        apply_ls(dst.ls2);
      }
    }
    if (read_kap_inline && exact_grad_phi4) {
      rd_t(dst_meta.cb_kap_e, cf.me);
      rd_t(dst_meta.cb_kap_o, cf.mo);
    }
  };

  read_catcher_stage(mdl, meta, dual_stage_catcher != 0);
  for (int st = 1; st < n_cat_stages; ++st) {
    meta.extra_stages.emplace_back();
    read_catcher_stage(meta.extra_stages.back(), meta.extra_stages.back(), true);
  }

  // ---- 4. Readout ----
  rd_t(mdl.gf, Dtot);
  const int Z = cf.Z();
  const int Zv = dead_rd_pruned ? (2 * De) : (val_pol_pool ? (Z + Dtot + 2) : Z);
  rd_t(mdl.h_wv, Zv); rd_t(mdl.h_bv, 1); rd_t(mdl.h_wm, Zv); rd_t(mdl.h_bm, 1);
  rd_t(mdl.p_w, De); rd_t(mdl.p_U, cf.pr * De); rd_t(mdl.p_V, cf.pr * Z); rd_t(mdl.p_b, 1);

  // ---- 5. Strip-4/5/6 Single-Stage Exact Variational -grad Phi_4 Couplings (appended after Readout) ----
  if (exact_grad_phi4 && !dual_stage_catcher) {
    rd_t(meta.cb_kap_e, cf.me);
    rd_t(meta.cb_kap_o, cf.mo);
  }

  if (n_read != n_tensors || off != buf.size()) {
    throw std::runtime_error("pdec4: tensor/byte count mismatch (read " + std::to_string(n_read) + "/" +
                             std::to_string(n_tensors) + ", off " + std::to_string(off) + "/" +
                             std::to_string(buf.size()) + ")");
  }
}

}  // namespace pdec4load
