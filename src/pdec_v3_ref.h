#pragma once
// =============================================================================
// pdec_v3_ref.h -- exact C++17 reference forward + JOINT warm start for PDEC1 v3
//   Conservative Chiral S^2-LLG Hamiltonian PDE core (paired sigma-spinors,
//   Walsh-Hadamard nonlinear Landau-Ginzburg V_on, 4-edge Dirichlet BC)
//   + Autonomous C2 x sigma-Equivariant Pure-Cubic / Linear-SE Catcher
//     (ZERO transcendental SiLU/tanh in MLP/SE; FULLY warm-startable!)
//   Header-only, zero deps, single-threaded & re-entrant (1 Workspace/thread).
//   Namespace: pdec3 (coexists cleanly with pdec v2 in the same binary!).
//
// FRAME (identical to hex11_katahex_w3b_*.mgd):
//   ct[sq], sq = r*C + c: 0 = side-to-move ("my", connects Top<->Bottom r=0..R-1),
//                         1 = opponent ("opp", connects Left<->Right c=0..C-1),
//                         2 = empty.
//
// EXACT SYMMETRIES:
//   BOTH PDE spin state S* [D, N] AND Autonomous Catcher state X* = (e+,e-,o+,o-) [Dtot, N]:
//     - C2   : (r,c)->(R-1-r,C-1-c), S_a->(-x_a,-y_a,+z_a), X->(+e+,+e-,-o+,-o-)
//     - sigma: (r,c)->(c,r), my<->opp, (S_{2k},S_{2k+1})->(Q S_{2k+1}, Q S_{2k}),
//              X->(+e+,-e-,+o+,-o-)
//     => Joint WarmChild maps BOTH S* and X* EXACTLY into child's frame!
//        Then relax k_pde (e.g. 2) PDE ticks -> stem u -> k_cat (e.g. 1 or 2)
//        autonomous Catcher ticks -> Readout!
//
// BINARY ("PDEC1\0\0\0", little-endian, version = 3):
//   magic[8], u32 ver(=3), u32 ncfg(=32), i32 cfg[32], f32 fcfg[8],
//   followed by n_tensors x {u32 kind, u32 rows, u32 cols, payload}:
//     kind 0: f32[rows*cols]
//     kind 1: f16 scale[rows] + i8[rows*cols]  (w[r,c] = float(q[r,c]) * scale[r])
//     kind 2: f16[rows*cols]
// =============================================================================
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace pdec3 {

static constexpr int kHalf = 6;
static constexpr int kDr[kHalf] = {0, 1, 1, 1, 2, 1};
static constexpr int kDc[kHalf] = {1, 0, -1, 1, -1, -2};
static constexpr float kInvSqrt2 = 0.70710678118654752440f;

inline float Fp16ToF32(uint16_t h) {
  const uint32_t sign = uint32_t(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x3FFu;
  uint32_t f = 0;
  if (exp == 0) {
    if (mant == 0) f = sign;
    else { float v = std::ldexp(float(mant), -24); return sign ? -v : v; }
  } else if (exp == 31) {
    f = sign | 0x7F800000u | (mant << 13);
  } else {
    f = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
  }
  float out;
  std::memcpy(&out, &f, 4);
  return out;
}

struct Config {
  int hs = 8, K_pde = 14, Kw_pde = 2, m_on = 32;
  int de_h = 20, do_h = 8, me = 60, mo = 20, moo = 16, tied_cubic = 0, se_r = 16;
  int K_cat = 4, Kw_cat = 1, Hp = 2, dh = 8, dve = 8, dvo = 4, pr = 8;
  int quant = 0;
  float dt = 0.23f;

  int P() const { return hs / 2; }
  int D() const { return 3 * hs; }
  int De() const { return 2 * de_h; }
  int Do() const { return 2 * do_h; }
  int Dtot() const { return De() + Do(); }
  int Fpp() const { return 6 * P() + 3; }
  int Fpm() const { return 6 * P() + 2; }
  int Fmp() const { return 6 * P() + 1; }
  int Fmm() const { return 6 * P() + 1; }
  int Cpp() const { return 3 * de_h + 2 * do_h; }
  int Z() const { return 2 * De() + Do() + 3; }
  int StateFloats(int N) const { return (D() + Dtot()) * N; }
};

struct Model {
  Config cfg;
  // 1. PDE core
  std::vector<float> pde_M, pde_A, pde_hz, pde_bT, pde_om, pde_gam;
  std::vector<float> on_Wpp, on_Wpm, on_Wmp, on_Wmm, on_bocc, on_bemp, on_bsgn, on_al;
  // 2. Exact C2 x sigma stem
  std::vector<float> st_Wpp, st_bpp, st_Wpm, st_Wmp, st_Wmm;
  // 3. Autonomous Catcher operator T_u(x)
  std::vector<float> cat_teth, cat_alpha;
  std::vector<float> cat_g1, dw_pp, dw_pm, dw_mp, dw_mm, fl_pp, fl_pm, fl_mp, fl_mm;
  std::vector<float> dr_mp_e, dr_mm_e, dr_mp_o, dr_mm_o;
  std::vector<float> pw_pp, pw_pm, pw_mp, pw_mm, ls1;
  std::vector<float> cat_g3, att_Wq, att_Wk, att_Wve, att_Wvo;
  std::vector<float> att_Woe_pp, att_Woe_pm, att_Woo_mp, att_Woo_mm;
  std::vector<float> att_cmp_e, att_cmp_o, ls3;
  std::vector<float> cat_g2, se_W1pp, se_W2pp, se_Wpp, se_bpp, se_Wpm;
  std::vector<float> cb_Wge, cb_Wue, cb_ce, cb_Wde_pp, cb_Wde_pm;
  std::vector<float> cb_Wgo, cb_Wuo, cb_co, cb_Wdo_mp, cb_Wdo_mm;
  std::vector<float> oo_W1, oo_W2, oo_Wpp, oo_Wpm, ls2;
  // 4. Final norm & readout
  std::vector<float> gf, h_wv, h_bv, h_wm, h_bm, p_w, p_U, p_V, p_b;

  // Derived PDE operators
  std::vector<float> W;       // [6][D][D]
  std::vector<float> Ast;     // [3][D][D] (my, opp, empty)
  std::vector<float> bsp;     // [4][D]    (0=Top, 1=Bot, 2=Left, 3=Right)
  std::vector<float> hvec;    // [D]
  std::vector<float> om, gam; // [hs]
  int n_bytes_file = 0;
  int n_params = 0;

  void Load(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("pdec3: cannot open " + path);
    std::vector<char> buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    n_bytes_file = int(buf.size());
    size_t off = 0;
    auto rd = [&](void* dst, size_t n) {
      if (off + n > buf.size()) throw std::runtime_error("pdec3: truncated file");
      std::memcpy(dst, buf.data() + off, n);
      off += n;
    };
    char magic[8];
    rd(magic, 8);
    if (std::memcmp(magic, "PDEC1\0\0\0", 8) != 0) throw std::runtime_error("pdec3: bad magic");
    uint32_t ver, ncfg;
    rd(&ver, 4);
    rd(&ncfg, 4);
    if (ver != 3 || ncfg != 32) throw std::runtime_error("pdec3: unsupported version (expected v3)");
    int32_t c[32];
    rd(c, sizeof(c));
    float fc[8];
    rd(fc, sizeof(fc));
    cfg.hs = c[0]; cfg.K_pde = c[1]; cfg.Kw_pde = c[2]; cfg.m_on = c[3];
    cfg.de_h = c[4]; cfg.do_h = c[5]; cfg.me = c[6]; cfg.mo = c[7];
    cfg.moo = c[8]; cfg.tied_cubic = c[9]; cfg.se_r = c[10];
    cfg.K_cat = c[11]; cfg.Kw_cat = c[12]; cfg.Hp = c[13];
    cfg.dh = c[14]; cfg.dve = c[15]; cfg.dvo = c[16]; cfg.pr = c[17];
    cfg.quant = c[18];
    const int n_t = c[19];
    cfg.dt = fc[0];

    if (cfg.hs <= 0 || (cfg.hs & 1) != 0 || cfg.hs > 256 || cfg.m_on < 0 || cfg.m_on > 4096 ||
        cfg.de_h < 0 || cfg.de_h > 4096 || cfg.do_h < 0 || cfg.do_h > 4096 ||
        cfg.me < 0 || cfg.me > 8192 || cfg.mo < 0 || cfg.mo > 8192 || cfg.moo < 0 || cfg.moo > 8192 ||
        cfg.se_r < 0 || cfg.se_r > 4096 || cfg.Hp < 0 || cfg.Hp > 256 || cfg.dh < 0 || cfg.dh > 256 ||
        cfg.dve < 0 || cfg.dve > 1024 || cfg.dvo < 0 || cfg.dvo > 1024 || cfg.pr < 0 || cfg.pr > 4096) {
      throw std::runtime_error("pdec3: invalid header dimensions");
    }

    n_params = 0;
    int cnt = 0;
    auto tensor = [&](std::vector<float>& v, size_t expect) {
      uint32_t kind, rows, cols;
      rd(&kind, 4); rd(&rows, 4); rd(&cols, 4);
      const uint64_t n64 = uint64_t(rows) * uint64_t(cols);
      if (n64 != uint64_t(expect)) throw std::runtime_error("pdec3: tensor size mismatch");
      const size_t n = static_cast<size_t>(n64);
      v.assign(n, 0.0f);
      if (kind == 0) {
        rd(v.data(), 4 * n);
      } else if (kind == 2) {
        std::vector<uint16_t> h(n);
        rd(h.data(), 2 * n);
        for (size_t i = 0; i < n; ++i) v[i] = Fp16ToF32(h[i]);
      } else if (kind == 1) {
        const size_t sc_bytes = size_t(rows) * 2;
        if (sc_bytes > buf.size() - off) throw std::runtime_error("pdec3: truncated scale header");
        std::vector<uint16_t> sc(rows);
        rd(sc.data(), sc_bytes);
        std::vector<int8_t> q(n);
        rd(q.data(), n);
        for (uint32_t r = 0; r < rows; ++r) {
          const float s = Fp16ToF32(sc[r]);
          for (uint32_t k = 0; k < cols; ++k) v[size_t(r) * cols + k] = float(q[size_t(r) * cols + k]) * s;
        }
      } else {
        throw std::runtime_error("pdec3: bad tensor kind");
      }
      n_params += int(n);
      ++cnt;
    };

    const int D = cfg.D(), Hs = cfg.hs, P = cfg.P(), M = cfg.m_on;
    const int De_h = cfg.de_h, Do_h = cfg.do_h, De = cfg.De(), Do = cfg.Do(), Dtot = cfg.Dtot();
    const int Hp = cfg.Hp, dh = cfg.dh, dve = cfg.dve, dvo = cfg.dvo;
    const int Cpp = cfg.Cpp(), Me = cfg.me, Mo = cfg.mo, Moo = cfg.moo, Z = cfg.Z();

    // 1. PDE core
    tensor(pde_M, size_t(4) * D * D);
    tensor(pde_A, size_t(2) * D * D);
    tensor(pde_hz, P);
    tensor(pde_bT, size_t(Hs) * 3);
    tensor(pde_om, P);
    tensor(pde_gam, P);
    tensor(on_Wpp, size_t(M) * P);
    tensor(on_Wpm, size_t(M) * P);
    tensor(on_Wmp, size_t(M) * 2 * P);
    tensor(on_Wmm, size_t(M) * 2 * P);
    tensor(on_bocc, M);
    tensor(on_bemp, M);
    tensor(on_bsgn, M);
    tensor(on_al, M);

    // 2. Stem
    tensor(st_Wpp, size_t(De_h) * cfg.Fpp());
    tensor(st_bpp, De_h);
    tensor(st_Wpm, size_t(De_h) * cfg.Fpm());
    tensor(st_Wmp, size_t(Do_h) * cfg.Fmp());
    tensor(st_Wmm, size_t(Do_h) * cfg.Fmm());

    // 3. Autonomous Catcher
    tensor(cat_teth, Dtot);
    tensor(cat_g1, Dtot);
    tensor(dw_pp, size_t(De_h) * 5);
    tensor(dw_pm, size_t(De_h) * 5);
    tensor(dw_mp, size_t(Do_h) * 5);
    tensor(dw_mm, size_t(Do_h) * 5);
    tensor(fl_pp, size_t(De_h) * 2);
    tensor(fl_pm, size_t(De_h) * 2);
    tensor(fl_mp, size_t(Do_h) * 2);
    tensor(fl_mm, size_t(Do_h) * 2);
    tensor(dr_mp_e, size_t(2 * De_h) * 3);
    tensor(dr_mm_e, size_t(2 * De_h) * 3);
    tensor(dr_mp_o, size_t(2 * Do_h) * 3);
    tensor(dr_mm_o, size_t(2 * Do_h) * 3);
    tensor(pw_pp, size_t(De_h) * Dtot);
    tensor(pw_pm, size_t(De_h) * Dtot);
    tensor(pw_mp, size_t(Do_h) * Dtot);
    tensor(pw_mm, size_t(Do_h) * Dtot);
    tensor(ls1, Dtot);

    tensor(cat_g3, Dtot);
    tensor(att_Wq, size_t(Hp * dh) * De);
    tensor(att_Wk, size_t(Hp * dh) * De);
    tensor(att_Wve, size_t(Hp * dve) * De);
    tensor(att_Wvo, size_t(Hp * dvo) * Do);
    tensor(att_Woe_pp, size_t(De_h) * Hp * dve);
    tensor(att_Woe_pm, size_t(De_h) * Hp * dve);
    tensor(att_Woo_mp, size_t(Do_h) * Hp * dvo);
    tensor(att_Woo_mm, size_t(Do_h) * Hp * dvo);
    tensor(att_cmp_e, size_t(Hp) * 8);
    tensor(att_cmp_o, size_t(Hp) * 4);
    tensor(ls3, Dtot);

    tensor(cat_g2, Dtot);
    if (cfg.se_r > 0) {
      tensor(se_W1pp, size_t(cfg.se_r) * Cpp);
      tensor(se_W2pp, size_t(Cpp) * cfg.se_r);
    } else {
      tensor(se_Wpp, size_t(Cpp) * Cpp);
    }
    tensor(se_bpp, Cpp);
    tensor(se_Wpm, size_t(De_h) * De_h);

    tensor(cb_Wge, size_t(Me) * De);
    if (!cfg.tied_cubic) tensor(cb_Wue, size_t(Me) * De);
    tensor(cb_ce, size_t(Me) * 3);
    tensor(cb_Wde_pp, size_t(De_h) * Me);
    tensor(cb_Wde_pm, size_t(De_h) * Me);

    tensor(cb_Wgo, size_t(Mo) * De);
    tensor(cb_Wuo, size_t(Mo) * Do);
    tensor(cb_co, size_t(Mo) * 3);
    tensor(cb_Wdo_mp, size_t(Do_h) * Mo);
    tensor(cb_Wdo_mm, size_t(Do_h) * Mo);

    tensor(oo_W1, size_t(Moo) * Do);
    tensor(oo_W2, size_t(Moo) * Do);
    tensor(oo_Wpp, size_t(De_h) * Moo);
    tensor(oo_Wpm, size_t(De_h) * Moo);
    tensor(ls2, Dtot);

    // 4. Final norm & readout
    tensor(gf, Dtot);
    tensor(h_wv, Z);
    tensor(h_bv, 1);
    tensor(h_wm, Z);
    tensor(h_bm, 1);
    tensor(p_w, De);
    tensor(p_U, size_t(cfg.pr) * De);
    tensor(p_V, size_t(cfg.pr) * Z);
    tensor(p_b, 1);

    if (cnt != n_t || off != buf.size()) {
      throw std::runtime_error("pdec3: tensor count / trailing bytes mismatch");
    }
    BuildDerived();
  }

  void BuildDerived() {
    const int D = cfg.D(), Hs = cfg.hs, P = cfg.P(), Dtot = cfg.Dtot();
    cat_alpha.assign(Dtot, 0.0f);
    for (int i = 0; i < Dtot; ++i) cat_alpha[i] = 1.0f / (1.0f + std::exp(-cat_teth[i]));

    std::vector<float> sg(D), Rs(size_t(D) * D, 0.0f);
    for (int i = 0; i < D; ++i) sg[i] = (i % 3 == 2) ? 1.0f : -1.0f;
    for (int k = 0; k < P; ++k) {
      const int a = 2 * k, b = 2 * k + 1;
      Rs[(3 * a + 0) * D + (3 * b + 1)] = 1.0f;
      Rs[(3 * a + 1) * D + (3 * b + 0)] = 1.0f;
      Rs[(3 * a + 2) * D + (3 * b + 2)] = -1.0f;
      Rs[(3 * b + 0) * D + (3 * a + 1)] = 1.0f;
      Rs[(3 * b + 1) * D + (3 * a + 0)] = 1.0f;
      Rs[(3 * b + 2) * D + (3 * a + 2)] = -1.0f;
    }
    using Mat = std::vector<float>;
    auto mm = [&](const Mat& A, const Mat& B) {
      Mat C(size_t(D) * D, 0.0f);
      for (int i = 0; i < D; ++i)
        for (int k = 0; k < D; ++k) {
          const float a = A[i * D + k];
          if (a == 0.0f) continue;
          for (int j = 0; j < D; ++j) C[i * D + j] += a * B[k * D + j];
        }
      return C;
    };
    auto tr = [&](const Mat& A) {
      Mat T(size_t(D) * D);
      for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j) T[i * D + j] = A[j * D + i];
      return T;
    };
    auto Pc = [&](const Mat& M) {
      Mat R(size_t(D) * D);
      for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j) R[i * D + j] = (sg[i] * sg[j]) * M[j * D + i];
      return R;
    };
    auto Ps = [&](const Mat& M) { return mm(mm(Rs, M), Rs); };
    auto Pst = [&](const Mat& M) { return mm(mm(Rs, tr(M)), Rs); };
    auto avg = [&](const Mat& A, const Mat& B) {
      Mat C(size_t(D) * D);
      for (size_t i = 0; i < C.size(); ++i) C[i] = 0.5f * (A[i] + B[i]);
      return C;
    };
    auto sub = [&](int k) {
      return Mat(pde_M.begin() + size_t(k) * D * D, pde_M.begin() + size_t(k + 1) * D * D);
    };

    Mat MA = sub(0), MB = sub(1), MC = sub(2), MD = sub(3);
    Mat WA1 = avg(MA, Pc(MA));
    Mat WA2 = Ps(WA1);
    Mat t = avg(MB, Pc(MB));
    Mat WB = avg(t, Pst(t));
    t = avg(MC, Pc(MC));
    Mat WC = avg(t, Ps(t));
    Mat WD1 = avg(MD, Pc(MD));
    Mat WD2 = Pst(WD1);
    W.clear();
    for (const Mat* m : {&WA1, &WA2, &WB, &WC, &WD1, &WD2}) W.insert(W.end(), m->begin(), m->end());

    Mat A0(pde_A.begin(), pde_A.begin() + D * D);
    Mat A1(pde_A.begin() + D * D, pde_A.end());
    auto sgsg = [&](const Mat& A) {
      Mat R(size_t(D) * D);
      for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j) R[i * D + j] = sg[i] * sg[j] * A[i * D + j];
      return R;
    };
    Mat Am = avg(A0, tr(A0));
    Am = avg(Am, sgsg(Am));
    Mat Ao = Ps(Am);
    Mat Ae = avg(A1, tr(A1));
    Ae = avg(Ae, sgsg(Ae));
    Ae = avg(Ae, Ps(Ae));
    Ast.clear();
    for (const Mat* m : {&Am, &Ao, &Ae}) Ast.insert(Ast.end(), m->begin(), m->end());

    bsp.assign(size_t(4) * D, 0.0f);
    std::vector<float> T(D);
    for (int a = 0; a < Hs; ++a) {
      const float x = pde_bT[3 * a], y = pde_bT[3 * a + 1], z = pde_bT[3 * a + 2];
      const float n = std::sqrt(x * x + y * y + z * z + 1e-12f);
      T[3 * a + 0] = x / n; T[3 * a + 1] = y / n; T[3 * a + 2] = z / n;
    }
    for (int i = 0; i < D; ++i) {
      bsp[0 * D + i] = T[i];
      bsp[1 * D + i] = sg[i] * T[i];
      float li = 0.0f;
      for (int j = 0; j < D; ++j) li += Rs[i * D + j] * T[j];
      bsp[2 * D + i] = li;
      bsp[3 * D + i] = sg[i] * li;
    }

    hvec.assign(D, 0.0f);
    om.assign(Hs, 0.0f);
    gam.assign(Hs, 0.0f);
    for (int k = 0; k < P; ++k) {
      const float hz = pde_hz[k], omk = pde_om[k], gx = pde_gam[k];
      const float gmk = ((gx > 20.0f) ? gx : std::log1p(std::exp(gx))) + 1e-4f;
      hvec[3 * (2 * k) + 2] = hz; hvec[3 * (2 * k + 1) + 2] = hz;
      om[2 * k] = omk; om[2 * k + 1] = omk;
      gam[2 * k] = gmk; gam[2 * k + 1] = gmk;
    }
  }

  int ParamCount() const { return n_params; }
};

struct State {
  int R = 0, C = 0;
  std::vector<uint8_t> ct;  // [N]
  std::vector<float> S;     // [D][N]
  std::vector<float> X;     // [Dtot][N] = [e+(De_h), e-(De_h), o+(Do_h), o-(Do_h)]
};

struct Workspace {
  int R = -1, C = -1, N = 0;
  const Model* m = nullptr;
  std::vector<int> nbp, nbm;      // [6][N]
  std::vector<float> Bb;          // [D][N]
  std::vector<float> bias_a, bias_b; // [Hp][N][N] (be + bo and be - bo)
  // Zero-alloc per-eval scratch
  std::vector<float> Bf, u, nx, x_s, tmp_x;
  std::vector<float> fpp, fpm, fmp, fmm;
  std::vector<float> qpp, qpm, qmp, qmm, x0, x1, x2, x3, gpp, gpm, gmp, gmm, bpp, bpm, bmp, bmm;
  std::vector<float> loc_pp, loc_pm, loc_mp, loc_mm; // [Dtot][N]
  std::vector<float> qa, qb, ka, kb, vea, veb, voa, vob, aea, aeb, aoa, aob, att_w;
  std::vector<float> gp, gm, up, um, ha, hb, gop, gom, uop, uom, hoa, hob, p1p, p1m, p2p, p2m, ooa, oob;
  std::vector<float> sum_buf, diff_buf, ctx_pp, ctx_pm, se_h, se_pp, se_pm;

  void Prepare(const Model& mdl, int R_, int C_) {
    if (m == &mdl && R == R_ && C == C_) return;
    m = &mdl; R = R_; C = C_; N = R * C;
    const Config& cf = mdl.cfg;
    const int D = cf.D(), P = cf.P(), M = cf.m_on;
    const int De_h = cf.de_h, Dtot = cf.Dtot();
    const int Hp = cf.Hp, dh = cf.dh, dve = cf.dve, dvo = cf.dvo;
    const int Me = cf.me, Mo = cf.mo, Moo = cf.moo, Cpp = cf.Cpp();

    nbp.assign(size_t(kHalf) * N, -1);
    nbm.assign(size_t(kHalf) * N, -1);
    for (int p = 0; p < kHalf; ++p)
      for (int r = 0; r < R; ++r)
        for (int c = 0; c < C; ++c) {
          int r2 = r + kDr[p], c2 = c + kDc[p];
          if (r2 >= 0 && r2 < R && c2 >= 0 && c2 < C) nbp[p * N + r * C + c] = r2 * C + c2;
          r2 = r - kDr[p]; c2 = c - kDc[p];
          if (r2 >= 0 && r2 < R && c2 >= 0 && c2 < C) nbm[p * N + r * C + c] = r2 * C + c2;
        }

    // Constant border field Bb[D][N]
    Bb.assign(size_t(D) * N, 0.0f);
    auto bkind = [&](int r, int c) -> int {
      if (r >= 0 && r < R && c >= 0 && c < C) return -1;
      if (c >= 0 && c < C && r < 0) return 0;
      if (c >= 0 && c < C && r >= R) return 1;
      if (r >= 0 && r < R && c < 0) return 2;
      if (r >= 0 && r < R && c >= C) return 3;
      return -1;
    };
    for (int r = 0; r < R; ++r)
      for (int c = 0; c < C; ++c) {
        const int i = r * C + c;
        for (int p = 0; p < kHalf; ++p) {
          const float* Wp = &mdl.W[size_t(p) * D * D];
          int k1 = bkind(r + kDr[p], c + kDc[p]);
          if (k1 >= 0) {
            const float* s = &mdl.bsp[size_t(k1) * D];
            for (int a = 0; a < D; ++a) {
              float acc = 0.0f;
              for (int b = 0; b < D; ++b) acc += Wp[a * D + b] * s[b];
              Bb[size_t(a) * N + i] += acc;
            }
          }
          int k2 = bkind(r - kDr[p], c - kDc[p]);
          if (k2 >= 0) {
            const float* s = &mdl.bsp[size_t(k2) * D];
            for (int a = 0; a < D; ++a) {
              float acc = 0.0f;
              for (int b = 0; b < D; ++b) acc += Wp[b * D + a] * s[b];
              Bb[size_t(a) * N + i] += acc;
            }
          }
        }
      }

    // Precompute exact sigma-paired polar multipole biases [Hp][N][N]
    bias_a.assign(size_t(Hp) * N * N, 0.0f);
    bias_b.assign(size_t(Hp) * N * N, 0.0f);
    const double sq3_2 = 0.8660254037844386;
    for (int i = 0; i < N; ++i)
      for (int j = 0; j < N; ++j) {
        const double dr = double(i / C - j / C), dc = double(i % C - j % C);
        const double x = dc + 0.5 * dr, y = sq3_2 * dr;
        const double rr = std::sqrt(x * x + y * y);
        const double r2 = std::max(x * x + y * y, 1e-12);
        const double c2 = (rr > 1e-9) ? (x * x - y * y) / r2 : 0.0;
        const double s2 = (rr > 1e-9) ? (2.0 * x * y) / r2 : 0.0;
        const double u2e = 0.5 * c2 + sq3_2 * s2;
        const double u2o = 0.5 * s2 - sq3_2 * c2;
        const double rad[4] = {1.0, std::exp(-0.5 * rr), std::exp(-0.2 * rr), 1.0 / (1.0 + rr)};
        float mpe[8], mpo[4];
        for (int b = 0; b < 4; ++b) {
          mpe[2 * b + 0] = float(rad[b]);
          mpe[2 * b + 1] = float(rad[b] * u2e);
          mpo[b] = float(rad[b] * u2o);
        }
        for (int h = 0; h < Hp; ++h) {
          float be = 0.0f, bo = 0.0f;
          for (int k = 0; k < 8; ++k) be += mdl.att_cmp_e[h * 8 + k] * mpe[k];
          for (int k = 0; k < 4; ++k) bo += mdl.att_cmp_o[h * 4 + k] * mpo[k];
          bias_a[(size_t(h) * N + i) * N + j] = be + bo;
          bias_b[(size_t(h) * N + i) * N + j] = be - bo;
        }
      }

    Bf.assign(size_t(D) * N, 0.0f);
    u.assign(size_t(Dtot) * N, 0.0f);
    nx = u; x_s = u; tmp_x = u;
    fpp.assign(size_t(cf.Fpp()) * N, 0.0f); fpm.assign(size_t(cf.Fpm()) * N, 0.0f);
    fmp.assign(size_t(cf.Fmp()) * N, 0.0f); fmm.assign(size_t(cf.Fmm()) * N, 0.0f);
    qpp.assign(size_t(P) * N, 0.0f); qpm = qpp; bpp = qpp; bpm = qpp;
    qmp.assign(size_t(2 * P) * N, 0.0f); qmm = qmp; bmp = qmp; bmm = qmp;
    x0.assign(size_t(M) * N, 0.0f); x1 = x0; x2 = x0; x3 = x0;
    gpp = x0; gpm = x0; gmp = x0; gmm = x0;
    loc_pp.assign(size_t(Dtot) * N, 0.0f); loc_pm = loc_pp; loc_mp = loc_pp; loc_mm = loc_pp;
    qa.assign(size_t(Hp * dh) * N, 0.0f); qb = qa; ka = qa; kb = qa;
    vea.assign(size_t(Hp * dve) * N, 0.0f); veb = vea; aea = vea; aeb = vea;
    voa.assign(size_t(Hp * dvo) * N, 0.0f); vob = voa; aoa = voa; aob = voa;
    att_w.assign(size_t(N), 0.0f);
    gp.assign(size_t(Me) * N, 0.0f); gm = gp; up = gp; um = gp; ha = gp; hb = gp;
    gop.assign(size_t(Mo) * N, 0.0f); gom = gop; uop = gop; uom = gop; hoa = gop; hob = gop;
    p1p.assign(size_t(Moo) * N, 0.0f); p1m = p1p; p2p = p1p; p2m = p1p; ooa = p1p; oob = p1p;
    const int mx_ch = std::max({Hp * dve, Hp * dvo, Me, Mo, Moo});
    sum_buf.assign(size_t(mx_ch) * N, 0.0f);
    diff_buf.assign(size_t(mx_ch) * N, 0.0f);
    ctx_pp.assign(size_t(Cpp), 0.0f);
    ctx_pm.assign(size_t(De_h), 0.0f);
    se_h.assign(size_t(std::max(1, cf.se_r)), 0.0f);
    se_pp.assign(size_t(Cpp), 0.0f);
    se_pm.assign(size_t(De_h), 0.0f);
  }
};

// ---- Helpers ----
inline void Matmul(const float* W, int out, int in, const float* X, int N, float* Y, bool accumulate) {
  if (!accumulate) std::memset(Y, 0, sizeof(float) * size_t(out) * N);
  for (int o = 0; o < out; ++o) {
    float* y = Y + size_t(o) * N;
    for (int k = 0; k < in; ++k) {
      const float w = W[size_t(o) * in + k];
      const float* x = X + size_t(k) * N;
      for (int i = 0; i < N; ++i) y[i] += w * x[i];
    }
  }
}

// Multiply W[:, col_off : col_off + in] (row stride = W_cols) by X[in, N]
inline void MatmulSub(const float* W, int out, int W_cols, int col_off, int in, const float* X, int N, float* Y) {
  std::memset(Y, 0, sizeof(float) * size_t(out) * N);
  for (int o = 0; o < out; ++o) {
    float* y = Y + size_t(o) * N;
    const float* wr = W + size_t(o) * W_cols + col_off;
    for (int k = 0; k < in; ++k) {
      const float w = wr[k];
      const float* x = X + size_t(k) * N;
      for (int i = 0; i < N; ++i) y[i] += w * x[i];
    }
  }
}

inline void MatmulT(const float* W, int rows, int cols, const float* X, int N, float* Y) {
  std::memset(Y, 0, sizeof(float) * size_t(cols) * N);
  for (int r = 0; r < rows; ++r) {
    const float* x = X + size_t(r) * N;
    const float* wr = W + size_t(r) * cols;
    for (int c = 0; c < cols; ++c) {
      const float w = wr[c];
      float* y = Y + size_t(c) * N;
      for (int i = 0; i < N; ++i) y[i] += w * x[i];
    }
  }
}

// ---- 1. PDE Core ----
inline void InitCold(const Model& m, int R, int C, const uint8_t* ct, State& st) {
  const int N = R * C, Hs = m.cfg.hs, D = m.cfg.D();
  st.R = R; st.C = C;
  st.ct.assign(ct, ct + N);
  st.S.assign(size_t(D) * N, 0.0f);
  st.X.assign(size_t(m.cfg.Dtot()) * N, 0.0f);
  for (int a = 0; a < Hs; ++a)
    for (int i = 0; i < N; ++i) {
      const float z = (ct[i] == 0) ? 1.0f : (ct[i] == 1 ? -1.0f : ((a % 2 == 0) ? 1.0f : -1.0f));
      st.S[size_t(3 * a + 2) * N + i] = z;
    }
}

inline void Field(const Model& m, const State& st, Workspace& ws, float* Bf) {
  const int N = ws.N, D = m.cfg.D(), P = m.cfg.P(), M = m.cfg.m_on;
  std::memcpy(Bf, ws.Bb.data(), sizeof(float) * size_t(D) * N);
  const float* S = st.S.data();

  for (int p = 0; p < kHalf; ++p) {
    const float* Wp = &m.W[size_t(p) * D * D];
    const int* np_ = &ws.nbp[size_t(p) * N];
    const int* nm_ = &ws.nbm[size_t(p) * N];
    for (int a = 0; a < D; ++a) {
      float* out = Bf + size_t(a) * N;
      for (int b = 0; b < D; ++b) {
        const float wab = Wp[a * D + b], wba = Wp[b * D + a];
        const float* sb = S + size_t(b) * N;
        for (int i = 0; i < N; ++i) {
          const int j1 = np_[i], j2 = nm_[i];
          out[i] += (j1 >= 0 ? wab * sb[j1] : 0.0f) + (j2 >= 0 ? wba * sb[j2] : 0.0f);
        }
      }
    }
  }
  for (int i = 0; i < N; ++i) {
    const int t = st.ct[i];
    if (t < 0 || t >= 3) throw std::runtime_error("pdec3::Field: invalid cell type");
    const float* A = &m.Ast[size_t(t) * D * D];
    const float hs = (t == 0) ? 1.0f : (t == 1 ? -1.0f : 0.0f);
    for (int a = 0; a < D; ++a) {
      float acc = 0.0f;
      for (int b = 0; b < D; ++b) acc += A[a * D + b] * S[size_t(b) * N + i];
      Bf[size_t(a) * N + i] += acc + hs * m.hvec[a];
    }
  }
  for (int k = 0; k < P; ++k) {
    const int a = 2 * k, b = 2 * k + 1;
    const float *xa = S + size_t(3 * a) * N, *ya = xa + N, *za = ya + N;
    const float *xb = S + size_t(3 * b) * N, *yb = xb + N, *zb = yb + N;
    float *qpp = &ws.qpp[size_t(k) * N], *qpm = &ws.qpm[size_t(k) * N];
    float *qmp0 = &ws.qmp[size_t(2 * k) * N], *qmp1 = qmp0 + N;
    float *qmm0 = &ws.qmm[size_t(2 * k) * N], *qmm1 = qmm0 + N;
    for (int i = 0; i < N; ++i) {
      qpp[i] = kInvSqrt2 * (za[i] - zb[i]);
      qpm[i] = kInvSqrt2 * (za[i] + zb[i]);
      qmp0[i] = kInvSqrt2 * (xa[i] + yb[i]);
      qmp1[i] = kInvSqrt2 * (ya[i] + xb[i]);
      qmm0[i] = kInvSqrt2 * (xa[i] - yb[i]);
      qmm1[i] = kInvSqrt2 * (ya[i] - xb[i]);
    }
  }
  Matmul(m.on_Wpp.data(), M, P, ws.qpp.data(), N, ws.x0.data(), false);
  Matmul(m.on_Wpm.data(), M, P, ws.qpm.data(), N, ws.x1.data(), false);
  Matmul(m.on_Wmp.data(), M, 2 * P, ws.qmp.data(), N, ws.x2.data(), false);
  Matmul(m.on_Wmm.data(), M, 2 * P, ws.qmm.data(), N, ws.x3.data(), false);
  for (int r = 0; r < M; ++r) {
    const float bocc = m.on_bocc[r], bemp = m.on_bemp[r], bsgn = m.on_bsgn[r], al4 = 0.25f * m.on_al[r];
    const float *x0 = &ws.x0[size_t(r) * N], *x1 = &ws.x1[size_t(r) * N];
    const float *x2 = &ws.x2[size_t(r) * N], *x3 = &ws.x3[size_t(r) * N];
    float *gpp = &ws.gpp[size_t(r) * N], *gpm = &ws.gpm[size_t(r) * N];
    float *gmp = &ws.gmp[size_t(r) * N], *gmm = &ws.gmm[size_t(r) * N];
    for (int i = 0; i < N; ++i) {
      const uint8_t t = st.ct[i];
      const float v0 = x0[i] + ((t == 2) ? bemp : bocc);
      const float v1 = x1[i] + ((t == 0) ? bsgn : (t == 1 ? -bsgn : 0.0f));
      const float v2 = x2[i], v3 = x3[i];
      const float g0 = al4 * std::tanh(v0 + v1 + v2 + v3);
      const float g1 = al4 * std::tanh(v0 + v1 - v2 - v3);
      const float g2 = al4 * std::tanh(v0 - v1 + v2 - v3);
      const float g3 = al4 * std::tanh(v0 - v1 - v2 + v3);
      gpp[i] = (g0 + g1) + (g2 + g3);
      gpm[i] = (g0 + g1) - (g2 + g3);
      gmp[i] = (g0 - g1) + (g2 - g3);
      gmm[i] = (g0 - g1) - (g2 - g3);
    }
  }
  MatmulT(m.on_Wpp.data(), M, P, ws.gpp.data(), N, ws.bpp.data());
  MatmulT(m.on_Wpm.data(), M, P, ws.gpm.data(), N, ws.bpm.data());
  MatmulT(m.on_Wmp.data(), M, 2 * P, ws.gmp.data(), N, ws.bmp.data());
  MatmulT(m.on_Wmm.data(), M, 2 * P, ws.gmm.data(), N, ws.bmm.data());
  for (int k = 0; k < P; ++k) {
    const int a = 2 * k, b = 2 * k + 1;
    float *Bxa = Bf + size_t(3 * a) * N, *Bya = Bxa + N, *Bza = Bya + N;
    float *Bxb = Bf + size_t(3 * b) * N, *Byb = Bxb + N, *Bzb = Byb + N;
    const float *bpp = &ws.bpp[size_t(k) * N], *bpm = &ws.bpm[size_t(k) * N];
    const float *bmp0 = &ws.bmp[size_t(2 * k) * N], *bmp1 = bmp0 + N;
    const float *bmm0 = &ws.bmm[size_t(2 * k) * N], *bmm1 = bmm0 + N;
    for (int i = 0; i < N; ++i) {
      Bza[i] += kInvSqrt2 * (bpm[i] + bpp[i]);
      Bzb[i] += kInvSqrt2 * (bpm[i] - bpp[i]);
      Bxa[i] += kInvSqrt2 * (bmp0[i] + bmm0[i]);
      Byb[i] += kInvSqrt2 * (bmp0[i] - bmm0[i]);
      Bya[i] += kInvSqrt2 * (bmp1[i] + bmm1[i]);
      Bxb[i] += kInvSqrt2 * (bmp1[i] - bmm1[i]);
    }
  }
}

inline void CayleyStep(const Model& m, State& st, const float* Bf, int N) {
  const float dt = m.cfg.dt;
  for (int a = 0; a < m.cfg.hs; ++a) {
    float *sx = &st.S[size_t(3 * a) * N], *sy = sx + N, *sz = sy + N;
    const float *bx = Bf + size_t(3 * a) * N, *by = bx + N, *bz = by + N;
    const float wa = dt * m.om[a], ga = dt * m.gam[a];
    for (int i = 0; i < N; ++i) {
      const float x = sx[i], y = sy[i], z = sz[i], Bx = bx[i], By = by[i], Bz = bz[i];
      const float cx = y * Bz - z * By, cy = z * Bx - x * Bz, cz = x * By - y * Bx;
      const float Ox = wa * Bx + ga * cx, Oy = wa * By + ga * cy, Oz = wa * Bz + ga * cz;
      const float On2 = Ox * Ox + Oy * Oy + Oz * Oz;
      const float inv = 1.0f / (1.0f + 0.25f * On2);
      const float Os = Ox * x + Oy * y + Oz * z;
      const float k1 = 1.0f - 0.25f * On2;
      sx[i] = (k1 * x + (Oy * z - Oz * y) + 0.5f * Os * Ox) * inv;
      sy[i] = (k1 * y + (Oz * x - Ox * z) + 0.5f * Os * Oy) * inv;
      sz[i] = (k1 * z + (Ox * y - Oy * x) + 0.5f * Os * Oz) * inv;
    }
  }
}

inline void RelaxPde(const Model& m, State& st, int ticks, Workspace& ws) {
  ws.Prepare(m, st.R, st.C);
  for (int k = 0; k < ticks; ++k) {
    Field(m, st, ws, ws.Bf.data());
    CayleyStep(m, st, ws.Bf.data(), ws.N);
  }
}

// ---- 2. Exact C2 x sigma Joint State Mapping (S* AND X*!) ----
inline void MapStateToOpponentFrame(int R, int C, const Config& cfg, const float* src, float* dst) {
  const int N = R * C, P = cfg.P(), D = cfg.D();
  const int De_h = cfg.de_h, Do_h = cfg.do_h, De = cfg.De();
  const float* srcX = src + size_t(D) * N;
  float* dstX = dst + size_t(D) * N;
  for (int r = 0; r < R; ++r)
    for (int c = 0; c < C; ++c) {
      const int s = c * C + r, d = r * C + c;
      for (int k = 0; k < P; ++k) {
        const int a = 2 * k, b = 2 * k + 1;
        dst[size_t(3 * a + 0) * N + d] =  src[size_t(3 * b + 1) * N + s];
        dst[size_t(3 * a + 1) * N + d] =  src[size_t(3 * b + 0) * N + s];
        dst[size_t(3 * a + 2) * N + d] = -src[size_t(3 * b + 2) * N + s];
        dst[size_t(3 * b + 0) * N + d] =  src[size_t(3 * a + 1) * N + s];
        dst[size_t(3 * b + 1) * N + d] =  src[size_t(3 * a + 0) * N + s];
        dst[size_t(3 * b + 2) * N + d] = -src[size_t(3 * a + 2) * N + s];
      }
      for (int ch = 0; ch < De_h; ++ch) {
        dstX[size_t(ch) * N + d] = srcX[size_t(ch) * N + s];
        dstX[size_t(De_h + ch) * N + d] = -srcX[size_t(De_h + ch) * N + s];
      }
      for (int ch = 0; ch < Do_h; ++ch) {
        dstX[size_t(De + ch) * N + d] = srcX[size_t(De + ch) * N + s];
        dstX[size_t(De + Do_h + ch) * N + d] = -srcX[size_t(De + Do_h + ch) * N + s];
      }
    }
}

inline void WarmChild(const Model& m, const State& parent, int move_sq_parent, State& child) {
  const int R = parent.R, C = parent.C, N = R * C;
  if (R != C) throw std::runtime_error("pdec3::WarmChild requires a square board");
  const int D = m.cfg.D(), Dtot = m.cfg.Dtot();
  child.R = R; child.C = C;
  child.ct.resize(N);
  child.S.resize(size_t(D) * N);
  child.X.resize(size_t(Dtot) * N);
  for (int r = 0; r < R; ++r)
    for (int c = 0; c < C; ++c) {
      const uint8_t t = parent.ct[c * C + r];
      child.ct[r * C + c] = (t == 0) ? 1 : (t == 1 ? 0 : 2);
    }
  const int P = m.cfg.P(), De_h = m.cfg.de_h, Do_h = m.cfg.do_h, De = m.cfg.De();
  for (int r = 0; r < R; ++r)
    for (int c = 0; c < C; ++c) {
      const int s = c * C + r, d = r * C + c;
      for (int k = 0; k < P; ++k) {
        const int a = 2 * k, b = 2 * k + 1;
        child.S[size_t(3 * a + 0) * N + d] =  parent.S[size_t(3 * b + 1) * N + s];
        child.S[size_t(3 * a + 1) * N + d] =  parent.S[size_t(3 * b + 0) * N + s];
        child.S[size_t(3 * a + 2) * N + d] = -parent.S[size_t(3 * b + 2) * N + s];
        child.S[size_t(3 * b + 0) * N + d] =  parent.S[size_t(3 * a + 1) * N + s];
        child.S[size_t(3 * b + 1) * N + d] =  parent.S[size_t(3 * a + 0) * N + s];
        child.S[size_t(3 * b + 2) * N + d] = -parent.S[size_t(3 * a + 2) * N + s];
      }
      for (int ch = 0; ch < De_h; ++ch) {
        child.X[size_t(ch) * N + d] = parent.X[size_t(ch) * N + s];
        child.X[size_t(De_h + ch) * N + d] = -parent.X[size_t(De_h + ch) * N + s];
      }
      for (int ch = 0; ch < Do_h; ++ch) {
        child.X[size_t(De + ch) * N + d] = parent.X[size_t(De + ch) * N + s];
        child.X[size_t(De + Do_h + ch) * N + d] = -parent.X[size_t(De + Do_h + ch) * N + s];
      }
    }
  if (move_sq_parent < 0 || move_sq_parent >= N) {
    throw std::runtime_error("pdec3::WarmChild: move_sq_parent out of bounds");
  }
  const int pr = move_sq_parent / C, pc = move_sq_parent % C;
  child.ct[pc * C + pr] = 1;
}

// ---- 3. Exact C2 x sigma Stem & Autonomous Pure-Cubic Catcher ----
inline void RmsAll(const float* x, int Dtot, int N, const float* g, float* nx) {
  const float invD = 1.0f / float(Dtot);
  for (int i = 0; i < N; ++i) {
    float s = 0.0f;
    for (int c = 0; c < Dtot; ++c) { const float a = x[size_t(c) * N + i]; s += a * a; }
    const float r = 1.0f / std::sqrt(s * invD + 1e-6f);
    for (int c = 0; c < Dtot; ++c) nx[size_t(c) * N + i] = x[size_t(c) * N + i] * r * g[c];
  }
}

inline void ComputeStem(const Model& m, const State& st, Workspace& ws, const float* Bf, float* u_out) {
  const Config& cf = m.cfg;
  const int N = ws.N, P = cf.P(), R = st.R, C = st.C;
  const int De_h = cf.de_h, Do_h = cf.do_h, De = cf.De();
  const float* S = st.S.data();
  float *fpp = ws.fpp.data(), *fpm = ws.fpm.data(), *fmp = ws.fmp.data(), *fmm = ws.fmm.data();

  for (int k = 0; k < P; ++k) {
    const int a = 2 * k, b = 2 * k + 1;
    const float *sxa = S + size_t(3 * a) * N, *sya = sxa + N, *sza = sya + N;
    const float *sxb = S + size_t(3 * b) * N, *syb = sxb + N, *szb = syb + N;
    const float *bxa = Bf + size_t(3 * a) * N, *bya = bxa + N, *bza = bya + N;
    const float *bxb = Bf + size_t(3 * b) * N, *byb = bxb + N, *bzb = byb + N;
    for (int i = 0; i < N; ++i) {
      const float sa_x = sxa[i], sa_y = sya[i], sa_z = sza[i];
      const float sb_x = sxb[i], sb_y = syb[i], sb_z = szb[i];
      const float ba_x = bxa[i], ba_y = bya[i], ba_z = bza[i];
      const float bb_x = bxb[i], bb_y = byb[i], bb_z = bzb[i];
      const float tqa_x = sa_y * ba_z - sa_z * ba_y, tqa_y = sa_z * ba_x - sa_x * ba_z, tqa_z = sa_x * ba_y - sa_y * ba_x;
      const float tqb_x = sb_y * bb_z - sb_z * bb_y, tqb_y = sb_z * bb_x - sb_x * bb_z, tqb_z = sb_x * bb_y - sb_y * bb_x;
      const float sba = sa_x * ba_x + sa_y * ba_y + sa_z * ba_z;
      const float sbb = sb_x * bb_x + sb_y * bb_y + sb_z * bb_z;
      const float q1a = sa_x * sa_x - sa_y * sa_y, q1b = sb_x * sb_x - sb_y * sb_y;
      const float q2a = 2.0f * sa_x * sa_y, q2b = 2.0f * sb_x * sb_y;
      const float tn2a = tqa_x * tqa_x + tqa_y * tqa_y + tqa_z * tqa_z;
      const float tn2b = tqb_x * tqb_x + tqb_y * tqb_y + tqb_z * tqb_z;

      fpp[size_t(0 * P + k) * N + i] = kInvSqrt2 * (sa_z - sb_z);
      fpp[size_t(1 * P + k) * N + i] = kInvSqrt2 * (ba_z - bb_z);
      fpp[size_t(2 * P + k) * N + i] = kInvSqrt2 * (sba + sbb);
      fpp[size_t(3 * P + k) * N + i] = kInvSqrt2 * (q1a - q1b);
      fpp[size_t(4 * P + k) * N + i] = kInvSqrt2 * (q2a + q2b);
      fpp[size_t(5 * P + k) * N + i] = kInvSqrt2 * (tn2a + tn2b);

      fpm[size_t(0 * P + k) * N + i] = kInvSqrt2 * (sa_z + sb_z);
      fpm[size_t(1 * P + k) * N + i] = kInvSqrt2 * (ba_z + bb_z);
      fpm[size_t(2 * P + k) * N + i] = kInvSqrt2 * (sba - sbb);
      fpm[size_t(3 * P + k) * N + i] = kInvSqrt2 * (q1a + q1b);
      fpm[size_t(4 * P + k) * N + i] = kInvSqrt2 * (q2a - q2b);
      fpm[size_t(5 * P + k) * N + i] = kInvSqrt2 * (tn2a - tn2b);

      fmp[size_t(0 * P + k) * N + i] = kInvSqrt2 * (sa_x + sb_y);
      fmp[size_t(1 * P + k) * N + i] = kInvSqrt2 * (sa_y + sb_x);
      fmp[size_t(2 * P + k) * N + i] = kInvSqrt2 * (ba_x + bb_y);
      fmp[size_t(3 * P + k) * N + i] = kInvSqrt2 * (ba_y + bb_x);
      fmp[size_t(4 * P + k) * N + i] = kInvSqrt2 * (tqa_x + tqb_y);
      fmp[size_t(5 * P + k) * N + i] = kInvSqrt2 * (tqa_y + tqb_x);

      fmm[size_t(0 * P + k) * N + i] = kInvSqrt2 * (sa_x - sb_y);
      fmm[size_t(1 * P + k) * N + i] = kInvSqrt2 * (sa_y - sb_x);
      fmm[size_t(2 * P + k) * N + i] = kInvSqrt2 * (ba_x - bb_y);
      fmm[size_t(3 * P + k) * N + i] = kInvSqrt2 * (ba_y - bb_x);
      fmm[size_t(4 * P + k) * N + i] = kInvSqrt2 * (tqa_x - tqb_y);
      fmm[size_t(5 * P + k) * N + i] = kInvSqrt2 * (tqa_y - tqb_x);
    }
  }
  for (int i = 0; i < N; ++i) {
    const int r = i / C, c = i % C, t = st.ct[i];
    const float e_tb = (r == 0 || r == R - 1) ? 1.0f : 0.0f;
    const float e_lr = (c == 0 || c == C - 1) ? 1.0f : 0.0f;
    const float o_tb = float(r == 0) - float(r == R - 1);
    const float o_lr = float(c == 0) - float(c == C - 1);
    fpp[size_t(6 * P + 0) * N + i] = (t != 2) ? 1.0f : 0.0f;
    fpp[size_t(6 * P + 1) * N + i] = (t == 2) ? 1.0f : 0.0f;
    fpp[size_t(6 * P + 2) * N + i] = e_tb + e_lr;
    fpm[size_t(6 * P + 0) * N + i] = (t == 0) ? 1.0f : (t == 1 ? -1.0f : 0.0f);
    fpm[size_t(6 * P + 1) * N + i] = e_tb - e_lr;
    fmp[size_t(6 * P + 0) * N + i] = o_tb + o_lr;
    fmm[size_t(6 * P + 0) * N + i] = o_tb - o_lr;
  }

  Matmul(m.st_Wpp.data(), De_h, cf.Fpp(), fpp, N, u_out, false);
  for (int ch = 0; ch < De_h; ++ch) {
    const float b = m.st_bpp[ch];
    float* dst = u_out + size_t(ch) * N;
    for (int i = 0; i < N; ++i) dst[i] += b;
  }
  Matmul(m.st_Wpm.data(), De_h, cf.Fpm(), fpm, N, u_out + size_t(De_h) * N, false);
  Matmul(m.st_Wmp.data(), Do_h, cf.Fmp(), fmp, N, u_out + size_t(De) * N, false);
  Matmul(m.st_Wmm.data(), Do_h, cf.Fmm(), fmm, N, u_out + size_t(De + Do_h) * N, false);
}

inline void CatcherTick(const Model& m, float* x, const float* u, Workspace& ws) {
  const Config& cf = m.cfg;
  const int N = ws.N, De_h = cf.de_h, Do_h = cf.do_h, De = cf.De(), Do = cf.Do(), Dtot = cf.Dtot();
  const int Hp = cf.Hp, dh = cf.dh, dve = cf.dve, dvo = cf.dvo;
  const int Me = cf.me, Mo = cf.mo, Moo = cf.moo, Cpp = cf.Cpp();
  const float isd = 1.0f / std::sqrt(float(dh));

  // 0) Pre-tick stem tether
  for (int c = 0; c < Dtot; ++c) {
    const float al = m.cat_alpha[c], omal = 1.0f - al;
    float* xc = x + size_t(c) * N;
    const float* uc = u + size_t(c) * N;
    for (int i = 0; i < N; ++i) xc[i] = omal * xc[i] + al * uc[i];
  }

  // 1) Exact C2 x sigma Local 2-ring Hex DW + Dirac Skew-Gradient + PW
  RmsAll(x, Dtot, N, m.cat_g1.data(), ws.nx.data());
  auto do_spatial = [&](const float* src, int ch_cnt, const float* dw, const float* fl,
                        const float* drmp, const float* drmm,
                        float* out_same, float* out_flip, float* out_gmp, float* out_gmm) {
    for (int c = 0; c < ch_cnt; ++c) {
      const float* xc = src + size_t(c) * N;
      const float* kd = dw + size_t(c) * 5;
      const float* kf = fl + size_t(c) * 2;
      const float* kmp = drmp + size_t(c) * 3;
      const float* kmm = drmm + size_t(c) * 3;
      float* ys = out_same + size_t(c) * N;
      float* yf = out_flip + size_t(c) * N;
      float* ymp = out_gmp + size_t(c) * N;
      float* ymm = out_gmm + size_t(c) * N;
      for (int i = 0; i < N; ++i) {
        float S6[6], D6[6];
        for (int p = 0; p < kHalf; ++p) {
          const int j1 = ws.nbp[size_t(p) * N + i], j2 = ws.nbm[size_t(p) * N + i];
          const float vp = (j1 >= 0) ? xc[j1] : 0.0f;
          const float vm = (j2 >= 0) ? xc[j2] : 0.0f;
          S6[p] = vp + vm;
          D6[p] = vp - vm;
        }
        ys[i] = kd[0] * xc[i] + kd[1] * (S6[0] + S6[1]) + kd[2] * S6[2] + kd[3] * S6[3] + kd[4] * (S6[4] + S6[5]);
        yf[i] = kf[0] * (S6[0] - S6[1]) + kf[1] * (S6[4] - S6[5]);
        ymp[i] = kmp[0] * (D6[0] + D6[1]) + kmp[1] * D6[3] + kmp[2] * (D6[4] - D6[5]);
        ymm[i] = kmm[0] * (D6[0] - D6[1]) + kmm[1] * D6[2] + kmm[2] * (D6[4] + D6[5]);
      }
    }
  };
  const float* ep = ws.nx.data();
  const float* em = ep + size_t(De_h) * N;
  const float* op = ep + size_t(De) * N;
  const float* om = op + size_t(Do_h) * N;

  // loc_pp = [c_pp, f_pm2pp, g_op2ep, g_om2ep]
  // loc_pm = [c_pm, f_pp2pm, g_om2em, g_op2em]
  // loc_mp = [c_mp, f_mm2mp, g_ep2op, g_em2op]
  // loc_mm = [c_mm, f_mp2mm, g_em2om, g_ep2om]
  do_spatial(ep, De_h, m.dw_pp.data(), m.fl_pp.data(), m.dr_mp_e.data(), m.dr_mm_e.data(),
             ws.loc_pp.data(), ws.loc_pm.data() + size_t(De_h) * N,
             ws.loc_mp.data() + size_t(Do) * N, ws.loc_mm.data() + size_t(Do + De_h) * N);
  do_spatial(em, De_h, m.dw_pm.data(), m.fl_pm.data(), m.dr_mp_e.data() + size_t(De_h) * 3, m.dr_mm_e.data() + size_t(De_h) * 3,
             ws.loc_pm.data(), ws.loc_pp.data() + size_t(De_h) * N,
             ws.loc_mm.data() + size_t(Do) * N, ws.loc_mp.data() + size_t(Do + De_h) * N);
  do_spatial(op, Do_h, m.dw_mp.data(), m.fl_mp.data(), m.dr_mp_o.data(), m.dr_mm_o.data(),
             ws.loc_mp.data(), ws.loc_mm.data() + size_t(Do_h) * N,
             ws.loc_pp.data() + size_t(De) * N, ws.loc_pm.data() + size_t(De + Do_h) * N);
  do_spatial(om, Do_h, m.dw_mm.data(), m.fl_mm.data(), m.dr_mp_o.data() + size_t(Do_h) * 3, m.dr_mm_o.data() + size_t(Do_h) * 3,
             ws.loc_mm.data(), ws.loc_mp.data() + size_t(Do_h) * N,
             ws.loc_pm.data() + size_t(De) * N, ws.loc_pp.data() + size_t(De + Do_h) * N);

  Matmul(m.pw_pp.data(), De_h, Dtot, ws.loc_pp.data(), N, ws.tmp_x.data(), false);
  Matmul(m.pw_pm.data(), De_h, Dtot, ws.loc_pm.data(), N, ws.tmp_x.data() + size_t(De_h) * N, false);
  Matmul(m.pw_mp.data(), Do_h, Dtot, ws.loc_mp.data(), N, ws.tmp_x.data() + size_t(De) * N, false);
  Matmul(m.pw_mm.data(), Do_h, Dtot, ws.loc_mm.data(), N, ws.tmp_x.data() + size_t(De + Do_h) * N, false);
  for (int c = 0; c < Dtot; ++c) {
    const float s = m.ls1[c];
    float* xc = x + size_t(c) * N;
    const float* tc = ws.tmp_x.data() + size_t(c) * N;
    for (int i = 0; i < N; ++i) xc[i] += s * tc[i];
  }

  // 2) Exact sigma-paired Polar Multipole Attention (Hp pairs = 2*Hp heads)
  RmsAll(x, Dtot, N, m.cat_g3.data(), ws.nx.data());
  auto pair_proj = [&](const float* W, int out, int hdim, const float* xp, const float* xm, float* a, float* b) {
    MatmulSub(W, out, 2 * hdim, 0, hdim, xp, N, a);
    MatmulSub(W, out, 2 * hdim, hdim, hdim, xm, N, b);
    const size_t tot = size_t(out) * N;
    for (size_t i = 0; i < tot; ++i) {
      const float p = a[i], q = b[i];
      a[i] = p + q; b[i] = p - q;
    }
  };
  pair_proj(m.att_Wq.data(), Hp * dh, De_h, ep, em, ws.qa.data(), ws.qb.data());
  pair_proj(m.att_Wk.data(), Hp * dh, De_h, ep, em, ws.ka.data(), ws.kb.data());
  pair_proj(m.att_Wve.data(), Hp * dve, De_h, ep, em, ws.vea.data(), ws.veb.data());
  pair_proj(m.att_Wvo.data(), Hp * dvo, Do_h, op, om, ws.voa.data(), ws.vob.data());

  auto run_heads = [&](const float* Q, const float* K, const float* VE, const float* VO,
                       const float* bias, float* AE, float* AO) {
    for (int h = 0; h < Hp; ++h) {
      const float* bh = bias + size_t(h) * N * N;
      for (int i = 0; i < N; ++i) {
        float mx = -1e30f;
        for (int j = 0; j < N; ++j) {
          float s = 0.0f;
          for (int d = 0; d < dh; ++d) s += Q[size_t(h * dh + d) * N + i] * K[size_t(h * dh + d) * N + j];
          s = s * isd + bh[size_t(i) * N + j];
          ws.att_w[j] = s;
          mx = std::max(mx, s);
        }
        float zsum = 0.0f;
        for (int j = 0; j < N; ++j) { ws.att_w[j] = std::exp(ws.att_w[j] - mx); zsum += ws.att_w[j]; }
        const float iz = 1.0f / zsum;
        for (int d = 0; d < dve; ++d) {
          const float* v = VE + size_t(h * dve + d) * N;
          float acc = 0.0f;
          for (int j = 0; j < N; ++j) acc += ws.att_w[j] * v[j];
          AE[size_t(h * dve + d) * N + i] = acc * iz;
        }
        for (int d = 0; d < dvo; ++d) {
          const float* v = VO + size_t(h * dvo + d) * N;
          float acc = 0.0f;
          for (int j = 0; j < N; ++j) acc += ws.att_w[j] * v[j];
          AO[size_t(h * dvo + d) * N + i] = acc * iz;
        }
      }
    }
  };
  run_heads(ws.qa.data(), ws.ka.data(), ws.vea.data(), ws.voa.data(), ws.bias_a.data(), ws.aea.data(), ws.aoa.data());
  run_heads(ws.qb.data(), ws.kb.data(), ws.veb.data(), ws.vob.data(), ws.bias_b.data(), ws.aeb.data(), ws.aob.data());

  for (size_t i = 0; i < size_t(Hp * dve) * N; ++i) {
    ws.sum_buf[i] = ws.aea[i] + ws.aeb[i];
    ws.diff_buf[i] = ws.aea[i] - ws.aeb[i];
  }
  Matmul(m.att_Woe_pp.data(), De_h, Hp * dve, ws.sum_buf.data(), N, ws.tmp_x.data(), false);
  Matmul(m.att_Woe_pm.data(), De_h, Hp * dve, ws.diff_buf.data(), N, ws.tmp_x.data() + size_t(De_h) * N, false);
  for (size_t i = 0; i < size_t(Hp * dvo) * N; ++i) {
    ws.sum_buf[i] = ws.aoa[i] + ws.aob[i];
    ws.diff_buf[i] = ws.aoa[i] - ws.aob[i];
  }
  Matmul(m.att_Woo_mp.data(), Do_h, Hp * dvo, ws.sum_buf.data(), N, ws.tmp_x.data() + size_t(De) * N, false);
  Matmul(m.att_Woo_mm.data(), Do_h, Hp * dvo, ws.diff_buf.data(), N, ws.tmp_x.data() + size_t(De + Do_h) * N, false);
  for (int c = 0; c < Dtot; ++c) {
    const float s = m.ls3[c];
    float* xc = x + size_t(c) * N;
    const float* tc = ws.tmp_x.data() + size_t(c) * N;
    for (int i = 0; i < N; ++i) xc[i] += s * tc[i];
  }

  // 3) Pure Linear GlobalPool-SE (ZERO SiLU, ZERO tanh!) + Pure-Cubic MLP + Odd x Odd
  RmsAll(x, Dtot, N, m.cat_g2.data(), ws.nx.data());
  const float invN = 1.0f / float(N);
  for (int c = 0; c < De_h; ++c) {
    float sp = 0.0f, sp2 = 0.0f, sm = 0.0f, sm2 = 0.0f;
    const float* cp = ep + size_t(c) * N;
    const float* cm = em + size_t(c) * N;
    for (int i = 0; i < N; ++i) { sp += cp[i]; sp2 += cp[i] * cp[i]; sm += cm[i]; sm2 += cm[i] * cm[i]; }
    ws.ctx_pp[c] = sp * invN;
    ws.ctx_pp[De_h + c] = std::sqrt(sp2 * invN + 1e-6f);
    ws.ctx_pp[2 * De_h + c] = std::sqrt(sm2 * invN + 1e-6f);
    ws.ctx_pm[c] = sm * invN;
  }
  for (int c = 0; c < Do_h; ++c) {
    float s1 = 0.0f, s2 = 0.0f;
    const float* cp = op + size_t(c) * N;
    const float* cm = om + size_t(c) * N;
    for (int i = 0; i < N; ++i) { s1 += cp[i] * cp[i]; s2 += cm[i] * cm[i]; }
    ws.ctx_pp[3 * De_h + c] = std::sqrt(s1 * invN + 1e-6f);
    ws.ctx_pp[3 * De_h + Do_h + c] = std::sqrt(s2 * invN + 1e-6f);
  }
  if (cf.se_r > 0) {
    for (int r = 0; r < cf.se_r; ++r) {
      float acc = 0.0f;
      for (int c = 0; c < Cpp; ++c) acc += m.se_W1pp[size_t(r) * Cpp + c] * ws.ctx_pp[c];
      ws.se_h[r] = acc;
    }
    for (int r = 0; r < Cpp; ++r) {
      float acc = m.se_bpp[r];
      for (int c = 0; c < cf.se_r; ++c) acc += m.se_W2pp[size_t(r) * cf.se_r + c] * ws.se_h[c];
      ws.se_pp[r] = acc;
    }
  } else {
    for (int r = 0; r < Cpp; ++r) {
      float acc = m.se_bpp[r];
      for (int c = 0; c < Cpp; ++c) acc += m.se_Wpp[size_t(r) * Cpp + c] * ws.ctx_pp[c];
      ws.se_pp[r] = acc;
    }
  }
  for (int r = 0; r < De_h; ++r) {
    float acc = 0.0f;
    for (int c = 0; c < De_h; ++c) acc += m.se_Wpm[size_t(r) * De_h + c] * ws.ctx_pm[c];
    ws.se_pm[r] = acc;
  }

  float* eps = ws.x_s.data();
  float* ems = eps + size_t(De_h) * N;
  float* ops = eps + size_t(De) * N;
  float* oms = ops + size_t(Do_h) * N;
  for (int c = 0; c < De_h; ++c) {
    const float sp = 1.0f + ws.se_pp[c], sm = 1.0f + ws.se_pp[De_h + c];
    const float bp = ws.se_pp[2 * De_h + c], bm = ws.se_pm[c];
    for (int i = 0; i < N; ++i) {
      eps[size_t(c) * N + i] = ep[size_t(c) * N + i] * sp + bp;
      ems[size_t(c) * N + i] = em[size_t(c) * N + i] * sm + bm;
    }
  }
  for (int c = 0; c < Do_h; ++c) {
    const float sp = 1.0f + ws.se_pp[3 * De_h + c], sm = 1.0f + ws.se_pp[3 * De_h + Do_h + c];
    for (int i = 0; i < N; ++i) {
      ops[size_t(c) * N + i] = op[size_t(c) * N + i] * sp;
      oms[size_t(c) * N + i] = om[size_t(c) * N + i] * sm;
    }
  }

  // Even Pure Cubic (sigma-conjugate pairs a, b)
  pair_proj(m.cb_Wge.data(), Me, De_h, eps, ems, ws.gp.data(), ws.gm.data());
  if (!cf.tied_cubic) {
    pair_proj(m.cb_Wue.data(), Me, De_h, eps, ems, ws.up.data(), ws.um.data());
    for (int r = 0; r < Me; ++r) {
      const float c0 = m.cb_ce[3 * r + 0], c1 = m.cb_ce[3 * r + 1], c2 = m.cb_ce[3 * r + 2];
      const float *ga = &ws.gp[size_t(r) * N], *gb = &ws.gm[size_t(r) * N];
      const float *ua = &ws.up[size_t(r) * N], *ub = &ws.um[size_t(r) * N];
      float *sa = &ws.sum_buf[size_t(r) * N], *df = &ws.diff_buf[size_t(r) * N];
      for (int i = 0; i < N; ++i) {
        const float ha = (c0 + ga[i] * (c1 + c2 * ga[i])) * ua[i];
        const float hb = (c0 + gb[i] * (c1 + c2 * gb[i])) * ub[i];
        sa[i] = ha + hb; df[i] = ha - hb;
      }
    }
  } else {
    for (int r = 0; r < Me; ++r) {
      const float c0 = m.cb_ce[3 * r + 0], c1 = m.cb_ce[3 * r + 1], c2 = m.cb_ce[3 * r + 2];
      const float *ga = &ws.gp[size_t(r) * N], *gb = &ws.gm[size_t(r) * N];
      float *sa = &ws.sum_buf[size_t(r) * N], *df = &ws.diff_buf[size_t(r) * N];
      for (int i = 0; i < N; ++i) {
        const float ha = (c0 + ga[i] * (c1 + c2 * ga[i])) * ga[i];
        const float hb = (c0 + gb[i] * (c1 + c2 * gb[i])) * gb[i];
        sa[i] = ha + hb; df[i] = ha - hb;
      }
    }
  }
  Matmul(m.cb_Wde_pp.data(), De_h, Me, ws.sum_buf.data(), N, ws.tmp_x.data(), false);
  Matmul(m.cb_Wde_pm.data(), De_h, Me, ws.diff_buf.data(), N, ws.tmp_x.data() + size_t(De_h) * N, false);

  // Odd Pure Cubic
  pair_proj(m.cb_Wgo.data(), Mo, De_h, eps, ems, ws.gop.data(), ws.gom.data());
  pair_proj(m.cb_Wuo.data(), Mo, Do_h, ops, oms, ws.uop.data(), ws.uom.data());
  for (int r = 0; r < Mo; ++r) {
    const float c0 = m.cb_co[3 * r + 0], c1 = m.cb_co[3 * r + 1], c2 = m.cb_co[3 * r + 2];
    const float *ga = &ws.gop[size_t(r) * N], *gb = &ws.gom[size_t(r) * N];
    const float *ua = &ws.uop[size_t(r) * N], *ub = &ws.uom[size_t(r) * N];
    float *sa = &ws.sum_buf[size_t(r) * N], *df = &ws.diff_buf[size_t(r) * N];
    for (int i = 0; i < N; ++i) {
      const float ha = (c0 + ga[i] * (c1 + c2 * ga[i])) * ua[i];
      const float hb = (c0 + gb[i] * (c1 + c2 * gb[i])) * ub[i];
      sa[i] = ha + hb; df[i] = ha - hb;
    }
  }
  Matmul(m.cb_Wdo_mp.data(), Do_h, Mo, ws.sum_buf.data(), N, ws.tmp_x.data() + size_t(De) * N, false);
  Matmul(m.cb_Wdo_mm.data(), Do_h, Mo, ws.diff_buf.data(), N, ws.tmp_x.data() + size_t(De + Do_h) * N, false);

  // Non-reciprocal Odd x Odd chiral flux
  pair_proj(m.oo_W1.data(), Moo, Do_h, ops, oms, ws.p1p.data(), ws.p1m.data());
  pair_proj(m.oo_W2.data(), Moo, Do_h, ops, oms, ws.p2p.data(), ws.p2m.data());
  for (size_t i = 0; i < size_t(Moo) * N; ++i) {
    const float oa = ws.p1p[i] * ws.p2p[i];
    const float ob = ws.p1m[i] * ws.p2m[i];
    ws.sum_buf[i] = oa + ob;
    ws.diff_buf[i] = oa - ob;
  }
  Matmul(m.oo_Wpp.data(), De_h, Moo, ws.sum_buf.data(), N, ws.tmp_x.data(), true);
  Matmul(m.oo_Wpm.data(), De_h, Moo, ws.diff_buf.data(), N, ws.tmp_x.data() + size_t(De_h) * N, true);

  for (int c = 0; c < Dtot; ++c) {
    const float s = m.ls2[c];
    float* xc = x + size_t(c) * N;
    const float* tc = ws.tmp_x.data() + size_t(c) * N;
    for (int i = 0; i < N; ++i) xc[i] += s * tc[i];
  }
}

inline void RelaxCatcher(const Model& m, State& st, const float* u, int ticks, Workspace& ws) {
  ws.Prepare(m, st.R, st.C);
  for (int k = 0; k < ticks; ++k) CatcherTick(m, st.X.data(), u, ws);
}

inline void Readout(const Model& m, const State& st, Workspace& ws, float* logits, float* value, float* margin) {
  ws.Prepare(m, st.R, st.C);
  const Config& cf = m.cfg;
  const int N = ws.N, De = cf.De(), Do = cf.Do(), Dtot = cf.Dtot(), Z = cf.Z();
  RmsAll(st.X.data(), Dtot, N, m.gf.data(), ws.nx.data());
  const float* ne = ws.nx.data();
  const float* no = ne + size_t(De) * N;
  const float invN = 1.0f / float(N);
  std::vector<float> z(size_t(Z), 0.0f);
  for (int c = 0; c < De; ++c) {
    float s = 0.0f, s2 = 0.0f;
    for (int i = 0; i < N; ++i) { const float a = ne[size_t(c) * N + i]; s += a; s2 += a * a; }
    z[c] = s * invN;
    z[De + c] = std::sqrt(s2 * invN + 1e-6f);
  }
  for (int c = 0; c < Do; ++c) {
    float s2 = 0.0f;
    for (int i = 0; i < N; ++i) { const float a = no[size_t(c) * N + i]; s2 += a * a; }
    z[2 * De + c] = std::sqrt(s2 * invN + 1e-6f);
  }
  float oh_mean[3] = {0.0f, 0.0f, 0.0f};
  for (int i = 0; i < N; ++i) {
    if (st.ct[i] >= 3) throw std::runtime_error("pdec3::Readout: invalid cell type");
    oh_mean[st.ct[i]] += 1.0f;
  }
  for (int q = 0; q < 3; ++q) z[2 * De + Do + q] = oh_mean[q] * invN;

  float sv = m.h_bv[0], sm = m.h_bm[0];
  for (int c = 0; c < Z; ++c) { sv += m.h_wv[c] * z[c]; sm += m.h_wm[c] * z[c]; }
  if (value) *value = std::tanh(sv);
  if (margin) *margin = std::tanh(sm);
  if (logits) {
    std::vector<float> vz(size_t(cf.pr), 0.0f);
    for (int r = 0; r < cf.pr; ++r) {
      float s = 0.0f;
      for (int c = 0; c < Z; ++c) s += m.p_V[size_t(r) * Z + c] * z[c];
      vz[r] = s;
    }
    for (int i = 0; i < N; ++i) {
      float s = m.p_b[0];
      for (int c = 0; c < De; ++c) s += m.p_w[c] * ne[size_t(c) * N + i];
      for (int r = 0; r < cf.pr; ++r) {
        float u = 0.0f;
        for (int c = 0; c < De; ++c) u += m.p_U[size_t(r) * De + c] * ne[size_t(c) * N + i];
        s += u * vz[r];
      }
      logits[i] = s;
    }
  }
}

inline void EvalCold(const Model& m, int R, int C, const uint8_t* ct, Workspace& ws, State& st,
                     float* logits, float* value, float* margin, int K_pde = -1, int K_cat = -1) {
  ws.Prepare(m, R, C);
  InitCold(m, R, C, ct, st);
  RelaxPde(m, st, K_pde < 0 ? m.cfg.K_pde : K_pde, ws);
  Field(m, st, ws, ws.Bf.data());
  ComputeStem(m, st, ws, ws.Bf.data(), ws.u.data());
  std::memcpy(st.X.data(), ws.u.data(), sizeof(float) * st.X.size());
  RelaxCatcher(m, st, ws.u.data(), K_cat < 0 ? m.cfg.K_cat : K_cat, ws);
  Readout(m, st, ws, logits, value, margin);
}

inline void EvalWarm(const Model& m, State& st, Workspace& ws,
                     float* logits, float* value, float* margin, int k_pde = -1, int k_cat = -1) {
  ws.Prepare(m, st.R, st.C);
  RelaxPde(m, st, k_pde < 0 ? m.cfg.Kw_pde : k_pde, ws);
  Field(m, st, ws, ws.Bf.data());
  ComputeStem(m, st, ws, ws.Bf.data(), ws.u.data());
  RelaxCatcher(m, st, ws.u.data(), k_cat < 0 ? m.cfg.Kw_cat : k_cat, ws);
  Readout(m, st, ws, logits, value, margin);
}

inline double Flops(const Model& m, int R, int C, int K_pde, int K_cat, bool warm) {
  const Config& cf = m.cfg;
  const double N = double(R) * C, D = cf.D(), Hs = cf.hs, M = cf.m_on;
  const double De = cf.De(), Do = cf.Do(), De_h = cf.de_h, Do_h = cf.do_h, Dtot = cf.Dtot();
  const double pde_tick = N * (2 * 12 * D * D + 2 * D * D + 3 * D + 2 * 2 * M * D + 14 * M + 6 * D + 40 * Hs);
  double f = (K_pde + 1) * pde_tick + (warm ? 0.0 : N * D);
  f += N * (24 * Hs + 2 * (De_h * (cf.Fpp() + cf.Fpm()) + Do_h * (cf.Fmp() + cf.Fmm())));
  const double rmsf = N * (4 * Dtot);
  const double cat_loc = N * (3 * Dtot) + rmsf + N * (2 * (7 * Dtot + 6 * Dtot) + 2 * Dtot * Dtot);
  const double Hp = cf.Hp, Htot = 2 * Hp;
  double cat_att = rmsf + N * 2 * (2 * Hp * cf.dh * De + 2 * Hp * cf.dve * De + 2 * Hp * cf.dvo * Do);
  cat_att += 2 * N * N * (Htot * cf.dh) + 6 * N * N * Htot + 2 * N * N * (Htot * (cf.dve + cf.dvo));
  const double Cpp = cf.Cpp();
  const double se_ops = N * (4 * De + 2 * Do) + (cf.se_r > 0 ? 4 * cf.se_r * Cpp : 2 * Cpp * Cpp) + 2 * De_h * De_h;
  const double mlp_e = (cf.tied_cubic ? 2.0 : 3.0) * cf.me * De;
  const double mlp_o = cf.mo * (De + 2 * Do);
  const double oo = cf.moo * (2 * Do + De);
  const double cat_mlp = rmsf + se_ops + N * (2 * (mlp_e + mlp_o + oo) + 5 * (2 * cf.me + 2 * cf.mo) + 2 * cf.moo + 4 * Dtot);
  f += K_cat * (cat_loc + cat_att + cat_mlp);
  const double Z = cf.Z();
  f += rmsf + N * (4 * De + 2 * Do) + 4 * Z + 2 * cf.pr * Z + N * (2 * De + 2 * cf.pr * De + 2 * cf.pr);
  return f;
}
inline double FlopsCold(const Model& m, int R, int C) { return Flops(m, R, C, m.cfg.K_pde, m.cfg.K_cat, false); }
inline double FlopsWarm(const Model& m, int R, int C, int kp, int kc) { return Flops(m, R, C, kp, kc, true); }

}  // namespace pdec3
