/*
 * Pure C++/CUDA Central Finite-Difference Gradient & Forward Parity Verifier for Strip-7 Dual-Stage Trainer
 * (`cuda_fused/test_s7_gradcheck.cu`, ExactXAXB coupled fixed-point contract). ZERO PyTorch dependency!
 *
 * Verifies against `S7CudaTrainer` (`s7_train_common.cuh` + `s7_param_spec.h`):
 *   1. Exact ForwardEval parity vs golden FP64 `ref_vectors_xaxb.bin` (cold11 (24,4+4), ExactXAXB
 *      w1=(4,1+1) [kc=2], w2=(4,1+2) [kc=3], w3=(4,2+2) [kc=4] trailer, cold9 (24,4+4); 0 argmax
 *      mismatches FP32, max|dlg| <= 1e-4 FP32 / <= 0.15 BF16, 0 NaN/Inf) + exact `C2` & `sigma`
 *      equivariance on BOTH 11x11 & 9x9 for COLD and WARM ExactXAXB (`S`, `X_A`, `X_B`, `lg`, `v` <= 1e-5)!
 *   2. Exact Central Finite-Difference Gradient Check on ALL 144/144 Strip-7 parameter tensors
 *      (Stage-1 PDE + Stem + Stage-2A + Stage-2B + Readout) + ALL 8/8 AuxPdeHead tensors,
 *      testing full cold + lam_fp + symmetric 0.5/0.5 lam_cfp (both 2A & 2B!) + lam_aux graph!
 *   3. Multi-Hop ExactXAXB Warm-Start Adjoint Check (`ForwardBackwardWarmProbe`, kw_p=4, kw_2a=1,
 *      kw_2b=2, grad_hops=2 from fixed detached `(S_det, XA_det, XB_det)`) covering Stage-1 PDE,
 *      Stem, Stage-2A (`==1` fast path + `XA` recurrence), Stage-2B (`>1` recompute + `XB` recurrence
 *      + lower-triangular `X_A` anchor adjoint!), and Readout!
 *   4. STE QAT Check (`qat_all=true, qat_nf4=true`): confirms 144/144 finite non-zero grads,
 *      exact `127,390 B <= 128,000 B` packed payload, and bit-parity (`<= 5e-5`) between GPU QAT
 *      forward and native `SavePdecS7Bin(..., quant=true)`!
 */
#include "s7_param_spec.h"
#include "s6_dataset.h"
#include "s7_train_common.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace s7train;

static int Argmax(const float* a, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i) if (a[i] > a[best]) best = i;
    return best;
}

static void FlipC2Board(const uint8_t* src, uint8_t* dst, int N) {
    for (int i = 0; i < N; ++i) dst[i] = src[N - 1 - i];
}

static void FlipSigmaBoard(const uint8_t* src, uint8_t* dst, int R, int C) {
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            uint8_t v = src[r * C + c];
            if (v == 0) v = 1;
            else if (v == 1) v = 0;
            dst[c * R + r] = v;
        }
    }
}

// Exact MapStateToOpponentFrame on host for ExactXAXB:
// S: [B, 36, N] transpose + swap spin pairs/x<->y/-z
// X: [B, 224, N] = [X_A(112, N), X_B(112, N)] transpose + sigma signs independently on X_A and X_B!
static void MapStateToOppHost(int sz, int B, const float* S_in, const float* X_in,
                              float* S_out, float* X_out) {
    const int N = sz * sz;
    for (int b = 0; b < B; ++b) {
        for (int r = 0; r < sz; ++r) {
            for (int c = 0; c < sz; ++c) {
                const int i = r * sz + c;
                const int it = c * sz + r;
                for (int k = 0; k < kS7P; ++k) {
                    const int a = 2 * k, bb = 2 * k + 1;
                    auto si = [&](int h, int comp, int cell) { return S_in[(b * kS7D + 3 * h + comp) * N + cell]; };
                    auto so = [&](int h, int comp, int cell) -> float& { return S_out[(b * kS7D + 3 * h + comp) * N + cell]; };
                    so(a,  0, it) =  si(bb, 1, i);
                    so(a,  1, it) =  si(bb, 0, i);
                    so(a,  2, it) = -si(bb, 2, i);
                    so(bb, 0, it) =  si(a,  1, i);
                    so(bb, 1, it) =  si(a,  0, i);
                    so(bb, 2, it) = -si(a,  2, i);
                }
                for (int st = 0; st < 2; ++st) {
                    for (int ch = 0; ch < kS7Dtot; ++ch) {
                        const float sgn = ((ch >= kS7Deh && ch < kS7De) || (ch >= kS7De + kS7Doh)) ? -1.0f : 1.0f;
                        const size_t base = size_t((b * 2 + st) * kS7Dtot + ch) * N;
                        X_out[base + it] = sgn * X_in[base + i];
                    }
                }
            }
        }
    }
}

static int CheckForwardParity(S7CudaTrainer& tr, const char* bin_path, const char* rv_path) {
    std::printf("\n[TEST 1] ExactXAXB ForwardEval Parity (Cold11, w(1+1)/w(1+2)/w(2+2), Cold9) + Cold/Warm C2 x sigma Symmetry\n");
    std::vector<float> params;
    LoadPdecS7RawParams(bin_path, params);
    tr.UploadParams(params.data());

    std::ifstream f(rv_path, std::ios::binary);
    if (!f) {
        std::printf("  ERROR: cannot open %s\n", rv_path);
        return 1;
    }
    int32_t nb = 0, S11 = 0, nb9 = 0;
    double fc_py = 0, fw1_py = 0, fw2_py = 0;
    f.read(reinterpret_cast<char*>(&nb), 4);
    f.read(reinterpret_cast<char*>(&S11), 4);
    f.read(reinterpret_cast<char*>(&nb9), 4);
    f.read(reinterpret_cast<char*>(&fc_py), 8);
    f.read(reinterpret_cast<char*>(&fw1_py), 8);
    f.read(reinterpret_cast<char*>(&fw2_py), 8);
    const int N11 = S11 * S11, N9 = 81;
    std::vector<uint8_t> ct11(size_t(nb) * N11), ct9(size_t(nb9) * N9);
    std::vector<int32_t> moves(nb);
    std::vector<float> lgc(size_t(nb) * N11), vc(nb), mc(nb);
    std::vector<float> lgw1(size_t(nb) * N11), vw1(nb), mw1(nb);
    std::vector<float> lgw2(size_t(nb) * N11), vw2(nb), mw2(nb);
    std::vector<float> lg9(size_t(nb9) * N9), v9(nb9), m9(nb9);
    f.read(reinterpret_cast<char*>(ct11.data()), ct11.size());
    f.read(reinterpret_cast<char*>(moves.data()), moves.size() * 4);
    f.read(reinterpret_cast<char*>(lgc.data()), lgc.size() * 4);
    f.read(reinterpret_cast<char*>(vc.data()), vc.size() * 4);
    f.read(reinterpret_cast<char*>(mc.data()), mc.size() * 4);
    f.read(reinterpret_cast<char*>(lgw1.data()), lgw1.size() * 4);
    f.read(reinterpret_cast<char*>(vw1.data()), vw1.size() * 4);
    f.read(reinterpret_cast<char*>(mw1.data()), mw1.size() * 4);
    f.read(reinterpret_cast<char*>(lgw2.data()), lgw2.size() * 4);
    f.read(reinterpret_cast<char*>(vw2.data()), vw2.size() * 4);
    f.read(reinterpret_cast<char*>(mw2.data()), mw2.size() * 4);
    f.read(reinterpret_cast<char*>(ct9.data()), ct9.size());
    f.read(reinterpret_cast<char*>(lg9.data()), lg9.size() * 4);
    f.read(reinterpret_cast<char*>(v9.data()), v9.size() * 4);
    f.read(reinterpret_cast<char*>(m9.data()), m9.size() * 4);

    // Optional ExactXAXB trailer ("XAXB" magic = 0x42584158u, kc_w3 = 4 -> (2+2))
    bool has_w3 = false;
    uint32_t magic_w3 = 0, kc_w3 = 0;
    std::vector<float> lgw3, vw3, mw3;
    if (f.read(reinterpret_cast<char*>(&magic_w3), 4) && magic_w3 == 0x42584158u &&
        f.read(reinterpret_cast<char*>(&kc_w3), 4)) {
        lgw3.resize(size_t(nb) * N11);
        vw3.resize(nb);
        mw3.resize(nb);
        if (f.read(reinterpret_cast<char*>(lgw3.data()), lgw3.size() * 4) &&
            f.read(reinterpret_cast<char*>(vw3.data()), vw3.size() * 4) &&
            f.read(reinterpret_cast<char*>(mw3.data()), mw3.size() * 4)) {
            has_w3 = true;
        }
    }

    // Build opponent-frame child boards after playing `moves[b]` on `ct11[b]`
    std::vector<uint8_t> ct11_child(size_t(nb) * N11);
    for (int b = 0; b < nb; ++b) {
        std::vector<uint8_t> tmp(ct11.begin() + size_t(b) * N11, ct11.begin() + size_t(b + 1) * N11);
        tmp[moves[b]] = 0;  // current player (0) places stone at moves[b]
        FlipSigmaBoard(tmp.data(), ct11_child.data() + size_t(b) * N11, S11, S11);
    }

    int fail = 0;
    for (int mode = 0; mode < 2; ++mode) {
        const bool use_bf16 = (mode == 1);
        std::vector<float> o_lg(size_t(nb) * N11), o_v(nb), o_m(nb);
        std::vector<float> S_cold(size_t(nb) * kS7D * N11), X_cold(size_t(nb) * 2 * kS7Dtot * N11);
        std::vector<float> S_opp(size_t(nb) * kS7D * N11),  X_opp(size_t(nb) * 2 * kS7Dtot * N11);
        std::vector<float> o_lgw1(size_t(nb) * N11), o_vw1(nb), o_mw1(nb);
        std::vector<float> o_lgw2(size_t(nb) * N11), o_vw2(nb), o_mw2(nb);
        std::vector<float> o_lgw3(size_t(nb) * N11), o_vw3(nb), o_mw3(nb);
        std::vector<float> o_lg9(size_t(nb9) * N9), o_v9(nb9), o_m9(nb9);

        tr.ForwardEval(11, 11, nb, ct11.data(), kS7Kpde, kS7K2a, kS7K2b, use_bf16, false, false,
                       o_lg.data(), o_v.data(), o_m.data(), nullptr, nullptr, S_cold.data(), X_cold.data());
        MapStateToOppHost(11, nb, S_cold.data(), X_cold.data(), S_opp.data(), X_opp.data());
        // w1 slot in ref_vectors_xaxb.bin: kc=2 -> ExactXAXB warm(4, 1+1)
        tr.ForwardEval(11, 11, nb, ct11_child.data(), kS7Kwpde, 1, 1, use_bf16, false, false,
                       o_lgw1.data(), o_vw1.data(), o_mw1.data(), S_opp.data(), X_opp.data());
        // w2 slot in ref_vectors_xaxb.bin: kc=3 -> ExactXAXB warm(4, 1+2)
        tr.ForwardEval(11, 11, nb, ct11_child.data(), kS7Kwpde, 1, 2, use_bf16, false, false,
                       o_lgw2.data(), o_vw2.data(), o_mw2.data(), S_opp.data(), X_opp.data());
        // w3 trailer in ref_vectors_xaxb.bin: kc=4 -> ExactXAXB warm(4, 2+2)
        if (has_w3) {
            const int ka3 = int(kc_w3 >> 1);
            const int kb3 = int(kc_w3) - ka3;
            tr.ForwardEval(11, 11, nb, ct11_child.data(), kS7Kwpde, ka3, kb3, use_bf16, false, false,
                           o_lgw3.data(), o_vw3.data(), o_mw3.data(), S_opp.data(), X_opp.data());
        }
        tr.ForwardEval(9, 9, nb9, ct9.data(), kS7Kpde, kS7K2a, kS7K2b, use_bf16, false, false,
                       o_lg9.data(), o_v9.data(), o_m9.data());

        auto cmp = [](int B, int N, const float* ol, const float* ov, const float* om,
                      const float* rl, const float* rv, const float* rm,
                      double& el, double& ev, double& em, int& mm, int& nonfin) {
            el = ev = em = 0.0; mm = 0;
            for (int b = 0; b < B; ++b) {
                for (int i = 0; i < N; ++i) {
                    float a = ol[size_t(b) * N + i], r = rl[size_t(b) * N + i];
                    if (!std::isfinite(a)) ++nonfin;
                    el = std::max(el, std::fabs(double(a) - double(r)));
                }
                if (!std::isfinite(ov[b]) || !std::isfinite(om[b])) ++nonfin;
                ev = std::max(ev, std::fabs(double(ov[b]) - double(rv[b])));
                em = std::max(em, std::fabs(double(om[b]) - double(rm[b])));
                if (Argmax(&ol[size_t(b) * N], N) != Argmax(&rl[size_t(b) * N], N)) ++mm;
            }
        };
        double e11, ev11, em11, ew1, evw1, emw1, ew2, evw2, emw2, ew3 = 0.0, evw3 = 0.0, emw3 = 0.0, e9, ev9, em9;
        int mm11, mmw1, mmw2, mmw3 = 0, mm9, nonfin = 0;
        cmp(nb,  N11, o_lg.data(),   o_v.data(),   o_m.data(),   lgc.data(),  vc.data(),  mc.data(),  e11, ev11, em11, mm11, nonfin);
        cmp(nb,  N11, o_lgw1.data(), o_vw1.data(), o_mw1.data(), lgw1.data(), vw1.data(), mw1.data(), ew1, evw1, emw1, mmw1, nonfin);
        cmp(nb,  N11, o_lgw2.data(), o_vw2.data(), o_mw2.data(), lgw2.data(), vw2.data(), mw2.data(), ew2, evw2, emw2, mmw2, nonfin);
        if (has_w3) {
            cmp(nb, N11, o_lgw3.data(), o_vw3.data(), o_mw3.data(), lgw3.data(), vw3.data(), mw3.data(), ew3, evw3, emw3, mmw3, nonfin);
        }
        cmp(nb9, N9,  o_lg9.data(),  o_v9.data(),  o_m9.data(),  lg9.data(),  v9.data(),  m9.data(),  e9,  ev9,  em9,  mm9,  nonfin);

        const double tol_l = use_bf16 ? 0.15 : 1e-4;
        const bool ok = (nonfin == 0 && e11 <= tol_l && ew1 <= tol_l && ew2 <= tol_l &&
                         (!has_w3 || ew3 <= tol_l) && e9 <= tol_l &&
                         (use_bf16 || (mm11 == 0 && mmw1 == 0 && mmw2 == 0 && mmw3 == 0 && mm9 == 0)));
        if (has_w3) {
            std::printf("  [%s] cold11: %.2e (mm=%d) | w(1+1): %.2e (mm=%d) | w(1+2): %.2e (mm=%d) | w(2+2): %.2e (mm=%d) | cold9: %.2e (mm=%d) | nonfin=%d -> %s\n",
                        use_bf16 ? "BF16" : "FP32", e11, mm11, ew1, mmw1, ew2, mmw2, ew3, mmw3, e9, mm9, nonfin, ok ? "PASS" : "FAIL");
        } else {
            std::printf("  [%s] cold11: %.2e (mm=%d) | w(1+1): %.2e (mm=%d) | w(1+2): %.2e (mm=%d) | cold9: %.2e (mm=%d) | nonfin=%d -> %s\n",
                        use_bf16 ? "BF16" : "FP32", e11, mm11, ew1, mmw1, ew2, mmw2, e9, mm9, nonfin, ok ? "PASS" : "FAIL");
        }
        if (!ok) fail = 1;
    }

    // Exact C2 (lg, v) & sigma (S_out, X_A_out, X_B_out) equivariance on 11x11 & 9x9 for BOTH Cold AND Warm ExactXAXB!
    for (int sz : {11, 9}) {
        const int N = sz * sz;
        const int B = 4;
        std::vector<uint8_t> ct_b(B * N), ct_c2(B * N), ct_sg(B * N);
        const uint8_t* src = (sz == 11) ? ct11.data() : ct9.data();
        std::memcpy(ct_b.data(), src, B * N);
        for (int b = 0; b < B; ++b) {
            FlipC2Board(ct_b.data() + b * N, ct_c2.data() + b * N, N);
            FlipSigmaBoard(ct_b.data() + b * N, ct_sg.data() + b * N, sz, sz);
        }
        std::vector<float> lg0(B * N), v0(B), m0(B), S0(B * kS7D * N), X0(B * 2 * kS7Dtot * N);
        std::vector<float> lg2(B * N), v2(B), m2(B), S2(B * kS7D * N), X2(B * 2 * kS7Dtot * N);
        std::vector<float> lgs(B * N), vs(B), ms(B), Ss(B * kS7D * N), Xs(B * 2 * kS7Dtot * N);
        tr.ForwardEval(sz, sz, B, ct_b.data(),  6, 2, 2, false, false, false, lg0.data(), v0.data(), m0.data(), nullptr, nullptr, S0.data(), X0.data());
        tr.ForwardEval(sz, sz, B, ct_c2.data(), 6, 2, 2, false, false, false, lg2.data(), v2.data(), m2.data(), nullptr, nullptr, S2.data(), X2.data());
        tr.ForwardEval(sz, sz, B, ct_sg.data(), 6, 2, 2, false, false, false, lgs.data(), vs.data(), ms.data(), nullptr, nullptr, Ss.data(), Xs.data());

        auto eval_sym = [&](const float* lgA, const float* vA, const float* SA, const float* XA,
                            const float* lgC2, const float* vC2,
                            const float* SSg, const float* XSg,
                            double& ec2, double& esg_S, double& esg_XA_rel, double& esg_XB_rel) {
            ec2 = esg_S = 0.0;
            double esg_XA = 0.0, esg_XB = 0.0, max_XA = 1e-12, max_XB = 1e-12;
            for (int b = 0; b < B; ++b) {
                ec2 = std::max(ec2, std::fabs(double(vA[b]) - double(vC2[b])));
                for (int r = 0; r < sz; ++r) {
                    for (int c = 0; c < sz; ++c) {
                        const int i = r * sz + c;
                        const int i_t = c * sz + r;
                        ec2 = std::max(ec2, std::fabs(double(lgA[b * N + i]) - double(lgC2[b * N + (N - 1 - i)])));
                        for (int k = 0; k < kS7P; ++k) {
                            const int a = 2 * k, bb = 2 * k + 1;
                            auto s0 = [&](int h, int comp, int cell) { return SA[(b * kS7D + 3 * h + comp) * N + cell]; };
                            auto ss = [&](int h, int comp, int cell) { return SSg[(b * kS7D + 3 * h + comp) * N + cell]; };
                            esg_S = std::max(esg_S, std::fabs(double(ss(a,  0, i_t)) - double(s0(bb, 1, i))));
                            esg_S = std::max(esg_S, std::fabs(double(ss(a,  1, i_t)) - double(s0(bb, 0, i))));
                            esg_S = std::max(esg_S, std::fabs(double(ss(a,  2, i_t)) + double(s0(bb, 2, i))));
                            esg_S = std::max(esg_S, std::fabs(double(ss(bb, 0, i_t)) - double(s0(a,  1, i))));
                            esg_S = std::max(esg_S, std::fabs(double(ss(bb, 1, i_t)) - double(s0(a,  0, i))));
                            esg_S = std::max(esg_S, std::fabs(double(ss(bb, 2, i_t)) + double(s0(a,  2, i))));
                        }
                        for (int ch = 0; ch < kS7Dtot; ++ch) {
                            const double sgn = ((ch >= kS7Deh && ch < kS7De) || (ch >= kS7De + kS7Doh)) ? -1.0 : 1.0;
                            const double xa0 = double(XA[size_t((b * 2 + 0) * kS7Dtot + ch) * N + i]);
                            const double xas = double(XSg[size_t((b * 2 + 0) * kS7Dtot + ch) * N + i_t]);
                            max_XA = std::max(max_XA, std::fabs(xa0));
                            esg_XA = std::max(esg_XA, std::fabs(xas - sgn * xa0));
                            const double xb0 = double(XA[size_t((b * 2 + 1) * kS7Dtot + ch) * N + i]);
                            const double xbs = double(XSg[size_t((b * 2 + 1) * kS7Dtot + ch) * N + i_t]);
                            max_XB = std::max(max_XB, std::fabs(xb0));
                            esg_XB = std::max(esg_XB, std::fabs(xbs - sgn * xb0));
                        }
                    }
                }
            }
            esg_XA_rel = esg_XA / max_XA;
            esg_XB_rel = esg_XB / max_XB;
        };

        double ec2, esg_S, esg_XA, esg_XB;
        eval_sym(lg0.data(), v0.data(), S0.data(), X0.data(), lg2.data(), v2.data(),
                 Ss.data(), Xs.data(), ec2, esg_S, esg_XA, esg_XB);
        const bool ok_cold = (ec2 <= 1e-5 && esg_S <= 1e-5 && esg_XA <= 1e-5 && esg_XB <= 1e-5);
        std::printf("  [SYM COLD %2dx%2d] C2=%.2e | sg_S=%.2e | sg_XA=%.2e | sg_XB=%.2e -> %s\n",
                    sz, sz, ec2, esg_S, esg_XA, esg_XB, ok_cold ? "PASS" : "FAIL");
        if (!ok_cold) fail = 1;

        // Warm ExactXAXB (4, 1+1) symmetry on child board + equivariant parent state (S, X_A, X_B)
        std::vector<uint8_t> ch_b = ct_b, ch_c2(B * N), ch_sg(B * N);
        for (int b = 0; b < B; ++b) {
            for (int c = (b * 13 + 5) % N, k = 0; k < N; ++k) {
                int p = (c + k) % N;
                if (ch_b[b * N + p] == 2) { ch_b[b * N + p] = 0; break; }
            }
            FlipC2Board(ch_b.data() + b * N, ch_c2.data() + b * N, N);
            FlipSigmaBoard(ch_b.data() + b * N, ch_sg.data() + b * N, sz, sz);
        }
        std::vector<float> wlg0(B * N), wv0(B), wm0(B), wS0(B * kS7D * N), wX0(B * 2 * kS7Dtot * N);
        std::vector<float> wlg2(B * N), wv2(B), wm2(B);
        std::vector<float> wlgs(B * N), wvs(B), wms(B), wSs(B * kS7D * N), wXs(B * 2 * kS7Dtot * N);
        tr.ForwardEval(sz, sz, B, ch_b.data(),  4, 1, 1, false, false, false, wlg0.data(), wv0.data(), wm0.data(), S0.data(), X0.data(), wS0.data(), wX0.data());
        tr.ForwardEval(sz, sz, B, ch_c2.data(), 4, 1, 1, false, false, false, wlg2.data(), wv2.data(), wm2.data(), S2.data(), X2.data());
        tr.ForwardEval(sz, sz, B, ch_sg.data(), 4, 1, 1, false, false, false, wlgs.data(), wvs.data(), wms.data(), Ss.data(), Xs.data(), wSs.data(), wXs.data());

        double wec2, wesg_S, wesg_XA, wesg_XB;
        eval_sym(wlg0.data(), wv0.data(), wS0.data(), wX0.data(), wlg2.data(), wv2.data(),
                 wSs.data(), wXs.data(), wec2, wesg_S, wesg_XA, wesg_XB);
        const bool ok_warm = (wec2 <= 1e-5 && wesg_S <= 1e-5 && wesg_XA <= 1e-5 && wesg_XB <= 1e-5);
        std::printf("  [SYM WARM %2dx%2d] C2=%.2e | sg_S=%.2e | sg_XA=%.2e | sg_XB=%.2e -> %s\n",
                    sz, sz, wec2, wesg_S, wesg_XA, wesg_XB, ok_warm ? "PASS" : "FAIL");
        if (!ok_warm) fail = 1;
    }

    // Edge-case contract check: kc_a=0, kc_b=1 (skip Stage 2A, run Stage 2B anchored to u_stem)
    {
        std::vector<float> lg_e(4 * N11), v_e(4), m_e(4);
        tr.ForwardEval(11, 11, 4, ct11.data(), 4, 0, 1, false, false, false, lg_e.data(), v_e.data(), m_e.data());
        int nf = 0;
        for (float x : lg_e) if (!std::isfinite(x)) ++nf;
        for (float x : v_e)  if (!std::isfinite(x)) ++nf;
        std::printf("  [EDGE kc_a=0,kc_b=1] nonfin=%d -> %s\n", nf, nf == 0 ? "PASS" : "FAIL");
        if (nf != 0) fail = 1;
    }
    return fail;
}

static int CheckAll144GradientsFD(S7CudaTrainer& tr, const char* syn_fp32_path, const uint8_t* ct_batch, int B, int probes_per_tensor) {
    std::printf("\n[TEST 2] Central Finite-Difference Gradient Check on ALL 144/144 Model + 8/8 Aux Tensors (B=%d, probes=%d/tensor)\n",
                B, probes_per_tensor);
    std::vector<float> params, aux;
    if (syn_fp32_path && std::ifstream(syn_fp32_path).good()) {
        LoadPdecS7RawParams(syn_fp32_path, params);
    } else {
        InitS7Params(params, 7071);
    }
    InitS7AuxParams(aux, 7072);

    const int N = 121;
    std::mt19937_64 rng(20261229ULL);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> w_lg(B * N), w_v(B), w_m(B);
    for (float& x : w_lg) x = nd(rng) * 0.25f;
    for (float& x : w_v)  x = nd(rng) * 1.0f;
    for (float& x : w_m)  x = nd(rng) * 0.8f;

    // Exercises multi-tick Stage-1 + Stage-2A (2 ticks) + Stage-2B (2 ticks) + lam_fp + 0.5/0.5 lam_cfp + lam_aux!
    const int kp = 4, kc_a = 2, kc_b = 2;
    const float lam_fp = 0.05f, lam_cfp = 0.08f, lam_aux = 0.35f;

    tr.UploadParams(params.data());
    tr.UploadAuxParams(aux.data());
    const double base_loss = tr.ForwardBackwardProbe(
        11, 11, B, ct_batch, kp, kc_a, kc_b, w_lg.data(), w_v.data(), w_m.data(),
        /*use_bf16=*/false, /*qat_all=*/false, /*qat_nf4=*/false, lam_fp, lam_cfp, lam_aux);
    std::printf("  Base scalar probe loss = %.8f\n", base_loss);

    std::vector<float> grads(kS7TotalParams), aux_grads(kS7TotalAuxParams);
    tr.DownloadGrads(grads.data());
    tr.DownloadAuxGrads(aux_grads.data());

    int nonfin = 0, dead_tensors = 0, fail_tensors = 0;
    double worst_rel = 0.0;
    std::string worst_name;

    // 1) All 144 model tensors
    for (int tid = 0; tid < P_COUNT; ++tid) {
        const auto& sp = S7Param(static_cast<ParamId>(tid));
        double gnorm = 0.0;
        for (int j = 0; j < sp.numel; ++j) {
            float gv = grads[sp.offset + j];
            if (!std::isfinite(gv)) ++nonfin;
            gnorm += double(gv) * double(gv);
        }
        gnorm = std::sqrt(gnorm);
        if (gnorm == 0.0) {
            ++dead_tensors;
            std::printf("  [DEAD] #%3d %-15s (numel=%5d) grad_norm == 0!\n", tid, sp.name, sp.numel);
            ++fail_tensors;
            continue;
        }

        const int n_p = std::min(sp.numel, probes_per_tensor);
        double max_rel = 0.0, max_abs = 0.0;
        double dot = 0.0, na2 = 0.0, nf2 = 0.0;
        for (int pi = 0; pi < n_p; ++pi) {
            int j = (n_p == sp.numel) ? pi : int((uint64_t(pi) * 2654435761ULL + tid * 37ULL) % uint64_t(sp.numel));
            const int idx = sp.offset + j;
            const float orig = params[idx];
            const float h = std::max(5e-3f, 5e-3f * std::fabs(orig));

            params[idx] = orig + h; tr.UploadParams(params.data());
            const double lp = tr.ForwardBackwardProbe(11, 11, B, ct_batch, kp, kc_a, kc_b, w_lg.data(), w_v.data(), w_m.data(),
                                                      false, false, false, lam_fp, lam_cfp, lam_aux);
            params[idx] = orig - h; tr.UploadParams(params.data());
            const double lm = tr.ForwardBackwardProbe(11, 11, B, ct_batch, kp, kc_a, kc_b, w_lg.data(), w_v.data(), w_m.data(),
                                                      false, false, false, lam_fp, lam_cfp, lam_aux);
            params[idx] = orig;

            const double g_fd = (lp - lm) / (2.0 * double(h));
            const double g_an = double(grads[idx]);
            const double abs_e = std::fabs(g_an - g_fd);
            const double denom = std::max({std::fabs(g_an), std::fabs(g_fd), 1e-3});
            const double rel_e = abs_e / denom;
            max_rel = std::max(max_rel, rel_e);
            max_abs = std::max(max_abs, abs_e);
            dot += g_an * g_fd; na2 += g_an * g_an; nf2 += g_fd * g_fd;
        }
        const double cos_sim = (na2 > 0.0 && nf2 > 0.0) ? (dot / std::sqrt(na2 * nf2)) : 1.0;
        const bool ok = (max_rel <= 3e-2 || max_abs <= 1.5e-3) && (cos_sim >= 0.995 || max_abs <= 1.5e-3);
        if (max_rel > worst_rel) { worst_rel = max_rel; worst_name = sp.name; }
        if (!ok) {
            ++fail_tensors;
            std::printf("  [FAIL] #%3d %-15s (n=%5d) gnorm=%.3e max_rel=%.3e max_abs=%.3e cos=%.6f\n",
                        tid, sp.name, sp.numel, gnorm, max_rel, max_abs, cos_sim);
        }
    }
    tr.UploadParams(params.data());

    // 2) All 8 AuxPdeHead tensors
    int aux_fail = 0;
    for (int aid = 0; aid < AUX_COUNT; ++aid) {
        const auto& sp = S7AuxParam(static_cast<AuxParamId>(aid));
        double gnorm = 0.0;
        for (int j = 0; j < sp.numel; ++j) {
            float gv = aux_grads[sp.offset + j];
            if (!std::isfinite(gv)) ++nonfin;
            gnorm += double(gv) * double(gv);
        }
        gnorm = std::sqrt(gnorm);
        if (gnorm == 0.0) { ++aux_fail; std::printf("  [DEAD AUX] %s\n", sp.name); continue; }
        const int n_p = std::min(sp.numel, probes_per_tensor);
        double max_rel = 0.0, max_abs = 0.0;
        for (int pi = 0; pi < n_p; ++pi) {
            int j = (n_p == sp.numel) ? pi : int((uint64_t(pi) * 1315423911ULL + aid * 17ULL) % uint64_t(sp.numel));
            const int idx = sp.offset + j;
            const float orig = aux[idx];
            const float h = std::max(5e-3f, 5e-3f * std::fabs(orig));
            aux[idx] = orig + h; tr.UploadAuxParams(aux.data());
            const double lp = tr.ForwardBackwardProbe(11, 11, B, ct_batch, kp, kc_a, kc_b, w_lg.data(), w_v.data(), w_m.data(),
                                                      false, false, false, lam_fp, lam_cfp, lam_aux);
            aux[idx] = orig - h; tr.UploadAuxParams(aux.data());
            const double lm = tr.ForwardBackwardProbe(11, 11, B, ct_batch, kp, kc_a, kc_b, w_lg.data(), w_v.data(), w_m.data(),
                                                      false, false, false, lam_fp, lam_cfp, lam_aux);
            aux[idx] = orig;
            const double g_fd = (lp - lm) / (2.0 * double(h));
            const double g_an = double(aux_grads[idx]);
            const double abs_e = std::fabs(g_an - g_fd);
            const double rel_e = abs_e / std::max({std::fabs(g_an), std::fabs(g_fd), 1e-3});
            max_rel = std::max(max_rel, rel_e);
            max_abs = std::max(max_abs, abs_e);
        }
        if (max_rel > 2e-2 && max_abs > 1e-3) {
            ++aux_fail;
            std::printf("  [FAIL AUX] %-12s max_rel=%.3e max_abs=%.3e\n", sp.name, max_rel, max_abs);
        }
    }
    tr.UploadAuxParams(aux.data());

    const bool ok_all = (nonfin == 0 && dead_tensors == 0 && fail_tensors == 0 && aux_fail == 0);
    std::printf("  [SUMMARY 144+8 FD] model_pass=%d/144 aux_pass=%d/8 dead=%d nonfin=%d worst_rel=%.3e (%s) -> %s\n",
                P_COUNT - fail_tensors, AUX_COUNT - aux_fail, dead_tensors, nonfin,
                worst_rel, worst_name.c_str(), ok_all ? "PASS" : "FAIL");
    return ok_all ? 0 : 1;
}

static int CheckWarmRolloutAdjoint(S7CudaTrainer& tr, const char* syn_fp32_path, const uint8_t* ct_batch, int B,
                                   int kw_2a = 1, int kw_2b = 2) {
    const int kw_p = kS7Kwpde;  // exercises BOTH ==1 fast path & >1 recompute (incl. kc=6 -> 3+3!) + ExactXAXB lower-triangular adjoint!
    std::printf("\n[TEST 3] Multi-Hop ExactXAXB Warm-Start Adjoint FD Check (kw_p=%d, kw_2a=%d, kw_2b=%d, grad_hops=2)\n",
                kw_p, kw_2a, kw_2b);
    std::vector<float> params;
    LoadPdecS7RawParams(syn_fp32_path, params);
    const int N = 121;
    const int n_boards = 4;
    std::vector<uint8_t> seq(size_t(n_boards) * B * N);
    std::memcpy(seq.data(), ct_batch, size_t(B) * N);
    for (int t = 1; t < n_boards; ++t) {
        std::memcpy(seq.data() + size_t(t) * B * N, seq.data() + size_t(t - 1) * B * N, size_t(B) * N);
        for (int b = 0; b < B; ++b) {
            uint8_t* bd = seq.data() + (size_t(t) * B + b) * N;
            for (int c = (t * 17 + b * 7) % N, k = 0; k < N; ++k) {
                int pos = (c + k) % N;
                if (bd[pos] == 2) { bd[pos] = uint8_t(t & 1); break; }
            }
        }
    }

    std::mt19937_64 rng(9911ULL);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> w_lg(B * N), w_v(B), w_m(B);
    for (float& x : w_lg) x = nd(rng) * 0.25f;
    for (float& x : w_v)  x = nd(rng) * 1.0f;
    for (float& x : w_m)  x = nd(rng) * 0.8f;

    // Detached prefix (S_det, XA_det, XB_det) on seq[0 -> 1] so FD probes exact ExactXAXB truncated BPTT on seq[2..3]!
    std::vector<float> tmp_lg(B * N), tmp_v(B), tmp_m(B);
    std::vector<float> S0(B * kS7D * N), X0(B * 2 * kS7Dtot * N);
    std::vector<float> S_det(B * kS7D * N), X_det(B * 2 * kS7Dtot * N);
    tr.UploadParams(params.data());
    tr.ForwardEval(11, 11, B, seq.data(), kS7Kpde, kS7K2a, kS7K2b, false, false, false,
                   tmp_lg.data(), tmp_v.data(), tmp_m.data(), nullptr, nullptr, S0.data(), X0.data());
    tr.ForwardEval(11, 11, B, seq.data() + size_t(1) * B * N, kw_p, kw_2a, kw_2b, false, false, false,
                   tmp_lg.data(), tmp_v.data(), tmp_m.data(), S0.data(), X0.data(), S_det.data(), X_det.data());

    const uint8_t* suffix_boards = seq.data() + size_t(2) * B * N;
    const int n_suffix = 2;
    tr.ForwardBackwardWarmProbe(11, 11, B, suffix_boards, n_suffix, kw_p, kw_2a, kw_2b, /*grad_hops=*/2,
                                w_lg.data(), w_v.data(), w_m.data(), /*use_bf16=*/false,
                                S_det.data(), X_det.data());
    std::vector<float> grads(kS7TotalParams);
    tr.DownloadGrads(grads.data());

    // 30 representative tensors spanning PDE, Stem, BOTH Stage 2A & Stage 2B (incl. XA/XB warm recurrence & X_A anchor!), Readout!
    const ParamId sample_ids[] = {
        P_pde_SA_EE, P_pde_dm_r1, P_on_Wpp, P_st_Wpp,
        P_s0_cat_eta, P_s0_pw_pp, P_s0_att_Wq, P_s0_att_yk_b, P_s0_se_W1pp,
        P_s0_cb_Wge, P_s0_cb_ce, P_s0_cb_Wde_pp, P_s0_cb_kap_e, P_s0_cb_kap_o, P_s0_oo_W1, P_s0_ls2,
        P_s1_cat_eta, P_s1_pw_pp, P_s1_att_Wq, P_s1_att_yk_b, P_s1_se_W1pp,
        P_s1_cb_Wge, P_s1_cb_ce, P_s1_cb_Wde_pp, P_s1_cb_kap_e, P_s1_cb_kap_o, P_s1_oo_W1, P_s1_ls2,
        P_h_wv, P_p_U,
    };
    int fail = 0;
    double worst = 0.0;
    for (ParamId pid : sample_ids) {
        const auto& sp = S7Param(pid);
        const int idx = sp.offset + (sp.numel / 2);
        const float orig = params[idx];
        const float h = std::max(5e-3f, 5e-3f * std::fabs(orig));
        params[idx] = orig + h; tr.UploadParams(params.data());
        double lp = tr.ForwardBackwardWarmProbe(11, 11, B, suffix_boards, n_suffix, kw_p, kw_2a, kw_2b, 2,
                                                w_lg.data(), w_v.data(), w_m.data(), false,
                                                S_det.data(), X_det.data());
        params[idx] = orig - h; tr.UploadParams(params.data());
        double lm = tr.ForwardBackwardWarmProbe(11, 11, B, suffix_boards, n_suffix, kw_p, kw_2a, kw_2b, 2,
                                                w_lg.data(), w_v.data(), w_m.data(), false,
                                                S_det.data(), X_det.data());
        params[idx] = orig;
        double g_fd = (lp - lm) / (2.0 * double(h));
        double g_an = double(grads[idx]);
        double rel = std::fabs(g_an - g_fd) / std::max({std::fabs(g_an), std::fabs(g_fd), 1e-3});
        worst = std::max(worst, rel);
        if (rel > 3e-2 && std::fabs(g_an - g_fd) > 1.5e-3) {
            ++fail;
            std::printf("  [FAIL WARM] %-15s an=%.5e fd=%.5e rel=%.3e\n", sp.name, g_an, g_fd, rel);
        }
    }
    tr.UploadParams(params.data());
    std::printf("  [SUMMARY WARM ADJOINT] %zu/%zu PASS | worst_rel=%.3e -> %s\n",
                std::size(sample_ids) - fail, std::size(sample_ids), worst, fail == 0 ? "PASS" : "FAIL");
    return fail == 0 ? 0 : 1;
}

static int CheckSteQatBitParity(S7CudaTrainer& tr, const char* syn_fp32_path, const uint8_t* ct_batch, int B) {
    std::printf("\n[TEST 4] QLoRA_NF4 (38/38 g=32, 4-step MSE-opt) + INT8 + FP16-Readout STE QAT Parity & Grads\n");
    std::vector<float> params, deq_host(kS7TotalParams);
    LoadPdecS7RawParams(syn_fp32_path, params);

    int pay_bytes = 0;
    SavePdecS7Bin("test_s7_gradcheck_qat.bin", params.data(), /*quant=*/true, &pay_bytes, deq_host.data());
    std::remove("test_s7_gradcheck_qat.bin");

    const int N = 121;
    std::vector<float> lg_ste(B * N), v_ste(B), m_ste(B);
    std::vector<float> lg_dep(B * N), v_dep(B), m_dep(B);

    tr.UploadParams(params.data());
    tr.ForwardEval(11, 11, B, ct_batch, kS7Kpde, kS7K2a, kS7K2b, false, /*qat_all=*/true, /*qat_nf4=*/true,
                   lg_ste.data(), v_ste.data(), m_ste.data());

    tr.UploadParams(deq_host.data());
    tr.ForwardEval(11, 11, B, ct_batch, kS7Kpde, kS7K2a, kS7K2b, false, /*qat_all=*/false, /*qat_nf4=*/false,
                   lg_dep.data(), v_dep.data(), m_dep.data());

    double max_dlg = 0.0, max_dv = 0.0;
    for (int i = 0; i < B * N; ++i) max_dlg = std::max(max_dlg, std::fabs(double(lg_ste[i]) - double(lg_dep[i])));
    for (int b = 0; b < B; ++b)     max_dv  = std::max(max_dv,  std::fabs(double(v_ste[b]) - double(v_dep[b])));

    // Verify 144/144 finite non-zero grads under active QLoRA_NF4 + INT8 STE QAT + BF16!
    std::vector<float> w_lg(B * N, 0.05f), w_v(B, 1.0f), w_m(B, 0.5f);
    tr.UploadParams(params.data());
    tr.ForwardBackwardProbe(11, 11, B, ct_batch, 4, 2, 2, w_lg.data(), w_v.data(), w_m.data(),
                            /*use_bf16=*/true, /*qat_all=*/true, /*qat_nf4=*/true, 0.02f, 0.03f, 0.0f);
    std::vector<float> grads(kS7TotalParams);
    tr.DownloadGrads(grads.data());
    int nonfin = 0, dead = 0;
    for (int tid = 0; tid < P_COUNT; ++tid) {
        const auto& sp = S7Param(static_cast<ParamId>(tid));
        double gn = 0.0;
        for (int j = 0; j < sp.numel; ++j) {
            if (!std::isfinite(grads[sp.offset + j])) ++nonfin;
            gn += double(grads[sp.offset + j]) * double(grads[sp.offset + j]);
        }
        if (gn == 0.0) ++dead;
    }
    const bool ok = (pay_bytes == kS7ExactPackedBytes && pay_bytes <= 128000 &&
                     max_dlg <= 5e-5 && max_dv <= 1e-5 && nonfin == 0 && dead == 0);
    std::printf("  [SUMMARY QAT] payload=%d B (%.2f KiB <= 128,000 B) | |STE-Packed|=(dlg=%.3e, dv=%.3e) | BF16+QAT grads: %d/144 non-zero, nonfin=%d -> %s\n",
                pay_bytes, pay_bytes / 1024.0, max_dlg, max_dv, P_COUNT - dead, nonfin, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

static int CheckRhoContractionHingeFD(S7CudaTrainer& tr, const char* syn_fp32_path, int B) {
    std::printf("\n[TEST 5] Exact Central-FD Gradcheck of Spectral Contraction Hinge (--cfp-target) on Stage 2A & 2B (B=%d)\n", B);
    std::vector<float> params;
    LoadPdecS7RawParams(syn_fp32_path, params);

    const int per_b = 121 * kS7Dtot;
    std::mt19937_64 rng(20261230ULL);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_X(size_t(B) * per_b), h_u(size_t(B) * per_b), h_v(size_t(B) * per_b);
    std::vector<float> h_sw(static_cast<size_t>(B), 1.0f);
    for (int b = 0; b < B; ++b) {
        h_sw[b] = 1.0f + 0.75f * float(b);  // non-uniform sample weights verify exact d_sw weighting!
        double n2 = 0.0;
        for (int i = 0; i < per_b; ++i) {
            h_X[size_t(b) * per_b + i] = 0.5f * nd(rng);
            h_u[size_t(b) * per_b + i] = 0.5f * nd(rng);
            const float rv = nd(rng);
            h_v[size_t(b) * per_b + i] = rv;
            n2 += double(rv) * double(rv);
        }
        const float inv = float(1.0 / std::sqrt(n2));
        for (int i = 0; i < per_b; ++i) h_v[size_t(b) * per_b + i] *= inv;
    }

    int fails = 0;
    for (int stage = 0; stage < 2; ++stage) {
        tr.UploadParams(params.data());
        // Low target (0.20) guarantees active hinge across all boards; high target (9.0) verifies exact 0 gradient!
        float rho_max = 0.0f;
        const double l_zero = tr.ForwardBackwardRhoProbe(11, 11, B, stage, h_X.data(), h_u.data(),
                                                         h_v.data(), h_sw.data(), 9.0f, 0.5f, &rho_max);
        std::vector<float> g_zero(kS7TotalParams);
        tr.DownloadGrads(g_zero.data());
        double g0_max = 0.0;
        for (float gv : g_zero) g0_max = std::max(g0_max, std::fabs(double(gv)));
        if (l_zero != 0.0 || g0_max != 0.0) {
            std::printf("  [FAIL RHO st=%d] inactive hinge non-zero: loss=%.3e max_g=%.3e\n", stage, l_zero, g0_max);
            ++fails;
        }

        const float tgt = 0.20f, wt = 0.50f;
        tr.UploadParams(params.data());
        const double l_act = tr.ForwardBackwardRhoProbe(11, 11, B, stage, h_X.data(), h_u.data(),
                                                        h_v.data(), h_sw.data(), tgt, wt, &rho_max);
        std::vector<float> grads(kS7TotalParams);
        tr.DownloadGrads(grads.data());

        const Stage2LocalId locs[] = {
            S2L_cat_eta, S2L_cat_dtc, S2L_pw_pp, S2L_pw_diag, S2L_ls1,
            S2L_att_Wq, S2L_att_Woe_pp, S2L_ls3, S2L_se_W1pp,
            S2L_cb_Wge, S2L_cb_ce, S2L_cb_Wde_pp, S2L_cb_kap_e, S2L_oo_W1, S2L_ls2
        };
        int st_fail = 0;
        double worst = 0.0;
        for (Stage2LocalId loc : locs) {
            const auto& sp = S7StageParam(stage, loc);
            const int idx = sp.offset + (sp.numel / 2);
            const float orig = params[idx];
            const float h = std::max(5e-3f, 5e-3f * std::fabs(orig));
            params[idx] = orig + h; tr.UploadParams(params.data());
            const double lp = tr.ForwardBackwardRhoProbe(11, 11, B, stage, h_X.data(), h_u.data(),
                                                         h_v.data(), h_sw.data(), tgt, wt);
            params[idx] = orig - h; tr.UploadParams(params.data());
            const double lm = tr.ForwardBackwardRhoProbe(11, 11, B, stage, h_X.data(), h_u.data(),
                                                         h_v.data(), h_sw.data(), tgt, wt);
            params[idx] = orig;
            const double g_fd = (lp - lm) / (2.0 * double(h));
            const double g_an = double(grads[idx]);
            const double abs_e = std::fabs(g_an - g_fd);
            const double rel = abs_e / std::max({std::fabs(g_an), std::fabs(g_fd), 1e-3});
            worst = std::max(worst, rel);
            if (rel > 3e-2 && abs_e > 1.5e-3) {
                ++st_fail;
                std::printf("  [FAIL RHO st=%d] %-15s an=%.5e fd=%.5e rel=%.3e\n", stage, sp.name, g_an, g_fd, rel);
            }
        }
        tr.UploadParams(params.data());
        std::printf("  [SUMMARY RHO st=%d] rho_max=%.3f loss=%.5f | %zu/%zu PASS | worst_rel=%.3e | inactive_g=0 -> %s\n",
                    stage, rho_max, l_act, std::size(locs) - st_fail, std::size(locs), worst,
                    st_fail == 0 ? "PASS" : "FAIL");
        fails += st_fail;
    }
    return fails == 0 ? 0 : 1;
}

int main(int argc, char** argv) {
    const char* syn_nf4  = (argc > 1) ? argv[1] : "weights/hexode_champion_128k.bin";
    const char* syn_fp32 = (argc > 2) ? argv[2] : "weights/hexode_champion_128k.bin";
    const char* rv_path  = (argc > 3) ? argv[3] : "data/ref_vectors_champion.bin";
    const char* dev_s6dt = (argc > 4) ? argv[4] : "data/v5_val.s6dt";
    const int probes = (argc > 5) ? std::atoi(argv[5]) : 4;

    S6DatasetHost dev_ds;
    if (!dev_ds.load(dev_s6dt)) {
        std::printf("ERROR: failed to load %s\n", dev_s6dt);
        return 1;
    }

    S7CudaTrainer trainer(/*max_batch=*/64);
    int fails = 0;
    fails += CheckForwardParity(trainer, syn_nf4, rv_path);
    fails += CheckAll144GradientsFD(trainer, syn_fp32, dev_ds.ct.data(), /*B=*/4, probes);
    fails += CheckWarmRolloutAdjoint(trainer, syn_fp32, dev_ds.ct.data(), /*B=*/4, /*kw_2a=*/1, /*kw_2b=*/2);
    fails += CheckWarmRolloutAdjoint(trainer, syn_fp32, dev_ds.ct.data(), /*B=*/4, /*kw_2a=*/3, /*kw_2b=*/3);
    fails += CheckSteQatBitParity(trainer, syn_fp32, dev_ds.ct.data(), /*B=*/8);
    fails += CheckRhoContractionHingeFD(trainer, syn_fp32, /*B=*/4);

    std::printf("\n=== test_s7_gradcheck FINAL RESULT: %s (fails=%d) ===\n",
                fails == 0 ? "100% ALL PASS!" : "FAILED", fails);
    return fails == 0 ? 0 : 1;
}
