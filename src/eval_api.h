#pragma once
// =============================================================================
// Hex 11x11 Equal-Clock Arena :: shared evaluator contract (hex-fast-mcts)
//
// CANONICAL FRAME (identical to hex11_katahex_w3b_*.mgd planes):
//   ct[sq], sq = r*11 + c, r,c in [0,11):  0 = side-to-move ("my") stone,
//                                          1 = opponent stone, 2 = empty.
//   Side to move connects Top<->Bottom in this frame (verified on val + train .mgd).
//   Output logits[sq] are in the same canonical frame (all 121 cells; the
//   search masks occupied cells itself). value in [-1,1] from side-to-move POV.
//
// Every evaluator is single-threaded and re-entrant per instance (one instance
// per search thread). No GPU. Compile flags: -O3 -march=native (AVX2/FMA).
// =============================================================================
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace hexm {

constexpr int kS = 11;
constexpr int kN = kS * kS;

struct EvalOut {
  float logits[kN];
  float value;
};

class IEvaluator {
 public:
  virtual ~IEvaluator() = default;
  virtual const char* Name() const = 0;
  // Cold evaluation of a canonical position.
  virtual void Eval(const uint8_t* ct, EvalOut& out) = 0;

  // ---- Warm-start support (only PDE evaluators override; rivals keep defaults) ----
  virtual bool SupportsWarm() const { return false; }
  virtual int StateFloats() const { return 0; }
  // Evaluate `ct`. If init_state != nullptr it is the converged state of a previously
  // evaluated SAME-FRAME position whose cell types were init_ct; it is used as the
  // initial condition (warm start). The converged state of `ct` is written to
  // out_state (if non-null). With init_state == nullptr this is a cold evaluation.
  virtual void EvalWarm(const uint8_t* ct, const float* init_state, const uint8_t* init_ct, float* out_state,
                        EvalOut& out) {
    (void)init_state; (void)init_ct; (void)out_state;
    Eval(ct, out);
  }
  // Map a converged state into the opponent-to-move frame (parent -> child).
  virtual void MapStateToOpponentFrame(const float* src, float* dst) const { (void)src; (void)dst; }
  // Fused parent-frame transpose + warm eval (eliminates intermediate mapped buffer round-trip!).
  virtual void EvalWarmFromParent(const uint8_t* ct, const float* parent_state, const uint8_t* parent_ct,
                                  float* out_state, EvalOut& out) {
    if (!parent_state) {
      EvalWarm(ct, nullptr, nullptr, out_state, out);
      return;
    }
    thread_local std::vector<float> map_st;
    const int sf = StateFloats();
    if (int(map_st.size()) < sf) map_st.resize(size_t(sf));
    MapStateToOpponentFrame(parent_state, map_st.data());
    uint8_t map_ct[kN];
    if (parent_ct) {
      for (int sq = 0; sq < kN; ++sq) {
        const uint8_t v = parent_ct[sq];
        const int r = sq / kS, c = sq % kS;
        map_ct[c * kS + r] = v == 2 ? 2 : uint8_t(1 - v);
      }
    }
    EvalWarm(ct, map_st.data(), parent_ct ? map_ct : nullptr, out_state, out);
  }
};

}  // namespace hexm
