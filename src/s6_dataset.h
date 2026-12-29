#pragma once
/*
 * Flat contiguous GPU-loadable dataset binary format ("S6DT" v1) for pure C++/CUDA Strip-6 training.
 * ZERO PyTorch dependency. Loaded directly with fread() + cudaMemcpy()!
 *
 * File layout (little-endian, 64-byte aligned header):
 *   S6DatasetHeader hdr (64 bytes):
 *     magic        = 0x54443653 ("S6DT")
 *     version      = 1
 *     R, C, N      = board dims (11, 11, 121) or (9, 9, 81)
 *     ns           = number of samples
 *     flags        = bit0: has_pol121 (exact full-board FP16 policy), bit1: has_vraw, bit2: has_sw
 *     reserved_u32 = 0
 *     margin_scale = exact double (FP64) global margin scale from full v5_train (stored as float + double)
 *     pad[20]      = 0
 *
 *   Contiguous arrays immediately following header (each padded to 64-byte boundary? NO — tight exact sizes
 *   with explicit byte offsets OR simple sequential arrays; here every array length is exact):
 *     1. ct       : uint8_t  [ns * N]      (0=Black, 1=White, 2=Empty)
 *     2. pol_f16  : uint16_t [ns * N]      (IEEE 754 float16 exact full-board policy; normalized sum=1;
 *                                           for w3b/Hex9 where pol121 absent, exact top-16 pol cast to fp16)
 *     3. value    : float    [ns]          (tempered value target in [-1, 1])
 *     4. v_raw    : float    [ns]          (raw KataHex winrate-like value in [-1, 1]; = value if absent)
 *     5. mar_norm : float    [ns]          (clip(margin / margin_scale, -0.98, 0.98))
 *     6. sw       : float    [ns]          (sample weight: cliff=0.25, v64_boost=1.8, mean=1.0; 1.0 on eval splits)
 *     7. best_idx : uint8_t  [ns]          (top-1 action index in 0..N-1 for fast Top-1 eval)
 *     8. best_mask: uint8_t  [ns * N]      (1 if move is within 98% of top-1 prob — exact tie-aware Top-1!)
 *     9. top16_act: uint8_t  [ns * 16]     (top-16 action indices, 255 if invalid, for exact KL16/Top3/Top5)
 *    10. top16_p  : float    [ns * 16]     (normalized top-16 probs, 0 if invalid, for exact KL16!)
 */
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

struct S6DatasetHeader {
    uint32_t magic;        // 0x54443653 ("S6DT")
    uint32_t version;      // 1
    uint32_t R;            // 11 or 9
    uint32_t C;            // 11 or 9
    uint32_t N;            // 121 or 81
    uint32_t ns;           // sample count
    uint32_t flags;        // bit0=has_pol121, bit1=has_vraw, bit2=has_sw
    uint32_t reserved;     // 0
    double   margin_scale; // exact global margin_scale from full v5_train
    float    margin_scale_f;
    float    pad_f[5];     // pad to 64 bytes total
};
static_assert(sizeof(S6DatasetHeader) == 64, "S6DatasetHeader must be 64 bytes");

constexpr uint32_t S6DT_MAGIC = 0x54443653u;

struct S6DatasetHost {
    S6DatasetHeader hdr{};
    std::vector<uint8_t>  ct;        // [ns * N]
    std::vector<uint16_t> pol_f16;   // [ns * N]
    std::vector<float>    value;     // [ns]
    std::vector<float>    v_raw;     // [ns]
    std::vector<float>    mar_norm;  // [ns]
    std::vector<float>    sw;        // [ns]
    std::vector<uint8_t>  best_idx;  // [ns]
    std::vector<uint8_t>  best_mask; // [ns * N]
    std::vector<uint8_t>  top16_act; // [ns * 16]
    std::vector<float>    top16_p;   // [ns * 16]

    bool load(const char* path) {
        FILE* f = std::fopen(path, "rb");
        if (!f) return false;
        if (std::fread(&hdr, sizeof(hdr), 1, f) != 1 || hdr.magic != S6DT_MAGIC || hdr.version != 1) {
            std::fclose(f);
            return false;
        }
        const size_t ns = hdr.ns;
        const size_t N  = hdr.N;
        ct.resize(ns * N);
        pol_f16.resize(ns * N);
        value.resize(ns);
        v_raw.resize(ns);
        mar_norm.resize(ns);
        sw.resize(ns);
        best_idx.resize(ns);
        best_mask.resize(ns * N);
        top16_act.resize(ns * 16);
        top16_p.resize(ns * 16);
        bool ok =
            std::fread(ct.data(),        sizeof(uint8_t),  ct.size(),        f) == ct.size() &&
            std::fread(pol_f16.data(),   sizeof(uint16_t), pol_f16.size(),   f) == pol_f16.size() &&
            std::fread(value.data(),     sizeof(float),    value.size(),     f) == value.size() &&
            std::fread(v_raw.data(),     sizeof(float),    v_raw.size(),     f) == v_raw.size() &&
            std::fread(mar_norm.data(),  sizeof(float),    mar_norm.size(),  f) == mar_norm.size() &&
            std::fread(sw.data(),        sizeof(float),    sw.size(),        f) == sw.size() &&
            std::fread(best_idx.data(),  sizeof(uint8_t),  best_idx.size(),  f) == best_idx.size() &&
            std::fread(best_mask.data(), sizeof(uint8_t),  best_mask.size(), f) == best_mask.size() &&
            std::fread(top16_act.data(), sizeof(uint8_t),  top16_act.size(), f) == top16_act.size() &&
            std::fread(top16_p.data(),   sizeof(float),    top16_p.size(),   f) == top16_p.size();
        std::fclose(f);
        return ok;
    }
};
