// CPU-only self-test for cuda_fused/s7_param_spec.h (ZERO PyTorch, ZERO GPU!)
#include "s7_param_spec.h"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <vector>

using namespace s7train;

int main(int argc, char** argv) {
    const bool custom_dir = (argc > 1);
    const std::string out_dir = custom_dir ? argv[1] : "build/test_s7_spec_tmp";
    std::filesystem::create_directories(out_dir);

    std::printf("[test_s7_spec_cpu] S7_dual_stage_128k Spec Verification:\n");
    std::printf("  tensors=%d | params=%d | stage_stride=%d | nf4_tensors=%d\n",
                P_COUNT, kS7TotalParams, kS7StageParamStride, kS7Nf4TensorCount);
    std::printf("  exact_packed_bytes=%d B (%.3f KiB <= 128,000 B) | exact_disk_bytes=%d B (%.3f KiB <= 131,072 B)\n",
                kS7ExactPackedBytes, kS7ExactPackedBytes / 1024.0,
                kS7ExactDiskBytes, kS7ExactDiskBytes / 1024.0);

    // Byte breakdown by block
    auto range_bytes = [](int lo, int hi) {
        int b = 0, p = 0, nf = 0;
        for (int i = lo; i <= hi; ++i) {
            const auto& sp = S7Param(static_cast<ParamId>(i));
            p += sp.numel;
            if (sp.is_nf4) { ++nf; b += sp.numel / 2 + 2 * (sp.numel / kS7Nf4Group); }
            else if (sp.store_kind == SK_ROW_I8) b += sp.numel + 2 * sp.rows;
            else if (sp.store_kind == SK_VEC_I8) b += sp.numel + 2;
            else b += 2 * sp.numel;
        }
        return std::tuple<int,int,int>{p, b, nf};
    };
    auto [p_pde, b_pde, n_pde] = range_bytes(0, 31);
    auto [p_st,  b_st,  n_st]  = range_bytes(32, 36);
    auto [p_s0,  b_s0,  n_s0]  = range_bytes(37, 85);
    auto [p_s1,  b_s1,  n_s1]  = range_bytes(86, 134);
    auto [p_ro,  b_ro,  n_ro]  = range_bytes(135, 143);
    std::printf("  Breakdown:\n");
    std::printf("    Stage-1 PDE  ( 32 t): %7d params | %7d B (nf4=%2d)\n", p_pde, b_pde, n_pde);
    std::printf("    Stem         (  5 t): %7d params | %7d B (nf4=%2d)\n", p_st,  b_st,  n_st);
    std::printf("    Stage-2A     ( 49 t): %7d params | %7d B (nf4=%2d)\n", p_s0,  b_s0,  n_s0);
    std::printf("    Stage-2B     ( 49 t): %7d params | %7d B (nf4=%2d)\n", p_s1,  b_s1,  n_s1);
    std::printf("    Readout      (  9 t): %7d params | %7d B (nf4=%2d)\n", p_ro,  b_ro,  n_ro);
    std::printf("    TOTAL        (144 t): %7d params | %7d B (nf4=%2d)\n",
                p_pde+p_st+p_s0+p_s1+p_ro, b_pde+b_st+b_s0+b_s1+b_ro, n_pde+n_st+n_s0+n_s1+n_ro);

    // Init + Round-trip FP32 & NF4 checkpoints
    std::vector<float> params, deq(kS7TotalParams), loaded_fp32, loaded_nf4;
    InitS7Params(params, 7071);
    for (float v : params) {
        if (!std::isfinite(v)) { std::printf("FAIL: non-finite init param!\n"); return 1; }
    }

    const std::string fp32_path = out_dir + "/s7_syn_fp32.bin";
    const std::string nf4_path  = out_dir + "/s7_syn_nf4.bin";
    int pay_fp32 = 0, pay_nf4 = 0;
    SavePdecS7Bin(fp32_path.c_str(), params.data(), false, &pay_fp32);
    SavePdecS7Bin(nf4_path.c_str(),  params.data(), true,  &pay_nf4, deq.data());

    const auto disk_nf4 = std::filesystem::file_size(nf4_path);
    LoadPdecS7RawParams(fp32_path.c_str(), loaded_fp32);
    LoadPdecS7RawParams(nf4_path.c_str(),  loaded_nf4);

    double err_fp32 = 0.0, err_nf4 = 0.0;
    for (int i = 0; i < kS7TotalParams; ++i) {
        err_fp32 = std::max(err_fp32, std::fabs(double(params[i]) - double(loaded_fp32[i])));
        err_nf4  = std::max(err_nf4,  std::fabs(double(deq[i])    - double(loaded_nf4[i])));
    }
    const bool ok = (pay_nf4 == kS7ExactPackedBytes &&
                     int(disk_nf4) == kS7ExactDiskBytes &&
                     err_fp32 == 0.0 && err_nf4 == 0.0);
    std::printf("  Round-trip: pay_nf4=%d B | disk_nf4=%zu B | err_fp32=%.3e | err_nf4=%.3e -> %s\n",
                pay_nf4, size_t(disk_nf4), err_fp32, err_nf4, ok ? "PASS" : "FAIL");
    if (!custom_dir) {
        std::filesystem::remove_all(out_dir);
    }
    return ok ? 0 : 1;
}
