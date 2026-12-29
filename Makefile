# =============================================================================
# HexODE — Standalone Pure C++/CUDA/PTX & AVX2 Hex 11x11 Engine, Self-Play & Trainer
# =============================================================================
# Zero PyTorch / Zero libtorch. 100% Pure C++17/20, CUDA, sm_89 inline-PTX,
# and raw AVX2/FMA.
CUDA_ARCH ?= sm_89
NVCC      ?= nvcc
CXX       ?= g++

BUILD_DIR := build

CXX_FLAGS := -O3 -std=c++20 -march=native -fno-math-errno -fno-trapping-math \
             -Wall -Wextra -Werror -Wno-unused-parameter -Isrc
CXX_TEST_STRICT := -O3 -std=c++17 -march=native -Wall -Wextra -Werror -Isrc
NVCC_FLAGS := -O3 -std=c++17 -arch=$(CUDA_ARCH) -Xptxas -v -Werror all-warnings \
              -Xcompiler -Wall,-Wextra,-Werror,-O3 -Isrc

CORE_HDRS := src/hex_core.h src/hex_zobrist.h src/hex_vc.h src/hex_hsearch.h \
             src/hex_dfpn.h src/eval_api.h
MODEL_HDRS := src/pdec_v3_ref.h src/pdec_v4_loader.h src/pdec_v6_irrep_pack.h \
              src/s7_param_spec.h src/s8_spec.h src/s6_dataset.h
CPU_HDRS := $(CORE_HDRS) $(MODEL_HDRS) src/mcts.h src/pdec_v3_fast.h \
            src/pdec_v3_adapter.h src/s8_spinorflow_fast.h
GPU_HDRS := $(CORE_HDRS) $(MODEL_HDRS) src/pdec_v4_fused.cuh src/pdec_s7_fused.cuh \
            src/s8_gpu_infer.cuh src/s8_spinorflow_l2fp16_ptx.cuh src/gpu_mcts.h
TRAIN_HDRS := src/s7_train_common.cuh src/s7_param_spec.h src/s6_dataset.h src/s7_selfplay_common.h \
              src/pdec_v4_fused.cuh src/hex_core.h
SELFPLAY_HDRS := $(CORE_HDRS) src/gpu_mcts.h src/pdec_v4_fused.cuh src/pdec_s7_fused.cuh \
                 src/s6_dataset.h src/s7_param_spec.h src/s7_selfplay_common.h

.PHONY: all cpu gpu train selfplay test gpu-test check-clean clean help

all: cpu gpu train selfplay

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

# -----------------------------------------------------------------------------
# Pure-CPU AVX2/FMA GTP Engine (No CUDA / nvcc required)
# -----------------------------------------------------------------------------
cpu: hexode_cpu

hexode_cpu: src/hexode_cpu.cpp $(CPU_HDRS)
	$(CXX) $(CXX_FLAGS) src/hexode_cpu.cpp -pthread -o $@

# -----------------------------------------------------------------------------
# GPU CUDA/PTX sm_89 GTP Engine (RL Champion + S7_28ep + S8 SpinorFlow v3 l2_fp16)
# -----------------------------------------------------------------------------
gpu: hexode_gpu

$(BUILD_DIR)/pdec_s7_fused.o: src/pdec_s7_fused.cu src/pdec_s7_fused.cuh src/pdec_v4_fused.cuh src/pdec_v6_irrep_pack.h src/pdec_v4_loader.h src/pdec_v3_ref.h src/s7_param_spec.h | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -c src/pdec_s7_fused.cu -o $@

$(BUILD_DIR)/s8_gpu_infer_l2fp16.o: src/s8_gpu_infer_l2fp16.cu src/s8_gpu_infer.cuh src/s8_spinorflow_l2fp16_ptx.cuh src/s8_spec.h src/pdec_v4_fused.cuh src/pdec_v6_irrep_pack.h src/pdec_v4_loader.h src/pdec_v3_ref.h | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -c src/s8_gpu_infer_l2fp16.cu -o $@

hexode_gpu: $(BUILD_DIR)/pdec_s7_fused.o $(BUILD_DIR)/s8_gpu_infer_l2fp16.o src/hexode_gpu.cpp $(GPU_HDRS)
	$(NVCC) $(NVCC_FLAGS) $(BUILD_DIR)/pdec_s7_fused.o $(BUILD_DIR)/s8_gpu_infer_l2fp16.o src/hexode_gpu.cpp -lpthread -o $@

# -----------------------------------------------------------------------------
# Pure-CUDA Multi-Game RL Self-Play Generator (Zero PyTorch)
# -----------------------------------------------------------------------------
selfplay: hexode_selfplay

hexode_selfplay: $(BUILD_DIR)/pdec_s7_fused.o src/s7_selfplay_gpu.cu $(SELFPLAY_HDRS)
	$(NVCC) $(NVCC_FLAGS) $(BUILD_DIR)/pdec_s7_fused.o src/s7_selfplay_gpu.cu -lpthread -o $@

# -----------------------------------------------------------------------------
# Pure-CUDA S7 Dual-Stage 128 KiB Trainer & RL Fine-Tuner (Zero PyTorch)
# -----------------------------------------------------------------------------
train: hexode_train

$(BUILD_DIR)/s7_train_pde.o: src/s7_train_pde.cu src/s7_train_common.cuh src/s7_param_spec.h src/s6_dataset.h | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -c src/s7_train_pde.cu -o $@

$(BUILD_DIR)/s7_train_catcher.o: src/s7_train_catcher.cu src/s7_train_common.cuh src/s7_param_spec.h src/s6_dataset.h | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -c src/s7_train_catcher.cu -o $@

$(BUILD_DIR)/s7_train_optim.o: src/s7_train_optim.cu src/s7_train_common.cuh src/s7_param_spec.h src/s6_dataset.h | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -c src/s7_train_optim.cu -o $@

hexode_train: $(BUILD_DIR)/s7_train_pde.o $(BUILD_DIR)/s7_train_catcher.o $(BUILD_DIR)/s7_train_optim.o src/train_s7_cuda.cu $(TRAIN_HDRS)
	$(NVCC) $(NVCC_FLAGS) $(BUILD_DIR)/s7_train_pde.o $(BUILD_DIR)/s7_train_catcher.o $(BUILD_DIR)/s7_train_optim.o src/train_s7_cuda.cu -lcublas -o $@

# -----------------------------------------------------------------------------
# 100% CPU-Only Unit, Symmetry, AVX2 Parity, Self-Play, Solver & GTP Smoke Tests
# -----------------------------------------------------------------------------
$(BUILD_DIR)/test_s7_spec_cpu: tests/test_s7_spec_cpu.cpp src/s7_param_spec.h | $(BUILD_DIR)
	$(CXX) $(CXX_TEST_STRICT) tests/test_s7_spec_cpu.cpp -o $@

$(BUILD_DIR)/test_symmetry_and_parity: tests/test_symmetry_and_parity.cpp $(CPU_HDRS) | $(BUILD_DIR)
	$(CXX) $(CXX_FLAGS) tests/test_symmetry_and_parity.cpp -pthread -o $@

$(BUILD_DIR)/test_s7_selfplay_cpu: tests/test_s7_selfplay_cpu.cpp $(CORE_HDRS) src/gpu_mcts.h src/pdec_v4_fused.cuh src/s6_dataset.h src/s7_param_spec.h src/s7_selfplay_common.h | $(BUILD_DIR)
	$(CXX) $(CXX_TEST_STRICT) tests/test_s7_selfplay_cpu.cpp -lpthread -o $@

$(BUILD_DIR)/test_gpu_mcts_cpu: tests/test_gpu_mcts_cpu.cpp $(CORE_HDRS) src/gpu_mcts.h src/pdec_v4_fused.cuh src/pdec_v3_fast.h src/pdec_v4_loader.h src/pdec_v3_ref.h | $(BUILD_DIR)
	$(CXX) $(CXX_TEST_STRICT) tests/test_gpu_mcts_cpu.cpp -lpthread -o $@

$(BUILD_DIR)/test_hardening_cpu: tests/test_hardening_cpu.cpp $(CORE_HDRS) $(MODEL_HDRS) src/gpu_mcts.h src/pdec_v4_fused.cuh src/s7_selfplay_common.h | $(BUILD_DIR)
	$(CXX) $(CXX_TEST_STRICT) tests/test_hardening_cpu.cpp -lpthread -o $@

test: cpu $(BUILD_DIR)/test_hardening_cpu $(BUILD_DIR)/test_s7_spec_cpu $(BUILD_DIR)/test_symmetry_and_parity $(BUILD_DIR)/test_s7_selfplay_cpu $(BUILD_DIR)/test_gpu_mcts_cpu
	@echo "=== [1/6] Binary Parser, Broker, MCTS & CLI Hardening Regression Suite ==="
	./$(BUILD_DIR)/test_hardening_cpu
	@echo "=== [2/6] S7 Parameter Spec & NF4 Bit-Roundtrip Test ==="
	./$(BUILD_DIR)/test_s7_spec_cpu
	@echo "=== [3/6] C_2 x sigma Symmetry, AVX2 vs FP64 Parity (3 Models / 204 Vectors) & Solver Suite ==="
	./$(BUILD_DIR)/test_symmetry_and_parity \
		weights/hexode_champion_128k.bin data/ref_vectors_champion.bin \
		weights/hexode_s7_28ep_128k.bin data/ref_vectors_s7.bin \
		weights/hexode_s8_spinorflow_128k.bin data/ref_vectors_s8.bin
	@echo "=== [4/6] RL Self-Play Broker, Fair50 Exclusion, Anti-Mirage & S6DT Roundtrip Suite ==="
	./$(BUILD_DIR)/test_s7_selfplay_cpu
	@echo "=== [5/6] GPU MCTS Engine 100% CPU-Only Soundness & Hetero Pool Suite (30/30) ==="
	./$(BUILD_DIR)/test_gpu_mcts_cpu weights/hexode_champion_128k.bin data/sample_endgames.csv
	@echo "=== [6/6] hexode_cpu 1-Move GTP Smoke Test (weights/hexode_champion_128k.bin) ==="
	@printf 'boardsize 11\nclear_board\nplay b f6\nplay w g5\ngenmove b\nstats\nquit\n' \
		| ./hexode_cpu --engine pdec4:weights/hexode_champion_128k.bin:parent:kp=4:kc=3:ref=6:reuse:full --ms 100 \
		> $(BUILD_DIR)/gtp_smoke.out
	@cat $(BUILD_DIR)/gtp_smoke.out
	@grep -qE '^= [a-k](10|11|[1-9])$$' $(BUILD_DIR)/gtp_smoke.out
	@echo "[GTP SMOKE PASS] Legal move emitted by hexode_cpu with weights/hexode_champion_128k.bin."
	@rm -f $(BUILD_DIR)/gtp_smoke.out

# Optional GPU gradcheck build (run on CUDA GPU: ./build/test_s7_gradcheck)
gpu-test: $(BUILD_DIR)/s7_train_pde.o $(BUILD_DIR)/s7_train_catcher.o $(BUILD_DIR)/s7_train_optim.o tests/test_s7_gradcheck.cu src/s7_train_common.cuh src/s7_param_spec.h src/s6_dataset.h | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(BUILD_DIR)/s7_train_pde.o $(BUILD_DIR)/s7_train_catcher.o $(BUILD_DIR)/s7_train_optim.o tests/test_s7_gradcheck.cu -lcublas -o $(BUILD_DIR)/test_s7_gradcheck

check-clean:
	bash tools/check_clean_release.sh

clean:
	rm -rf $(BUILD_DIR) hexode_cpu hexode_gpu hexode_train hexode_selfplay tools/__pycache__

help:
	@echo "HexODE Build Targets:"
	@echo "  make cpu          Build ./hexode_cpu (pure C++20/AVX2 engine, no CUDA required)"
	@echo "  make gpu          Build ./hexode_gpu (sm_89 PTX GPU-MCTS + exact solvers, CUDA_ARCH=$(CUDA_ARCH))"
	@echo "  make selfplay     Build ./hexode_selfplay (pure-CUDA batched RL self-play generator)"
	@echo "  make train        Build ./hexode_train (pure-CUDA S7 trainer & RL fine-tuner, zero PyTorch)"
	@echo "  make all          Build cpu, gpu, train, and selfplay binaries"
	@echo "  make test         Run all 5 CPU-only unit, symmetry, AVX2 parity, self-play, MCTS & GTP tests"
	@echo "  make gpu-test     Compile optional GPU central-FD gradcheck (./build/test_s7_gradcheck)"
	@echo "  make check-clean  Run zero-PII, relocatability, whitelist, and SHA-256 integrity audit"
	@echo "  make clean        Remove compiled binaries and build directory"
