# HexODE Verified Game Archive

Complete move-by-move verified Hex 11x11 game records backing the **HexODE** research program and calibrated `Hex11-MoHex-RAVE` Joint Bradley-Terry MLE ratings:

- **`281` GTP-CSV match files (`16,288` complete games):** `14,982` board connections, `1,173` certified 2-bridge VC terminations, `133` opponent resignations — **100% PASS** via `tools/verify_hex_games.py` (`0` illegal moves, `0` premature stops, `0` winner mismatches, `0` ply/pair mismatches, `0` VC errors).
- **`rave11_fair50_anchor.log` (`256` games):** Zero-bias `fair50` RAVE-16K / RAVE-64K anchor matches linking `PDEC1_v4` and `ConvViT` directly to the established `Hex11-MoHex-RAVE` external scale.
- **`MANIFEST.csv`:** Machine-readable index of every CSV file, game count, score, color split, termination breakdown, BT-MLE role, and verification status.
- **`SHA256SUMS.txt`:** Relative-path SHA-256 checksums for every file in this archive.

## Suite Summary

| Suite Directory | CSV Files | Games | Description |
| :--- | ---: | ---: | :--- |
| `backlog_s0_s3/` | `72` | `4,608` | Complete historical fair50 ledger: Strip 0b, Strip 1 (LLG ablations), Strip 2 (v2/v3/R1-R4), Strip 3 (PRNG/plastic) |
| `external_gauntlet/` | `9` | `576` | Grand External Olympiad & KataHex 2022-2025 Gauntlet (`Wolve`, `MoHex 2.0`, 4 KataHex nets) |
| `mcts_opt_gpu/` | `17` | `960` | GPU MCTS search hyperparameter & warm-pool ablations |
| `mcts_opt_s4/` | `34` | `2,176` | CPU MCTS search hyperparameter ablations on Strip 4 |
| `s8/` | `6` | `352` | Strip 8 SpinorFlow v3 GPU & CPU 1T tournaments |
| `s8_ab/` | `7` | `416` | Controlled RTX 4090 A/B ablations (`l2_fp16`, `:hetero:ht=6`, `:dyncpuct`, S7 vs S8 crown, supervised SOTA) |
| `shootout_128k/` | `15` | `960` | Steel-manned `<= 128 KiB` architecture shootout (`HexODE` vs `KataHex-128k`, `Looped-ViT-128k`, `ConvNeXt-SE-128k`) |
| `strip4/` | `10` | `576` | Strip 4 `62 KiB` CPU 5x5 & RTX 4090 4x4 round-robins |
| `strip5/` | `14` | `896` | Strip 5 `62 KiB` GPU & CPU 1T tournaments |
| `strip6/` | `16` | `1,024` | Strip 6 `61 KiB` GPU & CPU 1T tournaments |
| `strip7/` | `10` | `576` | Strip 7 `ExactXAXB` 124.40 KiB GPU & CPU 1T tournaments |
| `strip7_rl/` | `5` | `320` | Pure-CUDA RL Self-Play gates (R1-R4) + Final SOTA Main Event (`9/64` vs `258 MB KataHex-b28 16T`) |
| `strip7b/` | `3` | `160` | Strip 7b variant & `kc` tuning matches |
| `t3_cpu/` | `6` | `384` | Tier-3 CPU solver & MCTS benchmarks |
| `v4/` | `19` | `544` | PDEC1 v4 baseline matches |
| `v4_solvers/` | `6` | `224` | Exact solver tier ablations (VC, H-Search, df-pn) |
| `v5/` | `11` | `480` | PDEC1 v5 baseline & data-starvation ablation matches |
| `v6/` | `21` | `1,056` | PDEC1 v6-Wide baseline & KataHex equal-clock matches |
| **`rave11_fair50_anchor.log`** | `1` log | `256` | `fair50` RAVE11-16K / RAVE11-64K external anchor ledger |
| **Total** | **`281` CSVs + `1` log** | **`16,544`** | **100% independently replayable with `tools/verify_hex_games.py`** |

## Independent Re-Verification

```bash
# Verify SHA-256 integrity of every archived game file
(cd data/games && sha256sum -c --quiet SHA256SUMS.txt) && echo OK

# Replay every single archived game move-by-move (BFS connectivity + 2-bridge VC check)
python3 tools/verify_hex_games.py data/games/*/*.csv
```
