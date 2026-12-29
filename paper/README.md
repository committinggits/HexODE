# HexODE Papers & Complete Scientific Monograph

This directory contains the self-contained LaTeX sources, compiled PDFs, and publication-grade vector figures accompanying the **HexODE** release:

- **`hex_chiral_pde_complete_monograph.{tex,pdf}`** (`52` pages A4, single self-contained `.tex` with `0` `\input` directives) — Complete Scientific Monograph covering the Chiral $S^2$-LLG Hex Field Equation, Peel-to-PRNG-Noise analytical stripping (Strips 0–10), Coupled `ExactXAXB` variational dynamics, MoHex-grade solvers, zero-PyTorch `sm_89` CUDA/PTX + AVX2 engineering, the $\le 128$\,KiB Architecture Shootout, SpinorFlow v3 & controlled GPU A/B ablations, the Grand External Hex $11\times 11$ Olympiad & KataHex 2022–2025 Gauntlet, and Pure-CUDA Anchored Self-Play RL (`N = 12,320` interior / `15,328` audited games on `Hex11-MoHex-RAVE`).
- **`figures/fig1..fig9*.pdf`** (`9` vector PDF figures) — Publication figures for the Complete Monograph:
  - `fig1_peel_elo_trajectory.pdf`
  - `fig2_128k_shootout_crown.pdf`
  - `fig3_offline_curves_and_ood.pdf`
  - `fig4_physics_xaxb_ablations.pdf`
  - `fig5_forensic_autopsy_kh16t.pdf`
  - `fig6_solvers_and_hardware_speed.pdf`
  - `fig7_bt_mle_and_pareto_scaling.pdf`
  - `fig8_hexode_gauntlet_rl.pdf`
  - `fig9_spinorflow_v3_ab.pdf`
- **`prng_peeling_algorithm.{tex,pdf}`** + **`figs/`** — Standalone companion methodology paper detailing the closed-loop **Peel-to-PRNG** analytical PDE discovery algorithm, Marchenko–Pastur Paradox, causal row-permutation falsification, and higher-order tensor spectroscopy.
- **`SHA256SUMS.txt`** — Relative-path SHA-256 checksums for all files in `paper/`.

## Rebuilding from Source

```bash
cd paper
pdflatex -interaction=nonstopmode hex_chiral_pde_complete_monograph.tex
pdflatex -interaction=nonstopmode hex_chiral_pde_complete_monograph.tex
pdflatex -interaction=nonstopmode hex_chiral_pde_complete_monograph.tex
```

Verify checksum integrity:
```bash
(cd paper && sha256sum -c SHA256SUMS.txt)
```
