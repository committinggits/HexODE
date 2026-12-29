#!/usr/bin/env python3
"""Round-1 3-Point LR Calibration Selector for Pure-CUDA RL Self-Play (Zero PyTorch).

Reads `_report.json` files from candidate LR fine-tune runs (e.g. 5e-5, 1.5e-4, 4e-4),
prints a full side-by-side table of:
  - `sp_val` loss / ValS30 improvement vs initial supervised checkpoint (`Value-Mirage fix`)
  - `v5_val` & `Hex9` delta vs standing baseline (`anchor retention / forgetting guard`)
  - Stage 2A & 2B spectral radius (`16/16 < 1.0` contractive check)
  - Exact `%` of NF4 nibbles flipped vs baseline (guarding against frozen or scrambled quant)
and selects the winning LR cleanly!
"""
import argparse
import json


def main():
    ap = argparse.ArgumentParser(description="RL Self-Play 3-Point LR Calibration Selector")
    ap.add_argument("--baseline-report", required=True, help="Baseline S7 _report.json")
    ap.add_argument("--candidates", nargs="+", required=True, help="Entries of lr:report_json:nf4_bin:fp32_bin")
    ap.add_argument("--out-json", required=True, help="Output JSON selection summary")
    args = ap.parse_args()

    with open(args.baseline_report) as fh:
        base = json.load(fh)
    base_v5_l = float(base["deployed_v5_val"]["overall"]["L"])
    base_h9_l = float(base["deployed_hex9_val"]["L"])

    rows = []
    for item in args.candidates:
        lr_s, rep_p, nf4_p, fp32_p = item.split(":", 3)
        with open(rep_p) as fh:
            rep = json.load(fh)
        sp_init = rep.get("init_sp_val", {})
        sp_dep = rep.get("deployed_sp_val", {})
        v5_dep = rep["deployed_v5_val"]["overall"]
        h9_dep = rep["deployed_hex9_val"]
        rho = rep["catcher_rho"]
        s2a = rho["stage2a"]
        s2b = rho["stage2b"]
        nf4d = rep.get("nf4_diff", {})

        sp_l = float(sp_dep.get("L", 99.0))
        sp_init_l = float(sp_init.get("L", sp_l))
        sp_dl = sp_l - sp_init_l
        sp_vs = float(sp_dep.get("ValS_raw30", 0.0))
        sp_init_vs = float(sp_init.get("ValS_raw30", sp_vs))
        v5_dl = float(v5_dep["L"]) - base_v5_l
        h9_dl = float(h9_dep["L"]) - base_h9_l
        rho_2a_max = float(s2a["rho_max"])
        rho_2b_max = float(s2b["rho_max"])
        rho_ok = (rho_2a_max < 1.0) and (rho_2b_max < 1.0)
        flip_pct = float(nf4d.get("flip_pct", 0.0))
        nf4_healthy = (0.5 <= flip_pct <= 25.0)
        anchor_ok = (v5_dl <= 0.015) and (h9_dl <= 0.030)

        tier = 0
        if rho_ok and anchor_ok and nf4_healthy:
            tier = 3
        elif anchor_ok and nf4_healthy:
            tier = 2
        elif anchor_ok:
            tier = 1
        obj = sp_dl + 1.5 * max(0.0, v5_dl) + 0.5 * max(0.0, h9_dl)

        rows.append({
            "lr": lr_s,
            "lr_val": float(lr_s),
            "report": rep_p,
            "nf4_bin": nf4_p,
            "fp32_bin": fp32_p,
            "sp_val_init_L": round(sp_init_l, 5),
            "sp_val_L": round(sp_l, 5),
            "sp_val_dL": round(sp_dl, 5),
            "sp_val_ValS30": round(sp_vs, 2),
            "sp_val_dValS30": round(sp_vs - sp_init_vs, 2),
            "v5_val_L": round(float(v5_dep["L"]), 5),
            "v5_val_dL": round(v5_dl, 5),
            "hex9_L": round(float(h9_dep["L"]), 5),
            "hex9_dL": round(h9_dl, 5),
            "rho2a_max": round(rho_2a_max, 4),
            "rho2b_max": round(rho_2b_max, 4),
            "rho_lt1_pass": rho_ok,
            "nf4_flip_pct": round(flip_pct, 2),
            "nf4_healthy": nf4_healthy,
            "anchor_ok": anchor_ok,
            "tier": tier,
            "score": round(obj, 5),
        })

    rows.sort(key=lambda r: (-r["tier"], r["score"]))
    best = rows[0]

    print("\n=== ROUND-1 3-POINT LR CALIBRATION SWEEP ===", flush=True)
    print(f"Baseline: v5_val L={base_v5_l:.4f} | Hex9 L={base_h9_l:.4f}", flush=True)
    print(
        f"{'LR':>8s} | {'sp_val L (dL)':>18s} | {'sp ValS30 (d)':>15s} | {'v5_val dL':>9s} | "
        f"{'Hex9 dL':>8s} | {'rho2A/2B max':>13s} | {'NF4 flip%':>9s} | {'tier':>4s}",
        flush=True,
    )
    print("-" * 104, flush=True)
    for r in sorted(rows, key=lambda x: x["lr_val"]):
        mark = " <-- BEST" if r["lr"] == best["lr"] else ""
        print(
            f"{r['lr']:>8s} | {r['sp_val_L']:.4f} ({r['sp_val_dL']:+.4f}) | "
            f"{r['sp_val_ValS30']:6.2f}% ({r['sp_val_dValS30']:+5.2f}%) | "
            f"{r['v5_val_dL']:+9.4f} | {r['hex9_dL']:+8.4f} | "
            f"{r['rho2a_max']:.3f}/{r['rho2b_max']:.3f} | {r['nf4_flip_pct']:8.2f}% | "
            f"  T{r['tier']}{mark}",
            flush=True,
        )

    out = {"baseline_v5_val_L": base_v5_l, "baseline_hex9_L": base_h9_l, "selected": best, "candidates": rows}
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSELECTED_LR={best['lr']} SELECTED_NF4={best['nf4_bin']} SELECTED_FP32={best['fp32_bin']}", flush=True)


if __name__ == "__main__":
    main()
