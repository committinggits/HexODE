#!/usr/bin/env python3
"""Exact FP64 Newton-Raphson Joint Bradley-Terry MLE Solver on the Hex11-MoHex-RAVE Scale.

Computes concrete calibrated Absolute Elo ratings (with inverse-Fisher 95% confidence
intervals), exact Pearson chi^2 / df goodness-of-fit, per-edge signed z-residuals, and
optional color-aware first-move advantage beta on the established external scale:
  RAVE11-1K  = 1320.0 Elo
  RAVE11-4K  = 1550.0 Elo
  RAVE11-16K = 1700.0 Elo
  RAVE11-64K = 1820.0 Elo

Input JSON manifest format (`--manifest matches.json`):
{
  "anchors": {"RAVE11-1K": 1320.0, "RAVE11-4K": 1550.0, "RAVE11-16K": 1700.0, "RAVE11-64K": 1820.0},
  "edges": [
    {"a": "EngineA", "b": "EngineB", "csv": "path/to/match.csv"},
    {"a": "EngineA", "b": "RAVE11-64K", "wb": 32, "nb": 32, "ww": 30, "nw": 32}
  ]
}
"""
import argparse
import csv
import json
import math
import os
import sys

try:
    import numpy as np
except ImportError:
    np = None

K = math.log(10.0) / 400.0
DEFAULT_ANCHORS = {
    "RAVE11-1K": 1320.0,
    "RAVE11-4K": 1550.0,
    "RAVE11-16K": 1700.0,
    "RAVE11-64K": 1820.0,
}


def load_csv_edge(path: str):
    wb = nb = ww = nw = 0
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            a_blk = int(row["a_is_black"])
            win_a = int(row["winner_is_a"])
            if a_blk:
                nb += 1
                wb += win_a
            else:
                nw += 1
                ww += win_a
    return wb, nb, ww, nw


def sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def solve_linear_gauss(A, b):
    """Pure-Python Gaussian elimination with partial pivoting (fallback if numpy absent)."""
    n = len(b)
    M = [list(map(float, A[i])) + [float(b[i])] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        if abs(M[col][col]) < 1e-18:
            raise RuntimeError("Singular Fisher information matrix (disconnected rating graph?)")
        inv = 1.0 / M[col][col]
        for j in range(col, n + 1):
            M[col][j] *= inv
        for r in range(n):
            if r != col and M[r][col] != 0.0:
                fac = M[r][col]
                for j in range(col, n + 1):
                    M[r][j] -= fac * M[col][j]
    return [M[i][n] for i in range(n)]


def invert_matrix(H):
    n = len(H)
    if np is not None:
        return np.linalg.inv(np.array(H, dtype=np.float64)).tolist()
    inv = [[0.0] * n for _ in range(n)]
    for col in range(n):
        e = [1.0 if i == col else 0.0 for i in range(n)]
        x = solve_linear_gauss(H, e)
        for i in range(n):
            inv[i][col] = x[i]
    return inv


def fit_bt_mle(edges, anchors, free_beta: bool = False, max_iter: int = 100):
    active_edges = [e for e in edges if (e[3] + e[5]) > 0]
    players = sorted({p for e in active_edges for p in (e[0], e[1]) if p not in anchors})
    idx = {p: i for i, p in enumerate(players)}
    n_p = len(players)
    dim = n_p + (1 if free_beta else 0)
    theta = [2200.0] * n_p + ([0.0] if free_beta else [])

    def eval_grad_hess():
        g = [0.0] * dim
        H = [[0.0] * dim for _ in range(dim)]
        for a, b, wb, nb, ww, nw in active_edges:
            ra = anchors[a] if a in anchors else theta[idx[a]]
            rb = anchors[b] if b in anchors else theta[idx[b]]
            beta = theta[n_p] if free_beta else 0.0
            ia = idx.get(a, -1)
            ib = idx.get(b, -1)
            for w, n, sgn in ((wb, nb, +1.0), (ww, nw, -1.0)):
                if n == 0:
                    continue
                p = sigmoid(K * (ra - rb + sgn * beta))
                grad_s = K * (w - n * p)
                hess_s = (K * K) * n * p * (1.0 - p)
                vars_ = []
                if ia >= 0:
                    vars_.append((ia, +1.0))
                if ib >= 0:
                    vars_.append((ib, -1.0))
                if free_beta:
                    vars_.append((n_p, sgn))
                for vi, ci in vars_:
                    g[vi] += ci * grad_s
                    for vj, cj in vars_:
                        H[vi][vj] += ci * cj * hess_s
        return g, H

    converged = (dim == 0)
    H = []
    if dim > 0:
        for _ in range(max_iter):
            g, H = eval_grad_hess()
            max_g = max(abs(x) for x in g)
            if max_g < 1e-12:
                converged = True
                break
            if np is not None:
                try:
                    step = np.linalg.solve(np.array(H, dtype=np.float64), np.array(g, dtype=np.float64)).tolist()
                except np.linalg.LinAlgError as exc:
                    raise RuntimeError("Singular Fisher information matrix (disconnected rating graph or complete separation)") from exc
            else:
                step = solve_linear_gauss(H, g)
            step_norm = max(abs(x) for x in step)
            scale = min(1.0, 400.0 / max(step_norm, 1e-12))
            for i in range(dim):
                theta[i] += scale * step[i]
        if not converged:
            g, H = eval_grad_hess()
            if max(abs(x) for x in g) >= 1e-8:
                raise RuntimeError(f"BT-MLE failed to converge after {max_iter} iterations (max|grad|={max(abs(x) for x in g):.3e}; check for undefeated/winless players)")
        cov = invert_matrix(H)
    else:
        cov = []

    ratings = dict(anchors)
    ses = {a: 0.0 for a in anchors}
    for i, p in enumerate(players):
        ratings[p] = theta[i]
        ses[p] = math.sqrt(max(0.0, cov[i][i]))
    beta_val = theta[n_p] if free_beta else 0.0
    beta_se = math.sqrt(max(0.0, cov[n_p][n_p])) if free_beta else 0.0

    # Goodness-of-fit (Pearson chi2 on aggregated undirected edges)
    chi2 = 0.0
    max_z = 0.0
    edge_stats = []
    for a, b, wb, nb, ww, nw in active_edges:
        n_tot = nb + nw
        w_tot = wb + ww
        ra, rb = ratings[a], ratings[b]
        pb = sigmoid(K * (ra - rb + beta_val))
        pw = sigmoid(K * (ra - rb - beta_val))
        exp_w = nb * pb + nw * pw
        var_w = nb * pb * (1.0 - pb) + nw * pw * (1.0 - pw)
        z = (w_tot - exp_w) / math.sqrt(max(var_w, 1e-12))
        chi2 += z * z
        max_z = max(max_z, abs(z))
        edge_stats.append((a, b, w_tot, n_tot, exp_w, z))

    df = max(1, len(active_edges) - dim)
    return ratings, ses, beta_val, beta_se, chi2, df, max_z, edge_stats


def main():
    ap = argparse.ArgumentParser(description="Joint Bradley-Terry MLE on Hex11-MoHex-RAVE Absolute Elo Scale")
    ap.add_argument("--manifest", required=True, help="JSON manifest describing anchors and match edges")
    ap.add_argument("--free-beta", action="store_true", help="Also fit color-aware first-move advantage beta")
    args = ap.parse_args()

    base_dir = os.path.dirname(os.path.abspath(args.manifest))
    with open(args.manifest) as fh:
        cfg = json.load(fh)
    anchors = dict(DEFAULT_ANCHORS)
    anchors.update(cfg.get("anchors", {}))

    edges = []
    total_games = 0
    for e in cfg["edges"]:
        if "csv" in e:
            p = e["csv"] if os.path.isabs(e["csv"]) else os.path.join(base_dir, e["csv"])
            wb, nb, ww, nw = load_csv_edge(p)
        else:
            wb, nb, ww, nw = int(e["wb"]), int(e["nb"]), int(e["ww"]), int(e["nw"])
        edges.append((e["a"], e["b"], wb, nb, ww, nw))
        total_games += nb + nw

    modes = [False, True] if args.free_beta else [False]
    for fb in modes:
        ratings, ses, beta, bse, chi2, df, max_z, estats = fit_bt_mle(edges, anchors, free_beta=fb)
        tag = f"free beta={beta:+.1f} +/- {1.96 * bse:.1f}" if fb else "beta === 0"
        print(f"\n=== Joint BT-MLE (Hex11-MoHex-RAVE, N={total_games} games, {len(edges)} edges, {tag}) ===")
        print(f"  Goodness-of-fit: chi2={chi2:.2f}, df={df}, chi2/df={chi2 / df:.2f}, max|z|={max_z:.2f}")
        print(f"  {'Player':<32s} {'Absolute Elo':>14s} {'95% CI':>22s}")
        print("  " + "-" * 70)
        for p, r in sorted(ratings.items(), key=lambda kv: -kv[1]):
            ci = 1.959963984540054 * ses[p]
            anc = " (anchor)" if p in anchors else ""
            print(f"  {p:<32s} {r:14.1f} [{r - ci:7.1f}, {r + ci:7.1f}]{anc}")


if __name__ == "__main__":
    main()
