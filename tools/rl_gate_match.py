#!/usr/bin/env python3
"""Live-Flushed Equal-Clock GPU Fair50 Monotonicity Gate for RL Self-Play (Zero PyTorch).

Supports:
  1. Monotonicity Gate (`--b-kind hexode`): Challenger `A` vs Standing Champion `B`
     (both `./hexode_gpu`, exact `:hetero:ht=6:dyncpuct` spec, turn-by-turn).
  2. External SOTA Evaluation (`--b-kind katahex`): Champion `A` vs external KataHex
     (`--katahex-bin`, `--katahex-model`, `--katahex-cfg`, unthrottled equal-clock overrides).

Features:
  - Live flushed partial scores, clock, and NPS every 8 games (`flush=True`).
  - Automatic independent BFS + disjoint-carrier 2-bridge VC replay audit (`0` errors required).
  - Strict monotonicity promotion decision (`PROMOTE` iff `wins >= 34` or `(wins >= 33 and sw_a > sw_b)`).
"""
import argparse
import csv
import json
import os
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import fair50_match as FM
import verify_hex_games as V


def build_hexode_spec(bin_path: str, pool: int) -> str:
    return (
        f"pdec4:{bin_path}:parent:kp=4:kc=6:ref=8:reuse:batch=128:vl=0.5:"
        f"cpuct=0.8:pool={pool}:fp16pool:asyncpipe:cold_d1:cap:dag:nonncache:"
        f"vc:hsearch:dfpn_async:kfpu:wback:lcb:hetero:ht=6:dyncpuct"
    )


def build_hexode_cmd(bin_path: str, gtp_bin: str, ms: float, cpus: str, pool: int):
    cmd = []
    if cpus:
        cmd.extend(["taskset", "-c", cpus])
    cmd.extend([
        gtp_bin,
        "--engine", build_hexode_spec(bin_path, pool),
        "--ms", str(ms), "--cpuct", "0.8", "--fpu", "0.4",
        "--refresh", "8", "--vc", "1", "--reuse", "--threads", "1",
    ])
    if cpus:
        cmd.extend(["--cpus", cpus])
    return cmd


def main():
    ap = argparse.ArgumentParser(description="Live-Flushed Equal-Clock Fair50 RL Monotonicity Gate")
    ap.add_argument("--tag", required=True, help="Short label for log output")
    ap.add_argument("--a-bin", required=True, help="Challenger / Champion S7 NF4 .bin")
    ap.add_argument("--b-kind", choices=("hexode", "katahex"), default="hexode")
    ap.add_argument("--b-bin", default="", help="Standing champion S7 NF4 .bin (for --b-kind hexode)")
    ap.add_argument("--gtp-bin", default="./hexode_gpu", help="Path to hexode_gpu binary")
    ap.add_argument("--katahex-bin", default="", help="Path to KataHex binary (for --b-kind katahex)")
    ap.add_argument("--katahex-model", default="", help="Path to KataHex .bin.gz weights")
    ap.add_argument("--katahex-cfg", default="", help="Path to KataHex gtp_example.cfg")
    ap.add_argument("--book", default="data/fair50_openings.json", help="Path to fair50 openings JSON")
    ap.add_argument("--ms", type=float, default=200.0)
    ap.add_argument("--kh-threads", type=int, default=16)
    ap.add_argument("--games", type=int, default=64)
    ap.add_argument("--cpus", default="", help="Optional CPU affinity mask (e.g. 0-15)")
    ap.add_argument("--csv", required=True, help="Output match CSV path")
    ap.add_argument("--out-json", required=True, help="Output gate summary JSON path")
    args = ap.parse_args()

    with open(args.book) as fh:
        opens = json.load(fh)
    if args.games <= 0 or (args.games % 2) != 0 or args.games > 2 * len(opens):
        raise ValueError(f"--games must be positive, even, and <= {2 * len(opens)}, got {args.games}")
    n_pairs = args.games // 2
    opens = opens[:n_pairs]
    n_games = len(opens) * 2

    pool_a = 65536 if args.b_kind == "hexode" else 98304
    a_cmd = build_hexode_cmd(args.a_bin, args.gtp_bin, args.ms, args.cpus, pool_a)
    if args.b_kind == "hexode":
        if not args.b_bin:
            raise ValueError("--b-bin required for --b-kind hexode")
        b_cmd = build_hexode_cmd(args.b_bin, args.gtp_bin, args.ms, args.cpus, 65536)
    else:
        if not (args.katahex_bin and args.katahex_model and args.katahex_cfg):
            raise ValueError("--katahex-bin, --katahex-model, and --katahex-cfg required for --b-kind katahex")
        b_cmd = FM.build_katahex_cmd(
            args.katahex_bin, args.katahex_model, args.katahex_cfg, args.ms, args.kh_threads, args.cpus
        )

    os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)

    ea = eb = None
    t0_all = time.perf_counter()
    recs = []
    try:
        ea = FM.GtpEngine(a_cmd, "A-GPU")
        eb = FM.GtpEngine(b_cmd, "B-GPU")
        ea.send("boardsize 11")
        eb.send("boardsize 11")

        for gi in range(n_games):
            op = opens[gi // 2]
            g1, g2 = op["open_b"], op["open_w"]
            m1, m2 = V.parse_sq(g1), V.parse_sq(g2)
            a_side = 1 if (gi % 2 == 0) else 2
            ea.send("clear_board")
            eb.send("clear_board")
            board = [0] * V.N
            board[m1] = 1
            board[m2] = 2
            ea.send(f"play b {g1}")
            ea.send(f"play w {g2}")
            eb.send(f"play b {g1}")
            eb.send(f"play w {g2}")
            moves = [g1, g2]
            turn, ply, winner, term = 1, 2, 0, "connection"
            ams = bms = 0.0
            amv = bmv = aev = awm = bev = 0
            while winner == 0 and ply < V.N:
                col = "b" if turn == 1 else "w"
                if turn == a_side:
                    t0 = time.perf_counter()
                    tok = ea.send(f"genmove {col}").lower()
                    ams += (time.perf_counter() - t0) * 1000.0
                    amv += 1
                    ev, wm = ea.try_stats()
                    aev += ev
                    awm += wm
                    if tok in ("resign", "pass"):
                        if tok == "pass":
                            term = "pass_vc"
                            if V.vc_win(board, 3 - turn):
                                winner = 3 - turn
                            elif V.vc_win(board, turn):
                                winner = turn
                            else:
                                winner = 3 - turn
                        else:
                            winner = 3 - turn
                            term = "resign"
                        break
                    sq = V.parse_sq(tok)
                    if board[sq] != 0:
                        raise RuntimeError(f"A illegal {tok}")
                    board[sq] = turn
                    moves.append(tok)
                    eb.send(f"play {col} {tok}")
                else:
                    t0 = time.perf_counter()
                    tok = eb.send(f"genmove {col}").lower()
                    bms += (time.perf_counter() - t0) * 1000.0
                    bmv += 1
                    if args.b_kind == "hexode":
                        ev, _ = eb.try_stats()
                        bev += ev
                    if tok in ("resign", "pass"):
                        if tok == "pass":
                            term = "pass_vc"
                            if V.vc_win(board, 3 - turn):
                                winner = 3 - turn
                            elif V.vc_win(board, turn):
                                winner = turn
                            else:
                                winner = 3 - turn
                        else:
                            term = "resign"
                            winner = 3 - turn
                        break
                    sq = V.parse_sq(tok)
                    if board[sq] != 0:
                        raise RuntimeError(f"B illegal {tok}")
                    board[sq] = turn
                    moves.append(tok)
                    ea.send(f"play {col} {tok}")
                ply += 1
                if V.bfs_win(board, turn):
                    winner = turn
                turn = 3 - turn

            rec = {
                "game": gi, "open_b": g1, "open_w": g2, "a_is_black": int(a_side == 1),
                "winner_is_a": int(winner == a_side), "plies": ply, "term": term,
                "a_ms": ams, "b_ms": bms, "a_mv": amv, "b_mv": bmv,
                "a_evals": aev, "a_warm": awm,
            }
            if args.b_kind == "hexode":
                rec["b_evals"] = bev
            rec["moves"] = " ".join(moves)
            recs.append(rec)

            if (gi + 1) % 8 == 0 or (gi + 1) == n_games:
                done = gi + 1
                aw_so = sum(r["winner_is_a"] for r in recs)
                ab_so = sum(r["winner_is_a"] for r in recs if r["a_is_black"])
                awh_so = sum(r["winner_is_a"] for r in recs if not r["a_is_black"])
                t_ams = sum(r["a_ms"] for r in recs) / max(1, sum(r["a_mv"] for r in recs))
                t_bms = sum(r["b_ms"] for r in recs) / max(1, sum(r["b_mv"] for r in recs))
                t_anps = sum(r["a_evals"] for r in recs) / max(1e-6, sum(r["a_ms"] for r in recs) / 1000.0)
                print(
                    f"  [{args.tag} {done:2d}/{n_games}] A={aw_so:2d}/{done:2d} ({100.0 * aw_so / done:5.1f}%, "
                    f"B={ab_so}/{done // 2} W={awh_so}/{done // 2}) | clk A={t_ams:.1f}ms B={t_bms:.1f}ms | "
                    f"A_NPS={t_anps:,.0f} | wall={time.perf_counter() - t0_all:.1f}s",
                    flush=True,
                )
    finally:
        if ea is not None:
            ea.close()
        if eb is not None:
            eb.close()

    with open(args.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(recs)

    replay_ok = V.audit_csv(args.csv)

    aw = sum(r["winner_is_a"] for r in recs)
    abw = sum(r["winner_is_a"] for r in recs if r["a_is_black"])
    aww = sum(r["winner_is_a"] for r in recs if not r["a_is_black"])
    blk_w = sum(1 for r in recs if r["winner_is_a"] == r["a_is_black"])
    sw_a = sw_b = spl = 0
    for i in range(0, n_games, 2):
        s = recs[i]["winner_is_a"] + recs[i + 1]["winner_is_a"]
        if s == 2:
            sw_a += 1
        elif s == 0:
            sw_b += 1
        else:
            spl += 1
    ams = sum(r["a_ms"] for r in recs)
    bms = sum(r["b_ms"] for r in recs)
    amv = sum(r["a_mv"] for r in recs)
    bmv = sum(r["b_mv"] for r in recs)
    aev = sum(r["a_evals"] for r in recs)
    awm = sum(r["a_warm"] for r in recs)
    bev = sum(r.get("b_evals", 0) for r in recs)
    p, lo, hi = V.wilson(aw, n_games)
    pm = V.mcnemar_exact(sw_a, sw_b)
    d_elo = V.elo(p)
    d_lo, d_hi = V.elo(lo), V.elo(hi)
    a_ms_mv = ams / max(1, amv)
    b_ms_mv = bms / max(1, bmv)
    a_nps = aev / max(1e-9, ams / 1000.0)
    b_nps = (bev / max(1e-9, bms / 1000.0)) if bev > 0 else 0.0

    half = n_games // 2
    promote = bool(replay_ok and ((aw >= half + 2) or (aw >= half + 1 and sw_a > sw_b)))

    summary = {
        "tag": args.tag,
        "a_bin": args.a_bin,
        "b_kind": args.b_kind,
        "b_bin": args.b_bin,
        "games": n_games,
        "a_wins": aw,
        "a_win_pct": round(100.0 * p, 2),
        "wilson_lo": round(100.0 * lo, 2),
        "wilson_hi": round(100.0 * hi, 2),
        "a_black_wins": abw,
        "a_white_wins": aww,
        "black_win_pct": round(100.0 * blk_w / n_games, 2),
        "sweeps_a": sw_a,
        "sweeps_b": sw_b,
        "splits": spl,
        "mcnemar_p": pm,
        "delta_elo": round(d_elo, 1),
        "delta_elo_lo": round(d_lo, 1),
        "delta_elo_hi": round(d_hi, 1),
        "a_ms_per_mv": round(a_ms_mv, 2),
        "b_ms_per_mv": round(b_ms_mv, 2),
        "a_nps": round(a_nps, 1),
        "a_warm_pct": round(100.0 * awm / max(1, aev), 2),
        "b_nps": round(b_nps, 1),
        "replay_audit_pass": replay_ok,
        "promote": promote,
        "wall_sec": round(time.perf_counter() - t0_all, 1),
        "csv": args.csv,
    }
    with open(args.out_json, "w") as f:
        json.dump(summary, f, indent=2)

    print(
        f"\n=== GATE [{args.tag}] {aw}/{n_games} ({100.0 * p:.1f}% [{100.0 * lo:.1f}%..{100.0 * hi:.1f}%], "
        f"B={abw} W={aww}, sweeps {sw_a}-{sw_b} split {spl}, p={pm:.4g}) | "
        f"dElo={d_elo:+.1f} [{d_lo:+.1f}, {d_hi:+.1f}] | "
        f"clk A={a_ms_mv:.2f}ms B={b_ms_mv:.2f}ms | A_NPS={a_nps:,.0f} (warm {100.0 * awm / max(1, aev):.1f}%) | "
        f"replay={'PASS' if replay_ok else 'FAIL'} | decision={'PROMOTE' if promote else 'REJECT'} ===",
        flush=True,
    )
    if not replay_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
