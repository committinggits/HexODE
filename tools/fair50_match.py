#!/usr/bin/env python3
"""Fair 50/50 Swap-Equivalent Equal-Clock Hex 11x11 GTP Match Runner (`fair50`).

Plays paired color-swapped matches across the 32 unbiased 2-ply openings in
`data/fair50_openings.json` (64 games total) under strict equal wall-clock time.
Supports two modes:
  1. Engine A vs Engine B (both HexODE or any GTP v2 Hex 11x11 binaries)
  2. Engine A vs external KataHex (`--katahex-bin`, `--katahex-model`, `--katahex-cfg`)
     with unthrottled overrides (`searchFactorWhenWinning=1.0`, `allowResignation=false`,
     `ponderingEnabled=false`, `lagBuffer=0`).

Examples:
  # Head-to-head HexODE GPU Champion vs S7_28ep (64 games @ 200 ms/move)
  python3 tools/fair50_match.py \\
    --a-bin ./hexode_gpu \\
    --a-engine pdec4:weights/hexode_champion_128k.bin:parent:kp=4:kc=6:ref=8:reuse:batch=128:vl=0.5:cpuct=0.8:pool=65536:fp16pool:asyncpipe:cold_d1:cap:dag:nonncache:vc:hsearch:dfpn_async:kfpu:wback:lcb:hetero:ht=6:dyncpuct \\
    --b-bin ./hexode_gpu \\
    --b-engine pdec4:weights/hexode_s7_28ep_128k.bin:parent:kp=4:kc=6:ref=8:reuse:batch=128:vl=0.5:cpuct=0.8:pool=65536:fp16pool:asyncpipe:cold_d1:cap:dag:nonncache:vc:hsearch:dfpn_async:kfpu:wback:lcb:hetero:ht=6:dyncpuct \\
    --ms 200 --games 64 --csv match_champ_vs_s7.csv

  # Equal-clock HexODE GPU vs external KataHex-b28
  python3 tools/fair50_match.py \\
    --a-bin ./hexode_gpu \\
    --a-engine pdec4:weights/hexode_champion_128k.bin:parent:kp=4:kc=6:ref=8:reuse:batch=128:vl=0.5:cpuct=0.8:pool=98304:fp16pool:asyncpipe:cold_d1:cap:dag:nonncache:vc:hsearch:dfpn_async:kfpu:wback:lcb:hetero:ht=6:dyncpuct \\
    --katahex-bin /path/to/katahex-opencl \\
    --katahex-model /path/to/hex3_mm19x_b28.bin.gz \\
    --katahex-cfg /path/to/gtp_example.cfg \\
    --kh-threads 16 --ms 200 --games 64 --csv match_champ_vs_katahex.csv
"""
import argparse
import csv
import json
import os
import shlex
import subprocess
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import verify_hex_games as V


class GtpEngine:
    def __init__(self, cmd, name: str):
        self.name = name
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )

    def send(self, line: str) -> str:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()
        out_lines = []
        while True:
            raw = self.proc.stdout.readline()
            if raw == "":
                raise RuntimeError(f"GTP EOF from {self.name} while waiting for reply to '{line}'")
            s = raw.rstrip("\r\n")
            if s == "":
                if out_lines:
                    break
                continue
            out_lines.append(s)
        head = out_lines[0]
        if head.startswith("?"):
            raise RuntimeError(f"GTP error from {self.name} on '{line}': {head}")
        body_first = head[1:].strip()
        rest = "\n".join(out_lines[1:])
        return (body_first + ("\n" + rest if rest else "")).strip()

    def try_stats(self):
        try:
            resp = self.send("stats")
        except RuntimeError:
            return 0, 0
        ev = wm = 0
        for kv in resp.split():
            if kv.startswith("evals="):
                ev = int(kv.split("=", 1)[1])
            elif kv.startswith("warm="):
                wm = int(kv.split("=", 1)[1])
        return ev, wm

    def close(self):
        try:
            self.send("quit")
        except Exception:
            pass
        try:
            self.proc.terminate()
            self.proc.wait(timeout=3)
        except Exception:
            try:
                self.proc.kill()
                self.proc.wait(timeout=3)
            except Exception:
                pass
        for pipe in (self.proc.stdin, self.proc.stdout):
            if pipe is not None:
                try:
                    pipe.close()
                except Exception:
                    pass


def build_hexode_cmd(binary: str, engine_spec: str, ms: float, extra: str, cpus: str):
    cmd = []
    if cpus:
        cmd.extend(["taskset", "-c", cpus])
    cmd.extend([binary, "--engine", engine_spec, "--ms", str(ms)])
    if cpus:
        cmd.extend(["--cpus", cpus])
    if extra:
        cmd.extend(shlex.split(extra))
    return cmd


def build_katahex_cmd(kh_bin: str, kh_model: str, kh_cfg: str, kh_ms: float, kh_threads: int, cpus: str):
    ov = (
        f"numSearchThreads={kh_threads},"
        "ponderingEnabled=false,lagBuffer=0,logToStderr=false,"
        "logAllGTPCommunication=false,logSearchInfo=false,"
        "allowResignation=false,resignThreshold=-0.99999,"
        "searchFactorWhenWinning=1.0,searchFactorAfterOnePass=1.0,searchFactorAfterTwoPass=1.0,"
        "chosenMoveTemperatureEarly=0.0,chosenMoveTemperature=0.0,"
        f"maxTime={kh_ms / 1000.0:.4f},maxVisits=100000"
    )
    cmd = []
    if cpus:
        cmd.extend(["taskset", "-c", cpus])
    cmd.extend([kh_bin, "gtp", "-model", kh_model, "-config", kh_cfg, "-override-config", ov])
    return cmd


def run_match(args):
    with open(args.book) as fh:
        opens = json.load(fh)
    if args.games <= 0 or (args.games % 2) != 0 or args.games > 2 * len(opens):
        raise ValueError(f"--games must be positive, even, and <= {2 * len(opens)}, got {args.games}")
    n_pairs = args.games // 2
    opens = opens[:n_pairs]
    n_games = 2 * n_pairs

    csv_dir = os.path.dirname(os.path.abspath(args.csv))
    if csv_dir:
        os.makedirs(csv_dir, exist_ok=True)

    a_cmd = build_hexode_cmd(args.a_bin, args.a_engine, args.ms, args.a_extra, args.cpus)
    b_is_kh = bool(args.katahex_bin)
    if b_is_kh:
        if not args.katahex_model or not args.katahex_cfg:
            raise ValueError("--katahex-model and --katahex-cfg are required with --katahex-bin")
        b_ms = args.b_ms if args.b_ms > 0 else args.ms
        b_cmd = build_katahex_cmd(args.katahex_bin, args.katahex_model, args.katahex_cfg,
                                  b_ms, args.kh_threads, args.cpus)
        b_name = f"KataHex({args.kh_threads}T)"
    else:
        if not args.b_engine:
            raise ValueError("Provide either --b-engine or --katahex-bin")
        b_ms = args.b_ms if args.b_ms > 0 else args.ms
        b_cmd = build_hexode_cmd(args.b_bin, args.b_engine, b_ms, args.b_extra, args.cpus)
        b_name = "Engine-B"

    ea = eb = None
    t0_all = time.perf_counter()
    recs = []
    try:
        ea = GtpEngine(a_cmd, "Engine-A")
        eb = GtpEngine(b_cmd, b_name)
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
                        raise RuntimeError(f"Engine-A illegal move {tok}")
                    board[sq] = turn
                    moves.append(tok)
                    eb.send(f"play {col} {tok}")
                else:
                    t0 = time.perf_counter()
                    tok = eb.send(f"genmove {col}").lower()
                    bms += (time.perf_counter() - t0) * 1000.0
                    bmv += 1
                    if not b_is_kh:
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
                        raise RuntimeError(f"Engine-B illegal move {tok}")
                    board[sq] = turn
                    moves.append(tok)
                    ea.send(f"play {col} {tok}")
                ply += 1
                if V.bfs_win(board, turn):
                    winner = turn
                turn = 3 - turn

            win_a = int(winner == a_side)
            rec = {
                "game": gi,
                "open_b": g1,
                "open_w": g2,
                "a_is_black": int(a_side == 1),
                "winner_is_a": win_a,
                "plies": ply,
                "term": term,
                "a_ms": ams,
                "b_ms": bms,
                "a_mv": amv,
                "b_mv": bmv,
                "a_evals": aev,
                "a_warm": awm,
            }
            if not b_is_kh:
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
                    f"  [{done:2d}/{n_games}] A={aw_so:2d}/{done:2d} ({100.0 * aw_so / done:5.1f}%, "
                    f"B={ab_so}/{done // 2} W={awh_so}/{done // 2}) | clk A={t_ams:.1f}ms B={t_bms:.1f}ms | "
                    f"A_NPS={t_anps:,.0f} | wall={time.perf_counter() - t0_all:.1f}s",
                    flush=True,
                )
    finally:
        if ea is not None:
            ea.close()
        if eb is not None:
            eb.close()

    with open(args.csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(recs[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(recs)

    ok = V.audit_csv(args.csv)
    if not ok:
        raise RuntimeError(f"Post-match audit FAILED for {args.csv}")


def main():
    ap = argparse.ArgumentParser(description="Fair 50/50 Equal-Clock Hex 11x11 GTP Match Runner")
    ap.add_argument("--a-bin", default="./hexode_gpu", help="Path to Engine-A binary")
    ap.add_argument("--a-engine", required=True, help="Engine-A --engine SPEC")
    ap.add_argument("--a-extra", default="", help="Extra CLI args for Engine-A")
    ap.add_argument("--b-bin", default="./hexode_gpu", help="Path to Engine-B binary (when not KataHex)")
    ap.add_argument("--b-engine", default="", help="Engine-B --engine SPEC (when not KataHex)")
    ap.add_argument("--b-extra", default="", help="Extra CLI args for Engine-B")
    ap.add_argument("--katahex-bin", default="", help="Optional path to KataHex binary")
    ap.add_argument("--katahex-model", default="", help="Path to KataHex .bin.gz weights")
    ap.add_argument("--katahex-cfg", default="", help="Path to KataHex gtp_example.cfg")
    ap.add_argument("--kh-threads", type=int, default=16, help="KataHex numSearchThreads")
    ap.add_argument("--ms", type=float, default=200.0, help="Wall-clock ms/move for Engine-A (and default for B)")
    ap.add_argument("--b-ms", type=float, default=0.0, help="Override ms/move for Engine-B (default: --ms)")
    ap.add_argument("--games", type=int, default=64, help="Total games (even, <= 64 for 32-opening fair50 book)")
    ap.add_argument("--cpus", default="", help="Optional CPU affinity mask (e.g. 0-15)")
    ap.add_argument("--book", default="data/fair50_openings.json", help="Path to fair50 openings JSON")
    ap.add_argument("--csv", required=True, help="Output CSV path")
    run_match(ap.parse_args())


if __name__ == "__main__":
    main()
