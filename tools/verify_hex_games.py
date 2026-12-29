#!/usr/bin/env python3
"""Independent Hex 11x11 GTP CSV Game Verifier.

Replays every game from scratch using independent BFS connectivity (Black = Top-Bottom,
White = Left-Right) AND independent exact disjoint-carrier 2-bridge Virtual Connection
(VC) verification for `pass_vc` terminations. Reports:
  - 0 illegal moves, 0 premature stops, 0 winner mismatches, 0 ply/pair/VC mismatches
  - Head-to-head win rate (W/N, Black/White split, Wilson 95% CI, exact two-sided McNemar p)
  - Relative Delta-Elo and actual measured ms/move & NPS for both engines
"""
import csv
import math
import sys

R = C = 11
N = R * C
NB = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, 1), (1, -1)]
CYC_DR = (-1, -1, 0, +1, +1, 0)
CYC_DC = (0, +1, +1, 0, -1, -1)
BR_DR = (-2, -1, +1, +2, +1, -1)
BR_DC = (+1, +2, +1, -1, -2, -1)


def parse_sq(tok: str) -> int:
    t = tok.strip().lower()
    if len(t) < 2 or not ("a" <= t[0] <= "k") or not t[1:].isdigit():
        raise ValueError(f"bad coord {tok!r}")
    c = ord(t[0]) - ord("a")
    r = int(t[1:]) - 1
    if not (0 <= r < R and 0 <= c < C):
        raise ValueError(f"bad coord {tok!r}")
    return r * C + c


def bfs_win(board, who: int) -> bool:
    lr = (who == 2)
    seen = [False] * N
    st = []
    for k in range(R):
        sq = (k * C) if lr else k
        if board[sq] == who:
            seen[sq] = True
            st.append(sq)
    while st:
        u = st.pop()
        r, c = divmod(u, C)
        if (lr and c == C - 1) or ((not lr) and r == R - 1):
            return True
        for dr, dc in NB:
            nr, nc = r + dr, c + dc
            if 0 <= nr < R and 0 <= nc < C:
                v = nr * C + nc
                if not seen[v] and board[v] == who:
                    seen[v] = True
                    st.append(v)
    return False


def vc_win(board, who: int) -> bool:
    """Independent exact disjoint-carrier 2-bridge VC proof (Top-Bottom normalized)."""
    tb = [0] * N
    for r in range(R):
        for c in range(C):
            v = board[r * C + c] if who == 1 else board[c * C + r]
            tb[r * C + c] = 1 if v == who else (2 if v != 0 else 0)
    buf = list(tb)

    def dfs(r: int, c: int) -> bool:
        if r == R - 1:
            return True
        sq = r * C + c
        buf[sq] = 3
        if r == R - 2:
            if buf[(R - 1) * C + c] == 1:
                return True
            if c > 0 and buf[(R - 1) * C + c - 1] == 1:
                return True
            if c > 0 and buf[(R - 1) * C + c] == 0 and buf[(R - 1) * C + c - 1] == 0:
                return True
        for d in range(6):
            nr, nc = r + CYC_DR[d], c + CYC_DC[d]
            if 0 <= nr < R and 0 <= nc < C and buf[nr * C + nc] == 1:
                if dfs(nr, nc):
                    return True
        for d in range(6):
            br, bc = r + BR_DR[d], c + BR_DC[d]
            if 0 <= br < R and 0 <= bc < C and buf[br * C + bc] == 1:
                d1 = (d + 1) % 6
                e1 = (r + CYC_DR[d]) * C + (c + CYC_DC[d])
                e2 = (r + CYC_DR[d1]) * C + (c + CYC_DC[d1])
                if buf[e1] == 0 and buf[e2] == 0:
                    buf[e1] = buf[e2] = 2
                    if dfs(br, bc):
                        return True
                    buf[e1] = buf[e2] = 0
        return False

    for c in range(C):
        if tb[c] == 1:
            buf = list(tb)
            if dfs(0, c):
                return True
    for c in range(C - 1):
        if tb[C + c] == 1 and tb[c] == 0 and tb[c + 1] == 0:
            buf = list(tb)
            buf[c] = buf[c + 1] = 2
            if dfs(1, c):
                return True
    return False


def wilson(k: int, n: int, z: float = 1.959963984540054):
    p = k / n
    den = 1.0 + z * z / n
    ctr = (p + z * z / (2.0 * n)) / den
    hw = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / den
    return p, max(0.0, ctr - hw), min(1.0, ctr + hw)


def elo(p: float) -> float:
    p = min(max(p, 1e-4), 1.0 - 1e-4)
    return 400.0 * math.log10(p / (1.0 - p))


def mcnemar_exact(a: int, b: int) -> float:
    tot = a + b
    if tot == 0:
        return 1.0
    k = min(a, b)
    return min(1.0, 2.0 * sum(math.comb(tot, i) for i in range(k + 1)) * (0.5 ** tot))


def audit_csv(path: str) -> bool:
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    n = len(rows)
    if n <= 0 or (n % 2) != 0:
        raise ValueError(f"expected even non-empty games, got {n}")
    illegal = premature = winner_mm = ply_mm = pair_mm = vc_mm = bad_term = 0
    n_conn = n_pass = n_resign = 0
    aw = ab = awb = a_w = aww = blk_w = 0
    ams = bms = amv = bmv = aev = awm = bev = 0.0
    has_bev = False
    by_idx = {}
    for row in rows:
        gi = int(row["game"])
        if gi in by_idx:
            pair_mm += 1
        ob = parse_sq(row["open_b"])
        ow = parse_sq(row["open_w"])
        a_is_b = int(row["a_is_black"])
        win_a = int(row["winner_is_a"])
        plies = int(row["plies"])
        term = row["term"].strip()
        mvs = [parse_sq(t) for t in row["moves"].strip().split()]
        if len(mvs) < 2 or mvs[0] != ob or mvs[1] != ow:
            raise ValueError(f"game {gi}: opening mismatch in {path}")
        board = [0] * N
        turn = 1
        win = 0
        for sq in mvs:
            if win != 0:
                premature += 1
                break
            if board[sq] != 0:
                illegal += 1
                break
            board[sq] = turn
            if bfs_win(board, turn):
                win = turn
            turn = 3 - turn
        if len(mvs) != plies:
            ply_mm += 1
        if term == "connection":
            n_conn += 1
            if win == 0:
                premature += 1
            exp_win_a = int((win == 1) == bool(a_is_b))
            if exp_win_a != win_a:
                winner_mm += 1
            blk_w += int(win == 1)
        elif term == "pass_vc":
            n_pass += 1
            if win != 0:
                premature += 1
            v_opp = vc_win(board, 3 - turn)
            v_cur = vc_win(board, turn)
            if v_opp and not v_cur:
                vc_w = 3 - turn
            elif v_cur and not v_opp:
                vc_w = turn
            else:
                vc_mm += 1
                vc_w = 3 - turn
            exp_win_a = int((vc_w == 1) == bool(a_is_b))
            if exp_win_a != win_a:
                winner_mm += 1
            blk_w += int(vc_w == 1)
        elif term == "resign":
            n_resign += 1
            if win != 0:
                premature += 1
            vc_w = 3 - turn
            exp_win_a = int((vc_w == 1) == bool(a_is_b))
            if exp_win_a != win_a:
                winner_mm += 1
            blk_w += int(vc_w == 1)
        else:
            bad_term += 1
        aw += win_a
        if a_is_b:
            ab += 1
            awb += win_a
        else:
            a_w += 1
            aww += win_a
        ams += float(row["a_ms"])
        bms += float(row["b_ms"])
        amv += float(row["a_mv"])
        bmv += float(row["b_mv"])
        aev += float(row.get("a_evals", 0.0))
        awm += float(row.get("a_warm", 0.0))
        if "b_evals" in row and row["b_evals"] != "":
            has_bev = True
            bev += float(row["b_evals"])
        by_idx[gi] = (ob, ow, a_is_b, win_a)

    sw_a = sw_b = spl = 0
    for g in range(0, n, 2):
        if g not in by_idx or (g + 1) not in by_idx:
            pair_mm += 1
            continue
        r0, r1 = by_idx[g], by_idx[g + 1]
        if (r0[0], r0[1]) != (r1[0], r1[1]) or r0[2] + r1[2] != 1:
            pair_mm += 1
        s = r0[3] + r1[3]
        if s == 2:
            sw_a += 1
        elif s == 0:
            sw_b += 1
        else:
            spl += 1

    p, lo, hi = wilson(aw, n)
    pm = mcnemar_exact(sw_a, sw_b)
    ok = (illegal + premature + winner_mm + ply_mm + pair_mm + vc_mm + bad_term) == 0
    b_nps_str = f" | B={bev / max(1e-9, bms / 1000.0):.0f} NPS" if has_bev else ""
    print(f"=== HEX GAME AUDIT: {path} (N={n}, conn={n_conn} pass_vc={n_pass} resign={n_resign}) ===")
    print(f"  Integrity: illegal={illegal} premature={premature} winner_mm={winner_mm} "
          f"ply_mm={ply_mm} pair_mm={pair_mm} vc_mm={vc_mm} -> {'PASS' if ok else 'FAIL'}")
    print(f"  Score    : A={aw}/{n} = {100.0 * p:.1f}%  Wilson 95% CI [{100.0 * lo:.1f}%, {100.0 * hi:.1f}%]  "
          f"dElo={elo(p):+.0f} [{elo(lo):+.0f}, {elo(hi):+.0f}]  McNemar p={pm:.4g}")
    print(f"  Colors   : A-Black {awb}/{ab}, A-White {aww}/{a_w} | Black {100.0 * blk_w / n:.1f}% | "
          f"sweeps A={sw_a} B={sw_b} split={spl}")
    print(f"  Clock/NPS: A={ams / max(1.0, amv):.2f} ms/mv, B={bms / max(1.0, bmv):.2f} ms/mv | "
          f"A={aev / max(1e-9, ams / 1000.0):.0f} NPS (warm {100.0 * awm / max(1.0, aev):.1f}%, "
          f"{aev / max(1.0, amv):.1f} ev/mv){b_nps_str}")
    return ok


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print("Usage: python3 tools/verify_hex_games.py <match1.csv> [match2.csv ...]")
        print("Independently replays Hex 11x11 match CSVs (BFS connectivity + 2-bridge VC proof check).")
        return 0 if (len(sys.argv) >= 2 and sys.argv[1] in ("-h", "--help")) else 2
    ok = True
    for p in sys.argv[1:]:
        ok = audit_csv(p) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
