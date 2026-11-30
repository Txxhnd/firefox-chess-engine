#!/usr/bin/env python3
"""Stockfish post-game audit of sim_stockfish logs.
usage: analyze.py <stockfish> <games.log> [depth]  -> prints report, writes analysis.json next to the log
Per move: cp_loss = max(0, eval_before - eval_after), both from the mover's view, evals capped at +-1000.
"""
import json, re, subprocess, sys, os

CAP = 1000

def parse_log(path):
    games, g = [], None
    for line in open(path, encoding="utf-8"):
        if line.startswith("Game ") and "vs." in line:
            g = {"title": line.split(" [")[0].strip(), "moves": []}
            games.append(g)
        elif line.startswith("Start FEN:") and g:
            g["fen"] = line.split(":", 1)[1].strip()
        elif (m := re.match(r"\s+Move\s+(\d+) \(([WB])\): (\S+)\s+\[UCI: (\S+)\s*\] \| (\S+)", line)) and g:
            g["moves"].append({"side": m[2], "san": m[3], "uci": m[4], "by": "rust" if m[5].startswith("RustWasm") else "sf"})
        elif line.startswith("Result of Game") and g:
            g["result"] = line.split(":", 1)[1].strip()
    return [g for g in games if g.get("moves")]

class SF:
    def __init__(self, path):
        self.p = subprocess.Popen([path], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        for c in ["uci", "setoption name Threads value 3", "setoption name Hash value 256", "isready"]:
            self.send(c)
        self.until("readyok")

    def send(self, c):
        self.p.stdin.write(c + "\n"); self.p.stdin.flush()

    def until(self, tok):
        lines = []
        while True:
            l = self.p.stdout.readline()
            if not l:
                raise RuntimeError("stockfish exited")
            lines.append(l.strip())
            if l.startswith(tok):
                return lines

    def eval(self, fen, moves, depth):
        """(score from side-to-move view, capped; best move uci)."""
        self.send(f"position fen {fen}" + (" moves " + " ".join(moves) if moves else ""))
        self.send(f"go depth {depth}")
        out = self.until("bestmove")
        score = 0
        for l in out:
            if l.startswith("info") and " score " in l:
                t = l.split(" score ")[1].split()
                if t[0] == "cp":
                    score = int(t[1])
                elif t[0] == "mate":
                    n = int(t[1])
                    score = CAP if n > 0 else -CAP  # mate 0 = side to move is mated
        best = out[-1].split()[1] if len(out[-1].split()) > 1 else "(none)"
        return max(-CAP, min(CAP, score)), best

def classify(loss):
    return "blunder" if loss >= 300 else "mistake" if loss >= 100 else "inaccuracy" if loss >= 50 else None

def main():
    sf_path, log = sys.argv[1], sys.argv[2]
    depth = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    sf, games = SF(sf_path), parse_log(log)
    report = []
    for gi, g in enumerate(games, 1):
        ucis = [m["uci"] for m in g["moves"]]
        evals = [sf.eval(g["fen"], ucis[:i], depth) for i in range(len(ucis) + 1)]
        start_move = int(g["fen"].split()[-1])
        white_first = g["fen"].split()[1] == "w"
        for i, m in enumerate(g["moves"]):
            before, best = evals[i]
            after = -evals[i + 1][0]
            m["loss"] = max(0, before - after)
            m["best"] = best
            m["eval_white"] = evals[i + 1][0] * (1 if m["side"] == "B" else -1)  # after move, White's view
            ply = i + (0 if white_first else 1)
            m["label"] = f"{start_move + ply // 2}{'.' if m['side'] == 'W' else '...'} {m['san']}"
        g["stats"] = {}
        for who in ("rust", "sf"):
            ms = [m for m in g["moves"] if m["by"] == who]
            g["stats"][who] = {
                "moves": len(ms),
                "acpl": round(sum(m["loss"] for m in ms) / max(1, len(ms)), 1),
                "top_match": sum(m["uci"] == m["best"] for m in ms),
                **{k: sum(classify(m["loss"]) == k for m in ms) for k in ("inaccuracy", "mistake", "blunder")},
            }
        report.append(g)
        r, s = g["stats"]["rust"], g["stats"]["sf"]
        print(f"\n=== {g['title']}  ->  {g.get('result', '?')}")
        print(f"  RustWasm : ACPL {r['acpl']:6.1f} | SF-top {r['top_match']}/{r['moves']} | inacc {r['inaccuracy']} mist {r['mistake']} blund {r['blunder']}")
        print(f"  Stockfish: ACPL {s['acpl']:6.1f} | SF-top {s['top_match']}/{s['moves']} | inacc {s['inaccuracy']} mist {s['mistake']} blund {s['blunder']}")
        for m in sorted((m for m in g["moves"] if m["by"] == "rust" and m["loss"] >= 100), key=lambda m: -m["loss"])[:5]:
            print(f"    {classify(m['loss']):8} {m['label']:<14} -{m['loss']:>4}cp  (SF best {m['best']}, eval after {m['eval_white'] / 100:+.2f})")
        sys.stdout.flush()
    out = os.path.join(os.path.dirname(os.path.abspath(log)), "analysis.json")
    json.dump(report, open(out, "w"), indent=1)
    print(f"\nwrote {out}")

if __name__ == "__main__":
    main()
