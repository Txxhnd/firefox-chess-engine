#!/usr/bin/env python3
"""Resumable Stockfish labeller for NNUE training data (runs on Colab or locally).

Writes "FEN|white_cp" lines (the format train_nnue_torch.py and evalfit read). Filter:
side to move not in check, Stockfish's best move not a capture/promotion, mate scores dropped,
cp from White's view clamped to +-1200.

Work is split into numbered chunks written as <out_dir>/<name>_<id>.txt.gz (atomically, via a temp
file). A restarted run skips chunks that already exist, so a dropped Colab session loses at most
one chunk per worker.

  playouts: python colab_label.py playouts --stockfish SF --openings openings.txt --out OUT --chunks 100 [--chunk-size 20000]
  fens:     python colab_label.py fens     --stockfish SF --fens wcc_fens.txt     --out OUT [--chunk-size 20000]
"""
import argparse, gzip, os, random, subprocess, sys, time
from multiprocessing import Pool

import chess

CLAMP = 1200


class Stockfish:
    def __init__(self, path, hash_mb=16):
        self.p = subprocess.Popen([path], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.send("uci"); self.until("uciok")
        self.send("setoption name Threads value 1"); self.send(f"setoption name Hash value {hash_mb}")
        self.send("isready"); self.until("readyok")

    def send(self, c):
        self.p.stdin.write(c + "\n"); self.p.stdin.flush()

    def until(self, tok):
        out = []
        while True:
            l = self.p.stdout.readline()
            if not l:
                raise RuntimeError("stockfish exited")
            out.append(l.strip())
            if l.startswith(tok):
                return out

    def search(self, fen, depth):
        """(cp from side to move or None for mate/no score, best move uci or None)."""
        self.send(f"position fen {fen}"); self.send(f"go depth {depth}")
        out = self.until("bestmove")
        info = [l for l in out if l.startswith("info") and " score " in l]
        cp = None
        if info:
            kind, val = info[-1].split(" score ")[1].split()[:2]
            cp = int(val) if kind == "cp" else None
        bm = out[-1].split()[1] if len(out[-1].split()) > 1 else "(none)"
        return cp, (None if bm == "(none)" else bm)

    def close(self):
        try:
            self.send("quit"); self.p.wait(timeout=5)
        except Exception:
            self.p.kill()


def quiet_label(board, cp, bm):
    """The training line for this position, or None if it is not a quiet, scored position."""
    if cp is None or bm is None or board.is_check():
        return None
    mv = chess.Move.from_uci(bm)
    if board.is_capture(mv) or mv.promotion:
        return None
    w = cp if board.turn == chess.WHITE else -cp
    return f"{board.fen()}|{max(-CLAMP, min(CLAMP, w))}"


def playout_chunk(job):
    """Stockfish-guided playouts from random openings until `size` quiet positions are labelled."""
    sf_path, openings, size, depth, seed = job
    rng, sf, out = random.Random(seed), Stockfish(sf_path), []
    try:
        while len(out) < size:
            b = chess.Board(rng.choice(openings))
            for _ in range(rng.randint(0, 2)):  # small deviation from the opening
                legal = list(b.legal_moves)
                if not legal:
                    break
                b.push(rng.choice(legal))
            for _ in range(90):
                legal = list(b.legal_moves)
                if not legal or len(b.piece_map()) < 5:
                    break
                cp, bm = sf.search(b.fen(), depth)
                if cp is None:  # mate found: the game is decided
                    break
                line = quiet_label(b, cp, bm)
                if line:
                    out.append(line)
                    if len(out) >= size:
                        break
                if abs(cp) >= 1050 and rng.random() < 0.75:  # don't over-sample lost positions
                    break
                mv = rng.choice(legal) if rng.random() < 0.08 or bm is None else chess.Move.from_uci(bm)
                b.push(mv)
    finally:
        sf.close()
    return out


def fens_chunk(job):
    sf_path, fens, depth = job
    sf, out = Stockfish(sf_path), []
    try:
        for fen in fens:
            b = chess.Board(fen)
            if b.is_check():
                continue
            line = quiet_label(b, *sf.search(fen, depth))
            if line:
                out.append(line)
    finally:
        sf.close()
    return out


def write_chunk(path, lines):
    tmp = path + ".tmp"
    with gzip.open(tmp, "wt") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(tmp, path)  # atomic: a chunk file either exists complete or not at all


def run(jobs, worker, workers):
    """jobs: list of (chunk_path, job_args). Runs missing chunks in parallel, writing each as it finishes."""
    todo = [(p, j) for p, j in jobs if not os.path.exists(p)]
    print(f"{len(jobs) - len(todo)} chunks already done, {len(todo)} to go, {workers} workers", flush=True)
    t0, done_pos = time.time(), 0
    with Pool(workers) as pool:
        for i, (path, lines) in enumerate(pool.imap_unordered(_call, [(worker, p, j) for p, j in todo]), 1):
            write_chunk(path, lines)
            done_pos += len(lines)
            rate = done_pos / max(1e-9, time.time() - t0)
            left = (len(todo) - i) * (done_pos / i) / max(rate, 1e-9)
            print(f"chunk {i}/{len(todo)} -> {os.path.basename(path)} ({len(lines)} pos) | {rate:.0f} pos/s | ~{left / 60:.0f} min left", flush=True)


def _call(a):
    worker, path, job = a
    return path, worker(job)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["playouts", "fens"])
    ap.add_argument("--stockfish", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--openings")
    ap.add_argument("--fens")
    ap.add_argument("--chunks", type=int, default=100, help="playouts: number of chunks")
    ap.add_argument("--chunk-size", type=int, default=20000)
    ap.add_argument("--depth", type=int, default=10)
    ap.add_argument("--seed-base", type=int, default=1000, help="playouts: chunk i uses seed seed_base+i")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.mode == "playouts":
        openings = [l.split("|")[0].strip() for l in open(a.openings) if l.strip()]
        jobs = [(os.path.join(a.out, f"playouts_d{a.depth}_s{a.seed_base + i:06d}.txt.gz"),
                 (a.stockfish, openings, a.chunk_size, a.depth, a.seed_base + i)) for i in range(a.chunks)]
        run(jobs, playout_chunk, a.workers)
    else:
        fens = [l.split("|")[0].strip() for l in open(a.fens) if l.strip()]
        stem = os.path.splitext(os.path.basename(a.fens))[0]
        jobs = [(os.path.join(a.out, f"{stem}_d{a.depth}_{i // a.chunk_size:05d}.txt.gz"),
                 (a.stockfish, fens[i:i + a.chunk_size], a.depth)) for i in range(0, len(fens), a.chunk_size)]
        run(jobs, fens_chunk, a.workers)


if __name__ == "__main__":
    sys.exit(main())
