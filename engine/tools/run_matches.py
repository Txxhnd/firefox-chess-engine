#!/usr/bin/env python3
"""Play candidate nets against a baseline with `selfplay`, building an engine per hidden width as needed.

  python3 tools/run_matches.py --engine engine/ nets/nnue_h64.bin nets/nnue_h256.bin [--base -] [--pairs 200]

Run from anywhere; --engine is the repo's engine/ folder (already built: `cargo build --release --bins`).
A net with the embedded width (the v8 net's 64) is loaded in-process; any other width gets its own
engine build (tools/build_variant.sh) and plays over UCI. Results go to stdout and, with --results,
are appended to a file (e.g. on Google Drive).
"""
import argparse, os, subprocess, sys, time


def width(path):
    n = os.path.getsize(path)
    assert (n - 4) % 772 == 0, f"{path}: {n} bytes is not a 772*H+4 NNUE file"
    return (n - 4) // 772


def side_arg(net, engine, build_root):
    """selfplay's engine argument for a net: '-', the file itself, or 'uci:<variant uci binary>'."""
    if net == "-":
        return "-"
    embedded = width(os.path.join(engine, "src", "nnue_weights.bin"))
    if width(net) == embedded:
        return os.path.abspath(net)
    out = os.path.join(build_root, os.path.splitext(os.path.basename(net))[0])
    subprocess.run([os.path.join(engine, "tools", "build_variant.sh"), net, out], check=True, stdout=subprocess.DEVNULL)
    return "uci:" + os.path.join(out, "target", "release", "uci")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("nets", nargs="+", help="candidate .bin files")
    ap.add_argument("--engine", required=True, help="path to the repo's engine/ folder")
    ap.add_argument("--base", default="-", help="baseline net ('-' = the embedded net)")
    ap.add_argument("--pct", type=int, default=40, help="NNUE blend percent for both sides")
    ap.add_argument("--pairs", type=int, default=200)
    ap.add_argument("--nodes", type=int, default=60000)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--level", type=int, default=6)
    ap.add_argument("--build-root", default="variants")
    ap.add_argument("--results", help="append result lines to this file")
    a = ap.parse_args()
    eng = os.path.abspath(a.engine)
    selfplay = os.path.join(eng, "target", "release", "selfplay")
    assert os.path.exists(selfplay), "build first: cargo build --release --bins"
    base = side_arg(a.base, eng, a.build_root)
    for net in a.nets:
        cand = side_arg(net, eng, a.build_root)
        t0 = time.time()
        cmd = [selfplay, os.path.join(eng, "data", "openings.txt"), str(a.pairs), str(a.nodes), str(a.threads),
               base, str(a.pct), cand, str(a.pct), str(a.level)]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        last = ""
        for line in p.stdout:  # progress every 20 games, then the result line
            print(f"  [{os.path.basename(net)}] {line.rstrip()}", flush=True)
            last = line.strip()
        p.wait()
        result = f"{os.path.basename(net)} (H={width(net)}) vs {a.base if a.base != '-' else 'embedded'}: {last} | {time.time() - t0:.0f}s, {a.threads} threads"
        print(result, flush=True)
        if a.results:
            with open(a.results, "a") as f:
                f.write(time.strftime("%Y-%m-%d %H:%M ") + result + "\n")


if __name__ == "__main__":
    sys.exit(main())
