#!/usr/bin/env python3
"""Builds the two Colab notebooks from the tested scripts, so the notebooks never drift from them.
Run from engine/:  python3 tools/make_notebooks.py
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
DRIVE = "/content/drive/MyDrive/rustwasm_nnue"


REPO_NB = "https://colab.research.google.com/github/Txxhnd/firefox-chess-engine/blob/main/engine/tools/"


def badge(name):
    """'Open in Colab' link, as Colab adds when saving a notebook to GitHub."""
    return md(f'<a href="{REPO_NB}{name}" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>')


def notebook(cells, gpu=False):
    meta = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}}
    if gpu:
        meta["accelerator"] = "GPU"
    return {"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 5}


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}


def writefile(name, text):
    return code(f"%%writefile {name}\n{text}")


MOUNT = code(f"""from google.colab import drive
drive.mount('/content/drive')
import os
OUT = "{DRIVE}"
os.makedirs(OUT + "/chunks", exist_ok=True)
os.makedirs(OUT + "/nets", exist_ok=True)
print("Drive folder:", OUT)""")

STOCKFISH = code("""# Official Stockfish 19 Linux build (the "universal" binary picks AVX2/AVX-512/etc. itself)
!pip -q install chess
import json, os, tarfile, urllib.request
rel = json.load(urllib.request.urlopen("https://api.github.com/repos/official-stockfish/Stockfish/releases/tags/sf_19"))
asset = next(a for a in rel["assets"] if a["name"] == "stockfish-linux-x86-64-universal.tar.gz")
urllib.request.urlretrieve(asset["browser_download_url"], "sf.tar.gz")
tarfile.open("sf.tar.gz").extractall("sf")
# the engine is by far the largest file in the archive (sources/docs are small)
SF = max((os.path.join(r, f) for r, _, fs in os.walk("sf") for f in fs), key=os.path.getsize)
os.chmod(SF, 0o755)
print(asset["name"], "->", SF)
!echo -e "uci\\nquit" | {SF} | grep 'id name'""")


def label_nb():
    src = open(os.path.join(HERE, "colab_label.py")).read()
    openings = open(os.path.join(DATA, "openings.txt")).read()
    return notebook([
        md(f"""# 1) Label training positions with Stockfish 19 (CPU runtime)

**Runtime -> Change runtime type -> CPU**, and turn on **High-RAM** if offered (more cores = faster). No GPU needed.

Chunks of 20,000 labelled positions are written to Google Drive (`{DRIVE}/chunks`). The run is **resumable**:
if Colab disconnects, just run all cells again and finished chunks are skipped. 100 chunks = 2,000,000 positions.
The last cell prints the speed and an estimate of the time left."""),
        code("!nproc\n!lscpu | grep -E 'Model name|^CPU\\(s\\)'"),
        MOUNT,
        STOCKFISH,
        writefile("colab_label.py", src),
        writefile("openings.txt", openings),
        md("Set `CHUNKS` (20,000 positions each). Use a different `SEED_BASE` for a second, independent batch."),
        code("CHUNKS = 100\nSEED_BASE = 1000\n!python colab_label.py playouts --stockfish {SF} --openings openings.txt --out {OUT}/chunks --chunks {CHUNKS} --seed-base {SEED_BASE}"),
        code("!ls {OUT}/chunks | wc -l && du -sh {OUT}/chunks"),
    ])


def train_nb():
    src = open(os.path.join(HERE, "train_nnue_torch.py")).read()
    return notebook([
        md(f"""# 2) Train NNUE candidates on a GPU (GPU runtime)

**Runtime -> Change runtime type -> GPU** (T4 is enough; L4/A100 is faster).

Uses every labelled chunk in `{DRIVE}/chunks`, plus the 553k positions behind the current v8 net
(`train_v8_d10.txt.gz`, downloaded from the GitHub repo into `{DRIVE}/` on first run).
Trains one net per hidden size and saves them to `{DRIVE}/nets/`. Download those `.bin` files and test them
locally with `selfplay` before installing one (see the README)."""),
        code("!nvidia-smi --query-gpu=name,memory.total --format=csv"),
        MOUNT,
        writefile("train_nnue_torch.py", src),
        code("""import glob, os, urllib.request
V8 = OUT + "/train_v8_d10.txt.gz"   # the 553k positions behind the current v8 net
if not os.path.exists(V8):
    urllib.request.urlretrieve("https://github.com/Txxhnd/firefox-chess-engine/raw/main/engine/data/train_v8_d10.txt.gz", V8)
DATA = sorted(glob.glob(OUT + "/chunks/*.txt.gz")) + [V8]
print(len(DATA), "data files")
HIDDEN = [64, 128, 256]   # one net per width; wider = more accurate eval but slower search
EPOCHS = 40"""),
        code("""for h in HIDDEN:
    !python train_nnue_torch.py --data {" ".join(DATA)} --hidden {h} --epochs {EPOCHS} --cache /content/features.npz --out {OUT}/nets/nnue_h{h}.bin"""),
        code("!ls -l {OUT}/nets"),
    ], gpu=True)


def match_nb():
    return notebook([
        md(f"""# 3) Test candidate nets with self-play matches (CPU runtime)

**Runtime -> Change runtime type -> CPU** with **High-RAM** (more cores = faster matches).

Clones the engine from GitHub, builds it, and plays every net in `{DRIVE}/nets` (or the ones you list) against
the engine's embedded net: 200 openings x both colours, 60,000 nodes per move. Nets of another hidden width get
their own engine build automatically. Results are printed and appended to `{DRIVE}/match_results.txt`.

A candidate is worth installing only if its 95% interval is above zero. Speed is not measured here: a wider
net searches fewer nodes per second, so confirm the final pick on the target machine with `bench`."""),
        code("!nproc\n!lscpu | grep -E 'Model name|^CPU\\(s\\)'"),
        MOUNT,
        code("""# Rust toolchain (about 1 minute on a fresh runtime)
!curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal > /dev/null
os.environ["PATH"] = "/root/.cargo/bin:" + os.environ["PATH"]
!cargo --version"""),
        code("""# Latest engine from GitHub, built once
!rm -rf firefox-chess-engine && git clone -q --depth 1 https://github.com/Txxhnd/firefox-chess-engine
!cd firefox-chess-engine/engine && cargo build --quiet --release --bins && git log --oneline -1"""),
        md("Pick the nets to test. `PAIRS = 200` gives 400 games per net; lower it for a quick look."),
        code("""import glob
NETS = sorted(glob.glob(OUT + "/nets/*.bin"))   # or e.g. [OUT + "/nets/nnue_h256.bin"]
PAIRS, NODES = 200, 60000
print("\\n".join(NETS))"""),
        code("""!python3 firefox-chess-engine/engine/tools/run_matches.py --engine firefox-chess-engine/engine {" ".join(NETS)} --pairs {PAIRS} --nodes {NODES} --results {OUT}/match_results.txt"""),
        code("!cat {OUT}/match_results.txt"),
    ])


def sprt_nb():
    return notebook([
        md(f"""# 4) SPRT test: is a change an improvement? (CPU runtime)

**Runtime -> Change runtime type -> CPU** with **High-RAM** (all cores play games in parallel).

Plays the engine at `DEV` (the candidate) against `BASE` (the baseline) with
[fastchess](https://github.com/Disservin/fastchess) until the result is statistically clear:

- **H1 accepted**: `DEV` is at least `ELO1` Elo better. Keep the change.
- **H0 accepted**: `DEV` is not better than `ELO0`. Drop it.

Both sides play with a fixed node budget per move, on openings from Stockfish's CC0 `8moves_v3` book.
The log and all games are copied to `{DRIVE}/sprt/`. The same test runs locally with `engine/tools/sprt.sh`."""),
        code("!nproc\n!lscpu | grep -E 'Model name|^CPU\\(s\\)'"),
        MOUNT,
        code("""# Rust toolchain (about 1 minute on a fresh runtime)
!curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal > /dev/null
os.environ["PATH"] = "/root/.cargo/bin:" + os.environ["PATH"]
!cargo --version"""),
        code("""# fastchess (Linux build of the release used locally)
import glob, tarfile, urllib.request
urllib.request.urlretrieve("https://github.com/Disservin/fastchess/releases/download/v1.8.3-alpha/fastchess-linux-x86-64.tar", "fc.tar")
tarfile.open("fc.tar").extractall("fc")
FASTCHESS = os.path.abspath(next(p for p in glob.glob("fc/**/fastchess", recursive=True) if os.path.isfile(p)))
os.chmod(FASTCHESS, 0o755)
!{FASTCHESS} --version"""),
        md("Choose what to test. `DEV` and `BASE` can be a branch, tag or commit (e.g. `main`, `main~1`, `a1b2c3d`)."),
        code("""DEV = "main"       # candidate
BASE = "main~1"    # baseline
NODES, ELO0, ELO1 = 60000, 0, 10
!rm -rf firefox-chess-engine && git clone -q https://github.com/Txxhnd/firefox-chess-engine
!cd firefox-chess-engine && git checkout -q {DEV} && echo DEV: $(git log --oneline -1) && echo BASE: $(git log --oneline -1 {BASE})"""),
        code("""!cd firefox-chess-engine && FASTCHESS={FASTCHESS} SPRT_DIR=/content/sprt engine/tools/sprt.sh {BASE} {NODES} {ELO0} {ELO1} 2>&1 | grep --line-buffered -vE '^(Started|Finished) game|^Warning; Bestmove does not match'"""),
        code("!mkdir -p {OUT}/sprt && cp /content/sprt/sprt-*.log /content/sprt/sprt-*.pgn {OUT}/sprt/ && ls -l {OUT}/sprt"),
    ])


if __name__ == "__main__":
    for name, nb in [("colab_label.ipynb", label_nb()), ("colab_train.ipynb", train_nb()), ("colab_match.ipynb", match_nb()), ("colab_sprt.ipynb", sprt_nb())]:
        nb["cells"].insert(0, badge(name))
        path = os.path.join(HERE, name)
        json.dump(nb, open(path, "w"), indent=1)
        print("wrote", path)
