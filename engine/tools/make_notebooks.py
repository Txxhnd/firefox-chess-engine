#!/usr/bin/env python3
"""Builds the two Colab notebooks from the tested scripts, so the notebooks never drift from them.
Run from engine/:  python3 tools/make_notebooks.py
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
DRIVE = "/content/drive/MyDrive/rustwasm_nnue"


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


if __name__ == "__main__":
    for name, nb in [("colab_label.ipynb", label_nb()), ("colab_train.ipynb", train_nb())]:
        path = os.path.join(HERE, name)
        json.dump(nb, open(path, "w"), indent=1)
        print("wrote", path)
