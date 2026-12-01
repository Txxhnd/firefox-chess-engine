# Running training and tests on Google Colab

All training runs on Colab (rule 5 in `ROADMAP.md`), and so do tests wherever possible. This guide covers each kind of run step by step.
The one exception is **pure speed measurement**. It has to run on the machine users actually use (this Mac: native and WebAssembly), because Colab CPUs differ from session to session.

| What you want to know | Notebook | Runtime | Section |
|---|---|---|---|
| Make training data | `colab_label.ipynb` | CPU, High-RAM | [1](#1-label-positions) |
| Train a network | `colab_train.ipynb` | GPU | [2](#2-train-networks) |
| Is the new net more accurate? | `colab_match.ipynb` + an extra cell | CPU, High-RAM | [3](#3-evalfit-accuracy-of-a-candidate-net) |
| Is the new net stronger? | `colab_match.ipynb` | CPU, High-RAM | [4](#4-network-match-selfplay) |
| Is a search change stronger? | `colab_sprt.ipynb` | CPU, High-RAM | [5](#5-sprt-for-search-changes) |
| Anything else (a level, a blend, two old versions) | `colab_match.ipynb` + an extra cell | CPU, High-RAM | [6](#6-custom-selfplay-levels-blends-old-versions) |
| Is it faster? | **not Colab**: `bench` on this Mac | — | — |

## 0. Before every run

1. **Push what you want to test.** The notebooks clone the GitHub repo, so they can't see uncommitted work. Commit the change on a branch and push it:
   ```bash
   git switch -c test/history-sign && git commit -am "Fix history penalty sign" && git push -u origin test/history-sign
   ```
   The branch name is what you type into `DEV` (SPRT) or `git checkout` (other notebooks). The match notebook clones `main` by default (see section 4).
2. **Open the notebook** with the "Open in Colab" badge at the top of the `.ipynb` on GitHub. Colab always opens the copy on GitHub, so push notebook changes first.
3. **Choose the runtime** with *Runtime → Change runtime type*, as listed in the table. Turn on **High-RAM** for CPU work: it also gives more cores, and more cores mean more games in parallel.
4. **Run all cells** with *Runtime → Run all*. The first cell prints the core count (`nproc`). Write it down, because results tables should say what hardware was used.
5. **Allow Google Drive** when asked. Everything worth keeping is written to `MyDrive/rustwasm_nnue/`:
   ```
   rustwasm_nnue/
   ├── chunks/              labelled positions (*.txt.gz, 20,000 each)
   ├── nets/                trained networks (nnue_h<width>.bin)
   ├── sprt/                SPRT logs and games
   ├── match_results.txt    selfplay results, appended
   └── train_v8_d10.txt.gz  v8 data, downloaded once
   ```
   Anything outside Drive (`/content/...`) is lost when the runtime stops.

**Keep sessions alive:** leave the browser tab open. Colab disconnects idle or very long sessions. Labelling resumes where it stopped. Training, matches and SPRT restart from the beginning, so start long runs when you can check on them.
**Cost:** a CPU High-RAM runtime uses about 0.26 compute units per hour. Stop it when finished with *Runtime → Disconnect and delete runtime*.

**Editing notebooks:** never edit the `.ipynb` files by hand. They are generated from the tested scripts. Change `make_notebooks.py` (or `colab_label.py` / `train_nnue_torch.py`), then run `python3 tools/make_notebooks.py` from `engine/` and commit both.

## 1. Label positions

`colab_label.ipynb`, CPU High-RAM.

1. Set `CHUNKS` (20,000 positions per chunk; 100 chunks = 2M positions, about 80 minutes on 8 cores).
2. Set **a `SEED_BASE` that has never been used before**. The same seed repeats the same playouts, which adds no new data. Record the seed in the test log.
3. Run all. If the session drops, run all again: finished chunks are skipped.
4. The last cell counts the chunks. Check that the number grew by `CHUNKS`.

For positions from real games (roadmap 2.2): run `pgn2fens.py` locally (it is quick), upload `fens.txt` to Drive, and change the label cell to
`!python colab_label.py fens --stockfish {SF} --fens {OUT}/fens.txt --out {OUT}/chunks`.
Keep the held-out file `pgn2fens.py` writes out of training. It is used by `evalfit`.

## 2. Train networks

`colab_train.ipynb`, GPU (a T4 is enough).

1. Set `HIDDEN` to the widths you want (one net per width) and `EPOCHS` (default 40).
2. Run all. It uses every chunk in `chunks/` plus the v8 data, and writes `nets/nnue_h<width>.bin`.
3. **Rename the net before the next run** (for example `nnue_h256_v10a.bin`), because the next run overwrites `nnue_h256.bin`.
4. Record the number of positions, widths, epochs and seeds in the test log.

## 3. Evalfit: accuracy of a candidate net

This is the fast first check for network changes (rule 2). Open `colab_match.ipynb`, run it **up to and including the build cell**, then add this cell:

```python
E = "firefox-chess-engine/engine"
CAND = OUT + "/nets/nnue_h256.bin"
for test in ["test_wcc_2021_2024_d12", "test_sf_match_games_d20", "test_random_openings_d12", "test_book_playouts_d12"]:
    print("==", test)
    !{E}/target/release/evalfit {E}/data/{test}.txt - {CAND}
```

`-` is the installed net. A candidate that is worse on the held-out sets doesn't need a match.

## 4. Network match (selfplay)

`colab_match.ipynb`, CPU High-RAM.

1. In the `NETS` cell, list the candidates (by default every `.bin` in `nets/`).
2. `PAIRS = 200` gives 400 games per net. Use fewer only for a quick look, never for a decision.
3. Run all. Nets of a different width get their own engine build automatically. Results are appended to `match_results.txt`.
4. Keep a net only if the **95% interval is above zero**. Then download it, check speed with `bench` on this Mac (native and WebAssembly), and install it as the README describes.

The notebook tests against the installed net **on `main`**. To compare against a branch instead, add `-b <branch>` to the `git clone` line.

## 5. SPRT for search changes

`colab_sprt.ipynb`, CPU High-RAM. This is the same test as `engine/tools/sprt.sh`, about twice as fast.

1. In the settings cell:
   ```python
   DEV = "test/history-sign"   # the pushed branch with the change
   BASE = "main"               # what it must beat
   NODES, ELO0, ELO1 = 20000, 0, 10
   ```
   Use `20000 0 10` first. Re-run surprising results at `NODES = 60000` (rule 2).
2. Run all and watch the `Elo`, `Games` and `LLR` lines.
   - **H1 accepted:** keep the change. Merge the branch into `main`.
   - **H0 accepted:** drop it. Keep the branch as a record.
   - **Neither after ~1,500 games** with the 95% upper end below +10: *rejected for now* (rule 3). Stop the cell.
3. The last cell copies the log and PGN to `sprt/` on Drive. Copy the final `Elo`, `Games` and `LLR` lines into the test log.

**One change per test** (rule 1). Make `BASE` the commit just before the change, so the test measures nothing else.

## 6. Custom selfplay (levels, blends, old versions)

For questions the other notebooks don't cover, such as "Level 10 with v9 vs v8" or "40% vs 55% blend": run `colab_match.ipynb` up to the build cell, then add cells like these.

Build an older version as a UCI engine:

```python
!rm -rf old && git clone -q https://github.com/Txxhnd/firefox-chess-engine old && cd old && git checkout -q a1f835a
!cd old/engine && cargo build --quiet --release --bin uci
```

Play it (A) against the current engine (B):

```python
E = "firefox-chess-engine/engine"
import os
THREADS = os.cpu_count()
# selfplay <openings> <pairs> <nodes> <threads> <A> <A_pct> <B> <B_pct> [level]
!{E}/target/release/selfplay {E}/data/openings.txt 100 60000 {THREADS} uci:old/engine/target/release/uci 40 uci:{E}/target/release/uci 40 10 | tee -a {OUT}/match_results.txt
```

- `-` = the installed net, `path.bin` = another net with the same width, `uci:path` = any engine binary. The percentage is ignored for `uci:` engines.
- The last argument is the level (here 10, Tal mode).
- The output is B's Elo against A, with a 95% interval.

## After every run

Add a row to the **test log** in `ROADMAP.md`: date, change, test (notebook, nodes, games), result with interval, and decision. Record failures too.
