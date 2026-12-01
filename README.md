# RustWasm Chess Engine

A chess engine written from scratch in Rust and compiled to a 593 KB WebAssembly module, packaged as a Firefox extension that overlays a best-move arrow, evaluation bar and principal variation on Lichess.org and Chess.com boards.

- **Engine:** bitboard move generation, PVS alpha-beta search with modern pruning, and a hybrid evaluation that blends a quantized NNUE (768→256→1) with a hand-crafted evaluation.
- **No runtime dependencies:** the engine crate uses only the Rust standard library, and the network weights are embedded in the binary.
- **Reproducible training pipeline:** the NNUE is trained on Stockfish 19 evaluations of playout and World Championship positions. Every change is accepted only after a measured self-play match.

Current version: **v9**: a 4× wider NNUE (768→256→1) trained on 2.55M positions labelled by Stockfish 19, **+110 Elo** over v8.

> **Fair play.** Engine assistance in games against people breaks the Terms of Service of Lichess.org and Chess.com. Use the extension only on analysis boards, against bots, or for study.

---

## Contents

1. [Quick start](#quick-start)
2. [Architecture](#architecture)
3. [Engine](#engine)
4. [Skill levels](#skill-levels)
5. [Strength and testing](#strength-and-testing)
6. [Training the NNUE](#training-the-nnue)
7. [Development tools](#development-tools)
8. [Project layout](#project-layout)
9. [Version history](#version-history)
10. [License](#license)

---

## Quick start

### Use the extension

1. Open `about:debugging#/runtime/this-firefox` in Firefox (version 102 or later).
2. Click **Load Temporary Add-on…** and select `extension/manifest.json`.
3. Open an analysis board or a bot game on Lichess.org or Chess.com. The overlay appears automatically. Press **Alt+C** to show or hide it.

The toolbar popup sets the level (1–10), maximum search depth and hash size. It also has a FEN sandbox for analysing any position.

### Build from source

Requirements:

- Rust stable with the `wasm32-unknown-unknown` target (`rustup target add wasm32-unknown-unknown`).
- Stockfish 19, only for the training and Stockfish-match tools.

```bash
./build.sh                                   # compile engine -> extension/wasm/chess_engine.wasm
cargo test --release --manifest-path engine/Cargo.toml --lib
```

### Use it in a chess GUI

The `uci` binary speaks the UCI protocol, so the engine works in Cute Chess, Arena, BanksiaGUI and similar programs:

```bash
cargo build --release --manifest-path engine/Cargo.toml --bin uci
# engine/target/release/uci   options: Level (1-10), Hash (MB), Nodes (soft budget per move), OwnBook
```

The search is limited by a node budget, not by time, so the engine ignores clock settings.

---

## Architecture

```
 Lichess.org / Chess.com page                        Extension background
┌─────────────────────────────────────┐            ┌─────────────────────────────────────┐
│ content.js                          │  FEN       │ background.js  (request router)      │
│  • reads the board from the DOM     │ ─────────► │   └─ engine_worker.js  (Web Worker)  │
│  • infers side to move, castling    │            │        └─ chess_engine.wasm          │
│    rights and en passant            │ ◄───────── │             search_fen() -> JSON     │
│  • draws arrow, eval bar, PV, HUD   │  result    │                                      │
└─────────────────────────────────────┘            └─────────────────────────────────────┘
```

- **Board reading:**
  - On Lichess, `content.js` reads `<piece>` elements inside `<cg-board>`.
  - On Chess.com, it reads the `.piece` classes of `wc-chess-board`.
- **Position details:**
  - **Side to move:** inferred from board diffs and last-move highlights. A manual override is available in the overlay.
  - **Castling rights:** a right is revoked once its king or rook is seen leaving its starting square.
  - **En passant:** detected from the last move's double pawn push.
- **Search off the page thread:** searches run in a dedicated Web Worker, so the page stays responsive.
- **Engine interface:** the WebAssembly module exports a small C ABI:
  - `engine_init`
  - `alloc_buf` / `free_buf`
  - `search_fen`
  - `get_result_len`
  - `set_hash_mb`
  - `set_depth_cap`

---

## Engine

All engine code is in `engine/src/lib.rs`.

### Board and move generation

- **Board representation:** 12 piece bitboards plus a 64-square mailbox. Square indices run a1 = 0 to h8 = 63.
- **Incremental updates:** the Zobrist hash, pawn hash, PeSTO scores, game phase and NNUE accumulator are all updated in `make_move` (copy-make).
- **Sliding-piece attacks:** precomputed rays per direction. The nearest blocker is found branch-free with `trailing_zeros` / `leading_zeros` and a sentinel bit.
- **Moves:** packed into 16 bits (from, to, 4-bit flag). Move lists live on the stack (`MoveList`, 256 entries) and are sorted lazily by selection.
- **En passant hashing:** the en-passant square is hashed only when a capture is actually possible, as in Polyglot. FENs read from web pages therefore hash the same as positions reached by playing the moves.

### Search

Iterative deepening with principal-variation search, aspiration windows (±28 cp) and a node budget per level. It uses:

| Category | Techniques |
|---|---|
| Transposition table | 2-way buckets with aging, 16-byte entries, 4 MB engine default, 8 MB in the extension (2–64 MB configurable), mate-distance score adjustment |
| Pruning and reductions | Reverse futility pruning, null-move pruning (R = 2–5), late-move pruning, futility pruning, SEE pruning of losing captures, internal iterative reduction, logarithmic LMR (no reduction for checks or in check) |
| Extensions | Check extension, singular extension (depth ≥ 7) |
| Move ordering | TT move first (staged), MVV-LVA with SEE and capture history, killers, countermoves, quiet history with gravity and malus |
| Evaluation support | Pawn-structure correction history, 1 MB static-evaluation cache |
| Quiescence | Captures and queen promotions with delta and SEE pruning; all evasions when in check |

### Evaluation

The static evaluation, `Board::evaluate_ext`, blends two parts:

- **NNUE, 40%** (30% at Level 10):
  - Architecture: 768 piece-square inputs → 256 hidden units (SCReLU) → 1 output.
  - Quantized to `i8`/`i16`/`i32` (197,636 bytes) and embedded with `include_bytes!`.
  - The accumulator is updated incrementally: each move's feature changes are applied in one fused pass, and only after the move is known to be legal.
  - The hidden width is derived from the file size at compile time, so a network of any width (64, 128, 256 …) needs no code changes.
- **Hand-crafted evaluation, 60%:** tapered PeSTO material and piece-square tables plus:
  - **Pawns:** passed pawns (blockade, rule of the square, rook behind the passer, king proximity), isolated, doubled, connected and supported pawns.
  - **Piece activity:** mobility on squares not attacked by pawns, knight and bishop outposts, bad bishop.
  - **Rooks:** open and semi-open files, 7th rank.
  - **King safety:** pawn shield, open files near the king, and a non-linear king-danger table that applies only with the queen involved or three or more attackers.
  - **Loose pieces:** penalties for undefended attacked pieces.
  - **Drawish endings:** scaling for opposite-coloured bishop endings.

Self-play tests chose the 40/60 blend (see [Strength and testing](#strength-and-testing)).

### Opening books

Two books are embedded as UCI move lines and compiled to `hash → move` tables at start-up:

- **Main book (22 lines):** Ruy Lopez, Italian, Sicilian (Najdorf, Sveshnikov), French, Caro-Kann, QGD, Catalan, Nimzo-Indian, King's Indian, Grünfeld and English. Used by Levels 2–9.
- **Attacking book (16 lines):** King's Gambit (including the Muzio), Evans, Danish, Fried Liver, Blackmar-Diemer, Marshall, Benko, Albin and sharp Sicilian / King's Indian attacks. Used by Level 10, which falls back to the main book.

---

## Skill levels

Each level sets a minimum search depth and a soft node budget. The search stops once both are met, or at a hard limit of 4× the budget.

| Level | Soft node budget | Min / max depth | Notes |
|:---:|---:|:---:|---|
| 1 | — | 1 | Beginner mode: no book, 1-ply search with a capture check and ±70 cp random noise |
| 2–4 | 12,000 | 2–4 / 8–10 | Main book |
| 5 | 30,000 | 5 / 11 | |
| 6 | 80,000 | 6 / 12 | **Default** |
| 7 | 180,000 | 7 / 13 | |
| 8 | 380,000 | 8 / 14 | |
| 9 | 800,000 | 9 / 15 | Strongest standard level |
| 10 | 240,000 | 8 / 14 | **Tal mode**: attacking book, 30% NNUE blend, amplified king attack, pawn storms, −45 cp draw contempt, and a sacrifice guard that drops speculative bonuses once more than a minor piece down |

The popup's **Max Search Depth** setting (6–16) can raise or lower the maximum depth. The levels have not been calibrated against a rating pool.

---

## Strength and testing

Every strength claim below is backed by a measurement, and changes are accepted only after one.

### How changes are tested

- **SPRT** (`engine/tools/sprt.sh <base-commit>`, the main gate for any change):
  - [fastchess](https://github.com/Disservin/fastchess) plays the working tree against an earlier commit, both built from source.
  - 60,000 nodes per move, openings from Stockfish's CC0 `8moves_v3` book, all cores in parallel.
  - The test stops as soon as the result is clear. **H1 accepted** means the change is at least `elo1` Elo better (default 10), so keep it. **H0 accepted** means it isn't, so drop it.
  - Validation run, v9 against v8: **H1 accepted after 322 games, +96 ± 29 Elo**, 21 minutes on 4 cores.
- **Self-play A/B matches** (`selfplay`), used for network and blend comparisons:
  - 200 balanced, distinct openings (Stockfish score within ±70 cp), each played with both colours.
  - 60,000 nodes per move at Level 6, opening book off.
  - Results are reported as Elo with a 95% interval computed over opening pairs.
- **Evaluation accuracy** (`evalfit`):
  - Win-probability error of the static evaluation against Stockfish 19 on four held-out test sets.
  - The test sets include World Championship games 2021–2024, which are never used for training.
- **Speed** (`bench`):
  - A fixed set of positions under node budgets, so output is deterministic.
  - A pure speed change must leave the output byte-identical while reducing time.

### v9 results

| Change | Result |
|---|---|
| 2,000,000 more Stockfish playout positions (labelled on Colab) plus the v8 data; **768-256-1** net against v8 | **+110 Elo** (95% +81 to +140), 400 games |
| Same data, 768-64-1 net against v8 | +79 Elo (+53 to +106), 400 games |
| 768-128-1 net | Not matched: the least accurate of the three on every held-out test set |
| Accumulator and output-layer optimizations, with identical results | 256-wide WebAssembly build about 10–20% faster |
| Cost of 256 over 64 hidden units | About 17% more time per move. Levels are node budgets, so each level still searches to the same depth. `.wasm` grows from 324 KB to 593 KB |

Level 10 (Tal mode) has not been matched separately with the v9 network. With v8 the Level 10 gain (+108) matched the Level 6 gain.

### v8 results

| Change | Result |
|---|---|
| NNUE retrained: 400k positions from Stockfish-guided playouts, depth-10 labels (v6 used 40k depth-3 labels) | **+143 Elo** (95% +110 to +178), 400 games |
| Adding 153k positions from every World Championship game 1886–2018 plus the FIDE and PCA championships | **+65 Elo** (+36 to +95), 400 games |
| v8 against v6 at Level 10 (Tal mode) | **+108 Elo** (+62 to +157), 200 games |
| NNUE blend sweep | v8: 40% ≈ 55% (+9 ±28), 55% beats 70% by +75; v7: 70% beats 90% by +159 |
| Search speed-ups, with identical results | Native about 11% faster; WebAssembly about 20% faster (765k → 905k nodes/s in Node.js) |
| Evaluation error on held-out WCC 2021–2024 positions | 0.00650 → 0.00545 (−16%) |

### Against Stockfish 19

The pre-v8 engine played full-strength Stockfish 19 at Level 9 (64 MB hash, 2.5M-node budget):

- **Settings:** Stockfish used Skill 20, 1 s per move and 2 threads.
- **Result:** Stockfish won 5–0.
- **Audit:** a depth-20 Stockfish audit measured an average centipawn loss of **19.2** for the engine and **4.3** for Stockfish. The engine made 1 blunder and 9 mistakes in 243 moves.
- **Diagnosis:** the losses were positional misjudgements driven by an over-confident evaluation. That is what v8 addresses.

The match tools (`sim_stockfish`, `tools/sf_audit.py`) reproduce this.

### Measured speed

Intel i5-5350U (2015, 1.8 GHz), single thread:

| Build | Nodes per second |
|---|---:|
| Native, v9 (256 hidden units) | about 1.0–1.06M |
| WebAssembly (Node.js), v9 | about 0.8–0.85M |
| WebAssembly (Node.js), 64 hidden units, for comparison | about 0.95–1.08M |

---

## Training the NNUE

The network learns to predict Stockfish's evaluation of quiet positions:

- **Quiet positions only:** the side to move is not in check, and Stockfish's best move is not a capture or promotion.
- **Loss:** squared error between `sigmoid(pred/400)` and `sigmoid(cp/400)`.
- **Augmentation:** colour-flipped positions.

The engine embeds only the resulting weights. Stockfish itself is never included.

### Data

| Source | Positions | Labels |
|---|---:|---|
| Stockfish-guided playouts from the book lines, with 0–2 random plies and 8% random moves | 400,000 | Stockfish 19, depth 10 |
| World Championship games 1886–2018, FIDE 1993–2005, PCA 1993/1995 (2,954 games from [pgnmentor.com](https://www.pgnmentor.com/files.html)) | 153,022 | Stockfish 19, depth 10 |

The v9 network also used 2,000,000 more playout positions, labelled with `colab_label.ipynb`. Those chunks stay on Google Drive and are not in the repo. The v8 part (553k positions) is in `engine/data/train_v8_d10.txt.gz`, one `FEN|white_cp` line per position.

### Local workflow

```bash
SF=/path/to/stockfish; T=engine/tools
python3 $T/colab_label.py playouts --stockfish $SF --openings engine/data/openings.txt --out chunks --chunks 20   # 400k positions
python3 $T/pgn2fens.py pgn_dir/ fens.txt held_out_fens.txt                                                      # positions from PGNs
python3 $T/colab_label.py fens --stockfish $SF --fens fens.txt --out chunks
python3 $T/train_nnue_torch.py --data 'chunks/*.txt.gz' engine/data/train_v8_d10.txt.gz --hidden 64 --out candidate.bin
```

The same two scripts run locally and in the Colab notebooks. They need `pip install chess torch numpy`. On an Intel Mac, PyTorch needs Python 3.12 or older (for example `uv venv -p 3.12`).

### Google Colab workflow

`engine/tools/` has four notebooks, generated by `make_notebooks.py` from the tested scripts. All of them save to `MyDrive/rustwasm_nnue/`. All training runs on Colab; [`engine/tools/COLAB.md`](engine/tools/COLAB.md) is the step-by-step guide for every kind of run.

- **`colab_label.ipynb`** (CPU runtime, High-RAM):
  - Labels Stockfish playouts in 20,000-position chunks.
  - Resumable: finished chunks are kept if the session drops.
  - About 400 positions/s on 8 cores, so 2M positions take about 80 minutes.
- **`colab_train.ipynb`** (GPU runtime):
  - Trains 64-, 128- and 256-wide networks on all chunks plus the v8 data.
- **`colab_sprt.ipynb`** (CPU runtime, High-RAM):
  - Runs `sprt.sh` on Colab: set `DEV` and `BASE` to any branch, tag or commit. The log and games are saved to `sprt/` on Drive.
- **`colab_match.ipynb`** (CPU runtime, High-RAM):
  - Clones this repo, builds the engine and plays every net in `nets/` against the embedded net (`tools/run_matches.py`).
  - Results are appended to `match_results.txt` on Drive. Speed must still be checked on the target machine with `bench`.

### Installing a candidate network

1. Check accuracy:
   ```bash
   evalfit engine/data/test_wcc_2021_2024_d12.txt - candidate.bin
   ```
2. Play a match against the current network:
   ```bash
   selfplay engine/data/openings.txt 200 60000 4 - 40 candidate.bin 40
   ```
3. For a different hidden width, build the engine with that network first, then play it over UCI:
   ```bash
   engine/tools/build_variant.sh candidate.bin /tmp/variant
   selfplay engine/data/openings.txt 200 60000 4 - 40 uci:/tmp/variant/target/release/uci 40
   ```
4. Copy the winner to `engine/src/nnue_weights.bin`, run `bench` and the unit tests, then `./build.sh`.

---

## Development tools

All binaries are in `engine/src/bin/`. Run them with `cargo run --release --manifest-path engine/Cargo.toml --bin <name> -- <args>`.

| Binary | Purpose |
|---|---|
| `uci` | UCI front end for GUIs and external matches |
| `bench` | Deterministic node-budget benchmark; stdout is the regression check, stderr shows the speed |
| `selfplay` | Parallel A/B match between nets, blends or external UCI engines, with Elo and a 95% interval |
| `evalfit` | Static-evaluation error against Stockfish labels for each NNUE blend, plus the best-fitting scale |
| `sim_stockfish` | Match against Stockfish 19 (fixed depth or fixed time per move) |
| `sim_gauntlet` | Paired gauntlet against Stockfish's `UCI_Elo` levels |

| Script (`engine/tools/`) | Purpose |
|---|---|
| `pgn2fens.py` | PGN folder → unique positions, not in check; selected events held out for testing (needs `pip install chess`) |
| `sf_audit.py` | Stockfish ACPL and mistake report for a `sim_stockfish` log |
| `colab_label.py` | Resumable Stockfish labeller: playouts from the openings, or a given FEN list |
| `train_nnue_torch.py` | NNUE trainer (GPU or CPU), any hidden width |
| `sprt.sh` | SPRT test of the working tree against an earlier commit with fastchess (stops when the result is clear) |
| `run_matches.py` | Plays candidate nets against a baseline with `selfplay`, building an engine per hidden width |
| `make_notebooks.py` | Rebuilds the notebooks from the scripts |
| `build_variant.sh` | Builds `uci`/`bench`/`evalfit` with a different embedded network |

---

## Project layout

```text
├── build.sh                    Build the WebAssembly engine into extension/wasm/
├── engine/
│   ├── src/lib.rs              Engine: board, move generation, search, evaluation, C ABI
│   ├── src/nnue_weights.bin    Embedded v9 network (768-256-1, 197,636 bytes)
│   ├── src/bin/                Tools listed above
│   ├── data/                   Openings, held-out test sets, v6 baseline net, v8 training set
│   └── tools/                  Python tools, Colab notebooks, variant builder
└── extension/                  Firefox WebExtension (Manifest V2)
    ├── content.js              Board reader and overlay
    ├── background.js           Request router
    ├── engine_worker.js        Web Worker hosting the WebAssembly engine
    ├── popup.html / popup.js   Settings and FEN sandbox
    └── wasm/chess_engine.wasm  Built engine
```

---

## Version history

| Version | Main changes |
|---|---|
| v1 | PeSTO evaluation, alpha-beta with LMR and TT, fixed depth 6 |
| v2 | Ray bitboards, stack move lists, passed pawns, mobility, king safety, SEE |
| v3 | Opening book, repetition detection, quiescence with check evasions, IIR, history malus |
| v4 | Queen-conditioned king safety, blockade and rule of the square, Level 10 Tal mode |
| v5 | 2-way aging TT, correction history, singular extensions, SEE pruning, capture history |
| v6 | Embedded 768-64-1 NNUE blended with the hand-crafted evaluation, SIMD128 build, compact TT entries |
| v8 | NNUE retrained on 553k Stockfish depth-10 positions including World Championship games (+143 and +65 Elo); 11–20% faster search with identical results; en passant and castling-rights detection in the extension; UCI front end; Colab training pipeline |
| **v9** | 768-256-1 NNUE trained on 2.55M Stockfish depth-10 positions (2M labelled on Colab), +110 Elo over v8; fused accumulator updates; UCI-based match tooling and a Colab match notebook |

---

## License

MIT — see [LICENSE](LICENSE).

Stockfish is not included. It is a separate GPLv3 program that the training tools call to label positions.

World Championship game scores come from [pgnmentor.com](https://www.pgnmentor.com/files.html).
