# RustWasm Chess Engine (`v6` — Hybrid NNUE) — Complete Technical & User Documentation

**RustWasm Chess Engine** (`v6`) is a custom, zero-dependency bitboard + quantized NNUE chess engine written in **Rust**, compiled to a **318 KB SIMD128 WebAssembly** binary (`wasm32-unknown-unknown`), and integrated into a **Firefox WebExtension** with a real-time board overlay for **Lichess.org** and **Chess.com**.

> **Fair-Play Notice:** Using real-time engine assistance during live games against human opponents violates the Terms of Service of Lichess.org and Chess.com. Use this extension exclusively on analysis boards, against computer bots, or for offline study.

---

## Table of Contents

1. [System Architecture Overview](#1-system-architecture-overview)
2. [Project Directory Structure](#2-project-directory-structure)
3. [Rust Engine Internals (`engine/src/lib.rs`)](#3-rust-engine-internals-enginesrclibrs)
   - [3.1 Bitboard & Mailbox Board Representation](#31-bitboard--mailbox-board-representation)
   - [3.2 O(1) Classical Ray-Bitboard Move Generation](#32-o1-classical-ray-bitboard-move-generation)
   - [3.3 16-Bit Packed Move Encoding & Zero-Heap `MoveList`](#33-16-bit-packed-move-encoding--zero-heap-movelist)
   - [3.4 Polyglot-Standard Zobrist Hashing & 262,144-Entry Transposition Table](#34-polyglot-standard-zobrist-hashing--262144-entry-transposition-table)
   - [3.5 Dual Embedded Opening Books (Grandmaster Book & Aggressive Gambit Book)](#35-dual-embedded-opening-books-grandmaster-book--aggressive-gambit-book)
   - [3.6 Evaluation Function (`v4` Stockfish-Audited Bitboard Terms)](#36-evaluation-function-v4-stockfish-audited-bitboard-terms)
   - [3.7 Level 10 (`🔥 Very Aggressive / Tal Mode`) & The Sacrifice Soundness Guard](#37-level-10--very-aggressive--tal-mode--the-sacrifice-soundness-guard)
   - [3.8 Search Architecture (PVS, Aspiration, RFP, NMP, Check-Exempt LMR, Check-QS, SEE)](#38-search-architecture-pvs-aspiration-rfp-nmp-check-exempt-lmr-check-qs-see)
   - [3.9 Skill Levels & Elo Calibration (`~1000 Elo` to `~2600 Elo` + `🔥 Aggressive`)](#39-skill-levels--elo-calibration-1000-elo-to-2600-elo---aggressive)
   - [3.10 WebAssembly C-ABI Memory Bridge](#310-webassembly-c-abi-memory-bridge)
4. [Firefox Extension Architecture (`extension/`)](#4-firefox-extension-architecture-extension)
   - [4.1 Board & Piece Recognition on Lichess.org and Chess.com](#41-board--piece-recognition-on-lichessorg-and-chesscom)
   - [4.2 Turn Inference & Castling Rights Detection](#42-turn-inference--castling-rights-detection)
   - [4.3 Non-Blocking Web Worker Pipeline](#43-non-blocking-web-worker-pipeline)
   - [4.4 SVG Best-Move Arrow & Draggable HUD](#44-svg-best-move-arrow--draggable-hud)
5. [Stockfish 19 Benchmarks & Notable Games](#5-stockfish-19-benchmarks--notable-games)
   - [5.1 Version Progression (`v1` to `v4`) Against Stockfish 19 (Skill Level 20 Max)](#51-version-progression-v1-to-v4-against-stockfish-19-skill-level-20-max)
   - [5.2 Historic Draw: Level 10 (`🔥 Aggressive`) vs. Stockfish 19 (Muzio Gambit)](#52-historic-draw-level-10--aggressive-vs-stockfish-19-muzio-gambit)
   - [5.3 Showcase Battle: Level 9 (`15.1 ACPL`) vs. Level 10 (`16.6 ACPL`)](#53-showcase-battle-level-9-151-acpl-vs-level-10-166-acpl)
6. [Installation, Building, and Running the Simulators](#6-installation-building-and-running-the-simulators)

---

## 1. System Architecture Overview

```
┌───────────────────────────────────────────────────────────────────────────┐
│                   Lichess.org / Chess.com Web Page                        │
│                                                                           │
│  ┌─────────────────────────┐          ┌────────────────────────────────┐  │
│  │ DOM Board Scanner       │          │ Overlay UI (content.js)        │  │
│  │ (MutationObserver)      │          │ • SVG Best-Move Arrow on Board │  │
│  │ • <cg-board> (Lichess)  │ ───────► │ • Draggable Floating HUD       │  │
│  │ • <wc-chess-board>      │   FEN    │ • Sigmoid Eval Bar & PV Line   │  │
│  └───────────┬─────────────┘          └───────────────▲────────────────┘  │
└──────────────┼────────────────────────────────────────┼───────────────────┘
               │ runtime.sendMessage("ANALYZE_FEN")     │ JSON Search Result
               ▼                                        │
┌───────────────────────────────────────────────────────┼───────────────────┐
│ Firefox Extension Background Context (background.js)  │                   │
│                                                       │                   │
│  ┌────────────────────────────────────────────────────┴────────────────┐  │
│  │ Dedicated Web Worker (engine_worker.js)                             │  │
│  │                                                                     │  │
│  │  ┌───────────────────────────────────────────────────────────────┐  │  │
│  │  │ chess_engine.wasm (318 KB Rust wasm32-unknown-unknown)        │  │  │
│  │  │ • Embedded 49.4 KB Quantized NNUE (768->64 SCReLU->1)         │  │  │
│  │  │ • 2-Way Aging TT (262k) + Pawn-Structure Correction History   │  │  │
│  │  │ • Singular Extensions, Main-Search SEE Pruning, CapHistory    │  │  │
│  │  │ • Dual Opening Books (GM+Agg) + Sacrifice Soundness Guard     │  │  │
│  │  └───────────────────────────────────────────────────────────────┘  │  │
│  └─────────────────────────────────────────────────────────────────────┘  │
└───────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Project Directory Structure

```text
firefox-chess-engine/
├── README.md                        # Complete technical & user documentation
├── build.sh                         # Compiles Rust -> Wasm & copies to extension/wasm/
├── engine/
│   ├── Cargo.toml                   # Rust crate config (LTO, opt-level=3, strip=true)
│   ├── data/
│   │   ├── nnue_v6_baseline.bin     # Previous (v6) net, the A/B baseline for selfplay/evalfit
│   │   ├── openings.txt             # 200 balanced, distinct openings for selfplay (both colours each)
│   │   ├── test_*.txt               # Held-out "FEN|white_cp" eval test sets (book playouts, random
│   │   │                            #   openings, WCC 2021-2024, SF-match games) for evalfit
│   │   └── train_v8_d10.txt.gz      # The 553k-position v8 training set (gunzip, then `train_nnue train`)
│   ├── tools/
│   │   ├── pgn2fens.py              # PGN dir -> unique not-in-check FENs (needs `pip install chess`)
│   │   ├── sf_audit.py              # Stockfish ACPL / mistake audit of a sim_stockfish log
│   │   └── colab_label.ipynb        # Label a FEN list on Google Colab (many-core CPU runtime)
│   └── src/
│       ├── lib.rs                   # Full Rust chess engine, incremental NNUE & C-ABI Wasm exports
│       ├── nnue_weights.bin         # 49.4 KB quantized 768->64->1 NNUE (v8, Stockfish 19 depth-10 labels)
│       └── bin/
│           ├── train_nnue.rs        # Dataset gen/label (Stockfish 19) & AdamW NNUE trainer
│           ├── evalfit.rs           # Static-eval accuracy vs Stockfish labels, per NNUE/HCE blend
│           ├── selfplay.rs          # Parallel A/B self-play match with Elo + 95% interval
│           ├── bench.rs             # Fixed-position node-budget benchmark (byte-identical output check)
│           ├── sim_gauntlet.rs      # Automated 10-game paired Elo gauntlet vs Stockfish 19 (UCI_Elo)
│           ├── sim_stockfish.rs     # UCI tournament harness against Stockfish 19 (Skill 20 Max)
│           └── sim_aggressive.rs    # Level 9 vs Level 10 arena with Stockfish 19 ACPL auditor
└── extension/
    ├── manifest.json                # Firefox Manifest V2 with 'wasm-unsafe-eval' CSP
    ├── background.js                # Background worker manager & message router
    ├── engine_worker.js             # Web Worker loading and invoking chess_engine.wasm
    ├── content.js                   # Lichess/Chess.com board reader, SVG arrow & HUD
    ├── overlay.css                  # Styling for floating HUD, eval bar, and SVG overlay
    ├── popup.html                   # Toolbar popup with settings & Quick FEN Sandbox
    ├── popup.js                     # Popup logic & live Elo level selector (Levels 1..10)
    ├── icons/
    │   └── icon.svg                 # Extension vector icon
    └── wasm/
        └── chess_engine.wasm        # Compiled 318 KB WebAssembly binary (includes NNUE weights)
```

---

## 3. Rust Engine Internals (`engine/src/lib.rs`)

### 3.1 Bitboard & Mailbox Board Representation
The `Board` struct maintains a hybrid **12-Bitboard + 64-Square Mailbox** representation alongside incrementally updated evaluation accumulators:

```rust
pub struct Board {
    pub pieces: [[u64; 6]; 2], // [color: WHITE|BLACK][piece: PAWN..KING]
    pub occ: [u64; 2],         // Combined occupancy per side
    pub all_occ: u64,          // Combined occupancy of all pieces
    pub mailbox: [u8; 64],     // Piece ID (0..5) on each square, or 255 if empty
    pub side: usize,           // Side to move (0 = WHITE, 1 = BLACK)
    pub castle: u8,            // 4-bit castling rights mask (WK=1, WQ=2, BK=4, BQ=8)
    pub ep_sq: usize,          // En-passant target square (0..63, or 64 if none)
    pub halfmove: u16,         // 50-move rule halfmove clock
    pub hash: u64,             // Incrementally updated 64-bit Zobrist hash
    pub pawn_hash: u64,        // Incrementally updated Pawn-Structure hash (for CorrHist)
    pub mg_pst: [i32; 2],      // Incrementally updated Middlegame PeSTO score
    pub eg_pst: [i32; 2],      // Incrementally updated Endgame PeSTO score
    pub phase: i32,            // Incrementally updated game phase (0..24)
    pub nnue_acc: [i16; 64],   // Incrementally updated 64-neuron quantized NNUE accumulator
}
```
- **Square Mapping:** `A1 = 0`, `H1 = 7`, `A8 = 56`, `H8 = 63` (`sq = rank * 8 + file`).
- **Why Hybrid?** Bitboards allow parallel setwise operations (finding all pawn attacks, open files, or king-zone attacks in a single 64-bit CPU instruction), while `mailbox[sq]` answers *"what piece was captured on square `to`?"* in $O(1)$ without looping through 6 bitboards.

---

### 3.2 $O(1)$ Classical Ray-Bitboard Move Generation
At engine initialization (`Tables::new()`), the engine precomputes attack bitboards for Knights, Kings, Pawns, and **8 directional rays** (`N, S, E, W, NE, NW, SE, SW`) for every square `0..63`:
- **Positive Rays (`N, E, NE, NW`):** Blockers have higher square indices than the slider. We intersect the ray with `all_occ`, find the **first blocker** using hardware `trailing_zeros()` (CTZ), and XOR out the ray behind that blocker:
  ```rust
  pub fn ray_positive(&self, dir: usize, sq: usize, occ: u64) -> u64 {
      let attacks = self.rays[dir][sq];
      let blocker = attacks & occ;
      if blocker != 0 {
          let b_sq = blocker.trailing_zeros() as usize;
          attacks ^ self.rays[dir][b_sq]
      } else {
          attacks
      }
  }
  ```
- **Negative Rays (`S, W, SE, SW`):** Blockers have lower square indices than the slider. We find the closest blocker using `63 - leading_zeros()` (CLZ) and XOR out the ray behind it.

---

### 3.3 16-Bit Packed Move Encoding & Zero-Heap `MoveList`
Every move is packed into a 32-bit wrapper `Move(u32)` using 16 active bits:
- **Bits `0..=5` (6 bits):** `from` square (`0..63`)
- **Bits `6..=11` (6 bits):** `to` square (`0..63`)
- **Bits `12..=15` (4 bits):** Move flags (`0`=Quiet, `1`=Double Pawn, `2`=King Castle, `3`=Queen Castle, `4`=Capture, `5`=En Passant, `8..11`=Promotions, `12..15`=Capture Promotions).

To eliminate heap allocations inside the search tree, `generate_pseudo_moves()` writes into a stack-allocated `MoveList` (`[Move; 256]` + `[i32; 256]`), and `pick_next(idx)` performs **lazy selection sorting** — only finding the highest-scored move one at a time, so if the first move causes a beta cutoff, the remaining moves are never sorted.

---

### 3.4 Polyglot-Standard Zobrist Hashing & 262,144-Entry Transposition Table
- **Polyglot En-Passant Hashing Rule:** Both `Board::from_fen()` and `Board::make_move()` only hash `ep_sq` when an enemy pawn is actually in position to legally capture en-passant (`(tables.pawn_attacks[us][candidate_ep] & next.pieces[them][PAWN]) != 0`). This guarantees that DOM-extracted FENs from Lichess.org and Chess.com (`-` en-passant field) always match the full move-play Zobrist hashes in our opening books and transposition table.
- **Transposition Table (`TT_SIZE = 262,144` entries, ~4 MB):**
  - Stores `(key: u64, best_move: Move, score: i32, depth: u8, flag: u8)`.
  - Uses **depth-preferred / exact-bound replacement** and relative mate-distance score adjustment (`MATE_SCORE - ply`).

---

### 3.5 Dual Embedded Opening Books (Grandmaster Book & Aggressive Gambit Book)
At startup, `build_book_from_lines()` compiles two distinct opening books directly into `(zobrist_hash -> Move)` lookup tables:
1. **Grandmaster Opening Book (`GM_OPENING_LINES`, 265 positions — used by Levels 2–9):**
   - Covers main-line Ruy Lopez (Morphy & Berlin), Italian Giuoco Pianissimo, Sicilian Najdorf (English Attack & Classical), Sveshnikov, French Defense, Caro-Kann, Queen's Gambit Declined, Catalan, Nimzo-Indian, King's Indian, Grünfeld, and English Opening.
2. **Aggressive Gambit & Attacking Book (`AGGRESSIVE_OPENING_LINES` — used by Level 10 `🔥 Aggressive`):**
   - Features Romantic and tactical weapons: **King's Gambit Accepted (Muzio Gambit `5.O-O!!` & Steinitz)**, **Evans Gambit (`4.b4!`)**, **Fried Liver / Two Knights (`4.Ng5`)**, **Danish Gambit (`2.d4 exd4 3.c3`)**, **Sicilian Yugoslav Dragon & Najdorf Pawn Storms (`g2-g4-g5`)**, **Alekhine-Chatard Attack**, **Blackmar-Diemer Gambit**, **Marshall Counterattack**, **King's Indian Mar del Plata Attack (`...f5-f4`, `...g5`)**, **Benko Gambit**, and **Albin Countergambit**.

---

### 3.6 Evaluation Function (`v6` Hybrid Quantized NNUE + HCE)
Our evaluation (`Board::evaluate_ext()`) blends a **49.4 KB embedded Quantized NNUE** (`40%`, or `30%` in Level 10 Aggressive Mode) distilled from **Stockfish 19** with our **incrementally maintained PeSTO + 10-term Bitboard HCE** (`60%`, or `70%` in Aggressive Mode):

- **Embedded Quantized NNUE (`768 -> 64 SCReLU -> 1`, `nnue_weights.bin`):**
  - **v8 net** trained via `engine/src/bin/train_nnue.rs` on **553,022 quiet positions**, all labelled by **Stockfish 19 at depth 10** (the v6 net used 40,000 depth-3 labels):
    - 400,000 from Stockfish-guided playouts starting from the embedded book lines;
    - 153,022 from **every World Championship game 1886–2018 plus the FIDE/PCA championships** (2,954 games from pgnmentor.com; the 2021–2024 matches are held out as a test set).
  - Colour-flip augmentation, AdamW, 40 epochs, best-validation checkpoint.
  - Measured gains in 400-game self-play matches (Level 6, 60k nodes/move, 200 balanced openings × both colours): new playout-trained net **+143 Elo** over the v6 net; adding the World Championship positions **+65 Elo** more. Blend sweep: 40% ≈ 55% NNUE ≫ 70% ≫ 90%, so the 40/60 blend is kept. Level 10 (Tal mode, 30% NNUE): v8 **+108 Elo** over the v6 net in 200 games. Node speed is unchanged (same network size).
  - Quantized to `i8` feature weights (`QA = 64`), `i16` hidden biases & output weights (`QB = 64`), and `i32` output bias — fitting in **49,412 bytes**.
  - Updated **incrementally** inside `Board::add_piece_eval` / `remove_piece_eval` on every `make_move()`, requiring only 64 integer SCReLU multiply-adds per leaf evaluation (~25 ns).
- **Tapered Bitboard HCE Terms:**

1. **Incremental PeSTO Material & Piece-Square Tables:** Updated in $O(1)$ inside `make_move()`.
2. **Pawn Structure & Endgame Passed-Pawn Bitboards:**
   - **Passed Pawns:** Bonus scaled by relative rank (`+8..+165 MG`, `+14..+245 EG`), `+25% / +33%` if the stop square is unblocked, `+25%` if connected/supported, plus endgame King-proximity scaling.
   - **Nimzowitsch Blockade Penalty:** If an enemy piece occupies a passed pawn's `stop_sq`, its middlegame bonus is cut by **50%** and endgame bonus by **40%**.
   - **Outside Passed Pawn Bonus:** `+28 EG` when a passed pawn sits on the `a/b` or `g/h` files with no enemy pawns on that wing.
   - **Rule of the Square (Unstoppable Passer):** When the opponent has only King + Pawns remaining, if the enemy King's Chebyshev distance to the promotion square exceeds the pawn's distance (`king_to_promo - tempo > steps_to_queen`), awards **`+420 EG`** immediately.
   - **Tarrasch Rule:** `+18 MG / +28 EG` when a friendly Rook sits behind a passed pawn; `-16 MG / -24 EG` when an enemy Rook sits behind it.
   - **Isolated, Doubled, Phalanx, and Pawn-Threat Bonuses:** Penalizes isolated/doubled pawns and awards `+28 MG / +22 EG` whenever a pawn attacks an enemy minor/major piece.
3. **Safe-Square Piece Mobility, Outposts & Bad-Bishop Detection:**
   - Counts reachable squares for Knights, Bishops, Rooks, and Queens excluding squares controlled by enemy pawns.
   - **Knight & Bishop Outposts:** `+24 MG / +16 EG` (Knights) and `+16 MG / +12 EG` (Bishops) on ranks 4–6 supported by a pawn with no enemy pawns on adjacent files.
   - **Bad Bishop Penalty:** `-5 MG / -7 EG` per central friendly pawn (`c3..f6`) locked on the same square color as our bishop.
4. **Rooks on Open / Semi-Open Files & 7th Rank:**
   - `+25 MG / +15 EG` on open files, `+14 MG / +8 EG` on semi-open files, and `+22 MG / +32 EG` on the 7th rank trapping the enemy King or attacking 7th-rank pawns.
5. **Queen-Conditioned Non-Linear King Safety (`KING_DANGER[64]`):**
   - Evaluates the friendly pawn shield (`+14 MG` per shield pawn) and penalizes open files adjacent to a castled King (`-22 MG`).
   - Requires **either an attacking Queen present (`attacker_count >= 2 && has_enemy_queen`) or 3+ non-Queen attackers (`attacker_count >= 3`)** before applying quadratic `KING_DANGER` penalties — preventing unsound minor-piece sacrifices like `Bxh3??` when no Queen follow-up exists.
6. **Hanging Minor & Major Piece Penalties + Endgame Draw Scaling:**
   - Penalizes undefended Knights/Bishops (`-26 MG / -22 EG`) and undefended Rooks (`-42 MG / -36 EG`) under attack, and halves the score in pure opposite-colored bishop endgames.

---

### 3.7 Level 10 (`🔥 Very Aggressive / Tal Mode`) & The Sacrifice Soundness Guard
When **Level 10 (`max_depth == 10`)** is selected, the engine activates **Very Aggressive Mode**, guided by our **Sacrifice Soundness Guard (`sound_to_sac = is_agg_side && base_deficit <= 330`)**:
1. **Sacrifice Soundness Guard:** The engine checks its base material/PST deficit (`self.mg_pst[them] - self.mg_pst[color]`). It only applies speculative king-attack and anti-trade bonuses when its material deficit is within **at most 1 minor piece ($\le 330\text{ cp}$)**, and caps extra king-danger compensation to `110 cp` once already down a piece (`base_deficit > 160`). This lets Level 10 play brilliant single-piece or exchange sacrifices (like `36...Rxf3!!` or the Muzio Gambit `5.O-O!!`) while refusing to throw away a second piece without concrete tactical recovery.
2. **1.5× King-Zone Attack Amplifier:** Boosts `KING_DANGER` by `+50%` plus `+5 cp` per attack unit into the enemy King's 3×3 zone.
3. **Flank Pawn-Storm Bonus:** Awards **`+24 cp`** per advanced pawn storming into the opponent's half of the board on the enemy King's file or adjacent files.
4. **Anti-Simplification & Anti-Draw Contempt (`-45 cp`):** Awards `+28 cp` for keeping its Queen and `+10 cp` per active piece on the board, and scores repetition draws at **`-45 cp`** so it refuses peaceful draws and hunts for checkmate.

---

### 3.8 Search Architecture (`v5`/`v6` Modernized PVS Search)

1. **2-Way Aging Transposition Table (`131,072` buckets × 2 slots = `262,144` entries):** Preserves deep PV/exact entries while aging out stale entries across searches.
2. **Pawn-Structure Correction History (`corr_hist`, 16,384 entries/side):** Learns residual errors between static evaluation and search results keyed by `Board::pawn_hash`, correcting static eval before RFP/razoring/NMP.
3. **Singular Extensions (`depth >= 7`):** Runs a reduced verification search excluding the TT move; if all alternatives fail below `singular_beta`, extends the forced TT move by `+1` ply.
4. **Main-Search SEE Pruning (`depth <= 4`):** Prunes tactically losing captures (`SEE < -90 * depth`) directly in main search.
5. **Capture History (`capture_history[2][6][64][6]`) + Gravity Quiet History with History Malus + Countermove + Killers.**
6. **Precomputed Logarithmic LMR Table (`build_lmr_table()`) with Check-Exempt LMR (`!gives_check && !in_chk`)**
7. **Adaptive Node-Budget Iterative Deepening (up to Depth 16), Aspiration Windows (`+-28 cp`), IIR, RFP, NMP ($R = 2..3$), LMP, and Check-Aware Quiescence Search.**

---

### 3.9 Skill Levels & Elo Calibration (`~1000 Elo` to `~2600 Elo` + `🔥 Aggressive`)

| Level | Mode / Soft Node Budget | Typical Plies Reached | Est. FIDE Elo | Est. Online Elo | Description |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **1** | **Human Beginner Mode** (No book, 1-ply + 1-capture SEE + $\pm 70\text{ cp}$ xorshift jitter) | **1–2 plies** | **~1000** | **~1150** | Plays natural moves, spots 1-move mates/hangs, misses 2-move tactics |
| **2** | GM Book + 12,000 nodes | **6 plies** + QS | **~1750** | **~1950** | Strong Club Player |
| **3** | GM Book + 12,000 nodes | **7 plies** + QS | **~1900** | **~2100** | Tournament Expert |
| **4** | GM Book + 12,000 nodes | **7–8 plies** + QS | **~2050** | **~2250** | Candidate Master (CM) |
| **5** | GM Book + 30,000 nodes | **8–9 plies** + QS | **~2200** | **~2400** | National Master (NM) |
| **6** | GM Book + 80,000 nodes *(Default)* | **9–10 plies** + QS | **~2350** | **~2550** | **FIDE Master (FM)** |
| **7** | GM Book + 180,000 nodes | **10–11 plies** + QS | **~2450** | **~2650** | **International Master (IM)** |
| **8** | GM Book + 380,000 nodes | **11–12 plies** + QS | **~2530** | **~2750** | **Strong IM / GM Norm** |
| **9** | GM Book + 800,000–3.2M nodes | **12 plies** + QS | **~2600** | **~2820** | **Grandmaster Positional/Tactical Level (`15.1 cp` ACPL)** |
| **10** | **🔥 Very Aggressive (Tal Mode)** (Gambit Book + Sacrifice Soundness Guard + 1.5x King-Attack + Pawn-Storm + `-45cp` Contempt) | **11–12 plies** + QS | **~2580** | **~2800** | **Grandmaster Attacking Style (`16.6 cp` ACPL; drew Stockfish 19 in the Muzio Gambit!)** |

---

### 3.10 WebAssembly C-ABI Memory Bridge & SIMD128 Acceleration
`lib.rs` exports 7 zero-dependency `extern "C"` functions (`engine_init`, `alloc_buf`, `free_buf`, `search_fen`, `get_result_len`, `set_hash_mb`, `set_depth_cap`). Built with `RUSTFLAGS="-C target-feature=+simd128"`, the compiled `.wasm` binary (including the embedded 49.4 KB NNUE weights) is **318 KB**, uses **16-byte compact `TTEntry` buckets** + **staged TT-first move generation**, and supports runtime **Hash Memory (4–64 MB)** and **Max Depth Cap (Auto / 1–16 plies)** tuning.

---

## 4. Firefox Extension Architecture (`extension/`)

### 4.1 Board & Piece Recognition on Lichess.org and Chess.com
`content.js` observes DOM mutations via `MutationObserver` (120 ms debounce) and extracts an 8×8 piece matrix:
- **Lichess.org (`<cg-board>`):** Queries `<piece>` elements (ignoring `.ghost` and `.dragging`), maps CSS classes to FEN characters, and computes `(file, rank)` from the element's bounding box relative to `<cg-board>`, automatically handling `.cg-wrap.orientation-black`.
- **Chess.com (`<wc-chess-board>` / `.board`):** Queries `.piece` elements and parses their `/^[wb][pnbrqk]$/` and `/^square-\d\d$/` class tokens.

### 4.2 Turn Inference & Castling Rights Detection
Infers side-to-move (`w` or `b`) by diffing the 8×8 grid against `prevGrid` (with fallback to `square.last-move` / `.highlight` destination inspection) and provides a manual **Turn (`Auto / White / Black`)** selector in the floating HUD.

### 4.3 Non-Blocking Web Worker Pipeline
All WebAssembly searches run inside `engine_worker.js` managed by `background.js`, keeping webpage rendering completely smooth.

### 4.4 SVG Best-Move Arrow & Draggable HUD
Draws a drop-shadowed SVG arrow (`#rustwasm-arrow-svg`) over the active board and renders a glassmorphic draggable HUD (`#rustwasm-chess-hud`) with:
- **Dynamic Theme**: switches between **`v6 NNUE`** (cyan/emerald) and **`🔥 TAL`** (fiery orange) when Level 10 Aggressive Mode is active, plus a live pulsing search status dot.
- **Telemetry**: Sigmoid eval bar with 50% center tick, Best Move, Turn chip, color-coded Eval pill, **`Depth/Seldepth`**, **`Speed (NPS / BOOK)`**, **`RAM (Wasm MB · TT %)`**, **Time**, and **PV line**.
- **Controls**: Copy FEN (`⧉`), Force Re-analyze (`↻`), Minimize/Expand (`–`/`+`), Toggle (`Alt + C`), Turn (`Auto/White/Black`), and Level (`1..10`).
- **Toolbar Popup (`popup.html`)**: Toggle switches, calibrated Level 1–10 slider, **Max Search Depth** (`Auto`, `6–16` plies), **Hash Memory** (`4 / 8 / 16 / 32 MB`), and **Quick FEN Sandbox** with preset buttons (`Start`, `Mate`, `1.e4 e5`).

---

## 5. Stockfish 19 Benchmarks & Notable Games

### 5.1 Version Progression (`v1` to `v4`) Against Stockfish 19 (Skill Level 20 Max)

| Engine Version | Wasm Size | Search Depth | Key Additions | Performance vs. Stockfish 19 (Skill 20 Max, NNUE d=15) |
| :--- | :---: | :---: | :--- | :--- |
| **`v1` (Initial)** | 101 KB | Fixed `d=6` | Basic PeSTO PST + Material + LMR + TT | Collapsed around Move 15–17 due to king-safety and passed-pawn blindness |
| **`v2` (Rich Eval)** | 128 KB | Adaptive `d=9..10` | $O(1)$ Ray Bitboards, Stack `MoveList`, Passed Pawns, Mobility, King Safety, SEE | Reached Depth 9 in 3.5× fewer nodes; held equality in Sicilian Najdorf through Move 12 |
| **`v3` (GM Book + Malus)** | 137 KB | Adaptive `d=10..12` | 267-Entry GM Book, Repetition Detection, Check-QS, IIR, Gravity History Malus | Held Stockfish 19 to `+0.61 cp` for **32 full moves** in the Sicilian Najdorf (59 moves total) |
| **`v4` (SF19-Audited + 🔥 Agg)** | 143 KB | Adaptive `d=11..12` | Queen-Conditioned King Safety, Blockade & Rule-of-Square, Check-Exempt LMR, **Level 10 Aggressive + Sacrifice Soundness Guard** | **80% reduction in $\ge 150\text{ cp}$ blunders**; lasted 72 moves in QGD; **Level 10 DREW Stockfish 19 (`1/2–1/2`) in the Muzio Gambit!** |
| **`v5` (Search Modernization)** | 172 KB | Adaptive `d=12..16` | 2-Way Aging TT, Pawn-Structure CorrHist, Singular Extensions, Main-Search SEE Pruning, Capture History, Log LMR | **Automated Elo Gauntlet (Level 6, no book) vs. SF 19 (2400 Elo):** `7.5 / 10` (`+7 =1 -2`) → **`2591 Elo`** (`1.10M NPS`, Avg Depth `9.03`) |
| **`v6` (Hybrid Quantized NNUE + SIMD128)** | **284 KB** | Adaptive `d=12..16` | Embedded **49.4 KB incremental `768->64->1` SCReLU NNUE**, **16-byte compact `TTEntry`**, **Staged TT-First search**, **`+simd128`**, runtime **Hash MB & Depth Cap** | **vs. SF 19 (2400 Elo):** **`8.0 / 10` UNDEFEATED (`+6 =4 -0`) → `2641 Elo`** (`1.43M NPS`) · **vs. SF 19 (2600 Elo):** **`5.0 / 10` (`+2 =6 -2`) → `2600 Elo`** · **Maxed (`64MB / d=16`):** held SF 19 Max even through Move 16 in a 62-move Ruy Lopez Open! |

---

### 5.2 Historic Draw: Level 10 (`🔥 Aggressive`) vs. Stockfish 19 (Muzio Gambit)
Playing White at **Level 10 (`🔥 Very Aggressive`)** against **Stockfish 19 (Skill Level 20 Max, Depth 15)**, our 143 KB engine sacrificed its `f3` Knight on Move 5 (`5. O-O!! gxf3 6. Qxf3`), infiltrated on `c7`, traded rooks, and pinned Stockfish's Bishop on `f8` with `32. Qb8!`, forcing Stockfish 19 to take a perpetual check draw on Move 42:

```pgn
[Event "RustWasm Level 10 Aggressive vs Stockfish 19"]
[White "RustWasm Level 10 (Very Aggressive — 143 KB Wasm)"]
[Black "Stockfish 19 (Skill 20 Max, Depth 15)"]
[Result "1/2-1/2"]
[Opening "King's Gambit Accepted: Muzio Gambit"]

1. e4 e5 2. f4 exf4 3. Nf3 g5 4. Bc4 g4 5. O-O gxf3 6. Qxf3 Qf6 7. e5 Qxe5 
8. d3 Bh6 9. Nc3 Ne7 10. Bd2 O-O 11. Rae1 Qd4+ 12. Rf2 Nbc6 13. Nb5 Qg7 
14. Bc3 Qg5 15. Nxc7 d5 16. Nxd5 Nxd5 17. Bxd5 Bd7 18. h3 Rae8 19. Re4 Ne5 
20. Bxe5 Rxe5 21. Bxb7 Ra5 22. a3 Rb8 23. Rb4 Rb5 24. Bc6 Rxb4 25. axb4 Bxc6 
26. Qxc6 Rxb4 27. Qc8+ Bf8 28. c3 Ra4 29. d4 Ra1+ 30. Rf1 Rxf1+ 31. Kxf1 h5 
32. Qb8 a5 33. Kf2 Qg3+ 34. Kg1 Qe3+ 35. Kh2 f3 36. gxf3 Qf2+ 37. Kh1 Qxf3+ 
38. Kh2 Qf2+ 39. Kh1 Qf1+ 40. Kh2 Qf2+ 41. Kh1 Qf1+ 42. Kh2 Qf2+ 1/2-1/2
```

---

### 5.3 Showcase Battle: Level 9 (`15.1 ACPL`) vs. Level 10 (`16.6 ACPL`)
In a 71-move head-to-head game evaluated move-by-move by **Stockfish 19**, **Level 9 (`Strongest Positional`)** achieved **`15.1 cp` ACPL** (`57.7%` exact Stockfish `#1` moves) and **Level 10 (`🔥 Very Aggressive`)** achieved **`16.6 cp` ACPL** (`61.4%` exact Stockfish `#1` moves), featuring Level 10's thematic exchange sacrifice `36...Rxf3!!` and Level 9's saving counter-sacrifice `64. Rxf5+!`:

```pgn
[Event "RustWasm Showcase: Level 9 Strongest vs Level 10 Aggressive"]
[White "RustWasm Level 9 (Strongest Positional — 15.1 ACPL)"]
[Black "RustWasm Level 10 (Very Aggressive — 16.6 ACPL)"]
[Result "1/2-1/2"]
[Opening "Ruy Lopez: Arkhangelsk / Modern Neo-Arkhangelsk"]

1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 6. Re1 b5 7. Bb3 O-O 
8. Nc3 Bc5 9. h3 Bb7 10. d3 h6 11. Nd5 Na5 12. Nxe5 Nxb3 13. axb3 Nxd5 
14. exd5 Qh4 15. Be3 Bd6 16. Nf3 Qh5 17. c4 Rae8 18. d4 Qf5 19. Nh4 Qf6 
20. Qg4 bxc4 21. bxc4 Bb4 22. Re2 d6 23. b3 Bc8 24. Qg3 Re4 25. Nf3 Rfe8 
26. Rd1 Bf5 27. Ra2 a5 28. Re2 Rb8 29. Rc1 Bg6 30. Ra2 Rbe8 31. Re2 Bh5 
32. c5 g6 33. Rec2 Rxe3 34. fxe3 Rxe3 35. cxd6 Bxd6 36. Qf2 Rxf3 37. gxf3 Bxf3 
38. Qe3 Bxd5 39. Rf2 Qh4 40. Rcf1 Kg7 41. Rf6 Bg3 42. R1f3 Bxf3 43. Rxf3 Bd6 
44. d5 f5 45. Qe8 Qd4+ 46. Kg2 Qd2+ 47. Kf1 Qd1+ 48. Kg2 h5 49. Qd7+ Kh6 
50. Qe8 Qa1 51. Qe2 Kh7 52. Rd3 Bc5 53. Rd1 Qc3 54. Rd3 Qc1 55. Qd1 Qg5+ 
56. Rg3 Qh4 57. Rf3 Qe4 58. Qd3 Qe5 59. Qd2 Kg8 60. Kf1 h4 61. Kg2 Kf7 
62. Kf1 Bb6 63. Qd3 Qh2 64. Rxf5+ Kg8 65. Rf6 Qg1+ 66. Ke2 Kg7 67. Qf3 Qh2+ 
68. Kd1 Qg1+ 69. Ke2 Qh2+ 70. Kd1 Qg1+ 71. Ke2 1/2-1/2
```

---

## 6. Installation, Building, and Running the Simulators

### Loading the Extension in Firefox
1. Open Firefox and navigate to `about:debugging#/runtime/this-firefox`.
2. Click **"Load Temporary Add-on..."**.
3. Select `/Users/mac/desktop/firefox-chess-engine/extension/manifest.json`.
4. Open an analysis or bot game on **Lichess.org** or **Chess.com**, or click the **♞ RustWasm Chess** toolbar icon to test any FEN in the popup sandbox.

### Rebuilding the WebAssembly Binary
```bash
cd /Users/mac/desktop/firefox-chess-engine
./build.sh
```

### Running the Unit Tests, NNUE Trainer & Stockfish 19 Simulators
```bash
# 1. Run unit tests (NNUE incremental sync, GM Book, Aggressive Book, Level 1, Mate-in-1, Search)
cargo test --manifest-path /Users/mac/desktop/firefox-chess-engine/engine/Cargo.toml -- --nocapture

# 2. Run Automated 10-Game Paired Elo Gauntlet vs Stockfish 19 (at 2400 or 2600 Elo, Level 6)
cargo run --manifest-path /Users/mac/desktop/firefox-chess-engine/engine/Cargo.toml --bin sim_gauntlet --release -- /tmp/stockfish/stockfish-macos-universal 2600 6

# 3. Retrain the NNUE: generate playout data, label your own FEN list (e.g. positions from PGNs), train
SF=/tmp/stockfish/stockfish-macos-universal; E=/Users/mac/desktop/firefox-chess-engine/engine
cargo run --manifest-path $E/Cargo.toml --bin train_nnue --release -- gen   $SF data_playout.txt 400000 10 1   # count depth seed
cargo run --manifest-path $E/Cargo.toml --bin train_nnue --release -- label $SF fens.txt data_games.txt 10    # one FEN per line
cat data_playout.txt data_games.txt > data.txt
cargo run --manifest-path $E/Cargo.toml --bin train_nnue --release -- train data.txt candidate.bin 40

# 3b. Check a candidate before installing it: eval accuracy, then an A/B match (A = current, B = candidate)
cargo run --manifest-path $E/Cargo.toml --bin evalfit  --release -- test_positions.txt - candidate.bin
cargo run --manifest-path $E/Cargo.toml --bin selfplay --release -- openings.txt 200 60000 4 - 40 candidate.bin 40

# 3c. Speed regression check (stdout must stay byte-identical for pure speed changes)
cargo run --manifest-path $E/Cargo.toml --bin bench --release > out.txt

# 4. Run a maximized match against Stockfish 19 (Skill Level 20 Max) [level=9, games=1, hashMb=64, softNodes=2500000]
cargo run --manifest-path /Users/mac/desktop/firefox-chess-engine/engine/Cargo.toml --bin sim_stockfish --release -- /tmp/stockfish/stockfish-macos-universal 9 1 64 2500000

# 5. Run internal Level 9 Strongest vs Level 10 Aggressive arena with Stockfish 19 ACPL evaluation
cargo run --manifest-path /Users/mac/desktop/firefox-chess-engine/engine/Cargo.toml --bin sim_aggressive --release -- /tmp/stockfish/stockfish-macos-universal
```

---

## License

MIT — see [LICENSE](LICENSE). Stockfish is not included: it is a separate GPLv3 program the training tools call to label positions. World Championship game scores in the training data come from [pgnmentor.com](https://www.pgnmentor.com/files.html).
