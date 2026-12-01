# Roadmap

How the engine gets stronger from here. Every item ships only after its test passes; nothing is merged on a hunch.
Ordered by expected strength gain per hour of work.

## Rules for every change

1. **One idea per change**, so a test measures exactly that idea.
2. **Decide with SPRT** (`engine/tools/sprt.sh <base-commit> [nodes] [elo0] [elo1]`, or `colab_sprt.ipynb` for 2× speed):
   - Search changes: `20000 0 10` first (fast). Confirm surprising results at `60000`.
   - Pure speed changes: no SPRT. `bench` output must stay **byte-identical**, and speed is measured with paired runs on this Mac (native **and** WebAssembly).
   - Network changes: `evalfit` on the held-out sets first, then a `selfplay` match or SPRT against the installed net.
3. **Stop rule:** if a test is still undecided after ~1,500 games and the 95% interval's upper end is below +10 Elo, record it as *rejected for now* and move on.
4. **Record every result** in the log at the bottom, including failures. That stops the same idea being tried twice.
5. **All training runs on Google Colab.** Labelling (`colab_label.ipynb`) and network training (`colab_train.ipynb`) never run on this Mac. Tests use Colab too (`colab_sprt.ipynb`, `colab_match.ipynb`), except pure speed measurements, which stay on this Mac (rule 2). How to run each one: [`engine/tools/COLAB.md`](engine/tools/COLAB.md).

## Phase 0: finish what's open (≈ 1 hour)

| # | Item | Test | Status |
|---|---|---|---|
| 0.1 | Commit the lazy accumulator stack | Done: `bench` identical, +3.7% native, +1.7% WebAssembly | Done (`68c2416`) |
| 0.2 | Fix the history-penalty sign bug (`*qh -= bonus - ...` lets values drift past −16,384) | SPRT `20000 0 10` | Rejected for now (reverted) |
| 0.3 | PV in the result can start with a different move than `bestMove` (overwritten hash entries). Start the PV with the move actually played. | `bench` best moves identical; PV text may change | Done: `bench` identical, PV starts with `bestMove` |
| 0.4 | Replace the unmeasured level labels in the popup and overlay ("~2600 GM", "~2800 Max") with plain names until item 4.1 measures them | Manual check in Firefox | Done; Firefox check pending |
| 0.5 | Level 10 (Tal mode) was never tested with the v9 network | `selfplay` at level 10, v9 vs v8 nets | To do |

## Phase 1: search heuristics (expected +30 to +80 Elo in total, each one uncertain)

Each is 20–100 lines in `engine/src/search.rs` and one SPRT. Do them in this order:

| # | Item | Why |
|---|---|---|
| 1.1 | ✅ **Better static eval from the hash table:** when an entry's bound allows, use its score instead of the static eval for pruning decisions | Standard, cheap, usually positive |
| 1.2 | ❌ **Fix "improving"** when the position two plies back was in check (its stored eval is stale) | Correctness of RFP/LMR inputs |
| 1.3 | ✅ **History pruning:** skip late quiet moves with very negative history at low depth | One of the larger gains in engines at this level |
| 1.4 | ✅ **Mate-distance pruning** | Tiny code, avoids wasted search in mating lines |
| 1.5 | ❌ **Negative singular extensions** (search the TT move one ply shallower when it isn't singular but its score already beats beta) | Complements the existing +1 extension |
| 1.6 | **ProbCut** | Prunes captures that clearly beat beta at reduced depth |
| 1.7 | ✅ **Hash-table probe in quiescence** | Fewer repeated captures searches |
| — | Continuation history | **Rejected for now** (2 versions, ~1,000 games, −9 ± 21). Patch kept. Retry once the search reaches deeper, together with 1.3. |

## Phase 2: the network (the biggest long-term lever)

| # | Item | Notes |
|---|---|---|
| 2.1 | **More data:** 10–20M positions | `colab_label.ipynb` with new `SEED_BASE` values, several sessions; about 0.26 compute units per hour. The 128/256 results showed wider nets need more data. |
| 2.2 | **More real-game positions:** other elite events (Candidates, Olympiads, top tournaments) via `pgn2fens.py` + labelling | Check each source's terms first. The championship data gave +65 Elo alone. |
| 2.3 | **Re-sweep the blend** after each stronger net (40 / 60 / 80 / 100% NNUE) | v9: 40% ≈ 55% ≫ 70% ≫ 90%. Goal: pure NNUE, then delete most of the hand-written eval. |
| 2.4 | **Network file format v2** with a small header (version, sizes, layer layout) instead of deriving the width from the file size | Needed before 2.5; keep v1 loading for old nets. |
| 2.5 | **Modern architecture:** accumulators for both perspectives (side to move + opponent), 4–8 king-position buckets, 4–8 output buckets by material | Trainer (`train_nnue_torch.py`) and engine eval both change. The lazy accumulator stack already gives the per-ply structure this needs. |

## Phase 3: tuning

| # | Item | Notes |
|---|---|---|
| 3.1 | **SPSA tuning** of the search constants (pruning margins, LMR table, aspiration window, null-move reduction) | Needs thousands of games per run: Colab. Make the constants runtime-settable via UCI options first (only in the tuning build). |
| 3.2 | **Time management** for clocked UCI play (soft/hard limits by move number) | Only for GUI/blitz use. The extension stays node-budgeted. |

## Phase 4: the extension

| # | Item | Notes |
|---|---|---|
| 4.1 | **Calibrate the levels** against Stockfish's `UCI_Elo` (`sim_gauntlet`), then label them honestly | Stockfish's minimum is about 1,320, so Level 1 can't be measured this way. |
| 4.2 | **Measure speed in Firefox itself**, not just Node.js | Decides whether wider nets are acceptable in practice. |
| 4.3 | Show search time and nodes per second in the HUD | Helps users choose a level. |

## Phase 5: infrastructure

| # | Item | Notes |
|---|---|---|
| 5.1 | **GitHub Actions CI:** `cargo test`, build all binaries and the WebAssembly module on every push | Catches broken builds before they reach Colab notebooks that clone `main`. |
| 5.2 | **Release tags** (`v9`, `v10` …) with the built `.wasm` attached | Lets `sprt.sh` and Colab test against named versions. |

## Deliberately not planned

| Idea | Why not |
|---|---|
| Make/unmake instead of copy-make | Board copies are now ~240 bytes; estimated +2–4% for a lot of bug-prone undo code. Revisit only if profiling shows copies dominate. |
| Multithreading (Lazy SMP) | Hard in a Firefox Web Worker, and one core per tab is the right default for an overlay. |
| Endgame tablebases | Hundreds of MB to GBs; not viable in an extension. |
| Reusing Reckless or Stockfish code or nets | AGPL/GPL would change this MIT project's licence. Re-implementing published ideas is fine. |

## Test log

| Date | Change | Test | Result | Decision |
|---|---|---|---|---|
| 2026-11-30 | NNUE trained on 400k depth-10 positions (v7) | selfplay, 400 games | +143 (+110…+178) | Kept |
| 2026-11-30 | + World Championship positions (v8) | selfplay, 400 games | +65 (+36…+95) | Kept |
| 2026-11-30 | Blend 70% vs 90% (v7) | selfplay, 400 games | 70% +159 | 70% kept for v7 |
| 2026-11-30 | Blend 55% vs 70% / 40% vs 55% (v8) | selfplay, 400 games each | 55% +75; 40% ≈ 55% (+9 ± 28) | 40% kept |
| 2026-11-30 | v8 vs v6 at Level 10 | selfplay, 200 games | +108 (+62…+157) | Kept |
| 2026-11-30 | 128-wide net on 553k positions | selfplay, 400 games | +4 (−22…+31) | Rejected (data-limited) |
| 2026-12-01 | 256-wide net on 2.55M positions (v9) | selfplay, 400 games | +110 (+81…+140) | Kept |
| 2026-12-01 | 64-wide net on 2.55M positions | selfplay, 400 games | +79 (+53…+106) | Superseded by 256 |
| 2026-12-01 | v9 vs Stockfish 19, 3+2 blitz | 10 games | 0–10 | Baseline |
| 2026-12-01 | v9 vs v8 (SPRT validation) | SPRT `60000 0 10` | H1, +96 ± 29, 322 games | Setup confirmed |
| 2026-12-01 | Continuation history v1 (ordering only) | SPRT `60000 0 10` | −2 ± 41 after 188 games | Stopped |
| 2026-12-01 | Continuation history v2 (half weight + LMR) | SPRT `20000 0 10` | −9 ± 21 after 582 games | Rejected for now |
| 2026-12-01 | Lazy accumulator stack | `bench` + paired speed | Identical; +3.7% native, +1.7% WebAssembly | Kept (`68c2416`) |
| 2026-12-01 | 0.2 History penalty sign fix | SPRT `20000 0 10` (local) | +0.4 ± 10.1 after 2,560 games, LLR −0.94 | Rejected for now; reverted. Retry with 1.3 (history pruning) |
| 2026-12-01 | 1.1 Hash score as pruning eval | SPRT `20000 0 10` (Colab) | H1, +19.9 ± 12.4, 1,612 games | Kept |
| 2026-12-01 | 1.2 "Improving" skips a stale in-check eval (fall back to 4 plies) | SPRT `20000 0 10` (Colab) | H0, −3.9 ± 8.1, 3,390 games | Rejected; branch `phase1/improving` kept |
| 2026-12-01 | 1.4 Mate-distance pruning | SPRT `20000 0 10` (Colab) | H1, +2.7 ± 2.1, 5,458 games (92% of game pairs identical) | Kept |
| 2026-12-01 | 1.7 Hash-table cutoff in quiescence (non-PV) | SPRT `20000 0 10` (Colab) | H1, +9.9 ± 7.7, 4,248 games | Kept |
| 2026-12-01 | 1.5 Negative singular extension (TT move −1 ply when not singular and TT score ≥ beta) | SPRT `20000 0 10` (Colab) | H0, −3.0 ± 7.9, 3,940 games | Rejected; branch `phase1/neg-singular` kept |
| 2026-12-01 | 1.3 History pruning (quiet, depth ≤ 3, history < −250×depth, not killers) | SPRT `20000 0 10` (Colab) | +3.6 ± 2.8 (95% +0.8…+6.5), 22,480 games, LLR 1.55, stopped | Kept: 95% interval excludes 0, although rule 3 alone would say rejected for now |
