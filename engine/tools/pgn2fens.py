# pgn2fens.py <pgn_dir> <train_out> <test_out>: unique, not-in-check positions from every game's mainline.
# Games from the held-out events go to <test_out> only (and their positions are kept out of <train_out>).
import chess, chess.pgn, glob, os, sys
HELD_OUT = {"WorldChamp2021.pgn", "WorldChamp2023.pgn", "WorldChamp2024.pgn"}
seen, train, test, games, bad = set(), [], [], 0, 0
for path in sorted(glob.glob(os.path.join(sys.argv[1], "*.pgn")), key=lambda p: os.path.basename(p) in HELD_OUT):
    held = os.path.basename(path) in HELD_OUT
    with open(path, encoding="latin-1") as f:
        while (g := chess.pgn.read_game(f)) is not None:
            if g.errors or g.headers.get("FEN") or g.headers.get("Variant"):
                bad += 1; continue
            games += 1; b = g.board()
            for mv in g.mainline_moves():
                b.push(mv)
                key = " ".join(b.fen().split()[:4])
                if b.is_check() or b.is_game_over() or key in seen:
                    continue
                seen.add(key)
                (test if held else train).append(b.fen())
open(sys.argv[2], "w").write("\n".join(train) + "\n"); open(sys.argv[3], "w").write("\n".join(test) + "\n")
print(f"games {games} skipped {bad} | train positions {len(train)} | held-out positions {len(test)}")
