//! RustWasm chess engine: bitboard move generation, PVS search and a hybrid NNUE + hand-crafted
//! evaluation, compiled to WebAssembly for the Firefox extension (see `wasm.rs`) and natively for the tools.

mod board;
mod book;
mod eval;
mod nnue;
mod search;
mod tables;
mod types;
mod wasm;

pub use board::Board;
pub use nnue::{NnueNet, NNUE_HIDDEN};
pub use search::Searcher;
pub use tables::Tables;
pub use types::{Move, MoveList, BISHOP, BLACK, KING, KNIGHT, PAWN, QUEEN, ROOK, WHITE};

#[cfg(test)]
mod tests {
    use crate::{board::*, search::*, tables::*, types::*};

    #[test]
    fn test_branchless_ray_sentinels() {
        // ray_positive/ray_negative rely on these corner rays being empty.
        let t = Tables::new();
        for d in [DIR_N, DIR_E, DIR_NE, DIR_NW] { assert_eq!(t.rays[d][63], 0); }
        for d in [DIR_S, DIR_W, DIR_SE, DIR_SW] { assert_eq!(t.rays[d][0], 0); }
    }

    #[test]
    fn test_opening_book_and_search() {
        let mut s = Searcher::new();
        println!("Compiled GM Opening Book entries: {}", s.opening_book.len());
        assert!(s.opening_book.len() > 150);

        // Test book hit on startpos
        let res_book = s.search_position(
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            6,
        );
        println!("Startpos (Book): {}", res_book);
        assert_eq!(s.best_move.to_uci(), "e2e4");

        // Test raw search without book
        s.use_book = false;
        let res_search = s.search_position(
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            6,
        );
        println!("Startpos (Search): {}", res_search);
        assert!(s.completed_depth >= 6);
    }

    #[test]
    fn test_mate_in_one() {
        let mut s = Searcher::new();
        let res = s.search_position(
            "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
            4,
        );
        println!("Scholar's mate search: {}", res);
        assert_eq!(s.best_move.to_uci(), "h5f7");
        assert!(s.best_score > MATE_SCORE - 10);
    }

    #[test]
    fn test_level_1_1000_elo_mode() {
        let mut s = Searcher::new();
        let res = s.search_position(
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            1,
        );
        println!("Level 1 (~1000 Elo) startpos: {}", res);
        assert_eq!(s.completed_depth, 1);
        assert!(s.pv_string.contains("~1000 Elo Mode"));
    }

    #[test]
    fn test_level_10_aggressive_mode() {
        let mut s = Searcher::new();
        // After 1.e4 e5, Level 10 Aggressive Mode should play the King's Gambit (2.f4!) from its Aggressive Gambit Book
        let res = s.search_position(
            "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
            10,
        );
        println!("Level 10 (Aggressive Mode) after 1.e4 e5: {}", res);
        assert_eq!(s.best_move.to_uci(), "f2f4");
        assert!(s.pv_string.contains("Aggressive Gambit Book"));
    }

    #[test]
    fn test_nnue_eval_and_incremental_sync() {
        let tables = Tables::new();
        let start = Board::from_fen(
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            &tables,
        )
        .unwrap();
        let start_nnue = start.evaluate_nnue(&tables);
        println!("Startpos NNUE eval: {} cp", start_nnue);
        assert!(start_nnue.abs() < 180, "Startpos NNUE eval too skewed: {}", start_nnue);

        // White up a Queen
        let up_q = Board::from_fen(
            "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            &tables,
        )
        .unwrap();
        let up_q_nnue = up_q.evaluate_nnue(&tables);
        println!("White up a Queen NNUE eval: {} cp", up_q_nnue);
        assert!(up_q_nnue > 300, "Up-Queen NNUE eval too low: {}", up_q_nnue);

        // Verify incremental accumulator stays 100% bit-exact after moves + captures + castling
        // (quiet moves, captures, castling, en passant): delta-updated == recomputed from scratch
        let mut b = start;
        let mut acc = b.nnue_refresh(&tables);
        let moves = ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "e1g1", "f6e4", "d2d4", "d7d5", "d4e5", "f7f5", "e5f6"];
        for uci in moves {
            let m = b
                .legal_moves(&tables)
                .into_iter()
                .find(|mv| mv.to_uci() == uci)
                .expect(uci);
            b = b.make_move(m, &tables).unwrap();
            let prev = acc;
            apply_delta(&mut acc, &prev, &b.nnue_delta, &tables);
            assert_eq!(acc, b.nnue_refresh(&tables), "NNUE delta drifted after {uci}");
        }
    }
}
