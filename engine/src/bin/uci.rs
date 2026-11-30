// Minimal UCI front end, so the engine runs in chess GUIs and as an external opponent in `selfplay`
// (which is how nets with different hidden sizes are compared: one binary per net).
// Options: Level (1-10, as in the extension), Hash (MB), Nodes (soft node budget per move, 0 = level default),
// OwnBook (embedded opening books, default true).
// `go nodes N` overrides Nodes for that move. Time controls are ignored: search is node-budgeted.
use chess_engine_wasm::{Board, Searcher, NNUE_HIDDEN, WHITE};
use std::io::{BufRead, Write};

const START: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

fn main() {
    let mut s = Searcher::new();
    let (mut level, mut nodes, mut hash_mb, mut own_book) = (9u8, 0u64, 0u32, true);
    let mut board = Board::from_fen(START, &s.tables).unwrap();
    let mut fullmove = 1usize;
    let out = std::io::stdout();
    let mut out = out.lock();

    for line in std::io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        let t: Vec<&str> = line.split_whitespace().collect();
        match t.first().copied() {
            Some("uci") => {
                writeln!(out, "id name RustWasm v8 (NNUE 768-{}-1)", NNUE_HIDDEN).unwrap();
                writeln!(out, "id author RustWasm").unwrap();
                writeln!(out, "option name Level type spin default 9 min 1 max 10").unwrap();
                writeln!(out, "option name Hash type spin default 6 min 2 max 64").unwrap();
                writeln!(out, "option name Nodes type spin default 0 min 0 max 100000000").unwrap();
                writeln!(out, "option name OwnBook type check default true").unwrap();
                writeln!(out, "uciok").unwrap();
            }
            Some("isready") => writeln!(out, "readyok").unwrap(),
            Some("setoption") => {
                // setoption name <Name> value <v>
                let name = t.iter().skip_while(|w| **w != "name").nth(1).map(|w| w.to_ascii_lowercase());
                let raw = t.iter().skip_while(|w| **w != "value").nth(1).copied();
                if name.as_deref() == Some("ownbook") {
                    own_book = raw != Some("false");
                    s.use_book = own_book;
                }
                let value = raw.and_then(|v| v.parse::<u64>().ok());
                match (name.as_deref(), value) {
                    (Some("level"), Some(v)) => level = v.clamp(1, 10) as u8,
                    (Some("nodes"), Some(v)) => nodes = v,
                    (Some("hash"), Some(v)) => {
                        hash_mb = v as u32;
                        s.set_hash_mb(hash_mb);
                    }
                    _ => {}
                }
            }
            Some("ucinewgame") => {
                s = Searcher::new();
                s.use_book = own_book;
                if hash_mb > 0 {
                    s.set_hash_mb(hash_mb);
                }
            }
            Some("position") => {
                let moves_at = t.iter().position(|w| *w == "moves");
                let fen = match t.get(1).copied() {
                    Some("fen") => t[2..moves_at.unwrap_or(t.len())].join(" "),
                    _ => START.to_string(),
                };
                let Some(b) = Board::from_fen(&fen, &s.tables) else {
                    writeln!(out, "info string invalid fen").unwrap();
                    continue;
                };
                board = b;
                fullmove = fen.split_whitespace().nth(5).and_then(|n| n.parse().ok()).unwrap_or(1);
                s.game_history.clear();
                s.game_history.push(board.hash);
                for mv in moves_at.map_or(&t[0..0], |i| &t[i + 1..]) {
                    match board.apply_uci(mv, &s.tables) {
                        Some((next, _)) => {
                            if board.side != WHITE {
                                fullmove += 1;
                            }
                            board = next;
                            s.game_history.push(board.hash);
                        }
                        None => {
                            writeln!(out, "info string illegal move {}", mv).unwrap();
                            break;
                        }
                    }
                }
            }
            Some("go") => {
                let go_nodes = t.iter().position(|w| *w == "nodes").and_then(|i| t.get(i + 1)?.parse().ok());
                s.custom_soft_nodes = go_nodes.unwrap_or(nodes);
                s.search_position(&board.to_fen(fullmove), level);
                let score = s.best_score;
                let score_str = if score.abs() > 29000 - 100 {
                    let plies = 29000 - score.abs();
                    format!("mate {}", if score > 0 { (plies + 1) / 2 } else { -(plies + 1) / 2 })
                } else {
                    format!("cp {}", score)
                };
                writeln!(out, "info depth {} seldepth {} score {} nodes {} pv {}", s.completed_depth, s.seldepth, score_str, s.nodes, s.pv_string).unwrap();
                writeln!(out, "bestmove {}", s.best_move.to_uci()).unwrap();
            }
            Some("quit") => break,
            _ => {}
        }
        out.flush().unwrap();
    }
}
