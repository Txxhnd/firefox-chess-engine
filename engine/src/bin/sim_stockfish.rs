use chess_engine_wasm::{Board, Move, Searcher, BISHOP, BLACK, KING, KNIGHT, PAWN, QUEEN, ROOK, WHITE};
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};

struct StockfishProcess {
    child: std::process::Child,
    stdin: std::process::ChildStdin,
    stdout: BufReader<std::process::ChildStdout>,
}

impl StockfishProcess {
    fn new(path: &str) -> Self {
        let mut child = Command::new(path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("Failed to spawn Stockfish binary");
        let stdin = child.stdin.take().unwrap();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        let mut sf = StockfishProcess { child, stdin, stdout };
        sf.send("uci");
        sf.wait_for("uciok");
        sf.send("setoption name Threads value 2");
        sf.send("setoption name Hash value 64");
        sf.send("setoption name Skill Level value 20");
        sf.send("isready");
        sf.wait_for("readyok");
        sf
    }

    fn send(&mut self, cmd: &str) {
        writeln!(self.stdin, "{}", cmd).unwrap();
        self.stdin.flush().unwrap();
    }

    fn wait_for(&mut self, token: &str) -> String {
        let mut line = String::new();
        let mut last_info = String::new();
        loop {
            line.clear();
            let n = self.stdout.read_line(&mut line).unwrap();
            if n == 0 {
                break;
            }
            let trimmed = line.trim();
            if trimmed.starts_with("info ") && trimmed.contains(" score ") {
                last_info = trimmed.to_string();
            }
            if trimmed.starts_with(token) {
                return format!("{}\n{}", last_info, trimmed);
            }
        }
        String::new()
    }

    fn new_game(&mut self) {
        self.send("ucinewgame");
        self.send("isready");
        self.wait_for("readyok");
    }

    fn best_move(&mut self, fen: &str, depth: u8, movetime_ms: u64) -> (String, String) {
        self.send(&format!("position fen {}", fen));
        if movetime_ms > 0 {
            self.send(&format!("go movetime {}", movetime_ms));
        } else {
            self.send(&format!("go depth {}", depth));
        }
        let out = self.wait_for("bestmove");
        let mut info_eval = String::from("?");
        let mut bm = String::new();
        for l in out.lines() {
            if l.starts_with("info ") {
                if let Some(idx) = l.find("score ") {
                    let rest = &l[idx + 6..];
                    let parts: Vec<&str> = rest.split_whitespace().collect();
                    if parts.len() >= 2 {
                        info_eval = format!("{} {}", parts[0], parts[1]);
                    }
                }
            } else if l.starts_with("bestmove ") {
                let parts: Vec<&str> = l.split_whitespace().collect();
                if parts.len() >= 2 {
                    bm = parts[1].to_string();
                }
            }
        }
        (bm, info_eval)
    }
}

impl Drop for StockfishProcess {
    fn drop(&mut self) {
        let _ = self.send("quit");
        let _ = self.child.wait();
    }
}

fn sq_name(sq: usize) -> String {
    let f = (b'a' + (sq % 8) as u8) as char;
    let r = (b'1' + (sq / 8) as u8) as char;
    format!("{}{}", f, r)
}

fn move_to_san(board: &Board, m: Move, searcher: &Searcher) -> String {
    let flags = m.flags();
    if flags == 2 {
        return "O-O".to_string();
    }
    if flags == 3 {
        return "O-O-O".to_string();
    }

    let from = m.from();
    let to = m.to();
    let piece = board.mailbox[from] as usize;
    let is_cap = m.is_capture();

    let mut san = String::new();
    if piece == PAWN {
        if is_cap {
            san.push((b'a' + (from % 8) as u8) as char);
        }
    } else {
        let p_char = match piece {
            KNIGHT => 'N',
            BISHOP => 'B',
            ROOK => 'R',
            QUEEN => 'Q',
            KING => 'K',
            _ => '?',
        };
        san.push(p_char);

        // Disambiguation
        let legal = board.legal_moves(&searcher.tables);
        let mut same_dest = Vec::new();
        for &other in &legal {
            if other != m && other.to() == to && (board.mailbox[other.from()] as usize) == piece {
                same_dest.push(other.from());
            }
        }
        if !same_dest.is_empty() {
            let same_file = same_dest.iter().any(|&sq| (sq % 8) == (from % 8));
            let same_rank = same_dest.iter().any(|&sq| (sq / 8) == (from / 8));
            if !same_file {
                san.push((b'a' + (from % 8) as u8) as char);
            } else if !same_rank {
                san.push((b'1' + (from / 8) as u8) as char);
            } else {
                san.push_str(&sq_name(from));
            }
        }
    }

    if is_cap {
        san.push('x');
    }
    san.push_str(&sq_name(to));

    if m.is_promotion() {
        san.push('=');
        let promo_ch = match m.promo_piece() {
            KNIGHT => 'N',
            BISHOP => 'B',
            ROOK => 'R',
            _ => 'Q',
        };
        san.push(promo_ch);
    }

    if let Some(next_b) = board.make_move(m, &searcher.tables) {
        let in_chk = next_b.in_check(next_b.side, &searcher.tables);
        if in_chk {
            if next_b.legal_moves(&searcher.tables).is_empty() {
                san.push('#');
            } else {
                san.push('+');
            }
        }
    }

    san
}

fn main() {
    let sf_path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "/tmp/stockfish/stockfish-macos-universal".to_string());

    println!("========================================================================");
    println!("  SIMULATING GAMES: RustWasm vs. Stockfish 19");
    println!("========================================================================\n");

    let mut sf = StockfishProcess::new(&sf_path);

    // 3 Games pitting Level 10 (🔥 Very Aggressive Mode) against Stockfish 19 (Skill 20 Max):
    // Game 1: RustWasm Level 10 Aggressive (White) vs. Stockfish 19 (Black) — Open Start
    // Game 2: Stockfish 19 (White) vs. RustWasm Level 10 Aggressive (Black) — King's Indian Mar del Plata Attack
    // Game 3: RustWasm Level 10 Aggressive (White) vs. Stockfish 19 (Black) — Evans Gambit (1.e4 e5 2.Nf3 Nc6 3.Bc4 Bc5)
    let games = [
        (
            "Game 1: RustWasm (White) vs. Stockfish 19 (Black) — Open Start",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            WHITE,
            1usize,
        ),
        (
            "Game 2: Stockfish 19 (White) vs. RustWasm (Black) — King's Indian Mar del Plata",
            "rnbq1rk1/ppp1ppbp/3p1np1/8/2PPP3/2N2N2/PP2BPPP/R1BQK2R b KQ - 3 6",
            BLACK,
            6usize,
        ),
        (
            "Game 3: RustWasm (White) vs. Stockfish 19 (Black) — Evans Gambit",
            "r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
            WHITE,
            4usize,
        ),
        (
            "Game 4: Stockfish 19 (White) vs. RustWasm (Black) — Open Start",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            BLACK,
            1usize,
        ),
        (
            "Game 5: RustWasm (White) vs. Stockfish 19 (Black) — Sicilian Najdorf",
            "rnbqkb1r/1p2pppp/p2p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 0 6",
            WHITE,
            6usize,
        ),
    ];

    let cli_args: Vec<String> = std::env::args().collect();
    let rust_depth: u8 = cli_args.get(2).and_then(|s| s.parse().ok()).unwrap_or(9);
    let max_games: usize = cli_args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1);
    let hash_mb: u32 = cli_args.get(4).and_then(|s| s.parse().ok()).unwrap_or(64);
    let soft_nodes: u64 = cli_args.get(5).and_then(|s| s.parse().ok()).unwrap_or(2_500_000);
    let sf_depth = 15; // used only when no movetime is given
    let sf_movetime_ms: u64 = cli_args.get(6).and_then(|s| s.parse().ok()).unwrap_or(0); // >0 = full strength, fixed time

    for (g_idx, (title, start_fen, rust_color, start_fullmove)) in games.iter().take(max_games).enumerate() {
        println!("------------------------------------------------------------------------");
        println!("{} [v6 Hybrid NNUE, Level {}, MAXED]", title, rust_depth);
        println!("Start FEN: {}", start_fen);
        println!("RustWasm Level: {} ({} MB Hash, {}k soft nodes, Depth Cap 16) | Stockfish 19: Skill 20 (Max), {}", rust_depth, hash_mb, soft_nodes / 1000,
            if sf_movetime_ms > 0 { format!("{} ms/move", sf_movetime_ms) } else { format!("Depth {}", sf_depth) });
        println!("------------------------------------------------------------------------");

        sf.new_game();
        let mut searcher = Searcher::new();
        searcher.set_hash_mb(hash_mb);
        searcher.set_depth_cap(16);
        searcher.custom_soft_nodes = soft_nodes;
        let mut board = Board::from_fen(start_fen, &searcher.tables).unwrap();
        searcher.game_history.push(board.hash);
        let mut fullmove = *start_fullmove;
        let mut pgn_moves: Vec<String> = Vec::new();
        let mut current_move_pair = String::new();
        let mut history_hashes = vec![board.hash];
        let result_str;
        let termination_reason;

        loop {
            let legal = board.legal_moves(&searcher.tables);
            if legal.is_empty() {
                if board.in_check(board.side, &searcher.tables) {
                    if board.side == WHITE {
                        result_str = "0-1";
                        termination_reason = "Black wins by Checkmate";
                    } else {
                        result_str = "1-0";
                        termination_reason = "White wins by Checkmate";
                    }
                } else {
                    result_str = "1/2-1/2";
                    termination_reason = "Draw by Stalemate";
                }
                break;
            }

            if board.halfmove >= 100 {
                result_str = "1/2-1/2";
                termination_reason = "Draw by 50-move rule";
                break;
            }

            let rep_count = history_hashes.iter().filter(|&&h| h == board.hash).count();
            if rep_count >= 3 {
                result_str = "1/2-1/2";
                termination_reason = "Draw by Threefold Repetition";
                break;
            }

            if fullmove > 140 {
                result_str = "1/2-1/2";
                termination_reason = "Move limit (140 moves) reached";
                break;
            }

            let fen = board.to_fen(fullmove);
            let is_rust_turn = board.side == *rust_color;

            let (chosen_uci, eval_note) = if is_rust_turn {
                searcher.search_position(&fen, rust_depth);
                let uci = searcher.best_move.to_uci();
                let cp = searcher.best_score;
                let note = format!(
                    "RustWasm v6 d={}/{} eval={:+}cp nodes={} tt={}%",
                    searcher.completed_depth,
                    searcher.seldepth,
                    cp,
                    searcher.nodes,
                    searcher.tt_fill_pct()
                );
                (uci, note)
            } else {
                let (uci, sf_eval) = sf.best_move(&fen, sf_depth, sf_movetime_ms);
                let note = format!("Stockfish19 eval={}", sf_eval);
                (uci, note)
            };

            let (next_b, mv) = match board.apply_uci(&chosen_uci, &searcher.tables) {
                Some(pair) => pair,
                None => {
                    println!("Illegal/fallback move {} on FEN {}", chosen_uci, fen);
                    let fallback = legal[0];
                    (board.make_move(fallback, &searcher.tables).unwrap(), fallback)
                }
            };

            let san = move_to_san(&board, mv, &searcher);
            if board.side == WHITE {
                current_move_pair = format!("{}. {}", fullmove, san);
            } else {
                if current_move_pair.is_empty() {
                    current_move_pair = format!("{}... {}", fullmove, san);
                } else {
                    current_move_pair.push_str(&format!(" {}", san));
                }
                pgn_moves.push(current_move_pair.clone());
                current_move_pair.clear();
                fullmove += 1;
            }

            println!(
                "  Move {:>3} ({}): {:<7} [UCI: {:<5}] | {}",
                fullmove,
                if board.side == WHITE { "W" } else { "B" },
                san,
                mv.to_uci(),
                eval_note
            );

            board = next_b;
            history_hashes.push(board.hash);
            searcher.game_history.push(board.hash);
        }

        if !current_move_pair.is_empty() {
            pgn_moves.push(current_move_pair);
        }

        println!("\nResult of Game {}: {} ({})", g_idx + 1, result_str, termination_reason);
        println!("Final FEN: {}", board.to_fen(fullmove));
        println!("PGN:\n{} {}\n", pgn_moves.join(" "), result_str);
    }
}
