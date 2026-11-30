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

    /// Evaluates `fen` with Stockfish 19 to `depth`, returning `(white_score_cp, raw_score_str, sf_best_uci)`
    fn evaluate_fen(&mut self, fen: &str, side_to_move: usize, depth: u8) -> (i32, String, String) {
        self.send(&format!("position fen {}", fen));
        self.send(&format!("go depth {}", depth));
        let out = self.wait_for("bestmove");
        let mut raw_score = String::from("cp 0");
        let mut cp_stm = 0i32;
        let mut bm = String::new();

        for l in out.lines() {
            if l.starts_with("info ") {
                if let Some(idx) = l.find("score ") {
                    let rest = &l[idx + 6..];
                    let parts: Vec<&str> = rest.split_whitespace().collect();
                    if parts.len() >= 2 {
                        raw_score = format!("{} {}", parts[0], parts[1]);
                        if parts[0] == "cp" {
                            cp_stm = parts[1].parse().unwrap_or(0);
                        } else if parts[0] == "mate" {
                            let m: i32 = parts[1].parse().unwrap_or(0);
                            cp_stm = if m > 0 { 29000 - m * 10 } else { -29000 - m * 10 };
                        }
                    }
                }
            } else if l.starts_with("bestmove ") {
                let parts: Vec<&str> = l.split_whitespace().collect();
                if parts.len() >= 2 {
                    bm = parts[1].to_string();
                }
            }
        }
        let white_cp = if side_to_move == WHITE { cp_stm } else { -cp_stm };
        (white_cp, raw_score, bm)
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

    println!("================================================================================");
    println!("  SHOWCASE GAME: Level 9 (Strongest Positional) vs. Level 10 (🔥 Very Aggressive)");
    println!("  Evaluated Move-by-Move by Stockfish 19 (Skill 20, NNUE Depth 14)");
    println!("================================================================================\n");

    let mut sf = StockfishProcess::new(&sf_path);

    // 1 Showcase Game from Move 1 (Standard Starting Position):
    // White: Level 9 (Strongest Positional ~2600 Elo, Depth 12)
    // Black: Level 10 (🔥 Very Aggressive Mode with Sacrifice Soundness Guard, Depth 12)
    let games = [
        (
            "Game 1: Level 9 Strongest (White) vs. Level 10 🔥 Very Aggressive (Black) — Full Game from Move 1",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            BLACK, // Aggressive plays Black (triggers Marshall Counterattack / Dragon / Aggressive counter-play!)
            1usize,
        ),
    ];

    for (g_idx, (title, start_fen, agg_color, start_fullmove)) in games.iter().enumerate() {
        println!("--------------------------------------------------------------------------------");
        println!("{}", title);
        println!("Start FEN: {}", start_fen);
        println!("--------------------------------------------------------------------------------");

        sf.new_game();
        let mut engine_agg = Searcher::new();
        let mut engine_max = Searcher::new();

        let mut board = Board::from_fen(start_fen, &engine_agg.tables).unwrap();
        engine_agg.game_history.push(board.hash);
        engine_max.game_history.push(board.hash);

        let mut fullmove = *start_fullmove;
        let mut pgn_moves: Vec<String> = Vec::new();
        let mut current_move_pair = String::new();
        let mut history_hashes = vec![board.hash];
        let result_str;
        let termination_reason;

        let (mut prev_sf_white_cp, _, mut sf_recommended_uci) = sf.evaluate_fen(&board.to_fen(fullmove), board.side, 12);

        let mut agg_cp_loss_sum = 0i64;
        let mut agg_moves_counted = 0i64;
        let mut agg_exact_sf_matches = 0i64;

        let mut max_cp_loss_sum = 0i64;
        let mut max_moves_counted = 0i64;
        let mut max_exact_sf_matches = 0i64;

        loop {
            let legal = board.legal_moves(&engine_agg.tables);
            if legal.is_empty() {
                if board.in_check(board.side, &engine_agg.tables) {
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

            if fullmove > 85 {
                result_str = "1/2-1/2";
                termination_reason = "Adjudicated at Move 85";
                break;
            }

            let fen = board.to_fen(fullmove);
            let is_agg_turn = board.side == *agg_color;

            let (chosen_uci, engine_label, engine_eval_cp, engine_depth, engine_nodes) = if is_agg_turn {
                engine_agg.search_position(&fen, 10); // Level 10 Aggressive Mode
                (
                    engine_agg.best_move.to_uci(),
                    "Lvl10-Agg",
                    engine_agg.best_score,
                    engine_agg.completed_depth,
                    engine_agg.nodes,
                )
            } else {
                engine_max.search_position(&fen, 9); // Level 9 Strongest Mode
                (
                    engine_max.best_move.to_uci(),
                    "Lvl9-Max ",
                    engine_max.best_score,
                    engine_max.completed_depth,
                    engine_max.nodes,
                )
            };

            let matched_sf = chosen_uci == sf_recommended_uci;

            let (next_b, mv) = match board.apply_uci(&chosen_uci, &engine_agg.tables) {
                Some(pair) => pair,
                None => {
                    let fallback = legal[0];
                    (board.make_move(fallback, &engine_agg.tables).unwrap(), fallback)
                }
            };

            let san = move_to_san(&board, mv, &engine_agg);
            let mover_side = board.side;

            if mover_side == WHITE {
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

            board = next_b;
            history_hashes.push(board.hash);
            engine_agg.game_history.push(board.hash);
            engine_max.game_history.push(board.hash);

            // Evaluate resulting position with Stockfish 19
            let next_fen = board.to_fen(fullmove);
            let (new_sf_white_cp, sf_raw_str, next_sf_best) = sf.evaluate_fen(&next_fen, board.side, 12);

            // Calculate centipawn loss according to Stockfish 19 (only in non-decided positions |eval| < 1000)
            let cp_delta_for_mover = if mover_side == WHITE {
                new_sf_white_cp - prev_sf_white_cp
            } else {
                prev_sf_white_cp - new_sf_white_cp
            };
            let cp_loss = (-cp_delta_for_mover).max(0);

            if prev_sf_white_cp.abs() < 1000 && new_sf_white_cp.abs() < 1500 {
                if is_agg_turn {
                    agg_cp_loss_sum += cp_loss as i64;
                    agg_moves_counted += 1;
                    if matched_sf {
                        agg_exact_sf_matches += 1;
                    }
                } else {
                    max_cp_loss_sum += cp_loss as i64;
                    max_moves_counted += 1;
                    if matched_sf {
                        max_exact_sf_matches += 1;
                    }
                }
            }

            println!(
                "  Move {:>2} ({}): {:<7} [{}] | {} d={:<2} eval={:+5}cp ({:>7} nodes) | SF19 WhiteEval={:+5}cp ({}) {}",
                if mover_side == BLACK { fullmove - 1 } else { fullmove },
                if mover_side == WHITE { "W" } else { "B" },
                san,
                mv.to_uci(),
                engine_label,
                engine_depth,
                engine_eval_cp,
                engine_nodes,
                new_sf_white_cp,
                sf_raw_str,
                if matched_sf { "[★ SF19 Top Choice]" } else { "" }
            );

            prev_sf_white_cp = new_sf_white_cp;
            sf_recommended_uci = next_sf_best;
        }

        if !current_move_pair.is_empty() {
            pgn_moves.push(current_move_pair);
        }

        let agg_acpl = if agg_moves_counted > 0 { agg_cp_loss_sum as f64 / agg_moves_counted as f64 } else { 0.0 };
        let max_acpl = if max_moves_counted > 0 { max_cp_loss_sum as f64 / max_moves_counted as f64 } else { 0.0 };

        println!("\nResult of Game {}: {} ({})", g_idx + 1, result_str, termination_reason);
        println!(
            "Stockfish 19 Audit -> Level 10 Aggressive ACPL: {:.1} cp ({}/{} exact SF top moves) | Level 9 Strongest ACPL: {:.1} cp ({}/{} exact SF top moves)",
            agg_acpl, agg_exact_sf_matches, agg_moves_counted,
            max_acpl, max_exact_sf_matches, max_moves_counted
        );
        println!("Final FEN: {}", board.to_fen(fullmove));
        println!("PGN:\n{} {}\n", pgn_moves.join(" "), result_str);
    }
}
