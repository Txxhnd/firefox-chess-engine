use chess_engine_wasm::{Board, Searcher, BLACK, WHITE};
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::time::Instant;

struct StockfishElo {
    child: std::process::Child,
    stdin: std::process::ChildStdin,
    stdout: BufReader<std::process::ChildStdout>,
}

impl StockfishElo {
    fn new(path: &str, elo: u32) -> Self {
        let mut child = Command::new(path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("Failed to spawn Stockfish binary");
        let stdin = child.stdin.take().unwrap();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        let mut sf = StockfishElo { child, stdin, stdout };
        sf.send("uci");
        sf.wait_for("uciok");
        sf.send("setoption name Threads value 1");
        sf.send("setoption name Hash value 32");
        sf.send("setoption name UCI_LimitStrength value true");
        sf.send(&format!("setoption name UCI_Elo value {}", elo));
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
        loop {
            line.clear();
            let n = self.stdout.read_line(&mut line).unwrap();
            if n == 0 {
                break;
            }
            let trimmed = line.trim();
            if trimmed.starts_with(token) {
                return trimmed.to_string();
            }
        }
        String::new()
    }

    fn new_game(&mut self) {
        self.send("ucinewgame");
        self.send("isready");
        self.wait_for("readyok");
    }

    fn best_move(&mut self, fen: &str, movetime_ms: u32) -> String {
        self.send(&format!("position fen {}", fen));
        self.send(&format!("go movetime {}", movetime_ms));
        let out = self.wait_for("bestmove");
        out.split_whitespace().nth(1).unwrap_or("0000").to_string()
    }
}

impl Drop for StockfishElo {
    fn drop(&mut self) {
        let _ = self.send("quit");
        let _ = self.child.wait();
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let sf_path = args.get(1).map(|s| s.as_str()).unwrap_or("/tmp/stockfish/stockfish-macos-universal");
    let sf_elo: u32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(2400);
    let rust_level: u8 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(6);

    println!("========================================================================");
    println!("  AUTOMATED ELO GAUNTLET: RustWasm (Level {}) vs. Stockfish 19 ({} Elo)", rust_level, sf_elo);
    println!("  10 Paired Games (5 Openings x White/Black) — Objective Strength Bench");
    println!("========================================================================\n");

    let openings = [
        ("Ruy Lopez Morphy", "r1bqkbnr/1ppp1ppp/p1n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4"),
        ("Sicilian Najdorf", "rnbqkb1r/1p2pppp/p2p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 0 6"),
        ("Queen's Gambit Declined", "rnbqkb1r/ppp2ppp/4pn2/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 2 4"),
        ("French Classical", "rnbqkb1r/ppp2ppp/4pn2/3p4/3PP3/2N5/PPP2PPP/R1BQKBNR w KQkq - 2 4"),
        ("King's Indian Classical", "rnbq1rk1/ppp1ppbp/3p1np1/8/2PPP3/2N2N2/PP2BPPP/R1BQK2R w KQ - 4 7"),
    ];

    let mut sf = StockfishElo::new(sf_path, sf_elo);
    let mut wins = 0;
    let mut draws = 0;
    let mut losses = 0;
    let mut total_nodes: u64 = 0;
    let mut total_search_ms: u128 = 0;
    let mut total_depth_sum: u64 = 0;
    let mut total_rust_moves: u64 = 0;

    let mut game_num = 0;
    for (op_name, start_fen) in openings {
        for rust_color in [WHITE, BLACK] {
            game_num += 1;
            sf.new_game();
            let mut searcher = Searcher::new();
            searcher.use_book = false; // Measure pure engine search + eval strength!
            let mut board = Board::from_fen(start_fen, &searcher.tables).unwrap();
            searcher.game_history.push(board.hash);
            let mut history_hashes = vec![board.hash];
            let mut fullmove = 6usize;

            let outcome: f64;
            let reason: &str;

            loop {
                let legal = board.legal_moves(&searcher.tables);
                if legal.is_empty() {
                    if board.in_check(board.side, &searcher.tables) {
                        if board.side == rust_color {
                            outcome = 0.0;
                            reason = "Checkmated";
                        } else {
                            outcome = 1.0;
                            reason = "Checkmate WIN";
                        }
                    } else {
                        outcome = 0.5;
                        reason = "Stalemate";
                    }
                    break;
                }
                if board.halfmove >= 100 || history_hashes.iter().filter(|&&h| h == board.hash).count() >= 3 {
                    outcome = 0.5;
                    reason = "Draw (Rep/50m)";
                    break;
                }
                if fullmove > 110 {
                    outcome = 0.5;
                    reason = "Draw (Move limit)";
                    break;
                }

                let fen = board.to_fen(fullmove);
                let chosen_uci = if board.side == rust_color {
                    let t0 = Instant::now();
                    searcher.search_position(&fen, rust_level);
                    total_search_ms += t0.elapsed().as_millis();
                    total_nodes += searcher.nodes;
                    total_depth_sum += searcher.completed_depth as u64;
                    total_rust_moves += 1;
                    searcher.best_move.to_uci()
                } else {
                    sf.best_move(&fen, 45)
                };

                let (next_b, _) = match board.apply_uci(&chosen_uci, &searcher.tables) {
                    Some(p) => p,
                    None => {
                        let fb = legal[0];
                        (board.make_move(fb, &searcher.tables).unwrap(), fb)
                    }
                };
                if board.side == BLACK {
                    fullmove += 1;
                }
                board = next_b;
                history_hashes.push(board.hash);
                searcher.game_history.push(board.hash);
            }

            if outcome == 1.0 {
                wins += 1;
            } else if outcome == 0.5 {
                draws += 1;
            } else {
                losses += 1;
            }

            println!(
                "  Game {:>2}/10 | {:<24} | RustWasm as {:<5} | Score: {:.1} ({:<15}) | Moves: {}",
                game_num,
                op_name,
                if rust_color == WHITE { "White" } else { "Black" },
                outcome,
                reason,
                fullmove
            );
        }
    }

    let total_games = (wins + draws + losses) as f64;
    let score = (wins as f64) + 0.5 * (draws as f64);
    let win_pct = (score / total_games).clamp(0.01, 0.99);
    let elo_diff = -400.0 * (1.0 / win_pct - 1.0).log10();
    let est_elo = (sf_elo as f64) + elo_diff;
    let avg_depth = (total_depth_sum as f64) / (total_rust_moves.max(1) as f64);
    let nps = if total_search_ms > 0 {
        (total_nodes * 1000) / (total_search_ms as u64)
    } else {
        0
    };

    println!("\n========================================================================");
    println!("  GAUNTLET RESULT vs. Stockfish 19 ({} Elo)", sf_elo);
    println!("  Score: {:.1} / {:.0} (+{} ={} -{}) | Win Rate: {:.1}%", score, total_games, wins, draws, losses, (score / total_games) * 100.0);
    println!("  Estimated Performance Elo: {:.0} Elo ({:+.0} vs SF {})", est_elo, elo_diff, sf_elo);
    println!("  Engine Throughput: Avg Depth = {:.2} | Speed = {} NPS | Total Nodes = {}", avg_depth, nps, total_nodes);
    println!("========================================================================");
}
