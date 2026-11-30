// A/B self-play match: engine A (baseline) vs engine B (candidate), each opening played with both colours.
// Usage: selfplay <openings.txt> <pairs> <soft_nodes> <threads> <A_net|-|uci:path> <A_nnue_pct> <B_net|-|uci:path> <B_nnue_pct> [level]
// openings.txt: one FEN per line (anything after '|' is ignored). "-" = embedded net.
// "uci:<path>" runs that engine binary over UCI (e.g. a `uci` build with a different hidden size); its pct is ignored.
// Prints W/D/L from B's point of view and the Elo difference B - A with a 95% interval.
use chess_engine_wasm::{Board, NnueNet, Searcher};
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

struct Side {
    net: Option<Vec<u8>>,
    pct: i32,
    uci: Option<String>,
}

/// An engine for one game: in-process Searcher, or an external UCI process.
enum Player {
    Internal(Searcher),
    External(Child, ChildStdin, BufReader<ChildStdout>),
}

impl Player {
    fn new(side: &Side, soft_nodes: u64, level: u8) -> Player {
        let Some(path) = &side.uci else { return Player::Internal(make_searcher(side, soft_nodes)) };
        let mut child = Command::new(path).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().expect("spawn UCI engine");
        let (stdin, stdout) = (child.stdin.take().unwrap(), BufReader::new(child.stdout.take().unwrap()));
        let mut p = Player::External(child, stdin, stdout);
        p.send(&format!("uci\nsetoption name Level value {}\nsetoption name Nodes value {}\nsetoption name OwnBook value false\nucinewgame\nisready", level, soft_nodes));
        p.read_until("readyok");
        p
    }
    fn send(&mut self, cmd: &str) {
        if let Player::External(_, stdin, _) = self {
            writeln!(stdin, "{}", cmd).unwrap();
            stdin.flush().unwrap();
        }
    }
    fn read_until(&mut self, token: &str) -> Vec<String> {
        let mut lines = Vec::new();
        if let Player::External(_, _, out) = self {
            loop {
                let mut l = String::new();
                if out.read_line(&mut l).unwrap() == 0 {
                    panic!("UCI engine exited");
                }
                let done = l.starts_with(token);
                lines.push(l.trim().to_string());
                if done {
                    return lines;
                }
            }
        }
        lines
    }
    /// Best move (UCI) and score (cp, side to move) for the position after `moves` from `start_fen`.
    fn think(&mut self, start_fen: &str, moves: &[String], fen_now: &str, level: u8) -> (String, i32) {
        if let Player::Internal(s) = self {
            s.search_position(fen_now, level);
            return (s.best_move.to_uci(), s.best_score);
        }
        self.send(&format!("position fen {}{}{}\ngo", start_fen, if moves.is_empty() { "" } else { " moves " }, moves.join(" ")));
        let lines = self.read_until("bestmove");
        let mut score = 0;
        for l in &lines {
            if let Some(rest) = l.split(" score ").nth(1) {
                let w: Vec<&str> = rest.split_whitespace().collect();
                score = match (w.first().copied(), w.get(1).and_then(|v| v.parse::<i32>().ok())) {
                    (Some("cp"), Some(v)) => v,
                    (Some("mate"), Some(v)) => if v > 0 { 29000 - v } else { -29000 - v },
                    _ => score,
                };
            }
        }
        let bm = lines.last().and_then(|l| l.split_whitespace().nth(1)).unwrap_or("0000").to_string();
        (bm, score)
    }
}

impl Drop for Player {
    fn drop(&mut self) {
        self.send("quit");
        if let Player::External(child, _, _) = self {
            let _ = child.wait();
        }
    }
}

fn make_searcher(side: &Side, soft_nodes: u64) -> Searcher {
    let mut s = Searcher::new();
    if let Some(bytes) = &side.net {
        s.tables.nnue = NnueNet::from_bytes(bytes);
    }
    s.tables.nnue_pct[0] = side.pct;
    s.use_book = false;
    s.custom_soft_nodes = soft_nodes;
    s
}

/// Returns the game result from White's view: 1.0 / 0.5 / 0.0.
fn play(fen: &str, white: &Side, black: &Side, soft_nodes: u64, level: u8) -> f64 {
    let mut eng = [Player::new(white, soft_nodes, level), Player::new(black, soft_nodes, level)];
    let referee = make_searcher(&Side { net: None, pct: 40, uci: None }, soft_nodes); // rules only
    let tables = &referee.tables;
    let mut board = Board::from_fen(fen, tables).expect("opening FEN");
    let mut seen = vec![board.hash];
    let mut moves: Vec<String> = Vec::new();
    let mut losing_streak = [0u32; 2];
    for e in eng.iter_mut() {
        if let Player::Internal(s) = e {
            s.game_history.push(board.hash);
        }
    }
    for ply in 0..400 {
        let us = board.side;
        let legal = board.legal_moves(tables);
        if legal.is_empty() {
            return if board.in_check(us, tables) { if us == 0 { 0.0 } else { 1.0 } } else { 0.5 };
        }
        if board.halfmove >= 100 || seen.iter().filter(|&&h| h == board.hash).count() >= 3 {
            return 0.5;
        }
        let fen_now = board.to_fen(ply / 2 + 1);
        let (mv, score) = eng[us].think(fen, &moves, &fen_now, level);
        // Resign after 3 consecutive own moves at <= -1000 cp
        losing_streak[us] = if score <= -1000 { losing_streak[us] + 1 } else { 0 };
        if losing_streak[us] >= 3 {
            return if us == 0 { 0.0 } else { 1.0 };
        }
        let (next, _) = board.apply_uci(&mv, tables).expect("engine returned an illegal move");
        board = next;
        moves.push(mv);
        seen.push(board.hash);
        for e in eng.iter_mut() {
            if let Player::Internal(s) = e {
                s.game_history.push(board.hash);
            }
        }
    }
    0.5
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 9 {
        eprintln!("usage: selfplay <openings.txt> <pairs> <soft_nodes> <threads> <A_net|-> <A_pct> <B_net|-> <B_pct> [level]");
        std::process::exit(2);
    }
    let openings: Vec<String> = BufReader::new(std::fs::File::open(&a[1]).expect("openings file"))
        .lines()
        .filter_map(|l| l.ok().map(|l| l.split('|').next().unwrap().trim().to_string()))
        .filter(|l| !l.is_empty())
        .collect();
    let pairs: usize = a[2].parse().unwrap();
    let soft_nodes: u64 = a[3].parse().unwrap();
    let threads: usize = a[4].parse().unwrap();
    let side = |net: &str, pct: &str| Side {
        net: if net == "-" || net.starts_with("uci:") { None } else { Some(std::fs::read(net).expect("net file")) },
        pct: pct.parse().unwrap(),
        uci: net.strip_prefix("uci:").map(str::to_string),
    };
    let sides = Arc::new([side(&a[5], &a[6]), side(&a[7], &a[8])]);
    let level: u8 = a.get(9).and_then(|s| s.parse().ok()).unwrap_or(6);
    assert!(pairs <= openings.len(), "need at least {} openings", pairs);

    let next = Arc::new(AtomicUsize::new(0));
    let scores = Arc::new(Mutex::new(Vec::new())); // (pair index, B's score for the game)
    let openings = Arc::new(openings);
    let handles: Vec<_> = (0..threads)
        .map(|_| {
            let (next, scores, sides, openings) = (next.clone(), scores.clone(), sides.clone(), openings.clone());
            // Each game holds up to three Searchers (~150 KB each) on the stack; the 2 MB default is too small.
            std::thread::Builder::new().stack_size(32 << 20).spawn(move || loop {
                let g = next.fetch_add(1, Ordering::Relaxed);
                if g >= pairs * 2 {
                    break;
                }
                let (pair, b_is_white) = (g / 2, g % 2 == 0);
                let (w, bl) = if b_is_white { (&sides[1], &sides[0]) } else { (&sides[0], &sides[1]) };
                let white_score = play(&openings[pair], w, bl, soft_nodes, level);
                let b_score = if b_is_white { white_score } else { 1.0 - white_score };
                let mut s = scores.lock().unwrap();
                s.push((pair, b_score));
                if s.len() % 20 == 0 {
                    let pts: f64 = s.iter().map(|x| x.1).sum();
                    eprintln!("  {} games, B score {:.1}/{}", s.len(), pts, s.len());
                }
            })
            .expect("spawn worker")
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }

    let s = scores.lock().unwrap();
    let n = s.len() as f64;
    let (w, d, l) = (
        s.iter().filter(|x| x.1 == 1.0).count(),
        s.iter().filter(|x| x.1 == 0.5).count(),
        s.iter().filter(|x| x.1 == 0.0).count(),
    );
    // Pentanomial-style error: treat each opening pair (both colours) as one sample, which
    // removes the opening's own bias from the variance.
    let mut pair_sum = vec![0.0f64; pairs];
    for &(p, sc) in s.iter() {
        pair_sum[p] += sc / 2.0;
    }
    let mean = pair_sum.iter().sum::<f64>() / pairs as f64;
    let var = pair_sum.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (pairs as f64 - 1.0).max(1.0);
    let se = (var / pairs as f64).sqrt();
    let elo = |p: f64| -400.0 * (1.0 / p.clamp(1e-3, 1.0 - 1e-3) - 1.0).log10();
    println!(
        "B vs A: +{} ={} -{}  score {:.1}%  Elo {:+.1}  (95% [{:+.1}, {:+.1}])  over {} games",
        w,
        d,
        l,
        100.0 * mean,
        elo(mean),
        elo(mean - 1.96 * se),
        elo(mean + 1.96 * se),
        n
    );
}
