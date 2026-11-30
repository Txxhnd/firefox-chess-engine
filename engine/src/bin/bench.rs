// Fixed-position benchmark. Search is node-budgeted, so stdout (one result JSON per search)
// must stay byte-identical across pure speed changes; timing goes to stderr.
// Usage: cargo run --release --bin bench
use chess_engine_wasm::Searcher;
use std::time::Instant;

const POSITIONS: &[&str] = &[
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "2r3k1/pp3ppp/4p3/3n4/3P4/P4N2/1P3PPP/2R3K1 w - - 0 25",
    "r1b1k2r/ppppnppp/2n2q2/2b5/3NP3/2P1B3/PP3PPP/RN1QKB1R w KQkq - 0 1",
    "8/8/1p1k4/p1p5/P1P1K3/1P6/8/8 w - - 0 1",
];
const LEVELS: &[u8] = &[6, 8, 10];

fn main() {
    let mut s = Searcher::new();
    let (mut nodes, t0) = (0u64, Instant::now());
    for &lvl in LEVELS {
        for fen in POSITIONS {
            println!("{}", s.search_position(fen, lvl));
            nodes += s.nodes;
        }
    }
    let secs = t0.elapsed().as_secs_f64();
    eprintln!("nodes {nodes}  time {secs:.2}s  nps {:.0}", nodes as f64 / secs);
}
