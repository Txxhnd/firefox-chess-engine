// How well does the static eval predict Stockfish? Usage: evalfit <data.txt> [net.bin|- ...]
// data lines: "FEN|white_cp" (from tools/colab_label.py). Error is measured in win-probability space,
// sigmoid(cp/400), so a 50 cp miss in a balanced position counts more than one at +900.
use chess_engine_wasm::{Board, NnueNet, Tables, WHITE};
use std::io::{BufRead, BufReader};

fn wdl(cp: f64) -> f64 {
    1.0 / (1.0 + (-cp / 400.0).exp())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut tables = Tables::new();
    let rows: Vec<(Board, f64)> = BufReader::new(std::fs::File::open(&args[1]).expect("data file"))
        .lines()
        .filter_map(|l| {
            let l = l.ok()?;
            let (fen, cp) = l.rsplit_once('|')?;
            Some((Board::from_fen(fen, &tables)?, cp.parse().ok()?))
        })
        .collect();
    println!("{} positions from {}", rows.len(), args[1]);
    let nets: Vec<String> = if args.len() > 2 { args[2..].to_vec() } else { vec!["-".into()] };

    for net in &nets {
        if net != "-" {
            tables.nnue = NnueNet::from_bytes(&std::fs::read(net).expect("net file"));
        }
        // (hce, nnue) in White's view; board accumulators are rebuilt per net via from_fen
        let parts: Vec<(f64, f64, f64)> = rows
            .iter()
            .map(|(b, sf)| {
                let b = Board::from_fen(&b.to_fen(1), &tables).unwrap();
                let s = if b.side == WHITE { 1.0 } else { -1.0 };
                (s * b.evaluate_hce(&tables, false, b.side) as f64, s * b.evaluate_nnue(&tables) as f64, *sf)
            })
            .collect();
        println!("\nnet {}", if net == "-" { "embedded" } else { net });
        println!("  nnue%   wdl-MSE   MAE(cp)  best-scale");
        for pct in (0..=100).step_by(10) {
            let p = pct as f64 / 100.0;
            let (mut mse, mut mae) = (0.0, 0.0);
            for &(h, n, sf) in &parts {
                let e = h * (1.0 - p) + n * p;
                mse += (wdl(e) - wdl(sf)).powi(2);
                mae += (e - sf).abs();
            }
            // scale k minimising wdl-MSE of k*eval: <1 means the eval is over-confident
            let best_k = (5..=20)
                .map(|k| k as f64 / 10.0)
                .min_by(|&a, &b| {
                    let f = |k: f64| parts.iter().map(|&(h, n, sf)| (wdl(k * (h * (1.0 - p) + n * p)) - wdl(sf)).powi(2)).sum::<f64>();
                    f(a).partial_cmp(&f(b)).unwrap()
                })
                .unwrap();
            let n = parts.len() as f64;
            println!("  {:>4}   {:.5}   {:>7.1}   {:.1}", pct, mse / n, mae / n, best_k);
        }
    }
}
