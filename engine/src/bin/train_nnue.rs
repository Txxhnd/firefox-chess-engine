use chess_engine_wasm::{Board, Tables, AGGRESSIVE_OPENING_LINES, GM_OPENING_LINES, WHITE};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

// ============================================================================
// TINY QUANTIZED NNUE ARCHITECTURE: 768 -> 64 (SCReLU) -> 1
// Quantization:
// - Feature weights W1: [768][64] quantized to i8 (scale QA = 64) -> 49,152 bytes!
// - Hidden bias B1:     [64]      quantized to i16 (scale QA = 64)
// - Output weights W2:  [64]      quantized to i16 (scale QB = 64)
// - Output bias B2:     i32       (scale QA * QB)
// Total embedded binary size: ONLY ~49.5 KB!
// ============================================================================

const INPUT_SIZE: usize = 768;
const HIDDEN_SIZE: usize = 64;
const QA: f32 = 64.0;
const QB: f32 = 64.0;
const EVAL_SCALE: f32 = 400.0;

struct SfTeacher {
    child: std::process::Child,
    stdin: std::process::ChildStdin,
    stdout: BufReader<std::process::ChildStdout>,
}

impl SfTeacher {
    fn new(path: &str) -> Self {
        let mut child = Command::new(path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("Failed to spawn Stockfish 19 teacher");
        let stdin = child.stdin.take().unwrap();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        let mut sf = SfTeacher { child, stdin, stdout };
        sf.send("uci");
        sf.wait_for("uciok");
        sf.send("setoption name Threads value 1");
        sf.send("setoption name Hash value 16");
        sf.send("isready");
        sf.wait_for("readyok");
        sf
    }

    fn send(&mut self, cmd: &str) {
        writeln!(self.stdin, "{}", cmd).unwrap();
        self.stdin.flush().unwrap();
    }

    fn wait_for(&mut self, token: &str) -> (String, String) {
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
                return (last_info, trimmed.to_string());
            }
        }
        (last_info, String::new())
    }

    /// Evaluates FEN with Stockfish 19 NNUE at `depth`, returning (White-perspective cp, bestmove UCI)
    fn eval_and_bestmove(&mut self, fen: &str, side_to_move: usize, depth: u8) -> (Option<i32>, Option<String>) {
        self.send(&format!("position fen {}", fen));
        self.send(&format!("go depth {}", depth));
        let (info, bm_line) = self.wait_for("bestmove");
        let bm = bm_line
            .split_whitespace()
            .nth(1)
            .filter(|s| *s != "(none)")
            .map(|s| s.to_string());
        let score = if let Some(idx) = info.find("score ") {
            let parts: Vec<&str> = info[idx + 6..].split_whitespace().collect();
            if parts.len() >= 2 && parts[0] == "cp" {
                parts[1].parse::<i32>().ok().map(|cp_stm| {
                    let w_cp = if side_to_move == WHITE { cp_stm } else { -cp_stm };
                    w_cp.clamp(-1200, 1200)
                })
            } else {
                None
            }
        } else {
            None
        };
        (score, bm)
    }
}

impl Drop for SfTeacher {
    fn drop(&mut self) {
        let _ = self.send("quit");
        let _ = self.child.wait();
    }
}

#[derive(Debug, Clone)]
struct Sample {
    features: Vec<u16>, // Active indices in 0..768 (from White perspective)
    target_cp: f32,     // Stockfish 19 White-perspective centipawns
}

fn extract_features(b: &Board) -> Vec<u16> {
    let mut feats = Vec::with_capacity(32);
    for color in 0..2 {
        for piece in 0..6 {
            let mut bb = b.pieces[color][piece];
            while bb != 0 {
                let sq = bb.trailing_zeros() as usize;
                bb &= bb - 1;
                let idx = (color * 6 + piece) * 64 + sq;
                feats.push(idx as u16);
            }
        }
    }
    feats
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Quiet positions from Stockfish-guided playouts, labelled by Stockfish at `depth`: (FEN, White-view cp).
fn generate_dataset(sf_path: &str, total_samples: usize, num_threads: usize, depth: u8, seed: u64) -> Vec<(String, f32)> {
    let t0 = Instant::now();
    println!(
        "[gen] {} quiet positions, Stockfish 19 depth {} labels, {} threads, seed {}...",
        total_samples, depth, num_threads, seed
    );

    let per_thread = total_samples / num_threads;
    let shared_samples = Arc::new(Mutex::new(Vec::with_capacity(total_samples)));
    let mut handles = Vec::new();

    for tid in 0..num_threads {
        let sf_path_owned = sf_path.to_string();
        let samples_arc = Arc::clone(&shared_samples);

        handles.push(thread::spawn(move || {
            let tables = Tables::new();
            let mut sf = SfTeacher::new(&sf_path_owned);
            let mut local_samples = Vec::with_capacity(per_thread);
            let mut rng = (0x517CC1B727220A95u64 ^ seed.wrapping_mul(0xD6E8FEB86659FD93)) ^ ((tid as u64 + 1) * 0x9E3779B97F4A7C15);

            let mut next_rand = || {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng
            };

            let start_fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
            let book: Vec<&str> = GM_OPENING_LINES.iter().chain(AGGRESSIVE_OPENING_LINES).copied().collect();

            while local_samples.len() < per_thread {
                // Realistic start: a random-length prefix of a real opening line, then 0..2 random plies
                let mut b = Board::from_fen(start_fen, &tables).unwrap();
                let line: Vec<&str> = book[(next_rand() as usize) % book.len()].split_whitespace().collect();
                let prefix = 4 + (next_rand() as usize) % (line.len() - 3);
                for uci in &line[..prefix] {
                    b = b.apply_uci(uci, &tables).expect("book line").0;
                }
                let start_ply = prefix;
                let rand_open = start_ply + (next_rand() % 3) as usize;
                let max_plies = start_ply + 90;

                for ply in start_ply..max_plies {
                    let legal = b.legal_moves(&tables);
                    if legal.is_empty() || b.all_occ.count_ones() < 5 {
                        break;
                    }

                    if ply < rand_open {
                        let chosen = legal[(next_rand() as usize) % legal.len()];
                        if let Some(nb) = b.make_move(chosen, &tables) {
                            b = nb;
                            continue;
                        } else {
                            break;
                        }
                    }

                    // Stockfish 19 guided playout: get both NNUE score and realistic bestmove!
                    let fen = b.to_fen(ply / 2 + 1);
                    let (score_opt, bm_opt) = sf.eval_and_bestmove(&fen, b.side, depth);

                    // Find the Move object matching Stockfish's bestmove
                    let sf_move = bm_opt.as_deref().and_then(|uci| {
                        legal.iter().copied().find(|m| m.to_uci() == uci)
                    });

                    // Record quiet positions (not in check, and SF's best move is not a capture/promo)
                    if let Some(sf_cp) = score_opt {
                        let bm_is_tactical = sf_move.map_or(false, |m| m.is_capture() || m.is_promotion());
                        if !b.in_check(b.side, &tables) && !bm_is_tactical {
                            local_samples.push((fen.clone(), sf_cp as f32));
                            if local_samples.len() >= per_thread {
                                break;
                            }
                        }
                        // Stop hopeless games early to keep dataset balanced across eval ranges
                        if sf_cp.abs() >= 1050 && (next_rand() % 4) != 0 {
                            break;
                        }
                    } else {
                        // Mate score — end game
                        break;
                    }

                    // Advance: 92% Stockfish bestmove (realistic chess), 8% random legal move (diversity)
                    let chosen = if (next_rand() % 25) < 2 {
                        legal[(next_rand() as usize) % legal.len()]
                    } else {
                        sf_move.unwrap_or_else(|| legal[(next_rand() as usize) % legal.len()])
                    };

                    if let Some(nb) = b.make_move(chosen, &tables) {
                        b = nb;
                    } else {
                        break;
                    }
                }
            }

            let mut guard = samples_arc.lock().unwrap();
            guard.extend(local_samples);
        }));
    }

    for h in handles {
        h.join().unwrap();
    }

    let result = Arc::try_unwrap(shared_samples).unwrap().into_inner().unwrap();
    println!(
        "      Generated {} labeled positions in {:.1}s!",
        result.len(),
        t0.elapsed().as_secs_f32()
    );
    result
}

/// Label existing positions (one FEN per line) with Stockfish at `depth`, keeping quiet ones:
/// side to move not in check, Stockfish's best move not a capture/promotion, score not a mate.
fn label_fens(sf_path: &str, fens: Vec<String>, depth: u8, num_threads: usize) -> Vec<(String, f32)> {
    let t0 = Instant::now();
    let chunk = (fens.len() + num_threads - 1) / num_threads.max(1);
    let handles: Vec<_> = fens
        .chunks(chunk.max(1))
        .map(|part| {
            let (part, sf_path) = (part.to_vec(), sf_path.to_string());
            thread::spawn(move || {
                let tables = Tables::new();
                let mut sf = SfTeacher::new(&sf_path);
                let mut out = Vec::with_capacity(part.len());
                for fen in part {
                    let Some(b) = Board::from_fen(&fen, &tables) else { continue };
                    if b.in_check(b.side, &tables) {
                        continue;
                    }
                    let (score, bm) = sf.eval_and_bestmove(&fen, b.side, depth);
                    let tactical = bm.as_deref().and_then(|u| b.legal_moves(&tables).into_iter().find(|m| m.to_uci() == u))
                        .map_or(true, |m| m.is_capture() || m.is_promotion());
                    if let (Some(cp), false) = (score, tactical) {
                        out.push((fen, cp as f32));
                    }
                }
                out
            })
        })
        .collect();
    let result: Vec<(String, f32)> = handles.into_iter().flat_map(|h| h.join().unwrap()).collect();
    println!("[label] kept {} quiet positions in {:.1}s", result.len(), t0.elapsed().as_secs_f32());
    result
}

fn main() {
    // gen   <stockfish> <out.txt> <count> <depth> <seed> [threads]   -> "FEN|white_cp" lines
    // label <stockfish> <fens.txt> <out.txt> <depth> [threads]       -> same format, from given positions
    // train <data.txt> <out.bin> <epochs>                            -> quantized nnue_weights.bin
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("gen") => {
            let n: usize = args[4].parse().expect("count");
            let depth: u8 = args[5].parse().expect("depth");
            let seed: u64 = args[6].parse().expect("seed");
            let threads: usize = args.get(7).and_then(|s| s.parse().ok()).unwrap_or(4);
            let data = generate_dataset(&args[2], n, threads, depth, seed);
            let mut w = BufWriter::new(File::create(&args[3]).expect("create data file"));
            for (fen, cp) in &data {
                writeln!(w, "{}|{}", fen, cp).unwrap();
            }
            println!("[gen] wrote {} positions to {}", data.len(), args[3]);
        }
        Some("label") => {
            let fens: Vec<String> = BufReader::new(File::open(&args[3]).expect("open FEN list"))
                .lines()
                .filter_map(|l| l.ok())
                .map(|l| l.trim().to_string())
                .filter(|l| !l.is_empty())
                .collect();
            let depth: u8 = args[5].parse().expect("depth");
            let threads: usize = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(4);
            let data = label_fens(&args[2], fens, depth, threads);
            let mut w = BufWriter::new(File::create(&args[4]).expect("create output"));
            for (fen, cp) in &data {
                writeln!(w, "{}|{}", fen, cp).unwrap();
            }
            println!("[label] wrote {} positions to {}", data.len(), args[4]);
        }
        Some("train") => {
            let epochs: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(40);
            train(&args[2], &args[3], epochs);
        }
        _ => eprintln!("usage: train_nnue gen <stockfish> <out.txt> <count> <depth> <seed> [threads]\n       train_nnue label <stockfish> <fens.txt> <out.txt> <depth> [threads]\n       train_nnue train <data.txt> <out.bin> [epochs]"),
    }
}

fn train(data_path: &str, out_path: &str, epochs: usize) {
    let tables = Tables::new();
    let mut samples: Vec<Sample> = BufReader::new(File::open(data_path).expect("open data file"))
        .lines()
        .filter_map(|l| {
            let l = l.ok()?;
            let (fen, cp) = l.rsplit_once('|')?;
            Some(Sample { features: extract_features(&Board::from_fen(fen, &tables)?), target_cp: cp.parse().ok()? })
        })
        .collect();
    println!("[train] loaded {} positions from {}", samples.len(), data_path);
    // Deterministic shuffle before the split so validation is not just the last playouts of one thread
    let mut srng = 0x2545F4914F6CDD1Du64;
    for i in (1..samples.len()).rev() {
        srng ^= srng << 13;
        srng ^= srng >> 7;
        srng ^= srng << 17;
        samples.swap(i, (srng as usize) % (i + 1));
    }

    // Split 90% train / 10% validation (before augmentation so no flipped twin leaks into val)
    let val_len = samples.len() / 10;
    let val_samples = samples.split_off(samples.len() - val_len);

    // Exact Color-Flip Augmentation on training set (doubles dataset + enforces White/Black symmetry!)
    let mut train_samples = Vec::with_capacity(samples.len() * 2);
    for s in samples {
        let flipped_feats: Vec<u16> = s
            .features
            .iter()
            .map(|&f| {
                let idx = f as usize;
                let color = idx / 384;
                let rem = idx % 384;
                let piece = rem / 64;
                let sq = rem % 64;
                (((1 - color) * 6 + piece) * 64 + (sq ^ 56)) as u16
            })
            .collect();
        let flipped_cp = -s.target_cp;
        train_samples.push(s);
        train_samples.push(Sample {
            features: flipped_feats,
            target_cp: flipped_cp,
        });
    }

    println!(
        "[2/3] Training Tiny Quantized NNUE (768 -> {} SCReLU -> 1) on {} train / {} val samples for {} epochs...",
        HIDDEN_SIZE,
        train_samples.len(),
        val_samples.len(),
        epochs
    );

    // Initialize weights with small Xavier values
    let mut rng = 0x123456789ABCDEF0u64;
    let mut rand_f32 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        ((rng as f32) / (u64::MAX as f32)) * 2.0 - 1.0
    };

    let mut w1 = vec![0.0f32; INPUT_SIZE * HIDDEN_SIZE];
    let mut b1 = vec![0.0f32; HIDDEN_SIZE];
    let mut w2 = vec![0.0f32; HIDDEN_SIZE];
    let mut b2 = 0.0f32;

    for v in &mut w1 {
        *v = rand_f32() * 0.12;
    }
    for v in &mut w2 {
        *v = rand_f32() * 0.15;
    }

    // Adam optimizer buffers
    let mut m_w1 = vec![0.0f32; INPUT_SIZE * HIDDEN_SIZE];
    let mut v_w1 = vec![0.0f32; INPUT_SIZE * HIDDEN_SIZE];
    let mut m_b1 = vec![0.0f32; HIDDEN_SIZE];
    let mut v_b1 = vec![0.0f32; HIDDEN_SIZE];
    let mut m_w2 = vec![0.0f32; HIDDEN_SIZE];
    let mut v_w2 = vec![0.0f32; HIDDEN_SIZE];
    let mut m_b2 = 0.0f32;
    let mut v_b2 = 0.0f32;

    let mut g_w1 = vec![0.0f32; INPUT_SIZE * HIDDEN_SIZE];
    let mut g_b1 = vec![0.0f32; HIDDEN_SIZE];
    let mut g_w2 = vec![0.0f32; HIDDEN_SIZE];

    let batch_size = 256usize;
    let beta1 = 0.9f32;
    let beta2 = 0.999f32;
    let eps = 1e-8f32;
    let mut step = 0i32;

    let mut best_val_loss = f64::INFINITY;
    let mut best_w1 = w1.clone();
    let mut best_b1 = b1.clone();
    let mut best_w2 = w2.clone();
    let mut best_b2 = b2;
    let weight_decay = 2e-4f32;

    let mut indices: Vec<usize> = (0..train_samples.len()).collect();

    for epoch in 1..=epochs {
        // Shuffle training indices
        for i in (1..indices.len()).rev() {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let j = (rng as usize) % (i + 1);
            indices.swap(i, j);
        }

        // Cosine learning rate decay from 0.0045 down to 0.0002
        let progress = (epoch - 1) as f32 / (epochs as f32);
        let lr = 0.0002 + 0.0043 * 0.5 * (1.0 + (std::f32::consts::PI * progress).cos());

        let mut train_loss = 0.0f64;

        for chunk in indices.chunks(batch_size) {
            g_w1.fill(0.0);
            g_b1.fill(0.0);
            g_w2.fill(0.0);
            let mut g_b2 = 0.0f32;

            let inv_bs = 1.0 / (chunk.len() as f32);

            for &s_idx in chunk {
                let s = &train_samples[s_idx];
                let mut h_pre = [0.0f32; HIDDEN_SIZE];
                h_pre.copy_from_slice(&b1);

                for &feat in &s.features {
                    let row = (feat as usize) * HIDDEN_SIZE;
                    for j in 0..HIDDEN_SIZE {
                        h_pre[j] += w1[row + j];
                    }
                }

                // SCReLU: clamp(x, 0, 1)^2
                let mut h_act = [0.0f32; HIDDEN_SIZE];
                let mut out = b2;
                for j in 0..HIDDEN_SIZE {
                    let c = h_pre[j].clamp(0.0, 1.0);
                    let act = c * c;
                    h_act[j] = act;
                    out += act * w2[j];
                }

                let pred_cp = out * EVAL_SCALE;
                let pred_wdl = sigmoid(pred_cp / EVAL_SCALE);
                let targ_wdl = sigmoid(s.target_cp / EVAL_SCALE);
                let diff = pred_wdl - targ_wdl;
                train_loss += (diff * diff) as f64;

                // dLoss/dout = 2 * (pred_wdl - targ_wdl) * pred_wdl * (1 - pred_wdl)
                let d_out = 2.0 * diff * pred_wdl * (1.0 - pred_wdl) * inv_bs;
                g_b2 += d_out;

                for j in 0..HIDDEN_SIZE {
                    g_w2[j] += d_out * h_act[j];
                    let c = h_pre[j];
                    if c > 0.0 && c < 1.0 {
                        let d_h = d_out * w2[j] * (2.0 * c);
                        g_b1[j] += d_h;
                        for &feat in &s.features {
                            let row = (feat as usize) * HIDDEN_SIZE;
                            g_w1[row + j] += d_h;
                        }
                    }
                }
            }

            // Adam parameter update (with weight clamping so i8 quantization stays lossless!)
            step += 1;
            let bc1 = 1.0 - beta1.powi(step);
            let bc2 = 1.0 - beta2.powi(step);

            for i in 0..(INPUT_SIZE * HIDDEN_SIZE) {
                let g = g_w1[i];
                if g != 0.0 {
                    m_w1[i] = beta1 * m_w1[i] + (1.0 - beta1) * g;
                    v_w1[i] = beta2 * v_w1[i] + (1.0 - beta2) * g * g;
                    let m_hat = m_w1[i] / bc1;
                    let v_hat = v_w1[i] / bc2;
                    w1[i] = (w1[i] * (1.0 - lr * weight_decay) - lr * m_hat / (v_hat.sqrt() + eps)).clamp(-1.98, 1.98);
                }
            }
            for j in 0..HIDDEN_SIZE {
                let gb = g_b1[j];
                m_b1[j] = beta1 * m_b1[j] + (1.0 - beta1) * gb;
                v_b1[j] = beta2 * v_b1[j] + (1.0 - beta2) * gb * gb;
                b1[j] = (b1[j] - lr * (m_b1[j] / bc1) / ((v_b1[j] / bc2).sqrt() + eps)).clamp(-4.0, 4.0);

                let gw = g_w2[j];
                m_w2[j] = beta1 * m_w2[j] + (1.0 - beta1) * gw;
                v_w2[j] = beta2 * v_w2[j] + (1.0 - beta2) * gw * gw;
                w2[j] = (w2[j] * (1.0 - lr * weight_decay) - lr * (m_w2[j] / bc1) / ((v_w2[j] / bc2).sqrt() + eps)).clamp(-8.0, 8.0);
            }
            m_b2 = beta1 * m_b2 + (1.0 - beta1) * g_b2;
            v_b2 = beta2 * v_b2 + (1.0 - beta2) * g_b2 * g_b2;
            b2 = (b2 - lr * (m_b2 / bc1) / ((v_b2 / bc2).sqrt() + eps)).clamp(-8.0, 8.0);
        }

        // Compute validation loss every epoch for best-checkpoint selection
        let mut val_loss = 0.0f64;
        let mut val_mae_cp = 0.0f64;
        for s in &val_samples {
            let mut h_pre = [0.0f32; HIDDEN_SIZE];
            h_pre.copy_from_slice(&b1);
            for &feat in &s.features {
                let row = (feat as usize) * HIDDEN_SIZE;
                for j in 0..HIDDEN_SIZE {
                    h_pre[j] += w1[row + j];
                }
            }
            let mut out = b2;
            for j in 0..HIDDEN_SIZE {
                let c = h_pre[j].clamp(0.0, 1.0);
                out += c * c * w2[j];
            }
            let pred_cp = out * EVAL_SCALE;
            let diff = sigmoid(pred_cp / EVAL_SCALE) - sigmoid(s.target_cp / EVAL_SCALE);
            val_loss += (diff * diff) as f64;
            val_mae_cp += (pred_cp - s.target_cp).abs() as f64;
        }
        let val_mse = val_loss / (val_samples.len() as f64);
        if val_mse < best_val_loss {
            best_val_loss = val_mse;
            best_w1.copy_from_slice(&w1);
            best_b1.copy_from_slice(&b1);
            best_w2.copy_from_slice(&w2);
            best_b2 = b2;
        }
        if epoch == 1 || epoch % 5 == 0 || epoch == epochs {
            println!(
                "      Epoch {:>2}/{} | lr={:.4} | Train MSE={:.5} | Val MSE={:.5} | Val MAE={:.1} cp",
                epoch,
                epochs,
                lr,
                train_loss / (train_samples.len() as f64),
                val_mse,
                val_mae_cp / (val_samples.len() as f64)
            );
        }
    }

    // Use best validation checkpoint!
    w1 = best_w1;
    b1 = best_b1;
    w2 = best_w2;
    b2 = best_b2;
    println!("      Selected best validation checkpoint (Val MSE={:.5}).", best_val_loss);

    // [3/3] Quantize & Export Compact Binary Weights (49.5 KB!)
    println!("[3/3] Quantizing and writing NNUE weights to {}...", out_path);
    let file = File::create(out_path).expect("Failed to create nnue_weights.bin");
    let mut writer = BufWriter::new(file);

    // W1: 768 * 64 i8 (scale QA = 64)
    for &v in &w1 {
        let q = (v * QA).round().clamp(-127.0, 127.0) as i8;
        writer.write_all(&[q as u8]).unwrap();
    }
    // B1: 64 i16 little-endian (scale QA = 64)
    for &v in &b1 {
        let q = (v * QA).round().clamp(-32000.0, 32000.0) as i16;
        writer.write_all(&q.to_le_bytes()).unwrap();
    }
    // W2: 64 i16 little-endian (scale QB = 64)
    for &v in &w2 {
        let q = (v * QB).round().clamp(-32000.0, 32000.0) as i16;
        writer.write_all(&q.to_le_bytes()).unwrap();
    }
    // B2: i32 little-endian (scale QA * QA * QB -> actually output is sum((h/QA)^2 * (w2/QB)) + b2, so scale b2 by QA*QA*QB)
    let b2_q = (b2 * QA * QA * QB).round() as i32;
    writer.write_all(&b2_q.to_le_bytes()).unwrap();
    writer.flush().unwrap();

    println!("Done! Exported 49,412-byte quantized NNUE binary.");
}
