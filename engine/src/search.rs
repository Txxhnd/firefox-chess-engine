//! Transposition table, histories and the iterative-deepening PVS search (`Searcher`).
use crate::{board::*, book::*, eval::*, nnue::*, tables::*, types::*};

// ============================================================================
// TRANSPOSITION TABLE (2-WAY AGING), CORRECTION HISTORY & SEARCH ENGINE (v5)
// ============================================================================

pub(crate) const TT_FLAG_EXACT: u8 = 0;
pub(crate) const TT_FLAG_LOWER: u8 = 1;
pub(crate) const TT_FLAG_UPPER: u8 = 2;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct TTEntry {
    key: u64,
    best_move: Move,
    score: i16,
    depth: u8,
    flag: u8,
    age: u8,
    _pad: u8,
}

pub(crate) const DEFAULT_TT_BUCKETS: usize = 1 << 17; // 131,072 buckets x 2 slots = 262,144 entries (~4-6 MB)
pub(crate) const CORR_SIZE: usize = 1 << 14;          // 16,384 pawn-structure correction entries per side
pub(crate) const CORR_SCALE: i32 = 256;
pub(crate) const EVAL_CACHE_SIZE: usize = 1 << 16; // 65,536 x 16 B = 1 MB static-eval cache

const ACC_PLIES: usize = 128; // > the deepest ply the search reaches (60)

pub(crate) fn build_lmr_table() -> [[u8; 64]; 64] {
    let mut table = [[0u8; 64]; 64];
    for d in 1..64 {
        for m in 1..64 {
            let r = (0.65 + (d as f64).ln() * (m as f64).ln() / 2.25) as u8;
            table[d][m] = r;
        }
    }
    table
}

pub struct Searcher {
    pub tables: Tables,
    pub(crate) opening_book: Vec<(u64, Move)>,
    pub(crate) aggressive_book: Vec<(u64, Move)>,
    tt: Vec<[TTEntry; 2]>,
    tt_mask: usize,
    pub tt_hash_mb: u32,
    tt_age: u8,
    corr_hist: Vec<[i32; 2]>, // Pawn-structure evaluation Correction History
    eval_cache: Vec<(u64, i32)>, // (position key ^ mode salt, raw evaluate_ext score)
    lmr_table: [[u8; 64]; 64],
    killers: [[Move; 2]; 64],
    history: [[[i32; 64]; 64]; 2],
    capture_history: [[[[i32; 6]; 64]; 6]; 2], // [side][attacker][to][victim]
    countermoves: [[Move; 64]; 64],
    eval_stack: [i32; 64],
    acc_stack: Vec<[i16; NNUE_HIDDEN]>, // NNUE accumulator per ply, filled lazily (see ensure_acc)
    acc_valid: [bool; ACC_PLIES],
    delta_stack: [NnueDelta; ACC_PLIES], // the move delta that produced the position at each ply
    search_path: [u64; 64],
    pub game_history: Vec<u64>,
    pub use_book: bool,
    pub aggressive_mode: bool,
    pub root_side: usize,
    pub nodes: u64,
    pub max_nodes: u64,
    pub custom_soft_nodes: u64, // 0 = use level default, >0 = explicit soft node budget
    pub max_depth_cap: u8, // 0 = auto adaptive depth, 1..=16 = explicit user max depth ceiling
    pub stop_search: bool,
    pub best_move: Move,
    pub best_score: i32,
    pub completed_depth: u8,
    pub seldepth: u8,
    pub pv_string: String,
    pub last_result_json: String,
}

impl Searcher {
    pub fn new() -> Self {
        let tables = Tables::new();
        let opening_book = build_book_from_lines(GM_OPENING_LINES, &tables);
        let aggressive_book = build_book_from_lines(AGGRESSIVE_OPENING_LINES, &tables);
        let default_mb = ((DEFAULT_TT_BUCKETS * std::mem::size_of::<[TTEntry; 2]>()) / (1024 * 1024)).max(4) as u32;
        Searcher {
            tables,
            opening_book,
            aggressive_book,
            tt: vec![[TTEntry::default(); 2]; DEFAULT_TT_BUCKETS],
            tt_mask: DEFAULT_TT_BUCKETS - 1,
            tt_hash_mb: default_mb,
            tt_age: 0,
            corr_hist: vec![[0i32; 2]; CORR_SIZE],
            eval_cache: vec![(0, 0); EVAL_CACHE_SIZE],
            lmr_table: build_lmr_table(),
            killers: [[Move::default(); 2]; 64],
            history: [[[0; 64]; 64]; 2],
            capture_history: [[[[0; 6]; 64]; 6]; 2],
            countermoves: [[Move::default(); 64]; 64],
            eval_stack: [0; 64],
            acc_stack: vec![[0; NNUE_HIDDEN]; ACC_PLIES],
            acc_valid: [false; ACC_PLIES],
            delta_stack: [NnueDelta::default(); ACC_PLIES],
            search_path: [0; 64],
            game_history: Vec::with_capacity(256),
            use_book: true,
            aggressive_mode: false,
            root_side: WHITE,
            nodes: 0,
            max_nodes: u64::MAX,
            custom_soft_nodes: 0,
            max_depth_cap: 0,
            stop_search: false,
            best_move: Move::default(),
            best_score: 0,
            completed_depth: 0,
            seldepth: 0,
            pv_string: String::new(),
            last_result_json: String::new(),
        }
    }

    pub fn set_hash_mb(&mut self, mb: u32) {
        let clamped_mb = mb.clamp(2, 64);
        if clamped_mb == self.tt_hash_mb {
            return;
        }
        let bucket_bytes = std::mem::size_of::<[TTEntry; 2]>().max(1);
        let target_buckets = ((clamped_mb as usize) * 1024 * 1024) / bucket_bytes;
        let mut buckets = 1usize;
        while (buckets << 1) <= target_buckets {
            buckets <<= 1;
        }
        buckets = buckets.max(1 << 14);
        self.tt = vec![[TTEntry::default(); 2]; buckets];
        self.tt_mask = buckets - 1;
        self.tt_hash_mb = clamped_mb;
    }

    pub fn set_depth_cap(&mut self, cap: u8) {
        self.max_depth_cap = if cap == 0 { 0 } else { cap.clamp(1, 16) };
    }

    pub fn tt_fill_pct(&self) -> u32 {
        let sample = self.tt.len().min(1024);
        if sample == 0 {
            return 0;
        }
        let mut filled = 0u32;
        for i in 0..sample {
            if self.tt[i][0].key != 0 {
                filled += 1;
            }
            if self.tt[i][1].key != 0 {
                filled += 1;
            }
        }
        (filled * 100) / ((sample * 2) as u32)
    }

    #[inline(always)]
    fn tt_probe(&self, key: u64) -> Option<TTEntry> {
        let bucket = &self.tt[(key as usize) & self.tt_mask];
        if bucket[0].key == key {
            Some(bucket[0])
        } else if bucket[1].key == key {
            Some(bucket[1])
        } else {
            None
        }
    }

    #[inline(always)]
    fn tt_store(&mut self, key: u64, best_move: Move, score: i32, depth: u8, flag: u8) {
        let idx = (key as usize) & self.tt_mask;
        let age = self.tt_age;
        let score_i16 = score.clamp(-30000, 30000) as i16;
        let bucket = &mut self.tt[idx];

        // 1. Overwrite same-key slot if deeper, exact, or older generation
        for slot in 0..2 {
            if bucket[slot].key == key {
                if depth >= bucket[slot].depth || flag == TT_FLAG_EXACT || bucket[slot].age != age {
                    bucket[slot] = TTEntry { key, best_move, score: score_i16, depth, flag, age, _pad: 0 };
                } else if best_move.0 != 0 && bucket[slot].best_move.0 == 0 {
                    bucket[slot].best_move = best_move;
                }
                return;
            }
        }

        // 2. Choose replacement slot: prefer stale age or shallower depth
        let replace_idx = if bucket[0].age != age && bucket[1].age == age {
            0
        } else if bucket[1].age != age && bucket[0].age == age {
            1
        } else if bucket[0].depth <= bucket[1].depth {
            0
        } else {
            1
        };
        bucket[replace_idx] = TTEntry { key, best_move, score: score_i16, depth, flag, age, _pad: 0 };
    }

    /// `evaluate_ext` memoised on the full 64-bit hash: eval is a pure function of the position
    /// plus (aggressive_mode, root_side), which are folded into the key as a salt.
    #[inline(always)]
    fn static_eval(&mut self, b: &Board, ply: usize) -> i32 {
        let salt = if self.aggressive_mode { 0x9E37_79B9_7F4A_7C15u64 ^ (self.root_side as u64 + 1) } else { 0 };
        let key = b.hash ^ salt;
        let idx = (key as usize) & (EVAL_CACHE_SIZE - 1);
        if self.eval_cache[idx].0 == key {
            return self.eval_cache[idx].1;
        }
        self.ensure_acc(ply);
        let ev = b.evaluate_ext_acc(&self.tables, self.aggressive_mode, self.root_side, &self.acc_stack[ply]);
        self.eval_cache[idx] = (key, ev);
        ev
    }

    /// Record the position entered at `ply`: its accumulator is now unknown until someone evaluates it.
    #[inline(always)]
    fn enter_ply(&mut self, b: &Board, ply: usize) {
        if ply > 0 {
            self.delta_stack[ply] = b.nnue_delta;
            self.acc_valid[ply] = false;
        }
    }

    /// Bring acc_stack[ply] up to date from the nearest valid ancestor (ply 0 is set at the root).
    fn ensure_acc(&mut self, ply: usize) {
        let mut from = ply;
        while !self.acc_valid[from] {
            from -= 1;
        }
        for i in from + 1..=ply {
            let (done, rest) = self.acc_stack.split_at_mut(i);
            apply_delta(&mut rest[0], &done[i - 1], &self.delta_stack[i], &self.tables);
            self.acc_valid[i] = true;
        }
    }

    #[inline(always)]
    fn adjust_eval_with_corrhist(&self, b: &Board, raw_eval: i32) -> i32 {
        let idx = (b.pawn_hash as usize) & (CORR_SIZE - 1);
        let corr = self.corr_hist[idx][b.side] / CORR_SCALE;
        (raw_eval + corr).clamp(-MATE_SCORE + 200, MATE_SCORE - 200)
    }

    #[inline(always)]
    fn update_corrhist(&mut self, b: &Board, static_eval: i32, best_score: i32, depth: u8) {
        let idx = (b.pawn_hash as usize) & (CORR_SIZE - 1);
        let weight = ((depth as i32) * (depth as i32)).min(128);
        let scaled_diff = (best_score - static_eval).clamp(-200, 200) * CORR_SCALE;
        let entry = &mut self.corr_hist[idx][b.side];
        *entry = (*entry * (256 - weight) + scaled_diff * weight) / 256;
        *entry = (*entry).clamp(-CORR_SCALE * 180, CORR_SCALE * 180);
    }

    #[inline(always)]
    fn is_repetition(&self, hash: u64, ply: usize) -> bool {
        if ply >= 4 {
            let mut idx = ply - 2;
            loop {
                if self.search_path[idx] == hash {
                    return true;
                }
                if idx < 2 {
                    break;
                }
                idx -= 2;
            }
        }
        self.game_history.contains(&hash)
    }

    #[inline(always)]
    fn score_move(&self, b: &Board, m: Move, tt_move: Move, prev_move: Move, ply: usize) -> i32 {
        if m == tt_move && tt_move.0 != 0 {
            return 2_000_000;
        }
        if m.is_capture() {
            let attacker = b.mailbox[m.from()] as usize;
            let victim = if m.flags() == FLAG_EP_CAPTURE {
                PAWN
            } else {
                b.mailbox[m.to()] as usize
            };
            let cap_hist = self.capture_history[b.side][attacker][m.to()][victim] / 8;
            let mvv_lva = (victim as i32) * 32 - (attacker as i32) + cap_hist;
            if attacker > victim {
                let see_val = b.see(m, &self.tables);
                if see_val >= 0 {
                    return 500_000 + mvv_lva + see_val;
                } else {
                    return -100_000 + see_val;
                }
            }
            return 500_000 + mvv_lva;
        }
        if m.is_promotion() {
            return 450_000 + (m.promo_piece() as i32) * 10;
        }
        if ply < 64 {
            if self.killers[ply][0] == m {
                return 400_000;
            }
            if self.killers[ply][1] == m {
                return 380_000;
            }
        }
        if prev_move.0 != 0 && self.countermoves[prev_move.from()][prev_move.to()] == m {
            return 360_000;
        }
        self.history[b.side][m.from()][m.to()]
    }

    fn quiescence(&mut self, b: &Board, mut alpha: i32, beta: i32, ply: usize) -> i32 {
        self.enter_ply(b, ply);
        self.nodes += 1;
        if (ply as u8) > self.seldepth {
            self.seldepth = ply.min(63) as u8;
        }
        if (self.nodes & 2047) == 0 && self.nodes >= self.max_nodes {
            self.stop_search = true;
            return alpha;
        }

        // Hash cutoff at non-PV nodes: any stored entry comes from a deeper main search. Fail-hard, like the rest of quiescence.
        if beta - alpha == 1 {
            if let Some(tte) = self.tt_probe(b.hash) {
                let mut s = tte.score as i32;
                if s > MATE_SCORE - 100 {
                    s -= ply as i32;
                } else if s < -MATE_SCORE + 100 {
                    s += ply as i32;
                }
                match tte.flag {
                    TT_FLAG_LOWER | TT_FLAG_EXACT if s >= beta => return beta,
                    TT_FLAG_UPPER | TT_FLAG_EXACT if s <= alpha => return alpha,
                    _ => {}
                }
            }
        }

        let in_chk = b.in_check(b.side, &self.tables);

        let mut stand_pat = -INF;
        if !in_chk {
            let raw_ev = self.static_eval(b, ply);
            stand_pat = self.adjust_eval_with_corrhist(b, raw_ev);
            if stand_pat >= beta {
                return beta;
            }
            if stand_pat > alpha {
                alpha = stand_pat;
            }
        }

        if ply >= 60 {
            return if in_chk { 0 } else { stand_pat };
        }

        let mut list = MoveList::new();
        b.generate_pseudo_moves(&mut list, !in_chk, &self.tables);

        for i in 0..list.len {
            let m = list.moves[i];
            if m.is_capture() {
                let attacker = b.mailbox[m.from()] as usize;
                let victim = if m.flags() == FLAG_EP_CAPTURE { PAWN } else { b.mailbox[m.to()] as usize };
                list.scores[i] = 10_000 + (victim as i32) * 16 - (attacker as i32);
            } else {
                list.scores[i] = self.history[b.side][m.from()][m.to()];
            }
        }

        let mut legal_evasions = 0;
        for i in 0..list.len {
            let m = list.pick_next(i);
            if !in_chk && m.is_capture() && !m.is_promotion() {
                let victim = if m.flags() == FLAG_EP_CAPTURE { PAWN } else { b.mailbox[m.to()] as usize };
                if stand_pat + SEE_VALUE[victim] + 185 < alpha {
                    continue;
                }
                let attacker = b.mailbox[m.from()] as usize;
                if attacker > victim && b.see(m, &self.tables) < 0 {
                    continue;
                }
            }

            if let Some(next_b) = b.make_move(m, &self.tables) {
                legal_evasions += 1;
                let score = -self.quiescence(&next_b, -beta, -alpha, ply + 1);
                if self.stop_search {
                    return alpha;
                }
                if score >= beta {
                    return beta;
                }
                if score > alpha {
                    alpha = score;
                }
            }
        }

        if in_chk && legal_evasions == 0 {
            return -MATE_SCORE + (ply as i32);
        }

        alpha
    }

    fn negamax(
        &mut self,
        b: &Board,
        mut depth: u8,
        mut alpha: i32,
        mut beta: i32,
        ply: usize,
        allow_null: bool,
        prev_move: Move,
        excluded_move: Move,
    ) -> i32 {
        self.enter_ply(b, ply);
        if ply > 0 {
            if b.halfmove >= 100 || self.is_repetition(b.hash, ply) {
                if self.aggressive_mode {
                    return if b.side == self.root_side { -45 } else { 45 };
                }
                return 0;
            }
            // Mate-distance pruning: no line from here can beat a mate already found closer to the root.
            alpha = alpha.max(-MATE_SCORE + ply as i32);
            beta = beta.min(MATE_SCORE - ply as i32 - 1);
            if alpha >= beta {
                return alpha;
            }
        }

        if ply < 64 {
            self.search_path[ply] = b.hash;
            if (ply as u8) > self.seldepth {
                self.seldepth = ply as u8;
            }
        }

        let in_chk = b.in_check(b.side, &self.tables);
        if in_chk && depth < 16 {
            depth += 1; // Check extension
        }

        if depth == 0 || ply >= 60 {
            return self.quiescence(b, alpha, beta, ply);
        }

        self.nodes += 1;
        if (self.nodes & 2047) == 0 && self.nodes >= self.max_nodes {
            self.stop_search = true;
            return alpha;
        }

        let is_pv = (beta - alpha) > 1;
        let orig_alpha = alpha;
        let mut tt_move = Move::default();
        let mut tt_entry_opt = None;

        if excluded_move.0 == 0 {
            if let Some(tt_entry) = self.tt_probe(b.hash) {
                tt_entry_opt = Some(tt_entry);
                tt_move = tt_entry.best_move;
                if ply > 0 && !is_pv && tt_entry.depth >= depth {
                    let mut tt_score = tt_entry.score as i32;
                    if tt_score > MATE_SCORE - 100 {
                        tt_score -= ply as i32;
                    } else if tt_score < -MATE_SCORE + 100 {
                        tt_score += ply as i32;
                    }
                    match tt_entry.flag {
                        TT_FLAG_EXACT => return tt_score,
                        TT_FLAG_LOWER => alpha = alpha.max(tt_score),
                        TT_FLAG_UPPER => beta = beta.min(tt_score),
                        _ => {}
                    }
                    if alpha >= beta {
                        return tt_score;
                    }
                }
            }
        }

        // Internal Iterative Reduction (IIR)
        if depth >= 4 && tt_move.0 == 0 && excluded_move.0 == 0 && (is_pv || allow_null) {
            depth -= 1;
        }

        let raw_static_eval = if in_chk {
            -INF
        } else {
            self.static_eval(b, ply)
        };
        let static_eval = if in_chk {
            -INF
        } else {
            let ev = self.adjust_eval_with_corrhist(b, raw_static_eval);
            self.eval_stack[ply] = ev;
            ev
        };

        let improving = !in_chk && ply >= 2 && self.eval_stack[ply] > self.eval_stack[ply - 2];

        // Pruning eval: the hash score is a better estimate than the static eval when its bound points the right way.
        let mut prune_eval = static_eval;
        if let (false, Some(tte)) = (in_chk, tt_entry_opt) {
            let tts = tte.score as i32;
            if tts.abs() < MATE_SCORE - 100
                && (tte.flag == TT_FLAG_EXACT
                    || (tte.flag == TT_FLAG_LOWER && tts > static_eval)
                    || (tte.flag == TT_FLAG_UPPER && tts < static_eval))
            {
                prune_eval = tts;
            }
        }

        // 1. Reverse Futility Pruning (Static Null-Move Pruning)
        if !is_pv && !in_chk && ply > 0 && excluded_move.0 == 0 && depth <= 6 && beta.abs() < MATE_SCORE - 100 {
            let margin = (depth as i32) * (if improving { 65 } else { 85 });
            if prune_eval - margin >= beta {
                return prune_eval - margin;
            }
        }

        // 2. Null-Move Pruning
        let non_pawn_mat = (b.occ[b.side] & !(b.pieces[b.side][PAWN] | b.pieces[b.side][KING])) != 0;
        if allow_null && !is_pv && !in_chk && ply > 0 && excluded_move.0 == 0 && depth >= 3 && non_pawn_mat && prune_eval >= beta {
            let r = if depth >= 6 { 3 } else { 2 } + ((prune_eval - beta) / 200).clamp(0, 2) as u8;
            let null_board = b.make_null_move(&self.tables);
            let score = -self.negamax(
                &null_board,
                depth.saturating_sub(1 + r),
                -beta,
                -beta + 1,
                ply + 1,
                false,
                Move::default(),
                Move::default(),
            );
            if self.stop_search {
                return alpha;
            }
            if score >= beta {
                return if score > MATE_SCORE - 100 { beta } else { score };
            }
        }

        let mut legal_moves = 0;
        let mut quiet_tried = 0;
        let mut quiets_searched = [Move(0); 64];
        let mut best_score = -INF;
        let mut best_move = Move::default();
        let mut tt_searched = false;
        let mut tt_cutoff = false;

        // ====================================================================
        // STAGE 1: STAGED TT-FIRST MOVE SEARCH (Skips full MoveList on cutoff!)
        // ====================================================================
        if tt_move.0 != 0 && tt_move != excluded_move && b.is_pseudo_legal(tt_move, &self.tables) {
            let mut extension = 0u8;
            if ply > 0 && ply < 40 && depth >= 7 && excluded_move.0 == 0 {
                if let Some(tte) = tt_entry_opt {
                    let tte_score = tte.score as i32;
                    if tte.depth >= depth - 3
                        && tte.flag != TT_FLAG_UPPER
                        && tte_score.abs() < MATE_SCORE - 200
                    {
                        let mut tt_s = tte_score;
                        if tt_s > MATE_SCORE - 100 {
                            tt_s -= ply as i32;
                        } else if tt_s < -MATE_SCORE + 100 {
                            tt_s += ply as i32;
                        }
                        let singular_beta = (tt_s - (depth as i32) * 2).max(-MATE_SCORE + 200);
                        let singular_depth = (depth - 1) / 2;
                        let s_score = self.negamax(
                            b,
                            singular_depth,
                            singular_beta - 1,
                            singular_beta,
                            ply,
                            false,
                            prev_move,
                            tt_move,
                        );
                        if self.stop_search {
                            return alpha;
                        }
                        if s_score < singular_beta {
                            extension = 1;
                        }
                    }
                }
            }

            if let Some(next_b) = b.make_move(tt_move, &self.tables) {
                tt_searched = true;
                legal_moves = 1;
                let is_quiet = !tt_move.is_capture() && !tt_move.is_promotion();
                if is_quiet {
                    quiets_searched[0] = tt_move;
                    quiet_tried = 1;
                }
                let new_depth = (depth - 1).saturating_add(extension).min(18);
                let score = -self.negamax(&next_b, new_depth, -beta, -alpha, ply + 1, true, tt_move, Move::default());
                if self.stop_search {
                    return alpha;
                }
                best_score = score;
                best_move = tt_move;
                if score > alpha {
                    alpha = score;
                }
                if alpha >= beta {
                    let bonus = ((depth as i32) * (depth as i32) * 4).min(1200);
                    if is_quiet && ply < 64 {
                        if self.killers[ply][0] != tt_move {
                            self.killers[ply][1] = self.killers[ply][0];
                            self.killers[ply][0] = tt_move;
                        }
                        let h = &mut self.history[b.side][tt_move.from()][tt_move.to()];
                        *h += bonus - (*h * bonus) / 16384;
                        if prev_move.0 != 0 {
                            self.countermoves[prev_move.from()][prev_move.to()] = tt_move;
                        }
                    } else if tt_move.is_capture() {
                        let attacker = b.mailbox[tt_move.from()] as usize;
                        let victim = if tt_move.flags() == FLAG_EP_CAPTURE { PAWN } else { b.mailbox[tt_move.to()] as usize };
                        let ch = &mut self.capture_history[b.side][attacker][tt_move.to()][victim];
                        *ch += bonus - (*ch * bonus) / 16384;
                    }
                    tt_cutoff = true;
                }
            }
        }

        // ====================================================================
        // STAGE 2: FULL MOVE GENERATION (Only executed if TT move didn't cut off!)
        // ====================================================================
        if !tt_cutoff {
        let mut list = MoveList::new();
        b.generate_pseudo_moves(&mut list, false, &self.tables);
        for i in 0..list.len {
            let m = list.moves[i];
            list.scores[i] = self.score_move(b, m, tt_move, prev_move, ply);
        }

        for i in 0..list.len {
            let m = list.pick_next(i);
            if (m == excluded_move && excluded_move.0 != 0) || (tt_searched && m == tt_move) {
                continue;
            }
            let is_quiet = !m.is_capture() && !m.is_promotion();

            // 3. Late Move Pruning (LMP), Futility Pruning & Main-Search SEE Pruning
            if !is_pv && !in_chk && ply > 0 && best_score > -MATE_SCORE + 100 {
                if is_quiet {
                    if depth <= 3 && quiet_tried >= (4 + (depth as usize) * (depth as usize) * 2) {
                        continue;
                    }
                    if depth <= 2 && prune_eval + (depth as i32) * 120 <= alpha && legal_moves > 1 {
                        continue;
                    }
                    // History pruning: skip quiet moves that keep failing low, except killers.
                    if depth <= 3
                        && legal_moves > 1
                        && self.history[b.side][m.from()][m.to()] < -250 * (depth as i32)
                        && (ply >= 64 || (self.killers[ply][0] != m && self.killers[ply][1] != m))
                    {
                        continue;
                    }
                } else if m.is_capture() && !m.is_promotion() && depth <= 4 && legal_moves > 1 {
                    // Main-Search SEE Pruning for clearly losing captures
                    let see_threshold = -90 * (depth as i32);
                    if b.see(m, &self.tables) < see_threshold {
                        continue;
                    }
                }
            }

            let extension = 0u8;

            if let Some(next_b) = b.make_move(m, &self.tables) {
                legal_moves += 1;
                if is_quiet && quiet_tried < 64 {
                    quiets_searched[quiet_tried] = m;
                    quiet_tried += 1;
                }
                let gives_check = next_b.in_check(next_b.side, &self.tables);
                let new_depth = (depth - 1).saturating_add(extension).min(18);
                let mut score;

                if legal_moves == 1 {
                    score = -self.negamax(&next_b, new_depth, -beta, -alpha, ply + 1, true, m, Move::default());
                } else {
                    // 5. Logarithmic History-Guided Late Move Reduction (LMR) — never reduces checks!
                    let mut reduction = 0u8;
                    if depth >= 3 && legal_moves >= 3 && is_quiet && !gives_check && !in_chk {
                        let d_idx = (depth as usize).min(63);
                        let m_idx = legal_moves.min(63);
                        reduction = self.lmr_table[d_idx][m_idx];
                        if is_pv {
                            reduction = reduction.saturating_sub(1);
                        }
                        if improving {
                            reduction = reduction.saturating_sub(1);
                        }
                        let hist = self.history[b.side][m.from()][m.to()];
                        if hist > 3000 {
                            reduction = reduction.saturating_sub(1);
                        } else if hist < -2000 {
                            reduction = reduction.saturating_add(1);
                        }
                        reduction = reduction.min(new_depth.saturating_sub(1));
                    }

                    let search_depth = new_depth.saturating_sub(reduction);
                    score = -self.negamax(&next_b, search_depth, -alpha - 1, -alpha, ply + 1, true, m, Move::default());
                    if score > alpha && reduction > 0 {
                        score = -self.negamax(&next_b, new_depth, -alpha - 1, -alpha, ply + 1, true, m, Move::default());
                    }
                    if score > alpha && score < beta {
                        score = -self.negamax(&next_b, new_depth, -beta, -alpha, ply + 1, true, m, Move::default());
                    }
                }

                if self.stop_search {
                    return alpha;
                }

                if score > best_score {
                    best_score = score;
                    best_move = m;
                }
                if score > alpha {
                    alpha = score;
                }
                if alpha >= beta {
                    let bonus = ((depth as i32) * (depth as i32) * 4).min(1200);
                    if is_quiet && ply < 64 {
                        if self.killers[ply][0] != m {
                            self.killers[ply][1] = self.killers[ply][0];
                            self.killers[ply][0] = m;
                        }
                        let h = &mut self.history[b.side][m.from()][m.to()];
                        *h += bonus - (*h * bonus) / 16384;

                        for q_idx in 0..quiet_tried.saturating_sub(1) {
                            let qm = quiets_searched[q_idx];
                            let qh = &mut self.history[b.side][qm.from()][qm.to()];
                            *qh -= bonus - (*qh * bonus) / 16384;
                        }

                        if prev_move.0 != 0 {
                            self.countermoves[prev_move.from()][prev_move.to()] = m;
                        }
                    } else if m.is_capture() {
                        let attacker = b.mailbox[m.from()] as usize;
                        let victim = if m.flags() == FLAG_EP_CAPTURE { PAWN } else { b.mailbox[m.to()] as usize };
                        let ch = &mut self.capture_history[b.side][attacker][m.to()][victim];
                        *ch += bonus - (*ch * bonus) / 16384;
                    }
                    break;
                }
            }
        }
        } // end if !tt_cutoff

        if legal_moves == 0 {
            if excluded_move.0 != 0 {
                return alpha;
            }
            if in_chk {
                return -MATE_SCORE + (ply as i32);
            } else {
                return 0;
            }
        }

        let flag = if best_score <= orig_alpha {
            TT_FLAG_UPPER
        } else if best_score >= beta {
            TT_FLAG_LOWER
        } else {
            TT_FLAG_EXACT
        };

        // Update Pawn-Structure Correction History when search finishes cleanly on quiet/exact nodes
        if !in_chk
            && excluded_move.0 == 0
            && (best_move.0 == 0 || !best_move.is_capture())
            && best_score.abs() < MATE_SCORE - 200
            && ((flag == TT_FLAG_EXACT)
                || (flag == TT_FLAG_LOWER && best_score > static_eval)
                || (flag == TT_FLAG_UPPER && best_score < static_eval))
        {
            self.update_corrhist(b, raw_static_eval, best_score, depth);
        }

        if excluded_move.0 == 0 {
            let mut store_score = best_score;
            if store_score > MATE_SCORE - 100 {
                store_score += ply as i32;
            } else if store_score < -MATE_SCORE + 100 {
                store_score -= ply as i32;
            }
            self.tt_store(b.hash, best_move, store_score, depth, flag);
        }

        best_score
    }

    /// PV from the hash table, starting with `first` (the move actually played) so the two never disagree.
    fn extract_pv(&self, root: &Board, first: Move, max_len: usize) -> Vec<Move> {
        let mut pv = Vec::new();
        let mut curr = *root;
        let mut visited = Vec::new();

        for i in 0..max_len.max(1) {
            let m = if i == 0 && first.0 != 0 {
                first
            } else {
                match self.tt_probe(curr.hash) {
                    Some(e) if e.best_move.0 != 0 => e.best_move,
                    _ => break,
                }
            };
            if !curr.legal_moves(&self.tables).contains(&m) {
                break;
            }
            if let Some(next_b) = curr.make_move(m, &self.tables) {
                if visited.contains(&next_b.hash) {
                    break;
                }
                visited.push(next_b.hash);
                pv.push(m);
                curr = next_b;
            } else {
                break;
            }
        }
        pv
    }

    pub fn lookup_book_move(&self, board: &Board) -> Option<Move> {
        if !self.use_book {
            return None;
        }
        let book = if self.aggressive_mode {
            &self.aggressive_book
        } else {
            &self.opening_book
        };
        for &(hash, mv) in book {
            if hash == board.hash && board.legal_moves(&self.tables).contains(&mv) {
                return Some(mv);
            }
        }
        // Fallback to standard GM book if aggressive book doesn't have the exact sideline
        if self.aggressive_mode {
            for &(hash, mv) in &self.opening_book {
                if hash == board.hash && board.legal_moves(&self.tables).contains(&mv) {
                    return Some(mv);
                }
            }
        }
        None
    }

    pub fn search_position(&mut self, fen: &str, max_depth: u8) -> String {
        let board = match Board::from_fen(fen, &self.tables) {
            Some(b) => b,
            None => {
                self.last_result_json = r#"{"error":"Invalid FEN"}"#.to_string();
                return self.last_result_json.clone();
            }
        };

        self.acc_stack[0] = board.nnue_refresh(&self.tables);
        self.acc_valid[0] = true;
        self.nodes = 0;
        self.stop_search = false;
        self.best_move = Move::default();
        self.best_score = 0;
        self.completed_depth = 0;
        self.killers = [[Move::default(); 2]; 64];
        self.aggressive_mode = max_depth == 10;
        self.root_side = board.side;

        // ====================================================================
        // LEVEL 1 (~1000 ELO HUMAN-LIKE BEGINNER/CASUAL MODE)
        // - Skips the GM Opening Book
        // - Evaluates all legal moves at 1-ply + shallow 1-capture lookahead
        // - Adds human-like positional noise (+-65 cp) seeded by board hash
        //   so it plays natural developing moves, spots obvious 1-move mates/captures,
        //   but misses multi-move tactics like a real ~1000 Elo player.
        // ====================================================================
        if max_depth <= 1 {
            let legal = board.legal_moves(&self.tables);
            if legal.is_empty() {
                self.last_result_json = r#"{"bestMove":"0000","fromSq":0,"toSq":0,"scoreCp":0,"whiteScoreCp":0,"isMate":false,"mateIn":0,"depth":1,"nodes":0,"side":"w","pv":""}"#.to_string();
                return self.last_result_json.clone();
            }

            let mut best_noisy_score = -INF;
            let mut chosen_move = legal[0];
            let mut chosen_true_score = 0;
            let mut rng = board.hash ^ 0xA5A5_5A5A_F0F0_0F0Fu64;

            for m in legal {
                if let Some(next_b) = board.make_move(m, &self.tables) {
                    self.nodes += 1;
                    // Check if move delivers immediate checkmate
                    let opp_legal = next_b.legal_moves(&self.tables);
                    let true_score = if opp_legal.is_empty() {
                        if next_b.in_check(next_b.side, &self.tables) {
                            MATE_SCORE - 1
                        } else {
                            0
                        }
                    } else {
                        // 1-ply static eval + check if opponent has an immediate winning recapture
                        // `next_b.evaluate()` is from the opponent's perspective, so higher = better for opponent
                        let mut best_opp_score = next_b.evaluate(&self.tables);
                        let mut cap_list = MoveList::new();
                        next_b.generate_pseudo_moves(&mut cap_list, true, &self.tables);
                        for idx in 0..cap_list.len {
                            let cap_m = cap_list.moves[idx];
                            if next_b.see(cap_m, &self.tables) >= 0 {
                                if let Some(after_cap) = next_b.make_move(cap_m, &self.tables) {
                                    self.nodes += 1;
                                    // `after_cap.evaluate()` is from our perspective, so `-after_cap.evaluate()` is opponent's score
                                    let opp_score_after_cap = -after_cap.evaluate(&self.tables);
                                    if opp_score_after_cap > best_opp_score {
                                        best_opp_score = opp_score_after_cap;
                                    }
                                }
                            }
                        }
                        -best_opp_score
                    };

                    // Deterministic xorshift noise in [-70..+70] centipawns (~1000 Elo inaccuracy)
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    let noise = ((rng % 141) as i32) - 70;
                    let noisy_score = if true_score > MATE_SCORE - 100 {
                        true_score // Always take mate-in-1 if spotted
                    } else {
                        true_score + noise
                    };

                    if noisy_score > best_noisy_score {
                        best_noisy_score = noisy_score;
                        chosen_move = m;
                        chosen_true_score = true_score;
                    }
                }
            }

            self.best_move = chosen_move;
            self.best_score = chosen_true_score;
            self.completed_depth = 1;
            self.seldepth = 2;
            self.pv_string = format!("{} (~1000 Elo Mode)", chosen_move.to_uci());
            return self.result_json(board.side);
        }

        // 1. Check Embedded Grandmaster / Gambit Opening Book first (for levels >= 2)!
        if let Some(book_mv) = self.lookup_book_move(&board) {
            self.best_move = book_mv;
            self.best_score = board.evaluate_ext(&self.tables, self.aggressive_mode, self.root_side);
            self.completed_depth = 12; // Book move depth indicator
            self.seldepth = 12;
            self.nodes = 1;
            let book_label = if self.aggressive_mode { "Aggressive Gambit Book" } else { "GM Book" };
            self.pv_string = format!("{} ({})", book_mv.to_uci(), book_label);
            return self.result_json(board.side);
        }

        // Advance TT generation age & age history tables across moves
        self.seldepth = 0;
        self.tt_age = self.tt_age.wrapping_add(1);
        for c in 0..2 {
            for f in 0..64 {
                for t in 0..64 {
                    self.history[c][f][t] /= 2;
                }
            }
            for a in 0..6 {
                for sq in 0..64 {
                    for v in 0..6 {
                        self.capture_history[c][a][sq][v] /= 2;
                    }
                }
            }
        }

        let raw_min_depth = if self.aggressive_mode { 8 } else { max_depth.clamp(1, 12) };
        let max_adaptive_depth = if self.max_depth_cap > 0 {
            self.max_depth_cap.clamp(1, 16)
        } else {
            (raw_min_depth + 6).min(16)
        };
        let min_guaranteed_depth = raw_min_depth.min(max_adaptive_depth);
        let soft_node_target: u64 = if self.custom_soft_nodes > 0 {
            self.custom_soft_nodes
        } else {
            match min_guaranteed_depth {
                1..=4 => 12_000,
                5 => 30_000,
                6 => 80_000,
                7 => 180_000,
                8 => if self.aggressive_mode { 240_000 } else { 380_000 },
                _ => 800_000,
            }
        };
        self.max_nodes = soft_node_target * 4;

        let mut prev_score = 0i32;

        for d in 1..=max_adaptive_depth {
            let mut alpha = -INF;
            let mut beta = INF;
            let mut delta = 28;

            if d >= 5 {
                alpha = (prev_score - delta).max(-INF);
                beta = (prev_score + delta).min(INF);
            }

            let mut score;
            loop {
                score = self.negamax(&board, d, alpha, beta, 0, true, Move::default(), Move::default());
                if self.stop_search {
                    break;
                }
                if score <= alpha {
                    beta = (alpha + beta) / 2;
                    alpha = (score - delta).max(-INF);
                    delta += delta / 2 + 10;
                } else if score >= beta {
                    beta = (score + delta).min(INF);
                    delta += delta / 2 + 10;
                } else {
                    break;
                }
                if delta > 800 {
                    alpha = -INF;
                    beta = INF;
                }
            }

            if self.stop_search && d > 1 {
                break;
            }

            if let Some(entry) = self.tt_probe(board.hash) {
                if entry.best_move.0 != 0 {
                    self.best_move = entry.best_move;
                }
            }
            self.best_score = score;
            prev_score = score;
            self.completed_depth = d;

            if score.abs() > MATE_SCORE - 100 {
                break;
            }
            if d >= min_guaranteed_depth && self.nodes >= soft_node_target {
                break;
            }
        }

        if self.best_move.0 == 0 {
            if let Some(&first_legal) = board.legal_moves(&self.tables).first() {
                self.best_move = first_legal;
            }
        }

        let pv_moves = self.extract_pv(&board, self.best_move, self.completed_depth as usize);
        let pv_strs: Vec<String> = pv_moves.iter().map(|m| m.to_uci()).collect();
        self.pv_string = pv_strs.join(" ");

        self.result_json(board.side)
    }

    /// The JSON the extension reads, built from best_move/best_score and the search stats.
    fn result_json(&mut self, side: usize) -> String {
        let white_score = if side == WHITE { self.best_score } else { -self.best_score };
        let is_mate = self.best_score.abs() > MATE_SCORE - 100;
        let mate_in = if is_mate {
            let moves_to_mate = (MATE_SCORE - self.best_score.abs() + 1) / 2;
            if white_score > 0 { moves_to_mate } else { -moves_to_mate }
        } else {
            0
        };
        self.last_result_json = format!(
            r#"{{"bestMove":"{}","fromSq":{},"toSq":{},"scoreCp":{},"whiteScoreCp":{},"isMate":{},"mateIn":{},"depth":{},"seldepth":{},"nodes":{},"hashMb":{},"ttFillPct":{},"side":"{}","pv":"{}"}}"#,
            self.best_move.to_uci(),
            self.best_move.from(),
            self.best_move.to(),
            self.best_score,
            white_score,
            is_mate,
            mate_in,
            self.completed_depth,
            self.seldepth.max(self.completed_depth),
            self.nodes,
            self.tt_hash_mb,
            self.tt_fill_pct(),
            if side == WHITE { "w" } else { "b" },
            self.pv_string
        );
        self.last_result_json.clone()
    }
}
