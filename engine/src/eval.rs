//! Static evaluation: PeSTO tables and hand-crafted terms, the NNUE output layer, and the hybrid blend.
use crate::{board::*, nnue::*, tables::*, types::*};

// ============================================================================
// PE-STO TAPERED EVALUATION TABLES & STRUCTURAL BONUSES
// ============================================================================

pub(crate) const MG_VALUE: [i32; 6] = [82, 337, 365, 477, 1025, 0];
pub(crate) const EG_VALUE: [i32; 6] = [94, 281, 297, 512, 936, 0];
pub(crate) const PHASE_INC: [i32; 6] = [0, 1, 1, 2, 4, 0];
pub(crate) const SEE_VALUE: [i32; 7] = [100, 325, 335, 500, 975, 20000, 0];

// Passed pawn bonuses by relative rank (0..7)
pub(crate) const PASSED_PAWN_MG: [i32; 8] = [0, 8, 16, 30, 58, 102, 165, 0];
pub(crate) const PASSED_PAWN_EG: [i32; 8] = [0, 14, 28, 54, 95, 158, 245, 0];

// Calibrated King danger table indexed by attack units (0..63)
// Prevents false sacrifice of a minor piece (330cp) just to strips 1 shield pawn!
pub(crate) const KING_DANGER: [i32; 64] = [
      0,   0,   1,   2,   4,   7,  11,  16,
     22,  29,  38,  48,  60,  74,  90, 108,
    128, 150, 174, 200, 228, 258, 290, 324,
    360, 398, 438, 480, 525, 570, 615, 660,
    700, 740, 780, 820, 860, 900, 900, 900,
    900, 900, 900, 900, 900, 900, 900, 900,
    900, 900, 900, 900, 900, 900, 900, 900,
    900, 900, 900, 900, 900, 900, 900, 900,
];

pub(crate) const MG_PAWN_TABLE: [i32; 64] = [
      0,   0,   0,   0,   0,   0,   0,   0,
     98, 134,  61,  95,  68, 126,  34, -11,
     -6,   7,  26,  31,  65,  56,  25, -20,
    -14,  13,   6,  21,  23,  12,  17, -23,
    -27,  -2,  -5,  12,  17,   6,  10, -25,
    -26,  -4,  -4, -10,   3,   3,  33, -12,
    -35,  -1, -20, -23, -15,  24,  38, -22,
      0,   0,   0,   0,   0,   0,   0,   0,
];

pub(crate) const EG_PAWN_TABLE: [i32; 64] = [
      0,   0,   0,   0,   0,   0,   0,   0,
    178, 173, 158, 134, 147, 132, 165, 187,
     94, 100,  85,  67,  56,  53,  82,  84,
     32,  24,  13,   5,  -2,   4,  17,  17,
     13,   9,  -3,  -7,  -7,  -8,   3,  -1,
      4,   7,  -6,   1,   0,  -5,  -1,  -8,
     13,   8,   8,  10,  13,   0,   2,  -7,
      0,   0,   0,   0,   0,   0,   0,   0,
];

pub(crate) const MG_KNIGHT_TABLE: [i32; 64] = [
   -167, -89, -34, -49,  61, -97, -15, -107,
    -73, -41,  72,  36,  23,  62,   7,  -17,
    -47,  60,  37,  65,  84, 129,  73,   44,
     -9,  17,  19,  53,  37,  69,  18,   22,
    -13,   4,  16,  13,  28,  19,  21,   -8,
    -23,  -9,  12,  10,  19,  17,  25,  -16,
    -29, -53, -12,  -3,  -1,  18, -14,  -19,
   -105, -21, -58, -33, -17, -28, -19,  -23,
];

pub(crate) const EG_KNIGHT_TABLE: [i32; 64] = [
    -58, -38, -13, -28, -31, -27, -63, -99,
    -25,  -8, -25,  -2,  -9, -25, -24, -52,
    -24, -20,  10,   9,  -1,  -9, -19, -41,
    -17,   3,  22,  22,  22,  11,   8, -18,
    -18,  -6,  16,  25,  16,  17,   4, -18,
    -23,  -3,  -1,  15,  10,  -3, -20, -22,
    -42, -20, -10,  -5,  -2, -20, -23, -44,
    -29, -51, -23, -15, -22, -18, -50, -64,
];

pub(crate) const MG_BISHOP_TABLE: [i32; 64] = [
    -29,   4, -82, -37, -25, -42,   7,  -8,
    -26,  16, -18, -13,  30,  59,  18, -47,
    -16,  37,  43,  40,  35,  50,  37,  -2,
     -4,   5,  19,  50,  37,  37,   7,  -2,
     -6,  13,  13,  26,  34,  12,  10,   4,
      0,  15,  15,  15,  14,  27,  18,  10,
      4,  15,  16,   0,   7,  21,  33,   1,
    -33,  -3, -14, -21, -13, -12, -39, -21,
];

pub(crate) const EG_BISHOP_TABLE: [i32; 64] = [
    -14, -21, -11,  -8,  -7,  -9, -17, -24,
     -8,  -4,   7, -12,  -3, -13,  -4, -14,
      2,  -8,   0,  -1,  -2,   6,   0,   4,
     -3,   9,  12,   9,  14,  10,   3,   2,
     -6,   3,  13,  19,   7,  10,  -3,  -9,
    -12,  -3,   8,  10,  13,   3,  -7, -15,
    -14, -18,  -7,  -1,   4,  -9, -15, -27,
    -23,  -9, -23,  -5,  -9, -16,  -5, -17,
];

pub(crate) const MG_ROOK_TABLE: [i32; 64] = [
     32,  42,  32,  51,  63,   9,  31,  43,
     27,  32,  58,  62,  80,  67,  26,  44,
     -5,  19,  26,  36,  17,  45,  61,  16,
    -24, -11,   7,  26,  24,  35,  -8, -20,
    -36, -26, -12,  -1,   9,  -7,   6, -23,
    -45, -25, -16, -17,   3,   0,  -5, -33,
    -44, -16, -20,  -9,  -1,  11,  -6, -71,
    -19, -13,   1,  17,  16,   7, -37, -26,
];

pub(crate) const EG_ROOK_TABLE: [i32; 64] = [
     13,  10,  18,  15,  12,  12,   8,   5,
     11,  13,  13,  11,  -3,   3,   8,   3,
      7,   7,   7,   5,   4,  -3,  -5,  -3,
      4,   3,  13,   1,  2,   1,  -1,   2,
      3,   5,   8,   4,  -5,  -6,  -8, -11,
     -4,   0,  -5,  -1,  -7, -12,  -8, -16,
     -6,  -6,   0,   2,  -9,  -9, -11,  -3,
     -9,   2,   3,  -1,  -5, -13,   4, -20,
];

pub(crate) const MG_QUEEN_TABLE: [i32; 64] = [
    -28,   0,  29,  12,  59,  44,  43,  45,
    -24, -39,  -5,   1, -16,  57,  28,  54,
    -13, -17,   7,   8,  29,  56,  47,  57,
    -27, -27, -16, -16,  -1,  17,  -2,   1,
     -9, -26,  -9, -10,  -2,  -4,   3,  -3,
    -14,   2, -11,  -2,  -5,   2,  14,   5,
    -35,  -8,  11,   2,   8,  15,  -3,   1,
     -1, -18,  -9,  10, -15, -25, -31, -50,
];

pub(crate) const EG_QUEEN_TABLE: [i32; 64] = [
     -9,  22,  22,  27,  27,  19,  10,  20,
    -17,  20,  32,  41,  58,  25,  30,   0,
    -20,   6,   9,  49,  47,  35,  19,   9,
      3,  22,  24,  45,  57,  40,  57,  36,
    -18,  28,  19,  47,  31,  34,  39,  23,
    -16, -27,  15,   6,   9,  17,  10,   5,
    -22, -23, -30, -16, -16, -23, -36, -32,
    -33, -28, -22, -43,  -5, -32, -20, -41,
];

pub(crate) const MG_KING_TABLE: [i32; 64] = [
    -65,  23,  16, -15, -56, -34,   2,  13,
     29,  -1, -20,  -7,  -8,  -4, -38, -29,
     -9,  24,   2, -16, -20,   6,  22, -22,
    -17, -20, -12, -27, -30, -25, -14, -36,
    -49,  -1, -27, -39, -46, -44, -33, -51,
    -14, -14, -22, -46, -44, -30, -15, -27,
      1,   7,  -8, -64, -43, -16,   9,   8,
    -15,  36,  12, -54,   8, -28,  24,  14,
];

pub(crate) const EG_KING_TABLE: [i32; 64] = [
    -74, -35, -18, -18, -11,  15,   4, -17,
    -12,  17,  14,  17,  17,  38,  23,  11,
     10,  17,  23,  15,  20,  45,  44,  13,
     -8,  22,  24,  27,  26,  33,  26,   3,
    -18,  -4,  21,  24,  27,  23,   9, -11,
    -19,  -3,  11,  21,  23,  16,   7,  -9,
    -27, -11,   4,  13,  14,   4,  -5, -17,
    -53, -34, -21, -11, -28, -14, -24, -43,
];

pub(crate) const MG_PST: [[i32; 64]; 6] = [
    MG_PAWN_TABLE,
    MG_KNIGHT_TABLE,
    MG_BISHOP_TABLE,
    MG_ROOK_TABLE,
    MG_QUEEN_TABLE,
    MG_KING_TABLE,
];

pub(crate) const EG_PST: [[i32; 64]; 6] = [
    EG_PAWN_TABLE,
    EG_KNIGHT_TABLE,
    EG_BISHOP_TABLE,
    EG_ROOK_TABLE,
    EG_QUEEN_TABLE,
    EG_KING_TABLE,
];


/// sum over j of clamp(acc[j], 0, 64)^2 * w2[j]. Squares fit i16 (64^2 = 4096) and
/// NnueNet::from_bytes asserts the total (hence every partial sum) fits i32.
#[inline(always)]
pub(crate) fn nnue_dot(acc: &[i16; NNUE_HIDDEN], w2: &[i16; NNUE_HIDDEN]) -> i32 {
    let mut dot = 0i32;
    for j in 0..NNUE_HIDDEN {
        let c = acc[j].clamp(0, 64);
        dot += ((c * c) as i32) * (w2[j] as i32);
    }
    dot
}

impl Board {
    // ========================================================================
    // RICH BITBOARD EVALUATION (With Optional Aggressive Berserker Mode!)
    // ========================================================================

    /// NNUE score from scratch (tools and tests; the search uses its accumulator stack).
    pub fn evaluate_nnue(&self, tables: &Tables) -> i32 {
        self.evaluate_nnue_acc(tables, &self.nnue_refresh(tables))
    }

    #[inline(always)]
    pub(crate) fn evaluate_nnue_acc(&self, tables: &Tables, acc: &[i16; NNUE_HIDDEN]) -> i32 {
        let sum = nnue_dot(acc, &tables.nnue.w2) as i64 + tables.nnue.b2 as i64;
        let white_cp = ((sum * 400) >> 18) as i32;
        if self.side == WHITE { white_cp } else { -white_cp }
    }

    #[inline(always)]
    pub fn evaluate(&self, tables: &Tables) -> i32 {
        self.evaluate_ext(tables, false, self.side)
    }

    /// Full evaluation with the accumulator computed from scratch (tools, book and Level 1 paths).
    pub fn evaluate_ext(&self, tables: &Tables, aggressive: bool, root_side: usize) -> i32 {
        self.evaluate_ext_acc(tables, aggressive, root_side, &self.nnue_refresh(tables))
    }

    // Kept out of line: inlining the whole eval into negamax/quiescence costs ~20% NPS.
    #[inline(never)]
    pub(crate) fn evaluate_ext_acc(&self, tables: &Tables, aggressive: bool, root_side: usize, acc: &[i16; NNUE_HIDDEN]) -> i32 {
        let hce_score = self.evaluate_hce(tables, aggressive, root_side);
        let nnue_score = self.evaluate_nnue_acc(tables, acc);

        // Hybrid NNUE + HCE blend; nnue_pct = NNUE share in percent [normal, aggressive]
        let p = tables.nnue_pct[aggressive as usize];
        let mut score = (hce_score * (100 - p) + nnue_score * p) / 100;

        // Endgame drawishness scaling (Opposite-colored bishops with only pawns)
        if self.phase == 2
            && self.pieces[WHITE][BISHOP].count_ones() == 1
            && self.pieces[BLACK][BISHOP].count_ones() == 1
        {
            let wb_sq = self.pieces[WHITE][BISHOP].trailing_zeros() as usize;
            let bb_sq = self.pieces[BLACK][BISHOP].trailing_zeros() as usize;
            let wb_color = ((wb_sq / 8) + (wb_sq % 8)) & 1;
            let bb_color = ((bb_sq / 8) + (bb_sq % 8)) & 1;
            if wb_color != bb_color {
                score /= 2;
            }
        }

        score
    }

    /// Hand-crafted (PeSTO + bitboard terms) evaluation alone, side-to-move view.
    #[inline(always)]
    pub fn evaluate_hce(&self, tables: &Tables, aggressive: bool, root_side: usize) -> i32 {
        let mut mg = self.mg_pst;
        let mut eg = self.eg_pst;

        let w_pawns = self.pieces[WHITE][PAWN];
        let b_pawns = self.pieces[BLACK][PAWN];
        let pawn_attacks = [
            all_pawn_attacks(w_pawns, WHITE),
            all_pawn_attacks(b_pawns, BLACK),
        ];

        let king_sq = [
            if self.pieces[WHITE][KING] != 0 { self.pieces[WHITE][KING].trailing_zeros() as usize } else { 4 },
            if self.pieces[BLACK][KING] != 0 { self.pieces[BLACK][KING].trailing_zeros() as usize } else { 60 },
        ];

        let mut all_non_pawn_attacks = [0u64; 2];

        for color in 0..2 {
            let them = 1 - color;
            let is_agg_side = aggressive && color == root_side;
            let our_pawns = self.pieces[color][PAWN];
            let their_pawns = self.pieces[them][PAWN];
            let our_occ = self.occ[color];
            let safe_squares = !our_occ & !pawn_attacks[them];
            let enemy_king_zone = tables.king_zone[king_sq[them]];

            let mut attack_units = 0usize;
            let mut attacker_count = 0usize;

            // 1. Bishop pair bonus
            if self.pieces[color][BISHOP].count_ones() >= 2 {
                mg[color] += if is_agg_side { 46 } else { 34 };
                eg[color] += 52;
            }

            // 2. Pawn Structure: Passed, Isolated, Doubled, Phalanx/Supported, Pawn Threats
            let mut p_bb = our_pawns;
            let phalanx = our_pawns & ((our_pawns << 1 & !0x0101010101010101u64) | (our_pawns >> 1 & !0x8080808080808080u64));
            let supported = our_pawns & pawn_attacks[color];
            let sup_cnt = (phalanx | supported).count_ones() as i32;
            mg[color] += sup_cnt * 8;
            eg[color] += sup_cnt * 6;

            // Pawns attacking enemy non-pawn pieces (direct tactical threat bonus)
            let enemy_minors_majors = self.occ[them] & !their_pawns & !self.pieces[them][KING];
            let threatened_by_pawn = (pawn_attacks[color] & enemy_minors_majors).count_ones() as i32;
            mg[color] += threatened_by_pawn * (if is_agg_side { 42 } else { 28 });
            eg[color] += threatened_by_pawn * 22;

            // In Aggressive Mode: Pawn-Storm bonus towards enemy King's flank & Space invasion bonus!
            // Guarded by Sacrifice Soundness Check: only incentivize speculative sacrifices when our
            // base material/PST deficit (`them_mg - our_mg`) is within a single minor piece (<= 330cp).
            let base_deficit = self.mg_pst[them] - self.mg_pst[color];
            let sound_to_sac = is_agg_side && base_deficit <= 330;

            if is_agg_side {
                let enemy_half = if color == WHITE { 0xFFFFFFFF00000000u64 } else { 0x00000000FFFFFFFFu64 };
                let enemy_k_file = king_sq[them] % 8;
                let storm_files = tables.file_mask[enemy_k_file] | tables.adjacent_files[enemy_k_file];
                let storm_pawns = our_pawns & storm_files & enemy_half;
                mg[color] += (storm_pawns.count_ones() as i32) * (if sound_to_sac { 24 } else { 12 });

                // Keep Queens & Pieces on the board to attack, but don't over-inflate when already down >1 piece!
                if sound_to_sac {
                    let non_pawn_pieces = (self.occ[color] & !our_pawns & !self.pieces[color][KING]).count_ones() as i32;
                    mg[color] += non_pawn_pieces * 10;
                    if self.pieces[color][QUEEN] != 0 {
                        mg[color] += 28;
                    }
                }
            }

            while p_bb != 0 {
                let sq = p_bb.trailing_zeros() as usize;
                p_bb &= p_bb - 1;
                let f = sq % 8;
                let r = sq / 8;
                let rel_r = if color == WHITE { r } else { 7 - r };

                // Isolated pawn penalty
                if (our_pawns & tables.adjacent_files[f]) == 0 {
                    mg[color] -= 13;
                    eg[color] -= 17;
                }

                // Doubled pawn penalty
                if (our_pawns & tables.forward_file_mask[color][sq]) != 0 {
                    mg[color] -= 11;
                    eg[color] -= 18;
                }

                // Passed pawn evaluation
                if (their_pawns & tables.passed_mask[color][sq]) == 0 {
                    let mut mg_bonus = PASSED_PAWN_MG[rel_r];
                    let mut eg_bonus = PASSED_PAWN_EG[rel_r];

                    let stop_sq = if color == WHITE { sq + 8 } else { sq.saturating_sub(8) };
                    if stop_sq < 64 {
                        if (self.all_occ & (1u64 << stop_sq)) == 0 {
                            // Free to advance
                            mg_bonus += mg_bonus / 4;
                            eg_bonus += eg_bonus / 3;
                        } else if (self.occ[them] & (1u64 << stop_sq)) != 0 {
                            // Blockaded by an enemy piece (Nimzowitsch blockade penalty!)
                            mg_bonus /= 2;
                            eg_bonus = (eg_bonus * 3) / 5;
                        }
                    }

                    // Connected/protected passed pawn bonus
                    if ((1u64 << sq) & (phalanx | supported)) != 0 {
                        mg_bonus += mg_bonus / 4;
                        eg_bonus += eg_bonus / 4;
                    }

                    // Outside passed pawn bonus (on a/b or g/h file when enemy pawns are on the other wing)
                    if !(2..=5).contains(&f) && their_pawns != 0 {
                        let same_wing_files = if f <= 1 {
                            tables.file_mask[0] | tables.file_mask[1] | tables.file_mask[2]
                        } else {
                            tables.file_mask[5] | tables.file_mask[6] | tables.file_mask[7]
                        };
                        if (their_pawns & same_wing_files) == 0 {
                            eg_bonus += 28;
                        }
                    }

                    // Rook behind passed pawn (Tarrasch rule)
                    let rear_mask = tables.forward_file_mask[them][sq];
                    if (self.pieces[color][ROOK] & rear_mask) != 0 {
                        mg_bonus += 18;
                        eg_bonus += 28;
                    }
                    if (self.pieces[them][ROOK] & rear_mask) != 0 {
                        mg_bonus -= 16;
                        eg_bonus -= 24;
                    }

                    // King proximity in endgame
                    let own_k_dist = ((king_sq[color] / 8) as i32 - (stop_sq / 8) as i32).abs()
                        .max(((king_sq[color] % 8) as i32 - (stop_sq % 8) as i32).abs());
                    let opp_k_dist = ((king_sq[them] / 8) as i32 - (stop_sq / 8) as i32).abs()
                        .max(((king_sq[them] % 8) as i32 - (stop_sq % 8) as i32).abs());
                    eg_bonus += (opp_k_dist * 5 - own_k_dist * 2) * (rel_r as i32).saturating_sub(2);

                    // Rule of the Square (Unstoppable Passed Pawn when opponent has only King + Pawns)
                    let enemy_non_pawns = self.occ[them] & !their_pawns & !self.pieces[them][KING];
                    if enemy_non_pawns == 0 && (self.all_occ & tables.forward_file_mask[color][sq]) == 0 {
                        let promo_sq = if color == WHITE { 56 + f } else { f };
                        let steps_to_queen = (7 - rel_r).max(1) as i32;
                        let king_to_promo = ((king_sq[them] / 8) as i32 - (promo_sq / 8) as i32).abs()
                            .max(((king_sq[them] % 8) as i32 - (promo_sq % 8) as i32).abs());
                        let tempo = if self.side == them { 1 } else { 0 };
                        if king_to_promo - tempo > steps_to_queen {
                            eg_bonus += 420;
                        }
                    }

                    mg[color] += mg_bonus;
                    eg[color] += eg_bonus;
                }
            }

            // 3. Knights: Mobility + Outpost + King Attack
            let mut n_bb = self.pieces[color][KNIGHT];
            while n_bb != 0 {
                let sq = n_bb.trailing_zeros() as usize;
                n_bb &= n_bb - 1;
                let att = tables.knight_attacks[sq];
                all_non_pawn_attacks[color] |= att;
                let mob = (att & safe_squares).count_ones() as i32;
                mg[color] += (mob - 4) * 4;
                eg[color] += (mob - 4) * 3;

                let rel_r = if color == WHITE { sq / 8 } else { 7 - (sq / 8) };
                if (3..=5).contains(&rel_r) && ((1u64 << sq) & pawn_attacks[color]) != 0 {
                    let enemy_pawn_files = tables.adjacent_files[sq % 8] & tables.passed_mask[color][sq];
                    if (their_pawns & enemy_pawn_files) == 0 {
                        mg[color] += 24;
                        eg[color] += 16;
                    }
                }

                let kz = (att & enemy_king_zone).count_ones() as usize;
                if kz > 0 {
                    attacker_count += 1;
                    attack_units += kz * 2;
                }
            }

            // 4. Bishops: Mobility + Outpost + Bad Bishop + King Attack
            let mut b_bb = self.pieces[color][BISHOP];
            while b_bb != 0 {
                let sq = b_bb.trailing_zeros() as usize;
                b_bb &= b_bb - 1;
                let att = tables.bishop_attacks(sq, self.all_occ);
                all_non_pawn_attacks[color] |= att;
                let mob = (att & safe_squares).count_ones() as i32;
                mg[color] += (mob - 6) * 4;
                eg[color] += (mob - 6) * 3;

                // Bishop outpost
                let rel_r = if color == WHITE { sq / 8 } else { 7 - (sq / 8) };
                if (3..=5).contains(&rel_r) && ((1u64 << sq) & pawn_attacks[color]) != 0 {
                    let enemy_pawn_files = tables.adjacent_files[sq % 8] & tables.passed_mask[color][sq];
                    if (their_pawns & enemy_pawn_files) == 0 {
                        mg[color] += 16;
                        eg[color] += 12;
                    }
                }

                // Bad bishop penalty (central own pawns locked on same color squares as bishop)
                let is_light_sq = (((sq / 8) + (sq % 8)) & 1) != 0;
                let color_mask = if is_light_sq { 0x55AA55AA55AA55AAu64 } else { 0xAA55AA55AA55AA55u64 };
                let central_pawns_same_color = (our_pawns & color_mask & 0x00003C3C3C3C0000u64).count_ones() as i32;
                mg[color] -= central_pawns_same_color * 5;
                eg[color] -= central_pawns_same_color * 7;

                let kz = (att & enemy_king_zone).count_ones() as usize;
                if kz > 0 {
                    attacker_count += 1;
                    attack_units += kz * 2;
                }
            }

            // 5. Rooks: Mobility + Open/Semi-Open Files + 7th Rank + King Attack
            let mut r_bb = self.pieces[color][ROOK];
            while r_bb != 0 {
                let sq = r_bb.trailing_zeros() as usize;
                r_bb &= r_bb - 1;
                let f = sq % 8;
                let rel_r = if color == WHITE { sq / 8 } else { 7 - (sq / 8) };
                let att = tables.rook_attacks(sq, self.all_occ);
                all_non_pawn_attacks[color] |= att;
                let mob = (att & safe_squares).count_ones() as i32;
                mg[color] += (mob - 7) * 2;
                eg[color] += (mob - 7) * 3;

                if (our_pawns & tables.file_mask[f]) == 0 {
                    if (their_pawns & tables.file_mask[f]) == 0 {
                        mg[color] += 25;
                        eg[color] += 15;
                    } else {
                        mg[color] += 14;
                        eg[color] += 8;
                    }
                }

                // Rook on 7th rank when enemy has pawns on 7th or King on 8th
                let enemy_k_rel_r = if color == WHITE { king_sq[them] / 8 } else { 7 - (king_sq[them] / 8) };
                if rel_r == 6 && (enemy_k_rel_r == 7 || (their_pawns & (0xFFu64 << (if color == WHITE { 48 } else { 8 }))) != 0) {
                    mg[color] += 22;
                    eg[color] += 32;
                }

                let kz = (att & enemy_king_zone).count_ones() as usize;
                if kz > 0 {
                    attacker_count += 1;
                    attack_units += kz * 3;
                }
            }

            // 6. Queens: Mobility + King Attack
            let mut q_bb = self.pieces[color][QUEEN];
            while q_bb != 0 {
                let sq = q_bb.trailing_zeros() as usize;
                q_bb &= q_bb - 1;
                let att = tables.bishop_attacks(sq, self.all_occ) | tables.rook_attacks(sq, self.all_occ);
                all_non_pawn_attacks[color] |= att;
                let mob = (att & safe_squares).count_ones() as i32;
                mg[color] += mob - 12;
                eg[color] += (mob - 12) * 2;

                let kz = (att & enemy_king_zone).count_ones() as usize;
                if kz > 0 {
                    attacker_count += 1;
                    attack_units += kz * 5;
                }
            }

            // 7. King Safety
            let our_k_sq = king_sq[color];
            let our_k_file = our_k_sq % 8;
            let shield_pawns = (our_pawns & tables.king_shield[color][our_k_sq]).count_ones() as i32;
            mg[color] += shield_pawns * 14;

            if !(2..=5).contains(&our_k_file) {
                for df in -1..=1i32 {
                    let nf = our_k_file as i32 + df;
                    if (0..8).contains(&nf) && (our_pawns & tables.file_mask[nf as usize]) == 0 {
                        mg[color] -= 22;
                    }
                }
            }

            // Require either a Queen present or 3+ minor/rook attackers for heavy King Danger.
            // In Aggressive Mode with Sacrifice Soundness Guard (`sound_to_sac`):
            // - Allows 1.5x King-Danger amplification when `attacker_count >= 2 && has_enemy_queen`
            //   and base material deficit is at most 1 minor piece (<= 330cp).
            // - Caps speculative compensation when already down a piece (`base_deficit > 160`) to 180cp
            //   so it plays sound gambits and single-piece sacrifices (like Evans Gambit `Nxf7! + Bxf7+!`)
            //   while refusing to throw away a second piece without concrete tactical recovery!
            let has_enemy_queen = self.pieces[color][QUEEN] != 0;
            if sound_to_sac && ((attacker_count >= 2 && has_enemy_queen) || attacker_count >= 3) {
                let danger_idx = (attack_units + attacker_count * 2).min(63);
                let raw_danger = KING_DANGER[danger_idx];
                let extra_boost = if base_deficit > 160 {
                    (raw_danger / 3).min(110)
                } else {
                    (raw_danger / 2) + (attack_units as i32) * 5
                };
                mg[color] += raw_danger + extra_boost;
            } else if (attacker_count >= 2 && has_enemy_queen) || attacker_count >= 3 {
                let danger_idx = (attack_units + attacker_count * 2).min(63);
                mg[color] += KING_DANGER[danger_idx];
            }
        }

        // 8. Hanging / Loose Piece & Minor-Attacked Major Piece Penalties
        for color in 0..2 {
            let them = 1 - color;
            let our_defended = pawn_attacks[color] | all_non_pawn_attacks[color] | tables.king_attacks[king_sq[color]];
            let their_attacks = pawn_attacks[them] | all_non_pawn_attacks[them];
            let loose_minors = (self.pieces[color][KNIGHT] | self.pieces[color][BISHOP]) & their_attacks & !our_defended;
            if loose_minors != 0 {
                let cnt = loose_minors.count_ones() as i32;
                mg[color] -= cnt * 26;
                eg[color] -= cnt * 22;
            }
            let loose_rooks = self.pieces[color][ROOK] & their_attacks & !our_defended;
            if loose_rooks != 0 {
                let cnt = loose_rooks.count_ones() as i32;
                mg[color] -= cnt * 42;
                eg[color] -= cnt * 36;
            }
        }

        // Tempo bonus
        mg[self.side] += 12;
        eg[self.side] += 6;

        let mg_score = mg[self.side] - mg[1 - self.side];
        let eg_score = eg[self.side] - eg[1 - self.side];
        let mg_phase = self.phase.clamp(0, 24);
        let eg_phase = 24 - mg_phase;

        (mg_score * mg_phase + eg_score * eg_phase) / 24
    }

}
