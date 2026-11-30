use std::sync::Mutex;

// ============================================================================
// CONSTANTS & TYPES
// ============================================================================

pub const WHITE: usize = 0;
pub const BLACK: usize = 1;

pub const PAWN: usize = 0;
pub const KNIGHT: usize = 1;
pub const BISHOP: usize = 2;
pub const ROOK: usize = 3;
pub const QUEEN: usize = 4;
pub const KING: usize = 5;

const CASTLE_WK: u8 = 1;
const CASTLE_WQ: u8 = 2;
const CASTLE_BK: u8 = 4;
const CASTLE_BQ: u8 = 8;

const FLAG_QUIET: u32 = 0;
const FLAG_DOUBLE_PAWN: u32 = 1;
const FLAG_KING_CASTLE: u32 = 2;
const FLAG_QUEEN_CASTLE: u32 = 3;
const FLAG_CAPTURE: u32 = 4;
const FLAG_EP_CAPTURE: u32 = 5;
const FLAG_PROMO_N: u32 = 8;
const FLAG_PROMO_B: u32 = 9;
const FLAG_PROMO_R: u32 = 10;
const FLAG_PROMO_Q: u32 = 11;
const FLAG_PROMO_CAP_N: u32 = 12;
const FLAG_PROMO_CAP_B: u32 = 13;
const FLAG_PROMO_CAP_R: u32 = 14;
const FLAG_PROMO_CAP_Q: u32 = 15;

const INF: i32 = 30000;
const MATE_SCORE: i32 = 29000;

#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub struct Move(pub u32);

impl Move {
    #[inline(always)]
    pub const fn new(from: usize, to: usize, flags: u32) -> Self {
        Move((from as u32) | ((to as u32) << 6) | (flags << 12))
    }
    #[inline(always)]
    pub const fn from(self) -> usize {
        (self.0 & 0x3F) as usize
    }
    #[inline(always)]
    pub const fn to(self) -> usize {
        ((self.0 >> 6) & 0x3F) as usize
    }
    #[inline(always)]
    pub const fn flags(self) -> u32 {
        (self.0 >> 12) & 0x0F
    }
    #[inline(always)]
    pub const fn is_capture(self) -> bool {
        (self.flags() & 4) != 0
    }
    #[inline(always)]
    pub const fn is_promotion(self) -> bool {
        (self.flags() & 8) != 0
    }
    #[inline(always)]
    pub const fn promo_piece(self) -> usize {
        match self.flags() & 3 {
            0 => KNIGHT,
            1 => BISHOP,
            2 => ROOK,
            _ => QUEEN,
        }
    }
    pub fn to_uci(self) -> String {
        if self.0 == 0 {
            return "0000".to_string();
        }
        let from = self.from();
        let to = self.to();
        let mut s = String::with_capacity(5);
        s.push((b'a' + (from % 8) as u8) as char);
        s.push((b'1' + (from / 8) as u8) as char);
        s.push((b'a' + (to % 8) as u8) as char);
        s.push((b'1' + (to / 8) as u8) as char);
        if self.is_promotion() {
            let c = match self.promo_piece() {
                KNIGHT => 'n',
                BISHOP => 'b',
                ROOK => 'r',
                _ => 'q',
            };
            s.push(c);
        }
        s
    }
}

// ============================================================================
// STACK-ALLOCATED MOVE LIST (Zero heap allocations during search!)
// ============================================================================

pub struct MoveList {
    pub moves: [Move; 256],
    pub scores: [i32; 256],
    pub len: usize,
}

impl MoveList {
    #[inline(always)]
    pub const fn new() -> Self {
        MoveList {
            moves: [Move(0); 256],
            scores: [0; 256],
            len: 0,
        }
    }
    #[inline(always)]
    pub fn push(&mut self, m: Move) {
        self.moves[self.len] = m;
        self.len += 1;
    }
    #[inline(always)]
    pub fn pick_next(&mut self, idx: usize) -> Move {
        let mut best_idx = idx;
        let mut best_score = self.scores[idx];
        for i in (idx + 1)..self.len {
            if self.scores[i] > best_score {
                best_score = self.scores[i];
                best_idx = i;
            }
        }
        if best_idx != idx {
            self.moves.swap(idx, best_idx);
            self.scores.swap(idx, best_idx);
        }
        self.moves[idx]
    }
}

// ============================================================================
// PE-STO TAPERED EVALUATION TABLES & STRUCTURAL BONUSES
// ============================================================================

const MG_VALUE: [i32; 6] = [82, 337, 365, 477, 1025, 0];
const EG_VALUE: [i32; 6] = [94, 281, 297, 512, 936, 0];
const PHASE_INC: [i32; 6] = [0, 1, 1, 2, 4, 0];
const SEE_VALUE: [i32; 7] = [100, 325, 335, 500, 975, 20000, 0];

// Passed pawn bonuses by relative rank (0..7)
const PASSED_PAWN_MG: [i32; 8] = [0, 8, 16, 30, 58, 102, 165, 0];
const PASSED_PAWN_EG: [i32; 8] = [0, 14, 28, 54, 95, 158, 245, 0];

// Calibrated King danger table indexed by attack units (0..63)
// Prevents false sacrifice of a minor piece (330cp) just to strips 1 shield pawn!
const KING_DANGER: [i32; 64] = [
      0,   0,   1,   2,   4,   7,  11,  16,
     22,  29,  38,  48,  60,  74,  90, 108,
    128, 150, 174, 200, 228, 258, 290, 324,
    360, 398, 438, 480, 525, 570, 615, 660,
    700, 740, 780, 820, 860, 900, 900, 900,
    900, 900, 900, 900, 900, 900, 900, 900,
    900, 900, 900, 900, 900, 900, 900, 900,
    900, 900, 900, 900, 900, 900, 900, 900,
];

const MG_PAWN_TABLE: [i32; 64] = [
      0,   0,   0,   0,   0,   0,   0,   0,
     98, 134,  61,  95,  68, 126,  34, -11,
     -6,   7,  26,  31,  65,  56,  25, -20,
    -14,  13,   6,  21,  23,  12,  17, -23,
    -27,  -2,  -5,  12,  17,   6,  10, -25,
    -26,  -4,  -4, -10,   3,   3,  33, -12,
    -35,  -1, -20, -23, -15,  24,  38, -22,
      0,   0,   0,   0,   0,   0,   0,   0,
];

const EG_PAWN_TABLE: [i32; 64] = [
      0,   0,   0,   0,   0,   0,   0,   0,
    178, 173, 158, 134, 147, 132, 165, 187,
     94, 100,  85,  67,  56,  53,  82,  84,
     32,  24,  13,   5,  -2,   4,  17,  17,
     13,   9,  -3,  -7,  -7,  -8,   3,  -1,
      4,   7,  -6,   1,   0,  -5,  -1,  -8,
     13,   8,   8,  10,  13,   0,   2,  -7,
      0,   0,   0,   0,   0,   0,   0,   0,
];

const MG_KNIGHT_TABLE: [i32; 64] = [
   -167, -89, -34, -49,  61, -97, -15, -107,
    -73, -41,  72,  36,  23,  62,   7,  -17,
    -47,  60,  37,  65,  84, 129,  73,   44,
     -9,  17,  19,  53,  37,  69,  18,   22,
    -13,   4,  16,  13,  28,  19,  21,   -8,
    -23,  -9,  12,  10,  19,  17,  25,  -16,
    -29, -53, -12,  -3,  -1,  18, -14,  -19,
   -105, -21, -58, -33, -17, -28, -19,  -23,
];

const EG_KNIGHT_TABLE: [i32; 64] = [
    -58, -38, -13, -28, -31, -27, -63, -99,
    -25,  -8, -25,  -2,  -9, -25, -24, -52,
    -24, -20,  10,   9,  -1,  -9, -19, -41,
    -17,   3,  22,  22,  22,  11,   8, -18,
    -18,  -6,  16,  25,  16,  17,   4, -18,
    -23,  -3,  -1,  15,  10,  -3, -20, -22,
    -42, -20, -10,  -5,  -2, -20, -23, -44,
    -29, -51, -23, -15, -22, -18, -50, -64,
];

const MG_BISHOP_TABLE: [i32; 64] = [
    -29,   4, -82, -37, -25, -42,   7,  -8,
    -26,  16, -18, -13,  30,  59,  18, -47,
    -16,  37,  43,  40,  35,  50,  37,  -2,
     -4,   5,  19,  50,  37,  37,   7,  -2,
     -6,  13,  13,  26,  34,  12,  10,   4,
      0,  15,  15,  15,  14,  27,  18,  10,
      4,  15,  16,   0,   7,  21,  33,   1,
    -33,  -3, -14, -21, -13, -12, -39, -21,
];

const EG_BISHOP_TABLE: [i32; 64] = [
    -14, -21, -11,  -8,  -7,  -9, -17, -24,
     -8,  -4,   7, -12,  -3, -13,  -4, -14,
      2,  -8,   0,  -1,  -2,   6,   0,   4,
     -3,   9,  12,   9,  14,  10,   3,   2,
     -6,   3,  13,  19,   7,  10,  -3,  -9,
    -12,  -3,   8,  10,  13,   3,  -7, -15,
    -14, -18,  -7,  -1,   4,  -9, -15, -27,
    -23,  -9, -23,  -5,  -9, -16,  -5, -17,
];

const MG_ROOK_TABLE: [i32; 64] = [
     32,  42,  32,  51,  63,   9,  31,  43,
     27,  32,  58,  62,  80,  67,  26,  44,
     -5,  19,  26,  36,  17,  45,  61,  16,
    -24, -11,   7,  26,  24,  35,  -8, -20,
    -36, -26, -12,  -1,   9,  -7,   6, -23,
    -45, -25, -16, -17,   3,   0,  -5, -33,
    -44, -16, -20,  -9,  -1,  11,  -6, -71,
    -19, -13,   1,  17,  16,   7, -37, -26,
];

const EG_ROOK_TABLE: [i32; 64] = [
     13,  10,  18,  15,  12,  12,   8,   5,
     11,  13,  13,  11,  -3,   3,   8,   3,
      7,   7,   7,   5,   4,  -3,  -5,  -3,
      4,   3,  13,   1,  2,   1,  -1,   2,
      3,   5,   8,   4,  -5,  -6,  -8, -11,
     -4,   0,  -5,  -1,  -7, -12,  -8, -16,
     -6,  -6,   0,   2,  -9,  -9, -11,  -3,
     -9,   2,   3,  -1,  -5, -13,   4, -20,
];

const MG_QUEEN_TABLE: [i32; 64] = [
    -28,   0,  29,  12,  59,  44,  43,  45,
    -24, -39,  -5,   1, -16,  57,  28,  54,
    -13, -17,   7,   8,  29,  56,  47,  57,
    -27, -27, -16, -16,  -1,  17,  -2,   1,
     -9, -26,  -9, -10,  -2,  -4,   3,  -3,
    -14,   2, -11,  -2,  -5,   2,  14,   5,
    -35,  -8,  11,   2,   8,  15,  -3,   1,
     -1, -18,  -9,  10, -15, -25, -31, -50,
];

const EG_QUEEN_TABLE: [i32; 64] = [
     -9,  22,  22,  27,  27,  19,  10,  20,
    -17,  20,  32,  41,  58,  25,  30,   0,
    -20,   6,   9,  49,  47,  35,  19,   9,
      3,  22,  24,  45,  57,  40,  57,  36,
    -18,  28,  19,  47,  31,  34,  39,  23,
    -16, -27,  15,   6,   9,  17,  10,   5,
    -22, -23, -30, -16, -16, -23, -36, -32,
    -33, -28, -22, -43,  -5, -32, -20, -41,
];

const MG_KING_TABLE: [i32; 64] = [
    -65,  23,  16, -15, -56, -34,   2,  13,
     29,  -1, -20,  -7,  -8,  -4, -38, -29,
     -9,  24,   2, -16, -20,   6,  22, -22,
    -17, -20, -12, -27, -30, -25, -14, -36,
    -49,  -1, -27, -39, -46, -44, -33, -51,
    -14, -14, -22, -46, -44, -30, -15, -27,
      1,   7,  -8, -64, -43, -16,   9,   8,
    -15,  36,  12, -54,   8, -28,  24,  14,
];

const EG_KING_TABLE: [i32; 64] = [
    -74, -35, -18, -18, -11,  15,   4, -17,
    -12,  17,  14,  17,  17,  38,  23,  11,
     10,  17,  23,  15,  20,  45,  44,  13,
     -8,  22,  24,  27,  26,  33,  26,   3,
    -18,  -4,  21,  24,  27,  23,   9, -11,
    -19,  -3,  11,  21,  23,  16,   7,  -9,
    -27, -11,   4,  13,  14,   4,  -5, -17,
    -53, -34, -21, -11, -28, -14, -24, -43,
];

const MG_PST: [[i32; 64]; 6] = [
    MG_PAWN_TABLE,
    MG_KNIGHT_TABLE,
    MG_BISHOP_TABLE,
    MG_ROOK_TABLE,
    MG_QUEEN_TABLE,
    MG_KING_TABLE,
];

const EG_PST: [[i32; 64]; 6] = [
    EG_PAWN_TABLE,
    EG_KNIGHT_TABLE,
    EG_BISHOP_TABLE,
    EG_ROOK_TABLE,
    EG_QUEEN_TABLE,
    EG_KING_TABLE,
];

// ============================================================================
// ============================================================================
// EMBEDDED TINY QUANTIZED NNUE (768 -> 64 SCReLU -> 1, ~49.5 KB)
// Distilled from Stockfish 19 NNUE quiet self-playout evaluations
// ============================================================================

const NNUE_BYTES: &[u8] = include_bytes!("nnue_weights.bin");
/// Hidden width comes from the embedded file (768*H i8 + H i16 + H i16 + i32 = 772*H + 4 bytes),
/// so swapping in a 128/256 net needs no code change and the array sizes stay compile-time constants.
pub const NNUE_HIDDEN: usize = (NNUE_BYTES.len() - 4) / 772;
const _: () = assert!(NNUE_BYTES.len() == 772 * NNUE_HIDDEN + 4 && NNUE_HIDDEN % 16 == 0, "nnue_weights.bin size is not 772*H+4 with H a multiple of 16");

pub struct NnueNet {
    pub w1: [[i8; NNUE_HIDDEN]; 768],
    pub b1: [i16; NNUE_HIDDEN],
    pub w2: [i16; NNUE_HIDDEN],
    pub b2: i32,
}

impl NnueNet {
    pub fn load() -> Self {
        Self::from_bytes(NNUE_BYTES)
    }

    pub fn from_bytes(nnue_bytes: &[u8]) -> Self {
        assert_eq!(nnue_bytes.len(), 768 * NNUE_HIDDEN + NNUE_HIDDEN * 4 + 4, "bad NNUE file size");
        let mut w1 = [[0i8; NNUE_HIDDEN]; 768];
        let mut b1 = [0i16; NNUE_HIDDEN];
        let mut w2 = [0i16; NNUE_HIDDEN];
        let mut off = 0usize;

        for feat in 0..768 {
            for j in 0..NNUE_HIDDEN {
                w1[feat][j] = nnue_bytes[off] as i8;
                off += 1;
            }
        }
        for j in 0..NNUE_HIDDEN {
            b1[j] = i16::from_le_bytes([nnue_bytes[off], nnue_bytes[off + 1]]);
            off += 2;
        }
        for j in 0..NNUE_HIDDEN {
            w2[j] = i16::from_le_bytes([nnue_bytes[off], nnue_bytes[off + 1]]);
            off += 2;
        }
        let b2 = i32::from_le_bytes([
            nnue_bytes[off],
            nnue_bytes[off + 1],
            nnue_bytes[off + 2],
            nnue_bytes[off + 3],
        ]);

        // evaluate_nnue sums clamp(acc,0,64)^2 * w2 in i32; refuse a net that could overflow it.
        let worst: i64 = w2.iter().map(|&w| (w as i64).abs() * 64 * 64).sum();
        assert!(worst <= i32::MAX as i64, "NNUE output weights too large for i32 accumulation");
        NnueNet { w1, b1, w2, b2 }
    }
}

// ============================================================================
// PRECOMPUTED ATTACK, RAY, AND STRUCTURAL BITBOARD TABLES
// ============================================================================

pub struct Tables {
    pub knight_attacks: [u64; 64],
    pub king_attacks: [u64; 64],
    pub pawn_attacks: [[u64; 64]; 2],
    pub rays: [[u64; 64]; 8],
    pub file_mask: [u64; 8],
    pub adjacent_files: [u64; 8],
    pub passed_mask: [[u64; 64]; 2],
    pub forward_file_mask: [[u64; 64]; 2],
    pub king_zone: [u64; 64],
    pub king_shield: [[u64; 64]; 2],
    pub zobrist_pieces: [[[u64; 64]; 6]; 2],
    pub zobrist_side: u64,
    pub zobrist_castle: [u64; 16],
    pub zobrist_ep: [u64; 65],
    pub nnue: NnueNet,
    pub nnue_pct: [i32; 2], // NNUE share of the blended eval in percent: [normal, aggressive]
}

const DIR_N: usize = 0;
const DIR_S: usize = 1;
const DIR_E: usize = 2;
const DIR_W: usize = 3;
const DIR_NE: usize = 4;
const DIR_NW: usize = 5;
const DIR_SE: usize = 6;
const DIR_SW: usize = 7;

impl Tables {
    pub fn new() -> Self {
        let mut knight_attacks = [0u64; 64];
        let mut king_attacks = [0u64; 64];
        let mut pawn_attacks = [[0u64; 64]; 2];
        let mut rays = [[0u64; 64]; 8];
        let mut file_mask = [0u64; 8];
        let mut adjacent_files = [0u64; 8];
        let mut passed_mask = [[0u64; 64]; 2];
        let mut forward_file_mask = [[0u64; 64]; 2];
        let mut king_zone = [0u64; 64];
        let mut king_shield = [[0u64; 64]; 2];

        for f in 0..8 {
            for r in 0..8 {
                file_mask[f] |= 1u64 << (r * 8 + f);
            }
        }
        for f in 0..8 {
            if f > 0 {
                adjacent_files[f] |= file_mask[f - 1];
            }
            if f < 7 {
                adjacent_files[f] |= file_mask[f + 1];
            }
        }

        for sq in 0..64 {
            let r = (sq / 8) as i32;
            let f = (sq % 8) as i32;

            // Knight
            let k_offsets = [
                (-2, -1), (-2, 1), (-1, -2), (-1, 2),
                (1, -2), (1, 2), (2, -1), (2, 1),
            ];
            for (dr, df) in k_offsets {
                let nr = r + dr;
                let nf = f + df;
                if (0..8).contains(&nr) && (0..8).contains(&nf) {
                    knight_attacks[sq] |= 1u64 << (nr * 8 + nf);
                }
            }

            // King
            for dr in -1..=1 {
                for df in -1..=1 {
                    if dr == 0 && df == 0 {
                        continue;
                    }
                    let nr = r + dr;
                    let nf = f + df;
                    if (0..8).contains(&nr) && (0..8).contains(&nf) {
                        king_attacks[sq] |= 1u64 << (nr * 8 + nf);
                    }
                }
            }

            // King zone
            king_zone[sq] = king_attacks[sq] | (1u64 << sq);
            for dr in -2..=2i32 {
                for df in -2..=2i32 {
                    if dr.abs() + df.abs() <= 2 {
                        let nr = r + dr;
                        let nf = f + df;
                        if (0..8).contains(&nr) && (0..8).contains(&nf) {
                            king_zone[sq] |= 1u64 << (nr * 8 + nf);
                        }
                    }
                }
            }

            // Pawn shield in front of King
            for df in -1..=1 {
                let nf = f + df;
                if (0..8).contains(&nf) {
                    if r + 1 < 8 {
                        king_shield[WHITE][sq] |= 1u64 << ((r + 1) * 8 + nf);
                    }
                    if r + 2 < 8 {
                        king_shield[WHITE][sq] |= 1u64 << ((r + 2) * 8 + nf);
                    }
                    if r - 1 >= 0 {
                        king_shield[BLACK][sq] |= 1u64 << ((r - 1) * 8 + nf);
                    }
                    if r - 2 >= 0 {
                        king_shield[BLACK][sq] |= 1u64 << ((r - 2) * 8 + nf);
                    }
                }
            }

            // White pawn attacks
            if r < 7 {
                if f > 0 {
                    pawn_attacks[WHITE][sq] |= 1u64 << ((r + 1) * 8 + (f - 1));
                }
                if f < 7 {
                    pawn_attacks[WHITE][sq] |= 1u64 << ((r + 1) * 8 + (f + 1));
                }
            }
            // Black pawn attacks
            if r > 0 {
                if f > 0 {
                    pawn_attacks[BLACK][sq] |= 1u64 << ((r - 1) * 8 + (f - 1));
                }
                if f < 7 {
                    pawn_attacks[BLACK][sq] |= 1u64 << ((r - 1) * 8 + (f + 1));
                }
            }

            // Passed pawn & forward file masks
            let front_files = file_mask[f as usize] | adjacent_files[f as usize];
            for nr in (r + 1)..8 {
                let rank_bb = 0xFFu64 << (nr * 8);
                passed_mask[WHITE][sq] |= front_files & rank_bb;
                forward_file_mask[WHITE][sq] |= file_mask[f as usize] & rank_bb;
            }
            for nr in 0..r {
                let rank_bb = 0xFFu64 << (nr * 8);
                passed_mask[BLACK][sq] |= front_files & rank_bb;
                forward_file_mask[BLACK][sq] |= file_mask[f as usize] & rank_bb;
            }

            // Precomputed directional rays
            let dirs = [
                (DIR_N, 1, 0),
                (DIR_S, -1, 0),
                (DIR_E, 0, 1),
                (DIR_W, 0, -1),
                (DIR_NE, 1, 1),
                (DIR_NW, 1, -1),
                (DIR_SE, -1, 1),
                (DIR_SW, -1, -1),
            ];
            for (d_idx, dr, df) in dirs {
                let mut nr = r + dr;
                let mut nf = f + df;
                while (0..8).contains(&nr) && (0..8).contains(&nf) {
                    rays[d_idx][sq] |= 1u64 << (nr * 8 + nf);
                    nr += dr;
                    nf += df;
                }
            }
        }

        // PRNG (xorshift64) for deterministic Zobrist keys
        let mut seed = 0x9E3779B97F4A7C15u64;
        let mut next_rand = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        let mut zobrist_pieces = [[[0u64; 64]; 6]; 2];
        for c in 0..2 {
            for p in 0..6 {
                for sq in 0..64 {
                    zobrist_pieces[c][p][sq] = next_rand();
                }
            }
        }
        let zobrist_side = next_rand();
        let mut zobrist_castle = [0u64; 16];
        for i in 0..16 {
            zobrist_castle[i] = next_rand();
        }
        let mut zobrist_ep = [0u64; 65];
        for i in 0..65 {
            zobrist_ep[i] = next_rand();
        }

        Tables {
            knight_attacks,
            king_attacks,
            pawn_attacks,
            rays,
            file_mask,
            adjacent_files,
            passed_mask,
            forward_file_mask,
            king_zone,
            king_shield,
            zobrist_pieces,
            zobrist_side,
            zobrist_castle,
            zobrist_ep,
            nnue: NnueNet::load(),
            nnue_pct: [40, 30],
        }
    }

    #[inline(always)]
    pub fn ray_positive(&self, dir: usize, sq: usize, occ: u64) -> u64 {
        // Branchless: sentinel bit 63 (h8) has an empty ray in every positive direction.
        let attacks = self.rays[dir][sq];
        let b_sq = ((attacks & occ) | (1u64 << 63)).trailing_zeros() as usize;
        attacks ^ self.rays[dir][b_sq]
    }

    #[inline(always)]
    pub fn ray_negative(&self, dir: usize, sq: usize, occ: u64) -> u64 {
        // Branchless: sentinel bit 0 (a1) has an empty ray in every negative direction.
        let attacks = self.rays[dir][sq];
        let b_sq = 63 - (((attacks & occ) | 1).leading_zeros() as usize);
        attacks ^ self.rays[dir][b_sq]
    }

    #[inline(always)]
    pub fn bishop_attacks(&self, sq: usize, occ: u64) -> u64 {
        self.ray_positive(DIR_NE, sq, occ)
            | self.ray_positive(DIR_NW, sq, occ)
            | self.ray_negative(DIR_SE, sq, occ)
            | self.ray_negative(DIR_SW, sq, occ)
    }

    #[inline(always)]
    pub fn rook_attacks(&self, sq: usize, occ: u64) -> u64 {
        self.ray_positive(DIR_N, sq, occ)
            | self.ray_positive(DIR_E, sq, occ)
            | self.ray_negative(DIR_S, sq, occ)
            | self.ray_negative(DIR_W, sq, occ)
    }
}

#[inline(always)]
fn all_pawn_attacks(pawns: u64, color: usize) -> u64 {
    if color == WHITE {
        ((pawns & !0x0101010101010101u64) << 7) | ((pawns & !0x8080808080808080u64) << 9)
    } else {
        ((pawns & !0x8080808080808080u64) >> 7) | ((pawns & !0x0101010101010101u64) >> 9)
    }
}

// ============================================================================
// EMBEDDED GRANDMASTER OPENING BOOK (Compiled into Zobrist Hash -> Move Table)
// ============================================================================

const GM_OPENING_LINES: &[&str] = &[
    // Ruy Lopez (Morphy Defense, Closed & Berlin)
    "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7 f1e1 b7b5 a4b3 d7d6 c2c3 e8g8 h2h3",
    "e2e4 e7e5 g1f3 b8c6 f1b5 g8f6 e1g1 f6e4 d2d4 f8e7 d1e2 e4d6 b5c6 b7c6 d4e5 d6b7 b1c3 e8g8",
    // Italian Game (Giuoco Pianissimo)
    "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5 c2c3 g8f6 d2d3 d7d6 e1g1 a7a5 f1e1 e8g8 h2h3 h7h6",
    "e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 d2d3 f8c5 c2c3 d7d6 e1g1 a7a6 a2a4 e8g8",
    // Sicilian Najdorf (English Attack & 6.Bg5 / 6.Be2)
    "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6 f2f3 e7e5 d4b3 c8e6 c1e3 f8e7 d1d2 e8g8 e1c1 b8d7 g2g4",
    "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6 f2f3 e7e6 c1e3 b7b5 d1d2 b8d7 g2g4 h7h6 e1c1 c8b7",
    "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6 c1e3 e7e5 d4b3 c8e6 f2f3 f8e7 d1d2 e8g8 e1c1",
    "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6 f1e2 e7e5 d4b3 f8e7 e1g1 e8g8 c1e3 c8e6",
    // Sicilian Classical / Sveshnikov / Kan
    "e2e4 c7c5 g1f3 b8c6 d2d4 c5d4 f3d4 g8f6 b1c3 e7e5 d4b5 d7d6 c1g5 a7a6 b5a3 b7b5 c3d5 f8e7 g5f6 e7f6 c2c3",
    "e2e4 c7c5 g1f3 e7e6 d2d4 c5d4 f3d4 a7a6 f1d3 g8f6 e1g1 d8c7 d1e2 d7d6 c2c4",
    // French Defense (3.Nc3 Nf6 & Tarrasch)
    "e2e4 e7e6 d2d4 d7d5 b1c3 g8f6 e4e5 f6d7 f2f4 c7c5 g1f3 b8c6 c1e3 c5d4 f3d4 f8c5 d1d2 e8g8",
    "e2e4 e7e6 d2d4 d7d5 b1c3 f8b4 e4e5 c7c5 a2a3 b4c3 b2c3 g8e7 d1g4",
    // Caro-Kann Defense (Advance & Classical)
    "e2e4 c7c6 d2d4 d7d5 e4e5 c8f5 g1f3 e7e6 f1e2 c6c5 c1e3 b8d7 e1g1 g8e7",
    "e2e4 c7c6 d2d4 d7d5 b1c3 d5e4 c3e4 c8f5 e4g3 f5g6 h2h4 h7h6 g1f3 b8d7 h4h5 g6h7 f1d3 h7d3 d1d3",
    // Queen's Gambit Declined & Catalan
    "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6 c4d5 e6d5 c1g5 f8e7 e2e3 e8g8 f1d3 c7c6 g1e2 b8d7 e1g1 f8e8",
    "d2d4 g8f6 c2c4 e7e6 g1f3 d7d5 g2g3 f8e7 f1g2 e8g8 e1g1 d5c4 d1c2 a7a6 c2c4 b7b5 c4c2 c8b7",
    "g1f3 d7d5 d2d4 g8f6 c2c4 e7e6 b1c3 f8e7 c1g5 e8g8 e2e3 h7h6 g5h4 b7b6 c4d5 f6d5 h4e7 d8e7",
    "g1f3 g8f6 c2c4 e7e6 b1c3 d7d5 d2d4 f8e7 c1g5 e8g8 e2e3 h7h6 g5h4 b7b6",
    // Nimzo-Indian & Queen's Indian
    "d2d4 g8f6 c2c4 e7e6 b1c3 f8b4 e2e3 e8g8 f1d3 d7d5 g1f3 c7c5 e1g1 d5c4 d3c4 c5d4 e3d4 b7b6",
    // King's Indian Defense & Grunfeld
    "d2d4 g8f6 c2c4 g7g6 b1c3 f8g7 e2e4 d7d6 g1f3 e8g8 f1e2 e7e5 e1g1 b8c6 d4d5 c6e7",
    "d2d4 g8f6 c2c4 g7g6 b1c3 d7d5 c4d5 f6d5 e2e4 d5c3 b2c3 f8g7 g1f3 c7c5 f1e2 e8g8 e1g1",
    // English Opening
    "c2c4 e7e5 b1c3 g8f6 g1f3 b8c6 g2g3 d7d5 c4d5 f6d5 f1g2 d5b6 e1g1 f8e7 d2d3 e8g8",
];

// Ultra-Aggressive / Romantic Gambit & Attacking Opening Book (for Level 10 Berserker Mode!)
const AGGRESSIVE_OPENING_LINES: &[&str] = &[
    // King's Gambit Accepted & Declined (White)
    "e2e4 e7e5 f2f4 e5f4 g1f3 g7g5 f1c4 g5g4 e1g1 g4f3 d1f3 d8f6 e4e5 f6e5 d2d3 f8h6 b1c3 g8e7 c1d2",
    "e2e4 e7e5 f2f4 f8c5 g1f3 d7d6 b1c3 g8f6 f1c4 b8c6 d2d3 c8g4 h2h3 g4f3 d1f3",
    // Evans Gambit & Fried Liver / Italian Attack (White)
    "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5 b2b4 c5b4 c2c3 b4a5 d2d4 e5d4 e1g1 g8e7 c3d4 d7d5 e4d5 e7d5 c1a3",
    "e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 f3g5 d7d5 e4d5 c6a5 c4b5 c7c6 d5c6 b7c6 b5d3",
    // Danish Gambit (White)
    "e2e4 e7e5 d2d4 e5d4 c2c3 d4c3 f1c4 c3b2 c1b2 d7d5 c4d5 g8f6 d5f7 e8f7 d1d8 f8b4 d8d2 b4d2 b1d2",
    // Sicilian Najdorf / Dragon — English & Yugoslav Pawn-Storm Attack (White)
    "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6 c1e3 e7e5 d4b3 c8e6 f2f3 f8e7 d1d2 e8g8 e1c1 b8d7 g2g4 b7b5 g4g5",
    "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 g7g6 c1e3 f8g7 f2f3 e8g8 d1d2 b8c6 f1c4 c8d7 e1c1",
    // French & Caro-Kann — Alekhine-Chatard / Tal Fantasy Attack (White)
    "e2e4 e7e6 d2d4 d7d5 b1c3 g8f6 c1g5 f8e7 e4e5 f6d7 h2h4 f7f6 f1d3",
    "e2e4 c7c6 d2d4 d7d5 f2f3 d5e4 f3e4 e7e5 g1f3 c8g4 f1c4 b8d7 e1g1 g8f6",
    // Blackmar-Diemer & Trompowsky Attack vs 1...d5 / 1...Nf6 (White)
    "d2d4 d7d5 e2e4 d5e4 b1c3 g8f6 f2f3 e4f3 g1f3 c8f5 f1c4 e7e6 e1g1",
    "d2d4 g8f6 c1g5 e7e6 e2e4 h7h6 g5f6 d8f6 b1c3 f8b4 e4e5 f6e7 d1g4",
    // Sicilian Dragon & Marshall Counterattack (Black)
    "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 g7g6 c1e3 f8g7 f2f3 e8g8 d1d2 b8c6 e1c1 d6d5",
    "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7 f1e1 b7b5 a4b3 e8g8 c2c3 d7d5 e4d5 f6d5 f3e5 c6e5 e1e5 c7c6",
    // King's Indian Mar del Plata Kingside Storm & Benko Gambit (Black)
    "d2d4 g8f6 c2c4 g7g6 b1c3 f8g7 e2e4 d7d6 g1f3 e8g8 f1e2 e7e5 e1g1 b8c6 d4d5 c6e7 f3e1 f6d7 c1e3 f7f5 f2f3 f5f4 e3f2 g6g5",
    "d2d4 g8f6 c2c4 c7c5 d4d5 b7b5 c4b5 a7a6 b5a6 c8a6 b1c3 d7d6 e2e4 a6f1 e1f1 g7g6",
    // Albin Countergambit & Dutch Leningrad vs 1.d4 (Black)
    "d2d4 d7d5 c2c4 e7e5 d4e5 d5d4 g1f3 b8c6 g2g3 c8g4 f1g2 d8d7 e1g1 e8c8",
];

fn build_book_from_lines(lines: &[&str], tables: &Tables) -> Vec<(u64, Move)> {
    let mut entries = Vec::with_capacity(256);
    let start_fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

    for line in lines {
        if let Some(mut b) = Board::from_fen(start_fen, tables) {
            for uci in line.split_whitespace() {
                if let Some((next_b, mv)) = b.apply_uci(uci, tables) {
                    if !entries.iter().any(|&(h, _)| h == b.hash) {
                        entries.push((b.hash, mv));
                    }
                    b = next_b;
                } else {
                    break;
                }
            }
        }
    }
    entries
}

// ============================================================================
// BOARD REPRESENTATION (Incremental PST + Phase + Bitboards)
// ============================================================================

/// sum over j of clamp(acc[j], 0, 64)^2 * w2[j]. Squares fit i16 (64^2 = 4096) and
/// NnueNet::from_bytes asserts the total (hence every partial sum) fits i32.
#[inline(always)]
fn nnue_dot(acc: &[i16; NNUE_HIDDEN], w2: &[i16; NNUE_HIDDEN]) -> i32 {
    let mut dot = 0i32;
    for j in 0..NNUE_HIDDEN {
        let c = acc[j].clamp(0, 64);
        dot += ((c * c) as i32) * (w2[j] as i32);
    }
    dot
}

#[derive(Clone, Copy)]
pub struct Board {
    pub pieces: [[u64; 6]; 2],
    pub occ: [u64; 2],
    pub all_occ: u64,
    pub mailbox: [u8; 64],
    pub side: usize,
    pub castle: u8,
    pub ep_sq: usize,
    pub halfmove: u16,
    pub hash: u64,
    pub pawn_hash: u64,
    pub mg_pst: [i32; 2],
    pub eg_pst: [i32; 2],
    pub phase: i32,
    pub nnue_acc: [i16; NNUE_HIDDEN],
}

impl Board {
    pub fn empty() -> Self {
        Board {
            pieces: [[0; 6]; 2],
            occ: [0; 2],
            all_occ: 0,
            mailbox: [255; 64],
            side: WHITE,
            castle: 0,
            ep_sq: 64,
            halfmove: 0,
            hash: 0,
            pawn_hash: 0,
            mg_pst: [0; 2],
            eg_pst: [0; 2],
            phase: 0,
            nnue_acc: [0; NNUE_HIDDEN],
        }
    }

    fn add_piece_eval(&mut self, color: usize, piece: usize, sq: usize, tables: &Tables) {
        let feat = self.pst_add(color, piece, sq);
        let row = &tables.nnue.w1[feat];
        for j in 0..NNUE_HIDDEN {
            self.nnue_acc[j] = self.nnue_acc[j].wrapping_add(row[j] as i16);
        }
    }

    /// PeSTO/phase part of placing a piece; returns its NNUE feature for `apply_nnue`.
    #[inline(always)]
    fn pst_add(&mut self, color: usize, piece: usize, sq: usize) -> usize {
        let pst_sq = if color == WHITE { sq ^ 56 } else { sq };
        self.mg_pst[color] += MG_VALUE[piece] + MG_PST[piece][pst_sq];
        self.eg_pst[color] += EG_VALUE[piece] + EG_PST[piece][pst_sq];
        self.phase += PHASE_INC[piece];
        (color * 6 + piece) * 64 + sq
    }

    #[inline(always)]
    fn pst_remove(&mut self, color: usize, piece: usize, sq: usize) -> usize {
        let pst_sq = if color == WHITE { sq ^ 56 } else { sq };
        self.mg_pst[color] -= MG_VALUE[piece] + MG_PST[piece][pst_sq];
        self.eg_pst[color] -= EG_VALUE[piece] + EG_PST[piece][pst_sq];
        self.phase -= PHASE_INC[piece];
        (color * 6 + piece) * 64 + sq
    }

    /// One fused pass over the accumulator for a whole move (i16 wrapping add/sub is
    /// order-independent, so this equals applying the rows one by one).
    #[inline(always)]
    fn apply_nnue(&mut self, adds: &[usize], subs: &[usize], tables: &Tables) {
        let w = &tables.nnue.w1;
        let acc = &mut self.nnue_acc;
        match (adds, subs) {
            (&[a], &[s]) => {
                let (ra, rs) = (&w[a], &w[s]);
                for j in 0..NNUE_HIDDEN {
                    acc[j] = acc[j].wrapping_add(ra[j] as i16).wrapping_sub(rs[j] as i16);
                }
            }
            (&[a], &[s1, s2]) => {
                let (ra, r1, r2) = (&w[a], &w[s1], &w[s2]);
                for j in 0..NNUE_HIDDEN {
                    acc[j] = acc[j].wrapping_add(ra[j] as i16).wrapping_sub(r1[j] as i16).wrapping_sub(r2[j] as i16);
                }
            }
            (&[a1, a2], &[s1, s2]) => {
                let (ra1, ra2, r1, r2) = (&w[a1], &w[a2], &w[s1], &w[s2]);
                for j in 0..NNUE_HIDDEN {
                    acc[j] = acc[j]
                        .wrapping_add(ra1[j] as i16)
                        .wrapping_add(ra2[j] as i16)
                        .wrapping_sub(r1[j] as i16)
                        .wrapping_sub(r2[j] as i16);
                }
            }
            _ => unreachable!("a move adds 1-2 and removes 1-2 pieces"),
        }
    }

    pub fn from_fen(fen: &str, tables: &Tables) -> Option<Self> {
        let mut b = Board::empty();
        b.nnue_acc = tables.nnue.b1;
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.is_empty() {
            return None;
        }

        let mut rank = 7i32;
        let mut file = 0i32;

        for ch in parts[0].chars() {
            if ch == '/' {
                rank -= 1;
                file = 0;
            } else if ch.is_ascii_digit() {
                file += (ch as u8 - b'0') as i32;
            } else {
                if !(0..=7).contains(&rank) || !(0..=7).contains(&file) {
                    return None;
                }
                let sq = (rank * 8 + file) as usize;
                let color = if ch.is_uppercase() { WHITE } else { BLACK };
                let piece = match ch.to_ascii_lowercase() {
                    'p' => PAWN,
                    'n' => KNIGHT,
                    'b' => BISHOP,
                    'r' => ROOK,
                    'q' => QUEEN,
                    'k' => KING,
                    _ => return None,
                };
                b.pieces[color][piece] |= 1u64 << sq;
                b.occ[color] |= 1u64 << sq;
                b.mailbox[sq] = piece as u8;
                b.add_piece_eval(color, piece, sq, tables);
                file += 1;
            }
        }
        b.all_occ = b.occ[WHITE] | b.occ[BLACK];

        if parts.len() > 1 {
            b.side = if parts[1] == "b" { BLACK } else { WHITE };
        }

        if parts.len() > 2 {
            for ch in parts[2].chars() {
                match ch {
                    'K' => b.castle |= CASTLE_WK,
                    'Q' => b.castle |= CASTLE_WQ,
                    'k' => b.castle |= CASTLE_BK,
                    'q' => b.castle |= CASTLE_BQ,
                    _ => {}
                }
            }
        }

        if parts.len() > 3 && parts[3].len() == 2 && parts[3] != "-" {
            let bytes = parts[3].as_bytes();
            let f = bytes[0].wrapping_sub(b'a');
            let r = bytes[1].wrapping_sub(b'1');
            if f < 8 && r < 8 {
                let ep = (r * 8 + f) as usize;
                // Only set ep_sq in hash if an enemy pawn can actually capture on `ep`
                // so DOM-extracted FENs (`-`) match full move-play Zobrist hashes!
                if (tables.pawn_attacks[1 - b.side][ep] & b.pieces[b.side][PAWN]) != 0 {
                    b.ep_sq = ep;
                }
            }
        }

        if parts.len() > 4 {
            b.halfmove = parts[4].parse().unwrap_or(0);
        }

        b.recompute_hash(tables);
        Some(b)
    }

    fn recompute_hash(&mut self, tables: &Tables) {
        let mut h = 0u64;
        let mut ph = 0u64;
        for c in 0..2 {
            for p in 0..6 {
                let mut bb = self.pieces[c][p];
                while bb != 0 {
                    let sq = bb.trailing_zeros() as usize;
                    bb &= bb - 1;
                    let key = tables.zobrist_pieces[c][p][sq];
                    h ^= key;
                    if p == PAWN {
                        ph ^= key;
                    }
                }
            }
        }
        if self.side == BLACK {
            h ^= tables.zobrist_side;
        }
        h ^= tables.zobrist_castle[self.castle as usize];
        h ^= tables.zobrist_ep[self.ep_sq];
        self.hash = h;
        self.pawn_hash = ph;
    }

    #[inline(always)]
    pub fn is_square_attacked(&self, sq: usize, by_side: usize, tables: &Tables) -> bool {
        let opp = by_side;
        if (tables.pawn_attacks[1 - opp][sq] & self.pieces[opp][PAWN]) != 0 {
            return true;
        }
        if (tables.knight_attacks[sq] & self.pieces[opp][KNIGHT]) != 0 {
            return true;
        }
        if (tables.king_attacks[sq] & self.pieces[opp][KING]) != 0 {
            return true;
        }
        let bq = self.pieces[opp][BISHOP] | self.pieces[opp][QUEEN];
        if bq != 0 && (tables.bishop_attacks(sq, self.all_occ) & bq) != 0 {
            return true;
        }
        let rq = self.pieces[opp][ROOK] | self.pieces[opp][QUEEN];
        if rq != 0 && (tables.rook_attacks(sq, self.all_occ) & rq) != 0 {
            return true;
        }
        false
    }

    #[inline(always)]
    pub fn in_check(&self, side: usize, tables: &Tables) -> bool {
        let k_bb = self.pieces[side][KING];
        if k_bb == 0 {
            return true;
        }
        let k_sq = k_bb.trailing_zeros() as usize;
        self.is_square_attacked(k_sq, 1 - side, tables)
    }

    pub fn generate_pseudo_moves(&self, list: &mut MoveList, captures_only: bool, tables: &Tables) {
        list.len = 0;
        let us = self.side;
        let them = 1 - us;
        let our_occ = self.occ[us];
        let their_occ = self.occ[them];
        let empty = !self.all_occ;

        // 1. Pawns
        let mut pawns = self.pieces[us][PAWN];
        while pawns != 0 {
            let from = pawns.trailing_zeros() as usize;
            pawns &= pawns - 1;
            let r = from / 8;

            // Captures
            let mut attacks = tables.pawn_attacks[us][from] & their_occ;
            while attacks != 0 {
                let to = attacks.trailing_zeros() as usize;
                attacks &= attacks - 1;
                let promo_rank = if us == WHITE { 7 } else { 0 };
                if to / 8 == promo_rank {
                    list.push(Move::new(from, to, FLAG_PROMO_CAP_Q));
                    list.push(Move::new(from, to, FLAG_PROMO_CAP_R));
                    list.push(Move::new(from, to, FLAG_PROMO_CAP_B));
                    list.push(Move::new(from, to, FLAG_PROMO_CAP_N));
                } else {
                    list.push(Move::new(from, to, FLAG_CAPTURE));
                }
            }

            // En passant
            if self.ep_sq < 64 && (tables.pawn_attacks[us][from] & (1u64 << self.ep_sq)) != 0 {
                list.push(Move::new(from, self.ep_sq, FLAG_EP_CAPTURE));
            }

            // Quiet pushes (plus Queen promotion in captures_only)
            let step = if us == WHITE { from + 8 } else { from.wrapping_sub(8) };
            if step < 64 && (empty & (1u64 << step)) != 0 {
                let promo_rank = if us == WHITE { 7 } else { 0 };
                if step / 8 == promo_rank {
                    list.push(Move::new(from, step, FLAG_PROMO_Q));
                    if !captures_only {
                        list.push(Move::new(from, step, FLAG_PROMO_R));
                        list.push(Move::new(from, step, FLAG_PROMO_B));
                        list.push(Move::new(from, step, FLAG_PROMO_N));
                    }
                } else if !captures_only {
                    list.push(Move::new(from, step, FLAG_QUIET));
                    let start_rank = if us == WHITE { 1 } else { 6 };
                    if r == start_rank {
                        let step2 = if us == WHITE { from + 16 } else { from - 16 };
                        if (empty & (1u64 << step2)) != 0 {
                            list.push(Move::new(from, step2, FLAG_DOUBLE_PAWN));
                        }
                    }
                }
            }
        }

        // 2. Knights
        let mut knights = self.pieces[us][KNIGHT];
        while knights != 0 {
            let from = knights.trailing_zeros() as usize;
            knights &= knights - 1;
            let mut targets = tables.knight_attacks[from] & !our_occ;
            if captures_only {
                targets &= their_occ;
            }
            while targets != 0 {
                let to = targets.trailing_zeros() as usize;
                targets &= targets - 1;
                let flag = if (their_occ & (1u64 << to)) != 0 { FLAG_CAPTURE } else { FLAG_QUIET };
                list.push(Move::new(from, to, flag));
            }
        }

        // 3. Bishops
        let mut bishops = self.pieces[us][BISHOP];
        while bishops != 0 {
            let from = bishops.trailing_zeros() as usize;
            bishops &= bishops - 1;
            let mut targets = tables.bishop_attacks(from, self.all_occ) & !our_occ;
            if captures_only {
                targets &= their_occ;
            }
            while targets != 0 {
                let to = targets.trailing_zeros() as usize;
                targets &= targets - 1;
                let flag = if (their_occ & (1u64 << to)) != 0 { FLAG_CAPTURE } else { FLAG_QUIET };
                list.push(Move::new(from, to, flag));
            }
        }

        // 4. Rooks
        let mut rooks = self.pieces[us][ROOK];
        while rooks != 0 {
            let from = rooks.trailing_zeros() as usize;
            rooks &= rooks - 1;
            let mut targets = tables.rook_attacks(from, self.all_occ) & !our_occ;
            if captures_only {
                targets &= their_occ;
            }
            while targets != 0 {
                let to = targets.trailing_zeros() as usize;
                targets &= targets - 1;
                let flag = if (their_occ & (1u64 << to)) != 0 { FLAG_CAPTURE } else { FLAG_QUIET };
                list.push(Move::new(from, to, flag));
            }
        }

        // 5. Queens
        let mut queens = self.pieces[us][QUEEN];
        while queens != 0 {
            let from = queens.trailing_zeros() as usize;
            queens &= queens - 1;
            let mut targets = (tables.bishop_attacks(from, self.all_occ) | tables.rook_attacks(from, self.all_occ)) & !our_occ;
            if captures_only {
                targets &= their_occ;
            }
            while targets != 0 {
                let to = targets.trailing_zeros() as usize;
                targets &= targets - 1;
                let flag = if (their_occ & (1u64 << to)) != 0 { FLAG_CAPTURE } else { FLAG_QUIET };
                list.push(Move::new(from, to, flag));
            }
        }

        // 6. King
        let king = self.pieces[us][KING];
        if king != 0 {
            let from = king.trailing_zeros() as usize;
            let mut targets = tables.king_attacks[from] & !our_occ;
            if captures_only {
                targets &= their_occ;
            }
            while targets != 0 {
                let to = targets.trailing_zeros() as usize;
                targets &= targets - 1;
                let flag = if (their_occ & (1u64 << to)) != 0 { FLAG_CAPTURE } else { FLAG_QUIET };
                list.push(Move::new(from, to, flag));
            }

            // Castling
            if !captures_only {
                if us == WHITE && from == 4 {
                    if (self.castle & CASTLE_WK) != 0
                        && (self.all_occ & ((1u64 << 5) | (1u64 << 6))) == 0
                        && !self.is_square_attacked(4, BLACK, tables)
                        && !self.is_square_attacked(5, BLACK, tables)
                        && !self.is_square_attacked(6, BLACK, tables)
                    {
                        list.push(Move::new(4, 6, FLAG_KING_CASTLE));
                    }
                    if (self.castle & CASTLE_WQ) != 0
                        && (self.all_occ & ((1u64 << 1) | (1u64 << 2) | (1u64 << 3))) == 0
                        && !self.is_square_attacked(4, BLACK, tables)
                        && !self.is_square_attacked(3, BLACK, tables)
                        && !self.is_square_attacked(2, BLACK, tables)
                    {
                        list.push(Move::new(4, 2, FLAG_QUEEN_CASTLE));
                    }
                } else if us == BLACK && from == 60 {
                    if (self.castle & CASTLE_BK) != 0
                        && (self.all_occ & ((1u64 << 61) | (1u64 << 62))) == 0
                        && !self.is_square_attacked(60, WHITE, tables)
                        && !self.is_square_attacked(61, WHITE, tables)
                        && !self.is_square_attacked(62, WHITE, tables)
                    {
                        list.push(Move::new(60, 62, FLAG_KING_CASTLE));
                    }
                    if (self.castle & CASTLE_BQ) != 0
                        && (self.all_occ & ((1u64 << 57) | (1u64 << 58) | (1u64 << 59))) == 0
                        && !self.is_square_attacked(60, WHITE, tables)
                        && !self.is_square_attacked(59, WHITE, tables)
                        && !self.is_square_attacked(58, WHITE, tables)
                    {
                        list.push(Move::new(60, 58, FLAG_QUEEN_CASTLE));
                    }
                }
            }
        }
    }

    /// Fast O(1) pseudo-legal validator for TT moves so Staged Move Generation
    /// can test the hash move BEFORE generating or scoring the full MoveList.
    pub fn is_pseudo_legal(&self, m: Move, tables: &Tables) -> bool {
        if m.0 == 0 {
            return false;
        }
        let from = m.from();
        let to = m.to();
        let flags = m.flags();
        let us = self.side;
        let them = 1 - us;
        let from_bit = 1u64 << from;
        let to_bit = 1u64 << to;

        if (self.occ[us] & from_bit) == 0 || (self.occ[us] & to_bit) != 0 {
            return false;
        }
        let piece = self.mailbox[from] as usize;
        if piece > KING {
            return false;
        }

        if flags == FLAG_EP_CAPTURE {
            return piece == PAWN
                && to == self.ep_sq
                && (tables.pawn_attacks[us][from] & to_bit) != 0;
        }

        if flags == FLAG_KING_CASTLE {
            if piece != KING {
                return false;
            }
            if us == WHITE {
                return (self.castle & CASTLE_WK) != 0
                    && from == 4
                    && to == 6
                    && (self.all_occ & ((1u64 << 5) | (1u64 << 6))) == 0
                    && (self.pieces[WHITE][ROOK] & (1u64 << 7)) != 0
                    && !self.is_square_attacked(4, BLACK, tables)
                    && !self.is_square_attacked(5, BLACK, tables)
                    && !self.is_square_attacked(6, BLACK, tables);
            } else {
                return (self.castle & CASTLE_BK) != 0
                    && from == 60
                    && to == 62
                    && (self.all_occ & ((1u64 << 61) | (1u64 << 62))) == 0
                    && (self.pieces[BLACK][ROOK] & (1u64 << 63)) != 0
                    && !self.is_square_attacked(60, WHITE, tables)
                    && !self.is_square_attacked(61, WHITE, tables)
                    && !self.is_square_attacked(62, WHITE, tables);
            }
        }

        if flags == FLAG_QUEEN_CASTLE {
            if piece != KING {
                return false;
            }
            if us == WHITE {
                return (self.castle & CASTLE_WQ) != 0
                    && from == 4
                    && to == 2
                    && (self.all_occ & ((1u64 << 1) | (1u64 << 2) | (1u64 << 3))) == 0
                    && (self.pieces[WHITE][ROOK] & 1u64) != 0
                    && !self.is_square_attacked(4, BLACK, tables)
                    && !self.is_square_attacked(3, BLACK, tables)
                    && !self.is_square_attacked(2, BLACK, tables);
            } else {
                return (self.castle & CASTLE_BQ) != 0
                    && from == 60
                    && to == 58
                    && (self.all_occ & ((1u64 << 57) | (1u64 << 58) | (1u64 << 59))) == 0
                    && (self.pieces[BLACK][ROOK] & (1u64 << 56)) != 0
                    && !self.is_square_attacked(60, WHITE, tables)
                    && !self.is_square_attacked(59, WHITE, tables)
                    && !self.is_square_attacked(58, WHITE, tables);
            }
        }

        let is_cap = m.is_capture();
        if is_cap {
            if (self.occ[them] & to_bit) == 0 {
                return false;
            }
        } else if (self.all_occ & to_bit) != 0 {
            return false;
        }

        if m.is_promotion() {
            if piece != PAWN {
                return false;
            }
            let promo_rank = if us == WHITE { 7 } else { 0 };
            if to / 8 != promo_rank {
                return false;
            }
        } else if piece == PAWN {
            let promo_rank = if us == WHITE { 7 } else { 0 };
            if to / 8 == promo_rank {
                return false;
            }
        }

        match piece {
            PAWN => {
                if is_cap {
                    (tables.pawn_attacks[us][from] & to_bit) != 0
                } else if flags == FLAG_DOUBLE_PAWN {
                    if us == WHITE {
                        from / 8 == 1 && to == from + 16 && (self.all_occ & (1u64 << (from + 8))) == 0
                    } else {
                        from / 8 == 6 && to == from - 16 && (self.all_occ & (1u64 << (from - 8))) == 0
                    }
                } else if us == WHITE {
                    to == from + 8
                } else {
                    from >= 8 && to == from - 8
                }
            }
            KNIGHT => (tables.knight_attacks[from] & to_bit) != 0,
            BISHOP => (tables.bishop_attacks(from, self.all_occ) & to_bit) != 0,
            ROOK => (tables.rook_attacks(from, self.all_occ) & to_bit) != 0,
            QUEEN => ((tables.bishop_attacks(from, self.all_occ) | tables.rook_attacks(from, self.all_occ)) & to_bit) != 0,
            KING => (tables.king_attacks[from] & to_bit) != 0,
            _ => false,
        }
    }

    #[inline(always)]
    pub fn make_move(&self, m: Move, tables: &Tables) -> Option<Board> {
        let mut next = *self;
        let us = self.side;
        let them = 1 - us;
        let from = m.from();
        let to = m.to();
        let flags = m.flags();
        let piece = self.mailbox[from] as usize;

        next.hash ^= tables.zobrist_ep[next.ep_sq];
        next.hash ^= tables.zobrist_castle[next.castle as usize];
        next.ep_sq = 64;

        let from_bit = 1u64 << from;
        let to_bit = 1u64 << to;
        next.pieces[us][piece] &= !from_bit;
        next.occ[us] &= !from_bit;
        next.mailbox[from] = 255;
        let from_key = tables.zobrist_pieces[us][piece][from];
        next.hash ^= from_key;
        if piece == PAWN {
            next.pawn_hash ^= from_key;
        }
        // NNUE features touched by this move; applied after the legality check below
        let (mut adds, mut subs, mut na, mut ns) = ([0usize; 2], [0usize; 2], 0usize, 0usize);
        subs[ns] = next.pst_remove(us, piece, from);
        ns += 1;

        if flags == FLAG_EP_CAPTURE {
            let cap_sq = if us == WHITE { to - 8 } else { to + 8 };
            let cap_bit = 1u64 << cap_sq;
            next.pieces[them][PAWN] &= !cap_bit;
            next.occ[them] &= !cap_bit;
            next.mailbox[cap_sq] = 255;
            let ep_key = tables.zobrist_pieces[them][PAWN][cap_sq];
            next.hash ^= ep_key;
            next.pawn_hash ^= ep_key;
            subs[ns] = next.pst_remove(them, PAWN, cap_sq);
            ns += 1;
        } else if m.is_capture() {
            let cap_piece = self.mailbox[to] as usize;
            next.pieces[them][cap_piece] &= !to_bit;
            next.occ[them] &= !to_bit;
            let cap_key = tables.zobrist_pieces[them][cap_piece][to];
            next.hash ^= cap_key;
            if cap_piece == PAWN {
                next.pawn_hash ^= cap_key;
            }
            subs[ns] = next.pst_remove(them, cap_piece, to);
            ns += 1;
        }

        let placed_piece = if m.is_promotion() { m.promo_piece() } else { piece };
        next.pieces[us][placed_piece] |= to_bit;
        next.occ[us] |= to_bit;
        next.mailbox[to] = placed_piece as u8;
        let to_key = tables.zobrist_pieces[us][placed_piece][to];
        next.hash ^= to_key;
        if placed_piece == PAWN {
            next.pawn_hash ^= to_key;
        }
        adds[na] = next.pst_add(us, placed_piece, to);
        na += 1;

        if flags == FLAG_KING_CASTLE {
            let (r_from, r_to) = if us == WHITE { (7, 5) } else { (63, 61) };
            next.pieces[us][ROOK] &= !(1u64 << r_from);
            next.pieces[us][ROOK] |= 1u64 << r_to;
            next.occ[us] &= !(1u64 << r_from);
            next.occ[us] |= 1u64 << r_to;
            next.mailbox[r_from] = 255;
            next.mailbox[r_to] = ROOK as u8;
            next.hash ^= tables.zobrist_pieces[us][ROOK][r_from];
            next.hash ^= tables.zobrist_pieces[us][ROOK][r_to];
            subs[ns] = next.pst_remove(us, ROOK, r_from);
            ns += 1;
            adds[na] = next.pst_add(us, ROOK, r_to);
            na += 1;
        } else if flags == FLAG_QUEEN_CASTLE {
            let (r_from, r_to) = if us == WHITE { (0, 3) } else { (56, 59) };
            next.pieces[us][ROOK] &= !(1u64 << r_from);
            next.pieces[us][ROOK] |= 1u64 << r_to;
            next.occ[us] &= !(1u64 << r_from);
            next.occ[us] |= 1u64 << r_to;
            next.mailbox[r_from] = 255;
            next.mailbox[r_to] = ROOK as u8;
            next.hash ^= tables.zobrist_pieces[us][ROOK][r_from];
            next.hash ^= tables.zobrist_pieces[us][ROOK][r_to];
            subs[ns] = next.pst_remove(us, ROOK, r_from);
            ns += 1;
            adds[na] = next.pst_add(us, ROOK, r_to);
            na += 1;
        }

        // Double pawn push sets ep_sq ONLY if an enemy pawn is in position to capture en-passant
        // (Standard Polyglot / X-FEN rule; ensures DOM boards without ep field match book hashes!)
        if flags == FLAG_DOUBLE_PAWN {
            let candidate_ep = if us == WHITE { from + 8 } else { from - 8 };
            if (tables.pawn_attacks[us][candidate_ep] & next.pieces[them][PAWN]) != 0 {
                next.ep_sq = candidate_ep;
            }
        }

        if from == 4 || to == 4 {
            next.castle &= !(CASTLE_WK | CASTLE_WQ);
        }
        if from == 60 || to == 60 {
            next.castle &= !(CASTLE_BK | CASTLE_BQ);
        }
        if from == 0 || to == 0 {
            next.castle &= !CASTLE_WQ;
        }
        if from == 7 || to == 7 {
            next.castle &= !CASTLE_WK;
        }
        if from == 56 || to == 56 {
            next.castle &= !CASTLE_BQ;
        }
        if from == 63 || to == 63 {
            next.castle &= !CASTLE_BK;
        }

        next.all_occ = next.occ[WHITE] | next.occ[BLACK];

        if next.in_check(us, tables) {
            return None;
        }
        next.apply_nnue(&adds[..na], &subs[..ns], tables);

        next.side = them;
        next.hash ^= tables.zobrist_side;
        next.hash ^= tables.zobrist_castle[next.castle as usize];
        next.hash ^= tables.zobrist_ep[next.ep_sq];

        if piece == PAWN || m.is_capture() {
            next.halfmove = 0;
        } else {
            next.halfmove += 1;
        }

        Some(next)
    }

    #[inline(always)]
    pub fn make_null_move(&self, tables: &Tables) -> Board {
        let mut next = *self;
        next.hash ^= tables.zobrist_ep[next.ep_sq];
        next.ep_sq = 64;
        next.hash ^= tables.zobrist_ep[64];
        next.side = 1 - self.side;
        next.hash ^= tables.zobrist_side;
        next
    }

    // ========================================================================
    // STATIC EXCHANGE EVALUATION (SEE)
    // ========================================================================

    #[inline]
    fn smallest_attacker(&self, sq: usize, side: usize, occ: u64, tables: &Tables) -> Option<(usize, usize)> {
        let pawns = self.pieces[side][PAWN] & occ & tables.pawn_attacks[1 - side][sq];
        if pawns != 0 {
            return Some((PAWN, pawns.trailing_zeros() as usize));
        }
        let knights = self.pieces[side][KNIGHT] & occ & tables.knight_attacks[sq];
        if knights != 0 {
            return Some((KNIGHT, knights.trailing_zeros() as usize));
        }
        let b_att = tables.bishop_attacks(sq, occ);
        let bishops = self.pieces[side][BISHOP] & occ & b_att;
        if bishops != 0 {
            return Some((BISHOP, bishops.trailing_zeros() as usize));
        }
        let r_att = tables.rook_attacks(sq, occ);
        let rooks = self.pieces[side][ROOK] & occ & r_att;
        if rooks != 0 {
            return Some((ROOK, rooks.trailing_zeros() as usize));
        }
        let queens = self.pieces[side][QUEEN] & occ & (b_att | r_att);
        if queens != 0 {
            return Some((QUEEN, queens.trailing_zeros() as usize));
        }
        let kings = self.pieces[side][KING] & occ & tables.king_attacks[sq];
        if kings != 0 {
            return Some((KING, kings.trailing_zeros() as usize));
        }
        None
    }

    pub fn see(&self, m: Move, tables: &Tables) -> i32 {
        if !m.is_capture() {
            return 0;
        }
        let from = m.from();
        let to = m.to();
        let mut attacker_piece = self.mailbox[from] as usize;
        let victim_piece = if m.flags() == FLAG_EP_CAPTURE {
            PAWN
        } else {
            self.mailbox[to] as usize
        };

        let mut gain = [0i32; 32];
        let mut d = 0usize;
        gain[0] = SEE_VALUE[victim_piece];
        if m.is_promotion() {
            gain[0] += SEE_VALUE[m.promo_piece()] - SEE_VALUE[PAWN];
            attacker_piece = m.promo_piece();
        }

        let mut occ = self.all_occ & !(1u64 << from);
        if m.flags() == FLAG_EP_CAPTURE {
            let cap_sq = if self.side == WHITE { to - 8 } else { to + 8 };
            occ &= !(1u64 << cap_sq);
        }

        let mut side = 1 - self.side;
        while d < 31 {
            d += 1;
            gain[d] = SEE_VALUE[attacker_piece] - gain[d - 1];
            if (-gain[d - 1]).max(gain[d]) < 0 {
                break;
            }
            if let Some((next_piece, next_sq)) = self.smallest_attacker(to, side, occ, tables) {
                occ &= !(1u64 << next_sq);
                attacker_piece = next_piece;
                side = 1 - side;
            } else {
                break;
            }
        }

        while d > 1 {
            d -= 1;
            gain[d - 1] = -((-gain[d - 1]).max(gain[d]));
        }
        gain[0]
    }

    // ========================================================================
    // RICH BITBOARD EVALUATION (With Optional Aggressive Berserker Mode!)
    // ========================================================================

    #[inline]
    pub fn evaluate_nnue(&self, tables: &Tables) -> i32 {
        let sum = nnue_dot(&self.nnue_acc, &tables.nnue.w2) as i64 + tables.nnue.b2 as i64;
        let white_cp = ((sum * 400) >> 18) as i32;
        if self.side == WHITE { white_cp } else { -white_cp }
    }

    #[inline(always)]
    pub fn evaluate(&self, tables: &Tables) -> i32 {
        self.evaluate_ext(tables, false, self.side)
    }

    // Kept out of line: inlining the whole eval into negamax/quiescence costs ~20% NPS.
    #[inline(never)]
    pub fn evaluate_ext(&self, tables: &Tables, aggressive: bool, root_side: usize) -> i32 {
        let hce_score = self.evaluate_hce(tables, aggressive, root_side);
        let nnue_score = self.evaluate_nnue(tables);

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

    pub fn to_fen(&self, fullmove: usize) -> String {
        let mut s = String::new();
        for r in (0..8).rev() {
            let mut empty = 0;
            for f in 0..8 {
                let sq = r * 8 + f;
                let p = self.mailbox[sq];
                if p == 255 {
                    empty += 1;
                } else {
                    if empty > 0 {
                        s.push_str(&empty.to_string());
                        empty = 0;
                    }
                    let is_white = (self.occ[WHITE] & (1u64 << sq)) != 0;
                    let ch = match p as usize {
                        PAWN => 'p',
                        KNIGHT => 'n',
                        BISHOP => 'b',
                        ROOK => 'r',
                        QUEEN => 'q',
                        KING => 'k',
                        _ => '?',
                    };
                    s.push(if is_white { ch.to_ascii_uppercase() } else { ch });
                }
            }
            if empty > 0 {
                s.push_str(&empty.to_string());
            }
            if r > 0 {
                s.push('/');
            }
        }
        s.push(' ');
        s.push(if self.side == WHITE { 'w' } else { 'b' });
        s.push(' ');
        if self.castle == 0 {
            s.push('-');
        } else {
            if (self.castle & CASTLE_WK) != 0 { s.push('K'); }
            if (self.castle & CASTLE_WQ) != 0 { s.push('Q'); }
            if (self.castle & CASTLE_BK) != 0 { s.push('k'); }
            if (self.castle & CASTLE_BQ) != 0 { s.push('q'); }
        }
        s.push(' ');
        if self.ep_sq < 64 {
            s.push((b'a' + (self.ep_sq % 8) as u8) as char);
            s.push((b'1' + (self.ep_sq / 8) as u8) as char);
        } else {
            s.push('-');
        }
        s.push_str(&format!(" {} {}", self.halfmove, fullmove));
        s
    }

    pub fn legal_moves(&self, tables: &Tables) -> Vec<Move> {
        let mut list = MoveList::new();
        self.generate_pseudo_moves(&mut list, false, tables);
        let mut out = Vec::with_capacity(list.len);
        for i in 0..list.len {
            let m = list.moves[i];
            if self.make_move(m, tables).is_some() {
                out.push(m);
            }
        }
        out
    }

    pub fn apply_uci(&self, uci: &str, tables: &Tables) -> Option<(Board, Move)> {
        for m in self.legal_moves(tables) {
            if m.to_uci() == uci {
                if let Some(next_b) = self.make_move(m, tables) {
                    return Some((next_b, m));
                }
            }
        }
        None
    }
}

// ============================================================================
// TRANSPOSITION TABLE (2-WAY AGING), CORRECTION HISTORY & SEARCH ENGINE (v5)
// ============================================================================

const TT_FLAG_EXACT: u8 = 0;
const TT_FLAG_LOWER: u8 = 1;
const TT_FLAG_UPPER: u8 = 2;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TTEntry {
    key: u64,
    best_move: Move,
    score: i16,
    depth: u8,
    flag: u8,
    age: u8,
    _pad: u8,
}

const DEFAULT_TT_BUCKETS: usize = 1 << 17; // 131,072 buckets x 2 slots = 262,144 entries (~4-6 MB)
const CORR_SIZE: usize = 1 << 14;          // 16,384 pawn-structure correction entries per side
const CORR_SCALE: i32 = 256;
const EVAL_CACHE_SIZE: usize = 1 << 16; // 65,536 x 16 B = 1 MB static-eval cache

fn build_lmr_table() -> [[u8; 64]; 64] {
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
    opening_book: Vec<(u64, Move)>,
    aggressive_book: Vec<(u64, Move)>,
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
    fn static_eval(&mut self, b: &Board) -> i32 {
        let salt = if self.aggressive_mode { 0x9E37_79B9_7F4A_7C15u64 ^ (self.root_side as u64 + 1) } else { 0 };
        let key = b.hash ^ salt;
        let slot = &mut self.eval_cache[(key as usize) & (EVAL_CACHE_SIZE - 1)];
        if slot.0 == key {
            return slot.1;
        }
        let ev = b.evaluate_ext(&self.tables, self.aggressive_mode, self.root_side);
        *slot = (key, ev);
        ev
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
        self.nodes += 1;
        if (ply as u8) > self.seldepth {
            self.seldepth = ply.min(63) as u8;
        }
        if (self.nodes & 2047) == 0 && self.nodes >= self.max_nodes {
            self.stop_search = true;
            return alpha;
        }

        let in_chk = b.in_check(b.side, &self.tables);

        let mut stand_pat = -INF;
        if !in_chk {
            let raw_ev = self.static_eval(b);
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
        if ply > 0 {
            if b.halfmove >= 100 || self.is_repetition(b.hash, ply) {
                if self.aggressive_mode {
                    return if b.side == self.root_side { -45 } else { 45 };
                }
                return 0;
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
            self.static_eval(b)
        };
        let static_eval = if in_chk {
            -INF
        } else {
            let ev = self.adjust_eval_with_corrhist(b, raw_static_eval);
            self.eval_stack[ply] = ev;
            ev
        };

        let improving = !in_chk && ply >= 2 && self.eval_stack[ply] > self.eval_stack[ply - 2];

        // 1. Reverse Futility Pruning (Static Null-Move Pruning)
        if !is_pv && !in_chk && ply > 0 && excluded_move.0 == 0 && depth <= 6 && beta.abs() < MATE_SCORE - 100 {
            let margin = (depth as i32) * (if improving { 65 } else { 85 });
            if static_eval - margin >= beta {
                return static_eval - margin;
            }
        }

        // 2. Null-Move Pruning
        let non_pawn_mat = (b.occ[b.side] & !(b.pieces[b.side][PAWN] | b.pieces[b.side][KING])) != 0;
        if allow_null && !is_pv && !in_chk && ply > 0 && excluded_move.0 == 0 && depth >= 3 && non_pawn_mat && static_eval >= beta {
            let r = if depth >= 6 { 3 } else { 2 } + ((static_eval - beta) / 200).clamp(0, 2) as u8;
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
                    if depth <= 2 && static_eval + (depth as i32) * 120 <= alpha && legal_moves > 1 {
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

    fn extract_pv(&self, root: &Board, max_len: usize) -> Vec<Move> {
        let mut pv = Vec::new();
        let mut curr = *root;
        let mut visited = Vec::new();

        for _ in 0..max_len {
            let entry = match self.tt_probe(curr.hash) {
                Some(e) if e.best_move.0 != 0 => e,
                _ => break,
            };
            let m = entry.best_move;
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

        let pv_moves = self.extract_pv(&board, self.completed_depth as usize);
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

// ============================================================================
// WASM C-ABI EXPORTS (Zero external dependencies required!)
// ============================================================================

static ENGINE: Mutex<Option<Searcher>> = Mutex::new(None);

#[no_mangle]
pub extern "C" fn engine_init() {
    let mut guard = ENGINE.lock().unwrap();
    if guard.is_none() {
        *guard = Some(Searcher::new());
    }
}

#[no_mangle]
pub extern "C" fn set_hash_mb(mb: u32) {
    engine_init();
    let mut guard = ENGINE.lock().unwrap();
    if let Some(engine) = guard.as_mut() {
        engine.set_hash_mb(mb);
    }
}

#[no_mangle]
pub extern "C" fn set_depth_cap(cap: u8) {
    engine_init();
    let mut guard = ENGINE.lock().unwrap();
    if let Some(engine) = guard.as_mut() {
        engine.set_depth_cap(cap);
    }
}

#[no_mangle]
pub extern "C" fn alloc_buf(size: usize) -> *mut u8 {
    let mut buf = Vec::with_capacity(size);
    let ptr = buf.as_mut_ptr();
    std::mem::forget(buf);
    ptr
}

#[no_mangle]
pub extern "C" fn free_buf(ptr: *mut u8, size: usize) {
    if !ptr.is_null() && size > 0 {
        unsafe {
            let _ = Vec::from_raw_parts(ptr, 0, size);
        }
    }
}

#[no_mangle]
pub extern "C" fn search_fen(fen_ptr: *const u8, fen_len: usize, depth: u8) -> *const u8 {
    engine_init();
    let fen_slice = unsafe { std::slice::from_raw_parts(fen_ptr, fen_len) };
    let fen_str = std::str::from_utf8(fen_slice).unwrap_or("");
    let mut guard = ENGINE.lock().unwrap();
    let engine = guard.as_mut().unwrap();
    engine.search_position(fen_str, depth);
    engine.last_result_json.as_ptr()
}

#[no_mangle]
pub extern "C" fn get_result_len() -> usize {
    let guard = ENGINE.lock().unwrap();
    if let Some(engine) = guard.as_ref() {
        engine.last_result_json.len()
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_branchless_ray_sentinels() {
        // ray_positive/ray_negative rely on these corner rays being empty.
        let t = Tables::new();
        for d in [DIR_N, DIR_E, DIR_NE, DIR_NW] { assert_eq!(t.rays[d][63], 0); }
        for d in [DIR_S, DIR_W, DIR_SE, DIR_SW] { assert_eq!(t.rays[d][0], 0); }
    }

    #[test]
    fn test_opening_book_and_search() {
        let mut s = Searcher::new();
        println!("Compiled GM Opening Book entries: {}", s.opening_book.len());
        assert!(s.opening_book.len() > 150);

        // Test book hit on startpos
        let res_book = s.search_position(
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            6,
        );
        println!("Startpos (Book): {}", res_book);
        assert_eq!(s.best_move.to_uci(), "e2e4");

        // Test raw search without book
        s.use_book = false;
        let res_search = s.search_position(
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            6,
        );
        println!("Startpos (Search): {}", res_search);
        assert!(s.completed_depth >= 6);
    }

    #[test]
    fn test_mate_in_one() {
        let mut s = Searcher::new();
        let res = s.search_position(
            "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
            4,
        );
        println!("Scholar's mate search: {}", res);
        assert_eq!(s.best_move.to_uci(), "h5f7");
        assert!(s.best_score > MATE_SCORE - 10);
    }

    #[test]
    fn test_level_1_1000_elo_mode() {
        let mut s = Searcher::new();
        let res = s.search_position(
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            1,
        );
        println!("Level 1 (~1000 Elo) startpos: {}", res);
        assert_eq!(s.completed_depth, 1);
        assert!(s.pv_string.contains("~1000 Elo Mode"));
    }

    #[test]
    fn test_level_10_aggressive_mode() {
        let mut s = Searcher::new();
        // After 1.e4 e5, Level 10 Aggressive Mode should play the King's Gambit (2.f4!) from its Aggressive Gambit Book
        let res = s.search_position(
            "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
            10,
        );
        println!("Level 10 (Aggressive Mode) after 1.e4 e5: {}", res);
        assert_eq!(s.best_move.to_uci(), "f2f4");
        assert!(s.pv_string.contains("Aggressive Gambit Book"));
    }

    #[test]
    fn test_nnue_eval_and_incremental_sync() {
        let tables = Tables::new();
        let start = Board::from_fen(
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            &tables,
        )
        .unwrap();
        let start_nnue = start.evaluate_nnue(&tables);
        println!("Startpos NNUE eval: {} cp", start_nnue);
        assert!(start_nnue.abs() < 180, "Startpos NNUE eval too skewed: {}", start_nnue);

        // White up a Queen
        let up_q = Board::from_fen(
            "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            &tables,
        )
        .unwrap();
        let up_q_nnue = up_q.evaluate_nnue(&tables);
        println!("White up a Queen NNUE eval: {} cp", up_q_nnue);
        assert!(up_q_nnue > 300, "Up-Queen NNUE eval too low: {}", up_q_nnue);

        // Verify incremental accumulator stays 100% bit-exact after moves + captures + castling
        let mut b = start;
        let moves = ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "e1g1", "f6e4"];
        for uci in moves {
            let m = b
                .legal_moves(&tables)
                .into_iter()
                .find(|mv| mv.to_uci() == uci)
                .expect(uci);
            b = b.make_move(m, &tables).unwrap();
        }
        let fresh = Board::from_fen(&b.to_fen(5), &tables).unwrap();
        assert_eq!(b.nnue_acc, fresh.nnue_acc, "Incremental NNUE accumulator drifted!");
    }
}
