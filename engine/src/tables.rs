//! Precomputed attack, ray, mask and Zobrist tables.
use crate::{nnue::*, types::*};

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

pub(crate) const DIR_N: usize = 0;
pub(crate) const DIR_S: usize = 1;
pub(crate) const DIR_E: usize = 2;
pub(crate) const DIR_W: usize = 3;
pub(crate) const DIR_NE: usize = 4;
pub(crate) const DIR_NW: usize = 5;
pub(crate) const DIR_SE: usize = 6;
pub(crate) const DIR_SW: usize = 7;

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
pub(crate) fn all_pawn_attacks(pawns: u64, color: usize) -> u64 {
    if color == WHITE {
        ((pawns & !0x0101010101010101u64) << 7) | ((pawns & !0x8080808080808080u64) << 9)
    } else {
        ((pawns & !0x8080808080808080u64) >> 7) | ((pawns & !0x0101010101010101u64) >> 9)
    }
}
