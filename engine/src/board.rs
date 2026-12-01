//! Board representation, FEN, move generation, make_move and static exchange evaluation.
use crate::{eval::*, nnue::*, tables::*, types::*};

// ============================================================================
// BOARD REPRESENTATION (Incremental PST + Phase + Bitboards)
// ============================================================================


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
    pub(crate) nnue_delta: NnueDelta, // NNUE features changed by the move that produced this position
}

/// NNUE features added/removed by one move (none for a FEN root or a null move). The searcher keeps
/// the accumulators on a per-ply stack and applies these lazily, only for positions it evaluates.
#[derive(Clone, Copy, Default)]
pub(crate) struct NnueDelta {
    pub(crate) adds: [u16; 2],
    pub(crate) subs: [u16; 2],
    pub(crate) na: u8,
    pub(crate) ns: u8,
}

/// dst = src + delta, in one fused pass (i16 wrapping add/sub is order-independent).
#[inline(always)]
pub(crate) fn apply_delta(dst: &mut [i16; NNUE_HIDDEN], src: &[i16; NNUE_HIDDEN], d: &NnueDelta, tables: &Tables) {
    let w = &tables.nnue.w1;
    let (adds, subs) = (&d.adds[..d.na as usize], &d.subs[..d.ns as usize]);
    match (adds, subs) {
        (&[a], &[s]) => {
            let (ra, rs) = (&w[a as usize], &w[s as usize]);
            for j in 0..NNUE_HIDDEN {
                dst[j] = src[j].wrapping_add(ra[j] as i16).wrapping_sub(rs[j] as i16);
            }
        }
        (&[a], &[s1, s2]) => {
            let (ra, r1, r2) = (&w[a as usize], &w[s1 as usize], &w[s2 as usize]);
            for j in 0..NNUE_HIDDEN {
                dst[j] = src[j].wrapping_add(ra[j] as i16).wrapping_sub(r1[j] as i16).wrapping_sub(r2[j] as i16);
            }
        }
        (&[a1, a2], &[s1, s2]) => {
            let (ra1, ra2, r1, r2) = (&w[a1 as usize], &w[a2 as usize], &w[s1 as usize], &w[s2 as usize]);
            for j in 0..NNUE_HIDDEN {
                dst[j] = src[j]
                    .wrapping_add(ra1[j] as i16)
                    .wrapping_add(ra2[j] as i16)
                    .wrapping_sub(r1[j] as i16)
                    .wrapping_sub(r2[j] as i16);
            }
        }
        (&[], &[]) => *dst = *src,
        _ => unreachable!("a move adds 1-2 and removes 1-2 pieces"),
    }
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
            nnue_delta: NnueDelta { adds: [0; 2], subs: [0; 2], na: 0, ns: 0 },
        }
    }

    /// The NNUE accumulator of this position computed from scratch (bias + one row per piece).
    pub fn nnue_refresh(&self, tables: &Tables) -> [i16; NNUE_HIDDEN] {
        let mut acc = tables.nnue.b1;
        for color in 0..2 {
            for piece in 0..6 {
                let mut bb = self.pieces[color][piece];
                while bb != 0 {
                    let row = &tables.nnue.w1[(color * 6 + piece) * 64 + bb.trailing_zeros() as usize];
                    bb &= bb - 1;
                    for j in 0..NNUE_HIDDEN {
                        acc[j] = acc[j].wrapping_add(row[j] as i16);
                    }
                }
            }
        }
        acc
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

    pub fn from_fen(fen: &str, tables: &Tables) -> Option<Self> {
        let mut b = Board::empty();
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
                b.pst_add(color, piece, sq);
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
        next.nnue_delta = NnueDelta {
            adds: [adds[0] as u16, adds[1] as u16],
            subs: [subs[0] as u16, subs[1] as u16],
            na: na as u8,
            ns: ns as u8,
        };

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
        next.nnue_delta = NnueDelta::default();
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
