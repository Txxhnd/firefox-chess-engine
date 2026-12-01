//! Colours, pieces, move encoding (`Move`) and the stack-allocated `MoveList`.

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

pub(crate) const CASTLE_WK: u8 = 1;
pub(crate) const CASTLE_WQ: u8 = 2;
pub(crate) const CASTLE_BK: u8 = 4;
pub(crate) const CASTLE_BQ: u8 = 8;

pub(crate) const FLAG_QUIET: u32 = 0;
pub(crate) const FLAG_DOUBLE_PAWN: u32 = 1;
pub(crate) const FLAG_KING_CASTLE: u32 = 2;
pub(crate) const FLAG_QUEEN_CASTLE: u32 = 3;
pub(crate) const FLAG_CAPTURE: u32 = 4;
pub(crate) const FLAG_EP_CAPTURE: u32 = 5;
pub(crate) const FLAG_PROMO_N: u32 = 8;
pub(crate) const FLAG_PROMO_B: u32 = 9;
pub(crate) const FLAG_PROMO_R: u32 = 10;
pub(crate) const FLAG_PROMO_Q: u32 = 11;
pub(crate) const FLAG_PROMO_CAP_N: u32 = 12;
pub(crate) const FLAG_PROMO_CAP_B: u32 = 13;
pub(crate) const FLAG_PROMO_CAP_R: u32 = 14;
pub(crate) const FLAG_PROMO_CAP_Q: u32 = 15;

pub(crate) const INF: i32 = 30000;
pub(crate) const MATE_SCORE: i32 = 29000;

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
