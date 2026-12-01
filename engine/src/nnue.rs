//! The embedded quantized NNUE: file format, hidden width and loading.

// ============================================================================
// ============================================================================
// EMBEDDED TINY QUANTIZED NNUE (768 -> 64 SCReLU -> 1, ~49.5 KB)
// Distilled from Stockfish 19 NNUE quiet self-playout evaluations
// ============================================================================

pub(crate) const NNUE_BYTES: &[u8] = include_bytes!("nnue_weights.bin");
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
