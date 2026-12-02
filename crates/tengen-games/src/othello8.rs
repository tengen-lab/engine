pub const ROWS: usize = 8;
pub const COLS: usize = 8;
pub const N_CELLS: usize = 64;
pub const PASS_ACTION: usize = 64;
pub const N_ACTIONS: usize = 65;

const NOT_A: u64 = 0xfefefefefefefefe;
const NOT_H: u64 = 0x7f7f7f7f7f7f7f7f;

#[inline(always)]
fn shift_dir(bb: u64, dir: usize) -> u64 {
    match dir {
        0 => (bb & NOT_H) << 1,         // E
        1 => (bb & NOT_A) >> 1,         // W
        2 => bb << 8,                   // S
        3 => bb >> 8,                   // N
        4 => (bb & NOT_H) << 9,         // SE
        5 => (bb & NOT_A) << 7,         // SW
        6 => (bb & NOT_H) >> 7,         // NE
        _ => (bb & NOT_A) >> 9,         // NW
    }
}

#[inline]
pub fn legal_placements(me: u64, opp: u64) -> u64 {
    let empty = !(me | opp);
    let mut moves = 0u64;
    for dir in 0..8 {
        let mut x = shift_dir(me, dir) & opp;
        for _ in 0..5 {
            x |= shift_dir(x, dir) & opp;
        }
        moves |= shift_dir(x, dir) & empty;
    }
    moves
}

#[inline]
pub fn compute_flips(me: u64, opp: u64, sq: usize) -> u64 {
    let sq_bit = 1u64 << sq;
    let mut flips = 0u64;
    for dir in 0..8 {
        let mut ray_flips = 0u64;
        let mut cur = shift_dir(sq_bit, dir);
        while cur != 0 {
            if (cur & opp) != 0 {
                ray_flips |= cur;
            } else if (cur & me) != 0 {
                flips |= ray_flips;
                break;
            } else {
                break;
            }
            cur = shift_dir(cur, dir);
        }
    }
    flips
}

#[derive(Clone, Copy, Debug)]
pub struct Othello8State {
    pub me: u64,
    pub opp: u64,
}

impl Othello8State {
    pub fn initial() -> Self {
        let me = (1u64 << (3 * 8 + 4)) | (1u64 << (4 * 8 + 3));
        let opp = (1u64 << (3 * 8 + 3)) | (1u64 << (4 * 8 + 4));
        Self { me, opp }
    }

    pub fn legal_mask_into(&self, out_mask: &mut [u8]) -> usize {
        debug_assert_eq!(out_mask.len(), N_ACTIONS);
        out_mask.fill(0);
        let moves = legal_placements(self.me, self.opp);
        if moves != 0 {
            let mut rem = moves;
            let mut cnt = 0usize;
            while rem != 0 {
                let b = rem & rem.wrapping_neg();
                out_mask[b.trailing_zeros() as usize] = 1;
                rem ^= b;
                cnt += 1;
            }
            return cnt;
        }
        if legal_placements(self.opp, self.me) != 0 {
            out_mask[PASS_ACTION] = 1;
            return 1;
        }
        0
    }

    pub fn step(&self, action: usize) -> Self {
        if action == PASS_ACTION {
            return Self { me: self.opp, opp: self.me };
        }
        let flips = compute_flips(self.me, self.opp, action);
        debug_assert!(flips != 0);
        Self {
            me: self.opp & !flips,
            opp: self.me | (1u64 << action) | flips,
        }
    }

    #[inline]
    pub fn terminal_value(&self) -> Option<f32> {
        if legal_placements(self.me, self.opp) != 0 || legal_placements(self.opp, self.me) != 0 {
            return None;
        }
        let diff = self.me.count_ones() as i32 - self.opp.count_ones() as i32;
        Some(if diff > 0 { 1.0 } else if diff < 0 { -1.0 } else { 0.0 })
    }

    pub fn encode_tokens_into(&self, out: &mut [u8]) {
        debug_assert_eq!(out.len(), N_CELLS);
        out.fill(0);
        let mut m = self.me;
        while m != 0 {
            let b = m & m.wrapping_neg();
            out[b.trailing_zeros() as usize] = 1;
            m ^= b;
        }
        let mut o = self.opp;
        while o != 0 {
            let b = o & o.wrapping_neg();
            out[b.trailing_zeros() as usize] = 2;
            o ^= b;
        }
    }

    pub fn encode_terminal_field_pair(&self, out_even: &mut [u8], out_odd: &mut [u8]) {
        debug_assert_eq!(out_even.len(), N_CELLS);
        debug_assert_eq!(out_odd.len(), N_CELLS);
        out_even.fill(0);
        out_odd.fill(0);
        let mut m = self.me;
        while m != 0 {
            let b = m & m.wrapping_neg();
            let idx = b.trailing_zeros() as usize;
            out_even[idx] = 1;
            out_odd[idx] = 2;
            m ^= b;
        }
        let mut o = self.opp;
        while o != 0 {
            let b = o & o.wrapping_neg();
            let idx = b.trailing_zeros() as usize;
            out_even[idx] = 2;
            out_odd[idx] = 1;
            o ^= b;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_othello8_opening() {
        let s = Othello8State::initial();
        let mut mask = [0u8; 65];
        assert_eq!(s.legal_mask_into(&mut mask), 4);
        assert_eq!(legal_placements(s.me, s.opp).count_ones(), 4);
        let s1 = s.step(19); // (2, 3)
        assert_eq!(s1.me.count_ones(), 1);
        assert_eq!(s1.opp.count_ones(), 4);
    }
}
