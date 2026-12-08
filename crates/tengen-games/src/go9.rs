use std::collections::HashSet;
use std::sync::Arc;

pub const ROWS: usize = 9;
pub const COLS: usize = 9;
pub const N_CELLS: usize = 81;
pub const PASS_ACTION: usize = 81;
pub const N_ACTIONS: usize = 82;
pub const FULL81: u128 = (1u128 << 81) - 1;

const fn build_not_left() -> u128 {
    let mut m = 0u128;
    let mut i = 0;
    while i < 81 {
        if i % 9 != 0 {
            m |= 1u128 << i;
        }
        i += 1;
    }
    m
}

const fn build_not_right() -> u128 {
    let mut m = 0u128;
    let mut i = 0;
    while i < 81 {
        if i % 9 != 8 {
            m |= 1u128 << i;
        }
        i += 1;
    }
    m
}

const fn build_adj() -> [u128; 81] {
    let mut adj = [0u128; 81];
    let mut idx = 0;
    while idx < 81 {
        let r = idx / 9;
        let c = idx % 9;
        let mut a = 0u128;
        if r > 0 {
            a |= 1u128 << (idx - 9);
        }
        if r < 8 {
            a |= 1u128 << (idx + 9);
        }
        if c > 0 {
            a |= 1u128 << (idx - 1);
        }
        if c < 8 {
            a |= 1u128 << (idx + 1);
        }
        adj[idx] = a;
        idx += 1;
    }
    adj
}

const NOT_LEFT: u128 = build_not_left();
const NOT_RIGHT: u128 = build_not_right();
const ADJ: [u128; 81] = build_adj();

#[inline(always)]
fn neighbors(mask: u128) -> u128 {
    ((mask & NOT_LEFT) >> 1)
        | ((mask & NOT_RIGHT) << 1)
        | (mask >> 9)
        | ((mask << 9) & FULL81)
}

#[inline(always)]
fn flood_group(stones: u128, seed_bit: u128) -> u128 {
    let mut grp = seed_bit;
    loop {
        let nxt = (grp | neighbors(grp)) & stones;
        if nxt == grp {
            return grp;
        }
        grp = nxt;
    }
}

#[inline]
pub fn apply_move_raw(me: u128, opp: u128, bit: u128, idx: usize) -> (u128, u128) {
    let mut new_me = me | bit;
    let mut new_opp = opp;
    let occ = new_me | new_opp;
    let mut empty = FULL81 ^ occ;

    let mut adj_opp = new_opp & ADJ[idx];
    let mut checked = 0u128;
    while adj_opp != 0 {
        let lsb = adj_opp & adj_opp.wrapping_neg();
        if (lsb & checked) != 0 {
            adj_opp ^= lsb;
            continue;
        }
        let grp = flood_group(new_opp, lsb);
        checked |= grp;
        adj_opp &= !grp;
        if (neighbors(grp) & empty) == 0 {
            new_opp ^= grp;
            empty |= grp;
        }
    }

    let my_grp = flood_group(new_me, bit);
    if (neighbors(my_grp) & empty) == 0 {
        new_me ^= my_grp;
    }
    (new_me, new_opp)
}

#[derive(Clone, Debug)]
pub struct Go9State {
    pub me: u128,
    pub opp: u128,
    pub is_black: bool,
    pub consec_passes: u8,
    pub ply: u16,
    pub base_history: Arc<HashSet<(u128, u128)>>,
    pub extra_history: Vec<(u128, u128)>,
}

impl Go9State {
    pub fn initial() -> Self {
        let mut h = HashSet::with_capacity(16);
        h.insert((0u128, 0u128));
        Self {
            me: 0,
            opp: 0,
            is_black: true,
            consec_passes: 0,
            ply: 0,
            base_history: Arc::new(h),
            extra_history: Vec::new(),
        }
    }

    pub fn from_parts(
        me: u128,
        opp: u128,
        is_black: bool,
        consec_passes: u8,
        ply: u16,
        history: Vec<(u128, u128)>,
    ) -> Self {
        let mut h = HashSet::with_capacity(history.len().max(16));
        for pair in history {
            h.insert(pair);
        }
        Self {
            me,
            opp,
            is_black,
            consec_passes,
            ply,
            base_history: Arc::new(h),
            extra_history: Vec::new(),
        }
    }

    #[inline(always)]
    pub fn board_key(me_bb: u128, opp_bb: u128, is_black: bool) -> (u128, u128) {
        if is_black {
            (me_bb, opp_bb)
        } else {
            (opp_bb, me_bb)
        }
    }

    #[inline(always)]
    fn history_contains(&self, key: &(u128, u128)) -> bool {
        self.base_history.contains(key) || self.extra_history.iter().any(|k| k == key)
    }

    pub fn consolidate_history_in_place(&mut self) {
        if self.extra_history.is_empty() {
            return;
        }
        let base = Arc::make_mut(&mut self.base_history);
        for k in self.extra_history.drain(..) {
            base.insert(k);
        }
    }

    pub fn exact_equiv(&self, other: &Self) -> bool {
        if self.me != other.me
            || self.opp != other.opp
            || self.is_black != other.is_black
            || self.consec_passes != other.consec_passes
            || self.ply != other.ply
        {
            return false;
        }
        if Arc::ptr_eq(&self.base_history, &other.base_history) {
            return self.extra_history.iter().all(|k| other.history_contains(k))
                && other.extra_history.iter().all(|k| self.history_contains(k));
        }
        self.base_history.iter().all(|k| other.history_contains(k))
            && self.extra_history.iter().all(|k| other.history_contains(k))
            && other.base_history.iter().all(|k| self.history_contains(k))
            && other.extra_history.iter().all(|k| self.history_contains(k))
    }

    #[inline]
    fn opp_atari_liberties(opp: u128, empty: u128) -> u128 {
        let mut atari_libs = 0u128;
        let mut rem = opp;
        while rem != 0 {
            let seed = rem & rem.wrapping_neg();
            let grp = flood_group(opp, seed);
            rem ^= grp;
            let libs = neighbors(grp) & empty;
            if libs != 0 && (libs & (libs - 1)) == 0 {
                atari_libs |= libs;
            }
        }
        atari_libs
    }

    pub fn legal_mask_into(&self, max_moves: u16, out_mask: &mut [u8]) -> usize {
        debug_assert_eq!(out_mask.len(), N_ACTIONS);
        out_mask.fill(0);
        if self.consec_passes >= 2 || self.ply >= max_moves {
            return 0;
        }
        let occ = self.me | self.opp;
        let empty = FULL81 ^ occ;
        let atari_libs = Self::opp_atari_liberties(self.opp, empty);
        let nxt_is_black = !self.is_black;
        let mut count = 0usize;

        let mut rem = empty;
        while rem != 0 {
            let bit = rem & rem.wrapping_neg();
            rem ^= bit;
            let idx = bit.trailing_zeros() as usize;
            let (new_me, new_opp) = if (bit & atari_libs) == 0 && (ADJ[idx] & empty) != 0 {
                (self.me | bit, self.opp)
            } else {
                apply_move_raw(self.me, self.opp, bit, idx)
            };
            let key = Self::board_key(new_opp, new_me, nxt_is_black);
            if !self.history_contains(&key) {
                out_mask[idx] = 1;
                count += 1;
            }
        }
        out_mask[PASS_ACTION] = 1;
        count + 1
    }

    pub fn legal_actions(&self, max_moves: u16) -> Vec<usize> {
        let mut mask = [0u8; N_ACTIONS];
        let _ = self.legal_mask_into(max_moves, &mut mask);
        let mut acts = Vec::with_capacity(N_ACTIONS);
        for (i, &v) in mask.iter().enumerate() {
            if v != 0 {
                acts.push(i);
            }
        }
        acts
    }

    /// Lightweight tree step for search (appends only to small `extra_history` without cloning `HashSet`).
    pub fn step_tree(&self, action: usize) -> Self {
        let nxt_is_black = !self.is_black;
        if action == PASS_ACTION {
            return Self {
                me: self.opp,
                opp: self.me,
                is_black: nxt_is_black,
                consec_passes: self.consec_passes + 1,
                ply: self.ply + 1,
                base_history: Arc::clone(&self.base_history),
                extra_history: self.extra_history.clone(),
            };
        }
        let bit = 1u128 << action;
        let (new_me, new_opp) = apply_move_raw(self.me, self.opp, bit, action);
        let key = Self::board_key(new_opp, new_me, nxt_is_black);
        let mut extra = Vec::with_capacity(self.extra_history.len() + 1);
        extra.extend_from_slice(&self.extra_history);
        extra.push(key);
        Self {
            me: new_opp,
            opp: new_me,
            is_black: nxt_is_black,
            consec_passes: 0,
            ply: self.ply + 1,
            base_history: Arc::clone(&self.base_history),
            extra_history: extra,
        }
    }

    /// In-place step for long-lived self-play env slots.
    pub fn step_in_place(&mut self, action: usize) {
        let nxt_is_black = !self.is_black;
        if action == PASS_ACTION {
            std::mem::swap(&mut self.me, &mut self.opp);
            self.is_black = nxt_is_black;
            self.consec_passes += 1;
            self.ply += 1;
            return;
        }
        let bit = 1u128 << action;
        let (new_me, new_opp) = apply_move_raw(self.me, self.opp, bit, action);
        let key = Self::board_key(new_opp, new_me, nxt_is_black);
        self.me = new_opp;
        self.opp = new_me;
        self.is_black = nxt_is_black;
        self.consec_passes = 0;
        self.ply += 1;
        Arc::make_mut(&mut self.base_history).insert(key);
    }

    pub fn reset_in_place(&mut self) {
        self.me = 0;
        self.opp = 0;
        self.is_black = true;
        self.consec_passes = 0;
        self.ply = 0;
        let h = Arc::make_mut(&mut self.base_history);
        h.clear();
        h.insert((0u128, 0u128));
        self.extra_history.clear();
    }

    pub fn tromp_taylor_score(&self, komi: f64) -> f64 {
        let black = if self.is_black { self.me } else { self.opp };
        let white = if self.is_black { self.opp } else { self.me };
        let empty = FULL81 ^ (black | white);
        let mut b_terr = 0u128;
        let mut w_terr = 0u128;
        let mut rem = empty;
        while rem != 0 {
            let seed = rem & rem.wrapping_neg();
            let comp = flood_group(empty, seed);
            rem ^= comp;
            let nb = neighbors(comp);
            let tb = (nb & black) != 0;
            let tw = (nb & white) != 0;
            if tb && !tw {
                b_terr |= comp;
            } else if tw && !tb {
                w_terr |= comp;
            }
        }
        let b_area = black.count_ones() as i32 + b_terr.count_ones() as i32;
        let w_area = white.count_ones() as i32 + w_terr.count_ones() as i32;
        (b_area - w_area) as f64 - komi
    }

    pub fn terminal_value(&self, max_moves: u16, komi: f64) -> Option<f32> {
        if self.consec_passes < 2 && self.ply < max_moves {
            return None;
        }
        let diff_b = self.tromp_taylor_score(komi);
        if diff_b == 0.0 {
            return Some(0.0);
        }
        let b_sign = if diff_b > 0.0 { 1.0f32 } else { -1.0f32 };
        Some(if self.is_black { b_sign } else { -b_sign })
    }

    pub fn encode_tokens_into(&self, out: &mut [u8]) {
        debug_assert_eq!(out.len(), N_CELLS);
        let offset = (if self.is_black { 0u8 } else { 3u8 })
            + (if self.consec_passes > 0 { 6u8 } else { 0u8 });
        out.fill(offset);
        let mut m = self.me;
        while m != 0 {
            let b = m & m.wrapping_neg();
            out[b.trailing_zeros() as usize] = 1 + offset;
            m ^= b;
        }
        let mut o = self.opp;
        while o != 0 {
            let b = o & o.wrapping_neg();
            out[b.trailing_zeros() as usize] = 2 + offset;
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
    fn test_ko_suicide_and_score() {
        let mut s = Go9State::initial();
        // 1.B:B9(1) 2.W:C9(2) 3.B:A8(9) 4.W:B8(10) 5.B:H1(79) 6.W:A9(0)
        for &act in &[1usize, 2, 9, 10, 79, 0] {
            s.step_in_place(act);
        }
        assert_eq!(s.me & (1u128 << 1), 0); // B@B9 captured
        let acts = s.legal_actions(300);
        assert!(!acts.contains(&1)); // Immediate ko recapture forbidden

        // Multi-stone suicide allowed
        let white_wall = (1u128 << 2) | (1u128 << 9) | (1u128 << 10);
        let black_one = 1u128 << 0;
        let ms = Go9State::from_parts(
            black_one,
            white_wall,
            true,
            0,
            4,
            vec![(0, 0), (black_one, white_wall)],
        );
        assert!(ms.legal_actions(300).contains(&1));
        let nxt = ms.step_tree(1);
        assert_eq!(nxt.me, white_wall);
        assert_eq!(nxt.opp, 0);

        // Exact draw with 44 B, 37 W, komi=7
        let b44 = (1u128 << 44) - 1;
        let w37 = FULL81 ^ b44;
        let draw_s = Go9State::from_parts(b44, w37, true, 2, 10, vec![(b44, w37)]);
        assert_eq!(draw_s.tromp_taylor_score(7.0), 0.0);
        assert_eq!(draw_s.terminal_value(300, 7.0), Some(0.0));
    }
}
