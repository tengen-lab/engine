//! High-performance full-rule 15x15 Gomoku / Renju engine with Rapfi-equivalent
//! 1D pattern LUTs, recursive Renju forbidden-move detection, and 4-mode token encoding.

use std::sync::OnceLock;

pub const ROWS: usize = 15;
pub const COLS: usize = 15;
pub const N_CELLS: usize = 225;
pub const N_ACTIONS: usize = 225;

pub const RULE_FREESTYLE: u8 = 0;
pub const RULE_STANDARD: u8 = 1;
pub const RULE_RENJU: u8 = 2;

pub const PLAYER_NONE: u8 = 0;
pub const PLAYER_BLACK: u8 = 1;
pub const PLAYER_WHITE: u8 = 2;

const BOARD_BOUNDARY: usize = 5;
const NUM_LINES: usize = 88; // 15 horiz + 15 vert + 29 diag_main + 29 diag_anti
const DENSE_HALF_S: usize = 364; // (3^6 - 1) / 2
const DENSE_KEY_S: usize = DENSE_HALF_S * DENSE_HALF_S; // 132,496

// Rapfi-equivalent line Pattern codes (core/types.h)
const PAT_DEAD: u8 = 0;
const PAT_OL: u8 = 1;
const PAT_B1: u8 = 2;
const PAT_F1: u8 = 3;
const PAT_B2: u8 = 4;
const PAT_F2: u8 = 5;
const PAT_F2A: u8 = 6;
const PAT_F2B: u8 = 7;
const PAT_B3: u8 = 8;
const PAT_B3S: u8 = 9;
const PAT_F3: u8 = 10;
const PAT_F3S: u8 = 11;
const PAT_B4: u8 = 12;
const PAT_B4S: u8 = 13;
const PAT_F4: u8 = 14;
const PAT_F5: u8 = 15;
const PATTERN_NB: usize = 16;

// Rapfi-equivalent Pattern4 codes (core/types.h)
const P4_NONE: u8 = 0;
const P4_FORBID: u8 = 1;
const P4_L_FLEX2: u8 = 2;
const P4_K_BLOCK3: u8 = 3;
const P4_J_FLEX2_2X: u8 = 4;
const P4_I_BLOCK3_PLUS: u8 = 5;
const P4_H_FLEX3: u8 = 6;
const P4_G_FLEX3_PLUS: u8 = 7;
const P4_F_FLEX3_2X: u8 = 8;
const P4_E_BLOCK4: u8 = 9;
const P4_D_BLOCK4_PLUS: u8 = 10;
const P4_C_BLOCK4_FLEX3: u8 = 11;
const P4_B_FLEX4: u8 = 12;
const P4_A_FIVE: u8 = 13;

// Direction vectors matching bit_key line strides on 15x15
const DIRS_RC: [(isize, isize); 4] = [(0, 1), (1, 0), (1, 1), (1, -1)];

#[derive(Clone, Copy)]
struct CellLineCoord {
    line_id: u8,
    padded_pos: u8,
}

struct PatternTables {
    cell_lines: [[CellLineCoord; 4]; N_CELLS],
    initial_lines: [u64; NUM_LINES],
    half_code_lo_s: Vec<u32>,
    half_code_hi_s: Vec<u16>,
    pat2x_freestyle: Vec<u8>, // low nibble=Black, high nibble=White
    pat2x_standard: Vec<u8>,
    pat2x_renju: Vec<u8>,
    #[allow(dead_code)]
    pcode_normal: Vec<u8>,      // 16^4 = 65,536 -> Pattern4
    pcode_renju_black: Vec<u8>, // 16^4 = 65,536 -> Pattern4
}

static TABLES: OnceLock<PatternTables> = OnceLock::new();

#[derive(Clone, Copy, PartialEq, Eq)]
enum CFlag {
    SelfStone = 0,
    OppStone = 1,
    Empty = 2,
}

fn line_memo_idx(line: &[CFlag; 11]) -> usize {
    let mut code = 0usize;
    for &f in line {
        code = code * 3 + (f as usize);
    }
    code
}

fn count_line_dp(line: &[CFlag; 11]) -> (i32, i32, usize, usize) {
    let mid = 5usize;
    let mut real_len = 1i32;
    let mut full_len = 1i32;
    let mut real_inc = 1i32;
    let mut start = mid;
    let mut end = mid;

    for i in (0..mid).rev() {
        match line[i] {
            CFlag::SelfStone => real_len += real_inc,
            CFlag::OppStone => break,
            CFlag::Empty => real_inc = 0,
        }
        full_len += 1;
        start = i;
    }

    real_inc = 1;
    for i in (mid + 1)..11 {
        match line[i] {
            CFlag::SelfStone => real_len += real_inc,
            CFlag::OppStone => break,
            CFlag::Empty => real_inc = 0,
        }
        full_len += 1;
        end = i;
    }

    (real_len, full_len, start, end)
}

fn shift_line_dp(line: &[CFlag; 11], center: usize) -> [CFlag; 11] {
    let mut out = [CFlag::OppStone; 11];
    for j in 0..11 {
        let idx = (j as isize) + (center as isize) - 5;
        if idx >= 0 && idx < 11 {
            out[j] = line[idx as usize];
        }
    }
    out
}

fn compute_pattern_dp(
    memo: &mut [u8],
    line: &[CFlag; 11],
    check_overline: bool,
    renju_black: bool,
) -> u8 {
    let idx = line_memo_idx(line);
    if memo[idx] != 0xff {
        return memo[idx];
    }

    let (real_len, full_len, start, end) = count_line_dp(line);
    let mut p = PAT_DEAD;

    if check_overline && real_len >= 6 {
        p = PAT_OL;
    } else if real_len >= 5 {
        p = PAT_F5;
    } else if full_len < 5 {
        p = PAT_DEAD;
    } else {
        let mut pat_cnt = [0i32; PATTERN_NB];
        let mut f5_idx = [0usize; 2];

        for i in start..=end {
            if line[i] == CFlag::Empty {
                let mut sl = shift_line_dp(line, i);
                sl[5] = CFlag::SelfStone;
                let slp = compute_pattern_dp(memo, &sl, check_overline, renju_black);
                if slp == PAT_F5 && (pat_cnt[PAT_F5 as usize] as usize) < 2 {
                    f5_idx[pat_cnt[PAT_F5 as usize] as usize] = i;
                }
                pat_cnt[slp as usize] += 1;
            }
        }

        if pat_cnt[PAT_F5 as usize] >= 2 {
            p = PAT_F4;
            if renju_black && f5_idx[1] - f5_idx[0] < 5 {
                // Renju rule: two five-completing spots within distance < 5 on one line
                // is an in-line double-four (forbidden).
                p = PAT_OL;
            }
        } else if pat_cnt[PAT_F5 as usize] == 1 {
            let mut blocked = *line;
            blocked[f5_idx[0]] = CFlag::OppStone;
            p = if compute_pattern_dp(memo, &blocked, check_overline, renju_black) >= PAT_B3 {
                PAT_B4S
            } else {
                PAT_B4
            };
        } else if pat_cnt[PAT_F4 as usize] >= 2 {
            p = PAT_F3S;
        } else if pat_cnt[PAT_F4 as usize] > 0 {
            p = PAT_F3;
        } else if pat_cnt[PAT_B4S as usize] > 0 {
            p = PAT_B3S;
        } else if pat_cnt[PAT_B4 as usize] > 0 {
            p = PAT_B3;
        } else if pat_cnt[PAT_F3S as usize] + pat_cnt[PAT_F3 as usize] >= 4 {
            p = PAT_F2B;
        } else if pat_cnt[PAT_F3S as usize] + pat_cnt[PAT_F3 as usize] >= 3 {
            p = PAT_F2A;
        } else if pat_cnt[PAT_F3S as usize] + pat_cnt[PAT_F3 as usize] > 0 {
            p = PAT_F2;
        } else if pat_cnt[PAT_B3 as usize] + pat_cnt[PAT_B3S as usize] > 0 {
            p = PAT_B2;
        } else if pat_cnt[PAT_F2 as usize]
            + pat_cnt[PAT_F2A as usize]
            + pat_cnt[PAT_F2B as usize]
            > 0
        {
            p = PAT_F1;
        } else if pat_cnt[PAT_B2 as usize] > 0 {
            p = PAT_B1;
        }
    }

    memo[idx] = p;
    p
}

fn dense_half_code_s(half: u32, near_at_low_bits: bool) -> i32 {
    let mut code = 0i32;
    let mut pow3 = 1i32;
    let mut wall_seen = false;
    for i in 0..5 {
        let shift = if near_at_low_bits { 2 * i } else { 2 * (4 - i) };
        let cell = (half >> shift) & 0b11;
        if cell == 0b00 {
            wall_seen = true;
            continue;
        }
        if wall_seen {
            return -1;
        }
        let digit = match cell {
            0b11 => 0, // empty
            0b10 => 1, // black
            0b01 => 2, // white
            _ => unreachable!(),
        };
        code += digit * pow3;
        pow3 *= 3;
    }
    (pow3 - 1) / 2 + code
}

fn raw_half_from_dense_s(mut code: usize, near_at_low_bits: bool) -> u32 {
    let mut v = 0usize;
    let mut block_size = 1usize;
    while code >= block_size {
        code -= block_size;
        block_size *= 3;
        v += 1;
    }
    const CELL_BITS: [u32; 3] = [0b11, 0b10, 0b01]; // empty, black, white
    let mut half = 0u32;
    for k in 0..v {
        let digit = code % 3;
        code /= 3;
        let shift = if near_at_low_bits { 2 * k } else { 2 * (4 - k) };
        half |= CELL_BITS[digit] << shift;
    }
    half
}

fn line_from_fused_key(key: u32, is_black: bool) -> [CFlag; 11] {
    let mut line = [CFlag::Empty; 11];
    for i in 0..11 {
        if i == 5 {
            line[i] = CFlag::SelfStone;
            continue;
        }
        let bit_idx = if i < 5 { i } else { i - 1 };
        let cell = (key >> (2 * bit_idx)) & 0b11;
        line[i] = match cell {
            0b11 => CFlag::Empty,
            0b10 => {
                if is_black {
                    CFlag::SelfStone
                } else {
                    CFlag::OppStone
                }
            }
            0b01 => {
                if is_black {
                    CFlag::OppStone
                } else {
                    CFlag::SelfStone
                }
            }
            0b00 => CFlag::OppStone,
            _ => unreachable!(),
        };
    }
    line
}

fn fill_pattern2x_lut(rule: u8) -> Vec<u8> {
    let pow3_11 = 177_147usize; // 3^11
    let mut memo_black = vec![0xffu8; pow3_11];
    let mut memo_white = vec![0xffu8; pow3_11];
    let check_ol_black = rule == RULE_STANDARD || rule == RULE_RENJU;
    let check_ol_white = rule == RULE_STANDARD;
    let renju_black = rule == RULE_RENJU;

    let mut table = vec![0u8; DENSE_KEY_S];
    for lo in 0..DENSE_HALF_S {
        let lo_half = raw_half_from_dense_s(lo, false);
        for hi in 0..DENSE_HALF_S {
            let hi_half = raw_half_from_dense_s(hi, true);
            let key = lo_half | (hi_half << 10);
            let line_b = line_from_fused_key(key, true);
            let line_w = line_from_fused_key(key, false);
            let pat_b = compute_pattern_dp(&mut memo_black, &line_b, check_ol_black, renju_black);
            let pat_w = compute_pattern_dp(&mut memo_white, &line_w, check_ol_white, false);
            table[lo * DENSE_HALF_S + hi] = pat_b | (pat_w << 4);
        }
    }
    table
}

fn eval_pattern4(p1: u8, p2: u8, p3: u8, p4: u8, forbid: bool) -> u8 {
    let mut n = [0i32; PATTERN_NB];
    n[p1 as usize] += 1;
    n[p2 as usize] += 1;
    n[p3 as usize] += 1;
    n[p4 as usize] += 1;

    n[PAT_B4 as usize] += n[PAT_B4S as usize];
    n[PAT_B3 as usize] += n[PAT_B3S as usize];

    if n[PAT_F5 as usize] >= 1 {
        return P4_A_FIVE;
    }

    if forbid {
        if n[PAT_OL as usize] >= 1 {
            return P4_FORBID;
        }
        if n[PAT_F4 as usize] + n[PAT_B4 as usize] >= 2 {
            return P4_FORBID;
        }
        if n[PAT_F3 as usize] + n[PAT_F3S as usize] >= 2 {
            return P4_FORBID;
        }
    }

    if n[PAT_B4 as usize] >= 2 || n[PAT_F4 as usize] >= 1 {
        return P4_B_FLEX4;
    }
    if n[PAT_B4 as usize] >= 1 {
        if n[PAT_F3 as usize] >= 1 || n[PAT_F3S as usize] >= 1 {
            return P4_C_BLOCK4_FLEX3;
        }
        if n[PAT_B3 as usize] >= 1
            || n[PAT_F2 as usize] + n[PAT_F2A as usize] + n[PAT_F2B as usize] >= 1
        {
            return P4_D_BLOCK4_PLUS;
        }
        return P4_E_BLOCK4;
    }
    if n[PAT_F3 as usize] >= 1 || n[PAT_F3S as usize] >= 1 {
        if n[PAT_F3 as usize] + n[PAT_F3S as usize] >= 2 {
            return P4_F_FLEX3_2X;
        }
        if n[PAT_B3 as usize] >= 1
            || n[PAT_F2 as usize] + n[PAT_F2A as usize] + n[PAT_F2B as usize] >= 1
        {
            return P4_G_FLEX3_PLUS;
        }
        return P4_H_FLEX3;
    }
    if n[PAT_B3 as usize] >= 1 {
        if n[PAT_B3 as usize] >= 2
            || n[PAT_F2 as usize] + n[PAT_F2A as usize] + n[PAT_F2B as usize] >= 1
        {
            return P4_I_BLOCK3_PLUS;
        }
        return P4_K_BLOCK3;
    }
    if n[PAT_F2 as usize] + n[PAT_F2A as usize] + n[PAT_F2B as usize] >= 2 {
        return P4_J_FLEX2_2X;
    }
    if n[PAT_F2 as usize] + n[PAT_F2A as usize] + n[PAT_F2B as usize] >= 1 {
        return P4_L_FLEX2;
    }
    P4_NONE
}

fn fill_pcode_lut(forbid: bool) -> Vec<u8> {
    let mut table = vec![0u8; PATTERN_NB * PATTERN_NB * PATTERN_NB * PATTERN_NB];
    for p1 in 0..PATTERN_NB {
        for p2 in 0..PATTERN_NB {
            for p3 in 0..PATTERN_NB {
                for p4 in 0..PATTERN_NB {
                    let idx = ((p1 * PATTERN_NB + p2) * PATTERN_NB + p3) * PATTERN_NB + p4;
                    table[idx] = eval_pattern4(p1 as u8, p2 as u8, p3 as u8, p4 as u8, forbid);
                }
            }
        }
    }
    table
}

fn build_tables() -> PatternTables {
    let mut cell_lines = [[CellLineCoord { line_id: 0, padded_pos: 0 }; 4]; N_CELLS];
    let mut initial_lines = [0u64; NUM_LINES];

    for sq in 0..N_CELLS {
        let r = sq / COLS;
        let c = sq % COLS;

        // dir 0: horizontal r
        let l0 = r;
        let p0 = BOARD_BOUNDARY + c;
        cell_lines[sq][0] = CellLineCoord {
            line_id: l0 as u8,
            padded_pos: p0 as u8,
        };
        initial_lines[l0] |= 0b11u64 << (2 * p0);

        // dir 1: vertical c
        let l1 = 15 + c;
        let p1 = BOARD_BOUNDARY + r;
        cell_lines[sq][1] = CellLineCoord {
            line_id: l1 as u8,
            padded_pos: p1 as u8,
        };
        initial_lines[l1] |= 0b11u64 << (2 * p1);

        // dir 2: main diagonal (dr=1, dc=1), d = c - r + 14 in 0..29
        let d2 = (c as isize - r as isize + 14) as usize;
        let l2 = 30 + d2;
        let p2 = BOARD_BOUNDARY + r.min(c);
        cell_lines[sq][2] = CellLineCoord {
            line_id: l2 as u8,
            padded_pos: p2 as u8,
        };
        initial_lines[l2] |= 0b11u64 << (2 * p2);

        // dir 3: anti diagonal (dr=1, dc=-1), d = r + c in 0..29
        let d3 = r + c;
        let l3 = 59 + d3;
        let r_start = d3.saturating_sub(14);
        let p3 = BOARD_BOUNDARY + (r - r_start);
        cell_lines[sq][3] = CellLineCoord {
            line_id: l3 as u8,
            padded_pos: p3 as u8,
        };
        initial_lines[l3] |= 0b11u64 << (2 * p3);
    }

    let mut half_code_lo_s = vec![0u32; 1024];
    let mut half_code_hi_s = vec![0u16; 1024];
    for h in 0..1024u32 {
        let c_lo = dense_half_code_s(h, false);
        let c_hi = dense_half_code_s(h, true);
        half_code_lo_s[h as usize] = if c_lo < 0 { 0 } else { (c_lo as u32) * (DENSE_HALF_S as u32) };
        half_code_hi_s[h as usize] = if c_hi < 0 { 0 } else { c_hi as u16 };
    }

    PatternTables {
        cell_lines,
        initial_lines,
        half_code_lo_s,
        half_code_hi_s,
        pat2x_freestyle: fill_pattern2x_lut(RULE_FREESTYLE),
        pat2x_standard: fill_pattern2x_lut(RULE_STANDARD),
        pat2x_renju: fill_pattern2x_lut(RULE_RENJU),
        pcode_normal: fill_pcode_lut(false),
        pcode_renju_black: fill_pcode_lut(true),
    }
}

#[inline]
fn tables() -> &'static PatternTables {
    TABLES.get_or_init(build_tables)
}

#[derive(Clone, Debug)]
pub struct Gomoku15State {
    pub rule: u8,
    /// Board stones stored as objective 0 = Empty, 1 = Black, 2 = White.
    pub stones: [u8; N_CELLS],
    /// Current side to move in {1 = Black, 2 = White}.
    pub to_move: u8,
    pub ply: u16,
    /// Terminal outcome from current player-to-move perspective, if finished.
    pub winner_curr: Option<f32>,
    /// 4-direction 2-bit-per-cell padded line keys matching Rapfi bitKey format.
    bit_keys: [u64; NUM_LINES],
}

impl Gomoku15State {
    pub fn initial() -> Self {
        Self::initial_with_rule(RULE_FREESTYLE)
    }

    pub fn initial_with_rule(rule: u8) -> Self {
        let t = tables();
        Self {
            rule: if rule <= RULE_RENJU { rule } else { RULE_FREESTYLE },
            stones: [PLAYER_NONE; N_CELLS],
            to_move: PLAYER_BLACK,
            ply: 0,
            winner_curr: None,
            bit_keys: t.initial_lines,
        }
    }

    /// Reconstruct a Freestyle state from canonical {0=empty, 1=curr, 2=opp} token vector.
    pub fn from_canonical(me_tokens_and_opp: &[u8]) -> Self {
        let mut s = Self::initial_with_rule(RULE_FREESTYLE);
        let mut ply = 0u16;
        for &v in me_tokens_and_opp.iter().take(N_CELLS) {
            if v != 0 {
                ply += 1;
            }
        }
        let curr_color = if ply % 2 == 0 { PLAYER_BLACK } else { PLAYER_WHITE };
        let opp_color = 3 - curr_color;
        for (i, &v) in me_tokens_and_opp.iter().take(N_CELLS).enumerate() {
            let color = match v {
                1 => curr_color,
                2 => opp_color,
                _ => PLAYER_NONE,
            };
            if color != PLAYER_NONE {
                s.xor_stone(i, color);
                s.stones[i] = color;
            }
        }
        s.to_move = curr_color;
        s.ply = ply;
        if s.check_any_five(opp_color) {
            s.winner_curr = Some(-1.0);
        } else if s.check_any_five(curr_color) {
            s.winner_curr = Some(1.0);
        } else if s.ply as usize >= N_CELLS {
            s.winner_curr = Some(0.0);
        }
        s
    }

    pub fn from_moves(rule: u8, moves: &[usize]) -> Result<Self, String> {
        let mut s = Self::initial_with_rule(rule);
        for &mv in moves {
            if mv >= N_CELLS || s.stones[mv] != PLAYER_NONE {
                return Err(format!("Illegal gomoku move index {mv}"));
            }
            if s.winner_curr.is_some() {
                return Err(format!("Move {mv} played after game terminated"));
            }
            s.step_in_place(mv);
        }
        Ok(s)
    }

    /// Compact 72-byte lossless state encoding (`b"GM15"` + metadata + 2x225-bit planes).
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = vec![0u8; 72];
        out[0..4].copy_from_slice(b"GM15");
        out[4] = self.rule;
        out[5] = self.to_move;
        out[6] = match self.winner_curr {
            None => 0,
            Some(v) if v > 0.5 => 1,
            Some(v) if v < -0.5 => 2,
            Some(_) => 3,
        };
        out[7] = self.ply.min(255) as u8;

        let mut black_bb = [0u64; 4];
        let mut white_bb = [0u64; 4];
        for (sq, &col) in self.stones.iter().enumerate() {
            let w = sq >> 6;
            let b = sq & 63;
            if col == PLAYER_BLACK {
                black_bb[w] |= 1u64 << b;
            } else if col == PLAYER_WHITE {
                white_bb[w] |= 1u64 << b;
            }
        }
        for i in 0..4 {
            out[8 + i * 8..16 + i * 8].copy_from_slice(&black_bb[i].to_le_bytes());
            out[40 + i * 8..48 + i * 8].copy_from_slice(&white_bb[i].to_le_bytes());
        }
        out
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() != 72 || &data[0..4] != b"GM15" {
            return Err(format!("Invalid Gomoku15State bytes length {}", data.len()));
        }
        let rule = data[4];
        let to_move = data[5];
        let winner_curr = match data[6] {
            0 => None,
            1 => Some(1.0),
            2 => Some(-1.0),
            3 => Some(0.0),
            x => return Err(format!("Invalid winner code {x}")),
        };
        if rule > RULE_RENJU || (to_move != PLAYER_BLACK && to_move != PLAYER_WHITE) {
            return Err("Invalid Gomoku15State rule or to_move".to_string());
        }
        let mut s = Self::initial_with_rule(rule);
        s.to_move = to_move;
        s.winner_curr = winner_curr;
        s.ply = data[7] as u16;
        let mut black_bb = [0u64; 4];
        let mut white_bb = [0u64; 4];
        let mut b_cnt = 0usize;
        let mut w_cnt = 0usize;
        for i in 0..4 {
            black_bb[i] = u64::from_le_bytes(data[8 + i * 8..16 + i * 8].try_into().unwrap());
            white_bb[i] = u64::from_le_bytes(data[40 + i * 8..48 + i * 8].try_into().unwrap());
            if (black_bb[i] & white_bb[i]) != 0 {
                return Err("Overlapping Black and White bitplanes in Gomoku15State".to_string());
            }
            b_cnt += black_bb[i].count_ones() as usize;
            w_cnt += white_bb[i].count_ones() as usize;
        }
        if (black_bb[3] >> 33) != 0 || (white_bb[3] >> 33) != 0 {
            return Err("Out-of-range bits above 225 in Gomoku15State bitplanes".to_string());
        }
        if b_cnt + w_cnt != s.ply as usize {
            return Err(format!(
                "Inconsistent Gomoku15State stone count ({}) vs ply ({})",
                b_cnt + w_cnt,
                s.ply
            ));
        }
        if (s.to_move == PLAYER_BLACK && b_cnt != w_cnt)
            || (s.to_move == PLAYER_WHITE && b_cnt != w_cnt + 1)
        {
            return Err(format!(
                "Inconsistent Gomoku15State stone parity (B={b_cnt}, W={w_cnt}, to_move={})",
                s.to_move
            ));
        }
        if s.winner_curr.is_none() && (s.ply as usize) >= N_CELLS {
            return Err("Non-terminal Gomoku15State cannot have ply >= 225".to_string());
        }
        for sq in 0..N_CELLS {
            let w = sq >> 6;
            let b = sq & 63;
            let is_b = ((black_bb[w] >> b) & 1) != 0;
            let is_w = ((white_bb[w] >> b) & 1) != 0;
            if is_b {
                s.stones[sq] = PLAYER_BLACK;
                s.xor_stone(sq, PLAYER_BLACK);
            } else if is_w {
                s.stones[sq] = PLAYER_WHITE;
                s.xor_stone(sq, PLAYER_WHITE);
            }
        }
        Ok(s)
    }

    #[inline(always)]
    fn xor_stone(&mut self, sq: usize, color: u8) {
        let t = tables();
        let xor_bits = color as u64; // BLACK=1 -> 0b01, WHITE=2 -> 0b10
        let cl = &t.cell_lines[sq];
        for d in 0..4 {
            let lid = cl[d].line_id as usize;
            let p = cl[d].padded_pos as usize;
            self.bit_keys[lid] ^= xor_bits << (2 * p);
        }
    }

    #[inline(always)]
    fn pat2x_at(&self, sq: usize, dir: usize, lut: &[u8]) -> u8 {
        let t = tables();
        let cl = t.cell_lines[sq][dir];
        let w = self.bit_keys[cl.line_id as usize] >> (2 * (cl.padded_pos as usize - BOARD_BOUNDARY));
        let lo = (w & 0x3ff) as usize;
        let hi = ((w >> 12) & 0x3ff) as usize;
        let idx = t.half_code_lo_s[lo] as usize + t.half_code_hi_s[hi] as usize;
        lut[idx]
    }

    #[inline(always)]
    fn line_pat_for(&self, sq: usize, dir: usize, side: u8, lut: &[u8]) -> u8 {
        let p2x = self.pat2x_at(sq, dir, lut);
        if side == PLAYER_BLACK {
            p2x & 0x0f
        } else {
            p2x >> 4
        }
    }

    #[inline(always)]
    fn cell_patterns_renju_black(&self, sq: usize) -> ([u8; 4], u8) {
        let t = tables();
        let lut = &t.pat2x_renju;
        let p0 = self.line_pat_for(sq, 0, PLAYER_BLACK, lut);
        let p1 = self.line_pat_for(sq, 1, PLAYER_BLACK, lut);
        let p2 = self.line_pat_for(sq, 2, PLAYER_BLACK, lut);
        let p3 = self.line_pat_for(sq, 3, PLAYER_BLACK, lut);
        let idx = (((p0 as usize * PATTERN_NB + p1 as usize) * PATTERN_NB + p2 as usize)
            * PATTERN_NB)
            + p3 as usize;
        ([p0, p1, p2, p3], t.pcode_renju_black[idx])
    }

    #[inline(always)]
    fn cell_pattern4_renju_black(&self, sq: usize) -> u8 {
        self.cell_patterns_renju_black(sq).1
    }

    /// Exact recursive Renju forbidden point detector matching Rapfi `Board::checkForbiddenPoint`.
    pub fn check_forbidden_point(&mut self, sq: usize) -> bool {
        if self.stones[sq] != PLAYER_NONE {
            return false;
        }
        let (pats, p4) = self.cell_patterns_renju_black(sq);
        if p4 != P4_FORBID {
            return false;
        }

        let mut win_by_four = 0;
        for dir in 0..4 {
            let p = pats[dir];
            if p == PAT_OL {
                return true;
            }
            if p == PAT_B4 || p == PAT_B4S || p == PAT_F4 {
                win_by_four += 1;
                if win_by_four >= 2 {
                    return true;
                }
            }
        }

        let t = tables();
        let lut = &t.pat2x_renju;

        // Place Black temporarily in-place to verify which F3/F3S threats promote to genuine F4/F5.
        self.stones[sq] = PLAYER_BLACK;
        self.xor_stone(sq, PLAYER_BLACK);

        let r0 = (sq / COLS) as isize;
        let c0 = (sq % COLS) as isize;
        let mut win_by_three = 0;

        for dir in 0..4 {
            let p = pats[dir];
            if p != PAT_F3 && p != PAT_F3S {
                continue;
            }
            let (dr, dc) = DIRS_RC[dir];
            let mut found_dir_win = false;
            for sign in [-1isize, 1isize] {
                if found_dir_win {
                    break;
                }
                let mut r = r0;
                let mut c = c0;
                for _ in 0..4 {
                    r += sign * dr;
                    c += sign * dc;
                    if r < 0 || r >= ROWS as isize || c < 0 || c >= COLS as isize {
                        break;
                    }
                    let posi = (r as usize) * COLS + (c as usize);
                    let piece = self.stones[posi];
                    if piece == PLAYER_NONE {
                        let pat_dir = self.line_pat_for(posi, dir, PLAYER_BLACK, lut);
                        let p4_posi = self.cell_pattern4_renju_black(posi);
                        if p4_posi == P4_B_FLEX4
                            || pat_dir == PAT_F5
                            || (p4_posi == P4_FORBID
                                && pat_dir == PAT_F4
                                && !self.check_forbidden_point(posi))
                        {
                            win_by_three += 1;
                            found_dir_win = true;
                        }
                        break;
                    } else if piece != PLAYER_BLACK {
                        break;
                    }
                }
            }
            if win_by_three >= 2 {
                break;
            }
        }

        self.xor_stone(sq, PLAYER_BLACK);
        self.stones[sq] = PLAYER_NONE;
        win_by_three >= 2
    }

    pub fn forbidden_mask(&self) -> [u8; N_CELLS] {
        let mut out = [0u8; N_CELLS];
        if self.rule != RULE_RENJU || self.to_move != PLAYER_BLACK || self.winner_curr.is_some() {
            return out;
        }
        let mut probe = self.clone();
        for sq in 0..N_CELLS {
            if probe.stones[sq] == PLAYER_NONE && probe.check_forbidden_point(sq) {
                out[sq] = 1;
            }
        }
        out
    }

    #[inline]
    fn has_any_non_forbidden_black_move_mut(&mut self) -> bool {
        for sq in 0..N_CELLS {
            if self.stones[sq] == PLAYER_NONE && !self.check_forbidden_point(sq) {
                return true;
            }
        }
        false
    }

    fn has_any_non_forbidden_black_move(&self) -> bool {
        let mut probe = self.clone();
        probe.has_any_non_forbidden_black_move_mut()
    }

    /// Exact win check at candidate square `sq` if `player` places there.
    #[inline]
    pub fn is_win_at(&self, sq: usize, player: u8) -> bool {
        let t = tables();
        let lut = match self.rule {
            RULE_FREESTYLE => &t.pat2x_freestyle,
            RULE_STANDARD => &t.pat2x_standard,
            RULE_RENJU => &t.pat2x_renju,
            _ => &t.pat2x_freestyle,
        };
        for dir in 0..4 {
            if self.line_pat_for(sq, dir, player, lut) == PAT_F5 {
                return true;
            }
        }
        false
    }

    /// Exact 1-ply win check using a caller-owned scratch clone:
    /// covers normal 5-in-a-row / F5 and Renju White leaving Black with zero non-forbidden moves.
    #[inline]
    pub fn is_immediate_win_with_probe(&self, sq: usize, probe: &mut Self) -> bool {
        if self.winner_curr.is_some() || sq >= N_CELLS || self.stones[sq] != PLAYER_NONE {
            return false;
        }
        let player = self.to_move;
        if self.is_win_at(sq, player) {
            return true;
        }
        if self.rule == RULE_RENJU
            && player == PLAYER_WHITE
            && (self.ply as usize + 1) < N_CELLS
        {
            probe.stones[sq] = PLAYER_WHITE;
            probe.xor_stone(sq, PLAYER_WHITE);
            let trapped = !probe.has_any_non_forbidden_black_move_mut();
            probe.xor_stone(sq, PLAYER_WHITE);
            probe.stones[sq] = PLAYER_NONE;
            if trapped {
                return true;
            }
        }
        false
    }

    /// Returns an immediate 1-ply legal winning move for the side to move, if any exists.
    /// In Renju-Black, exact F5 always takes precedence over forbidden shapes (`A_FIVE` breaks forbid).
    #[inline]
    pub fn immediate_winning_action(&self) -> Option<usize> {
        if self.winner_curr.is_some() {
            return None;
        }
        let mut probe = self.clone();
        for sq in 0..N_CELLS {
            if self.is_immediate_win_with_probe(sq, &mut probe) {
                return Some(sq);
            }
        }
        None
    }

    fn check_any_five(&self, player: u8) -> bool {
        for sq in 0..N_CELLS {
            if self.stones[sq] != player {
                continue;
            }
            let r = (sq / COLS) as isize;
            let c = (sq % COLS) as isize;
            for &(dr, dc) in &DIRS_RC {
                let pr = r - dr;
                let pc = c - dc;
                if pr >= 0
                    && pr < ROWS as isize
                    && pc >= 0
                    && pc < COLS as isize
                    && self.stones[(pr as usize) * COLS + (pc as usize)] == player
                {
                    continue;
                }
                let mut len = 1usize;
                let mut nr = r + dr;
                let mut nc = c + dc;
                while nr >= 0
                    && nr < ROWS as isize
                    && nc >= 0
                    && nc < COLS as isize
                    && self.stones[(nr as usize) * COLS + (nc as usize)] == player
                {
                    len += 1;
                    nr += dr;
                    nc += dc;
                }
                match self.rule {
                    RULE_FREESTYLE => {
                        if len >= 5 {
                            return true;
                        }
                    }
                    RULE_STANDARD => {
                        if len == 5 {
                            return true;
                        }
                    }
                    RULE_RENJU => {
                        if (player == PLAYER_WHITE && len >= 5)
                            || (player == PLAYER_BLACK && len == 5)
                        {
                            return true;
                        }
                    }
                    _ => {
                        if len >= 5 {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    pub fn legal_mask_into(&self, out_mask: &mut [u8]) -> usize {
        debug_assert_eq!(out_mask.len(), N_ACTIONS);
        if self.winner_curr.is_some() {
            out_mask.fill(0);
            return 0;
        }
        let mut cnt = 0usize;
        if self.rule == RULE_RENJU && self.to_move == PLAYER_BLACK {
            let mut probe = self.clone();
            for sq in 0..N_CELLS {
                let legal =
                    if probe.stones[sq] == PLAYER_NONE && !probe.check_forbidden_point(sq) {
                        1u8
                    } else {
                        0u8
                    };
                out_mask[sq] = legal;
                cnt += legal as usize;
            }
        } else {
            for sq in 0..N_CELLS {
                let legal = if self.stones[sq] == PLAYER_NONE { 1u8 } else { 0u8 };
                out_mask[sq] = legal;
                cnt += legal as usize;
            }
        }
        cnt
    }

    /// Universal 1-ply terminal-rule admissibility mask D(s) for M=1 fast moves and e1 evaluation.
    /// Because `legal_mask` already excludes Renju Black forbidden moves, no legal action is an
    /// immediate 1-ply loss (L = empty); `is_immediate_win_with_probe` matches exact 1-ply wins.
    pub fn admissible_fast_mask_into(&self, legal_mask: &[u8], out_mask: &mut [u8]) -> usize {
        debug_assert_eq!(legal_mask.len(), N_ACTIONS);
        debug_assert_eq!(out_mask.len(), N_ACTIONS);
        let legal_cnt = legal_mask.iter().filter(|&&m| m != 0).count();
        if legal_cnt <= 1 {
            out_mask.copy_from_slice(legal_mask);
            return legal_cnt;
        }
        out_mask.fill(0);
        let mut probe = self.clone();
        let mut win_cnt = 0usize;
        for (a, &m) in legal_mask.iter().enumerate() {
            if m != 0 && self.is_immediate_win_with_probe(a, &mut probe) {
                out_mask[a] = 1;
                win_cnt += 1;
            }
        }
        if win_cnt > 0 {
            win_cnt
        } else {
            out_mask.copy_from_slice(legal_mask);
            legal_cnt
        }
    }

    pub fn legal_actions(&self) -> Vec<usize> {
        let mut msk = [0u8; N_ACTIONS];
        let _ = self.legal_mask_into(&mut msk);
        msk.iter()
            .enumerate()
            .filter_map(|(i, &v)| if v != 0 { Some(i) } else { None })
            .collect()
    }

    #[inline]
    pub fn can_step(&self, action: usize) -> bool {
        self.winner_curr.is_none() && action < N_CELLS && self.stones[action] == PLAYER_NONE
    }

    pub fn step_in_place(&mut self, action: usize) {
        assert!(
            self.can_step(action),
            "Illegal Gomoku15 step_in_place action={action} winner={:?}",
            self.winner_curr
        );
        let player = self.to_move;
        let won = self.is_win_at(action, player);
        let foul = !won
            && self.rule == RULE_RENJU
            && player == PLAYER_BLACK
            && self.check_forbidden_point(action);

        self.stones[action] = player;
        self.xor_stone(action, player);
        self.ply += 1;
        self.to_move = if player == PLAYER_BLACK {
            PLAYER_WHITE
        } else {
            PLAYER_BLACK
        };

        if won {
            self.winner_curr = Some(-1.0);
        } else if foul {
            self.winner_curr = Some(1.0);
        } else if self.ply as usize >= N_CELLS {
            self.winner_curr = Some(0.0);
        } else if self.rule == RULE_RENJU
            && self.to_move == PLAYER_BLACK
            && !self.has_any_non_forbidden_black_move()
        {
            self.winner_curr = Some(-1.0);
        } else {
            self.winner_curr = None;
        }
    }

    pub fn step_clone(&self, action: usize) -> Self {
        let mut nxt = self.clone();
        nxt.step_in_place(action);
        nxt
    }

    pub fn reset_in_place(&mut self) {
        let rule = self.rule;
        *self = Self::initial_with_rule(rule);
    }

    #[inline]
    pub fn terminal_value(&self) -> Option<f32> {
        self.winner_curr
    }

    #[inline]
    pub fn rule_mode(&self) -> u8 {
        match (self.rule, self.to_move) {
            (RULE_FREESTYLE, _) => 0,
            (RULE_STANDARD, _) => 1,
            (RULE_RENJU, PLAYER_BLACK) => 2,
            (RULE_RENJU, _) => 3,
            _ => 0,
        }
    }

    pub fn encode_tokens_into(&self, out: &mut [u8]) {
        debug_assert_eq!(out.len(), N_CELLS);
        let me = self.to_move;
        let offset = 3 * self.rule_mode();
        for (i, &s) in self.stones.iter().enumerate() {
            let base = if s == 0 { 0u8 } else if s == me { 1u8 } else { 2u8 };
            out[i] = base + offset;
        }
    }

    /// Canonical 3-class stone tokens {0, 1, 2} for `field_head` (NO rule_mode offset).
    pub fn encode_terminal_field_pair(&self, out_even: &mut [u8], out_odd: &mut [u8]) {
        debug_assert_eq!(out_even.len(), N_CELLS);
        debug_assert_eq!(out_odd.len(), N_CELLS);
        let me = self.to_move;
        for (i, &s) in self.stones.iter().enumerate() {
            if s == 0 {
                out_even[i] = 0;
                out_odd[i] = 0;
            } else if s == me {
                out_even[i] = 1;
                out_odd[i] = 2;
            } else {
                out_even[i] = 2;
                out_odd[i] = 1;
            }
        }
    }

    #[inline]
    pub fn d4_transform_sq(sq: usize, g: usize) -> usize {
        let r = sq / COLS;
        let c = sq % COLS;
        let (nr, nc) = match g & 7 {
            0 => (r, c),
            1 => (c, ROWS - 1 - r),
            2 => (ROWS - 1 - r, COLS - 1 - c),
            3 => (COLS - 1 - c, r),
            4 => (r, COLS - 1 - c),
            5 => (ROWS - 1 - r, c),
            6 => (c, r),
            7 => (COLS - 1 - c, ROWS - 1 - r),
            _ => unreachable!(),
        };
        nr * COLS + nc
    }

    #[inline]
    pub fn is_board_symmetry(&self, g: usize) -> bool {
        if g == 0 {
            return true;
        }
        for sq in 0..N_CELLS {
            let s = self.stones[sq];
            if s != PLAYER_NONE && self.stones[Self::d4_transform_sq(sq, g)] != s {
                return false;
            }
        }
        true
    }

    /// Return unique representative actions from `candidates` modulo board D4 automorphisms,
    /// matching Rapfi `Opening::filterSymmetryMoves`.
    pub fn filter_symmetry_moves(&self, candidates: &[usize]) -> Vec<usize> {
        let mut sym_gs = [0usize; 8];
        let mut n_syms = 0usize;
        for g in 0..8 {
            if self.is_board_symmetry(g) {
                sym_gs[n_syms] = g;
                n_syms += 1;
            }
        }
        let mut seen = [false; N_CELLS];
        let mut out = Vec::with_capacity(candidates.len());
        for &act in candidates {
            if act >= N_CELLS || self.stones[act] != PLAYER_NONE {
                continue;
            }
            let mut min_sq = act;
            for i in 0..n_syms {
                let tsq = Self::d4_transform_sq(act, sym_gs[i]);
                if tsq < min_sq {
                    min_sq = tsq;
                }
            }
            if !seen[min_sq] {
                seen[min_sq] = true;
                out.push(act);
            }
        }
        out
    }

    pub fn bench_random_playouts(rule: u8, n_games: usize, seed: u64) -> (usize, usize) {
        let mut rng = seed ^ 0x9e37_79b9_7f4a_7c15u64;
        let mut total_moves = 0usize;
        let mut acts_buf = [0u8; N_ACTIONS];
        for _ in 0..n_games {
            let mut st = Self::initial_with_rule(rule);
            while st.terminal_value().is_none() {
                let cnt = st.legal_mask_into(&mut acts_buf);
                if cnt == 0 {
                    break;
                }
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let pick_k = (rng as usize) % cnt;
                let mut seen = 0usize;
                let mut chosen = 0usize;
                for (sq, &v) in acts_buf.iter().enumerate() {
                    if v != 0 {
                        if seen == pick_k {
                            chosen = sq;
                            break;
                        }
                        seen += 1;
                    }
                }
                st.step_in_place(chosen);
                total_moves += 1;
            }
        }
        (n_games, total_moves)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_standard_overline_does_not_win() {
        let mut st = Gomoku15State::initial_with_rule(RULE_STANDARD);
        let b_moves = [7 * 15 + 3, 7 * 15 + 4, 7 * 15 + 6, 7 * 15 + 7, 7 * 15 + 8];
        let w_moves = [0, 1, 15, 16, 30];
        for i in 0..5 {
            st.step_in_place(b_moves[i]);
            st.step_in_place(w_moves[i]);
        }
        assert!(!st.is_win_at(7 * 15 + 5, PLAYER_BLACK));
        st.step_in_place(7 * 15 + 5);
        assert_eq!(st.terminal_value(), None);

        let mut fs = Gomoku15State::initial_with_rule(RULE_FREESTYLE);
        for i in 0..5 {
            fs.step_in_place(b_moves[i]);
            fs.step_in_place(w_moves[i]);
        }
        assert!(fs.is_win_at(7 * 15 + 5, PLAYER_BLACK));
        fs.step_in_place(7 * 15 + 5);
        assert_eq!(fs.terminal_value(), Some(-1.0));
    }

    #[test]
    fn test_renju_basic_forbids_and_five_override() {
        // 3-3 cross forbid
        let b_33 = [7 * 15 + 6, 7 * 15 + 8, 6 * 15 + 7, 8 * 15 + 7];
        let w_33 = [0, 1, 2, 3];
        let mut st = Gomoku15State::initial_with_rule(RULE_RENJU);
        for i in 0..4 {
            st.step_in_place(b_33[i]);
            st.step_in_place(w_33[i]);
        }
        assert!(st.check_forbidden_point(7 * 15 + 7));
        assert_eq!(st.forbidden_mask()[7 * 15 + 7], 1);

        // In-line double-four: XXX _ * _ XXX (cols 3,4,5, 9,10,11; empty 6, 7=probe, 8)
        let mut st2 = Gomoku15State::initial_with_rule(RULE_RENJU);
        let b_44 = [
            7 * 15 + 3,
            7 * 15 + 4,
            7 * 15 + 5,
            7 * 15 + 9,
            7 * 15 + 10,
            7 * 15 + 11,
        ];
        let w_44 = [0, 1, 15, 16, 30, 31];
        for i in 0..6 {
            st2.step_in_place(b_44[i]);
            st2.step_in_place(w_44[i]);
        }
        assert!(st2.check_forbidden_point(7 * 15 + 7));

        // 5-in-a-row breaks double-three forbid
        let mut st3 = Gomoku15State::initial_with_rule(RULE_RENJU);
        let b_ovr = [
            7 * 15 + 5,
            7 * 15 + 6,
            7 * 15 + 8,
            7 * 15 + 9,
            6 * 15 + 7,
            8 * 15 + 7,
        ];
        let w_ovr = [0, 1, 15, 16, 30, 31];
        for i in 0..6 {
            st3.step_in_place(b_ovr[i]);
            st3.step_in_place(w_ovr[i]);
        }
        assert!(!st3.check_forbidden_point(7 * 15 + 7));
        assert_eq!(st3.immediate_winning_action(), Some(7 * 15 + 7));
    }

    #[test]
    fn test_symmetry_filter_and_roundtrip_bytes() {
        let empty = Gomoku15State::initial_with_rule(RULE_RENJU);
        let all: Vec<usize> = (0..N_CELLS).collect();
        assert_eq!(empty.filter_symmetry_moves(&all).len(), 36);
        let center = Gomoku15State::from_moves(RULE_RENJU, &[7 * 15 + 7]).unwrap();
        let legal = center.legal_actions();
        assert_eq!(center.filter_symmetry_moves(&legal).len(), 35);

        let b = center.to_bytes();
        let dec = Gomoku15State::from_bytes(&b).unwrap();
        assert_eq!(dec.rule, RULE_RENJU);
        assert_eq!(dec.to_move, PLAYER_WHITE);
        assert_eq!(dec.ply, 1);
        assert_eq!(dec.stones, center.stones);
    }

    #[test]
    fn test_p2_02_corrupt_bytes_rejected() {
        let base = Gomoku15State::initial_with_rule(RULE_RENJU).to_bytes();
        let mut bad_ply = base.clone();
        bad_ply[7] = 224;
        assert!(Gomoku15State::from_bytes(&bad_ply).is_err());

        let mut bad_overlap = base.clone();
        bad_overlap[7] = 2;
        bad_overlap[8] = 1;
        bad_overlap[40] = 1;
        assert!(Gomoku15State::from_bytes(&bad_overlap).is_err());

        let mut bad_oob = base;
        bad_oob[7] = 1;
        bad_oob[8 + 24] = 0;
        bad_oob[39] = 0x80; // bit 255 >= 225
        assert!(Gomoku15State::from_bytes(&bad_oob).is_err());
    }

    #[test]
    fn test_renju_white_traps_black_immediate_win() {
        let mut s = Gomoku15State::initial_with_rule(RULE_RENJU);
        let mut b_cnt = 0usize;
        let mut w_cnt = 0usize;
        for r in 0..ROWS {
            for c in 0..COLS {
                let sq = r * COLS + c;
                if sq == 109 || sq == 118 {
                    continue;
                }
                let col = if sq == 110 {
                    PLAYER_BLACK
                } else if sq == 145 || sq == 151 {
                    PLAYER_WHITE
                } else {
                    1 + ((r + c / 2) % 2) as u8
                };
                s.stones[sq] = col;
                s.xor_stone(sq, col);
                if col == PLAYER_BLACK {
                    b_cnt += 1;
                } else {
                    w_cnt += 1;
                }
            }
        }
        assert_eq!(b_cnt, 112);
        assert_eq!(w_cnt, 111);
        s.ply = 223;
        s.to_move = PLAYER_WHITE;
        s.winner_curr = None;
        // Re-encode and decode to ensure canonical 72-byte validity:
        let s = Gomoku15State::from_bytes(&s.to_bytes()).unwrap();
        assert_eq!(s.legal_actions(), vec![109, 118]);
        // White 118 leaves Black with only 109 which is forbidden in this shape -> White wins!
        let c118 = s.step_clone(118);
        let c109 = s.step_clone(109);
        assert_eq!(c118.winner_curr, Some(-1.0));
        assert_eq!(c109.winner_curr, None);
        assert_eq!(s.immediate_winning_action(), Some(118));
        let mut probe = s.clone();
        assert!(s.is_immediate_win_with_probe(118, &mut probe));
        assert!(!s.is_immediate_win_with_probe(109, &mut probe));
        let mut legal = [0u8; N_ACTIONS];
        let mut adm = [0u8; N_ACTIONS];
        let n_legal = s.legal_mask_into(&mut legal);
        assert_eq!(n_legal, 2);
        let n_adm = s.admissible_fast_mask_into(&legal, &mut adm);
        assert_eq!(n_adm, 1);
        assert_eq!(adm[118], 1);
        assert_eq!(adm[109], 0);
    }

    #[test]
    fn test_admissible_fast_mask_two_way_win_all_rules() {
        for rule in [RULE_FREESTYLE, RULE_STANDARD, RULE_RENJU] {
            let mut s = Gomoku15State::initial_with_rule(rule);
            // Build Black open-4 on row 7 cols 5..8 -> cells 109 (7,4) and 114 (7,9) both win.
            for (b, w) in [(110, 0), (111, 1), (112, 2), (113, 3)] {
                s.step_in_place(b);
                s.step_in_place(w);
            }
            let mut legal = [0u8; N_ACTIONS];
            let mut adm = [0u8; N_ACTIONS];
            let _ = s.legal_mask_into(&mut legal);
            let n_adm = s.admissible_fast_mask_into(&legal, &mut adm);
            assert_eq!(n_adm, 2, "rule={rule}");
            assert_eq!(adm[109], 1);
            assert_eq!(adm[114], 1);
        }
    }
}