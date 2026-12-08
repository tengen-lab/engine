use std::ops::Index;
use std::sync::{Arc, OnceLock};

pub const ROWS: usize = 10;
pub const COLS: usize = 9;
pub const N_CELLS: usize = 90;
pub const N_ACTIONS: usize = 2062;
pub const START_FEN: &str = "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1";

pub const WHITE: u8 = 0; // Red, ranks 0..=4 home
pub const BLACK: u8 = 1; // Black, ranks 5..=9 home
pub const NO_PIECE: u8 = 0;

// Match Pikafish PieceType encoding (types.h) so (pt & 1) == 1 iff Rook/Cannon/Knight.
pub const PT_ROOK: u8 = 1;
pub const PT_ADVISOR: u8 = 2;
pub const PT_CANNON: u8 = 3;
pub const PT_PAWN: u8 = 4;
pub const PT_KNIGHT: u8 = 5;
pub const PT_BISHOP: u8 = 6;
pub const PT_KING: u8 = 7;

#[inline(always)]
pub fn make_pc(color: u8, pt: u8) -> u8 {
    (color << 3) | pt
}

#[inline(always)]
pub fn pc_color(pc: u8) -> u8 {
    pc >> 3
}

#[inline(always)]
pub fn pc_type(pc: u8) -> u8 {
    pc & 7
}

#[inline(always)]
fn canon_sq(sq: usize, stm: u8) -> usize {
    if stm == WHITE {
        sq
    } else {
        N_CELLS - 1 - sq
    }
}

#[inline(always)]
fn mirror_sq(sq: usize) -> usize {
    let r = sq / COLS;
    let c = sq % COLS;
    r * COLS + (COLS - 1 - c)
}

#[inline(always)]
fn valid_canon_bishop_sq(sq: usize) -> bool {
    matches!(sq, 2 | 6 | 18 | 22 | 26 | 38 | 42)
}

#[inline(always)]
fn valid_canon_advisor_sq(sq: usize) -> bool {
    let r = sq / COLS;
    let c = sq % COLS;
    r <= 2 && (3..=5).contains(&c) && ((r + c) & 1 == 1)
}

pub struct MoveTable {
    pub src: Vec<u16>,
    pub dst: Vec<u16>,
    pub pair_to_act: [i16; N_CELLS * N_CELLS],
}

static MOVE_TABLE: OnceLock<MoveTable> = OnceLock::new();

pub fn get_move_table() -> &'static MoveTable {
    MOVE_TABLE.get_or_init(|| {
        let mut src = Vec::with_capacity(N_ACTIONS);
        let mut dst = Vec::with_capacity(N_ACTIONS);
        let mut pair_to_act = [-1i16; N_CELLS * N_CELLS];
        for s in 0..N_CELLS {
            let sr = (s / COLS) as i32;
            let sc = (s % COLS) as i32;
            for t in 0..N_CELLS {
                if s == t {
                    continue;
                }
                let tr = (t / COLS) as i32;
                let tc = (t % COLS) as i32;
                let dr = (tr - sr).abs();
                let dc = (tc - sc).abs();
                let is_orth = dr == 0 || dc == 0;
                let is_knight = (dr == 2 && dc == 1) || (dr == 1 && dc == 2);
                let is_adv = dr == 1 && dc == 1 && valid_canon_advisor_sq(s) && valid_canon_advisor_sq(t);
                let is_bish = dr == 2 && dc == 2 && valid_canon_bishop_sq(s) && valid_canon_bishop_sq(t);
                if is_orth || is_knight || is_adv || is_bish {
                    let act = src.len();
                    pair_to_act[s * N_CELLS + t] = act as i16;
                    src.push(s as u16);
                    dst.push(t as u16);
                }
            }
        }
        assert_eq!(src.len(), N_ACTIONS, "Xiangqi canonical move table size mismatch");
        for a in 0..N_ACTIONS {
            let ms = mirror_sq(src[a] as usize);
            let mt = mirror_sq(dst[a] as usize);
            assert!(
                pair_to_act[ms * N_CELLS + mt] >= 0,
                "Move table not closed under z2_h mirror at action {a}"
            );
        }
        MoveTable {
            src,
            dst,
            pair_to_act,
        }
    })
}

struct ZobristTables {
    psq: [[u64; N_CELLS]; 16],
    side: u64,
}

static ZOBRIST: OnceLock<ZobristTables> = OnceLock::new();

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn zobrist() -> &'static ZobristTables {
    ZOBRIST.get_or_init(|| {
        let mut rng = 0x51A9_415F_2026_0906u64;
        let mut psq = [[0u64; N_CELLS]; 16];
        for p in 1..16usize {
            if p == 8 {
                continue;
            }
            for s in 0..N_CELLS {
                psq[p][s] = splitmix64(&mut rng);
            }
        }
        let side = splitmix64(&mut rng);
        ZobristTables { psq, side }
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HistEntry {
    pub key: u64,
    pub from_sq: u8,
    pub to_sq: u8,
    pub in_check: bool,
}

const ZERO_HIST_ENTRY: HistEntry = HistEntry {
    key: 0,
    from_sq: 90,
    to_sq: 90,
    in_check: false,
};

/// Inline-first copy-on-write history storage: cloning inside search trees (<= 16 plies) allocates zero heap memory.
#[derive(Clone, Debug, Eq)]
pub struct SmallHist {
    prefix: Option<Arc<Vec<HistEntry>>>,
    tail: [HistEntry; 16],
    tail_len: u8,
}

impl SmallHist {
    #[inline]
    pub fn from_single(entry: HistEntry) -> Self {
        let mut tail = [ZERO_HIST_ENTRY; 16];
        tail[0] = entry;
        Self {
            prefix: None,
            tail,
            tail_len: 1,
        }
    }

    pub fn from_vec(v: Vec<HistEntry>) -> Self {
        if v.len() <= 16 {
            let mut tail = [ZERO_HIST_ENTRY; 16];
            tail[..v.len()].copy_from_slice(&v);
            Self {
                prefix: None,
                tail,
                tail_len: v.len() as u8,
            }
        } else {
            Self {
                prefix: Some(Arc::new(v)),
                tail: [ZERO_HIST_ENTRY; 16],
                tail_len: 0,
            }
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.prefix.as_ref().map_or(0, |p| p.len()) + (self.tail_len as usize)
    }

    #[inline(always)]
    pub fn clear(&mut self) {
        self.prefix = None;
        self.tail_len = 0;
    }

    #[inline]
    pub fn push(&mut self, entry: HistEntry) {
        if (self.tail_len as usize) == self.tail.len() {
            let arc = self.prefix.get_or_insert_with(|| Arc::new(Vec::with_capacity(32)));
            Arc::make_mut(arc).extend_from_slice(&self.tail);
            self.tail_len = 0;
        }
        self.tail[self.tail_len as usize] = entry;
        self.tail_len += 1;
    }

    #[inline]
    pub fn last(&self) -> Option<&HistEntry> {
        if self.tail_len > 0 {
            Some(&self.tail[self.tail_len as usize - 1])
        } else {
            self.prefix.as_ref().and_then(|p| p.last())
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = &HistEntry> {
        self.prefix
            .iter()
            .flat_map(|p| p.iter())
            .chain(self.tail[..self.tail_len as usize].iter())
    }
}

impl Index<usize> for SmallHist {
    type Output = HistEntry;
    #[inline(always)]
    fn index(&self, idx: usize) -> &HistEntry {
        let len = self.len();
        assert!(
            idx < len,
            "SmallHist index {idx} out of bounds for length {len}"
        );
        let plen = self.prefix.as_ref().map_or(0, |p| p.len());
        if idx < plen {
            &self.prefix.as_ref().unwrap()[idx]
        } else {
            &self.tail[idx - plen]
        }
    }
}

impl PartialEq for SmallHist {
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len() && self.iter().eq(other.iter())
    }
}

#[derive(Clone, Debug)]
pub struct XiangqiState {
    pub board: [u8; N_CELLS],
    pub king_sq: [u8; 2],
    pub stm: u8,
    pub rule60: u16,
    pub check10: [u16; 2],
    pub ply: u16,
    pub key: u64,
    pub in_check: bool,
    pub winner_curr: Option<f32>,
    pub hist: SmallHist,
}

#[inline(always)]
fn valid_square_for_piece(color: u8, pt: u8, f: i32, r: i32) -> bool {
    if !(0..9).contains(&f) || !(0..10).contains(&r) {
        return false;
    }
    match pt {
        PT_KING => {
            let palace_r = if color == WHITE { 0..=2 } else { 7..=9 };
            (3..=5).contains(&f) && palace_r.contains(&r)
        }
        PT_ADVISOR => {
            let rr = if color == WHITE { r } else { 9 - r };
            valid_canon_advisor_sq((rr as usize) * COLS + (f as usize))
        }
        PT_BISHOP => {
            let rr = if color == WHITE { r } else { 9 - r };
            valid_canon_bishop_sq((rr as usize) * COLS + (f as usize))
        }
        PT_PAWN => {
            if color == WHITE {
                r >= 5 || ((r == 3 || r == 4) && (f & 1 == 0))
            } else {
                r <= 4 || ((r == 5 || r == 6) && (f & 1 == 0))
            }
        }
        PT_ROOK | PT_CANNON | PT_KNIGHT => true,
        _ => false,
    }
}

fn compute_zobrist(board: &[u8; N_CELLS], stm: u8) -> u64 {
    let z = zobrist();
    let mut key = if stm == BLACK { z.side } else { 0 };
    for (s, &pc) in board.iter().enumerate() {
        if pc != NO_PIECE {
            key ^= z.psq[pc as usize][s];
        }
    }
    key
}

fn is_in_check(board: &[u8; N_CELLS], king_sq: [u8; 2], color: u8) -> bool {
    let opp = 1 - color;
    let ksq = king_sq[color as usize] as usize;
    let oksq = king_sq[opp as usize] as usize;
    let kf = (ksq % COLS) as i32;
    let kr = (ksq / COLS) as i32;
    let okf = (oksq % COLS) as i32;
    let okr = (oksq / COLS) as i32;

    if kf == okf {
        let lo = kr.min(okr) + 1;
        let hi = kr.max(okr);
        let mut blocked = false;
        for rr in lo..hi {
            if board[(rr as usize) * COLS + (kf as usize)] != NO_PIECE {
                blocked = true;
                break;
            }
        }
        if !blocked {
            return true;
        }
    }

    let enemy_rook = make_pc(opp, PT_ROOK);
    let enemy_cannon = make_pc(opp, PT_CANNON);
    for (df, dr) in [(1i32, 0i32), (-1, 0), (0, 1), (0, -1)] {
        let mut nf = kf + df;
        let mut nr = kr + dr;
        let mut hurdle = false;
        while (0..9).contains(&nf) && (0..10).contains(&nr) {
            let pc = board[(nr as usize) * COLS + (nf as usize)];
            if pc != NO_PIECE {
                if !hurdle {
                    if pc == enemy_rook {
                        return true;
                    }
                    hurdle = true;
                } else {
                    if pc == enemy_cannon {
                        return true;
                    }
                    break;
                }
            }
            nf += df;
            nr += dr;
        }
    }

    let enemy_knight = make_pc(opp, PT_KNIGHT);
    for (df, dr, lf, lr) in [
        (2i32, 1i32, 1i32, 1i32),
        (2, -1, 1, -1),
        (-2, 1, -1, 1),
        (-2, -1, -1, -1),
        (1, 2, 1, 1),
        (-1, 2, -1, 1),
        (1, -2, 1, -1),
        (-1, -2, -1, -1),
    ] {
        let af = kf + df;
        let ar = kr + dr;
        if (0..9).contains(&af) && (0..10).contains(&ar) {
            if board[(ar as usize) * COLS + (af as usize)] == enemy_knight {
                let bf = kf + lf;
                let br = kr + lr;
                if board[(br as usize) * COLS + (bf as usize)] == NO_PIECE {
                    return true;
                }
            }
        }
    }

    let enemy_pawn = make_pc(opp, PT_PAWN);
    let opp_fwd = if opp == WHITE { 1i32 } else { -1i32 };
    let pr = kr - opp_fwd;
    if (0..10).contains(&pr) && board[(pr as usize) * COLS + (kf as usize)] == enemy_pawn {
        return true;
    }
    for df in [-1i32, 1i32] {
        let pf = kf + df;
        if (0..9).contains(&pf) && board[(kr as usize) * COLS + (pf as usize)] == enemy_pawn {
            return true;
        }
    }

    false
}

#[inline]
fn move_is_safe(
    board: &mut [u8; N_CELLS],
    king_sq: &mut [u8; 2],
    mover: u8,
    from: usize,
    to: usize,
) -> bool {
    let saved_from = board[from];
    let saved_to = board[to];
    let saved_k = king_sq[mover as usize];
    if pc_type(saved_from) == PT_KING {
        king_sq[mover as usize] = to as u8;
    }
    board[to] = saved_from;
    board[from] = NO_PIECE;
    let safe = !is_in_check(board, *king_sq, mover);
    board[from] = saved_from;
    board[to] = saved_to;
    king_sq[mover as usize] = saved_k;
    safe
}

/// When `!in_check`, compute `(must_check_from, danger_dst)` bitmasks in O(1) rays from `king_sq[stm]`.
/// Any non-King move `(from, to)` avoiding both masks is guaranteed not to expose the King to check.
#[inline]
fn king_safety_masks(board: &[u8; N_CELLS], king_sq: [u8; 2], stm: u8) -> (u128, u128) {
    let ksq = king_sq[stm as usize] as usize;
    let kf = (ksq % COLS) as i32;
    let kr = (ksq / COLS) as i32;
    let opp = 1 - stm;
    let enemy_rook = make_pc(opp, PT_ROOK);
    let enemy_cannon = make_pc(opp, PT_CANNON);
    let enemy_king = make_pc(opp, PT_KING);
    let enemy_knight = make_pc(opp, PT_KNIGHT);

    let mut must_check_from = 0u128;
    let mut danger_dst = 0u128;

    for (df, dr) in [(1i32, 0i32), (-1, 0), (0, 1), (0, -1)] {
        let mut nf = kf + df;
        let mut nr = kr + dr;
        let mut blockers = [0usize; 2];
        let mut n_blockers = 0usize;
        let mut empty_mask = 0u128;
        while (0..9).contains(&nf) && (0..10).contains(&nr) {
            let sq = (nr as usize) * COLS + (nf as usize);
            let pc = board[sq];
            if pc == NO_PIECE {
                if n_blockers == 0 {
                    empty_mask |= 1u128 << sq;
                }
            } else if n_blockers == 0 {
                if pc == enemy_cannon {
                    danger_dst |= empty_mask;
                }
                blockers[0] = sq;
                n_blockers = 1;
            } else if n_blockers == 1 {
                if pc == enemy_rook || pc == enemy_king {
                    must_check_from |= 1u128 << blockers[0];
                }
                blockers[1] = sq;
                n_blockers = 2;
            } else {
                if pc == enemy_cannon {
                    must_check_from |= (1u128 << blockers[0]) | (1u128 << blockers[1]);
                }
                break;
            }
            nf += df;
            nr += dr;
        }
    }

    for (bf, br, [(af1, ar1), (af2, ar2)]) in [
        (kf + 1, kr + 1, [(kf + 2, kr + 1), (kf + 1, kr + 2)]),
        (kf + 1, kr - 1, [(kf + 2, kr - 1), (kf + 1, kr - 2)]),
        (kf - 1, kr + 1, [(kf - 2, kr + 1), (kf - 1, kr + 2)]),
        (kf - 1, kr - 1, [(kf - 2, kr - 1), (kf - 1, kr - 2)]),
    ] {
        if (0..9).contains(&bf) && (0..10).contains(&br) {
            let bsq = (br as usize) * COLS + (bf as usize);
            if board[bsq] != NO_PIECE {
                for (af, ar) in [(af1, ar1), (af2, ar2)] {
                    if (0..9).contains(&af)
                        && (0..10).contains(&ar)
                        && board[(ar as usize) * COLS + (af as usize)] == enemy_knight
                    {
                        must_check_from |= 1u128 << bsq;
                        break;
                    }
                }
            }
        }
    }

    (must_check_from, danger_dst)
}

#[inline]
fn push_pseudo_attacks_stack(
    board: &[u8; N_CELLS],
    sq: usize,
    out: &mut [usize; 32],
    out_len: &mut usize,
) {
    let pc = board[sq];
    let c = pc_color(pc);
    let pt = pc_type(pc);
    let f = (sq % COLS) as i32;
    let r = (sq / COLS) as i32;
    let mut n = 0usize;

    macro_rules! try_sq {
        ($nf:expr, $nr:expr) => {{
            let nf = $nf;
            let nr = $nr;
            if (0..9).contains(&nf) && (0..10).contains(&nr) {
                let nsq = (nr as usize) * COLS + (nf as usize);
                let dst_pc = board[nsq];
                if dst_pc == NO_PIECE || pc_color(dst_pc) != c {
                    out[n] = nsq;
                    n += 1;
                }
            }
        }};
    }

    match pt {
        PT_KING => {
            let (r_lo, r_hi) = if c == WHITE { (0, 2) } else { (7, 9) };
            for (df, dr) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let nf = f + df;
                let nr = r + dr;
                if (3..=5).contains(&nf) && (r_lo..=r_hi).contains(&nr) {
                    try_sq!(nf, nr);
                }
            }
        }
        PT_ADVISOR => {
            let (r_lo, r_hi) = if c == WHITE { (0, 2) } else { (7, 9) };
            for (df, dr) in [(1, 1), (1, -1), (-1, 1), (-1, -1)] {
                let nf = f + df;
                let nr = r + dr;
                if (3..=5).contains(&nf) && (r_lo..=r_hi).contains(&nr) {
                    try_sq!(nf, nr);
                }
            }
        }
        PT_BISHOP => {
            let (r_lo, r_hi) = if c == WHITE { (0, 4) } else { (5, 9) };
            for (df, dr) in [(2, 2), (2, -2), (-2, 2), (-2, -2)] {
                let nf = f + df;
                let nr = r + dr;
                if (0..9).contains(&nf) && (r_lo..=r_hi).contains(&nr) {
                    let ef = f + df / 2;
                    let er = r + dr / 2;
                    if board[(er as usize) * COLS + (ef as usize)] == NO_PIECE {
                        try_sq!(nf, nr);
                    }
                }
            }
        }
        PT_KNIGHT => {
            for ((lf, lr), (df, dr)) in [
                ((0, 1), (-1, 2)),
                ((0, 1), (1, 2)),
                ((0, -1), (-1, -2)),
                ((0, -1), (1, -2)),
                ((1, 0), (2, 1)),
                ((1, 0), (2, -1)),
                ((-1, 0), (-2, 1)),
                ((-1, 0), (-2, -1)),
            ] {
                let nf = f + df;
                let nr = r + dr;
                if (0..9).contains(&nf) && (0..10).contains(&nr) {
                    let bf = f + lf;
                    let br = r + lr;
                    if board[(br as usize) * COLS + (bf as usize)] == NO_PIECE {
                        try_sq!(nf, nr);
                    }
                }
            }
        }
        PT_ROOK => {
            for (df, dr) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let mut nf = f + df;
                let mut nr = r + dr;
                while (0..9).contains(&nf) && (0..10).contains(&nr) {
                    let nsq = (nr as usize) * COLS + (nf as usize);
                    let dst_pc = board[nsq];
                    if dst_pc == NO_PIECE {
                        out[n] = nsq;
                        n += 1;
                    } else {
                        if pc_color(dst_pc) != c {
                            out[n] = nsq;
                            n += 1;
                        }
                        break;
                    }
                    nf += df;
                    nr += dr;
                }
            }
        }
        PT_CANNON => {
            for (df, dr) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let mut nf = f + df;
                let mut nr = r + dr;
                let mut hurdle = false;
                while (0..9).contains(&nf) && (0..10).contains(&nr) {
                    let nsq = (nr as usize) * COLS + (nf as usize);
                    let dst_pc = board[nsq];
                    if !hurdle {
                        if dst_pc == NO_PIECE {
                            out[n] = nsq;
                            n += 1;
                        } else {
                            hurdle = true;
                        }
                    } else if dst_pc != NO_PIECE {
                        if pc_color(dst_pc) != c {
                            out[n] = nsq;
                            n += 1;
                        }
                        break;
                    }
                    nf += df;
                    nr += dr;
                }
            }
        }
        PT_PAWN => {
            let fwd = if c == WHITE { 1 } else { -1 };
            try_sq!(f, r + fwd);
            let crossed = if c == WHITE { r >= 5 } else { r <= 4 };
            if crossed {
                try_sq!(f - 1, r);
                try_sq!(f + 1, r);
            }
        }
        _ => {}
    }
    *out_len = n;
}

#[inline]
fn visit_legal_moves(
    board: &mut [u8; N_CELLS],
    king_sq: &mut [u8; 2],
    stm: u8,
    in_check: bool,
    mut f: impl FnMut(usize, usize),
) {
    let mut targets = [0usize; 32];
    let mut n_targets = 0usize;
    if !in_check {
        let (must_check_from, danger_dst) = king_safety_masks(board, *king_sq, stm);
        for from in 0..N_CELLS {
            let pc = board[from];
            if pc == NO_PIECE || pc_color(pc) != stm {
                continue;
            }
            push_pseudo_attacks_stack(board, from, &mut targets, &mut n_targets);
            let is_king_or_pinned =
                pc_type(pc) == PT_KING || ((must_check_from >> from) & 1) != 0;
            if is_king_or_pinned {
                for i in 0..n_targets {
                    let to = targets[i];
                    if move_is_safe(board, king_sq, stm, from, to) {
                        f(from, to);
                    }
                }
            } else {
                for i in 0..n_targets {
                    let to = targets[i];
                    if ((danger_dst >> to) & 1) == 0 || move_is_safe(board, king_sq, stm, from, to) {
                        f(from, to);
                    }
                }
            }
        }
    } else {
        for from in 0..N_CELLS {
            let pc = board[from];
            if pc == NO_PIECE || pc_color(pc) != stm {
                continue;
            }
            push_pseudo_attacks_stack(board, from, &mut targets, &mut n_targets);
            for i in 0..n_targets {
                let to = targets[i];
                if move_is_safe(board, king_sq, stm, from, to) {
                    f(from, to);
                }
            }
        }
    }
}

fn push_pseudo_attacks_from(
    board: &[u8; N_CELLS],
    sq: usize,
    out_targets: &mut Vec<usize>,
    captures_only: bool,
) {
    let pc = board[sq];
    if pc == NO_PIECE {
        return;
    }
    let c = pc_color(pc);
    let pt = pc_type(pc);
    let f = (sq % COLS) as i32;
    let r = (sq / COLS) as i32;

    let mut try_push = |nf: i32, nr: i32| {
        if !(0..9).contains(&nf) || !(0..10).contains(&nr) {
            return;
        }
        let nsq = (nr as usize) * COLS + (nf as usize);
        let dst_pc = board[nsq];
        if dst_pc != NO_PIECE {
            if pc_color(dst_pc) != c {
                out_targets.push(nsq);
            }
        } else if !captures_only {
            out_targets.push(nsq);
        }
    };

    match pt {
        PT_KING => {
            let (r_lo, r_hi) = if c == WHITE { (0, 2) } else { (7, 9) };
            for (df, dr) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let nf = f + df;
                let nr = r + dr;
                if (3..=5).contains(&nf) && (r_lo..=r_hi).contains(&nr) {
                    try_push(nf, nr);
                }
            }
        }
        PT_ADVISOR => {
            let (r_lo, r_hi) = if c == WHITE { (0, 2) } else { (7, 9) };
            for (df, dr) in [(1, 1), (1, -1), (-1, 1), (-1, -1)] {
                let nf = f + df;
                let nr = r + dr;
                if (3..=5).contains(&nf) && (r_lo..=r_hi).contains(&nr) {
                    try_push(nf, nr);
                }
            }
        }
        PT_BISHOP => {
            let (r_lo, r_hi) = if c == WHITE { (0, 4) } else { (5, 9) };
            for (df, dr) in [(2, 2), (2, -2), (-2, 2), (-2, -2)] {
                let nf = f + df;
                let nr = r + dr;
                if (0..9).contains(&nf) && (r_lo..=r_hi).contains(&nr) {
                    let ef = f + df / 2;
                    let er = r + dr / 2;
                    if board[(er as usize) * COLS + (ef as usize)] == NO_PIECE {
                        try_push(nf, nr);
                    }
                }
            }
        }
        PT_KNIGHT => {
            for ((lf, lr), (df, dr)) in [
                ((0, 1), (-1, 2)),
                ((0, 1), (1, 2)),
                ((0, -1), (-1, -2)),
                ((0, -1), (1, -2)),
                ((1, 0), (2, 1)),
                ((1, 0), (2, -1)),
                ((-1, 0), (-2, 1)),
                ((-1, 0), (-2, -1)),
            ] {
                let nf = f + df;
                let nr = r + dr;
                if (0..9).contains(&nf) && (0..10).contains(&nr) {
                    let bf = f + lf;
                    let br = r + lr;
                    if board[(br as usize) * COLS + (bf as usize)] == NO_PIECE {
                        try_push(nf, nr);
                    }
                }
            }
        }
        PT_ROOK => {
            for (df, dr) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let mut nf = f + df;
                let mut nr = r + dr;
                while (0..9).contains(&nf) && (0..10).contains(&nr) {
                    let nsq = (nr as usize) * COLS + (nf as usize);
                    let dst_pc = board[nsq];
                    if dst_pc == NO_PIECE {
                        if !captures_only {
                            out_targets.push(nsq);
                        }
                    } else {
                        if pc_color(dst_pc) != c {
                            out_targets.push(nsq);
                        }
                        break;
                    }
                    nf += df;
                    nr += dr;
                }
            }
        }
        PT_CANNON => {
            for (df, dr) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let mut nf = f + df;
                let mut nr = r + dr;
                let mut hurdle = false;
                while (0..9).contains(&nf) && (0..10).contains(&nr) {
                    let nsq = (nr as usize) * COLS + (nf as usize);
                    let dst_pc = board[nsq];
                    if !hurdle {
                        if dst_pc == NO_PIECE {
                            if !captures_only {
                                out_targets.push(nsq);
                            }
                        } else {
                            hurdle = true;
                        }
                    } else if dst_pc != NO_PIECE {
                        if pc_color(dst_pc) != c {
                            out_targets.push(nsq);
                        }
                        break;
                    }
                    nf += df;
                    nr += dr;
                }
            }
        }
        PT_PAWN => {
            let fwd = if c == WHITE { 1 } else { -1 };
            try_push(f, r + fwd);
            let crossed = if c == WHITE { r >= 5 } else { r <= 4 };
            if crossed {
                try_push(f - 1, r);
                try_push(f + 1, r);
            }
        }
        _ => {}
    }
}

fn generate_legal_pairs(board: &mut [u8; N_CELLS], king_sq: &mut [u8; 2], stm: u8) -> Vec<(usize, usize)> {
    let mut pairs = Vec::with_capacity(64);
    let mut targets = Vec::with_capacity(32);
    for from in 0..N_CELLS {
        let pc = board[from];
        if pc == NO_PIECE || pc_color(pc) != stm {
            continue;
        }
        targets.clear();
        push_pseudo_attacks_from(board, from, &mut targets, false);
        for &to in &targets {
            if move_is_safe(board, king_sq, stm, from, to) {
                pairs.push((from, to));
            }
        }
    }
    pairs
}

fn has_any_legal_move(board: &mut [u8; N_CELLS], king_sq: &mut [u8; 2], stm: u8) -> bool {
    let mut targets = [0usize; 32];
    let mut n_targets = 0usize;
    let in_check = is_in_check(board, *king_sq, stm);
    if !in_check {
        let (must_check_from, danger_dst) = king_safety_masks(board, *king_sq, stm);
        for from in 0..N_CELLS {
            let pc = board[from];
            if pc == NO_PIECE || pc_color(pc) != stm {
                continue;
            }
            push_pseudo_attacks_stack(board, from, &mut targets, &mut n_targets);
            let is_king_or_pinned =
                pc_type(pc) == PT_KING || ((must_check_from >> from) & 1) != 0;
            for i in 0..n_targets {
                let to = targets[i];
                if !is_king_or_pinned && ((danger_dst >> to) & 1) == 0 {
                    return true;
                }
                if move_is_safe(board, king_sq, stm, from, to) {
                    return true;
                }
            }
        }
    } else {
        for from in 0..N_CELLS {
            let pc = board[from];
            if pc == NO_PIECE || pc_color(pc) != stm {
                continue;
            }
            push_pseudo_attacks_stack(board, from, &mut targets, &mut n_targets);
            for i in 0..n_targets {
                if move_is_safe(board, king_sq, stm, from, targets[i]) {
                    return true;
                }
            }
        }
    }
    false
}

#[inline]
fn knight_leg_between(from: usize, to: usize, board: &[u8; N_CELLS]) -> bool {
    let ff = (from % COLS) as i32;
    let fr = (from / COLS) as i32;
    let tf = (to % COLS) as i32;
    let tr = (to / COLS) as i32;
    let df = ff - tf;
    let dr = fr - tr;
    let (lf, lr) = if df.abs() == 2 && dr.abs() == 1 {
        (tf + if df > 0 { 1 } else { -1 }, tr)
    } else if df.abs() == 1 && dr.abs() == 2 {
        (tf, tr + if dr > 0 { 1 } else { -1 })
    } else {
        return false;
    };
    board[(lr as usize) * COLS + (lf as usize)] != NO_PIECE
}

fn compute_chased(
    board: &mut [u8; N_CELLS],
    king_sq: &mut [u8; 2],
    id_board: &mut [u8; N_CELLS],
    c: u8,
) -> u16 {
    let mut chase_mask = 0u16;
    let opp = 1 - c;
    let mut captures = Vec::with_capacity(16);
    let mut recapture_targets = Vec::with_capacity(16);

    for from in 0..N_CELLS {
        let pc = board[from];
        if pc == NO_PIECE || pc_color(pc) != c {
            continue;
        }
        let att_pt = pc_type(pc);
        if att_pt == PT_KING || att_pt == PT_PAWN {
            continue;
        }
        captures.clear();
        push_pseudo_attacks_from(board, from, &mut captures, true);
        for &to in &captures {
            let tpc = board[to];
            let tpt = pc_type(tpc);
            if tpt == PT_KING {
                continue;
            }
            if tpt == PT_PAWN {
                let tr = to / COLS;
                let in_c_half = if c == WHITE { tr <= 4 } else { tr >= 5 };
                if !in_c_half {
                    continue;
                }
            }
            if !move_is_safe(board, king_sq, c, from, to) {
                continue;
            }
            let tid = id_board[to];
            if (att_pt == PT_KNIGHT || att_pt == PT_CANNON) && tpt == PT_ROOK {
                chase_mask |= 1u16 << tid;
                continue;
            }
            if (att_pt == PT_ADVISOR || att_pt == PT_BISHOP) && (tpt & 1 != 0) {
                chase_mask |= 1u16 << tid;
                continue;
            }

            // Simulate capture and verify whether opponent can legally recapture at `to`.
            let saved_from = board[from];
            let saved_to = board[to];
            let saved_id_from = id_board[from];
            let saved_id_to = id_board[to];
            board[to] = saved_from;
            board[from] = NO_PIECE;
            id_board[to] = saved_id_from;
            id_board[from] = 0xFF;

            let mut true_chase = true;
            'opp_loop: for af in 0..N_CELLS {
                let apc = board[af];
                if apc == NO_PIECE || pc_color(apc) != opp {
                    continue;
                }
                recapture_targets.clear();
                push_pseudo_attacks_from(board, af, &mut recapture_targets, true);
                if recapture_targets.contains(&to) && move_is_safe(board, king_sq, opp, af, to) {
                    true_chase = false;
                    break 'opp_loop;
                }
            }

            board[from] = saved_from;
            board[to] = saved_to;
            id_board[from] = saved_id_from;
            id_board[to] = saved_id_to;

            if true_chase {
                if att_pt == tpt {
                    let blocked_knight = att_pt == PT_KNIGHT && knight_leg_between(from, to, board);
                    if blocked_knight || !move_is_safe(board, king_sq, opp, to, from) {
                        chase_mask |= 1u16 << tid;
                    }
                } else {
                    chase_mask |= 1u16 << tid;
                }
            }
        }
    }
    chase_mask
}

fn detect_chases_rollback(state: &XiangqiState, cycle_len: usize) -> f32 {
    let mut board = state.board;
    let mut king_sq = state.king_sq;
    let mut id_board = [0xFFu8; N_CELLS];
    let mut white_id = 0u8;
    let mut black_id = 0u8;
    for sq in 0..N_CELLS {
        let pc = board[sq];
        if pc != NO_PIECE {
            if pc_color(pc) == WHITE {
                id_board[sq] = white_id;
                white_id += 1;
            } else {
                id_board[sq] = black_id;
                black_id += 1;
            }
        }
    }

    let us = state.stm;
    let them = 1 - us;
    let mut stm_rb = state.stm;
    let mut chase = [0xFFFFu16; 2];
    let end_idx = state.hist.len() - 1;

    for step in 0..cycle_len {
        let cur = state.hist[end_idx - step];
        if cur.in_check {
            return 0.0;
        }
        let mover = 1 - stm_rb;
        let from = cur.from_sq as usize;
        let to = cur.to_sq as usize;

        if chase[mover as usize] == 0 {
            if chase[stm_rb as usize] == 0 {
                break;
            }
            let pc = board[to];
            board[from] = pc;
            board[to] = NO_PIECE;
            id_board[from] = id_board[to];
            id_board[to] = 0xFF;
            if pc_type(pc) == PT_KING {
                king_sq[mover as usize] = from as u8;
            }
            stm_rb = mover;
        } else {
            let after = compute_chased(&mut board, &mut king_sq, &mut id_board, mover);
            let pc = board[to];
            board[from] = pc;
            board[to] = NO_PIECE;
            id_board[from] = id_board[to];
            id_board[to] = 0xFF;
            if pc_type(pc) == PT_KING {
                king_sq[mover as usize] = from as u8;
            }
            stm_rb = mover;
            let before = compute_chased(&mut board, &mut king_sq, &mut id_board, mover);
            chase[mover as usize] &= after & !before;
        }
    }

    let cu = chase[us as usize] != 0;
    let ct = chase[them as usize] != 0;
    if cu ^ ct {
        if cu {
            -1.0
        } else {
            1.0
        }
    } else {
        0.0
    }
}

impl XiangqiState {
    pub fn initial() -> Self {
        Self::from_fen(START_FEN).expect("Built-in START_FEN must be valid")
    }

    pub fn from_fen(fen: &str) -> Result<Self, String> {
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.len() < 2 {
            return Err(format!("FEN too short: {fen}"));
        }
        let stm = match parts[1] {
            "w" | "r" => WHITE,
            "b" => BLACK,
            other => return Err(format!("Invalid side to move: {other}")),
        };
        let mut rule60: u16 = 0;
        if parts.len() >= 5 {
            let v: i32 = parts[4]
                .parse()
                .map_err(|_| format!("Invalid rule60 counter '{}' in FEN", parts[4]))?;
            if !(0..120).contains(&v) {
                return Err(format!("Rule60 counter {v} out of range 0..119"));
            }
            rule60 = v as u16;
        }
        let mut fullmove: i32 = 1;
        if parts.len() >= 6 {
            let fm: i32 = parts[5]
                .parse()
                .map_err(|_| format!("Invalid fullmove counter '{}' in FEN", parts[5]))?;
            if !(0..=100_000).contains(&fm) {
                return Err(format!("Fullmove counter {fm} out of range 0..100000"));
            }
            fullmove = fm;
        }
        let ply_u64 = ((fullmove - 1).max(0) as u64) * 2 + (if stm == BLACK { 1 } else { 0 });
        if ply_u64 > u16::MAX as u64 {
            return Err(format!(
                "FEN fullmove {fullmove} (ply {ply_u64}) exceeds u16 state capacity {}",
                u16::MAX
            ));
        }

        let ranks: Vec<&str> = parts[0].split('/').collect();
        if ranks.len() != ROWS {
            return Err(format!("Expected 10 FEN ranks, got {}", ranks.len()));
        }

        let mut board = [NO_PIECE; N_CELLS];
        let mut king_sq = [0xFFu8; 2];
        let mut counts = [[0u8; 8]; 2];
        let mut total = 0u8;

        for (idx, rank_str) in ranks.iter().enumerate() {
            let r = (ROWS - 1 - idx) as i32;
            let mut f: i32 = 0;
            for ch in rank_str.chars() {
                if let Some(d) = ch.to_digit(10) {
                    if d == 0 || d > 9 {
                        return Err(format!("Invalid digit {ch} in FEN"));
                    }
                    f += d as i32;
                } else {
                    let (color, pt) = match ch {
                        'R' => (WHITE, PT_ROOK),
                        'A' => (WHITE, PT_ADVISOR),
                        'C' => (WHITE, PT_CANNON),
                        'P' => (WHITE, PT_PAWN),
                        'N' | 'H' => (WHITE, PT_KNIGHT),
                        'B' | 'E' => (WHITE, PT_BISHOP),
                        'K' => (WHITE, PT_KING),
                        'r' => (BLACK, PT_ROOK),
                        'a' => (BLACK, PT_ADVISOR),
                        'c' => (BLACK, PT_CANNON),
                        'p' => (BLACK, PT_PAWN),
                        'n' | 'h' => (BLACK, PT_KNIGHT),
                        'b' | 'e' => (BLACK, PT_BISHOP),
                        'k' => (BLACK, PT_KING),
                        _ => return Err(format!("Invalid FEN piece '{ch}'")),
                    };
                    if f >= 9 {
                        return Err(format!("FEN rank {r} width overflow"));
                    }
                    if !valid_square_for_piece(color, pt, f, r) {
                        return Err(format!("Piece '{ch}' at invalid square ({f},{r})"));
                    }
                    let sq = (r as usize) * COLS + (f as usize);
                    board[sq] = make_pc(color, pt);
                    if pt == PT_KING {
                        if king_sq[color as usize] != 0xFF {
                            return Err(format!("Duplicate king for side {color}"));
                        }
                        king_sq[color as usize] = sq as u8;
                    }
                    counts[color as usize][pt as usize] += 1;
                    total += 1;
                    f += 1;
                }
            }
            if f != 9 {
                return Err(format!("FEN rank {r} width {f} != 9"));
            }
        }
        if total > 32 {
            return Err(format!("Too many pieces: {total}"));
        }
        for color in [WHITE, BLACK] {
            let cs = color as usize;
            if counts[cs][PT_KING as usize] != 1 || king_sq[cs] == 0xFF {
                return Err(format!("Side {color} must have exactly 1 king"));
            }
            for (pt, mx) in [
                (PT_ROOK, 2),
                (PT_ADVISOR, 2),
                (PT_CANNON, 2),
                (PT_KNIGHT, 2),
                (PT_BISHOP, 2),
                (PT_PAWN, 5),
            ] {
                if counts[cs][pt as usize] > mx {
                    return Err(format!("Piece limit exceeded for side {color} pt {pt}"));
                }
            }
        }
        if is_in_check(&board, king_sq, 1 - stm) {
            return Err("Opponent king is already in check at start position".to_string());
        }

        let key = compute_zobrist(&board, stm);
        let in_check = is_in_check(&board, king_sq, stm);
        let mut st = Self {
            board,
            king_sq,
            stm,
            rule60,
            check10: [0, 0],
            ply: ply_u64 as u16,
            key,
            in_check,
            winner_curr: None,
            hist: SmallHist::from_single(HistEntry {
                key,
                from_sq: 90,
                to_sq: 90,
                in_check,
            }),
        };
        st.winner_curr = st.compute_initial_terminal();
        Ok(st)
    }

    fn compute_initial_terminal(&mut self) -> Option<f32> {
        if self.rule60 >= 120 {
            return Some(if has_any_legal_move(&mut self.board, &mut self.king_sq, self.stm) {
                0.0
            } else {
                -1.0
            });
        }
        if let Some(draw_v) = self.check_insufficient_material() {
            return Some(draw_v);
        }
        if !has_any_legal_move(&mut self.board, &mut self.king_sq, self.stm) {
            return Some(-1.0);
        }
        None
    }

    fn check_insufficient_material(&mut self) -> Option<f32> {
        let mut counts = [[0u8; 8]; 2];
        for &pc in &self.board {
            if pc != NO_PIECE {
                counts[pc_color(pc) as usize][pc_type(pc) as usize] += 1;
            }
        }
        let pawns = counts[0][PT_PAWN as usize] + counts[1][PT_PAWN as usize];
        let rooks = counts[0][PT_ROOK as usize] + counts[1][PT_ROOK as usize];
        let knights = counts[0][PT_KNIGHT as usize] + counts[1][PT_KNIGHT as usize];
        if pawns > 0 || rooks > 0 || knights > 0 {
            return None;
        }
        let wc = counts[0][PT_CANNON as usize];
        let bc = counts[1][PT_CANNON as usize];
        let total_cannons = wc + bc;
        let wa = counts[0][PT_ADVISOR as usize];
        let ba = counts[1][PT_ADVISOR as usize];
        let wb = counts[0][PT_BISHOP as usize];
        let bb = counts[1][PT_BISHOP as usize];

        // 0 = NO_DRAW, 1 = DIRECT_DRAW, 2 = MATE_DRAW (exact Pikafish position.cpp:1350-1415)
        let level: u8 = if total_cannons == 0 {
            1
        } else if total_cannons == 1 {
            let cs = if wc == 1 { WHITE as usize } else { BLACK as usize };
            let os = 1 - cs;
            if counts[cs][PT_ADVISOR as usize] == 0 {
                let oa = counts[os][PT_ADVISOR as usize];
                let cb = counts[cs][PT_BISHOP as usize];
                if oa == 0 {
                    1
                } else if oa == 1 {
                    if cb == 0 { 1 } else { 2 }
                } else if cb == 0 {
                    2
                } else {
                    0
                }
            } else {
                0
            }
        } else if wc == 1 && bc == 1 && (wa + ba) == 0 {
            if (wb + bb) == 0 { 1 } else { 2 }
        } else {
            0
        };

        if level == 0 {
            return None;
        }
        if level == 1 {
            return Some(0.0);
        }
        let legal = generate_legal_pairs(&mut self.board, &mut self.king_sq, self.stm);
        if legal.is_empty() {
            return Some(-1.0);
        }
        let opp = 1 - self.stm;
        for (from, to) in legal {
            let sf = self.board[from];
            let st = self.board[to];
            let sk = self.king_sq[self.stm as usize];
            if pc_type(sf) == PT_KING {
                self.king_sq[self.stm as usize] = to as u8;
            }
            self.board[to] = sf;
            self.board[from] = NO_PIECE;
            let opp_has_move = has_any_legal_move(&mut self.board, &mut self.king_sq, opp);
            self.board[from] = sf;
            self.board[to] = st;
            self.king_sq[self.stm as usize] = sk;
            if !opp_has_move {
                return None;
            }
        }
        Some(0.0)
    }

    fn judge_after_move(&mut self) -> Option<f32> {
        let end = (self.rule60 as usize
            + self.check10[0].saturating_sub(10) as usize
            + self.check10[1].saturating_sub(10) as usize)
            .min(self.hist.len().saturating_sub(1));

        if end >= 4 {
            let st_idx = self.hist.len() - 1;
            let mut stp_idx = st_idx - 2;
            let mut check_them = self.hist[st_idx].in_check && self.hist[stp_idx].in_check;
            let mut check_us = self.hist[st_idx - 1].in_check && self.hist[stp_idx - 1].in_check;
            let mut cnt = 0usize;
            let mut i = 4usize;
            while i <= end {
                stp_idx -= 2;
                check_them &= self.hist[stp_idx].in_check;
                if self.hist[stp_idx].key == self.key {
                    cnt += 1;
                    if cnt == 2 {
                        let res = if !check_them && !check_us {
                            detect_chases_rollback(self, i)
                        } else if !check_us {
                            1.0
                        } else if !check_them {
                            -1.0
                        } else {
                            0.0
                        };
                        return Some(res);
                    }
                }
                if i + 1 <= end {
                    check_us &= self.hist[stp_idx - 1].in_check;
                }
                i += 2;
            }
        }

        if self.rule60 >= 120 {
            return Some(if has_any_legal_move(&mut self.board, &mut self.king_sq, self.stm) {
                0.0
            } else {
                -1.0
            });
        }
        if let Some(draw_v) = self.check_insufficient_material() {
            return Some(draw_v);
        }
        if !has_any_legal_move(&mut self.board, &mut self.king_sq, self.stm) {
            return Some(-1.0);
        }
        None
    }

    pub fn step_in_place(&mut self, action: usize) {
        let mt = get_move_table();
        let cf = mt.src[action] as usize;
        let ct = mt.dst[action] as usize;
        let from = canon_sq(cf, self.stm);
        let to = canon_sq(ct, self.stm);

        let z = zobrist();
        let mover = self.stm;
        let moved = self.board[from];
        let captured = self.board[to];
        debug_assert!(moved != NO_PIECE && pc_color(moved) == mover);

        self.key ^= z.psq[moved as usize][from] ^ z.psq[moved as usize][to] ^ z.side;
        if captured != NO_PIECE {
            self.key ^= z.psq[captured as usize][to];
        }
        self.board[to] = moved;
        self.board[from] = NO_PIECE;
        if pc_type(moved) == PT_KING {
            self.king_sq[mover as usize] = to as u8;
        }
        self.stm = 1 - mover;
        self.ply = self.ply.saturating_add(1);

        let gives_check = is_in_check(&self.board, self.king_sq, self.stm);
        let prev_in_check = self.in_check;
        self.in_check = gives_check;

        if captured != NO_PIECE {
            self.rule60 = 0;
            self.check10 = [0, 0];
            self.hist.clear();
            self.hist.push(HistEntry {
                key: self.key,
                from_sq: 90,
                to_sq: 90,
                in_check: gives_check,
            });
        } else {
            let under_limit = if !gives_check {
                true
            } else {
                self.check10[mover as usize] += 1;
                self.check10[mover as usize] <= 10
            };
            if under_limit {
                if self.check10[self.stm as usize] > 10 && prev_in_check {
                    self.check10[self.stm as usize] += 1;
                } else {
                    self.rule60 += 1;
                }
            }
            self.hist.push(HistEntry {
                key: self.key,
                from_sq: from as u8,
                to_sq: to as u8,
                in_check: gives_check,
            });
        }

        self.winner_curr = self.judge_after_move();
    }

    pub fn step_clone(&self, action: usize) -> Self {
        let mut nxt = self.clone();
        nxt.step_in_place(action);
        nxt
    }

    pub fn terminal_value(&self, max_moves: u16) -> Option<f32> {
        if self.winner_curr.is_some() {
            self.winner_curr
        } else if max_moves > 0 && self.ply >= max_moves {
            Some(0.0)
        } else {
            None
        }
    }

    pub fn has_immediate_loss_reply(&self, max_moves: u16) -> bool {
        if self.terminal_value(max_moves).is_some() {
            return false;
        }
        let mt = get_move_table();
        let mut board = self.board;
        let mut kings = self.king_sq;
        let mut found = false;
        visit_legal_moves(&mut board, &mut kings, self.stm, self.in_check, |from, to| {
            if !found {
                let pair = canon_sq(from, self.stm) * N_CELLS + canon_sq(to, self.stm);
                let action = mt.pair_to_act[pair];
                found = action >= 0
                    && self.step_clone(action as usize).terminal_value(max_moves) == Some(-1.0);
            }
        });
        found
    }

    pub fn legal_mask_into(&self, max_moves: u16, out_mask: &mut [u8]) -> usize {
        debug_assert_eq!(out_mask.len(), N_ACTIONS);
        out_mask.fill(0);
        if self.terminal_value(max_moves).is_some() {
            return 0;
        }
        let mt = get_move_table();
        let mut b = self.board;
        let mut ks = self.king_sq;
        let stm = self.stm;
        let mut cnt = 0usize;
        visit_legal_moves(&mut b, &mut ks, stm, self.in_check, |from, to| {
            let cf = canon_sq(from, stm);
            let ct = canon_sq(to, stm);
            let act = mt.pair_to_act[cf * N_CELLS + ct];
            if act >= 0 {
                let idx = act as usize;
                if out_mask[idx] == 0 {
                    out_mask[idx] = 1;
                    cnt += 1;
                }
            }
        });
        cnt
    }

    /// Universal 1-ply terminal-rule admissibility mask D(s) for M=1 fast moves and e1 evaluation:
    /// - If any legal action wins immediately (child terminal_value < -0.5), keep only wins.
    /// - Else if any legal action does not lose immediately (child terminal_value <= 0.5 or None), keep non-losses.
    /// - Else (every legal action loses immediately in 1 ply), keep all legal actions.
    pub fn admissible_fast_mask_into(
        &self,
        max_moves: u16,
        legal_mask: &[u8],
        out_mask: &mut [u8],
    ) -> usize {
        debug_assert_eq!(legal_mask.len(), N_ACTIONS);
        debug_assert_eq!(out_mask.len(), N_ACTIONS);
        let legal_cnt = legal_mask.iter().filter(|&&m| m != 0).count();
        if legal_cnt <= 1 {
            out_mask.copy_from_slice(legal_mask);
            return legal_cnt;
        }
        out_mask.fill(0);
        let mut wins = Vec::new();
        let mut safe = Vec::with_capacity(legal_cnt);
        for (a, &m) in legal_mask.iter().enumerate() {
            if m == 0 {
                continue;
            }
            match self.step_clone(a).terminal_value(max_moves) {
                Some(tv) if tv < -0.5 => wins.push(a),
                Some(tv) if tv > 0.5 => {}
                _ => safe.push(a),
            }
        }
        if !wins.is_empty() {
            for &a in &wins {
                out_mask[a] = 1;
            }
            wins.len()
        } else if !safe.is_empty() {
            for &a in &safe {
                out_mask[a] = 1;
            }
            safe.len()
        } else {
            out_mask.copy_from_slice(legal_mask);
            legal_cnt
        }
    }

    pub fn legal_actions(&self, max_moves: u16) -> Vec<usize> {
        if self.terminal_value(max_moves).is_some() {
            return Vec::new();
        }
        let mt = get_move_table();
        let mut b = self.board;
        let mut ks = self.king_sq;
        let stm = self.stm;
        let mut acts = Vec::with_capacity(64);
        visit_legal_moves(&mut b, &mut ks, stm, self.in_check, |from, to| {
            let cf = canon_sq(from, stm);
            let ct = canon_sq(to, stm);
            let act = mt.pair_to_act[cf * N_CELLS + ct];
            if act >= 0 {
                acts.push(act as usize);
            }
        });
        acts.sort_unstable();
        acts
    }

    pub fn encode_and_legal_into(
        &self,
        max_moves: u16,
        out_tokens: &mut [u8],
        out_mask: &mut [u8],
        out_acts: &mut Vec<usize>,
    ) -> usize {
        self.encode_tokens_into(out_tokens);
        debug_assert_eq!(out_mask.len(), N_ACTIONS);
        out_mask.fill(0);
        out_acts.clear();
        if self.terminal_value(max_moves).is_some() {
            return 0;
        }
        let mt = get_move_table();
        let mut b = self.board;
        let mut ks = self.king_sq;
        let stm = self.stm;
        visit_legal_moves(&mut b, &mut ks, stm, self.in_check, |from, to| {
            let cf = canon_sq(from, stm);
            let ct = canon_sq(to, stm);
            let act = mt.pair_to_act[cf * N_CELLS + ct];
            if act >= 0 {
                let idx = act as usize;
                if out_mask[idx] == 0 {
                    out_mask[idx] = 1;
                    out_acts.push(idx);
                }
            }
        });
        out_acts.sort_unstable();
        out_acts.len()
    }

    pub fn is_legal_action(&self, action: usize) -> bool {
        if self.winner_curr.is_some() || action >= N_ACTIONS {
            return false;
        }
        let mt = get_move_table();
        let from = canon_sq(mt.src[action] as usize, self.stm);
        let to = canon_sq(mt.dst[action] as usize, self.stm);
        let pc = self.board[from];
        if pc == NO_PIECE || pc_color(pc) != self.stm {
            return false;
        }
        let mut targets = [0usize; 32];
        let mut n_targets = 0usize;
        push_pseudo_attacks_stack(&self.board, from, &mut targets, &mut n_targets);
        if !targets[..n_targets].contains(&to) {
            return false;
        }
        let mut b = self.board;
        let mut ks = self.king_sq;
        move_is_safe(&mut b, &mut ks, self.stm, from, to)
    }

    pub fn encode_tokens_into(&self, out: &mut [u8]) {
        debug_assert_eq!(out.len(), N_CELLS);
        for abs_sq in 0..N_CELLS {
            let csq = canon_sq(abs_sq, self.stm);
            let pc = self.board[abs_sq];
            out[csq] = if pc == NO_PIECE {
                0
            } else if pc_color(pc) == self.stm {
                pc_type(pc)
            } else {
                7 + pc_type(pc)
            };
        }
    }

    pub fn encode_terminal_field_pair(&self, out_even: &mut [u8], out_odd: &mut [u8]) {
        debug_assert_eq!(out_even.len(), N_CELLS);
        debug_assert_eq!(out_odd.len(), N_CELLS);
        for abs_sq in 0..N_CELLS {
            let csq = canon_sq(abs_sq, self.stm);
            let pc = self.board[abs_sq];
            if pc == NO_PIECE {
                out_even[csq] = 0;
                out_odd[N_CELLS - 1 - csq] = 0;
            } else if pc_color(pc) == self.stm {
                out_even[csq] = 1;
                out_odd[N_CELLS - 1 - csq] = 2;
            } else {
                out_even[csq] = 2;
                out_odd[N_CELLS - 1 - csq] = 1;
            }
        }
    }

    pub fn uci_to_action(&self, uci: &str) -> Result<usize, String> {
        let b = uci.as_bytes();
        if b.len() != 4 {
            return Err(format!("Invalid UCI move '{uci}'"));
        }
        let ff = (b[0] as i32) - ('a' as i32);
        let fr = (b[1] as i32) - ('0' as i32);
        let tf = (b[2] as i32) - ('a' as i32);
        let tr = (b[3] as i32) - ('0' as i32);
        if !(0..9).contains(&ff) || !(0..10).contains(&fr) || !(0..9).contains(&tf) || !(0..10).contains(&tr) {
            return Err(format!("UCI coordinates out of range: '{uci}'"));
        }
        let from = (fr as usize) * COLS + (ff as usize);
        let to = (tr as usize) * COLS + (tf as usize);
        let cf = canon_sq(from, self.stm);
        let ct = canon_sq(to, self.stm);
        let mt = get_move_table();
        let act = mt.pair_to_act[cf * N_CELLS + ct];
        if act < 0 {
            return Err(format!("Move '{uci}' not in Xiangqi action table"));
        }
        Ok(act as usize)
    }

    pub fn action_to_uci(&self, action: usize) -> Result<String, String> {
        let mt = get_move_table();
        if action >= mt.src.len() {
            return Err(format!("Action index out of range: {action}"));
        }
        let from = canon_sq(mt.src[action] as usize, self.stm);
        let to = canon_sq(mt.dst[action] as usize, self.stm);
        let mut s = String::with_capacity(4);
        s.push((b'a' + (from % COLS) as u8) as char);
        s.push((b'0' + (from / COLS) as u8) as char);
        s.push((b'a' + (to % COLS) as u8) as char);
        s.push((b'0' + (to / COLS) as u8) as char);
        Ok(s)
    }

    pub fn perft(&self, depth: u8) -> u64 {
        if depth == 0 {
            return 1;
        }
        let mut b = self.board;
        let mut ks = self.king_sq;
        let pairs = generate_legal_pairs(&mut b, &mut ks, self.stm);
        if depth == 1 {
            return pairs.len() as u64;
        }
        let mut nodes = 0u64;
        for (from, to) in pairs {
            let sf = b[from];
            let st = b[to];
            let sk = ks[self.stm as usize];
            if pc_type(sf) == PT_KING {
                ks[self.stm as usize] = to as u8;
            }
            b[to] = sf;
            b[from] = NO_PIECE;
            nodes += perft_rec(&mut b, &mut ks, 1 - self.stm, depth - 1);
            b[from] = sf;
            b[to] = st;
            ks[self.stm as usize] = sk;
        }
        nodes
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        // Magic "XQ01" (4) + board (90) + king_sq (2) + stm (1) + in_check (1) +
        // rule60 (2) + check10[0..2] (4) + ply (2) + key (8) + winner_flag (1) + winner (4) +
        // hist_len (2) + hist entries * (key: 8, from: 1, to: 1, in_check: 1)
        let mut out = Vec::with_capacity(121 + self.hist.len() * 11);
        out.extend_from_slice(b"XQ01");
        out.extend_from_slice(&self.board);
        out.extend_from_slice(&self.king_sq);
        out.push(self.stm);
        out.push(self.in_check as u8);
        out.extend_from_slice(&self.rule60.to_le_bytes());
        out.extend_from_slice(&self.check10[0].to_le_bytes());
        out.extend_from_slice(&self.check10[1].to_le_bytes());
        out.extend_from_slice(&self.ply.to_le_bytes());
        out.extend_from_slice(&self.key.to_le_bytes());
        match self.winner_curr {
            Some(v) => {
                out.push(1);
                out.extend_from_slice(&v.to_le_bytes());
            }
            None => {
                out.push(0);
                out.extend_from_slice(&0.0f32.to_le_bytes());
            }
        }
        let hlen = self.hist.len() as u16;
        out.extend_from_slice(&hlen.to_le_bytes());
        for h in self.hist.iter() {
            out.extend_from_slice(&h.key.to_le_bytes());
            out.push(h.from_sq);
            out.push(h.to_sq);
            out.push(h.in_check as u8);
        }
        out
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() < 121 || &data[0..4] != b"XQ01" {
            return Err("Invalid serialized XiangqiState header".to_string());
        }
        let mut board = [NO_PIECE; N_CELLS];
        board.copy_from_slice(&data[4..94]);
        let king_sq = [data[94], data[95]];
        let stm = data[96];
        let in_check = data[97] != 0;
        let rule60 = u16::from_le_bytes([data[98], data[99]]);
        let c0 = u16::from_le_bytes([data[100], data[101]]);
        let c1 = u16::from_le_bytes([data[102], data[103]]);
        let ply = u16::from_le_bytes([data[104], data[105]]);
        let key = u64::from_le_bytes(data[106..114].try_into().unwrap());
        let w_flag = data[114];
        let w_val = f32::from_le_bytes(data[115..119].try_into().unwrap());
        let winner_curr = if w_flag != 0 { Some(w_val) } else { None };
        let hlen = u16::from_le_bytes([data[119], data[120]]) as usize;
        let expected_len = 121 + hlen * 11;
        if data.len() != expected_len || hlen == 0 {
            return Err(format!("Corrupt XiangqiState payload len {} vs {}", data.len(), expected_len));
        }
        let mut hist = Vec::with_capacity(hlen);
        let mut off = 121usize;
        for _ in 0..hlen {
            let hk = u64::from_le_bytes(data[off..off + 8].try_into().unwrap());
            let from_sq = data[off + 8];
            let to_sq = data[off + 9];
            let hc = data[off + 10] != 0;
            hist.push(HistEntry {
                key: hk,
                from_sq,
                to_sq,
                in_check: hc,
            });
            off += 11;
        }
        if stm > BLACK || w_flag > 1 {
            return Err("Invalid stm or terminal flag in XiangqiState".to_string());
        }
        if (king_sq[WHITE as usize] as usize) >= N_CELLS
            || (king_sq[BLACK as usize] as usize) >= N_CELLS
            || board[king_sq[WHITE as usize] as usize] != make_pc(WHITE, PT_KING)
            || board[king_sq[BLACK as usize] as usize] != make_pc(BLACK, PT_KING)
        {
            return Err("Corrupt king_sq in XiangqiState".to_string());
        }
        let expected_key = compute_zobrist(&board, stm);
        if key != expected_key || hist.last().map(|h| h.key) != Some(key) {
            return Err("Corrupt Zobrist key or history tail in XiangqiState".to_string());
        }
        let actual_check = is_in_check(&board, king_sq, stm);
        if in_check != actual_check || hist.last().map(|h| h.in_check) != Some(actual_check) {
            return Err("Corrupt in_check flag in XiangqiState".to_string());
        }
        let mut st = Self {
            board,
            king_sq,
            stm,
            rule60,
            check10: [c0, c1],
            ply,
            key,
            in_check,
            winner_curr,
            hist: SmallHist::from_vec(hist),
        };
        if let Some(wv) = winner_curr {
            if !wv.is_finite() || (wv != -1.0 && wv != 0.0 && wv != 1.0) {
                return Err(format!("Invalid winner value {wv} in XiangqiState"));
            }
            if st.judge_after_move() != Some(wv) {
                return Err("Corrupt XiangqiState terminal flag".to_string());
            }
        }
        Ok(st)
    }
}

fn perft_rec(board: &mut [u8; N_CELLS], king_sq: &mut [u8; 2], stm: u8, depth: u8) -> u64 {
    let pairs = generate_legal_pairs(board, king_sq, stm);
    if depth <= 1 {
        return pairs.len() as u64;
    }
    let mut nodes = 0u64;
    for (from, to) in pairs {
        let sf = board[from];
        let st = board[to];
        let sk = king_sq[stm as usize];
        if pc_type(sf) == PT_KING {
            king_sq[stm as usize] = to as u8;
        }
        board[to] = sf;
        board[from] = NO_PIECE;
        nodes += perft_rec(board, king_sq, 1 - stm, depth - 1);
        board[from] = sf;
        board[to] = st;
        king_sq[stm as usize] = sk;
    }
    nodes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_move_table_size_and_startpos_perft() {
        let mt = get_move_table();
        assert_eq!(mt.src.len(), N_ACTIONS);
        let s = XiangqiState::initial();
        assert_eq!(s.perft(1), 44);
        assert_eq!(s.perft(2), 1920);
        assert_eq!(s.perft(3), 79666);
        assert_eq!(s.perft(4), 3290240);
    }

    #[test]
    fn test_immediate_loss_reply_includes_stalemate() {
        for (fen, reply, in_check) in [
            ("3k5/9/9/9/9/9/9/9/r8/rR2K4 b - - 0 1", "a0b0", true),
            ("4k4/9/9/9/9/9/9/1r7/9/3K5 b - - 0 1", "b2b1", false),
        ] {
            let state = XiangqiState::from_fen(fen).unwrap();
            let action = state.uci_to_action(reply).unwrap();
            assert!(state.is_legal_action(action));
            let end = state.step_clone(action);
            assert_eq!(end.in_check, in_check);
            assert_eq!(end.terminal_value(0), Some(-1.0));
            assert!(state.has_immediate_loss_reply(0));
            assert!(!end.has_immediate_loss_reply(0));
            assert!(!state.has_immediate_loss_reply(state.ply));
        }
        assert!(!XiangqiState::initial().has_immediate_loss_reply(0));
    }

    #[test]
    fn test_bytes_roundtrip_and_canonical_flip_alignment() {
        let mut s = XiangqiState::initial();
        let a = s.uci_to_action("h2e2").unwrap();
        assert_eq!(s.action_to_uci(a).unwrap(), "h2e2");
        let s2 = s.step_clone(a);
        let raw = s2.to_bytes();
        let s2_back = XiangqiState::from_bytes(&raw).unwrap();
        assert_eq!(s2_back.board, s2.board);
        assert_eq!(s2_back.key, s2.key);
        assert_eq!(s2_back.hist, s2.hist);

        let mut f_even = [0u8; N_CELLS];
        let mut f_odd = [0u8; N_CELLS];
        s2.encode_terminal_field_pair(&mut f_even, &mut f_odd);
        // s2 has BLACK to move; s had WHITE to move. f_odd[sq] must align with s's own/opp after 180-deg flip!
        let mut tok_s = [0u8; N_CELLS];
        s.encode_tokens_into(&mut tok_s);
        let a_s2_canon_e2 = canon_sq(2 * 9 + 4, WHITE); // e2 = (2,4) in WHITE frame
        assert_eq!(f_odd[a_s2_canon_e2], 1); // Red moved cannon from h2 to e2: Red was stm at s!
        assert_eq!(f_odd[2 * 9 + 7], 0); // h2 is empty in s2
        s.step_in_place(a);
        assert_eq!(s.key, s2.key);
    }

    #[test]
    fn test_rule60_check10_and_insufficient_material() {
        // K vs K -> direct draw (put kings on different files to avoid flying general)
        let kvk = XiangqiState::from_fen("3k5/9/9/9/9/9/9/9/9/4K4 w - - 0 1").unwrap();
        assert_eq!(kvk.terminal_value(400), Some(0.0));

        // 1 cannon + 0 advisors vs 2 advisors (MATE_DRAW with no mate-in-1) -> draw
        let kc_kaa_nomate = XiangqiState::from_fen("4k4/4a4/3a5/9/9/9/9/9/9/4K1C2 w - - 0 1").unwrap();
        assert_eq!(kc_kaa_nomate.terminal_value(400), Some(0.0));

        let rule60_draw = XiangqiState::from_fen("3k5/9/9/9/9/5R3/9/9/9/4K4 w - - 119 1").unwrap();
        let m = rule60_draw.uci_to_action("f4g4").unwrap();
        let end60 = rule60_draw.step_clone(m);
        assert_eq!(end60.rule60, 120);
        assert_eq!(end60.terminal_value(400), Some(0.0));
    }

    #[test]
    fn test_fen_fullmove_u16_bounds() {
        let s_w = XiangqiState::from_fen(
            "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 32768",
        )
        .unwrap();
        assert_eq!(s_w.ply, 65534);
        let s_b = XiangqiState::from_fen(
            "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR b - - 0 32768",
        )
        .unwrap();
        assert_eq!(s_b.ply, 65535);
        assert!(XiangqiState::from_fen(
            "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 32769",
        )
        .is_err());
    }

    #[test]
    fn test_fast_movegen_matches_reference_20k() {
        let mt = get_move_table();
        let mut rng = 0x1234_5678_9abc_def0u64;
        // Start with tricky canonical pins: double cannon batteries, knight saddle pins, flying general.
        let tricky_fens = [
            "4k4/9/4c4/9/4R4/9/9/4C4/9/4K4 w - - 0 1",
            "3k5/4c4/4R4/9/4c4/9/9/3nN4/4A4/4K4 w - - 0 1",
            "4k4/9/9/4C4/4P4/9/9/9/8p/4K4 w - - 0 1",
            "4k4/9/9/4c4/9/P8/9/9/4K4/9 w - - 0 1",
            "4k4/9/4c4/4c4/9/4P4/9/9/9/4K4 w - - 0 1",
        ];
        for fen in tricky_fens {
            let s = XiangqiState::from_fen(fen).unwrap();
            let mut b = s.board;
            let mut ks = s.king_sq;
            let mut expected: Vec<usize> = generate_legal_pairs(&mut b, &mut ks, s.stm)
                .into_iter()
                .map(|(f, t)| mt.pair_to_act[canon_sq(f, s.stm) * N_CELLS + canon_sq(t, s.stm)] as usize)
                .collect();
            expected.sort_unstable();
            assert_eq!(s.legal_actions(0), expected, "tricky fen mismatch: {fen}");
        }

        let mut tested = 0usize;
        let mut s = XiangqiState::initial();
        let mut msk = [0u8; N_ACTIONS];
        let mut tok = [0u8; N_CELLS];
        let mut single_acts = Vec::new();
        while tested < 20_000 {
            if s.terminal_value(400).is_some() || s.ply > 120 {
                s = XiangqiState::initial();
            }
            let mut b = s.board;
            let mut ks = s.king_sq;
            let mut expected: Vec<usize> = generate_legal_pairs(&mut b, &mut ks, s.stm)
                .into_iter()
                .map(|(f, t)| mt.pair_to_act[canon_sq(f, s.stm) * N_CELLS + canon_sq(t, s.stm)] as usize)
                .collect();
            expected.sort_unstable();

            let fast_acts = s.legal_actions(400);
            assert_eq!(fast_acts, expected, "legal_actions mismatch at tested={tested}");

            let n_m = s.legal_mask_into(400, &mut msk);
            assert_eq!(n_m, expected.len());
            for (i, &v) in msk.iter().enumerate() {
                assert_eq!(v != 0, expected.binary_search(&i).is_ok());
            }

            let n_e = s.encode_and_legal_into(400, &mut tok, &mut msk, &mut single_acts);
            assert_eq!(n_e, expected.len());
            assert_eq!(single_acts, expected);

            tested += 1;
            if fast_acts.is_empty() {
                s = XiangqiState::initial();
                continue;
            }
            let r = splitmix64(&mut rng) as usize;
            let act = fast_acts[r % fast_acts.len()];
            assert!(s.is_legal_action(act));
            s.step_in_place(act);
        }
    }

    #[test]
    fn from_bytes_rejects_corrupt_in_check_flag() {
        let s = XiangqiState::from_fen("3k5/9/9/9/9/9/9/4r4/9/R3K4 w - - 0 1").unwrap();
        assert!(s.in_check);
        let mut bytes = s.to_bytes();
        bytes[97] = 0; // flip in_check byte to false
        let err = XiangqiState::from_bytes(&bytes).unwrap_err();
        assert!(err.contains("in_check"), "{err}");
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn small_hist_clear_invalidates_old_indices() {
        let mut h = SmallHist::from_vec(Vec::new());
        for k in 0..24u64 {
            h.push(HistEntry {
                key: k,
                from_sq: 0,
                to_sq: 1,
                in_check: false,
            });
        }
        assert_eq!(h.len(), 24);
        h.clear();
        assert_eq!(h.len(), 0);
        let _ = h[0];
    }

    #[test]
    fn admissible_fast_mask_filters_forfeit_and_takes_1ply_wins() {
        // 1) Official Pikafish repetition case #4: avoidable 3rd-repetition self-forfeit (`d3a3`) is excluded
        // while all safe alternatives remain admissible.
        let mut s = XiangqiState::from_fen("5k3/9/9/9/2p6/2r6/C8/N2NB4/9/C3K4 b - - 0 1").unwrap();
        for uci in ["c4a4", "a3d3", "a4c4", "d3a3", "c4a4", "a3d3", "a4c4"] {
            let a = s.uci_to_action(uci).unwrap();
            s.step_in_place(a);
        }
        let forfeit = s.uci_to_action("d3a3").unwrap();
        assert_eq!(s.step_clone(forfeit).terminal_value(400), Some(1.0));
        let mut legal = [0u8; N_ACTIONS];
        let mut adm = [0u8; N_ACTIONS];
        let n_legal = s.legal_mask_into(400, &mut legal);
        let n_adm = s.admissible_fast_mask_into(400, &legal, &mut adm);
        assert!(n_legal > 2);
        assert_eq!(adm[forfeit], 0, "1-ply self-forfeit must be filtered out");
        assert_eq!(n_adm, n_legal - 1);

        // 2) Opponent perpetual-check violation lets Black close the 3rd repetition for an immediate 1-ply win
        // even when Black also has a legal blocking move (`f7e8`).
        let mut s_win = XiangqiState::from_fen("3k5/9/5a3/9/9/9/9/9/4R4/5K3 w - - 0 1").unwrap();
        for uci in ["e1d1", "d9e9", "d1e1", "e9d9", "e1d1", "d9e9", "d1e1"] {
            let a = s_win.uci_to_action(uci).unwrap();
            s_win.step_in_place(a);
        }
        let claim = s_win.uci_to_action("e9d9").unwrap();
        assert_eq!(s_win.step_clone(claim).terminal_value(400), Some(-1.0));
        let n_legal_w = s_win.legal_mask_into(400, &mut legal);
        let n_adm_w = s_win.admissible_fast_mask_into(400, &legal, &mut adm);
        assert!(n_legal_w > 1);
        assert_eq!(n_adm_w, 1);
        assert_eq!(adm[claim], 1, "1-ply repetition win must be selected");

        // 3) Mate-in-1 selects only mating moves (a8 rook cuts off rank 8, b1b9 mates d9).
        let s_mate = XiangqiState::from_fen("3k5/R8/9/9/9/9/9/9/1R7/5K3 w - - 0 1").unwrap();
        let mate_mv = s_mate.uci_to_action("b1b9").unwrap();
        assert_eq!(s_mate.step_clone(mate_mv).terminal_value(400), Some(-1.0));
        let _ = s_mate.legal_mask_into(400, &mut legal);
        let n_adm_m = s_mate.admissible_fast_mask_into(400, &legal, &mut adm);
        assert!(n_adm_m >= 1);
        assert_eq!(adm[mate_mv], 1);
        for (a, &m) in adm.iter().enumerate() {
            if m != 0 {
                assert_eq!(s_mate.step_clone(a).terminal_value(400), Some(-1.0));
            }
        }

        // 4) Draw at ply == max_moves - 1 remains admissible (not filtered as loss).
        let s_draw = XiangqiState::initial();
        let n_legal_d = s_draw.legal_mask_into(1, &mut legal);
        let n_adm_d = s_draw.admissible_fast_mask_into(1, &legal, &mut adm);
        assert_eq!(n_adm_d, n_legal_d);
        assert_eq!(adm, legal);
    }
}