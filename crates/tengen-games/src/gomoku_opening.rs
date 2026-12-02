//! Native Rust support for all 7 professional Gomoku/Renju opening rules:
//! FreeOpen, Swap1, Swap2, RIF (26 canonical openings), Yamaguchi, Soosorv-8, Taraguchi-10.

use crate::gomoku15::{COLS, Gomoku15State, N_CELLS, ROWS};

pub const OP_FREEOPEN: u8 = 0;
pub const OP_SWAP1: u8 = 1;
pub const OP_SWAP2: u8 = 2;
pub const OP_RIF: u8 = 3;
pub const OP_YAMAGUCHI: u8 = 4;
pub const OP_SOOSORV8: u8 = 5;
pub const OP_TARAGUCHI10: u8 = 6;

#[inline]
const fn rc(r: usize, c: usize) -> usize {
    r * COLS + c
}

/// Canonical 26 RIF 3-ply Renju openings around center H8=(7,7):
/// - First 13: Direct openings (W2=(6,7), B3 in symmetric half of 5x5 central box)
/// - Next 13: Indirect openings (W2=(6,8), B3 in symmetric half of 5x5 central box)
/// Together these form the complete quotient of 3-ply (1x1, 3x3, 5x5) openings modulo D4.
pub fn canonical_rif_26_openings() -> Vec<[usize; 3]> {
    let b1 = rc(7, 7);
    let mut out = Vec::with_capacity(26);

    // 13 Direct openings: W2 at (6, 7), mirror symmetry across c=7
    let w2_dir = rc(6, 7);
    for r in 5..=9 {
        for c in 7..=9 {
            let b3 = rc(r, c);
            if b3 == b1 || b3 == w2_dir {
                continue;
            }
            out.push([b1, w2_dir, b3]);
        }
    }

    // 13 Indirect openings: W2 at (6, 8), diagonal symmetry across r + c = 14
    let w2_ind = rc(6, 8);
    for r in 5..=9 {
        for c in 5..=9 {
            if r + c < 14 {
                continue;
            }
            let b3 = rc(r, c);
            if b3 == b1 || b3 == w2_ind {
                continue;
            }
            out.push([b1, w2_ind, b3]);
        }
    }

    debug_assert_eq!(out.len(), 26);
    out
}

/// Legal squares inside the `(2*radius + 1) x (2*radius + 1)` central box around (7, 7),
/// excluding occupied stones and (in Renju Black turn) forbidden points.
pub fn legal_moves_in_center_box(st: &Gomoku15State, radius: usize) -> Vec<usize> {
    let center_r = (ROWS / 2) as isize;
    let center_c = (COLS / 2) as isize;
    let rad = radius as isize;
    let mut cands = Vec::new();
    let mut mask = [0u8; N_CELLS];
    let _ = st.legal_mask_into(&mut mask);
    for sq in 0..N_CELLS {
        if mask[sq] == 0 {
            continue;
        }
        let r = (sq / COLS) as isize;
        let c = (sq % COLS) as isize;
        if (r - center_r).abs() <= rad && (c - center_c).abs() <= rad {
            cands.push(sq);
        }
    }
    cands
}

/// Central box radius constraint per opening rule & ply (0-indexed ply before move).
/// Returns `Some(radius)` when constrained, or `None` when unrestricted across board.
pub fn opening_box_radius(op_rule: u8, ply: usize) -> Option<usize> {
    match op_rule {
        OP_RIF | OP_YAMAGUCHI | OP_SOOSORV8 => match ply {
            0 => Some(0), // 1x1 center
            1 => Some(1), // 3x3
            2 => Some(2), // 5x5
            _ => None,
        },
        OP_TARAGUCHI10 => match ply {
            0 => Some(0), // 1x1
            1 => Some(1), // 3x3
            2 => Some(2), // 5x5
            3 => Some(3), // 7x7
            // Move 5+: 10-option branch allows ANY square across the full 15x15 board (single-move 9x9 uses explicit radius=4)
            _ => None,
        },
        _ => None,
    }
}

/// Legal symmetry-distinct candidates for opening step `ply` under `op_rule`.
pub fn legal_opening_candidates(st: &Gomoku15State, op_rule: u8, dedup_sym: bool) -> Vec<usize> {
    let cands = match opening_box_radius(op_rule, st.ply as usize) {
        Some(rad) => legal_moves_in_center_box(st, rad),
        None => st.legal_actions(),
    };
    if dedup_sym {
        st.filter_symmetry_moves(&cands)
    } else {
        cands
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gomoku15::RULE_RENJU;

    #[test]
    fn test_rif_26_distinct_and_valid() {
        let ops = canonical_rif_26_openings();
        assert_eq!(ops.len(), 26);
        let mut keys = std::collections::HashSet::new();
        for op in &ops {
            let st = Gomoku15State::from_moves(RULE_RENJU, op).unwrap();
            assert_eq!(st.ply, 3);
            assert!(st.terminal_value().is_none());
            // Canonicalize board stones under all 8 D4 transforms
            let mut best = [0u8; N_CELLS];
            let mut first = true;
            for g in 0..8 {
                let mut cur = [0u8; N_CELLS];
                for sq in 0..N_CELLS {
                    cur[Gomoku15State::d4_transform_sq(sq, g)] = st.stones[sq];
                }
                if first || cur < best {
                    best = cur;
                    first = false;
                }
            }
            keys.insert(best);
        }
        assert_eq!(keys.len(), 26, "all 26 RIF openings must be D4-distinct");
    }

    #[test]
    fn test_taraguchi_box_counts() {
        let s0 = Gomoku15State::initial_with_rule(RULE_RENJU);
        assert_eq!(legal_opening_candidates(&s0, OP_TARAGUCHI10, false), vec![rc(7, 7)]);
        let s1 = s0.step_clone(rc(7, 7));
        assert_eq!(legal_opening_candidates(&s1, OP_TARAGUCHI10, false).len(), 8);
        assert_eq!(legal_opening_candidates(&s1, OP_TARAGUCHI10, true).len(), 2);
        let s2 = s1.step_clone(rc(6, 7));
        assert_eq!(legal_opening_candidates(&s2, OP_TARAGUCHI10, false).len(), 23);
        assert_eq!(legal_opening_candidates(&s2, OP_TARAGUCHI10, true).len(), 13);
        let s4 = Gomoku15State::from_moves(RULE_RENJU, &[112, 97, 80, 160]).unwrap();
        let c4 = legal_opening_candidates(&s4, OP_TARAGUCHI10, false);
        assert!(c4.contains(&0), "Taraguchi-10 ply=4 must allow full-board candidate 0");
        assert_eq!(legal_moves_in_center_box(&s4, 4).len(), 77);
    }
}
