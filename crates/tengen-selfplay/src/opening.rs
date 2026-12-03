use super::{encode, sample, Evaluator, Game, Slot, LIMIT};
use anyhow::{Context, Result};
use fastrand::Rng;
use tengen_games::{GameKind, GameState};
use tengen_infer::Batch;

struct Entry {
    prefix: Vec<u16>,
    regret: f64,
    added: u64,
}

#[derive(Default)]
pub struct RegretPool {
    entries: Vec<Entry>,
    cursor: usize,
    sequence: u64,
}

impl RegretPool {
    fn add(&mut self, prefix: &[u16], regret: f64) {
        self.sequence += 1;
        let entry = || Entry {
            prefix: prefix.to_vec(),
            regret,
            added: self.sequence,
        };
        if self.entries.len() < 4096 {
            self.entries.push(entry());
            return;
        }
        let score = |i: usize| {
            let e = &self.entries[i];
            if self.sequence - e.added > 32768 {
                -1.0
            } else {
                e.regret
            }
        };
        let idx = (0..8)
            .map(|j| (self.cursor + j) % 4096)
            .min_by(|a, b| score(*a).total_cmp(&score(*b)))
            .unwrap();
        self.cursor = (self.cursor + 8) % 4096;
        if regret > score(idx) {
            self.entries[idx] = entry();
        }
    }

    pub(super) fn finished(&mut self, g: &Game) {
        let n = g.steps.len();
        if n < 4 {
            return;
        }
        for (t, s) in g.steps[..n - 2].iter().enumerate() {
            let ply = g.start + t;
            if ply < 4 {
                continue;
            }
            let result = f64::from(if (n - t) % 2 == 0 {
                g.result
            } else {
                -g.result
            });
            let raw = f64::from(s.raw);
            let regret = (result - raw).abs()
                + if s.full {
                    0.5 * (f64::from(s.value) - raw).abs()
                } else {
                    0.0
                };
            if regret >= 0.35 {
                self.add(&g.moves[..ply], regret);
            }
        }
    }

    fn restart(&mut self, rng: &mut Rng) -> Option<Vec<u16>> {
        if self.entries.len() < 32 || rng.f64() >= 0.15 {
            return None;
        }
        let weights: Vec<_> = self
            .entries
            .iter()
            .map(|e| {
                if self.sequence - e.added <= 32768 {
                    e.regret.max(1e-6)
                } else {
                    0.
                }
            })
            .collect();
        let i = sample(weights.iter().copied(), rng)?;
        self.entries[i].regret *= 0.5;
        Some(self.entries[i].prefix.clone())
    }
}

type Candidate = (usize, GameState);

fn prepare(pool: &mut RegretPool, rng: &mut Rng) -> (Slot, Vec<Candidate>) {
    let mut state = GameState::initial(GameKind::Xiangqi);
    let mut moves = Vec::new();
    let mut candidates = Vec::new();
    let source = if let Some(prefix) = pool.restart(rng) {
        for &action in &prefix {
            state.step_in_place(action as usize);
        }
        moves = prefix;
        4
    } else {
        let u = rng.f64();
        if u < 0.5 {
            let balanced = u < 0.35;
            let length = rng.usize(1..=2);
            for _ in 0..length - usize::from(balanced) {
                let legal = state.legal_actions(LIMIT);
                let a = legal[rng.usize(..legal.len())];
                let next = state.step_tree(a);
                if next.terminal_value(LIMIT, 7.).is_some() {
                    break;
                }
                moves.push(a as u16);
                state = next;
            }
            if balanced {
                let mut legal = state.legal_actions(LIMIT);
                rng.shuffle(&mut legal);
                candidates = legal
                    .into_iter()
                    .take(8)
                    .map(|a| (a, state.step_tree(a)))
                    .filter(|(_, s)| s.terminal_value(LIMIT, 7.).is_none())
                    .collect();
                2
            } else {
                u8::from(!moves.is_empty())
            }
        } else {
            0
        }
    };
    let start = moves.len();
    (
        Slot {
            state,
            game: Game {
                source,
                start,
                moves,
                rounds: vec![-1; start],
                steps: Vec::new(),
                result: 0,
            },
        },
        candidates,
    )
}

pub(super) fn cohort(
    count: usize,
    pool: &mut RegretPool,
    model: &mut Evaluator,
    round: i64,
    rng: &mut Rng,
) -> Result<(Vec<Slot>, usize)> {
    let openings: Vec<_> = (0..count).map(|_| prepare(pool, rng)).collect();
    let candidates: Vec<_> = openings
        .iter()
        .filter(|(_, c)| c.len() > 1)
        .flat_map(|(_, c)| c.iter().map(|(_, s)| s))
        .collect();
    let cost = candidates.len();
    let mut weights = Vec::with_capacity(cost);
    for chunk in candidates.chunks(super::MAX_INFERENCE_BATCH) {
        let (tokens, legal) = encode(chunk);
        let out = model.run(
            &Batch {
                n: chunk.len(),
                tokens: &tokens,
                legal: &legal,
            },
            1.,
            "opening",
        )?;
        weights.extend(
            out.value
                .iter()
                .zip(out.draw)
                .map(|(v, d)| (-(v.abs() + 0.30 * d) / 0.15).exp() as f64),
        );
    }
    let mut offset = 0;
    let mut slots = Vec::with_capacity(count);
    for (mut slot, candidates) in openings {
        let n = candidates.len();
        let index = if n > 1 {
            let w = &weights[offset..offset + n];
            offset += n;
            let total: f64 = w.iter().sum();
            sample(w.iter().map(|w| 0.85 * w / total + 0.15 / n as f64), rng)
                .context("device_self_check_failed invalid opening probabilities")?
        } else {
            0
        };
        if let Some((action, state)) = candidates.into_iter().nth(index) {
            slot.state = state;
            slot.game.moves.push(action as u16);
            slot.game.rounds.push(if n > 1 { round } else { -1 });
            slot.game.start += 1;
        }
        slots.push(slot);
    }
    Ok((slots, cost))
}
