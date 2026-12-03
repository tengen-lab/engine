use super::{encode, sample, Game, Slot, LIMIT};
use anyhow::Result;
use fastrand::Rng;
use tengen_games::{GameKind, GameState};
use tengen_infer::{Batch, Inference};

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

pub(super) fn open(
    pool: &mut RegretPool,
    model: &mut dyn Inference,
    round: i64,
    rng: &mut Rng,
) -> Result<(Slot, usize)> {
    let mut state = GameState::initial(GameKind::Xiangqi);
    let mut moves = Vec::new();
    let mut cost = 0;
    let source = if let Some(prefix) = pool.restart(rng) {
        for &action in &prefix {
            state.step_in_place(action as usize);
        }
        moves = prefix;
        4
    } else {
        let u = rng.f64();
        if u >= 0.5 {
            0
        } else {
            let balanced = u < 0.35;
            let length = rng.usize(1..=2);
            for _ in 0..length - usize::from(balanced) {
                let legal = state.legal_actions(LIMIT);
                let a = legal[rng.usize(..legal.len())];
                let next = state.step_tree(a);
                if next.terminal_value(LIMIT, 7.).is_some() {
                    break;
                }
                state = next;
                moves.push(a as u16);
            }
            if balanced {
                let mut legal = state.legal_actions(LIMIT);
                let take = 8.min(legal.len());
                rng.shuffle(&mut legal);
                let candidates: Vec<_> = legal[..take]
                    .iter()
                    .map(|&a| (a, state.step_tree(a)))
                    .filter(|(_, s)| s.terminal_value(LIMIT, 7.).is_none())
                    .collect();
                let idx = if candidates.len() >= 2 {
                    let roots: Vec<_> = candidates.iter().map(|(_, s)| s).collect();
                    let (tokens, legal) = encode(&roots);
                    let output = model.run(
                        &Batch {
                            n: roots.len(),
                            tokens: &tokens,
                            legal: &legal,
                        },
                        1.,
                    )?;
                    cost = roots.len();
                    let weights: Vec<_> = output
                        .value
                        .iter()
                        .zip(output.draw)
                        .map(|(v, d)| (-(v.abs() + 0.30 * d) / 0.15).exp() as f64)
                        .collect();
                    let total: f64 = weights.iter().sum();
                    sample(
                        weights
                            .iter()
                            .map(|w| 0.85 * w / total + 0.15 / cost as f64),
                        rng,
                    )
                    .unwrap()
                } else {
                    0
                };
                if let Some((a, next)) = candidates.into_iter().nth(idx) {
                    moves.push(a as u16);
                    state = next;
                }
                2
            } else {
                u8::from(!moves.is_empty())
            }
        }
    };
    let start = moves.len();
    let mut rounds = vec![-1; start];
    if cost > 0 {
        rounds[start - 1] = round;
    }
    Ok((
        Slot {
            state,
            game: Game {
                source,
                start,
                moves,
                rounds,
                steps: vec![],
                result: 0,
            },
        },
        cost,
    ))
}
