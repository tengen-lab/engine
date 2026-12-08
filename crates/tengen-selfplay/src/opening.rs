use super::{encode, sample, Evaluator, Game, GameSpec, Slot};
use anyhow::{Context, Result};
use fastrand::Rng;
use tengen_games::GameState;
use tengen_infer::Batch;

struct Entry {
    rule: u8,
    prefix: Vec<u16>,
    regret: f64,
    added: u64,
}

#[derive(Default)]
pub struct RegretPool {
    game: Option<&'static str>,
    entries: Vec<Entry>,
    cursor: usize,
    sequence: u64,
}

impl RegretPool {
    pub(super) fn ensure_game(&mut self, game: &'static str) {
        if self.game != Some(game) {
            self.game = Some(game);
            self.entries.clear();
            self.cursor = 0;
            self.sequence = 0;
        }
    }

    fn add(&mut self, rule: u8, prefix: &[u16], regret: f64) {
        self.sequence += 1;
        let entry = || Entry {
            rule,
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
                self.add(g.rule, &g.moves[..ply], regret);
            }
        }
    }

    fn restart(&mut self, spec: GameSpec, rng: &mut Rng) -> Option<(u8, Vec<u16>)> {
        if self.entries.len() < 32 || rng.f64() >= spec.opening.rgsc_prob {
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
        Some((self.entries[i].rule, self.entries[i].prefix.clone()))
    }
}

type Candidate = (usize, GameState);

fn filter_candidates(spec: GameSpec, acts: Vec<usize>) -> Vec<usize> {
    let margin = spec.opening.box_margin;
    if margin > 0 && spec.rows > 2 * margin && spec.cols > 2 * margin {
        let boxed: Vec<usize> = acts
            .iter()
            .copied()
            .filter(|&a| {
                if a >= spec.n_cells {
                    return false;
                }
                let r = a / spec.cols;
                let c = a % spec.cols;
                r >= margin && r < spec.rows - margin && c >= margin && c < spec.cols - margin
            })
            .collect();
        if !boxed.is_empty() {
            return boxed;
        }
    }
    acts
}

fn prepare(spec: GameSpec, pool: &mut RegretPool, rng: &mut Rng) -> (Slot, Vec<Candidate>) {
    let mut moves = Vec::new();
    let mut candidates = Vec::new();
    let (rule, state, source) = if let Some((rule, prefix)) = pool.restart(spec, rng) {
        let mut state = GameState::initial_with_rule(spec.kind, rule);
        for &action in &prefix {
            state.step_in_place(action as usize);
        }
        moves = prefix;
        (rule, state, 4)
    } else {
        let rule = if spec.opening.n_rules > 1 {
            rng.u8(0..spec.opening.n_rules)
        } else {
            0
        };
        let mut state = GameState::initial_with_rule(spec.kind, rule);
        let op = spec.opening;
        let eff_bal = if op.balanced_prob > 0.0 && op.max_plies > 0 {
            op.balanced_prob
        } else {
            0.0
        };
        let eff_rand = if op.random_prob > 0.0 && op.max_plies > 0 {
            op.random_prob
        } else {
            0.0
        };
        let u = if eff_bal > 0.0 || eff_rand > 0.0 {
            rng.f64()
        } else {
            1.0
        };
        let source = if u < eff_bal + eff_rand {
            let balanced = u < eff_bal;
            let length = rng.usize(1..=op.max_plies);
            for _ in 0..length - usize::from(balanced) {
                let legal = filter_candidates(spec, state.legal_actions(spec.limit));
                if legal.is_empty() {
                    break;
                }
                let a = legal[rng.usize(..legal.len())];
                let next = state.step_tree(a);
                if next.terminal_value(spec.limit, spec.komi).is_some() {
                    break;
                }
                moves.push(a as u16);
                state = next;
            }
            if balanced {
                let mut legal = filter_candidates(spec, state.legal_actions(spec.limit));
                rng.shuffle(&mut legal);
                candidates = legal
                    .into_iter()
                    .take(8)
                    .map(|a| (a, state.step_tree(a)))
                    .filter(|(_, s)| s.terminal_value(spec.limit, spec.komi).is_none())
                    .collect();
                2
            } else {
                u8::from(!moves.is_empty())
            }
        } else {
            0
        };
        (rule, state, source)
    };
    let start = moves.len();
    (
        Slot {
            state,
            game: Game {
                rule,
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
    spec: GameSpec,
    count: usize,
    pool: &mut RegretPool,
    model: &mut Evaluator,
    round: i64,
    rng: &mut Rng,
) -> Result<(Vec<Slot>, usize)> {
    pool.ensure_game(spec.name);
    let openings: Vec<_> = (0..count).map(|_| prepare(spec, pool, rng)).collect();
    let candidates: Vec<_> = openings
        .iter()
        .filter(|(_, c)| c.len() > 1)
        .flat_map(|(_, c)| c.iter().map(|(_, s)| s))
        .collect();
    let cost = candidates.len();
    let mut weights = Vec::with_capacity(cost);
    for chunk in candidates.chunks(super::MAX_INFERENCE_BATCH) {
        let (tokens, legal) = encode(spec, chunk);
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
