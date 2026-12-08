use anyhow::Result;
use rayon::prelude::*;
use serde_json::Value;
use std::path::Path;

use super::npy_npz::{write_npz_file, NpyArray};
use tengen_infer::Precision;

#[derive(Default)]
pub(crate) struct Step {
    pub full: bool,
    pub edges: Vec<(usize, usize, usize, usize)>,
    pub root_q: Vec<f32>,
    pub intra: usize,
    pub policy: Vec<f32>,
    pub intra_policy: Vec<f32>,
    pub value: f32,
    pub weight: f32,
    pub raw: f32,
    /// Full-search roots: the network's draw probability and log-policy over the legal moves (policy order).
    pub draw: f32,
    pub log_pi: Vec<f32>,
}

pub(crate) struct Game {
    pub rule: u8,
    pub source: u8,
    pub start: usize,
    pub moves: Vec<u16>,
    pub rounds: Vec<i64>,
    pub steps: Vec<Step>,
    pub result: i8,
}

const ARRAYS: [(&str, &str, usize); 7] = [
    ("games", "[('rule','|i1'),('source','|u1'),('start','<u4'),('length','<u4'),('result','|i1')]", 11),
    ("moves", "'<u2'", 2),
    ("rounds", "'<i8'", 8),
    ("steps", "[('mode','|u1'),('precision','|u1'),('edges','<u4'),('intra','<u4'),('pi_size','<u4'),('intra_size','<u4'),('value','<f8'),('weight','<f4')]", 30),
    ("edges", "[('parent','<u4'),('action','<u2'),('child','<u4'),('visits','<u4')]", 14),
    ("root_q", "'<f4'", 4),
    ("policies", "'<f8'", 8),
];

/// Optional member `root_outputs` (see `minimax_flow/shard_records.py`): per full-search root `value, draw,
/// log_pi[pi_size]`.
const ROOT_OUTPUTS: (&str, &str, usize) = ("root_outputs", "'<f4'", 4);

fn pack(game: Game, precision: Precision, root_outputs: bool) -> [Vec<u8>; 8] {
    let [mut header, mut moves, mut rounds, mut steps, mut edges, mut q, mut policies, mut outputs] =
        [const { Vec::new() }; 8];
    header.extend([game.rule, game.source]);
    header.extend((game.start as u32).to_le_bytes());
    header.extend((game.moves.len() as u32).to_le_bytes());
    header.push(game.result as u8);
    moves.extend(game.moves.into_iter().flat_map(u16::to_le_bytes));
    rounds.extend(game.rounds.into_iter().flat_map(i64::to_le_bytes));
    for s in game.steps {
        steps.extend([u8::from(s.full), precision as u8]);
        for n in [s.edges.len(), s.intra, s.policy.len(), s.intra_policy.len()] {
            steps.extend((n as u32).to_le_bytes());
        }
        steps.extend(f64::from(s.value).to_le_bytes());
        steps.extend(s.weight.to_le_bytes());
        for (parent, action, child, visits) in s.edges {
            edges.extend((parent as u32).to_le_bytes());
            edges.extend((action as u16).to_le_bytes());
            edges.extend((child as u32).to_le_bytes());
            edges.extend((visits as u32).to_le_bytes());
        }
        q.extend(s.root_q.into_iter().flat_map(f32::to_le_bytes));
        if root_outputs && s.full {
            debug_assert_eq!(s.log_pi.len(), s.policy.len());
            outputs.extend(
                [s.raw, s.draw]
                    .into_iter()
                    .chain(s.log_pi)
                    .flat_map(f32::to_le_bytes),
            );
        }
        policies.extend(
            s.policy
                .into_iter()
                .chain(s.intra_policy)
                .flat_map(|p| f64::from(p).to_le_bytes()),
        );
    }
    [header, moves, rounds, steps, edges, q, policies, outputs]
}

/// Write a schema-3 shard; `root_outputs` adds the optional member the lease asked for.
pub(crate) fn write(
    path: &Path,
    meta: &Value,
    games: Vec<Game>,
    precision: Precision,
    root_outputs: bool,
) -> Result<()> {
    let meta = serde_json::to_vec(meta)?;
    let packed: Vec<_> = games.into_par_iter().map(|g| pack(g, precision, root_outputs)).collect();
    let mut arrays = vec![("meta_json", NpyArray::U8(&meta, vec![meta.len()]))];
    let members = ARRAYS.into_iter().chain(root_outputs.then_some(ROOT_OUTPUTS));
    for (i, (name, descr, size)) in members.enumerate() {
        let chunks: Vec<_> = packed.iter().map(|g| g[i].as_slice()).collect();
        let count = chunks.iter().map(|b| b.len() / size).sum();
        arrays.push((
            name,
            NpyArray::Records {
                descr,
                count,
                chunks,
            },
        ));
    }
    write_npz_file(path, &arrays)
}
