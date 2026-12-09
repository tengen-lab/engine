//! The optional \`root_outputs\` member: written only when the lease asks, one \`value, draw, log_pi[pi_size]\` record per
//! full-search root (see minimax_flow/shard_records.py).
use std::io::Read;
use tengen_infer::Uniform;
use tengen_selfplay::{play, RegretPool, Task};

fn member(archive: &mut zip::ZipArchive<std::fs::File>, name: &str) -> Option<Vec<u8>> {
    let mut entry = archive.by_name(&format!("{name}.npy")).ok()?;
    let mut bytes = Vec::new();
    entry.read_to_end(&mut bytes).unwrap();
    let header = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    Some(bytes.split_off(10 + header))
}

#[test]
fn root_outputs_follow_the_full_search_roots_only_when_asked() {
    let dir = tempfile::tempdir().unwrap();
    for game in ["xiangqi", "gomoku15_multirule"] {
        for asked in [false, true] {
            let path = dir.path().join(format!("{game}_shard_{asked}.npz"));
            let task = Task {
                game,
                actor: "test",
                epoch: 0,
                round: 1,
                seq: 1,
                width: 384,
                depth: 12,
                parallel: 8,
                full_evals: 16,
                fast_evals: 1,
                max_considered_actions: 16,
                target: 400,
                estimated_cost: None,
                seed: 5,
                root_outputs: asked,
            };
            play(&path, &task, &mut Uniform, &mut RegretPool::default(), |_, _| Ok(())).unwrap();
            let mut archive = zip::ZipArchive::new(std::fs::File::open(&path).unwrap()).unwrap();
            let outputs = member(&mut archive, "root_outputs");
            assert_eq!(outputs.is_some(), asked);
            assert_eq!(archive.len(), 8 + usize::from(asked));
            let meta: serde_json::Value =
                serde_json::from_slice(&member(&mut archive, "meta_json").unwrap()).unwrap();
            assert_eq!(meta["game_name"], game);
            assert_eq!(meta["schema_version"], if asked { 4 } else { 3 });
            let games = member(&mut archive, "games").unwrap();
            assert!(!games.is_empty());
            for rec in games.chunks_exact(11) {
                let rule = rec[0];
                if game == "xiangqi" {
                    assert_eq!(rule, 0);
                } else {
                    assert!(rule < 3, "invalid gomoku rule={rule}");
                }
            }
            let Some(outputs) = outputs else { continue };
            let outputs: Vec<f32> = outputs
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            let steps = member(&mut archive, "steps").unwrap();
            let mut at = 0;
            let mut full = 0;
            for step in steps.chunks_exact(30) {
                if step[0] == 0 {
                    continue;
                }
                full += 1;
                let pi_size = u32::from_le_bytes(step[10..14].try_into().unwrap()) as usize;
                assert!(pi_size > 0);
                // The uniform network: value 0, draw 1/3 and a uniform log-policy over the legal moves.
                assert_eq!(outputs[at], 0.);
                assert!((outputs[at + 1] - 1. / 3.).abs() < 1e-6);
                let expected = -(pi_size as f32).ln();
                assert!(outputs[at + 2..at + 2 + pi_size].iter().all(|&lp| lp == expected));
                at += 2 + pi_size;
            }
            assert!(full > 0);
            assert_eq!(at, outputs.len(), "one record per full-search root and nothing else");
        }
    }
}

#[test]
fn root_outputs_skip_fast_micro_search_roots() {
    let dir = tempfile::tempdir().unwrap();
    for game in ["xiangqi", "gomoku15_multirule"] {
        let path = dir.path().join(format!("{game}_fast4_ro.npz"));
        let task = Task {
            game,
            actor: "test",
            epoch: 0,
            round: 1,
            seq: 1,
            width: 384,
            depth: 12,
            parallel: 8,
            full_evals: 16,
            fast_evals: 4,
            max_considered_actions: 8,
            target: 500,
            estimated_cost: None,
            seed: 9,
            root_outputs: true,
        };
        play(&path, &task, &mut Uniform, &mut RegretPool::default(), |_, _| Ok(())).unwrap();
        let mut archive = zip::ZipArchive::new(std::fs::File::open(&path).unwrap()).unwrap();
        let outputs: Vec<f32> = member(&mut archive, "root_outputs")
            .unwrap()
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let steps = member(&mut archive, "steps").unwrap();
        let mut at = 0;
        let mut full = 0;
        let mut fast = 0;
        for step in steps.chunks_exact(30) {
            if step[0] == 0 {
                fast += 1;
                continue;
            }
            full += 1;
            let pi_size = u32::from_le_bytes(step[10..14].try_into().unwrap()) as usize;
            at += 2 + pi_size;
        }
        assert!(full > 0 && fast > 0);
        assert_eq!(at, outputs.len(), "{game}: root_outputs must cover full roots only");
    }
}
