use super::*;
use crate::cpu::Cpu;
use serde_json::json;
use tengen_games::{
    gomoku15,
    xiangqi::{N_ACTIONS, N_CELLS},
};

#[path = "../../tests/common/mod.rs"]
mod common;

fn compare_bits(actual: &Output, expected: &Output) {
    for (name, lhs, rhs) in [
        ("policy", &actual.log_pi, &expected.log_pi),
        ("value", &actual.value, &expected.value),
        ("draw", &actual.draw, &expected.draw),
    ] {
        assert_eq!(lhs.len(), rhs.len(), "{name}");
        for (i, (a, b)) in lhs.iter().zip(rhs).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "{name}[{i}]: {a} vs {b}");
        }
    }
}

#[test]
fn six_blocks_have_disjoint_residual_outputs_and_strided_rays() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("six.safetensors");
    common::fixture(
        &path,
        None,
        false,
        json!({"n_outer_override":6,"depth":18,"cond_start_layer":6}),
    )?;
    let load = |full| Model::load(&path, Precision::Float16, Precision::Float32, full);
    let m = load(true)?;
    let sliced = load(false)?;
    let mut pairs = 0;
    let mut attention_triples = 0;
    let mut rays = 0;
    for (i, node) in m.nodes.iter().enumerate() {
        if m.rope_attention_depthwise_weight(i).is_some() {
            attention_triples += 1;
            assert_ne!(m.slots[i + 2], m.slots[node.inputs[0]]);
        }
        if m.attention_depthwise_weight(i).is_some() {
            let rot = node.inputs[0];
            assert_ne!(m.slots[i + 1], m.slots[rot]);
            assert_ne!(m.slots[i + 1], m.slots[m.nodes[rot].inputs[0]]);
        }
        if m.residual_norm_gain(i).is_some() {
            pairs += 1;
            assert_ne!(m.slots[i], m.slots[i + 1]);
            for &arg in &node.inputs {
                assert_ne!(m.slots[i], m.slots[arg]);
                assert_ne!(m.slots[i + 1], m.slots[arg]);
            }
            for (j, later) in m.nodes.iter().enumerate().skip(i + 2) {
                if later.inputs.contains(&i) {
                    assert!(!m.slots[i + 1..=j].contains(&m.slots[i]));
                }
            }
        }
        if let Op::Ray { start, .. } = node.op {
            rays += 1;
            let projection = &m.nodes[node.inputs[0]];
            assert!(matches!(projection.op, Op::Linear { .. }));
            assert!(matches!(m.nodes[projection.inputs[0]].op, Op::Norm { .. }));
            assert_eq!((start, projection.rows, node.rows), (1, 93, N_CELLS));
        }
    }
    assert_eq!((pairs, rays, attention_triples), (36, 6, 12));
    assert_eq!(sliced.nodes.len() - m.nodes.len(), rays);

    let tokens: Vec<_> = (0..2 * N_CELLS)
        .map(|i| ((i * 7 + i / 8) % 15) as u8)
        .collect();
    let legal = vec![1; 2 * N_ACTIONS];
    let batch = Batch {
        n: 2,
        tokens: &tokens,
        legal: &legal,
    };
    let expected = Cpu::new(sliced).run(&batch, 0.7)?;
    assert_ne!(expected.value[0], expected.value[1]);
    let mut actual = Output::default();
    Cpu::new(m).run_into(&batch, 0.7, &mut actual)?;
    compare_bits(&actual, &expected);
    Ok(())
}

#[test]
fn attention_with_other_readers_or_different_values_runs_separately() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("one.safetensors");
    common::fixture(&path, Some(0), false, json!({}))?;
    let mut m = Model::load(&path, Precision::Float16, Precision::Float32, true)?;
    let i = (0..m.nodes.len())
        .find(|&i| m.rope_attention_depthwise_weight(i).is_some())
        .unwrap();
    for reader in [i, i + 1] {
        m.nodes[i + 3].inputs.push(reader);
        assert!(m.rope_attention_depthwise_weight(i).is_none());
        m.nodes[i + 3].inputs.pop();
    }
    assert!(m.attention_depthwise_weight(i + 1).is_some());
    m.nodes[i + 3].inputs.push(i + 1);
    assert!(m.attention_depthwise_weight(i + 1).is_none());
    m.nodes[i + 3].inputs.pop();
    m.nodes[i + 2].inputs[1] = i;
    assert!(m.rope_attention_depthwise_weight(i).is_none());
    assert!(m.attention_depthwise_weight(i + 1).is_none());
    Ok(())
}

#[test]
#[ignore = "requires a CUDA GPU and regenerated CUDA 11.8 PTX"]
fn fused_and_unfused_cuda_outputs_match_byte_for_byte() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = if let Some(weights) = std::env::var_os("TENGEN_TEST_WEIGHTS") {
        std::path::PathBuf::from(weights)
    } else {
        let path = dir.path().join("nonzero.safetensors");
        common::fixture(&path, None, false, json!({}))?;
        path
    };
    let mut fused = Cuda::open_with_fusion(0, &path, true)?;
    let mut unfused = Cuda::open_with_fusion(0, &path, false)?;
    let cap = MAX_CHUNK + 1;
    let mut out = Output {
        log_pi: Vec::with_capacity(cap * N_ACTIONS),
        value: Vec::with_capacity(cap),
        draw: Vec::with_capacity(cap),
    };
    let buffers = |o: &Output| [o.log_pi.as_ptr(), o.value.as_ptr(), o.draw.as_ptr()];
    let original = buffers(&out);
    for (iteration, n) in [1, 7, 8, 20, 17, 19, MAX_LONG_SEQ_CHUNK + 1, cap, 1, 0]
        .into_iter()
        .enumerate()
    {
        let tokens: Vec<_> = (0..n * N_CELLS)
            .map(|i| ((i * 7 + i / 8 + iteration) % 15) as u8)
            .collect();
        let mut legal = vec![0; n * N_ACTIONS];
        // Two legal moves keep the logsumexp reduction independent of the atomic compaction order.
        for (i, row) in legal.chunks_exact_mut(N_ACTIONS).enumerate() {
            let a = (113 * i + iteration) % N_ACTIONS;
            row[a] = 1;
            row[(a + 91) % N_ACTIONS] = 1;
        }
        let batch = Batch {
            n,
            tokens: &tokens,
            legal: &legal,
        };
        let tau = if iteration % 2 == 0 { 1.0 } else { 0.65 };
        let expected = unfused.run(&batch, tau)?;
        fused.run_into(&batch, tau, &mut out)?;
        compare_bits(&out, &expected);
        assert_eq!(buffers(&out), original);
        assert_eq!(
            (out.log_pi.len(), out.value.len(), out.draw.len()),
            (legal.len(), n, n)
        );
        for (v, &m) in out.log_pi.iter().zip(&legal) {
            assert!(if m == 0 {
                *v == f32::NEG_INFINITY
            } else {
                v.is_finite()
            });
        }
        assert!(out.value.iter().chain(&out.draw).all(|v| v.is_finite()));
        if n == cap {
            let last = Batch {
                n: 1,
                tokens: &tokens[MAX_CHUNK * N_CELLS..],
                legal: &legal[MAX_CHUNK * N_ACTIONS..],
            };
            let tail = unfused.run(&last, tau)?;
            assert_eq!(out.log_pi[MAX_CHUNK * N_ACTIONS..], tail.log_pi);
            assert_eq!(out.value[MAX_CHUNK..], tail.value);
            assert_eq!(out.draw[MAX_CHUNK..], tail.draw);
        }
        if n == 19 {
            fused.run_into(&batch, 0.5 * tau, &mut out)?;
            for (row, mask) in legal.chunks_exact(N_ACTIONS).enumerate() {
                let mut moves = mask.iter().enumerate().filter(|(_, m)| **m != 0);
                let a = row * N_ACTIONS + moves.next().unwrap().0;
                let b = row * N_ACTIONS + moves.next().unwrap().0;
                let gap = expected.log_pi[a] - expected.log_pi[b];
                let revised = out.log_pi[a] - out.log_pi[b];
                assert!((revised - 2.0 * gap).abs() <= 1e-5 * (1.0 + gap.abs()));
            }
            assert!(fused.run_into(&batch, 0.0, &mut out).is_err());
            assert!(out.log_pi.is_empty() && out.value.is_empty() && out.draw.is_empty());
        }
    }

    // Exercise realistic 44-legal-move Xiangqi startpos under fused vs unfused CUDA kernels.
    let initial = tengen_games::xiangqi::XiangqiState::initial();
    let mut tok44 = vec![0u8; 4 * N_CELLS];
    let mut leg44 = vec![0u8; 4 * N_ACTIONS];
    let mut tok1 = [0u8; N_CELLS];
    let mut leg1 = [0u8; N_ACTIONS];
    initial.encode_and_legal_into(0, &mut tok1, &mut leg1, &mut Vec::new());
    for row in 0..4 {
        tok44[row * N_CELLS..(row + 1) * N_CELLS].copy_from_slice(&tok1);
        leg44[row * N_ACTIONS..(row + 1) * N_ACTIONS].copy_from_slice(&leg1);
    }
    let real_batch = Batch {
        n: 4,
        tokens: &tok44,
        legal: &leg44,
    };
    let exp44 = unfused.run(&real_batch, 1.0)?;
    fused.run_into(&real_batch, 1.0, &mut out)?;
    let max_lp_diff = out
        .log_pi
        .iter()
        .zip(&exp44.log_pi)
        .zip(&leg44)
        .filter(|(_, &m)| m != 0)
        .map(|((&a, &b), _)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_lp_diff <= 1e-6,
        "fused vs unfused real 44-legal startpos log_pi diff {max_lp_diff}"
    );
    for (v, &m) in out.log_pi.iter().zip(&leg44) {
        if m == 0 {
            assert_eq!(v.to_bits(), f32::NEG_INFINITY.to_bits());
        }
    }
    for (a, b) in out.value.iter().zip(&exp44.value) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    for (a, b) in out.draw.iter().zip(&exp44.draw) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    Ok(())
}

#[test]
fn gomoku_six_blocks_have_disjoint_residual_outputs_and_strided_rays() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("six_gomoku.safetensors");
    common::fixture_for_game(
        &path,
        "gomoku15_multirule",
        None,
        false,
        json!({"n_outer_override":6,"depth":18,"cond_start_layer":6}),
    )?;
    let load = |full| Model::load(&path, Precision::Float16, Precision::Float32, full);
    let m = load(true)?;
    let sliced = load(false)?;
    let mut pairs = 0;
    let mut attention_triples = 0;
    let mut rays = 0;
    for (i, node) in m.nodes.iter().enumerate() {
        if m.rope_attention_depthwise_weight(i).is_some() {
            attention_triples += 1;
            assert_ne!(m.slots[i + 2], m.slots[node.inputs[0]]);
        }
        if m.attention_depthwise_weight(i).is_some() {
            let rot = node.inputs[0];
            assert_ne!(m.slots[i + 1], m.slots[rot]);
            assert_ne!(m.slots[i + 1], m.slots[m.nodes[rot].inputs[0]]);
        }
        if m.residual_norm_gain(i).is_some() {
            pairs += 1;
            assert_ne!(m.slots[i], m.slots[i + 1]);
            for &arg in &node.inputs {
                assert_ne!(m.slots[i], m.slots[arg]);
                assert_ne!(m.slots[i + 1], m.slots[arg]);
            }
            for (j, later) in m.nodes.iter().enumerate().skip(i + 2) {
                if later.inputs.contains(&i) {
                    assert!(!m.slots[i + 1..=j].contains(&m.slots[i]));
                }
            }
        }
        if let Op::Ray { start, .. } = node.op {
            rays += 1;
            let projection = &m.nodes[node.inputs[0]];
            assert!(matches!(projection.op, Op::Linear { .. }));
            assert!(matches!(m.nodes[projection.inputs[0]].op, Op::Norm { .. }));
            assert_eq!(
                (start, projection.rows, node.rows),
                (1, gomoku15::N_CELLS + 3, gomoku15::N_CELLS)
            );
        }
    }
    assert_eq!((pairs, rays, attention_triples), (36, 6, 12));
    assert_eq!(sliced.nodes.len() - m.nodes.len(), rays);

    let tokens: Vec<_> = (0..4 * gomoku15::N_CELLS)
        .map(|i| {
            let row = i / gomoku15::N_CELLS;
            let cell = i % gomoku15::N_CELLS;
            ((cell * 7 + row) % 3 + 3 * (row % 4)) as u8
        })
        .collect();
    let legal = vec![1; 4 * gomoku15::N_ACTIONS];
    let batch = Batch {
        n: 4,
        tokens: &tokens,
        legal: &legal,
    };
    let expected = Cpu::new(sliced).run(&batch, 0.7)?;
    assert_ne!(expected.value[0], expected.value[1]);
    assert_ne!(expected.value[2], expected.value[3]);
    let mut actual = Output::default();
    Cpu::new(m).run_into(&batch, 0.7, &mut actual)?;
    compare_bits(&actual, &expected);
    Ok(())
}

#[test]
#[ignore = "requires a CUDA GPU and regenerated CUDA 11.8 PTX"]
fn gomoku_fused_and_unfused_cuda_outputs_match_byte_for_byte() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = if let Some(weights) = std::env::var_os("TENGEN_GOMOKU_TEST_WEIGHTS") {
        std::path::PathBuf::from(weights)
    } else {
        let path = dir.path().join("gomoku_nonzero.safetensors");
        common::fixture_for_game(&path, "gomoku15_multirule", None, false, json!({}))?;
        path
    };
    let mut fused = Cuda::open_with_fusion(0, &path, true)?;
    let mut unfused = Cuda::open_with_fusion(0, &path, false)?;
    let cap = MAX_CHUNK + 1;
    let mut out = Output {
        log_pi: Vec::with_capacity(cap * gomoku15::N_ACTIONS),
        value: Vec::with_capacity(cap),
        draw: Vec::with_capacity(cap),
    };
    let buffers = |o: &Output| [o.log_pi.as_ptr(), o.value.as_ptr(), o.draw.as_ptr()];
    let original = buffers(&out);
    for (iteration, n) in [1, 7, 8, 20, 17, 19, MAX_LONG_SEQ_CHUNK + 1, cap, 1, 0]
        .into_iter()
        .enumerate()
    {
        let tokens: Vec<_> = (0..n * gomoku15::N_CELLS)
            .map(|i| {
                let row = i / gomoku15::N_CELLS;
                let cell = i % gomoku15::N_CELLS;
                let rule_mode = (row + iteration) % 4;
                ((cell * 5 + row + iteration) % 3 + 3 * rule_mode) as u8
            })
            .collect();
        let mut legal = vec![0; n * gomoku15::N_ACTIONS];
        for (i, row) in legal.chunks_exact_mut(gomoku15::N_ACTIONS).enumerate() {
            let a = (37 * i + iteration) % gomoku15::N_ACTIONS;
            row[a] = 1;
            row[(a + 53) % gomoku15::N_ACTIONS] = 1;
        }
        let batch = Batch {
            n,
            tokens: &tokens,
            legal: &legal,
        };
        let tau = if iteration % 2 == 0 { 1.0 } else { 0.65 };
        let expected = unfused.run(&batch, tau)?;
        fused.run_into(&batch, tau, &mut out)?;
        compare_bits(&out, &expected);
        assert_eq!(buffers(&out), original);
        assert_eq!(
            (out.log_pi.len(), out.value.len(), out.draw.len()),
            (legal.len(), n, n)
        );
        for (v, &m) in out.log_pi.iter().zip(&legal) {
            assert!(if m == 0 {
                *v == f32::NEG_INFINITY
            } else {
                v.is_finite()
            });
        }
        assert!(out.value.iter().chain(&out.draw).all(|v| v.is_finite()));
        if n == cap {
            let last = Batch {
                n: 1,
                tokens: &tokens[MAX_CHUNK * gomoku15::N_CELLS..],
                legal: &legal[MAX_CHUNK * gomoku15::N_ACTIONS..],
            };
            let tail = unfused.run(&last, tau)?;
            assert_eq!(out.log_pi[MAX_CHUNK * gomoku15::N_ACTIONS..], tail.log_pi);
            assert_eq!(out.value[MAX_CHUNK..], tail.value);
            assert_eq!(out.draw[MAX_CHUNK..], tail.draw);
        }
        if n == 19 {
            fused.run_into(&batch, 0.5 * tau, &mut out)?;
            for (row, mask) in legal.chunks_exact(gomoku15::N_ACTIONS).enumerate() {
                let mut moves = mask.iter().enumerate().filter(|(_, m)| **m != 0);
                let a = row * gomoku15::N_ACTIONS + moves.next().unwrap().0;
                let b = row * gomoku15::N_ACTIONS + moves.next().unwrap().0;
                let gap = expected.log_pi[a] - expected.log_pi[b];
                let revised = out.log_pi[a] - out.log_pi[b];
                assert!((revised - 2.0 * gap).abs() <= 1e-5 * (1.0 + gap.abs()));
            }
            assert!(fused.run_into(&batch, 0.0, &mut out).is_err());
            assert!(out.log_pi.is_empty() && out.value.is_empty() && out.draw.is_empty());
        }
    }

    // Exercise realistic multi-rule Gomoku positions (all 3 rules + Renju White-to-move).
    let mut states = vec![
        gomoku15::Gomoku15State::initial_with_rule(gomoku15::RULE_FREESTYLE),
        gomoku15::Gomoku15State::initial_with_rule(gomoku15::RULE_STANDARD),
        gomoku15::Gomoku15State::initial_with_rule(gomoku15::RULE_RENJU),
    ];
    let mut renju_w = gomoku15::Gomoku15State::initial_with_rule(gomoku15::RULE_RENJU);
    renju_w.step_in_place(112); // H8 (black) -> now white to move (rule_mode = 3)
    states.push(renju_w);

    let mut tok_real = vec![0u8; states.len() * gomoku15::N_CELLS];
    let mut leg_real = vec![0u8; states.len() * gomoku15::N_ACTIONS];
    for (row, state) in states.iter().enumerate() {
        let mut t = [0u8; gomoku15::N_CELLS];
        let mut l = [0u8; gomoku15::N_ACTIONS];
        state.encode_tokens_into(&mut t);
        state.legal_mask_into(&mut l);
        tok_real[row * gomoku15::N_CELLS..(row + 1) * gomoku15::N_CELLS].copy_from_slice(&t);
        leg_real[row * gomoku15::N_ACTIONS..(row + 1) * gomoku15::N_ACTIONS].copy_from_slice(&l);
    }
    let real_batch = Batch {
        n: states.len(),
        tokens: &tok_real,
        legal: &leg_real,
    };
    let exp_real = unfused.run(&real_batch, 1.0)?;
    fused.run_into(&real_batch, 1.0, &mut out)?;
    compare_bits(&out, &exp_real);
    Ok(())
}
