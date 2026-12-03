use anyhow::Result;
use safetensors::tensor::{serialize_to_file, Dtype, TensorView};
use serde_json::json;
use std::{collections::HashMap, path::Path};
use tengen_games::xiangqi::{N_ACTIONS, N_CELLS};
use tengen_infer::{reference, Batch, Precision};

fn fixture(path: &Path, win_logit: u16, omit_last_bias: bool) -> Result<()> {
    let mut tensors = HashMap::new();
    let mut add = |name: &str, shape: &[usize]| {
        let len = shape.iter().product::<usize>();
        tensors.insert(name.to_owned(), (shape.to_vec(), vec![0u8; 2 * len]));
    };
    add("token_emb.weight", &[15, 32]);
    add("cls_token", &[1, 1, 32]);
    add("registers", &[1, 2, 32]);
    for edge in ["top", "bot", "left", "right"] {
        add(&format!("pos_emb.e_{edge}.weight"), &[10, 32]);
    }
    for (key, shape) in [
        ("pre_norm.weight", &[32][..]),
        ("post_norm.weight", &[32]),
        ("down_proj.weight", &[32, 32]),
        ("up_proj.weight", &[32, 32]),
    ] {
        add(&format!("outer_blocks.0.{key}"), shape);
    }
    for j in 0..3 {
        let prefix = format!("outer_blocks.0.inner{j}");
        let mut layer = |name: &str, shape: &[usize]| add(&format!("{prefix}.{name}"), shape);
        layer("norm1.weight", &[32]);
        layer("norm2.weight", &[32]);
        layer("ffn.w13.weight", &[64, 32]);
        layer("ffn.w2.weight", &[32, 32]);
        if j == 1 {
            for key in ["v_proj", "out_gate", "o_proj"] {
                layer(&format!("attn.{key}.weight"), &[32, 32]);
            }
            layer("attn.w_a.weight", &[16, 32]);
            layer("attn.w_a.bias", &[16]);
        } else {
            layer("attn.qkv.weight", &[96, 32]);
            layer("attn.proj.weight", &[32, 32]);
            layer("attn.freqs", &[1, 16, 2]);
            layer("attn.q_norm.weight", &[32]);
            layer("attn.k_norm.weight", &[32]);
            layer("attn.v_dwconv.weight", &[32, 1, 3, 3]);
        }
    }
    for (key, shape) in [
        ("cls_pool.norm.weight", &[64][..]),
        ("cls_pool.down.weight", &[16, 64]),
        ("cls_pool.up.weight", &[32, 16]),
        ("final_norm.weight", &[32]),
        ("v_head.weight", &[3, 32]),
        ("v_head.bias", &[3]),
        ("move_q.weight", &[32, 32]),
        ("move_q.bias", &[32]),
        ("move_k.weight", &[32, 32]),
    ] {
        add(key, shape);
    }
    if !omit_last_bias {
        add("move_k.bias", &[32]);
    }
    tensors.get_mut("v_head.bias").unwrap().1[4..].copy_from_slice(&win_logit.to_le_bytes());
    let config = json!({"arch":"u_dw_ray","d_model":32,"n_heads":1,"depth":3,"n_outer_override":1,
        "d_inner_override":32,"ffn_hidden_override":32,"cond_mode":"sc_ada","cond_start_layer":1,
        "cond_norm":false,"edge_dist_k":9,"pos_mode":"edge_dist","stem_mode":"none","loop_mid_iters":1,"value_bins":3});
    let metadata = HashMap::from([
        ("format".into(), "tengen-actor-1".into()),
        ("game".into(), "xiangqi".into()),
        ("arm".into(), "test".into()),
        ("config".into(), config.to_string()),
    ]);
    let views = tensors
        .iter()
        .map(|(key, (shape, data))| Ok((key, TensorView::new(Dtype::BF16, shape.clone(), data)?)))
        .collect::<Result<Vec<_>>>()?;
    serialize_to_file(views, Some(metadata), path)?;
    Ok(())
}

#[test]
fn failed_weight_update_preserves_the_last_complete_model() -> Result<()> {
    let files = tempfile::tempdir()?;
    let path = files.path().join("actor.safetensors");
    fixture(&path, 0, false)?;
    let mut engine = reference(&path, Precision::Float32)?;
    let mut mask = vec![0; N_ACTIONS];
    mask[3] = 1;
    mask[9] = 1;
    let batch = Batch {
        n: 1,
        tokens: &[0; N_CELLS],
        legal: &mask,
    };
    let first = engine.run(&batch, 1.)?;
    assert_eq!(first.value, [0.]);
    assert_eq!(first.draw, [1. / 3.]);
    assert_eq!(first.log_pi[3], -2f32.ln());
    assert!(first.log_pi[2].is_infinite() && first.log_pi[2].is_sign_negative());

    fixture(&path, 0x3f80, false)?; // BF16 1.0 in the win logit.
    engine.load(&path)?;
    let next = engine.run(&batch, 1.)?;
    let denominator = 1.0f32.exp() + 2.;
    assert!((next.value[0] - (1.0f32.exp() - 1.) / denominator).abs() < 1e-6);
    assert!((next.draw[0] - 1. / denominator).abs() < 1e-6);
    assert_eq!(next.log_pi, first.log_pi);

    fixture(&path, 0, true)?;
    let err = engine.load(&path).unwrap_err();
    assert!(err.to_string().contains("move_k.bias"));
    let after = engine.run(&batch, 1.)?;
    assert_eq!(after.value, next.value);
    assert_eq!(after.draw, next.draw);
    assert_eq!(after.log_pi, next.log_pi);
    Ok(())
}
