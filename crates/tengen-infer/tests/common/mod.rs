use anyhow::Result;
use safetensors::tensor::{serialize_to_file, Dtype, TensorView};
use serde_json::json;
use std::{collections::HashMap, path::Path};

pub fn fixture(
    path: &Path,
    win_logit: Option<u16>,
    omit_last_bias: bool,
    fields: serde_json::Value,
) -> Result<()> {
    fixture_for_game(path, "xiangqi", win_logit, omit_last_bias, fields)
}

pub fn fixture_for_game(
    path: &Path,
    game: &str,
    win_logit: Option<u16>,
    omit_last_bias: bool,
    fields: serde_json::Value,
) -> Result<()> {
    let is_gomoku = game == "gomoku15_multirule";
    let mut config = json!({"arch":"u_dw_ray","d_model":32,"n_heads":1,"depth":3,"n_outer_override":1,
        "d_inner_override":32,"ffn_hidden_override":32,"cond_mode":"sc_ada","cond_start_layer":1,
        "cond_norm":false,"edge_dist_k":if is_gomoku { 8 } else { 9 },"pos_mode":"edge_dist","stem_mode":"none","loop_mid_iters":1,"value_bins":3});
    for (key, value) in fields.as_object().unwrap() {
        config[key] = value.clone();
    }
    let edge_dist_k = config["edge_dist_k"].as_u64().unwrap() as usize;

    let mut tensors = HashMap::new();
    let mut state = 42u32;
    let mut add = |name: &str, shape: &[usize]| {
        let len = shape.iter().product::<usize>();
        let mut data = vec![0u8; 2 * len];
        if win_logit.is_none() {
            for pair in data.chunks_exact_mut(2) {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                let sample = ((state >> 20) as f32 - 2048.0) / 8192.0;
                let v = if name.contains("norm.weight")
                    || name.contains("norm1.weight")
                    || name.contains("norm2.weight")
                {
                    1.0 + sample
                } else {
                    sample
                };
                pair.copy_from_slice(&half::bf16::from_f32(v).to_le_bytes());
            }
        }
        tensors.insert(name.to_owned(), (shape.to_vec(), data));
    };
    add("token_emb.weight", &[if is_gomoku { 3 } else { 15 }, 32]);
    if is_gomoku {
        add("rule_cls_emb.weight", &[4, 32]);
    }
    add("cls_token", &[1, 1, 32]);
    add("registers", &[1, 2, 32]);
    for edge in ["top", "bot", "left", "right"] {
        add(&format!("pos_emb.e_{edge}.weight"), &[edge_dist_k + 1, 32]);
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
    ] {
        add(key, shape);
    }
    if is_gomoku {
        add("place_head.weight", &[1, 32]);
        if !omit_last_bias {
            add("place_head.bias", &[1]);
        }
    } else {
        add("move_q.weight", &[32, 32]);
        add("move_q.bias", &[32]);
        add("move_k.weight", &[32, 32]);
        if !omit_last_bias {
            add("move_k.bias", &[32]);
        }
    }
    if let Some(bits) = win_logit {
        tensors.get_mut("v_head.bias").unwrap().1[4..].copy_from_slice(&bits.to_le_bytes());
    }
    for i in 1..config["n_outer_override"].as_u64().unwrap() {
        let block: Vec<_> = tensors
            .iter()
            .filter_map(|(key, value)| {
                Some((
                    format!("outer_blocks.{i}.{}", key.strip_prefix("outer_blocks.0.")?),
                    value.clone(),
                ))
            })
            .collect();
        tensors.extend(block);
    }
    let metadata = HashMap::from([
        ("format".into(), "tengen-actor-1".into()),
        ("game".into(), game.into()),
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
