mod common;

use anyhow::Result;
use common::fixture;
use serde_json::json;
use tengen_games::xiangqi::{N_ACTIONS, N_CELLS};
use tengen_infer::{reference, Batch, Precision};

#[test]
fn failed_weight_update_preserves_the_last_complete_model() -> Result<()> {
    let files = tempfile::tempdir()?;
    let path = files.path().join("actor.safetensors");
    fixture(&path, Some(0), false, json!({}))?;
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

    fixture(&path, Some(0x3f80), false, json!({}))?; // BF16 1.0 in the win logit.
    engine.load(&path)?;
    let next = engine.run(&batch, 1.)?;
    let denominator = 1.0f32.exp() + 2.;
    assert!((next.value[0] - (1.0f32.exp() - 1.) / denominator).abs() < 1e-6);
    assert!((next.draw[0] - 1. / denominator).abs() < 1e-6);
    assert_eq!(next.log_pi, first.log_pi);

    fixture(&path, Some(0), true, json!({}))?;
    let err = engine.load(&path).unwrap_err();
    assert!(err.to_string().contains("move_k.bias"));
    assert!(!err.is::<tengen_infer::UnsupportedNetwork>());
    let after = engine.run(&batch, 1.)?;
    assert_eq!(after.value, next.value);
    assert_eq!(after.draw, next.draw);
    assert_eq!(after.log_pi, next.log_pi);

    fixture(&path, Some(0), false, json!({"cond_start_layer": 2}))?;
    assert!(engine
        .load(&path)
        .unwrap_err()
        .is::<tengen_infer::NetworkChanged>());
    reference(&path, Precision::Float32)?;
    Ok(())
}

#[test]
fn nonfinite_weights_are_rejected_before_first_load_and_replacement() -> Result<()> {
    let files = tempfile::tempdir()?;
    let path = files.path().join("actor.safetensors");
    fixture(&path, Some(0), false, json!({}))?;
    let mut engine = reference(&path, Precision::Float16)?;
    let mask = vec![1; N_ACTIONS];
    let batch = Batch {
        n: 1,
        tokens: &[0; N_CELLS],
        legal: &mask,
    };
    for bits in [0x7fc1, 0x7f80, 0xff80, 0x4780] {
        fixture(&path, Some(bits), false, json!({}))?;
        assert!(reference(&path, Precision::Float16)
            .err()
            .unwrap()
            .to_string()
            .contains("v_head.bias"));
        assert!(engine
            .load(&path)
            .unwrap_err()
            .to_string()
            .contains("v_head.bias"));
        assert_eq!(engine.run(&batch, 1.)?.value, [0.]);
    }
    // 65536 is finite when this checkpoint is used by the FP32 reference.
    assert!(reference(&path, Precision::Float32).is_ok());
    Ok(())
}

#[test]
fn declared_network_semantics_must_match_the_actor_graph() -> Result<()> {
    let files = tempfile::tempdir()?;
    let path = files.path().join("actor.safetensors");
    fixture(&path, Some(0), false, json!({}))?;
    let mut model = reference(&path, Precision::Float32)?;
    fixture(
        &path,
        Some(0),
        false,
        json!({"agg_mode":"softmax","geom_mode":"rope_2d","slot2_full_tokens":false,
        "use_cls_pool":true,"n_registers":2,"d_outer_override":32,"n_heads_override":1}),
    )?;
    model.load(&path)?;
    for (field, value) in [
        ("agg_mode", json!("fixed_sum")),
        ("geom_mode", json!("none")),
        ("slot2_full_tokens", json!(true)),
        ("use_cls_pool", json!(false)),
        ("n_registers", json!(3)),
        ("rule_cond_modes", json!(2)),
        ("cond_norm", json!(true)),
        ("d_outer_override", json!(64)),
        ("n_heads_override", json!(8)),
        ("action_mode", json!("place")),
        ("slot2", json!("ray2")),
        ("inner_v_dwconv", json!(false)),
        ("static_decay", json!(true)),
    ] {
        fixture(&path, Some(0), false, json!({field: value.clone()}))?;
        for error in [
            model.load(&path).unwrap_err(),
            reference(&path, Precision::Float32).err().unwrap(),
        ] {
            assert_eq!(
                error.is::<tengen_infer::UnsupportedNetwork>(),
                field != "n_registers"
            );
            let msg = error.to_string();
            assert!(
                msg.contains(field) && msg.contains(&value.to_string()),
                "{msg}"
            );
        }
    }
    Ok(())
}

#[test]
fn resident_weight_slots_switch_and_clear() -> Result<()> {
    let files = tempfile::tempdir()?;
    let primary = files.path().join("primary.safetensors");
    let opp1 = files.path().join("opp1.safetensors");
    let opp2 = files.path().join("opp2.safetensors");
    fixture(&primary, Some(0), false, json!({}))?;
    fixture(&opp1, Some(0x3f80), false, json!({}))?; // BF16 +1.0
    fixture(&opp2, Some(0xbf80), false, json!({}))?; // BF16 -1.0

    let mut engine = reference(&primary, Precision::Float32)?;
    let s1 = engine.load_slot(&opp1)?;
    let s2 = engine.load_slot(&opp2)?;
    assert_eq!((s1, s2), (1, 2));

    let mut mask = vec![0; N_ACTIONS];
    mask[3] = 1;
    mask[9] = 1;
    let batch = Batch {
        n: 1,
        tokens: &[0; N_CELLS],
        legal: &mask,
    };

    engine.select_slot(0)?;
    assert_eq!(engine.run(&batch, 1.)?.value, [0.]);
    engine.select_slot(s1)?;
    assert!(engine.run(&batch, 1.)?.value[0] > 0.3);
    engine.select_slot(s2)?;
    assert!(engine.run(&batch, 1.)?.value[0] < -0.1);
    engine.select_slot(0)?;
    assert_eq!(engine.run(&batch, 1.)?.value, [0.]);
    assert!(engine.select_slot(3).is_err());

    engine.clear_slots();
    assert_eq!(engine.run(&batch, 1.)?.value, [0.]);
    assert!(engine.select_slot(s1).is_err());
    Ok(())
}

#[test]
fn extreme_temperatures_produce_finite_legal_log_policy() -> Result<()> {
    let files = tempfile::tempdir()?;
    let path = files.path().join("actor.safetensors");
    fixture(&path, Some(0), false, json!({}))?;
    let mut engine = reference(&path, Precision::Float32)?;
    let mut mask = vec![0; N_ACTIONS];
    mask[3] = 1;
    mask[9] = 1;
    let batch = Batch {
        n: 1,
        tokens: &[0; N_CELLS],
        legal: &mask,
    };
    for tau in [f32::MAX, 1e-30] {
        let out = engine.run(&batch, tau)?;
        for a in [3, 9] {
            assert!(out.log_pi[a].is_finite(), "non-finite log_pi for tau={tau}");
            assert!((out.log_pi[a] + 2f32.ln()).abs() < 1e-6);
        }
        assert!(out.log_pi[2].is_infinite() && out.log_pi[2].is_sign_negative());
    }
    Ok(())
}
