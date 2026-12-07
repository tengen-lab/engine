use anyhow::{bail, Result};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs, io,
    path::Path,
    time::{SystemTime, UNIX_EPOCH},
};
use tengen_infer::{Batch, Inference, Precision};
use tengen_selfplay::{
    npy_npz::{write_npz_file, NpyArray},
    RootSample,
};

struct Comparison<'a> {
    sample: &'a RootSample,
    legal: Vec<i64>,
    gpu: Vec<f32>,
    high: Vec<f32>,
    low: Vec<f32>,
    high_v: f32,
    low_v: f32,
    high_draw: f32,
    low_draw: f32,
}

fn diff(a: f32, b: f32) -> f64 {
    let d = (a - b).abs();
    if d.is_finite() {
        f64::from(d)
    } else {
        f64::INFINITY
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn check(
    samples: &[RootSample],
    high: &mut dyn Inference,
    mut low: Option<&mut dyn Inference>,
    precision: Precision,
    width: usize,
    depth: usize,
    logs: &Path,
    weights: &Path,
    mut meta: Value,
    total_outliers: &mut usize,
) -> Result<()> {
    let mut measured: f64 = 0.;
    let mut rows = vec![];
    for tau in [1., 0.25] {
        let group: Vec<_> = samples.iter().filter(|s| s.tau == tau).collect();
        if group.is_empty() {
            continue;
        }
        let tokens: Vec<_> = group
            .iter()
            .flat_map(|s| s.tokens.iter().copied())
            .collect();
        let masks: Vec<_> = group.iter().flat_map(|s| s.legal.iter().copied()).collect();
        let b = Batch {
            n: group.len(),
            tokens: &tokens,
            legal: &masks,
        };
        let hi = high.run(&b, tau)?;
        let lo = match low.as_deref_mut() {
            Some(model) => Some(model.run(&b, tau)?),
            None => None,
        };
        let lo = lo.as_ref().unwrap_or(&hi);
        for (i, s) in group.into_iter().enumerate() {
            let legal: Vec<_> = s
                .legal
                .iter()
                .enumerate()
                .filter_map(|(a, &m)| (m != 0).then_some(a as i64))
                .collect();
            let offset = i * s.legal.len();
            let high: Vec<_> = legal
                .iter()
                .map(|&a| hi.log_pi[offset + a as usize])
                .collect();
            let low: Vec<_> = legal
                .iter()
                .map(|&a| lo.log_pi[offset + a as usize])
                .collect();
            let gpu = legal.iter().map(|&a| s.log_pi[a as usize]).collect();
            measured = measured
                .max(diff(hi.value[i], lo.value[i]))
                .max(diff(hi.draw[i], lo.draw[i]));
            for (&a, &b) in high.iter().zip(&low) {
                measured = measured.max(diff(a, b));
            }
            rows.push(Comparison {
                sample: s,
                legal,
                gpu,
                high,
                low,
                high_v: hi.value[i],
                low_v: lo.value[i],
                high_draw: hi.draw[i],
                low_draw: lo.draw[i],
            });
        }
    }
    let (name, spacing) = match precision {
        Precision::Float32 => ("float32", 0.),
        Precision::Float16 => ("float16", 2_f64.powi(-11)),
        Precision::BFloat16 => ("bfloat16", 2_f64.powi(-8)),
    };
    let e = ((4 * width).max(depth) + depth) as f64 * f64::from(f32::EPSILON);
    let tolerance = (2. * measured).max(spacing) + e / (1. - e);
    let mut failure = None;
    let mut outliers = 0;
    let mut nonfinite = false;
    for r in &rows {
        let lp = r
            .high
            .iter()
            .zip(&r.gpu)
            .map(|(&a, &b)| diff(a, b))
            .fold(0., f64::max);
        let mut outside = false;
        let fields = [
            ("log_pi", lp),
            ("v", diff(r.high_v, r.sample.value)),
            // The draw head feeds the training targets of exempt shards (`root_outputs`), so it is checked too.
            ("draw", diff(r.high_draw, r.sample.draw)),
        ];
        for (field, d) in fields {
            if !tolerance.is_finite() || d > tolerance {
                outside = true;
                nonfinite |= !d.is_finite() || !tolerance.is_finite();
                failure.get_or_insert_with(||format!("device_self_check_failed {field} difference={d}, measured={measured}, tolerance={tolerance}"));
            }
        }
        outliers += usize::from(outside);
    }
    *total_outliers += outliers;
    crate::telemetry::measurements(&json!({"self_check_outliers": *total_outliers}));
    let Some(reason) = failure else {
        return Ok(());
    };
    if !nonfinite && outliers < tengen_selfplay::DEVICE_CHECK.outliers_to_fail {
        tracing::warn!(outliers, detail=%reason.trim_start_matches("device_self_check_failed "), "Device check root exceeded tolerance");
        return Ok(());
    }
    let mut save = || -> Result<()> {
        let mut hash = Sha256::new();
        io::copy(&mut fs::File::open(weights)?, &mut hash)?;
        meta["model_raw_sha256"] = json!(hex::encode(hash.finalize()));
        meta["network"] = json!({"d_model":width,"depth":depth,"value_bins":3});
        meta["reason"] = json!(reason);
        meta["samples"] = rows.iter().map(|r|
            json!({"precision":name,"tau":r.sample.tau,"measured":measured,"tolerance":tolerance})
        ).collect();
        let json = serde_json::to_vec(&meta)?;
        let mut arrays = vec![(
            "metadata".to_string(),
            NpyArray::U8(&json, vec![json.len()]),
        )];
        for (i, r) in rows.iter().enumerate() {
            arrays.push((
                format!("{i}_tokens"),
                NpyArray::U8(&r.sample.tokens, vec![r.sample.tokens.len()]),
            ));
            arrays.push((
                format!("{i}_legal"),
                NpyArray::I64(&r.legal, vec![r.legal.len()]),
            ));
            for (k, v) in [
                ("gpu_log_pi", &r.gpu),
                ("cpu_log_pi", &r.high),
                ("cpu_low_log_pi", &r.low),
            ] {
                arrays.push((format!("{i}_{k}"), NpyArray::F32(v, vec![v.len()])));
            }
            for (k, v) in [
                ("gpu_value", &r.sample.value),
                ("gpu_draw", &r.sample.draw),
                ("cpu_value", &r.high_v),
                ("cpu_low_value", &r.low_v),
                ("cpu_draw", &r.high_draw),
                ("cpu_low_draw", &r.low_draw),
            ] {
                arrays.push((
                    format!("{i}_{k}"),
                    NpyArray::F32(std::slice::from_ref(v), vec![]),
                ));
            }
        }
        let (names, contents): (Vec<_>, Vec<_>) = arrays.into_iter().unzip();
        let named: Vec<_> = names.iter().map(String::as_str).zip(contents).collect();
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let path = logs.join(format!("device-check-{stamp}-{}.npz", std::process::id()));
        write_npz_file(&path, &named)?;
        let mut existing = vec![];
        for item in fs::read_dir(logs)? {
            let p = item?.path();
            if p.file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|s| s.starts_with("device-check-") && s.ends_with(".npz"))
            {
                existing.push(p);
            }
        }
        existing.sort();
        for p in existing.iter().take(existing.len().saturating_sub(5)) {
            fs::remove_file(p)?;
        }
        Ok(())
    };
    if let Err(e) = save() {
        bail!("{reason} (saving diagnostics: {e})");
    }
    bail!("{reason}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use tengen_infer::Uniform;

    #[test]
    fn counts_distinct_bad_roots_and_rejects_nonfinite_immediately() {
        let dir = tempfile::tempdir().unwrap();
        let weights = dir.path().join("unused.bin");
        std::fs::write(&weights, b"uniform").unwrap();
        let mut rows: Vec<_> = (0..tengen_selfplay::DEVICE_CHECK.sample_count)
            .map(|_| RootSample {
                tokens: vec![0],
                legal: vec![1, 1],
                tau: 1.,
                log_pi: vec![-2f32.ln(); 2],
                value: 0.,
                draw: 1. / 3.,
            })
            .collect();
        let run = |rows: &[RootSample]| {
            let mut total = 0;
            check(
                rows,
                &mut Uniform,
                None,
                Precision::Float32,
                384,
                12,
                dir.path(),
                &weights,
                json!({}),
                &mut total,
            )
        };
        rows[0].value = 1.;
        rows[0].log_pi[0] = -8.;
        run(&rows).unwrap();
        rows[1].value = 1.;
        assert!(run(&rows)
            .unwrap_err()
            .to_string()
            .starts_with("device_self_check_failed"));
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 2);
        rows[0].value = f32::NAN;
        assert!(run(&rows[..1]).is_err());
    }

    #[test]
    fn a_device_draw_head_that_differs_from_the_reference_fails() {
        let dir = tempfile::tempdir().unwrap();
        let weights = dir.path().join("unused.bin");
        std::fs::write(&weights, b"uniform").unwrap();
        let mut rows: Vec<_> = (0..tengen_selfplay::DEVICE_CHECK.sample_count)
            .map(|_| RootSample { tokens: vec![0], legal: vec![1, 1], tau: 1., log_pi: vec![-2f32.ln(); 2], value: 0., draw: 1. / 3. })
            .collect();
        let run = |rows: &[RootSample]| {
            let mut total = 0;
            check(rows, &mut Uniform, None, Precision::Float32, 384, 12, dir.path(), &weights, json!({}), &mut total)
        };
        run(&rows).unwrap();
        // Log-policy and value agree; only the draw probability is wrong.
        for row in rows.iter_mut().take(tengen_selfplay::DEVICE_CHECK.outliers_to_fail) {
            row.draw = 0.9;
        }
        let error = run(&rows).unwrap_err().to_string();
        assert!(error.starts_with("device_self_check_failed draw"), "{error}");
    }
}
