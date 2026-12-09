use anyhow::Result;
use std::path::Path;
use tengen_infer::{Batch, DeviceInfo, Inference, Output, Precision, Uniform};
use tengen_selfplay::{play, RegretPool, Task};

struct Fault {
    opening: bool,
}

impl Inference for Fault {
    fn load(&mut self, _: &Path) -> Result<()> {
        Ok(())
    }
    fn precision(&self) -> Precision {
        Precision::Float32
    }
    fn device(&self) -> DeviceInfo {
        Uniform.device()
    }
    fn run(&mut self, batch: &Batch, tau: f32) -> Result<Output> {
        let mut out = Uniform.run(batch, tau)?;
        if batch.n > 1 {
            if self.opening {
                out.draw[0] = f32::NAN;
            } else {
                let legal = batch.legal.iter().position(|m| *m != 0).unwrap();
                out.log_pi[legal] = f32::INFINITY;
            }
        }
        Ok(out)
    }
}

#[test]
fn malformed_opening_and_leaf_never_reach_the_shard() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("bad.npz");
    for (game, bal_threshold, init_threshold, draw_rule) in [
        ("xiangqi", 0.35, 0.50, false),
        ("gomoku15_multirule", 0.60, 0.60, true),
    ] {
        for (opening, expected) in [(true, "draw in opening"), (false, "log_pi in leaf")] {
            let seed = (0..)
                .find(|&s| {
                    let mut rng = fastrand::Rng::with_seed(s);
                    if draw_rule {
                        let _ = rng.u8(0..3);
                    }
                    let p = rng.f64();
                    if opening {
                        p < bal_threshold
                    } else {
                        p >= init_threshold
                    }
                })
                .unwrap();
            let task = Task {
                game,
                actor: "test",
                epoch: 0,
                round: 1,
                seq: 1,
                width: 384,
                depth: 12,
                parallel: 1,
                full_evals: 32,
                fast_evals: 1,
                max_considered_actions: 16,
                target: 1,
                estimated_cost: None,
                seed,
                root_outputs: false,
            };
            let error = play(
                &file,
                &task,
                &mut Fault { opening },
                &mut RegretPool::default(),
                |_, _| Ok(()),
            )
            .err()
            .unwrap()
            .to_string();
            assert!(
                error.starts_with("device_self_check_failed") && error.contains(expected),
                "{game}: {error}"
            );
            assert!(!file.exists());
        }
    }
}
