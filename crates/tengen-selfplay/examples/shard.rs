//! CPU interoperability check. Optional positional arguments run a PyTorch inference child.
use anyhow::{ensure, Context, Result};
use std::{
    io::{Read, Write},
    path::Path,
    process::{Child, Command, Stdio},
};
use tengen_infer::{Batch, DeviceInfo, Inference, Output, Precision, Uniform};
use tengen_selfplay::{play, RegretPool, Task};

struct Python(Child);

impl Inference for Python {
    fn load(&mut self, _: &Path) -> Result<()> {
        anyhow::bail!("fixture loads weights at startup")
    }
    fn run(&mut self, b: &Batch, tau: f32) -> Result<Output> {
        let stdin = self.0.stdin.as_mut().unwrap();
        stdin.write_all(&(b.n as u32).to_le_bytes())?;
        stdin.write_all(&tau.to_le_bytes())?;
        stdin.write_all(b.tokens)?;
        stdin.write_all(b.legal)?;
        stdin.flush()?;
        let mut read = |len: usize| -> Result<Vec<f32>> {
            let mut bytes = vec![0; len * 4];
            self.0.stdout.as_mut().unwrap().read_exact(&mut bytes)?;
            Ok(bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect())
        };
        Ok(Output {
            log_pi: read(b.legal.len())?,
            value: read(b.n)?,
            draw: read(b.n)?,
        })
    }
    fn precision(&self) -> Precision {
        Precision::Float32
    }
    fn device(&self) -> DeviceInfo {
        Uniform.device()
    }
}

impl Drop for Python {
    fn drop(&mut self) {
        drop(self.0.stdin.take());
        let _ = self.0.wait();
    }
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(
        args.len() >= 4,
        "usage: shard OUTPUT TARGET FULL_EVALS SEED [PYTHON SCRIPT ARGS...]"
    );
    let mut model: Box<dyn Inference> = if let Some(command) = args.get(4) {
        Box::new(Python(
            Command::new(command)
                .args(&args[5..])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .context("start test model")?,
        ))
    } else {
        Box::new(Uniform)
    };
    let game = std::env::var("TENGEN_GAME").unwrap_or_else(|_| "xiangqi".into());
    let width: usize = std::env::var("TENGEN_WIDTH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(384);
    let depth: usize = std::env::var("TENGEN_DEPTH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(12);
    let fast_evals: usize = std::env::var("TENGEN_FAST_EVALS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let max_considered_actions: usize = std::env::var("TENGEN_MAX_CONSIDERED")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(16);
    let t = Task {
        game: &game,
        actor: "native-cpu-fixture",
        epoch: 0,
        round: 1,
        seq: 1,
        width,
        depth,
        parallel: 256,
        full_evals: args[2].parse()?,
        fast_evals,
        max_considered_actions,
        target: args[1].parse()?,
        estimated_cost: None,
        seed: args[3].parse()?,
        root_outputs: std::env::var_os("TENGEN_ROOT_OUTPUTS").is_some(),
    };
    let shard = play(
        Path::new(&args[0]),
        &t,
        &mut *model,
        &mut RegretPool::default(),
        |_, _| Ok(()),
    )?;
    println!("{}", shard.meta);
    Ok(())
}
