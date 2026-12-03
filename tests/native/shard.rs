//! Acceptance entry point for the native actor libraries. Build as a tengen-selfplay example.
use anyhow::{ensure, Result};
use std::path::Path;
use tengen_infer::{open, Backend};
use tengen_selfplay::{play, RegretPool, Task};

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(args.len() == 4, "usage: acceptance WEIGHTS OUTPUT BUDGET SEED");
    let output = Path::new(&args[1]);
    ensure!(!output.exists(), "output already exists");
    let mut model = open(Backend::Cuda, 0, Path::new(&args[0]))?;
    let task = Task {
        actor: "native-cuda-acceptance",
        epoch: 0,
        round: 1,
        seq: 1,
        width: 384,
        depth: 12,
        parallel: 256,
        full_evals: 32,
        target: args[2].parse()?,
        estimated_cost: Some(105468.0 / 109.0),
        seed: args[3].parse()?,
    };
    let result = play(output, &task, &mut *model, &mut RegretPool::default(), |_, _| Ok(()))?;
    println!("{}", result.meta);
    Ok(())
}
