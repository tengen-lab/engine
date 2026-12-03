use anyhow::{ensure, Context, Result};
use clap::{Parser, ValueEnum};
use serde::Deserialize;
use serde_json::json;
use std::{
    collections::BTreeMap,
    fs,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    process::Command,
    time::{Duration, Instant},
};
use tengen_infer::{open, reference, Backend, Batch, Inference, Output, Precision};

#[derive(Clone, Copy, ValueEnum)]
enum Driver {
    Cuda,
    OrtWebgpu,
    OrtCuda,
    Reference,
}
#[derive(Clone, Copy, ValueEnum)]
enum Arithmetic {
    Float32,
    Float16,
    Bfloat16,
}

#[derive(Parser)]
struct Args {
    #[arg(long, value_enum)]
    backend: Driver,
    #[arg(long, value_enum, default_value = "float16")]
    precision: Arithmetic,
    #[arg(long)]
    weights: PathBuf,
    #[arg(long)]
    input: PathBuf,
    #[arg(long)]
    output: PathBuf,
    #[arg(long, default_value_t = 0)]
    device: usize,
    #[arg(long, default_value_t = 0)]
    bench: u64,
    #[arg(long, value_delimiter = ',', default_value = "32,64,128,256")]
    batches: Vec<usize>,
}

#[derive(Deserialize)]
struct Manifest {
    n: usize,
    n_cells: usize,
    n_actions: usize,
}
fn save(path: &Path, xs: &[f32]) -> Result<()> {
    let mut f = BufWriter::new(fs::File::create(path)?);
    for v in xs {
        f.write_all(&v.to_le_bytes())?;
    }
    f.flush()?;
    Ok(())
}

fn resident_mib() -> Option<u64> {
    let output = Command::new("nvidia-smi")
        .args([
            "--query-compute-apps=pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    let id = std::process::id().to_string();
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .find_map(|l| {
            let (p, m) = l.split_once(',')?;
            if p.trim() == id {
                m.trim().parse().ok()
            } else {
                None
            }
        })
}

fn main() -> Result<()> {
    let args = Args::parse();
    let spec: Manifest = serde_json::from_slice(&fs::read(args.input.join("manifest.json"))?)?;
    let t = fs::read(args.input.join("tokens.u8"))?;
    let m = fs::read(args.input.join("legal.u8"))?;
    let tau = fs::read(args.input.join("tau.f32"))?;
    ensure!(
        spec.n > 0
            && Some(t.len()) == spec.n.checked_mul(spec.n_cells)
            && Some(m.len()) == spec.n.checked_mul(spec.n_actions)
            && Some(tau.len()) == spec.n.checked_mul(4),
        "input shape differs from manifest"
    );
    let tau: Vec<_> = tau
        .chunks_exact(4)
        .map(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]]))
        .collect();
    let precision = match args.precision {
        Arithmetic::Float32 => Precision::Float32,
        Arithmetic::Float16 => Precision::Float16,
        Arithmetic::Bfloat16 => Precision::BFloat16,
    };
    let start = Instant::now();
    let mut engine: Box<dyn Inference> = match args.backend {
        Driver::Reference => reference(&args.weights, precision),
        Driver::Cuda => open(Backend::Cuda, args.device, &args.weights),
        Driver::OrtWebgpu => open(Backend::OrtWebGpu, args.device, &args.weights),
        Driver::OrtCuda => open(Backend::OrtCuda, args.device, &args.weights),
    }?;
    let load = start.elapsed();
    let mut first = None;
    let mut groups = BTreeMap::new();
    for (i, &v) in tau.iter().enumerate() {
        groups.entry(v.to_bits()).or_insert_with(Vec::new).push(i);
    }
    let mut result = Output {
        log_pi: vec![0.; m.len()],
        value: vec![0.; spec.n],
        draw: vec![0.; spec.n],
    };
    let gather = |rows: &[usize]| {
        let collect = |data: &[u8], width: usize| {
            rows.iter()
                .flat_map(|r| data[r * width..(r + 1) * width].iter().copied())
                .collect::<Vec<_>>()
        };
        (collect(&t, spec.n_cells), collect(&m, spec.n_actions))
    };
    for (bits, ix) in groups {
        for ix in ix.chunks(256) {
            let (tokens, legal) = gather(ix);
            let out = engine.run(
                &Batch {
                    n: ix.len(),
                    tokens: &tokens,
                    legal: &legal,
                },
                f32::from_bits(bits),
            )?;
            first.get_or_insert_with(|| start.elapsed());
            for (j, &i) in ix.iter().enumerate() {
                result.log_pi[i * spec.n_actions..(i + 1) * spec.n_actions]
                    .copy_from_slice(&out.log_pi[j * spec.n_actions..(j + 1) * spec.n_actions]);
                result.value[i] = out.value[j];
                result.draw[i] = out.draw[j];
            }
        }
    }
    fs::create_dir_all(&args.output)?;
    for (name, xs) in [
        ("log_pi", &result.log_pi),
        ("value", &result.value),
        ("draw", &result.draw),
    ] {
        save(&args.output.join(format!("{name}.f32")), xs)?;
    }
    println!(
        "{}",
        json!({"load_seconds":load.as_secs_f64(),"first_result_seconds":first.context("empty fixture")?.as_secs_f64(),"precision":format!("{:?}",engine.precision())})
    );
    if args.bench > 0 {
        for &n in &args.batches {
            ensure!(n > 0, "benchmark batch is zero");
            let rows = (0..n).map(|i| i % spec.n).collect::<Vec<_>>();
            let (tokens, legal) = gather(&rows);
            let batch = Batch {
                n,
                tokens: &tokens,
                legal: &legal,
            };
            engine.run(&batch, tau[0])?;
            let start = Instant::now();
            let mut rows = 0;
            while start.elapsed() < Duration::from_secs(args.bench) {
                std::hint::black_box(engine.run(&batch, tau[0])?);
                rows += n;
            }
            let elapsed = start.elapsed().as_secs_f64();
            println!(
                "{}",
                json!({"batch":n,"evaluations":rows,"seconds":elapsed,"evals_per_second":rows as f64/elapsed,"resident_mib":resident_mib()})
            );
        }
    }
    Ok(())
}
