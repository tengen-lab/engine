mod cpu;
mod cuda;
mod cuda_driver;
mod model;

use anyhow::{bail, ensure, Result};
use std::path::Path;

/// The declared network uses an architecture or operation this backend cannot evaluate.
#[derive(Debug)]
pub struct UnsupportedNetwork(pub String);

impl std::fmt::Display for UnsupportedNetwork {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for UnsupportedNetwork {}

#[derive(Debug)]
pub struct NetworkChanged;
impl std::fmt::Display for NetworkChanged {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("new weights use a different network specification")
    }
}
impl std::error::Error for NetworkChanged {}

/// The device ran out of memory while allocating model weights or scratch buffers.
#[derive(Debug)]
pub struct OutOfMemory(pub String);
impl std::fmt::Display for OutOfMemory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for OutOfMemory {}

pub struct Batch<'a> {
    pub n: usize,
    pub tokens: &'a [u8],
    pub legal: &'a [u8],
}

#[derive(Debug, Default)]
pub struct Output {
    pub log_pi: Vec<f32>,
    pub value: Vec<f32>,
    pub draw: Vec<f32>,
}

impl Output {
    fn clear(&mut self) {
        self.log_pi.clear();
        self.value.clear();
        self.draw.clear();
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Precision {
    Float32 = 0,
    BFloat16 = 1,
    Float16 = 2,
}

#[derive(Clone, Debug)]
pub struct DeviceInfo {
    pub name: String,
    pub memory_bytes: u64,
    pub uuid: String,
    pub driver_version: String,
}

#[derive(Debug)]
pub struct CudaDevice {
    pub info: DeviceInfo,
    pub api_version: i32,
    pub compute_capability: i32,
}

/// Inspect a CUDA-visible ordinal without creating a context or loading kernels.
pub fn inspect_cuda(ordinal: usize) -> Result<Option<CudaDevice>> {
    cuda_driver::inspect(ordinal)
}

pub trait Inference: Send {
    fn load(&mut self, weights: &Path) -> Result<()>;
    fn run(&mut self, batch: &Batch, tau: f32) -> Result<Output>;
    fn run_into(&mut self, batch: &Batch, tau: f32, out: &mut Output) -> Result<()> {
        *out = self.run(batch, tau)?;
        Ok(())
    }
    fn precision(&self) -> Precision;
    fn device(&self) -> DeviceInfo;

    /// Load an additional weight set of the same network specification into a resident slot.
    fn load_slot(&mut self, _weights: &Path) -> Result<usize> {
        bail!("resident weight slots are not supported by this backend")
    }

    /// Select which resident weight slot serves subsequent `run` calls (0 is the primary model).
    fn select_slot(&mut self, slot: usize) -> Result<()> {
        ensure!(
            slot == 0,
            "resident weight slots are not supported by this backend"
        );
        Ok(())
    }

    /// Release all extra resident weight slots (> 0) and select slot 0.
    fn clear_slots(&mut self) {}
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Cuda,
}

pub fn probe(backend: Backend, device: usize) -> Result<DeviceInfo> {
    match backend {
        Backend::Cuda => cuda::probe(device),
    }
}
pub fn open(backend: Backend, device: usize, weights: &Path) -> Result<Box<dyn Inference>> {
    match backend {
        Backend::Cuda => Ok(Box::new(cuda::Cuda::open(device, weights)?)),
    }
}

pub fn reference(weights: &Path, precision: Precision) -> Result<Box<dyn Inference>> {
    Ok(Box::new(cpu::Cpu::new(model::Model::load(
        weights, precision, precision, false,
    )?)))
}

/// A uniform policy for search fixtures. It never loads learned weights.
pub struct Uniform;

impl Inference for Uniform {
    fn load(&mut self, _weights: &Path) -> Result<()> {
        bail!("the uniform test model has no weights")
    }

    fn run(&mut self, batch: &Batch, tau: f32) -> Result<Output> {
        ensure!(
            tau.is_finite() && tau > 0.0,
            "expected a positive temperature"
        );
        let mut log_pi = Vec::with_capacity(batch.legal.len());
        if batch.n > 0 {
            let actions = batch.legal.len() / batch.n;
            ensure!(
                actions > 0 && actions * batch.n == batch.legal.len(),
                "invalid mask shape"
            );
            for row in batch.legal.chunks_exact(actions) {
                let count = row.iter().filter(|&&legal| legal != 0).count();
                ensure!(count > 0, "position has no legal moves");
                let prob = -(count as f32).ln();
                log_pi.extend(
                    row.iter()
                        .map(|&x| if x == 0 { f32::NEG_INFINITY } else { prob }),
                );
            }
        }
        Ok(Output {
            log_pi,
            value: vec![0.0; batch.n],
            draw: vec![1.0 / 3.0; batch.n],
        })
    }

    fn precision(&self) -> Precision {
        Precision::Float32
    }

    fn device(&self) -> DeviceInfo {
        DeviceInfo {
            name: "uniform test model".into(),
            memory_bytes: 0,
            uuid: String::new(),
            driver_version: String::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_respects_each_mask() {
        let out = Uniform
            .run(
                &Batch {
                    n: 2,
                    tokens: &[],
                    legal: &[0, 1, 0, 1, 0, 1],
                },
                1.0,
            )
            .unwrap();
        assert_eq!(
            out.log_pi,
            [
                f32::NEG_INFINITY,
                0.0,
                f32::NEG_INFINITY,
                -2f32.ln(),
                f32::NEG_INFINITY,
                -2f32.ln()
            ]
        );
        assert_eq!(out.value, [0.0, 0.0]);
        assert_eq!(out.draw, [1.0 / 3.0; 2]);
    }
}
