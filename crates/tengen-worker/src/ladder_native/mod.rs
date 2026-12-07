//! Pure-Rust `native-cuda` public engine ladder runner (zero Python/PyTorch required).

pub mod infer_pool;
pub mod packs;
pub mod runner;
pub mod uci;

pub use infer_pool::{parse_cuda_device_ordinal, probe_native_cuda_index};
pub use runner::{run_native_ladder, NativeLadderConfig};
