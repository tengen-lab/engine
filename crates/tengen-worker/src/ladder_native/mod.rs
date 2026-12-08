//! Pure-Rust `native-cuda` public engine ladder runner (zero Python/PyTorch required).

pub mod infer_pool;
pub mod packs;
pub mod runner;
pub mod uci;

pub use infer_pool::{
    parse_cuda_device_ordinal, parse_reuse_budget_mode, probe_native_cuda_index,
    reuse_budget_mode_label, validate_smart_pruning_factor, LadderSearchParams,
    DEFAULT_MAX_LEAVES_PER_WAVE,
};
pub use runner::{run_native_ladder, NativeLadderConfig};
