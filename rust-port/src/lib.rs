//! Moenet reference decoder with optional CUDA and streamed expert lanes.
pub type Result<T> = std::result::Result<T, String>;
#[path = "../admission.rs"]
mod admission;
pub mod binding;
pub mod border;
#[path = "../border_bounds.rs"]
mod border_bounds;
#[cfg(feature = "cuda")]
pub mod cuda;
pub mod exact;
pub mod execution;
pub mod expert_wire;
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[path = "../gpu_bounds.rs"]
mod gpu_bounds;
pub mod hierarchy;
pub mod nano_search;
pub mod owner_prices;
pub mod private;
#[cfg(test)]
mod private_integration;
pub mod private_price;
pub mod private_quotes;
pub mod private_search;
#[cfg(unix)]
mod readers;
pub mod roster;

#[path = "../bpe.rs"]
mod bpe;
#[cfg(feature = "parallel")]
mod cpu_pool;
#[cfg(feature = "parallel")]
pub use cpu_pool::CpuPool;
#[path = "../experts.rs"]
mod experts;
mod ggml_dot;
pub mod gguf;
#[cfg(all(feature = "mapped", windows, target_pointer_width = "64"))]
pub use moenet_checkpoint_map::PinGuard;
pub mod grammar;
pub mod grouped;
mod iq2;
#[path = "../iqdot.rs"]
mod iqdot;
#[path = "../kdot.rs"]
mod kdot;
mod kquant;
pub mod load;
pub mod manifest;
#[cfg(feature = "simd")]
mod packed;
#[cfg(feature = "mapped")]
mod paging;
/// Page size, physical and free bytes of this computer, where known.
#[cfg(feature = "mapped")]
pub use moenet_checkpoint_map::memory;
#[path = "../pipeline.rs"]
mod pipeline;
pub use pipeline::{verified_block, verified_rows, Window};
pub mod placement;
mod prefetch;
pub mod prefill;
#[path = "../prefill_bounds.rs"]
mod prefill_bounds;
pub mod pricing;
mod profile;
pub use profile::DecodeProfile;
#[path = "../quant.rs"]
mod quant;
pub mod rad;
mod residency;
#[path = "../resident.rs"]
mod resident;
#[path = "../router.rs"]
pub mod router;
mod target;
pub mod tokenizer;
pub mod weights;
pub use target::{ExpertRead, Target};
mod chain;
mod dispatch;
pub use chain::Chain;
mod math;
mod mixer;
mod model;
mod target_pin;
pub use target_pin::target_pin;
mod segment;
pub use dispatch::{Options, Pool, Selection};
pub use math::readout;
pub use model::{Block, Config, Family, Ffn, MixerKind, Shape, Weights};
pub use segment::Segment;
#[cfg(test)]
mod checkpoint_tests;
