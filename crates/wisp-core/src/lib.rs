//! Orchestration layer for `wisp`: agent loop, role routing, Lua bridge, benchmarks, IDE adapters,
//! and the UDS daemon runtime.
//!
//! Leaf subsystems live in their own crates and are re-exported here under their historical
//! module names, so `wisp_core::config`, `wisp_core::inference`, etc. keep working.

pub mod agent;
pub mod bench;
pub mod daemon;
pub mod error;
pub mod gates;
pub mod ide_adapters;
pub mod lua_bridge;
mod pressure;
pub mod routing;

pub use wisp_config as config;
pub use wisp_inference as inference;
pub use wisp_inference::child_manager;
pub use wisp_inference::{build_provider, build_provider_for_backend};
pub use wisp_store as store;
pub use wisp_sysprobe as sysprobe;
pub use wisp_tools as tools;
pub use wisp_tools::context;
