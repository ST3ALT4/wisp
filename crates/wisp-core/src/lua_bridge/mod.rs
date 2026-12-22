//! Host SDK bridge, configuration merger, and custom Lua harness runner connecting `wisp-core` to `wisp-lua`.

mod config_mapper;
mod harness;
mod limits;
mod roles;
mod sdk;
pub(crate) mod simple;

pub use config_mapper::{apply_lua_overrides, apply_lua_state, build_lua_runtime_config};
pub use harness::{
    CustomHarnessOutput, CustomHarnessRequest, drain_sdk_events, run_custom_lua_harness,
};
pub use sdk::CoreSdkBridge;
pub(crate) use simple::model_stem;
