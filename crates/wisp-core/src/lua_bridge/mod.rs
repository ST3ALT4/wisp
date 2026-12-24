//! Host SDK bridge, configuration merger, and custom Lua harness runner connecting `wisp-core` to `wisp-lua`.

mod config_mapper;
#[cfg(test)]
mod config_samples;
mod harness;
mod limits;
mod prefix;
mod roles;
mod sdk;
mod server_start;
pub(crate) mod simple;

pub use config_mapper::{apply_lua_state, build_lua_runtime_config};
pub use harness::{
    CustomHarnessOutput, CustomHarnessRequest, drain_sdk_events, run_custom_lua_harness,
};
pub(crate) use prefix::{PrefixParts, PrefixTarget, apply_prefix_hook};
pub use sdk::CoreSdkBridge;
pub use server_start::LuaServerTuner;
