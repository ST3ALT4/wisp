//! LuaJIT extension contracts, capability sandbox, trust registry, and pure safe worker runtime.

pub mod capabilities;
pub mod config_types;
pub mod error;
pub mod runtime;
pub mod trust;

pub use capabilities::{Capability, CapabilitySet, HookEvent};
pub use config_types::{
    HarnessDescriptor, LlamaOverrides, LuaAgentOverrides, LuaBackendCapabilitiesOverrides,
    LuaBackendConfig, LuaBackendExecOverrides, LuaBackendPathsOverrides, LuaConfigOverrides,
    LuaIdeOverrides, LuaModeSpec, LuaModelsOverrides, LuaOrchestratorOverrides, LuaPromptOverrides,
    LuaResourcesOverrides, LuaRoleSpec, LuaRuntimeConfig, LuaSamplingOverrides,
    LuaSamplingProfiles, LuaSandboxOverrides, LuaSysInfo, LuaToolDescriptor, LuaToolsOverrides,
    LuaVerifyOverrides,
};
pub use error::LuaRuntimeError;
pub use trust::TrustRegistry;

/// Embedded LuaLS `---@meta wisp` type definitions for IDE autocomplete and type checking.
pub const WISP_META_LUA: &str = include_str!("../meta/wisp.lua");
