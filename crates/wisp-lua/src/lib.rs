//! LuaJIT extension contracts, capability sandbox, trust registry, and pure safe worker runtime.

pub mod capabilities;
pub mod config_types;
pub mod error;
pub mod renames;
pub mod runtime;
pub mod trust;

pub use capabilities::{Capability, CapabilitySet, HookEvent};
pub use config_types::{
    DEFAULT_MAX_INSTRUCTIONS_PER_HOOK, DEFAULT_MAX_MEMORY_KIB, HarnessDescriptor, LlamaOverrides,
    LuaAgentOverrides, LuaAssistantRole, LuaBackendCapabilitiesOverrides, LuaBackendExecOverrides,
    LuaBackendPathsOverrides, LuaBackendSpec, LuaCommandSandbox, LuaCompaction, LuaConfigOverrides,
    LuaIdeOverrides, LuaMachine, LuaMachineSpec, LuaModeSpec, LuaModelSpec, LuaPromptOverrides,
    LuaRoleSpec, LuaRuntimeConfig, LuaSamplingOverrides, LuaSamplingProfiles, LuaScriptLimits,
    LuaSpeculativeSpec, LuaSysInfo, LuaToolDescriptor, LuaToolOutput, LuaToolsOverrides,
    LuaVerifyOverrides,
};
pub use error::LuaRuntimeError;
pub use renames::explain_renamed;
pub use trust::TrustRegistry;

/// Embedded LuaLS `---@meta wisp` type definitions for IDE autocomplete and type checking.
pub const WISP_META_LUA: &str = include_str!("../meta/wisp.lua");
