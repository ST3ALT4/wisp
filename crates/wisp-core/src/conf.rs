//! Plain-text `wisp.conf` parser and self-documented default template generator.

use std::fs;
use std::path::Path;

use wisp_proto::{
    BackendKind, ChildLifelinePolicy, MachineProfile, ModelTier, SubagentSchedulingMode, WarmupMode,
};

use crate::config::{
    LlamaServerConfig, WispConfig, parse_child_lifeline, parse_cpu_list, parse_orchestration_mode,
};
use crate::error::CoreError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConfSection {
    Root,
    Orchestrator,
    Tools,
    Verify,
    Ide,
    Llama,
    FastLlama,
    Lua,
}

/// Load and apply a plain-text `wisp.conf` file onto `cfg` if it exists.
pub fn load_conf_file(path: &Path, cfg: &mut WispConfig) -> Result<(), CoreError> {
    let raw = fs::read_to_string(path)?;
    parse_wisp_conf(&raw, cfg)
}

/// Parse plain-text `key = value` `wisp.conf` contents and apply them onto `cfg`.
pub fn parse_wisp_conf(raw: &str, cfg: &mut WispConfig) -> Result<(), CoreError> {
    let mut section = ConfSection::Root;

    for (line_no, raw_line) in raw.lines().enumerate() {
        let stripped = strip_inline_comment(raw_line).trim();
        if stripped.is_empty() {
            continue;
        }
        if stripped.starts_with('[') && stripped.ends_with(']') {
            let name = stripped[1..stripped.len() - 1].trim().to_ascii_lowercase();
            section = match name.as_str() {
                "" | "harness" | "wisp" | "general" => ConfSection::Root,
                "orchestrator" | "child" => ConfSection::Orchestrator,
                "tools" => ConfSection::Tools,
                "verify" => ConfSection::Verify,
                "ide" | "nvim" => ConfSection::Ide,
                "llama" | "llama_cpp" | "think" => ConfSection::Llama,
                "fast_llama" | "fast" => ConfSection::FastLlama,
                "lua" => ConfSection::Lua,
                other => {
                    return Err(CoreError::Config(format!(
                        "wisp.conf line {}: unknown section '[{other}]'",
                        line_no + 1
                    )));
                }
            };
            continue;
        }

        let Some((raw_key, raw_val)) = stripped.split_once('=') else {
            return Err(CoreError::Config(format!(
                "wisp.conf line {}: expected 'key = value'",
                line_no + 1
            )));
        };
        let key = raw_key.trim().to_ascii_lowercase();
        let val = unquote_value(raw_val.trim());

        match section {
            ConfSection::Root => apply_root_key(cfg, &key, &val, line_no + 1)?,
            ConfSection::Orchestrator => apply_orchestrator_key(cfg, &key, &val, line_no + 1)?,
            ConfSection::Tools => apply_tools_key(cfg, &key, &val, line_no + 1)?,
            ConfSection::Verify => apply_verify_key(cfg, &key, &val, line_no + 1)?,
            ConfSection::Ide => apply_ide_key(cfg, &key, &val, line_no + 1)?,
            ConfSection::Llama => apply_llama_key(&mut cfg.llama, &key, &val, line_no + 1)?,
            ConfSection::FastLlama => {
                apply_llama_key(&mut cfg.fast_llama, &key, &val, line_no + 1)?
            }
            ConfSection::Lua => apply_lua_key(cfg, &key, &val, line_no + 1)?,
        }
    }

    if !cfg.llamacpp_url_explicit {
        cfg.llamacpp_url = format!("http://{}:{}", cfg.llama.host, cfg.llama.port);
    }
    if cfg.fast_llamacpp_url.is_none() && cfg.fast_llama.model.is_some() {
        cfg.fast_llamacpp_url = Some(format!(
            "http://{}:{}",
            cfg.fast_llama.host, cfg.fast_llama.port
        ));
    }

    Ok(())
}

fn apply_root_key(
    cfg: &mut WispConfig,
    key: &str,
    val: &str,
    line_no: usize,
) -> Result<(), CoreError> {
    match key {
        "backend" => {
            cfg.backend = match val.to_ascii_lowercase().as_str() {
                "llama_cpp" | "llamacpp" | "llama-server" => BackendKind::LlamaCpp,
                "ollama" => BackendKind::Ollama,
                "mock" => BackendKind::Mock,
                other => {
                    return Err(CoreError::Config(format!(
                        "wisp.conf line {line_no}: unknown backend '{other}'"
                    )));
                }
            };
        }
        "machine_profile" | "profile" => {
            cfg.machine_profile = match val.to_ascii_lowercase().as_str() {
                "pure_ai" | "pure-ai" | "ai" => MachineProfile::PureAi,
                "eco" | "low_power" => MachineProfile::Eco,
                "daily_driver" | "daily-driver" | "desktop" => MachineProfile::DailyDriver,
                other => {
                    return Err(CoreError::Config(format!(
                        "wisp.conf line {line_no}: unknown machine_profile '{other}'"
                    )));
                }
            };
        }
        "os_reserved_cores" => cfg.os_reserved_cores = parse_opt_usize(val, line_no)?,
        "llamacpp_url" => {
            cfg.llamacpp_url = normalize_url(val);
            cfg.llamacpp_url_explicit = true;
        }
        "fast_llamacpp_url" => {
            cfg.fast_llamacpp_url = if val.is_empty() {
                None
            } else {
                Some(normalize_url(val))
            };
        }
        "ollama_url" => cfg.ollama_url = normalize_url(val),
        "default_tier" => {
            cfg.default_tier = match val.to_ascii_lowercase().as_str() {
                "fast" => ModelTier::Fast,
                _ => ModelTier::Think,
            };
        }
        "fast_model" => cfg.fast_model_override = non_empty(val),
        "think_model" => cfg.think_model_override = non_empty(val),
        "threads" => cfg.inference_threads_override = parse_opt_usize(val, line_no)?,
        "num_ctx" => cfg.num_ctx_override = parse_opt_u32(val, line_no)?,
        "harness_cpus" => {
            let parsed = parse_cpu_list(val);
            cfg.harness_cpus_override = if parsed.is_empty() {
                None
            } else {
                Some(parsed)
            };
        }
        "subagent_mode" => {
            cfg.subagent_mode = match val.to_ascii_lowercase().as_str() {
                "serialized" | "shared" => SubagentSchedulingMode::SerializedCompute,
                _ => SubagentSchedulingMode::ReservedCoreConcurrent,
            };
        }
        "primary_slot" => {
            cfg.primary_slot = val.parse::<i32>().map_err(|_| {
                CoreError::Config(format!("wisp.conf line {line_no}: invalid primary_slot"))
            })?;
        }
        "warmup" => {
            cfg.warmup_mode = match val.to_ascii_lowercase().as_str() {
                "ping" => WarmupMode::Ping,
                "off" | "none" | "false" | "0" => WarmupMode::Off,
                _ => WarmupMode::Prefix,
            };
        }
        "min_avail_ram_mib" => {
            cfg.min_avail_ram_mib = if val.eq_ignore_ascii_case("auto") || val.is_empty() {
                None
            } else {
                let v = val.parse::<u64>().map_err(|_| {
                    CoreError::Config(format!(
                        "wisp.conf line {line_no}: invalid min_avail_ram_mib"
                    ))
                })?;
                Some(v)
            };
        }
        "max_swap_used_mib" => {
            cfg.max_swap_used_mib = val.parse::<u64>().map_err(|_| {
                CoreError::Config(format!(
                    "wisp.conf line {line_no}: invalid max_swap_used_mib"
                ))
            })?;
        }
        "compaction_trigger_tokens" => {
            cfg.compaction_trigger_tokens = parse_opt_u32(val, line_no)?;
        }
        "default_harness" => cfg.default_harness = non_empty(val),
        "system_prompt" => cfg.system_prompt_override = non_empty(val),
        "system_prompt_append" => cfg.system_prompt_append = non_empty(val),
        "nvim_socket" => cfg.nvim_socket = non_empty(val),
        "max_steps" => {
            cfg.max_steps_default = val.parse::<u32>().map_err(|_| {
                CoreError::Config(format!("wisp.conf line {line_no}: invalid max_steps"))
            })?;
        }
        "auto_approve" => cfg.auto_approve_default = parse_bool(val, line_no)?,
        other => {
            return Err(CoreError::Config(format!(
                "wisp.conf line {line_no}: unknown key '{other}'"
            )));
        }
    }
    Ok(())
}

fn apply_orchestrator_key(
    cfg: &mut WispConfig,
    key: &str,
    val: &str,
    line_no: usize,
) -> Result<(), CoreError> {
    match key {
        "mode" => cfg.orchestrator.mode = parse_orchestration_mode(val),
        "child_lifeline" | "lifeline" => {
            let existing_ttl = match cfg.orchestrator.child_lifeline {
                ChildLifelinePolicy::IdleTtl { secs } => Some(secs),
                _ => None,
            };
            cfg.orchestrator.child_lifeline = parse_child_lifeline(val, existing_ttl);
        }
        "idle_ttl_secs" => {
            let secs = val.parse::<u64>().map_err(|_| {
                CoreError::Config(format!("wisp.conf line {line_no}: invalid idle_ttl_secs"))
            })?;
            if matches!(
                cfg.orchestrator.child_lifeline,
                ChildLifelinePolicy::IdleTtl { .. }
            ) {
                cfg.orchestrator.child_lifeline =
                    ChildLifelinePolicy::IdleTtl { secs: secs.max(1) };
            }
        }
        "child_slot" => {
            cfg.orchestrator.child_slot = val.parse::<i32>().map_err(|_| {
                CoreError::Config(format!("wisp.conf line {line_no}: invalid child_slot"))
            })?;
        }
        "spawn_child_server" => cfg.orchestrator.spawn_child_server = parse_bool(val, line_no)?,
        other => {
            return Err(CoreError::Config(format!(
                "wisp.conf line {line_no}: unknown [orchestrator] key '{other}'"
            )));
        }
    }
    Ok(())
}

fn apply_tools_key(
    cfg: &mut WispConfig,
    key: &str,
    val: &str,
    line_no: usize,
) -> Result<(), CoreError> {
    match key {
        "max_tools" => cfg.tools.max_tools = parse_opt_usize(val, line_no)?,
        "enabled" => cfg.tools.enabled = Some(parse_csv_list(val)),
        "disabled" => cfg.tools.disabled = parse_csv_list(val),
        "command_timeout_secs" => {
            cfg.tools.command_timeout_secs = val.parse::<u64>().map_err(|_| {
                CoreError::Config(format!(
                    "wisp.conf line {line_no}: invalid command_timeout_secs"
                ))
            })?;
        }
        other => {
            return Err(CoreError::Config(format!(
                "wisp.conf line {line_no}: unknown [tools] key '{other}'"
            )));
        }
    }
    Ok(())
}

fn apply_verify_key(
    cfg: &mut WispConfig,
    key: &str,
    val: &str,
    line_no: usize,
) -> Result<(), CoreError> {
    match key {
        "auto_verify" => cfg.verify.auto_verify = parse_bool(val, line_no)?,
        "lsp_diagnostics" => cfg.verify.lsp_diagnostics = parse_bool(val, line_no)?,
        "command" => cfg.verify.command = non_empty(val),
        "timeout_secs" => {
            cfg.verify.timeout_secs = val.parse::<u64>().map_err(|_| {
                CoreError::Config(format!("wisp.conf line {line_no}: invalid timeout_secs"))
            })?;
        }
        other => {
            return Err(CoreError::Config(format!(
                "wisp.conf line {line_no}: unknown [verify] key '{other}'"
            )));
        }
    }
    Ok(())
}

fn apply_ide_key(
    cfg: &mut WispConfig,
    key: &str,
    val: &str,
    line_no: usize,
) -> Result<(), CoreError> {
    match key {
        "adapter" => {
            if !val.trim().is_empty() {
                cfg.ide.adapter = val.trim().to_ascii_lowercase();
            }
        }
        "socket" => cfg.ide.socket = non_empty(val),
        "max_diagnostics" => {
            cfg.ide.max_diagnostics = val.parse::<usize>().map_err(|_| {
                CoreError::Config(format!("wisp.conf line {line_no}: invalid max_diagnostics"))
            })?;
        }
        "interactive_approval" => cfg.ide.interactive_approval = parse_bool(val, line_no)?,
        other => {
            return Err(CoreError::Config(format!(
                "wisp.conf line {line_no}: unknown [ide] key '{other}'"
            )));
        }
    }
    Ok(())
}

fn parse_csv_list(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

fn apply_llama_key(
    llama: &mut LlamaServerConfig,
    key: &str,
    val: &str,
    line_no: usize,
) -> Result<(), CoreError> {
    match key {
        "bin" => {
            if !val.is_empty() {
                llama.bin = val.to_string();
            }
        }
        "model" => llama.model = non_empty(val),
        "host" => {
            if !val.is_empty() {
                llama.host = val.to_string();
            }
        }
        "port" => {
            llama.port = val.parse::<u16>().map_err(|_| {
                CoreError::Config(format!("wisp.conf line {line_no}: invalid port"))
            })?;
        }
        "ctx_size" | "num_ctx" => llama.ctx_size = parse_opt_u32(val, line_no)?,
        "threads" => llama.threads = parse_opt_usize(val, line_no)?,
        "parallel" | "np" => {
            llama.parallel = val.parse::<u32>().map_err(|_| {
                CoreError::Config(format!("wisp.conf line {line_no}: invalid parallel"))
            })?;
        }
        "flash_attn" | "fa" => llama.flash_attn = parse_bool(val, line_no)?,
        "cache_type_k" | "ctk" => llama.cache_type_k = non_empty(val),
        "cache_type_v" | "ctv" => llama.cache_type_v = non_empty(val),
        "batch_size" | "b" => llama.batch_size = parse_opt_u32(val, line_no)?,
        "ubatch_size" | "ub" => llama.ubatch_size = parse_opt_u32(val, line_no)?,
        "lazy_mode" => llama.lazy_mode = parse_bool(val, line_no)?,
        "auto_start" => llama.auto_start = parse_bool(val, line_no)?,
        "extra_args" => {
            llama.extra_args = val.split_whitespace().map(ToString::to_string).collect();
        }
        other => {
            return Err(CoreError::Config(format!(
                "wisp.conf line {line_no}: unknown [llama] key '{other}'"
            )));
        }
    }
    Ok(())
}

fn apply_lua_key(
    cfg: &mut WispConfig,
    key: &str,
    val: &str,
    line_no: usize,
) -> Result<(), CoreError> {
    match key {
        "enabled" => cfg.lua_enabled = parse_bool(val, line_no)?,
        "init" | "init_path" => cfg.lua_init_path = non_empty(val).map(Into::into),
        "capabilities" | "caps" => {
            cfg.lua_capabilities = Some(parse_csv_list(val));
        }
        "max_instructions" | "max_instructions_per_hook" => {
            cfg.lua_max_instructions = val.parse::<u32>().map_err(|_| {
                CoreError::Config(format!(
                    "wisp.conf line {line_no}: invalid max_instructions"
                ))
            })?;
        }
        "max_memory_kib" => {
            cfg.lua_max_memory_kib = val.parse::<usize>().map_err(|_| {
                CoreError::Config(format!("wisp.conf line {line_no}: invalid max_memory_kib"))
            })?;
        }
        other => {
            return Err(CoreError::Config(format!(
                "wisp.conf line {line_no}: unknown [lua] key '{other}'"
            )));
        }
    }
    Ok(())
}

fn strip_inline_comment(line: &str) -> &str {
    let mut in_single = false;
    let mut in_double = false;
    for (idx, ch) in line.char_indices() {
        match ch {
            '\'' if !in_double => in_single = !in_single,
            '"' if !in_single => in_double = !in_double,
            '#' | ';' if !in_single && !in_double => return &line[..idx],
            _ => {}
        }
    }
    line
}

fn unquote_value(val: &str) -> String {
    if val.len() >= 2
        && ((val.starts_with('"') && val.ends_with('"'))
            || (val.starts_with('\'') && val.ends_with('\'')))
    {
        val[1..val.len() - 1].to_string()
    } else {
        val.to_string()
    }
}

fn non_empty(val: &str) -> Option<String> {
    let trimmed = val.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn normalize_url(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.starts_with("http://")
        || trimmed.starts_with("https://")
        || trimmed.starts_with("unix://")
        || trimmed.starts_with("http+unix://")
    {
        trimmed.to_string()
    } else {
        format!("http://{trimmed}")
    }
}

fn parse_opt_u32(val: &str, line_no: usize) -> Result<Option<u32>, CoreError> {
    if val.eq_ignore_ascii_case("auto") || val.is_empty() {
        return Ok(None);
    }
    val.parse::<u32>().map(Some).map_err(|_| {
        CoreError::Config(format!("wisp.conf line {line_no}: invalid integer '{val}'"))
    })
}

fn parse_opt_usize(val: &str, line_no: usize) -> Result<Option<usize>, CoreError> {
    if val.eq_ignore_ascii_case("auto") || val.is_empty() {
        return Ok(None);
    }
    val.parse::<usize>().map(Some).map_err(|_| {
        CoreError::Config(format!("wisp.conf line {line_no}: invalid integer '{val}'"))
    })
}

fn parse_bool(val: &str, line_no: usize) -> Result<bool, CoreError> {
    match val.to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Ok(true),
        "false" | "0" | "no" | "off" => Ok(false),
        _ => Err(CoreError::Config(format!(
            "wisp.conf line {line_no}: invalid boolean '{val}'"
        ))),
    }
}

/// Canonical example configuration template embedded directly from `docs/wisp.conf.example`.
const DEFAULT_WISP_CONF_TEMPLATE: &str = include_str!("../../../docs/wisp.conf.example");

/// Render a complete, self-documented `wisp.conf` containing every supported setting.
///
/// Active defaults are enabled; disabled/optional settings are commented out with examples.
#[must_use]
pub fn render_default_conf() -> String {
    DEFAULT_WISP_CONF_TEMPLATE.to_string()
}

/// Render a commented starter `~/.config/wisp/init.lua` demonstrating customization and custom harnesses.
#[must_use]
pub fn render_default_init_lua() -> String {
    "\
-- ~/.config/wisp/init.lua — complete LuaJIT customization, orchestrator policy & custom harness SDK
-- Loaded via a pure safe Rust /usr/bin/luajit worker pinned to harness_cpu_ids (0ns overhead for unhooked steps).

wisp.setup({
  -- Machine profile & inference backend:
  -- machine_profile = \"daily_driver\", -- daily_driver | pure_ai | eco
  -- warmup = \"prefix\",
  -- system_prompt_append = \"Keep diffs minimal and idiomatic.\",

  -- Single-model vs orchestrator & child lifeline control:
  -- orchestrator = {
  --   mode = \"orchestrator\",             -- auto | single_model | orchestrator
  --   child_lifeline = \"free_immediately\", -- free_immediately | idle_ttl | wait_for_user
  --   idle_ttl_secs = 30,
  --   spawn_child_server = false,
  -- },

  -- Tool, verify, IDE & sandbox overrides:
  -- tools = { disabled = {}, command_timeout_secs = 30 },
  -- verify = { auto_verify = true, lsp_diagnostics = true, command = \"cargo check --quiet\" },
  -- ide = { adapter = \"auto\", interactive_approval = true },
})

-- Customize routing, sampling, or switch dynamically to single_model:
-- wisp.on(\"on_route\", function(ctx)
--   if ctx.has_lsp_diagnostics then
--     return { role = \"think\", reasoning_effort = \"low\" }
--   end
-- end)

-- Dynamically decide child lifeline after child completes (`free`, `keep`, or `idle_ttl`):
-- wisp.on(\"on_child_done\", function(ev)
--   if ev.duration_ms > 5000 then
--     return { action = \"keep\" } -- wait_for_user if heavy task might follow up
--   end
--   return { action = \"free\" }   -- free RAM immediately
-- end)

-- Guard or modify tool calls:
-- wisp.on(\"pre_tool_call\", function(call)
--   if call.name == \"run_command\" and call.arguments.command:match(\"rm %-rf\") then
--     return { action = \"deny\", reason = \"blocked destructive shell command\" }
--   end
--   return { action = \"allow\" }
-- end)

-- Register a completely new custom harness (run via `wisp run --harness quick_ask ...`):
wisp.register_harness(\"quick_ask\", {
  description = \"Zero-thinking direct answer using Slot 0\",
  run = function(ctx)
    local res = wisp.infer({
      role = \"think\",
      id_slot = 0,
      cache_prompt = true,
      reasoning_effort = \"off\",
      sampling = { temperature = 0.7, top_p = 0.80, top_k = 20, presence_penalty = 1.5, max_tokens = 512 },
      messages = {
        { role = \"system\", content = \"Answer concisely without filler.\" },
        { role = \"user\", content = ctx.prompt },
      },
    })
    return { text = res.text }
  end,
})
"
    .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_rendered_conf_parses_cleanly_and_supports_all_fields()
    -> Result<(), Box<dyn std::error::Error>> {
        let default_text = render_default_conf();
        let mut default_cfg = WispConfig::from_env();
        parse_wisp_conf(&default_text, &mut default_cfg)?;
        assert_eq!(default_cfg.machine_profile, MachineProfile::DailyDriver);
        assert_eq!(default_cfg.backend, BackendKind::LlamaCpp);
        assert_eq!(default_cfg.max_swap_used_mib, 512);

        let raw = r#"
# Main settings
machine_profile = pure_ai
os_reserved_cores = 0
backend = llama_cpp
warmup = prefix
min_avail_ram_mib = 1024
max_swap_used_mib = 256
default_harness = custom_tdd

[llama]
model = "/models/qwen4.gguf"
port = 8090
ctx_size = 12288
flash_attn = true
cache_type_k = q8_0
lazy_mode = true
extra_args = "--jinja --spec-type ngram-simple"

[fast_llama]
model = /models/qwen-0.6b.gguf
port = 8091

[lua]
enabled = true
capabilities = fs_read, fs_write, nvim_rpc, infer
"#;
        let mut cfg = WispConfig::from_env();
        parse_wisp_conf(raw, &mut cfg)?;

        assert_eq!(cfg.machine_profile, MachineProfile::PureAi);
        assert_eq!(cfg.os_reserved_cores, Some(0));
        assert_eq!(cfg.min_avail_ram_mib, Some(1024));
        assert_eq!(cfg.max_swap_used_mib, 256);
        assert_eq!(cfg.default_harness.as_deref(), Some("custom_tdd"));
        assert_eq!(cfg.llama.model.as_deref(), Some("/models/qwen4.gguf"));
        assert_eq!(cfg.llama.port, 8090);
        assert_eq!(cfg.llama.ctx_size, Some(12288));
        assert!(cfg.llama.lazy_mode);
        assert_eq!(cfg.lua_capabilities.as_ref().map(Vec::len), Some(4));

        let sections_raw = r#"
[orchestrator]
mode = single_model
child_lifeline = wait_for_user
child_slot = 1
spawn_child_server = true

[tools]
max_tools = 3
disabled = run_command
command_timeout_secs = 15

[verify]
auto_verify = true
command = "cargo test"
timeout_secs = 60

[ide]
adapter = nvim
max_diagnostics = 10
interactive_approval = false
"#;
        let mut s_cfg = WispConfig::from_env();
        parse_wisp_conf(sections_raw, &mut s_cfg)?;
        assert_eq!(
            s_cfg.orchestrator.mode,
            wisp_proto::OrchestrationMode::SingleModel
        );
        assert_eq!(
            s_cfg.orchestrator.child_lifeline,
            ChildLifelinePolicy::WaitForUser
        );
        assert_eq!(s_cfg.orchestrator.child_slot, 1);
        assert!(s_cfg.orchestrator.spawn_child_server);
        assert_eq!(s_cfg.tools.max_tools, Some(3));
        assert_eq!(s_cfg.tools.disabled, vec!["run_command"]);
        assert_eq!(s_cfg.verify.command.as_deref(), Some("cargo test"));
        assert_eq!(s_cfg.ide.adapter, "nvim");
        assert!(!s_cfg.ide.interactive_approval);
        Ok(())
    }
}
