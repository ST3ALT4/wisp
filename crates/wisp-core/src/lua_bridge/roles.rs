//! Lowers the three-layer Lua config (`backends` → `models` → `roles`) onto [`WispConfig`].
//!
//! Every `models` entry is resolved into a [`BackendConfig`] endpoint. `roles.main` becomes
//! `cfg.backend` and `roles.assistant` becomes `cfg.assistant`. Any other `roles` key
//! is a custom role that keeps its own model's endpoint, so Lua can route a turn to any model on
//! any backend.

use std::collections::BTreeMap;

use serde_json::Value;
use wisp_lua::{
    LlamaOverrides, LuaAssistantRole, LuaBackendSpec, LuaConfigOverrides, LuaModelSpec,
    LuaRoleSpec, LuaSpeculativeSpec,
};
use wisp_proto::{BackendKind, ChildLifelinePolicy, ReasoningEffort, WorksAs};

use crate::config::parsers::{
    normalize_http_url, parse_after, parse_backend_kind_strict, parse_reasoning_effort,
};
use crate::config::paths::default_llama_unix_socket;
use crate::config::{
    AssistantConfig, BackendConfig, BackendExecConfig, LlamaServerConfig, RoleConfig, RoleKeys,
    SpeculativeConfig, WispConfig,
};
use crate::error::CoreError;
use crate::lua_bridge::limits::{at_least, in_range};

/// Built-in role names; every other one is a custom role.
const RESERVED_ROLES: &[&str] = &["main", "assistant"];

/// Fields `roles.main` takes next to `model`.
const MAIN_ROLE_FIELDS: &[&str] = &["reasoning_effort", "max_tokens", "keep_thinking"];

/// Resolved model plus the bits of its spec that roles need.
struct ResolvedModel {
    endpoint: BackendConfig,
    preload: bool,
}

/// Resolve `backends` / `models` / `roles` onto `cfg`.
///
/// A config without any of the three sections keeps the baseline single `llama_cpp` endpoint.
///
/// # Errors
/// Returns [`CoreError::Config`] naming the offending key for bad references or shapes.
pub fn resolve_roles(cfg: &mut WispConfig, over: &LuaConfigOverrides) -> Result<(), CoreError> {
    let names_a_model = |(name, raw): (&String, &Value)| {
        RESERVED_ROLES.contains(&name.as_str()) || !raw.is_object() || raw.get("model").is_some()
    };
    if over.models.is_empty() && !over.roles.iter().any(names_a_model) {
        // No models declared: keep the baseline endpoint; custom roles run on it.
        cfg.roles.custom.clear();
        for (name, raw) in &over.roles {
            let spec: LuaRoleSpec = role_table(name, raw)?;
            cfg.roles
                .custom
                .insert(name.clone(), custom_role(name, &spec, None, None)?);
        }
        return Ok(());
    }

    let backends: BTreeMap<&str, BackendConfig> = over
        .backends
        .iter()
        .map(|(name, spec)| Ok((name.as_str(), backend_from_spec(name, spec)?)))
        .collect::<Result<_, CoreError>>()?;

    let mut models: BTreeMap<String, ResolvedModel> = BTreeMap::new();
    for (key, raw) in &over.models {
        models.insert(key.clone(), resolve_model(key, raw, &backends)?);
    }
    let have_models = join_keys(models.keys().map(String::as_str));

    let main_raw = over.roles.get("main").ok_or_else(|| {
        cfg_err(format!(
            "roles.main is required: the model that runs every step (have models: {have_models})"
        ))
    })?;
    let main_key = role_model_key("main", main_raw, MAIN_ROLE_FIELDS)?;
    let (main_effort, main_max_tokens, main_keep_thinking) = main_role_options(main_raw)?;
    let main = lookup(&models, "main", &main_key, &have_models)?;

    cfg.model_endpoints = models
        .iter()
        .map(|(k, m)| (k.clone(), m.endpoint.clone()))
        .collect();
    cfg.backend = main.endpoint.clone();
    cfg.models.main = main.endpoint.model.clone();
    cfg.models.threads = main.endpoint.llama.threads;
    cfg.models.num_ctx = main.endpoint.llama.ctx_size;
    if !main.preload {
        cfg.models.warmup = false;
    }

    cfg.assistant = None;
    let mut assistant_key = None;
    if let Some(raw) = over.roles.get("assistant") {
        let key = role_model_key(
            "assistant",
            raw,
            &[
                "works_as",
                "max_steps",
                "when",
                "after",
                "keep_warm_secs",
                "on_error",
                "max_calls",
                "max_tokens",
                "reasoning_effort",
                "context_tokens",
                "system_prompt",
            ],
        )?;
        let spec: LuaAssistantRole = role_table("assistant", raw)?;
        let adv = lookup(&models, "assistant", &key, &have_models)?;
        crate::config::WispConfig::check_assistant_server(
            &main_key,
            &main.endpoint,
            &key,
            &adv.endpoint,
        )?;
        cfg.assistant = Some(assistant_from_spec(&key, adv, &spec)?);
        assistant_key = Some(key);
    }

    cfg.roles.main_reasoning_effort = main_effort;
    cfg.roles.main_max_tokens = main_max_tokens;
    cfg.roles.main_keep_thinking = main_keep_thinking;

    cfg.role_keys = RoleKeys {
        main: Some(main_key.clone()),
        assistant: assistant_key,
    };

    let mut custom: BTreeMap<String, LuaRoleSpec> = BTreeMap::new();
    for (name, raw) in &over.roles {
        if RESERVED_ROLES.contains(&name.as_str()) {
            continue;
        }
        let spec: LuaRoleSpec = match raw {
            Value::String(key) => LuaRoleSpec {
                model: Some(key.clone()),
                ..Default::default()
            },
            other => role_table(name, other)?,
        };
        custom.insert(name.clone(), spec);
    }
    cfg.roles.custom.clear();
    for (name, spec) in &custom {
        let key = spec.model.clone().unwrap_or_else(|| main_key.clone());
        let model = lookup(&models, name, &key, &have_models)?;
        let own = (key != main_key).then_some(model);
        cfg.roles
            .custom
            .insert(name.clone(), custom_role(name, spec, Some(&key), own)?);
    }
    Ok(())
}

fn cfg_err(msg: String) -> CoreError {
    CoreError::Config(wisp_lua::explain_renamed(msg))
}

fn join_keys<'a>(keys: impl Iterator<Item = &'a str>) -> String {
    let v: Vec<&str> = keys.collect();
    if v.is_empty() {
        "none".to_string()
    } else {
        v.join(", ")
    }
}

fn lookup<'a>(
    models: &'a BTreeMap<String, ResolvedModel>,
    role: &str,
    key: &str,
    have: &str,
) -> Result<&'a ResolvedModel, CoreError> {
    models.get(key).ok_or_else(|| {
        cfg_err(format!(
            "roles.{role} = \"{key}\": no models.{key} (have: {have})"
        ))
    })
}

/// Read the model key of a role given as `"key"` or `{ model = "key", ... }`.
fn role_model_key(role: &str, raw: &Value, extra_fields: &[&str]) -> Result<String, CoreError> {
    match raw {
        Value::String(s) if !s.trim().is_empty() => Ok(s.trim().to_string()),
        Value::Object(map) => {
            for k in map.keys() {
                if k != "model" && !extra_fields.contains(&k.as_str()) {
                    let allowed = std::iter::once("model")
                        .chain(extra_fields.iter().copied())
                        .collect::<Vec<_>>()
                        .join(", ");
                    return Err(cfg_err(format!(
                        "roles.{role}: unknown field `{k}` (allowed: {allowed})"
                    )));
                }
            }
            map.get("model")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .ok_or_else(|| cfg_err(format!("roles.{role}: needs `model = \"<models key>\"`")))
        }
        _ => Err(cfg_err(format!(
            "roles.{role}: expected a models key string or a table with `model`"
        ))),
    }
}

/// Options of a `roles.main` table (a bare string sets none).
type MainRoleOptions = (Option<ReasoningEffort>, Option<u32>, Option<bool>);

/// `reasoning_effort`, `max_tokens` and `keep_thinking` from a `roles.main` table.
fn main_role_options(raw: &Value) -> Result<MainRoleOptions, CoreError> {
    let Value::Object(map) = raw else {
        return Ok((None, None, None));
    };
    let effort = match map.get("reasoning_effort") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(
            parse_reasoning_effort(s)
                .map_err(|e| cfg_err(format!("roles.main.reasoning_effort: {e}")))?,
        ),
        Some(_) => {
            return Err(cfg_err(
                "roles.main.reasoning_effort: expected \"off\", \"low\" or \"high\"".to_string(),
            ));
        }
    };
    let max_tokens = match map.get("max_tokens") {
        None | Some(Value::Null) => None,
        Some(v) => match v
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .filter(|n| *n > 0)
        {
            Some(n) => Some(n),
            None => {
                return Err(cfg_err(
                    "roles.main.max_tokens: expected a positive integer".to_string(),
                ));
            }
        },
    };
    let keep_thinking = match map.get("keep_thinking") {
        None | Some(Value::Null) => None,
        Some(Value::Bool(b)) => Some(*b),
        Some(_) => {
            return Err(cfg_err(
                "roles.main.keep_thinking: expected true or false".to_string(),
            ));
        }
    };
    Ok((effort, max_tokens, keep_thinking))
}

/// Decode a role table (a bare string decodes as the default spec).
fn role_table<T: serde::de::DeserializeOwned + Default>(
    role: &str,
    raw: &Value,
) -> Result<T, CoreError> {
    match raw {
        Value::String(_) => Ok(T::default()),
        other => {
            serde_json::from_value(other.clone()).map_err(|e| cfg_err(format!("roles.{role}: {e}")))
        }
    }
}

pub(super) fn unknown_kind(field: &str, got: &str) -> CoreError {
    cfg_err(format!(
        "{field}: unknown `{got}` (use \"llama_cpp\", \"ollama\", \"openai\" or \"mock\")"
    ))
}

fn backend_from_spec(name: &str, spec: &LuaBackendSpec) -> Result<BackendConfig, CoreError> {
    let mut dst = BackendConfig::primary_default();
    if let Some(ref k) = spec.kind {
        dst.kind = parse_backend_kind_strict(k)
            .ok_or_else(|| unknown_kind(&format!("backends.{name}.kind"), k))?;
    }
    if let Some(u) = spec.url.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        dst.url = Some(normalize_http_url(u));
    }
    if spec.remote == Some(true) && dst.url.is_none() && dst.kind == BackendKind::LlamaCpp {
        return Err(cfg_err(format!(
            "backends.{name}.remote: wisp runs this backend's servers itself; add the `url` of the other machine's server"
        )));
    }
    dst.remote = spec.remote;
    dst.api_key = non_empty(spec.api_key.as_deref());
    dst.api_key_env = non_empty(spec.api_key_env.as_deref());
    dst.headers.clone_from(&spec.headers);
    if let Some(ref paths) = spec.paths {
        dst.paths.chat = non_empty(paths.chat.as_deref());
        dst.paths.models = non_empty(paths.models.as_deref());
        dst.paths.health = non_empty(paths.health.as_deref());
    }
    if let Some(ref caps) = spec.capabilities {
        dst.capabilities.send_llama_fields = caps.send_llama_fields;
        dst.capabilities.send_reasoning_effort = caps.send_reasoning_effort;
    }
    if let Some(ref exec) = spec.exec {
        apply_exec(&mut dst.exec, exec);
    }
    Ok(dst)
}

/// A `device` setting: `"auto"`, `"cpu"` or a device id, which is checked when the server starts.
fn device_choice(field: &str, raw: Option<&str>) -> Result<Option<String>, CoreError> {
    let choice = non_empty(raw);
    if let Some(d) = choice.as_deref() {
        let word = d.to_ascii_lowercase();
        let meant = match word.as_str() {
            "off" | "cpu" | "none" => "cpu",
            "auto" => "auto",
            _ => d,
        };
        if meant != d {
            return Err(cfg_err(format!(
                "{field}: unknown `{d}`; did you mean \"{meant}\"? (use \"auto\", \"cpu\" or a device id from `llama-server --list-devices`)"
            )));
        }
    }
    Ok(choice)
}

fn non_empty(s: Option<&str>) -> Option<String> {
    s.map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

fn apply_exec(dst: &mut BackendExecConfig, be: &wisp_lua::LuaBackendExecOverrides) {
    if let Some(cmd) = non_empty(be.cmd.as_deref()) {
        dst.cmd = Some(cmd);
    }
    if let Some(ref args) = be.args {
        dst.args.clone_from(args);
    }
    for (k, v) in &be.env {
        dst.env.insert(k.clone(), v.clone());
    }
    if let Some(cwd) = non_empty(be.cwd.as_deref()) {
        dst.cwd = Some(cwd);
    }
    if let Some(secs) = be.ready_timeout_secs
        && secs > 0
    {
        dst.ready_timeout_secs = secs;
    }
    if let Some(auto) = be.auto_start {
        dst.auto_start = auto;
    }
}

fn resolve_model(
    key: &str,
    raw: &Value,
    backends: &BTreeMap<&str, BackendConfig>,
) -> Result<ResolvedModel, CoreError> {
    if !raw.is_object() {
        return Err(cfg_err(format!(
            "models.{key}: expected a table {{ backend = ..., file = ... | name = ... }}"
        )));
    }
    let spec: LuaModelSpec =
        serde_json::from_value(raw.clone()).map_err(|e| cfg_err(format!("models.{key}: {e}")))?;

    let have_backends = join_keys(backends.keys().copied());
    let backend_name = match spec.backend.as_deref() {
        Some(name) => name.to_string(),
        None if backends.len() == 1 => backends
            .keys()
            .next()
            .map(|s| (*s).to_string())
            .unwrap_or_default(),
        None => {
            return Err(cfg_err(format!(
                "models.{key}.backend is required (have backends: {have_backends})"
            )));
        }
    };
    let mut endpoint = backends.get(backend_name.as_str()).cloned().ok_or_else(|| {
        cfg_err(format!(
            "models.{key}.backend = \"{backend_name}\": no backends.{backend_name} (have: {have_backends})"
        ))
    })?;

    let managed = endpoint.kind == BackendKind::LlamaCpp && endpoint.url.is_none();
    if cfg!(target_os = "linux") {
        // Keys may be `backend/name` or contain `:`; keep the socket file name plain.
        let file_key: String = key
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                    c
                } else {
                    '-'
                }
            })
            .collect();
        endpoint.llama.host = default_llama_unix_socket(&format!("wisp-{file_key}.sock"))
            .display()
            .to_string();
    }
    let preload = spec.preload.unwrap_or(false);

    match (spec.file.as_deref(), spec.name.as_deref()) {
        (Some(_), Some(_)) => {
            return Err(cfg_err(format!(
                "models.{key}: set `file` (wisp loads a GGUF) or `name` (served by the backend), not both"
            )));
        }
        (Some(file), None) => {
            if !managed {
                return Err(cfg_err(format!(
                    "models.{key}.file: backends.{backend_name} is not a wisp-managed llama_cpp backend (it has a url or another kind); use `name = \"...\"` for a model it already serves"
                )));
            }
            endpoint.llama.model = Some(expand_home(file));
            endpoint.llama.auto_start = preload;
        }
        (None, Some(name)) => endpoint.model = Some(name.trim().to_string()),
        (None, None) => {
            if managed {
                return Err(cfg_err(format!(
                    "models.{key}: needs `file = \"/path/model.gguf\"` (backends.{backend_name} is wisp-managed llama_cpp)"
                )));
            }
        }
    }

    let field = |name: &str| format!("models.{key}.{name}");
    if let Some(c) = at_least(&field("ctx"), spec.ctx, 256)? {
        endpoint.llama.ctx_size = Some(c);
    }
    endpoint.llama.threads = at_least(&field("threads"), spec.threads, 1)?;
    endpoint.llama.threads_batch = at_least(&field("threads_batch"), spec.threads_batch, 1)?;
    if let Some(st) = spec.supports_tools {
        endpoint.capabilities.supports_tools = st;
    }
    if let Some(ref sp) = spec.speculative {
        if !managed {
            return Err(cfg_err(format!(
                "models.{key}.speculative: only for wisp-managed llama_cpp models (`file = ...`)"
            )));
        }
        endpoint.llama.speculative = Some(speculative_from_spec(&field("speculative"), sp)?);
    }
    endpoint.llama.device = device_choice(&field("device"), spec.device.as_deref())?;
    endpoint.llama.gpu_layers = at_least(&field("gpu_layers"), spec.gpu_layers, 1)?;
    if !managed && (spec.device.is_some() || spec.gpu_layers.is_some()) {
        return Err(cfg_err(format!(
            "models.{key}.device: only for wisp-managed llama_cpp models (`file = ...`)"
        )));
    }
    if endpoint.llama.device.as_deref() == Some("cpu") && spec.gpu_layers.is_some() {
        return Err(cfg_err(format!(
            "models.{key}: gpu_layers has no effect with device = \"cpu\""
        )));
    }
    if let Some(ref placement) = spec.placement {
        endpoint.llama.side = match placement.trim() {
            "main" => false,
            "side" if managed => true,
            "side" => {
                return Err(cfg_err(format!(
                    "models.{key}.placement: only for wisp-managed llama_cpp models (`file = ...`)"
                )));
            }
            other => {
                return Err(cfg_err(format!(
                    "models.{key}.placement: unknown `{other}` (use \"main\" or \"side\")"
                )));
            }
        };
    }
    if let Some(ref llama) = spec.llama {
        at_least(&field("llama.parallel"), llama.parallel, 1)?;
        in_range(&field("llama.poll"), llama.poll, 0, 100)?;
        apply_llama(&mut endpoint.llama, llama);
    }
    endpoint.llama.set_by_user = fields_set(&spec)?;
    Ok(ResolvedModel { endpoint, preload })
}

/// Names of the server settings `spec` sets itself (the fields of `llama` without a prefix).
fn fields_set(spec: &LuaModelSpec) -> Result<Vec<String>, CoreError> {
    let mut names: Vec<String> = [
        ("speculative", spec.speculative.is_some()),
        ("threads", spec.threads.is_some()),
        ("threads_batch", spec.threads_batch.is_some()),
    ]
    .into_iter()
    .filter(|(_, set)| *set)
    .map(|(name, _)| name.to_string())
    .collect();
    if let Value::Object(llama) = serde_json::to_value(&spec.llama)? {
        let is_set = |v: &Value| !v.is_null() && v.as_array().is_none_or(|a| !a.is_empty());
        names.extend(llama.into_iter().filter(|(_, v)| is_set(v)).map(|(k, _)| k));
    }
    Ok(names)
}

/// Lower a `speculative` table; `field` names it in errors.
pub(super) fn speculative_from_spec(
    field: &str,
    sp: &LuaSpeculativeSpec,
) -> Result<SpeculativeConfig, CoreError> {
    Ok(SpeculativeConfig {
        kind: non_empty(sp.kind.as_deref()),
        draft: sp.draft.as_deref().map(expand_home),
        max: sp.max,
        min: sp.min,
        p_min: sp.p_min,
        threads: sp.threads,
        device: device_choice(&format!("{field}.device"), sp.device.as_deref())?,
    })
}

pub(super) fn apply_llama(dst: &mut LlamaServerConfig, src: &LlamaOverrides) {
    if let Some(ref v) = src.bin {
        dst.bin.clone_from(v);
    }
    if let Some(ref v) = src.host {
        dst.host.clone_from(v);
    }
    if let Some(v) = src.port {
        dst.port = v;
        if src.host.is_none() && (dst.host.starts_with('/') || dst.host.starts_with("unix://")) {
            dst.host = "127.0.0.1".to_string();
        }
    }
    if let Some(v) = src.parallel {
        dst.parallel = v;
    }
    if let Some(v) = src.flash_attn {
        dst.flash_attn = v;
    }
    if let Some(ref v) = src.cache_type_k {
        dst.cache_type_k = Some(v.clone());
    }
    if let Some(ref v) = src.cache_type_v {
        dst.cache_type_v = Some(v.clone());
    }
    if let Some(v) = src.batch_size {
        dst.batch_size = Some(v);
    }
    if let Some(v) = src.ubatch_size {
        dst.ubatch_size = Some(v);
    }
    if let Some(v) = src.lazy_mode {
        dst.lazy_mode = v;
    }
    if let Some(v) = src.cache_reuse {
        dst.cache_reuse = v;
    }
    if let Some(ref v) = src.load_mode {
        dst.load_mode = non_empty(Some(v));
    }
    if let Some(v) = src.poll {
        dst.poll = Some(v);
    }
    if !src.extra_args.is_empty() {
        dst.extra_args.clone_from(&src.extra_args);
    }
}

fn expand_home(path: &str) -> String {
    let p = path.trim();
    if let Some(rest) = p.strip_prefix("~/")
        && let Some(home) = dirs::home_dir()
    {
        return home.join(rest).display().to_string();
    }
    p.to_string()
}

fn assistant_from_spec(
    key: &str,
    model: &ResolvedModel,
    spec: &LuaAssistantRole,
) -> Result<AssistantConfig, CoreError> {
    let works_as = match spec.works_as.as_deref() {
        None => WorksAs::Thinker,
        Some(raw) => WorksAs::parse(raw).ok_or_else(|| {
            cfg_err(format!(
                "roles.assistant.works_as: unknown `{raw}` (use \"thinker\" = main asks it for advice, \"worker\" = main hands it tasks)"
            ))
        })?,
    };
    if works_as == WorksAs::Thinker && spec.max_steps.is_some() {
        return Err(cfg_err(
            "roles.assistant.max_steps: only for works_as = \"worker\"".to_string(),
        ));
    }
    let Some(ref list) = spec.when else {
        return Err(cfg_err(
            "roles.assistant.when is required: { \"ask\" } (main can ask it, or hands it tasks as a worker) and/or { \"stuck\" } (thinker, called after repeated failed fixes)".to_string(),
        ));
    };
    let (mut on_ask, mut on_stuck) = (false, false);
    {
        for t in list {
            match t.trim().to_ascii_lowercase().as_str() {
                "ask" => on_ask = true,
                "stuck" if works_as == WorksAs::Worker => {
                    return Err(cfg_err(
                        "roles.assistant.when: \"stuck\" is for a thinker; a worker only runs when main delegates (when = { \"ask\" })".to_string(),
                    ));
                }
                "stuck" => on_stuck = true,
                other => {
                    return Err(cfg_err(format!(
                        "roles.assistant.when: unknown `{other}` (use \"ask\" = main can ask it, \"stuck\" = called after repeated failed fixes)"
                    )));
                }
            }
        }
    }
    Ok(AssistantConfig {
        model_key: key.to_string(),
        backend: model.endpoint.clone(),
        on_ask,
        on_stuck,
        max_calls: spec.max_calls.unwrap_or(3),
        max_tokens: at_least("roles.assistant.max_tokens", spec.max_tokens, 32)?.unwrap_or(512),
        reasoning: role_effort(
            "assistant",
            "reasoning_effort",
            spec.reasoning_effort.as_deref(),
        )?
        .unwrap_or(ReasoningEffort::High),
        context_tokens: at_least("roles.assistant.context_tokens", spec.context_tokens, 512)?
            .unwrap_or(4096),
        after: role_after("assistant", spec.after.as_deref(), spec.keep_warm_secs)?,
        keep_on_error: parse_on_error("assistant", spec.on_error.as_deref())?,
        works_as,
        max_steps: at_least("roles.assistant.max_steps", spec.max_steps, 1)?,
        system_prompt: spec.system_prompt.clone(),
    })
}

/// Lower a custom role; `own` is its model when that differs from main's.
fn custom_role(
    name: &str,
    spec: &LuaRoleSpec,
    key: Option<&str>,
    own: Option<&ResolvedModel>,
) -> Result<RoleConfig, CoreError> {
    Ok(RoleConfig {
        model_key: key.map(ToString::to_string),
        backend: own.map(|m| m.endpoint.clone()),
        model: own.and_then(|m| m.endpoint.model.clone()),
        lifeline: role_after(name, spec.after.as_deref(), spec.keep_warm_secs)?,
        keep_on_error: parse_on_error(name, spec.on_error.as_deref())?,
        system_prompt: spec.system_prompt.clone(),
        system_prompt_at_end: match spec.system_prompt_at.as_deref().map(str::trim) {
            None | Some("system") => false,
            Some("end") => true,
            Some(other) => {
                return Err(cfg_err(format!(
                    "roles.{name}.system_prompt_at: unknown `{other}` (use \"system\" or \"end\")"
                )));
            }
        },
        reasoning_effort: role_effort(name, "reasoning_effort", spec.reasoning_effort.as_deref())?,
        max_tokens: spec.max_tokens,
        temperature: spec.temperature,
        keep_thinking: spec.keep_thinking,
    })
}

fn role_after(
    role: &str,
    after: Option<&str>,
    keep_warm_secs: Option<u64>,
) -> Result<Option<ChildLifelinePolicy>, CoreError> {
    parse_after(after, keep_warm_secs).map_err(|e| cfg_err(format!("roles.{role}.{e}")))
}

fn role_effort(
    role: &str,
    field: &str,
    raw: Option<&str>,
) -> Result<Option<ReasoningEffort>, CoreError> {
    raw.map(parse_reasoning_effort)
        .transpose()
        .map_err(|e| cfg_err(format!("roles.{role}.{field}: {e}")))
}

/// Parse `roles.<name>.on_error`: `"unload"` (default) frees the server after a failed turn,
/// `"keep"` leaves it to `after`. Returns whether to keep.
fn parse_on_error(role: &str, raw: Option<&str>) -> Result<bool, CoreError> {
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        None | Some("unload") => Ok(false),
        Some("keep") => Ok(true),
        Some(other) => Err(cfg_err(format!(
            "roles.{role}.on_error: unknown `{other}` (use \"unload\" = free the server so the next \
             task starts clean, \"keep\" = follow `after`)"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn overrides(v: Value) -> Result<LuaConfigOverrides, Box<dyn std::error::Error>> {
        Ok(serde_json::from_value(v)?)
    }

    fn resolve(v: Value) -> Result<WispConfig, Box<dyn std::error::Error>> {
        let mut cfg = WispConfig::baseline();
        resolve_roles(&mut cfg, &overrides(v)?)?;
        Ok(cfg)
    }

    fn resolve_err(v: Value) -> Result<String, Box<dyn std::error::Error>> {
        let mut cfg = WispConfig::baseline();
        match resolve_roles(&mut cfg, &overrides(v)?) {
            Ok(()) => Err("expected an error".into()),
            Err(e) => Ok(e.to_string()),
        }
    }

    #[test]
    fn empty_config_keeps_baseline_endpoint() -> Result<(), Box<dyn std::error::Error>> {
        let cfg = resolve(json!({}))?;
        let base = WispConfig::baseline();
        assert_eq!(cfg.backend, base.backend);
        assert!(cfg.roles.custom.is_empty());
        assert!(cfg.role_keys.main.is_none());
        Ok(())
    }

    #[test]
    fn string_and_table_roles_resolve_main_custom_and_assistant()
    -> Result<(), Box<dyn std::error::Error>> {
        let cfg = resolve(json!({
            "backends": {
                "laptop": { "kind": "llama_cpp" },
                "tower": { "kind": "llama_cpp", "url": "http://100.64.0.12:8080" }
            },
            "models": {
                "small": { "backend": "laptop", "file": "/m/3b.gguf", "ctx": 16384,
                           "threads": 6, "speculative": { "type": "ngram-mod" } },
                "tiny": { "backend": "laptop", "file": "/m/0.5b.gguf" },
                "big": { "backend": "tower", "name": "qwen-14b" }
            },
            "roles": {
                "main": "small",
                "fast": { "model": "tiny", "after": "keep_warm", "keep_warm_secs": 30 },
                "assistant": { "model": "big", "when": ["stuck"], "max_calls": 2 }
            }
        }))?;
        assert_eq!(cfg.backend.llama.model.as_deref(), Some("/m/3b.gguf"));
        assert_eq!(cfg.backend.llama.ctx_size, Some(16384));
        assert_eq!(cfg.models.threads, Some(6));
        assert_eq!(
            cfg.backend
                .llama
                .speculative
                .as_ref()
                .and_then(|s| s.kind.as_deref()),
            Some("ngram-mod")
        );
        let sock = |f: &str| default_llama_unix_socket(f).display().to_string();
        assert!(cfg.backend.llama.host == sock("wisp-small.sock") || !cfg!(target_os = "linux"));
        let fast = cfg.roles.custom.get("fast").ok_or("fast missing")?;
        let fast_ep = fast.backend.as_ref().ok_or("fast endpoint missing")?;
        assert_eq!(fast_ep.llama.model.as_deref(), Some("/m/0.5b.gguf"));
        assert!(fast_ep.llama.host == sock("wisp-tiny.sock") || !cfg!(target_os = "linux"));
        assert_eq!(
            fast.lifeline,
            Some(wisp_proto::ChildLifelinePolicy::IdleTtl { secs: 30 })
        );
        let adv = cfg.assistant.as_ref().ok_or("assistant missing")?;
        assert_eq!(adv.model_key, "big");
        assert_eq!(adv.backend.model.as_deref(), Some("qwen-14b"));
        assert_eq!(adv.backend.effective_url(), "http://100.64.0.12:8080");
        assert!(!adv.on_ask && adv.on_stuck);
        assert_eq!(adv.max_calls, 2);
        assert_eq!(cfg.role_keys.main.as_deref(), Some("small"));
        assert_eq!(cfg.model_endpoints.len(), 3);
        Ok(())
    }

    #[test]
    fn role_sharing_main_model_reuses_main_endpoint() -> Result<(), Box<dyn std::error::Error>> {
        let cfg = resolve(json!({
            "backends": { "laptop": { "kind": "llama_cpp" } },
            "models": { "small": { "file": "/m/3b.gguf" } },
            "roles": { "main": "small", "fast": "small" }
        }))?;
        let fast = cfg.roles.custom.get("fast").ok_or("fast missing")?;
        assert!(fast.backend.is_none());
        assert_eq!(fast.model_key.as_deref(), Some("small"));
        Ok(())
    }

    #[test]
    fn lua_llama_overrides_replace_the_tuned_defaults() -> Result<(), Box<dyn std::error::Error>> {
        let cfg = resolve(json!({
            "backends": { "laptop": { "kind": "llama_cpp" } },
            "models": {
                "tuned": { "file": "/m/a.gguf" },
                "plain": { "file": "/m/b.gguf", "llama": {
                    "flash_attn": false, "cache_type_k": "f16", "cache_type_v": "f16",
                    "batch_size": 2048, "ubatch_size": 512, "cache_reuse": 0 } }
            },
            "roles": { "main": "tuned" }
        }))?;
        let tuned = &cfg
            .model_endpoints
            .get("tuned")
            .ok_or("tuned missing")?
            .llama;
        assert!(tuned.flash_attn);
        assert_eq!(tuned.cache_type_k.as_deref(), Some("q8_0"));
        assert_eq!(tuned.cache_reuse, 256);
        let plain = &cfg
            .model_endpoints
            .get("plain")
            .ok_or("plain missing")?
            .llama;
        assert!(!plain.flash_attn);
        assert_eq!(plain.cache_type_k.as_deref(), Some("f16"));
        assert_eq!(plain.cache_type_v.as_deref(), Some("f16"));
        assert_eq!(
            (plain.batch_size, plain.ubatch_size),
            (Some(2048), Some(512))
        );
        assert_eq!(plain.cache_reuse, 0);
        Ok(())
    }

    #[test]
    fn editor_hints_know_the_options_of_main_and_infer() {
        for (class, fields) in [
            ("WispMainRole", MAIN_ROLE_FIELDS),
            ("WispInferOpts", crate::lua_bridge::sdk::INFER_OPTIONS),
        ] {
            let meta = wisp_lua::WISP_META_LUA;
            let start = meta.split(&format!("---@class {class}\n")).nth(1);
            let mut hinted: Vec<&str> = start
                .unwrap_or_default()
                .lines()
                .map_while(|l| l.strip_prefix("---@field "))
                .filter_map(|l| l.split([' ', '?']).next())
                .filter(|f| class != "WispMainRole" || *f != "model")
                .collect();
            let mut known = fields.to_vec();
            hinted.sort_unstable();
            known.sort_unstable();
            assert_eq!(hinted, known, "{class}");
        }
    }

    #[test]
    fn models_choose_their_device_in_lua() -> Result<(), Box<dyn std::error::Error>> {
        let with = |model: serde_json::Value| {
            resolve(json!({
                "backends": {
                    "laptop": { "kind": "llama_cpp" },
                    "far": { "kind": "llama_cpp", "url": "http://10.0.0.2:8080" }
                },
                "models": { "m": model },
                "roles": { "main": "m" }
            }))
        };
        let cfg = with(
            json!({ "backend": "laptop", "file": "/m/a.gguf", "device": "CUDA0", "gpu_layers": 12 }),
        )?;
        assert_eq!(cfg.backend.llama.device.as_deref(), Some("CUDA0"));
        assert_eq!(cfg.backend.llama.gpu_layers, Some(12));
        let cfg = with(json!({ "backend": "laptop", "file": "/m/a.gguf" }))?;
        assert_eq!(
            (cfg.backend.llama.device, cfg.backend.llama.gpu_layers),
            (None, None)
        );
        for (model, want) in [
            (
                json!({ "backend": "laptop", "file": "/m/a.gguf", "device": "cpu", "gpu_layers": 9 }),
                "no effect",
            ),
            (
                json!({ "backend": "laptop", "file": "/m/a.gguf", "device": "off" }),
                "did you mean \"cpu\"",
            ),
            (
                json!({ "backend": "laptop", "file": "/m/a.gguf", "device": "CPU" }),
                "did you mean \"cpu\"",
            ),
            (
                json!({ "backend": "laptop", "file": "/m/a.gguf", "gpu": "auto" }),
                "now called `device`",
            ),
            (
                json!({ "backend": "laptop", "file": "/m/a.gguf", "gpu_layers": 0 }),
                "at least 1",
            ),
            (
                json!({ "backend": "far", "name": "x", "device": "auto" }),
                "only for wisp-managed",
            ),
        ] {
            let err = with(model).err().map(|e| e.to_string()).unwrap_or_default();
            assert!(err.contains(want), "{want}: {err}");
        }
        Ok(())
    }

    #[test]
    fn a_backend_says_whether_it_is_remote() -> Result<(), Box<dyn std::error::Error>> {
        let main = |backend: Value| {
            resolve(json!({
                "backends": { "b": backend },
                "models": { "m": { "backend": "b", "name": "x" } },
                "roles": { "main": "m" }
            }))
        };
        let tower = json!({ "kind": "ollama", "url": "http://192.0.2.1:11434" });
        assert!(main(tower)?.backend.is_remote());
        let tunnel = json!({ "kind": "ollama", "url": "http://localhost:11434", "remote": true });
        assert!(main(tunnel)?.backend.is_remote());

        let e = resolve_err(json!({
            "backends": { "b": { "remote": true } },
            "models": { "m": { "backend": "b", "file": "/m/a.gguf" } },
            "roles": { "main": "m" }
        }))?;
        assert!(e.contains("backends.b.remote"), "{e}");
        Ok(())
    }

    #[test]
    fn main_role_takes_reasoning_effort_and_max_tokens() -> Result<(), Box<dyn std::error::Error>> {
        let cfg = resolve(json!({
            "backends": { "laptop": { "kind": "llama_cpp" } },
            "models": { "small": { "file": "/m/3b.gguf" } },
            "roles": { "main": { "model": "small", "reasoning_effort": "off", "max_tokens": 900 } }
        }))?;
        assert_eq!(cfg.role_keys.main.as_deref(), Some("small"));
        assert_eq!(cfg.roles.main_reasoning_effort, Some(ReasoningEffort::Off));
        assert_eq!(cfg.roles.main_max_tokens, Some(900));

        let plain = resolve(json!({
            "backends": { "laptop": { "kind": "llama_cpp" } },
            "models": { "small": { "file": "/m/3b.gguf" } },
            "roles": { "main": "small" }
        }))?;
        assert_eq!(plain.roles.main_reasoning_effort, None);
        assert_eq!(plain.roles.main_max_tokens, None);

        let base = json!({
            "backends": { "laptop": { "kind": "llama_cpp" } },
            "models": { "small": { "file": "/m/3b.gguf" } },
        });
        let mut bad = base.clone();
        bad["roles"] = json!({ "main": { "model": "small", "reasoning_effort": "of" } });
        assert!(
            resolve_err(bad)?
                .contains("roles.main.reasoning_effort: unknown reasoning effort `of`")
        );
        let mut zero = base;
        zero["roles"] = json!({ "main": { "model": "small", "max_tokens": 0 } });
        assert!(resolve_err(zero)?.contains("roles.main.max_tokens"));
        Ok(())
    }

    #[test]
    fn side_placement_only_for_managed_models() -> Result<(), Box<dyn std::error::Error>> {
        let cfg = resolve(json!({
            "backends": { "laptop": { "kind": "llama_cpp" } },
            "models": { "small": { "file": "/m/3b.gguf" },
                        "tiny": { "file": "/m/0.5b.gguf", "placement": "side" } },
            "roles": { "main": "small" }
        }))?;
        assert!(cfg.has_side_models());
        let e = resolve_err(json!({
            "backends": { "r": { "kind": "llama_cpp", "url": "http://h:8080" } },
            "models": { "m": { "name": "q", "placement": "side" } },
            "roles": { "main": "m" }
        }))?;
        assert!(e.contains("placement: only for wisp-managed"), "{e}");
        Ok(())
    }

    #[test]
    fn bad_references_and_shapes_give_helpful_errors() -> Result<(), Box<dyn std::error::Error>> {
        let base = json!({
            "backends": { "laptop": { "kind": "llama_cpp" } },
            "models": { "small": { "file": "/m/3b.gguf" }, "big": { "file": "/m/7b.gguf" } }
        });
        let mut v = base.clone();
        v["roles"] = json!({ "main": "smal" });
        let e = resolve_err(v)?;
        assert!(
            e.contains("roles.main = \"smal\": no models.smal (have: big, small)"),
            "{e}"
        );

        let mut v = base.clone();
        v["roles"] = json!({ "assistant": "big" });
        assert!(resolve_err(v)?.contains("roles.main is required"));

        let e = resolve_err(json!({
            "backends": { "laptop": { "kind": "llama_cpp" } },
            "models": { "small": { "backend": "lap", "file": "/m/3b.gguf" } },
            "roles": { "main": "small" }
        }))?;
        assert!(e.contains("no backends.lap (have: laptop)"), "{e}");

        let e = resolve_err(json!({
            "backends": { "laptop": { "kind": "llama_cpp" } },
            "models": { "think": "qwen" },
            "roles": { "main": "think" }
        }))?;
        assert!(e.contains("models.think: expected a table"), "{e}");

        let e = resolve_err(json!({
            "backends": { "o": { "kind": "openai", "url": "https://x/v1" } },
            "models": { "m": { "file": "/m.gguf" } },
            "roles": { "main": "m" }
        }))?;
        assert!(e.contains("not a wisp-managed llama_cpp backend"), "{e}");

        let mut v = base;
        v["roles"] = json!({ "main": { "model": "small", "tier": "think" } });
        assert!(resolve_err(v)?.contains("unknown field `tier`"));
        Ok(())
    }

    #[test]
    fn custom_roles_keep_their_own_backend_and_reject_reserved_names()
    -> Result<(), Box<dyn std::error::Error>> {
        let v = json!({
            "backends": {
                "ollama": { "kind": "ollama" },
                "tower": { "kind": "openai", "url": "http://100.64.0.12:8000/v1" }
            },
            "models": {
                "coder": { "backend": "ollama", "name": "qwen3:8b" },
                "big": { "backend": "tower", "name": "qwen-32b" }
            },
            "roles": { "main": "coder", "reviewer": { "model": "big", "system_prompt": "review" } }
        });
        let cfg = resolve(v)?;
        let reviewer = cfg.roles.custom.get("reviewer").ok_or("no reviewer")?;
        assert_eq!(reviewer.model.as_deref(), Some("qwen-32b"));
        let ep = reviewer
            .backend
            .as_ref()
            .ok_or("reviewer endpoint missing")?;
        assert_eq!(ep.kind, BackendKind::OpenAi);
        assert_eq!(ep.effective_url(), "http://100.64.0.12:8000/v1");

        // Without any models, a role that names none runs on the built-in endpoint.
        let cfg = resolve(json!({ "roles": { "reviewer": { "system_prompt": "review" } } }))?;
        let reviewer = cfg.roles.custom.get("reviewer").ok_or("no reviewer")?;
        assert_eq!(reviewer.system_prompt.as_deref(), Some("review"));
        assert!(reviewer.backend.is_none());
        Ok(())
    }

    #[test]
    fn on_error_defaults_to_unload_and_accepts_keep() -> Result<(), Box<dyn std::error::Error>> {
        let mut v = json!({
            "backends": { "laptop": { "kind": "llama_cpp" } },
            "models": { "small": { "file": "/m/3b.gguf" }, "big": { "file": "/m/14b.gguf" } }
        });
        v["roles"] = json!({
            "main": "small",
            "a": { "model": "big", "after": "keep" },
            "b": { "model": "big", "after": "keep", "on_error": "keep" },
            "c": { "model": "big", "on_error": "unload" },
            "assistant": { "model": "big", "on_error": "keep", "when": ["ask"] }
        });
        let cfg = resolve(v.clone())?;
        let keep = |n: &str| cfg.roles.custom.get(n).map(|r| r.keep_on_error);
        assert_eq!(keep("a"), Some(false));
        assert_eq!(keep("b"), Some(true));
        assert_eq!(keep("c"), Some(false));
        assert!(
            cfg.assistant
                .as_ref()
                .ok_or("assistant missing")?
                .keep_on_error
        );

        v["roles"] = json!({ "main": "small", "x": { "model": "big", "on_error": "sleep" } });
        let e = resolve_err(v)?;
        assert!(e.contains("roles.x.on_error: unknown `sleep`"), "{e}");
        Ok(())
    }

    #[test]
    fn after_and_when_are_documented_enums() -> Result<(), Box<dyn std::error::Error>> {
        let base = json!({
            "backends": { "laptop": { "kind": "llama_cpp" } },
            "models": { "small": { "file": "/m/3b.gguf" }, "big": { "file": "/m/14b.gguf" } }
        });
        let mut v = base.clone();
        v["roles"] = json!({
            "main": "small",
            "warm": { "model": "big", "after": "keep_warm", "keep_warm_secs": 120 },
            "gone": { "model": "big", "after": "unload" },
            "stay": { "model": "big", "after": "keep" },
            "implied": { "model": "big", "keep_warm_secs": 45 },
            "assistant": { "model": "big", "when": ["ask"] }
        });
        let cfg = resolve(v)?;
        let life = |n: &str| cfg.roles.custom.get(n).and_then(|r| r.lifeline);
        assert_eq!(
            life("warm"),
            Some(ChildLifelinePolicy::IdleTtl { secs: 120 })
        );
        assert_eq!(life("gone"), Some(ChildLifelinePolicy::FreeImmediately));
        assert_eq!(life("stay"), Some(ChildLifelinePolicy::WaitForUser));
        assert_eq!(
            life("implied"),
            Some(ChildLifelinePolicy::IdleTtl { secs: 45 })
        );
        let adv = cfg.assistant.as_ref().ok_or("assistant missing")?;
        assert!(adv.on_ask && !adv.on_stuck);

        let mut v = base.clone();
        v["roles"] = json!({ "main": "small", "x": { "model": "big", "after": "sleep" } });
        let e = resolve_err(v)?;
        assert!(e.contains("roles.x.after: unknown `sleep`"), "{e}");

        // Pre-`after` names are gone: no aliases for keys or values.
        for x in [
            json!({ "model": "big", "lifeline": "keep" }),
            json!({ "model": "big", "idle_ttl_secs": 30 }),
            json!({ "model": "big", "after": "wait_for_user" }),
        ] {
            let mut v = base.clone();
            v["roles"] = json!({ "main": "small", "x": x });
            assert!(resolve_err(v).is_ok(), "old role spelling must be rejected");
        }
        let mut v = base.clone();
        v["roles"] =
            json!({ "main": "small", "assistant": { "model": "big", "when": ["always"] } });
        let e = resolve_err(v)?;
        assert!(e.contains("roles.assistant.when: unknown `always`"), "{e}");

        for (role, want) in [
            (
                json!({ "model": "big", "after": "unload", "keep_warm_secs": 5 }),
                "only goes with after = \"keep_warm\"",
            ),
            (
                json!({ "model": "big", "after": "idle_ttl" }),
                "unknown `idle_ttl`",
            ),
            (
                json!({ "model": "big", "reasoning_effort": "medium" }),
                "unknown reasoning effort `medium`",
            ),
        ] {
            let mut v = base.clone();
            v["roles"] = json!({ "main": "small", "x": role });
            let e = resolve_err(v)?;
            assert!(e.contains(want), "{e}");
        }

        // works_as: a worker takes when = { "ask" }; "stuck" is for thinkers only.
        let mut v = base.clone();
        v["roles"] = json!({ "main": "small", "assistant": { "model": "big", "works_as": "worker", "when": ["ask"], "max_steps": 5, "system_prompt": "BRIEF" } });
        let cfg = resolve(v)?;
        let a = cfg.assistant.ok_or("assistant missing")?;
        assert_eq!(a.works_as, wisp_proto::WorksAs::Worker);
        assert_eq!(a.system_prompt.as_deref(), Some("BRIEF"));
        assert!(a.on_ask && !a.on_stuck);
        assert_eq!(a.max_steps, Some(5));

        let mut v = base.clone();
        v["roles"] = json!({ "main": "small", "assistant": { "model": "big", "works_as": "worker", "when": ["stuck"] } });
        let e = resolve_err(v)?;
        assert!(e.contains("\"stuck\" is for a thinker"), "{e}");

        let mut v = base.clone();
        v["roles"] =
            json!({ "main": "small", "assistant": { "model": "big", "works_as": "boss" } });
        let e = resolve_err(v)?;
        assert!(e.contains("works_as: unknown `boss`"), "{e}");

        // Main keeps its server's KV cache: the assistant may not run there.
        let mut v = base.clone();
        v["roles"] = json!({ "main": "small", "assistant": "small" });
        let e = resolve_err(v)?;
        assert!(e.contains("runs on main's server"), "{e}");

        // keep_thinking is accepted on main and on custom roles.
        let mut v = base;
        v["roles"] = json!({
            "main": { "model": "small", "keep_thinking": false },
            "fast": { "model": "big", "keep_thinking": false }
        });
        let cfg = resolve(v)?;
        assert_eq!(cfg.roles.main_keep_thinking, Some(false));
        assert_eq!(
            cfg.roles.custom.get("fast").and_then(|r| r.keep_thinking),
            Some(false)
        );
        Ok(())
    }
}
