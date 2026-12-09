//! Hardware-pinned `llama-server` and custom `backend.exec` command builders shared by `wispd` and `wisp server`.

use wisp_proto::BackendKind;

use crate::config::{LlamaServerConfig, WispConfig, format_cpu_list};
use crate::error::CoreError;
use crate::sysprobe::{compute_adaptive_profile, probe_host_for_config};

/// Resolved launch specification (`program`, `args`, `endpoint`) for a managed backend process.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LlamaLaunchSpec {
    /// Executable program name or path (e.g., `"taskset"`, `"llama-server"`, `"vllm"`).
    pub program: String,
    /// Arguments passed to `program`.
    pub args: Vec<String>,
    /// Target HTTP, HTTPS, or Unix domain socket endpoint URL.
    pub endpoint: String,
}

/// Resolve the launch command, arguments, and endpoint for primary `backend` or `fast_backend`.
pub fn resolve_backend_launch_spec(
    config: &WispConfig,
    fast: bool,
    model_override: Option<&str>,
) -> Result<LlamaLaunchSpec, CoreError> {
    let backend_cfg = if fast {
        config.fast_backend.as_ref().ok_or_else(|| {
            CoreError::Config("no fast_backend configured in init.lua".to_string())
        })?
    } else {
        &config.backend
    };

    if model_override.is_none()
        && let Some(cmd) = backend_cfg.exec.cmd.as_deref()
    {
        return Ok(LlamaLaunchSpec {
            program: cmd.to_string(),
            args: backend_cfg.exec.args.clone(),
            endpoint: backend_cfg.effective_url(),
        });
    }

    if backend_cfg.kind != BackendKind::LlamaCpp {
        return Err(CoreError::Config(format!(
            "backend kind '{}' requires `exec.cmd` in init.lua to launch or manage its server process",
            backend_cfg.kind
        )));
    }

    let host = probe_host_for_config(config);
    let profile = compute_adaptive_profile(&host, &[], config, None);
    let mut server_cfg = backend_cfg.llama.clone();
    if let Some(model) = model_override {
        server_cfg.model = Some(model.to_string());
    }

    let (cpus, default_threads, default_ctx) = if fast {
        let cpus = if host.subagent_cpu_ids.is_empty() {
            host.compute_cpu_ids.clone()
        } else {
            host.subagent_cpu_ids.clone()
        };
        (cpus, profile.subagent_threads.max(1), 2048)
    } else {
        (
            host.compute_cpu_ids.clone(),
            profile.inference_threads.max(1),
            profile.max_num_ctx,
        )
    };

    let endpoint = backend_cfg
        .url
        .clone()
        .unwrap_or_else(|| server_cfg.endpoint_url());
    let (program, args) =
        build_llama_server_argv(&server_cfg, &cpus, default_threads, default_ctx)?;
    Ok(LlamaLaunchSpec {
        program,
        args,
        endpoint,
    })
}

/// Build a `taskset`-pinned `llama-server` `(program, args)` launch specification.
pub fn build_llama_server_argv(
    cfg: &LlamaServerConfig,
    cpus: &[usize],
    default_threads: usize,
    default_ctx: u32,
) -> Result<(String, Vec<String>), CoreError> {
    let model = cfg.model.as_deref().ok_or_else(|| {
        CoreError::Config("missing backend.llama.model path in init.lua".to_string())
    })?;

    let threads = cfg.threads.unwrap_or(default_threads).max(1);
    let ctx_size = cfg.ctx_size.unwrap_or(default_ctx).max(256);

    let raw_host = cfg.host.trim();
    let unix_sock = raw_host
        .strip_prefix("unix://")
        .or_else(|| raw_host.strip_prefix("http+unix://"))
        .or_else(|| raw_host.starts_with('/').then_some(raw_host));

    let mut server_args = vec![
        "-m".to_string(),
        model.to_string(),
        "--host".to_string(),
        unix_sock.unwrap_or(raw_host).to_string(),
    ];
    if unix_sock.is_none() {
        server_args.push("--port".to_string());
        server_args.push(cfg.port.to_string());
    }
    server_args.extend([
        "-t".to_string(),
        threads.to_string(),
        "-c".to_string(),
        ctx_size.to_string(),
        "-np".to_string(),
        cfg.parallel.max(1).to_string(),
    ]);
    if cfg.flash_attn {
        server_args.push("-fa".to_string());
        server_args.push("on".to_string());
    }
    if let Some(ctk) = cfg.cache_type_k.as_deref() {
        server_args.push("-ctk".to_string());
        server_args.push(ctk.to_string());
    }
    if let Some(ctv) = cfg.cache_type_v.as_deref() {
        server_args.push("-ctv".to_string());
        server_args.push(ctv.to_string());
    }
    if let Some(b) = cfg.batch_size {
        server_args.push("-b".to_string());
        server_args.push(b.to_string());
    }
    if let Some(ub) = cfg.ubatch_size {
        server_args.push("-ub".to_string());
        server_args.push(ub.to_string());
    }
    if cfg.lazy_mode {
        server_args.push("--lazy-mode".to_string());
        server_args.push("on".to_string());
    }
    server_args.extend(cfg.extra_args.iter().cloned());

    if !cpus.is_empty() && cfg!(target_os = "linux") {
        let mut args = vec!["-c".to_string(), format_cpu_list(cpus), cfg.bin.clone()];
        args.extend(server_args);
        return Ok(("taskset".to_string(), args));
    }

    Ok((cfg.bin.clone(), server_args))
}

/// Format `(program, args)` into a copy-pasteable shell string.
#[must_use]
pub fn format_launch_command(program: &str, args: &[String]) -> String {
    let mut parts = Vec::with_capacity(args.len() + 1);
    parts.push(shell_quote(program));
    for a in args {
        parts.push(shell_quote(a));
    }
    parts.join(" ")
}

fn shell_quote(s: &str) -> String {
    if s.chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '/' | ':' | ',' | '='))
    {
        s.to_string()
    } else {
        format!("'{}'", s.replace('\'', "'\"'\"'"))
    }
}
