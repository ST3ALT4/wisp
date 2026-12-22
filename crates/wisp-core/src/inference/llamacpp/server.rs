//! Hardware-pinned `llama-server` and custom `backend.exec` command builders shared by `wispd` and `wisp server`.

use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tokio::io::AsyncReadExt;
use tokio::process::{Child, ChildStderr};
use wisp_proto::{BackendKind, MachineProfile};

use crate::config::{BackendConfig, LlamaServerConfig, WispConfig, format_cpu_list};
use crate::error::CoreError;
use crate::inference::local_http::LocalHttpClient;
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

/// Which managed server to launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ServerTarget<'a> {
    /// The `roles.main` model.
    Main,
    /// Any `models` key (main's key resolves to [`ServerTarget::Main`]).
    Model(&'a str),
}

/// Resolve the launch command, arguments, and endpoint for a managed model server.
pub fn resolve_backend_launch_spec(
    config: &WispConfig,
    target: ServerTarget<'_>,
) -> Result<LlamaLaunchSpec, CoreError> {
    let backend_cfg = match target {
        ServerTarget::Model(key) if config.role_keys.main.as_deref() != Some(key) => {
            config.model_endpoints.get(key).ok_or_else(|| {
                let have: Vec<&str> = config.model_endpoints.keys().map(String::as_str).collect();
                CoreError::Config(format!(
                    "no models.{key} in init.lua (have: {})",
                    if have.is_empty() {
                        "none".to_string()
                    } else {
                        have.join(", ")
                    }
                ))
            })?
        }
        _ => &config.backend,
    };
    launch_spec_for(config, backend_cfg)
}

/// Launch spec for one model endpoint (`exec.cmd`, or a pinned `llama-server` for `file = ...`).
pub fn launch_spec_for(
    config: &WispConfig,
    backend_cfg: &BackendConfig,
) -> Result<LlamaLaunchSpec, CoreError> {
    if backend_cfg.exec.cmd.is_none()
        && backend_cfg.llama.model.is_none()
        && let Some(url) = backend_cfg.url.as_deref()
    {
        return Err(CoreError::Config(format!(
            "this model is served by {url}; wisp only starts models declared with `file = ...`"
        )));
    }

    if let Some(cmd) = backend_cfg.exec.cmd.as_deref() {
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

    let placement = resolve_placement(config, &backend_cfg.llama);
    let server_cfg = backend_cfg.llama.clone();

    let endpoint = backend_cfg
        .url
        .clone()
        .unwrap_or_else(|| server_cfg.endpoint_url());
    let (program, args) = build_llama_server_argv(&server_cfg, &placement)?;
    Ok(LlamaLaunchSpec {
        program,
        args,
        endpoint,
    })
}

/// A model server process wisp started; killed when dropped.
pub struct ManagedServer {
    child: Child,
    /// OS process ID.
    pub pid: Option<u32>,
}

impl ManagedServer {
    /// Track an already spawned process.
    #[cfg(test)]
    pub(crate) fn from_child(child: Child) -> Self {
        let pid = child.id();
        Self { child, pid }
    }

    /// Whether the process is still running.
    pub fn is_running(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    /// Kill the process and wait for it to exit.
    pub async fn stop(mut self) {
        let _ = self.child.kill().await;
        let _ = self.child.wait().await;
    }
}

impl Drop for ManagedServer {
    fn drop(&mut self) {
        let _ = self.child.start_kill();
    }
}

/// Whether `backend` answers its health probe within 2 s.
pub async fn backend_healthy(backend: &BackendConfig) -> bool {
    let headers = backend.resolved_headers().unwrap_or_default();
    let Ok(http) =
        LocalHttpClient::with_headers(&backend.effective_url(), Duration::from_secs(2), &headers)
    else {
        return false;
    };
    http.get_bytes(&backend.effective_health_path(), Duration::from_secs(2))
        .await
        .is_ok()
}

/// Start `backend`'s server and wait until it is healthy (see [`ready_timeout`]).
///
/// # Errors
/// Returns [`CoreError`] if the launch spec is invalid, the process exits early, or it never
/// becomes healthy in time.
pub async fn start_managed_server(
    config: &WispConfig,
    backend: &BackendConfig,
) -> Result<ManagedServer, CoreError> {
    let spec = launch_spec_for(config, backend)?;
    remove_dead_socket(backend).await;
    let mut cmd = tokio::process::Command::new(&spec.program);
    cmd.args(&spec.args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    if let Some(ref cwd) = backend.exec.cwd {
        cmd.current_dir(cwd);
    }
    if !backend.exec.env.is_empty() {
        cmd.envs(&backend.exec.env);
    }
    let mut child = cmd
        .spawn()
        .map_err(|e| CoreError::Inference(format!("cannot start `{}`: {e}", spec.program)))?;
    let mut log = child.stderr.take().map(LogTail::follow);
    let pid = child.id();
    let mut server = ManagedServer { child, pid };

    let deadline = Instant::now() + ready_timeout(backend);
    while Instant::now() < deadline {
        if let Ok(Some(status)) = server.child.try_wait() {
            let why = match log.take() {
                Some(log) => log.finish().await,
                None => String::new(),
            };
            return Err(CoreError::Inference(format!(
                "`{}` exited early with {status}{why}",
                spec.program
            )));
        }
        if backend_healthy(backend).await {
            return Ok(server);
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    server.stop().await;
    Err(CoreError::Inference(format!(
        "timed out waiting for `{}` at {}",
        spec.program, spec.endpoint
    )))
}

/// Bytes of a server's stderr kept to explain a failed start.
const LOG_TAIL_BYTES: usize = 4096;

/// The end of a server's stderr. The pipe is read for as long as the server lives, so it never
/// blocks on a full pipe.
struct LogTail {
    tail: Arc<Mutex<Vec<u8>>>,
    reader: tokio::task::JoinHandle<()>,
}

impl LogTail {
    fn follow(mut stderr: ChildStderr) -> Self {
        let tail = Arc::new(Mutex::new(Vec::new()));
        let kept = Arc::clone(&tail);
        let reader = tokio::spawn(async move {
            let mut buf = [0u8; 1024];
            while let Ok(n @ 1..) = stderr.read(&mut buf).await {
                if let Ok(mut kept) = kept.lock() {
                    kept.extend_from_slice(&buf[..n]);
                    let extra = kept.len().saturating_sub(LOG_TAIL_BYTES);
                    kept.drain(..extra);
                }
            }
        });
        Self { tail, reader }
    }

    /// The last lines of an exited server, ready to append to an error (empty if it was silent).
    async fn finish(self) -> String {
        let _ = tokio::time::timeout(Duration::from_millis(500), self.reader).await;
        let bytes = self.tail.lock().map(|t| t.clone()).unwrap_or_default();
        let text = String::from_utf8_lossy(&bytes);
        let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
        let last = lines[lines.len().saturating_sub(5)..].join("\n  ");
        if last.is_empty() {
            last
        } else {
            format!(":\n  {last}")
        }
    }
}

/// A server killed without cleanup (e.g. by a daemon restart) leaves its unix socket file
/// behind, and `llama-server` refuses to bind an existing path. Remove it when it is a socket
/// that nothing answers on.
async fn remove_dead_socket(backend: &BackendConfig) {
    use std::os::unix::fs::FileTypeExt;
    let host = backend.llama.host.trim_start_matches("unix://");
    if !host.starts_with('/') {
        return;
    }
    let is_socket = std::fs::symlink_metadata(host).is_ok_and(|m| m.file_type().is_socket());
    if is_socket && !backend_healthy(backend).await {
        tracing::info!(socket = %host, "removing stale model server socket");
        let _ = std::fs::remove_file(host);
    }
}

/// How long a starting server may take: `exec.ready_timeout_secs`, but at least what loading
/// its GGUF needs (about 15 s plus 6 s per GiB, e.g. ~2 min for a 20 GiB model with `mlock`),
/// at most 5 minutes.
fn ready_timeout(backend: &BackendConfig) -> Duration {
    const GIB: u64 = 1024 * 1024 * 1024;
    let file_gib = backend
        .llama
        .model
        .as_deref()
        .and_then(|p| std::fs::metadata(p).ok())
        .map_or(0, |m| m.len().div_ceil(GIB));
    let by_size = 15 + 6 * file_gib;
    Duration::from_secs(backend.exec.ready_timeout_secs.max(by_size).clamp(1, 300))
}

/// CPU placement for a managed server (`server_cfg.side` = the reserved side cores).
#[must_use]
pub fn resolve_placement(config: &WispConfig, server_cfg: &LlamaServerConfig) -> ServerPlacement {
    let host = probe_host_for_config(config);
    let profile = compute_adaptive_profile(&host, &[], config, None);

    if server_cfg.side {
        let cpus = if host.side_cpu_ids.is_empty() {
            host.compute_cpu_ids.clone()
        } else {
            host.side_cpu_ids.clone()
        };
        ServerPlacement {
            batch_cpus: cpus.clone(),
            cpus,
            threads: server_cfg.threads.unwrap_or(profile.side_threads).max(1),
            threads_batch: server_cfg.threads_batch,
            ctx: server_cfg.ctx_size.unwrap_or(2048),
        }
    } else {
        // Decode is bandwidth-bound and waits on the slowest thread: P-cores only.
        // Prefill is compute-bound: add E-cores when the profile can spare them.
        let cpus = host.compute_cpu_ids.clone();
        let use_e_cores = !host.efficiency_cpu_ids.is_empty()
            && (server_cfg.threads_batch.is_some() || config.profile == MachineProfile::PureAi);
        let mut batch_cpus = cpus.clone();
        if use_e_cores {
            batch_cpus.extend(host.efficiency_cpu_ids.iter().copied());
            batch_cpus.sort_unstable();
            batch_cpus.dedup();
        }
        let threads_batch = server_cfg
            .threads_batch
            .or_else(|| use_e_cores.then_some(batch_cpus.len()));
        ServerPlacement {
            cpus,
            batch_cpus,
            threads: server_cfg
                .threads
                .unwrap_or(profile.inference_threads)
                .max(1),
            threads_batch,
            ctx: server_cfg.ctx_size.unwrap_or(profile.max_num_ctx),
        }
    }
}

/// `--spec-type` values accepted by the supported `llama-server` builds.
pub const SPEC_TYPES: &[&str] = &[
    "none",
    "draft-simple",
    "draft-eagle3",
    "draft-mtp",
    "ngram-simple",
    "ngram-map-k",
    "ngram-map-k4v",
    "ngram-mod",
    "ngram-cache",
];

/// CPU placement and sizing for one managed `llama-server`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServerPlacement {
    /// Decode CPUs (`-t` threads pinned here).
    pub cpus: Vec<usize>,
    /// Prompt-processing CPUs (`-tb` threads); equal to `cpus` unless E-cores are added.
    pub batch_cpus: Vec<usize>,
    /// Decode threads (`-t`).
    pub threads: usize,
    /// Prompt-processing threads (`-tb`), when different from `threads`.
    pub threads_batch: Option<usize>,
    /// Context size (`-c`).
    pub ctx: u32,
}

/// Hex CPU mask (`0x...`) for `llama-server -C` / `-Cb`.
#[must_use]
pub fn cpu_mask_hex(cpus: &[usize]) -> String {
    let Some(&max) = cpus.iter().max() else {
        return "0x0".to_string();
    };
    let mut nibbles = vec![0u8; max / 4 + 1];
    for &c in cpus {
        nibbles[c / 4] |= 1 << (c % 4);
    }
    let digits: String = nibbles
        .iter()
        .rev()
        .map(|n| char::from_digit(u32::from(*n), 16).unwrap_or('0'))
        .collect();
    let trimmed = digits.trim_start_matches('0');
    format!("0x{}", if trimmed.is_empty() { "0" } else { trimmed })
}

/// Build a `taskset`-pinned `llama-server` `(program, args)` launch specification.
pub fn build_llama_server_argv(
    cfg: &LlamaServerConfig,
    place: &ServerPlacement,
) -> Result<(String, Vec<String>), CoreError> {
    let model = cfg.model.as_deref().ok_or_else(|| {
        CoreError::Config(
            "no GGUF to load: set `file = \"/path/model.gguf\"` on the model in init.lua"
                .to_string(),
        )
    })?;

    let threads = place.threads.max(1);
    let ctx_size = place.ctx.max(256);

    let raw_host = cfg.host.trim();
    let unix_sock = raw_host
        .strip_prefix("unix://")
        .or_else(|| raw_host.strip_prefix("http+unix://"))
        .or_else(|| raw_host.starts_with('/').then_some(raw_host));

    let mut a = vec![
        "-m".to_string(),
        model.to_string(),
        "--host".to_string(),
        unix_sock.unwrap_or(raw_host).to_string(),
    ];
    let mut push = |flag: &str, val: String| {
        a.push(flag.to_string());
        a.push(val);
    };
    if unix_sock.is_none() {
        push("--port", cfg.port.to_string());
    }
    push("-t", threads.to_string());
    if let Some(tb) = place.threads_batch.filter(|tb| *tb != threads) {
        push("-tb", tb.max(1).to_string());
    }
    let split_batch = !place.cpus.is_empty() && place.batch_cpus != place.cpus;
    if split_batch {
        push("-C", cpu_mask_hex(&place.cpus));
        push("-Cb", cpu_mask_hex(&place.batch_cpus));
    }
    push("-c", ctx_size.to_string());
    push("-np", cfg.parallel.max(1).to_string());
    if cfg.flash_attn {
        push("-fa", "on".to_string());
    }
    if let Some(ctk) = cfg.cache_type_k.as_deref() {
        push("-ctk", ctk.to_string());
    }
    if let Some(ctv) = cfg.cache_type_v.as_deref() {
        push("-ctv", ctv.to_string());
    }
    if let Some(b) = cfg.batch_size {
        push("-b", b.to_string());
    }
    if let Some(ub) = cfg.ubatch_size {
        push("-ub", ub.to_string());
    }
    if cfg.cache_reuse > 0 {
        push("--cache-reuse", cfg.cache_reuse.to_string());
    }
    if let Some(lm) = cfg.load_mode.as_deref() {
        push("-lm", lm.to_string());
    }
    if let Some(poll) = cfg.poll {
        push("--poll", poll.min(100).to_string());
    }
    if cfg.lazy_mode {
        push("--lazy-mode", "on".to_string());
    }
    if let Some(sp) = cfg.speculative.as_ref() {
        let kind = match (sp.kind.as_deref(), sp.draft.is_some()) {
            (Some(k), _) => k.to_string(),
            (None, true) => "draft-simple".to_string(),
            (None, false) => "none".to_string(),
        };
        for k in kind.split(',') {
            if !SPEC_TYPES.contains(&k.trim()) {
                return Err(CoreError::Config(format!(
                    "speculative.type = \"{k}\": expected one of {}",
                    SPEC_TYPES.join(", ")
                )));
            }
        }
        let uses_draft = kind.split(',').any(|k| k.trim().starts_with("draft"));
        if uses_draft && sp.draft.is_none() && kind.contains("draft-simple") {
            return Err(CoreError::Config(
                "speculative.type = \"draft-simple\" needs `draft = \"/path/draft.gguf\"`"
                    .to_string(),
            ));
        }
        push("--spec-type", kind.clone());
        if let Some(draft) = sp.draft.as_deref() {
            push("-md", draft.to_string());
            push("-td", sp.threads.unwrap_or(threads).max(1).to_string());
        }
        let (max_flag, min_flag) = if uses_draft {
            ("--spec-draft-n-max", "--spec-draft-n-min")
        } else {
            ("--spec-ngram-mod-n-max", "--spec-ngram-mod-n-min")
        };
        let tunable = uses_draft || kind.split(',').any(|k| k.trim() == "ngram-mod");
        if tunable {
            if let Some(max) = sp.max {
                push(max_flag, max.to_string());
            }
            if let Some(min) = sp.min {
                push(min_flag, min.to_string());
            }
        }
        if uses_draft && let Some(p) = sp.p_min {
            push("--spec-draft-p-min", format!("{p}"));
        }
    }
    a.extend(cfg.extra_args.iter().cloned());

    let mut pin: Vec<usize> = place
        .cpus
        .iter()
        .chain(&place.batch_cpus)
        .copied()
        .collect();
    pin.sort_unstable();
    pin.dedup();
    if !pin.is_empty() && cfg!(target_os = "linux") {
        let mut args = vec!["-c".to_string(), format_cpu_list(&pin), cfg.bin.clone()];
        args.extend(a);
        return Ok(("taskset".to_string(), args));
    }

    Ok((cfg.bin.clone(), a))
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::SpeculativeConfig;

    fn base_cfg() -> LlamaServerConfig {
        let mut cfg = LlamaServerConfig::primary_default();
        cfg.model = Some("/m/3b.gguf".to_string());
        cfg.host = "/run/wisp-small.sock".to_string();
        cfg.cache_reuse = 256;
        cfg
    }

    #[tokio::test]
    async fn a_server_that_exits_early_says_why() -> Result<(), Box<dyn std::error::Error>> {
        let mut backend = BackendConfig::primary_default();
        backend.exec.cmd = Some("sh".to_string());
        backend.exec.args = vec![
            "-c".to_string(),
            "echo 'error loading model: bad magic' >&2; exit 3".to_string(),
        ];
        backend.url = Some("http://127.0.0.1:1".to_string());
        let err = match start_managed_server(&WispConfig::baseline(), &backend).await {
            Ok(_) => return Err("it cannot start".into()),
            Err(e) => e.to_string(),
        };
        assert!(err.contains("bad magic"), "{err}");
        Ok(())
    }

    #[tokio::test]
    async fn a_dead_socket_is_removed_but_other_files_are_not()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::TempDir::new()?;
        let sock = dir.path().join("wisp-x.sock");
        // Bind then drop the listener: the socket file stays, nothing answers.
        drop(std::os::unix::net::UnixListener::bind(&sock)?);
        let mut backend = BackendConfig::primary_default();
        backend.llama.host = sock.display().to_string();
        remove_dead_socket(&backend).await;
        assert!(!sock.exists(), "stale socket removed");

        let plain = dir.path().join("not-a-socket");
        std::fs::write(&plain, "keep me")?;
        backend.llama.host = plain.display().to_string();
        remove_dead_socket(&backend).await;
        assert!(plain.exists(), "regular files are never removed");
        Ok(())
    }

    #[test]
    fn big_models_get_more_time_to_load() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::TempDir::new()?;
        let gguf = dir.path().join("big.gguf");
        // Sparse: 20 GiB on paper, nothing on disk.
        std::fs::File::create(&gguf)?.set_len(20 * 1024 * 1024 * 1024)?;
        let mut backend = BackendConfig::primary_default();
        backend.llama.model = Some(gguf.display().to_string());
        assert_eq!(ready_timeout(&backend), Duration::from_secs(15 + 6 * 20));

        // A small model keeps the configured timeout; an unreadable path falls back to it.
        backend.llama.model = Some("/nonexistent/x.gguf".to_string());
        assert_eq!(
            ready_timeout(&backend),
            Duration::from_secs(backend.exec.ready_timeout_secs.max(15))
        );
        Ok(())
    }

    // 155H-like: P-core primaries 0,2,4,6 + 8..15 (one id per core), E-cores 16..23.
    fn hybrid_placement() -> ServerPlacement {
        let cpus = vec![0, 2, 4, 6];
        let mut batch = cpus.clone();
        batch.extend(16..24);
        ServerPlacement {
            cpus,
            batch_cpus: batch,
            threads: 4,
            threads_batch: Some(12),
            ctx: 8192,
        }
    }

    fn flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .map(String::as_str)
    }

    #[test]
    fn cpu_masks_are_hex_bitsets() {
        assert_eq!(cpu_mask_hex(&[0, 2, 4, 6]), "0x55");
        assert_eq!(cpu_mask_hex(&[16, 17]), "0x30000");
        assert_eq!(cpu_mask_hex(&[]), "0x0");
    }

    #[test]
    fn hybrid_placement_splits_decode_and_prefill_cores() -> Result<(), CoreError> {
        let (prog, args) = build_llama_server_argv(&base_cfg(), &hybrid_placement())?;
        if cfg!(target_os = "linux") {
            assert_eq!(prog, "taskset");
            assert_eq!(
                args.get(1).map(String::as_str),
                Some("0,2,4,6,16,17,18,19,20,21,22,23")
            );
        }
        assert_eq!(flag(&args, "-t"), Some("4"));
        assert_eq!(flag(&args, "-tb"), Some("12"));
        assert_eq!(flag(&args, "-C"), Some("0x55"));
        assert_eq!(flag(&args, "-Cb"), Some("0xff0055"));
        assert_eq!(flag(&args, "--cache-reuse"), Some("256"));
        assert!(flag(&args, "--spec-type").is_none());

        let same = ServerPlacement {
            batch_cpus: vec![0, 2, 4, 6],
            threads_batch: None,
            ..hybrid_placement()
        };
        let (_, args) = build_llama_server_argv(&base_cfg(), &same)?;
        assert!(flag(&args, "-tb").is_none());
        assert!(flag(&args, "-C").is_none());
        Ok(())
    }

    #[test]
    fn speculative_flags_follow_type() -> Result<(), CoreError> {
        let mut cfg = base_cfg();
        cfg.load_mode = Some("mlock".to_string());
        cfg.poll = Some(0);
        cfg.speculative = Some(SpeculativeConfig {
            kind: Some("ngram-mod".to_string()),
            max: Some(32),
            ..Default::default()
        });
        let (_, args) = build_llama_server_argv(&cfg, &hybrid_placement())?;
        assert_eq!(flag(&args, "--spec-type"), Some("ngram-mod"));
        assert_eq!(flag(&args, "--spec-ngram-mod-n-max"), Some("32"));
        assert!(flag(&args, "-md").is_none());
        assert_eq!(flag(&args, "-lm"), Some("mlock"));
        assert_eq!(flag(&args, "--poll"), Some("0"));

        cfg.speculative = Some(SpeculativeConfig {
            draft: Some("/m/0.5b.gguf".to_string()),
            max: Some(8),
            min: Some(1),
            p_min: Some(0.6),
            ..Default::default()
        });
        let (_, args) = build_llama_server_argv(&cfg, &hybrid_placement())?;
        assert_eq!(flag(&args, "--spec-type"), Some("draft-simple"));
        assert_eq!(flag(&args, "-md"), Some("/m/0.5b.gguf"));
        assert_eq!(flag(&args, "-td"), Some("4"));
        assert_eq!(flag(&args, "--spec-draft-n-max"), Some("8"));
        assert_eq!(flag(&args, "--spec-draft-n-min"), Some("1"));
        assert_eq!(flag(&args, "--spec-draft-p-min"), Some("0.6"));

        cfg.speculative = Some(SpeculativeConfig {
            kind: Some("ngram-magic".to_string()),
            ..Default::default()
        });
        assert!(build_llama_server_argv(&cfg, &hybrid_placement()).is_err());
        cfg.speculative = Some(SpeculativeConfig {
            kind: Some("draft-simple".to_string()),
            ..Default::default()
        });
        assert!(build_llama_server_argv(&cfg, &hybrid_placement()).is_err());
        Ok(())
    }
}
