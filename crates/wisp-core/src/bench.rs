//! `wisp server bench`: measure thread placement (`llama-bench`) and speculative decoding
//! (`llama-server`) for one managed model on this machine, then suggest `models.<key>` settings.
//!
//! Parsing, candidate generation and winner selection are pure functions (unit tested);
//! only the process/HTTP plumbing in [`run_bench`] touches the system.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use serde::Serialize;
use serde_json::Value;

use crate::config::{LlamaServerConfig, SpeculativeConfig, WispConfig};
use crate::error::CoreError;
use crate::inference::llamacpp::{
    DevicePlan, GpuOffload, ManagedServer, ServerPlacement, build_llama_server_argv, cpu_mask_hex,
    draft_trial_device, plan_devices, refresh_devices, resolve_placement,
};
use crate::inference::local_http::LocalHttpClient;
use crate::sysprobe::probe_host_for_config;

/// Bench label suffix for a draft model offloaded to a detected GPU (`draft-simple@gpu`).
pub const GPU_SUFFIX: &str = "@gpu";

/// Speculation types tried when no draft model is configured (they need no extra RAM).
const NGRAM_SPECS: &[&str] = &["none", "ngram-simple", "ngram-mod", "ngram-cache"];

/// Label of the candidate that adds the efficiency cores. wisp uses those for prompts only.
const WITH_E_CORES: &str = "P+E";

/// A speculative type must beat `none` by this factor to be suggested.
const SPEC_MIN_GAIN: f64 = 1.05;

/// Cap on captured `llama-bench` stdout.
const MAX_BENCH_OUTPUT: usize = 1024 * 1024;

/// Code-edit prompt: most of the answer repeats the input, which is where speculation pays off.
const SPEC_PROMPT: &str = r#"Rewrite this Rust function, renaming the variable `total` to `sum`. Output only the full rewritten function, nothing else.

fn summarize(orders: &[Order]) -> Summary {
    let mut total = 0u64;
    let mut count = 0usize;
    let mut largest: Option<&Order> = None;
    for order in orders {
        if order.cancelled {
            continue;
        }
        total += order.amount_cents;
        count += 1;
        match largest {
            Some(prev) if prev.amount_cents >= order.amount_cents => {}
            _ => largest = Some(order),
        }
    }
    let average = if count == 0 { 0 } else { total / count as u64 };
    Summary {
        total_cents: total,
        orders: count,
        average_cents: average,
        largest_id: largest.map(|o| o.id.clone()),
    }
}"#;

/// Options for [`run_bench`].
#[derive(Debug, Clone, Copy, Default)]
pub struct BenchOptions {
    /// Fewer repetitions and a shorter generation.
    pub quick: bool,
}

/// One thread-placement candidate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ThreadCandidate {
    /// Short label (`"P"`, `"P-1"`, `"P+E"`).
    pub label: String,
    /// Thread count.
    pub threads: usize,
    /// CPUs the threads run on.
    pub cpus: Vec<usize>,
}

/// Measured `llama-bench` result for one candidate.
#[derive(Debug, Clone, Serialize)]
pub struct ThreadResult {
    /// The candidate measured.
    pub candidate: ThreadCandidate,
    /// Prompt processing speed (tokens/s).
    pub prefill_tps: Option<f64>,
    /// Generation speed (tokens/s).
    pub decode_tps: Option<f64>,
    /// Failure reason, if the run failed.
    pub error: Option<String>,
}

/// Measured `llama-server` result for one speculative type.
#[derive(Debug, Clone, Serialize)]
pub struct SpecResult {
    /// `--spec-type` value.
    pub spec: String,
    /// Generation speed (tokens/s).
    pub decode_tps: Option<f64>,
    /// Prompt processing speed (tokens/s).
    pub prefill_tps: Option<f64>,
    /// Drafted tokens.
    pub draft_n: Option<u64>,
    /// Accepted drafted tokens.
    pub draft_accepted: Option<u64>,
    /// Failure reason, if the run failed.
    pub error: Option<String>,
}

/// Full bench outcome.
#[derive(Debug, Clone, Serialize)]
pub struct BenchReport {
    /// `models` key benchmarked.
    pub model_key: String,
    /// GGUF file.
    pub model_file: String,
    /// Thread sweep results.
    pub threads: Vec<ThreadResult>,
    /// Speculation A/B results.
    pub spec: Vec<SpecResult>,
    /// Suggested decode threads.
    pub best_threads: Option<usize>,
    /// Suggested prompt-processing threads (when different from `best_threads`).
    pub best_threads_batch: Option<usize>,
    /// Suggested speculative type (`None` = keep it off).
    pub best_spec: Option<String>,
    /// GPU the draft model was also tried on (`None` = no draft, or no device it fits on).
    pub draft_device: Option<String>,
    /// Ready-to-paste Lua fields for `models.<key>`.
    pub snippet: String,
}

/// Warning when other programs keep more than a quarter of the cores busy: they take cores,
/// memory bandwidth and cooling from the model, and results can come out at half speed.
fn busy_note(load_avg_1m: f32, physical_cores: usize) -> Option<String> {
    (load_avg_1m > physical_cores.max(1) as f32 / 4.0).then(|| {
        format!(
            "warning: this machine is busy (load average {load_avg_1m:.1}); results will be too low, close other programs and run it again"
        )
    })
}

/// Thread candidates from the host topology: all P-cores, one fewer, and P+E for prefill.
#[must_use]
pub fn thread_candidates(compute: &[usize], efficiency: &[usize]) -> Vec<ThreadCandidate> {
    let mut out = Vec::new();
    let p = compute.len();
    if p == 0 {
        return out;
    }
    out.push(ThreadCandidate {
        label: "P".to_string(),
        threads: p,
        cpus: compute.to_vec(),
    });
    if p > 2 {
        out.push(ThreadCandidate {
            label: "P-1".to_string(),
            threads: p - 1,
            cpus: compute[..p - 1].to_vec(),
        });
    }
    if !efficiency.is_empty() {
        let mut cpus: Vec<usize> = compute.iter().chain(efficiency).copied().collect();
        cpus.sort_unstable();
        cpus.dedup();
        out.push(ThreadCandidate {
            label: WITH_E_CORES.to_string(),
            threads: cpus.len(),
            cpus,
        });
    }
    out
}

/// Parse `llama-bench -o jsonl` output into `(prefill_tps, decode_tps)`.
#[must_use]
pub fn parse_llama_bench_jsonl(text: &str) -> (Option<f64>, Option<f64>) {
    let (mut pp, mut tg) = (None, None);
    for line in text.lines() {
        let Ok(v) = serde_json::from_str::<Value>(line.trim()) else {
            continue;
        };
        let n_prompt = v.get("n_prompt").and_then(Value::as_u64).unwrap_or(0);
        let n_gen = v.get("n_gen").and_then(Value::as_u64).unwrap_or(0);
        let Some(ts) = v.get("avg_ts").and_then(Value::as_f64) else {
            continue;
        };
        if n_prompt > 0 && n_gen == 0 {
            pp = Some(ts);
        } else if n_gen > 0 && n_prompt == 0 {
            tg = Some(ts);
        }
    }
    (pp, tg)
}

/// Parse `timings` from a `llama-server` completion response.
#[must_use]
pub fn parse_server_timings(body: &Value) -> SpecResult {
    let t = body.get("timings").cloned().unwrap_or(Value::Null);
    let error = t
        .get("predicted_per_second")
        .is_none()
        .then(|| "no timings in llama-server response".to_string());
    SpecResult {
        spec: String::new(),
        decode_tps: t.get("predicted_per_second").and_then(Value::as_f64),
        prefill_tps: t.get("prompt_per_second").and_then(Value::as_f64),
        draft_n: t.get("draft_n").and_then(Value::as_u64),
        draft_accepted: t.get("draft_n_accepted").and_then(Value::as_u64),
        error,
    }
}

/// Pick suggested settings: fastest decode threads (on the cores wisp decodes on), fastest prefill
/// threads, and the fastest speculative type if it beats a measured `none` by at least 5%.
#[must_use]
pub fn pick_winners(
    threads: &[ThreadResult],
    spec: &[SpecResult],
) -> (Option<usize>, Option<usize>, Option<String>) {
    let best_by = |f: fn(&ThreadResult) -> Option<f64>| {
        threads
            .iter()
            .filter_map(|r| f(r).map(|v| (v, r.candidate.threads)))
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, t)| t)
    };
    let decode = best_by(|r| r.decode_tps.filter(|_| r.candidate.label != WITH_E_CORES));
    let prefill = best_by(|r| r.prefill_tps).filter(|tb| Some(*tb) != decode);

    let baseline = spec
        .iter()
        .find(|r| r.spec == "none")
        .and_then(|r| r.decode_tps);
    let best_spec = spec
        .iter()
        .filter(|r| r.spec != "none")
        .filter_map(|r| r.decode_tps.map(|v| (v, r.spec.clone())))
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .filter(|(v, _)| baseline.is_some_and(|b| *v >= b * SPEC_MIN_GAIN))
        .map(|(_, s)| s);
    (decode, prefill, best_spec)
}

/// Render the Lua fields to paste into `models.<key>`.
///
/// `spec` may be `draft-simple@gpu` (the draft offloaded to `gpu`). When a GPU was tried (`gpu`
/// set) and the CPU draft won, the snippet says `device = "cpu"` so wisp keeps it on the CPU.
#[must_use]
pub fn render_snippet(
    threads: Option<usize>,
    threads_batch: Option<usize>,
    spec: Option<&str>,
    draft: Option<&str>,
    gpu: Option<&str>,
) -> String {
    let mut fields = Vec::new();
    if let Some(t) = threads {
        fields.push(format!("threads = {t}"));
    }
    if let Some(tb) = threads_batch {
        fields.push(format!("threads_batch = {tb}"));
    }
    let (kind, on_gpu) = match spec {
        Some(s) => match s.strip_suffix(GPU_SUFFIX) {
            Some(k) => (Some(k), true),
            None => (Some(s), false),
        },
        None => (None, false),
    };
    match (kind, draft) {
        (Some(s), Some(d)) if s.starts_with("draft") => {
            let gpu_field = match (on_gpu, gpu) {
                (true, Some(dev)) => format!(", device = \"{dev}\""),
                (false, Some(_)) => ", device = \"cpu\"".to_string(),
                _ => String::new(),
            };
            fields.push(format!(
                "speculative = {{ type = \"{s}\", draft = \"{}\"{gpu_field} }}",
                d.replace('\\', "\\\\").replace('"', "\\\"")
            ));
        }
        (Some(s), _) => fields.push(format!("speculative = {{ type = \"{s}\" }}")),
        (None, _) => {}
    }
    fields.join(", ")
}

/// Run the bench for `model_key` (default `roles.main`), reporting progress lines via `progress`.
///
/// # Errors
/// Returns [`CoreError::Config`] when the model is not a managed GGUF model, and process/IO
/// errors when `llama-bench` / `llama-server` cannot be started at all.
pub async fn run_bench(
    config: &WispConfig,
    model_key: Option<&str>,
    opts: BenchOptions,
    progress: &mut dyn FnMut(&str),
) -> Result<BenchReport, CoreError> {
    let key = model_key
        .map(str::to_string)
        .or_else(|| config.role_keys.main.clone())
        .unwrap_or_else(|| "main".to_string());
    let endpoint = match model_key {
        Some(k) => config
            .model_endpoints
            .get(k)
            .cloned()
            .ok_or_else(|| CoreError::Config(format!("no models.{k} in init.lua")))?,
        None => config.backend.clone(),
    };
    let llama = endpoint.llama.clone();
    let model_file = llama.model.clone().ok_or_else(|| {
        CoreError::Config(format!(
            "models.{key} has no `file`; bench needs a GGUF that wisp loads itself"
        ))
    })?;

    for (field, path) in [
        ("file", Some(model_file.as_str())),
        (
            "speculative.draft",
            llama.speculative.as_ref().and_then(|s| s.draft.as_deref()),
        ),
    ] {
        if let Some(path) = path
            && !std::path::Path::new(path).is_file()
        {
            return Err(CoreError::Config(format!(
                "models.{key}.{field} not found: {path}"
            )));
        }
    }

    // Size the server as main's: main itself may run on another machine.
    let main = endpoint.same_server(&config.backend);
    let config = &WispConfig {
        backend: endpoint.clone(),
        ..config.clone()
    };
    let host = probe_host_for_config(config);
    let bin = llama.bin.clone();
    let devices = tokio::task::spawn_blocking(move || refresh_devices(&bin))
        .await
        .map_err(|e| CoreError::Internal(format!("GPU device probe failed: {e}")))?;
    // Measure the model where wisp would run it.
    let plan = DevicePlan {
        draft_device: None,
        ..plan_devices(&llama, &devices, main, &[])?
    };
    let on_gpu_only = plan.gpu.as_ref().is_some_and(|g| g.whole);
    let place = |cfg: &LlamaServerConfig, plan: &DevicePlan| {
        resolve_placement(config, cfg, plan, !devices.is_empty())
    };

    if let Some(note) = busy_note(host.load_avg_1m, host.physical_cores) {
        progress(&note);
    }

    // 1. Thread sweep.
    let mut threads = Vec::new();
    let candidates = if on_gpu_only {
        // The CPU only hands work to the GPU, and wisp picks the thread for that itself.
        let bare = LlamaServerConfig {
            threads: None,
            speculative: None,
            ..llama.clone()
        };
        let driver = place(&bare, &plan);
        vec![ThreadCandidate {
            label: "GPU".to_string(),
            threads: driver.threads,
            cpus: driver.cpus,
        }]
    } else {
        thread_candidates(&host.compute_cpu_ids, &host.efficiency_cpu_ids)
    };
    let hide_gpus = place(&llama, &plan).hide_gpus;
    for cand in candidates {
        progress(&format!(
            "llama-bench {} ({} threads)",
            cand.label, cand.threads
        ));
        let res = run_llama_bench(
            &llama,
            &model_file,
            &cand,
            plan.gpu.as_ref(),
            hide_gpus,
            opts,
        )
        .await;
        threads.push(match res {
            Ok((pp, tg)) => ThreadResult {
                candidate: cand,
                prefill_tps: pp,
                decode_tps: tg,
                error: None,
            },
            Err(e) => ThreadResult {
                candidate: cand,
                prefill_tps: None,
                decode_tps: None,
                error: Some(short_error(e)),
            },
        });
    }

    // 2. Speculation A/B (a draft model on the CPU, and on the GPU named for it or one it fits on).
    let draft = llama.speculative.as_ref().and_then(|s| s.draft.clone());
    let draft_device = draft_trial_device(&llama, &devices)?;
    let gpu_label = format!("draft-simple{GPU_SUFFIX}");
    let mut specs: Vec<&str> = NGRAM_SPECS.to_vec();
    if draft.is_some() {
        specs.push("draft-simple");
        if draft_device.is_some() {
            specs.push(&gpu_label);
        }
    }
    let mut spec = Vec::new();
    for s in specs {
        let on_gpu = s.ends_with(GPU_SUFFIX);
        let kind = s.trim_end_matches(GPU_SUFFIX);
        match (on_gpu, draft_device.as_deref()) {
            (true, Some(dev)) => {
                progress(&format!("llama-server --spec-type {kind} (draft on {dev})"))
            }
            _ => progress(&format!("llama-server --spec-type {kind}")),
        }
        let mut cfg = llama.clone();
        cfg.speculative = Some(SpeculativeConfig {
            kind: Some(kind.to_string()),
            draft: if kind.starts_with("draft") {
                draft.clone()
            } else {
                None
            },
            ..llama.speculative.clone().unwrap_or_default()
        });
        let trial_plan = DevicePlan {
            draft_device: draft_device.clone().filter(|_| on_gpu),
            ..plan.clone()
        };
        let trial_place = place(&cfg, &trial_plan);
        let mut res = match run_spec_trial(&cfg, &trial_place, &key, opts).await {
            Ok(r) => r,
            Err(e) => SpecResult {
                spec: String::new(),
                decode_tps: None,
                prefill_tps: None,
                draft_n: None,
                draft_accepted: None,
                error: Some(short_error(e)),
            },
        };
        res.spec = s.to_string();
        spec.push(res);
    }

    let (mut best_threads, mut best_threads_batch, best_spec) = pick_winners(&threads, &spec);
    if on_gpu_only {
        // Set in Lua, they would replace the thread wisp keeps off the compute cores.
        (best_threads, best_threads_batch) = (None, None);
    }
    let snippet = render_snippet(
        best_threads,
        best_threads_batch,
        // `plugin/performance.lua` may turn speculation on, so say it when `none` won.
        best_spec.as_deref().or_else(|| {
            spec.iter()
                .any(|r| r.spec == "none" && r.decode_tps.is_some())
                .then_some("none")
        }),
        draft.as_deref(),
        draft_device.as_deref(),
    );
    Ok(BenchReport {
        model_key: key,
        model_file,
        threads,
        spec,
        best_threads,
        best_threads_batch,
        best_spec,
        draft_device,
        snippet,
    })
}

async fn run_llama_bench(
    llama: &LlamaServerConfig,
    model_file: &str,
    cand: &ThreadCandidate,
    gpu: Option<&GpuOffload>,
    hide_gpus: bool,
    opts: BenchOptions,
) -> Result<(Option<f64>, Option<f64>), CoreError> {
    let bin = sibling_binary(&llama.bin, "llama-bench");
    let mut cmd = tokio::process::Command::new(&bin);
    cmd.args([
        "-m",
        model_file,
        "-p",
        "512",
        "-n",
        if opts.quick { "64" } else { "128" },
        "-t",
        &cand.threads.to_string(),
        "-C",
        &cpu_mask_hex(&cand.cpus),
        "-r",
        if opts.quick { "1" } else { "3" },
        "-fa",
        if llama.flash_attn { "on" } else { "off" },
        "-o",
        "jsonl",
    ])
    .stdin(std::process::Stdio::null())
    .stderr(std::process::Stdio::null())
    .kill_on_drop(true);
    if let Some(ctk) = llama.cache_type_k.as_deref() {
        cmd.args(["-ctk", ctk]);
    }
    match gpu {
        None => {
            if hide_gpus {
                cmd.args(["-dev", "none"]);
            }
            cmd.args(["-ngl", "0"]);
        }
        Some(offload) => {
            if !offload.devices.is_empty() {
                // `/` joins devices; `,` would measure them one after the other.
                cmd.args(["-dev", &offload.devices.join("/")]);
            }
            match offload.layers {
                Some(n) => cmd.args(["-ngl", &n.to_string()]),
                // As many layers as fit, with llama-server's default margin (MiB).
                None => cmd.args(["-fitt", "1024"]),
            };
        }
    }
    let out = tokio::time::timeout(Duration::from_secs(900), cmd.output())
        .await
        .map_err(|_| CoreError::Inference(format!("{} timed out", bin.display())))?
        .map_err(|e| CoreError::Inference(format!("failed running {}: {e}", bin.display())))?;
    if !out.status.success() {
        return Err(CoreError::Inference(format!(
            "{} exited with {}",
            bin.display(),
            out.status
        )));
    }
    let stdout = &out.stdout[..out.stdout.len().min(MAX_BENCH_OUTPUT)];
    Ok(parse_llama_bench_jsonl(&String::from_utf8_lossy(stdout)))
}

async fn run_spec_trial(
    llama: &LlamaServerConfig,
    placement: &ServerPlacement,
    key: &str,
    opts: BenchOptions,
) -> Result<SpecResult, CoreError> {
    let sock = crate::config::default_socket_path()
        .with_file_name(format!("wisp-bench-{}-{key}.sock", std::process::id()));
    let _ = std::fs::remove_file(&sock);
    let mut cfg = llama.clone();
    cfg.host = sock.display().to_string();
    let (program, args) = build_llama_server_argv(&cfg, placement)?;
    let mut cmd = tokio::process::Command::new(&program);
    cmd.args(&args)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    let mut server = ManagedServer::spawn(cmd)
        .map_err(|e| CoreError::Inference(format!("failed spawning {program}: {e}")))?;

    let result = async {
        let http = LocalHttpClient::new(
            &format!("unix://{}", sock.display()),
            Duration::from_secs(2),
        )?;
        let deadline = Instant::now() + Duration::from_secs(180);
        loop {
            if let Some(status) = server.exit_status() {
                return Err(CoreError::Inference(format!(
                    "llama-server exited early ({status})"
                )));
            }
            if http
                .get_bytes("/health", Duration::from_secs(2))
                .await
                .is_ok()
            {
                break;
            }
            if Instant::now() > deadline {
                return Err(CoreError::Inference(
                    "llama-server did not become ready".to_string(),
                ));
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
        let body = serde_json::json!({
            "messages": [{ "role": "user", "content": SPEC_PROMPT }],
            "max_tokens": if opts.quick { 160 } else { 320 },
            "temperature": 0.0,
            "cache_prompt": false,
            "stream": false,
        });
        let bytes = serde_json::to_vec(&body)
            .map_err(|e| CoreError::Inference(format!("encode bench request: {e}")))?;
        let resp = http
            .post_json_bytes("/v1/chat/completions", &bytes, Duration::from_secs(600))
            .await?;
        let v: Value = serde_json::from_slice(&resp)
            .map_err(|e| CoreError::Inference(format!("bad llama-server response: {e}")))?;
        Ok(parse_server_timings(&v))
    }
    .await;

    server.stop().await;
    let _ = std::fs::remove_file(&sock);
    result
}

fn short_error(e: CoreError) -> String {
    match e {
        CoreError::Inference(msg) => msg,
        other => other.to_string(),
    }
}

/// `llama-bench` next to a configured `llama-server` path, else from `PATH`.
fn sibling_binary(server_bin: &str, name: &str) -> PathBuf {
    let p = PathBuf::from(server_bin);
    match p.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir.join(name),
        _ => PathBuf::from(name),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_busy_machine_gets_a_warning() {
        assert!(busy_note(13.2, 16).is_some_and(|n| n.contains("13.2")));
        assert_eq!(busy_note(1.0, 16), None);
    }

    #[test]
    fn candidates_cover_p_p_minus_one_and_p_plus_e() {
        let c = thread_candidates(&[0, 1, 3, 6, 8, 10], &[12, 13, 14, 15]);
        let labels: Vec<_> = c.iter().map(|c| (c.label.as_str(), c.threads)).collect();
        assert_eq!(labels, vec![("P", 6), ("P-1", 5), ("P+E", 10)]);
        assert!(thread_candidates(&[], &[1]).is_empty());
        assert_eq!(thread_candidates(&[0, 1], &[]).len(), 1);
    }

    #[test]
    fn parses_llama_bench_jsonl_rows() {
        let text = r#"{"build_commit":"x","n_prompt":512,"n_gen":0,"n_threads":6,"avg_ts":123.5,"stddev_ts":1.2}
{"build_commit":"x","n_prompt":0,"n_gen":128,"n_threads":6,"avg_ts":19.75,"stddev_ts":0.1}
not json"#;
        assert_eq!(parse_llama_bench_jsonl(text), (Some(123.5), Some(19.75)));
    }

    #[test]
    fn parses_server_timings() {
        let v = serde_json::json!({
            "choices": [],
            "timings": { "prompt_per_second": 210.0, "predicted_per_second": 31.5,
                         "draft_n": 120, "draft_n_accepted": 90 }
        });
        let r = parse_server_timings(&v);
        assert_eq!(r.decode_tps, Some(31.5));
        assert_eq!(r.prefill_tps, Some(210.0));
        assert_eq!(r.draft_n, Some(120));
        assert_eq!(r.draft_accepted, Some(90));
        assert!(r.error.is_none());
        let missing = parse_server_timings(&serde_json::json!({ "choices": [] }));
        assert!(missing.error.is_some());
    }

    fn tr(label: &str, t: usize, pp: f64, tg: f64) -> ThreadResult {
        ThreadResult {
            candidate: ThreadCandidate {
                label: label.to_string(),
                threads: t,
                cpus: Vec::new(),
            },
            prefill_tps: Some(pp),
            decode_tps: Some(tg),
            error: None,
        }
    }

    fn sr(spec: &str, tg: f64) -> SpecResult {
        SpecResult {
            spec: spec.to_string(),
            decode_tps: Some(tg),
            prefill_tps: None,
            draft_n: None,
            draft_accepted: None,
            error: None,
        }
    }

    #[test]
    fn winners_need_a_real_speculation_gain() {
        let threads = vec![
            tr("P", 6, 200.0, 20.0),
            tr("P-1", 5, 180.0, 20.5),
            tr("P+E", 14, 260.0, 15.0),
        ];
        let (t, tb, s) = pick_winners(
            &threads,
            &[
                sr("none", 20.0),
                sr("ngram-mod", 26.0),
                sr("ngram-cache", 22.0),
            ],
        );
        assert_eq!(
            (t, tb, s.as_deref()),
            (Some(5), Some(14), Some("ngram-mod"))
        );

        let (_, _, s) = pick_winners(&threads, &[sr("none", 20.0), sr("ngram-mod", 20.5)]);
        assert_eq!(s, None);
        // Nothing to compare with: no suggestion.
        let mut failed = sr("none", 0.0);
        failed.decode_tps = None;
        assert_eq!(
            pick_winners(&threads, &[failed, sr("ngram-mod", 26.0)]).2,
            None
        );
        // Two P-cores and eight E-cores: wisp would run all ten threads on the two.
        let small = [tr("P", 2, 50.0, 8.0), tr("P+E", 10, 120.0, 14.0)];
        assert_eq!(pick_winners(&small, &[]), (Some(2), Some(10), None));

        assert_eq!(
            render_snippet(Some(5), Some(14), Some("ngram-mod"), None, None),
            r#"threads = 5, threads_batch = 14, speculative = { type = "ngram-mod" }"#
        );
        assert_eq!(
            render_snippet(Some(6), None, Some("draft-simple"), Some("/m/d.gguf"), None),
            r#"threads = 6, speculative = { type = "draft-simple", draft = "/m/d.gguf" }"#
        );
        // The draft on the GPU won: say which device.
        assert_eq!(
            render_snippet(
                Some(6),
                None,
                Some("draft-simple@gpu"),
                Some("/m/d.gguf"),
                Some("Vulkan0")
            ),
            r#"threads = 6, speculative = { type = "draft-simple", draft = "/m/d.gguf", device = "Vulkan0" }"#
        );
        // A GPU was tried but the CPU draft won: keep it off the GPU.
        assert_eq!(
            render_snippet(
                Some(6),
                None,
                Some("draft-simple"),
                Some("/m/d.gguf"),
                Some("Vulkan0")
            ),
            r#"threads = 6, speculative = { type = "draft-simple", draft = "/m/d.gguf", device = "cpu" }"#
        );
    }
}
