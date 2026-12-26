//! GPU devices the installed `llama-server` build can offload to (`--list-devices`), and the
//! choice of device for a model and for its speculative draft model.
//!
//! Devices are a property of the `llama-server` build (Vulkan, CUDA, SYCL, Metal, ...), so they
//! are asked from the binary instead of guessed from the host. Nothing here names a vendor.
//!
//! A dedicated GPU is preferred. An integrated one shares the CPU's memory bandwidth, so it
//! generates text about as fast as the CPU, but it reads prompts faster and leaves the cores free.
//! One without fast int8 math, which quantized models need, is used only when the config asks.

use std::collections::HashMap;
use std::io::Read;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use wisp_config::LlamaServerConfig;

use crate::InferenceError;

/// How long `llama-server --list-devices` may take (GPU backends initialize first).
const PROBE_TIMEOUT: Duration = Duration::from_secs(15);

/// A probe that found no GPU is repeated after this long at the earliest, and after
/// [`RETRY_FACTOR`] times what it took: the driver may load later, but a probe that hangs must not
/// slow down every request.
const RETRY_AFTER: Duration = Duration::from_secs(60);
const RETRY_FACTOR: u32 = 20;

/// Headroom on top of the draft GGUF size: KV cache and compute buffers.
const DRAFT_OVERHEAD_MIB: u64 = 256;

/// Compute buffers of a model with a small context.
const BUFFERS_MIB: u64 = 128;

/// GPU memory llama-server leaves free when it decides how many layers fit (its default).
const FIT_MARGIN_MIB: u64 = 1024;

/// Software renderers that a graphics API may list like a GPU. They run on the CPU, slower than
/// llama.cpp's own CPU code.
const SOFTWARE_RENDERERS: &[&str] = &["llvmpipe", "lavapipe", "softpipe", "swiftshader"];

/// `llama-server` flags that move layers or tensors. With one in `extra_args`, wisp cannot tell
/// how much of the model a GPU holds.
const PLACEMENT_FLAGS: &[&str] = &[
    "-ngl",
    "--gpu-layers",
    "--n-gpu-layers",
    "-dev",
    "--device",
    "-ot",
    "--override-tensor",
    "-cmoe",
    "--cpu-moe",
    "-ncmoe",
    "--n-cpu-moe",
    "-nkvo",
    "--no-kv-offload",
    "-sm",
    "--split-mode",
    "-ts",
    "--tensor-split",
    "-mg",
    "--main-gpu",
];

/// One offload device reported by `llama-server --list-devices`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuDevice {
    /// Device id for `--device` / `-devd` (e.g. `Vulkan0`).
    pub id: String,
    /// Human-readable description.
    pub name: String,
    /// Total memory (MiB).
    pub total_mib: u64,
    /// Free memory (MiB).
    pub free_mib: u64,
    /// An integrated GPU without memory of its own, as far as the backend says.
    pub shared_memory: bool,
    /// Likely slower than the CPU: an integrated GPU that reports no fast int8 dot product, or a
    /// software renderer.
    pub weak: bool,
}

/// Parse `--list-devices` output: lines like `  Vulkan0: Intel(R) UHD Graphics (CML GT2)
/// (15886 MiB, 15000 MiB free)`. Entries without memory (e.g. `BLAS`) are skipped. The Vulkan
/// backend's log lines (`ggml_vulkan: 0 = ... | uma: 1 | ... | int dot: 1 | ...`) tell integrated
/// GPUs apart and which of them are weak.
#[must_use]
pub fn parse_list_devices(out: &str) -> Vec<GpuDevice> {
    // Device id and whether it has the int8 dot product.
    let integrated: Vec<(String, bool)> = out
        .lines()
        .filter(|l| l.contains("| uma: 1 |"))
        .filter_map(|l| {
            let (index, _) = l.split_once("ggml_vulkan: ")?.1.split_once(" = ")?;
            Some((format!("Vulkan{index}"), l.contains("| int dot: 1 |")))
        })
        .collect();
    let mut devices: Vec<GpuDevice> = Vec::new();
    let listed = out.lines().filter_map(|line| {
        let (id, rest) = line.trim().split_once(": ")?;
        if id.is_empty() || id.contains(char::is_whitespace) {
            return None;
        }
        // The memory group is the last parenthesis; the name may contain its own.
        let open = rest.rfind(" (")?;
        let (name, mem) = (rest[..open].trim(), rest[open + 2..].strip_suffix(')')?);
        let (total, free) = mem.split_once(", ")?;
        let total_mib = total.strip_suffix(" MiB")?.trim().parse::<u64>().ok()?;
        let free_mib = free.strip_suffix(" MiB free")?.trim().parse::<u64>().ok()?;
        let shared = integrated.iter().find(|(i, _)| i == id);
        let lower = name.to_ascii_lowercase();
        let software = SOFTWARE_RENDERERS.iter().any(|r| lower.contains(r));
        (total_mib > 0).then(|| GpuDevice {
            id: id.to_string(),
            name: name.to_string(),
            total_mib,
            free_mib,
            shared_memory: software || shared.is_some(),
            weak: software || shared.is_some_and(|(_, int_dot)| !int_dot),
        })
    });
    // A backend loaded twice lists its devices twice.
    for d in listed {
        if !devices.iter().any(|seen| seen.id == d.id) {
            devices.push(d);
        }
    }
    devices
}

/// Tells a replaced program from the one asked before: its path, inode, size and change time.
type ProgramId = (PathBuf, u64, u64, i64, i64);

/// The program `bin` starts now; `None` when there is none.
fn program_id(bin: &str) -> Option<ProgramId> {
    let identify = |path: PathBuf| {
        let meta = std::fs::metadata(&path).ok().filter(|m| m.is_file())?;
        let id = (meta.ino(), meta.size(), meta.ctime(), meta.ctime_nsec());
        Some((path, id.0, id.1, id.2, id.3))
    };
    if bin.contains('/') {
        return identify(Path::new(bin).to_path_buf());
    }
    let dirs = std::env::var_os("PATH")?;
    std::env::split_paths(&dirs).find_map(|dir| identify(dir.join(bin)))
}

/// The last answer to `--list-devices`.
#[derive(Clone)]
struct Probe {
    program: Option<ProgramId>,
    /// `None` = it failed.
    devices: Option<Vec<GpuDevice>>,
    at: Instant,
    took: Duration,
}

impl Probe {
    /// Whether it is too early to ask again after no GPU was found.
    fn is_recent(&self) -> bool {
        self.at.elapsed() < RETRY_AFTER.max(self.took.saturating_mul(RETRY_FACTOR))
    }
}

type DeviceCache = Mutex<HashMap<String, Probe>>;

fn device_cache() -> &'static DeviceCache {
    static CACHE: OnceLock<DeviceCache> = OnceLock::new();
    CACHE.get_or_init(DeviceCache::default)
}

/// The last probe of `bin`, unless the program was replaced since.
fn last_probe(bin: &str) -> Option<Probe> {
    let probe = device_cache().lock().ok()?.get(bin).cloned()?;
    (probe.program == program_id(bin)).then_some(probe)
}

/// What [`probe_devices`] found for `bin`, without asking (`None` = not asked yet, or it failed).
#[must_use]
pub fn known_devices(bin: &str) -> Option<Vec<GpuDevice>> {
    last_probe(bin)?.devices
}

/// Devices of the `llama-server` at `bin`, asked once per program and cached for the process.
/// A failing or missing binary means "no devices" for now (everything then stays on the CPU); it
/// is asked again later.
#[must_use]
pub fn probe_devices(bin: &str) -> Vec<GpuDevice> {
    match last_probe(bin) {
        Some(probe) if probe.devices.is_some() || probe.is_recent() => {
            probe.devices.unwrap_or_default()
        }
        _ => ask_devices(bin),
    }
}

/// Like [`probe_devices`], but with the memory that is free now. A binary that just listed no GPU
/// is not asked again at once.
#[must_use]
pub fn refresh_devices(bin: &str) -> Vec<GpuDevice> {
    match last_probe(bin) {
        Some(probe) if probe.devices.as_ref().is_none_or(Vec::is_empty) && probe.is_recent() => {
            Vec::new()
        }
        _ => ask_devices(bin),
    }
}

fn ask_devices(bin: &str) -> Vec<GpuDevice> {
    // Taken first: a program replaced meanwhile is then asked again.
    let program = program_id(bin);
    let started = Instant::now();
    // Verbose: the log on stderr tells integrated GPUs apart. Builds that refuse `-lv` still list.
    let listed = run_list_devices(bin, &["-lv", "5", "--list-devices"])
        .or_else(|_| run_list_devices(bin, &["--list-devices"]));
    let devices = match listed {
        Ok(out) => Some(parse_list_devices(&out)),
        Err(e) => {
            tracing::debug!("`{bin} --list-devices` failed, assuming no GPU for now: {e}");
            None
        }
    };
    if let Ok(mut guard) = device_cache().lock() {
        let probe = Probe {
            program,
            devices: devices.clone(),
            at: Instant::now(),
            took: started.elapsed(),
        };
        guard.insert(bin.to_string(), probe);
    }
    devices.unwrap_or_default()
}

fn run_list_devices(bin: &str, args: &[&str]) -> Result<String, String> {
    let mut child = Command::new(bin)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| e.to_string())?;
    let deadline = Instant::now() + PROBE_TIMEOUT;
    loop {
        match child.try_wait().map_err(|e| e.to_string())? {
            Some(status) if status.success() => break,
            Some(status) => return Err(status.to_string()),
            None if Instant::now() >= deadline => {
                // Best effort: the probe is abandoned either way.
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("timed out after {}s", PROBE_TIMEOUT.as_secs()));
            }
            None => std::thread::sleep(Duration::from_millis(20)),
        }
    }
    let mut out = Vec::new();
    // Both are a few lines; cap them anyway.
    if let Some(stdout) = child.stdout.take() {
        stdout
            .take(64 * 1024)
            .read_to_end(&mut out)
            .map_err(|e| e.to_string())?;
    }
    out.push(b'\n');
    if let Some(stderr) = child.stderr.take() {
        stderr
            .take(64 * 1024)
            .read_to_end(&mut out)
            .map_err(|e| e.to_string())?;
    }
    Ok(String::from_utf8_lossy(&out).into_owned())
}

/// The listed device `id`, or an error naming `field` and the ids that exist.
fn listed<'a>(
    field: &str,
    id: &str,
    devices: &'a [GpuDevice],
) -> Result<&'a GpuDevice, InferenceError> {
    devices.iter().find(|d| d.id == id).ok_or_else(|| {
        InferenceError::Config(format!(
            "{field} = \"{id}\": {}",
            if devices.is_empty() {
                "this llama-server lists no GPU devices (a CPU-only build?); use \"auto\" or \"cpu\""
                    .to_string()
            } else {
                let ids: Vec<&str> = devices.iter().map(|d| d.id.as_str()).collect();
                format!(
                    "llama-server lists {}; use \"auto\", \"cpu\", or one of those",
                    ids.join(", ")
                )
            }
        ))
    })
}

/// How a model's layers go to GPUs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuOffload {
    /// Devices to use (`-dev`); more than one when only together they hold the model.
    pub devices: Vec<String>,
    /// Layers to offload (`-ngl`); `None` = as many as fit.
    pub layers: Option<u32>,
    /// The whole model is expected to fit, so the CPU only drives the GPU.
    pub whole: bool,
}

/// Where a model and its speculative draft model go.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DevicePlan {
    /// GPU offload of the model (`None` = the CPU).
    pub gpu: Option<GpuOffload>,
    /// Device for the draft model (`None` = the CPU, or no draft).
    pub draft_device: Option<String>,
}

/// GPU memory spoken for: physical GPU (see [`hardware_key`]) and MiB.
pub type Claims = Vec<(String, u64)>;

/// Local hardware a model's requests keep busy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComputeUse {
    /// The CPU cores: no GPU, or some layers or the draft model stay on the CPU.
    pub cpu: bool,
    /// Physical GPUs (see [`hardware_key`]), sorted.
    pub devices: Vec<String>,
}

/// The backend part of a device id (`Vulkan` of `Vulkan0`).
fn backend_of(id: &str) -> &str {
    id.trim_end_matches(|c: char| c.is_ascii_digit())
}

/// A name for the physical GPU behind `id`. A build with two GPU backends lists one card twice
/// (`CUDA0` and `Vulkan0`); both get the same key, as far as their descriptions match.
#[must_use]
pub fn hardware_key(id: &str, devices: &[GpuDevice]) -> String {
    let Some(at) = devices.iter().position(|d| d.id == id) else {
        return id.to_string();
    };
    let name = &devices[at].name;
    let twins_before = devices[..at]
        .iter()
        .filter(|d| d.name == *name && backend_of(&d.id) == backend_of(id))
        .count();
    format!("{name}#{twins_before}")
}

/// Memory `cfg`'s model needs on a GPU: weights, context, buffers and the margin llama-server
/// keeps free.
fn needed_mib(cfg: &LlamaServerConfig) -> u64 {
    let (ctk, ctv) = (cfg.cache_type_k.as_deref(), cfg.cache_type_v.as_deref());
    loaded_mib(cfg.model.as_deref(), cfg.ctx_size, ctk, ctv) + FIT_MARGIN_MIB
}

/// The same for its draft model, which gets a context of the same size.
fn draft_needed_mib(cfg: &LlamaServerConfig) -> u64 {
    let draft = cfg.speculative.as_ref().and_then(|s| s.draft.as_deref());
    loaded_mib(draft, cfg.ctx_size, None, None) + DRAFT_OVERHEAD_MIB
}

/// Weights, context and compute buffers. Without a readable header or a known context size, a
/// fifth of the file stands in for the latter two.
fn loaded_mib(path: Option<&str>, ctx: Option<u32>, ctk: Option<&str>, ctv: Option<&str>) -> u64 {
    let file = file_mib(path);
    let context = path.zip(ctx).and_then(|(path, ctx)| {
        let context = super::gguf::context_mib(std::path::Path::new(path), ctx, ctk, ctv)?;
        // Measured with two models: buffers grow by about 1 MiB per 1024 tokens.
        Some(context.saturating_add(u64::from(ctx) / 1024 + BUFFERS_MIB))
    });
    file.saturating_add(context.unwrap_or(0).max(file / 5))
}

/// Decide where `cfg`'s model and draft model run.
///
/// `device = "auto"` takes the first that holds the whole model: a dedicated GPU, all dedicated
/// GPUs together, an integrated one, the CPU. The `main` model may instead be split between the
/// dedicated GPUs and the CPU when at least half of it fits. Memory in `claimed` counts as used.
/// A draft model without a `device` goes where its model is, if there is room; a GPU named for the
/// draft model is left to it.
///
/// # Errors
/// [`InferenceError::Config`] when a device id from the config is not among `devices`.
pub fn plan_devices(
    cfg: &LlamaServerConfig,
    devices: &[GpuDevice],
    main: bool,
    claimed: &[(String, u64)],
) -> Result<DevicePlan, InferenceError> {
    let need = needed_mib(cfg);
    let free = |d: &GpuDevice| {
        let key = hardware_key(&d.id, devices);
        let taken = claimed
            .iter()
            .filter(|(claimed, _)| *claimed == key)
            .map(|(_, mib)| *mib)
            .fold(0, u64::saturating_add);
        d.free_mib.saturating_sub(taken)
    };
    let draft = cfg.speculative.as_ref().and_then(|sp| {
        sp.draft.as_ref()?;
        let need = draft_needed_mib(cfg);
        Some((choice(sp.device.as_deref()), need))
    });
    let drafts_own = match draft {
        Some((Choice::Device(id), _)) => Some(hardware_key(
            &listed("speculative.device", id, devices)?.id,
            devices,
        )),
        _ => None,
    };
    let gpu = match choice(cfg.device.as_deref()) {
        Choice::Cpu => None,
        Choice::Auto => {
            let left: Vec<GpuDevice> = devices
                .iter()
                .filter(|d| Some(hardware_key(&d.id, devices)) != drafts_own)
                .cloned()
                .collect();
            auto_offload(cfg.gpu_layers, &left, need, main, &free)
        }
        Choice::Device(id) => {
            let device = listed("device", id, devices)?;
            Some(GpuOffload {
                devices: vec![device.id.clone()],
                layers: cfg.gpu_layers,
                whole: cfg.gpu_layers.is_none() && need <= free(device),
            })
        }
    }
    .map(|offload| GpuOffload {
        whole: offload.whole && !moves_layers(cfg),
        ..offload
    });

    let draft_device = match draft {
        None | Some((Choice::Cpu, _)) => None,
        Some((Choice::Device(id), _)) => Some(id.to_string()),
        Some((Choice::Auto, draft_need)) => gpu
            .as_ref()
            .filter(|g| g.whole && g.devices.len() == 1)
            .and_then(|g| devices.iter().find(|d| d.id == g.devices[0]))
            .filter(|d| need + draft_need <= free(d))
            .map(|d| d.id.clone()),
    };
    Ok(DevicePlan { gpu, draft_device })
}

/// A `device` setting.
#[derive(Clone, Copy)]
enum Choice<'a> {
    Auto,
    Cpu,
    Device(&'a str),
}

fn choice(raw: Option<&str>) -> Choice<'_> {
    match raw.map(str::trim) {
        None | Some("" | "auto") => Choice::Auto,
        Some("cpu") => Choice::Cpu,
        Some(id) => Choice::Device(id),
    }
}

fn auto_offload(
    layers: Option<u32>,
    devices: &[GpuDevice],
    need: u64,
    main: bool,
    free: &dyn Fn(&GpuDevice) -> u64,
) -> Option<GpuOffload> {
    // Each physical GPU once, as the backend listed first sees it.
    let mut seen = Vec::new();
    let unique: Vec<&GpuDevice> = devices
        .iter()
        .filter(|d| {
            let key = hardware_key(&d.id, devices);
            let new = !seen.contains(&key);
            seen.push(key);
            new
        })
        .collect();
    // The emptiest one; the first of equals.
    let roomiest = |found: &mut dyn Iterator<Item = &GpuDevice>| -> Option<(String, u64)> {
        let mut best: Option<(String, u64)> = None;
        for d in found {
            if best.as_ref().is_none_or(|(_, room)| free(d) > *room) {
                best = Some((d.id.clone(), free(d)));
            }
        }
        best
    };
    let on = |devices: Vec<String>, whole: bool| {
        Some(GpuOffload {
            devices,
            layers,
            whole,
        })
    };
    let dedicated = || unique.iter().copied().filter(|d| !d.shared_memory);
    if layers.is_some() {
        // Asking for layers means wanting a GPU, even a weak one.
        let (id, _) = roomiest(&mut dedicated())
            .or_else(|| roomiest(&mut unique.iter().copied().filter(|d| !d.weak)))
            .or_else(|| roomiest(&mut unique.iter().copied()))?;
        return on(vec![id], false);
    }
    if let Some((id, room)) = roomiest(&mut dedicated())
        && need <= room
    {
        return on(vec![id], true);
    }
    // One server can spread a model over the GPUs of one backend.
    let backend = dedicated().next().map(|d| backend_of(&d.id));
    let together: Vec<&GpuDevice> = dedicated()
        .filter(|d| Some(backend_of(&d.id)) == backend && free(d) > FIT_MARGIN_MIB)
        .collect();
    let ids = || together.iter().map(|d| d.id.clone()).collect::<Vec<_>>();
    // `need` holds the margin once; every further GPU keeps its own.
    let room: u64 = together
        .iter()
        .map(|d| free(d) - FIT_MARGIN_MIB)
        .sum::<u64>()
        + FIT_MARGIN_MIB;
    if together.len() > 1 && need <= room {
        return on(ids(), true);
    }
    if main && !together.is_empty() && need / 2 <= room {
        return on(ids(), false);
    }
    let integrated = &mut unique
        .iter()
        .copied()
        .filter(|d| d.shared_memory && !d.weak);
    roomiest(integrated)
        .filter(|(_, room)| need <= *room)
        .and_then(|(id, _)| on(vec![id], true))
}

/// Whether the user's `extra_args` place the model.
pub(super) fn moves_layers(cfg: &LlamaServerConfig) -> bool {
    cfg.extra_args.iter().any(|a| {
        let flag = a.split('=').next().unwrap_or(a);
        PLACEMENT_FLAGS.contains(&flag)
    })
}

impl DevicePlan {
    /// Hardware `cfg`'s requests keep busy under this plan. When in doubt the CPU counts as used:
    /// models then take turns instead of slowing each other down.
    #[must_use]
    pub fn hardware(&self, cfg: &LlamaServerConfig, devices: &[GpuDevice]) -> ComputeUse {
        let has_draft = cfg.speculative.as_ref().is_some_and(|s| s.draft.is_some());
        let cpu = self.gpu.as_ref().is_none_or(|g| !g.whole)
            || (has_draft && self.draft_device.is_none());
        let on_gpu = self.gpu.iter().flat_map(|g| &g.devices);
        let mut keys: Vec<String> = on_gpu
            .chain(&self.draft_device)
            .map(|id| hardware_key(id, devices))
            .collect();
        keys.sort_unstable();
        keys.dedup();
        ComputeUse { cpu, devices: keys }
    }

    /// Whether the model or its draft uses a GPU.
    pub(super) fn uses_gpu(&self) -> bool {
        self.gpu.is_some() || self.draft_device.is_some()
    }

    /// Whether dedicated GPUs hold the whole model.
    pub(super) fn on_dedicated(&self, devices: &[GpuDevice]) -> bool {
        self.gpu.as_ref().is_some_and(|g| {
            g.whole
                && g.devices
                    .iter()
                    .all(|id| devices.iter().any(|d| d.id == *id && !d.shared_memory))
        })
    }

    /// RAM (MiB) the model and its draft take under this plan: what no dedicated GPU holds.
    pub(super) fn ram_mib(&self, cfg: &LlamaServerConfig, devices: &[GpuDevice]) -> u64 {
        let dedicated = |id: &String| devices.iter().find(|d| d.id == *id && !d.shared_memory);
        let mut ram = needed_mib(cfg) - FIT_MARGIN_MIB;
        if let Some(gpu) = &self.gpu {
            let held = gpu.devices.iter().filter_map(dedicated);
            let room: u64 = held
                .map(|d| d.free_mib.saturating_sub(FIT_MARGIN_MIB))
                .sum();
            ram = match (gpu.whole, room) {
                (true, 1..) => 0,
                _ => ram.saturating_sub(room),
            };
        }
        let has_draft = cfg.speculative.as_ref().is_some_and(|s| s.draft.is_some());
        if has_draft && self.draft_device.as_ref().and_then(dedicated).is_none() {
            ram = ram.saturating_add(draft_needed_mib(cfg) - DRAFT_OVERHEAD_MIB);
        }
        ram
    }

    /// GPU memory this plan takes for `cfg`.
    #[must_use]
    pub fn claims(&self, cfg: &LlamaServerConfig, devices: &[GpuDevice]) -> Claims {
        let mut claims = Claims::new();
        if let Some(g) = &self.gpu {
            let need = needed_mib(cfg);
            let each = need / g.devices.len().max(1) as u64;
            claims.extend(g.devices.iter().map(|id| (hardware_key(id, devices), each)));
        }
        if let Some(id) = &self.draft_device {
            claims.push((hardware_key(id, devices), draft_needed_mib(cfg)));
        }
        claims
    }

    /// This plan in words.
    #[must_use]
    pub fn describe(&self, cfg: &LlamaServerConfig, devices: &[GpuDevice]) -> String {
        let name = |id: &String| {
            let found = devices.iter().find(|d| d.id == *id);
            found.map_or_else(|| id.clone(), |d| format!("{} ({id})", d.name))
        };
        let mut text = match &self.gpu {
            Some(g) => {
                let names: Vec<String> = g.devices.iter().map(name).collect();
                let rest = if g.whole { "" } else { " and the CPU" };
                format!("{}{rest}", names.join(" and "))
            }
            None if matches!(choice(cfg.device.as_deref()), Choice::Cpu) => "CPU".to_string(),
            None if devices.is_empty() => "CPU (this llama-server lists no GPU)".to_string(),
            None if devices.iter().all(|d| d.weak) => format!(
                "CPU ({} is likely slower; set device = \"{}\" on the model to try it)",
                devices[0].name, devices[0].id
            ),
            None => "CPU (no GPU has room for it)".to_string(),
        };
        if cfg.speculative.as_ref().is_some_and(|s| s.draft.is_some()) {
            let on = self.draft_device.as_ref().map_or("CPU".to_string(), name);
            text.push_str(&format!(", draft on {on}"));
        }
        text
    }
}

/// A device for trying out `cfg`'s draft model: the one the config names, else the roomiest that
/// holds it, dedicated ones first (`None` = no GPU to try).
///
/// # Errors
/// [`InferenceError::Config`] when the named device is not among `devices`.
pub fn draft_trial_device(
    cfg: &LlamaServerConfig,
    devices: &[GpuDevice],
) -> Result<Option<String>, InferenceError> {
    let Some(sp) = cfg.speculative.as_ref().filter(|sp| sp.draft.is_some()) else {
        return Ok(None);
    };
    match choice(sp.device.as_deref()) {
        Choice::Cpu => Ok(None),
        Choice::Device(id) => Ok(Some(listed("speculative.device", id, devices)?.id.clone())),
        Choice::Auto => {
            let need = draft_needed_mib(cfg);
            Ok(devices
                .iter()
                .filter(|d| d.free_mib >= need)
                .min_by_key(|d| (d.weak, d.shared_memory, std::cmp::Reverse(d.free_mib)))
                .map(|d| d.id.clone()))
        }
    }
}

/// Whether `cfg` leaves the model's place to wisp.
pub(super) fn is_auto(cfg: &LlamaServerConfig) -> bool {
    matches!(choice(cfg.device.as_deref()), Choice::Auto)
}

/// What a llama-server log says about where the layers went (`None` = nothing).
///
/// Looks for `offloaded 20/25 layers to GPU` and, since layers of a mixture-of-experts model can
/// be on a GPU without their experts, for the memory that was projected and free.
pub(super) fn parse_offload_report(log: &str, has_draft: bool) -> Option<OffloadReport> {
    let layers: Vec<(u32, u32)> = log
        .lines()
        .filter_map(|l| {
            let (_, rest) = l.split_once("offloaded ")?;
            let (n, total) = rest.split_once(" layers to GPU")?.0.split_once('/')?;
            Some((n.trim().parse().ok()?, total.trim().parse().ok()?))
        })
        .collect();
    // The draft model loads after the model itself.
    let at = layers.len().checked_sub(1)?;
    let (on_gpu, total) = layers[at.saturating_sub(usize::from(has_draft))];
    let squeezed = log.lines().any(|l| {
        let numbers = l.split_once("projected to use ").map(|(_, rest)| {
            let words = rest.split_whitespace();
            words
                .filter_map(|w| w.parse::<u64>().ok())
                .collect::<Vec<_>>()
        });
        matches!(numbers.as_deref(), Some([used, free, ..]) if used + FIT_MARGIN_MIB > *free)
    });
    Some(OffloadReport {
        on_gpu,
        total,
        whole: on_gpu >= total && !squeezed,
    })
}

/// See [`parse_offload_report`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct OffloadReport {
    pub(super) on_gpu: u32,
    pub(super) total: u32,
    /// All of the model is on the GPU.
    pub(super) whole: bool,
}

/// Size of the file at `path` (0 if there is none).
fn file_mib(path: Option<&str>) -> u64 {
    path.and_then(|p| wisp_config::model_bytes(std::path::Path::new(p)))
        .map_or(0, |bytes| bytes / (1024 * 1024))
}

#[cfg(test)]
mod tests {
    use super::super::ownership::tests::install_script;
    use super::*;

    const BLAS_ONLY: &str = "Available devices:\n  BLAS: BLAS (0 MiB, 0 MiB free)\n";
    const IGPU: &str = "ggml_vulkan: Found 1 Vulkan devices:\nAvailable devices:\n  Vulkan0: Intel(R) UHD Graphics (CML GT2) (15886 MiB, 12000 MiB free)\n";
    const MULTI: &str = "Available devices:\n  CUDA0: NVIDIA GeForce RTX 3060 (12288 MiB, 600 MiB free)\n  Vulkan1: AMD Radeon(TM) Graphics (8192 MiB, 7000 MiB free)\n  BLAS: BLAS (0 MiB, 0 MiB free)\n";

    #[test]
    fn a_long_context_counts_as_gpu_memory() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::TempDir::new()?;
        let path = dir.path().join("m.gguf");
        let shape = [
            ("block_count", 28),
            ("embedding_length", 1536),
            ("attention.head_count", 12),
            ("attention.head_count_kv", 2),
        ];
        super::super::gguf::tests::write_model(&path, &shape, 1200 * 1024 * 1024)?;
        let gpu = parse_list_devices("  CUDA0: Card (6144 MiB, 5000 MiB free)");
        let mut cfg = LlamaServerConfig {
            model: Some(path.display().to_string()),
            device: None,
            speculative: None,
            cache_type_k: None,
            cache_type_v: None,
            ..LlamaServerConfig::primary_default()
        };
        // 131072 tokens take 3584 MiB on their own.
        for (ctx, main, whole) in [
            (8192, false, Some(true)),
            (131_072, true, Some(false)),
            (131_072, false, None),
        ] {
            cfg.ctx_size = Some(ctx);
            let plan = plan_devices(&cfg, &gpu, main, &[])?;
            assert_eq!(plan.gpu.map(|g| g.whole), whole, "ctx {ctx}, main {main}");
        }
        Ok(())
    }

    #[test]
    fn ram_counts_only_what_no_dedicated_gpu_holds() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::TempDir::new()?;
        let path = dir.path().join("m.gguf");
        std::fs::File::create(&path)?.set_len(5000 * 1024 * 1024)?;
        let mut cfg = LlamaServerConfig {
            model: Some(path.display().to_string()),
            speculative: None,
            ..LlamaServerConfig::primary_default()
        };
        // 5000 MiB and a fifth for the rest.
        for (list, device, ram) in [
            ("", "auto", 6000),
            ("  CUDA0: Big (9000 MiB, 8000 MiB free)", "auto", 0),
            ("  CUDA0: Big (9000 MiB, 8000 MiB free)", "cpu", 6000),
            ("  CUDA0: Mid (6000 MiB, 5024 MiB free)", "auto", 2000),
            (
                "ggml_vulkan: 0 = Arc | uma: 1 | int dot: 1 |\n  Vulkan0: Arc (9000 MiB, 8000 MiB free)",
                "auto",
                6000,
            ),
        ] {
            cfg.device = Some(device.to_string());
            let devices = parse_list_devices(list);
            let plan = plan_devices(&cfg, &devices, true, &[])?;
            assert_eq!(plan.ram_mib(&cfg, &devices), ram, "{list} {device}");
        }
        Ok(())
    }

    #[test]
    fn list_devices_output_parses() {
        assert!(parse_list_devices(BLAS_ONLY).is_empty());
        assert!(parse_list_devices("").is_empty());

        let igpu = parse_list_devices(IGPU);
        assert_eq!(
            igpu,
            vec![GpuDevice {
                id: "Vulkan0".to_string(),
                name: "Intel(R) UHD Graphics (CML GT2)".to_string(),
                total_mib: 15886,
                free_mib: 12000,
                shared_memory: false,
                weak: false,
            }]
        );

        let multi = parse_list_devices(MULTI);
        let ids: Vec<&str> = multi.iter().map(|d| d.id.as_str()).collect();
        assert_eq!(ids, vec!["CUDA0", "Vulkan1"]);
        assert_eq!(multi[1].free_mib, 7000);
    }

    /// A laptop with an integrated and a dedicated GPU, as `-lv 5` prints it.
    const LAPTOP: &str = "Available devices:\n  Vulkan0: Intel(R) Arc(tm) Graphics (MTL) (11508 MiB, 9391 MiB free)\n  Vulkan1: NVIDIA GeForce RTX 3050 6GB Laptop GPU (6144 MiB, 5823 MiB free)\n  Vulkan0: Intel(R) Arc(tm) Graphics (MTL) (11508 MiB, 9391 MiB free)\n\n0.00.132.711 D ggml_vulkan: 0 = Intel(R) Arc(tm) Graphics (MTL) (Intel open-source Mesa driver) | uma: 1 | rebar: 1 | int dot: 1 | matrix cores: none\n0.00.132.990 D ggml_vulkan: 1 = NVIDIA GeForce RTX 3050 6GB Laptop GPU (NVIDIA) | uma: 0 | rebar: 1 |\n";

    fn ids(plan: &DevicePlan) -> (String, bool) {
        plan.gpu
            .as_ref()
            .map_or((String::new(), false), |g| (g.devices.join("+"), g.whole))
    }

    struct Files(tempfile::TempDir);

    impl Files {
        /// A model file of `mib` (sparse: only the length matters).
        fn model(&self, mib: u64) -> Result<LlamaServerConfig, std::io::Error> {
            let mut cfg = LlamaServerConfig::primary_default();
            cfg.model = Some(self.file(mib)?);
            Ok(cfg)
        }

        fn file(&self, mib: u64) -> Result<String, std::io::Error> {
            let path = self.0.path().join(format!("{mib}.gguf"));
            std::fs::File::create(&path)?.set_len(mib * 1024 * 1024)?;
            Ok(path.display().to_string())
        }
    }

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    #[test]
    fn auto_goes_dedicated_then_integrated_then_cpu() -> TestResult {
        let files = Files(tempfile::TempDir::new()?);
        let laptop = parse_list_devices(LAPTOP);
        let auto = |mib, devices: &[GpuDevice], main, claimed: &Claims| {
            let plan = plan_devices(&files.model(mib)?, devices, main, claimed)?;
            Ok::<_, Box<dyn std::error::Error>>(ids(&plan))
        };
        let on = |id: &str, whole| (id.to_string(), whole);
        let none = Claims::new();
        assert_eq!(auto(1200, &laptop, false, &none)?, on("Vulkan1", true));
        assert_eq!(auto(1200, &laptop[..1], false, &none)?, on("Vulkan0", true));
        assert_eq!(auto(1200, &[], true, &none)?, on("", false));

        // The dedicated GPU is spoken for: the next device that holds all of it.
        let full = vec![(hardware_key("Vulkan1", &laptop), 4000)];
        assert_eq!(auto(1200, &laptop, false, &full)?, on("Vulkan0", true));
        // Main may be split instead, unless less than half fits; others go to the CPU whole.
        assert_eq!(auto(7000, &laptop, true, &none)?, on("Vulkan1", false));
        assert_eq!(auto(20_000, &laptop, true, &none)?, on("", false));
        assert_eq!(auto(9000, &laptop, false, &none)?, on("", false));

        // Two dedicated cards hold together what neither holds alone.
        let two = parse_list_devices(&LAPTOP.replace("uma: 1", "uma: 0"));
        assert_eq!(auto(9000, &two, false, &none)?, on("Vulkan0+Vulkan1", true));
        Ok(())
    }

    #[test]
    fn weak_and_software_gpus_are_used_only_when_named() -> TestResult {
        let files = Files(tempfile::TempDir::new()?);
        let weak = parse_list_devices(&LAPTOP.replace("int dot: 1", "int dot: 0"));
        let mut cfg = files.model(500)?;
        let plan = |cfg: &LlamaServerConfig, devices: &[GpuDevice]| {
            plan_devices(cfg, devices, true, &Claims::new())
        };
        assert_eq!(plan(&cfg, &weak[..1])?.gpu, None);
        cfg.gpu_layers = Some(9);
        assert_eq!(ids(&plan(&cfg, &weak[..1])?).0, "Vulkan0");
        cfg.gpu_layers = None;
        cfg.device = Some("Vulkan0".to_string());
        assert_eq!(ids(&plan(&cfg, &weak[..1])?), ("Vulkan0".to_string(), true));
        cfg.device = Some("CUDA0".to_string());
        let err = plan(&cfg, &weak).err().map(|e| e.to_string());
        assert!(err.is_some_and(|e| e.contains("Vulkan0, Vulkan1")));

        let soft = parse_list_devices(
            "  Vulkan0: llvmpipe (LLVM 19.1.7, 256 bits) (16000 MiB, 16000 MiB free)\n",
        );
        assert_eq!(plan(&files.model(500)?, &soft)?.gpu, None);
        Ok(())
    }

    #[test]
    fn a_draft_follows_its_model_unless_it_names_a_gpu() -> TestResult {
        let files = Files(tempfile::TempDir::new()?);
        let laptop = parse_list_devices(LAPTOP);
        let mut cfg = files.model(1200)?;
        let mut plan = |model: &str, draft: Option<&str>, devices: &[GpuDevice]| {
            cfg.device = Some(model.to_string());
            cfg.speculative = Some(wisp_config::SpeculativeConfig {
                draft: Some(files.file(300)?),
                device: draft.map(str::to_string),
                ..wisp_config::SpeculativeConfig::default()
            });
            let plan = plan_devices(&cfg, devices, true, &Claims::new())?;
            let hw = plan.hardware(&cfg, devices);
            Ok::<_, Box<dyn std::error::Error>>((
                ids(&plan).0,
                plan.draft_device.unwrap_or_default(),
                hw.cpu,
                hw.devices.len(),
            ))
        };
        let is = |m: &str, d: &str, cpu, gpus| (m.to_string(), d.to_string(), cpu, gpus);
        assert_eq!(
            plan("auto", None, &laptop)?,
            is("Vulkan1", "Vulkan1", false, 1)
        );
        assert_eq!(plan("cpu", None, &laptop)?, is("", "", true, 0));
        assert_eq!(
            plan("auto", Some("cpu"), &laptop)?,
            is("Vulkan1", "", true, 1)
        );
        // The CPU with an integrated GPU drafting for it, as named in Lua.
        assert_eq!(
            plan("cpu", Some("Vulkan0"), &laptop)?,
            is("", "Vulkan0", true, 1)
        );
        // A GPU named for the draft is not also given to the model.
        assert_eq!(
            plan("auto", Some("Vulkan0"), &laptop[..1])?,
            is("", "Vulkan0", true, 1)
        );
        assert_eq!(
            plan("auto", Some("Vulkan1"), &laptop)?,
            is("Vulkan0", "Vulkan1", false, 2)
        );
        assert!(plan("auto", Some("Vulkan9"), &laptop).is_err());
        Ok(())
    }

    #[test]
    fn one_card_listed_by_two_backends_is_one_gpu() -> TestResult {
        let files = Files(tempfile::TempDir::new()?);
        let twice = parse_list_devices(
            "  CUDA0: RTX (8000 MiB, 7000 MiB free)\n  CUDA1: RTX (8000 MiB, 7000 MiB free)\n  Vulkan0: RTX (8000 MiB, 7000 MiB free)\n",
        );
        let key = |id| hardware_key(id, &twice);
        assert_eq!(key("CUDA0"), key("Vulkan0"));
        assert_ne!(key("CUDA0"), key("CUDA1"));
        let claimed = vec![(key("CUDA0"), 6000)];
        let plan = plan_devices(&files.model(1200)?, &twice, false, &claimed)?;
        assert_eq!(ids(&plan), ("CUDA1".to_string(), true));
        Ok(())
    }

    #[test]
    fn the_server_log_tells_how_much_fit() {
        let log = |fit: &str, layers: &str| {
            format!(
                "projected to use {fit} MiB of free device memory\nload_tensors: offloaded {layers} layers to GPU\n"
            )
        };
        let whole = |log: &str, draft| parse_offload_report(log, draft).map(|r| r.whole);
        let roomy = "1334 MiB of device memory vs. 5497";
        assert_eq!(whole(&log(roomy, "25/25"), false), Some(true));
        assert_eq!(whole(&log(roomy, "20/25"), false), Some(false));
        // Experts moved to the CPU although every layer counts as offloaded.
        let tight = "9000 MiB of device memory vs. 5497";
        assert_eq!(whole(&log(tight, "25/25"), false), Some(false));
        // The draft model's line comes second.
        let both = format!("{}offloaded 0/13 layers to GPU\n", log(roomy, "25/25"));
        assert_eq!(whole(&both, true), Some(true));
        assert_eq!(whole("nothing here", false), None);
    }

    #[test]
    fn a_build_without_verbose_listing_still_lists() -> TestResult {
        let dir = tempfile::TempDir::new()?;
        let bin = dir.path().join("llama-server");
        install_script(
            &bin,
            "#!/bin/sh\n[ \"$1\" = -lv ] && exit 1\necho '  CUDA0: RTX (8000 MiB, 7000 MiB free)'\n",
        )?;
        assert_eq!(probe_devices(&bin.display().to_string()).len(), 1);
        assert!(probe_devices("/no/such/llama-server").is_empty());
        Ok(())
    }

    #[test]
    fn a_failed_probe_is_repeated_but_not_at_once() -> TestResult {
        let dir = tempfile::TempDir::new()?;
        let bin = dir.path().join("llama-server");
        let asked = dir.path().join("asked");
        let install = |body: &str| -> std::io::Result<()> {
            let script = format!("#!/bin/sh\necho >> {}\n{body}\n", asked.display());
            install_script(&bin, &script)
        };
        let times = || std::fs::read_to_string(&asked).map(|s| s.lines().count());
        let name = bin.display().to_string();
        let wait_is_over = |took: Duration| -> TestResult {
            let mut cache = device_cache().lock().map_err(|e| e.to_string())?;
            let probe = cache.get_mut(&name).ok_or("not cached")?;
            probe.at = Instant::now().checked_sub(RETRY_AFTER).ok_or("uptime")?;
            probe.took = took;
            Ok(())
        };
        const LISTS_ONE: &str = "echo '  CUDA0: RTX (8000 MiB, 7000 MiB free)'";

        // With and without `-lv`, then not again.
        install("exit 1")?;
        assert!(probe_devices(&name).is_empty() && refresh_devices(&name).is_empty());
        assert_eq!((times()?, known_devices(&name)), (2, None));
        // A slow probe waits longer.
        wait_is_over(PROBE_TIMEOUT)?;
        assert!(probe_devices(&name).is_empty());
        assert_eq!(times()?, 2);
        wait_is_over(Duration::ZERO)?;
        assert!(probe_devices(&name).is_empty());
        assert_eq!(times()?, 4);

        // A replaced program is asked at once, also after it listed nothing.
        install("true")?;
        assert!(refresh_devices(&name).is_empty() && refresh_devices(&name).is_empty());
        assert_eq!((times()?, known_devices(&name)), (5, Some(Vec::new())));
        install(LISTS_ONE)?;
        assert_eq!(known_devices(&name), None);
        assert_eq!(probe_devices(&name).len(), 1);
        assert_eq!(probe_devices(&name).len(), 1);
        assert_eq!(times()?, 6);
        Ok(())
    }
}
