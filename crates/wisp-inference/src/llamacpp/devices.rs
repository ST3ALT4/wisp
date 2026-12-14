//! GPU devices the installed `llama-server` build can offload to (`--list-devices`), and the
//! choice of device for a speculative draft model.
//!
//! Devices are a property of the `llama-server` build (Vulkan, CUDA, SYCL, Metal, ...), so they
//! are asked from the binary instead of guessed from the host. Nothing here names a vendor: any
//! listed device with memory counts, integrated GPUs included. The probe runs only when a
//! managed model has a draft model that may use a GPU, so CPU-only setups never pay for it.

use std::collections::HashMap;
use std::io::Read;
use std::process::{Command, Stdio};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use wisp_config::LlamaServerConfig;

use crate::InferenceError;

/// How long `llama-server --list-devices` may take (GPU backends initialize first).
const PROBE_TIMEOUT: Duration = Duration::from_secs(15);

/// Headroom on top of the draft GGUF size: KV cache and compute buffers.
const DRAFT_OVERHEAD_MIB: u64 = 256;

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
}

/// Parse `--list-devices` output: lines like `  Vulkan0: Intel(R) UHD Graphics (CML GT2)
/// (15886 MiB, 15000 MiB free)`. Entries without memory (e.g. `BLAS`) are skipped.
#[must_use]
pub fn parse_list_devices(out: &str) -> Vec<GpuDevice> {
    out.lines()
        .filter_map(|line| {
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
            (total_mib > 0).then(|| GpuDevice {
                id: id.to_string(),
                name: name.to_string(),
                total_mib,
                free_mib,
            })
        })
        .collect()
}

/// Devices of the `llama-server` at `bin`, asked once per binary and cached for the process.
/// A failing or missing binary means "no devices" (the draft then stays on the CPU).
#[must_use]
pub fn probe_devices(bin: &str) -> Vec<GpuDevice> {
    static CACHE: OnceLock<Mutex<HashMap<String, Vec<GpuDevice>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock()
        && let Some(hit) = guard.get(bin)
    {
        return hit.clone();
    }
    let devices = match run_list_devices(bin) {
        Ok(out) => parse_list_devices(&out),
        Err(e) => {
            tracing::debug!("`{bin} --list-devices` failed, assuming no GPU: {e}");
            Vec::new()
        }
    };
    if let Ok(mut guard) = cache.lock() {
        guard.insert(bin.to_string(), devices.clone());
    }
    devices
}

fn run_list_devices(bin: &str) -> Result<String, String> {
    let mut child = Command::new(bin)
        .arg("--list-devices")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| e.to_string())?;
    let deadline = Instant::now() + PROBE_TIMEOUT;
    loop {
        match child.try_wait().map_err(|e| e.to_string())? {
            Some(_) => break,
            None if Instant::now() >= deadline => {
                // Best effort: the probe is abandoned either way.
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("timed out after {}s", PROBE_TIMEOUT.as_secs()));
            }
            None => std::thread::sleep(Duration::from_millis(20)),
        }
    }
    let mut out = String::new();
    if let Some(mut stdout) = child.stdout.take() {
        // The listing is a few lines; cap it anyway.
        stdout
            .by_ref()
            .take(64 * 1024)
            .read_to_string(&mut out)
            .map_err(|e| e.to_string())?;
    }
    Ok(out)
}

/// Pick the device for a draft model of `draft_mib` MiB.
///
/// `gpu`: `None`/`"auto"` = the first device with room for it (none fits: CPU), `"off"` = CPU,
/// anything else = that device id, which must be listed.
///
/// # Errors
/// [`InferenceError::Config`] when an explicit device id is not among `devices`.
pub fn choose_draft_device(
    gpu: Option<&str>,
    devices: &[GpuDevice],
    draft_mib: u64,
) -> Result<Option<String>, InferenceError> {
    match gpu.map(str::trim) {
        Some("off") => Ok(None),
        None | Some("" | "auto") => {
            let need = draft_mib + draft_mib / 5 + DRAFT_OVERHEAD_MIB;
            Ok(devices
                .iter()
                .find(|d| d.free_mib >= need)
                .map(|d| d.id.clone()))
        }
        Some(id) => match devices.iter().find(|d| d.id == id) {
            Some(d) => Ok(Some(d.id.clone())),
            None => Err(InferenceError::Config(format!(
                "speculative.gpu = \"{id}\": {}",
                if devices.is_empty() {
                    "this llama-server lists no GPU devices (a CPU-only build?); use \"auto\" or \"off\""
                        .to_string()
                } else {
                    format!(
                        "llama-server lists {}; use \"auto\", \"off\", or one of those",
                        devices
                            .iter()
                            .map(|d| d.id.as_str())
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                }
            ))),
        },
    }
}

/// Whether `cfg` has a draft model that may go to a GPU (and so needs the device probe).
#[must_use]
pub fn needs_device_probe(cfg: &LlamaServerConfig) -> bool {
    cfg.speculative
        .as_ref()
        .is_some_and(|sp| sp.draft.is_some() && sp.gpu.as_deref().map(str::trim) != Some("off"))
}

/// Device for `cfg`'s draft model (`None` = CPU), probing `cfg.bin` when needed.
///
/// # Errors
/// See [`choose_draft_device`].
pub fn draft_device_for(cfg: &LlamaServerConfig) -> Result<Option<String>, InferenceError> {
    if !needs_device_probe(cfg) {
        return Ok(None);
    }
    let Some(sp) = cfg.speculative.as_ref() else {
        return Ok(None);
    };
    let draft_mib = sp
        .draft
        .as_deref()
        .and_then(|p| std::fs::metadata(p).ok())
        .map_or(0, |m| m.len() / (1024 * 1024));
    choose_draft_device(sp.gpu.as_deref(), &probe_devices(&cfg.bin), draft_mib)
}

#[cfg(test)]
mod tests {
    use super::*;

    const BLAS_ONLY: &str = "Available devices:\n  BLAS: BLAS (0 MiB, 0 MiB free)\n";
    const IGPU: &str = "ggml_vulkan: Found 1 Vulkan devices:\nAvailable devices:\n  Vulkan0: Intel(R) UHD Graphics (CML GT2) (15886 MiB, 12000 MiB free)\n";
    const MULTI: &str = "Available devices:\n  CUDA0: NVIDIA GeForce RTX 3060 (12288 MiB, 600 MiB free)\n  Vulkan1: AMD Radeon(TM) Graphics (8192 MiB, 7000 MiB free)\n  BLAS: BLAS (0 MiB, 0 MiB free)\n";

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
            }]
        );

        let multi = parse_list_devices(MULTI);
        let ids: Vec<&str> = multi.iter().map(|d| d.id.as_str()).collect();
        assert_eq!(ids, vec!["CUDA0", "Vulkan1"]);
        assert_eq!(multi[1].free_mib, 7000);
    }

    #[test]
    fn draft_device_choice() -> Result<(), InferenceError> {
        let multi = parse_list_devices(MULTI);
        // Auto: the first device with room (CUDA0 has only 600 MiB free).
        assert_eq!(
            choose_draft_device(None, &multi, 900)?,
            Some("Vulkan1".to_string())
        );
        assert_eq!(
            choose_draft_device(Some("auto"), &multi, 200)?,
            Some("CUDA0".to_string())
        );
        // Too big for any device, or no devices at all: CPU.
        assert_eq!(choose_draft_device(None, &multi, 20_000)?, None);
        assert_eq!(choose_draft_device(None, &[], 100)?, None);
        // Off, an explicit listed id, and an unknown id.
        assert_eq!(choose_draft_device(Some("off"), &multi, 100)?, None);
        assert_eq!(
            choose_draft_device(Some("CUDA0"), &multi, 100)?,
            Some("CUDA0".to_string())
        );
        let err = choose_draft_device(Some("Vulkan9"), &multi, 100)
            .err()
            .map(|e| e.to_string())
            .unwrap_or_default();
        assert!(err.contains("CUDA0, Vulkan1"), "{err}");
        Ok(())
    }

    #[test]
    fn probe_is_skipped_without_a_draft_or_when_off() {
        let mut cfg = LlamaServerConfig::primary_default();
        assert!(!needs_device_probe(&cfg));
        cfg.speculative = Some(wisp_config::SpeculativeConfig {
            kind: Some("ngram-mod".to_string()),
            ..wisp_config::SpeculativeConfig::default()
        });
        assert!(!needs_device_probe(&cfg));
        cfg.speculative = Some(wisp_config::SpeculativeConfig {
            draft: Some("/m/d.gguf".to_string()),
            ..wisp_config::SpeculativeConfig::default()
        });
        assert!(needs_device_probe(&cfg));
        if let Some(sp) = cfg.speculative.as_mut() {
            sp.gpu = Some("off".to_string());
        }
        assert!(!needs_device_probe(&cfg));
    }
}
