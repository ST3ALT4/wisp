//! Cached host CPU topology, hybrid core scoring, SIMD detection, and `taskset`/`nice` pinning.

use std::collections::BTreeMap;
#[cfg(target_os = "linux")]
use std::fs;
#[cfg(target_os = "linux")]
use std::path::Path;
use std::sync::OnceLock;

use sysinfo::{CpuRefreshKind, MemoryRefreshKind, RefreshKind, System};
use wisp_proto::HostCapabilities;

#[cfg(any(target_os = "linux", test))]
use super::memory::parse_proc_meminfo_snapshot;
use crate::config::{WispConfig, format_cpu_list, parse_cpu_list};

#[derive(Debug, Clone)]
pub(super) struct StaticHostTopology {
    pub(super) os: String,
    pub(super) arch: String,
    pub(super) logical_cpus: usize,
    pub(super) physical_cores: usize,
    pub(super) total_ram_mib: u64,
    pub(super) simd_features: Vec<String>,
    pub(super) cpu_samples: Vec<CpuTopologySample>,
}

static STATIC_TOPOLOGY: OnceLock<StaticHostTopology> = OnceLock::new();

#[derive(Debug, Clone)]
pub(super) struct CpuTopologySample {
    pub(super) logical_id: usize,
    pub(super) pkg_id: u32,
    pub(super) core_id: u32,
    pub(super) score: u64,
}

pub(super) fn static_topology() -> &'static StaticHostTopology {
    STATIC_TOPOLOGY.get_or_init(init_static_topology)
}

fn init_static_topology() -> StaticHostTopology {
    let fallback_cpus = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1);

    #[cfg(target_os = "linux")]
    let linux_samples = read_linux_cpu_samples(Path::new("/sys/devices/system/cpu"));
    #[cfg(not(target_os = "linux"))]
    let linux_samples: Option<Vec<CpuTopologySample>> = None;

    #[cfg(target_os = "linux")]
    let proc_mem = fs::read_to_string("/proc/meminfo")
        .ok()
        .map(|raw| parse_proc_meminfo_snapshot(&raw));
    #[cfg(not(target_os = "linux"))]
    let proc_mem: Option<wisp_proto::MemorySnapshot> = None;

    if let (Some(samples), Some(mem)) = (&linux_samples, proc_mem)
        && !samples.is_empty()
        && mem.total_mib > 0
    {
        let mut unique_cores = BTreeMap::new();
        for s in samples {
            unique_cores.insert((s.pkg_id, s.core_id), ());
        }
        return StaticHostTopology {
            os: std::env::consts::OS.to_string(),
            arch: std::env::consts::ARCH.to_string(),
            logical_cpus: samples.len().max(fallback_cpus),
            physical_cores: unique_cores.len().max(1),
            total_ram_mib: mem.total_mib,
            simd_features: detect_simd_features(),
            cpu_samples: samples.clone(),
        };
    }

    let (logical_cpus, total_ram_mib) = match System::new_with_specifics(
        RefreshKind::nothing()
            .with_cpu(CpuRefreshKind::everything())
            .with_memory(MemoryRefreshKind::everything()),
    ) {
        Ok(mut sys) => {
            sys.refresh_memory();
            (
                sys.cpus().len().max(fallback_cpus),
                sys.total_memory() / (1024 * 1024),
            )
        }
        Err(_) => (fallback_cpus, 0),
    };
    let physical_cores = System::physical_core_count().unwrap_or(logical_cpus).max(1);

    StaticHostTopology {
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        logical_cpus,
        physical_cores,
        total_ram_mib,
        simd_features: detect_simd_features(),
        cpu_samples: linux_samples.unwrap_or_default(),
    }
}

/// Check safely whether the current process's Linux CPU affinity matches `expected`.
#[must_use]
pub fn current_cpu_affinity_matches(expected: &[usize]) -> bool {
    #[cfg(target_os = "linux")]
    {
        if expected.is_empty() {
            return true;
        }
        if let Ok(raw) = fs::read_to_string("/proc/self/status")
            && let Some(allowed) = parse_cpus_allowed_list(&raw)
        {
            let mut sorted_expected = expected.to_vec();
            sorted_expected.sort_unstable();
            sorted_expected.dedup();
            return allowed == sorted_expected;
        }
        false
    }
    #[cfg(not(target_os = "linux"))]
    {
        expected.is_empty()
    }
}

/// Parse `Cpus_allowed_list:` from `/proc/self/status`.
#[must_use]
pub fn parse_cpus_allowed_list(status_text: &str) -> Option<Vec<usize>> {
    for line in status_text.lines() {
        if let Some(rest) = line.strip_prefix("Cpus_allowed_list:") {
            return Some(parse_cpu_list(rest));
        }
    }
    None
}

/// Return resolved harness CPU IDs from explicit config override or host probe.
#[must_use]
pub fn resolve_harness_cpus(host: &HostCapabilities, config: &WispConfig) -> Vec<usize> {
    if let Some(ref override_cpus) = config.resources.harness_cpus
        && !override_cpus.is_empty()
    {
        return override_cpus.clone();
    }
    host.harness_cpu_ids.clone()
}

/// Build a pure safe `std::process::Command` pinned via `taskset -c` (and optional `nice -n 10`).
#[must_use]
pub fn build_pinned_command_with_nice(
    program: &std::ffi::OsStr,
    harness_cpus: &[usize],
    nice_level: Option<i8>,
) -> std::process::Command {
    #[cfg(target_os = "linux")]
    {
        let use_taskset = !harness_cpus.is_empty() && binary_in_path("taskset");
        let use_nice = nice_level.is_some() && binary_in_path("nice");

        if use_taskset
            && use_nice
            && let Some(lvl) = nice_level
        {
            let mut cmd = std::process::Command::new("taskset");
            cmd.arg("-c")
                .arg(format_cpu_list(harness_cpus))
                .arg("nice")
                .arg("-n")
                .arg(lvl.to_string())
                .arg(program);
            return cmd;
        }
        if use_taskset {
            let mut cmd = std::process::Command::new("taskset");
            cmd.arg("-c")
                .arg(format_cpu_list(harness_cpus))
                .arg(program);
            return cmd;
        }
        if use_nice && let Some(lvl) = nice_level {
            let mut cmd = std::process::Command::new("nice");
            cmd.arg("-n").arg(lvl.to_string()).arg(program);
            return cmd;
        }
    }
    let _ = (harness_cpus, nice_level);
    std::process::Command::new(program)
}

/// Build a pure safe `std::process::Command` pinned via `taskset -c` when available.
#[must_use]
pub fn build_pinned_command(
    program: &std::ffi::OsStr,
    harness_cpus: &[usize],
) -> std::process::Command {
    build_pinned_command_with_nice(program, harness_cpus, None)
}

#[cfg(target_os = "linux")]
fn binary_in_path(name: &str) -> bool {
    std::env::var_os("PATH")
        .map(|paths| std::env::split_paths(&paths).any(|dir| dir.join(name).is_file()))
        .unwrap_or(false)
}

#[cfg(target_os = "linux")]
fn read_linux_cpu_samples(cpu_root: &Path) -> Option<Vec<CpuTopologySample>> {
    let entries = fs::read_dir(cpu_root).ok()?;
    let mut raw_entries = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        let Some(suffix) = name_str.strip_prefix("cpu") else {
            continue;
        };
        if suffix.is_empty() || !suffix.chars().all(|c| c.is_ascii_digit()) {
            continue;
        }
        let Ok(logical_id) = suffix.parse::<usize>() else {
            continue;
        };
        let path = entry.path();
        if let Some(online) = read_u64_file(&path.join("online"))
            && online == 0
        {
            continue;
        }
        let pkg = read_u64_file(&path.join("topology/physical_package_id")).unwrap_or(0) as u32;
        let core_id =
            read_u64_file(&path.join("topology/core_id")).unwrap_or(logical_id as u64) as u32;
        let capacity = read_u64_file(&path.join("cpu_capacity"));
        let freq = read_u64_file(&path.join("cpufreq/cpuinfo_max_freq"))
            .or_else(|| read_u64_file(&path.join("cpufreq/scaling_max_freq")));
        raw_entries.push((logical_id, pkg, core_id, capacity, freq));
    }
    if raw_entries.is_empty() {
        return None;
    }

    let caps: Vec<u64> = raw_entries.iter().filter_map(|e| e.3).collect();
    let use_capacity = caps.iter().min() != caps.iter().max();
    let samples = raw_entries
        .into_iter()
        .map(|(logical_id, pkg_id, core_id, cap, freq)| {
            let score = if use_capacity {
                cap.or(freq).unwrap_or(100)
            } else {
                freq.or(cap).unwrap_or(100)
            };
            CpuTopologySample {
                logical_id,
                pkg_id,
                core_id,
                score,
            }
        })
        .collect();
    Some(samples)
}

pub(super) fn group_preferred_cores(
    samples: &[CpuTopologySample],
) -> (Vec<Vec<usize>>, Vec<usize>) {
    let target_pkg = samples.iter().map(|s| s.pkg_id).min().unwrap_or(0);
    let mut cores: BTreeMap<u32, (u64, Vec<usize>)> = BTreeMap::new();
    let mut extra_pkg_cpus = Vec::new();

    for s in samples {
        if s.pkg_id != target_pkg {
            extra_pkg_cpus.push(s.logical_id);
            continue;
        }
        cores
            .entry(s.core_id)
            .and_modify(|(best_score, ids)| {
                *best_score = (*best_score).max(s.score);
                ids.push(s.logical_id);
            })
            .or_insert_with(|| (s.score, vec![s.logical_id]));
    }

    for (_, ids) in cores.values_mut() {
        ids.sort_unstable();
        ids.dedup();
    }

    let max_score = cores.values().map(|(sc, _)| *sc).max().unwrap_or(0);
    let threshold = if max_score == 0 {
        0
    } else {
        (max_score * 85) / 100
    };

    let mut preferred_cores = Vec::new();
    let mut secondary_cpus = extra_pkg_cpus;

    for (score, ids) in cores.into_values() {
        if score >= threshold {
            preferred_cores.push(ids);
        } else {
            secondary_cpus.extend(ids);
        }
    }

    (preferred_cores, secondary_cpus)
}

/// Logical CPUs of the mid performance tier: below the preferred (P-core) cutoff but at least
/// 60% of the fastest core. The slowest tier (e.g. Intel LP-E cores) is left out.
pub(super) fn efficiency_cpu_ids(samples: &[CpuTopologySample]) -> Vec<usize> {
    let target_pkg = samples.iter().map(|s| s.pkg_id).min().unwrap_or(0);
    let max_score = samples
        .iter()
        .filter(|s| s.pkg_id == target_pkg)
        .map(|s| s.score)
        .max()
        .unwrap_or(0);
    if max_score == 0 {
        return Vec::new();
    }
    let preferred_cut = (max_score * 85) / 100;
    let low_cut = (max_score * 60) / 100;
    let mut ids: Vec<usize> = samples
        .iter()
        .filter(|s| s.pkg_id == target_pkg && s.score < preferred_cut && s.score >= low_cut)
        .map(|s| s.logical_id)
        .collect();
    ids.sort_unstable();
    ids
}

pub(super) fn count_preferred_cores(samples: &[CpuTopologySample]) -> usize {
    let (preferred, _) = group_preferred_cores(samples);
    preferred.len().max(1)
}

pub(super) fn partition_uniform_fallback(
    logical_cpus: usize,
    physical_cores: usize,
    os_reserved_cores: usize,
    reserve_side: bool,
) -> (usize, Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>) {
    let phys = physical_cores.max(1);
    let logical = logical_cpus.max(phys);
    let mut samples = Vec::with_capacity(logical);
    for id in 0..logical {
        samples.push(CpuTopologySample {
            logical_id: id,
            pkg_id: 0,
            core_id: (id % phys) as u32,
            score: 100,
        });
    }
    partition_cpu_samples(&samples, os_reserved_cores, reserve_side)
}

/// Partition CPUs into `(preferred_count, compute_cpu_ids, side_cpu_ids, harness_cpu_ids, os_cpu_ids)`.
pub(super) fn partition_cpu_samples(
    samples: &[CpuTopologySample],
    os_reserved_cores: usize,
    reserve_side: bool,
) -> (usize, Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>) {
    let (mut preferred_cores, secondary_cpus) = group_preferred_cores(samples);
    let preferred_count = preferred_cores.len().max(1);

    let mut compute_cpu_ids = Vec::new();
    let mut side_cpu_ids = Vec::new();
    let mut harness_cpu_ids = secondary_cpus;
    let mut os_cpu_ids = Vec::new();

    // 1. Reserve dedicated physical core(s) (+ SMT siblings) strictly for OS / Neovim / LSP.
    let actual_os_reserve = os_reserved_cores.min(preferred_cores.len().saturating_sub(1));
    for _ in 0..actual_os_reserve {
        if let Some(core_cpus) = preferred_cores.pop() {
            os_cpu_ids.extend(core_cpus);
        }
    }

    // 2. Carve out 1 physical core + SMT sibling(s) for `placement = "side"` models, only when one is configured.
    if reserve_side
        && preferred_cores.len() >= 3
        && let Some(sub_cpus) = preferred_cores.pop()
    {
        side_cpu_ids.extend(sub_cpus);
    }

    // 3. Remaining preferred physical cores go to Think compute; their SMT siblings run wisp harness.
    for ids in preferred_cores {
        if let Some((&primary, siblings)) = ids.split_first() {
            compute_cpu_ids.push(primary);
            harness_cpu_ids.extend_from_slice(siblings);
        }
    }

    compute_cpu_ids.sort_unstable();
    side_cpu_ids.sort_unstable();
    harness_cpu_ids.sort_unstable();
    harness_cpu_ids.dedup();
    os_cpu_ids.sort_unstable();

    (
        preferred_count,
        compute_cpu_ids,
        side_cpu_ids,
        harness_cpu_ids,
        os_cpu_ids,
    )
}

#[cfg(test)]
pub(super) fn estimate_preferred_cores_from_samples(
    samples: &[(u32, u32, Option<u64>, Option<u64>)],
) -> Option<usize> {
    if samples.is_empty() {
        return None;
    }

    let target_pkg = samples.iter().map(|&(pkg, _, _, _)| pkg).min().unwrap_or(0);
    let pkg_samples: Vec<_> = samples
        .iter()
        .copied()
        .filter(|&(pkg, _, _, _)| pkg == target_pkg)
        .collect();

    let caps: Vec<u64> = pkg_samples.iter().filter_map(|s| s.2).collect();
    let use_capacity = caps.iter().min() != caps.iter().max();

    let converted: Vec<CpuTopologySample> = pkg_samples
        .into_iter()
        .enumerate()
        .map(|(idx, (pkg_id, core_id, cap, freq))| CpuTopologySample {
            logical_id: idx,
            pkg_id,
            core_id,
            score: if use_capacity {
                cap.or(freq).unwrap_or(100)
            } else {
                freq.or(cap).unwrap_or(100)
            },
        })
        .collect();

    Some(count_preferred_cores(&converted))
}

#[cfg(target_os = "linux")]
fn read_u64_file(path: &Path) -> Option<u64> {
    let raw = fs::read_to_string(path).ok()?;
    raw.trim().parse::<u64>().ok()
}

fn detect_simd_features() -> Vec<String> {
    let mut feats = Vec::new();
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            feats.push("avx512f".to_string());
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            feats.push("avx2".to_string());
        }
        if std::arch::is_x86_feature_detected!("fma") {
            feats.push("fma".to_string());
        }
        if std::arch::is_x86_feature_detected!("avxvnni") {
            feats.push("avxvnni".to_string());
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            feats.push("neon".to_string());
        }
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            feats.push("dotprod".to_string());
        }
        if std::arch::is_aarch64_feature_detected!("sve") {
            feats.push("sve".to_string());
        }
    }
    feats
}
