//! Fast `/proc/meminfo` and `/proc/loadavg` memory/load snapshots with cross-platform fallback.

#[cfg(target_os = "linux")]
use std::fs;

use sysinfo::{MemoryRefreshKind, RefreshKind, System};
use wisp_proto::MemorySnapshot;

/// Probe full live memory and swap snapshot rapidly from `/proc/meminfo` on Linux.
#[must_use]
pub fn probe_memory_snapshot() -> MemorySnapshot {
    #[cfg(target_os = "linux")]
    {
        if let Ok(raw) = fs::read_to_string("/proc/meminfo") {
            return parse_proc_meminfo_snapshot(&raw);
        }
    }
    if let Ok(mut sys) = System::new_with_specifics(
        RefreshKind::nothing().with_memory(MemoryRefreshKind::everything()),
    ) {
        sys.refresh_memory();
        let avail = if sys.available_memory() > 0 {
            sys.available_memory()
        } else {
            sys.free_memory()
        };
        return MemorySnapshot {
            total_mib: sys.total_memory() / (1024 * 1024),
            available_mib: avail / (1024 * 1024),
            free_mib: sys.free_memory() / (1024 * 1024),
            cached_mib: 0,
            swap_used_mib: sys.used_swap() / (1024 * 1024),
        };
    }
    MemorySnapshot::default()
}

/// Parse `MemTotal`, `MemAvailable`, `MemFree`, `Cached`, `SwapTotal`, `SwapFree` in one pass.
#[must_use]
pub fn parse_proc_meminfo_snapshot(raw: &str) -> MemorySnapshot {
    let mut snap = MemorySnapshot::default();
    let mut mem_avail_kib = None;
    let mut swap_total_kib = 0u64;
    let mut swap_free_kib = 0u64;

    for line in raw.lines() {
        if let Some(k) = parse_meminfo_kib(line, "MemTotal:") {
            snap.total_mib = k / 1024;
        } else if let Some(k) = parse_meminfo_kib(line, "MemAvailable:") {
            mem_avail_kib = Some(k);
        } else if let Some(k) = parse_meminfo_kib(line, "MemFree:") {
            snap.free_mib = k / 1024;
        } else if let Some(k) = parse_meminfo_kib(line, "Cached:") {
            snap.cached_mib = k / 1024;
        } else if let Some(k) = parse_meminfo_kib(line, "SwapTotal:") {
            swap_total_kib = k;
        } else if let Some(k) = parse_meminfo_kib(line, "SwapFree:") {
            swap_free_kib = k;
        }
    }

    snap.available_mib = mem_avail_kib.map_or(snap.free_mib, |k| k / 1024);
    snap.swap_used_mib = swap_total_kib.saturating_sub(swap_free_kib) / 1024;
    snap
}

fn parse_meminfo_kib(line: &str, prefix: &str) -> Option<u64> {
    let rest = line.strip_prefix(prefix)?;
    rest.split_whitespace().next()?.parse::<u64>().ok()
}

/// Probe live available physical RAM (MiB) rapidly from `/proc/meminfo` on Linux.
#[must_use]
pub fn fast_available_ram_mib() -> u64 {
    probe_memory_snapshot().available_mib
}

pub(super) fn fast_load_avg_1m() -> f32 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(raw) = fs::read_to_string("/proc/loadavg")
            && let Some(first) = raw.split_whitespace().next()
            && let Ok(val) = first.parse::<f32>()
        {
            return val;
        }
    }
    System::load_average().map_or(0.0, |l| l.one as f32)
}
