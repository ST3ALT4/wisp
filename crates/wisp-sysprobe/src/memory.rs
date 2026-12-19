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

/// Parse the `some avg10=` percentage from `/proc/pressure/memory` content.
#[must_use]
pub fn parse_psi_some_avg10(raw: &str) -> Option<f32> {
    let line = raw.lines().find(|l| l.starts_with("some "))?;
    let val = line
        .split_whitespace()
        .find_map(|tok| tok.strip_prefix("avg10="))?;
    val.parse::<f32>().ok()
}

/// Read the kernel memory-stall share (`some avg10`, percent of time tasks waited on memory).
///
/// `None` off Linux or when PSI is unavailable (`CONFIG_PSI` off, `psi=0`).
#[must_use]
pub fn probe_memory_psi() -> Option<f32> {
    #[cfg(target_os = "linux")]
    {
        let raw = fs::read_to_string("/proc/pressure/memory").ok()?;
        parse_psi_some_avg10(&raw)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Parse the soft "Max locked memory" limit (bytes) from `/proc/<pid>/limits` content.
///
/// `None` when the limit is `unlimited` or the line is missing.
#[must_use]
pub fn parse_memlock_soft_bytes(raw: &str) -> Option<u64> {
    let rest = raw
        .lines()
        .find_map(|l| l.strip_prefix("Max locked memory"))?;
    rest.split_whitespace().next()?.parse::<u64>().ok()
}

/// The soft `RLIMIT_MEMLOCK` of this process, inherited by servers it starts.
///
/// `None` when unlimited, unknown, or off Linux.
#[must_use]
pub fn probe_memlock_soft_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let raw = fs::read_to_string("/proc/self/limits").ok()?;
        parse_memlock_soft_bytes(&raw)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// How urgently the host needs memory back. Ordered: `None < Stall < Low < Critical`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum PressureLevel {
    /// No action needed.
    #[default]
    None,
    /// Tasks are measurably waiting on memory (PSI), or swap is large while headroom is thin.
    Stall,
    /// Available RAM is below the configured floor.
    Low,
    /// Available RAM is far below the floor.
    Critical,
}

/// Thresholds feeding [`classify_pressure`].
#[derive(Debug, Clone, Copy)]
pub struct PressurePolicy {
    /// Available-RAM floor (MiB).
    pub floor_mib: u64,
    /// Swap-in-use ceiling (MiB) used only when PSI is unavailable (`0` = disabled).
    pub swap_ceiling_mib: u64,
    /// PSI `some avg10` percentage that counts as a stall (`0` = PSI disabled).
    pub stall_pct: u8,
}

impl PressurePolicy {
    /// Memory-pressure thresholds for the live guard (step loop and daemon watchdog).
    #[must_use]
    pub fn from_config(config: &wisp_config::WispConfig, total_ram_mib: u64) -> Self {
        Self {
            floor_mib: config.effective_min_avail_ram_mib(total_ram_mib),
            swap_ceiling_mib: config.resources.max_swap_used_mib,
            stall_pct: config.resources.max_mem_stall_pct,
        }
    }
}

/// Classify current memory pressure. Occupied swap alone never raises pressure.
#[must_use]
pub fn classify_pressure(
    mem: &MemorySnapshot,
    psi_some_avg10: Option<f32>,
    policy: &PressurePolicy,
) -> PressureLevel {
    if mem.available_mib == 0 {
        return PressureLevel::None;
    }
    let critical_below = policy.floor_mib.saturating_sub(512).max(1024);
    if mem.available_mib < critical_below {
        return PressureLevel::Critical;
    }
    if mem.available_mib < policy.floor_mib {
        return PressureLevel::Low;
    }
    let stalled = match psi_some_avg10 {
        Some(psi) => policy.stall_pct > 0 && psi >= f32::from(policy.stall_pct),
        None => {
            policy.swap_ceiling_mib > 0
                && mem.swap_used_mib > policy.swap_ceiling_mib
                && mem.available_mib < policy.floor_mib.saturating_mul(2)
        }
    };
    if stalled {
        PressureLevel::Stall
    } else {
        PressureLevel::None
    }
}

/// Lets a caller act once per pressure episode instead of on every poll.
#[derive(Debug, Default, Clone, Copy)]
pub struct PressureLatch {
    acted: PressureLevel,
}

impl PressureLatch {
    /// Returns `Some(level)` when `level` is new or an escalation; re-arms once pressure clears.
    pub fn admit(&mut self, level: PressureLevel) -> Option<PressureLevel> {
        if level == PressureLevel::None {
            self.acted = PressureLevel::None;
            return None;
        }
        if level > self.acted {
            self.acted = level;
            return Some(level);
        }
        None
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn snap(avail: u64, swap: u64) -> MemorySnapshot {
        MemorySnapshot {
            total_mib: 31_000,
            available_mib: avail,
            swap_used_mib: swap,
            ..MemorySnapshot::default()
        }
    }

    fn policy(floor: u64, ceiling: u64, pct: u8) -> PressurePolicy {
        PressurePolicy {
            floor_mib: floor,
            swap_ceiling_mib: ceiling,
            stall_pct: pct,
        }
    }

    #[test]
    fn parses_psi_sample() {
        let raw = "some avg10=12.34 avg60=1.00 avg300=0.50 total=123\nfull avg10=1.00 avg60=0.00 avg300=0.00 total=5\n";
        assert_eq!(parse_psi_some_avg10(raw), Some(12.34));
        assert_eq!(parse_psi_some_avg10("garbage"), None);
        assert_eq!(parse_psi_some_avg10(""), None);
    }

    #[test]
    fn parses_memlock_soft_limit() {
        let head =
            "Limit                     Soft Limit           Hard Limit           Units     \n";
        let limited = format!(
            "{head}Max open files            1024                 524288               files     \nMax locked memory         8388608              8388608              bytes     \n"
        );
        assert_eq!(parse_memlock_soft_bytes(&limited), Some(8_388_608));
        let unlimited = format!(
            "{head}Max locked memory         unlimited            unlimited            bytes     \n"
        );
        assert_eq!(parse_memlock_soft_bytes(&unlimited), None);
        assert_eq!(parse_memlock_soft_bytes(head), None);
    }

    #[test]
    fn occupied_swap_alone_is_not_pressure() {
        let p = policy(1024, 512, 10);
        assert_eq!(
            classify_pressure(&snap(6141, 3177), Some(0.0), &p),
            PressureLevel::None
        );
        assert_eq!(
            classify_pressure(&snap(6141, 3177), None, &p),
            PressureLevel::None
        );
    }

    #[test]
    fn stall_from_psi_or_thin_headroom_fallback() {
        let p = policy(1024, 512, 10);
        assert_eq!(
            classify_pressure(&snap(6141, 15765), Some(25.0), &p),
            PressureLevel::Stall
        );
        assert_eq!(
            classify_pressure(&snap(1500, 3177), None, &p),
            PressureLevel::Stall
        );
    }

    #[test]
    fn ram_levels() {
        assert_eq!(
            classify_pressure(&snap(900, 0), None, &policy(1024, 512, 10)),
            PressureLevel::Critical
        );
        let p = policy(2650, 512, 10);
        assert_eq!(
            classify_pressure(&snap(2400, 0), None, &p),
            PressureLevel::Low
        );
        assert_eq!(
            classify_pressure(&snap(1900, 0), None, &p),
            PressureLevel::Critical
        );
        assert_eq!(
            classify_pressure(&snap(0, 9000), None, &p),
            PressureLevel::None
        );
    }

    #[test]
    fn disabled_signals_never_stall() {
        assert_eq!(
            classify_pressure(&snap(1500, 3177), None, &policy(1024, 0, 10)),
            PressureLevel::None
        );
        assert_eq!(
            classify_pressure(&snap(6141, 0), Some(90.0), &policy(1024, 512, 0)),
            PressureLevel::None
        );
    }

    #[test]
    fn latch_acts_once_per_episode() {
        let mut l = PressureLatch::default();
        assert_eq!(l.admit(PressureLevel::Stall), Some(PressureLevel::Stall));
        assert_eq!(l.admit(PressureLevel::Stall), None);
        assert_eq!(l.admit(PressureLevel::Low), Some(PressureLevel::Low));
        assert_eq!(l.admit(PressureLevel::None), None);
        assert_eq!(l.admit(PressureLevel::Low), Some(PressureLevel::Low));
        assert_eq!(
            l.admit(PressureLevel::Critical),
            Some(PressureLevel::Critical)
        );
        assert_eq!(l.admit(PressureLevel::Low), None);
    }
}
