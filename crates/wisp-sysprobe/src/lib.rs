//! Cross-platform CPU/RAM probing, cached static topology, and `machine_profile` governor.

mod governor;
mod memory;
mod topology;

use wisp_proto::HostCapabilities;

use wisp_config::WispConfig;

pub use governor::{
    DEFAULT_MAX_CTX, assumed_context_notice, bounded_context, compute_adaptive_profile,
    context_ceiling, context_steps, model_ram_budget_mib,
};
pub use memory::{
    PressureLatch, PressureLevel, PressurePolicy, classify_pressure, parse_memlock_soft_bytes,
    parse_proc_meminfo_snapshot, parse_psi_some_avg10, probe_memlock_soft_bytes, probe_memory_psi,
    probe_memory_snapshot,
};
pub use topology::{
    build_pinned_command, build_pinned_command_with_nice, can_pin, current_cpu_affinity_matches,
    parse_cpus_allowed_list, resolve_harness_cpus,
};

use self::memory::fast_load_avg_1m;
use self::topology::{
    count_preferred_cores, efficiency_cpu_ids, partition_cpu_samples, partition_uniform_fallback,
    static_topology,
};

/// Collect minimal raw numeric hardware metrics for Lua `wisp.sys.info()`.
#[must_use]
pub fn collect_lua_sys_info() -> wisp_lua::LuaSysInfo {
    let topo = static_topology();
    let mem = probe_memory_snapshot();
    let preferred_cores = if topo.cpu_samples.is_empty() {
        topo.physical_cores
    } else {
        count_preferred_cores(&topo.cpu_samples)
    };
    wisp_lua::LuaSysInfo {
        physical_cores: topo.physical_cores,
        preferred_cores,
        logical_cpus: topo.logical_cpus,
        total_ram_mib: if mem.total_mib > 0 {
            mem.total_mib
        } else {
            topo.total_ram_mib
        },
        available_ram_mib: mem.available_mib,
        swap_used_mib: mem.swap_used_mib,
        load_avg_1m: fast_load_avg_1m(),
    }
}

/// Probe live host capabilities tuned to the active machine mode and `fast_backend`.
///
/// Static CPU topology and SIMD flags are cached once via `OnceLock`; only `/proc/meminfo`
/// and `/proc/loadavg` are read per call on Linux.
#[must_use]
pub fn probe_host_for_config(config: &WispConfig) -> HostCapabilities {
    let topo = static_topology();
    let mem = probe_memory_snapshot();
    let load_avg_1m = fast_load_avg_1m();

    let preferred_raw = if topo.cpu_samples.is_empty() {
        topo.physical_cores
    } else {
        count_preferred_cores(&topo.cpu_samples)
    };
    let os_reserved = config.effective_reserve_cores(preferred_raw);
    let reserve_side = config.has_side_models();

    let (preferred_inference_cores, mut compute_cpu_ids, side_cpu_ids, harness_cpu_ids, os_cpu_ids) =
        if topo.cpu_samples.is_empty() {
            partition_uniform_fallback(
                topo.logical_cpus,
                topo.physical_cores,
                os_reserved,
                reserve_side,
            )
        } else {
            partition_cpu_samples(&topo.cpu_samples, os_reserved, reserve_side)
        };

    let mut efficiency_cpu_ids = efficiency_cpu_ids(&topo.cpu_samples);
    limit_to_quota(
        topo.max_threads,
        &mut compute_cpu_ids,
        &mut efficiency_cpu_ids,
    );

    HostCapabilities {
        os: topo.os.clone(),
        arch: topo.arch.clone(),
        logical_cpus: topo.logical_cpus,
        physical_cores: topo.physical_cores,
        preferred_inference_cores,
        compute_cpu_ids,
        side_cpu_ids,
        harness_cpu_ids,
        os_cpu_ids,
        efficiency_cpu_ids,
        total_ram_mib: if mem.total_mib > 0 {
            mem.total_mib
        } else {
            topo.total_ram_mib
        },
        available_ram_mib: mem.available_mib,
        load_avg_1m,
        simd_features: topo.simd_features.clone(),
    }
}

/// Keep to the CPU time a container allows: more threads would only be stopped in turns. The
/// efficiency cores join the compute cores for prompts, so both share it.
fn limit_to_quota(quota: Option<usize>, compute: &mut Vec<usize>, efficiency: &mut Vec<usize>) {
    if let Some(max) = quota {
        compute.truncate(max);
        efficiency.truncate(max - compute.len());
    }
}

#[cfg(test)]
mod tests {
    use wisp_proto::{BackendKind, ModelClass, ModelProfile};

    use super::topology::{
        CpuTopologySample, estimate_preferred_cores_from_samples, partition_cpu_samples,
    };
    use super::*;

    fn sample_model(name: &str, params_b: f32, size_mib: u64) -> ModelProfile {
        ModelProfile {
            name: name.to_string(),
            backend: BackendKind::LlamaCpp,
            param_billions: params_b,
            quantization: Some("Q4_K_M".to_string()),
            size_mib,
            max_ctx_trained: Some(32768),
            served_ctx: None,
            ctx_mib_per_1k: None,
            fits_ctx: None,
            class: ModelClass::from_params_billions(params_b),
            supports_tools: true,
        }
    }

    fn host(phys: usize, pref: usize, avail_mib: u64, load: f32) -> HostCapabilities {
        HostCapabilities {
            os: "linux".to_string(),
            arch: "x86_64".to_string(),
            logical_cpus: phys * 2,
            physical_cores: phys,
            preferred_inference_cores: pref,
            compute_cpu_ids: (0..pref).collect(),
            side_cpu_ids: Vec::new(),
            harness_cpu_ids: (pref..(phys * 2)).collect(),
            os_cpu_ids: Vec::new(),
            efficiency_cpu_ids: Vec::new(),
            total_ram_mib: avail_mib + 2048,
            available_ram_mib: avail_mib,
            load_avg_1m: load,
            simd_features: vec!["avx2".to_string()],
        }
    }

    #[test]
    fn constrained_laptop_selects_safe_single_model_and_one_build_job() {
        let h = host(4, 4, 4096, 0.5);
        let models = vec![
            sample_model("tiny:1.5b", 1.5, 986),
            sample_model("big:7b", 7.0, 4800),
        ];
        let cfg = WispConfig::default();
        let profile = compute_adaptive_profile(&h, &models, &cfg, None);

        assert_eq!(profile.selected_model.as_deref(), Some("tiny:1.5b"));
        assert_eq!(profile.max_build_jobs, 1);
        assert_eq!(profile.max_num_ctx, 4096);
        assert_eq!(profile.max_tools_exposed, 4);
    }

    #[test]
    fn workstation_picks_largest_fitting_model_and_many_build_jobs_in_max_mode() {
        let h = host(32, 32, 48000, 1.0);
        let models = vec![
            sample_model("small:3b", 3.0, 2200),
            sample_model("coder:14b", 14.0, 9200),
        ];
        // What `plugin/profiles.lua` registers as `max` on this host.
        let mut cfg = WispConfig {
            mode: Some("max".to_string()),
            ..Default::default()
        };
        cfg.modes.insert(
            "max".to_string(),
            wisp_config::ModeSpec {
                reserve_cores: Some(0),
                keep_free_ram_mib: Some(1024),
                max_ram_pct: Some(80),
                max_threads: Some(16),
                min_ctx: Some(16384),
                prefill_e_cores: Some(true),
                nice_level: Some(0),
                daemon_worker_threads: Some(2),
                ..Default::default()
            },
        );
        let profile = compute_adaptive_profile(&h, &models, &cfg, None);

        assert_eq!(profile.selected_model.as_deref(), Some("coder:14b"));
        assert_eq!(profile.max_build_jobs, 12);
        cfg.modes.entry("max".to_string()).or_default().build_jobs = Some(3);
        let limited = compute_adaptive_profile(&h, &models, &cfg, None);
        assert_eq!(limited.max_build_jobs, 3, "the mode wins over the host");
        let busy = host(32, 32, 48000, 31.0);
        let busy = compute_adaptive_profile(&busy, &models, &cfg, None);
        assert_eq!(busy.max_build_jobs, 1, "an overloaded host gets one job");
        assert_eq!(profile.max_num_ctx, 32768, "not less for a smaller model");
        assert_eq!(profile.max_tools_exposed, 8);

        cfg.tools.max_tools = Some(6);
        let profile = compute_adaptive_profile(&h, &models, &cfg, None);
        assert_eq!(profile.max_tools_exposed, 6, "tools.max_tools wins");
    }

    #[test]
    fn a_cloud_model_is_not_limited_by_this_machine() {
        // A small laptop in a mode that keeps local contexts short.
        let h = host(4, 4, 3000, 0.5);
        let mut cfg = WispConfig {
            mode: Some("eco".to_string()),
            ..Default::default()
        };
        let eco = wisp_config::ModeSpec {
            max_ctx: Some(4096),
            ..Default::default()
        };
        cfg.modes.insert("eco".to_string(), eco);
        let mut m = sample_model("gpt-5", 0.0, 0);
        m.backend = BackendKind::OpenAi;
        m.class = ModelClass::Large;
        m.max_ctx_trained = None;
        let ctx = |m: &ModelProfile, cfg: &WispConfig| {
            let profile = compute_adaptive_profile(&h, std::slice::from_ref(m), cfg, None);
            let said = assumed_context_notice(std::slice::from_ref(m), cfg, "gpt-5").is_some();
            (profile.max_num_ctx, profile.max_tools_exposed, said)
        };
        assert_eq!(ctx(&m, &cfg), (32768, 12, true));
        cfg.models.num_ctx = Some(200_000);
        assert_eq!(ctx(&m, &cfg), (200_000, 12, false));
        cfg.models.num_ctx = None;
        m.served_ctx = Some(400_000);
        assert_eq!(ctx(&m, &cfg), (400_000, 12, false));
    }

    #[test]
    fn a_server_on_another_machine_is_not_sized_by_this_one() {
        let h = host(4, 4, 3000, 0.5);
        for kind in [BackendKind::Ollama, BackendKind::LlamaCpp] {
            let mut cfg = WispConfig::default();
            cfg.backend.kind = kind;
            cfg.backend.url = Some("http://192.0.2.1:11434".to_string());
            let mut small = sample_model("small:3b", 3.0, 2000);
            small.backend = kind;
            small.ctx_mib_per_1k = Some(128.0);
            let mut big = sample_model("big:70b", 70.0, 40_000);
            big.backend = kind;
            big.max_ctx_trained = Some(131_072);
            let run = |models: &[ModelProfile], cfg: &WispConfig| {
                let p = compute_adaptive_profile(&h, models, cfg, None);
                let model = p.selected_model.unwrap_or_default();
                let told = assumed_context_notice(models, cfg, &model).is_none();
                (model, p.max_num_ctx, told)
            };
            let big_with = |ctx, told| ("big:70b".to_string(), ctx, told);
            let both = [small.clone(), big.clone()];
            assert_eq!(run(&both, &cfg), big_with(32768, false));
            cfg.models.num_ctx = Some(65536);
            assert_eq!(run(&both, &cfg), big_with(65536, true));
            cfg.models.num_ctx = None;
            // What it has loaded is known to fit there.
            small.fits_ctx = Some(16384);
            let both = [small, big];
            assert_eq!(run(&both, &cfg), ("small:3b".to_string(), 16384, true));

            // The same server through this machine's own address.
            cfg.backend.remote = Some(false);
            let (model, ctx, _) = run(&both[1..], &cfg);
            assert_eq!((model.as_str(), ctx), ("big:70b", 4096));
        }
    }

    #[test]
    fn a_model_gets_the_context_its_memory_cost_allows() {
        let mut m = sample_model("m:7b", 7.0, 4000);
        m.ctx_mib_per_1k = Some(128.0);
        m.max_ctx_trained = Some(262_144);
        let ctx = |m: &ModelProfile, free: u64| {
            let h = host(8, 8, free, 0.2);
            compute_adaptive_profile(&h, std::slice::from_ref(m), &WispConfig::default(), None)
                .max_num_ctx
        };
        assert_eq!(ctx(&m, 40_000), 32768);
        assert_eq!(ctx(&m, 10_000), 16384);
        assert_eq!(ctx(&m, 6000), 4096);
        // Ollama has it loaded, so its memory is already taken.
        m.fits_ctx = Some(16384);
        assert_eq!(ctx(&m, 6000), 16384);
        // The steps go down evenly and end.
        let steps: Vec<u32> = context_steps(40_000).collect();
        let expected = [40_000, 32768, 24576, 16384, 12288, 8192, 6144, 4096];
        assert_eq!(steps, expected);
    }

    #[test]
    fn context_follows_the_running_server() {
        // A 35B-A3B on a 6-core, 31 GiB box in `max`.
        let mut cfg = WispConfig {
            mode: Some("max".to_string()),
            ..Default::default()
        };
        cfg.modes.insert(
            "max".to_string(),
            wisp_config::ModeSpec {
                max_ram_pct: Some(80),
                min_ctx: Some(16384),
                ..Default::default()
            },
        );
        let mut m = sample_model("qwen3.5-35b-a3b-q4_k_m", 35.0, 20986);
        m.max_ctx_trained = Some(262_144);

        // Before the server runs (launch sizing): plenty of RAM free.
        let launch = compute_adaptive_profile(&host(6, 6, 29_800, 0.2), &[m.clone()], &cfg, None);
        assert_eq!(launch.max_num_ctx, 32768);

        // Once it runs, the weights are resident and little RAM is left; the server's own
        // context still holds.
        m.served_ctx = Some(16384);
        let running = compute_adaptive_profile(&host(6, 6, 6_300, 0.2), &[m.clone()], &cfg, None);
        assert_eq!(running.max_num_ctx, 16384);
        cfg.models.num_ctx = Some(200_000);
        let more = compute_adaptive_profile(&host(6, 6, 6_300, 0.2), &[m.clone()], &cfg, None);
        assert_eq!(
            more.max_num_ctx, 16384,
            "a server cannot use more than it has"
        );
        cfg.models.num_ctx = Some(8192);
        let less = compute_adaptive_profile(&host(6, 6, 6_300, 0.2), &[m], &cfg, None);
        assert_eq!(less.max_num_ctx, 8192);
    }

    #[test]
    fn hybrid_core_scoring_filters_efficiency_cores_and_extra_sockets() {
        let x86_samples = vec![
            (0, 0, Some(1024), Some(4_800_000)),
            (0, 0, Some(1024), Some(4_800_000)),
            (0, 1, Some(1024), Some(4_500_000)),
            (0, 1, Some(1024), Some(4_500_000)),
            (0, 2, Some(1024), Some(3_800_000)),
            (0, 3, Some(1024), Some(3_800_000)),
            (0, 4, Some(1024), Some(2_500_000)),
            (1, 0, Some(1024), Some(4_800_000)),
        ];
        assert_eq!(estimate_preferred_cores_from_samples(&x86_samples), Some(2));
    }

    #[test]
    fn partitions_six_core_smt_for_daily_driver_vs_max() {
        let mut samples = Vec::new();
        for core in 0..6u32 {
            samples.push(CpuTopologySample {
                logical_id: core as usize,
                pkg_id: 0,
                core_id: core,
                score: 4_500_000,
            });
            samples.push(CpuTopologySample {
                logical_id: (core + 6) as usize,
                pkg_id: 0,
                core_id: core,
                score: 4_500_000,
            });
        }

        let (pref, compute, side, harness, os) = partition_cpu_samples(&samples, 1, true);
        assert_eq!(pref, 6);
        assert_eq!(compute, vec![0, 1, 2, 3]);
        assert_eq!(side, vec![4, 10]);
        assert_eq!(os, vec![5, 11]);
        assert_eq!(harness, vec![6, 7, 8, 9]);

        let (_, compute_single, sub_single, harness_single, os_single) =
            partition_cpu_samples(&samples, 1, false);
        assert_eq!(compute_single, vec![0, 1, 2, 3, 4]);
        assert!(sub_single.is_empty());
        assert_eq!(os_single, vec![5, 11]);
        assert_eq!(harness_single, vec![6, 7, 8, 9, 10]);

        let (_, compute_ai, sub_ai, harness_ai, os_ai) = partition_cpu_samples(&samples, 0, true);
        assert_eq!(compute_ai, vec![0, 1, 2, 3, 4]);
        assert_eq!(sub_ai, vec![5, 11]);
        assert!(os_ai.is_empty());
        assert_eq!(harness_ai, vec![6, 7, 8, 9, 10]);
    }

    #[test]
    fn hybrid_tiers_keep_e_cores_and_drop_low_power_cores() {
        // 155H-like: 6 P-cores with SMT (4.8/4.5 GHz), 8 E-cores (3.8), 2 LP-E (2.5).
        let mut samples = Vec::new();
        for core in 0..6u32 {
            let score = if core < 2 { 4_800_000 } else { 4_500_000 };
            for sib in 0..2 {
                samples.push(CpuTopologySample {
                    logical_id: (core * 2 + sib) as usize,
                    pkg_id: 0,
                    core_id: core * 8,
                    score,
                });
            }
        }
        for i in 0..8u32 {
            samples.push(CpuTopologySample {
                logical_id: 12 + i as usize,
                pkg_id: 0,
                core_id: 100 + i,
                score: 3_800_000,
            });
        }
        for i in 0..2u32 {
            samples.push(CpuTopologySample {
                logical_id: 20 + i as usize,
                pkg_id: 0,
                core_id: 200 + i,
                score: 2_500_000,
            });
        }
        let e = super::topology::efficiency_cpu_ids(&samples);
        assert_eq!(e, (12..20).collect::<Vec<_>>());
        let (pref, ..) = partition_cpu_samples(&samples, 0, false);
        assert_eq!(pref, 6);
    }

    #[test]
    fn clusters_reported_as_packages_are_one_chip() {
        // RK3588 on an older kernel: four slow cores in package 0, the fast ones in 1 and 2.
        let sample = |id: usize, pkg_id: u32, score: u64| CpuTopologySample {
            logical_id: id,
            pkg_id,
            core_id: id as u32,
            score,
        };
        let chip = [0, 0, 0, 0, 1, 1, 2, 2].into_iter().enumerate();
        let chip: Vec<_> = chip
            .map(|(id, pkg)| sample(id, pkg, if pkg == 0 { 530 } else { 1024 }))
            .collect();
        let (preferred, compute, _, harness, _) = partition_cpu_samples(&chip, 0, false);
        assert_eq!((preferred, compute), (4, vec![4, 5, 6, 7]));
        assert_eq!(harness, vec![0, 1, 2, 3]);

        // Two real sockets, one a little faster: still the first one only.
        let sockets: Vec<_> = (0..8)
            .map(|id| {
                sample(
                    id,
                    (id / 4) as u32,
                    if id < 4 { 3_600_000 } else { 3_700_000 },
                )
            })
            .collect();
        let (preferred, compute, ..) = partition_cpu_samples(&sockets, 0, false);
        assert_eq!((preferred, compute), (4, vec![0, 1, 2, 3]));
    }

    #[test]
    fn a_cpu_quota_covers_the_efficiency_cores_too() {
        let limited = |quota| {
            let (mut p, mut e) = (vec![0, 2], vec![4, 5, 6, 7]);
            limit_to_quota(quota, &mut p, &mut e);
            (p, e)
        };
        assert_eq!(limited(None), (vec![0, 2], vec![4, 5, 6, 7]));
        assert_eq!(limited(Some(3)), (vec![0, 2], vec![4]));
        assert_eq!(limited(Some(1)), (vec![0], vec![]));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn container_cpu_limits_are_read_from_every_level() -> Result<(), std::io::Error> {
        use super::topology::CpuLimits;
        let dir = tempfile::TempDir::new()?;
        let (own, root) = (dir.path().join("self"), dir.path().join("cgroup"));
        std::fs::create_dir_all(root.join("a/b"))?;
        std::fs::write(&own, "0::/a/b\n")?;
        assert_eq!(CpuLimits::read(&own, &root), CpuLimits::default());
        std::fs::write(root.join("a/b/cpu.max"), "max 100000\n")?;
        std::fs::write(root.join("a/cpu.max"), "250000 100000\n")?;
        std::fs::write(root.join("cpuset.cpus.effective"), "0-3,8\n")?;
        let limits = CpuLimits::read(&own, &root);
        assert_eq!(limits.cpus, Some(vec![0, 1, 2, 3, 8]));
        assert_eq!(limits.threads, Some(3));

        // cgroup v1, seen from inside a container: the path does not exist there.
        for (name, file, text) in [
            ("cpuset", "cpuset.effective_cpus", "4-5"),
            ("cpu,cpuacct", "cpu.cfs_quota_us", "200000"),
            ("cpu,cpuacct", "cpu.cfs_period_us", "100000"),
        ] {
            std::fs::create_dir_all(root.join(name))?;
            std::fs::write(root.join(name).join(file), text)?;
        }
        std::fs::write(&own, "5:cpuset:/docker/x\n4:cpu,cpuacct:/docker/x\n")?;
        let limits = CpuLimits::read(&own, &root);
        assert_eq!((limits.cpus, limits.threads), (Some(vec![4, 5]), Some(2)));
        Ok(())
    }

    #[test]
    fn pinning_is_only_claimed_where_it_works() {
        assert!(!super::can_pin(&[]));
        assert!(!super::can_pin(&[100_000]));
    }

    #[test]
    fn parses_full_proc_meminfo_snapshot_and_cpus_allowed_list() {
        let meminfo = "MemTotal:       32645120 kB\nMemFree:         2048000 kB\nMemAvailable:   11796480 kB\nCached:          8192000 kB\nSwapTotal:       4194304 kB\nSwapFree:        3670016 kB\n";
        let snap = parse_proc_meminfo_snapshot(meminfo);
        assert_eq!(snap.total_mib, 31880);
        assert_eq!(snap.available_mib, 11520);
        assert_eq!(snap.free_mib, 2000);
        assert_eq!(snap.cached_mib, 8000);
        assert_eq!(snap.swap_used_mib, 512);

        let status = "Name:\twispd\nCpus_allowed:\t0fc0\nCpus_allowed_list:\t6-10\n";
        assert_eq!(parse_cpus_allowed_list(status), Some(vec![6, 7, 8, 9, 10]));
    }

    #[test]
    fn custom_mode_spec_overrides_reserves_threads_and_ctx() {
        let mut cfg = WispConfig::from_env();
        cfg.mode = Some("gaming".to_string());
        cfg.modes.insert(
            "gaming".to_string(),
            wisp_config::ModeSpec {
                description: Some("Gaming mode".to_string()),
                reserve_cores: Some(4),
                keep_free_ram_mib: Some(6144),
                max_ram_pct: Some(50),
                max_threads: Some(2),
                max_ctx: Some(2048),
                min_ctx: None,
                prefill_e_cores: None,
                nice_level: Some(15),
                daemon_worker_threads: Some(1),
                build_jobs: Some(1),
            },
        );
        assert_eq!(cfg.active_mode_name(), "gaming");
        assert_eq!(cfg.effective_reserve_cores(8), 4);
        assert_eq!(cfg.effective_keep_free_ram_mib(16384), 6144);
        assert_eq!(cfg.effective_nice_level(), Some(15));
        assert_eq!(cfg.daemon_worker_threads(), 1);

        let host = HostCapabilities {
            os: "linux".to_string(),
            arch: "x86_64".to_string(),
            logical_cpus: 16,
            physical_cores: 8,
            preferred_inference_cores: 8,
            compute_cpu_ids: vec![0, 1, 2, 3],
            side_cpu_ids: Vec::new(),
            harness_cpu_ids: vec![4, 5],
            os_cpu_ids: vec![6, 7],
            efficiency_cpu_ids: Vec::new(),
            total_ram_mib: 16384,
            available_ram_mib: 12288,
            load_avg_1m: 0.4,
            simd_features: vec!["avx2".to_string()],
        };
        let profile = compute_adaptive_profile(&host, &[], &cfg, None);
        assert_eq!(profile.inference_threads, 2);
        assert_eq!(profile.max_num_ctx, 2048);
    }
}
