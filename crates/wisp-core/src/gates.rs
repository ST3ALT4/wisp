//! Daemon-wide permits: one request at a time per piece of local hardware.
//!
//! A model waits only for the hardware it runs on (the main cores, the side core, each GPU), so
//! models placed on different hardware answer at the same time and models that share some take
//! turns. Where a model runs is policy (`device`, `gpu_layers`, `placement` in Lua); what counts
//! here is where its server really loaded, which can differ after a failed GPU start.

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use tokio::sync::Notify;

use crate::config::{BackendConfig, WispConfig};
use crate::error::CoreError;
use crate::inference::llamacpp::{GpuDevice, known_devices, plan_devices, probe_devices, runs_on};

/// How many requests may overtake one that waits for more than one piece of hardware.
const MAX_OVERTAKEN: u32 = 4;

/// One piece of local hardware.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum Hardware {
    MainCores,
    SideCores,
    Gpu(String),
    /// A server on another machine, by its URL: it uses nothing here, and main's requests to it
    /// still take turns.
    Remote(String),
}

#[derive(Debug)]
struct Waiter {
    ticket: u64,
    first: bool,
    needs: BTreeSet<Hardware>,
    overtaken: u32,
}

#[derive(Debug, Default)]
struct Queue {
    busy: BTreeSet<Hardware>,
    /// In order of arrival.
    waiting: Vec<Waiter>,
    next_ticket: u64,
}

impl Queue {
    /// Whether the request `ticket` (`first` = main's) that needs `needs` can run now.
    fn may_run(&self, ticket: u64, first: bool, needs: &BTreeSet<Hardware>) -> bool {
        self.busy.is_disjoint(needs)
            && !self.waiting.iter().any(|w| {
                let ahead = (!w.first, w.ticket) < (!first, ticket);
                // One ahead that still waits for other hardware does not hold this back, or the
                // cores would idle while a split model waits for its GPU. It keeps its turn when
                // it is main or has been overtaken often enough.
                let holds =
                    w.first || w.overtaken >= MAX_OVERTAKEN || self.busy.is_disjoint(&w.needs);
                ahead && holds && !w.needs.is_disjoint(needs)
            })
    }

    fn take(&mut self, ticket: u64, needs: &BTreeSet<Hardware>) {
        self.waiting.retain(|w| w.ticket != ticket);
        for w in &mut self.waiting {
            if w.ticket < ticket && !w.needs.is_disjoint(needs) {
                w.overtaken += 1;
            }
        }
        self.busy.extend(needs.iter().cloned());
    }
}

#[derive(Debug, Default)]
struct Shared {
    queue: Mutex<Queue>,
    changed: Notify,
}

impl Shared {
    fn queue(&self) -> MutexGuard<'_, Queue> {
        self.queue.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// The hardware one model server needs for a request, looked up when the request is made: the
/// server may start, or start again somewhere else, after this was created.
#[derive(Debug, Clone)]
pub struct Gate {
    shared: Arc<Shared>,
    /// `None` = a server on this machine that wisp does not run, taken to use the main cores.
    endpoint: Option<Arc<BackendConfig>>,
    first: bool,
}

/// Exclusive use of a [`Gate`]'s hardware, given back when dropped.
#[derive(Debug)]
pub struct GatePermit {
    shared: Arc<Shared>,
    held: BTreeSet<Hardware>,
}

impl Drop for GatePermit {
    fn drop(&mut self) {
        let mut queue = self.shared.queue();
        queue.busy.retain(|h| !self.held.contains(h));
        drop(queue);
        self.shared.changed.notify_waiters();
    }
}

/// Leaves the queue when its request is cancelled.
struct Place<'a> {
    shared: &'a Shared,
    ticket: u64,
}

impl Drop for Place<'_> {
    fn drop(&mut self) {
        let mut queue = self.shared.queue();
        let before = queue.waiting.len();
        queue.waiting.retain(|w| w.ticket != self.ticket);
        let left = queue.waiting.len() != before;
        drop(queue);
        if left {
            self.shared.changed.notify_waiters();
        }
    }
}

impl Gate {
    /// Wait until all of the hardware is free, then take all of it at once. Main's requests go
    /// next, before others that wait; a request that already runs is not interrupted.
    pub async fn acquire(&self) -> GatePermit {
        let place = {
            let needs = self.hardware();
            let mut queue = self.shared.queue();
            let ticket = queue.next_ticket;
            queue.next_ticket += 1;
            queue.waiting.push(Waiter {
                ticket,
                first: self.first,
                needs,
                overtaken: 0,
            });
            Place {
                shared: &self.shared,
                ticket,
            }
        };
        loop {
            // Registered before looking, so a release in between is not missed.
            let mut changed = std::pin::pin!(self.shared.changed.notified());
            changed.as_mut().enable();
            let needs = self.hardware();
            {
                let mut queue = self.shared.queue();
                if queue.may_run(place.ticket, self.first, &needs) {
                    queue.take(place.ticket, &needs);
                    return GatePermit {
                        shared: Arc::clone(&self.shared),
                        held: needs,
                    };
                }
                if let Some(w) = queue.waiting.iter_mut().find(|w| w.ticket == place.ticket) {
                    w.needs = needs;
                }
            }
            changed.await;
        }
    }

    /// Take the hardware if all of it is free right now and nobody waits for it.
    #[must_use]
    pub fn try_acquire(&self) -> Option<GatePermit> {
        let needs = self.hardware();
        let mut queue = self.shared.queue();
        let ticket = queue.next_ticket;
        queue.may_run(ticket, self.first, &needs).then(|| {
            queue.next_ticket += 1;
            queue.take(ticket, &needs);
            GatePermit {
                shared: Arc::clone(&self.shared),
                held: needs,
            }
        })
    }

    /// The same hardware for work that is not main's own, and so waits its turn.
    #[must_use]
    pub fn in_line(&self) -> Self {
        Self {
            first: false,
            ..self.clone()
        }
    }

    /// Whether both gates need some of the same hardware.
    #[must_use]
    pub fn shares_hardware(&self, other: &Self) -> bool {
        !self.hardware().is_disjoint(&other.hardware())
    }

    fn hardware(&self) -> BTreeSet<Hardware> {
        let Some(ep) = self.endpoint.as_deref() else {
            return BTreeSet::from([Hardware::MainCores]);
        };
        if ep.is_remote() {
            return BTreeSet::from([Hardware::Remote(ep.effective_url())]);
        }
        let cores = if ep.llama.side {
            Hardware::SideCores
        } else {
            Hardware::MainCores
        };
        // A custom command places its model itself; wisp only knows it is local.
        if ep.exec.cmd.is_some() {
            return BTreeSet::from([cores]);
        }
        let Some(used) = runs_on(&ep.effective_url())
            .map(|r| r.hardware)
            .or_else(|| self.expected(ep))
        else {
            return BTreeSet::from([cores]);
        };
        let gpus = used.devices.into_iter().map(Hardware::Gpu);
        gpus.chain(used.cpu.then_some(cores)).collect()
    }

    /// Where a server that this wisp did not start most likely runs. Its own memory is already
    /// taken, so the GPUs count as empty.
    fn expected(&self, ep: &BackendConfig) -> Option<crate::inference::llamacpp::ComputeUse> {
        let devices: Vec<GpuDevice> = known_devices(&ep.llama.bin)?
            .into_iter()
            .map(|d| GpuDevice {
                free_mib: d.total_mib,
                ..d
            })
            .collect();
        let plan = plan_devices(&ep.llama, &devices, self.first, &[]).ok()?;
        Some(plan.hardware(&ep.llama, &devices))
    }
}

/// The permits of this machine's hardware. Clones share them.
#[derive(Debug, Clone, Default)]
pub struct InferenceGates(Arc<Shared>);

impl InferenceGates {
    /// Hardware the model at `ep` needs; `None` when wisp does not run its server (another
    /// machine or an API uses no local hardware wisp knows of).
    ///
    /// Until its server runs, GPUs count once [`probe_model_devices`] has asked `llama-server`
    /// for them.
    #[must_use]
    pub fn for_endpoint(&self, ep: &BackendConfig) -> Option<Gate> {
        ep.is_wisp_managed().then(|| Gate {
            shared: Arc::clone(&self.0),
            endpoint: Some(Arc::new(ep.clone())),
            first: false,
        })
    }

    /// Hardware of main's server, for main's own requests (others on it use [`Gate::in_line`]).
    /// A server on this machine that wisp does not run counts as the main cores.
    #[must_use]
    pub fn for_main(&self, config: &WispConfig) -> Gate {
        Gate {
            shared: Arc::clone(&self.0),
            endpoint: (config.backend.is_wisp_managed() || config.backend.is_remote())
                .then(|| Arc::new(config.backend.clone())),
            first: true,
        }
    }
}

/// Ask each `llama-server` the config's models use for its GPUs, once per binary, so that
/// [`InferenceGates`] knows them before the servers run.
///
/// # Errors
/// Returns [`CoreError::Internal`] if the probe task fails; a failing binary means "no GPUs".
pub async fn probe_model_devices(config: &WispConfig) -> Result<(), CoreError> {
    let assistant = config.assistant.iter().map(|a| &a.backend);
    let roles = config
        .roles
        .custom
        .values()
        .filter_map(|r| r.backend.as_ref());
    let bins: BTreeSet<String> = std::iter::once(&config.backend)
        .chain(assistant)
        .chain(roles)
        .filter(|ep| ep.is_wisp_managed() && ep.exec.cmd.is_none())
        .map(|ep| ep.llama.bin.clone())
        .filter(|bin| known_devices(bin).is_none())
        .collect();
    if bins.is_empty() {
        return Ok(());
    }
    tokio::task::spawn_blocking(move || {
        for bin in bins {
            // Only fills the cache that the gates read.
            let _ = probe_devices(&bin);
        }
    })
    .await
    .map_err(|e| CoreError::Internal(format!("GPU device probe failed: {e}")))
}

#[cfg(test)]
mod tests {
    use std::error::Error;
    use std::os::unix::fs::PermissionsExt;
    use std::time::Duration;

    use super::*;

    /// A `llama-server` that lists an integrated and a dedicated GPU.
    fn fake_server(dir: &std::path::Path) -> Result<String, Box<dyn Error>> {
        let bin = dir.join("llama-server");
        std::fs::write(
            &bin,
            "#!/bin/sh\n\
             echo 'ggml_vulkan: 0 = Shared | uma: 1 | int dot: 1 |'\n\
             echo '  Vulkan0: Shared (8000 MiB, 8000 MiB free)'\n\
             echo '  Vulkan1: Dedicated (8000 MiB, 8000 MiB free)'\n",
        )?;
        std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755))?;
        Ok(bin.display().to_string())
    }

    #[tokio::test]
    async fn models_on_different_hardware_do_not_wait_for_each_other() -> Result<(), Box<dyn Error>>
    {
        let dir = tempfile::TempDir::new()?;
        let bin = fake_server(dir.path())?;
        let model = |gpu: &str, layers: Option<u32>, side: bool| {
            let mut ep = BackendConfig::primary_default();
            ep.url = None;
            ep.llama.bin = bin.clone();
            ep.llama.model = Some("/m/a.gguf".to_string());
            ep.llama.device = Some(gpu.to_string());
            ep.llama.gpu_layers = layers;
            ep.llama.side = side;
            ep
        };
        let mut cfg = WispConfig::baseline();
        cfg.backend = model("auto", None, false);
        let gates = InferenceGates::default();
        let cpu = model("cpu", None, false);

        // Before the probe nothing is known about GPUs: everything shares the main cores.
        let cpu_gate = gates.for_endpoint(&cpu).ok_or("cpu")?;
        assert!(gates.for_main(&cfg).shares_hardware(&cpu_gate));

        probe_model_devices(&cfg).await?;
        let main = gates.for_main(&cfg);
        let on = |ep: &BackendConfig| gates.for_endpoint(ep).ok_or("managed");
        assert!(!main.shares_hardware(&cpu_gate));
        assert!(!main.shares_hardware(&on(&model("Vulkan0", None, false))?));
        assert!(main.shares_hardware(&on(&model("Vulkan1", None, false))?));
        assert!(!cpu_gate.shares_hardware(&on(&model("cpu", None, true))?));
        // Split between a GPU and the CPU: it needs both.
        let split = on(&model("Vulkan1", Some(4), false))?;
        assert!(split.shares_hardware(&main) && split.shares_hardware(&cpu_gate));

        let busy = main.acquire().await;
        let _cpu = cpu_gate.try_acquire().ok_or("the CPU is free")?;
        assert!(split.try_acquire().is_none());
        let wait = Duration::from_millis(50);
        assert!(tokio::time::timeout(wait, main.acquire()).await.is_err());
        drop(busy);
        assert!(main.try_acquire().is_some());

        // A server wisp does not run needs no permit, except as main.
        let mut remote = BackendConfig::primary_default();
        remote.url = Some("http://192.0.2.1:8080".to_string());
        remote.llama.model = None;
        assert!(gates.for_endpoint(&remote).is_none());
        cfg.backend = remote;
        let main = gates.for_main(&cfg);
        assert!(!main.shares_hardware(&cpu_gate));
        // Main's own requests to it still take turns.
        assert!(main.shares_hardware(&main.in_line()));
        // One the user started on this machine uses its cores.
        cfg.backend.url = Some("http://127.0.0.1:8080".to_string());
        assert!(gates.for_main(&cfg).shares_hardware(&cpu_gate));
        Ok(())
    }

    fn gate(gates: &InferenceGates, first: bool, ep: &BackendConfig) -> Gate {
        Gate {
            shared: Arc::clone(&gates.0),
            endpoint: Some(Arc::new(ep.clone())),
            first,
        }
    }

    #[tokio::test]
    async fn main_goes_next_and_a_split_model_keeps_nothing_idle() -> Result<(), Box<dyn Error>> {
        let dir = tempfile::TempDir::new()?;
        let bin = fake_server(dir.path())?;
        let _ = probe_devices(&bin);
        let model = |device: &str, layers| {
            let mut ep = BackendConfig::primary_default();
            ep.url = None;
            ep.llama.bin = bin.clone();
            ep.llama.model = Some("/m/a.gguf".to_string());
            ep.llama.device = Some(device.to_string());
            ep.llama.gpu_layers = layers;
            ep
        };
        let gates = InferenceGates::default();
        let gpu = gate(&gates, false, &model("Vulkan1", None));
        let cpu = gate(&gates, false, &model("cpu", None));
        let split = gate(&gates, false, &model("Vulkan1", Some(4)));
        let main = gate(&gates, true, &model("cpu", None));
        async fn blocked(f: impl Future<Output = GatePermit>) -> bool {
            tokio::time::timeout(Duration::from_millis(30), f)
                .await
                .is_err()
        }

        // The split model waits for the GPU without taking the CPU, but not forever.
        let on_gpu = gpu.acquire().await;
        let mut waiting = std::pin::pin!(split.acquire());
        assert!(blocked(waiting.as_mut()).await);
        for _ in 0..MAX_OVERTAKEN {
            assert!(cpu.try_acquire().is_some());
        }
        assert!(cpu.try_acquire().is_none(), "the split model's turn");
        drop(on_gpu);
        let on_both = waiting.await;

        // Main came last and goes first.
        let mut other = std::pin::pin!(cpu.acquire());
        assert!(blocked(other.as_mut()).await);
        let mut mains = std::pin::pin!(main.acquire());
        assert!(blocked(mains.as_mut()).await);
        drop(on_both);
        assert!(blocked(other.as_mut()).await);
        drop(mains.await);
        drop(other.await);

        // A cancelled request leaves the queue.
        let busy = gpu.acquire().await;
        assert!(!blocked(main.in_line().acquire()).await);
        assert!(blocked(gpu.acquire()).await);
        drop(busy);
        assert!(gpu.try_acquire().is_some());
        Ok(())
    }
}
