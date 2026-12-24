//! What wisp gives up when memory runs short. The Lua hook `on_memory_pressure` decides (by
//! default the one in `plugin/performance.lua`); the plan here is for when there is none.

use serde_json::Value;

use wisp_proto::MemorySnapshot;

use crate::sysprobe::PressureLevel;

/// Steps to take in one memory-pressure episode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct PressurePlan {
    /// Shrink the run's context budget to this many tokens.
    pub(crate) max_ctx: Option<u32>,
    /// Fold older history now (main reads the shortened history again).
    pub(crate) compact: bool,
    /// Stop on-demand model servers nobody is using.
    pub(crate) unload_idle: bool,
    /// Drop main's KV cache (main reads the whole prompt again).
    pub(crate) erase_slot: bool,
}

impl PressurePlan {
    /// The default plan for `level`; `ctx` is the context window of the run.
    pub(crate) fn for_level(level: PressureLevel, ctx: u32) -> Self {
        let low = level >= PressureLevel::Low;
        Self {
            max_ctx: low.then(|| (ctx / 2).max(2048)),
            compact: low,
            unload_idle: level >= PressureLevel::Stall,
            erase_slot: level == PressureLevel::Critical,
        }
    }

    /// What the hook receives: the state of memory and this plan. `run` is the session and its
    /// context window; without it the daemon asks between runs, where only `unload_idle` and `erase_slot` apply.
    pub(crate) fn payload(
        &self,
        level: PressureLevel,
        mem: &MemorySnapshot,
        floor_mib: u64,
        run: Option<(&str, u32)>,
    ) -> Value {
        serde_json::json!({
            "session_id": run.map(|(id, _)| id),
            "ctx": run.map(|(_, ctx)| ctx),
            "level": match level {
                PressureLevel::None => "none",
                PressureLevel::Stall => "stall",
                PressureLevel::Low => "low",
                PressureLevel::Critical => "critical",
            },
            "available_ram_mib": mem.available_mib,
            "swap_used_mib": mem.swap_used_mib,
            "keep_free_ram_mib": floor_mib,
            "max_ctx": self.max_ctx,
            "compact": self.compact,
            "unload_idle": self.unload_idle,
            "erase_slot": self.erase_slot,
        })
    }

    /// Take over the fields the hook returned; the plan stays unchanged when one is invalid.
    pub(crate) fn apply(&mut self, answer: &Value) -> Result<(), String> {
        let mut next = *self;
        match answer.get("max_ctx") {
            None | Some(Value::Null) => {}
            Some(Value::Bool(false)) => next.max_ctx = None,
            Some(v) => {
                let n = v.as_u64().and_then(|n| u32::try_from(n).ok());
                next.max_ctx = Some(
                    n.filter(|n| *n >= 1024)
                        .ok_or("max_ctx: expected at least 1024, or false")?,
                );
            }
        }
        for (name, field) in [
            ("compact", &mut next.compact),
            ("unload_idle", &mut next.unload_idle),
            ("erase_slot", &mut next.erase_slot),
        ] {
            match answer.get(name) {
                None | Some(Value::Null) => {}
                Some(Value::Bool(on)) => *field = *on,
                Some(_) => return Err(format!("{name}: expected true or false")),
            }
        }
        *self = next;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lua_changes_only_the_fields_it_names() -> Result<(), String> {
        let mut plan = PressurePlan::for_level(PressureLevel::Critical, 16384);
        assert_eq!(plan.max_ctx, Some(8192));
        assert!(plan.compact && plan.unload_idle && plan.erase_slot);

        plan.apply(&serde_json::json!({ "erase_slot": false, "max_ctx": false }))?;
        assert_eq!(plan.max_ctx, None);
        assert!(plan.compact && plan.unload_idle && !plan.erase_slot);

        let before = plan;
        assert!(
            plan.apply(&serde_json::json!({ "compact": false, "erase_slot": "no" }))
                .is_err()
        );
        assert!(plan.apply(&serde_json::json!({ "max_ctx": 10 })).is_err());
        assert_eq!(plan, before, "an invalid answer changes nothing");
        Ok(())
    }

    #[test]
    fn a_stall_only_unloads_idle_models() {
        let plan = PressurePlan::for_level(PressureLevel::Stall, 16384);
        assert_eq!(
            plan,
            PressurePlan {
                unload_idle: true,
                ..PressurePlan::default()
            }
        );
    }
}
