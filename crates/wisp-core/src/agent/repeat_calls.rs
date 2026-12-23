//! Notices a model that makes the same tool call over and over and always gets the same result.

use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};

/// Times a call may give the same result before the model is told.
const WARN_AT: u32 = 3;
/// Times after which the run stops. Waiting for something (a build, a server) is a fair reason to
/// repeat a call, so this leaves room.
const STOP_AT: u32 = 8;

/// Counts identical calls with identical results since the last applied edit. The calls need not
/// follow each other: models also alternate between two that fail.
#[derive(Debug)]
pub(super) struct RepeatedCalls {
    enabled: bool,
    seen: HashMap<u64, u32>,
    stopped_by: Option<String>,
}

impl RepeatedCalls {
    pub(super) fn new(enabled: bool) -> Self {
        Self {
            enabled,
            seen: HashMap::new(),
            stopped_by: None,
        }
    }

    /// Files changed, so the same call can now do something else.
    pub(super) fn edited(&mut self) {
        self.seen.clear();
    }

    /// Count a call; tells the model in `output` once it repeats itself.
    pub(super) fn note(&mut self, name: &str, arguments: &str, output: &mut String) {
        if !self.enabled {
            return;
        }
        let mut hasher = DefaultHasher::new();
        (name, arguments, output.as_str()).hash(&mut hasher);
        let times = self.seen.entry(hasher.finish()).or_default();
        *times += 1;
        if *times >= WARN_AT {
            output.push_str(&format!(
                "\n[wisp: this exact call gave this exact result {times} times. Do not repeat it: \
                 try something else, or say what blocks you.]"
            ));
        }
        if *times >= STOP_AT {
            self.stopped_by = Some(name.to_string());
        }
    }

    /// Why the run should stop now, if it should.
    pub(super) fn stop_reason(&self) -> Option<String> {
        self.stopped_by.as_ref().map(|name| {
            format!(
                "stopped: the model made the same `{name}` call {STOP_AT} times and always got the \
                 same result (`agent.stop_repeats = false` turns this check off)"
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_same_call_with_the_same_result_counts() {
        let call = |guard: &mut RepeatedCalls, args: &str, out: &str| {
            let mut output = out.to_string();
            guard.note("read_file", args, &mut output);
            output != out
        };
        // Two failing calls in turn.
        let mut guard = RepeatedCalls::new(true);
        for round in 1..=STOP_AT {
            assert!(guard.stop_reason().is_none());
            assert_eq!(call(&mut guard, "a", "no such file"), round >= WARN_AT);
            assert_eq!(call(&mut guard, "b", "outside"), round >= WARN_AT);
        }
        assert!(guard.stop_reason().is_some());

        // Results that change, or edits in between, are progress.
        let mut guard = RepeatedCalls::new(true);
        for i in 0..50 {
            assert!(!call(&mut guard, "a", &format!("line {i}")));
            assert!(!call(&mut guard, "b", "same"));
            guard.edited();
        }
        let mut off = RepeatedCalls::new(false);
        assert!((0..50).all(|_| !call(&mut off, "a", "same")));
        assert!(guard.stop_reason().is_none() && off.stop_reason().is_none());
    }
}
