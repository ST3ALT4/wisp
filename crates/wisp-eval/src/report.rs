//! Result files, their summary, and the comparison of two of them.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

/// How one attempt ended. Only `Pass` counts as solved.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    /// The hidden check passed.
    Pass,
    /// The agent finished but the hidden check failed.
    Fail,
    /// The agent did not finish in time.
    Timeout,
    /// `wisp` exited with an error.
    Error,
}

impl Outcome {
    /// Name as shown and stored.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "pass",
            Self::Fail => "FAIL",
            Self::Timeout => "TIMEOUT",
            Self::Error => "ERROR",
        }
    }
}

/// One graded attempt at one task.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Attempt {
    /// Task name.
    pub task: String,
    /// Task category.
    pub category: String,
    /// Attempt number, from 1.
    pub run: u32,
    /// How it ended.
    pub outcome: Outcome,
    /// Wall time of the agent.
    pub secs: u64,
    /// Tool calls the model made.
    pub tool_calls: u32,
    /// Tool calls that ended in an error.
    pub tool_errors: u32,
    /// End of the check's output, or the error, when not solved.
    pub detail: String,
}

/// A whole evaluation, as written to disk.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Report {
    /// Name given with `--label`.
    pub label: String,
    /// Unix time of the start.
    pub started_at: u64,
    /// wisp commit, `-dirty` with uncommitted changes.
    pub commit: String,
    /// `wisp --version`.
    pub wisp_version: String,
    /// Main model.
    pub model: String,
    /// Limit per attempt.
    pub timeout_secs: u64,
    /// Step limit given with `--max-steps`.
    #[serde(default)]
    pub max_steps: Option<u32>,
    /// Every attempt, in order.
    pub attempts: Vec<Attempt>,
}

impl Report {
    /// Read a result file.
    pub fn load(path: &Path) -> Result<Self> {
        let text =
            fs::read_to_string(path).with_context(|| format!("cannot read {}", path.display()))?;
        serde_json::from_str(&text).with_context(|| format!("bad result {}", path.display()))
    }

    /// Write the result file.
    pub fn save(&self, path: &Path) -> Result<()> {
        fs::write(path, serde_json::to_string_pretty(self)?)
            .with_context(|| format!("cannot write {}", path.display()))
    }

    fn passed(&self) -> usize {
        self.attempts
            .iter()
            .filter(|a| a.outcome == Outcome::Pass)
            .count()
    }

    /// Passes and attempts, grouped by `key`.
    fn by<'a>(&'a self, key: impl Fn(&'a Attempt) -> &'a str) -> BTreeMap<&'a str, (usize, usize)> {
        let mut groups = BTreeMap::new();
        for a in &self.attempts {
            let g: &mut (usize, usize) = groups.entry(key(a)).or_default();
            g.0 += usize::from(a.outcome == Outcome::Pass);
            g.1 += 1;
        }
        groups
    }

    /// Score overall and per category.
    pub fn summary(&self) -> String {
        let (passed, total) = (self.passed(), self.attempts.len());
        let (low, high) = wilson(passed, total);
        let mut out = format!(
            "\n{} · {} · {}\nsolved {passed}/{total} = {:.0}% (95% interval {:.0}-{:.0}%)\n",
            self.label,
            self.model,
            self.commit,
            pct(passed, total),
            low * 100.0,
            high * 100.0
        );
        for (name, (p, n)) in self.by(|a| &a.category) {
            let _ = writeln!(out, "  {name:<12} {p}/{n}");
        }
        for kind in [Outcome::Timeout, Outcome::Error] {
            let n = self.attempts.iter().filter(|a| a.outcome == kind).count();
            if n > 0 {
                let _ = writeln!(out, "  {n} ended in {}", kind.as_str());
            }
        }
        let mut secs: Vec<u64> = self.attempts.iter().map(|a| a.secs).collect();
        secs.sort_unstable();
        let calls: u32 = self.attempts.iter().map(|a| a.tool_calls).sum();
        let errors: u32 = self.attempts.iter().map(|a| a.tool_errors).sum();
        let _ = writeln!(
            out,
            "median {}s per attempt · {calls} tool calls, {errors} failed",
            secs.get(secs.len() / 2).copied().unwrap_or(0),
        );
        out
    }
}

fn pct(part: usize, total: usize) -> f64 {
    if total == 0 {
        0.0
    } else {
        part as f64 * 100.0 / total as f64
    }
}

/// 95% Wilson interval of a success rate; unlike `p ± 2σ` it holds for few attempts.
fn wilson(passed: usize, total: usize) -> (f64, f64) {
    if total == 0 {
        return (0.0, 1.0);
    }
    let (n, z) = (total as f64, 1.96_f64);
    let p = passed as f64 / n;
    let mid = p + z * z / (2.0 * n);
    let spread = z * (p * (1.0 - p) / n + z * z / (4.0 * n * n)).sqrt();
    let scale = 1.0 + z * z / n;
    (
        ((mid - spread) / scale).max(0.0),
        ((mid + spread) / scale).min(1.0),
    )
}

/// Two-sided sign test: how likely a split at least this uneven is when nothing changed.
fn sign_test(better: usize, worse: usize) -> f64 {
    let n = better + worse;
    let mut term = 0.5_f64.powi(i32::try_from(n).unwrap_or(i32::MAX));
    let mut tail = 0.0;
    for k in 0..=better.min(worse) {
        tail += term;
        term *= (n - k) as f64 / (k + 1) as f64;
    }
    (2.0 * tail).min(1.0)
}

/// Compare the tasks both results ran.
pub fn compare(before: &Report, after: &Report) -> String {
    let (old, new) = (before.by(|a| &a.task), after.by(|a| &a.task));
    let (mut better, mut worse, mut shared) = (Vec::new(), Vec::new(), 0usize);
    let (mut old_sum, mut new_sum) = ((0, 0), (0, 0));
    for (task, &(p0, n0)) in &old {
        let Some(&(p1, n1)) = new.get(task) else {
            continue;
        };
        shared += 1;
        old_sum = (old_sum.0 + p0, old_sum.1 + n0);
        new_sum = (new_sum.0 + p1, new_sum.1 + n1);
        let line = format!("{task}  {p0}/{n0} -> {p1}/{n1}");
        match (p1 * n0).cmp(&(p0 * n1)) {
            std::cmp::Ordering::Greater => better.push(line),
            std::cmp::Ordering::Less => worse.push(line),
            std::cmp::Ordering::Equal => {}
        }
    }
    let mut out = format!(
        "{} -> {}, {shared} shared tasks\nsolved {}/{} = {:.0}%  ->  {}/{} = {:.0}%\n",
        before.label,
        after.label,
        old_sum.0,
        old_sum.1,
        pct(old_sum.0, old_sum.1),
        new_sum.0,
        new_sum.1,
        pct(new_sum.0, new_sum.1),
    );
    if before.model != after.model {
        let _ = writeln!(
            out,
            "note: different models ({}, {})",
            before.model, after.model
        );
    }
    if before.timeout_secs != after.timeout_secs {
        let _ = writeln!(
            out,
            "note: different time limits ({}s, {}s)",
            before.timeout_secs, after.timeout_secs
        );
    }
    if before.max_steps != after.max_steps {
        let show = |n: Option<u32>| n.map_or("from config".to_string(), |n| n.to_string());
        let _ = writeln!(
            out,
            "note: different step limits ({}, {})",
            show(before.max_steps),
            show(after.max_steps)
        );
    }
    for (title, list) in [("better", &better), ("worse", &worse)] {
        for line in list {
            let _ = writeln!(out, "  {title}: {line}");
        }
    }
    let p = sign_test(better.len(), worse.len());
    let _ = writeln!(
        out,
        "{} better, {} worse, p = {p:.2}: {}",
        better.len(),
        worse.len(),
        if p < 0.05 {
            "unlikely to be chance"
        } else {
            "could be chance; add --runs or tasks to tell"
        }
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn report(results: &[(&str, Outcome)]) -> Report {
        Report {
            label: "x".to_string(),
            started_at: 0,
            commit: String::new(),
            wisp_version: String::new(),
            model: "m".to_string(),
            timeout_secs: 1,
            max_steps: None,
            attempts: results
                .iter()
                .map(|(task, outcome)| Attempt {
                    task: (*task).to_string(),
                    category: "c".to_string(),
                    run: 1,
                    outcome: *outcome,
                    secs: 1,
                    tool_calls: 1,
                    tool_errors: 0,
                    detail: String::new(),
                })
                .collect(),
        }
    }

    #[test]
    fn statistics_match_known_values() {
        let (low, high) = wilson(8, 10);
        assert!((low - 0.490).abs() < 0.001 && (high - 0.943).abs() < 0.001);
        assert_eq!(wilson(0, 0), (0.0, 1.0));
        assert!((sign_test(0, 5) - 0.0625).abs() < 1e-9);
        assert!((sign_test(9, 1) - 22.0 / 1024.0).abs() < 1e-9);
        assert!((sign_test(0, 0) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn compare_uses_shared_tasks_and_counts_only_passes() {
        use Outcome::{Error, Fail, Pass, Timeout};
        let before = report(&[("a", Pass), ("b", Fail), ("c", Pass), ("gone", Pass)]);
        let after = report(&[("a", Timeout), ("b", Pass), ("c", Pass), ("new", Error)]);
        let text = compare(&before, &after);
        assert!(text.contains("3 shared tasks"), "{text}");
        assert!(text.contains("solved 2/3 = 67%  ->  2/3 = 67%"), "{text}");
        assert!(text.contains("better: b") && text.contains("worse: a"));
        assert!(text.contains("could be chance"));
    }
}
