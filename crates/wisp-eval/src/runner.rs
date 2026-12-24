//! Runs the agent on tasks in throwaway workspaces and grades what it left behind.

use std::collections::VecDeque;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use tempfile::TempDir;
use tokio::process::Command;
use tokio::task::JoinSet;
use wisp_config::ShellPolicy;
use wisp_proto::AgentEvent;
use wisp_tools::{run_bounded_shell, sandbox_available};

use crate::report::{Attempt, Outcome, Report};
use crate::task::{Task, copy_into};

/// Longest time for one hidden check.
const CHECK_TIMEOUT_SECS: u64 = 120;
/// This many attempts in a row that never got an answer mean the setup is broken, not the agent.
const MAX_ERRORS_IN_A_ROW: usize = 3;

/// Settings of one evaluation.
#[derive(Debug, Clone)]
pub struct Options {
    /// Binary under test.
    pub wisp: PathBuf,
    /// The `init.lua` to evaluate with.
    pub user_init: PathBuf,
    /// Attempts per task.
    pub runs: u32,
    /// Limit per attempt.
    pub timeout_secs: u64,
    /// Step limit per attempt (`None` = whatever the config says).
    pub max_steps: Option<u32>,
    /// Name of this evaluation.
    pub label: String,
    /// Result file, rewritten after every attempt.
    pub out: PathBuf,
}

/// Run every task `runs` times. The first Ctrl-C stops and keeps the finished attempts.
pub async fn run_all(tasks: &[Task], opts: &Options) -> Result<Report> {
    if !sandbox_available() {
        bail!(
            "wisp-eval runs model-written code without asking, so it needs a working `bwrap` (bubblewrap)"
        );
    }
    let home = TempDir::new()?;
    private_config(&opts.user_init, &home.path().join("config"))?;
    let logs = opts.out.with_extension("logs");
    fs::create_dir_all(&logs).with_context(|| format!("cannot create {}", logs.display()))?;
    let mut report = Report {
        label: opts.label.clone(),
        started_at: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs()),
        commit: git_commit().await,
        wisp_version: version_of(&opts.wisp).await?,
        model: String::new(),
        timeout_secs: opts.timeout_secs,
        max_steps: opts.max_steps,
        attempts: Vec::new(),
    };
    let total = tasks.len() * opts.runs as usize;
    let mut recent: VecDeque<Outcome> = VecDeque::new();
    let result = async {
        // Whole rounds, so an interrupted evaluation still covers every task evenly.
        for run in 1..=opts.runs {
            for task in tasks {
                let log = logs.join(format!("{}-{run}.jsonl", task.name));
                let done = tokio::select! {
                    res = attempt(task, run, opts, home.path(), &log) => res?,
                    _ = tokio::signal::ctrl_c() => {
                        eprintln!("interrupted: keeping {} attempts", report.attempts.len());
                        return Ok(());
                    }
                };
                let (model, attempt) = done;
                if report.model.is_empty() {
                    report.model = model;
                }
                eprintln!(
                    "[{}/{total}] {:<28} {:<7} {:>4}s  {} tool calls{}",
                    report.attempts.len() + 1,
                    attempt.task,
                    attempt.outcome.as_str(),
                    attempt.secs,
                    attempt.tool_calls,
                    if attempt.outcome == Outcome::Error {
                        format!("  {}", attempt.detail)
                    } else {
                        String::new()
                    }
                );
                recent.push_back(attempt.outcome);
                if recent.len() > MAX_ERRORS_IN_A_ROW {
                    recent.pop_front();
                }
                let detail = attempt.detail.clone();
                report.attempts.push(attempt);
                report.save(&opts.out)?;
                if recent.len() == MAX_ERRORS_IN_A_ROW
                    && recent.iter().all(|o| *o == Outcome::Error)
                {
                    bail!("{MAX_ERRORS_IN_A_ROW} attempts in a row failed to run: {detail}");
                }
            }
        }
        Ok(())
    }
    .await;
    // The first attempt started a private daemon (and maybe a model server): stop it.
    let _ = wisp_command(&opts.wisp, home.path())
        .args(["daemon", "stop"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .await;
    result.map(|()| report)
}

/// Make `to` a config folder like the user's that also approves everything: nobody is there to
/// answer, and the sandbox and the throwaway workspace contain what the agent does.
fn private_config(user_init: &Path, to: &Path) -> Result<()> {
    if !user_init.is_file() {
        bail!("no wisp config at {}", user_init.display());
    }
    fs::create_dir_all(to.join("plugin"))?;
    let init = user_init.canonicalize()?;
    std::os::unix::fs::symlink(&init, to.join("init.lua"))?;
    // Linked, so `require` finds the same modules; only the plugin folder gets a file more.
    let from = user_init
        .parent()
        .unwrap_or(Path::new("."))
        .canonicalize()?;
    for entry in fs::read_dir(&from)? {
        let name = entry?.file_name();
        if name != "plugin" && !to.join(&name).exists() {
            std::os::unix::fs::symlink(from.join(&name), to.join(&name))?;
        }
    }
    if let Ok(plugins) = fs::read_dir(from.join("plugin")) {
        for entry in plugins {
            let name = entry?.file_name();
            std::os::unix::fs::symlink(
                from.join("plugin").join(&name),
                to.join("plugin").join(&name),
            )?;
        }
    }
    fs::write(
        to.join("plugin/wisp_eval_auto_approve.lua"),
        "wisp.setup({ agent = { auto_approve = true } })\n",
    )?;
    Ok(())
}

/// `wisp` with its own daemon and session store, away from the user's.
fn wisp_command(wisp: &Path, home: &Path) -> Command {
    let mut cmd = Command::new(wisp);
    cmd.env("WISP_SOCKET", home.join("wisp.sock"))
        .env("WISP_SESSIONS_DIR", home.join("sessions"))
        .env("WISP_LUA_INIT", home.join("config/init.lua"))
        .env("WISP_IDE_ENABLED", "false")
        .env_remove("WISP_IDE_SOCKET")
        .stdin(Stdio::null())
        .kill_on_drop(true);
    cmd
}

/// Create a git workspace holding the task's files.
async fn workspace(task: &Task) -> Result<TempDir> {
    let ws = TempDir::new()?;
    copy_into(&task.dir.join("repo"), ws.path())?;
    let status = Command::new("sh")
        .arg("-c")
        .arg(
            "git init -q . && git add -A && \
             git -c user.name=eval -c user.email=eval@localhost -c commit.gpgsign=false \
             commit -q -m start",
        )
        .current_dir(ws.path())
        .status()
        .await?;
    if !status.success() {
        bail!("could not create a git workspace for {}", task.name);
    }
    Ok(ws)
}

/// Run the agent once and grade it. Returns the model's name too.
async fn attempt(
    task: &Task,
    run: u32,
    opts: &Options,
    home: &Path,
    log: &Path,
) -> Result<(String, Attempt)> {
    let ws = workspace(task).await?;
    let stderr_path = home.join("stderr.txt");
    let started = Instant::now();
    let mut child = wisp_command(&opts.wisp, home)
        .args(["--json", "run", "--no-stdin"])
        .args(opts.max_steps.map(|n| format!("--max-steps={n}")))
        .arg("--")
        .arg(&task.spec.prompt)
        .current_dir(ws.path())
        .stdout(File::create(log)?)
        .stderr(File::create(&stderr_path)?)
        .spawn()
        .with_context(|| format!("cannot start {}", opts.wisp.display()))?;
    let exit = tokio::time::timeout(Duration::from_secs(opts.timeout_secs), child.wait()).await;
    let status = match exit {
        Ok(status) => Some(status?),
        Err(_) => {
            child.kill().await?;
            None
        }
    };
    let secs = started.elapsed().as_secs();
    let seen = Seen::read(log)?;
    let (outcome, detail) = match status {
        None => (Outcome::Timeout, String::new()),
        Some(status) if !status.success() => {
            let stderr = fs::read_to_string(&stderr_path).unwrap_or_default();
            let last = stderr.lines().rev().find(|l| !l.trim().is_empty());
            (Outcome::Error, last.unwrap_or("no message").to_string())
        }
        Some(_) => match grade(task, ws.path()).await? {
            None => (Outcome::Pass, String::new()),
            Some(output) => (Outcome::Fail, output),
        },
    };
    Ok((
        seen.model,
        Attempt {
            task: task.name.clone(),
            category: task.spec.category.clone(),
            run,
            outcome,
            secs,
            tool_calls: seen.tool_calls,
            tool_errors: seen.tool_errors,
            detail,
        },
    ))
}

/// What the event stream says about an attempt.
#[derive(Debug, Default)]
struct Seen {
    model: String,
    tool_calls: u32,
    tool_errors: u32,
}

impl Seen {
    fn read(log: &Path) -> Result<Self> {
        let mut seen = Self::default();
        for line in fs::read_to_string(log)?.lines() {
            // A killed run can end in the middle of a line.
            match serde_json::from_str::<AgentEvent>(line) {
                Ok(AgentEvent::SessionStarted { model, .. }) => seen.model = model,
                Ok(AgentEvent::ToolCallObserved { .. }) => seen.tool_calls += 1,
                Ok(AgentEvent::ToolResult { summary, .. }) if summary.contains(" failed: ") => {
                    seen.tool_errors += 1;
                }
                _ => {}
            }
        }
        Ok(seen)
    }
}

/// Copy the hidden tests in and run them. `None` means solved, otherwise the check's output.
async fn grade(task: &Task, ws: &Path) -> Result<Option<String>> {
    copy_into(&task.dir.join("check"), ws)?;
    let policy = ShellPolicy::default();
    match run_bounded_shell(
        ws,
        &task.spec.check,
        &[],
        None,
        2,
        CHECK_TIMEOUT_SECS,
        &policy,
    )
    .await
    {
        Ok((0, _)) => Ok(None),
        Ok((_, output)) => Ok(Some(tail(&output, 1500))),
        Err(e) => Ok(Some(e.to_string())),
    }
}

fn tail(text: &str, max: usize) -> String {
    let mut start = text.len().saturating_sub(max);
    while !text.is_char_boundary(start) {
        start += 1;
    }
    text[start..].to_string()
}

/// Tasks validated at the same time; the Rust ones compile.
const VALIDATE_JOBS: usize = 4;

/// Every task must fail untouched and pass with its reference solution.
pub async fn validate(tasks: &[Task]) -> Result<Vec<String>> {
    let mut problems = Vec::new();
    let mut waiting = tasks.iter().cloned();
    let mut running = JoinSet::new();
    loop {
        while running.len() < VALIDATE_JOBS
            && let Some(task) = waiting.next()
        {
            running.spawn(async move { validate_one(&task).await });
        }
        match running.join_next().await {
            Some(done) => problems.extend(done??),
            None => break,
        }
    }
    problems.sort();
    Ok(problems)
}

async fn validate_one(task: &Task) -> Result<Vec<String>> {
    let mut problems = Vec::new();
    let ws = workspace(task).await?;
    if grade(task, ws.path()).await?.is_none() {
        problems.push(format!("{}: the check passes without any work", task.name));
    }
    let ws = workspace(task).await?;
    copy_into(&task.dir.join("solution"), ws.path())?;
    if let Some(output) = grade(task, ws.path()).await? {
        problems.push(format!("{}: the solution fails:\n{output}", task.name));
    }
    Ok(problems)
}

async fn version_of(wisp: &Path) -> Result<String> {
    let out = Command::new(wisp).arg("--version").output().await?;
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// Commit of the wisp checkout, with `-dirty` when it has uncommitted changes.
async fn git_commit() -> String {
    let out = Command::new("git")
        .args(["describe", "--always", "--dirty", "--exclude=*"])
        .output()
        .await;
    out.map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::PermissionsExt;

    use super::*;
    use crate::task::load;

    fn tasks_dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../evals/tasks")
    }

    /// The tools the checks call, and the sandbox they run in.
    fn can_run() -> bool {
        let ok = sandbox_available()
            && ["python3", "cargo"].iter().all(|bin| {
                std::process::Command::new(bin)
                    .arg("--version")
                    .output()
                    .is_ok_and(|o| o.status.success())
            });
        assert!(
            ok || std::env::var_os("WISP_TEST_REQUIRE_SANDBOX").is_none(),
            "this environment must have bwrap, python3 and cargo"
        );
        ok
    }

    #[tokio::test]
    async fn every_task_fails_untouched_and_passes_with_its_solution() -> Result<()> {
        if !can_run() {
            return Ok(());
        }
        let problems = validate(&load(&tasks_dir(), None)?).await?;
        assert!(problems.is_empty(), "{}", problems.join("\n"));
        Ok(())
    }

    /// A stand-in for `wisp`: `body` is what its `run` does in the workspace.
    fn fake_wisp(dir: &Path, body: &str) -> Result<PathBuf> {
        let path = dir.join("wisp");
        let script = format!(
            r#"#!/bin/sh
case "$1" in
  --version) echo "wisp fake"; exit ;;
  daemon) exit ;;
esac
echo '{{"type":"session_started","session_id":"s","role":"main","model":"fake","cwd":"."}}'
{body}
"#
        );
        // Written under another name first: a file still open for writing cannot be executed.
        let draft = dir.join("draft");
        fs::write(&draft, script)?;
        fs::set_permissions(&draft, fs::Permissions::from_mode(0o755))?;
        fs::rename(&draft, &path)?;
        Ok(path)
    }

    async fn outcomes(body: &str, runs: u32, timeout_secs: u64) -> Result<Report> {
        let dir = TempDir::new()?;
        let task = dir.path().join("tasks/hello");
        for sub in ["repo", "solution", "check"] {
            fs::create_dir_all(task.join(sub))?;
        }
        fs::write(task.join("repo/a.txt"), "old\n")?;
        fs::write(task.join("check/expected.txt"), "new\n")?;
        fs::write(
            task.join("task.json"),
            r#"{"category":"t","prompt":"p","check":"cmp a.txt expected.txt"}"#,
        )?;
        // Its own config: the machine running the tests may have none.
        let user_init = dir.path().join("config/init.lua");
        fs::create_dir_all(dir.path().join("config"))?;
        fs::write(&user_init, "")?;
        let opts = Options {
            wisp: fake_wisp(dir.path(), body)?,
            user_init,
            runs,
            timeout_secs,
            max_steps: Some(7),
            label: "t".to_string(),
            out: dir.path().join("out/r.json"),
        };
        let report = run_all(&load(&dir.path().join("tasks"), None)?, &opts).await?;
        assert_eq!(Report::load(&opts.out)?.attempts, report.attempts);
        Ok(report)
    }

    #[tokio::test]
    async fn attempts_are_graded_by_the_hidden_check() -> Result<()> {
        if !can_run() {
            return Ok(());
        }
        let r = outcomes(
            r#"test ! -e expected.txt && case "$*" in *--max-steps=7*) echo new > a.txt ;; esac"#,
            2,
            20,
        )
        .await?;
        assert_eq!(r.model, "fake");
        assert!(
            r.attempts.len() == 2 && r.attempts.iter().all(|a| a.outcome == Outcome::Pass),
            "{r:?}"
        );
        let r = outcomes("echo wrong > a.txt", 1, 20).await?;
        assert_eq!(r.attempts[0].outcome, Outcome::Fail);
        let r = outcomes("exec sleep 30", 1, 1).await?;
        assert_eq!(r.attempts[0].outcome, Outcome::Timeout);
        Ok(())
    }

    #[tokio::test]
    async fn a_broken_setup_stops_the_evaluation() -> Result<()> {
        if !can_run() {
            return Ok(());
        }
        let err = outcomes("echo 'no model server' >&2; exit 1", 9, 20)
            .await
            .err()
            .map(|e| e.to_string())
            .unwrap_or_default();
        assert!(err.contains("no model server"), "{err}");
        Ok(())
    }
}
