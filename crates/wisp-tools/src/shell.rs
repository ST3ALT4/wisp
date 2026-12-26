//! CPU-pinned and nice-throttled shell command execution tool.

use std::path::Path;
use std::process::Stdio;
use std::time::Duration;

use serde::Deserialize;
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::time::timeout;
use wisp_config::ShellPolicy;
use wisp_ide::IdeBridge;

use super::{ToolExecutionOutcome, ToolExecutor};
use crate::ToolError;
use crate::git_guard::{GitGuard, read_only_paths};
use crate::sandbox::{build_command, failure_hint, writable_roots};

/// Remove every secret-looking variable in `names` from `cmd`, except those in `keep`.
pub(crate) fn scrub_secret_env(
    cmd: &mut std::process::Command,
    names: impl Iterator<Item = String>,
    keep: &[String],
) {
    for name in names {
        if looks_secret(&name) && !keep.contains(&name) {
            cmd.env_remove(name);
        }
    }
}

/// A single plain command: no chaining, pipes, substitution or redirection, so an allow
/// pattern like `cargo test*` can't be stretched into `cargo test; rm -rf ~`.
fn is_simple_command(command: &str) -> bool {
    !command.contains([';', '&', '|', '`', '>', '<', '\n', '\r']) && !command.contains("$(")
}

/// Match a command against a pattern where `*` matches any run of characters.
fn command_glob(pattern: &str, command: &str) -> bool {
    let (p, t) = (pattern.trim().as_bytes(), command.as_bytes());
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star: Option<(usize, usize)> = None;
    while ti < t.len() {
        if pi < p.len() && p[pi] == b'*' {
            star = Some((pi + 1, ti));
            pi += 1;
        } else if pi < p.len() && p[pi] == t[ti] {
            pi += 1;
            ti += 1;
        } else if let Some((sp, st)) = star {
            star = Some((sp, st + 1));
            pi = sp;
            ti = st + 1;
        } else {
            return false;
        }
    }
    p[pi..].iter().all(|&c| c == b'*')
}

/// Whether a deny `pattern` matches the whole command or any command chained inside it, so
/// `git push*` also stops `cd app && git push`.
fn denies(pattern: &str, command: &str) -> bool {
    command_glob(pattern, command)
        || command
            .split([';', '&', '|', '`', '(', ')', '\n', '\r'])
            .any(|part| command_glob(pattern, part.trim()))
}

/// Whether an environment variable name looks like it holds a credential.
#[must_use]
pub fn looks_secret(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    // Without a `_` where names also run together, as in `PGPASSWORD`, or stand alone.
    const SUFFIXES: [&str; 12] = [
        "_KEY",
        "APIKEY",
        "TOKEN",
        "PASSWORD",
        "PASSWD",
        "PASSPHRASE",
        "_PASS",
        "_PWD",
        "_PAT",
        "_CREDS",
        "_CREDENTIALS",
        "_AUTH",
    ];
    SUFFIXES.iter().any(|s| upper.ends_with(s))
        || upper.contains("SECRET")
        || upper.contains("API_KEY")
        || upper.contains("ACCESS_KEY")
        || upper.starts_with("AWS_SESSION")
}

/// Upper bound for any shell command timeout (tool calls and `verify.command`).
pub const MAX_COMMAND_TIMEOUT_SECS: u64 = 300;

#[derive(Debug, Deserialize)]
struct RunCommandArgs {
    command: String,
    timeout_secs: Option<u64>,
}

impl ToolExecutor {
    pub(super) async fn exec_command(
        &self,
        args_json: &str,
        ide: Option<&mut (dyn IdeBridge + 'static)>,
    ) -> Result<ToolExecutionOutcome, ToolError> {
        let args: RunCommandArgs = serde_json::from_str(args_json)?;
        let command = args.command.trim();
        let refuse = |why: String| ToolExecutionOutcome {
            output: format!("`{command}` was not run: {why}"),
            truncated: false,
            summary: format!("refused: sh '{command}'"),
            edit_info: None,
        };
        if let Some(rule) = self.deny_commands.iter().find(|p| denies(p, command)) {
            return Ok(refuse(format!(
                "it matches the denied pattern `{rule}`. Do not retry it."
            )));
        }
        let allow_listed = is_simple_command(command)
            && self.allow_commands.iter().any(|p| command_glob(p, command));
        if self.read_only && !allow_listed {
            return Ok(refuse(
                "plan mode is read-only; only commands in tools.allow_commands may run. \
                 Describe the change instead."
                    .to_string(),
            ));
        }
        // Asked even with auto-approve: a denial always counts.
        let policy = if !allow_listed {
            self.hook_decision(
                super::approval::APPROVAL_KIND_SHELL,
                &args.command,
                &args.command,
            )
            .await
        } else {
            None
        };
        if let Some(super::approval::HookDecision::Deny(why)) = policy {
            return Ok(refuse(format!("{why}. Do not retry it.")));
        }
        let policy_allowed = policy == Some(super::approval::HookDecision::Allow);
        if !self.auto_approve && !allow_listed && !policy_allowed {
            let mut answer = None;
            let mut editor_error = None;
            if self.interactive_approval
                && let Some(bridge) = ide
                && bridge.capabilities().approval_prompt
            {
                match bridge
                    .request_approval(
                        "shell",
                        &format!("Allow command `{}`?", args.command),
                        &args.command,
                    )
                    .await
                {
                    Ok(approved) => answer = Some(approved),
                    // Nobody answered, so this is no refusal: ask in the terminal instead.
                    Err(e) => {
                        tracing::warn!(error = %e, "the editor could not ask for approval");
                        editor_error = Some(e);
                    }
                }
            }
            let approved = match (answer, &self.approver, editor_error) {
                (Some(approved), ..) => approved,
                (None, Some(approver), _) => {
                    approver
                        .0
                        .approve(
                            super::approval::APPROVAL_KIND_SHELL,
                            &args.command,
                            &args.command,
                        )
                        .await
                }
                (None, None, Some(e)) => {
                    return Ok(refuse(format!(
                        "it needs the user's approval, and the editor could not ask for it ({e})"
                    )));
                }
                (None, None, None) => {
                    return Err(ToolError::Config(
                        "run_command requires auto_approve=true or IDE approval".to_string(),
                    ));
                }
            };
            if !approved {
                return Ok(ToolExecutionOutcome {
                    output: format!(
                        "the user declined to run `{}`. Do not retry it; ask or take another approach.",
                        args.command
                    ),
                    truncated: false,
                    summary: format!("declined: sh '{}'", args.command),
                    edit_info: None,
                });
            }
        }

        let secs = args
            .timeout_secs
            .unwrap_or(self.command_timeout_secs)
            .clamp(1, MAX_COMMAND_TIMEOUT_SECS);
        let (code, combined) = run_bounded_shell(
            &self.cwd,
            &args.command,
            &self.harness_cpus,
            self.nice_level,
            self.max_build_jobs,
            secs,
            &self.shell,
        )
        .await?;

        Ok(ToolExecutionOutcome {
            output: combined,
            truncated: false,
            summary: format!("sh '{}' -> exit {code}", args.command),
            edit_info: None,
        })
    }
}

/// Kills a command's whole process group when dropped, unless disarmed with `None`.
struct GroupKill(Option<u32>);

impl Drop for GroupKill {
    fn drop(&mut self) {
        let group = self
            .0
            .and_then(|pid| i32::try_from(pid).ok())
            .and_then(rustix::process::Pid::from_raw);
        if let Some(group) = group {
            // It fails when the whole group is gone already, which is what is wanted.
            let _ = rustix::process::kill_process_group(group, rustix::process::Signal::KILL);
        }
    }
}

async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> T + Send + 'static,
) -> Result<T, ToolError> {
    tokio::task::spawn_blocking(work)
        .await
        .map_err(|e| ToolError::Failed(format!("the git check of the sandbox failed: {e}")))
}

/// How long to wait for a killed command to be gone. One stuck in the kernel (a dead network
/// mount) may never go.
const KILL_WAIT: Duration = Duration::from_secs(5);

/// Output kept from each end of a stream; the middle of anything longer is dropped.
const KEEP_OUTPUT_BYTES: usize = 512 * 1024;

/// What a command printed on one stream: the first and last [`KEEP_OUTPUT_BYTES`], so a command
/// that prints without end cannot exhaust memory.
#[derive(Default)]
struct Capture {
    head: Vec<u8>,
    tail: Vec<u8>,
    dropped: usize,
}

impl Capture {
    fn push(&mut self, bytes: &[u8]) {
        let to_head = bytes.len().min(KEEP_OUTPUT_BYTES - self.head.len());
        self.head.extend_from_slice(&bytes[..to_head]);
        self.tail.extend_from_slice(&bytes[to_head..]);
        if self.tail.len() > 2 * KEEP_OUTPUT_BYTES {
            let cut = self.tail.len() - KEEP_OUTPUT_BYTES;
            self.tail.drain(..cut);
            self.dropped += cut;
        }
    }

    fn text(&self) -> String {
        if self.dropped == 0 {
            return String::from_utf8_lossy(&[&self.head[..], &self.tail].concat()).into_owned();
        }
        format!(
            "{}\n[... {} bytes of output dropped ...]\n{}",
            String::from_utf8_lossy(&self.head),
            self.dropped,
            String::from_utf8_lossy(&self.tail)
        )
    }
}

type SharedCapture = std::sync::Mutex<Capture>;

fn captured(from: &SharedCapture) -> String {
    from.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .text()
}

/// Read `pipe` to its end into `into`, which keeps what came so far if this is dropped.
async fn read_capped(
    pipe: Option<impl AsyncRead + Unpin>,
    into: &SharedCapture,
) -> std::io::Result<()> {
    let Some(mut pipe) = pipe else {
        return Ok(());
    };
    let mut buf = vec![0u8; 16 * 1024];
    loop {
        let n = pipe.read(&mut buf).await?;
        if n == 0 {
            return Ok(());
        }
        into.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(&buf[..n]);
    }
}

fn with_stderr(stdout: &str, stderr: &str) -> String {
    if stderr.trim().is_empty() {
        stdout.to_string()
    } else {
        format!("{stdout}\n--- stderr ---\n{stderr}")
    }
}

/// Run a bounded shell command pinned to `harness_cpus` with `nice` and parallel job caps.
pub async fn run_bounded_shell(
    cwd: &Path,
    command: &str,
    harness_cpus: &[usize],
    nice_level: Option<i8>,
    build_jobs: usize,
    timeout_secs: u64,
    policy: &ShellPolicy,
) -> Result<(i32, String), ToolError> {
    let jobs = build_jobs.max(1);
    let read_only = read_only_paths(&cwd.canonicalize()?);
    let (mut std_cmd, sandboxed) = build_command("sh", cwd, harness_cpus, nice_level, policy)?;
    std_cmd
        .arg("-c")
        .arg(command)
        .env("CARGO_BUILD_JOBS", jobs.to_string())
        .env("MAKEFLAGS", format!("-j{jobs}"))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    // Own process group, so a timeout can kill `sh` together with everything it spawned.
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(&mut std_cmd, 0);

    // Declared before the process, so an aborted command is dead when this looks at its work.
    let guard = if sandboxed {
        let (cwd, policy) = (cwd.canonicalize()?, policy.clone());
        let roots = writable_roots(&cwd, &policy);
        Some(blocking(move || GitGuard::new(cwd, roots, read_only, policy)).await?)
    } else {
        None
    };
    let mut cmd = tokio::process::Command::from(std_cmd);
    cmd.kill_on_drop(true);
    let mut child = cmd.spawn()?;
    // Fires on timeout and when this future is dropped (the client went away).
    let mut group = GroupKill(child.id());
    let secs = timeout_secs.clamp(1, MAX_COMMAND_TIMEOUT_SECS);
    let (out_pipe, err_pipe) = (child.stdout.take(), child.stderr.take());
    let (stdout, stderr) = (SharedCapture::default(), SharedCapture::default());
    let finished = timeout(Duration::from_secs(secs), async {
        tokio::try_join!(
            read_capped(out_pipe, &stdout),
            read_capped(err_pipe, &stderr)
        )?;
        child.wait().await
    })
    .await;
    let printed = with_stderr(&captured(&stdout), &captured(&stderr));
    if finished.is_err() {
        // Kill it now: nothing may write any more when the guard looks.
        drop(std::mem::replace(&mut group, GroupKill(None)));
        // In case the group could not be signalled; an error means that it has ended.
        let _ = child.start_kill();
        match timeout(KILL_WAIT, child.wait()).await {
            Ok(status) => {
                status?;
            }
            Err(_) => tracing::warn!("a timed-out command is still there after it was killed"),
        }
    }
    let disabled = match guard {
        Some(guard) => blocking(move || guard.finish()).await?,
        None => Vec::new(),
    };
    let printed = disabled.iter().fold(printed, |all, text| {
        format!("{}\n[wisp sandbox: {text}]", all.trim_end())
    });
    let Ok(finished) = finished else {
        return Err(ToolError::TimedOut {
            secs,
            output: if printed.trim().is_empty() {
                "(nothing)".to_string()
            } else {
                printed
            },
        });
    };
    let status = finished?;
    group.0 = None;
    let code = status.code().unwrap_or(-1);
    let mut combined = format!("exit={code}\n{printed}");
    if code != 0
        && sandboxed
        && let Some(hint) = failure_hint(&combined, policy)
    {
        combined.push('\n');
        combined.push_str(hint);
    }
    Ok((code, combined))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn timeout_kills_the_whole_process_group() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::TempDir::new()?;
        let marker = dir.path().join("survived");
        // A background grandchild that would write the marker after the timeout fires.
        let cmd = format!(
            "echo started; echo why >&2; (sleep 2 && touch {}) & sleep 30",
            marker.display()
        );
        let res =
            run_bounded_shell(dir.path(), &cmd, &[], None, 1, 1, &ShellPolicy::default()).await;
        let why = res.err().map(|e| e.to_string()).unwrap_or_default();
        assert!(why.contains("timed out after 1s"), "{why}");
        assert!(why.contains("started") && why.contains("why"), "{why}");
        tokio::time::sleep(Duration::from_secs(3)).await;
        assert!(!marker.exists(), "grandchild outlived the timeout");
        Ok(())
    }

    #[test]
    fn secret_env_is_removed_unless_kept() {
        for name in [
            "OPENAI_API_KEY",
            "GITHUB_TOKEN",
            "AWS_SECRET_ACCESS_KEY",
            "DB_PASSWORD",
            "PGPASSWORD",
            "MYSQL_PWD",
            "GITHUB_PAT",
            "TOKEN",
            "PASSWORD",
            "my_secret",
        ] {
            assert!(looks_secret(name), "{name}");
        }
        for name in [
            "PATH",
            "HOME",
            "CARGO_TARGET_DIR",
            "MAKEFLAGS",
            "SSH_AUTH_SOCK",
            "GIT_ASKPASS",
            "PWD",
            "OLDPWD",
            "TERM",
        ] {
            assert!(!looks_secret(name), "{name}");
        }
        let mut cmd = std::process::Command::new("sh");
        let names = ["OPENAI_API_KEY", "GITHUB_TOKEN", "PATH"].map(String::from);
        scrub_secret_env(&mut cmd, names.into_iter(), &["GITHUB_TOKEN".to_string()]);
        let removed: Vec<_> = cmd
            .get_envs()
            .filter(|(_, v)| v.is_none())
            .filter_map(|(k, _)| k.to_str().map(str::to_owned))
            .collect();
        assert_eq!(removed, vec!["OPENAI_API_KEY"]);
    }

    #[tokio::test]
    async fn real_commands_see_no_secret_env() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::TempDir::new()?;
        let (_, out) =
            run_bounded_shell(dir.path(), "env", &[], None, 1, 5, &ShellPolicy::default()).await?;
        let leaked: Vec<&str> = out
            .lines()
            .filter_map(|l| l.split_once('=').map(|(k, _)| k))
            .filter(|k| looks_secret(k))
            .collect();
        assert!(
            leaked.is_empty(),
            "secret-looking variables reached the command: {leaked:?}"
        );
        assert!(
            out.contains("PATH="),
            "ordinary variables must still be there"
        );
        Ok(())
    }

    /// An editor that says it can ask for approval, with a fixed outcome.
    struct Editor(Option<bool>);

    #[async_trait::async_trait]
    impl IdeBridge for Editor {
        fn ide_name(&self) -> &str {
            "test"
        }
        fn capabilities(&self) -> wisp_proto::IdeCapabilities {
            wisp_proto::IdeCapabilities {
                approval_prompt: true,
                ..Default::default()
            }
        }
        async fn fetch_snapshot(
            &mut self,
        ) -> Result<wisp_proto::EditorSnapshot, wisp_ide::IdeError> {
            Err(wisp_ide::IdeError::Unsupported("snapshot".to_string()))
        }
        async fn propose_diff(
            &mut self,
            _: &str,
            _: &[wisp_proto::DiffHunk],
            _: bool,
        ) -> Result<wisp_ide::DiffDecision, wisp_ide::IdeError> {
            Ok(wisp_ide::DiffDecision::default())
        }
        async fn request_approval(
            &mut self,
            _: &str,
            _: &str,
            _: &str,
        ) -> Result<bool, wisp_ide::IdeError> {
            self.0
                .ok_or_else(|| wisp_ide::IdeError::Connection("editor is gone".to_string()))
        }
    }

    struct Terminal(bool);

    #[async_trait::async_trait]
    impl crate::approval::Approver for Terminal {
        async fn approve(&self, _: &str, _: &str, _: &str) -> bool {
            self.0
        }
    }

    #[tokio::test]
    async fn an_editor_that_cannot_ask_is_no_refusal() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::TempDir::new()?;
        let run = async |editor: Option<bool>, terminal: Option<bool>| {
            let approver =
                terminal.map(|t| crate::approval::SharedApprover(std::sync::Arc::new(Terminal(t))));
            ToolExecutor::new(dir.path(), Vec::new(), 1, false)
                .with_approver(approver)
                .exec_command(r#"{"command":"echo hi"}"#, Some(&mut Editor(editor)))
                .await
                .map(|o| o.output)
        };
        let out = run(None, Some(true)).await?;
        assert!(
            out.starts_with("exit=0\nhi"),
            "the terminal is asked: {out}"
        );
        assert!(run(None, Some(false)).await?.contains("declined"));
        let out = run(None, None).await?;
        assert!(
            out.contains("editor is gone") && !out.contains("declined"),
            "{out}"
        );
        // The editor's own answer counts.
        assert!(run(Some(false), Some(true)).await?.contains("declined"));
        Ok(())
    }

    #[tokio::test]
    async fn reports_exit_code_and_output() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::TempDir::new()?;
        let (code, out) = run_bounded_shell(
            dir.path(),
            "echo hi; exit 3",
            &[],
            None,
            1,
            5,
            &ShellPolicy::default(),
        )
        .await?;
        assert_eq!(code, 3);
        assert!(out.contains("hi"));
        Ok(())
    }

    #[tokio::test]
    async fn endless_output_is_cut_and_not_buffered() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::TempDir::new()?;
        let cmd = "head -c 20000000 /dev/zero | tr '\\0' 'a'; echo; echo THE_END";
        let (code, out) =
            run_bounded_shell(dir.path(), cmd, &[], None, 1, 20, &ShellPolicy::default()).await?;
        assert_eq!(code, 0);
        assert!(out.len() < 3 * 1024 * 1024, "kept {} bytes", out.len());
        assert!(out.trim_end().ends_with("THE_END"), "the tail must survive");
        Ok(())
    }

    #[tokio::test]
    async fn cancelling_a_command_kills_its_children() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::TempDir::new()?;
        let marker = dir.path().join("survived");
        let cmd = format!("(sleep 1 && touch {}) & sleep 30", marker.display());
        // Dropping the future is what happens when the client goes away (Ctrl-C).
        let policy = ShellPolicy::default();
        let run = run_bounded_shell(dir.path(), &cmd, &[], None, 1, 30, &policy);
        assert!(timeout(Duration::from_millis(300), run).await.is_err());
        tokio::time::sleep(Duration::from_millis(1500)).await;
        assert!(!marker.exists(), "a child outlived the cancelled command");
        Ok(())
    }
}
