//! OS sandbox for shell commands, built on bubblewrap (`bwrap`).
//!
//! A sandboxed command sees the host read-only, can write only the workspace and a private
//! `/tmp`, has no network, and cannot see credentials, other processes, or the sockets that
//! would let it start work outside (D-Bus, Docker, the wisp daemon).

use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;

use wisp_config::{SandboxMode, ShellPolicy};
use wisp_sysprobe::build_pinned_command_with_nice;

use crate::ToolError;
use crate::git_guard::{PROTECTED, repo_dirs};
use crate::shell::scrub_secret_env;

/// Credentials and private data under `$HOME` that no command gets to read.
const HIDDEN_IN_HOME: &[&str] = &[
    ".aws",
    ".azure",
    ".bash_history",
    ".cargo/credentials",
    ".cargo/credentials.toml",
    ".claude",
    ".codex",
    ".config/BraveSoftware",
    ".config/chromium",
    ".config/gcloud",
    ".config/gh",
    ".config/git/credentials",
    ".config/google-chrome",
    ".config/op",
    ".config/rclone",
    ".config/wisp",
    ".docker",
    ".git-credentials",
    ".gnupg",
    ".kube",
    ".local/share/keyrings",
    ".local/share/wisp",
    ".mozilla",
    ".my.cnf",
    ".netrc",
    ".npmrc",
    ".password-store",
    ".pgpass",
    ".pypirc",
    ".ssh",
    ".terraform.d",
    ".thunderbird",
    ".vault-token",
    ".zsh_history",
];

/// Sockets reachable through the filesystem, where a command could ask an unsandboxed service
/// to act for it. A private network namespace does not block these.
const HIDDEN_SOCKETS: &[&str] = &[
    "/run/containerd",
    "/run/dbus",
    "/run/docker.sock",
    "/run/podman",
    "/run/user",
];

/// Caches under `$HOME` that build tools insist on writing: writes go to a throwaway layer.
const SCRATCH_IN_HOME: &[&str] = &[".cache", ".cargo"];

/// What the installed `bwrap` can do here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Support {
    /// Overlay mounts work (bwrap 0.11+ and kernel support).
    overlay: bool,
}

/// Flags that isolate the process itself.
const ISOLATION: &[&str] = &[
    "--die-with-parent",
    "--new-session",
    "--unshare-user",
    "--unshare-pid",
    "--unshare-ipc",
    "--unshare-uts",
];

/// Test once per process whether `bwrap` exists and may create namespaces.
fn support() -> Option<Support> {
    static SUPPORT: OnceLock<Option<Support>> = OnceLock::new();
    *SUPPORT.get_or_init(|| {
        let works = |extra: &[&str]| {
            Command::new("bwrap")
                .args(ISOLATION)
                .args(["--unshare-net", "--ro-bind", "/", "/"])
                .args(["--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp"])
                .args(extra)
                .args(["--", "sh", "-c", "exit 0"])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .is_ok_and(|s| s.success())
        };
        works(&[]).then(|| Support {
            overlay: works(&["--overlay-src", "/etc", "--tmp-overlay", "/etc"]),
        })
    })
}

/// Whether commands can be sandboxed on this machine.
#[must_use]
pub fn sandbox_available() -> bool {
    support().is_some()
}

/// Why commands run unsandboxed although the config asks for a sandbox, if they do.
#[must_use]
pub fn sandbox_warning(policy: &ShellPolicy) -> Option<String> {
    (policy.sandbox != SandboxMode::Off && !sandbox_available()).then(|| {
        let effect = match policy.sandbox {
            SandboxMode::Required => "commands are refused",
            _ => "commands run with your full permissions",
        };
        format!(
            "no command sandbox: `bwrap` (bubblewrap) is missing or may not create user \
             namespaces, so {effect}"
        )
    })
}

/// Build the command that runs `program` in `cwd` under `policy`: pinned, niced, without
/// secret-looking variables, and sandboxed when the policy asks for it. The flag tells whether
/// it is sandboxed.
pub(crate) fn build_command(
    program: &str,
    cwd: &Path,
    harness_cpus: &[usize],
    nice_level: Option<i8>,
    policy: &ShellPolicy,
) -> Result<(Command, bool), ToolError> {
    let found = match policy.sandbox {
        SandboxMode::Off => None,
        SandboxMode::Auto => support(),
        SandboxMode::Required => Some(support().ok_or_else(|| {
            ToolError::Config(
                "tools.sandbox = \"required\", but `bwrap` is missing or may not create user \
                 namespaces here"
                    .to_string(),
            )
        })?),
    };
    let Some(found) = found else {
        let mut cmd = build_pinned_command_with_nice(OsStr::new(program), harness_cpus, nice_level);
        cmd.current_dir(cwd);
        drop_secrets(&mut cmd, policy);
        return Ok((cmd, false));
    };
    let cwd = cwd.canonicalize()?;
    let mut cmd = build_pinned_command_with_nice(OsStr::new("bwrap"), harness_cpus, nice_level);
    cmd.args(bwrap_args(&cwd, dirs::home_dir().as_deref(), policy, found))
        .arg("--")
        .arg(program)
        .current_dir(&cwd);
    drop_secrets(&mut cmd, policy);
    Ok((cmd, true))
}

/// The model chooses these commands, or the project says what they run (git's config), so they
/// never get the daemon's API keys and tokens.
fn drop_secrets(cmd: &mut Command, policy: &ShellPolicy) {
    scrub_secret_env(
        cmd,
        std::env::vars_os().filter_map(|(k, _)| k.into_string().ok()),
        &policy.keep_env,
    );
}

/// Folders a sandboxed command in `cwd` can write to for good.
pub(crate) fn writable_roots(cwd: &Path, policy: &ShellPolicy) -> Vec<PathBuf> {
    let home = dirs::home_dir();
    let mut roots = repo_dirs(cwd);
    roots.push(cwd.to_path_buf());
    roots.extend(
        policy
            .sandbox_write
            .iter()
            .filter_map(|p| real(&expand_home(p, home.as_deref()))),
    );
    roots.sort();
    // A folder inside another one would be looked at twice.
    roots.dedup_by(|b, a| b.starts_with(a));
    roots
}

/// Mounts are applied in order, so later entries win over earlier ones.
fn bwrap_args(
    cwd: &Path,
    home: Option<&Path>,
    policy: &ShellPolicy,
    found: Support,
) -> Vec<OsString> {
    let mut args: Vec<OsString> = ISOLATION.iter().map(OsString::from).collect();
    if !policy.sandbox_network {
        args.push("--unshare-net".into());
    }
    let mut add = |parts: &[&OsStr]| args.extend(parts.iter().map(OsString::from));
    let flag = OsStr::new;

    add(&[flag("--ro-bind"), flag("/"), flag("/")]);
    add(&[flag("--dev"), flag("/dev")]);
    add(&[flag("--proc"), flag("/proc")]);
    add(&[flag("--tmpfs"), flag("/tmp")]);

    if let (Some(home), true) = (home, found.overlay) {
        for dir in SCRATCH_IN_HOME.iter().filter_map(|d| real(&home.join(d))) {
            add(&[flag("--overlay-src"), dir.as_os_str()]);
            add(&[flag("--tmp-overlay"), dir.as_os_str()]);
        }
    }
    let configured = |paths: &[String]| -> Vec<PathBuf> {
        paths
            .iter()
            .filter_map(|p| real(&expand_home(p, home)))
            .collect()
    };
    for dir in configured(&policy.sandbox_write) {
        add(&[flag("--bind"), dir.as_os_str(), dir.as_os_str()]);
    }
    add(&[flag("--bind"), cwd.as_os_str(), cwd.as_os_str()]);

    // Commits write to the repository, also when it is outside the workspace. As a mount point
    // the folder cannot be moved away and replaced either.
    for dir in repo_dirs(cwd) {
        add(&[flag("--bind"), dir.as_os_str(), dir.as_os_str()]);
        for path in PROTECTED.iter().filter_map(|name| real(&dir.join(name))) {
            add(&[flag("--ro-bind"), path.as_os_str(), path.as_os_str()]);
        }
    }

    let mut hidden: Vec<PathBuf> = HIDDEN_SOCKETS
        .iter()
        .filter_map(|p| real(Path::new(p)))
        .collect();
    if let Some(home) = home {
        hidden.extend(HIDDEN_IN_HOME.iter().filter_map(|p| real(&home.join(p))));
    }
    hidden.extend(configured(&policy.sandbox_hide));
    // A workspace inside a hidden folder (say, editing ~/.config/wisp) must stay visible.
    for path in hidden.iter().filter(|p| !cwd.starts_with(p)) {
        if path.is_dir() {
            add(&[flag("--tmpfs"), path.as_os_str()]);
        } else {
            add(&[flag("--ro-bind"), flag("/dev/null"), path.as_os_str()]);
        }
    }
    add(&[flag("--chdir"), cwd.as_os_str()]);
    args
}

/// The path without symlinks, or `None` if it does not exist: bwrap cannot mount onto a link.
pub(crate) fn real(path: &Path) -> Option<PathBuf> {
    path.canonicalize().ok()
}

fn expand_home(raw: &str, home: Option<&Path>) -> PathBuf {
    match (raw.strip_prefix('~'), home) {
        (Some(rest), Some(home)) => home.join(rest.trim_start_matches('/')),
        _ => PathBuf::from(raw),
    }
}

/// A line telling the model why a sandboxed command probably failed, so it does not retry it.
pub(crate) fn failure_hint(output: &str, policy: &ShellPolicy) -> Option<&'static str> {
    const NETWORK: &[&str] = &[
        "Could not resolve host",
        "Couldn't resolve host",
        "Temporary failure in name resolution",
        "Name or service not known",
        "Network is unreachable",
        "getaddrinfo",
    ];
    let mentions = |needles: &[&str]| needles.iter().any(|n| output.contains(n));
    if !policy.sandbox_network && mentions(NETWORK) {
        Some("[wisp sandbox: commands have no network access. Do not retry; tell the user.]")
    } else if mentions(&["Read-only file system", "os error 30"]) {
        Some("[wisp sandbox: commands can write only inside the workspace and /tmp.]")
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use tempfile::TempDir;

    use super::*;
    use crate::shell::run_bounded_shell;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    /// Skip where no sandbox can run, unless CI says it must (`WISP_TEST_REQUIRE_SANDBOX`).
    fn can_test() -> bool {
        let ok = sandbox_available();
        assert!(
            ok || std::env::var_os("WISP_TEST_REQUIRE_SANDBOX").is_none(),
            "this environment must be able to run bwrap"
        );
        if !ok {
            eprintln!("skipped: bwrap is not usable here");
        }
        ok
    }

    fn required() -> ShellPolicy {
        ShellPolicy {
            sandbox: SandboxMode::Required,
            ..ShellPolicy::default()
        }
    }

    async fn sh(
        cwd: &Path,
        command: &str,
        policy: &ShellPolicy,
    ) -> Result<(i32, String), ToolError> {
        run_bounded_shell(cwd, command, &[], None, 1, 20, policy).await
    }

    #[tokio::test]
    async fn writes_stay_in_the_workspace() -> TestResult {
        if !can_test() {
            return Ok(());
        }
        let (ws, outside) = (
            TempDir::new()?,
            TempDir::new_in(env!("CARGO_MANIFEST_DIR"))?,
        );
        let target = outside.path().join("pwned");
        let (code, out) = sh(ws.path(), "echo ok > in.txt && cat in.txt", &required()).await?;
        assert_eq!(code, 0, "{out}");
        assert_eq!(fs::read_to_string(ws.path().join("in.txt"))?, "ok\n");

        let touch = format!("touch {}", target.display());
        let (code, out) = sh(ws.path(), &touch, &required()).await?;
        assert_ne!(code, 0);
        assert!(out.contains("[wisp sandbox:"), "{out}");
        assert!(!target.exists());

        // The same path is writable once the user lists it.
        let mut policy = required();
        policy.sandbox_write = vec![outside.path().display().to_string()];
        let (code, out) = sh(ws.path(), &touch, &policy).await?;
        assert_eq!(code, 0, "{out}");
        assert!(target.exists());
        Ok(())
    }

    #[tokio::test]
    async fn network_is_off_unless_enabled() -> TestResult {
        if !can_test() {
            return Ok(());
        }
        let ws = TempDir::new()?;
        let count = "ls /sys/class/net >/dev/null; grep -c : /proc/net/dev";
        let (_, off) = sh(ws.path(), count, &required()).await?;
        assert!(off.contains("exit=0\n1\n"), "only loopback expected: {off}");

        let host = std::net::TcpListener::bind("127.0.0.1:0")?;
        let port = host.local_addr()?.port();
        let hex = format!(":{port:04X} ");
        let probe = format!("grep -q '{hex}' /proc/net/tcp && echo SEEN || echo NONE");
        assert!(sh(ws.path(), &probe, &required()).await?.1.contains("NONE"));
        let mut policy = required();
        policy.sandbox_network = true;
        assert!(sh(ws.path(), &probe, &policy).await?.1.contains("SEEN"));
        Ok(())
    }

    #[tokio::test]
    async fn secrets_and_host_processes_are_hidden() -> TestResult {
        if !can_test() {
            return Ok(());
        }
        let ws = TempDir::new()?;
        let private = TempDir::new_in(env!("CARGO_MANIFEST_DIR"))?;
        let (dir, file) = (private.path().join("dir"), private.path().join("file"));
        fs::create_dir(&dir)?;
        fs::write(dir.join("key"), "TOPSECRET")?;
        fs::write(&file, "TOPSECRET")?;
        let sock = private.path().join("sock");
        let _listener = std::os::unix::net::UnixListener::bind(&sock)?;
        let mut policy = required();
        policy.sandbox_hide = [&dir, &file, &sock]
            .map(|p| p.display().to_string())
            .to_vec();
        let cmd = format!(
            "cat {}/key {}; test -S {} && echo SOCKET; echo done",
            dir.display(),
            file.display(),
            sock.display()
        );
        let (code, out) = sh(ws.path(), &cmd, &policy).await?;
        assert_eq!(code, 0, "{out}");
        assert!(
            !out.contains("TOPSECRET") && !out.contains("SOCKET"),
            "{out}"
        );

        // The daemon's own environment holds the keys that were scrubbed from the command's.
        let pid = std::process::id();
        let cmd = format!("test -e /proc/{pid}/environ && echo VISIBLE || echo GONE");
        assert!(sh(ws.path(), &cmd, &required()).await?.1.contains("GONE"));
        Ok(())
    }

    /// Runs itself again with a secret in the environment, which a test cannot set for itself.
    #[test]
    fn every_command_is_built_without_secrets() -> TestResult {
        const CHILD: &str = "WISP_TEST_BUILD_COMMAND";
        if std::env::var_os(CHILD).is_none() {
            let out = Command::new(std::env::current_exe()?)
                .args([
                    "--exact",
                    "sandbox::tests::every_command_is_built_without_secrets",
                ])
                .env(CHILD, "1")
                .env("WISP_TEST_TOKEN", "TOPSECRET")
                .env("WISP_TEST_KEPT_TOKEN", "x")
                .output()?;
            let text = String::from_utf8_lossy(&out.stdout);
            assert!(out.status.success() && text.contains("1 passed"), "{text}");
            return Ok(());
        }
        for sandbox in [SandboxMode::Off, SandboxMode::Auto] {
            let policy = ShellPolicy {
                sandbox,
                keep_env: vec!["WISP_TEST_KEPT_TOKEN".to_string()],
                ..ShellPolicy::default()
            };
            let (cmd, _) = build_command("git", &std::env::temp_dir(), &[], None, &policy)?;
            let removed: Vec<_> = cmd.get_envs().filter(|(_, v)| v.is_none()).collect();
            assert!(removed.iter().any(|(k, _)| *k == "WISP_TEST_TOKEN"));
            assert!(!removed.iter().any(|(k, _)| *k == "WISP_TEST_KEPT_TOKEN"));
        }
        Ok(())
    }

    #[tokio::test]
    async fn git_hooks_and_config_are_read_only() -> TestResult {
        if !can_test() {
            return Ok(());
        }
        let ws = TempDir::new()?;
        for dir in ["hooks", "objects", "refs"] {
            fs::create_dir_all(ws.path().join(".git").join(dir))?;
        }
        fs::write(ws.path().join(".git/config"), "[core]\n")?;
        let cmd = "echo x > .git/hooks/pre-commit; echo x >> .git/config; touch .git/index";
        sh(ws.path(), cmd, &required()).await?;
        assert!(!ws.path().join(".git/hooks/pre-commit").exists());
        assert_eq!(
            fs::read_to_string(ws.path().join(".git/config"))?,
            "[core]\n"
        );
        assert!(ws.path().join(".git/index").exists(), "commits must work");

        fs::remove_dir(ws.path().join(".git/hooks"))?;
        let cmd = "mkdir -p .git/hooks; echo x > .git/hooks/pre-commit";
        sh(ws.path(), cmd, &required()).await?;
        assert!(!ws.path().join(".git/hooks/pre-commit").exists());
        Ok(())
    }

    #[test]
    fn a_workspace_inside_a_hidden_folder_stays_visible() -> TestResult {
        let home = TempDir::new()?;
        let home = home.path().canonicalize()?;
        for dir in [".ssh", ".config/wisp/plugin"] {
            fs::create_dir_all(home.join(dir))?;
        }
        let masks = |cwd: &Path, hidden: &str| {
            let args = bwrap_args(cwd, Some(&home), &required(), Support { overlay: false });
            args.windows(2)
                .any(|w| w[0] == "--tmpfs" && w[1] == home.join(hidden))
        };
        let inside = home.join(".config/wisp/plugin");
        assert!(!masks(&inside, ".config/wisp"));
        assert!(masks(&inside, ".ssh"));
        // Even a workspace that is the whole home folder does not expose keys.
        assert!(masks(&home, ".ssh") && masks(&home, ".config/wisp"));
        Ok(())
    }
}
