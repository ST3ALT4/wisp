//! Model servers that outlived the wisp process that started them.
//!
//! wisp stops its servers when it exits. A wisp that crashed or was killed cannot, and its
//! servers would keep their memory with nobody left to stop them. So each started server gets a
//! [`Guard`], a small process that stops it as soon as wisp is gone. Should the guard be killed
//! too, a note in a small file lets the next wisp stop the server. Servers wisp does not run
//! itself, `wisp server start` included, have neither and are never touched.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// How long a stopped server may take to give its memory back.
const EXIT_TIMEOUT: Duration = Duration::from_secs(5);

/// Folder for logs, locks and notes about servers.
#[cfg(not(test))]
pub(crate) fn state_dir() -> PathBuf {
    wisp_config::default_state_dir()
}

/// The same for tests: next to the test program, never the user's own.
#[cfg(test)]
pub(crate) fn state_dir() -> PathBuf {
    static DIR: std::sync::LazyLock<PathBuf> = std::sync::LazyLock::new(|| {
        let program = std::env::current_exe().unwrap_or_default();
        let all = program.with_file_name("wisp-inference-test-state");
        // Those of earlier test runs are of no use.
        for old in fs::read_dir(&all).into_iter().flatten().flatten() {
            let pid = old.file_name().to_str().and_then(|n| n.parse().ok());
            if pid.is_none_or(|pid| Process::running(pid).is_none()) {
                let _ = fs::remove_dir_all(old.path());
            }
        }
        all.join(std::process::id().to_string())
    });
    DIR.clone()
}

fn default_dir() -> PathBuf {
    state_dir().join("servers")
}

/// A process, told apart from a later one that got the same number.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Process {
    pid: u32,
    /// Start time in clock ticks since boot.
    started: u64,
}

impl Process {
    /// The process `pid` if it runs (a zombie has exited). `None` also where there is no `/proc`.
    fn running(pid: u32) -> Option<Self> {
        let stat = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
        // The name in parentheses may hold anything, so count from its end.
        let mut fields = stat.rsplit_once(')')?.1.split_whitespace();
        if matches!(fields.next()?, "Z" | "X") {
            return None;
        }
        let started = fields.nth(18)?.parse().ok()?;
        Some(Self { pid, started })
    }

    fn is_running(&self) -> bool {
        Self::running(self.pid).as_ref() == Some(self)
    }
}

/// Start time of the running process `pid` in clock ticks since boot, to tell it apart from a later
/// process with the same number. `None` when it does not run, or without `/proc`.
#[must_use]
pub fn process_start_time(pid: u32) -> Option<u64> {
    Process::running(pid).map(|p| p.started)
}

fn boot_id() -> String {
    fs::read_to_string("/proc/sys/kernel/random/boot_id").unwrap_or_default()
}

/// Waits until wisp closes the pipe, which the kernel does however wisp ends, then kills the
/// server's process group. `$1` is the server's pid, `$2` its start time: field 22 of its `stat`
/// tells whether the pid now belongs to someone else. The group outlives a server that left
/// workers behind, and no new process gets its number while it does.
const GUARD_SCRIPT: &str = r#"
trap '' HUP INT TERM
while read -r _; do :; done
if read -r stat < "/proc/$1/stat"; then
  set -- "$1" "$2" ${stat##*) }
  [ "${22}" = "$2" ] || exit 0
fi
kill -9 "-$1"
"#;

/// Stops a server, and what it started, when wisp exits or crashes, or when this is dropped.
#[derive(Debug)]
pub(crate) struct Guard(tokio::process::Child);

impl Guard {
    /// Guard the server `pid`, which must lead its own process group.
    pub(crate) fn new(pid: u32) -> Option<Self> {
        let started = Process::running(pid).map_or(0, |p| p.started);
        let guard = tokio::process::Command::new("sh")
            .args(["-c", GUARD_SCRIPT, "wisp-guard"])
            .args([pid.to_string(), started.to_string()])
            .current_dir("/")
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            // What kills wisp's group (Ctrl-C, a closed terminal) must not reach the guard.
            .process_group(0)
            .spawn();
        match guard {
            Ok(child) => Some(Self(child)),
            Err(e) => {
                tracing::warn!("a crash of wisp would leave its model server running: {e}");
                None
            }
        }
    }

    /// Stop the server now and wait until that is done.
    pub(crate) async fn stop_server(mut self) {
        // `wait` closes the pipe first.
        if tokio::time::timeout(EXIT_TIMEOUT, self.0.wait())
            .await
            .is_err()
        {
            tracing::warn!("the guard of a model server did not finish");
        }
    }
}

/// The note about one running server; removed when dropped.
#[derive(Debug)]
pub(crate) struct Note(PathBuf);

impl Drop for Note {
    fn drop(&mut self) {
        // Already gone is fine; a stale note is cleaned up by the next wisp.
        let _ = fs::remove_file(&self.0);
    }
}

/// Note that this process started the server `pid`.
pub(crate) fn note(pid: u32) -> Option<Note> {
    note_in(&default_dir(), pid, std::process::id())
}

fn note_in(dir: &Path, pid: u32, owner: u32) -> Option<Note> {
    let (server, owner) = (Process::running(pid)?, Process::running(owner)?);
    let path = dir.join(pid.to_string());
    let text = format!(
        "{} {} {} {} {}\n",
        server.pid,
        server.started,
        owner.pid,
        owner.started,
        boot_id().trim()
    );
    let written = fs::create_dir_all(dir).and_then(|()| fs::write(&path, text));
    if let Err(e) = written {
        tracing::warn!("cannot note the model server in {}: {e}", dir.display());
        return None;
    }
    Some(Note(path))
}

/// Stop the servers of wisp processes that are gone; returns how many. Blocks until they exit.
#[must_use]
pub fn stop_leftover_servers() -> usize {
    stop_leftovers_in(&default_dir())
}

fn stop_leftovers_in(dir: &Path) -> usize {
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    let boot = boot_id();
    let mut stopped = 0;
    for path in entries.flatten().map(|e| e.path()) {
        let Some((server, owner, booted)) =
            fs::read_to_string(&path).ok().as_deref().and_then(read)
        else {
            continue;
        };
        let this_boot = booted == boot.trim();
        if this_boot && owner.is_running() {
            continue;
        }
        if this_boot && server.is_running() {
            tracing::info!(
                pid = server.pid,
                "stopping a model server left by a crashed wisp"
            );
            if !kill(&server) {
                tracing::warn!(pid = server.pid, "cannot stop the leftover model server");
                continue;
            }
            stopped += 1;
        }
        // Best effort: a note that stays is looked at again next time.
        let _ = fs::remove_file(&path);
    }
    stopped
}

/// Parse a note into server, owner and boot id.
fn read(text: &str) -> Option<(Process, Process, String)> {
    let mut fields = text.split_whitespace();
    let mut process = || {
        Some(Process {
            pid: fields.next()?.parse().ok()?,
            started: fields.next()?.parse().ok()?,
        })
    };
    let (server, owner) = (process()?, process()?);
    Some((server, owner, fields.next().unwrap_or_default().to_string()))
}

fn kill(server: &Process) -> bool {
    // The shell's own `kill`: small systems may not have the program. The group holds what the
    // server started.
    let sent = Command::new("sh")
        .args(["-c", "kill -9 \"-$1\" || kill -9 \"$1\"", "sh"])
        .arg(server.pid.to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success());
    let deadline = Instant::now() + EXIT_TIMEOUT;
    while server.is_running() {
        if !sent || Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    true
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use std::process::Child;

    use super::*;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    fn sleeper() -> std::io::Result<Child> {
        Command::new("sleep").arg("60").spawn()
    }

    #[test]
    fn only_servers_of_a_dead_wisp_are_stopped() -> TestResult {
        let dir = tempfile::TempDir::new()?;
        let (mut mine, mut orphan, mut owner) = (sleeper()?, sleeper()?, sleeper()?);
        let kept = note_in(dir.path(), mine.id(), std::process::id()).ok_or("note")?;
        let left = note_in(dir.path(), orphan.id(), owner.id()).ok_or("note")?;
        assert_eq!(stop_leftovers_in(dir.path()), 0, "both owners are alive");

        owner.kill()?;
        owner.wait()?;
        assert_eq!(stop_leftovers_in(dir.path()), 1);
        assert!(!orphan.wait()?.success());
        assert!(Process::running(mine.id()).is_some());
        assert!(!left.0.exists() && kept.0.exists());

        drop(kept);
        assert_eq!(fs::read_dir(dir.path())?.count(), 0);
        mine.kill()?;
        mine.wait()?;
        Ok(())
    }

    /// A server that leads its own group and starts a worker; returns it with the worker's pid.
    fn server_with_worker() -> Result<(Child, u32), Box<dyn std::error::Error>> {
        use std::io::BufRead;
        use std::os::unix::process::CommandExt;
        let mut server = Command::new("sh")
            .args(["-c", "sleep 60 & echo $!; wait"])
            .stdout(Stdio::piped())
            .process_group(0)
            .spawn()?;
        let mut line = String::new();
        let out = server.stdout.take().ok_or("stdout")?;
        std::io::BufReader::new(out).read_line(&mut line)?;
        Ok((server, line.trim().parse()?))
    }

    async fn gone(pid: u32) -> bool {
        for _ in 0..200 {
            if Process::running(pid).is_none() {
                return true;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        false
    }

    #[tokio::test]
    async fn a_guard_stops_the_server_and_its_workers_when_the_pipe_closes() -> TestResult {
        let (mut server, worker) = server_with_worker()?;
        let guard = Guard::new(server.id()).ok_or("guard")?;
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(
            Process::running(server.id()).is_some(),
            "guarded, not killed"
        );
        // The kernel closes the pipe the same way when wisp crashes.
        drop(guard);
        assert!(gone(server.id()).await && gone(worker).await);
        server.wait()?;

        // The server is gone, its worker is not.
        let (mut server, worker) = server_with_worker()?;
        let guard = Guard::new(server.id()).ok_or("guard")?;
        server.kill()?;
        server.wait()?;
        assert!(Process::running(worker).is_some());
        guard.stop_server().await;
        assert!(gone(worker).await);
        Ok(())
    }

    /// Not a test by itself: the wisp that `a_killed_wisp_takes_its_server_along` kills.
    #[tokio::test]
    async fn stand_in_wisp() -> TestResult {
        let Some(report) = std::env::var_os("WISP_TEST_STAND_IN") else {
            return Ok(());
        };
        let (server, worker) = server_with_worker()?;
        let _guard = Guard::new(server.id()).ok_or("guard")?;
        let partial = Path::new(&report).with_extension("partial");
        fs::write(&partial, format!("{} {worker}", server.id()))?;
        fs::rename(&partial, &report)?;
        tokio::time::sleep(Duration::from_secs(60)).await;
        Ok(())
    }

    #[tokio::test]
    async fn a_killed_wisp_takes_its_server_along() -> TestResult {
        let dir = tempfile::TempDir::new()?;
        let report = dir.path().join("pids");
        let mut wisp = Command::new(std::env::current_exe()?)
            .args(["--exact", "leftovers::tests::stand_in_wisp"])
            .env("WISP_TEST_STAND_IN", &report)
            .stdout(Stdio::null())
            .spawn()?;
        for _ in 0..500 {
            if report.exists() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let pids = fs::read_to_string(&report)?;
        let (server, worker) = pids.split_once(' ').ok_or("pids")?;
        let (server, worker) = (server.parse()?, worker.parse()?);
        assert!(Process::running(server).is_some() && Process::running(worker).is_some());

        // SIGKILL: wisp gets no chance to clean up.
        wisp.kill()?;
        wisp.wait()?;
        assert!(gone(server).await, "the server outlived wisp");
        assert!(gone(worker).await, "its worker outlived wisp");
        Ok(())
    }

    #[tokio::test]
    async fn a_guard_leaves_a_process_that_got_the_same_pid_alone() -> TestResult {
        let (mut other, _) = server_with_worker()?;
        let mut guard = Guard::new(other.id()).ok_or("guard")?;
        // The same, with a start time that is not this process's.
        guard.0.kill().await?;
        guard.0 = tokio::process::Command::new("sh")
            .args([
                "-c",
                GUARD_SCRIPT,
                "wisp-guard",
                &other.id().to_string(),
                "1",
            ])
            .stdin(Stdio::piped())
            .process_group(0)
            .spawn()?;
        guard.stop_server().await;
        assert!(Process::running(other.id()).is_some());
        Guard::new(other.id()).ok_or("guard")?.stop_server().await;
        other.wait()?;
        Ok(())
    }

    #[test]
    fn a_reused_pid_or_an_earlier_boot_is_left_alone() -> TestResult {
        let dir = tempfile::TempDir::new()?;
        let mut other = sleeper()?;
        let started = Process::running(other.id()).ok_or("running")?.started;
        let boot = boot_id();
        let pid = other.id();
        fs::write(
            dir.path().join("a"),
            format!("{pid} {} 1 0 {boot}", started + 1),
        )?;
        fs::write(
            dir.path().join("b"),
            format!("{pid} {started} 1 0 other-boot"),
        )?;
        assert_eq!(stop_leftovers_in(dir.path()), 0);
        assert!(Process::running(pid).is_some());
        assert_eq!(fs::read_dir(dir.path())?.count(), 0, "stale notes go");
        other.kill()?;
        other.wait()?;
        Ok(())
    }
}
