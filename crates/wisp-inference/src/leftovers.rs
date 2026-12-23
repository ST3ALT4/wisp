//! Model servers that outlived the wisp process that started them.
//!
//! wisp stops its servers when it exits. A wisp that crashed or was killed cannot, and its
//! servers would keep their memory with nobody left to stop them. So each started server is
//! noted in a small file, and the next wisp stops those whose wisp is gone. Servers wisp did not
//! start, `wisp server start` included, are never noted and never touched.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use wisp_config::default_state_dir;

/// How long a stopped server may take to give its memory back.
const EXIT_TIMEOUT: Duration = Duration::from_secs(5);

fn default_dir() -> PathBuf {
    default_state_dir().join("servers")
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

fn boot_id() -> String {
    fs::read_to_string("/proc/sys/kernel/random/boot_id").unwrap_or_default()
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
    // The shell's own `kill`: small systems may not have the program.
    let sent = Command::new("sh")
        .args(["-c", &format!("kill -9 {}", server.pid)])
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
