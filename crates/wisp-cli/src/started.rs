//! Notes about background processes that wisp started, to find the same ones again.

use std::fs;
use std::io::{self, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::process::{Command, Stdio};

use anyhow::{Context, Result};
use wisp_core::inference::llamacpp::process_start_time;

/// A process that wisp started, as noted in its pid file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Started {
    pub(crate) pid: u32,
    /// Tells it apart from a later process with the same number (`None` without `/proc`).
    start_time: Option<u64>,
}

impl Started {
    /// The running process `pid`.
    pub(crate) fn now(pid: u32) -> Self {
        Self {
            pid,
            start_time: process_start_time(pid),
        }
    }

    pub(crate) fn read(pid_file: &Path) -> Option<Self> {
        let text = fs::read_to_string(pid_file).ok()?;
        let mut fields = text.split_whitespace();
        let pid = fields.next()?.parse().ok().filter(|pid| *pid > 1)?;
        let start_time = match fields.next() {
            Some(raw) => Some(raw.parse().ok()?),
            None => None,
        };
        Some(Self { pid, start_time })
    }

    pub(crate) fn write(self, pid_file: &Path) -> Result<()> {
        let time = self.start_time.map_or(String::new(), |t| format!(" {t}"));
        create_private(pid_file)
            .and_then(|mut f| writeln!(f, "{}{time}", self.pid))
            .with_context(|| format!("cannot write {}", pid_file.display()))
    }

    /// Whether this very process still runs.
    pub(crate) fn is_running(&self) -> bool {
        match self.start_time {
            Some(_) => process_start_time(self.pid) == self.start_time,
            // No `/proc` to look at: ask whether the pid can be signalled.
            None => signal("0", self.pid),
        }
    }
}

/// Send `signal`; the shell's own `kill`, since small systems may not have the program.
pub(crate) fn signal(signal: &str, pid: u32) -> bool {
    Command::new("sh")
        .args(["-c", "kill -\"$1\" \"$2\"", "sh", signal])
        .arg(pid.to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

/// Create a file anew. The folder can be shared (`/tmp`), so never write into a file or through
/// a link that somebody else put there.
pub(crate) fn create_private(path: &Path) -> io::Result<fs::File> {
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir)?;
    }
    match fs::remove_file(path) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e),
        _ => {}
    }
    fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)
}
