//! How the `wisp` binary behaves with closed and open pipes. None of these starts a daemon.

use std::io::{BufRead, BufReader};
use std::process::{Command, Stdio};

type TestResult = Result<(), Box<dyn std::error::Error>>;

/// `wisp` with an empty home folder.
fn wisp(home: &std::path::Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_wisp"));
    cmd.env_clear().env("HOME", home);
    if let Some(path) = std::env::var_os("PATH") {
        cmd.env("PATH", path);
    }
    cmd
}

#[test]
fn a_closed_stdout_ends_wisp_without_a_panic() -> TestResult {
    let home = tempfile::TempDir::new()?;
    let (reader, writer) = std::io::pipe()?;
    drop(reader);
    let out = wisp(home.path())
        .args(["config", "path"])
        .stdin(Stdio::null())
        .stdout(writer)
        .stderr(Stdio::piped())
        .output()?;
    assert_eq!(out.status.code(), Some(141));
    assert_eq!(String::from_utf8(out.stderr)?, "");
    Ok(())
}

#[test]
fn a_stdin_that_stays_open_is_explained() -> TestResult {
    let home = tempfile::TempDir::new()?;
    let mut child = wisp(home.path())
        .args(["ask", "hi"])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()?;
    let stderr = child.stderr.take().ok_or("no stderr")?;
    let mut line = String::new();
    BufReader::new(stderr).read_line(&mut line)?;
    // Still waiting for stdin, so it has not tried to reach a daemon.
    child.kill()?;
    child.wait()?;
    assert!(line.contains("--no-stdin"), "{line}");
    Ok(())
}
