//! Exit status of commands that end without an error but did not do everything.

use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixListener;
use std::path::Path;
use std::process::{Command, Stdio};

use wisp_proto::{RpcMethod, RpcPayload, RpcRequest, RpcResponse};

type TestResult = Result<(), Box<dyn std::error::Error>>;

/// `wisp` with an empty home folder and the daemon socket `home/wisp.sock`.
fn wisp(home: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_wisp"));
    cmd.env_clear()
        .env("HOME", home)
        .env("WISP_SOCKET", home.join("wisp.sock"))
        .current_dir(home)
        .stdin(Stdio::null());
    if let Some(path) = std::env::var_os("PATH") {
        cmd.env("PATH", path);
    }
    cmd
}

/// Runs `wisp run` against a daemon (of another build) that only answers how the run ended.
fn run_that_ended(
    complete: bool,
    flags: &[&str],
) -> Result<Option<i32>, Box<dyn std::error::Error>> {
    let home = tempfile::TempDir::new()?;
    let listener = UnixListener::bind(home.path().join("wisp.sock"))?;
    std::thread::spawn(move || -> std::io::Result<()> {
        for stream in listener.incoming() {
            let stream = stream?;
            let mut line = String::new();
            BufReader::new(&stream).read_line(&mut line)?;
            // A bare connect only asks whether somebody listens.
            let Ok(req) = serde_json::from_str::<RpcRequest>(&line) else {
                continue;
            };
            let payload = match req.call {
                RpcMethod::Build => RpcPayload::Build {
                    build: "another".to_string(),
                    active_runs: 0,
                },
                _ => RpcPayload::RunDone {
                    session_id: "s".to_string(),
                    steps: 1,
                    complete,
                    stats: None,
                },
            };
            let answer = RpcResponse::Result {
                id: req.id,
                payload,
            };
            writeln!(&stream, "{}", serde_json::to_string(&answer)?)?;
        }
        Ok(())
    });
    let status = wisp(home.path())
        .args(flags)
        .args(["run", "--no-stdin", "hi"])
        .stdout(Stdio::null())
        .status()?;
    Ok(status.code())
}

#[test]
fn a_run_that_was_cut_short_exits_2() -> TestResult {
    for flags in [&[][..], &["--json"]] {
        assert_eq!(run_that_ended(true, flags)?, Some(0), "{flags:?}");
        assert_eq!(run_that_ended(false, flags)?, Some(2), "{flags:?}");
    }
    Ok(())
}

#[test]
fn a_partial_undo_exits_1_and_names_the_file() -> TestResult {
    let home = tempfile::TempDir::new()?;
    let sessions = home.path().join("sessions");
    let store = wisp_core::store::EventStore::open(&sessions)?;
    let file = home.path().join("a.txt");
    std::fs::write(&file, "by wisp")?;
    store
        .edit_journal("s1")
        .record(&file, "a.txt", Some(b"before"), b"by wisp")?;
    std::fs::write(&file, "by the user since")?;
    let undo = |flags: &[&str]| {
        wisp(home.path())
            .env("WISP_SESSIONS_DIR", &sessions)
            .args(["undo", "s1"])
            .args(flags)
            .output()
    };
    assert_eq!(undo(&["--dry-run"])?.status.code(), Some(0));
    let out = undo(&[])?;
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8(out.stdout)?.contains("a.txt"));
    assert_eq!(undo(&["--force"])?.status.code(), Some(0));
    assert_eq!(std::fs::read_to_string(&file)?, "before");
    Ok(())
}
