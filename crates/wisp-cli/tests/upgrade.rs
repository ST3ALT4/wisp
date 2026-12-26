//! What a new `wisp` does about the daemon of the build it replaced. The daemons are real, but
//! have a home folder of their own and no model.

use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::os::unix::net::UnixListener;
use std::path::PathBuf;
use std::process::{Child, Command, Output, Stdio};
use std::time::{Duration, Instant};

type AnyError = Box<dyn std::error::Error>;
type TestResult = Result<(), AnyError>;

/// A home folder with two builds of `wisp`: the same program in two files.
struct Home {
    dir: tempfile::TempDir,
}

impl Home {
    fn new() -> Result<Self, AnyError> {
        // Not in `/tmp`, which can be RAM: the programs are large.
        let dir = tempfile::TempDir::new_in(env!("CARGO_TARGET_TMPDIR"))?;
        for name in ["old", "new"] {
            std::fs::copy(env!("CARGO_BIN_EXE_wisp"), dir.path().join(name))?;
        }
        let home = Self { dir };
        home.configure("backends = { b = { kind = 'mock' } }, roles = { main = 'b/m' }")?;
        Ok(home)
    }

    fn configure(&self, setup: &str) -> std::io::Result<()> {
        std::fs::write(self.path("init.lua"), format!("wisp.setup({{ {setup} }})"))
    }

    fn path(&self, name: &str) -> PathBuf {
        self.dir.path().join(name)
    }

    fn wisp(&self, build: &str, args: &[&str]) -> Command {
        let mut cmd = Command::new(self.path(build));
        cmd.env_clear()
            .env("HOME", self.dir.path())
            .env("WISP_SOCKET", self.path("wisp.sock"))
            .env("WISP_LUA_INIT", self.path("init.lua"))
            .current_dir(self.dir.path())
            .args(args)
            .stdin(Stdio::null());
        if let Some(path) = std::env::var_os("PATH") {
            cmd.env("PATH", path);
        }
        cmd
    }

    /// Any command that uses the daemon.
    fn use_daemon(&self, build: &str) -> Result<Output, AnyError> {
        let out = self.wisp(build, &["warm", "--status"]).output()?;
        if !out.status.success() {
            return Err(String::from_utf8_lossy(&out.stderr).into());
        }
        Ok(out)
    }

    fn status(&self, field: &str) -> Result<u64, AnyError> {
        let out = self.wisp("new", &["--json", "status"]).output()?;
        let status: serde_json::Value = serde_json::from_slice(&out.stdout)?;
        Ok(status["daemon"][field].as_u64().ok_or("no daemon")?)
    }
}

impl Drop for Home {
    fn drop(&mut self) {
        // Nothing to report to when it fails; the daemon may be gone already.
        let _ = self.wisp("new", &["daemon", "stop"]).output();
    }
}

/// A model server that lists its model, but never answers a prompt.
fn never_reply(server: &TcpListener) -> std::io::Result<()> {
    const MODELS: &str = r#"{"data":[{"id":"m"}]}"#;
    let mut waiting = Vec::new();
    for stream in server.incoming() {
        let stream = stream?;
        let mut line = String::new();
        BufReader::new(&stream).read_line(&mut line)?;
        if line.starts_with("GET") {
            // Nobody may be left to read it.
            let _ = write!(
                &stream,
                "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\n\
                 Content-Length: {}\r\n\r\n{MODELS}",
                MODELS.len()
            );
        } else {
            waiting.push(stream);
        }
    }
    Ok(())
}

fn wait_until(mut done: impl FnMut() -> bool) -> TestResult {
    let deadline = Instant::now() + Duration::from_secs(20);
    while !done() {
        if Instant::now() > deadline {
            return Err("waited too long".into());
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    Ok(())
}

#[test]
fn an_idle_daemon_of_another_build_is_replaced_once() -> TestResult {
    let home = Home::new()?;
    home.use_daemon("old")?;
    let old = home.status("pid")?;
    home.use_daemon("old")?;
    assert_eq!(home.status("pid")?, old, "the same build keeps it");

    // Several at once agree on one new daemon.
    let mut clients: Vec<Child> = Vec::new();
    for _ in 0..4 {
        clients.push(
            home.wisp("new", &["warm", "--status"])
                .stdout(Stdio::null())
                .stderr(Stdio::piped())
                .spawn()?,
        );
    }
    for client in clients {
        let out = client.wait_with_output()?;
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let new = home.status("pid")?;
    assert_ne!(new, old);
    home.use_daemon("new")?;
    assert_eq!(home.status("pid")?, new);
    let log = std::fs::read_to_string(home.path("wisp.sock.log"))?;
    assert_eq!(log.matches("wispd started").count(), 1, "{log}");
    Ok(())
}

#[test]
fn a_busy_daemon_goes_on_and_is_reported() -> TestResult {
    let home = Home::new()?;
    let server = TcpListener::bind("127.0.0.1:0")?;
    home.configure(&format!(
        "backends = {{ b = {{ kind = 'openai', url = 'http://{}' }} }}, roles = {{ main = 'b/m' }}",
        server.local_addr()?
    ))?;
    std::thread::spawn(move || never_reply(&server));
    let mut ask = home
        .wisp("old", &["ask", "--no-stdin", "hi"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;
    wait_until(|| home.status("active_runs").is_ok_and(|n| n == 1))?;
    let old = home.status("pid")?;
    let out = home.use_daemon("new")?;
    let said = String::from_utf8(out.stderr)?;
    assert!(said.contains("still serving, because it is busy"), "{said}");
    assert_eq!(said.lines().count(), 1, "{said}");
    assert_eq!(home.status("pid")?, old);

    ask.kill()?;
    ask.wait()?;
    wait_until(|| home.status("active_runs").is_ok_and(|n| n == 0))?;
    home.use_daemon("new")?;
    assert_ne!(home.status("pid")?, old);
    Ok(())
}

#[test]
fn a_daemon_that_somebody_else_runs_is_left_alone() -> TestResult {
    let home = Home::new()?;
    let mut daemon = home
        .wisp("old", &["daemon", "start"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;
    wait_until(|| home.status("pid").is_ok())?;
    let old = home.status("pid")?;
    let said = String::from_utf8(home.use_daemon("new")?.stderr)?;
    assert!(said.contains("restart it where you did"), "{said}");
    assert_eq!(home.status("pid")?, old);
    for args in [["daemon", "reload"], ["daemon", "stop"]] {
        assert!(home.wisp("new", &args).output()?.status.success());
    }
    daemon.wait()?;
    assert!(home.status("pid").is_err(), "stopping starts no new one");
    Ok(())
}

#[test]
fn a_daemon_that_cannot_say_whether_it_is_busy_is_not_stopped() -> TestResult {
    let home = Home::new()?;
    let listener = UnixListener::bind(home.path("wisp.sock"))?;
    let (seen_tx, seen) = std::sync::mpsc::channel();
    std::thread::spawn(move || -> std::io::Result<()> {
        for stream in listener.incoming() {
            let stream = stream?;
            let mut line = String::new();
            BufReader::new(&stream).read_line(&mut line)?;
            // The test may be over; then nobody counts.
            let _ = seen_tx.send(line);
            writeln!(
                &stream,
                r#"{{"frame":"error","id":"x","code":"invalid_request","message":"unknown variant"}}"#
            )?;
        }
        Ok(())
    });
    let out = home.wisp("new", &["ask", "--no-stdin", "hi"]).output()?;
    assert_eq!(out.status.code(), Some(1));
    let said = String::from_utf8(out.stderr)?;
    assert!(said.contains("wisp daemon stop"), "{said}");
    assert!(seen.try_iter().all(|line| !line.contains("shutdown")));
    Ok(())
}
