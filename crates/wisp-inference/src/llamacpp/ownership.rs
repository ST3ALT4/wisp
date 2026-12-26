//! Who holds a model server: one process per endpoint, shared by everything in this wisp that
//! uses it, and started by one wisp at a time.

use std::collections::HashMap;
use std::fs::{DirBuilder, File, OpenOptions, TryLockError};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, PoisonError, Weak};
use std::time::{Duration, Instant};

use tokio::process::Child;
use wisp_config::BackendConfig;

use super::running::Registration;
use crate::InferenceError;
use crate::leftovers::{Guard, Note, note, state_dir};
use crate::local_http::LocalHttpClient;

/// Longest wait for the answer to one health check.
const HEALTH_TIMEOUT: Duration = Duration::from_secs(2);
/// Pause between looks at a server or lock that is waited for.
const POLL: Duration = Duration::from_millis(100);

/// A model server process this wisp started.
struct ServerProcess {
    child: Mutex<Child>,
    /// Address it is shared under, once it is ready.
    endpoint: Option<String>,
    /// Where it runs, known to the rest of wisp while this lives.
    registration: Option<Registration>,
    /// Stops it when this wisp crashes.
    guard: Option<Guard>,
    /// Lets the next wisp stop it if the guard is killed too.
    _note: Option<Note>,
}

impl ServerProcess {
    fn child(&self) -> MutexGuard<'_, Child> {
        self.child.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn is_running(&self) -> bool {
        matches!(self.child().try_wait(), Ok(None))
    }

    async fn stop(mut self) {
        if let Some(guard) = self.guard.take() {
            guard.stop_server().await;
        }
        let child = self.child.get_mut().unwrap_or_else(PoisonError::into_inner);
        // Also waits for it; an error means that it has exited.
        let _ = child.kill().await;
    }
}

impl Drop for ServerProcess {
    fn drop(&mut self) {
        // An error means that it has exited.
        let _ = self.child().start_kill();
    }
}

/// A hold on a model server. A process wisp started ends when its last hold is dropped or
/// stopped; a server that another program runs is only used.
pub struct ManagedServer {
    /// `None` = another program runs it.
    process: Option<Arc<ServerProcess>>,
    newly_started: bool,
    /// OS process ID (`None` when another program runs it).
    pub pid: Option<u32>,
}

impl ManagedServer {
    /// Start `cmd` as a server that ends with this wisp, even when wisp crashes.
    ///
    /// # Errors
    /// Returns the error of starting the program.
    pub fn spawn(mut cmd: tokio::process::Command) -> std::io::Result<Self> {
        // Its own group, so stopping it also stops what it started (`exec` launchers).
        let child = cmd.process_group(0).kill_on_drop(true).spawn()?;
        let pid = child.id();
        Ok(Self::holding(
            child,
            pid.and_then(Guard::new),
            pid.and_then(note),
        ))
    }

    /// Track an already spawned process (tests of the daemon's server lifecycle).
    #[doc(hidden)]
    #[must_use]
    pub fn from_child(child: Child) -> Self {
        Self::holding(child, None, None)
    }

    fn holding(child: Child, guard: Option<Guard>, note: Option<Note>) -> Self {
        let pid = child.id();
        let process = ServerProcess {
            child: Mutex::new(child),
            endpoint: None,
            registration: None,
            guard,
            _note: note,
        };
        Self {
            process: Some(Arc::new(process)),
            newly_started: true,
            pid,
        }
    }

    /// A server that another program runs.
    pub(super) const fn external() -> Self {
        Self {
            process: None,
            newly_started: false,
            pid: None,
        }
    }

    /// Another hold on the server this wisp runs at `endpoint`, if there is one.
    pub(super) fn shared(endpoint: &str) -> Option<Self> {
        let process = servers().get(endpoint)?.upgrade()?;
        if !process.is_running() {
            return None;
        }
        let pid = process.child().id();
        Some(Self {
            process: Some(process),
            newly_started: false,
            pid,
        })
    }

    /// Let others in this wisp share the server at `endpoint` from now on.
    pub(super) fn share(&mut self, endpoint: &str, registration: Option<Registration>) {
        let Some(process) = self.process.as_mut() else {
            return;
        };
        // Nobody else can hold it before this.
        if let Some(p) = Arc::get_mut(process) {
            p.endpoint = Some(endpoint.to_string());
            p.registration = registration;
        }
        let mut servers = servers();
        servers.retain(|_, s| s.strong_count() > 0);
        servers.insert(endpoint.to_string(), Arc::downgrade(process));
    }

    /// Whether getting this hold started the server.
    #[must_use]
    pub const fn newly_started(&self) -> bool {
        self.newly_started
    }

    /// Whether another program runs the server, so that only a health check tells if it is up.
    #[must_use]
    pub const fn is_external(&self) -> bool {
        self.process.is_none()
    }

    /// How the process ended, if it did.
    pub fn exit_status(&mut self) -> Option<std::process::ExitStatus> {
        self.process.as_ref()?.child().try_wait().ok().flatten()
    }

    /// Whether this wisp's process is still running (`false` for another program's server).
    pub fn is_running(&mut self) -> bool {
        self.process.as_ref().is_some_and(|p| p.is_running())
    }

    /// Give up this hold. The last one kills the process and waits for it to exit.
    pub async fn stop(self) {
        let Some(process) = self.process else {
            return;
        };
        // A start at this address must not take the dying server for a healthy one.
        let _turn = match process.endpoint.as_deref() {
            Some(endpoint) if process.is_running() => Some(turn(endpoint).lock_owned().await),
            _ => None,
        };
        if let Some(process) = Arc::into_inner(process) {
            process.stop().await;
        }
    }
}

/// The servers this wisp runs, by endpoint.
fn servers() -> MutexGuard<'static, HashMap<String, Weak<ServerProcess>>> {
    static SERVERS: LazyLock<Mutex<HashMap<String, Weak<ServerProcess>>>> =
        LazyLock::new(Mutex::default);
    SERVERS.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The turn to start or stop the server at `endpoint` within this wisp.
pub(super) fn turn(endpoint: &str) -> Arc<tokio::sync::Mutex<()>> {
    static TURNS: LazyLock<Mutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>> =
        LazyLock::new(Mutex::default);
    let mut turns = TURNS.lock().unwrap_or_else(PoisonError::into_inner);
    Arc::clone(turns.entry(endpoint.to_string()).or_default())
}

/// Held by the one wisp that starts the server at an endpoint. The kernel releases it when that
/// wisp crashes.
#[derive(Debug)]
pub(super) struct StartLock {
    path: PathBuf,
    /// Locked for as long as it is open.
    _file: File,
}

impl Drop for StartLock {
    fn drop(&mut self) {
        // Still locked here, so this removes no other wisp's lock. One that stays is reused.
        let _ = std::fs::remove_file(&self.path);
    }
}

impl StartLock {
    /// Wait up to `limit` for the lock of `endpoint`. `None` where files cannot be locked.
    ///
    /// # Errors
    /// Returns [`InferenceError::Backend`] when another wisp holds it for longer.
    pub(super) async fn acquire(
        endpoint: &str,
        limit: Duration,
    ) -> Result<Option<Self>, InferenceError> {
        Self::acquire_in(&state_dir().join("locks"), endpoint, limit).await
    }

    async fn acquire_in(
        dir: &Path,
        endpoint: &str,
        limit: Duration,
    ) -> Result<Option<Self>, InferenceError> {
        const MAX_NAME: usize = 200;
        let name: String = endpoint
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        // The end tells sockets in one long directory apart.
        let name = &name[name.len().saturating_sub(MAX_NAME)..];
        let path = dir.join(format!("{name}.lock"));
        let started = Instant::now();
        loop {
            match Self::attempt(dir, &path) {
                Ok(Some(lock)) => return Ok(Some(lock)),
                Ok(None) if started.elapsed() >= limit => {
                    return Err(InferenceError::Backend(format!(
                        "another wisp has been starting the model server at {endpoint} for {} s; \
                         try again later or stop it",
                        limit.as_secs()
                    )));
                }
                Ok(None) => tokio::time::sleep(POLL).await,
                Err(e) => {
                    tracing::warn!(
                        "cannot lock {}: {e}; two wisps could start one model at once",
                        path.display()
                    );
                    return Ok(None);
                }
            }
        }
    }

    /// `None` when another wisp holds the lock.
    fn attempt(dir: &Path, path: &Path) -> std::io::Result<Option<Self>> {
        DirBuilder::new().recursive(true).mode(0o700).create(dir)?;
        let file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .mode(0o600)
            .open(path)?;
        match file.try_lock() {
            Ok(()) => {}
            Err(TryLockError::WouldBlock) => return Ok(None),
            Err(TryLockError::Error(e)) => return Err(e),
        }
        // The holder before removes the file: a lock on the removed one keeps nobody out.
        let ours = file.metadata()?.ino();
        let current = std::fs::metadata(path).is_ok_and(|m| m.ino() == ours);
        Ok(current.then(|| Self {
            path: path.to_path_buf(),
            _file: file,
        }))
    }
}

/// What a backend's health check says.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Health {
    /// It answers requests.
    Ready,
    /// A server listens but cannot answer yet: it loads its model, or is very busy.
    Loading,
    /// Nothing useful is there.
    Down,
}

pub(super) async fn health(backend: &BackendConfig) -> Health {
    /// How `llama-server` answers while it loads, as [`LocalHttpClient`] reports it.
    const UNAVAILABLE: &str = "backend returned HTTP 503";
    let url = backend.effective_url();
    let headers = backend.resolved_headers().unwrap_or_default();
    let Ok(http) = LocalHttpClient::with_headers(&url, HEALTH_TIMEOUT, &headers) else {
        return Health::Down;
    };
    let path = backend.effective_health_path();
    // The client's own limit is longer, so that running into this one means no answer.
    let answer = http.get_bytes(&path, HEALTH_TIMEOUT * 2);
    match tokio::time::timeout(HEALTH_TIMEOUT, answer).await {
        Ok(Ok(_)) => Health::Ready,
        Ok(Err(InferenceError::Backend(e))) if e.starts_with(UNAVAILABLE) => Health::Loading,
        Ok(Err(_)) => Health::Down,
        Err(_) if listens(&url).await => Health::Loading,
        Err(_) => Health::Down,
    }
}

/// Whether `backend` answers its health probe within 2 s.
pub async fn backend_healthy(backend: &BackendConfig) -> bool {
    health(backend).await == Health::Ready
}

/// Whether something accepts connections at `url`.
async fn listens(url: &str) -> bool {
    let url = url.trim();
    let connect = async {
        if let Some(path) = url
            .strip_prefix("http+")
            .unwrap_or(url)
            .strip_prefix("unix://")
        {
            return tokio::net::UnixStream::connect(path).await.is_ok();
        }
        let Ok(uri) = url.parse::<http::Uri>() else {
            return false;
        };
        let default_port = if uri.scheme_str() == Some("https") {
            443
        } else {
            80
        };
        let port = uri.port_u16().unwrap_or(default_port);
        let Some(host) = uri.host() else { return false };
        tokio::net::TcpStream::connect(format!("{host}:{port}"))
            .await
            .is_ok()
    };
    tokio::time::timeout(HEALTH_TIMEOUT, connect)
        .await
        .unwrap_or(false)
}

/// Whether `backend` is up, after waiting up to `limit` for a server that is loading.
///
/// # Errors
/// Returns [`InferenceError::Backend`] when it takes longer.
pub(super) async fn ready_after_loading(
    backend: &BackendConfig,
    limit: Duration,
) -> Result<bool, InferenceError> {
    let started = Instant::now();
    loop {
        match health(backend).await {
            Health::Ready => return Ok(true),
            Health::Down => return Ok(false),
            Health::Loading if started.elapsed() >= limit => {
                return Err(InferenceError::Backend(format!(
                    "a server at {} did not get ready within {} s; stop it if it hangs",
                    backend.effective_url(),
                    limit.as_secs()
                )));
            }
            Health::Loading => tokio::time::sleep(POLL).await,
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::os::unix::fs::PermissionsExt;

    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use wisp_config::WispConfig;

    use super::super::server::start_managed_server;
    use super::*;
    use crate::leftovers::process_start_time;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    /// Put an executable `script` at `path`. Another process writes the file: a test that starts a
    /// program meanwhile would inherit a file this one has open, and running it fails while
    /// anybody has it open for writing (ETXTBSY).
    pub(crate) fn install_script(path: &Path, script: &str) -> std::io::Result<()> {
        let (text, new) = (path.with_extension("text"), path.with_extension("new"));
        std::fs::write(&text, script)?;
        let copied = std::process::Command::new("cp")
            .arg(&text)
            .arg(&new)
            .status()?;
        if !copied.success() {
            return Err(std::io::Error::other("cp failed"));
        }
        std::fs::set_permissions(&new, std::fs::Permissions::from_mode(0o755))?;
        std::fs::rename(&new, path)
    }

    /// A custom server command whose address answers only while the process runs.
    pub(crate) struct FakeServer {
        pub(crate) backend: BackendConfig,
        dir: tempfile::TempDir,
        answers: tokio::task::JoinHandle<()>,
    }

    impl Drop for FakeServer {
        fn drop(&mut self) {
            self.answers.abort();
        }
    }

    impl FakeServer {
        pub(crate) async fn new() -> std::io::Result<Self> {
            let dir = tempfile::TempDir::new()?;
            let pid_file = dir.path().join("pid");
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
            let mut backend = BackendConfig::primary_default();
            let address = listener.local_addr()?;
            backend.url = Some(format!("http://{address}"));
            // Names its log, which no other test may write to.
            backend.model = Some(format!("wisp-test-{}", address.port()));
            backend.exec.cmd = Some("sh".to_string());
            let script = "echo >> starts; sleep 0.2; echo $$ > new; mv new pid; exec sleep 60";
            backend.exec.args = vec!["-c".to_string(), script.to_string()];
            backend.exec.cwd = Some(dir.path().display().to_string());
            let answers = tokio::spawn(async move {
                while let Ok((mut conn, _)) = listener.accept().await {
                    let pid = std::fs::read_to_string(&pid_file).unwrap_or_default();
                    let up = pid.trim().parse().ok().and_then(process_start_time);
                    if up.is_some() {
                        answer(&mut conn, "200 OK").await;
                    }
                }
            });
            Ok(Self {
                backend,
                dir,
                answers,
            })
        }

        /// How often the command ran.
        pub(crate) fn starts(&self) -> usize {
            std::fs::read_to_string(self.dir.path().join("starts")).map_or(0, |s| s.lines().count())
        }

        pub(crate) async fn is_up(&self) -> bool {
            backend_healthy(&self.backend).await
        }
    }

    async fn answer(conn: &mut (impl AsyncReadExt + AsyncWriteExt + Unpin), status: &str) {
        let mut buf = [0u8; 1024];
        // A client that goes away is simply not answered.
        let _ = conn.read(&mut buf).await;
        let reply = format!("HTTP/1.1 {status}\r\ncontent-length: 0\r\nconnection: close\r\n\r\n");
        let _ = conn.write_all(reply.as_bytes()).await;
    }

    #[tokio::test]
    async fn two_starts_at_once_give_one_server() -> TestResult {
        let fake = FakeServer::new().await?;
        // Logs, locks and notes of these tests stay out of the user's folders.
        let log = super::super::server_log_path_for(&fake.backend);
        assert!(log.starts_with(state_dir()), "{}", log.display());
        assert!(!state_dir().starts_with(wisp_config::default_state_dir()));
        let config = WispConfig::baseline();
        let start = || start_managed_server(&config, &fake.backend, None);
        let (a, b) = tokio::join!(start(), start());
        let (a, b) = (a?, b?);
        assert_eq!(fake.starts(), 1);
        assert!(a.newly_started() != b.newly_started() && a.pid.is_some());
        assert_eq!(a.pid, b.pid);

        a.stop().await;
        assert!(fake.is_up().await, "the other hold keeps it");
        b.stop().await;
        assert!(!fake.is_up().await);
        start().await?.stop().await;
        assert_eq!(fake.starts(), 2);
        Ok(())
    }

    #[tokio::test]
    async fn a_loading_server_is_waited_for_and_kept() -> TestResult {
        let dir = tempfile::TempDir::new()?;
        let (sock, model) = (dir.path().join("s.sock"), dir.path().join("m.gguf"));
        std::fs::write(&model, "GGUF")?;
        let listener = tokio::net::UnixListener::bind(&sock)?;
        let mut backend = BackendConfig::primary_default();
        backend.url = None;
        backend.llama.host = sock.display().to_string();
        backend.llama.model = Some(model.display().to_string());
        // Starting one would fail.
        backend.llama.bin = "/nonexistent/llama-server".to_string();
        let answers = tokio::spawn(async move {
            // The first connection gets no answer at all, as from a server that is swapped out.
            let _silent = listener.accept().await;
            let mut left = 3;
            while let Ok((mut conn, _)) = listener.accept().await {
                // One of these only checks that somebody listens.
                let status = if left > 0 {
                    "503 Service Unavailable"
                } else {
                    "200 OK"
                };
                left -= i32::from(left > 0);
                tokio::spawn(async move { answer(&mut conn, status).await });
            }
        });
        let server = start_managed_server(&WispConfig::baseline(), &backend, None).await?;
        assert!(server.is_external() && server.pid.is_none());
        server.stop().await;
        assert!(sock.exists() && backend_healthy(&backend).await);
        answers.abort();
        Ok(())
    }

    #[tokio::test]
    async fn a_start_lock_keeps_others_out_until_it_is_dropped() -> TestResult {
        let dir = tempfile::TempDir::new()?;
        let locks = dir.path().join("locks");
        let lock =
            |ms| StartLock::acquire_in(&locks, "unix:///run/x.sock", Duration::from_millis(ms));
        let held = lock(0).await?.ok_or("no locks here")?;
        let mode = |p: &Path| std::fs::metadata(p).map(|m| m.permissions().mode() & 0o777);
        assert_eq!((mode(&locks)?, mode(&held.path)?), (0o700, 0o600));
        assert!(lock(50).await.is_err());
        let (next, ()) = tokio::join!(lock(5000), async {
            tokio::time::sleep(Duration::from_millis(50)).await;
            drop(held);
        });
        let next = next?.ok_or("no lock")?;
        assert!(next.path.exists() && lock(0).await.is_err());
        drop(next);
        assert_eq!(std::fs::read_dir(&locks)?.count(), 0);

        // Where that is impossible, wisp works without it.
        std::fs::write(dir.path().join("file"), "")?;
        let none = StartLock::acquire_in(&dir.path().join("file"), "x", Duration::ZERO).await?;
        assert!(none.is_none());
        Ok(())
    }
}
