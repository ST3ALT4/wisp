//! Pooled HTTP/1.1, HTTPS (TLS 1.2/1.3 via `rustls`), and Unix Domain Socket client powered by `hyper`.

use std::collections::BTreeMap;
use std::future::Future;
use std::io;
use std::path::PathBuf;
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use bytes::Bytes;
use http::header::{HeaderName, HeaderValue};
use http::{Method, Request, Uri, header};
use http_body_util::{BodyExt, Either, Empty, Full};
use hyper::body::Incoming;
use hyper_rustls::{HttpsConnector, HttpsConnectorBuilder};
use hyper_util::client::legacy::Client;
use hyper_util::client::legacy::connect::{Connected, Connection, HttpConnector};
use hyper_util::rt::{TokioExecutor, TokioIo, TokioTimer};
use tokio::net::UnixStream;
use tokio::sync::mpsc;
use tokio::time::timeout;
use tower_service::Service;

use crate::InferenceError;

/// Maximum buffered one-shot JSON response size (`4 MiB`).
const MAX_BODY_BYTES: usize = 4 * 1024 * 1024;

/// Maximum error body snippet captured when the backend responds with non-2xx HTTP status (`4 KiB`).
const MAX_ERROR_BODY_BYTES: usize = 4 * 1024;

type ReqBody = Either<Empty<Bytes>, Full<Bytes>>;

#[derive(Debug, Clone)]
enum EndpointKind {
    Tcp {
        scheme_authority: String,
        base_path: String,
    },
    Unix {
        base_path: String,
    },
}

#[derive(Debug)]
struct UnixIo(UnixStream);

impl tokio::io::AsyncRead for UnixIo {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut tokio::io::ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        Pin::new(&mut self.get_mut().0).poll_read(cx, buf)
    }
}

impl tokio::io::AsyncWrite for UnixIo {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.get_mut().0).poll_write(cx, buf)
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.get_mut().0).poll_flush(cx)
    }

    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.get_mut().0).poll_shutdown(cx)
    }

    fn is_write_vectored(&self) -> bool {
        self.0.is_write_vectored()
    }

    fn poll_write_vectored(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.get_mut().0).poll_write_vectored(cx, bufs)
    }
}

impl Connection for UnixIo {
    fn connected(&self) -> Connected {
        Connected::new()
    }
}

#[derive(Clone)]
struct UnixConnector {
    socket_path: PathBuf,
    connect_timeout: Duration,
}

impl Service<Uri> for UnixConnector {
    type Response = TokioIo<UnixIo>;
    type Error = io::Error;
    type Future = Pin<Box<dyn Future<Output = Result<Self::Response, Self::Error>> + Send>>;

    fn poll_ready(&mut self, _cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, _uri: Uri) -> Self::Future {
        let socket_path = self.socket_path.clone();
        let connect_timeout = self.connect_timeout;
        Box::pin(async move {
            let stream = timeout(connect_timeout, UnixStream::connect(&socket_path))
                .await
                .map_err(|_| {
                    io::Error::new(
                        io::ErrorKind::TimedOut,
                        format!("connect to {} timed out", socket_path.display()),
                    )
                })??;
            Ok(TokioIo::new(UnixIo(stream)))
        })
    }
}

#[derive(Clone)]
enum PoolClient {
    Tcp(Client<HttpsConnector<HttpConnector>, ReqBody>),
    Unix(Client<UnixConnector, ReqBody>),
}

/// Pooled HTTP/1.1 keep-alive client supporting `http://`, `https://`, and `unix://` servers.
#[derive(Clone)]
pub struct LocalHttpClient {
    endpoint: EndpointKind,
    pool: PoolClient,
    default_headers: Vec<(HeaderName, HeaderValue)>,
    stream_policy: StreamPolicy,
}

/// Retry and stall rules for streaming completions ([`LocalHttpClient::post_json_stream`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamPolicy {
    /// Extra attempts after the first when the request fails before any data streams
    /// (connection errors, HTTP 429 / 500 / 502 / 503 / 504).
    pub retries: u32,
    /// Delay before the first retry; doubles each time (capped at 30 s). `Retry-After` wins.
    pub initial_backoff: Duration,
    /// Longest wait for the response headers and the first body chunk together. CPU prompt
    /// processing can take minutes.
    pub first_chunk_timeout: Duration,
    /// Longest gap between later chunks before the stream counts as stalled.
    pub idle_timeout: Duration,
}

impl Default for StreamPolicy {
    fn default() -> Self {
        Self {
            retries: 3,
            initial_backoff: Duration::from_millis(500),
            first_chunk_timeout: Duration::from_secs(900),
            idle_timeout: Duration::from_secs(180),
        }
    }
}

/// Longest backoff between stream retries.
const MAX_BACKOFF: Duration = Duration::from_secs(30);

/// A failed request, with whether trying again could help.
struct SendFailure {
    err: InferenceError,
    retryable: bool,
    retry_after: Option<Duration>,
}

impl std::fmt::Debug for LocalHttpClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let header_names: Vec<&str> = self
            .default_headers
            .iter()
            .map(|(k, _)| k.as_str())
            .collect();
        f.debug_struct("LocalHttpClient")
            .field("endpoint", &self.endpoint)
            .field("header_keys", &header_names)
            .finish()
    }
}

impl LocalHttpClient {
    /// Parse a local/remote `http://host:port[/prefix]`, `https://host[/prefix]`, or `unix:///path/to.sock` endpoint.
    pub fn new(base_url: &str, connect_timeout: Duration) -> Result<Self, InferenceError> {
        Self::with_headers(base_url, connect_timeout, &BTreeMap::new())
    }

    /// Parse an endpoint and attach persistent custom HTTP headers (such as `Authorization: Bearer ...`).
    pub fn with_headers(
        base_url: &str,
        connect_timeout: Duration,
        headers: &BTreeMap<String, String>,
    ) -> Result<Self, InferenceError> {
        let parsed_headers = compile_headers(headers)?;
        let trimmed = base_url.trim().trim_end_matches('/');

        if let Some(sock) = trimmed
            .strip_prefix("unix://")
            .or_else(|| trimmed.strip_prefix("http+unix://"))
        {
            if sock.is_empty() {
                return Err(InferenceError::Config("empty unix socket path".to_string()));
            }
            let endpoint = EndpointKind::Unix {
                base_path: String::new(),
            };
            let connector = UnixConnector {
                socket_path: PathBuf::from(sock),
                connect_timeout,
            };
            let client = Client::builder(TokioExecutor::new())
                .pool_idle_timeout(Duration::from_secs(60))
                .pool_timer(TokioTimer::new())
                .pool_max_idle_per_host(4)
                .build(connector);
            return Ok(Self {
                endpoint,
                pool: PoolClient::Unix(client),
                default_headers: parsed_headers,
                stream_policy: StreamPolicy::default(),
            });
        }

        let scheme = if trimmed.starts_with("https://") {
            "https"
        } else if trimmed.starts_with("http://") {
            "http"
        } else {
            return Err(InferenceError::Config(format!(
                "unsupported scheme in '{trimmed}' (expected http://, https://, or unix://)"
            )));
        };

        let uri: Uri = trimmed
            .parse()
            .map_err(|e| InferenceError::Config(format!("invalid URL '{trimmed}': {e}")))?;
        let authority = uri
            .authority()
            .ok_or_else(|| InferenceError::Config(format!("missing host/port in '{trimmed}'")))?
            .as_str()
            .to_string();
        let base_path = match uri.path() {
            "/" | "" => String::new(),
            p => p.trim_end_matches('/').to_string(),
        };

        let mut http_connector = HttpConnector::new();
        http_connector.enforce_http(false);
        http_connector.set_nodelay(true);
        http_connector.set_keepalive(Some(Duration::from_secs(30)));
        http_connector.set_connect_timeout(Some(connect_timeout));

        let https_connector = HttpsConnectorBuilder::new()
            .with_webpki_roots()
            .https_or_http()
            .enable_http1()
            .wrap_connector(http_connector);

        let client = Client::builder(TokioExecutor::new())
            .pool_idle_timeout(Duration::from_secs(60))
            .pool_timer(TokioTimer::new())
            .pool_max_idle_per_host(4)
            .build(https_connector);

        Ok(Self {
            endpoint: EndpointKind::Tcp {
                scheme_authority: format!("{scheme}://{authority}"),
                base_path,
            },
            pool: PoolClient::Tcp(client),
            default_headers: parsed_headers,
            stream_policy: StreamPolicy::default(),
        })
    }

    /// Perform a bounded HTTP `GET` returning raw response bytes.
    pub async fn get_bytes(
        &self,
        path: &str,
        req_timeout: Duration,
    ) -> Result<Vec<u8>, InferenceError> {
        timeout(req_timeout, self.request_bytes(Method::GET, path, None))
            .await
            .map_err(|_| InferenceError::Http(format!("GET {path} timed out")))?
    }

    /// Perform a bounded HTTP `POST` with JSON bytes, returning raw response bytes.
    pub async fn post_json_bytes(
        &self,
        path: &str,
        body: &[u8],
        req_timeout: Duration,
    ) -> Result<Vec<u8>, InferenceError> {
        timeout(
            req_timeout,
            self.request_bytes(Method::POST, path, Some(body)),
        )
        .await
        .map_err(|_| InferenceError::Http(format!("POST {path} timed out")))?
    }

    /// Replace the retry and stall rules used by [`Self::post_json_stream`].
    #[must_use]
    #[cfg(test)]
    pub const fn with_stream_policy(mut self, policy: StreamPolicy) -> Self {
        self.stream_policy = policy;
        self
    }

    /// Perform a streaming HTTP `POST` with JSON bytes, returning decoded payload chunks.
    pub async fn post_json_stream(
        &self,
        path: &str,
        body: &[u8],
    ) -> Result<mpsc::Receiver<Result<Bytes, InferenceError>>, InferenceError> {
        let policy = self.stream_policy;
        let mut attempt = 0u32;
        let (resp, first_wait) = loop {
            let sent = Instant::now();
            let send = self.send_classified(Method::POST, path, Some(body));
            // Some servers send no headers until the prompt is processed.
            let Ok(result) = timeout(policy.first_chunk_timeout, send).await else {
                return Err(stalled(policy.first_chunk_timeout));
            };
            match result {
                Ok(resp) => {
                    break (
                        resp,
                        policy.first_chunk_timeout.saturating_sub(sent.elapsed()),
                    );
                }
                Err(f) if f.retryable && attempt < policy.retries => {
                    // Nothing has streamed yet, so resending cannot duplicate output.
                    let backoff = f.retry_after.unwrap_or_else(|| {
                        policy
                            .initial_backoff
                            .saturating_mul(2u32.saturating_pow(attempt))
                    });
                    let wait = backoff.min(MAX_BACKOFF);
                    attempt += 1;
                    tracing::warn!(
                        error = %f.err,
                        attempt,
                        wait_ms = u64::try_from(wait.as_millis()).unwrap_or(u64::MAX),
                        "inference request failed; retrying"
                    );
                    tokio::time::sleep(wait).await;
                }
                Err(f) => return Err(f.err),
            }
        };
        let (tx, rx) = mpsc::channel(64);

        tokio::spawn(async move {
            let mut body_stream = std::pin::pin!(resp.into_body());
            let (mut wait, mut limit) = (first_wait, policy.first_chunk_timeout);
            loop {
                let next = tokio::select! {
                    // Nobody reads any more: dropping the body closes the connection, which tells
                    // the server to stop, also in the middle of a long prompt.
                    () = tx.closed() => return,
                    next = timeout(wait, body_stream.frame()) => next,
                };
                let Ok(next) = next else {
                    let _ = tx.send(Err(stalled(limit))).await;
                    return;
                };
                let Some(frame_res) = next else {
                    return;
                };
                (wait, limit) = (policy.idle_timeout, policy.idle_timeout);
                match frame_res {
                    Ok(frame) => {
                        if let Ok(chunk) = frame.into_data()
                            && !chunk.is_empty()
                            && tx.send(Ok(chunk)).await.is_err()
                        {
                            return;
                        }
                    }
                    Err(err) => {
                        let _ = tx.send(Err(transport_error(&err))).await;
                        return;
                    }
                }
            }
        });

        Ok(rx)
    }

    async fn request_bytes(
        &self,
        method: Method,
        path: &str,
        body: Option<&[u8]>,
    ) -> Result<Vec<u8>, InferenceError> {
        let resp = self.send_request(method, path, body).await?;
        collect_bounded_body(resp.into_body(), MAX_BODY_BYTES).await
    }

    async fn send_request(
        &self,
        method: Method,
        path: &str,
        body: Option<&[u8]>,
    ) -> Result<hyper::Response<Incoming>, InferenceError> {
        self.send_classified(method, path, body)
            .await
            .map_err(|f| f.err)
    }

    /// Send once, classifying failures: connection errors and 429/5xx-overload are retryable.
    async fn send_classified(
        &self,
        method: Method,
        path: &str,
        body: Option<&[u8]>,
    ) -> Result<hyper::Response<Incoming>, SendFailure> {
        let fatal = |err: InferenceError| SendFailure {
            err,
            retryable: false,
            retry_after: None,
        };
        let uri = self.build_uri(path).map_err(fatal)?;
        let mut builder = Request::builder().method(method).uri(uri);
        for (k, v) in &self.default_headers {
            builder = builder.header(k, v);
        }
        if body.is_some() {
            builder = builder.header(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/json"),
            );
        }
        let req_body = match body {
            Some(bytes) => Either::Right(Full::new(Bytes::copy_from_slice(bytes))),
            None => Either::Left(Empty::new()),
        };
        let req = builder.body(req_body).map_err(|e| {
            fatal(InferenceError::Http(format!(
                "failed building request for {path}: {e}"
            )))
        })?;

        // A transport failure (refused, reset, server restarting) may well succeed next time.
        let resp = match &self.pool {
            PoolClient::Tcp(client) => client.request(req).await,
            PoolClient::Unix(client) => client.request(req).await,
        }
        .map_err(|e| SendFailure {
            err: transport_error(&e),
            retryable: true,
            retry_after: None,
        })?;

        let status = resp.status();
        if !status.is_success() {
            let retry_after = resp
                .headers()
                .get(header::RETRY_AFTER)
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.trim().parse::<u64>().ok())
                .map(Duration::from_secs);
            let err_bytes = body_start(resp.into_body(), MAX_ERROR_BODY_BYTES).await;
            let preview = String::from_utf8_lossy(&err_bytes);
            return Err(SendFailure {
                err: InferenceError::Backend(format!(
                    "backend returned HTTP {}: {}",
                    status.as_u16(),
                    preview.trim()
                )),
                // Overload / still loading: worth another try. Other 4xx/5xx are not.
                retryable: matches!(status.as_u16(), 429 | 500 | 502 | 503 | 504),
                retry_after,
            });
        }

        Ok(resp)
    }

    fn build_uri(&self, path: &str) -> Result<Uri, InferenceError> {
        let norm_path = if path.starts_with('/') {
            path.to_string()
        } else {
            format!("/{path}")
        };
        let raw = match &self.endpoint {
            EndpointKind::Tcp {
                scheme_authority,
                base_path,
            } => format!("{scheme_authority}{base_path}{norm_path}"),
            EndpointKind::Unix { base_path } => {
                format!("http://localhost{base_path}{norm_path}")
            }
        };
        raw.parse::<Uri>()
            .map_err(|e| InferenceError::Http(format!("invalid request URI '{raw}': {e}")))
    }
}

fn compile_headers(
    headers: &BTreeMap<String, String>,
) -> Result<Vec<(HeaderName, HeaderValue)>, InferenceError> {
    let mut out = Vec::with_capacity(headers.len());
    for (k, v) in headers {
        let name = HeaderName::from_bytes(k.trim().as_bytes())
            .map_err(|e| InferenceError::Config(format!("invalid HTTP header name '{k}': {e}")))?;
        let val = HeaderValue::from_str(v.trim()).map_err(|e| {
            InferenceError::Config(format!("invalid HTTP header value for '{k}': {e}"))
        })?;
        out.push((name, val));
    }
    Ok(out)
}

fn stalled(limit: Duration) -> InferenceError {
    InferenceError::Http(format!(
        "inference stream stalled: no data for {}s",
        limit.as_secs()
    ))
}

/// The error with its causes: `hyper` itself says only `client error (Connect)`.
fn transport_error(err: &dyn std::error::Error) -> InferenceError {
    let mut text = err.to_string();
    let mut cause = err.source();
    while let Some(inner) = cause {
        let part = inner.to_string();
        if !text.contains(&part) {
            text.push_str(": ");
            text.push_str(&part);
        }
        cause = inner.source();
    }
    InferenceError::Http(text)
}

/// Up to `max_bytes` from the start of an error page; what cannot be read is left out.
async fn body_start(body: Incoming, max_bytes: usize) -> Vec<u8> {
    let mut out = Vec::new();
    let mut stream = std::pin::pin!(body);
    while out.len() < max_bytes
        && let Some(Ok(frame)) = stream.frame().await
    {
        if let Ok(chunk) = frame.into_data() {
            out.extend_from_slice(&chunk[..chunk.len().min(max_bytes - out.len())]);
        }
    }
    out
}

async fn collect_bounded_body(body: Incoming, max_bytes: usize) -> Result<Vec<u8>, InferenceError> {
    let mut out = Vec::new();
    let mut stream = std::pin::pin!(body);
    while let Some(frame_res) = stream.frame().await {
        let frame = frame_res.map_err(|e| transport_error(&e))?;
        if let Ok(chunk) = frame.into_data() {
            if out.len().saturating_add(chunk.len()) > max_bytes {
                return Err(InferenceError::Http(format!(
                    "response body exceeded {max_bytes} byte cap"
                )));
            }
            out.extend_from_slice(&chunk);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, UnixListener};

    use super::*;

    #[tokio::test]
    async fn tcp_client_reuses_keepalive_sends_headers_and_decodes_chunked_stream()
    -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;

        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await?;
            let mut req_buf = [0u8; 2048];
            let n1 = sock.read(&mut req_buf).await?;
            let req_str = String::from_utf8_lossy(&req_buf[..n1]);
            assert!(
                req_str
                    .to_ascii_lowercase()
                    .contains("authorization: bearer sk-test")
            );
            let body1 = br#"{"ok":true}"#;
            let resp1 = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n",
                body1.len()
            );
            sock.write_all(resp1.as_bytes()).await?;
            sock.write_all(body1).await?;

            // Second request must reuse the exact same TCP socket.
            let n2 = sock.read(&mut req_buf).await?;
            assert!(n2 > 0);
            let resp2 = "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n";
            sock.write_all(resp2.as_bytes()).await?;
            Ok::<_, Box<dyn std::error::Error + Send + Sync>>(())
        });

        let mut headers = BTreeMap::new();
        headers.insert("Authorization".to_string(), "Bearer sk-test".to_string());
        let client = LocalHttpClient::with_headers(
            &format!("http://{addr}/v1"),
            Duration::from_secs(2),
            &headers,
        )?;
        assert!(!format!("{client:?}").contains("sk-test"));

        let b1 = client.get_bytes("/models", Duration::from_secs(2)).await?;
        assert_eq!(b1, br#"{"ok":true}"#);

        let mut rx = client.post_json_stream("/chat/completions", b"{}").await?;
        let mut collected = Vec::new();
        while let Some(chunk) = rx.recv().await {
            collected.extend_from_slice(&chunk?);
        }
        assert_eq!(collected, b"hello world");
        server.await??;
        Ok(())
    }

    #[tokio::test]
    async fn unix_socket_client_handles_http_requests()
    -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let dir = tempfile::TempDir::new()?;
        let sock = dir.path().join("llama.sock");
        let listener = UnixListener::bind(&sock)?;

        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await?;
            let mut req_buf = [0u8; 1024];
            let _ = stream.read(&mut req_buf).await?;
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
                .await?;
            Ok::<_, Box<dyn std::error::Error + Send + Sync>>(())
        });

        let client = LocalHttpClient::new(
            &format!("unix://{}", sock.display()),
            Duration::from_secs(2),
        )?;
        let res = client.get_bytes("/health", Duration::from_secs(2)).await?;
        assert_eq!(res, b"ok");
        server.await??;
        Ok(())
    }

    #[tokio::test]
    async fn chunked_decoder_waits_for_delayed_trailer_before_reusing_keepalive()
    -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;

        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await?;
            let mut req_buf = [0u8; 2048];
            let _ = sock.read(&mut req_buf).await?;
            sock.write_all(
                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n0\r\n",
            )
            .await?;
            tokio::time::sleep(Duration::from_millis(15)).await;
            sock.write_all(b"\r\n").await?;

            // Second request on the exact same pooled TCP connection must parse cleanly.
            let n2 = sock.read(&mut req_buf).await?;
            assert!(n2 > 0);
            sock.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
                .await?;
            Ok::<_, Box<dyn std::error::Error + Send + Sync>>(())
        });

        let client = LocalHttpClient::new(&format!("http://{addr}"), Duration::from_secs(2))?;
        let mut rx = client
            .post_json_stream("/v1/chat/completions", b"{}")
            .await?;
        let mut first = Vec::new();
        while let Some(chunk) = rx.recv().await {
            first.extend_from_slice(&chunk?);
        }
        assert_eq!(first, b"hello");

        let second = client.get_bytes("/health", Duration::from_secs(2)).await?;
        assert_eq!(second, b"ok");
        server.await??;
        Ok(())
    }

    #[tokio::test]
    async fn accepts_https_rejects_bad_schemes_and_reports_http_errors_and_size_caps()
    -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let https_client =
            LocalHttpClient::new("https://api.openai.com/v1", Duration::from_secs(2))?;
        let built = https_client.build_uri("/chat/completions")?;
        assert_eq!(
            built.to_string(),
            "https://api.openai.com/v1/chat/completions"
        );

        let err = LocalHttpClient::new("ftp://example.com:8080", Duration::from_secs(2));
        assert!(matches!(err, Err(InferenceError::Config(_))));

        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await?;
            let mut req_buf = [0u8; 1024];
            let _ = sock.read(&mut req_buf).await?;
            sock.write_all(
                b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 13\r\nConnection: close\r\n\r\nmodel loading",
            )
            .await?;

            let (mut sock2, _) = listener.accept().await?;
            let _ = sock2.read(&mut req_buf).await?;
            let oversize = vec![b'x'; MAX_BODY_BYTES + 128];
            let hdr = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                oversize.len()
            );
            sock2.write_all(hdr.as_bytes()).await?;
            let _ = sock2.write_all(&oversize).await;
            Ok::<_, Box<dyn std::error::Error + Send + Sync>>(())
        });

        let client = LocalHttpClient::new(&format!("http://{addr}"), Duration::from_secs(2))?;
        let status_err = client
            .get_bytes("/v1/models", Duration::from_secs(2))
            .await
            .err()
            .ok_or("expected 503 error")?;
        assert!(status_err.to_string().contains("503"));
        assert!(status_err.to_string().contains("model loading"));

        let cap_err = client
            .get_bytes("/huge", Duration::from_secs(2))
            .await
            .err()
            .ok_or("expected cap error")?;
        assert!(cap_err.to_string().contains("exceeded"));
        server.await??;
        Ok(())
    }

    type TestResult = Result<(), Box<dyn std::error::Error + Send + Sync>>;

    fn fast_policy() -> StreamPolicy {
        StreamPolicy {
            retries: 3,
            initial_backoff: Duration::from_millis(10),
            first_chunk_timeout: Duration::from_millis(300),
            idle_timeout: Duration::from_millis(300),
        }
    }

    /// Accept one connection, read the request, write `response`, close.
    async fn serve_once(listener: &TcpListener, response: &[u8]) -> TestResult {
        let (mut sock, _) = listener.accept().await?;
        let mut buf = [0u8; 4096];
        let _ = sock.read(&mut buf).await?;
        sock.write_all(response).await?;
        sock.shutdown().await?;
        Ok(())
    }

    async fn drain(
        mut rx: mpsc::Receiver<Result<Bytes, InferenceError>>,
    ) -> Result<String, InferenceError> {
        let mut out = String::new();
        while let Some(chunk) = rx.recv().await {
            out.push_str(&String::from_utf8_lossy(&chunk?));
        }
        Ok(out)
    }

    #[tokio::test]
    async fn stream_retries_overload_then_succeeds() -> TestResult {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let server = tokio::spawn(async move {
            let busy = b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 7\r\nConnection: close\r\n\r\nloading";
            serve_once(&listener, busy).await?;
            let limited = b"HTTP/1.1 429 Too Many Requests\r\nRetry-After: 0\r\nContent-Length: 4\r\nConnection: close\r\n\r\nslow";
            serve_once(&listener, limited).await?;
            let ok = b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\nhello";
            serve_once(&listener, ok).await
        });
        let client = LocalHttpClient::new(&format!("http://{addr}"), Duration::from_secs(2))?
            .with_stream_policy(fast_policy());
        let rx = client
            .post_json_stream("/v1/chat/completions", b"{}")
            .await?;
        assert_eq!(drain(rx).await?, "hello");
        server.await??;
        Ok(())
    }

    #[tokio::test]
    async fn stream_does_not_retry_client_errors() -> TestResult {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let server = tokio::spawn(async move {
            let bad = b"HTTP/1.1 400 Bad Request\r\nContent-Length: 9\r\nConnection: close\r\n\r\nbad input";
            serve_once(&listener, bad).await
        });
        let client = LocalHttpClient::new(&format!("http://{addr}"), Duration::from_secs(2))?
            .with_stream_policy(fast_policy());
        let err = client
            .post_json_stream("/v1/chat/completions", b"{}")
            .await
            .err()
            .ok_or("expected a 400 error")?;
        assert!(err.to_string().contains("400"));
        // Only one connection was served; a retry would have hung on accept.
        server.await??;
        Ok(())
    }

    #[tokio::test]
    async fn a_server_that_never_answers_is_a_stall() -> TestResult {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await?;
            let mut buf = [0u8; 4096];
            // Reads the request, then nothing until the client gives up.
            while sock.read(&mut buf).await? > 0 {}
            Ok::<_, std::io::Error>(())
        });
        let client = LocalHttpClient::new(&format!("http://{addr}"), Duration::from_secs(2))?
            .with_stream_policy(fast_policy());
        let sent = client.post_json_stream("/v1/chat/completions", b"{}");
        let err = timeout(Duration::from_secs(10), sent).await?.err();
        assert!(err.is_some_and(|e| e.to_string().contains("stalled")));
        timeout(Duration::from_secs(10), server).await???;
        Ok(())
    }

    #[tokio::test]
    async fn dropping_the_stream_before_any_data_closes_the_connection() -> TestResult {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await?;
            let mut buf = [0u8; 4096];
            let _ = sock.read(&mut buf).await?;
            // Headers at once, then a long prompt.
            sock.write_all(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n")
                .await?;
            while sock.read(&mut buf).await? > 0 {}
            Ok::<_, std::io::Error>(())
        });
        let client = LocalHttpClient::new(&format!("http://{addr}"), Duration::from_secs(2))?;
        let raw = client
            .post_json_stream("/v1/chat/completions", b"{}")
            .await?;
        // Through the parser as well, as a cancelled run drops it.
        let events = crate::openai_sse::spawn_openai_sse_stream(
            raw,
            "m".to_string(),
            wisp_proto::BackendKind::OpenAi,
        );
        drop(events);
        timeout(Duration::from_secs(10), server).await???;
        Ok(())
    }

    #[tokio::test]
    async fn errors_name_the_cause_and_keep_the_start_of_a_long_page() -> TestResult {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let client = LocalHttpClient::new(&format!("http://{addr}"), Duration::from_secs(2))?;
        let server = tokio::spawn(async move {
            let page = format!("bad model name {}", "x".repeat(3 * MAX_ERROR_BODY_BYTES));
            let head = format!(
                "HTTP/1.1 400 Bad Request\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                page.len()
            );
            // The client may hang up before the whole page is sent.
            let _ = serve_once(&listener, format!("{head}{page}").as_bytes()).await;
        });
        let get = || client.get_bytes("/v1/models", Duration::from_secs(5));
        let err = get().await.err().ok_or("expected a 400")?.to_string();
        assert!(err.contains("bad model name"), "{err}");
        assert!(err.len() < MAX_ERROR_BODY_BYTES + 200, "{}", err.len());
        server.await?;

        // Nobody listens any more, unless a program that another test starts right now holds a
        // copy of the listener for a moment.
        let mut err = String::new();
        for _ in 0..20 {
            err = get().await.err().ok_or("expected a refusal")?.to_string();
            if err.to_lowercase().contains("refused") {
                return Ok(());
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        Err(format!("the cause is missing: {err}").into())
    }

    #[tokio::test]
    async fn stream_reports_a_stall() -> TestResult {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await?;
            let mut buf = [0u8; 4096];
            let _ = sock.read(&mut buf).await?;
            // Headers and one chunk, then silence (but keep the socket open).
            sock.write_all(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\nhi\r\n")
                .await?;
            tokio::time::sleep(Duration::from_secs(2)).await;
            Ok::<_, Box<dyn std::error::Error + Send + Sync>>(())
        });
        let client = LocalHttpClient::new(&format!("http://{addr}"), Duration::from_secs(2))?
            .with_stream_policy(fast_policy());
        let mut rx = client
            .post_json_stream("/v1/chat/completions", b"{}")
            .await?;
        let first = rx.recv().await.ok_or("no chunk")??;
        assert_eq!(&first[..], b"hi");
        let stalled = rx.recv().await.ok_or("no stall error")?;
        assert!(
            stalled
                .err()
                .is_some_and(|e| e.to_string().contains("stalled"))
        );
        server.abort();
        Ok(())
    }
}
