//! Editor-agnostic IDE adapter factory resolving [`wisp_ide::IdeBridge`] connections.

use wisp_ide::DynIdeBridge;
use wisp_ide::socket::SocketIdeBridge;
use wisp_proto::RunRequest;

use crate::config::WispConfig;

/// Resolve and connect an active [`IdeBridge`](wisp_ide::IdeBridge) for `run_req` / `config`.
///
/// Connects [`SocketIdeBridge`] over Unix Domain Socket NDJSON when `run_req.ide_socket`
/// or `config.ide.socket` is provided and `config.ide.adapter != "none"`.
pub async fn connect_ide_bridge(config: &WispConfig, run_req: &RunRequest) -> Option<DynIdeBridge> {
    let adapter = config.ide.adapter.trim().to_ascii_lowercase();
    if adapter == "none" {
        return None;
    }

    let socket = run_req
        .ide_socket
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            config
                .ide
                .socket
                .as_deref()
                .filter(|s| !s.trim().is_empty())
        });

    if let Some(sock) = socket
        && matches!(adapter.as_str(), "auto" | "socket" | "ide" | "nvim")
    {
        match SocketIdeBridge::connect(sock).await {
            Ok(bridge) => return Some(Box::new(bridge)),
            Err(err) => {
                tracing::warn!(socket = sock, error = %err, "failed connecting IDE socket bridge");
            }
        }
    }

    None
}
