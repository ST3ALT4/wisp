//! Editor-agnostic IDE adapter factory resolving [`wisp_ide::IdeBridge`] connections.

use wisp_ide::DynIdeBridge;
use wisp_proto::RunRequest;

use crate::config::WispConfig;

/// Resolve and connect an active [`IdeBridge`](wisp_ide::IdeBridge) for `run_req` / `config`.
///
/// External IDE adapters (such as `wisp-nvim` or other editor bridges) can be wired here
/// by checking `config.ide.adapter` and `run_req.ide_socket`.
pub async fn connect_ide_bridge(config: &WispConfig, run_req: &RunRequest) -> Option<DynIdeBridge> {
    let adapter = config.ide.adapter.trim().to_ascii_lowercase();
    if adapter == "none" {
        return None;
    }

    let _socket = run_req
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

    None
}
