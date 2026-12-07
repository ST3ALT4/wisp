//! Neovim-first IDE adapter factory resolving [`wisp_ide::IdeBridge`] connections.

use wisp_ide::DynIdeBridge;
use wisp_nvim::rpc::NvimRpcClient;
use wisp_proto::RunRequest;

use crate::config::WispConfig;

/// Resolve and connect an active [`IdeBridge`](wisp_ide::IdeBridge) for `run_req` / `config`.
///
/// Today this connects [`NvimRpcClient`] (`wisp-nvim`); future IDE backends can be wired here
/// cleanly by checking `config.ide.adapter`.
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
            run_req
                .nvim_socket
                .as_deref()
                .filter(|s| !s.trim().is_empty())
        })
        .or_else(|| {
            config
                .ide
                .socket
                .as_deref()
                .filter(|s| !s.trim().is_empty())
        })
        .or(config
            .nvim_socket
            .as_deref()
            .filter(|s| !s.trim().is_empty()));

    if matches!(adapter.as_str(), "auto" | "nvim")
        && let Some(sock) = socket
        && let Ok(client) = NvimRpcClient::connect(sock).await
    {
        return Some(Box::new(client));
    }

    None
}
