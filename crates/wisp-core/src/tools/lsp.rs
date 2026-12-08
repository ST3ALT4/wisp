//! IDE LSP query tool routed through the connected [`IdeBridge`].

use serde::Deserialize;
use wisp_ide::{IdeBridge, LspQuery, LspQueryKind};

use super::{ToolExecutionOutcome, ToolExecutor};
use crate::error::CoreError;

#[derive(Debug, Deserialize)]
struct LspQueryArgs {
    action: String,
    path: Option<String>,
    line: Option<u32>,
    col: Option<u32>,
    max_results: Option<usize>,
}

impl ToolExecutor {
    pub(super) async fn exec_lsp_query(
        &self,
        args_json: &str,
        ide: Option<&mut (dyn IdeBridge + 'static)>,
    ) -> Result<ToolExecutionOutcome, CoreError> {
        let args: LspQueryArgs = serde_json::from_str(args_json)?;
        let action = match args.action.trim().to_ascii_lowercase().as_str() {
            "diagnostics" => LspQueryKind::Diagnostics,
            "definition" => LspQueryKind::Definition,
            "references" => LspQueryKind::References,
            "hover" => LspQueryKind::Hover,
            "symbols" => LspQueryKind::Symbols,
            other => {
                return Err(CoreError::Inference(format!(
                    "unknown lsp_query action '{other}'"
                )));
            }
        };
        let Some(bridge) = ide else {
            return Ok(ToolExecutionOutcome {
                output: "lsp unavailable: no active IDE bridge connected".to_string(),
                truncated: false,
                summary: format!("lsp_query {} (unavailable)", args.action),
                edit_info: None,
            });
        };

        let query = LspQuery {
            action,
            path: args.path,
            line: args.line,
            col: args.col,
            max_results: args.max_results.unwrap_or(20).clamp(1, 50),
        };
        let output = match bridge.lsp_query(&query).await {
            Ok(res) => res,
            Err(err) => format!("lsp_query unavailable: {err}"),
        };
        Ok(ToolExecutionOutcome {
            output,
            truncated: false,
            summary: format!("lsp_query {}", args.action),
            edit_info: None,
        })
    }
}
