//! `wisp sessions` direct-store listing and transcript inspection handlers.

use anyhow::Result;
use wisp_core::config::WispConfig;
use wisp_core::store::EventStore;

use crate::cli::{SessionsAction, SessionsListArgs};
use crate::output::{CliOutput, SessionTranscriptReport, SessionsListReport};

pub(crate) fn cmd_sessions(
    config: &WispConfig,
    action: Option<SessionsAction>,
    list_args: SessionsListArgs,
    out: &CliOutput,
) -> Result<()> {
    let store = EventStore::open(&config.db_path)?;
    match action {
        Some(SessionsAction::Show { session_id }) => {
            let lines = store.load_session_lines(&session_id)?;
            out.emit(&SessionTranscriptReport { session_id, lines })
        }
        Some(SessionsAction::List(args)) => {
            let sessions = store.list_sessions(args.search.as_deref(), args.limit)?;
            out.emit(&SessionsListReport { sessions })
        }
        None => {
            let sessions = store.list_sessions(list_args.search.as_deref(), list_args.limit)?;
            out.emit(&SessionsListReport { sessions })
        }
    }
}
