//! `wisp undo [SESSION_ID]`: revert the file writes a run made, newest first.

use std::process::ExitCode;

use anyhow::{Result, bail};
use wisp_core::config::WispConfig;
use wisp_core::store::EventStore;
use wisp_core::store::journal::{read_journal, undo_entries};

use crate::client::current_cwd_string;
use crate::output::{CliOutput, UndoView};

/// Status 1 when some files could not be reverted; the report names them.
pub(crate) fn cmd_undo(
    config: &WispConfig,
    session_id: Option<String>,
    force: bool,
    dry_run: bool,
    out: &CliOutput,
) -> Result<ExitCode> {
    let view = undo_session(config, session_id, force, dry_run)?;
    out.emit(&view)?;
    Ok(if dry_run || view.complete() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

/// Revert a run's file writes and return what happened, without printing.
pub(crate) fn undo_session(
    config: &WispConfig,
    session_id: Option<String>,
    force: bool,
    dry_run: bool,
) -> Result<UndoView> {
    let store = EventStore::open(&config.db_path)?;
    let session_id = match session_id {
        Some(id) => id,
        None => {
            let cwd = current_cwd_string();
            match store.latest_undoable_session(Some(&cwd))? {
                Some(s) => s.id,
                None => bail!("nothing to undo: no wisp run in {cwd} has edits left to revert"),
            }
        }
    };
    let journal = store.edit_journal(&session_id);
    if !journal.path().exists() {
        bail!("session {session_id} has no edits to undo (none made, or already undone)");
    }
    let entries = read_journal(journal.path())?;
    let report = undo_entries(&entries, force, dry_run)?;
    // Retire the journal only when everything was reverted, so a conflicting file can still
    // be undone later with --force.
    let view = UndoView {
        session_id,
        dry_run,
        report,
    };
    if !dry_run && view.complete() {
        store.mark_undone(&view.session_id)?;
    }
    Ok(view)
}
