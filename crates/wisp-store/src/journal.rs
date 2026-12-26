//! Per-session edit journal (`<session_id>.undo.jsonl`) and `wisp undo`.
//!
//! Before wisp writes a file it appends one entry holding the file's previous contents and a
//! hash of what it wrote. Undo walks the entries newest-first and restores each file, but only
//! if the file still holds exactly what wisp wrote; anything changed since is reported as a
//! conflict and left alone (unless forced).

use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use wisp_lua::trust::sha256_hex;

use crate::StoreError;
use crate::unix_epoch_secs;

/// Largest previous file content kept for undo; bigger files are journaled as unrecoverable.
const MAX_BEFORE_BYTES: usize = 8 * 1024 * 1024;

/// One recorded write.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JournalEntry {
    /// Absolute path written.
    pub file: String,
    /// Path as the model named it (for display).
    pub display: String,
    /// Whether the file existed before the write.
    pub existed: bool,
    /// Previous UTF-8 contents (`None` when it did not exist, or could not be kept).
    pub before: Option<String>,
    /// SHA-256 of the contents wisp wrote.
    pub after_sha256: String,
    /// Unix time of the write.
    pub ts: i64,
}

impl JournalEntry {
    /// Whether undo can restore this entry (a new file can always be removed).
    #[must_use]
    pub const fn recoverable(&self) -> bool {
        !self.existed || self.before.is_some()
    }
}

/// Append-only journal of the writes made in one session.
#[derive(Debug, Clone)]
pub struct EditJournal {
    path: PathBuf,
    lock: Arc<Mutex<()>>,
}

impl EditJournal {
    /// Journal stored at `path` (created on first write).
    #[must_use]
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            lock: Arc::new(Mutex::new(())),
        }
    }

    /// Journal file location.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Record that `abs_path` (shown as `display`) changed from `before` to `after`.
    pub fn record(
        &self,
        abs_path: &Path,
        display: &str,
        before: Option<&[u8]>,
        after: &[u8],
    ) -> Result<(), StoreError> {
        let kept_before = before
            .filter(|b| b.len() <= MAX_BEFORE_BYTES)
            .and_then(|b| std::str::from_utf8(b).ok())
            .map(str::to_owned);
        let entry = JournalEntry {
            file: abs_path.display().to_string(),
            display: display.to_string(),
            existed: before.is_some(),
            before: kept_before,
            after_sha256: sha256_hex(after),
            ts: unix_epoch_secs(),
        };
        let mut line = serde_json::to_string(&entry)?;
        line.push('\n');
        let _guard = self
            .lock
            .lock()
            .map_err(|_| StoreError::Internal("journal mutex poisoned".to_string()))?;
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        // One write, so a crash leaves the whole entry or a torn last line.
        f.write_all(line.as_bytes())?;
        Ok(())
    }
}

/// Read every entry of a journal file, oldest first.
///
/// An incomplete last line is skipped: wisp stopped while adding it, before it changed the file
/// that the entry is about.
pub fn read_journal(path: &Path) -> Result<Vec<JournalEntry>, StoreError> {
    let bytes = fs::read(path)?;
    let mut out = Vec::new();
    for line in bytes.split_inclusive(|b| *b == b'\n') {
        if line.trim_ascii().is_empty() {
            continue;
        }
        match serde_json::from_slice(line) {
            Ok(entry) => out.push(entry),
            Err(_) if !line.ends_with(b"\n") => {}
            Err(e) => return Err(e.into()),
        }
    }
    Ok(out)
}

/// What an undo did (or would do, for a dry run), by display path.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct UndoReport {
    /// Files put back to their previous contents.
    pub restored: Vec<String>,
    /// Files wisp created that were deleted again.
    pub removed: Vec<String>,
    /// Files changed after wisp wrote them, left untouched.
    pub conflicts: Vec<String>,
    /// Files whose previous contents were not kept (binary or too large).
    pub unrecoverable: Vec<String>,
}

/// Undo `entries` newest-first. With `force`, files changed since wisp wrote them are
/// reverted anyway; with `dry_run`, nothing is touched.
pub fn undo_entries(
    entries: &[JournalEntry],
    force: bool,
    dry_run: bool,
) -> Result<UndoReport, StoreError> {
    let mut report = UndoReport::default();
    // Files where an undo was refused: older writes to the same file must stay too, or the
    // chain would restore an intermediate state over the user's edits.
    let mut blocked: Vec<&str> = Vec::new();
    // Contents each file would have after the entries undone so far (`None` = deleted), so a
    // dry run walks the chain exactly like a real undo.
    let mut simulated: HashMap<&str, Option<Vec<u8>>> = HashMap::new();
    for entry in entries.iter().rev() {
        if blocked.contains(&entry.file.as_str()) {
            continue;
        }
        let path = Path::new(&entry.file);
        let current = match simulated.get(entry.file.as_str()) {
            Some(state) => state.clone(),
            None => fs::read(path).ok(),
        };
        let unchanged = current
            .as_deref()
            .is_some_and(|c| sha256_hex(c) == entry.after_sha256);
        if !unchanged && !force {
            push_unique(&mut report.conflicts, &entry.display);
            blocked.push(&entry.file);
            continue;
        }
        if !entry.recoverable() {
            push_unique(&mut report.unrecoverable, &entry.display);
            blocked.push(&entry.file);
            continue;
        }
        match &entry.before {
            Some(before) => {
                if !dry_run {
                    fs::write(path, before)?;
                }
                simulated.insert(&entry.file, Some(before.clone().into_bytes()));
                push_unique(&mut report.restored, &entry.display);
            }
            None => {
                if !dry_run && current.is_some() {
                    fs::remove_file(path)?;
                }
                simulated.insert(&entry.file, None);
                push_unique(&mut report.removed, &entry.display);
            }
        }
    }
    // A file first created then edited is "removed", not also "restored".
    report.restored.retain(|f| !report.removed.contains(f));
    Ok(report)
}

fn push_unique(list: &mut Vec<String>, item: &str) {
    if !list.iter().any(|x| x == item) {
        list.push(item.to_string());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(
        journal: &EditJournal,
        path: &Path,
        display: &str,
        after: &str,
    ) -> Result<(), StoreError> {
        let before = fs::read(path).ok();
        journal.record(path, display, before.as_deref(), after.as_bytes())?;
        fs::write(path, after)?;
        Ok(())
    }

    #[test]
    fn undo_restores_chain_and_removes_created_files() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::TempDir::new()?;
        let a = dir.path().join("a.rs");
        let b = dir.path().join("b.rs");
        fs::write(&a, "v0")?;
        let journal = EditJournal::new(dir.path().join("s.undo.jsonl"));
        write(&journal, &a, "a.rs", "v1")?;
        write(&journal, &a, "a.rs", "v2")?;
        write(&journal, &b, "b.rs", "new")?;
        write(&journal, &b, "b.rs", "newer")?;

        let entries = read_journal(journal.path())?;
        assert_eq!(entries.len(), 4);
        let dry = undo_entries(&entries, false, true)?;
        assert_eq!(dry.restored, vec!["a.rs"]);
        assert_eq!(dry.removed, vec!["b.rs"]);
        assert_eq!(
            fs::read_to_string(&a)?,
            "v2",
            "dry run must not touch files"
        );

        let done = undo_entries(&entries, false, false)?;
        assert_eq!(done, dry);
        assert_eq!(fs::read_to_string(&a)?, "v0");
        assert!(!b.exists());
        Ok(())
    }

    #[test]
    fn a_torn_last_entry_does_not_block_undo() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::TempDir::new()?;
        let a = dir.path().join("a.rs");
        fs::write(&a, "v0")?;
        let journal = EditJournal::new(dir.path().join("s.undo.jsonl"));
        write(&journal, &a, "a.rs", "v1")?;
        let mut bytes = fs::read(journal.path())?;
        let whole = bytes.clone();
        bytes.extend_from_slice("{\"file\":\"/ws/ä".as_bytes());
        bytes.pop();
        fs::write(journal.path(), &bytes)?;
        assert_eq!(read_journal(journal.path())?.len(), 1);

        // Damage anywhere else is still an error.
        fs::write(journal.path(), [b"{oops\n".as_slice(), &whole].concat())?;
        assert!(read_journal(journal.path()).is_err());
        Ok(())
    }

    #[test]
    fn user_changes_block_undo_unless_forced() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::TempDir::new()?;
        let a = dir.path().join("a.rs");
        fs::write(&a, "v0")?;
        let journal = EditJournal::new(dir.path().join("s.undo.jsonl"));
        write(&journal, &a, "a.rs", "v1")?;
        write(&journal, &a, "a.rs", "v2")?;
        fs::write(&a, "v2 + my own fix")?;

        let entries = read_journal(journal.path())?;
        let report = undo_entries(&entries, false, false)?;
        assert_eq!(report.conflicts, vec!["a.rs"]);
        assert!(
            report.restored.is_empty(),
            "older entries must not apply either"
        );
        assert_eq!(fs::read_to_string(&a)?, "v2 + my own fix");

        let forced = undo_entries(&entries, true, false)?;
        assert_eq!(forced.restored, vec!["a.rs"]);
        assert_eq!(fs::read_to_string(&a)?, "v0");
        Ok(())
    }
}
