//! Task folders: `task.json`, `repo/` (what the agent gets), `solution/` (reference files) and
//! `check/` (hidden tests, copied in only after the agent has finished).

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde::Deserialize;

/// The contents of `task.json`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskSpec {
    /// Kind of work, used to group the scores.
    pub category: String,
    /// What the agent is asked to do.
    pub prompt: String,
    /// Shell command that exits 0 when the task is solved.
    pub check: String,
}

/// One task on disk.
#[derive(Debug, Clone)]
pub struct Task {
    /// Folder name.
    pub name: String,
    /// Task folder.
    pub dir: PathBuf,
    /// Parsed `task.json`.
    pub spec: TaskSpec,
}

/// Load the tasks in `dir`, sorted by name.
pub fn load(dir: &Path, filter: Option<&str>) -> Result<Vec<Task>> {
    let mut tasks = Vec::new();
    for entry in fs::read_dir(dir).with_context(|| format!("no tasks at {}", dir.display()))? {
        let dir = entry?.path();
        let file = dir.join("task.json");
        if !file.is_file() {
            continue;
        }
        let name = dir
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let spec: TaskSpec = serde_json::from_str(&fs::read_to_string(&file)?)
            .with_context(|| format!("bad {}", file.display()))?;
        if filter.is_none_or(|f| name.contains(f) || spec.category.contains(f)) {
            tasks.push(Task { name, dir, spec });
        }
    }
    if tasks.is_empty() {
        bail!("no matching tasks in {}", dir.display());
    }
    tasks.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(tasks)
}

/// Copy the files under `from` into `to`, replacing files that exist.
pub fn copy_into(from: &Path, to: &Path) -> Result<()> {
    fs::create_dir_all(to)?;
    for entry in fs::read_dir(from).with_context(|| format!("missing {}", from.display()))? {
        let entry = entry?;
        let target = to.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_into(&entry.path(), &target)?;
        } else {
            // The agent may have left a link here; never write through it.
            if target.symlink_metadata().is_ok_and(|m| m.is_symlink()) {
                fs::remove_file(&target)?;
            }
            fs::copy(entry.path(), &target)?;
        }
    }
    Ok(())
}
