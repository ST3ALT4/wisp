//! Zero-dependency append-only plain-text session index and transcript store.

use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use wisp_proto::{AgentEvent, SessionSummary};

use crate::error::CoreError;

/// Maximum characters stored in the single-line plain-text prompt preview for search.
const MAX_PROMPT_PREVIEW_CHARS: usize = 256;

/// Append-only plain-text session store (`index.tsv` + `<session_id>.log`).
#[derive(Debug, Clone)]
pub struct EventStore {
    root_dir: PathBuf,
    write_lock: Arc<Mutex<()>>,
}

impl EventStore {
    /// Open or initialize the plain-text session directory at `dir`.
    pub fn open(dir: &Path) -> Result<Self, CoreError> {
        // Normalize legacy file paths like `.../wisp.db` cleanly to a `sessions` directory.
        let root_dir = if dir.extension().is_some_and(|ext| ext == "db") {
            dir.parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."))
                .join("sessions")
        } else {
            dir.to_path_buf()
        };
        fs::create_dir_all(&root_dir)?;
        Ok(Self {
            root_dir,
            write_lock: Arc::new(Mutex::new(())),
        })
    }

    /// Return the root directory holding `index.tsv` and `<session_id>.log` transcripts.
    #[must_use]
    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    /// Path to a specific session's plain-text transcript log.
    #[must_use]
    pub fn session_log_path(&self, session_id: &str) -> PathBuf {
        let safe_id: String = session_id
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        self.root_dir.join(format!("{safe_id}.log"))
    }

    /// Create a new session transcript and append its metadata row to `index.tsv`.
    pub fn create_session(
        &self,
        summary: &SessionSummary,
        prompt_text: &str,
    ) -> Result<(), CoreError> {
        let _guard = self
            .write_lock
            .lock()
            .map_err(|_| CoreError::Internal("store mutex poisoned".to_string()))?;

        let log_path = self.session_log_path(&summary.id);
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_path)?;
        let mut writer = BufWriter::new(file);
        writeln!(
            writer,
            "# session={} role={} model={} cwd={} created_at={}",
            summary.id, summary.role, summary.model, summary.cwd, summary.created_at
        )?;
        writeln!(writer, "# title={}", escape_tsv(&summary.title))?;
        writeln!(writer, "[prompt] {}", escape_tsv(prompt_text.trim()))?;
        writer.flush()?;

        let index_path = self.root_dir.join("index.tsv");
        let idx_file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(index_path)?;
        let mut idx_writer = BufWriter::new(idx_file);
        let preview: String = prompt_text.chars().take(MAX_PROMPT_PREVIEW_CHARS).collect();
        writeln!(
            idx_writer,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}",
            summary.created_at,
            escape_tsv(&summary.id),
            escape_tsv(&summary.role),
            escape_tsv(&summary.model),
            escape_tsv(&summary.cwd),
            escape_tsv(&summary.title),
            escape_tsv(&preview),
        )?;
        idx_writer.flush()?;
        Ok(())
    }

    /// Append a batch of `AgentEvent` records to `<session_id>.log` as plain text.
    pub fn append_events(&self, session_id: &str, events: &[AgentEvent]) -> Result<(), CoreError> {
        if events.is_empty() {
            return Ok(());
        }
        let _guard = self
            .write_lock
            .lock()
            .map_err(|_| CoreError::Internal("store mutex poisoned".to_string()))?;

        let log_path = self.session_log_path(session_id);
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_path)?;
        let mut writer = BufWriter::new(file);
        let now = unix_epoch_secs();
        for ev in events {
            writeln!(
                writer,
                "[{now} {}] {}",
                event_kind(ev),
                format_event_plain(ev)
            )?;
        }
        writer.flush()?;
        Ok(())
    }

    /// Read plain-text log lines from `<session_id>.log` in chronological order.
    pub fn load_session_lines(&self, session_id: &str) -> Result<Vec<String>, CoreError> {
        let log_path = self.session_log_path(session_id);
        if !log_path.exists() {
            return Ok(Vec::new());
        }
        let file = fs::File::open(log_path)?;
        let reader = BufReader::new(file);
        let mut lines = Vec::new();
        for line in reader.lines() {
            lines.push(line?);
        }
        Ok(lines)
    }

    /// List most recent sessions, or filter by case-insensitive token match across `index.tsv`.
    pub fn list_sessions(
        &self,
        query: Option<&str>,
        limit: usize,
    ) -> Result<Vec<SessionSummary>, CoreError> {
        let index_path = self.root_dir.join("index.tsv");
        if !index_path.exists() {
            return Ok(Vec::new());
        }

        let file = fs::File::open(index_path)?;
        let reader = BufReader::new(file);
        let clamped_limit = limit.clamp(1, 200);
        let query_tokens: Vec<String> = query
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|q| {
                q.split(|c: char| c.is_whitespace() || c == '-')
                    .filter(|t| !t.is_empty())
                    .map(|t| t.to_ascii_lowercase())
                    .collect()
            })
            .unwrap_or_default();

        let mut matched = Vec::new();
        for line_res in reader.lines() {
            let line = line_res?;
            if line.trim().is_empty() {
                continue;
            }
            let Some((summary, searchable)) = parse_index_line(&line) else {
                continue;
            };
            if !query_tokens.is_empty() {
                let hay = searchable.to_ascii_lowercase();
                if !query_tokens.iter().all(|tok| hay.contains(tok)) {
                    continue;
                }
            }
            matched.push(summary);
        }

        matched.reverse();
        matched.truncate(clamped_limit);
        Ok(matched)
    }
}

/// Return current Unix epoch seconds.
#[must_use]
pub fn unix_epoch_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_secs()).unwrap_or(i64::MAX))
}

fn escape_tsv(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            _ => out.push(ch),
        }
    }
    out
}

fn unescape_tsv(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('t') => out.push('\t'),
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(ch);
        }
    }
    out
}

fn parse_index_line(line: &str) -> Option<(SessionSummary, String)> {
    let cols: Vec<&str> = line.split('\t').collect();
    if cols.len() < 6 {
        return None;
    }
    let created_at = cols[0].parse::<i64>().ok()?;
    let id = unescape_tsv(cols[1]);
    let role = unescape_tsv(cols[2]);
    let model = unescape_tsv(cols[3]);
    let cwd = unescape_tsv(cols[4]);
    let title = unescape_tsv(cols[5]);
    let preview = cols.get(6).map(|s| unescape_tsv(s)).unwrap_or_default();
    let searchable = format!("{title} {preview}");

    Some((
        SessionSummary {
            id,
            cwd,
            role,
            model,
            title,
            created_at,
        },
        searchable,
    ))
}

const fn event_kind(ev: &AgentEvent) -> &'static str {
    match ev {
        AgentEvent::SessionStarted { .. } => "session_started",
        AgentEvent::ProfileComputed { .. } => "profile_computed",
        AgentEvent::Delegated { .. } => "delegated",
        AgentEvent::ReasoningDelta { .. } => "reasoning_delta",
        AgentEvent::TokenDelta { .. } => "token_delta",
        AgentEvent::ToolCallObserved { .. } => "tool_call",
        AgentEvent::EditProposed { .. } => "edit_proposed",
        AgentEvent::ToolResult { .. } => "tool_result",
        AgentEvent::ContextCompacted { .. } => "context_compacted",
        AgentEvent::MemoryPressure { .. } => "memory_pressure",
        AgentEvent::ChildSpawned { .. } => "child_spawned",
        AgentEvent::ChildWaiting { .. } => "child_waiting",
        AgentEvent::ChildReleased { .. } => "child_released",
        AgentEvent::InferenceCompleted { .. } => "inference_completed",
        AgentEvent::AdvisorStarted { .. } => "advisor_started",
        AgentEvent::AdvisorConsulted { .. } => "advisor_consulted",
        AgentEvent::Notice { .. } => "notice",
        AgentEvent::SessionFinished { .. } => "session_finished",
        AgentEvent::Error { .. } => "error",
    }
}

fn format_event_plain(ev: &AgentEvent) -> String {
    match ev {
        AgentEvent::SessionStarted {
            role, model, cwd, ..
        } => format!("role={role} model={model} cwd={cwd}"),
        AgentEvent::ProfileComputed { profile, .. } => format!(
            "threads={} side_threads={} ctx={} gate={}",
            profile.inference_threads,
            profile.side_threads,
            profile.max_num_ctx,
            profile.concurrency_gate
        ),
        AgentEvent::Delegated {
            role,
            model,
            reasoning,
            reason,
            ..
        } => format!("role={role} model={model} reasoning={reasoning} reason={reason}"),
        AgentEvent::ReasoningDelta { text, .. }
        | AgentEvent::TokenDelta { text, .. }
        | AgentEvent::Notice { text, .. } => escape_tsv(text),
        AgentEvent::AdvisorStarted { trigger, model, .. } => {
            format!("trigger={trigger} model={model}")
        }
        AgentEvent::AdvisorConsulted {
            trigger,
            model,
            question,
            advice,
            ..
        } => format!(
            "trigger={trigger} model={model} question={} advice={}",
            escape_tsv(question),
            escape_tsv(advice)
        ),
        AgentEvent::ToolCallObserved {
            call_id,
            name,
            arguments_json,
            ..
        } => format!(
            "id={call_id} name={name} args={}",
            escape_tsv(arguments_json)
        ),
        AgentEvent::EditProposed {
            file,
            hunks,
            applied,
            summary,
            ..
        } => format!(
            "file={file} hunks={hunks} applied={applied} summary={}",
            escape_tsv(summary)
        ),
        AgentEvent::ToolResult {
            call_id,
            name,
            truncated,
            summary,
            ..
        } => format!(
            "id={call_id} name={name} truncated={truncated} summary={}",
            escape_tsv(summary)
        ),
        AgentEvent::ContextCompacted {
            before_tokens,
            after_tokens,
            dropped_turns,
            lua_summary,
            ..
        } => format!(
            "before={before_tokens} after={after_tokens} dropped={dropped_turns} lua={lua_summary}"
        ),
        AgentEvent::MemoryPressure {
            available_ram_mib,
            threshold_mib,
            action_taken,
            ..
        } => format!(
            "avail_mib={available_ram_mib} threshold_mib={threshold_mib} action={action_taken}"
        ),
        AgentEvent::ChildSpawned {
            child_id,
            role,
            model,
            managed_pid,
            ..
        } => format!(
            "child={child_id} role={role} model={model} pid={}",
            managed_pid.map_or_else(|| "-".to_string(), |p| p.to_string())
        ),
        AgentEvent::ChildWaiting {
            child_id,
            model,
            lifeline,
            ..
        } => format!("child={child_id} model={model} lifeline={lifeline}"),
        AgentEvent::ChildReleased {
            child_id,
            model,
            reason,
            ..
        } => format!("child={child_id} model={model} reason={reason}"),
        AgentEvent::InferenceCompleted { stats, .. } => format!(
            "model={} ttft_ms={} prompt_tok={} decode_tok={} tok_s={:.1} cache_hit={:?}",
            stats.model,
            stats.ttft_ms,
            stats.prompt_tokens,
            stats.decode_tokens,
            stats.decode_tok_per_sec(),
            stats.cache_hit_tokens
        ),
        AgentEvent::SessionFinished { .. } => "done".to_string(),
        AgentEvent::Error { message, .. } => escape_tsv(message),
    }
}

#[cfg(test)]
mod tests {
    use tempfile::TempDir;

    use super::*;

    #[test]
    fn persists_plain_text_events_and_searches_index() -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let store = EventStore::open(dir.path())?;

        let summary = SessionSummary {
            id: "sess-1".to_string(),
            cwd: "/tmp/repo".to_string(),
            role: "main".to_string(),
            model: "qwen2.5:1.5b".to_string(),
            title: "Summarize git commit diff".to_string(),
            created_at: 100,
        };
        store.create_session(&summary, "git diff cargo lockfile cleanup")?;

        let events = vec![
            AgentEvent::SessionStarted {
                session_id: "sess-1".to_string(),
                role: "main".to_string(),
                model: "qwen2.5:1.5b".to_string(),
                cwd: "/tmp/repo".to_string(),
            },
            AgentEvent::TokenDelta {
                session_id: "sess-1".to_string(),
                text: "chore: clean lockfile".to_string(),
            },
            AgentEvent::SessionFinished {
                session_id: "sess-1".to_string(),
            },
        ];
        store.append_events("sess-1", &events)?;

        let lines = store.load_session_lines("sess-1")?;
        assert!(lines.len() >= 6);
        assert!(lines.iter().any(|l| l.contains("chore: clean lockfile")));

        let all = store.list_sessions(None, 10)?;
        assert_eq!(all.len(), 1);

        let hits = store.list_sessions(Some("lockfile-cleanup"), 10)?;
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, "sess-1");

        let misses = store.list_sessions(Some("nonexistent_token"), 10)?;
        assert!(misses.is_empty());
        Ok(())
    }
}
