//! Zero-dependency append-only plain-text session index and transcript store.

pub mod error;
pub mod journal;

pub use error::StoreError;

use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use wisp_proto::{AgentEvent, MessageOrigin, SessionSummary};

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
    pub fn open(dir: &Path) -> Result<Self, StoreError> {
        let root_dir = dir.to_path_buf();
        fs::create_dir_all(&root_dir)?;
        // Transcripts hold prompts and undo journals hold file contents: owner only.
        fs::set_permissions(&root_dir, fs::Permissions::from_mode(0o700))?;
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

    /// Edit journal recording this session's file writes, for `wisp undo`.
    #[must_use]
    pub fn edit_journal(&self, session_id: &str) -> journal::EditJournal {
        journal::EditJournal::new(
            self.session_log_path(session_id)
                .with_extension("undo.jsonl"),
        )
    }

    /// Newest session (optionally only those run in `cwd`) that still has edits to undo.
    pub fn latest_undoable_session(
        &self,
        cwd: Option<&str>,
    ) -> Result<Option<SessionSummary>, StoreError> {
        Ok(self
            .list_sessions(None, 200)?
            .into_iter()
            .find(|s| cwd.is_none_or(|c| s.cwd == c) && self.edit_journal(&s.id).path().exists()))
    }

    /// Retire a session's journal after undoing it, so the same undo cannot run twice.
    pub fn mark_undone(&self, session_id: &str) -> Result<(), StoreError> {
        let journal = self.edit_journal(session_id);
        let done = self
            .session_log_path(session_id)
            .with_extension("undone.jsonl");
        fs::rename(journal.path(), done)?;
        Ok(())
    }

    /// Create a new session transcript and append its metadata row to `index.tsv`.
    pub fn create_session(
        &self,
        summary: &SessionSummary,
        prompt_text: &str,
    ) -> Result<(), StoreError> {
        let _guard = self
            .write_lock
            .lock()
            .map_err(|_| StoreError::Internal("store mutex poisoned".to_string()))?;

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
    pub fn append_events(&self, session_id: &str, events: &[AgentEvent]) -> Result<(), StoreError> {
        if events.is_empty() {
            return Ok(());
        }
        let _guard = self
            .write_lock
            .lock()
            .map_err(|_| StoreError::Internal("store mutex poisoned".to_string()))?;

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
    pub fn load_session_lines(&self, session_id: &str) -> Result<Vec<String>, StoreError> {
        let log_path = self.session_log_path(session_id);
        if !log_path.exists() {
            return Err(StoreError::Invalid(format!(
                "no session `{session_id}` (`wisp sessions` lists them)"
            )));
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
    ) -> Result<Vec<SessionSummary>, StoreError> {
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

    /// Path to a session's saved chat turns (`<session_id>.chat.jsonl`).
    #[must_use]
    pub fn chat_path(&self, session_id: &str) -> PathBuf {
        self.session_log_path(session_id)
            .with_extension("chat.jsonl")
    }

    /// Save the whole chat as it stands now (earlier turns included). The chat saved before is
    /// replaced in one step, so a crash leaves one of the two.
    pub fn save_chat(&self, session_id: &str, turns: &[ChatTurn]) -> Result<(), StoreError> {
        let _guard = self
            .write_lock
            .lock()
            .map_err(|_| StoreError::Internal("store mutex poisoned".to_string()))?;
        let path = self.chat_path(session_id);
        let unfinished = path.with_extension("jsonl.tmp");
        let mut writer = BufWriter::new(fs::File::create(&unfinished)?);
        for turn in turns {
            let line = serde_json::to_string(turn)
                .map_err(|e| StoreError::Internal(format!("encode chat turn: {e}")))?;
            writeln!(writer, "{line}")?;
        }
        writer.flush()?;
        fs::rename(unfinished, path)?;
        Ok(())
    }

    /// Load the chat a session ended with, to continue it.
    ///
    /// # Errors
    /// Returns [`StoreError::Invalid`] when the session has no saved chat.
    pub fn load_chat(&self, session_id: &str) -> Result<Vec<ChatTurn>, StoreError> {
        let path = self.chat_path(session_id);
        if !path.exists() {
            return Err(StoreError::Invalid(format!(
                "--continue {session_id}: no saved chat for that session"
            )));
        }
        let mut turns = Vec::new();
        for line in BufReader::new(fs::File::open(path)?).lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            turns.push(
                serde_json::from_str(&line)
                    .map_err(|e| StoreError::Internal(format!("decode chat turn: {e}")))?,
            );
        }
        Ok(turns)
    }
}

/// One turn of a continuing chat: what the user asked or what the model answered.
///
/// With `agent.continue_with = "answers"` tool calls are not kept: the answer carries a one-line
/// activity note instead. `"full"` fills the optional fields, so the chat is sent back as it was.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ChatTurn {
    /// `user`, `assistant` or `tool` (a compaction summary is a `user` turn).
    pub role: String,
    /// Turn text.
    pub content: String,
    /// The assistant's thinking.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
    /// Tools the assistant called.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ChatToolCall>,
    /// The call a `tool` turn answers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Who a `user` turn comes from; left out for a prompt, and missing in older chats.
    #[serde(default, skip_serializing_if = "MessageOrigin::is_plain")]
    pub origin: MessageOrigin,
}

/// One tool call of a [`ChatTurn`].
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ChatToolCall {
    /// Id the matching `tool` turn refers to.
    pub id: String,
    /// Tool name.
    pub name: String,
    /// JSON-encoded arguments, exactly as the model wrote them.
    pub arguments: String,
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
        AgentEvent::ModelSwitched { .. } => "model_switched",
        AgentEvent::ChildReleased { .. } => "child_released",
        AgentEvent::InferenceCompleted { .. } => "inference_completed",
        AgentEvent::AssistantStarted { .. } => "assistant_started",
        AgentEvent::AssistantDone { .. } => "assistant_done",
        AgentEvent::Notice { .. } => "notice",
        AgentEvent::InstructionsLoaded { .. } => "instructions_loaded",
        AgentEvent::ApprovalRequested { .. } => "approval_requested",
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
            "threads={} side_threads={} ctx={} build_jobs={}",
            profile.inference_threads,
            profile.side_threads,
            profile.max_num_ctx,
            profile.max_build_jobs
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
        AgentEvent::ApprovalRequested { kind, summary, .. } => {
            format!("kind={kind} summary={}", escape_tsv(summary))
        }
        AgentEvent::InstructionsLoaded {
            files,
            bytes,
            truncated,
            ..
        } => format!(
            "files={} bytes={bytes} truncated={truncated}",
            escape_tsv(&files.join(","))
        ),
        AgentEvent::AssistantStarted {
            works_as,
            trigger,
            model,
            ..
        } => format!("works_as={works_as} trigger={trigger} model={model}"),
        AgentEvent::AssistantDone {
            works_as,
            trigger,
            model,
            question,
            answer,
            ..
        } => format!(
            "works_as={works_as} trigger={trigger} model={model} question={} answer={}",
            escape_tsv(question),
            escape_tsv(answer)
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
            summarizer,
            ..
        } => format!(
            "before={before_tokens} after={after_tokens} dropped={dropped_turns} lua={lua_summary} by={}",
            summarizer.as_deref().unwrap_or("digest")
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
        AgentEvent::ModelSwitched { role, from, to, .. } => {
            format!("role={role} from={from} to={to}")
        }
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
        AgentEvent::SessionFinished { complete, .. } => {
            if *complete { "done" } else { "unfinished" }.to_string()
        }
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
                complete: true,
            },
        ];
        store.append_events("sess-1", &events)?;

        assert!(store.load_session_lines("sess-none").is_err());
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

    #[test]
    fn chat_round_trips_and_missing_chat_is_a_config_error()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let store = EventStore::open(dir.path())?;
        let turns = vec![
            ChatTurn {
                role: "user".to_string(),
                content: "why does parse()\nfail?".to_string(),
                ..ChatTurn::default()
            },
            ChatTurn {
                role: "assistant".to_string(),
                content: "off-by-one".to_string(),
                ..ChatTurn::default()
            },
        ];
        store.save_chat("s1", &turns)?;
        assert_eq!(store.load_chat("s1")?, turns);
        assert!(matches!(
            store.load_chat("nope"),
            Err(StoreError::Invalid(_))
        ));
        Ok(())
    }

    #[test]
    fn a_failed_save_keeps_the_chat_before_it() -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let store = EventStore::open(dir.path())?;
        let turn = |content: &str| ChatTurn {
            role: "user".to_string(),
            content: content.to_string(),
            ..ChatTurn::default()
        };
        store.save_chat("s1", &[turn("first")])?;
        // Nothing can be written: the place for the new chat is taken.
        let unfinished = store.chat_path("s1").with_extension("jsonl.tmp");
        fs::create_dir(&unfinished)?;
        assert!(store.save_chat("s1", &[turn("second")]).is_err());
        assert_eq!(store.load_chat("s1")?, [turn("first")]);
        fs::remove_dir(&unfinished)?;
        store.save_chat("s1", &[turn("second")])?;
        assert_eq!(store.load_chat("s1")?, [turn("second")]);
        Ok(())
    }

    #[test]
    fn a_turn_keeps_its_origin_and_older_chats_load() -> Result<(), Box<dyn std::error::Error>> {
        let old = r#"{"role":"user","content":"hi"}"#;
        let prompt: ChatTurn = serde_json::from_str(old)?;
        assert_eq!(prompt.origin, MessageOrigin::Plain);
        assert_eq!(serde_json::to_string(&prompt)?, old);

        let results = ChatTurn {
            origin: MessageOrigin::ToolResults,
            ..prompt
        };
        let dir = TempDir::new()?;
        let store = EventStore::open(dir.path())?;
        store.save_chat("s1", std::slice::from_ref(&results))?;
        assert_eq!(store.load_chat("s1")?, [results]);
        Ok(())
    }

    #[test]
    fn the_session_directory_is_private() -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let root = dir.path().join("sessions");
        fs::create_dir(&root)?;
        fs::set_permissions(&root, fs::Permissions::from_mode(0o755))?;
        EventStore::open(&root)?;
        // Undo journals hold copies of file contents and transcripts hold prompts.
        assert_eq!(fs::metadata(&root)?.permissions().mode() & 0o777, 0o700);
        Ok(())
    }
}
