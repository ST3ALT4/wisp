//! Terminal UI state: transcript, input line, approvals, key handling and drawing.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use ratatui::Frame;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::layout::{Constraint, Layout, Position};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::Line;
use ratatui::widgets::{Block, Paragraph};
use wisp_proto::{AgentEvent, ApprovalDecision};

use super::text::{expand_tabs, sanitize, wrap, wrap_input};
use crate::ui::{EscapeFilter, UiContext, visible};

/// Oldest transcript entries are dropped beyond this.
const MAX_ENTRIES: usize = 4000;
/// Rows the input grows to before it scrolls.
const MAX_INPUT_ROWS: usize = 6;
/// Keys typed this soon after an approval appears were meant for something else.
const APPROVAL_GRACE: Duration = Duration::from_millis(500);

/// What the main loop should do after a key.
#[derive(Debug, PartialEq)]
pub(super) enum Action {
    None,
    Quit,
    /// Stop the reply in flight.
    Interrupt,
    Send(String),
    Decide(ApprovalDecision),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    User,
    Answer,
    Thinking,
    Tool,
    Info,
    Error,
    Added,
    Removed,
}

impl Kind {
    fn style(self) -> Style {
        let style = Style::new();
        match self {
            Self::User => style.fg(Color::Cyan).add_modifier(Modifier::BOLD),
            Self::Answer => style,
            Self::Thinking | Self::Info => style.add_modifier(Modifier::DIM),
            Self::Tool => style.fg(Color::Cyan),
            Self::Error | Self::Removed => style.fg(Color::Red),
            Self::Added => style.fg(Color::Green),
        }
    }
}

struct Entry {
    kind: Kind,
    text: String,
    /// Wrapped rows for the width they were made for.
    rows: Option<(usize, Vec<String>)>,
}

struct Approval {
    kind: String,
    summary: String,
    shown: Instant,
}

pub(super) struct App {
    entries: VecDeque<Entry>,
    input: String,
    /// Byte offset into `input`.
    cursor: usize,
    /// Rows scrolled up from the newest one.
    scroll: usize,
    /// Rows the last frame showed, and the furthest it could scroll.
    page: usize,
    max_scroll: usize,
    approval: Option<Approval>,
    running: bool,
    step: usize,
    model: Option<String>,
    pub(super) plan_mode: bool,
    ui: UiContext,
    /// They carry a sequence that is cut in two over to the next piece of text.
    answer_filter: EscapeFilter,
    thinking_filter: EscapeFilter,
}

impl App {
    pub(super) fn new(model: Option<String>) -> Self {
        let mut app = Self {
            entries: VecDeque::new(),
            input: String::new(),
            cursor: 0,
            scroll: 0,
            page: 1,
            max_scroll: 0,
            approval: None,
            running: false,
            step: 0,
            model,
            plan_mode: false,
            ui: UiContext::detect(true),
            answer_filter: EscapeFilter::default(),
            thinking_filter: EscapeFilter::default(),
        };
        app.info(
            "/help lists commands. Alt-Enter adds a line. PgUp and PgDn scroll. Ctrl-D quits.",
        );
        app
    }

    pub(super) fn info(&mut self, text: &str) {
        self.push(Kind::Info, text);
    }

    pub(super) fn error(&mut self, text: &str) {
        self.push(Kind::Error, &format!("error: {text}"));
    }

    pub(super) fn begin_turn(&mut self, message: &str) {
        self.push(Kind::User, &format!("> {message}"));
        self.running = true;
        self.step = 1;
        self.answer_filter = EscapeFilter::default();
        self.thinking_filter = EscapeFilter::default();
        self.scroll = 0;
    }

    pub(super) fn end_turn(&mut self) {
        self.running = false;
        self.approval = None;
    }

    fn push(&mut self, kind: Kind, text: &str) {
        if self.entries.len() >= MAX_ENTRIES {
            self.entries.pop_front();
        }
        self.entries.push_back(Entry {
            kind,
            text: sanitize(text.trim_end()),
            rows: None,
        });
    }

    /// Add streamed, already cleaned text to the entry being written, or start one.
    fn append(&mut self, kind: Kind, delta: &str) {
        match self.entries.back_mut() {
            Some(last) if last.kind == kind => {
                last.text.push_str(delta);
                last.rows = None;
            }
            _ => {
                let start = delta.trim_start_matches('\n');
                if !start.is_empty() {
                    self.push(kind, "");
                    self.append(kind, start);
                }
            }
        }
    }

    pub(super) fn on_event(&mut self, ev: &AgentEvent, now: Instant) {
        match ev {
            AgentEvent::SessionStarted { model, .. } => {
                if !model.is_empty() {
                    self.model = Some(sanitize(model));
                }
            }
            AgentEvent::TokenDelta { text, .. } => {
                let text = expand_tabs(&self.answer_filter.push(text));
                self.append(Kind::Answer, &text);
            }
            AgentEvent::ReasoningDelta { text, .. } => {
                let text = expand_tabs(&self.thinking_filter.push(text));
                self.append(Kind::Thinking, &text);
            }
            AgentEvent::InferenceCompleted { .. } => self.step += 1,
            AgentEvent::Error { message, .. } => self.error(message),
            AgentEvent::ApprovalRequested {
                kind,
                summary,
                detail,
                ..
            } => self.ask(kind, summary, detail, now),
            _ => {
                if let Some(line) = self.ui.format_stderr_event(ev) {
                    let kind = match ev {
                        AgentEvent::ToolCallObserved { .. }
                        | AgentEvent::AssistantStarted { .. } => Kind::Tool,
                        AgentEvent::EditProposed { applied: true, .. } => Kind::Added,
                        _ => Kind::Info,
                    };
                    self.push(kind, &line);
                }
            }
        }
    }

    fn ask(&mut self, kind: &str, summary: &str, detail: &str, now: Instant) {
        // The user decides on this text, so nothing in it may be dropped or hidden.
        let (summary, detail) = (visible(summary), visible(detail));
        if kind == "shell" {
            self.push(
                Kind::Tool,
                &format!("  $ {}", detail.replace('\n', "\n    ")),
            );
        } else {
            for line in detail.lines() {
                let kind = if line.starts_with("+++") || line.starts_with("---") {
                    Kind::Info
                } else if line.starts_with('+') {
                    Kind::Added
                } else if line.starts_with('-') {
                    Kind::Removed
                } else {
                    Kind::Info
                };
                self.push(kind, &format!("  {line}"));
            }
        }
        self.scroll = 0;
        self.approval = Some(Approval {
            kind: kind.to_string(),
            summary: summary.replace('\n', "\\n"),
            shown: now,
        });
    }

    pub(super) fn on_paste(&mut self, text: &str) {
        if !self.running {
            self.insert(&sanitize(&text.replace("\r\n", "\n").replace('\r', "\n")));
        }
    }

    fn insert(&mut self, text: &str) {
        self.input.insert_str(self.cursor, text);
        self.cursor += text.len();
    }

    pub(super) fn on_key(&mut self, key: KeyEvent, now: Instant) -> Action {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let alt = key.modifiers.contains(KeyModifiers::ALT);
        match key.code {
            KeyCode::Char('c') if ctrl => {
                return if self.running {
                    self.approval = None;
                    Action::Interrupt
                } else {
                    Action::Quit
                };
            }
            KeyCode::PageUp => {
                self.scroll = (self.scroll + self.page).min(self.max_scroll);
                return Action::None;
            }
            KeyCode::PageDown => {
                self.scroll = self.scroll.saturating_sub(self.page);
                return Action::None;
            }
            _ => {}
        }
        if let Some(approval) = &self.approval {
            if ctrl || alt || now.saturating_duration_since(approval.shown) < APPROVAL_GRACE {
                return Action::None;
            }
            let decision = match key.code {
                KeyCode::Char('y' | 'Y') => ApprovalDecision::Allow,
                KeyCode::Char('a' | 'A') => ApprovalDecision::AllowAlways,
                KeyCode::Char('n' | 'N') | KeyCode::Esc => ApprovalDecision::Deny,
                _ => return Action::None,
            };
            self.approval = None;
            self.info(match decision {
                ApprovalDecision::Allow => "  allowed",
                ApprovalDecision::AllowAlways => "  allowed, and the same kind for this reply",
                ApprovalDecision::Deny => "  refused",
            });
            return Action::Decide(decision);
        }
        if self.running {
            return Action::None;
        }
        self.edit_input(key.code, ctrl, alt)
    }

    fn edit_input(&mut self, code: KeyCode, ctrl: bool, alt: bool) -> Action {
        match code {
            KeyCode::Char('d') if ctrl => {
                if self.input.is_empty() {
                    return Action::Quit;
                }
            }
            KeyCode::Char('j') if ctrl => self.insert("\n"),
            KeyCode::Char('u') if ctrl => {
                self.input.drain(..self.cursor);
                self.cursor = 0;
            }
            KeyCode::Enter if alt => self.insert("\n"),
            KeyCode::Enter => {
                let message = self.input.trim().to_string();
                self.input.clear();
                self.cursor = 0;
                if !message.is_empty() {
                    self.scroll = 0;
                    return Action::Send(message);
                }
            }
            KeyCode::Char(c) if !ctrl && !alt => self.insert(c.encode_utf8(&mut [0; 4])),
            KeyCode::Backspace => {
                if let Some(c) = self.input[..self.cursor].chars().next_back() {
                    self.cursor -= c.len_utf8();
                    self.input.remove(self.cursor);
                }
            }
            KeyCode::Delete => {
                if self.cursor < self.input.len() {
                    self.input.remove(self.cursor);
                }
            }
            KeyCode::Left => {
                if let Some(c) = self.input[..self.cursor].chars().next_back() {
                    self.cursor -= c.len_utf8();
                }
            }
            KeyCode::Right => {
                if let Some(c) = self.input[self.cursor..].chars().next() {
                    self.cursor += c.len_utf8();
                }
            }
            KeyCode::Home => self.cursor = 0,
            KeyCode::End => self.cursor = self.input.len(),
            _ => {}
        }
        Action::None
    }

    fn status(&self) -> String {
        let mut parts = vec![
            self.model
                .clone()
                .unwrap_or_else(|| "no model set".to_string()),
        ];
        if self.plan_mode {
            parts.push("plan mode".to_string());
        }
        if self.running {
            parts.push(format!("step {}", self.step));
            parts.push("Ctrl-C stops".to_string());
        }
        if self.scroll > 0 {
            parts.push(format!("{} rows below", self.scroll));
        }
        format!(" {} ", parts.join(" · "))
    }

    pub(super) fn render(&mut self, frame: &mut Frame) {
        let area = frame.area();
        let inner = usize::from(area.width.saturating_sub(2)).max(1);
        let (rows, cursor_row, cursor_col) = wrap_input(&self.input, self.cursor, inner);
        let height = if self.approval.is_some() {
            1
        } else {
            rows.len().min(MAX_INPUT_ROWS)
        };
        let [transcript, status, input] = Layout::vertical([
            Constraint::Min(1),
            Constraint::Length(1),
            Constraint::Length(u16::try_from(height).unwrap_or(1) + 2),
        ])
        .areas(area);

        self.page = usize::from(transcript.height).max(1);
        let lines = self.visible_rows(usize::from(transcript.width), self.page);
        frame.render_widget(Paragraph::new(lines), transcript);
        frame.render_widget(
            Paragraph::new(self.status()).style(Style::new().add_modifier(Modifier::REVERSED)),
            status,
        );

        if let Some(approval) = &self.approval {
            let question = match approval.kind.as_str() {
                "shell" => "run this command?".to_string(),
                "git" => format!("change git's own files? {}", approval.summary),
                _ => format!("apply edit? {}", approval.summary),
            };
            let what = crate::ui::approval_noun(&approval.kind);
            let block = Block::bordered()
                .title(format!(" {question} "))
                .border_style(Style::new().fg(Color::Yellow));
            let keys = format!("[y]es  [n]o  [a]lways allow {what} this reply");
            frame.render_widget(Paragraph::new(keys).block(block), input);
            return;
        }
        let first = (cursor_row + 1).saturating_sub(height);
        let shown: Vec<Line> = rows
            .into_iter()
            .skip(first)
            .take(height)
            .map(Line::from)
            .collect();
        let title = if self.plan_mode { " plan " } else { " wisp " };
        let mut block = Block::bordered().title(title);
        if self.running {
            block = block.border_style(Style::new().add_modifier(Modifier::DIM));
        }
        frame.render_widget(Paragraph::new(shown).block(block), input);
        if !self.running {
            let x = input.x + 1 + u16::try_from(cursor_col).unwrap_or(0);
            let y = input.y + 1 + u16::try_from(cursor_row - first).unwrap_or(0);
            frame.set_cursor_position(Position::new(x, y));
        }
    }

    /// The `height` transcript rows to draw, wrapping only entries that changed.
    fn visible_rows(&mut self, width: usize, height: usize) -> Vec<Line<'static>> {
        let mut total = 0;
        for entry in &mut self.entries {
            if entry.rows.as_ref().is_none_or(|(w, _)| *w != width) {
                entry.rows = Some((width, wrap(&entry.text, width)));
            }
            total += entry.rows.as_ref().map_or(0, |(_, rows)| rows.len());
        }
        self.max_scroll = total.saturating_sub(height);
        self.scroll = self.scroll.min(self.max_scroll);
        let skip = self.max_scroll - self.scroll;
        self.entries
            .iter()
            .flat_map(|e| {
                let style = e.kind.style();
                e.rows
                    .iter()
                    .flat_map(|(_, rows)| rows)
                    .map(move |row| (row, style))
            })
            .skip(skip)
            .take(height)
            .map(|(row, style)| Line::styled(row.clone(), style))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;

    use super::*;

    fn key(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    fn ctrl(c: char) -> KeyEvent {
        KeyEvent::new(KeyCode::Char(c), KeyModifiers::CONTROL)
    }

    fn typed(app: &mut App, text: &str) {
        for c in text.chars() {
            assert_eq!(
                app.on_key(key(KeyCode::Char(c)), Instant::now()),
                Action::None
            );
        }
    }

    fn screen(app: &mut App, w: u16, h: u16) -> Result<String, Box<dyn std::error::Error>> {
        let mut terminal = Terminal::new(TestBackend::new(w, h))?;
        terminal.draw(|f| app.render(f))?;
        Ok(terminal.backend().to_string())
    }

    fn token(text: &str) -> AgentEvent {
        AgentEvent::TokenDelta {
            session_id: "s".to_string(),
            text: text.to_string(),
        }
    }

    fn approval(kind: &str, detail: &str) -> AgentEvent {
        AgentEvent::ApprovalRequested {
            session_id: "s".to_string(),
            approval_id: "a1".to_string(),
            kind: kind.to_string(),
            summary: "edit_file src/lib.rs".to_string(),
            detail: detail.to_string(),
        }
    }

    #[test]
    fn typing_editing_and_sending() {
        let mut app = App::new(None);
        let now = Instant::now();
        typed(&mut app, "hé");
        app.on_key(key(KeyCode::Left), now);
        app.on_key(key(KeyCode::Backspace), now);
        typed(&mut app, "J");
        assert_eq!(app.input, "Jé");
        app.on_key(key(KeyCode::End), now);
        app.on_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::ALT), now);
        app.on_paste("two\r\nlines");
        assert_eq!(
            app.on_key(key(KeyCode::Enter), now),
            Action::Send("Jé\ntwo\nlines".to_string())
        );
        assert!(app.input.is_empty());
        assert_eq!(app.on_key(key(KeyCode::Enter), now), Action::None);
        assert_eq!(app.on_key(ctrl('d'), now), Action::Quit);
    }

    #[test]
    fn ctrl_c_stops_a_reply_and_quits_when_idle() {
        let mut app = App::new(None);
        let now = Instant::now();
        app.begin_turn("hi");
        assert_eq!(app.on_key(ctrl('c'), now), Action::Interrupt);
        assert_eq!(app.on_key(key(KeyCode::Char('x')), now), Action::None);
        assert!(app.input.is_empty(), "input is locked while a reply runs");
        app.end_turn();
        assert_eq!(app.on_key(ctrl('c'), now), Action::Quit);
    }

    #[test]
    fn approvals_ignore_early_and_unrelated_keys() {
        let mut app = App::new(None);
        let shown = Instant::now();
        let later = shown + APPROVAL_GRACE;
        app.begin_turn("fix");
        app.on_event(&approval("shell", "rm -rf build"), shown);
        assert_eq!(app.on_key(key(KeyCode::Char('y')), shown), Action::None);
        assert_eq!(app.on_key(key(KeyCode::Enter), later), Action::None);
        assert_eq!(
            app.on_key(key(KeyCode::Char('y')), later),
            Action::Decide(ApprovalDecision::Allow)
        );
        assert_eq!(app.on_key(key(KeyCode::Char('y')), later), Action::None);

        app.on_event(&approval("shell", "ls"), shown);
        assert_eq!(
            app.on_key(key(KeyCode::Esc), later),
            Action::Decide(ApprovalDecision::Deny)
        );
    }

    #[test]
    fn approvals_show_hidden_characters_and_cut_escapes_leave_no_trace()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut app = App::new(None);
        app.begin_turn("go");
        app.on_event(&token("one\u{1b}"), Instant::now());
        app.on_event(&token("[31mtwo"), Instant::now());
        assert!(screen(&mut app, 60, 12)?.contains("onetwo"));
        app.on_event(
            &approval("shell", "true \u{1b}] ; rm -rf *"),
            Instant::now(),
        );
        let shown = screen(&mut app, 60, 12)?;
        assert!(shown.contains("$ true \\x1b] ; rm -rf *"), "{shown}");
        Ok(())
    }

    #[test]
    fn draws_transcript_status_and_approval() -> Result<(), Box<dyn std::error::Error>> {
        let mut app = App::new(Some("small".to_string()));
        app.plan_mode = true;
        app.begin_turn("explain");
        app.on_event(&token("Hello "), Instant::now());
        app.on_event(&token("\u{1b}[31mworld"), Instant::now());
        let shown = screen(&mut app, 60, 12)?;
        assert!(shown.contains("> explain"), "{shown}");
        assert!(shown.contains("Hello world"), "{shown}");
        assert!(shown.contains("small · plan mode · step 1"), "{shown}");

        app.on_event(&approval("edit", "-old\n+new"), Instant::now());
        let shown = screen(&mut app, 60, 12)?;
        assert!(
            shown.contains("apply edit? edit_file src/lib.rs"),
            "{shown}"
        );
        assert!(shown.contains("+new") && shown.contains("[y]es"), "{shown}");
        Ok(())
    }

    #[test]
    fn scrolling_stays_in_range_and_tiny_screens_draw() -> Result<(), Box<dyn std::error::Error>> {
        let mut app = App::new(None);
        app.begin_turn("go");
        let text: String = (0..50).map(|i| format!("row{i}\n")).collect();
        app.on_event(&token(&text), Instant::now());
        app.end_turn();
        assert!(screen(&mut app, 40, 12)?.contains("row49"));
        for _ in 0..20 {
            app.on_key(key(KeyCode::PageUp), Instant::now());
        }
        assert!(screen(&mut app, 40, 12)?.contains("/help"));
        for _ in 0..20 {
            app.on_key(key(KeyCode::PageDown), Instant::now());
        }
        assert!(screen(&mut app, 40, 12)?.contains("row49"));
        for (w, h) in [(1, 1), (2, 3), (5, 4)] {
            screen(&mut app, w, h)?;
        }
        Ok(())
    }
}
