//! Reads the answer to an approval from the terminal.

use std::io::{self, Write};
use std::time::Duration;

use ratatui::crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use ratatui::crossterm::terminal::{disable_raw_mode, enable_raw_mode};
use wisp_proto::ApprovalDecision;

use super::parse_approval_answer;

/// Most events thrown away before asking, so a held key cannot keep the prompt from starting.
const MAX_STALE_EVENTS: usize = 10_000;

/// What the user did at an approval prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Answer {
    Decision(ApprovalDecision),
    /// Ctrl-C.
    Interrupted,
}

/// Raw mode, so earlier typing can be thrown away and Ctrl-C arrives as a key.
struct RawMode;

impl RawMode {
    fn enter() -> io::Result<Self> {
        enable_raw_mode()?;
        Ok(Self)
    }
}

impl Drop for RawMode {
    fn drop(&mut self) {
        // Nothing more can be done about a terminal that is gone.
        let _ = disable_raw_mode();
    }
}

/// Wait for a typed answer and Enter. Keys typed before the question are thrown away: they were
/// meant for something else.
pub(crate) fn read_answer() -> io::Result<Answer> {
    let raw = RawMode::enter()?;
    for _ in 0..MAX_STALE_EVENTS {
        if !event::poll(Duration::ZERO)? {
            break;
        }
        event::read()?;
    }
    let mut line = String::new();
    let answer = loop {
        let Event::Key(key) = event::read()? else {
            continue;
        };
        if key.kind == KeyEventKind::Release {
            continue;
        }
        match type_key(&mut line, key) {
            Typed::Echo(text) => {
                noted!("{text}");
                io::stderr().flush()?;
            }
            Typed::Done(answer) => break answer,
        }
    };
    drop(raw);
    notedln!();
    Ok(answer)
}

#[derive(Debug, PartialEq)]
enum Typed {
    Echo(String),
    Done(Answer),
}

fn type_key(line: &mut String, key: KeyEvent) -> Typed {
    let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
    match key.code {
        KeyCode::Char('c') if ctrl => Typed::Done(Answer::Interrupted),
        KeyCode::Char('d') if ctrl => Typed::Done(Answer::Decision(ApprovalDecision::Deny)),
        KeyCode::Esc => Typed::Done(Answer::Decision(ApprovalDecision::Deny)),
        KeyCode::Enter => Typed::Done(Answer::Decision(parse_approval_answer(line))),
        // Enter as a line feed, which some terminals and `Ctrl-J` send.
        KeyCode::Char('j') if ctrl => Typed::Done(Answer::Decision(parse_approval_answer(line))),
        KeyCode::Backspace if line.pop().is_some() => Typed::Echo("\u{8} \u{8}".to_string()),
        // Answers are ASCII words; one column each keeps Backspace right.
        KeyCode::Char(c) if !ctrl && (c.is_ascii_graphic() || c == ' ') => {
            line.push(c);
            Typed::Echo(c.to_string())
        }
        _ => Typed::Echo(String::new()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn typed(keys: &[KeyEvent]) -> Option<Answer> {
        let mut line = String::new();
        keys.iter().find_map(|k| match type_key(&mut line, *k) {
            Typed::Done(answer) => Some(answer),
            Typed::Echo(_) => None,
        })
    }

    fn key(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    #[test]
    fn answers_need_enter_and_ctrl_c_interrupts() {
        let (y, enter) = (key(KeyCode::Char('y')), key(KeyCode::Enter));
        let back = key(KeyCode::Backspace);
        let ctrl_c = KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL);
        let decision = |d| Some(Answer::Decision(d));
        assert_eq!(typed(&[y]), None);
        assert_eq!(typed(&[y, enter]), decision(ApprovalDecision::Allow));
        assert_eq!(typed(&[enter]), decision(ApprovalDecision::Deny));
        assert_eq!(
            typed(&[y, back, back, enter]),
            decision(ApprovalDecision::Deny)
        );
        assert_eq!(
            typed(&[key(KeyCode::Esc)]),
            decision(ApprovalDecision::Deny)
        );
        assert_eq!(typed(&[y, ctrl_c, enter]), Some(Answer::Interrupted));
    }
}
