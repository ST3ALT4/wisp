//! Keeps model-written text from driving the terminal or hiding what the user approves.

/// Show characters that a terminal acts on, hides or reorders in escaped form (`\r`, `\x1b`,
/// `\u{202e}`). Newlines and tabs stay. Nothing is dropped: approvals must show all of it.
pub(crate) fn visible(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\n' | '\t' => out.push(ch),
            '\r' => out.push_str("\\r"),
            c if c.is_control() => out.push_str(&format!("\\x{:02x}", u32::from(c))),
            c if is_invisible(c) => out.push_str(&format!("\\u{{{:x}}}", u32::from(c))),
            c => out.push(c),
        }
    }
    out
}

/// Characters without a glyph of their own: zero-width, bidi controls, fillers and tags.
/// Combining marks are not listed; ordinary text needs them.
fn is_invisible(c: char) -> bool {
    matches!(
        c,
        '\u{ad}'
            | '\u{34f}'
            | '\u{61c}'
            | '\u{115f}'..='\u{1160}'
            | '\u{17b4}'..='\u{17b5}'
            | '\u{180b}'..='\u{180f}'
            | '\u{200b}'..='\u{200f}'
            | '\u{2028}'..='\u{202e}'
            | '\u{2060}'..='\u{206f}'
            | '\u{3164}'
            | '\u{fe00}'..='\u{fe0f}'
            | '\u{feff}'
            | '\u{ffa0}'
            | '\u{fff0}'..='\u{fffb}'
            | '\u{e0000}'..='\u{e0fff}'
    )
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum State {
    #[default]
    Text,
    /// After ESC.
    Esc,
    /// In `ESC ( B` and the like, before the final character.
    Intermediate,
    /// In `ESC [ ...`.
    Csi,
    /// In a string sequence such as OSC (`ESC ] ... BEL`).
    Str,
    /// After an ESC inside a string sequence.
    StrEsc,
}

/// Removes escape sequences and control characters (except newline and tab) from streamed text.
/// It remembers a sequence that is cut in two by a chunk border.
#[derive(Debug, Default)]
pub(crate) struct EscapeFilter(State);

impl EscapeFilter {
    /// The printable part of the next chunk.
    pub(crate) fn push(&mut self, chunk: &str) -> String {
        let mut out = String::with_capacity(chunk.len());
        for ch in chunk.chars() {
            // `false`: the character ended a broken sequence and is itself still to be handled.
            while !self.step(ch, &mut out) {}
        }
        out
    }

    fn step(&mut self, ch: char, out: &mut String) -> bool {
        let (next, handled) = match (self.0, ch) {
            (State::Text | State::Esc, '\u{1b}') => (State::Esc, true),
            (State::Text, '\u{9b}') => (State::Csi, true),
            (State::Text, '\u{90}' | '\u{98}' | '\u{9d}'..='\u{9f}') => (State::Str, true),
            (State::Text, c) => {
                if matches!(c, '\n' | '\t') || !c.is_control() {
                    out.push(c);
                }
                (State::Text, true)
            }
            (State::Esc, '[') => (State::Csi, true),
            (State::Esc, ']' | 'P' | 'X' | '^' | '_') => (State::Str, true),
            (State::Esc | State::Intermediate, ' '..='/') => (State::Intermediate, true),
            (State::Esc | State::Intermediate, '0'..='~') => (State::Text, true),
            (State::Csi, ' '..='?') => (State::Csi, true),
            (State::Csi, '@'..='~') => (State::Text, true),
            (State::Str, '\u{7}' | '\u{9c}') | (State::StrEsc, '\\') => (State::Text, true),
            (State::Str, '\u{1b}') => (State::StrEsc, true),
            // An unfinished string must not swallow the rest of the answer.
            (State::Str, '\n') => (State::Text, false),
            (State::Str, _) => (State::Str, true),
            (State::StrEsc, _) => (State::Esc, false),
            (State::Esc | State::Intermediate | State::Csi, _) => (State::Text, false),
        };
        self.0 = next;
        handled
    }
}

/// [`EscapeFilter`] for text that is complete.
pub(crate) fn strip_escapes(raw: &str) -> String {
    EscapeFilter::default().push(raw)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visible_shows_everything_that_could_hide_text() {
        assert_eq!(visible("rm x\r  $ ls"), "rm x\\r  $ ls");
        assert_eq!(visible("true \u{1b}] ; rm -rf *"), "true \\x1b] ; rm -rf *");
        assert_eq!(
            visible("a\u{202e}b\u{200b}c\u{9b}d"),
            "a\\u{202e}b\\u{200b}c\\x9bd"
        );
        assert_eq!(
            visible("tab\there\nñ 日本 e\u{301}"),
            "tab\there\nñ 日本 e\u{301}"
        );
    }

    #[test]
    fn filter_handles_sequences_cut_at_any_point() {
        let raw = "a\u{1b}[31mb\u{1b}]0;title\u{7}c\u{1b}]8;;u\u{1b}\\d\u{1b}(Be\r\n\u{9b}2Jf";
        assert_eq!(strip_escapes(raw), "abcde\nf");
        for (cut, _) in raw.char_indices() {
            let mut filter = EscapeFilter::default();
            let joined = filter.push(&raw[..cut]) + &filter.push(&raw[cut..]);
            assert_eq!(joined, "abcde\nf", "cut at {cut}");
        }
    }

    #[test]
    fn a_broken_sequence_keeps_the_text_after_it() {
        assert_eq!(strip_escapes("a\u{1b}]52;c;xx\nnext"), "a\nnext");
        assert_eq!(strip_escapes("a\u{1b}[3\nb"), "a\nb");
        assert_eq!(strip_escapes("a\u{1b}ñ"), "añ");
    }
}
