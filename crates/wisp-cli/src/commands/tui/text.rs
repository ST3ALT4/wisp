//! Text cleaning and wrapping for the terminal UI.

use unicode_width::UnicodeWidthChar;

/// Drop escape sequences and control characters, so model or tool output cannot drive the
/// terminal. Tabs become spaces; newlines stay.
pub(super) fn sanitize(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '\u{1b}' => match chars.next() {
                // CSI: ends at the first byte in `@`..=`~`.
                Some('[') => {
                    for c in chars.by_ref() {
                        if ('@'..='~').contains(&c) {
                            break;
                        }
                    }
                }
                // OSC: ends at BEL or ESC \.
                Some(']') => {
                    while let Some(c) = chars.next() {
                        if c == '\u{7}' {
                            break;
                        }
                        if c == '\u{1b}' {
                            chars.next_if_eq(&'\\');
                            break;
                        }
                    }
                }
                _ => {}
            },
            '\t' => out.push_str("    "),
            '\n' => out.push('\n'),
            c if c.is_control() => {}
            c => out.push(c),
        }
    }
    out
}

fn width_of(text: &str) -> usize {
    text.chars().map(|c| c.width().unwrap_or(0)).sum()
}

/// Wrap `text` to `width` columns, breaking at spaces where possible.
pub(super) fn wrap(text: &str, width: usize) -> Vec<String> {
    let width = width.max(1);
    let mut rows = Vec::new();
    for line in text.split('\n') {
        let mut row = String::new();
        let mut used = 0;
        let mut last_space = None;
        for ch in line.chars() {
            let w = ch.width().unwrap_or(0);
            if used + w > width && !row.is_empty() {
                if ch == ' ' {
                    rows.push(std::mem::take(&mut row));
                    used = 0;
                    last_space = None;
                    continue;
                }
                // Keep an indent with its word instead of leaving a blank row.
                match last_space.filter(|&i: &usize| !row[..i].trim().is_empty()) {
                    Some(i) => {
                        let rest = row[i + 1..].to_string();
                        row.truncate(i);
                        rows.push(std::mem::replace(&mut row, rest));
                    }
                    None => rows.push(std::mem::take(&mut row)),
                }
                used = width_of(&row);
                last_space = None;
            }
            if ch == ' ' {
                last_space = Some(row.len());
            }
            row.push(ch);
            used += w;
        }
        rows.push(row);
    }
    rows
}

/// Wrap the input at exact columns and locate the cursor (a byte offset) as `(row, column)`.
pub(super) fn wrap_input(text: &str, cursor: usize, width: usize) -> (Vec<String>, usize, usize) {
    let width = width.max(1);
    let mut rows = vec![String::new()];
    let mut used = 0;
    let mut at = (0, 0);
    for (i, ch) in text.char_indices() {
        let w = ch.width().unwrap_or(0);
        if ch != '\n' && used + w > width {
            rows.push(String::new());
            used = 0;
        }
        if i == cursor {
            at = (rows.len() - 1, used);
        }
        if ch == '\n' {
            rows.push(String::new());
            used = 0;
        } else {
            if let Some(row) = rows.last_mut() {
                row.push(ch);
            }
            used += w;
        }
    }
    if cursor >= text.len() {
        if used >= width {
            rows.push(String::new());
            used = 0;
        }
        at = (rows.len() - 1, used);
    }
    (rows, at.0, at.1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_removes_terminal_control() {
        assert_eq!(sanitize("\u{1b}[31mred\u{1b}[0m\tx\r\n"), "red    x\n");
        assert_eq!(sanitize("a\u{1b}]0;title\u{7}b\u{1b}]8;;u\u{1b}\\c"), "abc");
        assert_eq!(sanitize("a\u{1b}[2"), "a");
    }

    #[test]
    fn wrap_breaks_at_spaces_and_splits_long_words() {
        assert_eq!(wrap("one two three", 8), ["one two", "three"]);
        assert_eq!(wrap("abcdefgh", 3), ["abc", "def", "gh"]);
        assert_eq!(wrap("a\n\nb", 5), ["a", "", "b"]);
        assert_eq!(wrap("日本語", 4), ["日本", "語"]);
        assert_eq!(wrap("    abcdef", 6), ["    ab", "cdef"]);
    }

    #[test]
    fn input_cursor_follows_wrapping() {
        assert_eq!(wrap_input("", 0, 4), (vec![String::new()], 0, 0));
        let (rows, row, col) = wrap_input("abcd", 4, 4);
        assert_eq!((rows.len(), row, col), (2, 1, 0));
        let (_, row, col) = wrap_input("ab\ncd", 3, 10);
        assert_eq!((row, col), (1, 0));
        let (_, row, col) = wrap_input("日本", 3, 10);
        assert_eq!((row, col), (0, 2));
    }
}
