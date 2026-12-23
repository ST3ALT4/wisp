//! Notices when a model is stuck repeating itself.
//!
//! Small models sometimes fall into a loop and write the same text until the context is full.
//! Only exact repetition counts, and a lot of it, so normal answers and code are left alone.

/// Shown when an answer was stopped.
pub const REPEAT_NOTICE: &str = "stopped the answer: the model kept repeating the same text (`agent.stop_repeats = false` turns this check off)";

/// This much of nothing but repetition is a loop.
const MIN_TEXT_BYTES: usize = 2000;
/// Files that a tool call writes may rightly repeat themselves, such as tables of zeros.
const MIN_ARGUMENT_BYTES: usize = 8000;
/// The repeated part must occur at least this often.
const MIN_COPIES: usize = 4;
/// Bytes looked at: enough for `MIN_COPIES` of a long paragraph.
const TAIL_BYTES: usize = 8192;
/// Look again after this many new bytes.
const CHECK_EVERY: usize = 256;

/// A loop at the end of a text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Loop {
    /// Bytes at the end that only repeat.
    span: usize,
    /// Length of one copy.
    period: usize,
}

impl Loop {
    /// Shorten `text`, which ends in this loop, to the first copy.
    pub(crate) fn cut(self, text: &mut String) {
        let mut keep = (text.len().saturating_sub(self.span) + self.period).min(text.len());
        while !text.is_char_boundary(keep) {
            keep -= 1;
        }
        text.truncate(keep);
    }
}

/// Watches one growing text.
#[derive(Debug)]
pub(crate) struct Repeats {
    min_bytes: usize,
    tail: Vec<u8>,
    unchecked: usize,
}

impl Repeats {
    pub(crate) const fn in_text() -> Self {
        Self::new(MIN_TEXT_BYTES)
    }

    pub(crate) const fn in_arguments() -> Self {
        Self::new(MIN_ARGUMENT_BYTES)
    }

    const fn new(min_bytes: usize) -> Self {
        Self {
            min_bytes,
            tail: Vec::new(),
            unchecked: 0,
        }
    }

    /// Add new text; returns the loop it is stuck in, if any.
    pub(crate) fn push(&mut self, text: &str) -> Option<Loop> {
        self.tail.extend_from_slice(text.as_bytes());
        self.unchecked += text.len();
        if self.unchecked < CHECK_EVERY {
            return None;
        }
        self.unchecked = 0;
        let extra = self.tail.len().saturating_sub(TAIL_BYTES);
        self.tail.drain(..extra);
        self.find()
    }

    /// The longest end of the tail that is one part repeated `MIN_COPIES` times or more.
    fn find(&self) -> Option<Loop> {
        if self.tail.len() < self.min_bytes {
            return None;
        }
        // Borders of every prefix of the reversed tail (Knuth-Morris-Pratt): a text of length
        // `n` whose longest border is `b` repeats with period `n - b`.
        let back: Vec<u8> = self.tail.iter().rev().copied().collect();
        let mut border = vec![0usize; back.len()];
        let mut found = None;
        for i in 1..back.len() {
            let mut b = border[i - 1];
            while b > 0 && back[i] != back[b] {
                b = border[b - 1];
            }
            if back[i] == back[b] {
                b += 1;
            }
            border[i] = b;
            let (span, period) = (i + 1, i + 1 - b);
            if span >= self.min_bytes && period * MIN_COPIES <= span {
                found = Some(Loop { span, period });
            }
        }
        found
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Feed `text` in small pieces, as a stream does; returns what is left if it was a loop.
    fn stopped(mut watch: Repeats, text: &str) -> Option<String> {
        let mut seen = String::new();
        for c in text.chars() {
            seen.push(c);
            if let Some(found) = watch.push(c.encode_utf8(&mut [0; 4])) {
                found.cut(&mut seen);
                return Some(seen);
            }
        }
        None
    }

    #[test]
    fn loops_are_found_and_cut_to_one_copy() {
        let word = format!("Sure.\n{}", "findFirstElement\n".repeat(200));
        let left = stopped(Repeats::in_text(), &word).unwrap_or_default();
        assert!(left.starts_with("Sure.\n"), "{left}");
        assert!(left.len() < 60, "{left}");

        let paragraph: String = (0..150).map(|i| format!("größer {i} ")).collect();
        let left = stopped(Repeats::in_text(), &paragraph.repeat(6)).unwrap_or_default();
        assert!(left.len() < 2 * paragraph.len(), "{}", left.len());
        assert!(stopped(Repeats::in_text(), &" ".repeat(3000)).is_some());
        assert!(stopped(Repeats::in_arguments(), &"0, ".repeat(4000)).is_some());
    }

    #[test]
    fn normal_text_is_left_alone() {
        let list: String = (0..500).map(|i| format!("| row {i} | 0 | 0 |\n")).collect();
        assert_eq!(stopped(Repeats::in_text(), &list), None);
        // A long rule, a few equal lines, three equal blocks.
        let rule = format!("{}\nend\n", "-".repeat(1500));
        assert_eq!(stopped(Repeats::in_text(), &rule), None);
        let block: String = (0..120).map(|i| format!("let x{i} = {i};\n")).collect();
        assert_eq!(stopped(Repeats::in_text(), &block.repeat(3)), None);
        // What would be a loop in an answer may be a file.
        assert_eq!(stopped(Repeats::in_arguments(), &"0, ".repeat(2000)), None);
    }
}
