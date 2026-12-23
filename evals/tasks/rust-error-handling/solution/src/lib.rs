use std::fmt;

#[derive(Debug, PartialEq)]
pub enum ParseError {
    MissingEquals { line: usize },
    BadNumber { line: usize },
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingEquals { line } => write!(f, "line {line}: missing `=`"),
            Self::BadNumber { line } => write!(f, "line {line}: bad number"),
        }
    }
}

impl std::error::Error for ParseError {}

/// Parse lines such as `apples = 3`.
pub fn parse_pairs(text: &str) -> Result<Vec<(String, u32)>, ParseError> {
    text.lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty())
        .map(|(i, l)| {
            let line = i + 1;
            let (key, value) = l.split_once('=').ok_or(ParseError::MissingEquals { line })?;
            let value = value.trim().parse().map_err(|_| ParseError::BadNumber { line })?;
            Ok((key.trim().to_string(), value))
        })
        .collect()
}
