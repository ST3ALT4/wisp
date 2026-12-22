//! Range checks for numbers in `wisp.setup`: an out-of-range value is an error, never clamped
//! behind the user's back.

use std::fmt::Display;

use crate::error::CoreError;

/// `value` if it is unset or within `lo..=hi`.
///
/// # Errors
/// Returns [`CoreError::Config`] naming `field` and the range.
pub(crate) fn in_range<T: PartialOrd + Display + Copy>(
    field: &str,
    value: Option<T>,
    lo: T,
    hi: T,
) -> Result<Option<T>, CoreError> {
    match value {
        Some(v) if v < lo || v > hi => Err(CoreError::Config(format!(
            "{field} = {v}: must be between {lo} and {hi}"
        ))),
        other => Ok(other),
    }
}

/// `value` if it is unset or at least `lo`.
///
/// # Errors
/// Returns [`CoreError::Config`] naming `field` and the minimum.
pub(crate) fn at_least<T: PartialOrd + Display + Copy>(
    field: &str,
    value: Option<T>,
    lo: T,
) -> Result<Option<T>, CoreError> {
    match value {
        Some(v) if v < lo => Err(CoreError::Config(format!(
            "{field} = {v}: must be at least {lo}"
        ))),
        other => Ok(other),
    }
}
