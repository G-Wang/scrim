//! Prescriptive diagnostic errors with stable `E-*` codes.
//!
//! Every engine failure carries a machine-parseable code and an actionable
//! message naming the offending symbol and valid alternatives so coding agents
//! can self-correct in a single turn.

use std::fmt;

/// A structured engine error with a stable code (`E-*`) and actionable message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error {
    pub code: &'static str,
    pub message: String,
}

impl Error {
    /// Creates an error with an explicit code and message.
    #[inline]
    pub fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }

    /// Invalid path, unknown field/store, or mismatched JSON value type.
    #[inline]
    pub fn path(message: impl Into<String>) -> Self {
        Self::new("E-PATH", message)
    }

    /// Numeric value outside a field's declared `[lo..=hi]` range.
    #[inline]
    pub fn range(message: impl Into<String>) -> Self {
        Self::new("E-RANGE", message)
    }

    /// Schedule resolution failure (unknown system, cycle, ambiguous order, unregistered store).
    #[inline]
    pub fn schedule(message: impl Into<String>) -> Self {
        Self::new("E-SCHEDULE", message)
    }

    /// System attempted to access a store it did not declare in its manifest.
    #[inline]
    pub fn access(message: impl Into<String>) -> Self {
        Self::new("E-ACCESS", message)
    }

    /// Corrupt, truncated, incompatible, or out-of-budget binary snapshot.
    #[inline]
    pub fn snapshot(message: impl Into<String>) -> Self {
        Self::new("E-SNAPSHOT", message)
    }

    /// Determinism contract violation (e.g. non-finite state or replay hash mismatch).
    #[inline]
    pub fn determinism(message: impl Into<String>) -> Self {
        Self::new("E-DETERMINISM", message)
    }

    /// Domain invariant failure (including zero-sample vacuous assertions).
    #[inline]
    pub fn invariant(message: impl Into<String>) -> Self {
        Self::new("E-INVARIANT", message)
    }

    /// Game or system rule failure returned from user simulation code.
    #[inline]
    pub fn system(message: impl Into<String>) -> Self {
        Self::new("E-SYSTEM", message)
    }

    /// Returns a new error preserving `self.code` with `prefix` prepended (`"{prefix}: {message}"`).
    #[inline]
    pub fn with_prefix(self, prefix: impl fmt::Display) -> Self {
        Self {
            code: self.code,
            message: format!("{prefix}: {}", self.message),
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for Error {}
