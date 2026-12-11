//! Compatibility module for strict shape-description parsing.
//!
//! The canonical implementation lives in [`crate::shape_text`]; this module
//! re-exports its complete public API under the conventional `shape_parse`
//! path so that both `ndarray::shape_text::parse_shape_text` and
//! `ndarray::shape_parse::parse_shape` resolve to the same conversion.

pub use crate::shape_text::*;
