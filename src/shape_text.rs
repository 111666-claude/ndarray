// Copyright 2026 bluss and ndarray developers.
//
// Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
// http://www.apache.org/licenses/LICENSE-2.0> or the MIT license
// <LICENSE-MIT or http://opensource.org/licenses/MIT>, at your
// option. This file may not be copied, modified, or distributed
// except according to those terms.

//! Strict conversion of runtime *shape-description text* into a dynamic
//! dimension ([`IxDyn`]).
//!
//! Runtime configuration, diagnostics or wire protocols often carry array
//! shapes as text such as `"2,3"`. The conversion in this module is a pure,
//! total function of its input: every legal description yields an
//! [`IxDyn`] whose axis lengths are exactly the parsed decimal list, and every
//! malformed axis yields a [`ShapeParseError`] carrying the **zero-based axis
//! index** and a **stable machine-readable reason category**.
//!
//! # Grammar (canonical strict dialect)
//!
//! A shape description is a comma-separated list of axis lengths:
//!
//! - The empty text `""` — as well as the explicit empty wrappers `"()"` and
//!   `"[]"` — denotes the **zero-dimensional** shape, i.e. `IxDyn(&[])`
//!   (`ndim() == 0`).
//! - Each axis is a non-empty run of ASCII decimal digits (`0`..=`9`) whose
//!   value fits [`Ix`] (the platform `usize`).
//! - A single `"0"` is a legal **zero-length axis**: the result is
//!   `IxDyn(&[0])` (`ndim() == 1`). This is deliberately distinct from the
//!   zero-dimensional shape above: rank zero versus one axis of length zero.
//! - The canonical decimal representation is required by default: `"01"` is
//!   rejected with [`ShapeParseErrorKind::LeadingZero`]. The lenient options
//!   accept such tokens and interpret them as the integer they denote.
//! - Only `,` separates axes. Any other punctuation or character inside an
//!   axis token (for example `;`, `:`, `x`, `×`, signs, underscores or
//!   non-ASCII digits) is reported as
//!   [`ShapeParseErrorKind::InvalidCharacter`] at the axis being parsed.
//! - ASCII whitespace is tolerated as padding around the description and
//!   around axis tokens by the default options (so `"2, 3"` and
//!   `"(2, 3)"` parse); whitespace inside a digit run (for example `"1 2"`)
//!   is still an invalid character. Use [`ShapeParseOptions::strict`] to
//!   reject padding whitespace as well.
//! - An optional matching outer pair `(..)` or `[..]` is accepted and does
//!   not change axis numbering.
//!
//! # Error contract and safe retry
//!
//! Parsing never mutates the input and keeps no parser-global state; the
//! [`ShapeTextParser`] stores only options. A failed call returns an owned
//! error and leaves every subsequent conversion untouched, so an upper layer
//! can correct the text and call the same entry point again directly:
//!
//! ```
//! use ndarray::shape_text::parse_shape_text;
//! use ndarray::Dimension;
//! use ndarray::ShapeParseErrorKind;
//!
//! // A malformed axis returns a locatable, categorised error.
//! let err = parse_shape_text("2;3").unwrap_err();
//! assert_eq!(err.axis(), Some(0));
//! assert_eq!(err.kind(), ShapeParseErrorKind::InvalidCharacter);
//! assert_eq!(err.code(), "invalid_character");
//!
//! // Correct the text and retry: no residual state.
//! let shape = parse_shape_text("2,3").unwrap();
//! assert_eq!(shape.slice(), &[2, 3]);
//! ```
//!
//! Error fields and [`code`](ShapeParseError::code) strings are stable,
//! locale-independent identifiers; the [`Display`](core::fmt::Display) text is
//! English and embeds the same code. Callers that need to react to a failure
//! should match on [`ShapeParseErrorKind`] (or switch on the code) rather than
//! parse the displayed message.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;
use core::str::FromStr;
#[cfg(feature = "std")]
use std::error::Error;

use crate::{Dimension, IntoDimension, Ix, IxDyn};

/// Stable reason category for a shape-description parse failure.
///
/// The enum is `#[non_exhaustive]` so new categories can be added without
/// breaking exhaustive matches in downstream crates; the
/// [`code`](ShapeParseErrorKind::code) strings are the stable wire/assertion
/// identifiers and will never be renamed.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ShapeParseErrorKind
{
    /// An axis token is empty (a leading, trailing or repeated separator,
    /// or a whitespace-only token).
    EmptyAxis,
    /// A decimal axis token has a non-canonical leading zero (e.g. `"01"`
    /// or `"007"`). The single canonical zero `"0"` is accepted.
    LeadingZero,
    /// An axis token contains a character that is not an ASCII decimal digit
    /// (an illegal separator such as `;`/`:`/`x`, a sign, an underscore,
    /// internal whitespace, or a non-ASCII digit).
    InvalidCharacter,
    /// A decimal axis length does not fit in [`Ix`] (`usize` on the target
    /// platform).
    IntegerOverflow,
    /// The description has a structural problem that cannot be attributed to
    /// a single axis token.
    InvalidSyntax,
    /// The parsed rank is incompatible with a requested fixed-rank dimension
    /// (used by [`parse_shape_as`]).
    RankMismatch,
}

impl ShapeParseErrorKind
{
    /// Return the stable, locale-independent machine-readable code for this
    /// category.
    ///
    /// These codes are part of the conversion contract: they are intended for
    /// logs, wire protocols, tests and retry decisions and are not affected
    /// by localization.
    #[must_use]
    pub const fn code(self) -> &'static str
    {
        match self {
            Self::EmptyAxis => "empty_axis",
            Self::LeadingZero => "leading_zero",
            Self::InvalidCharacter => "invalid_character",
            Self::IntegerOverflow => "integer_overflow",
            Self::InvalidSyntax => "invalid_syntax",
            Self::RankMismatch => "rank_mismatch",
        }
    }

    /// Return a short, stable English description of the category.
    ///
    /// This text is intentionally not localized; programmatic handling must
    /// use the kind or [`code`](Self::code).
    #[must_use]
    pub const fn description(self) -> &'static str
    {
        match self {
            Self::EmptyAxis => "an axis has an empty length description",
            Self::LeadingZero => "decimal axis length uses a non-canonical leading zero",
            Self::InvalidCharacter => "axis description contains a character other than an ASCII decimal digit",
            Self::IntegerOverflow => "axis length exceeds the platform usize limit",
            Self::InvalidSyntax => "malformed shape description",
            Self::RankMismatch => "parsed rank does not match the requested fixed-rank dimension",
        }
    }
}

/// A locatable, categorised failure while parsing shape-description text.
///
/// Use [`kind`](Self::kind) / [`code`](Self::code) for the stable reason
/// category and [`axis`](Self::axis) for the zero-based index of the offending
/// axis (present for every axis-attributable error). [`offset`](Self::offset)
/// is the byte offset of the error anchor in the original input and
/// [`token`](Self::token) is the offending axis segment when available.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShapeParseError
{
    kind: ShapeParseErrorKind,
    axis: Option<usize>,
    offset: Option<usize>,
    token: Option<String>,
}

impl ShapeParseError
{
    /// Construct an error attributed to a specific axis.
    fn new_axis(kind: ShapeParseErrorKind, axis: usize, offset: usize, token: Option<impl Into<String>>) -> Self
    {
        Self {
            kind,
            axis: Some(axis),
            offset: Some(offset),
            token: token.map(Into::into),
        }
    }

    /// Construct an error that is not attributable to a single axis.
    fn new_whole(kind: ShapeParseErrorKind) -> Self
    {
        Self {
            kind,
            axis: None,
            offset: None,
            token: None,
        }
    }

    /// The stable reason category.
    #[must_use]
    pub fn kind(&self) -> ShapeParseErrorKind
    {
        self.kind
    }

    /// The stable locale-independent code (see
    /// [`ShapeParseErrorKind::code`]).
    #[must_use]
    pub fn code(&self) -> &'static str
    {
        self.kind.code()
    }

    /// Zero-based index of the offending axis, if the error is axis-specific.
    ///
    /// Axis indices follow the order of axes in the description (the first
    /// comma-separated length is axis `0`), independent of any optional
    /// wrapper punctuation.
    #[must_use]
    pub fn axis(&self) -> Option<usize>
    {
        self.axis
    }

    /// Alias for [`axis`](Self::axis) for callers that prefer the name
    /// `axis_index`.
    #[must_use]
    pub fn axis_index(&self) -> Option<usize>
    {
        self.axis
    }

    /// Byte offset of the error anchor within the original input text, when
    /// available.
    #[must_use]
    pub fn offset(&self) -> Option<usize>
    {
        self.offset
    }

    /// The offending axis segment (the raw text between its surrounding
    /// separators), when available. This is input-derived data, not a
    /// localized message.
    #[must_use]
    pub fn token(&self) -> Option<&str>
    {
        self.token.as_deref()
    }
}

impl fmt::Display for ShapeParseError
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result
    {
        write!(
            f,
            "shape description parse error [{}]: {}",
            self.code(),
            self.kind.description()
        )?;
        match (self.axis, self.offset) {
            (Some(axis), Some(offset)) => {
                write!(f, " (axis {axis}, byte offset {offset})")?;
            }
            (Some(axis), None) => {
                write!(f, " (axis {axis})")?;
            }
            (None, Some(offset)) => {
                write!(f, " (byte offset {offset})")?;
            }
            (None, None) => {}
        }
        Ok(())
    }
}

#[cfg(feature = "std")]
impl Error for ShapeParseError {}

/// Options controlling the strictness of shape-description parsing.
///
/// The defaults implement the canonical strict dialect described in the
/// [module documentation](self): padding whitespace and optional wrappers are
/// tolerated, but leading zeros are rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShapeParseOptions
{
    /// Tolerate ASCII whitespace used as padding around the description and
    /// around each axis token. Internal whitespace inside a digit run remains
    /// an [`ShapeParseErrorKind::InvalidCharacter`].
    pub allow_whitespace: bool,
    /// Accept decimal tokens with leading zeros (for example `"01"`) and
    /// interpret them by their numeric value. When `false`, such tokens fail
    /// with [`ShapeParseErrorKind::LeadingZero`].
    pub allow_leading_zeros: bool,
    /// Accept an optional matching outer `(..)` or `[..]` wrapper around the
    /// whole description.
    pub allow_wrappers: bool,
}

impl Default for ShapeParseOptions
{
    fn default() -> Self
    {
        Self {
            allow_whitespace: true,
            allow_leading_zeros: false,
            allow_wrappers: true,
        }
    }
}

impl ShapeParseOptions
{
    /// The strict canonical dialect: no padding whitespace and no leading
    /// zeros; optional matching wrappers remain accepted.
    #[must_use]
    pub const fn strict() -> Self
    {
        Self {
            allow_whitespace: false,
            allow_leading_zeros: false,
            allow_wrappers: true,
        }
    }

    /// A lenient numeric dialect: padding whitespace and leading zeros are
    /// both accepted.
    #[must_use]
    pub const fn lenient() -> Self
    {
        Self {
            allow_whitespace: true,
            allow_leading_zeros: true,
            allow_wrappers: true,
        }
    }
}

/// A reusable shape-description parser carrying [`ShapeParseOptions`].
///
/// The parser itself holds no per-input state: every call to
/// [`parse`](Self::parse) is an independent pure conversion. A failed parse
/// therefore cannot consume input or leave state that affects a later call;
/// reuse the same parser with corrected text to retry safely.
#[derive(Clone, Debug, Default)]
pub struct ShapeTextParser
{
    options: ShapeParseOptions,
}

impl ShapeTextParser
{
    /// Create a parser with the default ([`ShapeParseOptions::default`])
    /// options.
    #[must_use]
    pub fn new() -> Self
    {
        Self::default()
    }

    /// Create a parser with explicit options.
    #[must_use]
    pub const fn with_options(options: ShapeParseOptions) -> Self
    {
        Self { options }
    }

    /// Return the options used by this parser.
    #[must_use]
    pub const fn options(&self) -> ShapeParseOptions
    {
        self.options
    }

    /// Parse `text` into a dynamic dimension using this parser's options.
    ///
    /// This is a pure, retry-safe operation; see the module documentation.
    pub fn parse(&self, text: &str) -> Result<IxDyn, ShapeParseError>
    {
        parse_shape_with_options(text, self.options)
    }
}

/// Parse a shape-description text into a dynamic [`IxDyn`] dimension using
/// the default strict-canonical options.
///
/// This is the primary entry point. It is a pure function: the same input
/// always produces the same result, and a failed call has no effect on any
/// later call.
///
/// # Examples
///
/// ```
/// use ndarray::shape_text::parse_shape_text;
/// use ndarray::Dimension;
///
/// assert_eq!(parse_shape_text("2,3").unwrap().slice(), &[2, 3]);
/// assert_eq!(parse_shape_text("").unwrap().slice(), &[]); // zero-dimensional
/// assert_eq!(parse_shape_text("0").unwrap().slice(), &[0]); // zero-length axis
/// ```
pub fn parse_shape_text(text: &str) -> Result<IxDyn, ShapeParseError>
{
    parse_shape_with_options(text, ShapeParseOptions::default())
}

/// Alias for [`parse_shape_text`].
///
/// Provided as the short, conventional name for the conversion.
pub fn parse_shape(text: &str) -> Result<IxDyn, ShapeParseError>
{
    parse_shape_text(text)
}

/// Alias for [`parse_shape_text`], naming the full *shape description*
/// conversion requested by runtime configuration layers.
pub fn parse_shape_description(text: &str) -> Result<IxDyn, ShapeParseError>
{
    parse_shape_text(text)
}

/// Parse a shape-description text with the lenient dialect, accepting leading
/// zeros such as `"01"` (interpreted as `1`).
///
/// All other strict checks (digits only, comma separators, `usize` bounds,
/// empty-axis detection and rank-zero identity) still apply.
pub fn parse_shape_lenient(text: &str) -> Result<IxDyn, ShapeParseError>
{
    parse_shape_with_options(text, ShapeParseOptions::lenient())
}

/// Parse a shape-description text with explicit [`ShapeParseOptions`].
///
/// See the [module grammar documentation](self) for the accepted syntax and
/// the error contract.
pub fn parse_shape_with_options(text: &str, options: ShapeParseOptions) -> Result<IxDyn, ShapeParseError>
{
    let dims = parse_dimension_list_with_options(text, options)?;
    // `Vec<Ix>` implements `IntoDimension<Dim = IxDyn>` and preserves the
    // exact axis list, including an empty list (rank zero).
    Ok(dims.into_dimension())
}

/// Parse a shape-description text into the raw axis-length list
/// (`Vec<usize>`) using the default strict-canonical options.
///
/// This is the list-level view of [`parse_shape_text`]: the returned vector is
/// exactly the independent dimension list the text describes (`[]` for the
/// zero-dimensional shape, `[0]` for a single zero-length axis).
///
/// # Examples
///
/// ```
/// use ndarray::shape_text::parse_dimension_list;
///
/// assert_eq!(parse_dimension_list("2,3").unwrap(), vec![2, 3]);
/// assert_eq!(parse_dimension_list("").unwrap(), Vec::<usize>::new());
/// assert_eq!(parse_dimension_list("0").unwrap(), vec![0]);
/// ```
pub fn parse_dimension_list(text: &str) -> Result<Vec<Ix>, ShapeParseError>
{
    parse_dimension_list_with_options(text, ShapeParseOptions::default())
}

/// Parse a shape-description text into the raw axis-length list with explicit
/// [`ShapeParseOptions`].
pub fn parse_dimension_list_with_options(text: &str, options: ShapeParseOptions) -> Result<Vec<Ix>, ShapeParseError>
{
    tokenize_shape_text(text, options)
}

/// Parse a shape-description text into a fixed-rank dimension `D`.
///
/// The text is first parsed as a dynamic axis list and then converted through
/// [`Dimension::from_slice`], so a rank mismatch (for example `"2,3"` with
/// `D = Ix1`) yields [`ShapeParseErrorKind::RankMismatch`] instead of silently
/// truncating or padding.
///
/// # Examples
///
/// ```
/// use ndarray::Dimension;
/// use ndarray::{Ix2, shape_text::parse_shape_as};
///
/// let shape: Ix2 = parse_shape_as("2, 3").unwrap();
/// assert_eq!(shape.slice(), &[2, 3]);
/// ```
pub fn parse_shape_as<D>(text: &str) -> Result<D, ShapeParseError>
where D: Dimension
{
    let dynamic = parse_shape_text(text)?;
    D::from_slice(dynamic.slice()).ok_or_else(|| ShapeParseError::new_whole(ShapeParseErrorKind::RankMismatch))
}

/// Parse a shape-description text via the standard [`FromStr`] trait.
///
/// This uses the same default strict-canonical rules as
/// [`parse_shape_text`], so `"2,3".parse::<IxDyn>()` is equivalent to
/// `parse_shape_text("2,3")`.
impl FromStr for IxDyn
{
    type Err = ShapeParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err>
    {
        parse_shape_text(s)
    }
}

impl IxDyn
{
    /// Parse a shape-description text into this dynamic dimension using the
    /// default strict-canonical options.
    ///
    /// This is an inherent-method convenience equivalent to
    /// [`parse_shape_text`].
    pub fn parse_shape_text(text: &str) -> Result<IxDyn, ShapeParseError>
    {
        parse_shape_text(text)
    }

    /// Parse a shape-description text into this dynamic dimension.
    ///
    /// Alias for [`IxDyn::parse_shape_text`].
    pub fn from_shape_text(text: &str) -> Result<IxDyn, ShapeParseError>
    {
        parse_shape_text(text)
    }
}

/// Independent character-level tokenizer.
///
/// Returns the validated axis length list. All error anchors are reported as
/// byte offsets into the original `input`.
fn tokenize_shape_text(input: &str, options: ShapeParseOptions) -> Result<Vec<Ix>, ShapeParseError>
{
    // Drop outer ASCII padding first so wrapper detection and offsets refer
    // to the actual description content.
    let (padded, padding_shift) = strip_outer_padding(input, options.allow_whitespace);
    // Drop one optional matching wrapper pair.
    let (text, wrapper_shift) = strip_optional_wrapper(padded, options.allow_wrappers);
    let base = padding_shift + wrapper_shift;

    let mut dims: Vec<Ix> = Vec::new();
    // Zero-based index of the axis currently being parsed.
    let mut axis = 0usize;
    // Byte offset in `text` where the current comma-separated segment starts.
    let mut segment_start = 0usize;
    // Byte offset of the first digit of the current axis number.
    let mut digit_start: Option<usize> = None;
    // Byte offset just past the last digit of the current axis number.
    let mut digit_end = 0usize;
    let mut value: Ix = 0;
    let mut digit_count = 0usize;
    let mut first_digit_zero = false;
    let mut seen_digit = false;
    // True after digits were followed by ASCII whitespace that may be token
    // padding; another digit before the separator is then an internal gap.
    let mut trailing_padding = false;

    for (idx, ch) in text.char_indices() {
        if ch == ',' {
            finalize_axis(
                text, idx, base, axis, segment_start, digit_start, digit_end, value, digit_count, first_digit_zero,
                seen_digit, options.allow_leading_zeros, &mut dims,
            )?;

            axis += 1;
            segment_start = idx + ch.len_utf8();
            digit_start = None;
            digit_end = 0;
            value = 0;
            digit_count = 0;
            first_digit_zero = false;
            seen_digit = false;
            trailing_padding = false;
            continue;
        }

        if ch.is_ascii_digit() {
            if trailing_padding {
                // e.g. "1 2": whitespace separated two numbers inside one axis.
                return Err(ShapeParseError::new_axis(
                    ShapeParseErrorKind::InvalidCharacter,
                    axis,
                    base + idx,
                    Some(segment_to_end(text, segment_start, idx)),
                ));
            }
            if !seen_digit {
                seen_digit = true;
                digit_start = Some(idx);
                first_digit_zero = ch == '0';
            }
            digit_count += 1;
            digit_end = idx + ch.len_utf8();
            let digit = (ch as u8) - b'0';
            value = match value
                .checked_mul(10)
                .and_then(|v| v.checked_add(digit as Ix))
            {
                Some(next) => next,
                None => {
                    let token_end = digit_end;
                    let token = digit_start
                        .map(|start| &text[start..token_end])
                        .unwrap_or("");
                    return Err(ShapeParseError::new_axis(
                        ShapeParseErrorKind::IntegerOverflow,
                        axis,
                        base + digit_start.unwrap_or(idx),
                        Some(token),
                    ));
                }
            };
            continue;
        }

        if ch.is_ascii_whitespace() && options.allow_whitespace {
            if seen_digit {
                trailing_padding = true;
            }
            // Whitespace before the first digit is boundary padding and is
            // ignored.
            continue;
        }

        // Any other character — an illegal separator (`;`, `:`, `x`, `×`,
        // `|`, ...), a sign, `_`, `.`, a non-ASCII digit, or whitespace in
        // strict mode — anchors an InvalidCharacter error at this axis.
        return Err(ShapeParseError::new_axis(
            ShapeParseErrorKind::InvalidCharacter,
            axis,
            base + idx,
            Some(segment_to_next_comma(text, segment_start, idx)),
        ));
    }

    // A completely empty inner description (empty text, or only padding
    // whitespace) is the zero-dimensional shape, not an empty axis.
    if !seen_digit && dims.is_empty() && axis == 0 && segment_start == 0 {
        return Ok(dims);
    }

    // Finalize the final axis after the last separator (or the whole text).
    if !seen_digit {
        return Err(ShapeParseError::new_axis(
            ShapeParseErrorKind::EmptyAxis,
            axis,
            base + segment_start,
            Some(&text[segment_start..]),
        ));
    }

    if !options.allow_leading_zeros && digit_count > 1 && first_digit_zero {
        let start = digit_start.unwrap_or(segment_start);
        return Err(ShapeParseError::new_axis(
            ShapeParseErrorKind::LeadingZero,
            axis,
            base + start,
            Some(&text[start..digit_end]),
        ));
    }

    dims.push(value);
    Ok(dims)
}

/// Validate and push the axis ending at a comma at byte offset `comma_idx`.
#[allow(clippy::too_many_arguments)]
fn finalize_axis(
    text: &str, comma_idx: usize, base: usize, axis: usize, segment_start: usize, digit_start: Option<usize>,
    digit_end: usize, value: Ix, digit_count: usize, first_digit_zero: bool, seen_digit: bool,
    allow_leading_zeros: bool, dims: &mut Vec<Ix>,
) -> Result<(), ShapeParseError>
{
    if !seen_digit {
        return Err(ShapeParseError::new_axis(
            ShapeParseErrorKind::EmptyAxis,
            axis,
            base + comma_idx,
            Some(&text[segment_start..comma_idx]),
        ));
    }

    if !allow_leading_zeros && digit_count > 1 && first_digit_zero {
        let start = digit_start.unwrap_or(segment_start);
        return Err(ShapeParseError::new_axis(
            ShapeParseErrorKind::LeadingZero,
            axis,
            base + start,
            Some(&text[start..digit_end]),
        ));
    }

    dims.push(value);
    Ok(())
}

/// Remove leading/trailing ASCII whitespace when padding is tolerated.
///
/// Returns the trimmed slice and the byte length of the removed leading
/// padding (used to map error offsets back to the original input).
fn strip_outer_padding(text: &str, allow_whitespace: bool) -> (&str, usize)
{
    if !allow_whitespace {
        return (text, 0);
    }
    let leading = text.bytes().take_while(|b| b.is_ascii_whitespace()).count();
    let trimmed = text.trim_matches(|c: char| c.is_ascii_whitespace());
    (trimmed, leading)
}

/// Remove one optional matching outer `(..)` or `[..]` wrapper.
///
/// A lone opening bracket without a matching close is left in place so the
/// character validator reports it at axis `0`.
fn strip_optional_wrapper(text: &str, allow_wrappers: bool) -> (&str, usize)
{
    if !allow_wrappers || text.len() < 2 {
        return (text, 0);
    }
    let open = text.as_bytes()[0];
    let close = text.as_bytes()[text.len() - 1];
    let expected_close = match open {
        b'(' => Some(b')'),
        b'[' => Some(b']'),
        _ => None,
    };
    if expected_close == Some(close) {
        return (&text[1..text.len() - 1], 1);
    }
    (text, 0)
}

/// Return the current segment from `segment_start` up to the next comma at or
/// after `anchor` (or end of text), used as the error token context.
fn segment_to_next_comma(text: &str, segment_start: usize, anchor: usize) -> String
{
    let relative = text[anchor..].find(',');
    let end = relative.map(|p| anchor + p).unwrap_or(text.len());
    String::from(&text[segment_start..end])
}

/// Return the current segment from `segment_start` through `anchor` (the
/// character that triggered the error), used as token context.
fn segment_to_end(text: &str, segment_start: usize, anchor: usize) -> String
{
    // `anchor` is the byte offset of the offending digit; include it.
    let ch_len = text[anchor..].chars().next().map_or(1, char::len_utf8);
    String::from(&text[segment_start..anchor + ch_len])
}

#[cfg(test)]
mod tests
{
    use super::*;

    #[test]
    fn code_is_stable_ascii_identifier()
    {
        for kind in [
            ShapeParseErrorKind::EmptyAxis,
            ShapeParseErrorKind::LeadingZero,
            ShapeParseErrorKind::InvalidCharacter,
            ShapeParseErrorKind::IntegerOverflow,
            ShapeParseErrorKind::InvalidSyntax,
            ShapeParseErrorKind::RankMismatch,
        ] {
            let code = kind.code();
            assert!(!code.is_empty());
            assert!(code
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_'));
        }
    }

    #[test]
    fn options_default_is_strict_on_leading_zeros()
    {
        let opts = ShapeParseOptions::default();
        assert!(opts.allow_whitespace);
        assert!(!opts.allow_leading_zeros);
        assert!(opts.allow_wrappers);
        assert!(!ShapeParseOptions::strict().allow_whitespace);
        assert!(ShapeParseOptions::lenient().allow_leading_zeros);
    }
}
