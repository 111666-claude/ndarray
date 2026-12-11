//! UID 416 black-box helper: parse one shape-description text and print a
//! single JSON object on stdout.
//!
//! Protocol:
//!   `uid416_shape_text_cli <shape-text>`
//!
//! Success: `{"ok":true,"ndim":N,"dims":[...]}`
//! Failure: `{"ok":false,"code":"...","kind":"...","axis":N|null,"offset":N|null}`
//!
//! A parse failure is a normal, structured result: the process exits `0` so
//! that independent acceptance drivers can consume the JSON without shell
//! error handling. Missing arguments print a JSON usage error and exit `2`.

use ndarray::shape_text::parse_shape_text;
use ndarray::Dimension;
use std::env;
use std::process::exit;

fn json_escape_digits_only(values: &[usize]) -> String
{
    values
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

fn main()
{
    let text = match env::args().nth(1) {
        Some(text) => text,
        None => {
            println!(r#"{{"ok":false,"code":"usage","kind":"Usage","axis":null,"offset":null}}"#);
            exit(2);
        }
    };

    match parse_shape_text(&text) {
        Ok(dim) => {
            let dims = dim.slice();
            println!(
                r#"{{"ok":true,"ndim":{},"dims":[{}]}}"#,
                dim.ndim(),
                json_escape_digits_only(dims)
            );
        }
        Err(err) => {
            let axis = match err.axis() {
                Some(axis) => axis.to_string(),
                None => String::from("null"),
            };
            let offset = match err.offset() {
                Some(offset) => offset.to_string(),
                None => String::from("null"),
            };
            // `code` and the Debug kind are static ASCII identifiers, so the
            // JSON needs no escaping.
            println!(
                r#"{{"ok":false,"code":"{}","kind":"{:?}","axis":{},"offset":{}}}"#,
                err.code(),
                err.kind(),
                axis,
                offset,
            );
            // Structured parse outcomes are not process failures.
            exit(0);
        }
    }
}
