// Copyright 2026 bluss and ndarray developers.
//
// Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
// http://www.apache.org/licenses/LICENSE-2.0> or the MIT license
// <LICENSE-MIT or http://opensource.org/licenses/MIT>, at your
// option. This file may not be copied, modified, or distributed
// except according to those terms.

//! Transactional, chunked writes for [`ArrayBase`].
//!
//! A *chunked write* applies an ordered sequence of [`Chunk`]s, each carrying
//! an ordered list of `(position, value)` assignments. Chunks may cover
//! contiguous runs or strided/non-contiguous positions, the same position may
//! occur more than once (within one chunk or across chunks), and empty chunks
//! are allowed.
//!
//! The write is **transactional**:
//!
//! 1. Every chunk is validated *before* any element is touched — chunk
//!    alignment (equal numbers of positions and values) and every position's
//!    bounds are checked against the target's current shape and strides.
//! 2. Assignments are then applied in request order while an undo log records
//!    the previous value of every touched element.
//! 3. If validation fails, nothing was modified. If cancellation is requested
//!    at a chunk boundary, every assignment already applied is restored in
//!    reverse order. Duplicate positions and non-contiguous views are handled
//!    correctly because restoration follows the recorded assignment history.
//!
//! Shape, strides and layout are never modified by a value-only write, so a
//! failed or cancelled call leaves the target exactly as it was before the
//! call. The [`ChunkedWriteRequest`] is an owned, reusable descriptor: after a
//! failed or cancelled attempt the same request can be issued again against
//! the restored array and is applied exactly once.
//!
//! Ordinary indexing writes (`array[index] = value`) and their existing panic
//! / `get_mut` error semantics are unaffected by this module.
//!
//! # Example
//!
//! ```
//! use ndarray::arr2;
//! use ndarray::chunked_write::{Chunk, ChunkedWriteRequest};
//!
//! let mut array = arr2(&[[0_i64, 0], [0, 0]]);
//! let request = ChunkedWriteRequest::<i64, (usize, usize)>::new()
//!     .with_chunk(Chunk::pairs([((0, 0), 1), ((0, 1), 2)]))
//!     .with_chunk(Chunk::pairs([((1, 0), 3), ((1, 1), 4)]));
//!
//! let report = array.write_chunked_transactional(&request).unwrap();
//! assert_eq!(report.assignments, 4);
//! assert_eq!(array, arr2(&[[1, 2], [3, 4]]));
//! ```

use alloc::fmt;
use alloc::vec::Vec;

use crate::{ArrayBase, DataMut, Dimension, NdIndex};

/// An error that can be returned by a transactional chunked write.
///
/// The error is reported with the zero-based chunk index (and, for
/// out-of-bounds positions, the zero-based assignment index inside that
/// chunk), so callers can locate the offending part of the request without
/// relying on localized or formatted message text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChunkWriteError<P>
{
    /// A chunk was assembled from parallel position and value sequences whose
    /// lengths do not match.
    ///
    /// This is a *format* error: the whole request is rejected during
    /// pre-flight validation and the target is not modified.
    LengthMismatch
    {
        /// Zero-based index of the malformed chunk in the request.
        chunk: usize,
        /// Number of positions supplied for the chunk.
        positions: usize,
        /// Number of values supplied for the chunk.
        values: usize,
    },
    /// A position in a chunk is outside the target array's shape (or cannot
    /// be addressed through its strides).
    OutOfBounds
    {
        /// Zero-based index of the chunk containing the invalid position.
        chunk: usize,
        /// Zero-based index of the assignment within the chunk.
        assignment: usize,
        /// The offending position, as supplied in the request.
        position: P,
    },
    /// The transaction was cancelled at a chunk boundary.
    ///
    /// All chunks applied before the cancellation point have been rolled back,
    /// so the target is back in its pre-call state.
    Cancelled
    {
        /// Number of chunks that had been applied (and were rolled back).
        after_chunks: usize,
        /// Number of individual assignments that were restored.
        rolled_back_assignments: usize,
    },
}

impl<P: fmt::Debug> fmt::Display for ChunkWriteError<P>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result
    {
        match self {
            ChunkWriteError::LengthMismatch {
                chunk,
                positions,
                values,
            } => write!(
                f,
                "chunk {chunk} is malformed: {positions} positions but {values} values"
            ),
            ChunkWriteError::OutOfBounds {
                chunk,
                assignment,
                position,
            } => write!(
                f,
                "position {position:?} at assignment {assignment} of chunk {chunk} is out of bounds"
            ),
            ChunkWriteError::Cancelled {
                after_chunks,
                rolled_back_assignments,
            } => write!(
                f,
                "chunked write cancelled after {after_chunks} chunks ({rolled_back_assignments} assignments rolled back)"
            ),
        }
    }
}

#[cfg(feature = "std")]
impl<P: fmt::Debug> std::error::Error for ChunkWriteError<P> {}

/// A cancellation signal checked at every chunk boundary.
///
/// The engine calls [`CancelHook::should_cancel`] before processing each
/// chunk, with `completed_chunks` equal to the number of chunks already fully
/// applied (zero before the first chunk). Returning `true` rolls back every
/// applied assignment and makes the write return
/// [`ChunkWriteError::Cancelled`].
///
/// The trait is implemented for [`NoCancel`], [`CancelAfterChunks`] and
/// [`CancelToken`], and for any `FnMut(usize) -> bool` closure (the argument
/// is the number of completed chunks).
pub trait CancelHook
{
    /// Return `true` to abort and roll back the transaction at this boundary.
    fn should_cancel(&mut self, completed_chunks: usize) -> bool;
}

/// A cancellation hook that never cancels.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NoCancel;

impl CancelHook for NoCancel
{
    #[inline]
    fn should_cancel(&mut self, _completed_chunks: usize) -> bool
    {
        false
    }
}

impl<F> CancelHook for F
where F: FnMut(usize) -> bool
{
    #[inline]
    fn should_cancel(&mut self, completed_chunks: usize) -> bool
    {
        self(completed_chunks)
    }
}

/// Cancel a chunked write once `n` chunks have been applied.
///
/// For example, `CancelAfterChunks::new(2)` cancels at the boundary after the
/// second chunk: the first two chunks are applied and then fully rolled back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CancelAfterChunks(usize);

impl CancelAfterChunks
{
    /// Create a hook that cancels after `n` completed chunks.
    ///
    /// `n` should be at least `1`; a value larger than the number of chunks
    /// in the request never cancels.
    #[inline]
    pub fn new(n: usize) -> Self
    {
        CancelAfterChunks(n)
    }

    /// The number of completed chunks at which cancellation is requested.
    #[inline]
    pub fn limit(self) -> usize
    {
        self.0
    }
}

impl CancelHook for CancelAfterChunks
{
    #[inline]
    fn should_cancel(&mut self, completed_chunks: usize) -> bool
    {
        completed_chunks >= self.0
    }
}

/// A shareable, externally triggerable cancellation token.
///
/// Clone the token into the code that drives the write and call
/// [`CancelToken::cancel`] (for example from another thread or an I/O
/// callback). The write observes the flag at the next chunk boundary and
/// rolls back. The token is a lightweight handle around an atomic boolean.
#[cfg(feature = "std")]
#[derive(Debug, Clone, Default)]
pub struct CancelToken
{
    cancelled: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

#[cfg(feature = "std")]
impl CancelToken
{
    /// Create a token in the non-cancelled state.
    pub fn new() -> Self
    {
        Self::default()
    }

    /// Request cancellation at the next chunk boundary.
    pub fn cancel(&self)
    {
        self.cancelled
            .store(true, std::sync::atomic::Ordering::SeqCst);
    }

    /// Clear a previous cancellation request, allowing the token to be reused.
    pub fn reset(&self)
    {
        self.cancelled
            .store(false, std::sync::atomic::Ordering::SeqCst);
    }

    /// Whether cancellation has been requested.
    pub fn is_cancelled(&self) -> bool
    {
        self.cancelled.load(std::sync::atomic::Ordering::SeqCst)
    }
}

#[cfg(feature = "std")]
impl CancelHook for CancelToken
{
    #[inline]
    fn should_cancel(&mut self, _completed_chunks: usize) -> bool
    {
        self.is_cancelled()
    }
}

/// One ordered chunk of a [`ChunkedWriteRequest`].
///
/// A chunk is a sequence of assignments pairing a position `P` (an index type
/// accepted by the target, such as `(usize, usize)` or `[usize; 2]`) with a
/// value `A`. Assignments inside a chunk are applied in order; if a position
/// repeats, the last assignment wins in the final committed state.
///
/// Use [`Chunk::pairs`] for the usual aligned construction, [`Chunk::empty`]
/// for a no-op chunk, or [`Chunk::from_position_values`] when positions and
/// values are assembled as separate sequences. In the last case the lengths
/// are checked by the transaction before any write.
#[derive(Debug, Clone)]
pub struct Chunk<A, P>
{
    positions: Vec<P>,
    values: Vec<A>,
}

impl<A, P> Default for Chunk<A, P>
{
    fn default() -> Self
    {
        Self::empty()
    }
}

impl<A, P> Chunk<A, P>
{
    /// Create an empty chunk (zero assignments).
    ///
    /// Empty chunks are valid, consume a chunk boundary for cancellation
    /// accounting, and never modify the target.
    pub fn empty() -> Self
    {
        Chunk {
            positions: Vec::new(),
            values: Vec::new(),
        }
    }

    /// Create a chunk from an iterator of `(position, value)` pairs.
    ///
    /// The resulting position and value sequences are always aligned.
    pub fn pairs<I>(assignments: I) -> Self
    where I: IntoIterator<Item = (P, A)>
    {
        let mut positions = Vec::new();
        let mut values = Vec::new();
        for (position, value) in assignments {
            positions.push(position);
            values.push(value);
        }
        Chunk { positions, values }
    }

    /// Create a chunk from parallel position and value sequences.
    ///
    /// No length check is performed here: the transaction validates alignment
    /// during pre-flight and rejects the whole request (without touching the
    /// target) if the lengths differ.
    pub fn from_position_values(positions: Vec<P>, values: Vec<A>) -> Self
    {
        Chunk { positions, values }
    }

    /// The positions assigned by this chunk, in application order.
    pub fn positions(&self) -> &[P]
    {
        &self.positions
    }

    /// The values assigned by this chunk, aligned with [`Chunk::positions`].
    pub fn values(&self) -> &[A]
    {
        &self.values
    }

    /// Number of positions recorded for this chunk.
    ///
    /// For a well-formed chunk this equals the number of assignments. For a
    /// chunk built with [`Chunk::from_position_values`] from mismatched
    /// sequences, compare this with [`Chunk::values`] length; the transaction
    /// reports the mismatch before writing.
    pub fn len(&self) -> usize
    {
        self.positions.len()
    }

    /// Whether the chunk carries no positions.
    pub fn is_empty(&self) -> bool
    {
        self.positions.is_empty()
    }

    /// Iterate over `(position, value)` assignments in application order.
    ///
    /// For a malformed chunk the iterator stops at the shorter sequence; the
    /// transaction's pre-flight length check reports the mismatch first.
    pub fn iter(&self) -> impl Iterator<Item = (&P, &A)>
    {
        self.positions.iter().zip(self.values.iter())
    }
}

/// A reusable, ordered request consisting of [`Chunk`]s.
///
/// The request is an owned descriptor: it does not borrow the target array and
/// is not consumed by a write. After a failed or cancelled attempt the same
/// request can be passed to a new transaction against the restored target.
#[derive(Debug, Clone, Default)]
pub struct ChunkedWriteRequest<A, P>
{
    chunks: Vec<Chunk<A, P>>,
}

impl<A, P> ChunkedWriteRequest<A, P>
{
    /// Create an empty request (no chunks).
    pub fn new() -> Self
    {
        ChunkedWriteRequest { chunks: Vec::new() }
    }

    /// Append a chunk to the request (mutating builder).
    pub fn push(&mut self, chunk: Chunk<A, P>)
    {
        self.chunks.push(chunk);
    }

    /// Append a chunk and return the request (consuming builder).
    pub fn with_chunk(mut self, chunk: Chunk<A, P>) -> Self
    {
        self.chunks.push(chunk);
        self
    }

    /// The chunks of the request in application order.
    pub fn chunks(&self) -> &[Chunk<A, P>]
    {
        &self.chunks
    }

    /// Number of chunks in the request, including empty chunks.
    pub fn chunk_count(&self) -> usize
    {
        self.chunks.len()
    }

    /// Total number of recorded positions across all chunks.
    pub fn assignment_count(&self) -> usize
    {
        self.chunks.iter().map(Chunk::len).sum()
    }

    /// Whether the request contains no chunks.
    pub fn is_empty(&self) -> bool
    {
        self.chunks.is_empty()
    }
}

/// Summary of a successfully committed chunked write.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WriteReport
{
    /// Number of chunks in the request (including empty chunks).
    pub chunks: usize,
    /// Number of assignments applied.
    pub assignments: usize,
}

/// One undo record: the value that occupied `position` before an assignment.
struct UndoEntry<P, A>
{
    position: P,
    previous: A,
}

/// Validate the entire request against the target without modifying it.
fn validate_request<A, D, S, P>(
    target: &ArrayBase<S, D>, request: &ChunkedWriteRequest<A, P>,
) -> Result<(), ChunkWriteError<P>>
where
    S: DataMut<Elem = A>,
    D: Dimension,
    P: NdIndex<D> + Clone + fmt::Debug,
{
    for (chunk_index, chunk) in request.chunks().iter().enumerate() {
        if chunk.positions().len() != chunk.values().len() {
            return Err(ChunkWriteError::LengthMismatch {
                chunk: chunk_index,
                positions: chunk.positions().len(),
                values: chunk.values().len(),
            });
        }
        for (assignment_index, position) in chunk.positions().iter().enumerate() {
            // `get_ptr` runs the same checked index resolution as mutable
            // indexing, including the target's strides and zero-length axes.
            if target.get_ptr(position.clone()).is_none() {
                return Err(ChunkWriteError::OutOfBounds {
                    chunk: chunk_index,
                    assignment: assignment_index,
                    position: position.clone(),
                });
            }
        }
    }
    Ok(())
}

/// Restore every applied assignment in reverse application order.
fn rollback<A, D, S, P>(target: &mut ArrayBase<S, D>, undo: &mut Vec<UndoEntry<P, A>>)
where
    S: DataMut<Elem = A>,
    A: Clone,
    D: Dimension,
    P: NdIndex<D> + Clone,
{
    for entry in undo.drain(..).rev() {
        // Geometry and the data buffer are never changed by a value-only
        // transaction, so every recorded position still resolves.
        if let Some(cell) = target.get_mut(entry.position) {
            *cell = entry.previous;
        }
    }
}

/// Execute a transactional chunked write without cancellation.
///
/// The whole request is validated first. On any validation error the target
/// is untouched. The call either commits every assignment or returns an error
/// after rolling back every assignment applied during the attempt.
///
/// See [`ChunkWriteError`] for the possible failures.
pub fn write_chunked_transactional<A, D, S, P>(
    target: &mut ArrayBase<S, D>, request: &ChunkedWriteRequest<A, P>,
) -> Result<WriteReport, ChunkWriteError<P>>
where
    S: DataMut<Elem = A>,
    A: Clone,
    D: Dimension,
    P: NdIndex<D> + Clone + fmt::Debug,
{
    write_chunked_transactional_cancellable(target, request, NoCancel)
}

/// Execute a transactional chunked write with a cancellation hook.
///
/// `hook.should_cancel(completed_chunks)` is checked before each chunk. When
/// it returns `true`, the assignments from the already applied chunks are
/// rolled back and [`ChunkWriteError::Cancelled`] is returned. Validation
/// still happens before any mutation, so an out-of-bounds or malformed later
/// chunk never leaves a prefix behind.
pub fn write_chunked_transactional_cancellable<A, D, S, P, H>(
    target: &mut ArrayBase<S, D>, request: &ChunkedWriteRequest<A, P>, mut hook: H,
) -> Result<WriteReport, ChunkWriteError<P>>
where
    S: DataMut<Elem = A>,
    A: Clone,
    D: Dimension,
    P: NdIndex<D> + Clone + fmt::Debug,
    H: CancelHook,
{
    // Phase 1: full pre-flight validation. No element has been touched.
    validate_request(target, request)?;

    // Phase 2: apply in order, recording undo information.
    let mut undo: Vec<UndoEntry<P, A>> = Vec::new();
    let mut applied_assignments = 0usize;

    // At the top of iteration `chunk_index` chunks have already been applied,
    // so it is exactly the completed-chunk count presented to the hook.
    for (chunk_index, chunk) in request.chunks().iter().enumerate() {
        if hook.should_cancel(chunk_index) {
            let rolled_back = applied_assignments;
            rollback(target, &mut undo);
            return Err(ChunkWriteError::Cancelled {
                after_chunks: chunk_index,
                rolled_back_assignments: rolled_back,
            });
        }

        for (position, value) in chunk.iter() {
            let cell = target
                .get_mut(position.clone())
                .expect("every position passed pre-flight validation");
            undo.push(UndoEntry {
                position: position.clone(),
                previous: cell.clone(),
            });
            *cell = value.clone();
            applied_assignments += 1;
        }
    }

    // Committed: the undo log is discarded with the transaction.
    debug_assert!(undo.len() == applied_assignments);

    Ok(WriteReport {
        chunks: request.chunk_count(),
        assignments: applied_assignments,
    })
}

/// Transactional chunked-write methods available on every [`ArrayBase`],
/// including owned arrays and mutable views (contiguous or strided).
impl<A, D, S> ArrayBase<S, D>
where
    S: DataMut<Elem = A>,
    A: Clone,
    D: Dimension,
{
    /// Apply a transactional chunked write to this array.
    ///
    /// This is the method form of [`write_chunked_transactional`]; see that
    /// function for the full semantics and error cases.
    pub fn write_chunked_transactional<P>(
        &mut self, request: &ChunkedWriteRequest<A, P>,
    ) -> Result<WriteReport, ChunkWriteError<P>>
    where P: NdIndex<D> + Clone + fmt::Debug
    {
        write_chunked_transactional(self, request)
    }

    /// Apply a cancellable transactional chunked write to this array.
    ///
    /// This is the method form of
    /// [`write_chunked_transactional_cancellable`].
    pub fn write_chunked_transactional_cancellable<P, H>(
        &mut self, request: &ChunkedWriteRequest<A, P>, hook: H,
    ) -> Result<WriteReport, ChunkWriteError<P>>
    where
        P: NdIndex<D> + Clone + fmt::Debug,
        H: CancelHook,
    {
        write_chunked_transactional_cancellable(self, request, hook)
    }
}

#[cfg(test)]
mod tests
{
    use super::*;
    use crate::arr2;

    #[test]
    fn closure_cancel_hook_counts_boundaries()
    {
        let mut a = arr2(&[[0_i32, 0], [0, 0]]);
        let request = ChunkedWriteRequest::<i32, (usize, usize)>::new()
            .with_chunk(Chunk::pairs([((0, 0), 1)]))
            .with_chunk(Chunk::pairs([((0, 1), 2)]))
            .with_chunk(Chunk::pairs([((1, 0), 3)]));
        let mut seen = Vec::new();
        let result = a.write_chunked_transactional_cancellable(&request, |n| {
            seen.push(n);
            n == 2
        });
        assert!(matches!(
            result,
            Err(ChunkWriteError::Cancelled {
                after_chunks: 2,
                rolled_back_assignments: 2,
            })
        ));
        assert_eq!(seen, vec![0, 1, 2]);
        assert_eq!(a, arr2(&[[0, 0], [0, 0]]));
    }

    #[cfg(feature = "std")]
    #[test]
    fn token_cancel_rolls_back_and_can_reset()
    {
        let mut a = arr2(&[[0_i32, 0], [0, 0]]);
        let request = ChunkedWriteRequest::<i32, (usize, usize)>::new()
            .with_chunk(Chunk::pairs([((0, 0), 1), ((0, 1), 2)]))
            .with_chunk(Chunk::pairs([((1, 0), 3), ((1, 1), 4)]));
        let token = CancelToken::new();
        token.cancel();
        let err = a
            .write_chunked_transactional_cancellable(&request, token.clone())
            .unwrap_err();
        assert!(matches!(
            err,
            ChunkWriteError::Cancelled {
                after_chunks: 0,
                ..
            }
        ));
        assert_eq!(a, arr2(&[[0, 0], [0, 0]]));

        token.reset();
        let report = a
            .write_chunked_transactional_cancellable(&request, token)
            .unwrap();
        assert_eq!(report.assignments, 4);
        assert_eq!(a, arr2(&[[1, 2], [3, 4]]));
    }

    #[test]
    fn preflight_rejects_malformed_later_chunk_without_touching()
    {
        let mut a = arr2(&[[0_i32, 0], [0, 0]]);
        let before = a.clone();
        let request = ChunkedWriteRequest::<i32, (usize, usize)>::new()
            .with_chunk(Chunk::pairs([((0, 0), 1)]))
            .with_chunk(Chunk::from_position_values(vec![(0, 1), (1, 0)], vec![2]));
        let err = a.write_chunked_transactional(&request).unwrap_err();
        assert_eq!(
            err,
            ChunkWriteError::LengthMismatch {
                chunk: 1,
                positions: 2,
                values: 1,
            }
        );
        assert_eq!(a, before);
    }
}
