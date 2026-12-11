// Copyright 2014-2024 bluss and ndarray developers.
//
// Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
// http://www.apache.org/licenses/LICENSE-2.0> or the MIT license
// <LICENSE-MIT or http://opensource.org/licenses/MIT>, at your
// option. This file may not be copied, modified, or distributed
// except according to those terms.

//! Transactional batch versions of the triangular masks
//! [`.triu()`](crate::ArrayRef::triu) and [`.tril()`](crate::ArrayRef::tril).
//!
//! A *batch* processes several array views in one call. The batch is
//! *transactional*: every result is computed into a private staging area
//! first, and the whole result vector is handed back only after every job has
//! finished successfully. If a job is rejected up front (for example because
//! its array has fewer than two axes) or the batch is cancelled, nothing is
//! produced — the caller never observes a partially computed prefix.
//!
//! Because each staged result is produced by the single-view
//! [`.triu()`](crate::ArrayRef::triu) / [`.tril()`](crate::ArrayRef::tril),
//! a successful batch is, element by element, identical to running the
//! single-view routine on every input; the memory layout (C-order, F-order,
//! transposed or inserted-axis views) never changes the values.

use alloc::vec::Vec;

use crate::{Array, ArrayView, ArrayViewD, Dimension};

/// Which triangular part of an array to keep.
///
/// `Upper(k)` keeps the *k*-th diagonal and everything above it, matching
/// [`.triu()`](crate::ArrayRef::triu); `Lower(k)` keeps the *k*-th diagonal
/// and everything below it, matching [`.tril()`](crate::ArrayRef::tril).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TriKind
{
    /// Keep the upper triangle (see [`.triu()`](crate::ArrayRef::triu)).
    Upper(isize),
    /// Keep the lower triangle (see [`.tril()`](crate::ArrayRef::tril)).
    Lower(isize),
}

impl TriKind
{
    /// Apply this triangular mask to a single view, delegating to the
    /// single-view implementation so that batch and per-view results share
    /// exactly one code path.
    fn apply<A>(self, view: &ArrayViewD<'_, A>) -> Array<A, crate::IxDyn>
    where A: Clone + num_traits::Zero
    {
        match self {
            TriKind::Upper(k) => view.triu(k),
            TriKind::Lower(k) => view.tril(k),
        }
    }
}

/// One job of a triangular-mask batch: a view to process and which triangle
/// to keep.
///
/// The view is stored with dynamic dimensionality so that a single batch can
/// mix 2-D, 3-D and higher-dimensional inputs (each must still have at least
/// two axes).
#[derive(Clone, Debug)]
pub struct TriJob<'a, A>
{
    view: ArrayViewD<'a, A>,
    kind: TriKind,
}

impl<'a, A> TriJob<'a, A>
{
    /// Create a job that keeps the upper triangle (offset `k`) of `view`.
    ///
    /// The view may have any dimensionality of at least two; it is stored as
    /// a dynamic-dimension view so heterogeneous jobs can share one batch.
    pub fn upper<D>(view: ArrayView<'a, A, D>, k: isize) -> Self
    where D: Dimension
    {
        TriJob {
            view: view.into_dyn(),
            kind: TriKind::Upper(k),
        }
    }

    /// Create a job that keeps the lower triangle (offset `k`) of `view`.
    pub fn lower<D>(view: ArrayView<'a, A, D>, k: isize) -> Self
    where D: Dimension
    {
        TriJob {
            view: view.into_dyn(),
            kind: TriKind::Lower(k),
        }
    }

    /// The view this job operates on.
    pub fn view(&self) -> &ArrayViewD<'a, A>
    {
        &self.view
    }

    /// Which triangle this job keeps.
    pub fn kind(&self) -> TriKind
    {
        self.kind
    }
}

/// Why a triangular-mask batch did not commit.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TriBatchErrorKind
{
    /// A job referenced an array with fewer than two axes; triangular masks
    /// are only defined for the final two axes.
    RankTooSmall,
    /// The batch was cancelled through its [`CancelToken`] before every job
    /// had been staged.
    Cancelled,
}

/// Error returned when a [`tri_batch`] call cannot commit.
///
/// The error carries the index of the offending job (for
/// [`TriBatchErrorKind::Cancelled`], the job about to run when cancellation
/// was observed) so callers can retry a corrected batch.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TriBatchError
{
    index: usize,
    kind: TriBatchErrorKind,
}

impl TriBatchError
{
    /// Zero-based position of the job that rejected the batch.
    pub fn index(&self) -> usize
    {
        self.index
    }

    /// What went wrong.
    pub fn kind(&self) -> TriBatchErrorKind
    {
        self.kind
    }
}

impl core::fmt::Display for TriBatchError
{
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result
    {
        match self.kind {
            TriBatchErrorKind::RankTooSmall => write!(
                f,
                "triangular batch job {} has fewer than two axes; triu/tril require at least a \
                 matrix",
                self.index
            ),
            TriBatchErrorKind::Cancelled => {
                write!(f, "triangular batch cancelled before job {} was staged", self.index)
            }
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for TriBatchError {}

/// A cooperative cancellation flag checked between batch jobs.
///
/// The token is a plain shared object that the caller flips via [`cancel()`]
/// (typically from another thread or, for single-threaded tests, directly
/// between job boundaries). [`tri_batch`] polls [`is_cancelled()`] before
/// staging every job, so a cancellation can never leave behind a visible
/// partial result: staged outputs stay private to the call and are dropped on
/// error.
///
/// [`cancel()`]: CancelToken::cancel
/// [`is_cancelled()`]: CancelToken::is_cancelled
#[derive(Clone, Debug, Default)]
pub struct CancelToken
{
    cancelled: core::cell::Cell<bool>,
}

impl CancelToken
{
    /// Create a token that has not been cancelled.
    pub fn new() -> Self
    {
        CancelToken {
            cancelled: core::cell::Cell::new(false),
        }
    }

    /// Request cancellation of any batch borrowing this token.
    pub fn cancel(&self)
    {
        self.cancelled.set(true);
    }

    /// Whether cancellation has been requested.
    pub fn is_cancelled(&self) -> bool
    {
        self.cancelled.get()
    }
}

/// Run a *transactional* batch of triangular masks.
///
/// Every job is validated before any computation starts: if any job's view
/// has fewer than two axes, the call fails with
/// [`TriBatchErrorKind::RankTooSmall`] without touching the other inputs. The
/// token is then checked before each job is staged. On cancellation the call
/// fails with [`TriBatchErrorKind::Cancelled`] and all staged results are
/// discarded. Only when every job has been staged successfully is the full
/// result vector returned, in the same order as `jobs`.
///
/// Each staged element is produced by [`.triu()`](crate::ArrayRef::triu) /
/// [`.tril()`](crate::ArrayRef::tril), so the batch output is element-wise
/// equal to applying the single-view routine to every input, regardless of
/// layout (C-order, F-order, transposed or with inserted axes).
///
/// An empty job slice succeeds and returns an empty vector — no state is
/// published. Retrying after a failed call simply reruns the whole batch:
/// because nothing was published by the failed attempt, a retry can neither
/// duplicate nor omit a result.
///
/// # Example
///
/// ```
/// use ndarray::{array, tri_batch, upper_job, CancelToken};
///
/// let a = array![[1, 2], [3, 4]];
/// let b = array![[5, 6], [7, 8]];
/// let token = CancelToken::new();
///
/// let out = tri_batch(
///     [upper_job(a.view(), 0), upper_job(b.view(), 0)],
///     &token,
/// )
/// .unwrap();
/// assert_eq!(out[0], a.triu(0).into_dyn());
/// assert_eq!(out[1], b.triu(0).into_dyn());
/// ```
///
/// A rank violation rejects the whole batch before any result is produced:
///
/// ```
/// use ndarray::{array, tri_batch, upper_job, CancelToken, TriBatchErrorKind};
///
/// let matrix = array![[1, 2], [3, 4]];
/// let flat = array![1, 2, 3];
/// let token = CancelToken::new();
///
/// let err = tri_batch(
///     [upper_job(matrix.view(), 0), upper_job(flat.view(), 0)],
///     &token,
/// )
/// .unwrap_err();
/// assert_eq!(err.kind(), TriBatchErrorKind::RankTooSmall);
/// assert_eq!(err.index(), 1);
/// ```
pub fn tri_batch<'a, A, J>(jobs: J, token: &CancelToken) -> Result<Vec<Array<A, crate::IxDyn>>, TriBatchError>
where
    A: Clone + num_traits::Zero + 'a,
    J: IntoIterator<Item = TriJob<'a, A>>,
{
    tri_batch_with(jobs, || token.is_cancelled())
}

/// Core transactional driver with an arbitrary cancellation predicate.
///
/// `is_cancelled` is polled once per job boundary in phase 2. Splitting the
/// predicate out keeps [`tri_batch`]'s public surface on [`CancelToken`] while
/// letting the driver be tested deterministically (for example, cancelling
/// exactly at the boundary before the last job).
pub(crate) fn tri_batch_with<'a, A, J, F>(
    jobs: J, mut is_cancelled: F,
) -> Result<Vec<Array<A, crate::IxDyn>>, TriBatchError>
where
    A: Clone + num_traits::Zero + 'a,
    J: IntoIterator<Item = TriJob<'a, A>>,
    F: FnMut() -> bool,
{
    // Phase 1: validate every job before any output is allocated. The jobs
    // are retained in a vector so phase 2 replays exactly the same sequence
    // without relying on the iterator being reusable; the `collect` short-
    // circuits on the first rank violation, so no later job (and no
    // computation) is reached once validation fails.
    let jobs: Vec<TriJob<'a, A>> = jobs
        .into_iter()
        .enumerate()
        .map(|(index, job)| {
            if job.view.ndim() < 2 {
                return Err(TriBatchError {
                    index,
                    kind: TriBatchErrorKind::RankTooSmall,
                });
            }
            Ok(job)
        })
        .collect::<Result<Vec<_>, _>>()?;

    // Phase 2: stage every result into a private vector. The predicate is
    // polled at each job boundary, and any failure drops `staged` (and thus
    // every prefix already computed) without returning it.
    let mut staged = Vec::with_capacity(jobs.len());
    for (index, job) in jobs.iter().enumerate() {
        if is_cancelled() {
            return Err(TriBatchError {
                index,
                kind: TriBatchErrorKind::Cancelled,
            });
        }
        staged.push(job.kind.apply(&job.view));
    }

    // Phase 3: commit — the only point at which results become observable.
    Ok(staged)
}

/// Convenience wrapper: build a [`TriJob`] for an upper-triangular mask.
pub fn upper_job<'a, A, D>(view: ArrayView<'a, A, D>, k: isize) -> TriJob<'a, A>
where D: Dimension
{
    TriJob::upper(view, k)
}

/// Convenience wrapper: build a [`TriJob`] for a lower-triangular mask.
pub fn lower_job<'a, A, D>(view: ArrayView<'a, A, D>, k: isize) -> TriJob<'a, A>
where D: Dimension
{
    TriJob::lower(view, k)
}

#[cfg(test)]
mod tests
{
    use alloc::vec;
    use alloc::vec::Vec;

    use crate::{array, Array, Array2, Array3, Axis, IxDyn, ShapeBuilder};

    use super::{lower_job, tri_batch, tri_batch_with, upper_job, CancelToken, TriBatchErrorKind};

    /// The legal part of the fixed sample: 2-D F-order, 3-D F-order
    /// transposed with an inserted axis, a C-order control, and an empty
    /// axis. The illegal-rank input is constructed separately in the failure
    /// tests so it can be placed at any position. Every legal sample must
    /// match the single-view result element by element.
    fn sample_views() -> Vec<Array<f64, IxDyn>>
    {
        // 2-D F-order matrix.
        let f2 = Array2::from_shape_vec((3, 3).f(), vec![1.0, 4.0, 7.0, 2.0, 5.0, 8.0, 3.0, 6.0, 9.0])
            .unwrap()
            .into_dyn();

        // 3-D F-order, transposed and with an inserted axis (the #1615
        // regression shape: F-and-not-C both before and after the last-two-axes
        // swap).
        let base: Array2<f64> = Array2::from_shape_fn((3, 4), |(i, j)| (i * 4 + j) as f64);
        let f3 = base
            .view()
            .reversed_axes()
            .insert_axis(Axis(2))
            .to_owned()
            .into_dyn();

        // Plain C-order control.
        let c2 = array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]].into_dyn();

        // An empty axis: a (0, 3) matrix has no rows to mask but is still a
        // legal rank-2 input.
        let empty = Array2::<f64>::zeros((0, 3)).into_dyn();

        vec![f2, f3, c2, empty]
    }

    #[test]
    fn batch_matches_single_view_elementwise()
    {
        let views = sample_views();
        for k in [-2isize, -1, 0, 1, 2] {
            let jobs = [
                upper_job(views[0].view(), k),
                lower_job(views[1].view(), k),
                upper_job(views[2].view(), k),
                lower_job(views[3].view(), k),
            ];
            let token = CancelToken::new();
            let batch = tri_batch(jobs, &token).unwrap();

            assert_eq!(batch[0], views[0].triu(k).into_dyn());
            assert_eq!(batch[1], views[1].tril(k).into_dyn());
            assert_eq!(batch[2], views[2].triu(k).into_dyn());
            assert_eq!(batch[3], views[3].tril(k).into_dyn());

            // Output shapes, including the empty axis, are preserved.
            for (out, input) in batch.iter().zip(views.iter()) {
                assert_eq!(out.raw_dim(), input.raw_dim());
            }
        }
    }

    #[test]
    fn layout_does_not_change_values()
    {
        // Same logical matrix in C and F order; batch outputs must agree as
        // values even though their layouts differ.
        let c = array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]];
        let f = Array2::from_shape_vec((3, 3).f(), vec![1.0, 4.0, 7.0, 2.0, 5.0, 8.0, 3.0, 6.0, 9.0]).unwrap();

        let token = CancelToken::new();
        let out = tri_batch([upper_job(c.view(), 0), upper_job(f.view(), 0)], &token).unwrap();
        assert_eq!(out[0], out[1]);
        assert_eq!(out[1], c.triu(0).into_dyn());

        let out = tri_batch([lower_job(c.view(), -1), lower_job(f.view(), -1)], &token).unwrap();
        assert_eq!(out[0], out[1]);
        assert_eq!(out[0], c.tril(-1).into_dyn());
    }

    #[test]
    fn empty_batch_publishes_nothing()
    {
        let token = CancelToken::new();
        let out: Vec<Array<f64, IxDyn>> = tri_batch(core::iter::empty(), &token).unwrap();
        assert!(out.is_empty());
    }

    #[test]
    fn empty_axis_behaves_like_single_view()
    {
        let empty = Array2::<f64>::zeros((0, 3));
        let token = CancelToken::new();
        let out = tri_batch([upper_job(empty.view(), 0), lower_job(empty.view(), 1)], &token).unwrap();
        assert_eq!(out[0], empty.triu(0).into_dyn());
        assert_eq!(out[1], empty.tril(1).into_dyn());
        assert_eq!(out[0].len(), 0);
    }

    #[test]
    fn tail_rank_failure_rejects_whole_batch_and_publishes_no_prefix()
    {
        let views = sample_views();
        // Illegal-rank input (1-D) placed last.
        let bad = array![1.0, 2.0, 3.0].into_dyn();

        let jobs = [
            upper_job(views[0].view(), 0),
            lower_job(views[1].view(), 0),
            upper_job(views[2].view(), 0),
            lower_job(views[3].view(), 0),
            upper_job(bad.view(), 0),
        ];
        let token = CancelToken::new();
        let err = tri_batch(jobs, &token).expect_err("rank-1 tail must reject the batch");
        assert_eq!(err.kind(), TriBatchErrorKind::RankTooSmall);
        assert_eq!(err.index(), 4);

        // The legal prefix was never published: nothing observable exists
        // outside the failed call, whose staged vector was dropped.
        let legal = [
            upper_job(views[0].view(), 0),
            lower_job(views[1].view(), 0),
            upper_job(views[2].view(), 0),
            lower_job(views[3].view(), 0),
        ];
        let retry = tri_batch(legal, &token).unwrap();
        assert_eq!(retry.len(), 4);
        assert_eq!(retry[0], views[0].triu(0).into_dyn());
        assert_eq!(retry[3], views[3].tril(0).into_dyn());
    }

    #[test]
    fn cancellation_before_last_job_commits_no_prefix()
    {
        let views = sample_views();
        let jobs = [
            upper_job(views[0].view(), 0),
            lower_job(views[1].view(), 0),
            upper_job(views[2].view(), 0),
            lower_job(views[3].view(), 0),
        ];

        // Scenario A: a token cancelled before the run stops the batch at the
        // first job boundary. No job is staged, so nothing can be published.
        let token = CancelToken::new();
        token.cancel();
        let err = tri_batch(jobs.clone(), &token).expect_err("a pre-cancelled token must reject the batch");
        assert_eq!(err.kind(), TriBatchErrorKind::Cancelled);
        assert_eq!(err.index(), 0);

        // Scenario B: stay live for the first three boundary checks and cancel
        // at the fourth. The first three jobs are staged privately, the fourth
        // boundary observes cancellation, and the whole staged prefix is
        // dropped — the error names the last job and no partial result is
        // returned.
        let mut checks = 0u32;
        let err = tri_batch_with(jobs.clone(), || {
            let cancel = checks == 3;
            checks += 1;
            cancel
        })
        .expect_err("cancellation before the last job must reject the batch");
        assert_eq!(err.kind(), TriBatchErrorKind::Cancelled);
        assert_eq!(err.index(), 3);

        // Retry with a fresh token: the complete new batch is the only
        // observable generation.
        let token = CancelToken::new();
        let retry = tri_batch(jobs.clone(), &token).unwrap();
        assert_eq!(retry.len(), 4);
        for (i, view) in views.iter().enumerate() {
            let expected = if i % 2 == 0 { view.triu(0) } else { view.tril(0) };
            assert_eq!(retry[i], expected.into_dyn());
        }
    }

    #[test]
    fn retry_after_cancellation_duplicates_nor_omits()
    {
        let views = sample_views();
        let jobs = [
            upper_job(views[0].view(), 0),
            lower_job(views[1].view(), 0),
            upper_job(views[2].view(), 0),
            lower_job(views[3].view(), 0),
        ];

        // First attempt: cancelled immediately, before the first job runs.
        let cancelled = CancelToken::new();
        cancelled.cancel();
        let first = tri_batch(jobs.clone(), &cancelled);
        assert_eq!(first.unwrap_err().kind(), TriBatchErrorKind::Cancelled);

        // Second attempt with a clean token yields exactly one full batch.
        let clean = CancelToken::new();
        let second: Vec<_> = tri_batch(jobs.clone(), &clean).unwrap();
        assert_eq!(second.len(), 4);
        let again: Vec<_> = tri_batch(jobs, &clean).unwrap();
        assert_eq!(second, again);
    }

    #[test]
    fn single_view_behaviour_is_unchanged()
    {
        // Guard: the existing triu/tril surface and values remain as before.
        let x = array![[1, 2, 3], [4, 5, 6], [7, 8, 9]];
        assert_eq!(x.triu(0), array![[1, 2, 3], [0, 5, 6], [0, 0, 9]]);
        assert_eq!(x.tril(0), array![[1, 0, 0], [4, 5, 0], [7, 8, 9]]);

        let f = Array3::from_shape_vec((2, 2, 2).f(), vec![1, 3, 5, 7, 2, 4, 6, 8]).unwrap();
        let token = CancelToken::new();
        let out = tri_batch([upper_job(f.view(), 0)], &token).unwrap();
        assert_eq!(out[0], f.triu(0).into_dyn());
    }
}
