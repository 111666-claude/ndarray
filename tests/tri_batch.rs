// Copyright 2014-2024 bluss and ndarray developers.
//
// Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
// http://www.apache.org/licenses/LICENSE-2.0> or the MIT license
// <LICENSE-MIT or http://opensource.org/licenses/MIT>, at your
// option. This file may not be copied, modified, or distributed
// except according to those terms.

//! Integration tests for the transactional triangular-mask batch API.
//!
//! These exercise the public surface only and pin the two acceptance gates:
//! 1. functional parity with single-view triu/tril across layouts;
//! 2. transactional lifecycle — no prefix on cancellation or tail failure,
//!    no duplication or omission on retry.

use ndarray::{array, lower_job, tri_batch, upper_job, Axis, CancelToken, ShapeBuilder, TriBatchErrorKind};
use ndarray::{Array, Array2, IxDyn};

/// Fixed sample set required by the task: 2-D F-order, 3-D F-order
/// transposed with an inserted axis, C-order control, and an empty axis.
fn sample() -> [Array<f64, IxDyn>; 4]
{
    let f2 = Array2::from_shape_vec((3, 3).f(), vec![1.0, 4.0, 7.0, 2.0, 5.0, 8.0, 3.0, 6.0, 9.0])
        .unwrap()
        .into_dyn();

    // F-and-not-C both before and after the last-two-axes swap (#1615 shape).
    let base: Array2<f64> = Array2::from_shape_fn((3, 4), |(i, j)| (i * 4 + j) as f64);
    let f3 = base
        .view()
        .reversed_axes()
        .insert_axis(Axis(2))
        .to_owned()
        .into_dyn();

    let c2 = array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]].into_dyn();

    let empty = Array2::<f64>::zeros((0, 3)).into_dyn();

    [f2, f3, c2, empty]
}

#[test]
fn batch_is_elementwise_equal_to_single_views()
{
    let views = sample();
    for k in [-3isize, -1, 0, 1, 4] {
        let jobs = [
            upper_job(views[0].view(), k),
            lower_job(views[1].view(), k),
            upper_job(views[2].view(), k),
            lower_job(views[3].view(), k),
        ];
        let token = CancelToken::new();
        let out = tri_batch(jobs, &token).unwrap();

        assert_eq!(out[0], views[0].triu(k).into_dyn());
        assert_eq!(out[1], views[1].tril(k).into_dyn());
        assert_eq!(out[2], views[2].triu(k).into_dyn());
        assert_eq!(out[3], views[3].tril(k).into_dyn());

        for (got, input) in out.iter().zip(views.iter()) {
            assert_eq!(got.shape(), input.shape());
        }
    }
}

#[test]
fn c_and_f_layouts_produce_the_same_values()
{
    let c = array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]];
    let f = Array2::from_shape_vec((3, 3).f(), vec![1.0, 4.0, 7.0, 2.0, 5.0, 8.0, 3.0, 6.0, 9.0]).unwrap();

    let token = CancelToken::new();
    let out = tri_batch([upper_job(c.view(), 0), upper_job(f.view(), 0)], &token).unwrap();
    assert_eq!(out[0], out[1]);
    assert_eq!(out[0], c.triu(0).into_dyn());
}

#[test]
fn empty_batch_and_empty_axis_keep_existing_behaviour()
{
    let token = CancelToken::new();
    let none: Vec<Array<f64, IxDyn>> = tri_batch(core::iter::empty(), &token).unwrap();
    assert!(none.is_empty());

    let empty = Array2::<f64>::zeros((0, 3));
    let out = tri_batch([upper_job(empty.view(), 0), lower_job(empty.view(), 0)], &token).unwrap();
    assert_eq!(out[0], empty.triu(0).into_dyn());
    assert_eq!(out[1], empty.tril(0).into_dyn());
    assert_eq!(out[0].len(), 0);
}

#[test]
fn illegal_rank_in_tail_rejects_everything_and_retry_is_complete()
{
    let views = sample();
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

    // The failed call published nothing; a retry of the legal jobs yields the
    // full generation with neither duplicates nor omissions.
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

    // A rank violation anywhere (not just the tail) rejects before compute.
    let front = [upper_job(bad.view(), 0), lower_job(views[1].view(), 0)];
    let err = tri_batch(front, &token).expect_err("rank-1 head must reject the batch");
    assert_eq!(err.index(), 0);
    assert_eq!(err.kind(), TriBatchErrorKind::RankTooSmall);
}

#[test]
fn cancelled_batch_leaves_only_complete_generations()
{
    let views = sample();
    let jobs = [
        upper_job(views[0].view(), 0),
        lower_job(views[1].view(), 0),
        upper_job(views[2].view(), 0),
        lower_job(views[3].view(), 0),
    ];

    // A previously committed generation must stay intact while a later batch
    // is cancelled: the observer sees only complete generations.
    let token = CancelToken::new();
    let old: Vec<_> = tri_batch(jobs.clone(), &token).unwrap();
    assert_eq!(old.len(), 4);

    token.cancel();
    let err = tri_batch(jobs.clone(), &token).expect_err("cancelled batch must fail");
    assert_eq!(err.kind(), TriBatchErrorKind::Cancelled);

    // Retry with a fresh token: exactly one new complete generation, equal to
    // the old one element for element (same inputs, same masks).
    let fresh = CancelToken::new();
    let new = tri_batch(jobs, &fresh).unwrap();
    assert_eq!(new.len(), 4);
    assert_eq!(old, new);
}

#[test]
fn single_view_triu_tril_remain_unchanged()
{
    let x = array![[1, 2, 3], [4, 5, 6], [7, 8, 9]];
    assert_eq!(x.triu(0), array![[1, 2, 3], [0, 5, 6], [0, 0, 9]]);
    assert_eq!(x.tril(0), array![[1, 0, 0], [4, 5, 0], [7, 8, 9]]);
    assert_eq!(x.triu(isize::MIN), x);
    assert_eq!(x.tril(isize::MAX), x);
}
