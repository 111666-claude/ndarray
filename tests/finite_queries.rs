// Tests for the finiteness query family: `is_finite`, `is_all_finite`, and
// `is_any_finite`.
//
// The NaN and infinity predicates can only be evaluated separately, so an
// array mixing NaN, infinity, and finite values previously had no direct way
// to test whether it is finite as a whole. These tests pin the boolean truth
// table over fixed high-density two-dimensional views, including empty
// arrays and non-contiguous layouts (transposes and slices), and verify that
// queries are read-only: values, strides, and later reads are unchanged.
#![cfg(feature = "std")]

use ndarray::{array, s, Array2, ArrayView2};

/// All sample arrays are fixed high-density two-dimensional views. Each
/// sample carries its independently computed boolean table:
/// `(is_all_finite, is_any_finite, is_all_nan, is_any_nan,
///   is_all_infinite, is_any_infinite)`.
fn samples() -> Vec<(Array2<f64>, [bool; 6])>
{
    vec![
        // All finite.
        (
            Array2::from_shape_vec(
                (4, 4),
                vec![
                    0.0, 1.0, -1.0, 2.5, //
                    3.25, -4.5, 5.75, -6.125, //
                    7.0, 8.5, -9.25, 10.5, //
                    -11.0, 12.25, 13.75, -14.5,
                ],
            )
            .unwrap(),
            [true, true, false, false, false, false],
        ),
        // All NaN.
        (
            Array2::<f64>::from_elem((4, 4), f64::NAN),
            [false, false, true, true, false, false],
        ),
        // All infinite (both signs).
        (
            Array2::from_shape_vec(
                (4, 4),
                vec![
                    f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY,
                    f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY,
                    f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY,
                    f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY,
                ],
            )
            .unwrap(),
            [false, false, false, false, true, true],
        ),
        // Positive and negative infinity mixed (no NaN, no finite value).
        (
            Array2::from_shape_vec(
                (4, 4),
                vec![
                    f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::INFINITY,
                    f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY,
                    f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY,
                    f64::NEG_INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY,
                ],
            )
            .unwrap(),
            [false, false, false, false, true, true],
        ),
        // NaN mixed with finite values.
        (
            Array2::from_shape_vec(
                (4, 4),
                vec![
                    1.0, f64::NAN, 2.0, 3.0, //
                    f64::NAN, 4.0, 5.0, f64::NAN, //
                    6.0, 7.0, f64::NAN, 8.0, //
                    9.0, f64::NAN, 10.0, 11.0,
                ],
            )
            .unwrap(),
            [false, true, false, true, false, false],
        ),
        // NaN and both-signed infinity mixed with finite values.
        (
            Array2::from_shape_vec(
                (4, 4),
                vec![
                    1.0, f64::NAN, f64::INFINITY, 2.0,
                    f64::NEG_INFINITY, 3.0, f64::NAN, 4.0,
                    5.0, f64::INFINITY, 6.0, f64::NAN,
                    f64::NAN, 7.0, f64::NEG_INFINITY, 8.0,
                ],
            )
            .unwrap(),
            [false, true, false, true, false, true],
        ),
        // Empty two-dimensional array: universal predicate is vacuously true,
        // existential predicate is false.
        (
            Array2::<f64>::zeros((0, 3)),
            [true, false, true, false, true, false],
        ),
    ]
}

/// Independently recompute every predicate from the raw elements and compare
/// against the array methods and the fixed boolean table.
fn check_truth_table(a: &Array2<f64>, expected: [bool; 6])
{
    let mut exp_all_finite = true;
    let mut exp_any_finite = false;
    let mut exp_all_nan = true;
    let mut exp_any_nan = false;
    let mut exp_all_infinite = true;
    let mut exp_any_infinite = false;

    for &elt in a.iter() {
        let finite = elt.is_finite();
        let nan = elt.is_nan();
        let infinite = elt.is_infinite();

        exp_all_finite &= finite;
        exp_any_finite |= finite;
        exp_all_nan &= nan;
        exp_any_nan |= nan;
        exp_all_infinite &= infinite;
        exp_any_infinite |= infinite;
    }

    let independent = [exp_all_finite, exp_any_finite, exp_all_nan, exp_any_nan, exp_all_infinite, exp_any_infinite];
    assert_eq!(independent, expected, "independent table mismatch for {a:?}");

    let actual = [
        a.is_all_finite(),
        a.is_any_finite(),
        a.is_all_nan(),
        a.is_any_nan(),
        a.is_all_infinite(),
        a.is_any_infinite(),
    ];
    assert_eq!(actual, expected, "method table mismatch for {a:?}");

    // The element-wise mask must match a per-element independent check.
    let mask = a.is_finite();
    assert_eq!(mask.shape(), a.shape());
    for (i, &elt) in a.indexed_iter() {
        assert_eq!(mask[i], elt.is_finite());
    }
}

#[test]
fn finite_truth_table_on_dense_2d_views()
{
    for (a, table) in samples() {
        check_truth_table(&a, table);
    }
}

#[test]
fn finite_truth_table_on_transposed_and_sliced_views()
{
    for (a, table) in samples() {
        // Transposed view: non-contiguous, axes and strides swapped.
        // Transposing does not change the set of elements, so the table is
        // unchanged (including the vacuous behavior of empty arrays).
        let transposed = a.t();
        check_view_truth_table(&transposed, table);

        // Sliced view: non-contiguous in at least one axis, drops a border.
        let nr = a.nrows();
        let nc = a.ncols();
        let sliced = if nr == 0 || nc == 0 {
            a.view()
        } else {
            a.slice(s![1.., ..(nc - 1)])
        };
        let sliced_table = if sliced.is_empty() {
            [true, false, true, false, true, false]
        } else {
            table
        };
        check_view_truth_table(&sliced, sliced_table);

        // Transpose of a slice: both transformations stacked.
        let sliced_t = sliced.t();
        check_view_truth_table(&sliced_t, sliced_table);
    }
}

fn check_view_truth_table(view: &ArrayView2<'_, f64>, expected: [bool; 6])
{
    let actual = [
        view.is_all_finite(),
        view.is_any_finite(),
        view.is_all_nan(),
        view.is_any_nan(),
        view.is_all_infinite(),
        view.is_any_infinite(),
    ];
    assert_eq!(actual, expected, "view table mismatch for {view:?}");

    let mask = view.is_finite();
    assert_eq!(mask.shape(), view.shape());
    for (i, &elt) in view.indexed_iter() {
        assert_eq!(mask[i], elt.is_finite());
    }
}

#[test]
fn empty_array_quantifier_semantics()
{
    // Universal quantification over an empty set is true, existential is false.
    let empty = Array2::<f64>::zeros((0, 4));
    assert!(empty.is_all_finite());
    assert!(!empty.is_any_finite());
    assert!(empty.is_all_nan());
    assert!(!empty.is_any_nan());
    assert!(empty.is_all_infinite());
    assert!(!empty.is_any_infinite());
    assert_eq!(empty.is_finite().len(), 0);

    // The same must hold after transposing and slicing. The slice stays in
    // bounds so it produces an empty view rather than panicking.
    let transposed = empty.t();
    let view = transposed.slice(s![0..0, ..]);
    assert!(view.is_empty());
    assert!(view.is_all_finite());
    assert!(!view.is_any_finite());
    assert!(view.is_all_nan());
    assert!(!view.is_any_nan());
    assert!(view.is_all_infinite());
    assert!(!view.is_any_infinite());
    assert_eq!(view.is_finite().len(), 0);
}

#[test]
fn finite_predicates_complement_nan_and_infinite()
{
    // For every non-empty sample, finiteness is the logical complement of
    // "NaN or infinite": element-wise, and hence for the aggregate masks.
    for (a, _) in samples() {
        if a.is_empty() {
            continue;
        }

        let finite = a.is_finite();
        let nan = a.is_nan();
        let infinite = a.is_infinite();
        for i in finite.indexed_iter().map(|(i, _)| i) {
            assert_eq!(finite[i], !(nan[i] || infinite[i]));
        }

        // Every element falls into exactly one of the three classes.
        for &elt in a.iter() {
            assert_ne!(elt.is_finite(), elt.is_nan() || elt.is_infinite());
        }
    }
}

#[test]
fn queries_preserve_values_layout_and_later_reads()
{
    let original = array![
        [1.0_f64, f64::NAN, f64::INFINITY, 2.0],
        [f64::NEG_INFINITY, 3.0, f64::NAN, 4.0],
        [5.0, f64::INFINITY, 6.0, f64::NAN],
        [f64::NAN, 7.0, f64::NEG_INFINITY, 8.0],
    ];
    let snapshot = original.clone();

    let transposed = original.t();
    let transposed_strides = transposed.strides().to_vec();
    let transposed_shape = transposed.shape().to_vec();

    let sliced = original.slice(s![1.., ..3]);
    let sliced_strides = sliced.strides().to_vec();
    let sliced_shape = sliced.shape().to_vec();

    // Repeated queries on both views must return identical results.
    for _ in 0..3 {
        let t_mask = transposed.is_finite();
        let s_mask = sliced.is_finite();

        assert_eq!(transposed.is_all_finite(), !t_mask.iter().any(|&b| !b));
        assert_eq!(
            transposed.is_any_finite(),
            t_mask.iter().any(|&b| b)
        );
        assert_eq!(sliced.is_all_finite(), !s_mask.iter().any(|&b| !b));
        assert_eq!(sliced.is_any_finite(), s_mask.iter().any(|&b| b));
    }

    // Layout of the views is untouched by the queries.
    assert_eq!(transposed.strides(), transposed_strides);
    assert_eq!(transposed.shape(), transposed_shape);
    assert_eq!(sliced.strides(), sliced_strides);
    assert_eq!(sliced.shape(), sliced_shape);

    // The backing data is untouched and later reads see the original values.
    assert_eq!(original.shape(), snapshot.shape());
    assert_eq!(original.strides(), snapshot.strides());
    for (x, y) in original.iter().zip(snapshot.iter()) {
        if x.is_nan() {
            // NaN is not equal to itself, so compare NaN-ness explicitly.
            assert!(y.is_nan());
        } else {
            assert_eq!(x, y);
        }
    }

    // Values are still readable through both views, element for element.
    let same = |x: f64, y: f64| (x.is_nan() && y.is_nan()) || x == y;
    for i in transposed.indexed_iter().map(|(i, _)| i) {
        assert!(same(transposed[i], original[(i.1, i.0)]));
    }
    for i in sliced.indexed_iter().map(|(i, _)| i) {
        assert!(same(sliced[i], original[(i.0 + 1, i.1)]));
    }

    // Existing predicates keep their previously pinned behavior on the same
    // data: mixed samples are neither all-NaN nor all-infinite, but have some.
    assert!(!original.is_all_nan());
    assert!(original.is_any_nan());
    assert!(!original.is_all_infinite());
    assert!(original.is_any_infinite());
    assert!(!original.is_all_finite());
    assert!(original.is_any_finite());
}
