use ndarray::{
    arr2,
    arr3,
    aview1,
    aview2,
    column_stack,
    concatenate,
    stack,
    Array,
    Array2,
    Axis,
    ErrorKind,
    Ix1,
    IxDyn,
};

#[test]
fn concatenating()
{
    let a = arr2(&[[2., 2.], [3., 3.]]);
    let b = ndarray::concatenate(Axis(0), &[a.view(), a.view()]).unwrap();
    assert_eq!(b, arr2(&[[2., 2.], [3., 3.], [2., 2.], [3., 3.]]));

    let c = concatenate![Axis(0), a, b];
    assert_eq!(
        c,
        arr2(&[[2., 2.], [3., 3.], [2., 2.], [3., 3.], [2., 2.], [3., 3.]])
    );

    let d = concatenate![Axis(0), a.row(0), &[9., 9.]];
    assert_eq!(d, aview1(&[2., 2., 9., 9.]));

    let d = concatenate![Axis(1), a.row(0).insert_axis(Axis(1)), aview1(&[9., 9.]).insert_axis(Axis(1))];
    assert_eq!(d, aview2(&[[2., 9.],
                           [2., 9.]]));

    let d = concatenate![Axis(0), a.row(0).insert_axis(Axis(1)), aview1(&[9., 9.]).insert_axis(Axis(1))];
    assert_eq!(d, aview2(&[[2.], [2.], [9.], [9.]]));

    let res = ndarray::concatenate(Axis(1), &[a.view(), c.view()]);
    assert_eq!(res.unwrap_err().kind(), ErrorKind::IncompatibleShape);

    let res = ndarray::concatenate(Axis(2), &[a.view(), c.view()]);
    assert_eq!(res.unwrap_err().kind(), ErrorKind::OutOfBounds);

    let res: Result<Array2<f64>, _> = ndarray::concatenate(Axis(0), &[]);
    assert_eq!(res.unwrap_err().kind(), ErrorKind::Unsupported);
}

#[test]
fn stacking()
{
    let a = arr2(&[[2., 2.], [3., 3.]]);
    let b = ndarray::stack(Axis(0), &[a.view(), a.view()]).unwrap();
    assert_eq!(b, arr3(&[[[2., 2.], [3., 3.]], [[2., 2.], [3., 3.]]]));

    let c = stack![Axis(0), a, a];
    assert_eq!(c, arr3(&[[[2., 2.], [3., 3.]], [[2., 2.], [3., 3.]]]));

    let c = arr2(&[[3., 2., 3.], [2., 3., 2.]]);
    let res = ndarray::stack(Axis(1), &[a.view(), c.view()]);
    assert_eq!(res.unwrap_err().kind(), ErrorKind::IncompatibleShape);

    let res = ndarray::stack(Axis(3), &[a.view(), a.view()]);
    assert_eq!(res.unwrap_err().kind(), ErrorKind::OutOfBounds);

    let res: Result<Array2<f64>, _> = ndarray::stack::<_, Ix1>(Axis(0), &[]);
    assert_eq!(res.unwrap_err().kind(), ErrorKind::Unsupported);
}

#[test]
fn column_stack_two_vectors()
{
    // Fixed sample 1: two 1-D vectors become the columns of a 2-D array.
    let a = aview1(&[1, 2, 3]);
    let b = aview1(&[4, 5, 6]);

    let stacked = column_stack(&[a.into_dyn(), b.into_dyn()]).unwrap();

    // Expected output built independently, element by element.
    let expected = Array::from_shape_vec((3, 2), vec![1, 4, 2, 5, 3, 6]).unwrap();
    assert_eq!(stacked.shape(), &[3, 2]);
    assert_eq!(stacked, expected);

    // The first append sets F-contiguous layout: each column is contiguous.
    assert_eq!(stacked.strides(), &[1, 3]);
    // Every element matches the independent list, row by row.
    let mut flat = Vec::new();
    for row in 0..3 {
        for col in 0..2 {
            flat.push(stacked[[row, col]]);
        }
    }
    assert_eq!(flat, vec![1, 4, 2, 5, 3, 6]);
}

#[test]
fn column_stack_two_matrices()
{
    // Fixed sample 2: two same-rank 2-D matrices; this case must stay
    // equivalent to a plain concatenation along Axis(1).
    let a = arr2(&[[1, 2], [3, 4], [5, 6]]);
    let b = arr2(&[[7, 8], [9, 10], [11, 12]]);

    let stacked = column_stack(&[a.view().into_dyn(), b.view().into_dyn()]).unwrap();
    let expected = concatenate(Axis(1), &[a.view(), b.view()]).unwrap();

    assert_eq!(stacked.shape(), expected.shape());
    assert_eq!(stacked, expected);
    assert_eq!(
        stacked,
        arr2(&[[1, 2, 7, 8], [3, 4, 9, 10], [5, 6, 11, 12]])
    );

    let mut flat = Vec::new();
    for row in 0..3 {
        for col in 0..4 {
            flat.push(stacked[[row, col]]);
        }
    }
    assert_eq!(flat, vec![1, 2, 7, 8, 3, 4, 9, 10, 5, 6, 11, 12]);
}

#[test]
fn column_stack_mixed_vector_and_single_column_matrix()
{
    // Fixed sample 3: a 1-D vector mixed with a single-column 2-D matrix,
    // which same-rank-only stack/concatenate reject outright.
    let a = aview1(&[1, 2, 3]);
    let b = arr2(&[[4], [5], [6]]);

    let stacked = column_stack(&[a.into_dyn(), b.view().into_dyn()]).unwrap();

    let expected = Array::from_shape_vec((3, 2), vec![1, 4, 2, 5, 3, 6]).unwrap();
    assert_eq!(stacked.shape(), &[3, 2]);
    assert_eq!(stacked, expected);

    // Reversed order is a different, but equally well-defined, result.
    let reversed = column_stack(&[b.view().into_dyn(), a.into_dyn()]).unwrap();
    assert_eq!(
        reversed,
        Array::from_shape_vec((3, 2), vec![4, 1, 5, 2, 6, 3]).unwrap()
    );

    // The macro accepts the mixed-rank arguments directly.
    let owned_a = Array::from(vec![1, 2, 3]);
    let macro_result = ndarray::column_stack![owned_a, b];
    assert_eq!(macro_result, expected);
}

#[test]
fn column_stack_empty_input_errors()
{
    // Fixed sample 4: an empty input list has a clear result: an error,
    // never a panic or a half-defined zero-column array.
    let res: Result<Array2<i32>, _> = column_stack(&[]);
    assert_eq!(res.unwrap_err().kind(), ErrorKind::Unsupported);
}

#[test]
fn column_stack_length_conflict_errors_and_preserves_inputs()
{
    // Fixed sample 5: mismatched row lengths fail with IncompatibleShape.
    let a = aview1(&[1, 2, 3]);
    let b = arr2(&[[4], [5]]); // only two rows versus three
    let c = aview1(&[7, 8, 9]);

    let snapshot_a: Vec<_> = a.to_vec();
    let snapshot_b = b.to_owned();
    let snapshot_c: Vec<_> = c.to_vec();

    let res = column_stack(&[a.into_dyn(), b.view().into_dyn(), c.into_dyn()]);
    assert_eq!(res.unwrap_err().kind(), ErrorKind::IncompatibleShape);

    // Failure must not have mutated or aliased any of the input views.
    assert_eq!(a.to_vec(), snapshot_a);
    assert_eq!(b, snapshot_b);
    assert_eq!(c.to_vec(), snapshot_c);

    // After fixing the offending input, the same views retry successfully.
    let b_fixed = arr2(&[[4], [5], [6]]);
    let retried = column_stack(&[a.into_dyn(), b_fixed.view().into_dyn(), c.into_dyn()]).unwrap();
    assert_eq!(retried.shape(), &[3, 3]);
    assert_eq!(
        retried,
        Array::from_shape_vec((3, 3), vec![1, 4, 7, 2, 5, 8, 3, 6, 9]).unwrap()
    );

    // The original views are still intact after the successful retry too.
    assert_eq!(a.to_vec(), snapshot_a);
    assert_eq!(c.to_vec(), snapshot_c);
}

#[test]
fn column_stack_failure_publishes_no_partial_matrix()
{
    // When the third item fails, no matrix made of the first two items is
    // returned: the call yields an error and nothing else.
    let a = aview1(&[1, 2]);
    let b = aview1(&[3, 4]);
    let bad = arr2(&[[5], [6], [7]]);

    let res = column_stack(&[a.into_dyn(), b.into_dyn(), bad.view().into_dyn()]);
    assert!(res.is_err());
    assert_eq!(res.unwrap_err().kind(), ErrorKind::IncompatibleShape);
}

#[test]
fn column_stack_does_not_alias_or_mutate_inputs()
{
    // The result owns freshly allocated storage: it must not alias any input
    // buffer, and building it must leave the input views untouched.
    let mut source = Array::from(vec![1, 2, 3]);
    let other = arr2(&[[4], [5], [6]]);
    let source_ptr = source.as_ptr();
    let other_ptr = other.as_ptr();

    let stacked = column_stack(&[source.view().into_dyn(), other.view().into_dyn()]).unwrap();

    // Disjoint storage: the result's buffer contains neither input buffer.
    let result_range = stacked.as_ptr() as usize..stacked.as_ptr() as usize + stacked.len();
    assert!(!result_range.contains(&(source_ptr as usize)));
    assert!(!result_range.contains(&(other_ptr as usize)));

    // The inputs keep their original contents and can still be read.
    assert_eq!(source.as_slice().unwrap(), &[1, 2, 3]);
    assert_eq!(source, aview1(&[1, 2, 3]));
    assert_eq!(other, arr2(&[[4], [5], [6]]));

    // Mutating the source after the call cannot affect the published result.
    source[0] = 99;
    assert_eq!(stacked, arr2(&[[1, 4], [2, 5], [3, 6]]));
}

#[test]
fn column_stack_rejects_above_two_dimensions()
{
    let a = aview1(&[1, 2]);
    let three_d = Array::<i32, _>::zeros(IxDyn(&[2, 1, 1]));

    let res = column_stack(&[a.into_dyn(), three_d.view()]);
    assert_eq!(res.unwrap_err().kind(), ErrorKind::OutOfBounds);
}

#[test]
fn column_stack_ordering_is_preserved_with_many_inputs()
{
    // Column order follows the argument order exactly, for vectors, matrices
    // and a mix of the two.
    let v1 = aview1(&[1, 2]);
    let m = arr2(&[[3, 4], [5, 6]]);
    let v2 = aview1(&[7, 8]);

    let stacked = column_stack(&[v1.into_dyn(), m.view().into_dyn(), v2.into_dyn()]).unwrap();
    assert_eq!(stacked.shape(), &[2, 4]);
    assert_eq!(stacked, arr2(&[[1, 3, 4, 7], [2, 5, 6, 8]]));
    let _ = IxDyn::zeros(0);
}

#[test]
fn column_stack_zero_length_inputs()
{
    // Empty vectors and zero-column matrices are valid inputs as long as
    // their row counts still agree.
    let empty_vec: Array<i32, _> = Array::zeros(0);
    let empty_mat = Array::<i32, _>::zeros((0, 2));

    let stacked =
        column_stack(&[empty_vec.view().into_dyn(), empty_mat.view().into_dyn(), empty_vec.view().into_dyn()]).unwrap();
    assert_eq!(stacked.shape(), &[0, 4]);
    assert_eq!(stacked.len(), 0);
}

#[test]
fn column_stack_macro_accepts_trailing_comma_and_views()
{
    let a = arr2(&[[1], [2]]);
    let b = arr2(&[[3], [4]]);
    let v = Array::from(vec![5, 6]);

    // Trailing comma, owned arrays and views are all accepted.
    let stacked = ndarray::column_stack![a.view(), b, v,];
    assert_eq!(stacked, arr2(&[[1, 3, 5], [2, 4, 6]]));
}
