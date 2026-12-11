// Copyright 2014-2020 bluss and ndarray developers.
//
// Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
// http://www.apache.org/licenses/LICENSE-2.0> or the MIT license
// <LICENSE-MIT or http://opensource.org/licenses/MIT>, at your
// option. This file may not be copied, modified, or distributed
// except according to those terms.

#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

use crate::dimension;
use crate::error::{from_kind, ErrorKind, ShapeError};
use crate::imp_prelude::*;

/// Concatenate arrays along the given axis.
///
/// ***Errors*** if the arrays have mismatching shapes, apart from along `axis`.
/// (may be made more flexible in the future).<br>
/// ***Errors*** if `arrays` is empty, if `axis` is out of bounds,
/// if the result is larger than is possible to represent.
///
/// ```
/// use ndarray::{arr2, Axis, concatenate};
///
/// let a = arr2(&[[2., 2.],
///                [3., 3.]]);
/// assert!(
///     concatenate(Axis(0), &[a.view(), a.view()])
///     == Ok(arr2(&[[2., 2.],
///                  [3., 3.],
///                  [2., 2.],
///                  [3., 3.]]))
/// );
/// ```
pub fn concatenate<A, D>(axis: Axis, arrays: &[ArrayView<A, D>]) -> Result<Array<A, D>, ShapeError>
where
    A: Clone,
    D: RemoveAxis,
{
    if arrays.is_empty() {
        return Err(from_kind(ErrorKind::Unsupported));
    }
    let mut res_dim = arrays[0].raw_dim();
    if axis.index() >= res_dim.ndim() {
        return Err(from_kind(ErrorKind::OutOfBounds));
    }
    let common_dim = res_dim.remove_axis(axis);
    if arrays
        .iter()
        .any(|a| a.raw_dim().remove_axis(axis) != common_dim)
    {
        return Err(from_kind(ErrorKind::IncompatibleShape));
    }

    let stacked_dim = arrays.iter().fold(0, |acc, a| acc + a.len_of(axis));
    res_dim.set_axis(axis, stacked_dim);
    let new_len = dimension::size_of_shape_checked(&res_dim)?;

    // start with empty array with precomputed capacity
    // append's handling of empty arrays makes sure `axis` is ok for appending
    res_dim.set_axis(axis, 0);
    let mut res = unsafe {
        // Safety: dimension is size 0 and vec is empty
        Array::from_shape_vec_unchecked(res_dim, Vec::with_capacity(new_len))
    };

    for array in arrays {
        res.append(axis, array.clone())?;
    }
    debug_assert_eq!(res.len_of(axis), stacked_dim);
    Ok(res)
}

/// Stack arrays along the new axis.
///
/// ***Errors*** if the arrays have mismatching shapes.
/// ***Errors*** if `arrays` is empty, if `axis` is out of bounds,
/// if the result is larger than is possible to represent.
///
/// ```
/// extern crate ndarray;
///
/// use ndarray::{arr2, arr3, stack, Axis};
///
/// # fn main() {
///
/// let a = arr2(&[[2., 2.],
///                [3., 3.]]);
/// assert!(
///     stack(Axis(0), &[a.view(), a.view()])
///     == Ok(arr3(&[[[2., 2.],
///                   [3., 3.]],
///                  [[2., 2.],
///                   [3., 3.]]]))
/// );
/// # }
/// ```
pub fn stack<A, D>(axis: Axis, arrays: &[ArrayView<A, D>]) -> Result<Array<A, D::Larger>, ShapeError>
where
    A: Clone,
    D: Dimension,
    D::Larger: RemoveAxis,
{
    if arrays.is_empty() {
        return Err(from_kind(ErrorKind::Unsupported));
    }
    let common_dim = arrays[0].raw_dim();
    // Avoid panic on `insert_axis` call, return an Err instead of it.
    if axis.index() > common_dim.ndim() {
        return Err(from_kind(ErrorKind::OutOfBounds));
    }
    let mut res_dim = common_dim.insert_axis(axis);

    if arrays.iter().any(|a| a.raw_dim() != common_dim) {
        return Err(from_kind(ErrorKind::IncompatibleShape));
    }

    res_dim.set_axis(axis, arrays.len());

    let new_len = dimension::size_of_shape_checked(&res_dim)?;

    // start with empty array with precomputed capacity
    // append's handling of empty arrays makes sure `axis` is ok for appending
    res_dim.set_axis(axis, 0);
    let mut res = unsafe {
        // Safety: dimension is size 0 and vec is empty
        Array::from_shape_vec_unchecked(res_dim, Vec::with_capacity(new_len))
    };

    for array in arrays {
        res.append(axis, array.clone().insert_axis(axis))?;
    }

    debug_assert_eq!(res.len_of(axis), arrays.len());
    Ok(res)
}

/// Stack arrays as columns into a two-dimensional array.
///
/// This is the analogue of NumPy's `numpy.column_stack`: each one-dimensional
/// array is treated as a column of length *n* and stacked along `Axis(1)`,
/// while two-dimensional arrays contribute their columns directly. This makes
/// it possible to mix 1-D vectors and 2-D single-column matrices in a single
/// call, which the same-rank-only [`stack()`] and [`concatenate()`] functions
/// do not support.
///
/// Every input array must have one or two dimensions, and all inputs must
/// agree on their first-axis length (the number of rows).
///
/// ***Errors*** with [`ErrorKind::Unsupported`] if `arrays` is empty.<br>
/// ***Errors*** with [`ErrorKind::OutOfBounds`] if an array has more than two
/// dimensions.<br>
/// ***Errors*** with [`ErrorKind::IncompatibleShape`] if the arrays do not all
/// have the same number of rows.<br>
/// ***Errors*** if the result is larger than is possible to represent.
///
/// All validation happens before any allocation, so an error never produces a
/// partially filled result and the input views are left untouched; a corrected
/// call can be retried with the same views.
///
/// ```
/// use ndarray::{arr2, aview1, column_stack};
///
/// // two 1-D vectors become the two columns of a 2-D array
/// let a = aview1(&[1, 2, 3]);
/// let b = aview1(&[4, 5, 6]);
/// let stacked = column_stack(&[a.into_dyn(), b.into_dyn()]).unwrap();
/// assert_eq!(stacked, arr2(&[[1, 4], [2, 5], [3, 6]]));
///
/// // a 1-D vector can be mixed with a single-column 2-D matrix
/// let c = arr2(&[[7], [8], [9]]);
/// let stacked = column_stack(&[a.into_dyn(), c.view().into_dyn()]).unwrap();
/// assert_eq!(stacked, arr2(&[[1, 7], [2, 8], [3, 9]]));
/// ```
pub fn column_stack<A>(arrays: &[ArrayView<A, IxDyn>]) -> Result<Array2<A>, ShapeError>
where A: Clone
{
    if arrays.is_empty() {
        return Err(from_kind(ErrorKind::Unsupported));
    }

    // Validate every input up front: only 1-D and 2-D arrays are accepted, and
    // they must all share the same number of rows. Nothing is allocated until
    // these checks pass, so a failure can never leak a partially built array.
    let nrows = arrays[0].len_of(Axis(0));
    let mut ncols: usize = 0;
    for array in arrays {
        if array.ndim() > 2 {
            return Err(from_kind(ErrorKind::OutOfBounds));
        }
        if array.len_of(Axis(0)) != nrows {
            return Err(from_kind(ErrorKind::IncompatibleShape));
        }
        // A 1-D array contributes one column; a 2-D array contributes all of
        // its columns. Higher dimensions were rejected above.
        ncols = ncols
            .checked_add(if array.ndim() == 1 { 1 } else { array.len_of(Axis(1)) })
            .ok_or_else(|| from_kind(ErrorKind::Overflow))?;
    }

    let res_dim = Ix2(nrows, ncols);
    // Check the total element count against the platform's size limits before
    // reserving memory.
    let total_len = dimension::size_of_shape_checked(&res_dim)?;

    // Start with an empty (nrows x 0) array with the final capacity reserved,
    // then append each input as columns. Appending only runs after every check
    // above has succeeded, and its own shape/layout checks cannot fail on the
    // validated inputs.
    let mut res = unsafe {
        // Safety: dimension is size 0 and vec is empty
        Array::from_shape_vec_unchecked(Ix2(nrows, 0), Vec::with_capacity(total_len))
    };

    for array in arrays {
        let column = if array.ndim() == 1 {
            array.view().insert_axis(Axis(1))
        } else {
            array.view()
        };
        // The checks above guarantee that every input is two-dimensional and
        // that all row counts match, so this conversion and append cannot
        // fail; propagating an unexpected error with `?` matches the other
        // stacking functions in this module.
        let column = column.into_dimensionality::<Ix2>()?;
        res.append(Axis(1), column)?;
    }
    debug_assert_eq!(res.raw_dim(), res_dim);
    Ok(res)
}

/// Stack arrays along the new axis.
///
/// Uses the [`stack()`] function, calling `ArrayView::from(&a)` on each
/// argument `a`.
///
/// ***Panics*** if the `stack` function would return an error.
///
/// ```
/// extern crate ndarray;
///
/// use ndarray::{arr2, arr3, stack, Axis};
///
/// # fn main() {
///
/// let a = arr2(&[[1., 2.],
///                [3., 4.]]);
/// assert_eq!(
///     stack![Axis(0), a, a],
///     arr3(&[[[1., 2.],
///             [3., 4.]],
///            [[1., 2.],
///             [3., 4.]]]),
/// );
/// assert_eq!(
///     stack![Axis(1), a, a,],
///     arr3(&[[[1., 2.],
///             [1., 2.]],
///            [[3., 4.],
///             [3., 4.]]]),
/// );
/// assert_eq!(
///     stack![Axis(2), a, a],
///     arr3(&[[[1., 1.],
///             [2., 2.]],
///            [[3., 3.],
///             [4., 4.]]]),
/// );
/// # }
/// ```
#[macro_export]
macro_rules! stack {
    ($axis:expr, $( $array:expr ),+ ,) => {
        $crate::stack!($axis, $($array),+)
    };
    ($axis:expr, $( $array:expr ),+ ) => {
        $crate::stack($axis, &[ $($crate::ArrayView::from(&$array) ),* ]).unwrap()
    };
}

/// Concatenate arrays along the given axis.
///
/// Uses the [`concatenate()`] function, calling `ArrayView::from(&a)` on each
/// argument `a`.
///
/// ***Panics*** if the `concatenate` function would return an error.
///
/// ```
/// extern crate ndarray;
///
/// use ndarray::{arr2, concatenate, Axis};
///
/// # fn main() {
///
/// let a = arr2(&[[1., 2.],
///                [3., 4.]]);
/// assert_eq!(
///     concatenate![Axis(0), a, a],
///     arr2(&[[1., 2.],
///            [3., 4.],
///            [1., 2.],
///            [3., 4.]]),
/// );
/// assert_eq!(
///     concatenate![Axis(1), a, a,],
///     arr2(&[[1., 2., 1., 2.],
///            [3., 4., 3., 4.]]),
/// );
/// # }
/// ```
#[macro_export]
macro_rules! concatenate {
    ($axis:expr, $( $array:expr ),+ ,) => {
        $crate::concatenate!($axis, $($array),+)
    };
    ($axis:expr, $( $array:expr ),+ ) => {
        $crate::concatenate($axis, &[ $($crate::ArrayView::from(&$array) ),* ]).unwrap()
    };
}

/// Stack arrays as columns into a two-dimensional array.
///
/// Uses the [`column_stack()`] function, calling `ArrayView::from(&a).into_dyn()`
/// on each argument `a`, so 1-D vectors and 2-D single-column matrices can be
/// mixed freely.
///
/// ***Panics*** if the `column_stack` function would return an error.
///
/// ```
/// use ndarray::{array, column_stack};
///
/// // a 1-D vector mixed with a single-column 2-D matrix
/// let a = array![1, 2, 3];
/// let b = array![[4], [5], [6]];
/// assert_eq!(
///     column_stack![a, b],
///     array![[1, 4],
///           [2, 5],
///           [3, 6]],
/// );
/// ```
#[macro_export]
macro_rules! column_stack {
    ($( $array:expr ),+ ,) => {
        $crate::column_stack!($($array),+)
    };
    ($( $array:expr ),+ ) => {
        $crate::column_stack(&[ $($crate::ArrayView::from(&$array).into_dyn() ),* ]).unwrap()
    };
}
