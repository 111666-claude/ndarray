//! Fixed-sample acceptance suite for transactional chunked writes.
//!
//! The fixtures below encode the task's fixed sample:
//!
//! * a contiguous C-order target and a contiguous mutable view,
//! * a non-contiguous (strided, stepped) mutable view into a larger buffer,
//! * duplicate positions (within one chunk and across chunks),
//! * empty chunks,
//! * a trailing out-of-bounds position in the last chunk,
//! * a malformed (position/value length mismatch) later chunk,
//! * cancellation after the second chunk followed by re-issuing the same
//!   request, and cancellation after the chunk that contains duplicates.
//!
//! Success is checked against an independently written position table (the
//! explicit expected matrix), never against the request machinery itself.
//! After every failure or cancellation the test asserts that values, shape,
//! strides and the underlying buffer pointer are unchanged.

use std::collections::BTreeMap;

use ndarray::chunked_write::{CancelAfterChunks, Chunk, ChunkWriteError, ChunkedWriteRequest, WriteReport};
use ndarray::{arr2, s, Array2, Data, Ix2};

type Pos = (usize, usize);
type Request = ChunkedWriteRequest<i64, Pos>;

/// Distinct baseline value at view coordinate `(r, c)`.
fn baseline_value(r: usize, c: usize) -> i64
{
    100 + 10 * r as i64 + c as i64
}

/// The pre-call 4x5 target used by most fixtures.
fn baseline() -> Array2<i64>
{
    Array2::from_shape_fn((4, 5), |(r, c)| baseline_value(r, c))
}

/// Independent position table: the exact final value at every coordinate
/// after applying [`fixed_request`] with last-write-wins ordering.
///
/// This matrix is hand-computed from the assignment stream and is deliberately
/// written out as literals rather than derived from the request.
fn expected_table() -> BTreeMap<Pos, i64>
{
    const ROWS: [[i64; 5]; 4] =
        [[99, 11, 12, 13, 20], [110, 71, 112, 113, 21], [120, 121, 80, 123, 22], [130, 131, 132, 133, 23]];
    let mut table = BTreeMap::new();
    for (r, row) in ROWS.iter().enumerate() {
        for (c, &value) in row.iter().enumerate() {
            table.insert((r, c), value);
        }
    }
    table
}

/// The same table as an owned array for whole-array comparisons.
fn expected_array() -> Array2<i64>
{
    Array2::from_shape_vec((4, 5), vec![
            99, 11, 12, 13, 20, // row 0: chunk 0 run + column write + cross dup
            110, 71, 112, 113, 21, // row 1: duplicate (1,1) ends at 71; (1,2) untouched
            120, 121, 80, 123, 22, // row 2: duplicate-chunk write (2,2)
            130, 131, 132, 133, 23, // row 3: strided column write
        ])
    .unwrap()
}

/// The fixed valid request shared by the success, cancellation and retry
/// scenarios.
///
/// Chunk layout:
/// 0. contiguous row-0 run `(0,0..3)` (contiguous in C memory);
/// 1. strided column `c=4` over all rows (non-contiguous positions);
/// 2. duplicate positions: `(1,1)` twice (70 then 71), `(2,2)`, and a
///    cross-chunk duplicate of `(0,0)` from chunk 0 (10 -> 99);
/// 3. an empty chunk.
fn fixed_request() -> Request
{
    ChunkedWriteRequest::new()
        .with_chunk(Chunk::pairs([((0, 0), 10), ((0, 1), 11), ((0, 2), 12), ((0, 3), 13)]))
        .with_chunk(Chunk::pairs([((0, 4), 20), ((1, 4), 21), ((2, 4), 22), ((3, 4), 23)]))
        .with_chunk(Chunk::pairs([((1, 1), 70), ((1, 1), 71), ((2, 2), 80), ((0, 0), 99)]))
        .with_chunk(Chunk::empty())
}

/// Compare every coordinate of a 4x5 target against the independent table.
fn assert_matches_position_table<S>(target: &ndarray::ArrayBase<S, Ix2>)
where S: Data<Elem = i64>
{
    let table = expected_table();
    assert_eq!(target.shape(), &[4usize, 5][..]);
    for r in 0..4usize {
        for c in 0..5usize {
            let actual = target
                .get((r, c))
                .copied()
                .unwrap_or_else(|| panic!("position ({r},{c}) missing"));
            assert_eq!(
                actual, table[&(r, c)],
                "position table mismatch at ({r},{c})"
            );
        }
    }
}

#[test]
fn fixed_sample_success_matches_independent_position_table()
{
    let mut target = baseline();
    let request = fixed_request();

    let report = target
        .write_chunked_transactional(&request)
        .expect("the fixed request is valid and must commit");

    assert_eq!(
        report,
        WriteReport {
            chunks: 4,
            assignments: 12,
        }
    );
    assert_matches_position_table(&target);
    assert_eq!(target, expected_array());
    assert_eq!(target.shape(), &[4usize, 5][..]);
    assert_eq!(target.strides(), &[5isize, 1][..]);
}

#[test]
fn fixed_sample_on_contiguous_and_noncontiguous_views()
{
    // (a) Contiguous mutable view of an owned array.
    let mut owned = baseline();
    {
        let mut view = owned.view_mut();
        let report = view
            .write_chunked_transactional(&fixed_request())
            .expect("view write commits");
        assert_eq!(report.assignments, 12);
        assert_matches_position_table(&view);
        assert_eq!(view.strides(), &[5isize, 1][..]);
    }
    assert_matches_position_table(&owned);
    assert_eq!(owned, expected_array());

    // (b) Non-contiguous stepped mutable view into a larger C-order buffer.
    let mut big = Array2::from_elem((8, 10), -1_i64);
    for r in 0..4 {
        for c in 0..5 {
            big[[2 * r, 2 * c]] = baseline_value(r, c);
        }
    }
    {
        let mut stepped = big.slice_mut(s![0..8; 2, 0..10; 2]);
        assert_eq!(stepped.shape(), &[4usize, 5][..]);
        assert_eq!(stepped.strides(), &[20isize, 2][..]);

        let before = stepped.view().to_owned();
        assert_eq!(before, baseline());

        let report = stepped
            .write_chunked_transactional(&fixed_request())
            .expect("strided view write commits");
        assert_eq!(report.chunks, 4);
        assert_eq!(report.assignments, 12);

        assert_matches_position_table(&stepped);
        assert_eq!(stepped.shape(), &[4usize, 5][..]);
        assert_eq!(stepped.strides(), &[20isize, 2][..]);
    }

    // The selected even/even cells of the underlying buffer match the table,
    // and every gap cell (odd row or column) was never touched.
    let table = expected_table();
    for r in 0..8usize {
        for c in 0..10usize {
            if r % 2 == 0 && c % 2 == 0 {
                assert_eq!(big[[r, c]], table[&(r / 2, c / 2)]);
            } else {
                assert_eq!(big[[r, c]], -1, "gap cell ({r},{c}) changed");
            }
        }
    }
}

#[test]
fn trailing_out_of_bounds_rejects_and_preserves_full_state()
{
    let mut target = baseline();
    let before = target.clone();
    let pointer = target.as_ptr();

    let mut request = fixed_request();
    // A valid assignment immediately followed by a trailing out-of-bounds one
    // in the final chunk: a naive chunk-by-chunk writer would already have
    // modified all preceding chunks (and this same chunk's first assignment).
    request.push(Chunk::pairs([((3, 4), 50_i64), ((3, 5), 999_i64)]));

    let error = target
        .write_chunked_transactional(&request)
        .expect_err("trailing OOB must fail");

    assert_eq!(
        error,
        ChunkWriteError::OutOfBounds {
            chunk: 4,
            assignment: 1,
            position: (3usize, 5usize),
        }
    );
    assert_eq!(target, before, "values must equal the pre-call snapshot");
    assert_eq!(target.as_ptr(), pointer, "buffer must not move");
    assert_eq!(target.shape(), &[4usize, 5][..]);
    assert_eq!(target.strides(), &[5isize, 1][..]);
    for r in 0..4 {
        for c in 0..5 {
            assert_eq!(target[[r, c]], baseline_value(r, c));
        }
    }
}

#[test]
fn out_of_bounds_on_noncontiguous_view_is_atomic()
{
    let mut big = Array2::from_elem((8, 10), -1_i64);
    for r in 0..4 {
        for c in 0..5 {
            big[[2 * r, 2 * c]] = baseline_value(r, c);
        }
    }
    let mut stepped = big.slice_mut(s![0..8; 2, 0..10; 2]);
    let before = stepped.view().to_owned();
    let strides_before: Vec<isize> = stepped.strides().to_vec();

    let mut request = fixed_request();
    // Row 4 is outside the view's shape of 4 rows (coordinates are relative
    // to the view, so the stepped strides must not make this addressable).
    request.push(Chunk::pairs([((0, 0), 1_i64), ((4, 0), 2_i64)]));

    let error = stepped
        .write_chunked_transactional(&request)
        .expect_err("OOB through a strided view must fail");
    assert!(matches!(
        error,
        ChunkWriteError::OutOfBounds {
            chunk: 4,
            assignment: 1,
            position: (4, 0),
        }
    ));
    assert_eq!(stepped.view().to_owned(), before);
    assert_eq!(stepped.strides(), strides_before.as_slice());
    assert_eq!(stepped.shape(), &[4usize, 5][..]);
}

#[test]
fn malformed_later_chunk_is_rejected_without_prefix()
{
    let mut target = baseline();
    let before = target.clone();
    let pointer = target.as_ptr();

    let mut request = fixed_request();
    // Two positions but only one value in the last chunk ("格式错误").
    request.push(Chunk::from_position_values(vec![(0usize, 0usize), (0, 1)], vec![42_i64]));

    let error = target
        .write_chunked_transactional(&request)
        .expect_err("length mismatch must fail");
    assert_eq!(
        error,
        ChunkWriteError::LengthMismatch {
            chunk: 4,
            positions: 2,
            values: 1,
        }
    );
    assert_eq!(target, before);
    assert_eq!(target.as_ptr(), pointer);
    assert_eq!(target.shape(), &[4usize, 5][..]);
    assert_eq!(target.strides(), &[5isize, 1][..]);
}

#[test]
fn cancel_after_second_chunk_then_retry_same_request()
{
    let mut target = baseline();
    let before = target.clone();
    let pointer = target.as_ptr();
    let request = fixed_request();

    // Cancel at the boundary after chunk index 1 (the second chunk): chunks
    // 0 (contiguous run, 4 assignments) and 1 (strided column, 4 assignments)
    // have been applied and must be rolled back.
    let error = target
        .write_chunked_transactional_cancellable(&request, CancelAfterChunks::new(2))
        .expect_err("cancellation must be reported");
    assert_eq!(
        error,
        ChunkWriteError::Cancelled {
            after_chunks: 2,
            rolled_back_assignments: 8,
        }
    );

    // Full state lifecycle: values, shape, strides and buffer identity.
    assert_eq!(target, before);
    assert_eq!(target.as_ptr(), pointer);
    assert_eq!(target.shape(), &[4usize, 5][..]);
    assert_eq!(target.strides(), &[5isize, 1][..]);
    for r in 0..4 {
        for c in 0..5 {
            assert_eq!(target[[r, c]], baseline_value(r, c));
        }
    }

    // Re-issue the exact same request against the restored snapshot. It must
    // commit once and match the independent table (no duplicate application,
    // no partial rollback residue).
    let report = target
        .write_chunked_transactional(&request)
        .expect("retry of the same request must succeed");
    assert_eq!(
        report,
        WriteReport {
            chunks: 4,
            assignments: 12,
        }
    );
    assert_matches_position_table(&target);
    assert_eq!(target, expected_array());
    assert_eq!(target[[0, 0]], 99, "cross-chunk duplicate resolves to last write");
    assert_eq!(target[[1, 1]], 71, "within-chunk duplicate resolves to last write");

    // A second cancel+retry cycle driven by a closure hook is deterministic.
    let mut other = baseline();
    let error = other
        .write_chunked_transactional_cancellable(&request, |completed: usize| completed == 2)
        .expect_err("closure cancellation must abort");
    assert!(matches!(
        error,
        ChunkWriteError::Cancelled {
            after_chunks: 2,
            rolled_back_assignments: 8,
        }
    ));
    assert_eq!(other, baseline());
    other
        .write_chunked_transactional(&request)
        .expect("second retry commits");
    assert_matches_position_table(&other);
}

#[test]
fn cancel_after_duplicate_chunk_restores_original()
{
    let mut target = baseline();
    let before = target.clone();
    let request = fixed_request();

    // Cancel at the boundary before the empty chunk: chunks 0, 1 and 2 are
    // applied. Chunk 2 contains the repeated (1,1) and the cross-chunk
    // repeated (0,0), so this exercises reverse-history undo for duplicates.
    let error = target
        .write_chunked_transactional_cancellable(&request, CancelAfterChunks::new(3))
        .expect_err("cancellation after duplicate chunk must abort");
    assert_eq!(
        error,
        ChunkWriteError::Cancelled {
            after_chunks: 3,
            rolled_back_assignments: 12,
        }
    );

    assert_eq!(target, before, "duplicate-aware rollback restores all values");
    for r in 0..4 {
        for c in 0..5 {
            assert_eq!(target[[r, c]], baseline_value(r, c));
        }
    }

    // Retry from the original snapshot.
    target
        .write_chunked_transactional(&request)
        .expect("retry commits after duplicate rollback");
    assert_matches_position_table(&target);
}

#[test]
fn cancel_after_duplicate_chunk_on_noncontiguous_view_restores()
{
    // The exact combination called out in the task: a strided non-contiguous
    // target view plus duplicate positions, with cancellation after the chunk
    // that contains the duplicates. Rollback must restore the view's values
    // and the untouched gaps of the underlying buffer.
    let mut big = Array2::from_elem((8, 10), -1_i64);
    for r in 0..4 {
        for c in 0..5 {
            big[[2 * r, 2 * c]] = baseline_value(r, c);
        }
    }
    let request = fixed_request();

    {
        let mut stepped = big.slice_mut(s![0..8; 2, 0..10; 2]);
        assert_eq!(stepped.shape(), &[4usize, 5][..]);
        assert_eq!(stepped.strides(), &[20isize, 2][..]);
        let view_before = stepped.view().to_owned();

        let error = stepped
            .write_chunked_transactional_cancellable(&request, CancelAfterChunks::new(3))
            .expect_err("cancellation on the strided view must abort");
        assert_eq!(
            error,
            ChunkWriteError::Cancelled {
                after_chunks: 3,
                rolled_back_assignments: 12,
            }
        );

        assert_eq!(stepped.view().to_owned(), view_before);
        assert_eq!(stepped.shape(), &[4usize, 5][..]);
        assert_eq!(stepped.strides(), &[20isize, 2][..]);
        for r in 0..4 {
            for c in 0..5 {
                assert_eq!(stepped[[r, c]], baseline_value(r, c));
            }
        }

        // Retry the same request against the restored non-contiguous snapshot.
        stepped
            .write_chunked_transactional(&request)
            .expect("retry on strided view commits");
        assert_matches_position_table(&stepped);
    }

    // The underlying buffer's selected cells carry the table and every gap
    // cell (odd row or column) remains at its sentinel value.
    let table = expected_table();
    for r in 0..8usize {
        for c in 0..10usize {
            if r % 2 == 0 && c % 2 == 0 {
                assert_eq!(big[[r, c]], table[&(r / 2, c / 2)]);
            } else {
                assert_eq!(big[[r, c]], -1, "gap cell ({r},{c}) changed");
            }
        }
    }
}

#[test]
fn empty_request_and_empty_chunks_are_noop()
{
    let mut target = baseline();
    let before = target.clone();

    let empty_request = Request::new();
    let report = target
        .write_chunked_transactional(&empty_request)
        .expect("empty request commits");
    assert_eq!(
        report,
        WriteReport {
            chunks: 0,
            assignments: 0,
        }
    );
    assert_eq!(target, before);

    let mut only_empty = Request::new();
    only_empty.push(Chunk::empty());
    only_empty.push(Chunk::empty());
    let report = target
        .write_chunked_transactional(&only_empty)
        .expect("empty chunks commit");
    assert_eq!(
        report,
        WriteReport {
            chunks: 2,
            assignments: 0,
        }
    );
    assert_eq!(target, before);
}

#[test]
fn accepts_fixed_array_indices_and_strided_value_source()
{
    // Fixed-size index arrays implement NdIndex<Ix2>.
    let mut target = Array2::<i32>::zeros((2, 2));
    let request = ChunkedWriteRequest::<i32, [usize; 2]>::new().with_chunk(Chunk::pairs([([0, 0], 1), ([1, 1], 4)]));
    target
        .write_chunked_transactional(&request)
        .expect("array indices accepted");
    assert_eq!(target, arr2(&[[1, 0], [0, 4]]));

    // Chunk values may be gathered from a non-contiguous value view.
    let source = Array2::from_shape_vec((2, 6), (0..12).collect::<Vec<i32>>()).unwrap();
    let strided_values = source.slice(s![0..2, 0..6; 2]); // columns 0,2,4
    assert_eq!(strided_values.strides(), &[6isize, 2][..]);
    let values: Vec<i32> = strided_values.iter().copied().collect();
    assert_eq!(values, vec![0, 2, 4, 6, 8, 10]);

    let mut packed = Array2::<i32>::zeros((2, 3));
    let positions: Vec<Pos> = vec![
        (0, 0),
        (0, 1),
        (0, 2),
        (1, 0),
        (1, 1),
        (1, 2),
    ];
    let request = ChunkedWriteRequest::<i32, Pos>::new().with_chunk(Chunk::from_position_values(positions, values));
    packed
        .write_chunked_transactional(&request)
        .expect("strided value source accepted");
    assert!(packed.iter().eq(strided_values.iter()));
}

#[test]
fn ordinary_single_point_writes_and_error_semantics_unchanged()
{
    let mut a = arr2(&[[1_i32, 2], [3, 4]]);

    // Existing direct indexing writes keep working exactly as before.
    a[(0, 1)] = 20;
    assert_eq!(a[(0, 1)], 20);
    assert_eq!(a[[1, 0]], 3);
    a[[1, 0]] = 30;
    assert_eq!(a[[1, 0]], 30);

    // Existing non-panicking lookup semantics are unchanged.
    assert_eq!(a.get((1, 1)), Some(&4));
    assert_eq!(a.get((0, 5)), None);
    assert_eq!(a.get_mut((0, 5)), None);

    // Single-point writes through a mutable view propagate to the owned array.
    {
        let mut view = a.view_mut();
        view[(0, 0)] = 99;
        assert_eq!(view[(0, 0)], 99);
    }
    assert_eq!(a[(0, 0)], 99);
    assert_eq!(a, arr2(&[[99, 20], [30, 4]]));
}

#[test]
#[should_panic]
fn ordinary_single_point_out_of_bounds_still_panics()
{
    let a = arr2(&[[1_i32, 2], [3, 4]]);
    // The transactional API reports OOB as an error instead; direct indexing
    // retains its historical panic semantics.
    let _ = a[(0, 5)];
}
