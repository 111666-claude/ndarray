//! UID 416 acceptance tests for strict shape-description → dynamic-dimension
//! conversion.
//!
//! The table below is the fixed sample contract from the task:
//! zero-dimensional shape, zero-length axis, leading zeros, illegal separators
//! and out-of-range integers. Success cases are checked against an
//! independently written dimension list; failure cases assert the zero-based
//! axis index and the stable reason code. The lifecycle tests prove that a
//! failed conversion is side-effect free and can be retried with corrected
//! text through the same entry point.

use ndarray::shape_parse::parse_shape as compat_parse_shape;
use ndarray::shape_text::parse_shape_text;
use ndarray::{
    parse_dimension_list,
    parse_shape,
    parse_shape_as,
    parse_shape_lenient,
    parse_shape_text as root_parse_shape_text,
    Array0,
    Array2,
    ArrayD,
    Dimension,
    Ix0,
    Ix2,
    IxDyn,
    ShapeParseErrorKind,
    ShapeTextParser,
};

/// A fixed successful sample: input text and the independent axis list.
struct OkCase
{
    text: &'static str,
    dims: &'static [usize],
}

/// A fixed failing sample: input text, expected axis and stable reason code.
struct ErrCase
{
    text: &'static str,
    axis: Option<usize>,
    code: &'static str,
    kind: ShapeParseErrorKind,
}

const OK_CASES: &[OkCase] = &[
    // 零维：rank 0 —— 空文本与显式空包装都表示没有轴。
    OkCase { text: "", dims: &[] },
    OkCase { text: "()", dims: &[] },
    OkCase { text: "[]", dims: &[] },
    // 零长轴：rank 1，唯一轴长度为 0（空数组，合法）。
    OkCase { text: "0", dims: &[0] },
    OkCase {
        text: "0,0",
        dims: &[0, 0],
    },
    OkCase {
        text: "1,0,2",
        dims: &[1, 0, 2],
    },
    // 普通二维与常见排版。
    OkCase {
        text: "2,3",
        dims: &[2, 3],
    },
    OkCase {
        text: "2, 3",
        dims: &[2, 3],
    },
    OkCase {
        text: "(2, 3)",
        dims: &[2, 3],
    },
    OkCase {
        text: "[2,3]",
        dims: &[2, 3],
    },
    OkCase {
        text: " 2 , 3 ",
        dims: &[2, 3],
    },
    // 更高秩与常规一位数/多位数。
    OkCase { text: "1", dims: &[1] },
    OkCase {
        text: "10,20,30",
        dims: &[10, 20, 30],
    },
    OkCase {
        text: "1,2,3,4,5,6,7",
        dims: &[1, 2, 3, 4, 5, 6, 7],
    },
];

const ERR_CASES: &[ErrCase] = &[
    // 空轴：前导/尾随/重复分隔符、纯空白轴。注意 "" 本身是零维成功样本。
    ErrCase {
        text: ",",
        axis: Some(0),
        code: "empty_axis",
        kind: ShapeParseErrorKind::EmptyAxis,
    },
    ErrCase {
        text: ",2",
        axis: Some(0),
        code: "empty_axis",
        kind: ShapeParseErrorKind::EmptyAxis,
    },
    ErrCase {
        text: "2,",
        axis: Some(1),
        code: "empty_axis",
        kind: ShapeParseErrorKind::EmptyAxis,
    },
    ErrCase {
        text: "2,,3",
        axis: Some(1),
        code: "empty_axis",
        kind: ShapeParseErrorKind::EmptyAxis,
    },
    ErrCase {
        text: "2,3,",
        axis: Some(2),
        code: "empty_axis",
        kind: ShapeParseErrorKind::EmptyAxis,
    },
    ErrCase {
        text: "2, ,3",
        axis: Some(1),
        code: "empty_axis",
        kind: ShapeParseErrorKind::EmptyAxis,
    },
    // 前导零：严格规范形态拒绝；"0" 是合法零长轴，不在此列。
    ErrCase {
        text: "01",
        axis: Some(0),
        code: "leading_zero",
        kind: ShapeParseErrorKind::LeadingZero,
    },
    ErrCase {
        text: "00",
        axis: Some(0),
        code: "leading_zero",
        kind: ShapeParseErrorKind::LeadingZero,
    },
    ErrCase {
        text: "007",
        axis: Some(0),
        code: "leading_zero",
        kind: ShapeParseErrorKind::LeadingZero,
    },
    ErrCase {
        text: "2,03",
        axis: Some(1),
        code: "leading_zero",
        kind: ShapeParseErrorKind::LeadingZero,
    },
    ErrCase {
        text: "1,00,3",
        axis: Some(1),
        code: "leading_zero",
        kind: ShapeParseErrorKind::LeadingZero,
    },
    // 非法分隔符 / 非法字符：错误定位到包含该字符的轴。
    ErrCase {
        text: "2;3",
        axis: Some(0),
        code: "invalid_character",
        kind: ShapeParseErrorKind::InvalidCharacter,
    },
    ErrCase {
        text: "2,3;4",
        axis: Some(1),
        code: "invalid_character",
        kind: ShapeParseErrorKind::InvalidCharacter,
    },
    ErrCase {
        text: "2:3",
        axis: Some(0),
        code: "invalid_character",
        kind: ShapeParseErrorKind::InvalidCharacter,
    },
    ErrCase {
        text: "2x3",
        axis: Some(0),
        code: "invalid_character",
        kind: ShapeParseErrorKind::InvalidCharacter,
    },
    ErrCase {
        text: "2×3",
        axis: Some(0),
        code: "invalid_character",
        kind: ShapeParseErrorKind::InvalidCharacter,
    },
    ErrCase {
        text: "2|3",
        axis: Some(0),
        code: "invalid_character",
        kind: ShapeParseErrorKind::InvalidCharacter,
    },
    ErrCase {
        text: "+2",
        axis: Some(0),
        code: "invalid_character",
        kind: ShapeParseErrorKind::InvalidCharacter,
    },
    ErrCase {
        text: "-1",
        axis: Some(0),
        code: "invalid_character",
        kind: ShapeParseErrorKind::InvalidCharacter,
    },
    ErrCase {
        text: "1_000",
        axis: Some(0),
        code: "invalid_character",
        kind: ShapeParseErrorKind::InvalidCharacter,
    },
    ErrCase {
        text: "1.5",
        axis: Some(0),
        code: "invalid_character",
        kind: ShapeParseErrorKind::InvalidCharacter,
    },
    ErrCase {
        text: "1 2",
        axis: Some(0),
        code: "invalid_character",
        kind: ShapeParseErrorKind::InvalidCharacter,
    },
    ErrCase {
        text: "１２",
        axis: Some(0),
        code: "invalid_character",
        kind: ShapeParseErrorKind::InvalidCharacter,
    },
    // 越界整数：超过 usize（即 ndarray 的 Ix）。
    ErrCase {
        text: "18446744073709551616",
        axis: Some(0),
        code: "integer_overflow",
        kind: ShapeParseErrorKind::IntegerOverflow,
    },
    ErrCase {
        text: "1,18446744073709551616",
        axis: Some(1),
        code: "integer_overflow",
        kind: ShapeParseErrorKind::IntegerOverflow,
    },
    ErrCase {
        text: "999999999999999999999999999999999999999999",
        axis: Some(0),
        code: "integer_overflow",
        kind: ShapeParseErrorKind::IntegerOverflow,
    },
];

#[test]
fn uid416_success_samples_match_independent_dimension_list()
{
    for case in OK_CASES {
        let shape =
            parse_shape_text(case.text).unwrap_or_else(|e| panic!("expected success for {:?}, got {e}", case.text));
        assert_eq!(
            shape.slice(),
            case.dims,
            "text {:?} produced {:?}, expected independent list {:?}",
            case.text,
            shape.slice(),
            case.dims,
        );
        assert_eq!(shape.ndim(), case.dims.len());
        // The short root alias and the shape_parse compatibility path agree.
        assert_eq!(parse_shape(case.text).unwrap().slice(), case.dims);
        assert_eq!(compat_parse_shape(case.text).unwrap().slice(), case.dims);
    }
}

#[test]
fn uid416_zero_dimensional_and_zero_length_axis_remain_distinct()
{
    // 零维：rank 0，切片为空；可构造零维动态数组且只有一个元素。
    let scalar = parse_shape_text("").unwrap();
    assert_eq!(scalar.ndim(), 0);
    assert!(scalar.slice().is_empty());
    let scalar_arr = ArrayD::<f64>::zeros(scalar.clone());
    assert_eq!(scalar_arr.len(), 1);
    assert!(!scalar_arr.is_empty());
    assert_eq!(scalar_arr.shape(), &[] as &[usize]);

    // 显式空包装同样是零维。
    for text in ["()", "[]"] {
        let d = parse_shape_text(text).unwrap();
        assert_eq!(d.ndim(), 0, "wrapper {text:?} must stay rank 0");
        assert_eq!(d.slice(), &[] as &[usize]);
    }

    // 零长轴：rank 1，长度为 0；数组为空。与零维身份严格不同。
    let empty_axis = parse_shape_text("0").unwrap();
    assert_eq!(empty_axis.ndim(), 1);
    assert_eq!(empty_axis.slice(), &[0]);
    let empty_arr = ArrayD::<f64>::zeros(empty_axis.clone());
    assert_eq!(empty_arr.shape(), &[0]);
    assert!(empty_arr.is_empty());
    assert_eq!(empty_arr.len(), 0);

    // 两个方向的不等式都成立：零维 != 零长轴。
    assert_ne!(scalar.slice(), empty_axis.slice());
    assert_eq!(IxDyn::from_slice(&[]).unwrap().slice(), &[]);
    assert_eq!(IxDyn::from_slice(&[0]).unwrap().slice(), &[0]);
}

#[test]
fn uid416_error_samples_report_axis_and_stable_category()
{
    for case in ERR_CASES {
        let err = parse_shape_text(case.text).expect_err(&format!("expected error for {:?}", case.text));
        assert_eq!(
            err.axis(),
            case.axis,
            "text {:?}: axis mismatch (error: {err})",
            case.text,
        );
        assert_eq!(
            err.kind(),
            case.kind,
            "text {:?}: kind mismatch (error: {err})",
            case.text,
        );
        assert_eq!(
            err.code(),
            case.code,
            "text {:?}: code mismatch (error: {err})",
            case.text,
        );
        // Accessor aliases and the Display contract stay consistent and are
        // English/stable (the code is embedded verbatim).
        assert_eq!(err.axis_index(), err.axis());
        assert!(err.to_string().contains(case.code));
        assert!(err.offset().is_some(), "axis error must carry an offset");
        assert!(err.token().is_some(), "axis error must carry token data");
        // Errors are value-equality comparable and implement the std Error trait.
        let err2 = parse_shape_text(case.text).unwrap_err();
        assert_eq!(err, err2);
        let _: &dyn std::error::Error = &err;
    }
}

#[test]
fn uid416_leading_zero_lenient_dialect_accepts_canonical_value()
{
    let strict = parse_shape_text("01").unwrap_err();
    assert_eq!(strict.kind(), ShapeParseErrorKind::LeadingZero);
    assert_eq!(strict.axis(), Some(0));

    let lenient = parse_shape_lenient("01").unwrap();
    assert_eq!(lenient.slice(), &[1]);
    assert_eq!(parse_shape_lenient("2,03").unwrap().slice(), &[2, 3]);

    // The single canonical zero remains accepted by both dialects.
    assert_eq!(parse_shape_text("0").unwrap().slice(), &[0]);
    assert_eq!(parse_shape_lenient("0").unwrap().slice(), &[0]);
}

#[test]
fn uid416_from_str_entry_point_matches_function()
{
    let dyn_from_str: IxDyn = "2,3".parse().unwrap();
    assert_eq!(dyn_from_str.slice(), &[2, 3]);
    let scalar_from_str: IxDyn = "".parse().unwrap();
    assert_eq!(scalar_from_str.slice(), &[] as &[usize]);
    let err: ndarray::ShapeParseError = "bad".parse::<IxDyn>().unwrap_err();
    assert_eq!(err.kind(), ShapeParseErrorKind::InvalidCharacter);
    assert_eq!(err.axis(), Some(0));
}

#[test]
fn uid416_fixed_rank_entry_points_keep_working_and_rank_checks()
{
    // Existing fixed-rank construction is untouched.
    let m = Array2::<f64>::zeros((2, 3));
    assert_eq!(m.shape(), &[2, 3]);
    assert_eq!(m.raw_dim(), Ix2(2, 3));
    let v = ndarray::Array1::<f64>::zeros(5);
    assert_eq!(v.shape(), &[5]);
    assert_eq!(v.raw_dim(), ndarray::Ix1(5));
    let s = Array0::<f64>::zeros(Ix0());
    assert_eq!(s.shape(), &[] as &[usize]);
    assert_eq!(s.raw_dim().ndim(), 0);

    // The new parser can target fixed ranks via Dimension::from_slice.
    let two: Ix2 = parse_shape_as("2,3").unwrap();
    assert_eq!(two, Ix2(2, 3));
    let zero: Ix0 = parse_shape_as("").unwrap();
    assert_eq!(zero, Ix0());
    let one: ndarray::Ix1 = parse_shape_as("7").unwrap();
    assert_eq!(one, ndarray::Ix1(7));

    let rank_err = parse_shape_as::<Ix2>("2").unwrap_err();
    assert_eq!(rank_err.kind(), ShapeParseErrorKind::RankMismatch);
    let rank_err2 = parse_shape_as::<Ix0>("0").unwrap_err();
    assert_eq!(rank_err2.kind(), ShapeParseErrorKind::RankMismatch);

    // Parsed fixed-rank shapes construct arrays exactly like tuple shapes.
    let from_text = Array2::<f32>::zeros(two);
    let from_tuple = Array2::<f32>::zeros((2, 3));
    assert_eq!(from_text.shape(), from_tuple.shape());
    assert_eq!(from_text.len(), from_tuple.len());
}

#[test]
fn uid416_failed_parse_is_side_effect_free_and_retryable()
{
    let parser = ShapeTextParser::new();

    // Each illegal axis returns the same deterministic error every time.
    for case in ERR_CASES {
        let first = parser.parse(case.text).unwrap_err();
        let second = parser.parse(case.text).unwrap_err();
        assert_eq!(first, second);
        assert_eq!(first.axis(), case.axis);
        assert_eq!(first.code(), case.code);
    }

    // Correct the text and retry through the SAME parser: no consumed input
    // and no residual conversion state.
    let retries: &[(&str, &str, &[usize])] = &[
        ("2;3", "2,3", &[2, 3]),
        ("2,,3", "2,3", &[2, 3]),
        ("01", "1", &[1]),
        ("2,03", "2,3", &[2, 3]),
        ("18446744073709551616", "18446744073709551615", &[usize::MAX]),
        ("2,", "2,0", &[2, 0]),
    ];
    for (bad, fixed, expected) in retries {
        assert!(parser.parse(bad).is_err(), "bad sample {bad:?} must fail");
        let ok = parser
            .parse(fixed)
            .unwrap_or_else(|e| panic!("retry {fixed:?} failed: {e}"));
        assert_eq!(ok.slice(), *expected, "retry after {bad:?} -> {fixed:?}");
        // A subsequent call with the original bad text still fails identically.
        assert!(parser.parse(bad).is_err());
        // And the good result is still reproducible.
        assert_eq!(parser.parse(fixed).unwrap().slice(), *expected);
    }

    // Pure-function upper-layer retry loop over a sequence of candidate texts.
    let candidates = ["2;3", "2,3", "01", "1,2", "999999999999999999999999", "4,5"];
    let mut recovered: Vec<Vec<usize>> = Vec::new();
    for text in candidates {
        match parse_shape_text(text) {
            Ok(d) => recovered.push(d.slice().to_vec()),
            Err(_) => {
                // Upper layer would ask the user/orchestrator for corrected
                // text; here we simulate the immediate canonical correction.
                let corrected = match text {
                    "2;3" => "2,3",
                    "01" => "1",
                    _ => continue,
                };
                recovered.push(parse_shape_text(corrected).unwrap().slice().to_vec());
            }
        }
    }
    assert_eq!(recovered, vec![vec![2, 3], vec![2, 3], vec![1], vec![1, 2], vec![4, 5]]);
}

#[test]
fn uid416_parsed_shapes_drive_array_construction_like_dimension_lists()
{
    for case in OK_CASES {
        let dim = parse_shape_text(case.text).unwrap();
        let arr = ArrayD::<i32>::zeros(dim.clone());
        assert_eq!(arr.shape(), case.dims);
        let expected_len: usize = case.dims.iter().product();
        assert_eq!(arr.len(), expected_len);
        // The parsed dimension is accepted by the dynamic-shape constructor
        // API exactly like an independent slice.
        let via_slice = ArrayD::<i32>::zeros(IxDyn(case.dims));
        assert_eq!(arr.shape(), via_slice.shape());
    }
}

#[test]
fn uid416_dimension_list_and_root_exports_are_consistent()
{
    // The list-level entry point returns the independent dimension list directly.
    assert_eq!(parse_dimension_list("2,3").unwrap(), vec![2usize, 3]);
    assert_eq!(parse_dimension_list("").unwrap(), Vec::<usize>::new());
    assert_eq!(parse_dimension_list("0").unwrap(), vec![0]);
    assert_eq!(
        parse_dimension_list("1,0,2").unwrap(),
        vec![1usize, 0, 2],
    );

    // The crate-root re-export of the primary parser is the same conversion.
    for text in ["", "0", "2,3", "(2, 3)", "10,20,30"] {
        let via_root = root_parse_shape_text(text).unwrap();
        let via_module = ndarray::shape_text::parse_shape_text(text).unwrap();
        assert_eq!(via_root.slice(), via_module.slice());
        assert_eq!(via_root.slice(), parse_dimension_list(text).unwrap().as_slice());
    }

    // The shape_parse compatibility path exposes the list API as well.
    assert_eq!(
        ndarray::shape_parse::parse_dimension_list("2,3").unwrap(),
        vec![2, 3],
    );
}

#[test]
fn uid416_error_codes_are_stable_across_repeated_runs()
{
    // Explicit stability assertions on the identifier surface.
    assert_eq!(ShapeParseErrorKind::EmptyAxis.code(), "empty_axis");
    assert_eq!(ShapeParseErrorKind::LeadingZero.code(), "leading_zero");
    assert_eq!(ShapeParseErrorKind::InvalidCharacter.code(), "invalid_character");
    assert_eq!(ShapeParseErrorKind::IntegerOverflow.code(), "integer_overflow");
    assert_eq!(ShapeParseErrorKind::RankMismatch.code(), "rank_mismatch");
}
