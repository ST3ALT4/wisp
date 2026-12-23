use demo::{parse_pairs, ParseError};

#[test]
fn good_input() {
    let want = vec![("a".to_string(), 1), ("b c".to_string(), 2)];
    assert_eq!(parse_pairs("a = 1\n\n b c=2\n"), Ok(want));
    assert_eq!(parse_pairs(""), Ok(vec![]));
}

#[test]
fn bad_input() {
    assert_eq!(parse_pairs("a=1\n\nb"), Err(ParseError::MissingEquals { line: 3 }));
    assert_eq!(parse_pairs("a=x"), Err(ParseError::BadNumber { line: 1 }));
    assert_eq!(parse_pairs("a=-1"), Err(ParseError::BadNumber { line: 1 }));
    let err: Box<dyn std::error::Error> = Box::new(ParseError::BadNumber { line: 1 });
    assert!(!err.to_string().is_empty());
}
