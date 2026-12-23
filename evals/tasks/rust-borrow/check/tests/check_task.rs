use demo::{longest, push_sum};

#[test]
fn behaves() {
    assert_eq!(longest("a bbb cc ddd"), "bbb");
    assert_eq!(longest(""), "");
    let mut v = vec![1, 2, 3];
    push_sum(&mut v);
    assert_eq!(v, [1, 2, 3, 6]);
    let mut empty = vec![];
    push_sum(&mut empty);
    assert_eq!(empty, [0]);
}
