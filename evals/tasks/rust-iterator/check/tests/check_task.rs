use std::cell::Cell;

use demo::chunked;

#[test]
fn chunks() {
    let got: Vec<Vec<i32>> = chunked(1..=5, 2).collect();
    assert_eq!(got, vec![vec![1, 2], vec![3, 4], vec![5]]);
    assert_eq!(chunked(0..0, 3).count(), 0);
    assert_eq!(chunked(0..4, 2).count(), 2);
}

#[test]
fn is_lazy() {
    let taken = Cell::new(0);
    let mut it = chunked((0..).inspect(|_| taken.set(taken.get() + 1)), 3);
    assert_eq!(taken.get(), 0);
    assert_eq!(it.next(), Some(vec![0, 1, 2]));
    assert_eq!(taken.get(), 3);
}

#[test]
#[should_panic]
fn zero_panics() {
    let _ = chunked(0..3, 0).next();
}
