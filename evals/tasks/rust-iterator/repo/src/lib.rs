pub struct Chunked<I> {
    inner: I,
    size: usize,
}

pub fn chunked<I: Iterator>(inner: I, size: usize) -> Chunked<I> {
    todo!()
}
