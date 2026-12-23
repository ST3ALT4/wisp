pub struct Chunked<I> {
    inner: I,
    size: usize,
}

pub fn chunked<I: Iterator>(inner: I, size: usize) -> Chunked<I> {
    assert!(size > 0, "chunk size must not be zero");
    Chunked { inner, size }
}

impl<I: Iterator> Iterator for Chunked<I> {
    type Item = Vec<I::Item>;

    fn next(&mut self) -> Option<Self::Item> {
        let chunk: Vec<_> = self.inner.by_ref().take(self.size).collect();
        (!chunk.is_empty()).then_some(chunk)
    }
}
