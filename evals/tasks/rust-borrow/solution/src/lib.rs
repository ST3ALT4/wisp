/// Longest word in the text; the first one if several are equally long.
pub fn longest(text: &str) -> &str {
    let mut best = "";
    for word in text.split_whitespace() {
        if word.len() > best.len() {
            best = word;
        }
    }
    best
}

/// Appends the sum of the numbers to the list.
pub fn push_sum(numbers: &mut Vec<i64>) {
    let sum = numbers.iter().sum();
    numbers.push(sum);
}
