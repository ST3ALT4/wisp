/// Longest word in the text; the first one if several are equally long.
pub fn longest(text: &str) -> &str {
    let mut best = String::new();
    for word in text.split_whitespace() {
        if word.len() > best.len() {
            best = word.to_string();
        }
    }
    &best
}

/// Appends the sum of the numbers to the list.
pub fn push_sum(numbers: &mut Vec<i64>) {
    let all = &numbers;
    numbers.push(0);
    let last = numbers.len() - 1;
    numbers[last] = all.iter().sum();
}
