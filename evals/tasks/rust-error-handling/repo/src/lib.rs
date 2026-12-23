/// Parse lines such as `apples = 3`.
pub fn parse_pairs(text: &str) -> Vec<(String, u32)> {
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let (key, value) = l.split_once('=').unwrap();
            (key.trim().to_string(), value.trim().parse().unwrap())
        })
        .collect()
}
