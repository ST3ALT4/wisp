//! Reads from a GGUF header how much memory a model's context takes.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

/// Longer names or more values than this mean a damaged file.
const MAX_KEY_BYTES: u64 = 4096;
const MAX_ENTRIES: u64 = 100_000;
/// Per-layer lists are kept up to this length; longer ones (the vocabulary) are skipped.
const MAX_LIST: u64 = 4096;
/// Tokens a sliding-window layer keeps on top of its window (llama-server's default `-ub`).
const WINDOW_EXTRA: u64 = 512;

/// Context memory (MiB) of the model at `path` for `ctx` tokens with the given cache types.
/// `None` when the header does not tell.
pub(super) fn context_mib(
    path: &Path,
    ctx: u32,
    type_k: Option<&str>,
    type_v: Option<&str>,
) -> Option<u64> {
    context_mib_of(&read_numbers(path)?, ctx, type_k, type_v)
}

/// Memory (MiB) of 1024 tokens in a long context, from the same header values.
#[allow(clippy::cast_precision_loss)]
pub(crate) fn context_mib_per_1k(
    meta: &Numbers,
    type_k: Option<&str>,
    type_v: Option<&str>,
) -> Option<f32> {
    let mib = context_mib_of(meta, 32768, type_k, type_v)?;
    Some(mib as f32 / 32.0)
}

/// Whole numbers by key, without the architecture in front.
pub(crate) type Numbers = HashMap<String, Vec<u64>>;

fn context_mib_of(
    meta: &Numbers,
    ctx: u32,
    type_k: Option<&str>,
    type_v: Option<&str>,
) -> Option<u64> {
    let one = |key: &str| meta.get(key).and_then(|v| v.first().copied());
    let layers = one("block_count")?;
    let heads = one("attention.head_count")?.max(1);
    let per_head = one("embedding_length")? / heads;
    let key_len = one("attention.key_length").unwrap_or(per_head);
    let value_len = one("attention.value_length").unwrap_or(per_head);
    let kv_heads = meta.get("attention.head_count_kv");
    // Hybrid models keep a growing cache only for every n-th layer.
    let interval = one("full_attention_interval").unwrap_or(1).max(1);
    let window = one("attention.sliding_window").filter(|w| *w > 0);

    let mut cells = 0u64;
    for layer in 0..layers.min(MAX_LIST) {
        if (layer + 1) % interval != 0 {
            continue;
        }
        let at = usize::try_from(layer).ok()?;
        let heads_kv = kv_heads.map_or(heads, |v| {
            v.get(at).or_else(|| v.last()).copied().unwrap_or(heads)
        });
        // Which layers use the window is often not in the file: count every second one.
        let tokens = match window {
            Some(w) if layer % 2 == 0 => u64::from(ctx).min(w.saturating_add(WINDOW_EXTRA)),
            _ => u64::from(ctx),
        };
        cells = cells.saturating_add(heads_kv.saturating_mul(tokens));
    }
    // In bits, since quantized caches use fractions of a byte.
    let bits = key_len
        .saturating_mul(type_bits_x2(type_k))
        .saturating_add(value_len.saturating_mul(type_bits_x2(type_v)));
    Some(cells.saturating_mul(bits) / (2 * 8 * 1024 * 1024))
}

/// Twice the bits per value of a cache type (block headers of quantized types included).
fn type_bits_x2(cache_type: Option<&str>) -> u64 {
    match cache_type.unwrap_or("f16") {
        "f32" => 64,
        "q8_0" => 17,
        "q5_1" => 12,
        "q5_0" => 11,
        "q4_1" => 10,
        "q4_0" => 9,
        _ => 32,
    }
}

/// Whole numbers in the header of the model at `path`.
pub(super) fn read_numbers(path: &Path) -> Option<Numbers> {
    let mut file = BufReader::new(File::open(path).ok()?);
    if read::<4>(&mut file)? != *b"GGUF" || u32::from_le_bytes(read(&mut file)?) < 2 {
        return None;
    }
    let _tensors = read::<8>(&mut file)?;
    let entries = u64::from_le_bytes(read(&mut file)?);
    let mut found = HashMap::new();
    for _ in 0..entries.min(MAX_ENTRIES) {
        let len = u64::from_le_bytes(read(&mut file)?);
        if len > MAX_KEY_BYTES {
            return None;
        }
        let mut key = vec![0; usize::try_from(len).ok()?];
        file.read_exact(&mut key).ok()?;
        let key = String::from_utf8(key).ok()?;
        // The vocabulary is long and follows what is needed.
        if key.starts_with("tokenizer.") && found.contains_key("block_count") {
            break;
        }
        let kind = u32::from_le_bytes(read(&mut file)?);
        let numbers = if kind == 9 {
            let kind = u32::from_le_bytes(read(&mut file)?);
            let count = u64::from_le_bytes(read(&mut file)?);
            let mut list = Vec::new();
            for _ in 0..count {
                let value = read_value(&mut file, kind)?;
                if count <= MAX_LIST {
                    list.extend(value);
                }
            }
            list
        } else {
            read_value(&mut file, kind)?.into_iter().collect()
        };
        if let Some((_, name)) = key.split_once('.')
            && !numbers.is_empty()
        {
            found.insert(name.to_string(), numbers);
        }
    }
    Some(found)
}

fn read<const N: usize>(file: &mut impl Read) -> Option<[u8; N]> {
    let mut bytes = [0; N];
    file.read_exact(&mut bytes).ok()?;
    Some(bytes)
}

/// Read one value: outer `None` = damaged, inner `None` = not a whole number.
fn read_value(file: &mut BufReader<File>, kind: u32) -> Option<Option<u64>> {
    let size = match kind {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        8 => {
            let len = i64::try_from(u64::from_le_bytes(read(file)?)).ok()?;
            file.seek_relative(len).ok()?;
            return Some(None);
        }
        _ => return None,
    };
    let mut bytes = [0; 8];
    file.read_exact(&mut bytes[..size]).ok()?;
    let whole = !matches!(kind, 6 | 7 | 12);
    Some(whole.then(|| u64::from_le_bytes(bytes)))
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// A GGUF header with these `u32` values, and `len` bytes long.
    pub(in crate::llamacpp) fn write_model(
        path: &Path,
        values: &[(&str, u32)],
        len: u64,
    ) -> std::io::Result<()> {
        let mut out = b"GGUF".to_vec();
        out.extend(3u32.to_le_bytes());
        out.extend(0u64.to_le_bytes());
        out.extend((values.len() as u64 + 1).to_le_bytes());
        let text = |out: &mut Vec<u8>, s: &str| {
            out.extend((s.len() as u64).to_le_bytes());
            out.extend(s.as_bytes());
        };
        text(&mut out, "general.architecture");
        out.extend(8u32.to_le_bytes());
        text(&mut out, "x");
        for (key, value) in values {
            text(&mut out, &format!("x.{key}"));
            out.extend(4u32.to_le_bytes());
            out.extend(value.to_le_bytes());
        }
        std::fs::write(path, out)?;
        File::options().write(true).open(path)?.set_len(len)
    }

    #[test]
    fn context_memory_matches_llama_server() -> std::io::Result<()> {
        let dir = tempfile::TempDir::new()?;
        let path = dir.path().join("m.gguf");
        // Measured with llama-server: Qwen2.5 Coder 1.5B.
        let plain = [
            ("block_count", 28),
            ("embedding_length", 1536),
            ("attention.head_count", 12),
            ("attention.head_count_kv", 2),
        ];
        write_model(&path, &plain, 4096)?;
        assert_eq!(context_mib(&path, 8192, None, None), Some(224));
        assert_eq!(context_mib(&path, 32768, None, None), Some(896));
        let q8 = Some("q8_0");
        assert_eq!(context_mib(&path, 8192, q8, q8), Some(119));
        // Qwen3.5 2B, where only every fourth layer keeps one.
        let hybrid = [
            ("block_count", 24),
            ("embedding_length", 2048),
            ("attention.head_count", 8),
            ("attention.head_count_kv", 2),
            ("attention.key_length", 256),
            ("attention.value_length", 256),
            ("full_attention_interval", 4),
        ];
        write_model(&path, &hybrid, 4096)?;
        assert_eq!(context_mib(&path, 131_072, None, None), Some(1536));

        std::fs::write(&path, b"GGUF\x03\0\0\0")?;
        assert_eq!(context_mib(&path, 8192, None, None), None);
        Ok(())
    }
}
