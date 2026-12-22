//! Pure safe Rust SHA-256 trust registry for project-local `.wisp/*.lua` scripts.

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

use crate::LuaRuntimeError;

/// Plain-text registry mapping canonical script paths to trusted SHA-256 digests.
#[derive(Debug, Clone)]
pub struct TrustRegistry {
    registry_path: PathBuf,
}

impl TrustRegistry {
    /// Open or target a trust registry TSV file at `registry_path`.
    #[must_use]
    pub fn new(registry_path: impl Into<PathBuf>) -> Self {
        Self {
            registry_path: registry_path.into(),
        }
    }

    /// Record explicit user trust for `script_path` using its current SHA-256 digest.
    pub fn trust_file(&self, script_path: &Path) -> Result<String, LuaRuntimeError> {
        let canonical = fs::canonicalize(script_path)
            .map_err(|e| LuaRuntimeError::Io(format!("{}: {e}", script_path.display())))?;
        let bytes = fs::read(&canonical)
            .map_err(|e| LuaRuntimeError::Io(format!("{}: {e}", canonical.display())))?;
        let digest = sha256_hex(&bytes);

        let mut entries = self.load_map()?;
        entries.insert(canonical.display().to_string(), digest.clone());
        self.save_map(&entries)?;
        Ok(digest)
    }

    /// Verify that `script_path` matches a trusted digest, returning `UntrustedWorkspaceScript` if not.
    #[cfg(test)]
    pub fn verify_trusted(&self, script_path: &Path) -> Result<(), LuaRuntimeError> {
        self.read_trusted(script_path).map(drop)
    }

    /// Read `script_path` once and return exactly the bytes whose digest was checked, so the
    /// caller runs what was verified rather than re-reading a file that may have changed since.
    pub fn read_trusted(&self, script_path: &Path) -> Result<Vec<u8>, LuaRuntimeError> {
        let canonical = fs::canonicalize(script_path).map_err(|_| {
            LuaRuntimeError::UntrustedWorkspaceScript(script_path.display().to_string())
        })?;
        let bytes = fs::read(&canonical).map_err(|_| {
            LuaRuntimeError::UntrustedWorkspaceScript(canonical.display().to_string())
        })?;
        let digest = sha256_hex(&bytes);

        let entries = self.load_map()?;
        let key = canonical.display().to_string();
        if entries.get(&key).is_some_and(|saved| saved == &digest) {
            Ok(bytes)
        } else {
            Err(LuaRuntimeError::UntrustedWorkspaceScript(key))
        }
    }

    fn load_map(&self) -> Result<BTreeMap<String, String>, LuaRuntimeError> {
        let mut map = BTreeMap::new();
        if !self.registry_path.exists() {
            return Ok(map);
        }
        let file = fs::File::open(&self.registry_path)
            .map_err(|e| LuaRuntimeError::Io(format!("{}: {e}", self.registry_path.display())))?;
        let reader = BufReader::new(file);
        for line_res in reader.lines() {
            let line = line_res.map_err(|e| LuaRuntimeError::Io(e.to_string()))?;
            if let Some((path, digest)) = line.split_once('\t') {
                map.insert(path.trim().to_string(), digest.trim().to_string());
            }
        }
        Ok(map)
    }

    fn save_map(&self, map: &BTreeMap<String, String>) -> Result<(), LuaRuntimeError> {
        if let Some(parent) = self.registry_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| LuaRuntimeError::Io(e.to_string()))?;
        }
        let mut file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&self.registry_path)
            .map_err(|e| LuaRuntimeError::Io(format!("{}: {e}", self.registry_path.display())))?;
        for (path, digest) in map {
            writeln!(file, "{path}\t{digest}").map_err(|e| LuaRuntimeError::Io(e.to_string()))?;
        }
        Ok(())
    }
}

/// Pure safe Rust SHA-256 hex digest (zero external crate dependencies).
#[must_use]
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = data.to_vec();
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0x00);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, word) in chunk.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*word);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut hex = String::with_capacity(64);
    for word in h {
        hex.push_str(&format!("{word:08x}"));
    }
    hex
}

#[cfg(test)]
mod tests {
    use tempfile::TempDir;

    use super::*;

    #[test]
    fn sha256_and_trust_registry_detect_tampering() -> Result<(), Box<dyn std::error::Error>> {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );

        let dir = TempDir::new()?;
        let script = dir.path().join("init.lua");
        fs::write(&script, "wisp.setup({ machine = 'eco' })")?;

        let reg = TrustRegistry::new(dir.path().join("trusted.tsv"));
        assert!(reg.verify_trusted(&script).is_err());

        let _ = reg.trust_file(&script)?;
        reg.verify_trusted(&script)?;

        fs::write(&script, "wisp.setup({ machine = 'max' })")?;
        assert!(reg.verify_trusted(&script).is_err());
        Ok(())
    }
}
