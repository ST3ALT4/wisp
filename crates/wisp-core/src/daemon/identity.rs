//! Which wisp program this is, so a client notices a daemon that an upgrade left behind.

use std::fs::Metadata;
use std::os::unix::fs::MetadataExt;

use wisp_lua::trust::sha256_hex;

/// Name the build of the running program. It changes whenever the program file is replaced, and
/// is the same for every process started from one file. Cheap: it does not read the file.
///
/// A daemon reports its own in [`wisp_proto::RpcPayload::Build`] and
/// [`wisp_proto::DaemonStatus::build`], taken when it started.
#[must_use]
pub fn build_id() -> String {
    // The link in /proc leads to the running file even when another one has taken its place.
    let file = std::fs::metadata("/proc/self/exe")
        .or_else(|_| std::env::current_exe().and_then(std::fs::metadata));
    match file {
        Ok(file) => id_of(&file),
        Err(_) => env!("CARGO_PKG_VERSION").to_string(),
    }
}

fn id_of(file: &Metadata) -> String {
    let file = format!(
        "{}:{}:{}:{}.{}",
        file.dev(),
        file.ino(),
        file.size(),
        file.mtime(),
        file.mtime_nsec()
    );
    let hash = sha256_hex(file.as_bytes());
    let short: String = hash.chars().take(12).collect();
    format!("{}-{short}", env!("CARGO_PKG_VERSION"))
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

    #[test]
    fn a_replaced_program_has_another_id() -> Result<(), Box<dyn std::error::Error>> {
        assert_eq!(build_id(), build_id());
        let dir = tempfile::TempDir::new()?;
        let (program, upgrade) = (dir.path().join("wisp"), dir.path().join("new"));
        fs::write(&program, "one")?;
        fs::write(&upgrade, "two")?;
        let before = id_of(&fs::metadata(&program)?);
        assert_eq!(before, id_of(&fs::metadata(&program)?));
        fs::rename(&upgrade, &program)?;
        assert_ne!(before, id_of(&fs::metadata(&program)?));
        Ok(())
    }
}
