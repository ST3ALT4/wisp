//! `wisp trust <path>` SHA-256 script trust registration handler.

use std::path::Path;

use anyhow::Result;
use wisp_core::config::default_trust_path;
use wisp_lua::TrustRegistry;

use crate::output::{CliOutput, TrustReport};

pub(crate) fn cmd_trust(path: &Path, out: &CliOutput) -> Result<()> {
    let reg = TrustRegistry::new(default_trust_path());
    let sha256 = reg.trust_file(path)?;
    out.emit(&TrustReport {
        path: path.display().to_string(),
        sha256,
    })
}
