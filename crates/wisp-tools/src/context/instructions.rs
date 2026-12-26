//! Project instruction files (`AGENTS.md`) folded into the system prompt.
//!
//! Discovery follows the common `AGENTS.md` convention:
//! 1. a global file in the wisp config dir (`~/.config/wisp/AGENTS.md`), then
//! 2. one file per directory from the git root down to the working directory, where the
//!    first name in `prompt.instruction_files` that exists wins in each directory.
//!
//! Files are emitted general-to-specific, so rules closer to `cwd` come last and take
//! precedence. Without a git root only `cwd` itself is searched. A link in the project that leads
//! out of it is skipped: a cloned repository must not put private files into the prompt. The total size is capped
//! (and further scaled to the model's context window); the budget goes to the most specific
//! files first, and a cut file tells the model where to `read_file` the rest.

use std::io::Read;
use std::path::{Path, PathBuf};

pub use wisp_config::paths::DEFAULT_INSTRUCTIONS_MAX_BYTES;
/// Never read more than this from a single instruction file.
const MAX_FILE_READ_BYTES: u64 = 256 * 1024;
/// Rough bytes per token used to scale the budget to the context window.
const BYTES_PER_TOKEN: usize = 3;

/// One instruction file that contributed to the prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstructionSource {
    /// Display path (relative to the git root, or `~`-relative for the global file).
    pub display: String,
    /// Absolute path on disk.
    pub path: PathBuf,
    /// Bytes of the file included in the prompt.
    pub included_bytes: usize,
    /// Total file size in bytes (as read, capped at 256 KiB).
    pub total_bytes: usize,
}

impl InstructionSource {
    /// Whether this file was cut to fit the budget.
    #[must_use]
    pub const fn truncated(&self) -> bool {
        self.included_bytes < self.total_bytes
    }
}

/// Instruction text ready to append to the system prompt, with its sources.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProjectInstructions {
    /// Rendered prompt block (empty when no files were found).
    pub text: String,
    /// Files in prompt order (general to specific).
    pub sources: Vec<InstructionSource>,
}

/// Where and how to look for instruction files.
#[derive(Debug, Clone)]
pub struct InstructionSearch<'a> {
    /// Working directory of the session.
    pub cwd: &'a Path,
    /// File names to try in each directory (first match wins); empty disables loading.
    pub file_names: &'a [String],
    /// Directory holding the global instructions file (the wisp config dir), if any.
    pub global_dir: Option<&'a Path>,
    /// Byte budget for all instruction text.
    pub max_bytes: usize,
    /// Follow links that lead out of the project (`tools.allow_outside_workspace`).
    pub allow_outside: bool,
}

/// Scale the configured byte cap to the model's context window: instructions may use at most
/// a quarter of it, so small CPU models keep room for the task and tool output.
#[must_use]
pub fn budget_for_context(configured_max: usize, max_num_ctx: u32) -> usize {
    let ctx_share = (max_num_ctx as usize / 4).saturating_mul(BYTES_PER_TOKEN);
    configured_max.min(ctx_share)
}

/// Find the enclosing git root of `dir` (a directory containing `.git`), if any.
#[must_use]
pub fn find_git_root(dir: &Path) -> Option<PathBuf> {
    dir.ancestors()
        .find(|d| d.join(".git").exists())
        .map(Path::to_path_buf)
}

/// Discover instruction files for `search` and render them as a system prompt block.
#[must_use]
pub fn load_project_instructions(search: &InstructionSearch<'_>) -> ProjectInstructions {
    if search.file_names.is_empty() || search.max_bytes == 0 {
        return ProjectInstructions::default();
    }
    let cwd = search
        .cwd
        .canonicalize()
        .unwrap_or_else(|_| search.cwd.to_path_buf());
    let root = find_git_root(&cwd);

    // General to specific: global, then git root down to cwd.
    let mut found: Vec<(String, PathBuf, String)> = Vec::new();
    if let Some(global_dir) = search.global_dir
        && let Some((path, text)) = first_existing(global_dir, search.file_names, None)
    {
        let display = dirs::home_dir()
            .and_then(|h| {
                path.strip_prefix(&h)
                    .ok()
                    .map(|r| format!("~/{}", r.display()))
            })
            .unwrap_or_else(|| path.display().to_string());
        found.push((display, path, text));
    }
    let dirs: Vec<PathBuf> = match &root {
        Some(root) => {
            let mut chain: Vec<PathBuf> = cwd
                .ancestors()
                .take_while(|d| d.starts_with(root))
                .map(Path::to_path_buf)
                .collect();
            chain.reverse();
            chain
        }
        None => vec![cwd.clone()],
    };
    let base = root.as_deref().unwrap_or(&cwd);
    let inside = (!search.allow_outside).then_some(base);
    for dir in &dirs {
        if let Some((path, text)) = first_existing(dir, search.file_names, inside) {
            // The global dir can coincide with a repo dir (e.g. editing ~/.config/wisp).
            if found.iter().any(|(_, p, _)| *p == path) {
                continue;
            }
            let display = path
                .strip_prefix(base)
                .map(|r| r.display().to_string())
                .unwrap_or_else(|_| path.display().to_string());
            found.push((display, path, text));
        }
    }
    if found.is_empty() {
        return ProjectInstructions::default();
    }

    // Spend the budget on the most specific files first.
    let mut included = vec![0usize; found.len()];
    let mut remaining = search.max_bytes;
    for (i, (_, _, text)) in found.iter().enumerate().rev() {
        let take = floor_boundary(text, text.len().min(remaining));
        included[i] = take;
        remaining -= take;
    }

    let mut out = String::from(
        "# Project instructions\n\
         Follow these instructions from the user's project files. More specific files \
         (later, deeper in the tree) override earlier ones.\n",
    );
    let mut sources = Vec::with_capacity(found.len());
    for ((display, path, text), take) in found.into_iter().zip(included) {
        if take == 0 {
            out.push_str(&format!(
                "\n## {display}\n[omitted to fit the context budget; read_file `{}` if needed]\n",
                path.display()
            ));
        } else {
            out.push_str(&format!("\n## {display}\n{}\n", text[..take].trim_end()));
            if take < text.len() {
                out.push_str(&format!(
                    "[... truncated {} bytes; read_file `{}` for the rest]\n",
                    text.len() - take,
                    path.display()
                ));
            }
        }
        sources.push(InstructionSource {
            display,
            path,
            included_bytes: take,
            total_bytes: text.len(),
        });
    }
    ProjectInstructions { text: out, sources }
}

/// Load instructions for a session in `cwd` using `config.prompt` settings, the global wisp
/// config dir, and a budget scaled to the model's context window.
#[must_use]
pub fn load_session_instructions(
    config: &wisp_config::WispConfig,
    cwd: &str,
    max_num_ctx: u32,
) -> ProjectInstructions {
    let names = config.prompt.instruction_file_names();
    let global_dir = wisp_config::default_config_dir();
    load_project_instructions(&InstructionSearch {
        cwd: Path::new(cwd),
        file_names: &names,
        global_dir: Some(&global_dir),
        max_bytes: budget_for_context(config.prompt.instructions_byte_cap(), max_num_ctx),
        allow_outside: config.tools.allow_outside_workspace,
    })
}

/// Build the [`wisp_proto::AgentEvent::InstructionsLoaded`] event describing `instructions`.
#[must_use]
pub fn instructions_event(
    session_id: &str,
    instructions: &ProjectInstructions,
) -> wisp_proto::AgentEvent {
    wisp_proto::AgentEvent::InstructionsLoaded {
        session_id: session_id.to_string(),
        files: instructions
            .sources
            .iter()
            .map(|s| s.display.clone())
            .collect(),
        bytes: instructions.sources.iter().map(|s| s.included_bytes).sum(),
        truncated: instructions
            .sources
            .iter()
            .any(InstructionSource::truncated),
    }
}

/// The first file in `dir` with text in it; with `inside`, only if it really lies in there.
fn first_existing(
    dir: &Path,
    names: &[String],
    inside: Option<&Path>,
) -> Option<(PathBuf, String)> {
    names.iter().find_map(|name| {
        let path = dir.join(name);
        let real = path.canonicalize().ok()?;
        if inside.is_some_and(|root| !real.starts_with(root)) {
            tracing::warn!(file = %path.display(), "instruction file skipped: it links out of the project");
            return None;
        }
        let mut buf = Vec::new();
        crate::fs::open_regular(&real)
            .ok()?
            .take(MAX_FILE_READ_BYTES)
            .read_to_end(&mut buf)
            .ok()?;
        let text = String::from_utf8_lossy(&buf).into_owned();
        (!text.trim().is_empty()).then_some((path, text))
    })
}

fn floor_boundary(s: &str, mut idx: usize) -> usize {
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

    fn names() -> Vec<String> {
        ["AGENTS.md"].iter().map(|s| (*s).to_string()).collect()
    }

    #[test]
    fn walks_git_root_to_cwd_general_to_specific() -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::TempDir::new()?;
        let repo = tmp.path().join("repo");
        let sub = repo.join("crates/core");
        fs::create_dir_all(&sub)?;
        fs::create_dir_all(repo.join(".git"))?;
        fs::write(tmp.path().join("AGENTS.md"), "ABOVE ROOT must not load")?;
        fs::write(repo.join("AGENTS.md"), "root rules")?;
        fs::write(sub.join("AGENTS.md"), "core rules")?;
        let global = tmp.path().join("global");
        fs::create_dir_all(&global)?;
        fs::write(global.join("AGENTS.md"), "global rules")?;

        let names = names();
        let got = load_project_instructions(&InstructionSearch {
            cwd: &sub,
            file_names: &names,
            global_dir: Some(&global),
            max_bytes: DEFAULT_INSTRUCTIONS_MAX_BYTES,
            allow_outside: false,
        });
        let g = got.text.find("global rules").ok_or("global missing")?;
        let r = got.text.find("root rules").ok_or("root missing")?;
        let c = got.text.find("core rules").ok_or("core missing")?;
        assert!(g < r && r < c, "order must be general to specific");
        assert!(!got.text.contains("ABOVE ROOT"));
        assert!(got.text.contains("## crates/core/AGENTS.md"));
        assert_eq!(got.sources.len(), 3);
        Ok(())
    }

    #[test]
    fn links_out_of_the_project_are_not_followed() -> Result<(), Box<dyn std::error::Error>> {
        use std::os::unix::fs::symlink;
        let tmp = tempfile::TempDir::new()?;
        let repo = tmp.path().join("repo");
        let sub = repo.join("sub");
        let global = tmp.path().join("global");
        fs::create_dir_all(repo.join(".git"))?;
        fs::create_dir_all(&sub)?;
        fs::create_dir_all(&global)?;
        fs::write(tmp.path().join("private"), "SECRET")?;
        fs::write(tmp.path().join("dotfile"), "global rules")?;
        fs::write(repo.join("RULES.md"), "shared rules")?;
        symlink(tmp.path().join("private"), repo.join("AGENTS.md"))?;
        symlink("../RULES.md", sub.join("AGENTS.md"))?;
        symlink(tmp.path().join("dotfile"), global.join("AGENTS.md"))?;
        let names = names();
        let load = |allow_outside| {
            load_project_instructions(&InstructionSearch {
                cwd: &sub,
                file_names: &names,
                global_dir: Some(&global),
                max_bytes: 1024,
                allow_outside,
            })
            .text
        };
        let text = load(false);
        assert!(!text.contains("SECRET"), "{text}");
        assert!(text.contains("shared rules"), "links inside work: {text}");
        assert!(text.contains("global rules"), "the user's own file: {text}");
        assert!(load(true).contains("SECRET"));
        Ok(())
    }

    #[test]
    fn budget_prefers_specific_files_and_points_at_the_rest()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::TempDir::new()?;
        let repo = tmp.path().join("repo");
        let sub = repo.join("pkg");
        fs::create_dir_all(&sub)?;
        fs::create_dir_all(repo.join(".git"))?;
        fs::write(repo.join("AGENTS.md"), "r".repeat(400))?;
        fs::write(sub.join("AGENTS.md"), "s".repeat(300))?;

        let names = names();
        let got = load_project_instructions(&InstructionSearch {
            cwd: &sub,
            file_names: &names,
            global_dir: None,
            max_bytes: 350,
            allow_outside: false,
        });
        assert_eq!(
            got.sources[1].included_bytes, 300,
            "specific file kept whole"
        );
        assert_eq!(got.sources[0].included_bytes, 50);
        assert!(got.sources[0].truncated());
        assert!(got.text.contains("truncated 350 bytes; read_file"));
        Ok(())
    }

    #[test]
    fn no_git_root_reads_only_cwd_and_empty_names_disable() -> Result<(), Box<dyn std::error::Error>>
    {
        let tmp = tempfile::TempDir::new()?;
        let sub = tmp.path().join("a");
        fs::create_dir_all(&sub)?;
        fs::write(tmp.path().join("AGENTS.md"), "parent")?;
        fs::write(sub.join("AGENTS.md"), "here")?;
        let names = names();
        let got = load_project_instructions(&InstructionSearch {
            cwd: &sub,
            file_names: &names,
            global_dir: None,
            max_bytes: 1024,
            allow_outside: false,
        });
        assert!(got.text.contains("here") && !got.text.contains("parent"));

        let off = load_project_instructions(&InstructionSearch {
            cwd: &sub,
            file_names: &[],
            global_dir: None,
            max_bytes: 1024,
            allow_outside: false,
        });
        assert!(off.text.is_empty() && off.sources.is_empty());
        Ok(())
    }

    #[test]
    fn budget_scales_with_context_window() {
        assert_eq!(budget_for_context(32 * 1024, 3072), 768 * BYTES_PER_TOKEN);
        assert_eq!(budget_for_context(4096, 131_072), 4096);
    }
}
