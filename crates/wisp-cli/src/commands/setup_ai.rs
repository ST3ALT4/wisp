//! `wisp config prompt` and `wisp config check`: set wisp up with the user's own cloud AI.
//!
//! wisp never contacts an AI service here. It prints a prompt to paste, and validates the
//! `init.lua` that comes back.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use serde::Serialize;
use wisp_core::build_provider;
use wisp_core::config::{
    BackendConfig, DEFAULT_OLLAMA_URL, WispConfig, default_lua_init_path, support_paths_for_init,
};
use wisp_core::sysprobe::probe_host_for_config;
use wisp_proto::{BackendKind, HostCapabilities};

use crate::client::{build_tokio_runtime, has_no_model, resolve_user_config};
use crate::output::{CliOutput, ConfigCheckReport};

const PROMPT_TEMPLATE: &str = include_str!("../../../../docs/ai_prompt.md");
/// Largest `init.lua` that `config check` reads.
const MAX_CONFIG_BYTES: u64 = 256 * 1024;
/// Most GGUF files listed in the prompt.
const MAX_LISTED_MODELS: usize = 60;
/// Most folders visited while looking for GGUF files.
const MAX_SCANNED_DIRS: usize = 2000;
const MAX_SCAN_DEPTH: usize = 4;

/// What the prompt says about this machine.
#[derive(Debug, Default)]
struct SetupFacts {
    hardware: String,
    /// Programs found on `PATH`.
    programs: Vec<&'static str>,
    /// GGUF files with their size in MiB.
    ggufs: Vec<(PathBuf, u64)>,
    /// Models served by a local Ollama, or `None` when it does not answer.
    ollama: Option<Vec<(String, u64)>>,
}

#[derive(Serialize)]
struct PromptReport<'a> {
    prompt: &'a str,
}

/// Print the prompt on stdout and the next steps on stderr.
pub(crate) fn cmd_prompt(config: &WispConfig, out: &CliOutput) -> Result<()> {
    let home = dirs_home();
    let prompt = render_prompt(&gather_facts(config, home.as_deref())?, home.as_deref());
    if out.as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&PromptReport { prompt: &prompt })?
        );
        return Ok(());
    }
    println!("{prompt}");
    let init = config
        .sandbox
        .init_path
        .clone()
        .unwrap_or_else(default_lua_init_path);
    eprintln!(
        "\nNext:\n  \
         1. Paste the text above into your AI. It lists your hardware and model files; nothing was sent.\n     \
            To copy it: wisp config prompt | wl-copy   (or xclip -selection clipboard)\n  \
         2. Save the Lua it returns as reply.lua, read it, then run: wisp config check reply.lua\n  \
         3. If that passes, move it to {} and run: wisp doctor",
        init.display()
    );
    Ok(())
}

fn dirs_home() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .filter(|h| !h.is_empty())
        .map(PathBuf::from)
}

fn gather_facts(config: &WispConfig, home: Option<&Path>) -> Result<SetupFacts> {
    let host = probe_host_for_config(config);
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Some(home) = home {
        for dir in [
            "models",
            "Models",
            ".local/share/models",
            ".cache/llama.cpp",
            ".cache/huggingface/hub",
            ".lmstudio/models",
        ] {
            roots.push(home.join(dir));
        }
    }
    // Folders an existing (valid) config already uses.
    if let Ok(current) = resolve_user_config(config) {
        for endpoint in current.model_endpoints.values() {
            if let Some(dir) = endpoint
                .llama
                .model
                .as_deref()
                .and_then(|m| Path::new(m).parent())
            {
                roots.push(dir.to_path_buf());
            }
        }
    }
    Ok(SetupFacts {
        hardware: describe_hardware(&host),
        programs: ["llama-server", "ollama"]
            .into_iter()
            .filter(|p| on_path(p))
            .collect(),
        ggufs: find_ggufs(&roots),
        ollama: probe_ollama(config)?,
    })
}

fn describe_hardware(host: &HostCapabilities) -> String {
    format!(
        "{} {}, {} physical cores ({} fast) / {} threads, {:.1} GiB RAM ({:.1} GiB free now), CPU features: {}",
        host.os,
        host.arch,
        host.physical_cores,
        host.preferred_inference_cores,
        host.logical_cpus,
        gib(host.total_ram_mib),
        gib(host.available_ram_mib),
        if host.simd_features.is_empty() {
            "unknown".to_string()
        } else {
            host.simd_features.join(", ")
        }
    )
}

#[allow(clippy::cast_precision_loss)]
fn gib(mib: u64) -> f64 {
    mib as f64 / 1024.0
}

fn on_path(program: &str) -> bool {
    std::env::var_os("PATH")
        .is_some_and(|paths| std::env::split_paths(&paths).any(|dir| dir.join(program).is_file()))
}

/// Ask the default local Ollama what it serves; `None` when nothing answers quickly.
fn probe_ollama(config: &WispConfig) -> Result<Option<Vec<(String, u64)>>> {
    let mut cfg = config.clone();
    cfg.backend = BackendConfig {
        kind: BackendKind::Ollama,
        url: Some(DEFAULT_OLLAMA_URL.to_string()),
        ..BackendConfig::primary_default()
    };
    let provider = build_provider(&cfg)?;
    let found = build_tokio_runtime(1)?.block_on(async {
        tokio::time::timeout(Duration::from_secs(2), provider.discover_models()).await
    });
    Ok(match found {
        Ok(Ok(models)) => Some(models.into_iter().map(|m| (m.name, m.size_mib)).collect()),
        _ => None,
    })
}

/// GGUF files under `roots`, without vision projectors, later split parts or duplicates.
fn find_ggufs(roots: &[PathBuf]) -> Vec<(PathBuf, u64)> {
    let mut found = Vec::new();
    let mut seen: BTreeSet<PathBuf> = BTreeSet::new();
    let mut queue: Vec<(PathBuf, usize)> = roots.iter().rev().map(|r| (r.clone(), 0)).collect();
    let mut visited = 0;
    while let Some((dir, depth)) = queue.pop() {
        visited += 1;
        if visited > MAX_SCANNED_DIRS || found.len() >= MAX_LISTED_MODELS {
            break;
        }
        // The same folder can be reached twice (a configured one, or a symlinked root).
        if !fs::canonicalize(&dir).is_ok_and(|real| seen.insert(real)) {
            continue;
        }
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        let mut entries: Vec<_> = entries.flatten().collect();
        entries.sort_by_key(fs::DirEntry::file_name);
        for entry in entries {
            let path = entry.path();
            if entry.file_type().is_ok_and(|t| t.is_dir()) {
                if depth < MAX_SCAN_DEPTH {
                    queue.push((path, depth + 1));
                }
                continue;
            }
            let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
            if !name.ends_with(".gguf") || name.starts_with("mmproj") || is_later_split(&name) {
                continue;
            }
            // `metadata` follows links: Hugging Face snapshots are links to blobs.
            if let Ok(meta) = fs::metadata(&path)
                && meta.is_file()
                && found.len() < MAX_LISTED_MODELS
            {
                found.push((path, meta.len() / (1024 * 1024)));
            }
        }
    }
    found
}

/// Whether `name` is part 2 or later of a split GGUF (`model-00002-of-00003.gguf`).
fn is_later_split(name: &str) -> bool {
    let Some((head, _)) = name.rsplit_once("-of-") else {
        return false;
    };
    head.rsplit_once('-')
        .and_then(|(_, part)| part.parse::<u32>().ok())
        .is_some_and(|part| part > 1)
}

fn render_prompt(facts: &SetupFacts, home: Option<&Path>) -> String {
    let mut machine = format!("- Hardware: {}\n", facts.hardware);
    let programs = if facts.programs.is_empty() {
        "neither llama-server nor ollama; I need to install one, or use a server elsewhere"
            .to_string()
    } else {
        facts.programs.join(", ")
    };
    let _ = writeln!(machine, "- Installed: {programs}");
    if facts.ggufs.is_empty() {
        machine.push_str("- GGUF model files: none found in the usual folders\n");
    } else {
        machine.push_str("- GGUF model files:\n");
        for (path, mib) in &facts.ggufs {
            let _ = writeln!(
                machine,
                "  - `{}` ({:.1} GiB)",
                private_path(path, home),
                gib(*mib)
            );
        }
    }
    match &facts.ollama {
        None => machine.push_str("- Ollama: not running\n"),
        Some(models) if models.is_empty() => {
            machine.push_str("- Ollama: running, with no models\n");
        }
        Some(models) => {
            machine.push_str("- Ollama is running, with these models:\n");
            for (name, mib) in models {
                let _ = writeln!(machine, "  - `{name}` ({:.1} GiB)", gib(*mib));
            }
        }
    }
    PROMPT_TEMPLATE
        .trim_end()
        .replace("{{MACHINE}}", machine.trim_end())
}

/// `path` without the username: the home folder becomes `~`, and a folder named after the user
/// elsewhere (`/run/media/<user>/…`) becomes `YOUR_USER`.
fn private_path(path: &Path, home: Option<&Path>) -> String {
    let Some(home) = home else {
        return path.display().to_string();
    };
    if let Ok(rest) = path.strip_prefix(home) {
        return Path::new("~").join(rest).display().to_string();
    }
    let user = home.file_name();
    path.components()
        .map(|c| match c {
            std::path::Component::Normal(name) if Some(name) == user => Path::new("YOUR_USER"),
            other => Path::new(other.as_os_str()),
        })
        .collect::<PathBuf>()
        .display()
        .to_string()
}

/// Validate `file` (`-` = stdin, none = the installed `init.lua`) without installing it.
pub(crate) fn cmd_check(config: &WispConfig, file: Option<&Path>, out: &CliOutput) -> Result<()> {
    let installed = config
        .sandbox
        .init_path
        .clone()
        .unwrap_or_else(default_lua_init_path);
    let path = file.unwrap_or(&installed);
    let label = if path == Path::new("-") {
        "stdin".to_string()
    } else {
        path.display().to_string()
    };
    let text = read_config_text(path).with_context(|| format!("cannot read {label}"))?;
    match check_text(config, path, &installed, &text) {
        Ok(effective) => out.emit(&build_report(&effective, label)),
        Err(err) => {
            if out.as_json {
                println!(
                    "{}",
                    serde_json::json!({ "ok": false, "file": label, "error": err.to_string() })
                );
            }
            bail!(
                "`wisp config check` rejected {label}:\n{err}\n\nIf an AI wrote this file, paste this message back to it."
            )
        }
    }
}

fn read_config_text(path: &Path) -> Result<String> {
    let reader: Box<dyn Read> = if path == Path::new("-") {
        Box::new(std::io::stdin())
    } else {
        Box::new(fs::File::open(path)?)
    };
    let mut buf = Vec::new();
    reader.take(MAX_CONFIG_BYTES + 1).read_to_end(&mut buf)?;
    if buf.len() as u64 > MAX_CONFIG_BYTES {
        bail!("larger than {} KiB", MAX_CONFIG_BYTES / 1024);
    }
    String::from_utf8(buf).context("not UTF-8 text")
}

/// Load `text` the way wisp would load it as `init.lua`, in the default sandbox.
fn check_text(
    config: &WispConfig,
    path: &Path,
    installed: &Path,
    text: &str,
) -> Result<WispConfig> {
    if text.lines().any(|l| l.trim_start().starts_with("```")) {
        bail!("the file contains Markdown ``` lines; keep only the Lua between them");
    }
    if !text.contains("wisp.setup") {
        bail!("the file never calls `wisp.setup({{ ... }})`, so it configures nothing");
    }
    // Load a private copy next to the installed `lua/` modules, so `require` behaves as it
    // will once the file is installed.
    let dir = tempfile::TempDir::new()?;
    let copy = dir.path().join("init.lua");
    fs::write(&copy, text)?;
    let own_modules = path
        .parent()
        .map(|p| p.join("lua"))
        .filter(|p| path != Path::new("-") && p.join("profiles.lua").is_file());
    let modules = own_modules.unwrap_or_else(|| support_paths_for_init(installed).lua_dir);
    if let Ok(modules) = fs::canonicalize(modules) {
        std::os::unix::fs::symlink(modules, dir.path().join("lua"))?;
    }
    let mut candidate = config.clone();
    candidate.sandbox.init_path = Some(copy.clone());
    candidate.sandbox.capabilities = None;
    let effective = resolve_user_config(&candidate).map_err(|e| {
        anyhow::anyhow!(
            e.to_string()
                .replace(&copy.display().to_string(), "init.lua")
        )
    })?;
    for (key, endpoint) in &effective.model_endpoints {
        if let Some(file) = &endpoint.llama.model
            && endpoint.url.is_none()
            && !Path::new(file).is_file()
        {
            bail!("models.{key}: no such file: {file}");
        }
    }
    Ok(effective)
}

fn build_report(cfg: &WispConfig, file: String) -> ConfigCheckReport {
    let mut warnings = Vec::new();
    let mut review = Vec::new();
    if has_no_model(cfg) {
        warnings.push("no model is configured, so wisp cannot answer yet".to_string());
    }
    let mut endpoints: Vec<&BackendConfig> = cfg.model_endpoints.values().collect();
    endpoints.push(&cfg.backend);
    if let Some(assistant) = &cfg.assistant {
        endpoints.push(&assistant.backend);
    }
    for endpoint in endpoints {
        if let Some(var) = &endpoint.api_key_env
            && std::env::var_os(var).is_none_or(|v| v.is_empty())
        {
            warnings.push(format!("environment variable {var} is not set"));
        }
        if endpoint.api_key.is_some() {
            review.push("contains an API key; prefer `api_key_env`".to_string());
        }
        if endpoint.llama.model.is_some()
            && endpoint.url.is_none()
            && !endpoint.llama.bin.contains('/')
            && !on_path(&endpoint.llama.bin)
        {
            warnings.push(format!("`{}` is not installed", endpoint.llama.bin));
        }
        if endpoint.llama.bin != "llama-server" {
            review.push(format!("runs the program `{}`", endpoint.llama.bin));
        }
        if let Some(cmd) = &endpoint.exec.cmd {
            review.push(format!("runs the program `{cmd}`"));
        }
        if let Some(url) = &endpoint.url
            && !is_local_url(url)
        {
            review.push(format!("sends prompts and code to {url}"));
        }
    }
    if cfg.agent.auto_approve {
        review.push("applies edits and runs commands without asking (auto_approve)".to_string());
    }
    if let Some(cmd) = &cfg.verify.command {
        review.push(format!("runs `{cmd}` to verify edits"));
    }
    if let Some(caps) = &cfg.sandbox.capabilities {
        review.push(format!("gives Lua scripts: {}", caps.join(", ")));
    }
    for list in [&mut warnings, &mut review] {
        let mut seen = BTreeSet::new();
        list.retain(|line| seen.insert(line.clone()));
    }
    ConfigCheckReport {
        ok: true,
        file,
        main: cfg.role_keys.main.clone(),
        warnings,
        review,
    }
}

fn is_local_url(url: &str) -> bool {
    if url.starts_with("unix:") {
        return true;
    }
    let authority = url
        .split_once("://")
        .map_or(url, |(_, rest)| rest)
        .split(['/', '?', '#'])
        .next()
        .unwrap_or_default();
    let host_port = authority.rsplit('@').next().unwrap_or_default();
    let host = match host_port.strip_prefix('[') {
        Some(v6) => v6.split(']').next().unwrap_or_default(),
        None => host_port.split(':').next().unwrap_or_default(),
    };
    host.eq_ignore_ascii_case("localhost")
        || host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn has_lua() -> bool {
        on_path("luajit") || on_path("lua")
    }

    fn check(text: &str) -> Result<ConfigCheckReport> {
        let dir = tempfile::TempDir::new()?;
        let installed = dir.path().join("init.lua");
        let cfg = check_text(
            &WispConfig::baseline(),
            Path::new("reply.lua"),
            &installed,
            text,
        )?;
        assert!(!installed.exists(), "check must not install the file");
        Ok(build_report(&cfg, "reply.lua".to_string()))
    }

    #[test]
    fn prompt_lists_models_without_the_username() {
        let home = Path::new("/home/zoe");
        let facts = SetupFacts {
            hardware: "linux x86_64".to_string(),
            programs: vec!["llama-server"],
            ggufs: vec![
                (home.join("models/a.gguf"), 2048),
                (PathBuf::from("/run/media/zoe/disk/b.gguf"), 1024),
            ],
            ollama: Some(vec![("qwen:7b".to_string(), 4096)]),
        };
        let prompt = render_prompt(&facts, Some(home));
        assert!(prompt.contains("`~/models/a.gguf` (2.0 GiB)"));
        assert!(prompt.contains("`/run/media/YOUR_USER/disk/b.gguf` (1.0 GiB)"));
        assert!(prompt.contains("`qwen:7b` (4.0 GiB)"));
        assert!(!prompt.contains("zoe"));
        assert!(!prompt.contains("{{"));
    }

    #[test]
    fn scan_skips_projectors_and_later_parts() -> Result<()> {
        let dir = tempfile::TempDir::new()?;
        let deep = dir.path().join("org/repo");
        fs::create_dir_all(&deep)?;
        for name in [
            "Big-00001-of-00002.gguf",
            "Big-00002-of-00002.gguf",
            "mmproj-x.gguf",
            "notes.txt",
        ] {
            fs::write(deep.join(name), "x")?;
        }
        let root = dir.path().to_path_buf();
        let found = find_ggufs(&[root.clone(), root]);
        assert_eq!(found.len(), 1);
        assert!(found[0].0.ends_with("Big-00001-of-00002.gguf"));
        Ok(())
    }

    #[test]
    fn local_urls_are_told_apart_from_lookalikes() {
        for url in [
            "unix:///run/x.sock",
            "http://127.0.0.1:8080",
            "http://localhost/v1",
            "http://[::1]:1",
        ] {
            assert!(is_local_url(url), "{url}");
        }
        for url in [
            "https://api.example.com/v1",
            "http://localhost.evil.com",
            "http://127.0.0.1@evil.com",
            "http://100.64.0.12:8080",
        ] {
            assert!(!is_local_url(url), "{url}");
        }
    }

    #[test]
    fn check_accepts_a_reply_and_flags_what_to_review() -> Result<()> {
        if !has_lua() {
            return Ok(());
        }
        let report = check(
            r#"wisp.setup({
              backends = { api = { kind = "openai", url = "https://api.example.com/v1", api_key_env = "WISP_TEST_UNSET_KEY" } },
              roles = { main = "api/some-model" },
              agent = { auto_approve = true },
            })"#,
        )?;
        assert_eq!(report.main.as_deref(), Some("api/some-model"));
        assert!(
            report
                .warnings
                .iter()
                .any(|w| w.contains("WISP_TEST_UNSET_KEY"))
        );
        assert!(report.review.iter().any(|r| r.contains("api.example.com")));
        assert!(report.review.iter().any(|r| r.contains("auto_approve")));
        Ok(())
    }

    #[test]
    fn check_rejects_bad_replies_with_a_usable_message() -> Result<()> {
        if !has_lua() {
            return Ok(());
        }
        for (text, expect) in [
            ("```lua\nwisp.setup({})\n```", "Markdown"),
            ("local x = 1", "never calls"),
            ("wisp.setup({ machne = 'eco' })", "machne"),
            ("wisp.setup({", "init.lua"),
            (
                "wisp.setup({ backends = { b = { kind = 'llama_cpp' } }, models = { m = { file = '/nope/m.gguf' } }, roles = { main = 'm' } })",
                "no such file",
            ),
        ] {
            let Err(err) = check(text) else {
                bail!("accepted {text:?}");
            };
            assert!(err.to_string().contains(expect), "{text:?}: {err}");
            assert!(!err.to_string().contains("/tmp"), "{err}");
        }
        Ok(())
    }
}
