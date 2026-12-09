//! Barebone zero-dependency interactive terminal setup wizard for `~/.config/wisp/init.lua`.

use std::fs;
use std::io::{self, BufRead, Write};
use std::path::Path;

use anyhow::Result;
use wisp_core::config::{
    InitLuaBootstrapSpec, WispConfig, normalize_http_url, render_minimal_init_lua,
};
use wisp_core::sysprobe::probe_host_for_config;
use wisp_proto::{BackendKind, HostCapabilities, MachineProfile};

use super::layout::{KvRow, push_kv_block, section_banner};
use super::{UiContext, style_bold, style_muted, style_ok, style_warn};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BackendChoice {
    LocalLlamaCpp,
    RemoteLlamaCpp,
    Ollama,
    OpenAi,
    Mock,
}

/// Launch the interactive setup wizard over stdin/stdout; returns `None` if user cancels.
pub(crate) fn run_interactive_bootstrap(
    ui: &UiContext,
    config: &WispConfig,
    init_path: &Path,
) -> Result<Option<InitLuaBootstrapSpec>> {
    let host = probe_host_for_config(config);
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = stdin.lock();
    let mut writer = stdout.lock();
    run_bootstrap_wizard_with_io(ui, &host, init_path, &mut reader, &mut writer)
}

fn run_bootstrap_wizard_with_io<R: BufRead, W: Write>(
    ui: &UiContext,
    host: &HostCapabilities,
    init_path: &Path,
    reader: &mut R,
    writer: &mut W,
) -> Result<Option<InitLuaBootstrapSpec>> {
    let g = ui.glyphs();
    writeln!(writer)?;
    writeln!(writer, "{}", section_banner(ui, "wisp · First-Run Setup"))?;
    let hw_line = format!(
        "{} physical ({} preferred) / {} logical cores {} {} MiB available RAM",
        host.physical_cores,
        host.preferred_inference_cores,
        host.logical_cpus,
        g.bullet,
        host.available_ram_mib
    );
    let mut intro_lines = Vec::new();
    push_kv_block(
        ui,
        &mut intro_lines,
        &[
            KvRow::plain("Hardware", hw_line),
            KvRow::plain("Config", init_path.display().to_string()),
        ],
    );
    for l in intro_lines {
        writeln!(writer, "{l}")?;
    }
    writeln!(
        writer,
        "  {}",
        ui.style(
            false,
            style_muted(),
            "Press Enter for defaults, or type q to cancel."
        )
    )?;

    let Some(backend_idx) = prompt_choice(
        ui,
        reader,
        writer,
        "1/3 Backend",
        &[
            "llama_cpp (local llama-server on Unix socket)",
            "llama_cpp (remote/custom http/https URL)",
            "ollama (local or remote http/https API)",
            "openai (any OpenAI-compatible http/https/unix server: vLLM, LM Studio, OpenRouter, etc.)",
            "mock (offline dry-run)",
        ],
        0,
    )?
    else {
        return Ok(None);
    };
    let backend_choice = match backend_idx {
        0 => BackendChoice::LocalLlamaCpp,
        1 => BackendChoice::RemoteLlamaCpp,
        2 => BackendChoice::Ollama,
        3 => BackendChoice::OpenAi,
        _ => BackendChoice::Mock,
    };

    let Some(profile_idx) = prompt_choice(
        ui,
        reader,
        writer,
        "2/3 Machine Profile (explicit rules written to lua/profiles.lua)",
        &[
            "daily_driver (workstation default: reserves 1 OS core >=6c, 1536-4096 MiB RAM, 65% cap, nice 10)",
            "pure_ai (dedicated node: 0 OS cores reserved, 1024 MiB RAM reserve, 80% cap, nice 0)",
            "eco (battery & quiet: up to 2 OS cores reserved, 55% RAM cap, <=4096 ctx, nice 10)",
        ],
        0,
    )?
    else {
        return Ok(None);
    };
    let profile = match profile_idx {
        1 => MachineProfile::PureAi,
        2 => MachineProfile::Eco,
        _ => MachineProfile::DailyDriver,
    };

    let Some(spec) = collect_target_spec(ui, backend_choice, profile, reader, writer)? else {
        return Ok(None);
    };

    let rendered = render_minimal_init_lua(&spec);
    writeln!(writer)?;
    writeln!(writer, "{}", section_banner(ui, "Preview init.lua"))?;
    for line in rendered.lines() {
        writeln!(writer, "  {line}")?;
    }
    writeln!(writer)?;

    let prompt = format!("Write {}? [Y/n]: ", init_path.display());
    match prompt_yes_no(ui, reader, writer, &prompt, true)? {
        Some(true) => {
            if let Some(parent) = init_path.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent)?;
            }
            fs::write(init_path, &rendered)?;
            writeln!(
                writer,
                "  {} wrote {}",
                ui.style(false, style_ok(), g.dot),
                init_path.display()
            )?;
            writer.flush()?;
            Ok(Some(spec))
        }
        _ => {
            writeln!(
                writer,
                "  {} cancelled; no config file written",
                ui.style(false, style_warn(), g.dot)
            )?;
            writer.flush()?;
            Ok(None)
        }
    }
}

fn collect_target_spec<R: BufRead, W: Write>(
    ui: &UiContext,
    backend_choice: BackendChoice,
    profile: MachineProfile,
    reader: &mut R,
    writer: &mut W,
) -> Result<Option<InitLuaBootstrapSpec>> {
    let mut spec = InitLuaBootstrapSpec {
        backend: match backend_choice {
            BackendChoice::LocalLlamaCpp | BackendChoice::RemoteLlamaCpp => BackendKind::LlamaCpp,
            BackendChoice::Ollama => BackendKind::Ollama,
            BackendChoice::OpenAi => BackendKind::OpenAi,
            BackendChoice::Mock => BackendKind::Mock,
        },
        profile,
        ..Default::default()
    };

    writeln!(writer)?;
    writeln!(
        writer,
        "  {}",
        ui.style(false, style_bold(), "3/3 Endpoint, Model & Auth")
    )?;
    match backend_choice {
        BackendChoice::LocalLlamaCpp => {
            let Some(model) =
                prompt_line(reader, writer, "  GGUF model path (Enter to set later): ")?
            else {
                return Ok(None);
            };
            if !model.is_empty() {
                spec.llama_model = Some(model);
                let Some(auto_start) = prompt_yes_no(
                    ui,
                    reader,
                    writer,
                    "  Auto-start llama-server with wispd? [Y/n]: ",
                    true,
                )?
                else {
                    return Ok(None);
                };
                spec.llama_auto_start = auto_start;
            }
        }
        BackendChoice::RemoteLlamaCpp => {
            let Some(url) = prompt_line(
                reader,
                writer,
                "  llama-server URL [http://127.0.0.1:8080]: ",
            )?
            else {
                return Ok(None);
            };
            let target = if url.is_empty() {
                "http://127.0.0.1:8080".to_string()
            } else {
                normalize_http_url(&url)
            };
            spec.backend_url = Some(target);
        }
        BackendChoice::Ollama => {
            let Some(url) = prompt_line(reader, writer, "  Ollama URL [http://127.0.0.1:11434]: ")?
            else {
                return Ok(None);
            };
            if !url.is_empty() {
                spec.backend_url = Some(normalize_http_url(&url));
            }
            let Some(model) = prompt_line(reader, writer, "  Default model (Enter for auto): ")?
            else {
                return Ok(None);
            };
            if !model.is_empty() {
                spec.model = Some(model);
            }
        }
        BackendChoice::OpenAi => {
            let Some(url) = prompt_line(
                reader,
                writer,
                "  Endpoint URL [http://127.0.0.1:8000/v1]: ",
            )?
            else {
                return Ok(None);
            };
            spec.backend_url = Some(if url.is_empty() {
                "http://127.0.0.1:8000/v1".to_string()
            } else {
                normalize_http_url(&url)
            });
            let Some(model) = prompt_line(reader, writer, "  Model ID (Enter for auto): ")? else {
                return Ok(None);
            };
            if !model.is_empty() {
                spec.model = Some(model);
            }
            let Some(key_env) = prompt_line(
                reader,
                writer,
                "  API key env var (e.g. OPENAI_API_KEY, Enter if none): ",
            )?
            else {
                return Ok(None);
            };
            if !key_env.is_empty() {
                spec.api_key_env = Some(key_env);
            }
        }
        BackendChoice::Mock => {
            writeln!(
                writer,
                "  {}",
                ui.style(false, style_muted(), "Using offline mock backend.")
            )?;
        }
    }

    Ok(Some(spec))
}

fn prompt_choice<R: BufRead, W: Write>(
    ui: &UiContext,
    reader: &mut R,
    writer: &mut W,
    heading: &str,
    options: &[&str],
    default_idx: usize,
) -> Result<Option<usize>> {
    writeln!(writer)?;
    writeln!(writer, "  {}", ui.style(false, style_bold(), heading))?;
    for (idx, label) in options.iter().enumerate() {
        let marker = if idx == default_idx { "*" } else { " " };
        writeln!(writer, "  {marker} [{}] {label}", idx + 1)?;
    }

    loop {
        let prompt = format!(
            "  Select [1-{} | default {}]: ",
            options.len(),
            default_idx + 1
        );
        let Some(raw) = prompt_line(reader, writer, &prompt)? else {
            return Ok(None);
        };
        if raw.is_empty() {
            return Ok(Some(default_idx));
        }
        if let Ok(num) = raw.parse::<usize>()
            && (1..=options.len()).contains(&num)
        {
            return Ok(Some(num - 1));
        }
        writeln!(
            writer,
            "  {}",
            ui.style(
                false,
                style_warn(),
                "Invalid choice; enter a number or q to cancel."
            )
        )?;
    }
}

fn prompt_yes_no<R: BufRead, W: Write>(
    ui: &UiContext,
    reader: &mut R,
    writer: &mut W,
    label: &str,
    default_yes: bool,
) -> Result<Option<bool>> {
    loop {
        let Some(raw) = prompt_line(reader, writer, label)? else {
            return Ok(None);
        };
        if raw.is_empty() {
            return Ok(Some(default_yes));
        }
        match raw.to_ascii_lowercase().as_str() {
            "y" | "yes" => return Ok(Some(true)),
            "n" | "no" => return Ok(Some(false)),
            _ => writeln!(
                writer,
                "  {}",
                ui.style(false, style_warn(), "Enter y, n, or q to cancel.")
            )?,
        }
    }
}

fn prompt_line<R: BufRead, W: Write>(
    reader: &mut R,
    writer: &mut W,
    prompt_text: &str,
) -> Result<Option<String>> {
    write!(writer, "{prompt_text}")?;
    writer.flush()?;
    let mut line = String::new();
    let bytes = reader.read_line(&mut line)?;
    if bytes == 0 {
        return Ok(None);
    }
    let trimmed = line.trim();
    if trimmed.eq_ignore_ascii_case("q") || trimmed.eq_ignore_ascii_case("quit") {
        return Ok(None);
    }
    Ok(Some(trimmed.to_string()))
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;

    struct TestDir(PathBuf);

    impl TestDir {
        fn new(name: &str) -> Result<Self, std::io::Error> {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos());
            let dir =
                std::env::temp_dir().join(format!("wisp-{name}-{}-{nanos}", std::process::id()));
            fs::create_dir_all(&dir)?;
            Ok(Self(dir))
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn sample_host() -> HostCapabilities {
        HostCapabilities {
            os: "linux".to_string(),
            arch: "x86_64".to_string(),
            logical_cpus: 12,
            physical_cores: 6,
            preferred_inference_cores: 6,
            compute_cpu_ids: vec![0, 1, 2, 3],
            subagent_cpu_ids: vec![4],
            harness_cpu_ids: vec![5],
            os_cpu_ids: vec![],
            total_ram_mib: 16384,
            available_ram_mib: 10240,
            load_avg_1m: 0.25,
            simd_features: vec!["avx2".to_string()],
        }
    }

    #[test]
    fn bootstrap_wizard_writes_streamlined_default_config_on_enter()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TestDir::new("bootstrap-default")?;
        let init_path = dir.0.join("init.lua");
        let ui = UiContext::with_dims(80, false, false);
        let mut input = Cursor::new(b"\n\n\n\n".to_vec());
        let mut out = Vec::new();

        let res =
            run_bootstrap_wizard_with_io(&ui, &sample_host(), &init_path, &mut input, &mut out)?;
        assert!(res.is_some());
        let written = fs::read_to_string(&init_path)?;
        assert!(written.contains("require(\"profiles\")"));
        assert!(written.contains("profile = \"daily_driver\""));
        assert!(written.contains("kind = \"llama_cpp\""));
        Ok(())
    }

    #[test]
    fn bootstrap_wizard_supports_openai_https_and_remote_tailscale_and_cancel()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TestDir::new("bootstrap-openai")?;
        let init_path = dir.0.join("init.lua");
        let ui = UiContext::with_dims(80, false, false);
        let mut input = Cursor::new(
            b"4\n2\nhttps://api.openai.com/v1\ngpt-4o-mini\nOPENAI_API_KEY\ny\n".to_vec(),
        );
        let mut out = Vec::new();

        let spec =
            run_bootstrap_wizard_with_io(&ui, &sample_host(), &init_path, &mut input, &mut out)?
                .ok_or("expected written spec")?;
        assert_eq!(spec.backend, BackendKind::OpenAi);
        assert_eq!(spec.profile, MachineProfile::PureAi);
        assert_eq!(
            spec.backend_url.as_deref(),
            Some("https://api.openai.com/v1")
        );
        assert_eq!(spec.model.as_deref(), Some("gpt-4o-mini"));
        assert_eq!(spec.api_key_env.as_deref(), Some("OPENAI_API_KEY"));

        let cancel_path = dir.0.join("cancelled.lua");
        let mut cancel_in = Cursor::new(b"1\n1\n\nn\n".to_vec());
        let mut cancel_out = Vec::new();
        let cancelled = run_bootstrap_wizard_with_io(
            &ui,
            &sample_host(),
            &cancel_path,
            &mut cancel_in,
            &mut cancel_out,
        )?;
        assert!(cancelled.is_none());
        assert!(!cancel_path.exists());
        Ok(())
    }
}
