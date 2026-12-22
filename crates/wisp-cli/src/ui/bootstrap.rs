//! Barebone zero-dependency interactive terminal setup wizard for `~/.config/wisp/init.lua`.

use std::fs;
use std::io::{self, BufRead, Write};
use std::path::Path;

use anyhow::Result;
use wisp_core::config::{
    DEFAULT_MODE, InitLuaBootstrapSpec, STARTER_MODES, WispConfig, normalize_http_url,
    render_minimal_init_lua, write_default_plugins,
};
use wisp_core::sysprobe::probe_host_for_config;
use wisp_proto::{BackendKind, HostCapabilities};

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

/// How the setup wizard ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum BootstrapOutcome {
    /// `init.lua` was written from these answers.
    Written(InitLuaBootstrapSpec),
    /// The user wants their own cloud AI to write the config; nothing was written.
    CloudAi,
    /// The user cancelled; nothing was written.
    Cancelled,
}

/// Launch the interactive setup wizard over stdin/stdout; says how it ended.
pub(crate) fn run_interactive_bootstrap(
    ui: &UiContext,
    config: &WispConfig,
    init_path: &Path,
) -> Result<BootstrapOutcome> {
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
) -> Result<BootstrapOutcome> {
    let g = ui.glyphs();
    writeln!(writer)?;
    writeln!(writer, "{}", section_banner(ui, "wisp setup"))?;
    let hw_line = format!(
        "{} cores ({} fast) / {} threads {} {} MiB free RAM",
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

    match prompt_choice(
        ui,
        reader,
        writer,
        "Setup",
        &[
            "Set up with your cloud AI: paste a prompt into Claude, ChatGPT, ...",
            "Answer 3 questions here",
        ],
        0,
    )? {
        None => return Ok(BootstrapOutcome::Cancelled),
        Some(0) => return Ok(BootstrapOutcome::CloudAi),
        Some(_) => {}
    }

    let Some(backend_idx) = prompt_choice(
        ui,
        reader,
        writer,
        "1/3 Backend",
        &[
            "llama.cpp, local",
            "llama.cpp, remote URL",
            "Ollama",
            "OpenAI-compatible (vLLM, LM Studio, OpenRouter, ...)",
            "mock (offline test)",
        ],
        0,
    )?
    else {
        return Ok(BootstrapOutcome::Cancelled);
    };
    let backend_choice = match backend_idx {
        0 => BackendChoice::LocalLlamaCpp,
        1 => BackendChoice::RemoteLlamaCpp,
        2 => BackendChoice::Ollama,
        3 => BackendChoice::OpenAi,
        _ => BackendChoice::Mock,
    };

    let mode_labels: Vec<String> = STARTER_MODES
        .iter()
        .map(|(name, summary)| format!("{name}: {summary}"))
        .collect();
    let mode_labels: Vec<&str> = mode_labels.iter().map(String::as_str).collect();
    let Some(mode_idx) = prompt_choice(
        ui,
        reader,
        writer,
        "2/3 Machine (change later with `machine = ...` in init.lua)",
        &mode_labels,
        0,
    )?
    else {
        return Ok(BootstrapOutcome::Cancelled);
    };
    let mode = STARTER_MODES
        .get(mode_idx)
        .map_or(DEFAULT_MODE, |(name, _)| name)
        .to_string();

    let Some(spec) = collect_target_spec(ui, backend_choice, mode, reader, writer)? else {
        return Ok(BootstrapOutcome::Cancelled);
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
            for entry in write_default_plugins(init_path, false)? {
                if entry.status == "wrote" {
                    writeln!(
                        writer,
                        "  {} wrote {}",
                        ui.style(false, style_ok(), g.dot),
                        entry.path.display()
                    )?;
                }
            }
            writer.flush()?;
            Ok(BootstrapOutcome::Written(spec))
        }
        _ => {
            writeln!(
                writer,
                "  {} cancelled; no config file written",
                ui.style(false, style_warn(), g.dot)
            )?;
            writer.flush()?;
            Ok(BootstrapOutcome::Cancelled)
        }
    }
}

fn collect_target_spec<R: BufRead, W: Write>(
    ui: &UiContext,
    backend_choice: BackendChoice,
    mode: String,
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
        mode,
        ..Default::default()
    };

    writeln!(writer)?;
    writeln!(writer, "  {}", ui.style(false, style_bold(), "3/3 Model"))?;
    match backend_choice {
        BackendChoice::LocalLlamaCpp => {
            let Some(model) =
                prompt_line(reader, writer, "  GGUF model path (Enter to set later): ")?
            else {
                return Ok(None);
            };
            if !model.is_empty() {
                spec.llama_model = Some(model);
                let Some(preload) = prompt_yes_no(
                    ui,
                    reader,
                    writer,
                    "  Start llama-server with wispd? [Y/n]: ",
                    true,
                )?
                else {
                    return Ok(None);
                };
                spec.preload = preload;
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
            side_cpu_ids: vec![4],
            harness_cpu_ids: vec![5],
            os_cpu_ids: vec![],
            efficiency_cpu_ids: Vec::new(),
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
        let mut input = Cursor::new(b"2\n\n\n\n\n".to_vec());
        let mut out = Vec::new();

        let res =
            run_bootstrap_wizard_with_io(&ui, &sample_host(), &init_path, &mut input, &mut out)?;
        assert!(matches!(res, BootstrapOutcome::Written(_)));
        let written = fs::read_to_string(&init_path)?;
        assert!(!written.contains("require("));
        assert!(
            written.contains("machine = { preset = \"daily_driver\", idle_unload_secs = 1800 }")
        );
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
            b"2\n4\n2\nhttps://api.openai.com/v1\ngpt-4o-mini\nOPENAI_API_KEY\ny\n".to_vec(),
        );
        let mut out = Vec::new();

        let BootstrapOutcome::Written(spec) =
            run_bootstrap_wizard_with_io(&ui, &sample_host(), &init_path, &mut input, &mut out)?
        else {
            return Err("expected written spec".into());
        };
        assert_eq!(spec.backend, BackendKind::OpenAi);
        assert_eq!(spec.mode, "max");
        assert_eq!(
            spec.backend_url.as_deref(),
            Some("https://api.openai.com/v1")
        );
        assert_eq!(spec.model.as_deref(), Some("gpt-4o-mini"));
        assert_eq!(spec.api_key_env.as_deref(), Some("OPENAI_API_KEY"));

        let cancel_path = dir.0.join("cancelled.lua");
        let mut cancel_in = Cursor::new(b"2\n1\n1\n\nn\n".to_vec());
        let mut cancel_out = Vec::new();
        let cancelled = run_bootstrap_wizard_with_io(
            &ui,
            &sample_host(),
            &cancel_path,
            &mut cancel_in,
            &mut cancel_out,
        )?;
        assert_eq!(cancelled, BootstrapOutcome::Cancelled);
        assert!(!cancel_path.exists());

        let mut enter = Cursor::new(b"\n".to_vec());
        let ai = run_bootstrap_wizard_with_io(
            &ui,
            &sample_host(),
            &cancel_path,
            &mut enter,
            &mut Vec::new(),
        )?;
        assert_eq!(ai, BootstrapOutcome::CloudAi);
        assert!(!cancel_path.exists());
        Ok(())
    }
}
