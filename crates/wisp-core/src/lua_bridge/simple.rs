//! Short forms of `wisp.setup({...})`, rewritten into the explicit `backends` / `models` /
//! `roles` structure before [`super::roles::resolve_roles`] runs.
//!
//! - `backends.<b>.dirs = { "~/models" }`: every `*.gguf` in those folders becomes a model
//!   named after its lowercased file stem (`models[<stem>] = { backend, file, preload = false }`).
//! - Model references (in `roles` and in `models` keys) may be:
//!   an existing `models` key, `"<backend>/<name>"`, or a unique part of a found file's name.
//!   `"<backend>/<name>"` on a remote backend creates `{ backend, name }` when it is missing.
//! - A `models` entry without `file` / `name` / `backend` only tunes the model it refers to.
//! - Models used by `main` or `advisor` (without `after`) are preloaded; other found models
//!   start on demand.
//! - With no `roles.main` and exactly one model, that model is `main`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value};
use wisp_lua::{LuaBackendSpec, LuaConfigOverrides, LuaRoleSpec};
use wisp_proto::BackendKind;

use crate::config::parsers::parse_backend_kind;
use crate::error::CoreError;

/// Built-in roles whose model is loaded when `wispd` starts.
const PRELOADED_ROLES: &[&str] = &["main", "assistant"];

/// Fields that make a `models` entry a full declaration rather than tuning for a found model.
const DECLARING_FIELDS: &[&str] = &["file", "name", "backend"];

/// A GGUF found in a backend's `dirs`.
#[derive(Debug, Clone)]
struct Found {
    backend: String,
    path: PathBuf,
}

/// Rewrite the short forms in `over` (and model references in `registered` roles).
///
/// # Errors
/// Returns [`CoreError::Config`] for unreadable folders, duplicate names, ambiguous references,
/// `dirs` on a non-managed backend, or `machine` combined with `profile` / `resources`.
pub(crate) fn desugar(
    over: &LuaConfigOverrides,
    registered: &BTreeMap<String, LuaRoleSpec>,
) -> Result<(LuaConfigOverrides, BTreeMap<String, LuaRoleSpec>), CoreError> {
    if over.machine.is_some() && over.profile.is_some() {
        return Err(cfg_err(
            "set `machine` or the older `profile`, not both".to_string(),
        ));
    }
    if over.machine.is_some() && over.resources.is_some() {
        return Err(cfg_err(
            "set the limits inside `machine = { ... }` instead of the older `resources`"
                .to_string(),
        ));
    }

    let mut out = over.clone();
    let mut registered = registered.clone();
    // `advisor` is the older name of `assistant`.
    if let Some(adv) = out.roles.remove("advisor") {
        if out.roles.contains_key("assistant") {
            return Err(cfg_err(
                "set roles.assistant or the older roles.advisor, not both".to_string(),
            ));
        }
        out.roles.insert("assistant".to_string(), adv);
    }
    let found = scan_backend_dirs(&over.backends)?;

    // Full declarations first; tuning-only entries are applied once the found models exist.
    let mut models: BTreeMap<String, Value> = BTreeMap::new();
    let mut tuning: Vec<(String, Map<String, Value>)> = Vec::new();
    for (key, raw) in &over.models {
        match raw {
            Value::Object(map) if !DECLARING_FIELDS.iter().any(|f| map.contains_key(*f)) => {
                tuning.push((key.clone(), map.clone()));
            }
            other => {
                models.insert(key.clone(), other.clone());
            }
        }
    }
    let mut auto_loaded: BTreeSet<String> = BTreeSet::new();
    for (stem, f) in &found {
        if models.contains_key(stem) {
            continue;
        }
        let mut m = Map::new();
        m.insert("backend".into(), Value::String(f.backend.clone()));
        m.insert("file".into(), Value::String(f.path.display().to_string()));
        m.insert("preload".into(), Value::Bool(false));
        models.insert(stem.clone(), Value::Object(m));
        auto_loaded.insert(stem.clone());
    }

    let mut resolver = Resolver {
        backends: &over.backends,
        found: &found,
        models: &mut models,
    };
    for (key, fields) in tuning {
        match resolver
            .resolve(&key)
            .map_err(|e| cfg_err(format!("models[\"{key}\"]: {e}")))?
        {
            Some(target) => {
                if let Some(Value::Object(dst)) = resolver.models.get_mut(&target) {
                    if fields.contains_key("preload") {
                        auto_loaded.remove(&target);
                    }
                    dst.extend(fields);
                }
            }
            // Nothing to tune: keep it as its own entry (e.g. the single backend's default model).
            None => {
                resolver.models.insert(key, Value::Object(fields));
            }
        }
    }

    // Role references → canonical `models` keys.
    for (role, raw) in &mut out.roles {
        let reference = match raw {
            Value::String(s) => Some(s.clone()),
            Value::Object(map) => map.get("model").and_then(Value::as_str).map(str::to_string),
            _ => None,
        };
        let Some(reference) = reference else { continue };
        let key = resolver
            .resolve(&reference)
            .map_err(|e| cfg_err(format!("roles.{role}: {e}")))?;
        let Some(key) = key else { continue };
        match raw {
            Value::String(s) => *s = key,
            Value::Object(map) => {
                map.insert("model".into(), Value::String(key));
            }
            _ => {}
        }
    }
    if !resolver.models.is_empty() {
        for (role, spec) in &mut registered {
            if let Some(reference) = spec.model.clone()
                && let Some(key) = resolver
                    .resolve(&reference)
                    .map_err(|e| cfg_err(format!("wisp.register_role(\"{role}\"): {e}")))?
            {
                spec.model = Some(key);
            }
        }
    }

    // One model and no main: it is main.
    if !out.roles.contains_key("main")
        && models.len() == 1
        && let Some(only) = models.keys().next()
    {
        out.roles.insert("main".into(), Value::String(only.clone()));
    }

    // Found models that a preloaded role uses start with wispd (an assistant with `after`
    // starts per consultation instead).
    for role in PRELOADED_ROLES {
        let key = match out.roles.get(*role) {
            Some(Value::String(s)) => Some(s.clone()),
            Some(Value::Object(m)) if !m.contains_key("after") => {
                m.get("model").and_then(Value::as_str).map(str::to_string)
            }
            _ => None,
        };
        if let Some(key) = key
            && auto_loaded.contains(&key)
            && let Some(Value::Object(m)) = models.get_mut(&key)
        {
            m.insert("preload".into(), Value::Bool(true));
        }
    }

    out.models = models;
    Ok((out, registered))
}

fn cfg_err(msg: String) -> CoreError {
    CoreError::Config(msg)
}

struct Resolver<'a> {
    backends: &'a BTreeMap<String, LuaBackendSpec>,
    found: &'a BTreeMap<String, Found>,
    models: &'a mut BTreeMap<String, Value>,
}

impl Resolver<'_> {
    /// Map a reference to a `models` key. `Ok(None)` means "not a short form"; the caller
    /// leaves it as written so the explicit resolver reports it with the full model list.
    fn resolve(&mut self, reference: &str) -> Result<Option<String>, String> {
        let r = reference.trim();
        if self.models.contains_key(r) {
            return Ok(Some(r.to_string()));
        }
        let lower = r.to_ascii_lowercase();
        if self.found.contains_key(&lower) {
            return Ok(Some(lower));
        }
        if let Some((backend, name)) = r.split_once('/')
            && let Some(spec) = self.backends.get(backend)
        {
            if !spec.dirs.is_empty() {
                let in_backend = self
                    .found
                    .iter()
                    .filter(|(_, f)| f.backend == backend)
                    .map(|(k, _)| k.as_str());
                return pick(r, name, in_backend).map(Some);
            }
            if !self.models.contains_key(r) {
                let mut m = Map::new();
                m.insert("backend".into(), Value::String(backend.to_string()));
                m.insert("name".into(), Value::String(name.to_string()));
                self.models.insert(r.to_string(), Value::Object(m));
            }
            return Ok(Some(r.to_string()));
        }
        if self.found.is_empty() {
            return Ok(None);
        }
        let hits: Vec<&str> = self
            .found
            .keys()
            .map(String::as_str)
            .filter(|k| k.contains(&lower))
            .collect();
        match hits.as_slice() {
            [] => Ok(None),
            [one] => Ok(Some((*one).to_string())),
            many => Err(format!(
                "\"{r}\" matches several models: {} (use more of the name)",
                many.join(", ")
            )),
        }
    }
}

/// Pick the found model in one backend whose name is `name` or uniquely contains it.
fn pick<'a>(
    reference: &str,
    name: &str,
    candidates: impl Iterator<Item = &'a str>,
) -> Result<String, String> {
    let all: Vec<&str> = candidates.collect();
    let lower = name.to_ascii_lowercase();
    if all.contains(&lower.as_str()) {
        return Ok(lower);
    }
    let hits: Vec<&str> = all.iter().copied().filter(|k| k.contains(&lower)).collect();
    match hits.as_slice() {
        [one] => Ok((*one).to_string()),
        [] => Err(format!(
            "no model matches \"{reference}\" (found: {})",
            if all.is_empty() {
                "none".to_string()
            } else {
                all.join(", ")
            }
        )),
        many => Err(format!(
            "\"{reference}\" matches several models: {} (use more of the name)",
            many.join(", ")
        )),
    }
}

/// Scan every backend's `dirs`, keyed by lowercased file stem.
fn scan_backend_dirs(
    backends: &BTreeMap<String, LuaBackendSpec>,
) -> Result<BTreeMap<String, Found>, CoreError> {
    let mut found: BTreeMap<String, Found> = BTreeMap::new();
    for (bname, spec) in backends {
        if spec.dirs.is_empty() {
            continue;
        }
        let kind = spec
            .kind
            .as_deref()
            .map_or(BackendKind::LlamaCpp, parse_backend_kind);
        if kind != BackendKind::LlamaCpp || spec.url.is_some() {
            return Err(cfg_err(format!(
                "backends.{bname}.dirs: only for backends wisp runs itself (kind = \"llama_cpp\", no url); \
                 for a server that already runs, name its models as \"{bname}/<model>\""
            )));
        }
        for dir in &spec.dirs {
            let root = expand_home(dir);
            if !root.is_dir() {
                return Err(cfg_err(format!(
                    "backends.{bname}.dirs: folder `{}` not found",
                    root.display()
                )));
            }
            let mut files = Vec::new();
            collect_ggufs(&root, 1, &mut files);
            files.sort();
            for path in files {
                let Some(stem) = model_stem(&path) else {
                    continue;
                };
                if let Some(prev) = found.get(&stem) {
                    return Err(cfg_err(format!(
                        "two model files are both named `{stem}`: {} and {} (rename one, or declare one under models with its own key)",
                        prev.path.display(),
                        path.display()
                    )));
                }
                found.insert(
                    stem,
                    Found {
                        backend: bname.clone(),
                        path,
                    },
                );
            }
        }
    }
    Ok(found)
}

fn collect_ggufs(dir: &Path, depth: u8, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            if depth > 0 {
                collect_ggufs(&p, depth - 1, out);
            }
        } else if p
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        {
            out.push(p);
        }
    }
}

/// Model name for a GGUF file, or `None` for files that are not a loadable model on their own
/// (vision projectors, and split shards after the first).
pub(crate) fn model_stem(path: &Path) -> Option<String> {
    let stem = path.file_stem()?.to_str()?.to_ascii_lowercase();
    if stem.starts_with("mmproj") {
        return None;
    }
    // Split GGUFs: `name-00001-of-00003`. Keep the first shard, named without the suffix.
    if let Some(idx) = stem.rfind("-of-") {
        let (head, tail) = stem.split_at(idx);
        let total = &tail[4..];
        if let Some(dash) = head.rfind('-') {
            let part = &head[dash + 1..];
            let is_shard = !part.is_empty()
                && !total.is_empty()
                && part.bytes().all(|b| b.is_ascii_digit())
                && total.bytes().all(|b| b.is_ascii_digit());
            if is_shard {
                return (part.trim_start_matches('0') == "1").then(|| head[..dash].to_string());
            }
        }
    }
    Some(stem)
}

fn expand_home(path: &str) -> PathBuf {
    let p = path.trim();
    if let Some(rest) = p.strip_prefix("~/")
        && let Some(home) = dirs::home_dir()
    {
        return home.join(rest);
    }
    PathBuf::from(p)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use tempfile::TempDir;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    fn folder(names: &[&str]) -> Result<TempDir, std::io::Error> {
        let dir = TempDir::new()?;
        for n in names {
            let p = dir.path().join(n);
            if let Some(parent) = p.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(p, b"")?;
        }
        Ok(dir)
    }

    fn run(v: Value) -> Result<LuaConfigOverrides, Box<dyn std::error::Error>> {
        let over: LuaConfigOverrides = serde_json::from_value(v)?;
        Ok(desugar(&over, &BTreeMap::new())?.0)
    }

    fn run_err(v: Value) -> Result<String, Box<dyn std::error::Error>> {
        let over: LuaConfigOverrides = serde_json::from_value(v)?;
        match desugar(&over, &BTreeMap::new()) {
            Ok(_) => Err("expected an error".into()),
            Err(e) => Ok(e.to_string()),
        }
    }

    fn dirs_cfg(dir: &TempDir) -> Value {
        json!({ "backends": { "laptop": { "dirs": [dir.path().display().to_string()] } } })
    }

    #[test]
    fn one_model_in_a_folder_becomes_main_and_preloads() -> TestResult {
        let dir = folder(&["Qwen2.5-Coder-3B-Q4_K_M.gguf", "notes.txt"])?;
        let out = run(dirs_cfg(&dir))?;
        assert_eq!(
            out.roles.get("main"),
            Some(&json!("qwen2.5-coder-3b-q4_k_m"))
        );
        let m = &out.models["qwen2.5-coder-3b-q4_k_m"];
        assert_eq!(m["backend"], "laptop");
        assert_eq!(m["preload"], true);
        assert!(m["file"].as_str().is_some_and(|f| f.ends_with(".gguf")));
        Ok(())
    }

    #[test]
    fn two_models_without_main_are_left_for_the_explicit_error() -> TestResult {
        let dir = folder(&["a-3b.gguf", "b-14b.gguf"])?;
        let out = run(dirs_cfg(&dir))?;
        assert!(!out.roles.contains_key("main"));
        assert_eq!(out.models.len(), 2);
        assert_eq!(out.models["a-3b"]["preload"], false);
        Ok(())
    }

    #[test]
    fn short_names_tuning_and_several_roles_per_model() -> TestResult {
        let dir = folder(&[
            "qwen-coder-3b.gguf",
            "qwen-coder-14b.gguf",
            "sub/tiny-0.5b.gguf",
        ])?;
        let mut v = dirs_cfg(&dir);
        v["models"] = json!({ "3b": { "ctx": 16384 } });
        v["roles"] = json!({
            "main": "3b",
            "fast": { "model": "3b", "after": "keep_warm" },
            "advisor": { "model": "14b", "when": ["stuck"] },
            "tiny": "laptop/0.5b"
        });
        let out = run(v)?;
        assert_eq!(out.roles["main"], "qwen-coder-3b");
        assert_eq!(out.roles["fast"]["model"], "qwen-coder-3b");
        assert_eq!(out.roles["assistant"]["model"], "qwen-coder-14b");
        assert_eq!(out.roles["tiny"], "tiny-0.5b");
        assert_eq!(out.models["qwen-coder-3b"]["ctx"], 16384);
        assert_eq!(out.models["qwen-coder-3b"]["preload"], true);
        assert_eq!(out.models["qwen-coder-14b"]["preload"], true);
        assert_eq!(out.models["tiny-0.5b"]["preload"], false);
        assert!(!out.models.contains_key("3b"));
        Ok(())
    }

    #[test]
    fn ambiguous_and_unknown_references() -> TestResult {
        let dir = folder(&["qwen-coder-3b.gguf", "qwen-coder-14b.gguf"])?;
        let mut v = dirs_cfg(&dir);
        v["roles"] = json!({ "main": "coder" });
        let e = run_err(v)?;
        assert!(
            e.contains("roles.main: \"coder\" matches several models"),
            "{e}"
        );

        let mut v = dirs_cfg(&dir);
        v["roles"] = json!({ "main": "laptop/llama" });
        let e = run_err(v)?;
        assert!(e.contains("no model matches \"laptop/llama\""), "{e}");

        // Unknown bare names are left for resolve_roles, which lists every model.
        let mut v = dirs_cfg(&dir);
        v["roles"] = json!({ "main": "mistral" });
        assert_eq!(run(v)?.roles["main"], "mistral");
        Ok(())
    }

    #[test]
    fn remote_reference_creates_a_model_entry() -> TestResult {
        let out = run(json!({
            "backends": {
                "ollama": { "kind": "ollama" },
                "tower": { "kind": "llama_cpp", "url": "http://100.64.0.12:8080" }
            },
            "models": { "tower/qwen-14b": { "ctx": 32768 } },
            "roles": { "main": "ollama/qwen2.5-coder:7b", "advisor": { "model": "tower/qwen-14b" } }
        }))?;
        assert_eq!(out.roles["main"], "ollama/qwen2.5-coder:7b");
        let m = &out.models["ollama/qwen2.5-coder:7b"];
        assert_eq!(m["backend"], "ollama");
        assert_eq!(m["name"], "qwen2.5-coder:7b");
        assert_eq!(out.models["tower/qwen-14b"]["name"], "qwen-14b");
        assert_eq!(out.models["tower/qwen-14b"]["ctx"], 32768);
        Ok(())
    }

    #[test]
    fn projectors_shards_duplicates_and_missing_folders() -> TestResult {
        let dir = folder(&[
            "mmproj-vision.gguf",
            "big-00001-of-00002.gguf",
            "big-00002-of-00002.gguf",
        ])?;
        let out = run(dirs_cfg(&dir))?;
        assert_eq!(out.models.keys().collect::<Vec<_>>(), vec!["big"]);

        let dir = folder(&["m.gguf", "sub/M.gguf"])?;
        assert!(run_err(dirs_cfg(&dir))?.contains("two model files are both named `m`"));

        let e = run_err(json!({ "backends": { "laptop": { "dirs": ["/no/such/wisp/dir"] } } }))?;
        assert!(e.contains("folder `/no/such/wisp/dir` not found"), "{e}");

        let e = run_err(json!({ "backends": { "o": { "kind": "ollama", "dirs": ["/tmp"] } } }))?;
        assert!(
            e.contains("backends.o.dirs: only for backends wisp runs itself"),
            "{e}"
        );
        Ok(())
    }

    #[test]
    fn machine_conflicts_with_older_keys() -> TestResult {
        let e = run_err(json!({ "machine": "eco", "profile": "eco" }))?;
        assert!(e.contains("not both"), "{e}");
        let e =
            run_err(json!({ "machine": { "preset": "eco" }, "resources": { "max_ram_pct": 50 } }))?;
        assert!(e.contains("inside `machine"), "{e}");
        let e = run_err(json!({ "machine": { "preset": "eco", "max_ram": 50 } }))
            .err()
            .map(|e| e.to_string())
            .unwrap_or_default();
        assert!(e.contains("unknown field `max_ram`"), "{e}");
        Ok(())
    }

    #[test]
    fn explicit_configs_pass_through_unchanged() -> TestResult {
        let v = json!({
            "backends": { "laptop": { "kind": "llama_cpp" } },
            "models": { "small": { "file": "/m/3b.gguf" }, "big": { "file": "/m/7b.gguf" } },
            "roles": { "main": "smal" }
        });
        let over: LuaConfigOverrides = serde_json::from_value(v)?;
        let (out, _) = desugar(&over, &BTreeMap::new())?;
        assert_eq!(out, over);
        Ok(())
    }
}
