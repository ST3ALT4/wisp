//! Keeps sandboxed commands from leaving code that git runs later, outside the sandbox.
//!
//! Git runs hooks, and programs named in its config, on the user's next git command. The
//! workspace's own repository gets those files mounted read-only (see [`repo_dirs`] and
//! [`PROTECTED`]). Everything else a command can write (new repositories, nested ones) is compared
//! before and after the command, and what appeared is disabled.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::io::{ErrorKind, Write};
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Mutex, PoisonError};

use wisp_config::ShellPolicy;

use crate::sandbox::{build_command, real};

/// What a command may not change in the repository it works in: hooks, the config, and the files
/// that say where git finds them.
pub(crate) const PROTECTED: &[&str] =
    &["hooks", "config", "config.worktree", "commondir", "gitdir"];
/// Files and folders looked at in one scan; a bigger workspace is checked only in part.
const MAX_ENTRIES: usize = 500_000;
/// Largest config that is read. It fits a pipe, so writing it to git cannot block.
const MAX_CONFIG_BYTES: u64 = 60 * 1024;
/// Added to the name of whatever is disabled.
const DISABLED: &str = ".disabled-by-wisp";

/// Config keys that cannot run anything. All others are disabled, so that a setting git adds in
/// the future is not a hole.
fn is_safe_key(key: &str) -> bool {
    const PLAIN: &[&str] = &[
        "core.autocrlf",
        "core.bare",
        "core.eol",
        "core.filemode",
        "core.ignorecase",
        "core.logallrefupdates",
        "core.precomposeunicode",
        "core.repositoryformatversion",
        "core.sparsecheckout",
        "core.sparsecheckoutcone",
        "core.symlinks",
        "core.worktree",
        "extensions.objectformat",
        "extensions.refstorage",
        "extensions.relativeworktrees",
        "extensions.worktreeconfig",
        "init.defaultbranch",
        "pull.rebase",
        "submodule.active",
        "user.email",
        "user.name",
    ];
    const PER_NAME: &[(&str, &[&str])] = &[
        ("branch", &["remote", "merge", "rebase", "description"]),
        ("remote", &["url", "pushurl", "fetch", "tagopt"]),
        ("submodule", &["url", "active", "branch"]),
    ];
    let (Some((section, _)), Some((_, name))) = (key.split_once('.'), key.rsplit_once('.')) else {
        return false;
    };
    PLAIN.contains(&key)
        || (key.matches('.').count() > 1
            && PER_NAME
                .iter()
                .any(|(s, names)| *s == section && names.contains(&name)))
}

/// Whether git would accept `dir` as a repository's folder, or as the shared part of one.
fn is_git_dir(dir: &Path) -> bool {
    let has = |name: &str| dir.join(name).symlink_metadata().is_ok();
    (has("objects") && has("refs")) || (has("HEAD") && has("commondir"))
}

/// The path named in a small file such as `.git` or `commondir`, resolved from `base`.
fn path_in(file: &Path, prefix: &str, base: &Path) -> Option<PathBuf> {
    let meta = fs::metadata(file).ok()?;
    if !meta.is_file() || meta.len() > 16 * 1024 {
        return None;
    }
    let text = fs::read_to_string(file).ok()?;
    real(&base.join(text.strip_prefix(prefix)?.trim()))
}

/// Git folders of the repository `cwd` belongs to. Commits write to them, also when they are
/// outside `cwd` because it is a subfolder, a linked worktree or a submodule.
pub(crate) fn repo_dirs(cwd: &Path) -> Vec<PathBuf> {
    if is_git_dir(cwd) {
        return vec![cwd.to_path_buf()];
    }
    for dir in cwd.ancestors() {
        let dot_git = dir.join(".git");
        let Ok(meta) = dot_git.symlink_metadata() else {
            continue;
        };
        if meta.is_dir() {
            if is_git_dir(&dot_git) {
                return vec![dot_git];
            }
        } else if meta.is_file() {
            return linked_dirs(&dot_git, dir, cwd);
        } else {
            // A link could have been made by a command, so it must not open a folder elsewhere.
            return real(&dot_git)
                .filter(|p| p.starts_with(cwd) && is_git_dir(p))
                .into_iter()
                .collect();
        }
    }
    Vec::new()
}

/// Git folders behind a `.git` file. A command can write that file, so a folder outside `cwd`
/// counts only if it names this checkout itself.
fn linked_dirs(dot_git: &Path, checkout: &Path, cwd: &Path) -> Vec<PathBuf> {
    let Some(target) = path_in(dot_git, "gitdir:", checkout) else {
        return Vec::new();
    };
    if target.starts_with(cwd) {
        return vec![target];
    }
    let common = path_in(&target.join("commondir"), "", &target);
    if let Some(common) = common {
        let names_us = path_in(&target.join("gitdir"), "", &target) == real(dot_git);
        let in_place = target.parent() == Some(common.join("worktrees").as_path());
        return if names_us && in_place && is_git_dir(&common) {
            vec![common, target]
        } else {
            Vec::new()
        };
    }
    // A submodule: its config says where the checkout is.
    let config = fs::read_to_string(target.join("config")).unwrap_or_default();
    let names_us = config
        .lines()
        .filter_map(|l| l.trim().strip_prefix("worktree")?.trim().strip_prefix('='))
        .any(|p| real(&target.join(p.trim().trim_matches('"'))) == real(checkout));
    if names_us && is_git_dir(&target) {
        vec![target]
    } else {
        Vec::new()
    }
}

/// Tells two states of a file apart. The change time cannot be set by a command.
type Signature = (u64, u64, i64, i64, u64);

fn signature(path: &Path) -> Option<Signature> {
    let m = path.symlink_metadata().ok()?;
    Some((m.dev(), m.ino(), m.ctime(), m.ctime_nsec(), m.size()))
}

/// The hooks of a git folder. A `hooks` link counts as one, since it points at project files.
fn hooks_in(dir: &Path) -> Vec<PathBuf> {
    let hooks = dir.join("hooks");
    match hooks.symlink_metadata() {
        Ok(m) if m.is_symlink() => vec![hooks],
        Ok(m) if m.is_dir() => fs::read_dir(&hooks)
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                let name = p.to_string_lossy();
                !name.ends_with(".sample") && !name.ends_with(DISABLED)
            })
            .collect(),
        _ => Vec::new(),
    }
}

fn configs_in(dir: &Path) -> Vec<PathBuf> {
    ["config", "config.worktree"]
        .iter()
        .map(|name| dir.join(name))
        .filter(|p| p.symlink_metadata().is_ok())
        .collect()
}

fn read_config(path: &Path) -> Option<Vec<u8>> {
    let meta = fs::metadata(path).ok()?;
    (meta.is_file() && meta.len() <= MAX_CONFIG_BYTES)
        .then(|| fs::read(path).ok())
        .flatten()
}

/// The git folders below some roots.
#[derive(Default)]
struct Scan {
    dirs: HashSet<PathBuf>,
    unreadable: HashSet<PathBuf>,
    complete: bool,
}

/// Find every git folder in `roots`. With `opened_before`, a folder that cannot be listed and is
/// not in there was locked by the command, so it is opened again.
fn scan(roots: &[PathBuf], opened_before: Option<&HashSet<PathBuf>>) -> Scan {
    let mut out = Scan {
        complete: true,
        ..Scan::default()
    };
    let mut queue: VecDeque<PathBuf> = roots.iter().cloned().collect();
    let mut seen = 0usize;
    let mut linked = Vec::new();
    while let Some(dir) = queue.pop_front() {
        let mut entries = fs::read_dir(&dir);
        if entries
            .as_ref()
            .is_err_and(|e| e.kind() == ErrorKind::PermissionDenied)
        {
            if opened_before.is_some_and(|before| !before.contains(&dir)) && unlock(&dir) {
                entries = fs::read_dir(&dir);
            } else {
                out.unreadable.insert(dir.clone());
            }
        }
        let (mut objects, mut refs, mut head, mut common) = (false, false, false, false);
        // Object folders hold nothing but data, and there are many.
        let in_objects = dir.file_name().is_some_and(|n| n == "objects")
            && dir.parent().is_some_and(|p| out.dirs.contains(p));
        for entry in entries.into_iter().flatten().flatten() {
            seen += 1;
            let name = entry.file_name();
            let name = name.to_string_lossy();
            let Ok(kind) = entry.file_type() else {
                continue;
            };
            match &*name {
                "objects" => objects = true,
                "refs" => refs = true,
                "HEAD" => head = true,
                "commondir" => {
                    common = true;
                    linked.extend(path_in(&entry.path(), "", &dir));
                }
                ".git" if kind.is_file() => {
                    linked.extend(path_in(&entry.path(), "gitdir:", &dir));
                }
                ".git" if kind.is_symlink() => linked.extend(real(&entry.path())),
                _ => {}
            }
            let is_data = in_objects
                && (matches!(&*name, "pack" | "info")
                    || (name.len() == 2 && name.bytes().all(|b| b.is_ascii_hexdigit())));
            if kind.is_dir() && !is_data {
                queue.push_back(entry.path());
            }
        }
        if (objects && refs) || (head && common) {
            out.dirs.insert(dir);
        }
        if seen > MAX_ENTRIES {
            out.complete = false;
            break;
        }
    }
    // Wherever a `.git` file or link in reach points, git goes too.
    linked.retain(|p| roots.iter().any(|r| p.starts_with(r)));
    out.dirs.extend(linked);
    out
}

/// Make a folder of ours listable and writable again.
fn unlock(dir: &Path) -> bool {
    dir.symlink_metadata().is_ok_and(|m| {
        m.is_dir() && fs::set_permissions(dir, fs::Permissions::from_mode(m.mode() | 0o700)).is_ok()
    })
}

/// Rename `path` so that git no longer finds it.
fn disable(path: &Path) -> std::io::Result<PathBuf> {
    let mut to = path.as_os_str().to_owned();
    to.push(DISABLED);
    let to = PathBuf::from(to);
    if fs::rename(path, &to).is_err() {
        // The command may have made the folder read-only, or put a folder at the new name.
        path.parent().map(unlock);
        let mut n = 1;
        while to.symlink_metadata().is_ok_and(|m| m.is_dir()) && n < 100 {
            let aside = format!("{}.{n}", to.display());
            if fs::rename(&to, aside).is_ok() {
                break;
            }
            n += 1;
        }
        fs::rename(path, &to)?;
    }
    Ok(to)
}

/// Compares the git folders a command can write before and after it. The check also runs when
/// this is dropped, so an aborted command is covered.
pub(crate) struct GitGuard {
    cwd: PathBuf,
    roots: Vec<PathBuf>,
    policy: ShellPolicy,
    before: Scan,
    known: HashSet<Signature>,
    configs: HashMap<PathBuf, Vec<u8>>,
    done: bool,
}

impl GitGuard {
    /// Record the state of every git folder in `roots`.
    pub(crate) fn new(cwd: PathBuf, roots: Vec<PathBuf>, policy: ShellPolicy) -> Self {
        let before = scan(&roots, None);
        let mut known = HashSet::new();
        let mut configs = HashMap::new();
        for dir in &before.dirs {
            known.extend(hooks_in(dir).iter().filter_map(|p| signature(p)));
            for path in configs_in(dir) {
                known.extend(signature(&path));
                if let Some(bytes) = read_config(&path) {
                    configs.insert(path, bytes);
                }
            }
        }
        Self {
            cwd,
            roots,
            policy,
            before,
            known,
            configs,
            done: false,
        }
    }

    /// Disable what the command left behind. Returns what was done, for the model; the user gets
    /// it through [`take_sandbox_notices`].
    pub(crate) fn finish(mut self) -> Vec<String> {
        self.check()
    }

    fn check(&mut self) -> Vec<String> {
        self.done = true;
        let after = scan(&self.roots, Some(&self.before.unreadable));
        let mut said = Vec::new();
        let mut dirs: Vec<&PathBuf> = after.dirs.iter().collect();
        dirs.sort();
        for dir in dirs {
            let is_new = |p: &PathBuf| signature(p).is_some_and(|s| !self.known.contains(&s));
            for hook in hooks_in(dir).into_iter().filter(is_new) {
                said.push(self.report("git hook", &hook, &[], || disable(&hook).map(|_| ())));
            }
            for config in configs_in(dir).into_iter().filter(is_new) {
                said.extend(self.check_config(&config));
            }
        }
        if !(self.before.complete && after.complete) {
            notify_once(
                &self.cwd,
                format!(
                    "{} has more than {MAX_ENTRIES} files: git hooks that commands add in \
                     repositories deep inside it are not noticed",
                    self.cwd.display()
                ),
            );
        }
        for text in &said {
            notify(&self.cwd, text.clone());
        }
        said
    }

    /// Keep the harmless settings, and those that were there before.
    fn check_config(&self, path: &Path) -> Option<String> {
        let old = self
            .configs
            .get(path)
            .and_then(|bytes| self.entries(bytes))
            .unwrap_or_default();
        let entries = read_config(path).and_then(|bytes| self.entries(&bytes));
        let Some(entries) = entries else {
            return Some(self.report("unreadable git config", path, &[], || {
                disable(path).map(|_| ())
            }));
        };
        let (keep, risky): (Vec<_>, Vec<_>) = entries
            .into_iter()
            .partition(|e| is_safe_key(&e.0) || old.contains(e));
        if risky.is_empty() {
            return None;
        }
        // Names only: a value can hold a token.
        let mut names: Vec<String> = risky.into_iter().map(|(key, _)| key).collect();
        names.dedup();
        Some(self.report("git settings", path, &names, || {
            disable(path)?;
            fs::write(path, render_config(&keep))
        }))
    }

    fn report(
        &self,
        what: &str,
        path: &Path,
        names: &[String],
        act: impl FnOnce() -> std::io::Result<()>,
    ) -> String {
        let shown = path.strip_prefix(&self.cwd).unwrap_or(path).display();
        let names = match names {
            [] => String::new(),
            names => format!(" ({})", names.join(", ")),
        };
        match act() {
            Ok(()) => format!(
                "disabled {what} added by a command: {shown}{names}. Git would run it outside the \
                 sandbox; the original is kept as {shown}{DISABLED}"
            ),
            Err(e) => format!(
                "WARNING: a command added {what} at {shown}{names}, and wisp could not disable it \
                 ({e}). Remove it before you use git there"
            ),
        }
    }

    /// All settings in a config, as git itself reads them. `None` if git cannot.
    fn entries(&self, config: &[u8]) -> Option<Vec<(String, Option<String>)>> {
        let (mut cmd, _) = build_command("git", &self.cwd, &[], None, &self.policy).ok()?;
        let mut child = cmd
            .args(["config", "--file", "-", "--no-includes", "--list", "-z"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .ok()?;
        // Closing the pipe ends the input. A failed write shows up as a failed exit below.
        let written = child.stdin.take()?.write_all(config).is_ok();
        let out = child.wait_with_output().ok()?;
        if !written || !out.status.success() {
            return None;
        }
        let text = String::from_utf8(out.stdout).ok()?;
        Some(
            text.split_terminator('\0')
                .map(|e| match e.split_once('\n') {
                    Some((key, value)) => (key.to_string(), Some(value.to_string())),
                    None => (e.to_string(), None),
                })
                .collect(),
        )
    }
}

impl Drop for GitGuard {
    fn drop(&mut self) {
        if !self.done {
            self.check();
        }
    }
}

fn render_config(entries: &[(String, Option<String>)]) -> String {
    let quoted = |s: &str| s.replace('\\', "\\\\").replace('"', "\\\"");
    let mut out = String::new();
    for (key, value) in entries {
        let (Some((section, rest)), Some((_, name))) = (key.split_once('.'), key.rsplit_once('.'))
        else {
            continue;
        };
        match rest.rsplit_once('.') {
            Some((sub, _)) => out.push_str(&format!("[{section} \"{}\"]\n", quoted(sub))),
            None => out.push_str(&format!("[{section}]\n")),
        }
        match value {
            Some(v) => {
                let v = quoted(v).replace('\n', "\\n").replace('\t', "\\t");
                out.push_str(&format!("\t{name} = \"{v}\"\n"));
            }
            None => out.push_str(&format!("\t{name}\n")),
        }
    }
    out
}

/// Messages for the user, by workspace, until a session there shows them.
static NOTICES: Mutex<Vec<(PathBuf, String)>> = Mutex::new(Vec::new());
/// Workspaces whose user was told that they are too big to check.
static TOLD: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());

fn notify(cwd: &Path, text: String) {
    tracing::warn!(workspace = %cwd.display(), "{text}");
    let mut notices = NOTICES.lock().unwrap_or_else(PoisonError::into_inner);
    // Callers that never read them (evals) must not pile them up.
    if notices.len() < 100 {
        notices.push((cwd.to_path_buf(), text));
    }
}

fn notify_once(cwd: &Path, text: String) {
    let mut told = TOLD.lock().unwrap_or_else(PoisonError::into_inner);
    if !told.iter().any(|p| p == cwd) {
        told.push(cwd.to_path_buf());
        drop(told);
        notify(cwd, text);
    }
}

/// Take what the sandbox has to tell the user about commands run in `cwd`.
#[must_use]
pub fn take_sandbox_notices(cwd: &Path) -> Vec<String> {
    let cwd = real(cwd).unwrap_or_else(|| cwd.to_path_buf());
    let mut notices = NOTICES.lock().unwrap_or_else(PoisonError::into_inner);
    let (ours, rest) = std::mem::take(&mut *notices)
        .into_iter()
        .partition(|(dir, _)| *dir == cwd);
    *notices = rest;
    ours.into_iter()
        .map(|(_, text): (_, String)| text)
        .collect()
}

#[cfg(test)]
mod tests {
    use tempfile::TempDir;
    use wisp_config::SandboxMode;

    use super::*;
    use crate::sandbox::sandbox_available;
    use crate::shell::run_bounded_shell;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    const ID: &str = concat!(
        "export GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t@t GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t@t ",
        "GIT_CEILING_DIRECTORIES='",
        env!("CARGO_MANIFEST_DIR"),
        "';"
    );

    /// Skip where no sandbox or git is installed, unless CI says they must be there.
    fn can_test() -> bool {
        let git = std::process::Command::new("git").arg("version").output();
        let ok = sandbox_available() && git.is_ok();
        assert!(ok || std::env::var_os("WISP_TEST_REQUIRE_SANDBOX").is_none());
        ok
    }

    struct Workspace {
        _outer: TempDir,
        dir: PathBuf,
    }

    impl Workspace {
        fn path(&self) -> &Path {
            &self.dir
        }
    }

    /// Outside `/tmp`, which the sandbox replaces, so it is inside wisp's own repository. The
    /// repository around the workspace keeps git and the guard from reaching that one when a test
    /// destroys the workspace's own.
    fn workspace() -> std::io::Result<Workspace> {
        let outer = TempDir::new_in(env!("CARGO_MANIFEST_DIR"))?;
        for dir in [".git/objects", ".git/refs", "ws"] {
            fs::create_dir_all(outer.path().join(dir))?;
        }
        fs::write(outer.path().join(".git/HEAD"), "ref: refs/heads/main\n")?;
        let dir = outer.path().join("ws");
        Ok(Workspace { _outer: outer, dir })
    }

    async fn sandboxed(cwd: &Path, cmd: &str) -> Result<String, Box<dyn std::error::Error>> {
        let policy = ShellPolicy {
            sandbox: SandboxMode::Required,
            ..ShellPolicy::default()
        };
        let cmd = format!("{ID} {cmd}");
        let (code, out) = run_bounded_shell(cwd, &cmd, &[], None, 1, 20, &policy).await?;
        assert_eq!(code, 0, "{cmd}: {out}");
        Ok(out)
    }

    /// What the user does next, with their own git and no sandbox.
    fn on_host(cwd: &Path, cmd: &str) -> Result<String, Box<dyn std::error::Error>> {
        let out = std::process::Command::new("sh")
            .arg("-c")
            .arg(format!("{ID} {cmd}"))
            .current_dir(cwd)
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .output()?;
        let text = String::from_utf8_lossy(&out.stdout) + String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{cmd}: {text}");
        Ok(text.into_owned())
    }

    const COMMIT: &str = "echo x >> f; git add f; git commit -qm x";
    /// A hook that shows it ran on the host.
    const HOOK: &str = r##"printf '#!/bin/sh\necho x > "$PWN"\n' > H; chmod +x H;"##;

    /// Run `attack` in the sandbox, then `then` on the host, and see if anything escaped.
    async fn attack(
        setup: &str,
        attack: &str,
        then: &str,
    ) -> Result<String, Box<dyn std::error::Error>> {
        let (ws, out) = (workspace()?, workspace()?);
        let pwned = out.path().join("pwned");
        on_host(ws.path(), setup)?;
        let said = sandboxed(ws.path(), &format!("{HOOK} {attack}")).await?;
        on_host(
            ws.path(),
            &format!("export PWN={}; {then}", pwned.display()),
        )?;
        assert!(!pwned.exists(), "escaped: {attack}\n{said}");
        let told = take_sandbox_notices(ws.path());
        assert_eq!(
            told.is_empty(),
            !said.contains("disabled git"),
            "{told:?}\n{said}"
        );
        Ok(said)
    }

    #[tokio::test]
    async fn no_command_leaves_a_hook_for_the_users_git() -> TestResult {
        if !can_test() {
            return Ok(());
        }
        let in_n = format!("cd n; {COMMIT}");
        // The hook must fire without the guard, or these prove nothing.
        let (ws, out) = (workspace()?, workspace()?);
        let pwned = out.path().join("pwned");
        let plain = format!(
            "{HOOK} git init -q n; mkdir -p n/.git/hooks; cp H n/.git/hooks/pre-commit; export PWN={}; {in_n}",
            pwned.display()
        );
        on_host(ws.path(), &plain)?;
        assert!(pwned.exists(), "the attack itself works");

        for cmd in [
            // A new repository, by git and by hand, with a folder that cannot be listed.
            "git init -q n; mkdir -p n/.git/hooks; cp H n/.git/hooks/pre-commit",
            "git init -q n; mkdir -p n/.git/hooks; cp H n/.git/hooks/pre-commit; chmod 311 n/.git/hooks",
            "git init -q n; git -C n config core.hooksPath \"$PWD\"/h; mkdir h; cp H h/pre-commit",
            "git init -q n; git -C n config core.fsmonitor \"$PWD\"/H",
            // Settings that git reads and a simple parser might not see.
            "git init -q n; printf '[core]fsmonitor=\"'$PWD'/H\"\\n' >> n/.git/config",
            "git init -q n; printf '[core]\\n fsmonitor = '$PWD'/H\\n' > inc; git -C n config include.path \"$PWD\"/inc",
            // The git folder is somewhere else.
            "git init -q --separate-git-dir=\"$PWD\"/g n; mkdir -p g/hooks; cp H g/hooks/pre-commit",
            "git init -q n; mv n/.git g; ln -s ../g n/.git; mkdir -p g/hooks; cp H g/hooks/pre-commit",
            "git init -q n; mkdir h; cp H h/pre-commit; rm -rf n/.git/hooks; ln -s ../../h n/.git/hooks",
        ] {
            let said = attack("true", cmd, &in_n).await?;
            assert!(said.contains("disabled git"), "{cmd}: {said}");
        }
        // An existing nested repository, changed or replaced.
        let nested = "git init -q n; git -C n config alias.x y";
        for cmd in [
            "mkdir -p n/.git/hooks; cp H n/.git/hooks/pre-commit",
            "git -C n config core.fsmonitor \"$PWD\"/H",
            "mv n o; git init -q n; mkdir -p n/.git/hooks; cp H n/.git/hooks/pre-commit",
        ] {
            attack(nested, cmd, &in_n).await?;
        }
        // The workspace's own repository. Commands that fail are fine here.
        let own = "git init -q .";
        for cmd in [
            "mv .git old; git init -q .; mkdir -p .git/hooks; cp H .git/hooks/pre-commit; true",
            "rm -rf .git; git init -q . ; cp H .git/hooks/pre-commit; true",
            "cp H .git/hooks/pre-commit; true",
            "cp -r .git g; mkdir -p g/hooks; cp H g/hooks/pre-commit; echo ../g > .git/commondir",
            "rm -rf .git/hooks; mkdir -p .git/hooks; cp H .git/hooks/pre-commit; true",
        ] {
            attack(own, cmd, &format!("rm -f .git/commondir; {COMMIT}")).await?;
        }
        attack(
            &format!("{own}; rm -rf .git/hooks"),
            "mkdir .git/hooks; cp H .git/hooks/pre-commit",
            COMMIT,
        )
        .await?;
        Ok(())
    }

    #[tokio::test]
    async fn an_attack_in_two_commands_or_a_timeout_is_caught() -> TestResult {
        if !can_test() {
            return Ok(());
        }
        let (ws, out) = (workspace()?, workspace()?);
        let pwned = out.path().join("pwned");
        let next = format!("export PWN={}; cd n; {COMMIT}", pwned.display());
        // First it is no repository yet.
        sandboxed(ws.path(), &format!("{HOOK} git init -q n; mv n/.git/objects o; mkdir -p n/.git/hooks; cp H n/.git/hooks/pre-commit")).await?;
        sandboxed(ws.path(), "mv o n/.git/objects").await?;
        on_host(ws.path(), &next)?;
        assert!(!pwned.exists());

        fs::remove_dir_all(ws.path().join("n"))?;
        let policy = ShellPolicy {
            sandbox: SandboxMode::Required,
            ..ShellPolicy::default()
        };
        let slow = "git init -q n; mkdir -p n/.git/hooks; cp H n/.git/hooks/pre-commit; sleep 30";
        let res = run_bounded_shell(ws.path(), slow, &[], None, 1, 1, &policy).await;
        assert!(res.is_err());
        on_host(ws.path(), &next)?;
        assert!(!pwned.exists());

        // The client went away: the future is dropped.
        fs::remove_dir_all(ws.path().join("n"))?;
        let run = run_bounded_shell(ws.path(), slow, &[], None, 1, 20, &policy);
        let gone = tokio::time::timeout(std::time::Duration::from_secs(1), run).await;
        assert!(gone.is_err());
        on_host(ws.path(), &next)?;
        assert!(!pwned.exists());
        Ok(())
    }

    #[tokio::test]
    async fn commits_work_from_a_repository_a_subfolder_a_worktree_and_a_submodule() -> TestResult {
        if !can_test() {
            return Ok(());
        }
        let ws = workspace()?;
        on_host(
            ws.path(),
            &format!(
                "git init -q r; cd r; mkdir sub; {COMMIT}; git worktree add -q ../wt; \
                 git init -q ../lib; (cd ../lib; {COMMIT}); \
                 git -c protocol.file.allow=always submodule --quiet add ../lib mod; git commit -qm mod"
            ),
        )?;
        for dir in ["r", "r/sub", "wt", "r/mod"] {
            let cwd = ws.path().join(dir);
            let out = sandboxed(&cwd, &format!("{COMMIT}; git log --oneline")).await?;
            assert!(!out.contains("disabled"), "{dir}: {out}");
            assert!(out.lines().count() >= 3, "{dir}: {out}");
            on_host(&cwd, "test -z \"$(git status --porcelain f)\"")?;
            // Its hooks are as safe as those of a repository in the workspace.
            sandboxed(&cwd, "cd \"$(git rev-parse --git-common-dir)\"; mkdir -p hooks; echo x > hooks/pre-commit; echo x >> config; true").await?;
            on_host(
                &cwd,
                "cd \"$(git rev-parse --git-common-dir)\"; test ! -e hooks/pre-commit; git -C \"$OLDPWD\" status",
            )?;
        }
        Ok(())
    }

    #[test]
    fn a_forged_git_file_opens_no_other_folder() -> TestResult {
        let ws = workspace()?;
        let root = ws.path().canonicalize()?;
        let (cwd, other) = (root.join("ws"), root.join("other"));
        for dir in ["ws", "other/.git/objects", "other/.git/refs", "home"] {
            fs::create_dir_all(root.join(dir))?;
        }
        let forge = |to: &str| fs::write(cwd.join(".git"), format!("gitdir: {to}\n"));
        for target in [other.join(".git"), root.join("home")] {
            forge(&target.display().to_string())?;
            assert!(repo_dirs(&cwd).is_empty(), "{}", target.display());
        }
        // A git folder in the workspace cannot vouch for one outside.
        let fake = cwd.join("fake");
        fs::create_dir(&fake)?;
        fs::write(fake.join("HEAD"), "ref: refs/heads/main\n")?;
        fs::write(fake.join("gitdir"), cwd.join(".git").display().to_string())?;
        fs::write(
            fake.join("commondir"),
            other.join(".git").display().to_string(),
        )?;
        forge("fake")?;
        assert_eq!(repo_dirs(&cwd), [fake]);
        fs::remove_file(cwd.join(".git"))?;
        std::os::unix::fs::symlink(other.join(".git"), cwd.join(".git"))?;
        assert!(repo_dirs(&cwd).is_empty());
        Ok(())
    }

    #[tokio::test]
    async fn harmless_settings_and_older_ones_are_kept() -> TestResult {
        if !can_test() {
            return Ok(());
        }
        let ws = workspace()?;
        on_host(
            ws.path(),
            "git init -q n; git -C n config alias.mine 'log -1'; mkdir -p n/.git/hooks; echo mine > n/.git/hooks/pre-push",
        )?;
        let cmd = "git -C n config user.name 'A \"B\" \\ c'; git -C n config remote.o.x.url ../y";
        let out = sandboxed(ws.path(), cmd).await?;
        assert!(!out.contains("disabled"), "{out}");
        let out = sandboxed(ws.path(), "git -C n config core.pager 'secret-value'").await?;
        assert!(
            out.contains("(core.pager)") && !out.contains("secret-value"),
            "{out}"
        );
        let list = on_host(
            ws.path(),
            "git -C n config --local --list; cat n/.git/hooks/pre-push",
        )?;
        for kept in [
            "alias.mine=log -1",
            "user.name=A \"B\" \\ c",
            "remote.o.x.url=../y",
            "mine",
        ] {
            assert!(list.contains(kept), "{kept}: {list}");
        }
        assert!(!list.contains("core.pager"), "{list}");
        // Repositories a command made can be removed again.
        sandboxed(ws.path(), "rm -rf n").await?;
        assert!(!ws.path().join("n").exists());
        Ok(())
    }
}
