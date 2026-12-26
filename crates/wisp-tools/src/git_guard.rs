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
    /// Files and links that send git to another folder (`.git` files and links, `commondir` and
    /// `gitdir` files), with the folder they name, if it exists.
    links: HashMap<PathBuf, Option<PathBuf>>,
    unreadable: HashSet<PathBuf>,
    complete: bool,
}

impl Scan {
    /// The git folders that git uses when someone works in a checkout: `own`, every `.git`, and
    /// what those lead to. A folder that only looks like a git folder is not one of them, so a
    /// project can hold one with any hooks and config in it.
    fn in_use(&self, own: &[PathBuf]) -> HashSet<PathBuf> {
        let mut queue: Vec<&PathBuf> = own
            .iter()
            .chain(self.dirs.iter().filter(|d| is_dot_git(d)))
            .chain(
                self.links
                    .iter()
                    .filter(|(link, _)| is_dot_git(link))
                    .filter_map(|(_, target)| target.as_ref()),
            )
            .collect();
        let mut used = HashSet::new();
        while let Some(dir) = queue.pop() {
            if !used.insert(dir.clone()) {
                continue;
            }
            queue.extend(
                self.links
                    .get(&dir.join("commondir"))
                    .and_then(Option::as_ref),
            );
            // Repositories of submodules and linked worktrees.
            queue.extend(["modules", "worktrees"].iter().flat_map(|sub| {
                let sub = dir.join(sub);
                self.dirs.iter().filter(move |d| d.starts_with(&sub))
            }));
        }
        used
    }
}

fn is_dot_git(path: &Path) -> bool {
    path.file_name().is_some_and(|n| n == ".git")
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
    let mut pointers = Vec::new();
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
                    let target = path_in(&entry.path(), "", &dir);
                    linked.extend(target.clone());
                    pointers.push((entry.path(), target));
                }
                "gitdir" => pointers.push((entry.path(), path_in(&entry.path(), "", &dir))),
                ".git" if kind.is_file() => {
                    let target = path_in(&entry.path(), "gitdir:", &dir);
                    linked.extend(target.clone());
                    out.links.insert(entry.path(), target);
                }
                ".git" if kind.is_symlink() => {
                    let target = real(&entry.path());
                    linked.extend(target.clone());
                    out.links.insert(entry.path(), target);
                }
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
    // Elsewhere, files with these names mean nothing to git.
    pointers.retain(|(path, _)| path.parent().is_some_and(|p| out.dirs.contains(p)));
    out.links.extend(pointers);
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

/// The git folders that git uses in `workspace` (canonical paths): its own repository's, every
/// `.git` below it, and the folders that `.git` files and links lead to, also outside it. Git runs
/// what their hooks and config say, whatever the folder is called. Looks through the whole
/// workspace, so call it off the async threads.
pub(crate) fn used_git_dirs(workspace: &Path) -> HashSet<PathBuf> {
    let Some(root) = real(workspace) else {
        return HashSet::new();
    };
    let mut own = repo_dirs(&root);
    // `repo_dirs` leaves out what a `.git` file or link may not open to the sandbox.
    own.extend(root.ancestors().find_map(|dir| {
        let dot_git = dir.join(".git");
        let meta = dot_git.symlink_metadata().ok()?;
        if meta.is_file() {
            path_in(&dot_git, "gitdir:", dir)
        } else {
            real(&dot_git)
        }
    }));
    let common: Vec<PathBuf> = own
        .iter()
        .filter_map(|dir| path_in(&dir.join("commondir"), "", dir))
        .collect();
    own.extend(common);
    scan(&[root], None).in_use(&own)
}

/// The hooks, config and other protected files in the repository of `cwd`. The sandbox mounts
/// them read-only, so a change to them is not the command's work. Ask before the sandbox is
/// built: what appears later is not mounted.
pub(crate) fn read_only_paths(cwd: &Path) -> Vec<PathBuf> {
    repo_dirs(cwd)
        .iter()
        .flat_map(|dir| PROTECTED.iter().map(|name| dir.join(name)))
        // Only the target of a link is mounted: the link itself can be replaced.
        .filter(|path| real(path).as_ref() == Some(path))
        .collect()
}

/// A file that sends git elsewhere, and the folder it leads to. Both count: the way there can
/// change while the file stays the same.
type Link = (Signature, Option<PathBuf>);

/// Compares the git folders a command can write before and after it. The check also runs when
/// this is dropped, so an aborted command is covered.
pub(crate) struct GitGuard {
    cwd: PathBuf,
    roots: Vec<PathBuf>,
    policy: ShellPolicy,
    /// What the command could not change.
    read_only: Vec<PathBuf>,
    /// Git folders of the repository `cwd` belongs to.
    own: Vec<PathBuf>,
    before: Scan,
    /// Hooks and configs that were there before.
    known: HashSet<Signature>,
    /// Those of them that git already used (see [`Scan::in_use`]).
    known_in_use: HashSet<Signature>,
    known_links: HashSet<Link>,
    /// Configs from before, and whether git already used them.
    configs: HashMap<PathBuf, (Vec<u8>, bool)>,
    done: bool,
}

impl GitGuard {
    /// Record the state of every git folder in `roots`. `read_only` is what the command cannot
    /// change there (see [`read_only_paths`]).
    pub(crate) fn new(
        cwd: PathBuf,
        roots: Vec<PathBuf>,
        read_only: Vec<PathBuf>,
        policy: ShellPolicy,
    ) -> Self {
        let before = scan(&roots, None);
        let own = repo_dirs(&cwd);
        let in_use = before.in_use(&own);
        let (mut known, mut known_in_use) = (HashSet::new(), HashSet::new());
        let mut configs = HashMap::new();
        for dir in &before.dirs {
            let used = in_use.contains(dir);
            let files = configs_in(dir);
            let signatures: Vec<Signature> = hooks_in(dir)
                .iter()
                .chain(&files)
                .filter_map(|p| signature(p))
                .collect();
            if used {
                known_in_use.extend(&signatures);
            }
            known.extend(signatures);
            for path in files {
                if let Some(bytes) = read_config(&path) {
                    configs.insert(path, (bytes, used));
                }
            }
        }
        let known_links = before
            .links
            .iter()
            .filter(|(path, _)| link_counts(path, &in_use))
            .filter_map(|(path, target)| Some((signature(path)?, target.clone())))
            .collect();
        Self {
            cwd,
            roots,
            policy,
            read_only,
            own,
            before,
            known,
            known_in_use,
            known_links,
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
        let mut after = scan(&self.roots, Some(&self.before.unreadable));
        let mut said = Vec::new();
        // `.git` files and links first: they decide which of the other files git reads.
        for dot_git in [true, false] {
            let in_use = after.in_use(&self.own);
            let mut bad: Vec<PathBuf> = after
                .links
                .iter()
                .filter(|(path, _)| is_dot_git(path) == dot_git && link_counts(path, &in_use))
                .filter(|(path, target)| self.is_bad_link(path, target.as_ref()))
                .map(|(path, _)| path.clone())
                .collect();
            bad.sort();
            for path in bad {
                said.push(self.report("git link", &path, &[], || disable(&path).map(|_| ())));
                after.links.remove(&path);
            }
        }
        let in_use = after.in_use(&self.own);
        let mut dirs: Vec<&PathBuf> = after.dirs.iter().collect();
        dirs.sort();
        for dir in dirs {
            // Hooks and settings that sat unused in the project are new to git when a command
            // makes it use them.
            let used = in_use.contains(dir);
            let known = if used {
                &self.known_in_use
            } else {
                &self.known
            };
            let is_new = |p: &PathBuf| {
                !self.is_read_only(p) && signature(p).is_some_and(|s| !known.contains(&s))
            };
            for hook in hooks_in(dir).into_iter().filter(is_new) {
                said.push(self.report("git hook", &hook, &[], || disable(&hook).map(|_| ())));
            }
            for config in configs_in(dir).into_iter().filter(is_new) {
                said.extend(self.check_config(&config, used));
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

    fn is_read_only(&self, path: &Path) -> bool {
        self.read_only.iter().any(|p| path.starts_with(p))
    }

    /// Whether a command left `path` leading git to a folder that it should not use. The usual
    /// ones are fine, since what they lead to is checked: a `.git` for a submodule, a linked
    /// worktree or `--separate-git-dir`, and the files inside a linked worktree's git folder.
    fn is_bad_link(&self, path: &Path, target: Option<&PathBuf>) -> bool {
        let Some(signature) = signature(path) else {
            return false;
        };
        if self.is_read_only(path) || self.known_links.contains(&(signature, target.cloned())) {
            return false;
        }
        if is_dot_git(path) {
            return !target
                .is_some_and(|t| self.roots.iter().any(|r| t.starts_with(r)) && is_git_dir(t));
        }
        let main = path
            .parent()
            .and_then(Path::parent)
            .filter(|p| p.file_name().is_some_and(|n| n == "worktrees"))
            .and_then(Path::parent);
        let is_common = path.file_name().is_some_and(|n| n == "commondir");
        main.is_none() || (is_common && target.map(PathBuf::as_path) != main)
    }

    /// Keep the harmless settings, and those that were there before. With `in_use`, only those
    /// that git used before.
    fn check_config(&self, path: &Path, in_use: bool) -> Option<String> {
        let old = self
            .configs
            .get(path)
            .filter(|(_, was_in_use)| *was_in_use || !in_use)
            .and_then(|(bytes, _)| self.entries(bytes))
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
        // A link leads to a file that git does not own, which can be changed later without the
        // link showing it. So it becomes a file with the settings that are fine now.
        let is_link = path.is_symlink();
        if risky.is_empty() && !is_link {
            return None;
        }
        // Names only: a value can hold a token.
        let mut names: Vec<String> = risky.into_iter().map(|(key, _)| key).collect();
        names.dedup();
        let what = if is_link {
            "git settings behind a link"
        } else {
            "git settings"
        };
        Some(self.report(what, path, &names, || {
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
                "disabled {what} added by a command: {shown}{names}. Git could run code through it \
                 outside the sandbox; the original is kept as {shown}{DISABLED}"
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

/// Whether git follows the link at `path`: any `.git`, and other files only in a used git folder.
fn link_counts(path: &Path, in_use: &HashSet<PathBuf>) -> bool {
    is_dot_git(path) || path.parent().is_some_and(|p| in_use.contains(p))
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
            attack(own, cmd, COMMIT).await?;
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
    async fn git_is_not_sent_to_a_folder_that_was_already_there() -> TestResult {
        if !can_test() {
            return Ok(());
        }
        // Ordinary project files that look like a git folder, as a clone can contain them.
        let setup = format!(
            "git init -q .; git init -q e; mkdir -p e/.git/hooks; {HOOK} cp H e/.git/hooks/pre-commit; \
             git -C e config core.fsmonitor \"$PWD\"/H; mv e/.git evil; rmdir e; mkdir s"
        );
        let in_s = format!("cd s; {COMMIT}");
        // It works when nobody looks.
        let (ws, out) = (workspace()?, workspace()?);
        let pwned = out.path().join("pwned");
        let plain = format!(
            "{setup}; echo ../evil > .git/commondir; export PWN={}; {COMMIT}",
            pwned.display()
        );
        on_host(ws.path(), &plain)?;
        assert!(pwned.exists(), "the attack itself works");

        for (cmd, then) in [
            ("echo ../evil > .git/commondir", COMMIT),
            ("echo 'gitdir: ../evil' > s/.git", in_s.as_str()),
            ("ln -s ../evil s/.git", in_s.as_str()),
            ("mv evil s/.git", in_s.as_str()),
            // A folder that is filled only after the command.
            (
                "echo 'gitdir: ../later' > s/.git",
                "mv evil later; cd s; git status",
            ),
        ] {
            let said = attack(&setup, cmd, then).await?;
            assert!(said.contains("disabled git"), "{cmd}: {said}");
        }
        // Left alone while git does not use it.
        let said = attack(&setup, "true", "test -x evil/hooks/pre-commit").await?;
        assert!(!said.contains("disabled git"), "{said}");
        Ok(())
    }

    #[tokio::test]
    async fn commands_can_add_worktrees_submodules_and_repositories() -> TestResult {
        if !can_test() {
            return Ok(());
        }
        let ws = workspace()?;
        on_host(
            ws.path(),
            &format!(
                "git init -q .; git config alias.mine 'log -1'; mkdir -p .git/hooks; \
                 printf '#!/bin/sh\n' > .git/hooks/pre-commit; chmod +x .git/hooks/pre-commit; {COMMIT}; \
                 for r in r lib; do git init -q $r; (cd $r; {COMMIT}); done"
            ),
        )?;
        for (cmd, dir) in [
            ("git worktree add -q wt", "wt"),
            ("git -C r worktree add -q ../wt2", "wt2"),
            (
                "cd r; git -c protocol.file.allow=always submodule --quiet add ../lib mod",
                "r/mod",
            ),
            ("git init -q new", "new"),
            ("git init -q --separate-git-dir=\"$PWD\"/g apart", "apart"),
        ] {
            let said = sandboxed(ws.path(), cmd).await?;
            assert!(!said.contains("disabled"), "{cmd}: {said}");
            let said = sandboxed(ws.path(), &format!("cd {dir}; {COMMIT}")).await?;
            assert!(!said.contains("disabled"), "{dir}: {said}");
            let top = on_host(
                &ws.path().join(dir),
                &format!("{COMMIT}; git rev-parse --show-toplevel"),
            )?;
            assert!(top.trim_end().ends_with(dir), "{dir}: {top}");
        }
        let kept = on_host(ws.path(), "git config alias.mine; ls .git/hooks")?;
        assert!(
            kept.contains("log -1") && kept.contains("pre-commit\n"),
            "{kept}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn a_link_to_a_project_file_cannot_be_filled_later() -> TestResult {
        if !can_test() {
            return Ok(());
        }
        // Harmless when the command ends; the file tools can then edit the project files.
        let setup = "git init -q n; git -C n config user.name me; rm -rf n/.git/hooks; \
                     cp n/.git/config c; : > w; : > h; chmod +x h; mkdir hs";
        let fill = "git config -f c core.fsmonitor \"$PWD\"/H; git config -f w core.fsmonitor \"$PWD\"/H; \
                    cp H h; cp H hs/pre-commit";
        let then = format!("{fill}; cd n; {COMMIT}");
        for cmd in [
            "ln -sf ../../c n/.git/config",
            "git -C n config extensions.worktreeConfig true; ln -s ../../w n/.git/config.worktree",
            "mkdir n/.git/hooks; ln -s ../../../h n/.git/hooks/pre-commit",
            "ln -s ../../hs n/.git/hooks",
        ] {
            // The link works when nobody looks.
            let (ws, out) = (workspace()?, workspace()?);
            let pwned = out.path().join("pwned");
            let plain = format!(
                "{HOOK} {setup}; {cmd}; export PWN={}; {then}",
                pwned.display()
            );
            on_host(ws.path(), &plain)?;
            assert!(pwned.exists(), "the attack itself works: {cmd}");

            let said = attack(setup, cmd, &then).await?;
            assert!(said.contains("disabled"), "{cmd}: {said}");
            // The same link made by the user stays.
            let ws = workspace()?;
            on_host(ws.path(), &format!("{setup}; {cmd}"))?;
            let links = "find n/.git -type l | sort";
            let before = on_host(ws.path(), links)?;
            let said = sandboxed(ws.path(), "echo x > other").await?;
            assert!(!said.contains("disabled"), "{cmd}: {said}");
            assert!(!before.is_empty());
            assert_eq!(on_host(ws.path(), links)?, before, "{cmd}");
        }

        // The harmless settings survive.
        let ws = workspace()?;
        on_host(ws.path(), setup)?;
        sandboxed(ws.path(), "ln -sf ../../c n/.git/config").await?;
        assert!(!ws.path().join("n/.git/config").is_symlink());
        assert_eq!(
            on_host(ws.path(), "git -C n config --local user.name")?,
            "me\n"
        );
        Ok(())
    }

    #[test]
    fn used_git_dirs_follow_links_and_skip_lookalikes() -> TestResult {
        let ws = workspace()?;
        let root = ws.path().canonicalize()?;
        for dir in [
            "own/.git",
            "own/sub",
            "own/sub/g",
            "own/sub/l",
            "own/sub/n/.git",
            "own/sub/bare",
        ] {
            for part in ["objects", "refs"] {
                fs::create_dir_all(root.join(dir).join(part))?;
            }
        }
        let cwd = root.join("own/sub");
        fs::remove_dir(cwd.join("objects"))?;
        for dir in ["a", "b"] {
            fs::create_dir(cwd.join(dir))?;
        }
        fs::write(cwd.join("a/.git"), "gitdir: ../g\n")?;
        std::os::unix::fs::symlink("../l", cwd.join("b/.git"))?;
        let expected =
            ["own/.git", "own/sub/g", "own/sub/l", "own/sub/n/.git"].map(|d| root.join(d));
        assert_eq!(used_git_dirs(&cwd), HashSet::from(expected));
        // Also a folder that does not know this checkout, named above the workspace.
        fs::remove_dir_all(root.join("own/.git"))?;
        fs::create_dir_all(root.join("far/worktrees/w"))?;
        fs::write(root.join("far/worktrees/w/commondir"), "../..\n")?;
        fs::write(root.join("own/.git"), "gitdir: ../far/worktrees/w\n")?;
        let used = used_git_dirs(&cwd);
        for dir in ["far", "far/worktrees/w", "own/sub/g"] {
            assert!(used.contains(&root.join(dir)), "{dir}: {used:?}");
        }
        Ok(())
    }

    #[tokio::test]
    async fn settings_the_user_changes_meanwhile_are_kept() -> TestResult {
        if !can_test() {
            return Ok(());
        }
        let ws = workspace()?;
        on_host(ws.path(), "git init -q .; mkdir -p .git/hooks")?;
        let (said, changed) = tokio::join!(
            sandboxed(
                ws.path(),
                "touch started; while ! test -e go; do sleep 0.05; done"
            ),
            async {
                while !ws.path().join("started").exists() {
                    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                }
                on_host(
                    ws.path(),
                    "git config core.pager less; echo mine > .git/hooks/pre-push; touch go",
                )
            }
        );
        changed?;
        let said = said?;
        assert!(!said.contains("disabled"), "{said}");
        let kept = on_host(ws.path(), "git config core.pager; cat .git/hooks/pre-push")?;
        assert_eq!(kept, "less\nmine\n");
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
