//! Canonical OpenAI-compatible JSON tool schemas and allow/deny filtering.

/// Return canonically sorted tool JSON schemas capped to `max_tools`.
#[must_use]
pub fn tool_schemas(max_tools: usize) -> Vec<serde_json::Value> {
    tool_schemas_filtered(max_tools, None, &[])
}

/// Return filtered tool JSON schemas respecting optional allowlist, denylist, and `max_tools`.
#[must_use]
pub fn tool_schemas_filtered(
    max_tools: usize,
    enabled: Option<&[String]>,
    disabled: &[String],
) -> Vec<serde_json::Value> {
    let mut all = vec![
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": "Apply targeted SEARCH/REPLACE diff blocks to an existing file.",
                "parameters": {
                    "type": "object",
                    "required": ["path", "blocks"],
                    "properties": {
                        "path": { "type": "string", "description": "Workspace-relative or absolute file path." },
                        "blocks": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "required": ["search", "replace"],
                                "properties": {
                                    "search": { "type": "string" },
                                    "replace": { "type": "string" }
                                }
                            }
                        }
                    }
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "grep_search",
                "description": "Search workspace files for a regular expression. Says how many matches were left out, if any.",
                "parameters": {
                    "type": "object",
                    "required": ["pattern"],
                    "properties": {
                        "pattern": { "type": "string" },
                        "path": { "type": "string" },
                        "max_matches": { "type": "integer" }
                    }
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file, or the lines start_line..end_line of it. A long result stops at a whole line and says where to continue; in long files, grep_search first and read only the range you need.",
                "parameters": {
                    "type": "object",
                    "required": ["path"],
                    "properties": {
                        "path": { "type": "string" },
                        "start_line": { "type": "integer", "minimum": 1 },
                        "end_line": { "type": "integer", "minimum": 1 }
                    }
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "run_command",
                "description": "Run a short bounded shell command pinned to harness CPUs.",
                "parameters": {
                    "type": "object",
                    "required": ["command"],
                    "properties": {
                        "command": { "type": "string" },
                        "timeout_secs": { "type": "integer", "minimum": 1, "maximum": 300 }
                    }
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "find_files",
                "description": "List workspace files (ignoring build/VCS dirs) without running shell commands.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "pattern": { "type": "string", "description": "Optional case-insensitive filter: a glob (`*.rs`, `src/**/mod.rs`) or a plain substring." },
                        "max_results": { "type": "integer", "minimum": 1, "maximum": 200 }
                    }
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "lsp_query",
                "description": "Query the connected IDE's LSP for diagnostics, definition, references, hover, or symbols.",
                "parameters": {
                    "type": "object",
                    "required": ["action"],
                    "properties": {
                        "action": { "type": "string", "enum": ["diagnostics", "definition", "references", "hover", "symbols"] },
                        "path": { "type": "string" },
                        "line": { "type": "integer", "minimum": 1 },
                        "col": { "type": "integer", "minimum": 1 },
                        "max_results": { "type": "integer", "minimum": 1, "maximum": 50 }
                    }
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "git_status",
                "description": "Show compact git branch and working tree status.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "short": { "type": "boolean" }
                    }
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "git_diff",
                "description": "Show compact unified git diff for unstaged or staged changes.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "staged": { "type": "boolean" }
                    }
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Create a new file or overwrite an existing file atomically.",
                "parameters": {
                    "type": "object",
                    "required": ["path", "content"],
                    "properties": {
                        "path": { "type": "string", "description": "Workspace-relative or absolute file path." },
                        "content": { "type": "string", "description": "Full file contents to write." }
                    }
                }
            }
        }),
    ];
    all.retain(|schema| {
        let name = schema["function"]["name"].as_str().unwrap_or("");
        let allowed = enabled.is_none_or(|list| list.iter().any(|item| item == name));
        let not_denied = !disabled.iter().any(|item| item == name);
        allowed && not_denied
    });
    // Rank by usefulness so the cap drops optional tools first, and never cap below the
    // core set: a model that cannot create files (write_file) cannot finish most tasks.
    all.sort_by_key(|schema| exposure_rank(schema["function"]["name"].as_str().unwrap_or("")));
    all.truncate(max_tools.max(CORE_TOOLS.len()));
    all
}

/// Tools every agent model is offered regardless of `max_tools_exposed`.
pub const CORE_TOOLS: [&str; 5] = [
    "read_file",
    "edit_file",
    "write_file",
    "grep_search",
    "run_command",
];

/// Exposure priority: core tools first, then optional tools in rough order of value.
fn exposure_rank(name: &str) -> usize {
    const OPTIONAL: [&str; 4] = ["find_files", "lsp_query", "git_diff", "git_status"];
    CORE_TOOLS
        .iter()
        .chain(OPTIONAL.iter())
        .position(|t| *t == name)
        .unwrap_or(usize::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(schemas: &[serde_json::Value]) -> Vec<String> {
        schemas
            .iter()
            .filter_map(|s| s["function"]["name"].as_str().map(str::to_owned))
            .collect()
    }

    #[test]
    fn small_caps_still_expose_core_tools() {
        for cap in [1, 4, 5] {
            let got = names(&tool_schemas(cap));
            for core in CORE_TOOLS {
                assert!(
                    got.iter().any(|n| n == core),
                    "cap {cap} missing {core}: {got:?}"
                );
            }
            assert_eq!(got.len(), CORE_TOOLS.len());
        }
    }

    #[test]
    fn medium_cap_drops_optional_tools_last_first() {
        let got = names(&tool_schemas(8));
        assert_eq!(got.len(), 8);
        assert!(got.iter().any(|n| n == "write_file"));
        assert!(got.iter().any(|n| n == "find_files"));
        assert!(!got.iter().any(|n| n == "git_status"));
    }

    #[test]
    fn denylist_can_still_remove_core_tools() {
        let got = names(&tool_schemas_filtered(4, None, &["write_file".to_owned()]));
        assert!(!got.iter().any(|n| n == "write_file"));
    }
}
