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
                "description": "Search workspace files for a substring or pattern.",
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
                "description": "Read a bounded line range from a file (max 120 lines per call).",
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
                        "timeout_secs": { "type": "integer", "minimum": 1, "maximum": 120 }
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
                        "pattern": { "type": "string", "description": "Optional case-insensitive substring filter." },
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
    all.truncate(max_tools.max(1));
    all
}
