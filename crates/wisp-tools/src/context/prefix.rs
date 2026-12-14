//! Immutable KV-prefix composition and suffix-only dynamic context injection.

use std::sync::Arc;

use serde_json::value::RawValue;

use wisp_inference::{ChatMessage, ToolCall, pre_serialize_tools};

/// Compact, static system instructions pinned at `messages[0]` for Slot 0 KV cache reuse.
pub const DEFAULT_AGENT_SYSTEM_PROMPT: &str = "\
You are wisp, a CPU-first coding agent working in the user's workspace.\n\
Rules:\n\
1. Be direct and concise. Never output filler prose before tool calls.\n\
2. Prefer targeted `edit_file` SEARCH/REPLACE blocks with 2-4 unique anchor lines instead of rewriting whole files.\n\
3. Use the workspace context and any LSP diagnostics appended to user/tool messages before spawning extra discovery calls.\n\
4. When a task is complete, summarize changes briefly with file paths and verified diagnostics.";

/// Dynamic workspace/editor context injected strictly as a suffix on the latest user or tool turn.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DynamicSuffixContext {
    /// Current working directory.
    pub cwd: Option<String>,
    /// Active IDE buffer path, cursor line, and visual selection snippet.
    pub editor_snapshot: Option<String>,
    /// Scoped LSP errors/warnings from IDE or compiler output.
    pub diagnostics: Option<String>,
}

impl DynamicSuffixContext {
    /// Render non-empty dynamic context into a compact suffix block.
    #[must_use]
    pub fn render(&self) -> Option<String> {
        let mut sections = Vec::new();
        if let Some(cwd) = self.cwd.as_deref().filter(|s| !s.trim().is_empty()) {
            sections.push(format!("cwd: {}", cwd.trim()));
        }
        if let Some(editor) = self
            .editor_snapshot
            .as_deref()
            .filter(|s| !s.trim().is_empty())
        {
            sections.push(format!("editor:\n{}", editor.trim()));
        }
        if let Some(diag) = self.diagnostics.as_deref().filter(|s| !s.trim().is_empty()) {
            sections.push(format!("lsp_diagnostics:\n{}", diag.trim()));
        }
        if sections.is_empty() {
            None
        } else {
            Some(format!("<context>\n{}\n</context>", sections.join("\n")))
        }
    }
}

/// Manages byte-identical prefix construction and append-only conversation turns.
#[derive(Debug, Clone)]
pub struct PrefixManager {
    system_prompt: String,
    tools: Arc<Vec<serde_json::Value>>,
    tools_raw_json: Option<Arc<RawValue>>,
    primary_slot: i32,
}

impl PrefixManager {
    /// Create a prefix manager with immutable `system_prompt`, sorted `tools`, and pinned `primary_slot`.
    #[must_use]
    pub fn new(
        system_prompt: impl Into<String>,
        mut tools: Vec<serde_json::Value>,
        primary_slot: i32,
    ) -> Self {
        tools.sort_by(|a, b| {
            let name_a = a["function"]["name"].as_str().unwrap_or("");
            let name_b = b["function"]["name"].as_str().unwrap_or("");
            name_a.cmp(name_b)
        });
        let tools_raw_json = pre_serialize_tools(&tools);
        Self {
            system_prompt: system_prompt.into(),
            tools: Arc::new(tools),
            tools_raw_json,
            primary_slot,
        }
    }

    /// Return the immutable system prompt pinned at message index 0.
    #[must_use]
    pub fn system_prompt(&self) -> &str {
        &self.system_prompt
    }

    /// Return the shared canonically ordered JSON tool schemas (`Arc` avoids cloning).
    #[must_use]
    pub fn tools(&self) -> &[serde_json::Value] {
        &self.tools
    }

    /// Return shared `Arc` handle to the canonically ordered tool schemas.
    #[must_use]
    pub fn tools_arc(&self) -> Arc<Vec<serde_json::Value>> {
        Arc::clone(&self.tools)
    }

    /// Return pre-serialized raw JSON array of `tools` for zero-overhead `ChatRequest` encoding.
    #[must_use]
    pub fn tools_raw_json(&self) -> Option<Arc<RawValue>> {
        self.tools_raw_json.as_ref().map(Arc::clone)
    }

    /// Return the pinned primary KV cache slot ID (`0` by default).
    #[must_use]
    pub const fn primary_slot(&self) -> i32 {
        self.primary_slot
    }

    /// Hash of the bytes this prefix sends (system prompt + tool schemas), stable within a process.
    ///
    /// Two prefixes with the same fingerprint share their KV cache; the daemon uses it to tell
    /// whether main's slot already holds the prefix a session is about to send.
    #[must_use]
    pub fn fingerprint(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.system_prompt.hash(&mut h);
        self.tools_raw_json.as_ref().map(|r| r.get()).hash(&mut h);
        h.finish()
    }

    /// Build the initial turn messages without mutating the static prefix.
    #[must_use]
    pub fn build_initial_messages(
        &self,
        user_prompt: &str,
        suffix: &DynamicSuffixContext,
    ) -> Vec<ChatMessage> {
        let content = append_suffix(user_prompt, suffix);
        vec![
            ChatMessage::system(self.system_prompt.clone()),
            ChatMessage::user(content),
        ]
    }

    /// Append an assistant turn (preserving `reasoning_content` inside an active tool loop).
    pub fn push_assistant_turn(
        messages: &mut Vec<ChatMessage>,
        content: String,
        reasoning_content: Option<String>,
        tool_calls: Vec<ToolCall>,
    ) {
        messages.push(ChatMessage::assistant(
            content,
            reasoning_content,
            tool_calls,
        ));
    }

    /// Append a `tool` result message, injecting optional refreshed `suffix` at the bottom.
    pub fn push_tool_result(
        messages: &mut Vec<ChatMessage>,
        tool_call_id: String,
        tool_output: String,
        suffix: Option<&DynamicSuffixContext>,
    ) {
        let final_content = match suffix {
            Some(s) => append_suffix(&tool_output, s),
            None => tool_output,
        };
        messages.push(ChatMessage::tool(tool_call_id, final_content));
    }

    /// Append `suffix` to the newest message (the last tool result of a turn), keeping
    /// earlier messages byte-identical for KV prefix reuse.
    pub fn append_suffix_to_last(messages: &mut [ChatMessage], suffix: &DynamicSuffixContext) {
        if let Some(last) = messages.last_mut() {
            last.content = append_suffix(&last.content, suffix);
        }
    }
}

fn append_suffix(base: &str, suffix: &DynamicSuffixContext) -> String {
    let trimmed = base.trim_end();
    match suffix.render() {
        Some(block) if !trimmed.is_empty() => format!("{trimmed}\n\n{block}"),
        Some(block) => block,
        None => trimmed.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_system_prefix_byte_identical_across_turns() {
        let tools = vec![
            serde_json::json!({"type":"function","function":{"name":"run_command"}}),
            serde_json::json!({"type":"function","function":{"name":"edit_file"}}),
        ];
        let mgr = PrefixManager::new(DEFAULT_AGENT_SYSTEM_PROMPT, tools, 0);
        assert_eq!(mgr.tools()[0]["function"]["name"], "edit_file");
        assert_eq!(mgr.tools()[1]["function"]["name"], "run_command");

        let suffix1 = DynamicSuffixContext {
            cwd: Some("/repo".to_string()),
            diagnostics: Some("src/main.rs:10 error".to_string()),
            ..DynamicSuffixContext::default()
        };
        let mut msgs = mgr.build_initial_messages("Fix compile error", &suffix1);
        let original_sys = msgs[0].clone();

        PrefixManager::push_assistant_turn(
            &mut msgs,
            String::new(),
            Some("thinking".to_string()),
            vec![ToolCall {
                id: "c1".to_string(),
                name: "edit_file".to_string(),
                arguments: "{}".to_string(),
            }],
        );
        let suffix2 = DynamicSuffixContext {
            diagnostics: Some("0 errors".to_string()),
            ..DynamicSuffixContext::default()
        };
        PrefixManager::push_tool_result(
            &mut msgs,
            "c1".to_string(),
            "applied 1 hunk".to_string(),
            Some(&suffix2),
        );

        assert_eq!(msgs[0], original_sys);
        assert!(msgs[1].content.contains("src/main.rs:10 error"));
        assert!(msgs[3].content.ends_with("</context>"));
    }
}
