//! Shared OpenAI-compatible SSE stream parser and streaming event bridge.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use bytes::Bytes;
use serde::Deserialize;
use tokio::sync::mpsc;
use wisp_proto::{BackendKind, InferenceStats};

use super::{
    MAX_STREAM_LINE_BYTES, StreamEvent, ToolCall, ended_early, for_each_complete_line, new_call_id,
};
use crate::InferenceError;

/// How long the end of a response may lag behind `[DONE]`.
const END_OF_BODY_WAIT: Duration = Duration::from_secs(1);

#[derive(Debug, Default)]
struct PartialToolCall {
    id: Option<String>,
    name: String,
    arguments: String,
}

/// Incremental OpenAI delta `tool_calls` assembler across SSE chunks.
#[derive(Debug, Default)]
pub struct ToolCallAccumulator {
    calls: BTreeMap<usize, PartialToolCall>,
}

impl ToolCallAccumulator {
    /// Append incremental tool call delta fields by index.
    pub fn push(
        &mut self,
        index: usize,
        id: Option<&str>,
        name: Option<&str>,
        args_delta: Option<&str>,
    ) {
        let entry = self.calls.entry(index).or_default();
        if let Some(id_val) = id
            && !id_val.is_empty()
        {
            entry.id = Some(id_val.to_string());
        }
        // Some servers repeat the whole name with every piece of the arguments.
        if let Some(name_val) = name
            && !name_val.is_empty()
            && entry.name != name_val
        {
            entry.name.push_str(name_val);
        }
        if let Some(arg_val) = args_delta {
            entry.arguments.push_str(arg_val);
        }
    }

    /// The call a delta without `index` belongs to: a new one, or the last one continued.
    fn index_for(&self, id: Option<&str>, name: Option<&str>, args: Option<&str>) -> usize {
        let Some((&last, call)) = self.calls.last_key_value() else {
            return 0;
        };
        let given = |v: Option<&str>| v.is_some_and(|v| !v.is_empty());
        if given(id) {
            let known = self.calls.iter().find(|(_, c)| c.id.as_deref() == id);
            return known.map_or(last + 1, |(index, _)| *index);
        }
        let complete = || {
            serde_json::from_str::<serde::de::IgnoredAny>(&call.arguments).is_ok() && given(args)
        };
        if given(name) && (name != Some(call.name.as_str()) || complete()) {
            return last + 1;
        }
        last
    }

    /// Drain all assembled tool calls ordered by index.
    pub fn take_all(&mut self) -> Vec<ToolCall> {
        let taken = std::mem::take(&mut self.calls);
        taken
            .into_iter()
            .filter(|(_, p)| !p.name.is_empty())
            .map(|(_, p)| ToolCall {
                id: p.id.unwrap_or_else(new_call_id),
                name: p.name,
                arguments: p.arguments,
            })
            .collect()
    }
}

/// Some servers write `null` for a list that is empty.
fn null_as_empty<'de, D, T>(de: D) -> Result<Vec<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    Ok(Option::deserialize(de)?.unwrap_or_default())
}

#[derive(Debug, Deserialize)]
struct OpenAiSseChunk {
    #[serde(default, deserialize_with = "null_as_empty")]
    choices: Vec<OpenAiSseChoice>,
    #[serde(default)]
    usage: Option<OpenAiUsage>,
    #[serde(default)]
    timings: Option<LlamaTimings>,
    /// Sent mid-stream when generation fails after the response already started.
    #[serde(default)]
    error: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct OpenAiSseChoice {
    #[serde(default)]
    finish_reason: Option<String>,
    #[serde(default)]
    delta: Option<OpenAiSseDelta>,
}

#[derive(Debug, Deserialize)]
struct OpenAiSseDelta {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    reasoning: Option<String>,
    #[serde(default, deserialize_with = "null_as_empty")]
    tool_calls: Vec<OpenAiSseToolCallDelta>,
}

#[derive(Debug, Deserialize)]
struct OpenAiSseToolCallDelta {
    #[serde(default)]
    index: Option<usize>,
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    function: Option<OpenAiSseFunctionDelta>,
}

#[derive(Debug, Deserialize)]
struct OpenAiSseFunctionDelta {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    arguments: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OpenAiUsage {
    prompt_tokens: Option<u32>,
    completion_tokens: Option<u32>,
}

#[derive(Debug, Deserialize)]
struct LlamaTimings {
    prompt_n: Option<u32>,
    prompt_ms: Option<f64>,
    predicted_n: Option<u32>,
    predicted_ms: Option<f64>,
    cache_n: Option<u32>,
}

/// Decoded outcome from one SSE `data:` line.
#[derive(Debug, PartialEq)]
pub enum SseOutcome {
    /// Incremental reasoning/thinking text.
    ReasoningDelta(String),
    /// Incremental assistant text.
    Delta(String),
    /// Incremental tool call delta.
    ToolCallDelta {
        /// Tool call index within the completion choice.
        index: usize,
        /// Optional call ID.
        id: Option<String>,
        /// Optional tool name.
        name: Option<String>,
        /// Incremental JSON argument fragment.
        arguments_delta: String,
    },
    /// Completion timing and token statistics.
    Stats(InferenceStats),
    /// The server gave a finish reason: the answer is complete even without `[DONE]`.
    Finished {
        /// It stopped at a token limit instead of ending by itself.
        cut_off: bool,
    },
    /// Terminal `[DONE]` marker.
    DoneMarker,
}

/// Parse one OpenAI-compatible SSE line into zero or more [`SseOutcome`]s.
pub fn parse_sse_line(
    line: &str,
    model_name: &str,
    backend_kind: BackendKind,
    started: Instant,
    ttft_ms: &mut Option<u64>,
    tool_acc: &mut ToolCallAccumulator,
) -> Result<Vec<SseOutcome>, InferenceError> {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with(':') {
        return Ok(Vec::new());
    }
    let Some(data) = trimmed.strip_prefix("data:") else {
        return Ok(Vec::new());
    };
    let payload = data.trim();
    if payload == "[DONE]" {
        return Ok(vec![SseOutcome::DoneMarker]);
    }

    let chunk: OpenAiSseChunk = serde_json::from_str(payload)?;
    if let Some(err) = chunk.error.filter(|e| !e.is_null()) {
        let text = err
            .get("message")
            .and_then(serde_json::Value::as_str)
            .map_or_else(|| err.to_string(), ToString::to_string);
        return Err(InferenceError::Backend(format!(
            "the model server reported an error: {text}"
        )));
    }
    let mut outcomes = Vec::new();

    if let Some(choice) = chunk.choices.first()
        && let Some(delta) = choice.delta.as_ref()
    {
        if let Some(reasoning) = delta
            .reasoning_content
            .as_ref()
            .or(delta.reasoning.as_ref())
            && !reasoning.is_empty()
        {
            if ttft_ms.is_none() {
                *ttft_ms = Some(u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX));
            }
            outcomes.push(SseOutcome::ReasoningDelta(reasoning.clone()));
        }

        if let Some(text) = delta.content.as_ref()
            && !text.is_empty()
        {
            if ttft_ms.is_none() {
                *ttft_ms = Some(u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX));
            }
            outcomes.push(SseOutcome::Delta(text.clone()));
        }

        for tc in &delta.tool_calls {
            let fn_name = tc.function.as_ref().and_then(|f| f.name.as_deref());
            let fn_args = tc.function.as_ref().and_then(|f| f.arguments.as_deref());
            let index = tc
                .index
                .unwrap_or_else(|| tool_acc.index_for(tc.id.as_deref(), fn_name, fn_args));
            tool_acc.push(index, tc.id.as_deref(), fn_name, fn_args);
            if ttft_ms.is_none() {
                *ttft_ms = Some(u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX));
            }
            outcomes.push(SseOutcome::ToolCallDelta {
                index,
                id: tc.id.clone(),
                name: fn_name.map(ToString::to_string),
                arguments_delta: fn_args.unwrap_or_default().to_string(),
            });
        }
    }

    if let Some(reason) = chunk
        .choices
        .first()
        .and_then(|c| c.finish_reason.as_deref())
    {
        outcomes.push(SseOutcome::Finished {
            cut_off: reason == "length",
        });
    }

    if chunk.timings.is_some() || chunk.usage.is_some() {
        let t = chunk.timings.as_ref();
        let u = chunk.usage.as_ref();
        let stats = InferenceStats {
            model: model_name.to_string(),
            backend: backend_kind,
            ttft_ms: ttft_ms.unwrap_or(0),
            prompt_tokens: t
                .and_then(|v| v.prompt_n)
                .or_else(|| u.and_then(|v| v.prompt_tokens))
                .unwrap_or(0),
            prompt_eval_ms: t
                .and_then(|v| v.prompt_ms)
                .map(|v| v.round() as u64)
                .unwrap_or(0),
            decode_tokens: t
                .and_then(|v| v.predicted_n)
                .or_else(|| u.and_then(|v| v.completion_tokens))
                .unwrap_or(0),
            decode_ms: t
                .and_then(|v| v.predicted_ms)
                .map(|v| v.round() as u64)
                .unwrap_or(0),
            // `cache_n` complements `prompt_n` only; `usage.prompt_tokens` already counts it.
            cache_hit_tokens: t.filter(|v| v.prompt_n.is_some()).and_then(|v| v.cache_n),
        };
        outcomes.push(SseOutcome::Stats(stats));
    }

    Ok(outcomes)
}

/// Spawn a bounded background task decoding raw HTTP SSE chunks into [`StreamEvent`]s.
#[must_use]
pub fn spawn_openai_sse_stream(
    mut stream: mpsc::Receiver<Result<Bytes, InferenceError>>,
    model_name: String,
    backend_kind: BackendKind,
) -> mpsc::Receiver<Result<StreamEvent, InferenceError>> {
    let (tx, rx) = mpsc::channel(64);
    tokio::spawn(async move {
        let started = Instant::now();
        let mut ttft_ms: Option<u64> = None;
        let mut buf = Vec::with_capacity(4096);
        let mut final_stats: Option<InferenceStats> = None;
        let mut tool_acc = ToolCallAccumulator::default();
        let mut done = false;
        let mut finished = false;

        loop {
            let next = tokio::select! {
                // The reader is gone: dropping `stream` ends the request.
                () = tx.closed() => return,
                next = stream.recv() => next,
            };
            let Some(chunk_res) = next else { break };
            let bytes = match chunk_res {
                Ok(b) => b,
                Err(e) => {
                    let _ = tx.send(Err(e)).await;
                    return;
                }
            };
            buf.extend_from_slice(&bytes);

            let mut pending_events = Vec::new();
            let parse_res = for_each_complete_line(&mut buf, MAX_STREAM_LINE_BYTES, |line| {
                if done {
                    return Ok(());
                }
                let outcomes = parse_sse_line(
                    line,
                    &model_name,
                    backend_kind,
                    started,
                    &mut ttft_ms,
                    &mut tool_acc,
                )?;
                for outcome in outcomes {
                    match outcome {
                        SseOutcome::ReasoningDelta(t) => {
                            pending_events.push(StreamEvent::ReasoningDelta(t));
                        }
                        SseOutcome::Delta(t) => pending_events.push(StreamEvent::Delta(t)),
                        SseOutcome::ToolCallDelta {
                            index,
                            id,
                            name,
                            arguments_delta,
                        } => {
                            pending_events.push(StreamEvent::ToolCallDelta {
                                index,
                                id,
                                name,
                                arguments_delta,
                            });
                        }
                        SseOutcome::Stats(stats) => final_stats = Some(stats),
                        SseOutcome::Finished { cut_off } => {
                            finished = true;
                            if cut_off {
                                pending_events.push(StreamEvent::CutOff);
                            }
                        }
                        SseOutcome::DoneMarker => {
                            done = true;
                        }
                    }
                }
                Ok(())
            });

            if let Err(e) = parse_res {
                let _ = tx.send(Err(e)).await;
                return;
            }

            for ev in pending_events {
                if tx.send(Ok(ev)).await.is_err() {
                    return;
                }
            }

            if done {
                let assembled = tool_acc.take_all();
                if !assembled.is_empty()
                    && tx
                        .send(Ok(StreamEvent::ToolCallsReady(assembled)))
                        .await
                        .is_err()
                {
                    return;
                }
                let stats = final_stats.take().unwrap_or(InferenceStats {
                    model: model_name.clone(),
                    backend: backend_kind,
                    ttft_ms: ttft_ms.unwrap_or(0),
                    prompt_tokens: 0,
                    prompt_eval_ms: 0,
                    decode_tokens: 0,
                    decode_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
                    cache_hit_tokens: None,
                });
                let _ = tx.send(Ok(StreamEvent::Done(stats))).await;
                drop(tx);
                // Only a response read to its end leaves a connection to use again.
                let rest = async { while let Some(Ok(_)) = stream.recv().await {} };
                let _ = tokio::time::timeout(END_OF_BODY_WAIT, rest).await;
                return;
            }
        }

        if !finished {
            // The server died or dropped the connection: half an answer is not an answer.
            let _ = tx.send(Err(ended_early())).await;
            return;
        }
        let assembled = tool_acc.take_all();
        if !assembled.is_empty() {
            let _ = tx.send(Ok(StreamEvent::ToolCallsReady(assembled))).await;
        }
        if let Some(stats) = final_stats {
            let _ = tx.send(Ok(StreamEvent::Done(stats))).await;
        }
    });
    rx
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn collect(chunks: &[&str]) -> Result<crate::CollectedTurn, InferenceError> {
        let (tx, rx) = mpsc::channel(8);
        for c in chunks {
            let _ = tx.send(Ok(Bytes::from((*c).to_string()))).await;
        }
        drop(tx);
        let events = spawn_openai_sse_stream(rx, "m".to_string(), BackendKind::OpenAi);
        crate::collect_stream_events(events, true, |_| Ok(())).await
    }

    #[tokio::test]
    async fn an_error_event_or_a_cut_stream_fails_the_turn() -> Result<(), InferenceError> {
        let text = "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n";
        let err = collect(&[
            text,
            "data: {\"error\":{\"code\":500,\"message\":\"kv full\"}}\n\n",
        ])
        .await
        .err()
        .map(|e| e.to_string())
        .unwrap_or_default();
        assert!(err.contains("kv full"), "{err}");

        let err = collect(&[text]).await.err().map(|e| e.to_string());
        assert!(err.unwrap_or_default().contains("ended early"));

        // Some servers skip `[DONE]`; a finish reason is enough.
        let fin = "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n";
        let whole = collect(&[text, fin]).await?;
        assert!(whole.text == "hi" && !whole.cut_off);

        // Cut off at the token limit: half a tool call must not run.
        let call = "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c\",\"function\":{\"name\":\"write_file\",\"arguments\":\"{\\\"pa\"}}]}}]}\n\n";
        let cut = "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"length\"}]}\n\n";
        for end in ["", "data: [DONE]\n\n"] {
            let turn = collect(&[text, call, cut, end]).await?;
            assert!(turn.cut_off && turn.tool_calls.is_empty(), "{turn:?}");
            assert!(turn.answer().contains("cut off"), "{}", turn.answer());
        }
        Ok(())
    }

    #[tokio::test]
    async fn tool_calls_of_looser_servers_are_assembled() -> Result<(), InferenceError> {
        let line = |calls: &str| {
            format!("data: {{\"choices\":[{{\"delta\":{{\"tool_calls\":{calls}}}}}]}}\n\n")
        };
        let end = "data: {\"choices\":[{\"finish_reason\":\"tool_calls\"}]}\n\ndata: [DONE]\n\n";
        let run = async |lines: &[&str]| -> Result<Vec<ToolCall>, InferenceError> {
            let mut lines: Vec<String> = lines.iter().map(|l| line(l)).collect();
            lines.push(end.to_string());
            let lines: Vec<&str> = lines.iter().map(String::as_str).collect();
            Ok(collect(&lines).await?.tool_calls)
        };
        let short = |calls: &[ToolCall]| -> Vec<(String, String)> {
            let pair = |c: &ToolCall| (c.name.clone(), c.arguments.clone());
            calls.iter().map(pair).collect()
        };
        let call = |name: &str, args: &str| (name.to_string(), args.to_string());

        // `null` lists.
        let null = "data: {\"choices\":null}\n\n";
        let text = "data: {\"choices\":[{\"delta\":{\"content\":\"hi\",\"tool_calls\":null}}]}\n\n";
        assert_eq!(collect(&[null, text, end]).await?.text, "hi");

        // Two whole calls without `index`, with and without an id.
        let got = run(&[
            r#"[{"id":"a","function":{"name":"read","arguments":"{\"p\":1}"}}]"#,
            r#"[{"id":"b","function":{"name":"read","arguments":"{\"p\":2}"}}]"#,
        ])
        .await?;
        let two = [call("read", r#"{"p":1}"#), call("read", r#"{"p":2}"#)];
        assert_eq!(short(&got), two);
        let got = run(&[
            r#"[{"function":{"name":"read","arguments":"{\"p\":1}"}}]"#,
            r#"[{"function":{"name":"read","arguments":"{\"p\":2}"}}]"#,
        ])
        .await?;
        assert_eq!(short(&got), two);
        assert_ne!(got[0].id, got[1].id);

        // One call in pieces: no `index`, and the name every time.
        let got = run(&[
            r#"[{"function":{"name":"read","arguments":"{\"p\""}}]"#,
            r#"[{"function":{"name":"read","arguments":":1}"}}]"#,
        ])
        .await?;
        assert_eq!(short(&got), two[..1]);

        // Made-up ids differ between answers.
        let lone = [r#"[{"index":0,"function":{"name":"read","arguments":"{}"}}]"#];
        assert_ne!(run(&lone).await?[0].id, run(&lone).await?[0].id);
        Ok(())
    }
}
