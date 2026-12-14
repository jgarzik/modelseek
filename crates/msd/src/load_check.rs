//! Checks on a freshly loaded inference server, before any scored run uses it:
//! - the context it actually got (llama.cpp can end up with less than asked, e.g. when fitting
//!   to memory), so a config is never scored at a context smaller than it claims;
//! - one tool call, so a chat template or tool-call parser that does not work with this
//!   llama.cpp build (calls left as text in the content or the reasoning, where the agent never
//!   sees them) is caught as a harness fault instead of being scored as the model failing.

use anyhow::Result;
use ms_core::model_settings::RunSettings;
use serde_json::{Value, json};
use std::time::Duration;

/// The context per slot the server reports (`/props`), if it reports one.
pub fn served_context(props: &Value) -> Option<u32> {
    props
        .pointer("/default_generation_settings/n_ctx")
        .or_else(|| props.get("n_ctx"))
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
}

/// Why a server with `served` context is not the config's `wanted` one, if it is not.
pub fn context_shortfall(wanted: u32, served: Option<u32>) -> Option<String> {
    match served {
        Some(got) if got < wanted => Some(format!(
            "llama-server loaded a {got}-token context, not the config's {wanted}"
        )),
        _ => None,
    }
}

/// Text that is tool-call markup in one of the formats chat templates use. Found in a reply's
/// content or reasoning, it means the server did not parse the call.
const TOOL_CALL_MARKERS: &[&str] = &[
    "<tool_call>",
    "<function=",
    "<|tool_call",
    "<tool_calls>",
    "[TOOL_CALLS]",
    "to=functions.",
    "<｜tool▁call",
];

/// What the smoke test's reply shows.
#[derive(Debug, Clone, PartialEq)]
pub enum ToolSmoke {
    /// The server returned the call as a parsed `tool_calls` entry.
    Parsed { reasoning: bool },
    /// Tool-call markup came back as text (where: "content" or "reasoning"): the server's
    /// parser does not handle this model's format.
    Leaked {
        place: &'static str,
        excerpt: String,
    },
    /// No call and no markup: the model chose not to call (its behavior, not a harness fault).
    NoCall { reasoning: bool },
    /// Cut off at the token cap: a half-written call proves nothing either way.
    Inconclusive,
    /// The server rejected the tools request (e.g. the chat template throws when tools are
    /// present, or its tool parser fails): every scored run would hit the same error.
    Rejected { status: u16, excerpt: String },
}

/// A 4xx/5xx answer to the tools request.
pub fn classify_http_error(status: u16, body: &str) -> ToolSmoke {
    ToolSmoke::Rejected {
        status,
        excerpt: body.chars().take(240).collect(),
    }
}

pub fn classify_tool_reply(reply: &Value) -> ToolSmoke {
    let msg = reply.pointer("/choices/0/message").unwrap_or(&Value::Null);
    let finish = reply
        .pointer("/choices/0/finish_reason")
        .and_then(Value::as_str);
    let text = |k: &str| msg.get(k).and_then(Value::as_str).unwrap_or("").to_string();
    let content = text("content");
    let reasoning = text("reasoning_content");
    let parsed = msg
        .get("tool_calls")
        .and_then(Value::as_array)
        .is_some_and(|a| !a.is_empty());
    if parsed {
        return ToolSmoke::Parsed {
            reasoning: !reasoning.is_empty(),
        };
    }
    if finish == Some("length") {
        return ToolSmoke::Inconclusive;
    }
    // Markup in the reasoning counts only when the call is stranded there (no content): a model
    // may mention the format while thinking and then answer in text.
    let places: &[(&'static str, &String)] = if content.trim().is_empty() {
        &[("content", &content), ("reasoning", &reasoning)]
    } else {
        &[("content", &content)]
    };
    for &(place, body) in places {
        if let Some(i) = TOOL_CALL_MARKERS.iter().filter_map(|m| body.find(m)).min() {
            let excerpt: String = body[i..].chars().take(160).collect();
            return ToolSmoke::Leaked { place, excerpt };
        }
    }
    ToolSmoke::NoCall {
        reasoning: !reasoning.is_empty(),
    }
}

/// The smoke-test request: one tool the model is told to call, under the config's settings
/// (the same sampling, template kwargs and seed shaping as a scored run).
pub fn tool_smoke_request(settings: &RunSettings) -> Value {
    let mut body = json!({
        "messages": [
            {"role": "system", "content": "You are a coding agent. Act only through tool calls."},
            {"role": "user", "content": "Read the file src/main.rs with the read tool."}
        ],
        "tools": [{
            "type": "function",
            "function": {
                "name": "read",
                "description": "Read a file from the repository",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string", "description": "File path"}},
                    "required": ["path"]
                }
            }
        }],
        "max_tokens": 2048,
        "stream": false
    });
    if let Some(obj) = body.as_object_mut() {
        crate::proxy::apply_run_settings(obj, settings);
    }
    body
}

/// Ask a loaded server for its context and one tool call.
pub async fn probe(endpoint: &str, settings: &RunSettings) -> Result<(Option<u32>, ToolSmoke)> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(300))
        .build()?;
    let props: Value = client
        .get(format!("{endpoint}/props"))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    let resp = client
        .post(format!("{endpoint}/v1/chat/completions"))
        .json(&tool_smoke_request(settings))
        .send()
        .await?;
    let status = resp.status();
    let smoke = if status.is_client_error() || status.is_server_error() {
        classify_http_error(status.as_u16(), &resp.text().await.unwrap_or_default())
    } else {
        classify_tool_reply(&resp.error_for_status()?.json().await?)
    };
    Ok((served_context(&props), smoke))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Against a real llama-server: `MSDEV_LLAMA_ENDPOINT=http://127.0.0.1:PORT cargo test
    /// -p msd load_check_against_a_live_server -- --ignored --nocapture`.
    #[tokio::test]
    #[ignore]
    async fn load_check_against_a_live_server() {
        let endpoint = std::env::var("MSDEV_LLAMA_ENDPOINT").expect("MSDEV_LLAMA_ENDPOINT");
        let s = RunSettings::resolved(
            ms_core::model_settings::for_model(["Qwen/Qwen4-35B-A3B"]),
            &ms_core::model_settings::Sampling::default(),
            None,
            0,
        );
        let (ctx, smoke) = probe(&endpoint, &s).await.unwrap();
        println!("served_ctx={ctx:?} smoke={smoke:?}");
        assert!(ctx.is_some());
        assert!(matches!(smoke, ToolSmoke::Parsed { .. }), "{smoke:?}");
    }

    #[test]
    fn the_served_context_is_read_and_a_shortfall_reported() {
        let props = json!({"default_generation_settings": {"n_ctx": 131072}});
        assert_eq!(served_context(&props), Some(131_072));
        assert!(context_shortfall(262_144, served_context(&props)).is_some());
        assert_eq!(context_shortfall(131_072, Some(131_072)), None);
        // Unknown (older server): not reported as a shortfall.
        assert_eq!(context_shortfall(262_144, served_context(&json!({}))), None);
    }

    #[test]
    fn a_parsed_tool_call_passes() {
        let reply = json!({"choices": [{"message": {
            "content": "", "reasoning_content": "Let me read it.",
            "tool_calls": [{"type": "function", "function": {"name": "read", "arguments": "{}"}}]
        }}]});
        assert_eq!(
            classify_tool_reply(&reply),
            ToolSmoke::Parsed { reasoning: true }
        );
    }

    #[test]
    fn tool_call_markup_left_as_text_is_a_harness_fault() {
        // Research finding: Qwen3-Coder's XML calls unparsed by some llama.cpp builds, and calls
        // landing in reasoning_content (llama.cpp #20809): the agent never sees them.
        let xml = json!({"choices": [{"message": {
            "content": "<tool_call>\n<function=read>\n<parameter=path>src/main.rs</parameter>"
        }}]});
        assert!(matches!(
            classify_tool_reply(&xml),
            ToolSmoke::Leaked {
                place: "content",
                ..
            }
        ));
        let in_reasoning = json!({"choices": [{"message": {
            "content": "", "reasoning_content": "ok <tool_call>{\"name\": \"read\"}</tool_call>"
        }}]});
        assert!(matches!(
            classify_tool_reply(&in_reasoning),
            ToolSmoke::Leaked {
                place: "reasoning",
                ..
            }
        ));
    }

    #[test]
    fn a_reply_cut_off_at_the_token_cap_is_inconclusive() {
        // Review finding: a thinking model that starts its call just before max_tokens leaves
        // a half call the parser cannot parse; that says nothing about the parser.
        let reply = json!({"choices": [{"finish_reason": "length", "message": {
            "content": "<tool_call>\n<function=read>\n<parameter=path>src/ma"
        }}]});
        assert_eq!(classify_tool_reply(&reply), ToolSmoke::Inconclusive);
    }

    #[test]
    fn markup_quoted_in_reasoning_alongside_an_answer_is_not_a_leak() {
        // Review finding: a model may mention `<tool_call>` while thinking and then answer in
        // text; only a call stranded in the reasoning (no content, no parsed call) is a fault.
        let reply = json!({"choices": [{"finish_reason": "stop", "message": {
            "content": "I'll describe the file instead.",
            "reasoning_content": "Should I emit <tool_call>? No."
        }}]});
        assert!(matches!(
            classify_tool_reply(&reply),
            ToolSmoke::NoCall { .. }
        ));
    }

    #[test]
    fn a_server_error_on_the_tools_request_is_a_fault() {
        // Review finding: a template that throws when `tools` is present makes llama-server
        // answer 500; that is the fault the check exists for, not "could not run".
        let v = classify_http_error(500, "Failed to parse tool call: unexpected token");
        assert!(
            matches!(v, ToolSmoke::Rejected { status: 500, .. }),
            "{v:?}"
        );
    }

    #[test]
    fn no_call_and_no_markup_is_the_models_choice() {
        let reply = json!({"choices": [{"message": {"content": "I would read the file."}}]});
        assert_eq!(
            classify_tool_reply(&reply),
            ToolSmoke::NoCall { reasoning: false }
        );
    }

    #[test]
    fn the_smoke_request_uses_the_runs_settings() {
        let s = RunSettings::resolved(
            ms_core::model_settings::for_model(["google/gemma-4-26B-A4B-it"]),
            &ms_core::model_settings::Sampling::default(),
            None,
            3,
        );
        let body = tool_smoke_request(&s);
        assert_eq!(body["top_k"], json!(64));
        assert_eq!(body["seed"], json!(3));
        assert_eq!(body["chat_template_kwargs"]["enable_thinking"], json!(true));
        assert_eq!(body["tools"][0]["function"]["name"], json!("read"));
        assert!(body.get("logit_bias").is_none());

        let q4 = RunSettings::resolved(
            ms_core::model_settings::for_model(["Qwen/Qwen4-35B-A3B"]),
            &ms_core::model_settings::Sampling::default(),
            None,
            7,
        );
        let q4_body = tool_smoke_request(&q4);
        assert_eq!(q4_body["logit_bias"], json!([[248_044, -100.0]]));
    }
}
