//! Exact GLM-5.3-Flash (`Glm5NextForConditionalGeneration`) chat template renderer and
//! streaming `<think>` / `<tool_call>` XML answer parser for OpenAI-compatible serving.

use serde_json::{json, Map, Value};
use smalltide_io::tokenizer::{BpeTokenizer, Utf8Stream};
use std::fmt::Write as _;

pub const GLM5_TOK_ENDOFTEXT: u32 = 154820;
pub const GLM5_TOK_USER: u32 = 154827;
pub const GLM5_TOK_OBSERVATION: u32 = 154829;
pub const GLM5_TOK_THINK_OPEN: u32 = 154841;
pub const GLM5_TOK_THINK_CLOSE: u32 = 154842;
pub const GLM5_TOK_TOOL_CALL_OPEN: u32 = 154843;
pub const GLM5_TOK_TOOL_CALL_CLOSE: u32 = 154844;
pub const GLM5_TOK_ARG_KEY_OPEN: u32 = 154847;
pub const GLM5_TOK_ARG_KEY_CLOSE: u32 = 154848;
pub const GLM5_TOK_ARG_VAL_OPEN: u32 = 154849;
pub const GLM5_TOK_ARG_VAL_CLOSE: u32 = 154850;

pub fn is_glm5_stop_token(id: u32) -> bool {
    matches!(id, GLM5_TOK_ENDOFTEXT | GLM5_TOK_USER | GLM5_TOK_OBSERVATION)
}

fn visible_text(content: Option<&Value>) -> String {
    let Some(val) = content else {
        return String::new();
    };
    match val {
        Value::String(s) => s.clone(),
        Value::Array(items) => {
            let mut out = String::new();
            for item in items {
                if let Some(s) = item.as_str() {
                    out.push_str(s);
                } else if let Some(obj) = item.as_object() {
                    let ty = obj.get("type").and_then(Value::as_str).unwrap_or("");
                    if ty == "text" {
                        if let Some(t) = obj.get("text").and_then(Value::as_str) {
                            out.push_str(t);
                        }
                    } else if matches!(
                        ty,
                        "image" | "image_url" | "video" | "video_url" | "audio" | "audio_url" | "input_audio"
                    ) {
                        let media = ty.replace("_url", "").replace("input_", "");
                        let _ = write!(
                            out,
                            "<reminder>You are unable to process this {media} because you don't have multi-modal input ability. Try different methods.</reminder>"
                        );
                    }
                }
            }
            out
        }
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

fn tool_to_json(tool: &Value) -> String {
    let func = tool.get("function").unwrap_or(tool);
    let Some(obj) = func.as_object() else {
        return func.to_string();
    };
    let mut out = String::from("{");
    let mut first = true;
    for (k, v) in obj {
        if k == "defer_loading" || k == "strict" {
            continue;
        }
        if !first {
            out.push_str(", ");
        }
        first = false;
        let _ = write!(out, "\"{}\": {}", k, serde_json::to_string(v).unwrap_or_default());
    }
    out.push('}');
    out
}

/// Renders an OpenAI `messages` + `tools` payload using GLM-5.3-Flash's exact `chat_template.jinja`.
pub fn render_glm5_chat(
    messages: &[Value],
    tools: Option<&[Value]>,
    reasoning_effort: Option<&str>,
    clear_thinking: bool,
    add_generation_prompt: bool,
) -> String {
    let mut out = String::from("[gMASK]<sop>");
    let eff = match reasoning_effort {
        Some("low") => "Low",
        Some("high") => "High",
        _ => "Max",
    };
    let _ = write!(out, "<|system|>Reasoning Effort: {eff}");

    if let Some(ts) = tools {
        if !ts.is_empty() {
            out.push_str("<|system|>\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
            for t in ts {
                let func = t.get("function").unwrap_or(t);
                let deferred = func
                    .get("defer_loading")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                if !deferred {
                    out.push_str(&tool_to_json(t));
                    out.push('\n');
                }
            }
            out.push_str("</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value><arg_key>{arg-key-2}</arg_key><arg_value>{arg-value-2}</arg_value>...</tool_call>");
        }
    }

    let last_user_idx = messages
        .iter()
        .enumerate()
        .rev()
        .find(|(_, m)| m.get("role").and_then(Value::as_str) == Some("user"))
        .map(|(i, _)| i as isize)
        .unwrap_or(-1);

    let mut i = 0usize;
    while i < messages.len() {
        let m = &messages[i];
        let role = m.get("role").and_then(Value::as_str).unwrap_or("");
        match role {
            "system" => {
                out.push_str("<|system|>");
                out.push_str(&visible_text(m.get("content")));
            }
            "user" => {
                out.push_str("<|user|>");
                out.push_str(&visible_text(m.get("content")));
            }
            "assistant" => {
                out.push_str("<|assistant|>");
                let mut content = visible_text(m.get("content"));
                let mut reasoning: Option<String> = m
                    .get("reasoning_content")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned);
                if reasoning.is_none() && content.contains("</think>") {
                    if let Some((pre, post)) = content.split_once("</think>") {
                        let r = pre.rsplit("<think>").next().unwrap_or(pre).to_string();
                        reasoning = Some(r);
                        content = post.to_string();
                    }
                }
                let keep_think = !clear_thinking || (i as isize) > last_user_idx;
                if keep_think {
                    if let Some(r) = reasoning {
                        let _ = write!(out, "<think>{r}</think>");
                    } else {
                        out.push_str("<think></think>");
                    }
                } else {
                    out.push_str("<think></think>");
                }
                let trimmed = content.trim();
                if !trimmed.is_empty() {
                    out.push_str(trimmed);
                }
                if let Some(tcs) = m.get("tool_calls").and_then(Value::as_array) {
                    for tc in tcs {
                        let func = tc.get("function").unwrap_or(tc);
                        let name = func.get("name").and_then(Value::as_str).unwrap_or("");
                        let _ = write!(out, "<tool_call>{name}");
                        let args_val = match func.get("arguments") {
                            Some(Value::String(s)) => serde_json::from_str::<Value>(s).unwrap_or(Value::Null),
                            Some(v) => v.clone(),
                            None => Value::Null,
                        };
                        if let Some(map) = args_val.as_object() {
                            for (k, v) in map {
                                let v_str = match v {
                                    Value::String(s) => s.clone(),
                                    other => serde_json::to_string(other).unwrap_or_default(),
                                };
                                let _ = write!(out, "<arg_key>{k}</arg_key><arg_value>{v_str}</arg_value>");
                            }
                        }
                        out.push_str("</tool_call>");
                    }
                }
            }
            "tool" => {
                out.push_str("<|observation|>");
                while i < messages.len()
                    && messages[i].get("role").and_then(Value::as_str) == Some("tool")
                {
                    let txt = visible_text(messages[i].get("content"));
                    let _ = write!(out, "<tool_response>{txt}</tool_response>");
                    i += 1;
                }
                continue;
            }
            _ => {}
        }
        i += 1;
    }

    if add_generation_prompt {
        out.push_str("<|assistant|><think>");
    }
    out
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments_json: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Glm5Delta {
    Reasoning(String),
    Content(String),
    ToolCall(ParsedToolCall),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParseState {
    Thinking,
    Content,
    ToolName,
    ArgKey,
    ArgVal,
    ToolBetweenArgs,
}

/// Token-ID-driven streaming parser for GLM-5.3-Flash `<think>...</think>` + `<tool_call>...</tool_call>`.
pub struct Glm5AnswerParser {
    state: ParseState,
    utf8: Utf8Stream,
    cur_tool_name: String,
    cur_arg_key: String,
    cur_arg_val: String,
    cur_args: Map<String, Value>,
    tool_counter: usize,
}

impl Glm5AnswerParser {
    pub fn new(start_in_thinking: bool) -> Self {
        Self {
            state: if start_in_thinking {
                ParseState::Thinking
            } else {
                ParseState::Content
            },
            utf8: Utf8Stream::default(),
            cur_tool_name: String::new(),
            cur_arg_key: String::new(),
            cur_arg_val: String::new(),
            cur_args: Map::new(),
            tool_counter: 0,
        }
    }

    fn flush_text(&mut self, out: &mut Vec<Glm5Delta>) {
        let s = self.utf8.finish();
        if s.is_empty() {
            return;
        }
        self.append_text(&s, out);
    }

    fn append_text(&mut self, s: &str, out: &mut Vec<Glm5Delta>) {
        if s.is_empty() {
            return;
        }
        match self.state {
            ParseState::Thinking => out.push(Glm5Delta::Reasoning(s.to_string())),
            ParseState::Content => out.push(Glm5Delta::Content(s.to_string())),
            ParseState::ToolName => self.cur_tool_name.push_str(s),
            ParseState::ArgKey => self.cur_arg_key.push_str(s),
            ParseState::ArgVal => self.cur_arg_val.push_str(s),
            ParseState::ToolBetweenArgs => {}
        }
    }

    pub fn push_token(&mut self, id: u32, tok: &BpeTokenizer) -> Vec<Glm5Delta> {
        let mut out = Vec::new();
        match id {
            GLM5_TOK_THINK_OPEN => {
                self.flush_text(&mut out);
                self.state = ParseState::Thinking;
            }
            GLM5_TOK_THINK_CLOSE => {
                self.flush_text(&mut out);
                self.state = ParseState::Content;
            }
            GLM5_TOK_TOOL_CALL_OPEN => {
                self.flush_text(&mut out);
                self.cur_tool_name.clear();
                self.cur_arg_key.clear();
                self.cur_arg_val.clear();
                self.cur_args.clear();
                self.state = ParseState::ToolName;
            }
            GLM5_TOK_ARG_KEY_OPEN => {
                self.flush_text(&mut out);
                self.cur_arg_key.clear();
                self.state = ParseState::ArgKey;
            }
            GLM5_TOK_ARG_KEY_CLOSE => {
                self.flush_text(&mut out);
                self.state = ParseState::ToolBetweenArgs;
            }
            GLM5_TOK_ARG_VAL_OPEN => {
                self.flush_text(&mut out);
                self.cur_arg_val.clear();
                self.state = ParseState::ArgVal;
            }
            GLM5_TOK_ARG_VAL_CLOSE => {
                self.flush_text(&mut out);
                let key = self.cur_arg_key.trim().to_string();
                let raw_val = self.cur_arg_val.clone();
                let parsed_val = serde_json::from_str::<Value>(raw_val.trim())
                    .unwrap_or_else(|_| Value::String(raw_val));
                if !key.is_empty() {
                    self.cur_args.insert(key, parsed_val);
                }
                self.cur_arg_key.clear();
                self.cur_arg_val.clear();
                self.state = ParseState::ToolBetweenArgs;
            }
            GLM5_TOK_TOOL_CALL_CLOSE => {
                self.flush_text(&mut out);
                let name = self.cur_tool_name.trim().to_string();
                let args_json = Value::Object(std::mem::take(&mut self.cur_args)).to_string();
                self.tool_counter += 1;
                if !name.is_empty() {
                    out.push(Glm5Delta::ToolCall(ParsedToolCall {
                        id: format!("call_glm5_{}", self.tool_counter),
                        name,
                        arguments_json: args_json,
                    }));
                }
                self.cur_tool_name.clear();
                self.state = ParseState::Content;
            }
            _ if is_glm5_stop_token(id) => {
                self.flush_text(&mut out);
            }
            _ => {
                let s = self.utf8.push(tok.token_bytes(id));
                self.append_text(&s, &mut out);
            }
        }
        out
    }

    pub fn finish(&mut self) -> Vec<Glm5Delta> {
        let mut out = Vec::new();
        self.flush_text(&mut out);
        out
    }
}

pub fn tool_call_to_openai_json(tc: &ParsedToolCall, index: usize) -> Value {
    json!({
        "index": index,
        "id": tc.id,
        "type": "function",
        "function": {
            "name": tc.name,
            "arguments": tc.arguments_json,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn glm5_chat_render_and_xml_tool_parser_roundtrip() {
        let msgs = vec![
            json!({"role": "system", "content": "You are helpful."}),
            json!({"role": "user", "content": "Run ls"}),
        ];
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Run shell command",
                "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}
            }
        })];
        let prompt = render_glm5_chat(&msgs, Some(&tools), Some("high"), true, true);
        assert!(prompt.starts_with("[gMASK]<sop><|system|>Reasoning Effort: High<|system|>\n# Tools"));
        assert!(prompt.ends_with("<|user|>Run ls<|assistant|><think>"));

        let tok_path = Path::new(r"D:\models\GLM-5.3-Flash-EXL3-4bpw\tokenizer.json");
        if !tok_path.exists() {
            return;
        }
        let tok = BpeTokenizer::from_file(tok_path).unwrap();
        let gen = "Let me check.</think>Running now.<tool_call>bash<arg_key>cmd</arg_key><arg_value>ls -la</arg_value><arg_key>timeout</arg_key><arg_value>30</arg_value></tool_call><|endoftext|>";
        let ids = tok.encode(gen);
        let mut parser = Glm5AnswerParser::new(true);
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut calls = Vec::new();
        for id in ids {
            for d in parser.push_token(id, &tok) {
                match d {
                    Glm5Delta::Reasoning(s) => reasoning.push_str(&s),
                    Glm5Delta::Content(s) => content.push_str(&s),
                    Glm5Delta::ToolCall(tc) => calls.push(tc),
                }
            }
        }
        assert_eq!(reasoning, "Let me check.");
        assert_eq!(content, "Running now.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "bash");
        let parsed: Value = serde_json::from_str(&calls[0].arguments_json).unwrap();
        assert_eq!(parsed["cmd"], "ls -la");
        assert_eq!(parsed["timeout"], 30);
    }
}
