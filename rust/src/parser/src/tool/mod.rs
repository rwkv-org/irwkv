// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Streaming tool parsers for chat completions.

#[macro_use]
pub(crate) mod error;
mod parameters;
#[cfg(any(test, feature = "test-util"))]
pub mod test_utils;
use std::borrow::Cow;
use std::collections::{BTreeMap, HashSet, btree_map};

pub use error::{Result, ToolParserError};
pub(crate) use parameters::{ToolSchemas, convert_integer_text, convert_number_text};
use serde::{Deserialize, Serialize};
use serde_json::Value;
pub use xgrammar_structural_tag::builders::StructuralTagBuilder;
use xgrammar_structural_tag::format::Format;

use crate::output_grammar::{self, OutputGrammarContext};
use crate::utils::partial_prefix_len;

/// One function-style tool made available to the model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tool {
    pub name: String,
    pub description: Option<String>,
    pub parameters: Value,
    pub strict: Option<bool>,
    /// Whether the tool's schema is loaded on demand (tool search). Only chat
    /// templates consume it; the tool stays callable for parsing and grammars.
    pub defer_loading: Option<bool>,
}

/// One tool-call update emitted while parsing assistant text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCallDelta {
    /// Stable parser-local tool index for this call within one assistant turn.
    pub tool_index: usize,
    /// Function name, present on the first update for one tool call.
    pub name: Option<String>,
    /// Arguments text contributed by this update.
    pub arguments: String,
}

/// One ordered event emitted while parsing assistant text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolParserEvent {
    /// Plain assistant text that is not part of any tool call.
    Text(String),
    /// A tool-call update extracted from assistant text.
    ToolCall(ToolCallDelta),
}

/// Result of advancing tool parsing with one assistant-text input.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolParserOutput {
    /// Ordered parser events committed by this input.
    pub events: Vec<ToolParserEvent>,
}

impl ToolParserOutput {
    /// Append one visible text event if `text` is non-empty.
    pub fn push_text(&mut self, text: impl AsRef<str> + Into<String>) {
        if text.as_ref().is_empty() {
            return;
        }
        if let Some(ToolParserEvent::Text(last_text)) = self.events.last_mut() {
            last_text.push_str(text.as_ref());
            return;
        }
        self.events.push(ToolParserEvent::Text(text.into()));
    }

    /// Append one tool-call update event.
    pub fn push_call(&mut self, call: ToolCallDelta) {
        self.events.push(ToolParserEvent::ToolCall(call));
    }

    /// Return all plain assistant text committed by this output.
    ///
    /// Texts before and after tool calls will be concatenated into a single string. To preserve
    /// the original order of the text and tool-call events, directly access `events` instead.
    pub fn normal_text(&self) -> String {
        self.events
            .iter()
            .filter_map(|event| match event {
                ToolParserEvent::Text(text) => Some(text.as_str()),
                ToolParserEvent::ToolCall(_) => None,
            })
            .collect()
    }

    /// Return all tool-call updates committed by this output.
    pub fn calls(&self) -> Vec<&ToolCallDelta> {
        self.events
            .iter()
            .filter_map(|event| match event {
                ToolParserEvent::Text(_) => None,
                ToolParserEvent::ToolCall(call) => Some(call),
            })
            .collect()
    }

    /// Append another parser output onto this one.
    ///
    /// Note that this keeps events exactly as they arrive. Call `coalesce()`
    /// after if final text and tool-call fragments should be flattened.
    pub fn append(&mut self, other: Self) {
        for event in other.events {
            match event {
                ToolParserEvent::Text(text) => self.push_text(text),
                ToolParserEvent::ToolCall(call) => self.push_call(call),
            }
        }
    }

    /// Flatten text and merge deltas for the same tool call.
    ///
    /// All text events are concatenated into one leading text event. Tool-call
    /// events follow that text event in first-seen tool index order, with
    /// argument fragments for the same tool call concatenated together.
    ///
    /// This is primarily used by the default `parse_complete()` implementation,
    /// which delegates through the incremental parser lifecycle and then
    /// needs to collapse streaming-style argument fragments into one final
    /// tool call.
    pub fn coalesce(self) -> Self {
        let mut merged = BTreeMap::<usize, ToolCallDelta>::new();
        let mut order = Vec::new();
        let normal_text = self.normal_text();

        for call in self.calls() {
            match merged.entry(call.tool_index) {
                btree_map::Entry::Vacant(entry) => {
                    order.push(call.tool_index);
                    entry.insert(call.clone());
                }
                btree_map::Entry::Occupied(mut entry) => {
                    let existing = entry.get_mut();
                    if existing.name.is_none() {
                        existing.name = call.name.clone();
                    }
                    existing.arguments.push_str(&call.arguments);
                }
            }
        }

        let mut output = Self::default();
        output.push_text(normal_text);
        for call in order.into_iter().filter_map(|tool_index| merged.remove(&tool_index)) {
            output.push_call(call);
        }
        output
    }
}

/// Incremental parser that extracts tool calls from assistant output.
pub trait ToolParser: Send {
    /// Construct a boxed parser instance for one request stream.
    fn create(tools: &[Tool]) -> Result<Box<dyn ToolParser>>
    where
        Self: Sized + 'static;

    /// Whether the parser needs intermediate output to detect a complete turn.
    fn supports_early_stop(&self) -> bool {
        false
    }

    /// Whether the current turn is complete before the engine stops.
    fn should_stop(&self) -> bool {
        false
    }

    /// Configure the request's limit on parallel calls.
    fn configure_parallel_tool_calls(&mut self, _parallel_tool_calls: bool) {}

    /// Return whether decoded output must preserve tokenizer special tokens.
    ///
    /// Some model families emit tool-call sentinels as special tokens. Those
    /// parsers need `skip_special_tokens = false` while parsing is enabled.
    fn preserve_special_tokens(&self) -> bool {
        false
    }

    /// Build the language of everything the model may emit after reasoning
    /// ends: visible text plus tool calls. `None` means no tool grammar applies.
    ///
    /// The default forwards to [`Self::structural_tag_builder`] with reasoning
    /// disabled, which is exactly today's strict-tool-calling grammar.
    fn build_visible_format(
        &self,
        ctx: &OutputGrammarContext<'_>,
    ) -> output_grammar::Result<Option<Format>> {
        output_grammar::visible_format_from_builder(self.structural_tag_builder(), ctx)
    }

    /// Return the xgrammar structural-tag builder used for strict tool calling.
    ///
    /// To be deprecated: this only exists to back the default
    /// [`Self::build_visible_format`]. New parsers should override that method
    /// directly instead of exposing a builder.
    fn structural_tag_builder(&self) -> Option<&dyn StructuralTagBuilder> {
        None
    }

    /// Return the parser-provided ID for a tool call by index, if the model
    /// emitted one.
    fn tool_call_id(&self, _tool_index: usize) -> Option<&str> {
        None
    }

    /// Feed one decoded text delta into the parser, appending committed output
    /// into `output`.
    ///
    /// If this returns an error, any output already appended to `output`
    /// remains committed parser output. The parser must keep its uncommitted
    /// buffer intact so callers may recover it with `reset()`.
    fn parse_into(&mut self, chunk: &str, output: &mut ToolParserOutput) -> Result<()>;

    /// Flush any buffered partial state at end of stream.
    ///
    /// This operation is atomic: on error no partial output is returned and the
    /// parser's buffered state is left intact.
    fn finish(&mut self) -> Result<ToolParserOutput>;

    /// Clear parser state and return currently uncommitted buffered text.
    ///
    /// Callers may use this to recover any text that failed to parse after an error
    /// and output it as normal text.
    fn reset(&mut self) -> String;
}

struct RwkvToolEnvelope {
    marker: &'static str,
    fence: Option<&'static str>,
    close: &'static str,
}

const CHATML_ENVELOPE: RwkvToolEnvelope = RwkvToolEnvelope {
    marker: "<tool_call>",
    fence: None,
    close: "</tool_call>",
};

const TOOL_CALL_FENCE: &str = "```tool_call";
const TOOL_CALLS_TAG: &str = "<tool_calls>";

struct RwkvToolFormat {
    envelopes: &'static [RwkvToolEnvelope],
    turn_stops: &'static [&'static str],
    auto_parallel_turn_stop: bool,
}

static RWKV_TOOL_FORMAT: RwkvToolFormat = RwkvToolFormat {
    envelopes: &[
        RwkvToolEnvelope {
            marker: "**Tool Call:**",
            fence: Some("```json"),
            close: "```",
        },
        CHATML_ENVELOPE,
        RwkvToolEnvelope {
            marker: TOOL_CALLS_TAG,
            fence: None,
            close: "</tool_calls>",
        },
        RwkvToolEnvelope {
            marker: TOOL_CALL_FENCE,
            fence: None,
            close: "```",
        },
    ],
    turn_stops: &["✿", "\nUser:", "\n### User"],
    auto_parallel_turn_stop: false,
};

static RWKV7S_TOOL_FORMAT: RwkvToolFormat = RwkvToolFormat {
    envelopes: &[CHATML_ENVELOPE],
    turn_stops: &["<|im_end|>"],
    auto_parallel_turn_stop: true,
};

impl RwkvToolFormat {
    /// Return the safe text length and the next confirmed opener, if any.
    fn find_envelope(&self, text: &str, after_call: bool) -> (usize, Option<&RwkvToolEnvelope>) {
        for (start, _) in text.char_indices() {
            if after_call && start > 0 {
                break;
            }
            let rest = &text[start..];
            let Some(env) = self.envelopes.iter().find(|env| rest.starts_with(env.marker)) else {
                continue;
            };
            if env.marker == TOOL_CALL_FENCE {
                match rest.as_bytes().get(env.marker.len()) {
                    Some(b' ' | b'\t' | b'\r' | b'\n' | b'{' | b'[') => {}
                    Some(_) => continue,
                    None => return (start, None),
                }
            }
            return (start, Some(env));
        }
        let overlap = self
            .envelopes
            .iter()
            .map(|env| partial_prefix_len(text, env.marker))
            .max()
            .unwrap_or(0);
        (text.len() - overlap, None)
    }
}

impl StructuralTagBuilder for RwkvToolFormat {
    fn build(
        &self,
        ctx: xgrammar_structural_tag::builders::StructuralTagContext<'_>,
    ) -> xgrammar_structural_tag::Result<xgrammar_structural_tag::format::StructuralTag> {
        use xgrammar_structural_tag::format::{
            JsonSchemaFormat, StructuralTag, TagFormat, TriggeredTagsFormat,
        };
        use xgrammar_structural_tag::tool::{BuilderToolChoice, function_parameters};

        if matches!(ctx.tool_choice, BuilderToolChoice::Auto) && ctx.function_tools.is_empty() {
            return Ok(StructuralTag::new(Format::any_text()));
        }

        let single =
            ctx.tool_choice == BuilderToolChoice::Forced || !ctx.options.parallel_tool_calls;
        let json_pattern = |pattern: &str| Format::regex(pattern.replace(' ', r"[ \t\r\n]*"));
        // Each argument schema needs its own root for local $ref resolution.
        let mut functions = ctx
            .function_tools
            .iter()
            .map(|tool| {
                Format::sequence(vec![
                    Format::const_string(Value::from(tool.function.name.as_str()).to_string()),
                    json_pattern(r#" , "arguments" : "#),
                    Format::JsonSchema(JsonSchemaFormat::new(function_parameters(&tool.function))),
                ])
            })
            .collect::<Vec<_>>();
        let function_choices = if functions.len() == 1 {
            functions.pop().expect("single function tool")
        } else {
            Format::or(functions)
        };
        let function = Format::sequence(vec![
            json_pattern(r#"\{ "name" : "#),
            function_choices,
            json_pattern(r" \} "),
        ]);
        let wrapped = Format::sequence(vec![
            json_pattern(r#"\{ ("id" : "[^"\\]*" , )?("type" : "function" , )?"function" : "#),
            function.clone(),
            json_pattern(r"\} "),
        ]);
        let payload = Format::or(vec![function, wrapped]);
        let triggers = self.envelopes.iter().map(|env| env.marker).collect::<Vec<_>>();
        let tags = self
            .envelopes
            .iter()
            .map(|env| {
                let prefix = match env.fence {
                    Some(fence) => json_pattern(&format!(" {fence} ")),
                    None => json_pattern(" "),
                };
                let content = if env.marker == TOOL_CALLS_TAG {
                    let mut array = vec![json_pattern(r"\[ "), payload.clone()];
                    if !single {
                        let tail = Format::sequence(vec![json_pattern(", "), payload.clone()]);
                        array.push(Format::repeat(tail, 0, -1));
                    }
                    array.push(json_pattern(r"\] "));
                    Format::or(vec![payload.clone(), Format::sequence(array)])
                } else {
                    payload.clone()
                };
                TagFormat::new(
                    env.marker,
                    Format::sequence(vec![prefix, content]),
                    env.close,
                )
            })
            .collect::<Vec<_>>();
        let optional_turn_stop = || {
            let stop = match self.turn_stops {
                [stop] => Format::const_string(*stop),
                stops => Format::or(stops.iter().copied().map(Format::const_string).collect()),
            };
            Format::optional(stop)
        };
        let format = match ctx.tool_choice {
            BuilderToolChoice::Auto => {
                let calls = Format::TriggeredTags(
                    TriggeredTagsFormat::new(&triggers, tags).with_stop_after_first(single),
                );
                if single || self.auto_parallel_turn_stop {
                    Format::sequence(vec![calls, optional_turn_stop()])
                } else {
                    calls
                }
            }
            BuilderToolChoice::Required | BuilderToolChoice::Forced => {
                let mut excluded = triggers;
                excluded.extend_from_slice(self.turn_stops);
                Format::sequence(vec![
                    Format::any_text_excluding(&excluded),
                    Format::tags_with_separator(tags, "\n", true, single),
                    optional_turn_stop(),
                ])
            }
        };
        Ok(StructuralTag::new(format))
    }
}

/// Parse RWKV's fenced JSON and ChatML tool calls.
pub type RwkvToolParser = RwkvJsonToolParser<false>;

/// Parse RWKV-7S's ChatML tool calls.
pub type Rwkv7sToolParser = RwkvJsonToolParser<true>;

/// Shared incremental JSON tool parser for the RWKV chat templates.
pub struct RwkvJsonToolParser<const CHATML: bool> {
    buffer: String,
    tool_prefix: String,
    tool_call_end: Option<&'static str>,
    payload: String,
    tool_names: HashSet<String>,
    tool_index: usize,
    blocked: bool,
    parallel_tool_calls: bool,
}

impl<const CHATML: bool> RwkvJsonToolParser<CHATML> {
    const FORMAT: &'static RwkvToolFormat = if CHATML {
        &RWKV7S_TOOL_FORMAT
    } else {
        &RWKV_TOOL_FORMAT
    };

    fn parse_payload(&self, payload: &str) -> Option<Vec<(String, Value)>> {
        match serde_json::from_str::<Value>(payload).ok()? {
            Value::Array(items) if !items.is_empty() => {
                items.iter().map(|item| self.parse_call(item)).collect()
            }
            value @ Value::Object(_) => Some(vec![self.parse_call(&value)?]),
            _ => None,
        }
    }

    fn parse_call(&self, value: &Value) -> Option<(String, Value)> {
        let function = if value.get("arguments").is_none()
            && value.get("input").is_none()
            && let Some(function @ Value::Object(_)) = value.get("function")
        {
            if value.get("type").is_some_and(|kind| kind != "function")
                || value.get("name").is_some_and(|name| Some(name) != function.get("name"))
            {
                return None;
            }
            function
        } else {
            value
        };
        let name = function.get("name")?.as_str()?;
        if !self.tool_names.is_empty() && !self.tool_names.contains(name) {
            return None;
        }
        let arguments = function.get("arguments").or_else(|| function.get("input"))?;
        let arguments = if let Some(text) = arguments.as_str() {
            serde_json::from_str::<Value>(text).ok()?
        } else {
            arguments.clone()
        };
        if !arguments.is_object() {
            return None;
        }
        Some((name.to_string(), arguments))
    }

    fn flush_pending_tool_text(&mut self) -> String {
        self.tool_call_end = None;
        let mut text = std::mem::take(&mut self.tool_prefix);
        if self.tool_index == 0 {
            text.push_str(&self.payload);
            text.push_str(&self.buffer);
        } else {
            text.clear();
        }
        self.payload.clear();
        self.buffer.clear();
        text
    }

    fn block_further_tool_calls(&mut self, output: &mut ToolParserOutput) {
        self.blocked = true;
        let text = self.flush_pending_tool_text();
        if !text.is_empty() {
            output.push_text(text);
        }
    }
}

impl<const CHATML: bool> ToolParser for RwkvJsonToolParser<CHATML> {
    fn create(tools: &[Tool]) -> Result<Box<dyn ToolParser>> {
        Ok(Box::new(Self {
            buffer: String::new(),
            tool_prefix: String::new(),
            tool_call_end: None,
            payload: String::new(),
            tool_names: tools.iter().map(|tool| tool.name.clone()).collect(),
            tool_index: 0,
            blocked: false,
            parallel_tool_calls: true,
        }))
    }

    fn supports_early_stop(&self) -> bool {
        true
    }

    fn should_stop(&self) -> bool {
        self.blocked && self.tool_index > 0
    }

    fn configure_parallel_tool_calls(&mut self, parallel_tool_calls: bool) {
        self.parallel_tool_calls = parallel_tool_calls;
    }

    fn structural_tag_builder(&self) -> Option<&dyn StructuralTagBuilder> {
        Some(Self::FORMAT)
    }

    fn parse_into(&mut self, chunk: &str, output: &mut ToolParserOutput) -> Result<()> {
        if chunk.is_empty() {
            return Ok(());
        }
        if self.blocked {
            if self.tool_index == 0 {
                output.push_text(chunk);
            }
            return Ok(());
        }

        self.buffer.push_str(chunk);
        while !self.buffer.is_empty() {
            let close = if let Some(close) = self.tool_call_end {
                close
            } else {
                let after_call = self.tool_index > 0;
                if after_call {
                    let whitespace = self.buffer.len() - self.buffer.trim_start().len();
                    self.buffer.drain(..whitespace);
                }
                let (end, envelope) = Self::FORMAT.find_envelope(&self.buffer, after_call);
                if end > 0 {
                    if after_call {
                        self.block_further_tool_calls(output);
                        break;
                    }
                    output.push_text(&self.buffer[..end]);
                    self.buffer.drain(..end);
                }
                let Some(envelope) = envelope else {
                    break;
                };
                let mut payload_start = envelope.marker.len();
                if let Some(fence) = envelope.fence {
                    let stripped = self.buffer[payload_start..].trim_start();
                    if stripped.is_empty() {
                        break;
                    }
                    if !stripped.starts_with(fence) {
                        if fence.starts_with(stripped) {
                            break;
                        }
                        self.block_further_tool_calls(output);
                        break;
                    }
                    payload_start = self.buffer.len() - stripped.len() + fence.len();
                }
                self.tool_prefix.push_str(&self.buffer[..payload_start]);
                self.tool_call_end = Some(envelope.close);
                self.buffer.drain(..payload_start);
                envelope.close
            };

            let Some(call_end) = self.buffer.find(close) else {
                let payload_end = self.buffer.len() - partial_prefix_len(&self.buffer, close);
                if payload_end > 0 {
                    self.payload.push_str(&self.buffer[..payload_end]);
                    self.buffer.drain(..payload_end);
                }
                break;
            };

            let raw_payload: Cow<'_, str> = if self.payload.is_empty() {
                Cow::Borrowed(&self.buffer[..call_end])
            } else {
                Cow::Owned(format!("{}{}", self.payload, &self.buffer[..call_end]))
            };
            let Some(calls) = self.parse_payload(raw_payload.trim()) else {
                self.block_further_tool_calls(output);
                break;
            };
            for (name, arguments) in calls {
                output.push_call(ToolCallDelta {
                    tool_index: self.tool_index,
                    name: Some(name),
                    arguments: arguments.to_string(),
                });
                self.tool_index += 1;
                if !self.parallel_tool_calls {
                    break;
                }
            }
            if !self.parallel_tool_calls || self.tool_prefix == TOOL_CALLS_TAG {
                self.block_further_tool_calls(output);
                break;
            }
            self.tool_prefix.clear();
            self.tool_call_end = None;
            self.payload.clear();
            self.buffer.drain(..call_end + close.len());
        }
        Ok(())
    }

    fn finish(&mut self) -> Result<ToolParserOutput> {
        let mut output = ToolParserOutput::default();
        let text = self.flush_pending_tool_text();
        if !text.is_empty() {
            output.push_text(text);
        }
        self.reset();
        Ok(output)
    }

    fn reset(&mut self) -> String {
        self.tool_index = 0;
        self.blocked = false;
        self.flush_pending_tool_text()
    }
}

/// Extension methods for easily testing `ToolParser` implementations.
///
/// These helpers do not handle partial parsing or error recovery, so they are
/// not intended for use in production code paths.
#[cfg(any(test, feature = "test-util"))]
#[easy_ext::ext(ToolParserTestExt)]
impl<T: ToolParser + ?Sized> T {
    /// Feed one decoded text delta and return only if the whole chunk parses.
    ///
    /// If parsing fails, partial committed output is discarded by this helper.
    /// Prefer `parse_into` for more fine-grained control in error recovery.
    pub fn parse_chunk(&mut self, chunk: &str) -> Result<ToolParserOutput> {
        let mut output = ToolParserOutput::default();
        self.parse_into(chunk, &mut output)?;
        Ok(output)
    }

    /// Parse complete tool calls from final output.
    ///
    /// This default implementation reuses the incremental parser lifecycle by
    /// feeding the full output through `parse_chunk()` and then calling `finish()`.
    ///
    /// If parsing fails, partial committed output is discarded by this helper.
    /// Prefer `parse_into` for more fine-grained control in error recovery.
    pub fn parse_complete(&mut self, text: &str) -> Result<ToolParserOutput> {
        let mut output = self.parse_chunk(text)?;
        output.append(self.finish()?);
        Ok(output.coalesce())
    }
}

#[cfg(test)]
mod tests;
