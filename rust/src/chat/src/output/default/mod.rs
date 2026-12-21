// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Default output processing pipeline.

mod unified;

use std::sync::{Arc, Once};

use futures::StreamExt as _;
use irwkv_parser::output_grammar::{BuiltOutputGrammar, OutputGrammarContext};
use irwkv_parser::unified::{CombinedParser, UnifiedParser};
use irwkv_text::tokenizer::DynTokenizer;
use tracing::info;
use xgrammar_structural_tag::ToolChoice;

use self::unified::unified_event_stream;
use super::structured::structured_chat_event_stream;
use crate::error::Result;
use crate::output::{ChatOutputProcessor, DynChatEventStream, DynDecodedTextEventStream};
use crate::parser::reasoning::{ReasoningParser, ReasoningParserFactory};
use crate::parser::tool::{ToolParser, ToolParserFactory};
use crate::parser::unified::{
    HfTemplateError, HfUnifiedParser, ResponseTemplate, UnifiedParserFactory, names,
};
use crate::parser::{ParserSelection, ToolStrictLevel};
use crate::request::{ChatRequest, ChatTool, ChatToolChoice};
use crate::{Error, Result as ChatResult};

/// Default request-scoped output processor used by Hugging Face style chat
/// backends.
///
/// This implementation assumes the backend already emitted decoded text deltas,
/// then optionally layers unified reasoning and tool-call parsing before
/// assembling final structured chat events.
pub struct DefaultChatOutputProcessor {
    parser: Box<dyn UnifiedParser>,
    parallel_tool_calls: bool,
    /// Request facts the initialized parser needs to build its output grammar.
    /// Absent for the plain-text-only processor, which never builds one.
    grammar_inputs: Option<GrammarInputs>,
}

/// Request-scoped inputs for [`UnifiedParser::build_output_grammar`], captured
/// at construction because the chat request is consumed before the prompt is
/// tokenized.
struct GrammarInputs {
    tools: Vec<ChatTool>,
    tool_choice: ToolChoice,
    tool_strict_level: ToolStrictLevel,
}

impl DefaultChatOutputProcessor {
    /// Build the default output processor and apply any parser-specific request
    /// adjustments.
    ///
    /// Parser resolution happens here so that request validation, prompt
    /// rendering, and streaming all observe the same parser-adjusted
    /// request state. The parser is initialized and its output grammar built
    /// later, once the final prompt token IDs are known.
    pub fn new(
        request: &mut ChatRequest,
        model_id: &str,
        tokenizer: DynTokenizer,
        tool_call_parser: &ParserSelection,
        reasoning_parser: &ParserSelection,
        tool_strict_level: ToolStrictLevel,
    ) -> ChatResult<Self> {
        Self::with_response_template(
            request,
            model_id,
            tokenizer,
            &Err(HfTemplateError::Missing),
            tool_call_parser,
            reasoning_parser,
            tool_strict_level,
        )
    }

    /// Like [`Self::new`], additionally providing the model's `response_template`
    /// for the `hf` parser, or why it is unavailable.
    pub fn with_response_template(
        request: &mut ChatRequest,
        model_id: &str,
        tokenizer: DynTokenizer,
        response_template: &std::result::Result<Arc<ResponseTemplate>, HfTemplateError>,
        tool_call_parser: &ParserSelection,
        reasoning_parser: &ParserSelection,
        tool_strict_level: ToolStrictLevel,
    ) -> ChatResult<Self> {
        let tool_name = tool_call_parser.resolve_tool_name(model_id);
        let reasoning_name = reasoning_parser.resolve_reasoning_name(model_id);
        // `hf` is opt-in: `Auto` never selects it, but a usable template is worth a hint.
        let auto = [tool_call_parser, reasoning_parser]
            .iter()
            .any(|selection| matches!(selection, ParserSelection::Auto));
        if auto && tool_name.is_none() && reasoning_name.is_none() && response_template.is_ok() {
            RESPONSE_TEMPLATE_HINT_ONCE.call_once(|| {
                info!(
                    "the model ships a response_template; pass `--tool-call-parser hf \
                     --reasoning-parser hf` to parse with it"
                );
            });
        }
        let parser = if let Some(parser) = Self::resolve_optional_unified_parser(
            request.tools(),
            tokenizer.clone(),
            response_template,
            tool_name,
            reasoning_name,
        )? {
            parser
        } else {
            let tool_parsing_enabled = request.tool_parsing_enabled();
            let tool_parser = if tool_parsing_enabled {
                let mut parser =
                    Self::resolve_tool_parser(request.tools(), model_id, tool_call_parser)?;
                parser.configure_parallel_tool_calls(request.parallel_tool_calls());
                Some(parser)
            } else {
                None
            };
            let reasoning_parser =
                Self::resolve_optional_reasoning_parser(model_id, tokenizer, reasoning_parser)?;
            Box::new(CombinedParser::new(reasoning_parser, tool_parser)) as Box<dyn UnifiedParser>
        };

        if request.tool_parsing_enabled() && parser.supports_early_stop() {
            request.intermediate = true;
        }
        if parser.preserve_special_tokens() {
            request.decode_options.skip_special_tokens = false;
        }

        let tool_strict_level = if matches!(
            tool_name,
            Some(crate::parser::tool::names::RWKV | crate::parser::tool::names::RWKV7S)
        ) && matches!(request.tool_choice(), ChatToolChoice::Auto)
            && !request.parallel_tool_calls()
            && request.sampling_params.structured_outputs.is_none()
        {
            tool_strict_level.max(ToolStrictLevel::Function)
        } else {
            tool_strict_level
        };

        Ok(Self {
            parser,
            parallel_tool_calls: request.parallel_tool_calls(),
            grammar_inputs: Some(GrammarInputs {
                tools: request.tools().to_vec(),
                tool_choice: request.tool_choice().into(),
                tool_strict_level,
            }),
        })
    }

    /// Build the plain-text-only default output processor.
    ///
    /// This keeps the default structured chat-event assembly but disables both
    /// reasoning parsing and tool-call parsing completely, so that all
    /// content is treated as opaque text.
    pub fn plain_text_only() -> Self {
        Self {
            parser: Box::new(CombinedParser::plain_text_only()),
            parallel_tool_calls: true,
            grammar_inputs: None,
        }
    }

    fn resolve_tool_parser(
        tools: &[ChatTool],
        model_id: &str,
        selection: &ParserSelection,
    ) -> ChatResult<Box<dyn ToolParser>> {
        let factory = ToolParserFactory::global();
        let parser_name = match selection {
            ParserSelection::Auto => selection.resolve_tool_name(model_id).ok_or_else(|| {
                Error::ParserUnavailableForModel {
                    kind: "tool",
                    model_id: model_id.to_string(),
                }
            })?,
            ParserSelection::None => return Err(Error::ParserDisabled { kind: "tool" }),
            ParserSelection::Explicit(name) => name.as_str(),
        };

        let parser = factory.create(parser_name, tools)?;

        TOOL_PARSER_LOG_ONCE.call_once(|| info!(parser_name, "using tool parser"));
        Ok(parser)
    }

    fn resolve_optional_unified_parser(
        tools: &[ChatTool],
        tokenizer: DynTokenizer,
        response_template: &std::result::Result<Arc<ResponseTemplate>, HfTemplateError>,
        tool_name: Option<&str>,
        reasoning_name: Option<&str>,
    ) -> ChatResult<Option<Box<dyn UnifiedParser>>> {
        let factory = UnifiedParserFactory::global();
        let Some(parser_name) =
            tool_name.into_iter().chain(reasoning_name).find(|name| factory.contains(name))
        else {
            return Ok(None);
        };
        if tool_name != reasoning_name {
            return Err(Error::IncompatibleParserSelections {
                tool: tool_name.unwrap_or("none").to_owned(),
                reasoning: reasoning_name.unwrap_or("none").to_owned(),
            });
        }

        // `hf` is built from the model's template, never by its registry constructor.
        let parser = if parser_name == names::HF {
            let template =
                response_template.as_ref().map_err(|error| Error::ParserInitialization {
                    kind: "unified",
                    name: parser_name.to_string(),
                    error: Box::new(error.clone()),
                })?;
            Box::new(HfUnifiedParser::new(template.clone(), tools, tokenizer))
        } else {
            factory.create(parser_name, tools, tokenizer)?
        };

        UNIFIED_PARSER_LOG_ONCE.call_once(|| info!(parser_name, "using unified parser"));
        Ok(Some(parser))
    }

    fn resolve_optional_reasoning_parser(
        model_id: &str,
        tokenizer: DynTokenizer,
        selection: &ParserSelection,
    ) -> ChatResult<Option<Box<dyn ReasoningParser>>> {
        let factory = ReasoningParserFactory::global();
        let parser_name = selection.resolve_reasoning_name(model_id);

        let Some(parser_name) = parser_name else {
            REASONING_PARSER_LOG_ONCE.call_once(|| info!("reasoning parsing disabled"));
            return Ok(None);
        };

        let parser = factory.create(parser_name, tokenizer)?;

        REASONING_PARSER_LOG_ONCE.call_once(|| info!(parser_name, "using reasoning parser"));
        Ok(Some(parser))
    }
}

static TOOL_PARSER_LOG_ONCE: Once = Once::new();
static REASONING_PARSER_LOG_ONCE: Once = Once::new();
static UNIFIED_PARSER_LOG_ONCE: Once = Once::new();
static RESPONSE_TEMPLATE_HINT_ONCE: Once = Once::new();

impl ChatOutputProcessor for DefaultChatOutputProcessor {
    fn initialize(&mut self, prompt_token_ids: &[u32]) -> Result<()> {
        self.parser.initialize(prompt_token_ids).map_err(|error| {
            Error::OutputParserInitialization {
                error: Box::new(error),
            }
        })
    }

    fn build_output_grammar(&self) -> Result<Option<BuiltOutputGrammar>> {
        let Some(inputs) = &self.grammar_inputs else {
            return Ok(None);
        };
        self.parser
            .build_output_grammar(&OutputGrammarContext {
                tools: &inputs.tools,
                tool_choice: &inputs.tool_choice,
                tool_strict_level: inputs.tool_strict_level,
                parallel_tool_calls: self.parallel_tool_calls,
            })
            .map_err(|error| Error::OutputGrammar {
                error: Box::new(error),
            })
    }

    /// Transforms a raw generate-output token stream into structured chat
    /// events through two sequential stages once text decoding has
    /// already happened:
    ///
    /// 1. [`unified_event_stream`] — reasoning and tool-call parsing
    /// 2. [`structured_chat_event_stream`] — final block assembly
    fn process(self: Box<Self>, decoded: DynDecodedTextEventStream) -> Result<DynChatEventStream> {
        let parsed = unified_event_stream(decoded, self.parser);
        let structured = structured_chat_event_stream(parsed, self.parallel_tool_calls);

        Ok(structured.boxed())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use irwkv_engine_core_client::protocol::structured_outputs::StructuredOutputsParams;
    use irwkv_tokenizer::test_utils::TestTokenizer;
    use thiserror_ext::AsReport as _;

    use super::DefaultChatOutputProcessor;
    use crate::output::ChatOutputProcessor;
    use crate::parser::unified::{HfTemplateError, ResponseTemplate};
    use crate::parser::{ParserSelection, ToolStrictLevel};
    use crate::request::{ChatRequest, ChatTool, ChatToolChoice, ResolvedToolContext};

    fn tokenizer() -> Arc<TestTokenizer> {
        Arc::new(
            TestTokenizer::new()
                .with_regular_token("<|channel>", 256)
                .with_regular_token("<channel|>", 257),
        )
    }

    #[test]
    fn output_grammar_preserves_tool_strict_level() {
        let build = |level, strict, choice| {
            let tools = vec![ChatTool {
                name: "search".to_string(),
                description: None,
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": { "query": { "type": "string" } },
                    "required": ["query"]
                }),
                strict,
                defer_loading: None,
            }];
            let mut request = ChatRequest {
                tool_context: ResolvedToolContext::new(&[], tools, Some(choice), true).unwrap(),
                ..ChatRequest::for_test()
            };
            let mut processor = DefaultChatOutputProcessor::new(
                &mut request,
                "other-model",
                tokenizer(),
                &ParserSelection::Explicit("rwkv".to_string()),
                &ParserSelection::None,
                level,
            )
            .unwrap();
            processor.initialize(&[]).unwrap();
            processor.build_output_grammar().unwrap()
        };

        assert!(build(ToolStrictLevel::Auto, None, ChatToolChoice::Auto).is_none());
        let envelope = build(ToolStrictLevel::Function, None, ChatToolChoice::Auto).unwrap();
        let parameters = build(ToolStrictLevel::Parameter, None, ChatToolChoice::Auto).unwrap();
        let strict = build(ToolStrictLevel::Auto, Some(true), ChatToolChoice::Auto).unwrap();
        assert_eq!(parameters, strict);
        assert_ne!(envelope, parameters);
        assert!(build(ToolStrictLevel::Parameter, None, ChatToolChoice::None).is_none());
    }

    #[test]
    fn rwkv_auto_grammar_uses_all_tool_call_triggers() {
        for (parallel, strict, structured) in [
            (false, None, false),
            (false, None, true),
            (true, Some(true), false),
        ] {
            let tools = vec![ChatTool {
                name: "lookup".to_string(),
                description: None,
                parameters: serde_json::json!({"type": "object"}),
                strict,
                defer_loading: None,
            }];
            let mut request = ChatRequest {
                tool_context: ResolvedToolContext::new(
                    &[],
                    tools,
                    Some(ChatToolChoice::Auto),
                    parallel,
                )
                .unwrap(),
                ..ChatRequest::for_test()
            };
            if structured {
                request.sampling_params.structured_outputs = Some(StructuredOutputsParams::json(
                    serde_json::json!({"type": "object"}),
                ));
            }
            let mut processor = DefaultChatOutputProcessor::new(
                &mut request,
                "other-model",
                tokenizer(),
                &ParserSelection::Explicit("rwkv".to_string()),
                &ParserSelection::None,
                ToolStrictLevel::Auto,
            )
            .unwrap();
            processor.initialize(&[]).unwrap();
            let built = processor.build_output_grammar().unwrap();
            if structured {
                assert!(built.is_none());
                continue;
            }
            let built = built.unwrap();
            let tag =
                serde_json::to_value(xgrammar_structural_tag::StructuralTag::new(built.format))
                    .unwrap();
            let calls = if parallel {
                &tag["format"]
            } else {
                assert_eq!(tag["format"]["type"], "sequence");
                let elements = tag["format"]["elements"].as_array().unwrap();
                assert_eq!(elements.len(), 2);
                assert_eq!(elements[1]["type"], "optional");
                assert_eq!(elements[1]["content"]["type"], "or");
                let stop_values: Vec<&str> = elements[1]["content"]["elements"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|item| item["value"].as_str().unwrap())
                    .collect();
                assert_eq!(stop_values, vec!["✿", "\nUser:", "\n### User"]);
                &elements[0]
            };
            assert_eq!(calls["type"], "triggered_tags");
            assert_eq!(calls["stop_after_first"], !parallel);
            let markers = [
                "**Tool Call:**",
                "<tool_call>",
                "<tool_calls>",
                "```tool_call",
            ];
            assert_eq!(calls["triggers"], serde_json::json!(markers));
            for (index, marker) in markers.iter().enumerate() {
                assert_eq!(calls["tags"][index]["begin"], *marker);
            }
        }
    }

    #[tokio::test]
    async fn rwkv_tool_call_array_respects_single_call_limit() {
        use futures::{TryStreamExt as _, stream};
        use irwkv_parser::tool::{RwkvToolParser, ToolParser as _};
        use irwkv_parser::unified::CombinedParser;
        use irwkv_text::output::{DecodedTextEvent, Finished};
        use irwkv_text::{DecodedText, SampledDelta};

        use crate::event::{AssistantMessageExt as _, ChatEvent};

        let parser = CombinedParser::new(None, Some(RwkvToolParser::create(&[]).unwrap()));
        let decoded = stream::iter([Ok(DecodedTextEvent::TextDelta {
            decoded: DecodedText::unattributed(
                r#"<tool_calls>[{"name":"first","arguments":{"x":1}},{"name":"second","arguments":{}}]</tool_calls>"#,
            ),
            sampled: SampledDelta::default(),
            finished: Some(Box::new(Finished {
                usage: irwkv_llm::TokenUsage::default(),
                finish_reason: crate::FinishReason::stop_eos(),
                kv_transfer_params: None,
                ec_transfer_params: None,
                sampling_mask: None,
            })),
        })]);
        let parsed = super::unified_event_stream(decoded, Box::new(parser));
        let events = super::structured_chat_event_stream(parsed, false)
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        let [
            ChatEvent::ToolCallStart { index: 0, .. },
            ChatEvent::ToolCallArgumentsDelta { .. },
            ChatEvent::ToolCallEnd { call, .. },
            ChatEvent::Done { message, .. },
        ] = events.as_slice()
        else {
            panic!("expected one streamed call: {events:?}");
        };
        assert_eq!(call.name, "first");
        assert_eq!(call.arguments, r#"{"x":1}"#);
        assert!(message.tool_calls().eq([call]));
    }

    #[test]
    fn rwkv7s_auto_grammar_uses_chatml_trigger_and_turn_stop() {
        for parallel in [false, true] {
            let tools = vec![ChatTool {
                name: "lookup".to_string(),
                description: None,
                parameters: serde_json::json!({"type": "object"}),
                strict: parallel.then_some(true),
                defer_loading: None,
            }];
            let mut request = ChatRequest {
                tool_context: ResolvedToolContext::new(
                    &[],
                    tools,
                    Some(ChatToolChoice::Auto),
                    parallel,
                )
                .unwrap(),
                ..ChatRequest::for_test()
            };
            let mut processor = DefaultChatOutputProcessor::new(
                &mut request,
                "rwkv-rs/rwkv7s",
                tokenizer(),
                &ParserSelection::Auto,
                &ParserSelection::None,
                ToolStrictLevel::Auto,
            )
            .unwrap();
            processor.initialize(&[]).unwrap();
            let built = processor.build_output_grammar().unwrap().unwrap();
            let tag =
                serde_json::to_value(xgrammar_structural_tag::StructuralTag::new(built.format))
                    .unwrap();
            let elements = tag["format"]["elements"].as_array().unwrap();
            assert_eq!(elements[0]["triggers"], serde_json::json!(["<tool_call>"]));
            assert_eq!(elements[0]["stop_after_first"], !parallel);
            assert_eq!(elements[0]["tags"][0]["begin"], "<tool_call>");
            assert_eq!(elements[0]["tags"][0]["end"], "</tool_call>");
            assert_eq!(elements[1]["content"]["value"], "<|im_end|>");
        }
    }

    #[test]
    fn conflicting_unified_parser_selections_report_resolved_names() {
        let mut request = ChatRequest::for_test();
        let error = match DefaultChatOutputProcessor::new(
            &mut request,
            "rwkv",
            tokenizer(),
            &ParserSelection::Explicit("rwkv".to_string()),
            &ParserSelection::Explicit("hf".to_string()),
            ToolStrictLevel::Auto,
        ) {
            Ok(_) => panic!("expected mixed Gemma4 parser selection to fail"),
            Err(error) => error,
        };

        expect_test::expect!["unified parsing requires the tool and reasoning selections to resolve to the same parser; resolved tool=rwkv, reasoning=hf"]
            .assert_eq(&format!("{error}"));
    }

    type TemplateResult = Result<Arc<ResponseTemplate>, HfTemplateError>;

    fn loaded_template() -> TemplateResult {
        Ok(Arc::new(
            ResponseTemplate::from_json(&serde_json::json!({
                "start_anchor": "<|turn>model\n",
                "fields": {
                    "thinking": {"open": "<|channel>thought\n", "close": "<channel|>"},
                    "content": {"close": "<turn|>"},
                },
            }))
            .unwrap(),
        ))
    }

    fn invalid_template() -> TemplateResult {
        let error = ResponseTemplate::from_json(&serde_json::json!({"fields": {"content": {}}}))
            .unwrap_err();
        Err(error)
    }

    /// Build a processor for `model_id`, returning whether it keeps special
    /// tokens (only parsers that need them, such as `hf`, turn this on).
    fn keeps_special_tokens(
        model_id: &str,
        template: &TemplateResult,
        tool: &ParserSelection,
        reasoning: &ParserSelection,
    ) -> crate::Result<bool> {
        let mut request = ChatRequest::for_test();
        DefaultChatOutputProcessor::with_response_template(
            &mut request,
            model_id,
            tokenizer(),
            template,
            tool,
            reasoning,
            ToolStrictLevel::Auto,
        )?;
        Ok(!request.decode_options.skip_special_tokens)
    }

    #[test]
    fn explicit_hf_uses_the_model_response_template() {
        let hf = ParserSelection::Explicit("hf".to_string());
        assert!(keeps_special_tokens("other-model", &loaded_template(), &hf, &hf).unwrap());
    }

    #[test]
    fn explicit_hf_without_usable_template_fails() {
        let hf = ParserSelection::Explicit("hf".to_string());
        let error = |template| {
            keeps_special_tokens("other-model", &template, &hf, &hf)
                .unwrap_err()
                .to_report_string()
        };
        expect_test::expect!["failed to initialize unified parser `hf`: the model's tokenizer_config.json provides no response_template"]
            .assert_eq(&error(Err(HfTemplateError::Missing)));
        expect_test::expect!["failed to initialize unified parser `hf`: invalid response_template: response_template must define 'start_anchor' or 'start_anchor_pattern'."]
            .assert_eq(&error(invalid_template()));
    }

    #[test]
    fn auto_never_selects_hf() {
        let auto = ParserSelection::Auto;
        // Without a matching parser, parsing stays disabled even with a usable template.
        assert!(!keeps_special_tokens("other-model", &loaded_template(), &auto, &auto).unwrap());
        // An unusable template is not consulted unless `hf` is selected.
        assert!(!keeps_special_tokens("other-model", &invalid_template(), &auto, &auto).unwrap());
        keeps_special_tokens("google/gemma-4-27b-it", &invalid_template(), &auto, &auto).unwrap();
    }

    #[test]
    fn hf_requires_matching_parser_selections() {
        let error = keeps_special_tokens(
            "other-model",
            &loaded_template(),
            &ParserSelection::Explicit("hf".to_string()),
            &ParserSelection::None,
        )
        .unwrap_err();

        expect_test::expect!["unified parsing requires the tool and reasoning selections to resolve to the same parser; resolved tool=hf, reasoning=none"]
            .assert_eq(&format!("{error}"));
    }
}
