// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use super::{
    Result, Rwkv7sToolParser, RwkvToolParser, Tool, ToolCallDelta, ToolParser, ToolParserEvent,
    ToolParserOutput,
};
use crate::tool::ToolParserTestExt as _;

#[test]
fn rwkv_parser_accepts_split_markers_and_parallel_calls() {
    use super::test_utils::{collect_stream, split_by_chars, test_tools};

    let input = "Searching. **Tool Call:**\n```json\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}\n```\n**Tool Call:**\n```json\n{\"name\":\"add\",\"arguments\":{\"x\":1}}\n```";
    let mut parser = RwkvToolParser::create(&test_tools()).unwrap();
    let output = collect_stream(parser.as_mut(), &split_by_chars(input, 2));

    assert_eq!(output.normal_text(), "Searching. ");
    assert_eq!(output.calls().len(), 2);
    assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
    assert_eq!(output.calls()[0].arguments, "{\"city\":\"Paris\"}");
    assert_eq!(output.calls()[1].name.as_deref(), Some("add"));
}

#[test]
fn rwkv_parser_preserves_unrecognized_call_as_text() {
    use super::test_utils::test_tools;

    let text = "hello **Tool Call:**\n```json\n{\"name\":\"unknown\",\"arguments\":{}}\n```";
    let mut parser = RwkvToolParser::create(&test_tools()).unwrap();
    let output = parser.parse_complete(text).unwrap();
    assert_eq!(output.normal_text(), text);
    assert!(output.calls().is_empty());
}

#[test]
fn rwkv_parser_ignores_unclosed_fence_after_complete_json_payload() {
    use super::test_utils::{collect_stream, split_by_chars, test_tools};

    let complete = "**Tool Call:**\n```json\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}\n```";
    let unclosed = "**Tool Call:**\n```json\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Berlin\"}}\n``";

    let mut single = RwkvToolParser::create(&test_tools()).unwrap();
    let single_out = collect_stream(single.as_mut(), &split_by_chars(unclosed, 1));
    assert!(single_out.calls().is_empty());
    assert_eq!(single_out.normal_text(), unclosed);

    let joined = format!("{complete}\n{unclosed}");
    let mut after_valid = RwkvToolParser::create(&test_tools()).unwrap();
    let after_valid_out = collect_stream(after_valid.as_mut(), &split_by_chars(&joined, 1));
    assert_eq!(after_valid_out.calls().len(), 1);
    assert_eq!(after_valid_out.calls()[0].arguments, "{\"city\":\"Paris\"}");
    assert!(after_valid_out.normal_text().is_empty());
}

#[test]
fn rwkv_parser_flushes_malformed_call_immediately_and_blocks_later_calls() {
    use super::test_utils::{split_by_chars, test_tools};

    // Case 1: first block is unrecognized (malformed), followed by a valid call.
    // The malformed block must flush as text as soon as it closes and later
    // chunks must stream directly as text without calling another tool.
    let invalid = "**Tool Call:**\n```json\n{\"name\":\"unknown\",\"arguments\":{}}\n```\n";
    let trailing = "**Tool Call:**\n```json\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}\n```";
    let mut parser = RwkvToolParser::create(&test_tools()).unwrap();
    let mut committed = ToolParserOutput::default();
    for chunk in split_by_chars(invalid, 5) {
        parser.parse_into(chunk, &mut committed).unwrap();
    }
    assert!(!parser.should_stop());
    assert_eq!(committed.normal_text(), invalid);
    assert!(committed.calls().is_empty());

    let mut after = ToolParserOutput::default();
    for chunk in split_by_chars(trailing, 5) {
        parser.parse_into(chunk, &mut after).unwrap();
    }
    assert_eq!(after.normal_text(), trailing);
    assert!(after.calls().is_empty());
    assert!(parser.finish().unwrap().events.is_empty());

    // Case 2: valid call followed by invalid call and another valid call.
    let valid_first = "**Tool Call:**\n```json\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}\n```\n";
    let mut mixed = RwkvToolParser::create(&test_tools()).unwrap();
    let mut mixed_out = ToolParserOutput::default();
    for chunk in split_by_chars(&format!("{valid_first}{invalid}{trailing}"), 5) {
        mixed.parse_into(chunk, &mut mixed_out).unwrap();
    }
    assert!(mixed.should_stop());
    mixed_out.append(mixed.finish().unwrap());
    assert_eq!(mixed_out.calls().len(), 1);
    assert_eq!(mixed_out.calls()[0].arguments, "{\"city\":\"Paris\"}");
    assert!(mixed_out.normal_text().is_empty());
}

#[test]
fn rwkv_parser_accepts_flat_and_wrapped_input() {
    let mut parser = RwkvToolParser::create(&[]).unwrap();
    for input in [r#"{"x":1}"#, r#""{\"x\":1}""#] {
        let flat = format!(r#"{{"name":"add","input":{input}}}"#);
        let wrapped = format!(r#"{{"function":{flat}}}"#);
        for payload in [flat, wrapped] {
            let output =
                parser.parse_complete(&format!("<tool_call>{payload}</tool_call>")).unwrap();
            assert_eq!(output.calls()[0].arguments, r#"{"x":1}"#);
        }
    }
}

#[test]
fn rwkv_parsers_stop_at_the_first_non_opener_after_parallel_calls() {
    use super::test_utils::{split_by_chars, test_tools};

    let call = r#"<tool_call>{"name":"add","arguments":{}}</tool_call>"#;
    for mut parser in [
        RwkvToolParser::create(&test_tools()).unwrap(),
        Rwkv7sToolParser::create(&test_tools()).unwrap(),
    ] {
        assert!(parser.supports_early_stop());
        for separator in [
            "Q: OBSERVATION:",
            "### Tool Output",
            "Human: <tool_response>",
            "<tool_result>",
            "prose",
            "```tool_call_example",
            "**Tool Call:** invalid fence",
            "<tool_call>invalid</tool_call>",
        ] {
            let text = format!("Checking.{call} \t\n{call}\n{separator}");
            for size in [1, text.len()] {
                let mut output = ToolParserOutput::default();
                for chunk in split_by_chars(&text, size) {
                    parser.parse_into(chunk, &mut output).unwrap();
                }
                assert!(parser.should_stop());
                assert_eq!(output.normal_text(), "Checking.");
                assert_eq!(output.calls().len(), 2);
                assert!(parser.parse_chunk(call).unwrap().events.is_empty());
                assert!(parser.finish().unwrap().events.is_empty());
            }
        }
        assert_eq!(parser.parse_chunk(call).unwrap().calls().len(), 1);
        assert!(!parser.should_stop());
        parser.reset();
        parser.configure_parallel_tool_calls(false);
        assert_eq!(parser.parse_chunk(call).unwrap().calls().len(), 1);
        assert!(parser.should_stop());
    }
}

#[test]
fn rwkv_parser_stops_at_batch_close() {
    let item = r#"{"name":"add","arguments":{}}"#;
    let batch = format!("<tool_calls>[{item},{item}]</tool_calls>");
    for parallel in [true, false] {
        let mut parser = RwkvToolParser::create(&[]).unwrap();
        parser.configure_parallel_tool_calls(parallel);
        let output = parser.parse_chunk(&batch).unwrap();
        assert_eq!(output.calls().len(), if parallel { 2 } else { 1 });
        assert!(parser.should_stop());
    }
}

#[test]
fn rwkv_parser_reset_recovers_open_fence_and_payload() {
    use super::test_utils::test_tools;

    let mut parser = RwkvToolParser::create(&test_tools()).unwrap();
    let prefix = "Checking.\n";
    for partial in [
        "**Tool Call:**\n```json\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Par",
        "<tool_call",
        "<tool_calls",
        "<tool_call>{\"function\":{}}</tool_",
        "```tool_call",
        "```tool_call\n{\"name\":\"add\"}\n``",
    ] {
        let out = parser.parse_chunk(&format!("{prefix}{partial}")).unwrap();
        assert_eq!(out.normal_text(), prefix);
        assert!(out.calls().is_empty());
        assert_eq!(parser.reset(), partial);
        assert_eq!(
            parser.parse_complete(partial).unwrap().normal_text(),
            partial
        );
    }
}

#[test]
fn rwkv_parsers_accept_chatml_calls_across_chunk_boundaries() {
    use super::test_utils::{collect_stream, split_by_chars, test_tools};

    let input = concat!(
        "查詢天氣。\n\n",
        r#"<tool_call>{"type":"function","function":{"name":"get_weather","arguments":{"city":"臺北"}}}</tool_call>"#,
        "\n<tool_call>\n",
        r#"{"name": "add", "arguments": "{\"x\": 1}"}"#,
        "\n</tool_call>\nQuestion: <tool_result>...<|im_end|>"
    );
    let tools = test_tools();
    for mut parser in [
        RwkvToolParser::create(&tools).unwrap(),
        Rwkv7sToolParser::create(&tools).unwrap(),
    ] {
        let expected = parser.parse_complete(input).unwrap();
        for chunk_size in [1, 7, input.chars().count()] {
            let output = collect_stream(parser.as_mut(), &split_by_chars(input, chunk_size));
            assert_eq!(output, expected);
        }
        assert_eq!(expected.normal_text(), "查詢天氣。\n\n");
        assert_eq!(expected.calls().len(), 2);
        assert_eq!(expected.calls()[0].name.as_deref(), Some("get_weather"));
        assert_eq!(expected.calls()[0].arguments, "{\"city\":\"臺北\"}");
        assert_eq!(expected.calls()[1].tool_index, 1);
        assert_eq!(expected.calls()[1].name.as_deref(), Some("add"));
        assert_eq!(expected.calls()[1].arguments, "{\"x\":1}");
    }
}

#[test]
fn rwkv_parser_only_scans_for_the_active_close() {
    use super::test_utils::{collect_stream, split_by_chars, test_tools};

    let flat = r#"{"name":"add","arguments":{"x":1}}"#;
    let flat_with_extra = r#"{"name":"add","arguments":{"x":1},"function":"x"}"#;
    let wrapped = r#"{"type":"function","function":{"name":"add","arguments":"{\"x\":2}"}}"#;
    let prefix = format!("例\n```json\n{flat}\n```\n```tool_call_example\n{flat}\n```\n");
    let chatml = r#"<tool_call>{"name":"get_weather","arguments":{"city":"**Tool Call:** ```json"}}</tool_call>"#;
    let text = format!(
        "{prefix}{chatml}\n```tool_call\n{flat_with_extra}\n```\n```tool_call{wrapped}```\n\
         **Tool Call:**\t```json\n{{\"function\":{flat}}}\n```\n\
         <tool_calls>{flat}</tool_calls>\n{chatml}"
    );
    let mut parser = RwkvToolParser::create(&test_tools()).unwrap();
    let expected = parser.parse_complete(&text).unwrap();
    assert_eq!(expected.normal_text(), prefix);
    assert_eq!(
        expected.calls().iter().map(|call| call.arguments.as_str()).collect::<Vec<_>>(),
        [
            r#"{"city":"**Tool Call:** ```json"}"#,
            r#"{"x":1}"#,
            r#"{"x":2}"#,
            r#"{"x":1}"#,
            r#"{"x":1}"#
        ]
    );
    for size in [1, 7, text.len()] {
        assert_eq!(
            collect_stream(parser.as_mut(), &split_by_chars(&text, size)),
            expected
        );
    }

    let mut chatml_only = Rwkv7sToolParser::create(&test_tools()).unwrap();
    let fenced = format!("```tool_call\n{flat}\n```\n<tool_calls>[{flat}]</tool_calls>");
    assert_eq!(
        chatml_only.parse_complete(&fenced).unwrap().normal_text(),
        fenced
    );
}

#[test]
fn rwkv_parser_expands_tool_call_arrays_in_order() {
    use super::test_utils::{collect_stream, split_by_chars, test_tools};

    let wrapped = r#"{
        "id": "call_818f2cb8b03a4d38bccbbc4a",
        "name": "bash",
        "type": "function",
        "function": {"name":"bash","arguments":"{\"command\":\"ls -la\"}"}
    }"#;
    let flat = r#"{"name":"add","arguments":{"x":1}}"#;
    let text = format!(
        "Checking. <tool_calls>\n[{wrapped},{flat},{wrapped}]\n</tool_calls>\n<tool_calls>[{flat}]</tool_calls>"
    );
    let mut tools = test_tools();
    tools[0].name = "bash".into();
    let mut parser = RwkvToolParser::create(&tools).unwrap();
    let output = parser.parse_complete(&text).unwrap();
    assert_eq!(output.normal_text(), "Checking. ");
    assert_eq!(
        output
            .calls()
            .iter()
            .map(|call| (
                call.tool_index,
                call.name.as_deref(),
                call.arguments.as_str()
            ))
            .collect::<Vec<_>>(),
        [
            (0, Some("bash"), r#"{"command":"ls -la"}"#),
            (1, Some("add"), r#"{"x":1}"#),
            (2, Some("bash"), r#"{"command":"ls -la"}"#),
        ]
    );
    assert_eq!(
        collect_stream(parser.as_mut(), &split_by_chars(&text, 1)),
        output
    );
}

#[test]
fn rwkv_parser_rejects_the_entire_invalid_array() {
    use super::test_utils::{collect_stream, split_by_chars, test_tools};

    let mut parser = RwkvToolParser::create(&test_tools()).unwrap();
    let item = r#"{"name":"add","arguments":{}}"#;
    let unknown = r#"{"name":"unknown","arguments":{}}"#;
    let valid = format!("<tool_call>{item}</tool_call>");
    let prior = parser.parse_complete(&valid).unwrap();
    for array in ["[]", &format!("[{item},{unknown}]")] {
        let invalid = format!("<tool_calls>{array}</tool_calls>{valid}");
        let output = parser.parse_complete(&invalid).unwrap();
        assert_eq!(output.normal_text(), invalid);
        assert!(output.calls().is_empty());
        assert_eq!(
            collect_stream(parser.as_mut(), &split_by_chars(&invalid, 1)),
            output
        );
        let mixed = format!("{valid}{invalid}");
        assert_eq!(parser.parse_complete(&mixed).unwrap(), prior);
        assert_eq!(
            collect_stream(parser.as_mut(), &split_by_chars(&mixed, 1)),
            prior
        );
    }
}

#[test]
fn rwkv_parsers_recover_invalid_or_unclosed_calls() {
    use super::test_utils::{collect_stream, split_by_chars, test_tools};

    let valid = r#"<tool_call>{"name":"add","arguments":{"x":1}}</tool_call>"#;
    let tools = test_tools();
    for mut parser in [
        RwkvToolParser::create(&tools).unwrap(),
        Rwkv7sToolParser::create(&tools).unwrap(),
    ] {
        for payload in [
            "invalid JSON",
            r#"{"name":"unknown","arguments":{}}"#,
            r#"{"type":"other","function":{"name":"add","arguments":{}}}"#,
            r#"{"function":{"name":"add"}}"#,
            r#"{"name":"other","function":{"name":"add","arguments":{}}}"#,
            r#"{"name":1,"function":{"name":"add","arguments":{}}}"#,
            r#"{"name":"add","arguments":null,"input":{}}"#,
            r#"{"function":{"name":"add","arguments":[],"input":{}}}"#,
            r#"{"function":{"name":1,"arguments":{}}}"#,
            r#"{"function":{"name":"add","arguments":[]}}"#,
            r#"{"function":{"name":"add","arguments":"[]"}}"#,
        ] {
            let invalid = format!("<tool_call>{payload}</tool_call>\n{valid}");
            let output = collect_stream(parser.as_mut(), &split_by_chars(&invalid, 1));
            assert_eq!(output.normal_text(), invalid);
            assert!(output.calls().is_empty());
            assert_eq!(parser.parse_complete(&invalid).unwrap(), output);
        }
        for invalid in [
            "<tool_cal",
            &valid[..valid.len() - 2],
            "<tool_call>invalid</tool_call>",
        ] {
            let output = collect_stream(parser.as_mut(), &split_by_chars(invalid, 1));
            assert_eq!(output.normal_text(), invalid);
            assert!(output.calls().is_empty());

            let mixed = format!("{valid}\n{invalid}");
            let output = collect_stream(parser.as_mut(), &split_by_chars(&mixed, 1));
            assert!(output.normal_text().is_empty());
            assert_eq!(output.calls().len(), 1);
            assert_eq!(output.calls()[0].arguments, "{\"x\":1}");
        }
    }
}

#[test]
fn rwkv_visible_grammar_preserves_schemas_and_tool_choice() {
    use serde_json::json;
    use xgrammar_structural_tag::ToolChoice;
    use xgrammar_structural_tag::format::Format;

    use super::test_utils::test_tools;
    use crate::output_grammar::test_utils::outline;
    use crate::output_grammar::{OutputGrammarContext, ToolStrictLevel};

    let mut tools = test_tools();
    tools.truncate(2);
    tools[0].name = "get.weather+*".into();
    tools[0].parameters = json!({
        "type": "object",
        "$defs": {"city": {"type": "string"}},
        "properties": {"city": {"$ref": "#/$defs/city"}},
        "required": ["city"]
    });
    for (parser, markers, stops) in [
        (
            RwkvToolParser::create(&tools).unwrap(),
            &[
                "**Tool Call:**",
                "<tool_call>",
                "<tool_calls>",
                "```tool_call",
            ][..],
            &["✿", "\nUser:", "\n### User"][..],
        ),
        (
            Rwkv7sToolParser::create(&tools).unwrap(),
            &["<tool_call>"][..],
            &["<|im_end|>"][..],
        ),
    ] {
        for (choice, parallel, named) in [
            (ToolChoice::required(), true, false),
            (ToolChoice::required(), false, false),
            (ToolChoice::function("get.weather+*"), true, true),
        ] {
            let format = parser
                .build_visible_format(&OutputGrammarContext {
                    tools: &tools,
                    tool_choice: &choice,
                    tool_strict_level: ToolStrictLevel::Parameter,
                    parallel_tool_calls: parallel,
                })
                .unwrap()
                .unwrap();
            let Format::Sequence(sequence) = format else {
                panic!("expected a sequence")
            };
            assert_eq!(
                sequence.elements[0],
                Format::any_text_excluding(&[markers, stops].concat())
            );
            let Format::TagsWithSeparator(calls) = &sequence.elements[1] else {
                panic!("expected tool calls")
            };
            assert!(calls.at_least_one);
            assert_eq!(calls.stop_after_first, named || !parallel);
            assert_eq!(calls.tags.len(), markers.len());
            for (tag, marker) in calls.tags.iter().zip(markers) {
                assert_eq!(tag.begin, (*marker).into());
                let content = outline(&tag.content);
                assert!(content.contains(r#""id""#));
                assert!(content.contains(r#""function""#));
                assert!(content.contains(r#"`"get.weather+*"`"#));
                assert_eq!(content.contains(r#"`"add"`"#), !named);
                let schema = "json({ city: city } where city = string)";
                let plural = *marker == "<tool_calls>";
                let repeated = plural && parallel && !named;
                assert_eq!(content.contains("repeat 0.."), repeated);
                let payloads = 1 + usize::from(plural) + usize::from(repeated);
                assert_eq!(content.matches(schema).count(), 2 * payloads);
            }
        }
        let empty_auto = parser
            .build_visible_format(&OutputGrammarContext {
                tools: &[],
                tool_choice: &ToolChoice::auto(),
                tool_strict_level: ToolStrictLevel::Function,
                parallel_tool_calls: true,
            })
            .unwrap();
        assert!(empty_auto.is_none());
    }
}

struct DefaultParser;

impl ToolParser for DefaultParser {
    fn create(_tools: &[Tool]) -> Result<Box<dyn ToolParser>>
    where
        Self: Sized + 'static,
    {
        Ok(Box::new(Self))
    }

    fn parse_into(&mut self, _chunk: &str, _output: &mut ToolParserOutput) -> Result<()> {
        Ok(())
    }

    fn finish(&mut self) -> Result<ToolParserOutput> {
        Ok(ToolParserOutput::default())
    }

    fn reset(&mut self) -> String {
        String::new()
    }
}

#[test]
fn tool_parser_does_not_preserve_special_tokens_by_default() {
    let parser = DefaultParser;

    assert!(!parser.preserve_special_tokens());
}

#[test]
fn tool_parser_output_coalesces_adjacent_text_events() {
    let mut output = ToolParserOutput::default();
    output.push_text("hello");
    output.push_text(" ");
    output.push_text("world");
    output.push_call(ToolCallDelta {
        tool_index: 0,
        name: Some("lookup".to_string()),
        arguments: "{}".to_string(),
    });
    output.push_text("!");

    assert_eq!(
        output.events,
        vec![
            ToolParserEvent::Text("hello world".to_string()),
            ToolParserEvent::ToolCall(ToolCallDelta {
                tool_index: 0,
                name: Some("lookup".to_string()),
                arguments: "{}".to_string(),
            }),
            ToolParserEvent::Text("!".to_string()),
        ]
    );
}

#[test]
fn tool_parser_output_append_coalesces_adjacent_text_events() {
    let mut output = ToolParserOutput::default();
    output.push_text("hello");

    let mut other = ToolParserOutput::default();
    other.push_text(" ");
    other.push_text("world");
    output.append(other);

    let mut after_call = ToolParserOutput::default();
    after_call.push_call(ToolCallDelta {
        tool_index: 0,
        name: Some("lookup".to_string()),
        arguments: "{}".to_string(),
    });
    after_call.push_text("!");
    output.append(after_call);

    assert_eq!(
        output.events,
        vec![
            ToolParserEvent::Text("hello world".to_string()),
            ToolParserEvent::ToolCall(ToolCallDelta {
                tool_index: 0,
                name: Some("lookup".to_string()),
                arguments: "{}".to_string(),
            }),
            ToolParserEvent::Text("!".to_string()),
        ]
    );
}

#[test]
fn default_parse_complete_delegates_through_parse_chunk_and_finish() {
    struct StreamingParser;

    impl ToolParser for StreamingParser {
        fn create(_tools: &[Tool]) -> Result<Box<dyn ToolParser>>
        where
            Self: Sized + 'static,
        {
            Ok(Box::new(Self))
        }

        fn parse_into(&mut self, _chunk: &str, output: &mut ToolParserOutput) -> Result<()> {
            output.push_text("prefix ");
            for call in [
                ToolCallDelta {
                    tool_index: 0,
                    name: Some("weather".to_string()),
                    arguments: "{\"location\":".to_string(),
                },
                ToolCallDelta {
                    tool_index: 0,
                    name: None,
                    arguments: "\"Paris\"".to_string(),
                },
                ToolCallDelta {
                    tool_index: 1,
                    name: Some("time".to_string()),
                    arguments: "{\"timezone\":".to_string(),
                },
            ] {
                output.push_call(call);
            }
            Ok(())
        }

        fn finish(&mut self) -> Result<ToolParserOutput> {
            let mut output = ToolParserOutput::default();
            output.push_text("suffix");
            output.push_call(ToolCallDelta {
                tool_index: 0,
                name: None,
                arguments: "}".to_string(),
            });
            output.push_call(ToolCallDelta {
                tool_index: 1,
                name: None,
                arguments: "\"UTC\"}".to_string(),
            });
            Ok(output)
        }

        fn reset(&mut self) -> String {
            String::new()
        }
    }

    let mut parser = StreamingParser;
    let output = parser.parse_complete("ignored").unwrap();
    assert_eq!(output.normal_text(), "prefix suffix");
    assert_eq!(
        output.calls().into_iter().cloned().collect::<Vec<_>>(),
        vec![
            ToolCallDelta {
                tool_index: 0,
                name: Some("weather".to_string()),
                arguments: "{\"location\":\"Paris\"}".to_string(),
            },
            ToolCallDelta {
                tool_index: 1,
                name: Some("time".to_string()),
                arguments: "{\"timezone\":\"UTC\"}".to_string(),
            },
        ]
    );
}
