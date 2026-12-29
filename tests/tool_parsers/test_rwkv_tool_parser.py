# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from typing import Any

import pytest
from xgrammar import Grammar
from xgrammar.testing import _is_grammar_accept_string

from irwkv.entrypoints.generate.base.protocol import DeltaMessage
from irwkv.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionToolsParam,
)
from irwkv.entrypoints.openai.responses.protocol import ResponsesRequest
from irwkv.parser.parser_manager import ParserManager
from irwkv.tool_parsers import ToolParser, ToolParserManager
from irwkv.tool_parsers.rwkv_tool_parser import Rwkv7sToolParser, RwkvToolParser
from irwkv.tool_parsers.structural_tag_registry import (
    get_model_structural_tag,
    limit_to_single_tool_call,
)
from irwkv.tool_parsers.tool_strict_level import ToolStrictLevel


class FakeTokenizer:
    def get_vocab(self) -> dict[str, int]:
        return {}


def _tool(name: str) -> ChatCompletionToolsParam:
    return ChatCompletionToolsParam(
        type="function",
        function={
            "name": name,
            "description": f"{name} description",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    )


def _request(
    tools: list[ChatCompletionToolsParam] | None = None,
    tool_choice: Any = "auto",
    parallel_tool_calls: bool | None = None,
) -> ChatCompletionRequest:
    kwargs: dict[str, Any] = {}
    if tools is not None:
        kwargs.update(
            tools=[tool.model_dump() for tool in tools],
            tool_choice=tool_choice,
        )
    if parallel_tool_calls is not None:
        kwargs["parallel_tool_calls"] = parallel_tool_calls
    return ChatCompletionRequest(
        model="rwkv-test",
        messages=[{"role": "user", "content": "hi"}],
        **kwargs,
    )


def _parser(
    tools: list[ChatCompletionToolsParam] | None = None,
    name: str = "rwkv",
) -> ToolParser:
    return ToolParserManager.get_tool_parser(name)(FakeTokenizer(), tools=tools)


def _tool_call(name: str, arguments: dict[str, Any] | str) -> str:
    return (
        "**Tool Call:**\n"
        "```json\n"
        f"{json.dumps({'name': name, 'arguments': arguments}, indent=2)}\n"
        "```"
    )


def _chatml_tool_call(name: str, arguments: dict[str, Any] | str) -> str:
    payload = json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False)
    return f"<tool_call>\n{payload}\n</tool_call>"


def _stream(
    parser: ToolParser,
    text: str,
    request: ChatCompletionRequest,
    chunk_size: int,
) -> list[DeltaMessage]:
    previous_text = ""
    deltas: list[DeltaMessage] = []
    for index in range(0, len(text), chunk_size):
        delta_text = text[index : index + chunk_size]
        current_text = previous_text + delta_text
        delta = parser.extract_tool_calls_streaming(
            previous_text=previous_text,
            current_text=current_text,
            delta_text=delta_text,
            previous_token_ids=[],
            current_token_ids=[],
            delta_token_ids=[],
            request=request,
        )
        previous_text = current_text
        if delta is not None:
            deltas.append(delta)
    finish = getattr(parser, "finish_streaming", None)
    if finish is not None and (delta := finish()) is not None:
        deltas.append(delta)
    return deltas


@pytest.mark.parametrize(
    "text",
    [
        "There is no tool call here.",
        '```json\n{"name": "get_weather", "arguments": {}}\n```',
        '```json\n[{"name":"get_weather","arguments":{}}]\n```',
        '```tool_call_example\n{"name":"get_weather","arguments":{}}\n```',
        "Checking. ```tool_call",
        "**Tool Call:** plain text " + _chatml_tool_call("get_weather", {}),
        '**Tool Call:**\n```json\n{"name": "get_weather"}\n```',
        '<tool_call>{"name":"other",'
        '"function":{"name":"get_weather","arguments":{}}}</tool_call>',
        '<tool_call>{"name":1,'
        '"function":{"name":"get_weather","arguments":{}}}</tool_call>',
        '<tool_call>{"name":"get_weather","arguments":null,"input":{}}</tool_call>',
        '<tool_call>{"function":{"name":"get_weather",'
        '"arguments":[],"input":{}}}</tool_call>',
        '<tool_call>{"function":{"name":1,"arguments":{}}}</tool_call>',
        '<tool_call>{"function":{"name":"get_weather","arguments":[]}}</tool_call>',
        '<tool_call>{"function":{"name":"get_weather","arguments":"[]"}}</tool_call>',
        "<tool_calls>[]</tool_calls>",
        '<tool_calls>[{"name":"get_weather","arguments":{}},'
        '{"name":"unknown","arguments":{}}]</tool_calls>'
        + _chatml_tool_call("get_weather", {}),
        _tool_call("unknown", {"city": "Paris"}),
    ],
)
def test_non_tool_output_remains_content(text: str) -> None:
    tools = [_tool("get_weather")]
    request = _request(tools)
    result = _parser(tools).extract_tool_calls(text, request)

    assert (result.tools_called, result.tool_calls, result.content) == (False, [], text)
    parser = _parser(tools)
    deltas = _stream(parser, text, request, 1)
    assert "".join(delta.content or "" for delta in deltas) == text
    assert not any(delta.tool_calls for delta in deltas)
    assert not parser.should_stop


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("value", [{"command": "ls"}, '{"command":"ls"}'])
def test_input_alias(wrapped: bool, value: dict | str) -> None:
    tools = [_tool("bash")]
    request = _request(tools)
    function = {"name": "bash", "input": value}
    payload = {"function": function} if wrapped else function
    text = f"<tool_call>{json.dumps(payload)}</tool_call>"
    parser = _parser(tools)
    result = parser.extract_tool_calls(text, request)
    deltas = _stream(parser, text, request, 1)
    for calls in (result.tool_calls, deltas[0].tool_calls):
        assert json.loads(calls[0].function.arguments) == {"command": "ls"}


@pytest.mark.parametrize("parser_name", ["rwkv", "rwkv7s"])
@pytest.mark.parametrize("chunk_size", [1, 10_000])
@pytest.mark.parametrize(
    "separator",
    [
        "Q: OBSERVATION:",
        "### Tool Output",
        "Human: <tool_response>",
        "<tool_result>",
        "prose",
        "```tool_call_example",
        "**Tool Call:** invalid fence",
        "<tool_call>invalid</tool_call>",
        _chatml_tool_call("unknown", {}),
    ],
)
def test_stops_before_future_turns(
    parser_name: str, chunk_size: int, separator: str
) -> None:
    tools = [_tool("bash")]
    request = _request(tools)
    parser = _parser(tools, parser_name)
    call = _chatml_tool_call("bash", {})
    text = f"Checking.{call} \n\t{call}\n\n{separator}\n{call}"
    result = parser.extract_tool_calls(text, request)
    deltas = _stream(parser, text, request, chunk_size)
    assert result.content == "".join(d.content or "" for d in deltas) == "Checking."
    assert len(result.tool_calls) == sum(len(d.tool_calls) for d in deltas) == 2
    assert parser.should_stop


@pytest.mark.parametrize("parser_name", ["rwkv", "rwkv7s"])
@pytest.mark.parametrize("parallel", [True, False])
def test_single_call_stop_at_close(parser_name: str, parallel: bool) -> None:
    tools = [_tool("bash")]
    request = _request(tools, parallel_tool_calls=parallel)
    parser = _parser(tools, parser_name)
    assert parser.supports_early_stop
    _stream(parser, _chatml_tool_call("bash", {}), request, 1)
    assert parser.should_stop is not parallel


@pytest.mark.parametrize("chunk_size", [1, 7, 10_000])
def test_mixed_envelopes_only_scan_for_the_active_close(chunk_size: int) -> None:
    tools = [_tool("bash")]
    request = _request(tools)
    prefix = '例\n```tool_call_example\n{"name":"bash","arguments":{}}\n```\n'
    command = "echo **Tool Call:** ```json"
    flat = '{"name":"bash","arguments":{"command":"ls"}}'
    flat_with_extra = '{"name":"bash","arguments":{"command":"ls"},"function":"x"}'
    wrapped = '{"type":"function","function":' + flat + "}"
    text = (
        prefix
        + _chatml_tool_call("bash", {"command": command})
        + f"\n```tool_call\n{flat_with_extra}\n```"
        + f"\n```tool_call{wrapped}```"
        + f'\n**Tool Call:**\t```json\n{{"function":{flat}}}\n```'
        + f"\n<tool_calls>{wrapped}</tool_calls>"
        + _chatml_tool_call("bash", {"command": "ignored"})
    )
    result = _parser(tools).extract_tool_calls(text, request)
    deltas = _stream(_parser(tools), text, request, chunk_size)
    assert result.content == "".join(delta.content or "" for delta in deltas) == prefix
    streamed = [call for delta in deltas for call in delta.tool_calls]
    assert [call.index for call in streamed] == [0, 1, 2, 3, 4]
    for calls in (result.tool_calls, streamed):
        assert [json.loads(call.function.arguments)["command"] for call in calls] == [
            command,
            "ls",
            "ls",
            "ls",
            "ls",
        ]


@pytest.mark.parametrize(
    ("tool_choice", "name"),
    [
        pytest.param("auto", "get_weather", id="auto"),
        pytest.param("required", "get_weather", id="required"),
        pytest.param(
            {"type": "function", "function": {"name": "get_weather"}},
            "get_weather",
            id="named",
        ),
    ],
)
def test_extracts_authoritative_fenced_json(tool_choice: Any, name: str) -> None:
    tools = [_tool("get_weather")]
    request = _request(tools, tool_choice)
    text = "Checking.\n" + _tool_call(name, {"city": "Paris"})

    result = _parser(tools).extract_tool_calls(text, request)

    assert result.tools_called
    assert result.content == "Checking.\n"
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].function.name == name
    assert json.loads(result.tool_calls[0].function.arguments) == {"city": "Paris"}


@pytest.mark.parametrize(
    "text",
    [
        _tool_call("get_forecast", {"city": "Paris"}),
        '<tool_calls>[{"name":"get_weather","arguments":{}},'
        '{"name":"get_forecast","arguments":{}}]</tool_calls>',
    ],
)
def test_named_choice_rejects_a_different_tool(text: str) -> None:
    tools = [_tool("get_weather"), _tool("get_forecast")]
    request = _request(
        tools,
        {"type": "function", "function": {"name": "get_weather"}},
        parallel_tool_calls=False,
    )

    result = _parser(tools).extract_tool_calls(text, request)

    assert (result.tools_called, result.tool_calls, result.content) == (False, [], text)
    deltas = _stream(_parser(tools), text, request, 1)
    assert "".join(delta.content or "" for delta in deltas) == text
    assert not any(delta.tool_calls for delta in deltas)


@pytest.mark.parametrize(("count", "parallel"), [(1, True), (2, True), (2, False)])
def test_extracts_and_streams_tool_call_arrays(count: int, parallel: bool) -> None:
    tools = [_tool("bash"), _tool("get_weather")]
    request = _request(tools, parallel_tool_calls=parallel)
    items = [
        {
            "id": "call_818f2cb8b03a4d38bccbbc4a",
            "name": "bash",
            "type": "function",
            "function": {"name": "bash", "arguments": '{"command":"ls -la"}'},
        },
        {"name": "get_weather", "arguments": {"city": "Paris"}},
    ]
    text = f"<tool_calls>\n{json.dumps(items[:count], indent=2)}\n</tool_calls>"
    parser = _parser(tools)
    result = parser.extract_tool_calls(text, request)
    deltas = _stream(parser, text, request, 1)
    assert result.content is None
    assert parser.should_stop
    assert len(deltas) == 1 and deltas[0].content is None
    streamed = deltas[0].tool_calls
    expected = [("bash", {"command": "ls -la"}), ("get_weather", {"city": "Paris"})]
    expected = expected[:count] if parallel else expected[:1]
    for calls in (result.tool_calls, streamed):
        assert [
            (call.function.name, json.loads(call.function.arguments)) for call in calls
        ] == expected
    assert [call.index for call in streamed] == list(range(len(expected)))
    assert len({call.id for call in streamed if call.id}) == len(expected)
    assert parser.streamed_args_for_tool == [
        call.function.arguments for call in streamed
    ]

    chatml = _parser(tools, "rwkv7s")
    assert chatml.extract_tool_calls(text, request).content == text


def test_extracts_parallel_calls_and_json_string_arguments() -> None:
    tools = [_tool("get_weather"), _tool("get_forecast")]
    request = _request(tools)
    text = "\n".join(
        [
            _tool_call("get_weather", '{"city": "Paris"}'),
            _tool_call("get_forecast", {"city": "Berlin"}),
        ]
    )

    result = _parser(tools).extract_tool_calls(text, request)

    assert result.tools_called
    assert [call.function.name for call in result.tool_calls] == [
        "get_weather",
        "get_forecast",
    ]
    assert [json.loads(call.function.arguments) for call in result.tool_calls] == [
        {"city": "Paris"},
        {"city": "Berlin"},
    ]


def test_keeps_complete_calls_before_trailing_incomplete_call() -> None:
    tools = [_tool("get_weather")]
    complete = _tool_call("get_weather", {"city": "Paris"})
    trailing = '**Tool Call:**\n```json\n{"name": "get_weather"'

    result = _parser(tools).extract_tool_calls(
        complete + "\n" + trailing,
        _request(tools, "required"),
    )

    assert result.tools_called
    assert result.content is None
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].function.name == "get_weather"
    assert json.loads(result.tool_calls[0].function.arguments) == {"city": "Paris"}


@pytest.mark.parametrize("chunk_size", [1, 5, 17])
def test_streams_content_and_complete_tool_calls(chunk_size: int) -> None:
    tools = [_tool("get_weather")]
    request = _request(tools)
    text = "Checking.\n" + _tool_call("get_weather", {"city": "Paris"})

    deltas = _stream(_parser(tools), text, request, chunk_size)

    content = "".join(delta.content or "" for delta in deltas)
    tool_calls = [call for delta in deltas for call in (delta.tool_calls or [])]
    assert content == "Checking.\n"
    assert len(tool_calls) == 1
    assert tool_calls[0].function is not None
    assert tool_calls[0].function.name == "get_weather"
    assert json.loads(tool_calls[0].function.arguments or "") == {"city": "Paris"}


@pytest.mark.parametrize("chunk_size", [1, 11, 10_000])
def test_streams_each_parallel_call_once(chunk_size: int) -> None:
    tools = [_tool("get_weather")]
    request = _request(tools)
    text = "\n".join(
        [
            _tool_call("get_weather", {"city": "Paris"}),
            _tool_call("get_weather", {"city": "Berlin"}),
        ]
    )
    parser = _parser(tools)

    deltas = _stream(parser, text, request, chunk_size)
    replay = parser.extract_tool_calls_streaming(
        previous_text=text,
        current_text=text,
        delta_text="",
        previous_token_ids=[],
        current_token_ids=[],
        delta_token_ids=[],
        request=request,
    )

    tool_calls = [call for delta in deltas for call in (delta.tool_calls or [])]
    assert [call.index for call in tool_calls] == [0, 1]
    assert [call.function.name for call in tool_calls if call.function] == [
        "get_weather",
        "get_weather",
    ]
    assert [
        json.loads(call.function.arguments or "")
        for call in tool_calls
        if call.function
    ] == [{"city": "Paris"}, {"city": "Berlin"}]
    assert replay is None


def test_stream_payloads_are_parsed_once(monkeypatch: pytest.MonkeyPatch) -> None:
    tools = [_tool("get_weather")]
    request = _request(tools)
    parser_cls = ParserManager.get_parser(
        tool_parser_name="rwkv",
        enable_auto_tools=True,
    )
    assert parser_cls is not None
    parser = parser_cls(FakeTokenizer(), tools=tools)
    fence_count = 64
    text = "\n".join(
        _tool_call("get_weather", {"city": str(index)}) for index in range(fence_count)
    )
    item = '{"name":"get_weather","arguments":{}}'
    text += f"\n<tool_calls>[{item},{item}]</tool_calls>"
    parse_payload = RwkvToolParser._parse_payload
    payload_parse_count = 0

    def counted_parse_payload(self: RwkvToolParser, payload: str, req: Any):
        nonlocal payload_parse_count
        payload_parse_count += 1
        return parse_payload(self, payload, req)

    monkeypatch.setattr(RwkvToolParser, "_parse_payload", counted_parse_payload)

    deltas: list[DeltaMessage] = []
    for index, ch in enumerate(text):
        delta = parser.parse_delta(
            delta_text=ch,
            delta_token_ids=[],
            request=request,
            prompt_token_ids=[] if index == 0 else None,
            finished=index == len(text) - 1,
        )
        if delta is not None:
            deltas.append(delta)

    tool_calls = [call for delta in deltas for call in (delta.tool_calls or [])]
    assert [call.index for call in tool_calls] == list(range(fence_count + 2))
    assert payload_parse_count == fence_count + 1


@pytest.mark.parametrize("suffix", ["", "\n", "\n``"])
def test_stream_ignores_unclosed_fence_after_complete_json_payload(
    suffix: str,
) -> None:
    tools = [_tool("get_weather")]
    request = _request(tools)
    unclosed = (
        "**Tool Call:**\n"
        "```json\n"
        '{"name": "get_weather", "arguments": {"city": "Berlin"}}'
        f"{suffix}"
    )

    single_deltas = _stream(_parser(tools), unclosed, request, 1)
    single_calls = [
        call for delta in single_deltas for call in (delta.tool_calls or [])
    ]
    single_content = "".join(delta.content or "" for delta in single_deltas)
    assert single_calls == []
    assert single_content == unclosed

    after_valid = _tool_call("get_weather", {"city": "Paris"}) + "\n" + unclosed
    mixed_deltas = _stream(_parser(tools), after_valid, request, 1)
    mixed_calls = [call for delta in mixed_deltas for call in (delta.tool_calls or [])]
    mixed_content = "".join(delta.content or "" for delta in mixed_deltas)
    assert len(mixed_calls) == 1
    assert mixed_calls[0].function is not None
    assert json.loads(mixed_calls[0].function.arguments or "") == {"city": "Paris"}
    assert mixed_content == ""


@pytest.mark.parametrize(
    "invalid",
    [
        _tool_call("unknown", {"city": "London"}),
        "<tool_calls>[]</tool_calls>",
        '<tool_calls>[{"name":"get_weather","arguments":{}},'
        '{"name":"unknown","arguments":{}}]</tool_calls>',
    ],
)
def test_stops_after_first_complete_invalid_call(invalid: str) -> None:
    tools = [_tool("get_weather")]
    request = _request(tools)
    parser = _parser(tools)
    text = "\n".join(
        [
            _tool_call("get_weather", {"city": "Paris"}),
            invalid,
            _tool_call("get_weather", {"city": "Berlin"}),
        ]
    )

    result = parser.extract_tool_calls(text, request)
    deltas = _stream(parser, text, request, 7)
    assert result.content is None and not any(delta.content for delta in deltas)
    streamed = [call for delta in deltas for call in delta.tool_calls]
    for calls in (result.tool_calls, streamed):
        assert len(calls) == 1
        assert json.loads(calls[0].function.arguments) == {"city": "Paris"}


def test_honors_parallel_tool_calls_false() -> None:
    tools = [_tool("get_weather")]
    request = _request(tools, parallel_tool_calls=False)
    text = "\n".join(
        [
            _tool_call("get_weather", {"city": "Paris"}),
            _tool_call("get_weather", {"city": "Berlin"}),
        ]
    )

    extracted = _parser(tools).extract_tool_calls(text, request)
    assert len(extracted.tool_calls) == 1
    assert json.loads(extracted.tool_calls[0].function.arguments) == {"city": "Paris"}

    deltas = _stream(_parser(tools), text, request, 5)
    tool_calls = [call for delta in deltas for call in (delta.tool_calls or [])]
    assert len(tool_calls) == 1
    assert tool_calls[0].index == 0
    assert tool_calls[0].function is not None
    assert json.loads(tool_calls[0].function.arguments or "") == {"city": "Paris"}


@pytest.mark.parametrize("parser_name", ["rwkv", "rwkv7s"])
@pytest.mark.parametrize(
    "tool_choice",
    [
        "required",
        {"type": "function", "function": {"name": "get_weather"}},
    ],
)
def test_required_and_named_keep_native_format(
    parser_name: str, tool_choice: Any
) -> None:
    tools = [_tool("get_weather")]
    parser = _parser(tools, parser_name)
    request = _request(tools, tool_choice)

    adjusted = parser.adjust_request(request)

    assert adjusted.structured_outputs is None
    assert not type(parser).supports_required_and_named


@pytest.mark.parametrize(
    "tool_choice", ["required", {"type": "function", "name": "get_weather"}]
)
def test_responses_required_and_named_keep_native_format(tool_choice: Any) -> None:
    tools = [_tool("get_weather")]
    request = ResponsesRequest(
        model="rwkv-test",
        input="hi",
        tool_choice=tool_choice,
        tools=[
            {
                "type": "function",
                "name": "get_weather",
                "parameters": {"type": "object"},
            }
        ],
    )
    assert _parser(tools).adjust_request(request) is request
    assert request.structured_outputs is None


@pytest.mark.parametrize("parser_name", ["rwkv", "rwkv7s"])
def test_required_grammar_preserves_schema_refs_and_literal_names(
    parser_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("irwkv.envs.IRWKV_ENFORCE_STRICT_TOOL_CALLING", True)
    tool = _tool("get.weather+*")
    tool.function.strict = True
    tool.function.parameters = {
        "type": "object",
        "$defs": {"city": {"type": "string"}},
        "properties": {"city": {"$ref": "#/$defs/city"}},
        "required": ["city"],
    }
    tag = _parser([tool], parser_name).get_structural_tag(_request([tool], "required"))

    assert tag is not None
    grammar = Grammar.from_structural_tag(tag)
    flat = {"name": tool.function.name, "arguments": {"city": "Paris"}}
    wrapped = {"id": "call_123", "type": "function", "function": flat}
    envelopes = [("<tool_call>", "</tool_call>")]
    if parser_name == "rwkv":
        envelopes.extend(
            [("**Tool Call:**\t```json\r\n", "```"), ("```tool_call", "```")]
        )
        body = json.dumps(
            [wrapped, {**flat, "arguments": {"city": "Berlin"}}], indent=2
        )
        array = f"<tool_calls>\r\n{body}\n</tool_calls>"
        assert _is_grammar_accept_string(grammar, array)
        assert not _is_grammar_accept_string(grammar, array.replace('"Berlin"', "1"))
    for begin, end in envelopes:
        for payload in (flat, wrapped, {"function": flat}):
            for body in (
                json.dumps(payload, separators=(",", ":")),
                json.dumps(payload),
                json.dumps(payload, indent=2),
            ):
                assert _is_grammar_accept_string(grammar, begin + body + end)
        call = begin + json.dumps(wrapped) + end
        assert not _is_grammar_accept_string(grammar, call.replace('"Paris"', "1"))
        assert not _is_grammar_accept_string(grammar, call.replace("get.", "getX"))
        assert not _is_grammar_accept_string(
            grammar, call.replace('"function"', '"other"', 1)
        )


@pytest.mark.parametrize("turn_stop", ["✿", "\nUser:", "\n### User"])
def test_rwkv_required_grammar_handles_native_turn_stops(turn_stop: str) -> None:
    tools = [_tool("get_weather")]
    tag = get_model_structural_tag(
        model="rwkv",
        tools=tools,
        tool_choice="required",
        reasoning=False,
    )
    assert tag is not None
    grammar = Grammar.from_structural_tag(tag)
    call = (
        '**Tool Call:**\n```json\n{"name": "get_weather", '
        '"arguments": {"city": "Paris"}}\n```'
    )

    assert _is_grammar_accept_string(grammar, call + turn_stop)
    array = (
        '<tool_calls>[{"id":"call_1","type":"function","function":'
        r'{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]</tool_calls>'
    )
    assert _is_grammar_accept_string(grammar, array + turn_stop)
    assert not _is_grammar_accept_string(
        grammar,
        "reasoning" + turn_stop,
        require_termination=False,
    )


@pytest.mark.parametrize("turn_stop", ["✿", "\nUser:", "\n### User"])
def test_rwkv_auto_single_call_grammar_handles_native_turn_stops(
    turn_stop: str,
) -> None:
    tools = [_tool("get_weather")]
    call = (
        '**Tool Call:**\n```json\n{"name": "get_weather", '
        '"arguments": {"city": "Paris"}}\n```'
    )

    tag = get_model_structural_tag(
        model="rwkv",
        tools=tools,
        tool_choice="auto",
        reasoning=False,
        strict_level=ToolStrictLevel.FUNCTION,
    )
    assert tag is not None
    limit_to_single_tool_call(tag)
    grammar = Grammar.from_structural_tag(tag)

    assert _is_grammar_accept_string(grammar, "Plain answer." + turn_stop)
    assert _is_grammar_accept_string(grammar, call)
    assert _is_grammar_accept_string(grammar, call + turn_stop)
    assert not _is_grammar_accept_string(grammar, call + "\n" + call)
    assert not _is_grammar_accept_string(grammar, call + " trailing")

    parser_cls = ParserManager.get_parser(
        tool_parser_name="rwkv",
        enable_auto_tools=True,
    )
    assert parser_cls is not None
    adjusted = parser_cls(FakeTokenizer(), tools=tools).adjust_request(
        _request(tools, "auto", parallel_tool_calls=False)
    )
    assert adjusted.structured_outputs is not None
    assert adjusted.structured_outputs.structural_tag is not None
    request_grammar = Grammar.from_structural_tag(
        adjusted.structured_outputs.structural_tag
    )
    assert _is_grammar_accept_string(request_grammar, call + turn_stop)
    assert not _is_grammar_accept_string(request_grammar, call + "\n" + call)


@pytest.mark.parametrize(
    "payload",
    [
        '{"name":"get_weather","arguments":{"city":"Paris"}}',
        r'{"function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}',
    ],
)
def test_rwkv7s_extracts_a_single_call_without_surrounding_whitespace(
    payload: str,
) -> None:
    tools = [_tool("get_weather")]
    request = _request(tools)
    parser = _parser(tools, "rwkv7s")
    assert isinstance(parser, Rwkv7sToolParser)
    assert parser.structural_tag_model == "rwkv7s"
    text = f"<tool_call>{payload}</tool_call>"

    extracted = parser.extract_tool_calls(text, request)
    assert extracted.content is None
    assert [call.function.name for call in extracted.tool_calls] == ["get_weather"]

    deltas = _stream(parser, text, request, 1)
    assert len(deltas) == 1
    assert deltas[0].content is None
    assert json.loads(deltas[0].tool_calls[0].function.arguments) == {"city": "Paris"}


@pytest.mark.parametrize("parser_name", ["rwkv", "rwkv7s"])
@pytest.mark.parametrize("chunk_size", [1, 7, 10_000])
@pytest.mark.parametrize(
    ("choice", "parallel", "expected_names"),
    [
        ("auto", True, ["get_weather", "get_forecast"]),
        ("auto", False, ["get_weather"]),
        ("none", True, []),
        (
            {"type": "function", "function": {"name": "get_weather"}},
            True,
            ["get_weather"],
        ),
        ({"type": "function", "function": {"name": "get_forecast"}}, True, []),
    ],
)
def test_extracts_and_streams_chatml_calls(
    parser_name: str,
    chunk_size: int,
    choice: Any,
    parallel: bool,
    expected_names: list[str],
) -> None:
    tools = [_tool("get_weather"), _tool("get_forecast")]
    request = _request(tools, choice, parallel)
    prefix = "查詢天氣 ☀️\n\n"
    text = (
        prefix + '<tool_call>{"type":"function","function":{"name":"get_weather",'
        '"arguments":{"city":"臺北"}}}</tool_call>\n'
        + _chatml_tool_call("get_forecast", '{"city": "東京"}')
        + "\nQuestion: <tool_result>...<|im_end|>"
    )
    expected_content = prefix if expected_names else text
    expected_arguments = [{"city": "臺北"}, {"city": "東京"}][: len(expected_names)]

    parser = _parser(tools, parser_name)
    extracted = parser.extract_tool_calls(text, request)
    assert extracted.tools_called == bool(expected_names)
    assert extracted.content == expected_content
    assert [call.function.name for call in extracted.tool_calls] == expected_names
    assert [
        json.loads(call.function.arguments) for call in extracted.tool_calls
    ] == expected_arguments

    deltas = _stream(parser, text, request, chunk_size)
    calls = [call for delta in deltas for call in delta.tool_calls]
    assert "".join(delta.content or "" for delta in deltas) == expected_content
    assert [call.index for call in calls] == list(range(len(expected_names)))
    assert [call.function.name for call in calls] == expected_names
    assert [json.loads(call.function.arguments) for call in calls] == expected_arguments
    assert isinstance(parser, RwkvToolParser)
    assert parser.finish_streaming() is None


@pytest.mark.parametrize(
    "invalid",
    [
        f"<tool_call>{payload}</tool_call>\n" + _chatml_tool_call("get_weather", {})
        for payload in (
            "invalid JSON",
            '{"name":"unknown","arguments":{}}',
            '{"type":"other","function":{"name":"get_weather","arguments":{}}}',
            '{"function":{"name":"get_weather"}}',
        )
    ]
    + ["<tool_cal", _chatml_tool_call("get_weather", {})[:-3]],
)
@pytest.mark.parametrize("valid_first", [False, True])
@pytest.mark.parametrize("parser_name", ["rwkv", "rwkv7s"])
def test_preserves_incomplete_text_and_short_circuits(
    parser_name: str, invalid: str, valid_first: bool
) -> None:
    tools = [_tool("get_weather")]
    request = _request(tools)
    valid = _chatml_tool_call("get_weather", {})
    prefix = "Checking.\n\n"
    text = prefix + (valid + "\n" if valid_first else "") + invalid
    expected_content = prefix if valid_first else text

    parser = _parser(tools, parser_name)
    extracted = parser.extract_tool_calls(text, request)
    assert extracted.content == expected_content
    assert len(extracted.tool_calls) == int(valid_first)

    deltas = _stream(parser, text, request, 1)
    assert "".join(delta.content or "" for delta in deltas) == expected_content
    assert sum(len(delta.tool_calls) for delta in deltas) == int(valid_first)


@pytest.mark.parametrize("parser_name", ["rwkv", "rwkv7s"])
@pytest.mark.parametrize(
    ("choice", "parallel", "allow_text", "allow_second"),
    [
        ("auto", True, True, True),
        ("auto", False, True, False),
        ("required", True, False, True),
        ("required", False, False, False),
        ({"type": "function", "function": {"name": "get_weather"}}, True, False, False),
    ],
)
def test_tool_choice_grammar(
    parser_name: str, choice: Any, parallel: bool, allow_text: bool, allow_second: bool
) -> None:
    tools = [_tool("get_weather"), _tool("get_forecast")]
    parser_cls = ParserManager.get_parser(
        tool_parser_name=parser_name,
        enable_auto_tools=True,
        tool_strict_level="parameter",
    )
    assert parser_cls is not None
    request = parser_cls(FakeTokenizer(), tools=tools).adjust_request(
        _request(tools, choice, parallel)
    )
    assert request.structured_outputs is not None
    tag = request.structured_outputs.structural_tag
    assert tag is not None
    grammar = Grammar.from_structural_tag(tag)
    call = _chatml_tool_call("get_weather", {"city": "Paris"})
    other = _chatml_tool_call("get_forecast", {"city": "Berlin"})
    stop = "<|im_end|>" if parser_name == "rwkv7s" else "✿"

    assert _is_grammar_accept_string(grammar, "Checking.\n\n" + call)
    assert _is_grammar_accept_string(grammar, call + stop)
    assert _is_grammar_accept_string(grammar, call + "\n" + call + stop) == allow_second
    assert _is_grammar_accept_string(grammar, "Plain answer.") == allow_text
    assert not _is_grammar_accept_string(grammar, call[:-1])
    assert not _is_grammar_accept_string(grammar, _chatml_tool_call("unknown", {}))
    assert not _is_grammar_accept_string(grammar, _chatml_tool_call("get_weather", {}))
    assert _is_grammar_accept_string(grammar, other + stop) == isinstance(choice, str)
    if parser_name == "rwkv":
        flat = '{"name":"get_weather","arguments":{"city":"Paris"}}'
        wrapped = f'{{"id":"call_1","function":{flat}}}'
        one = f"<tool_calls>[{wrapped}]</tool_calls>"
        two = f"<tool_calls>[{wrapped},{flat}]</tool_calls>"
        assert _is_grammar_accept_string(grammar, f"<tool_calls>{flat}</tool_calls>")
        assert _is_grammar_accept_string(grammar, one + stop)
        assert _is_grammar_accept_string(grammar, two + stop) == allow_second
        assert not _is_grammar_accept_string(grammar, "<tool_calls>[]</tool_calls>")
        assert not _is_grammar_accept_string(
            grammar, f"<tool_calls>[{wrapped},null]</tool_calls>"
        )
        fenced = (
            '```tool_call\n{"type":"function","function":'
            '{"name":"get_weather","arguments":{"city":"Paris"}}}\n```'
        )
        assert _is_grammar_accept_string(grammar, fenced + stop)
        assert _is_grammar_accept_string(grammar, call + "\n" + fenced) == allow_second
        assert not _is_grammar_accept_string(
            grammar, fenced.replace("get_weather", "unknown")
        )
    if choice == "required":
        assert not _is_grammar_accept_string(
            grammar, "Checking." + stop, require_termination=False
        )
