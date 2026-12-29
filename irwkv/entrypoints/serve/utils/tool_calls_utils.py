# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TypeVar

from openai.types.responses import ToolChoiceFunction

from irwkv.entrypoints.generate.base.protocol import DeltaMessage, FunctionCall
from irwkv.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionNamedToolChoiceParam,
    ChatCompletionRequest,
    ChatCompletionResponseChoice,
    ChatCompletionResponseStreamChoice,
)
from irwkv.entrypoints.openai.responses.protocol import ResponsesRequest
from irwkv.outputs import CompletionOutput
from irwkv.parser import Parser
from irwkv.utils.collection_utils import as_list

# Used internally
_ToolCallsContainerT = TypeVar(
    "_ToolCallsContainerT",
    ChatCompletionResponseChoice,
    ChatCompletionResponseStreamChoice,
    DeltaMessage,
    list[FunctionCall],
)


def should_use_parser_early_stop(
    request: ChatCompletionRequest | ResponsesRequest,
    parser: Parser | None,
    enable_auto_tools: bool,
) -> bool:
    choice = request.tool_choice
    return (
        bool(request.tools)
        and choice != "none"
        and (
            (enable_auto_tools and choice in ("auto", None))
            or choice == "required"
            or isinstance(
                choice, (ChatCompletionNamedToolChoiceParam, ToolChoiceFunction)
            )
        )
        and parser is not None
        and parser.supports_early_stop is True
    )


def parse_output_delta(
    parser: Parser,
    request: ChatCompletionRequest | ResponsesRequest,
    output: CompletionOutput,
    prompt_token_ids: list[int] | None,
    *,
    early_stop: bool,
) -> DeltaMessage | None:
    """Parse one engine update and mark a parser-completed choice as stopped."""
    delta = parser.parse_delta(
        delta_text=output.text,
        delta_token_ids=as_list(output.token_ids),
        request=request,
        prompt_token_ids=prompt_token_ids,
        finished=output.finished(),
    )
    if early_stop and not output.finished() and parser.should_stop:
        output.finish_reason = "stop"
    return delta


def maybe_filter_parallel_tool_calls(
    item: _ToolCallsContainerT,
    request: ChatCompletionRequest | ResponsesRequest,
) -> _ToolCallsContainerT:
    """Filter to first tool call only when parallel_tool_calls is explicitly False."""
    if request.parallel_tool_calls is not False:
        return item

    if isinstance(item, list):
        return item[:1]
    if isinstance(item, ChatCompletionResponseChoice):
        if item.message.tool_calls:
            item.message.tool_calls = item.message.tool_calls[:1]
        return item

    delta = item.delta if isinstance(item, ChatCompletionResponseStreamChoice) else item
    if delta.tool_calls:
        delta.tool_calls = [
            tool_call for tool_call in delta.tool_calls if tool_call.index == 0
        ]
    return item
