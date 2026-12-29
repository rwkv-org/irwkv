# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import regex as re
from openai.types.responses import ToolChoiceFunction

from irwkv.entrypoints.chat_utils import make_tool_call_id
from irwkv.entrypoints.generate.base.protocol import (
    DeltaFunctionCall,
    DeltaMessage,
    DeltaToolCall,
    ExtractedToolCallInformation,
    FunctionCall,
    ToolCall,
)
from irwkv.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionNamedToolChoiceParam,
    ChatCompletionRequest,
)
from irwkv.tokenizers import TokenizerLike
from irwkv.tool_parsers.abstract_tool_parser import Tool, ToolParser
from irwkv.tool_parsers.structural_tag_registry import (
    RWKV7S_TOOL_ENVELOPES,
    RWKV_TOOL_CALL_FENCE,
    RWKV_TOOL_CALLS_TAG,
    RWKV_TOOL_ENVELOPES,
)
from irwkv.tool_parsers.utils import partial_tag_overlap


def _marker_pattern(markers: Iterable[str]) -> re.Pattern[str]:
    return re.compile(
        "|".join(
            re.escape(marker)
            + (r"(?=[ \t\r\n{\[]|\Z)" if marker == RWKV_TOOL_CALL_FENCE else "")
            for marker in markers
        )
    )


@dataclass(frozen=True)
class _ToolCallMatch:
    start: int
    payload: dict[str, Any]


class RwkvToolParser(ToolParser):
    structural_tag_model = "rwkv"
    supports_required_and_named = False
    engine_based_streaming = True
    supports_early_stop = True
    _envelopes = RWKV_TOOL_ENVELOPES
    _marker = _marker_pattern(_envelopes)

    def __init__(
        self,
        tokenizer: TokenizerLike,
        tools: list[Tool] | None = None,
    ) -> None:
        super().__init__(tokenizer, tools)
        self._allowed_tool_names = frozenset(
            name
            for tool in self.tools
            if isinstance(
                name := getattr(getattr(tool, "function", tool), "name", None), str
            )
        )
        self._buffer = ""
        self._tool_prefix = ""
        self._tool_call_end: str | None = None
        self._payload_parts: list[str] = []
        self._tool_parsing_blocked = False
        self._should_stop = False
        self._finished = False

    @property
    def should_stop(self) -> bool:
        return self._should_stop

    @staticmethod
    def _named_tool(request: ChatCompletionRequest) -> str | None:
        tool_choice = request.tool_choice
        if isinstance(tool_choice, ChatCompletionNamedToolChoiceParam):
            return tool_choice.function.name
        if isinstance(tool_choice, ToolChoiceFunction):
            return tool_choice.name
        return None

    def _parse_payload(
        self,
        payload: str,
        request: ChatCompletionRequest,
    ) -> list[dict[str, Any]] | None:
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError:
            return None

        items = parsed if isinstance(parsed, list) else [parsed]
        named_tool = self._named_tool(request)
        calls = []
        for item in items:
            call = self._parse_call(item, named_tool)
            if call is None:
                return None
            calls.append(call)
        return calls or None

    def _parse_call(self, parsed: Any, named_tool: str | None) -> dict[str, Any] | None:
        if not isinstance(parsed, dict):
            return None
        function = parsed.get("function")
        if (
            "arguments" not in parsed
            and "input" not in parsed
            and isinstance(function, dict)
        ):
            if parsed.get("type", "function") != "function":
                return None
            if "name" in parsed and parsed["name"] != function.get("name"):
                return None
            parsed = function
        if not isinstance(parsed.get("name"), str):
            return None

        arguments = parsed.get("arguments", parsed.get("input"))
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                return None
        if not isinstance(arguments, dict):
            return None

        name = parsed["name"]
        if self._allowed_tool_names and name not in self._allowed_tool_names:
            return None
        if named_tool is not None and name != named_tool:
            return None
        return {"name": name, "arguments": arguments}

    def _tool_call_matches(
        self,
        text: str,
        request: ChatCompletionRequest,
    ) -> list[_ToolCallMatch]:
        matches: list[_ToolCallMatch] = []
        marker = self._marker.search(text)
        while marker is not None:
            fence, close = self._envelopes[marker.group()]
            payload_start = marker.end()
            if fence:
                fence_start = text.find(fence, payload_start)
                if fence_start == -1 or text[payload_start:fence_start].strip():
                    return matches
                payload_start = fence_start + len(fence)
            call_end = text.find(close, payload_start)
            if call_end == -1:
                return matches
            calls = self._parse_payload(
                text[payload_start:call_end].strip(),
                request,
            )
            if calls is None:
                return matches
            for payload in calls:
                matches.append(_ToolCallMatch(marker.start(), payload))
                if request.parallel_tool_calls is False:
                    return matches
            if marker.group() == RWKV_TOOL_CALLS_TAG:
                break
            cursor = call_end + len(close)
            while cursor < len(text) and text[cursor].isspace():
                cursor += 1
            marker = self._marker.match(text, cursor)
        return matches

    def extract_tool_calls(
        self,
        model_output: str,
        request: ChatCompletionRequest,
    ) -> ExtractedToolCallInformation:
        if request.tool_choice == "none":
            return ExtractedToolCallInformation(
                tools_called=False,
                tool_calls=[],
                content=model_output or None,
            )
        matches = self._tool_call_matches(model_output, request)
        if not matches:
            return ExtractedToolCallInformation(
                tools_called=False,
                tool_calls=[],
                content=model_output,
            )

        tool_calls = [
            ToolCall(
                type="function",
                function=FunctionCall(
                    name=match.payload["name"],
                    arguments=json.dumps(
                        match.payload["arguments"],
                        ensure_ascii=False,
                    ),
                ),
            )
            for match in matches
        ]
        content = model_output[: matches[0].start]
        return ExtractedToolCallInformation(
            tools_called=True,
            tool_calls=tool_calls,
            content=content or None,
        )

    def _block_further_tool_calls(self, content_parts: list[str]) -> None:
        self._tool_parsing_blocked = True
        self._should_stop = bool(self.prev_tool_call_arr)
        if content := self._flush_pending_tool_text():
            content_parts.append(content)

    def _flush_pending_tool_text(self) -> str:
        content = ""
        if not self.prev_tool_call_arr:
            content = "".join((self._tool_prefix, *self._payload_parts, self._buffer))
        self._tool_prefix = ""
        self._tool_call_end = None
        self._payload_parts.clear()
        self._buffer = ""
        return content

    def extract_tool_calls_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
        request: ChatCompletionRequest,
    ) -> DeltaMessage | None:
        del previous_text, current_text, previous_token_ids, current_token_ids
        del delta_token_ids

        if request.tool_choice == "none":
            return DeltaMessage(content=delta_text) if delta_text else None
        if not delta_text:
            return None
        if self._tool_parsing_blocked:
            if not self.prev_tool_call_arr:
                return DeltaMessage(content=delta_text)
            return None

        self._buffer += delta_text
        content_parts: list[str] = []
        tool_deltas: list[DeltaToolCall] = []

        while self._buffer:
            if self._tool_call_end is None:
                if self.prev_tool_call_arr:
                    self._buffer = self._buffer.lstrip()
                    if not self._buffer:
                        break
                    match = self._marker.match(self._buffer)
                    if match is None:
                        if not any(m.startswith(self._buffer) for m in self._envelopes):
                            self._block_further_tool_calls(content_parts)
                        break
                else:
                    match = self._marker.search(self._buffer)
                    if match is None:
                        overlap = max(
                            partial_tag_overlap(self._buffer, marker)
                            for marker in self._envelopes
                        )
                        end = len(self._buffer) - overlap
                    else:
                        end = match.start()
                    if end:
                        content_parts.append(self._buffer[:end])
                        self._buffer = self._buffer[end:]
                    if match is None:
                        break

                marker = match.group()
                if self._buffer == RWKV_TOOL_CALL_FENCE:
                    # The next character could extend the fence's language name.
                    break
                payload_start = len(marker)
                fence, close = self._envelopes[marker]
                if fence:
                    stripped = self._buffer[payload_start:].lstrip()
                    if not stripped:
                        break
                    if not stripped.startswith(fence):
                        if fence.startswith(stripped):
                            break
                        self._block_further_tool_calls(content_parts)
                        break
                    payload_start = len(self._buffer) - len(stripped) + len(fence)

                self._tool_call_end = close
                self._tool_prefix = self._buffer[:payload_start]
                self._buffer = self._buffer[payload_start:]

            call_end = self._buffer.find(self._tool_call_end)
            if call_end == -1:
                payload_end = len(self._buffer) - partial_tag_overlap(
                    self._buffer, self._tool_call_end
                )
                if payload_end:
                    self._payload_parts.append(self._buffer[:payload_end])
                    self._buffer = self._buffer[payload_end:]
                break

            calls = self._parse_payload(
                "".join((*self._payload_parts, self._buffer[:call_end])).strip(),
                request,
            )
            if calls is None:
                self._block_further_tool_calls(content_parts)
                break

            single = request.parallel_tool_calls is False
            if single:
                calls = calls[:1]
            for payload in calls:
                index = len(self.prev_tool_call_arr)
                arguments = json.dumps(payload["arguments"], ensure_ascii=False)
                self.prev_tool_call_arr.append(
                    {"name": payload["name"], "arguments": arguments}
                )
                self.streamed_args_for_tool.append(arguments)
                tool_deltas.append(
                    DeltaToolCall(
                        index=index,
                        type="function",
                        id=make_tool_call_id(),
                        function=DeltaFunctionCall(
                            name=payload["name"],
                            arguments=arguments,
                        ),
                    )
                )
            if single or self._tool_prefix == RWKV_TOOL_CALLS_TAG:
                self._block_further_tool_calls(content_parts)
                break
            self._tool_prefix = ""
            self._payload_parts.clear()
            self._buffer = self._buffer[call_end + len(self._tool_call_end) :]
            self._tool_call_end = None

        content = "".join(content_parts) or None
        if content or tool_deltas:
            return DeltaMessage(content=content, tool_calls=tool_deltas)
        return None

    def finish_streaming(self) -> DeltaMessage | None:
        if self._finished:
            return None
        self._finished = True
        if content := self._flush_pending_tool_text():
            return DeltaMessage(content=content)
        return None


class Rwkv7sToolParser(RwkvToolParser):
    structural_tag_model = "rwkv7s"
    _envelopes = RWKV7S_TOOL_ENVELOPES
    _marker = _marker_pattern(_envelopes)
