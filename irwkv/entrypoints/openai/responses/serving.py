# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import time
from collections import deque
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Mapping, Sequence
from contextlib import AsyncExitStack, aclosing
from http import HTTPStatus
from typing import Any, Final

from fastapi import Request
from openai.types.responses import (
    ResponseErrorEvent,
    ResponseOutputItem,
    ResponseOutputMessage,
    ResponseOutputText,
    ResponseStatus,
)
from openai.types.responses.response_output_text import Logprob, LogprobTopLogprob

from irwkv import envs
from irwkv.config.utils import replace
from irwkv.engine.protocol import EngineClient
from irwkv.entrypoints.chat_utils import (
    ChatTemplateContentFormatOption,
)
from irwkv.entrypoints.generate.base.protocol import (
    DeltaMessage,
    RequestResponseMetadata,
)
from irwkv.entrypoints.generate.base.serving import (
    GenerateBaseServing,
    build_per_request_timing_metrics,
)
from irwkv.entrypoints.mcp.tool_server import ToolServer
from irwkv.entrypoints.openai.models.serving import OpenAIServingModels
from irwkv.entrypoints.openai.responses.context import (
    ConversationContext,
    ParsableContext,
    SimpleContext,
)
from irwkv.entrypoints.openai.responses.protocol import (
    InputTokensDetails,
    OutputTokensDetails,
    ResponseCompletedEvent,
    ResponseCreatedEvent,
    ResponseInProgressEvent,
    ResponseInputOutputItem,
    ResponseInputOutputMessage,
    ResponsesRequest,
    ResponsesResponse,
    ResponseUsage,
    StreamingResponsesResponse,
)
from irwkv.entrypoints.openai.responses.streaming_events import (
    SimpleStreamingEventProcessor,
    _StateType,
    split_delta,
)
from irwkv.entrypoints.openai.responses.utils import (
    build_response_output_items,
    extract_tool_types,
)
from irwkv.entrypoints.serve.engine.protocol import ErrorResponse
from irwkv.entrypoints.serve.utils.api_utils import get_max_tokens
from irwkv.entrypoints.serve.utils.request_logger import RequestLogger
from irwkv.entrypoints.serve.utils.tool_calls_utils import (
    maybe_filter_parallel_tool_calls,
    parse_output_delta,
    should_use_parser_early_stop,
)
from irwkv.exceptions import GenerationError, IRWKVValidationError
from irwkv.inputs import EngineInput
from irwkv.logger import init_logger
from irwkv.logprobs import Logprob as SampleLogprob
from irwkv.logprobs import SampleLogprobs
from irwkv.lora.request import LoRARequest
from irwkv.outputs import CompletionOutput
from irwkv.parser import Parser, ParserManager
from irwkv.renderers.online_renderer import (
    OnlineRenderer,
    ResponsesPreviousMessages,
    ResponsesRenderResult,
)
from irwkv.sampling_params import (
    RequestOutputKind,
    SamplingParams,
    StructuredOutputsParams,
)
from irwkv.tokenizers import TokenizerLike
from irwkv.utils import random_uuid

logger = init_logger(__name__)


class OpenAIServingResponses(GenerateBaseServing):
    def __init__(
        self,
        engine_client: EngineClient,
        models: OpenAIServingModels,
        online_renderer: OnlineRenderer,
        *,
        request_logger: RequestLogger | None,
        chat_template: str | None,
        chat_template_content_format: ChatTemplateContentFormatOption,
        return_tokens_as_token_ids: bool = False,
        reasoning_parser: str = "",
        enable_auto_tools: bool = False,
        tool_parser: str | None = None,
        tool_strict_level: str = "auto",
        tool_server: ToolServer | None = None,
        enable_prompt_tokens_details: bool = False,
        enable_force_include_usage: bool = False,
        enable_per_request_metrics: bool = False,
        enable_log_outputs: bool = False,
        default_chat_template_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            engine_client=engine_client,
            models=models,
            request_logger=request_logger,
            return_tokens_as_token_ids=return_tokens_as_token_ids,
        )

        self.online_renderer = online_renderer
        self.chat_template = chat_template
        self.chat_template_content_format: Final = chat_template_content_format
        self.chat_template_kwargs = default_chat_template_kwargs or {}
        self.enable_log_outputs = enable_log_outputs

        # Set up the unified parser - either a unified parser or fall back to
        # separate parsers accessed through the parser interface
        self.parser = ParserManager.get_parser(
            tool_parser_name=tool_parser,
            reasoning_parser_name=reasoning_parser,
            enable_auto_tools=enable_auto_tools,
            tool_strict_level=tool_strict_level,
            model_name=self.model_config.model,
            tokenizer=self.renderer.tokenizer,
        )
        self.enable_prompt_tokens_details = enable_prompt_tokens_details
        self.enable_force_include_usage = enable_force_include_usage
        self.enable_per_request_metrics = enable_per_request_metrics

        mc = self.model_config
        self.override_max_tokens = (
            self.default_sampling_params.get("max_tokens")
            if mc.generation_config not in ("auto", "irwkv")
            else getattr(mc, "override_generation_config", {}).get("max_new_tokens")
        )

        # If False (default), the "store" option is (silently) ignored and the
        # response is not stored. If True, the response is stored in memory.
        # NOTE(woosuk): This may not be intuitive for users, as the default
        # behavior in OpenAI's Responses API is to store the response, but
        # irwkv's default behavior is not.
        self.enable_store = envs.IRWKV_ENABLE_RESPONSES_API_STORE
        if self.enable_store:
            logger.warning_once(
                "`IRWKV_ENABLE_RESPONSES_API_STORE` is enabled. This may "
                "cause a memory leak since we never remove responses from "
                "the store."
            )

        self.enable_auto_tools = enable_auto_tools
        # HACK(woosuk): This is a hack. We should use a better store.
        # FIXME: If enable_store=True, this may cause a memory leak since we
        # never remove responses from the store.
        self.response_store: dict[str, ResponsesResponse] = {}
        self.response_store_lock = asyncio.Lock()

        # HACK(woosuk): This is a hack. We should use a better store.
        # FIXME: If enable_store=True, this may cause a memory leak since we
        # never remove messages from the store.
        self.msg_store: dict[str, ResponsesPreviousMessages] = {}

        # HACK(wuhang): This is a hack. We should use a better store.
        # FIXME: If enable_store=True, this may cause a memory leak since we
        # never remove events from the store.
        self.event_store: dict[
            str, tuple[deque[StreamingResponsesResponse], asyncio.Event, asyncio.Event]
        ] = {}

        self.background_tasks: dict[str, asyncio.Task] = {}

        self.tool_server = tool_server

    def _effective_chat_template_kwargs(
        self, request: ResponsesRequest
    ) -> dict[str, Any]:
        return (
            request.build_chat_params(
                self.chat_template,
                self.chat_template_content_format,
            )
            .with_defaults(self.chat_template_kwargs)
            .chat_template_kwargs
        )

    def _make_response_parser(
        self,
        request: ResponsesRequest,
        tokenizer: TokenizerLike,
        chat_template_kwargs: dict[str, Any],
    ) -> Parser | None:
        if self.parser is None:
            return None
        return self.parser(
            tokenizer,
            request.tools,
            chat_template_kwargs=chat_template_kwargs,
            model_config=self.model_config,
        )

    def _validate_generator_input(
        self,
        engine_input: EngineInput,
    ) -> ErrorResponse | None:
        """Add validations to the input to the generator here."""
        prompt_len = self._extract_prompt_len(engine_input)
        max_model_len = self.model_config.max_model_len

        if prompt_len >= max_model_len:
            error_message = (
                f"The engine prompt length {prompt_len} "
                f"exceeds the max_model_len {max_model_len}. "
                "Please reduce prompt."
            )
            return self.create_error_response(
                err_type="invalid_request_error",
                message=error_message,
                status_code=HTTPStatus.BAD_REQUEST,
                param="input",
            )

        return None

    def _validate_create_responses_input(
        self, request: ResponsesRequest
    ) -> ErrorResponse | None:
        if request.store and not self.enable_store and request.background:
            return self.create_error_response(
                err_type="invalid_request_error",
                message=(
                    "This irwkv engine does not support `store=True` and "
                    "therefore does not support the background mode. To "
                    "enable these features, set the environment variable "
                    "`IRWKV_ENABLE_RESPONSES_API_STORE=1` when launching "
                    "the irwkv server."
                ),
                status_code=HTTPStatus.BAD_REQUEST,
                param="background",
            )
        return None

    async def _render_resolved_response_inputs(
        self,
        request: ResponsesRequest,
        prev_response: ResponsesResponse | None,
        *,
        skip_mm_cache: bool = False,
    ) -> ResponsesRenderResult | ErrorResponse:
        previous_messages: ResponsesPreviousMessages | None = None
        previous_response_outputs: list[ResponseOutputItem] | None = None
        if prev_response is not None:
            stored_messages = self.msg_store.get(prev_response.id)
            if stored_messages is not None:
                previous_messages = stored_messages.copy()
            previous_response_outputs = list(prev_response.output)

        return await self.online_renderer.render_responses(
            request,
            previous_messages=previous_messages,
            previous_response_outputs=previous_response_outputs,
            tool_server=self.tool_server,
            skip_mm_cache=skip_mm_cache,
        )

    async def create_responses(
        self,
        request: ResponsesRequest,
        raw_request: Request | None = None,
    ) -> (
        AsyncGenerator[StreamingResponsesResponse, None]
        | ResponsesResponse
        | ErrorResponse
    ):
        return await self._with_kv_transfer_rejection_cleanup(
            self._create_responses(request, raw_request), request, raw_request
        )

    async def _create_responses(
        self, request: ResponsesRequest, raw_request: Request | None = None
    ) -> (
        AsyncGenerator[StreamingResponsesResponse, None]
        | ResponsesResponse
        | ErrorResponse
    ):
        error_check_ret = await self._check_model(request)
        if error_check_ret is not None:
            logger.error("Error with model %s", error_check_ret)
            return error_check_ret
        maybe_validation_error = self._validate_create_responses_input(request)
        if maybe_validation_error is not None:
            return maybe_validation_error

        maybe_template_error = self.online_renderer.validate_chat_template(
            request_chat_template=None,
            chat_template_kwargs=request.chat_template_kwargs,
            trust_request_chat_template=(
                self.online_renderer.trust_request_chat_template
            ),
        )
        if maybe_template_error is not None:
            return maybe_template_error

        self._preflight()

        if request.store and not self.enable_store:
            # Disable the store option.
            # NOTE(woosuk): Although returning an error is possible, we opted
            # to implicitly disable store and process the request anyway, as
            # we assume most users do not intend to actually store the response
            # (i.e., their request's `store=True` just because it's the default
            # value).
            request.store = False

        # Handle the previous response ID.
        prev_response_id = request.previous_response_id
        if prev_response_id is not None:
            async with self.response_store_lock:
                prev_response = self.response_store.get(prev_response_id)
            if prev_response is None:
                return self._make_not_found_error(prev_response_id)
        else:
            prev_response = None

        render_result = await self._render_resolved_response_inputs(
            request,
            prev_response,
        )
        if isinstance(render_result, ErrorResponse):
            return render_result
        messages = render_result.messages
        engine_input = render_result.engine_input

        request_metadata = RequestResponseMetadata(request_id=request.request_id)
        if raw_request:
            raw_request.state.request_metadata = request_metadata

        # Schedule the request and get the result generator.
        max_model_len = self.model_config.max_model_len

        # Only include builtin tools that the request actually asked for.
        # Without this filter, tools registered on the server (e.g. via
        # --tool-server demo) would be available for execution even when
        # the request didn't enable them.
        requested_tool_types = extract_tool_types(request.tools)
        available_tools = (
            [
                tool
                for tool, tool_type in (
                    ("browser", "web_search_preview"),
                    ("python", "code_interpreter"),
                    ("container", "container"),
                )
                if self.tool_server.has_tool(tool) and tool_type in requested_tool_types
            ]
            if self.tool_server is not None
            else []
        )
        tokenizer = self.renderer.get_tokenizer()
        chat_template_kwargs = self._effective_chat_template_kwargs(request)
        request_sampling_defaults = self._sampling_defaults_for_request(
            request, chat_template_kwargs
        )

        maybe_error = self._validate_generator_input(engine_input)
        if maybe_error is not None:
            return maybe_error

        default_max_tokens = get_max_tokens(
            max_model_len,
            request.max_output_tokens,
            self._extract_prompt_len(engine_input),
            request_sampling_defaults,
            self.override_max_tokens,
            truncate_prompt_tokens=(-1 if request.truncation != "disabled" else None),
        )

        sampling_params = request.to_sampling_params(
            default_max_tokens, request_sampling_defaults
        )

        trace_headers = (
            None
            if raw_request is None
            else await self._get_trace_headers(raw_request.headers)
        )
        session_id = self._get_session_id(request, raw_request)

        response_parser = self._make_response_parser(
            request, tokenizer, chat_template_kwargs
        )
        if response_parser is not None:
            prompt_token_ids = self._extract_prompt_components(engine_input).token_ids
            if prompt_token_ids is not None:
                response_parser.set_prompt_token_ids(prompt_token_ids)

        context: ConversationContext
        if envs.IRWKV_USE_EXPERIMENTAL_PARSER_CONTEXT:
            # This is a feature in development for parsing
            # tokens during generation instead of at the end
            context = ParsableContext(
                response_messages=messages,
                tokenizer=tokenizer,
                parser_cls=self.parser,
                request=request,
                response_parser=response_parser,
                available_tools=available_tools,
                chat_template=self.chat_template,
                chat_template_content_format=self.chat_template_content_format,
                enable_auto_tools=self.enable_auto_tools,
            )
        else:
            context = SimpleContext(
                response_parser=response_parser,
            )
            if not request.stream and should_use_parser_early_stop(
                request, response_parser, self.enable_auto_tools
            ):
                sampling_params.output_kind = RequestOutputKind.DELTA

        reasoning_parser_kwargs = None
        if (
            context.response_parser is not None
            and context.response_parser.reasoning_parser is not None
        ):
            reasoning_parser_kwargs = {
                "chat_template_kwargs": chat_template_kwargs,
            }
            if (
                isinstance(
                    struct_out := sampling_params.structured_outputs,
                    StructuredOutputsParams,
                )
                and struct_out.all_non_structural_tag_constraints_none()
            ):
                sampling_params.structured_outputs = replace(
                    struct_out,
                    structural_tag=(
                        context.response_parser.reasoning_parser.prepare_structured_tag(
                            struct_out.structural_tag, self.tool_server
                        )
                    ),
                )
        adapter = self._maybe_get_adapters(request.model)
        if isinstance(adapter, ErrorResponse):
            return adapter
        lora_request = adapter
        result_generator = self._generate_with_builtin_tools(
            request_id=request.request_id,
            engine_input=engine_input,
            sampling_params=sampling_params,
            context=context,
            priority=self._get_priority(request, raw_request),
            trace_headers=trace_headers,
            session_id=session_id,
            reasoning_parser_kwargs=reasoning_parser_kwargs,
            lora_request=lora_request,
        )
        model_name = self.models.model_name(lora_request)

        # Store the input messages.
        if request.store:
            self.msg_store[request.request_id] = messages

        if request.background:
            created_time = int(time.time())
            response = ResponsesResponse.from_request(
                request,
                sampling_params,
                model_name=model_name,
                created_time=created_time,
                output=[],
                status="queued",
                usage=None,
            )
            async with self.response_store_lock:
                result_generator = await self._with_lora(lora_request, result_generator)
                self.response_store[response.id] = response

            # Run the request in the background.
            if request.stream:
                task = asyncio.create_task(
                    self._run_background_request_stream(
                        request,
                        sampling_params,
                        result_generator,
                        context,
                        model_name,
                        tokenizer,
                        request_metadata,
                        created_time,
                    ),
                    name=f"create_{request.request_id}",
                )
            else:
                task = asyncio.create_task(
                    self._run_background_request(
                        request,
                        sampling_params,
                        result_generator,
                        context,
                        model_name,
                        tokenizer,
                        request_metadata,
                        created_time,
                    ),
                    name=f"create_{response.id}",
                )

            # For cleanup.
            response_id = response.id
            self.background_tasks[response_id] = task
            task.add_done_callback(
                lambda _: self.background_tasks.pop(response_id, None)
            )

            if request.stream:
                return self.responses_background_stream_generator(request.request_id)
            return response

        if request.stream:
            return await self._with_lora(
                lora_request,
                self.responses_stream_generator(
                    request,
                    sampling_params,
                    result_generator,
                    context,
                    model_name,
                    tokenizer,
                    request_metadata,
                ),
            )

        async with aclosing(
            await self._with_lora(lora_request, result_generator)
        ) as result_generator:
            return await self.responses_full_generator(
                request,
                sampling_params,
                result_generator,
                context,
                model_name,
                tokenizer,
                request_metadata,
            )

    async def _render_next_turn(
        self,
        request: ResponsesRequest,
        messages: list[ResponseInputOutputItem],
    ) -> list[EngineInput]:
        render_request = request.model_copy(
            update={
                "input": list(messages),
                "instructions": None,
                "previous_response_id": None,
            }
        )
        render_result = await self.online_renderer.render_responses(
            render_request,
            previous_messages=None,
            previous_response_outputs=None,
            tool_server=self.tool_server,
        )
        if isinstance(render_result, ErrorResponse):
            raise IRWKVValidationError(render_result.error.message)
        return [render_result.engine_input]

    async def _generate_with_builtin_tools(
        self,
        request_id: str,
        engine_input: EngineInput,
        sampling_params: SamplingParams,
        context: ConversationContext,
        priority: int = 0,
        trace_headers: Mapping[str, str] | None = None,
        session_id: str | None = None,
        reasoning_parser_kwargs: dict[str, Any] | None = None,
        lora_request: "LoRARequest | None" = None,
    ):
        max_model_len = self.model_config.max_model_len

        orig_priority = priority
        sub_request = 0
        while True:
            # Ensure that each sub-request has a unique request id.
            sub_request_id = f"{request_id}_{sub_request}"

            self._log_inputs(
                sub_request_id,
                engine_input,
                params=sampling_params,
            )

            generator = self.engine_client.generate(
                engine_input,
                sampling_params,
                sub_request_id,
                trace_headers=trace_headers,
                priority=priority,
                session_id=session_id,
                reasoning_parser_kwargs=reasoning_parser_kwargs,
                lora_request=lora_request,
            )

            async with aclosing(generator):
                async for res in generator:
                    context.request_metrics = res.metrics
                    context.append_output(res)
                    yield context

            if not context.need_builtin_tool_call():
                # The model did not ask for a tool call, so we're done.
                break

            # Call the tool and update the context with the result.
            context.request_metrics_cover_all_generation_turns = False
            tool_output = await context.call_tool()
            context.append_tool_output(tool_output)

            # TODO: uncomment this and enable tool output streaming
            # yield context

            # Create inputs for the next turn.
            # Render the next prompt token ids and update sampling_params.
            if isinstance(context, ParsableContext):
                (engine_input,) = await self._render_next_turn(
                    context.request,
                    context.response_messages,
                )
                if context.response_parser is not None:
                    prompt_token_ids = self._extract_prompt_components(
                        engine_input
                    ).token_ids
                    if prompt_token_ids is not None:
                        context.response_parser.set_prompt_token_ids(prompt_token_ids)

                sampling_params.max_tokens = get_max_tokens(
                    max_model_len,
                    context.request.max_output_tokens,
                    self._extract_prompt_len(engine_input),
                    self.default_sampling_params,  # type: ignore
                    self.override_max_tokens,  # type: ignore
                    truncate_prompt_tokens=(
                        -1 if context.request.truncation != "disabled" else None
                    ),
                )

            # OPTIMIZATION
            priority = orig_priority - 1
            sub_request += 1

    async def _initialize_tool_sessions(
        self,
        request: ResponsesRequest,
        context: ConversationContext,
        exit_stack: AsyncExitStack,
    ):
        # we should only initialize the tool session if the request needs tools
        if len(request.tools) == 0:
            return
        mcp_tools = {
            tool.server_label: tool for tool in request.tools if tool.type == "mcp"
        }
        await context.init_tool_sessions(
            self.tool_server, exit_stack, request.request_id, mcp_tools
        )

    async def responses_full_generator(
        self,
        request: ResponsesRequest,
        sampling_params: SamplingParams,
        result_generator: AsyncIterator[ConversationContext],
        context: ConversationContext,
        model_name: str,
        tokenizer: TokenizerLike,
        request_metadata: RequestResponseMetadata,
        created_time: int | None = None,
    ) -> ErrorResponse | ResponsesResponse:
        if created_time is None:
            created_time = int(time.time())

        async with AsyncExitStack() as exit_stack:
            try:
                await self._initialize_tool_sessions(request, context, exit_stack)
                parser = context.response_parser
                early_stop = (
                    isinstance(context, SimpleContext)
                    and not request.stream
                    and should_use_parser_early_stop(
                        request, parser, self.enable_auto_tools
                    )
                )
                if early_stop and (close := getattr(result_generator, "aclose", None)):
                    exit_stack.push_async_callback(close)
                prompt_token_ids = None
                async for ctx in result_generator:
                    if not early_stop:
                        continue
                    assert isinstance(ctx, SimpleContext) and parser is not None
                    res = ctx.last_output
                    if res is None:
                        continue
                    if res.prompt_token_ids is not None:
                        prompt_token_ids = res.prompt_token_ids
                    if not res.outputs:
                        continue
                    output = res.outputs[0]
                    if not output.finished():
                        parse_output_delta(
                            parser,
                            request,
                            output,
                            prompt_token_ids,
                            early_stop=True,
                        )
                        if output.finished():
                            break
            except asyncio.CancelledError:
                return self.create_error_response("Client disconnected")

        # NOTE: Implementation of status is still WIP, but for now
        # we guarantee that if the status is not "completed", it is accurate.
        # "completed" is implemented as the "catch-all" for now.
        status: ResponseStatus = "completed"

        input_messages: ResponseInputOutputMessage | None = None
        output_messages: ResponseInputOutputMessage | None = None
        if isinstance(context, ParsableContext):
            output = context.make_response_output_items()

            if request.enable_response_messages:
                input_messages = context.input_messages
                output_messages = context.output_messages

            # TODO: Calculate usage.
            # assert final_res.prompt_token_ids is not None
            num_tool_output_tokens = 0

            # Check finish reason from the parser
            if context.finish_reason == "length":
                status = "incomplete"
        else:
            assert isinstance(context, SimpleContext)
            # Use final_output which has accumulated text/token_ids/logprobs
            final_res = context.final_output
            assert final_res is not None
            assert len(final_res.outputs) == 1
            final_output = final_res.outputs[0]

            # finish_reason='error' indicates retryable internal error
            self._raise_if_error(final_output.finish_reason, request.request_id)

            # Check if generation was stopped due to max_tokens
            if final_output.finish_reason == "length":
                status = "incomplete"

            streamed_items = context.streamed_output_items
            self._log_final_output(
                request, final_output, is_streaming=streamed_items is not None
            )
            if streamed_items is not None:
                output = streamed_items
            else:
                output = self._make_response_output_items(
                    request,
                    final_output,
                    tokenizer,
                    parser=context.response_parser,
                )

            if request.enable_response_messages:
                input_messages = context.input_messages
                output_messages = context.output_messages

            # Calculate usage.
            assert final_res.prompt_token_ids is not None
            num_tool_output_tokens = 0

        assert isinstance(context, (SimpleContext, ParsableContext))
        num_prompt_tokens = context.num_prompt_tokens
        num_generated_tokens = context.num_output_tokens
        num_cached_tokens = context.num_cached_tokens
        num_reasoning_tokens = context.num_reasoning_tokens
        # ParsableContext counts reasoning tokens as each
        # round is appended. SimpleContext is single-round but accumulates
        # streaming deltas, so count its full output once here.
        if isinstance(context, SimpleContext) and context.response_parser is not None:
            num_reasoning_tokens = context.response_parser.count_reasoning_tokens(
                context._accumulated_token_ids
            )

        usage = ResponseUsage(
            input_tokens=num_prompt_tokens,
            output_tokens=num_generated_tokens,
            total_tokens=num_prompt_tokens + num_generated_tokens,
            input_tokens_details=InputTokensDetails(
                cache_write_tokens=getattr(context, "num_cache_creation_tokens", 0),
                cached_tokens=num_cached_tokens,
                input_tokens_per_turn=[
                    turn.input_tokens for turn in context.all_turn_metrics
                ],
                cached_tokens_per_turn=[
                    turn.cached_input_tokens for turn in context.all_turn_metrics
                ],
            ),
            output_tokens_details=OutputTokensDetails(
                reasoning_tokens=num_reasoning_tokens,
                tool_output_tokens=num_tool_output_tokens,
                output_tokens_per_turn=[
                    turn.output_tokens for turn in context.all_turn_metrics
                ],
                tool_output_tokens_per_turn=[
                    turn.tool_output_tokens for turn in context.all_turn_metrics
                ],
            ),
        )
        per_request_metrics = None
        if (
            self.enable_per_request_metrics
            and context.request_metrics_cover_all_generation_turns
        ):
            per_request_metrics = build_per_request_timing_metrics(
                context.request_metrics, num_generated_tokens
            )
        response = ResponsesResponse.from_request(
            request,
            sampling_params,
            input_messages=input_messages,
            output_messages=output_messages,
            model_name=model_name,
            created_time=created_time,
            output=output,
            status=status,
            usage=usage,
            metrics=per_request_metrics,
            kv_transfer_params=context.kv_transfer_params,
            ec_transfer_params=context.ec_transfer_params,
        )

        if request.store:
            async with self.response_store_lock:
                stored_response = self.response_store.get(response.id)
                # If the response is already cancelled, don't update it.
                if stored_response is None or stored_response.status != "cancelled":
                    self.response_store[response.id] = response
        return response

    def _topk_logprobs(
        self,
        logprobs: dict[int, SampleLogprob],
        top_logprobs: int,
        tokenizer: TokenizerLike,
    ) -> list[LogprobTopLogprob]:
        """Returns the top-k logprobs from the logprobs dictionary."""
        out = []
        for i, (token_id, _logprob) in enumerate(logprobs.items()):
            if i >= top_logprobs:
                break
            text = self._get_decoded_token(
                logprob=_logprob,
                token_id=token_id,
                tokenizer=tokenizer,
                return_as_token_id=self.return_tokens_as_token_ids,
            )
            out.append(
                LogprobTopLogprob(
                    token=text,
                    logprob=max(_logprob.logprob, -9999.0),
                    bytes=list(text.encode("utf-8", errors="replace")),
                )
            )
        return out

    def _create_response_logprobs(
        self,
        token_ids: Sequence[int],
        logprobs: SampleLogprobs | None,
        tokenizer: TokenizerLike,
        top_logprobs: int | None = None,
    ) -> list[Logprob]:
        assert logprobs is not None, "logprobs must be provided"
        assert len(token_ids) == len(logprobs), (
            "token_ids and logprobs.token_ids must have the same length"
        )
        out = []
        for i, token_id in enumerate(token_ids):
            logprob = logprobs[i]
            token_logprob = logprob[token_id]
            text = self._get_decoded_token(
                logprob=token_logprob,
                token_id=token_id,
                tokenizer=tokenizer,
                return_as_token_id=self.return_tokens_as_token_ids,
            )
            out.append(
                Logprob(
                    token=text,
                    logprob=max(token_logprob.logprob, -9999.0),
                    bytes=list(text.encode("utf-8", errors="replace")),
                    top_logprobs=(
                        self._topk_logprobs(
                            logprob, top_logprobs=top_logprobs, tokenizer=tokenizer
                        )
                        if top_logprobs
                        else []
                    ),
                )
            )
        return out

    def _log_final_output(
        self,
        request: ResponsesRequest,
        final_output: CompletionOutput,
        is_streaming: bool,
    ) -> None:
        if self.enable_log_outputs and self.request_logger:
            self.request_logger.log_outputs(
                request_id=request.request_id,
                outputs=final_output.text,
                output_token_ids=final_output.token_ids,
                finish_reason=final_output.finish_reason,
                is_streaming=is_streaming,
                delta=False,
            )

    def _make_response_output_items(
        self,
        request: ResponsesRequest,
        final_output: CompletionOutput,
        tokenizer: TokenizerLike,
        parser: Parser | None = None,
    ) -> list[ResponseOutputItem]:
        # Compute logprobs if requested
        logprobs = None
        if request.is_include_output_logprobs() and final_output.logprobs:
            logprobs = self._create_response_logprobs(
                token_ids=final_output.token_ids,
                logprobs=final_output.logprobs,
                tokenizer=tokenizer,
                top_logprobs=request.top_logprobs,
            )

        # Use parser to extract reasoning, content, and tool calls
        if parser:
            reasoning, content, tool_calls = parser.parse(
                final_output.text,
                request,
                enable_auto_tools=self.enable_auto_tools,
                model_output_token_ids=final_output.token_ids,
            )
            if not request.include_reasoning:
                reasoning = None
                logprobs = None
            return build_response_output_items(
                reasoning=reasoning,
                content=content,
                tool_calls=maybe_filter_parallel_tool_calls(tool_calls or [], request),
                logprobs=logprobs,
                tools=request.tools,
            )

        # Fallback when no parser is configured
        return [
            ResponseOutputMessage(
                id=f"msg_{random_uuid()}",
                content=[
                    ResponseOutputText(
                        text=final_output.text,
                        annotations=[],
                        type="output_text",
                        logprobs=logprobs,
                    )
                ]
                if final_output.text
                else [],
                role="assistant",
                status="completed",
                type="message",
            )
        ]

    async def _run_background_request_stream(
        self,
        request: ResponsesRequest,
        *args,
        **kwargs,
    ):
        event_deque: deque[StreamingResponsesResponse] = deque()
        new_event_signal = asyncio.Event()
        done_signal = asyncio.Event()
        self.event_store[request.request_id] = (
            event_deque,
            new_event_signal,
            done_signal,
        )
        generator = self.responses_stream_generator(request, *args, **kwargs)
        try:
            async for event in generator:
                if event.type == "error":
                    await self._mark_background_request_failed(request.request_id)
                event_deque.append(event)
                new_event_signal.set()  # Signal new event available
        finally:
            done_signal.set()
            new_event_signal.set()

    async def _run_background_request(
        self,
        request: ResponsesRequest,
        *args,
        **kwargs,
    ):
        try:
            response = await self.responses_full_generator(request, *args, **kwargs)
        except (GenerationError, IRWKVValidationError):
            await self._mark_background_request_failed(request.request_id)
            return
        if isinstance(response, ErrorResponse):
            await self._mark_background_request_failed(request.request_id)

    async def _mark_background_request_failed(self, response_id: str) -> None:
        async with self.response_store_lock:
            stored_response = self.response_store.get(response_id)
            if stored_response is not None and stored_response.status not in (
                "completed",
                "cancelled",
            ):
                stored_response.status = "failed"

    async def responses_background_stream_generator(
        self,
        response_id: str,
        starting_after: int | None = None,
    ) -> AsyncGenerator[StreamingResponsesResponse, None]:
        if response_id not in self.event_store:
            raise IRWKVValidationError(
                f"Unknown response_id: {response_id}",
                parameter="response_id",
                value=response_id,
            )

        event_deque, new_event_signal, done_signal = self.event_store[response_id]
        start_index = 0 if starting_after is None else starting_after + 1
        current_index = start_index

        while True:
            new_event_signal.clear()

            # Yield existing events from start_index
            while current_index < len(event_deque):
                event = event_deque[current_index]
                yield event
                current_index += 1

            if done_signal.is_set() or (
                event_deque
                and event_deque[-1].type
                in (
                    "response.completed",
                    "response.incomplete",
                    "error",
                )
            ):
                return
            await new_event_signal.wait()

    async def retrieve_responses(
        self,
        response_id: str,
        starting_after: int | None,
        stream: bool | None,
    ) -> (
        ErrorResponse
        | ResponsesResponse
        | AsyncGenerator[StreamingResponsesResponse, None]
    ):
        async with self.response_store_lock:
            response = self.response_store.get(response_id)

        if response is None:
            return self._make_not_found_error(response_id)

        if stream:
            return self.responses_background_stream_generator(
                response_id,
                starting_after,
            )
        return response

    async def cancel_responses(
        self,
        response_id: str,
    ) -> ErrorResponse | ResponsesResponse:
        async with self.response_store_lock:
            response = self.response_store.get(response_id)
            if response is None:
                return self._make_not_found_error(response_id)

            prev_status = response.status
            if prev_status not in ("queued", "in_progress"):
                return self.create_error_response(
                    err_type="invalid_request_error",
                    message="Cannot cancel a synchronous response.",
                    param="response_id",
                )

            # Update the status to "cancelled".
            response.status = "cancelled"

        # Abort the request.
        if task := self.background_tasks.get(response_id):
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                logger.exception("Background task for %s was cancelled", response_id)
        return response

    def _make_not_found_error(self, response_id: str) -> ErrorResponse:
        return self.create_error_response(
            err_type="invalid_request_error",
            message=f"Response with id '{response_id}' not found.",
            status_code=HTTPStatus.NOT_FOUND,
            param="response_id",
        )

    async def _process_simple_streaming_events(
        self,
        request: ResponsesRequest,
        sampling_params: SamplingParams,
        result_generator: AsyncIterator[ConversationContext | None],
        context: ConversationContext,
        model_name: str,
        tokenizer: TokenizerLike,
        request_metadata: RequestResponseMetadata,
        created_time: int,
        _increment_sequence_number_and_return: Callable[
            [StreamingResponsesResponse], StreamingResponsesResponse
        ],
    ) -> AsyncGenerator[StreamingResponsesResponse, None]:
        processor = SimpleStreamingEventProcessor(tools=request.tools)
        early_stop = should_use_parser_early_stop(
            request, context.response_parser, self.enable_auto_tools
        )

        hide_stream_metadata = (
            not request.include_reasoning and context.response_parser is not None
        )

        def _get_logprobs(output: CompletionOutput) -> list[Logprob]:
            if not request.is_include_output_logprobs():
                return []
            if hide_stream_metadata:
                return []
            return self._create_response_logprobs(
                token_ids=output.token_ids,
                logprobs=output.logprobs,
                tokenizer=tokenizer,
                top_logprobs=request.top_logprobs,
            )

        prompt_token_ids = None
        async for ctx in result_generator:
            assert isinstance(ctx, SimpleContext)
            if ctx.last_output is None:
                continue
            if ctx.last_output.prompt_token_ids is not None:
                prompt_token_ids = ctx.last_output.prompt_token_ids
            if not ctx.last_output.outputs:
                continue

            output = ctx.last_output.outputs[0]
            self._raise_if_error(output.finish_reason, request.request_id)
            if ctx.response_parser:
                delta_message = parse_output_delta(
                    ctx.response_parser,
                    request,
                    output,
                    prompt_token_ids,
                    early_stop=early_stop,
                )
            else:
                delta_message = DeltaMessage(content=output.text)

            stop_generation = (
                early_stop and not ctx.last_output.finished and output.finished()
            )
            if not delta_message:
                if stop_generation:
                    break
                continue
            delta_message = maybe_filter_parallel_tool_calls(delta_message, request)

            for dm in split_delta(delta_message):
                target_state, tool_call = processor.resolve_target_state(dm)
                if target_state == _StateType.NONE:
                    continue

                if processor.needs_transition(target_state, tool_call):
                    for event in processor.close_current():
                        yield _increment_sequence_number_and_return(event)
                    for event in processor.open(target_state, tool_call):
                        yield _increment_sequence_number_and_return(event)

                for event in processor.emit_delta(dm, output, _get_logprobs):
                    yield _increment_sequence_number_and_return(event)
            if stop_generation:
                break

        for event in processor.close_current():
            yield _increment_sequence_number_and_return(event)

        assert isinstance(context, SimpleContext)
        context.streamed_output_items = processor.output_items

    async def responses_stream_generator(
        self,
        request: ResponsesRequest,
        sampling_params: SamplingParams,
        result_generator: AsyncGenerator[ConversationContext | None, None],
        context: ConversationContext,
        model_name: str,
        tokenizer: TokenizerLike,
        request_metadata: RequestResponseMetadata,
        created_time: int | None = None,
    ) -> AsyncGenerator[StreamingResponsesResponse, None]:
        # TODO:
        # 1. Handle disconnect

        created_time = created_time or int(time.time())

        sequence_number = 0

        def _increment_sequence_number_and_return(
            event: StreamingResponsesResponse,
        ) -> StreamingResponsesResponse:
            nonlocal sequence_number
            # Set sequence_number if the event has this attribute
            if hasattr(event, "sequence_number"):
                event.sequence_number = sequence_number
            sequence_number += 1
            return event

        processor = self._process_simple_streaming_events
        # TODO Hanchen make sampling params to include the structural tag

        initial_response = ResponsesResponse.from_request(
            request,
            sampling_params,
            model_name=model_name,
            created_time=created_time,
            output=[],
            status="in_progress",
            usage=None,
        ).model_dump(mode="json", by_alias=True)
        yield _increment_sequence_number_and_return(
            ResponseCreatedEvent(
                type="response.created",
                sequence_number=-1,
                response=initial_response,
            )
        )
        yield _increment_sequence_number_and_return(
            ResponseInProgressEvent(
                type="response.in_progress",
                sequence_number=-1,
                response=initial_response,
            )
        )

        try:
            async with aclosing(result_generator):
                async for event_data in processor(
                    request,
                    sampling_params,
                    result_generator,
                    context,
                    model_name,
                    tokenizer,
                    request_metadata,
                    created_time,
                    _increment_sequence_number_and_return,
                ):
                    yield event_data
        except (GenerationError, IRWKVValidationError) as error:
            if isinstance(error, IRWKVValidationError):
                code, param = "invalid_request_error", error.parameter
            else:
                code, param = "server_error", None
            yield _increment_sequence_number_and_return(
                ResponseErrorEvent(
                    type="error",
                    sequence_number=-1,
                    code=code,
                    message=str(error),
                    param=param,
                )
            )
            return

        async def empty_async_generator():
            if False:
                yield

        final_response = await self.responses_full_generator(
            request,
            sampling_params,
            empty_async_generator(),
            context,
            model_name,
            tokenizer,
            request_metadata,
            created_time=created_time,
        )
        yield _increment_sequence_number_and_return(
            ResponseCompletedEvent(
                type="response.completed",
                sequence_number=-1,
                response=final_response,
            )
        )
