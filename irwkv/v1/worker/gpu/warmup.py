# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from typing import Any

import numpy as np
import torch

from irwkv import SamplingParams
from irwkv.logger import init_logger
from irwkv.multimodal.inputs import MultiModalFeatureSpec
from irwkv.utils.math_utils import cdiv
from irwkv.v1.core.sched.output import (
    CachedRequestData,
    GrammarOutput,
    NewRequestData,
    SchedulerOutput,
)
from irwkv.v1.kv_cache_interface import (
    CircularBufferSpec,
    CrossAttentionSpec,
    KVCacheSpec,
    MambaSpec,
    UniformTypeKVCacheSpecs,
)
from irwkv.v1.outputs import AsyncModelRunnerOutput
from irwkv.v1.request import Request
from irwkv.v1.worker.gpu.model_runner import GPUModelRunner

logger = init_logger(__name__)


def _reserved_block_count(
    num_tokens: int,
    kvcache_spec: KVCacheSpec,
    *,
    max_model_len: int,
    max_encoder_len: int,
) -> int:
    """Number of blocks the scheduler holds for a request of `num_tokens`."""
    if isinstance(kvcache_spec, UniformTypeKVCacheSpecs):
        kvcache_spec = kvcache_spec.first_spec
    if isinstance(kvcache_spec, CircularBufferSpec):
        # Circular caches keep one physical ring block for the request lifetime.
        return 1
    if isinstance(kvcache_spec, CrossAttentionSpec):
        # Cross-attention blocks cover the encoder sequence only.
        return cdiv(max_encoder_len, kvcache_spec.block_size)
    if isinstance(kvcache_spec, MambaSpec) and kvcache_spec.mamba_cache_mode == "align":
        return cdiv(num_tokens, kvcache_spec.block_size)
    return cdiv(min(num_tokens, max_model_len), kvcache_spec.block_size)


def _warmup_block_counter(
    model_runner: GPUModelRunner,
) -> Callable[[int, KVCacheSpec], int]:
    """Bind `_reserved_block_count` to `model_runner`'s reservation policy."""
    max_model_len = model_runner.max_model_len
    max_encoder_len = getattr(model_runner.model_state, "max_encoder_len", 0)

    def block_count(num_tokens: int, kvcache_spec: KVCacheSpec) -> int:
        return _reserved_block_count(
            num_tokens,
            kvcache_spec,
            max_model_len=max_model_len,
            max_encoder_len=max_encoder_len,
        )

    return block_count


def run_mixed_prefill_decode_warmup(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
    num_tokens: int,
    *,
    mixed_step_context: AbstractContextManager[object] | None = None,
    req_id_prefix: str = "_v2_mixed_warmup",
) -> bool:
    """Run a V2 mixed prefill+decode step through normal scheduler inputs."""
    if model_runner.max_num_reqs < 2 or num_tokens < 3:
        return False

    decode_req_id = f"{req_id_prefix}_decode_"
    prefill_req_id = f"{req_id_prefix}_prefill_"
    decode_prompt_len = 2
    decode_scheduled_tokens = 1
    prefill_len = num_tokens - decode_scheduled_tokens
    decode_token_ids = list(range(decode_prompt_len))
    prefill_token_ids = list(range(prefill_len))

    kv_cache_groups = model_runner.kv_cache_config.kv_cache_groups
    num_kv_cache_groups = len(kv_cache_groups)
    block_count = _warmup_block_counter(model_runner)
    kv_cache_specs = [g.kv_cache_spec for g in kv_cache_groups]
    decode_prefill_block_counts = [
        block_count(decode_prompt_len, s) for s in kv_cache_specs
    ]
    decode_block_counts = [
        block_count(decode_prompt_len + decode_scheduled_tokens, s)
        for s in kv_cache_specs
    ]
    decode_block_deltas = [
        decode - prefill
        for decode, prefill in zip(decode_block_counts, decode_prefill_block_counts)
    ]
    prefill_block_counts = [block_count(prefill_len, s) for s in kv_cache_specs]
    required_blocks = sum(decode_block_counts) + sum(prefill_block_counts)
    if model_runner.kv_cache_config.num_blocks <= required_blocks:
        logger.warning(
            "Skipping V2 mixed prefill+decode warmup because only %d KV blocks "
            "are available for %d required warmup blocks.",
            model_runner.kv_cache_config.num_blocks,
            required_blocks,
        )
        return False

    next_block_id = 1

    def _alloc_blocks(num_blocks: int) -> list[int]:
        nonlocal next_block_id
        block_ids = list(range(next_block_id, next_block_id + num_blocks))
        next_block_id += num_blocks
        return block_ids

    sampling_params = SamplingParams(
        max_tokens=2,
        temperature=0.0,
        watermarking=False,
    )

    decode_prefill_output = SchedulerOutput.make_empty()
    decode_prefill_output.scheduled_new_reqs = [
        NewRequestData(
            req_id=decode_req_id,
            prompt_token_ids=decode_token_ids,
            mm_features=[],
            sampling_params=sampling_params,
            block_ids=tuple(_alloc_blocks(n) for n in decode_prefill_block_counts),
            num_computed_tokens=0,
            prefill_token_ids=decode_token_ids,
        ),
    ]
    decode_prefill_output.num_scheduled_tokens = {
        decode_req_id: decode_prompt_len,
    }
    decode_prefill_output.total_num_scheduled_tokens = decode_prompt_len
    decode_prefill_output.num_common_prefix_blocks = [0] * num_kv_cache_groups

    decode_new_blocks = tuple(_alloc_blocks(n) for n in decode_block_deltas)
    cached_decode_req = CachedRequestData.make_empty()
    cached_decode_req.req_ids = [decode_req_id]
    cached_decode_req.num_computed_tokens = [decode_prompt_len]
    cached_decode_req.num_output_tokens = [1]
    cached_decode_req.new_block_ids = [
        decode_new_blocks if any(decode_block_deltas) else None
    ]

    mixed_output = SchedulerOutput.make_empty()
    mixed_output.scheduled_cached_reqs = cached_decode_req
    mixed_output.scheduled_new_reqs = [
        NewRequestData(
            req_id=prefill_req_id,
            prompt_token_ids=prefill_token_ids,
            mm_features=[],
            sampling_params=sampling_params,
            block_ids=tuple(_alloc_blocks(n) for n in prefill_block_counts),
            num_computed_tokens=0,
            prefill_token_ids=prefill_token_ids,
        ),
    ]
    mixed_output.num_scheduled_tokens = {
        decode_req_id: decode_scheduled_tokens,
        prefill_req_id: prefill_len,
    }
    mixed_output.total_num_scheduled_tokens = num_tokens
    mixed_output.num_common_prefix_blocks = [0] * num_kv_cache_groups

    cleanup_output = SchedulerOutput.make_empty()
    cleanup_output.finished_req_ids = {decode_req_id, prefill_req_id}

    context = mixed_step_context or nullcontext()
    model_runner.kv_connector.set_disabled(True)
    try:
        worker_execute_model(decode_prefill_output)
        worker_sample_tokens(None)
        with context:
            worker_execute_model(mixed_output)
            worker_sample_tokens(None)
        worker_execute_model(cleanup_output)
    finally:
        model_runner.kv_connector.set_disabled(False)
    return True


@torch.inference_mode()
def warmup_kernels(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
) -> None:
    decode_query_len = model_runner.decode_query_len
    mtp_depth = getattr(model_runner.model_state, "mtp_depth", 0)
    mtp_max_batch = getattr(model_runner.model_state, "mtp_max_batch_size", 0)
    verify_width = mtp_depth + 1
    budget = model_runner.scheduler_config.max_num_batched_tokens
    # Use decode_query_len + 1 tokens so the prefill batch's per-request query
    # length exceeds decode_query_len, preventing it from being misclassified as
    # a uniform decode batch.
    prompt_len = decode_query_len + 1
    prompt_token_ids = list(range(prompt_len))
    # Upper bound on the decode steps built in `decode_steps` below.
    num_decode_steps = 3
    # Size the block allocation for the worst case: every request advancing
    # decode_query_len tokens on every decode step.
    decode_len = prompt_len + num_decode_steps * decode_query_len

    kv_cache_groups = model_runner.kv_cache_config.kv_cache_groups
    num_kv_cache_groups = len(kv_cache_groups)

    # Encoder-decoder models: give each warmup request a dummy encoder input so
    # cross-attention warms up over a realistic, non-empty key sequence.
    # The dummy mm_feature is registered in the encoder cache and only its encoder
    # length is read (not the inputs themselves); the encoder itself is not scheduled.
    warmup_mm_features: list[MultiModalFeatureSpec] = []

    # Compute per-request block counts for each KV cache group.
    block_count = _warmup_block_counter(model_runner)
    kv_cache_specs = [g.kv_cache_spec for g in kv_cache_groups]
    warm_mtp = bool(mtp_depth) and (
        decode_len + verify_width < model_runner.max_model_len
        and verify_width <= budget
    )
    if warm_mtp:
        decode_len += verify_width
    prefill_block_counts = [block_count(prompt_len, s) for s in kv_cache_specs]
    decode_block_counts = [block_count(decode_len, s) for s in kv_cache_specs]
    max_blocks_per_req = sum(decode_block_counts)

    num_reqs = min(
        model_runner.scheduler_config.max_num_seqs,
        budget // max(prompt_len, decode_query_len),
    )
    block_tables = getattr(model_runner, "block_tables", None)
    null_blocks = block_tables is not None and (
        block_tables.redirect_writes_to_null_block
    )
    if max_blocks_per_req > 0 and not null_blocks:
        # Reserve block 0 (null block) and ensure we have enough blocks.
        # Encoder-only models allocate no KV blocks, so this cap doesn't apply.
        num_reqs = min(
            num_reqs,
            max(1, (model_runner.kv_cache_config.num_blocks - 1) // max_blocks_per_req),
        )

    req_ids = [f"_warmup_{i}_" for i in range(num_reqs)]

    # SamplingParams exercising all sampling features.
    sampling_params = SamplingParams.for_sampler_warmup()
    greedy_params = SamplingParams(temperature=0.0) if warm_mtp else sampling_params
    verify_batches: list[list[int]] = []
    if warm_mtp:
        start = 0
        # Exercise singleton, ungrouped and grouped state-only launches, and
        # the large-batch DeltaLog paths. Use each warmup request once.
        for size in (1, 2, 4, 16, 128):
            stop = start + size
            if (
                (mtp_max_batch and size > mtp_max_batch)
                or stop > max(1, num_reqs - 1)
                or size * verify_width > budget
            ):
                break
            verify_batches.append(list(range(start, stop)))
            start = stop
    verify_indices = {i for batch in verify_batches for i in batch}
    # Assign distinct block IDs per request per group. 0 null block, start from 1.
    next_block_id = 1

    def _alloc_blocks(num_blocks: int) -> list[int]:
        nonlocal next_block_id
        return list(range(next_block_id, next_block_id := next_block_id + num_blocks))

    # The KV-block zeroing kernel is driven by the scheduler's
    # new_block_ids_to_zero, so none of the steps below reach it.
    if model_runner.kv_block_zeroer is not None:
        model_runner.kv_block_zeroer.warmup(model_runner.kv_cache_config.num_blocks)

    # Step 1: Prefill all requests with 1 + decode_query_len prompt tokens each.
    new_reqs = [
        NewRequestData.from_request(
            Request(
                req_ids[i],
                prompt_token_ids,
                greedy_params if i in verify_indices else sampling_params,
                mm_features=warmup_mm_features,
            ),
            block_ids=tuple(_alloc_blocks(n) for n in prefill_block_counts),
            prefill_token_ids=prompt_token_ids,
        )
        for i in range(num_reqs)
    ]

    prefill_output = SchedulerOutput.make_empty()
    prefill_output.scheduled_new_reqs = new_reqs
    prefill_output.num_scheduled_tokens = {rid: prompt_len for rid in req_ids}
    prefill_output.total_num_scheduled_tokens = prompt_len * num_reqs
    prefill_output.num_common_prefix_blocks = [0] * num_kv_cache_groups

    # Disable KV connector for warmup run.
    model_runner.kv_connector.set_disabled(True)
    worker_execute_model(prefill_output)

    grammar_output = None
    if model_runner.is_last_pp_rank:
        # Build a GrammarOutput to exercise the structured output bitmask
        # kernel during the prefill step.
        vocab_size = model_runner.model_config.get_vocab_size()
        bitmask_width = (vocab_size + 31) // 32
        grammar_bitmask = np.full(
            (len(req_ids), bitmask_width), fill_value=-1, dtype=np.int32
        )
        grammar_output = GrammarOutput(
            structured_output_request_ids=req_ids, grammar_bitmask=grammar_bitmask
        )

    worker_sample_tokens(grammar_output)

    # Per-request state carried across the decode steps.
    req_computed = [prompt_len] * num_reqs
    req_blocks = [list(prefill_block_counts) for _ in range(num_reqs)]

    def _run_decode_step(indices: list[int], spec_flags: list[bool]) -> None:
        """Decode `indices`, spec-decoding the ones flagged in `spec_flags`."""
        cached_req_data = CachedRequestData.make_empty()
        cached_req_data.req_ids = [req_ids[i] for i in indices]
        cached_req_data.num_computed_tokens = [req_computed[i] for i in indices]
        cached_req_data.num_output_tokens = [1] * len(indices)
        cached_req_data.new_block_ids = []

        step_num_scheduled_tokens: dict[str, int] = {}
        for i, use_spec in zip(indices, spec_flags):
            num_tokens = verify_width if use_spec else 1
            after = req_computed[i] + num_tokens
            deltas = [
                block_count(after, spec) - held
                for spec, held in zip(kv_cache_specs, req_blocks[i])
            ]
            cached_req_data.new_block_ids.append(
                tuple(_alloc_blocks(n) for n in deltas) if any(deltas) else None
            )
            req_blocks[i] = [held + delta for held, delta in zip(req_blocks[i], deltas)]
            step_num_scheduled_tokens[req_ids[i]] = num_tokens

        decode_output = SchedulerOutput.make_empty()
        decode_output.scheduled_cached_reqs = cached_req_data
        decode_output.num_scheduled_tokens = step_num_scheduled_tokens
        decode_output.spec_verify_req_ids = {
            req_ids[i] for i, use_spec in zip(indices, spec_flags) if use_spec
        }
        decode_output.total_num_scheduled_tokens = sum(
            step_num_scheduled_tokens.values()
        )
        decode_output.num_common_prefix_blocks = [0] * num_kv_cache_groups

        worker_execute_model(decode_output)
        output = worker_sample_tokens(None)
        if decode_output.spec_verify_req_ids and isinstance(
            output, AsyncModelRunnerOutput
        ):
            output.get_output()

        for i, use_spec in zip(indices, spec_flags):
            req_computed[i] += verify_width if use_spec else 1

    all_indices = list(range(num_reqs))

    # Decode steps to warm, as (request indices, per-request spec flag).
    # Under spec decoding the scheduler drops requests the drafter proposed
    # nothing for, so warm each batch shape.
    decode_steps: list[tuple[list[int], list[bool]]] = [
        (all_indices, [False] * num_reqs),
    ]
    if num_reqs >= 2:
        # Mixed spec / non-spec: GDN and KDA reclassify the non-spec decode
        # as a prefill and split the batch into spec/non-spec token indices.
        decode_steps.append(([0, 1], [False, False]))
    if num_reqs > 1:
        decode_steps.append(([0], [False]))

    for step_indices, step_spec_flags in decode_steps:
        _run_decode_step(step_indices, step_spec_flags)

    for batch in verify_batches:
        indices = [
            i
            for i in batch
            if all(
                not isinstance(spec, MambaSpec)
                or spec.mamba_cache_mode != "align"
                or req_computed[i] % spec.block_size + verify_width <= spec.block_size
                for spec in kv_cache_specs
            )
        ]
        if indices:
            spec_flags = [True] * len(indices)
            if (
                len(batch) == 1
                and num_reqs > 1
                and verify_width < budget
                and (not mtp_max_batch or len(indices) < mtp_max_batch)
            ):
                indices.append(num_reqs - 1)
                spec_flags.append(False)
            _run_decode_step(indices, spec_flags)

    # Clean up - process finish_req_ids.
    cleanup_output = SchedulerOutput.make_empty()
    cleanup_output.finished_req_ids = set(req_ids)
    worker_execute_model(cleanup_output)
    model_runner.kv_connector.set_disabled(False)
    if model_runner.kv_block_zeroer is not None:
        model_runner.kv_block_zeroer.zero_block_ids([0])
    torch.accelerator.synchronize()
