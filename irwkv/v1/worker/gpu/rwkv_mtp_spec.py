# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packed greedy verification and bucketed LightMTP drafting for MRV2."""

from collections.abc import Callable
from dataclasses import replace
from itertools import islice

import numpy as np
import torch

from irwkv.sampling_params import SamplingParams
from irwkv.triton_utils import tl, triton
from irwkv.utils.torch_utils import async_tensor_h2d
from irwkv.v1.worker.gpu.input_batch import InputBatch
from irwkv.v1.worker.gpu.sample.output import SamplerOutput

_DRAFT_BATCH_SIZES = (1, 2, 4, 8, 16, 32, 64, 128, 256, 320, 512)
_VERIFY_LOGITS_ROWS = 512


def mtp_batch_capacities(max_num_reqs: int) -> list[int]:
    return [size for size in _DRAFT_BATCH_SIZES if size < max_num_reqs] + [max_num_reqs]


def mtp_eligible(params: SamplingParams, vocab_size: int) -> bool:
    return (
        params.temperature == 0.0
        and params.presence_penalty == 0.0
        and params.frequency_penalty == 0.0
        and params.repetition_penalty == 1.0
        and params.min_p == 0.0
        and params.min_tokens == 0
        and not params.allowed_token_ids
        and (params.top_k <= 0 or params.top_k >= vocab_size)
        and params.num_logprobs is None
        and params.prompt_logprobs is None
        and not params.logprob_token_ids
        and params.structured_outputs is None
    )


class RwkvMtpSpeculator:
    def __init__(self, model, max_num_reqs: int, capture: bool) -> None:
        self.model = model
        self.depth = model.config.mtp_depth
        self.capture = capture
        self._embed = model.embed_for_mtp
        self._capacities = mtp_batch_capacities(max_num_reqs)
        self._captured_loop = None
        inner = model.model
        self._decay_biases = tuple(
            layer.linear_attn.w0
            for layer in islice(inner.layers, inner.start_layer, inner.end_layer)
        )

    def capture_draft_graphs(self) -> None:
        loop = self.model.draft_loop
        if self.capture and self._captured_loop is not loop:
            for capacity in self._capacities:
                loop.capture(self._embed, capacity)
            self.model.get_rwkv_state_layer().capture_spec_commit_graphs(
                self._capacities, self._decay_biases
            )
            self._captured_loop = loop

    def verify(
        self,
        hidden_states: torch.Tensor,
        batch: InputBatch,
        slots: torch.Tensor,
        sample: Callable,
        grammar_output,
        *,
        compute_nans: bool,
    ) -> tuple[SamplerOutput, torch.Tensor]:
        rows_np = batch.spec_verify_rows
        assert rows_np is not None
        device = hidden_states.device
        rows = async_tensor_h2d(rows_np, device=device, dtype=torch.int64)
        width = self.depth + 1
        offsets = torch.arange(width, device=device)
        indices = batch.query_start_loc[rows, None] + offsets
        candidates = batch.input_ids[indices[:, 1:]]
        flat_indices = indices.reshape(-1)
        total = flat_indices.numel()
        predictions = torch.empty(total, dtype=torch.int64, device=device)
        nan_counts = torch.empty_like(predictions) if compute_nans else None
        for start in range(0, total, _VERIFY_LOGITS_ROWS):
            end = min(start + _VERIFY_LOGITS_ROWS, total)
            logits = self.model.compute_logits(hidden_states[flat_indices[start:end]])
            torch.argmax(logits, dim=-1, out=predictions[start:end])
            if nan_counts is not None:
                nan_counts[start:end] = logits.isnan().sum(dim=-1)
            del logits
        predictions = predictions.view(rows.numel(), width)
        accepted = (predictions[:, :-1] == candidates).cumprod(dim=1).sum(dim=1)
        prefixes = (accepted + 1).to(torch.int32)
        last = indices.gather(1, accepted[:, None]).squeeze(1)
        self.model.get_rwkv_state_layer().commit_spec(
            slots, prefixes, self._decay_biases
        )
        if rows_np.size == batch.num_reqs:
            nans = None if nan_counts is None else nan_counts.view(-1, width).sum(dim=1)
            return SamplerOutput(
                predictions, None, nans, prefixes, width - prefixes
            ), last

        mask = np.ones(batch.num_reqs, dtype=bool)
        mask[rows_np] = False
        ordinary_np = np.flatnonzero(mask)
        ordinary = async_tensor_h2d(ordinary_np, device=device, dtype=torch.int64)
        count = ordinary_np.size
        cu_logits = torch.arange(count + 1, device=device, dtype=torch.int32)
        idx = batch.idx_mapping[ordinary]
        subset = replace(
            batch,
            req_ids=[batch.req_ids[i] for i in ordinary_np],
            num_reqs=count,
            num_reqs_after_padding=count,
            idx_mapping=idx,
            idx_mapping_np=batch.idx_mapping_np[ordinary_np],
            expanded_idx_mapping=idx,
            expanded_local_pos=batch.expanded_local_pos[ordinary],
            seq_lens=batch.seq_lens[ordinary],
            seq_lens_cpu_upper_bound=batch.seq_lens_cpu_upper_bound[ordinary_np],
            num_scheduled_tokens=batch.num_scheduled_tokens[ordinary_np],
            num_computed_prefill_tokens_np=(
                batch.num_computed_prefill_tokens_np[ordinary_np]
            ),
            prefill_len_np=batch.prefill_len_np[ordinary_np],
            logits_indices=batch.logits_indices[ordinary],
            cu_num_logits=cu_logits,
            cu_num_logits_np=np.arange(count + 1, dtype=np.int32),
            spec_verify_rows=None,
        )
        ordinary_output, _, _ = sample(hidden_states, subset, grammar_output)
        tokens = torch.zeros((batch.num_reqs, width), dtype=torch.int64, device=device)
        tokens.index_copy_(0, rows, predictions)
        tokens[:, :1].index_copy_(0, ordinary, ordinary_output.sampled_token_ids)
        sampled = prefixes.new_empty(batch.num_reqs)
        sampled.index_copy_(0, rows, prefixes)
        sampled.index_copy_(0, ordinary, ordinary_output.num_sampled)
        rejected = torch.zeros_like(sampled)
        rejected.index_copy_(0, rows, width - prefixes)
        rejected.index_copy_(0, ordinary, ordinary_output.num_rejected)
        logprobs = ordinary_output.logprobs_tensors
        if logprobs is not None:
            # Row offsets index the compact ordinary sampler's logprob output.
            offsets_np = np.pad(mask.cumsum(), (1, 0))
            logprobs = logprobs._replace(cu_num_generated_tokens=offsets_np.tolist())
        nans = None
        if nan_counts is not None:
            nans = nan_counts.new_empty(batch.num_reqs)
            nans.index_copy_(0, rows, nan_counts.view(-1, width).sum(dim=1))
            nans.index_copy_(0, ordinary, ordinary_output.num_nans.to(nans.dtype))
        last_token_indices = batch.logits_indices.index_copy(
            0, rows, last.to(batch.logits_indices.dtype)
        )
        return SamplerOutput(
            tokens, logprobs, nans, sampled, rejected
        ), last_token_indices

    def draft(
        self,
        hidden_states: torch.Tensor,
        token_ids: torch.Tensor,
    ) -> torch.Tensor:
        loop = self.model.draft_loop
        if not self.capture:
            return loop(hidden_states, token_ids, self._embed)
        self.capture_draft_graphs()
        count = token_ids.numel()
        capacity = next(size for size in self._capacities if size >= count)
        if capacity != count:
            hidden_states = torch.nn.functional.pad(
                hidden_states, (0, 0, 0, capacity - count)
            )
            token_ids = torch.nn.functional.pad(token_ids, (0, capacity - count))
        return loop.replay(hidden_states, token_ids)[:count]

    def finish_step(
        self,
        drafts: torch.Tensor,
        slots: torch.Tensor,
        lengths: torch.Tensor,
        tokens: torch.Tensor,
    ) -> None:
        mtp_finish_step(drafts, slots, lengths, tokens)


@triton.jit
def _mtp_finish_step_kernel(
    drafts,
    slots,
    lengths,
    tokens,
    token_stride,
    DEPTH: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(slots + row)
    length = tl.load(lengths + slot)
    offsets = tl.arange(0, BLOCK_SIZE)
    values = tl.load(drafts + row * DEPTH + offsets, mask=offsets < DEPTH, other=0)
    tl.store(
        tokens + slot * token_stride + length + offsets,
        values,
        (offsets < DEPTH) & (length + offsets < token_stride),
    )


def mtp_finish_step(drafts, slots, lengths, tokens) -> None:
    count, depth = drafts.shape
    _mtp_finish_step_kernel[(count,)](
        drafts,
        slots,
        lengths,
        tokens,
        tokens.stride(0),
        DEPTH=depth,
        BLOCK_SIZE=triton.next_power_of_2(depth),
        num_warps=1,
    )
