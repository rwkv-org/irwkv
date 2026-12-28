# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING

import numpy as np
import torch

from irwkv.sampling_params import SamplingParams
from irwkv.triton_utils import tl, triton
from irwkv.utils.math_utils import cdiv
from irwkv.utils.torch_utils import async_tensor_h2d
from irwkv.v1.worker.gpu.buffer_utils import UvaBackedTensor
from irwkv.v1.worker.gpu.sample.logits_processor.interface import (
    LogitsContext,
    LogitsProcessor,
    LogitsProcRequestState,
)

if TYPE_CHECKING:
    from irwkv.config import IrwkvConfig


class PenaltiesState(LogitsProcessor):
    def __init__(self, irwkv_config: "IrwkvConfig", req_states: LogitsProcRequestState):
        self.req_states = req_states
        self.device = req_states.device
        max_num_reqs = req_states.max_num_reqs
        vocab_size = req_states.vocab_size

        self.repetition_penalty = UvaBackedTensor(max_num_reqs, dtype=torch.float32)
        self.frequency_penalty = UvaBackedTensor(max_num_reqs, dtype=torch.float32)
        self.presence_penalty = UvaBackedTensor(max_num_reqs, dtype=torch.float32)
        self.use_penalty = np.zeros(max_num_reqs, dtype=bool)

        # Initialize repetition penalty manually because 0 is an invalid value for it.
        self.repetition_penalty.np.fill(1.0)
        self.repetition_penalty.copy_to_uva()

        self.rwkv = (
            irwkv_config.speculative_config is not None
            and irwkv_config.model_config.hf_config.model_type in ("rwkv", "rwkv7s")
        )
        self._new_penalties_reqs: list[int] = []
        self.output_bin_counts: torch.Tensor | None = None
        self.prompt_bin_mask: torch.Tensor | None = None
        if self.rwkv:
            self.penalty_decay = UvaBackedTensor(max_num_reqs, dtype=torch.float32)
            self.rwkv_penalties = torch.zeros(
                max_num_reqs, vocab_size, dtype=torch.float32, device=self.device
            )

        else:
            # Statistics for penalties.
            self.prompt_bin_mask = torch.zeros(
                max_num_reqs,
                cdiv(vocab_size, 32),
                dtype=torch.int32,
                device=self.device,
            )
            # TODO(woosuk): This tensor is rarely used but can be very large, taking up
            # GBs of GPU memory. Optimize the memory usage.
            self.output_bin_counts = torch.zeros(
                max_num_reqs, vocab_size, dtype=torch.int32, device=self.device
            )

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:
        self.repetition_penalty.np[req_idx] = sampling_params.repetition_penalty
        self.frequency_penalty.np[req_idx] = sampling_params.frequency_penalty
        self.presence_penalty.np[req_idx] = sampling_params.presence_penalty

        if self.rwkv:
            self.penalty_decay.np[req_idx] = sampling_params.penalty_decay
        do_penalty = use_penalty(sampling_params)
        self.use_penalty[req_idx] = do_penalty
        if do_penalty:
            self._new_penalties_reqs.append(req_idx)
        return do_penalty

    def apply_staged_writes(self) -> None:
        self.repetition_penalty.copy_to_uva()
        self.frequency_penalty.copy_to_uva()
        self.presence_penalty.copy_to_uva()
        if self.rwkv:
            self.penalty_decay.copy_to_uva()

        if self._new_penalties_reqs:
            idx_mapping = async_tensor_h2d(
                self._new_penalties_reqs, dtype=torch.int64, device=self.device
            )

            if self.rwkv:
                self.rwkv_penalties.index_fill_(0, idx_mapping, 0)
                starts = self.req_states.prompt_len.gpu[idx_mapping]
                ends = self.req_states.prefill_len.gpu[idx_mapping]
                self.advance_rwkv(
                    idx_mapping,
                    self.req_states.all_token_ids.gpu,
                    ends - starts,
                    starts=starts,
                    rows_are_slots=True,
                )
            else:
                assert (
                    self.prompt_bin_mask is not None
                    and self.output_bin_counts is not None
                )
                prefill_lens = self.req_states.prefill_len.np[self._new_penalties_reqs]
                max_prefill_len = int(prefill_lens.max())
                bincount(
                    idx_mapping,
                    self.req_states.all_token_ids.gpu,
                    self.req_states.prompt_len.gpu,
                    self.req_states.prefill_len.gpu,
                    self.prompt_bin_mask,
                    self.output_bin_counts,
                    max_prefill_len,
                )
            self._new_penalties_reqs.clear()

    def advance_rwkv(
        self, idx_mapping, tokens, counts, *, starts=None, rows_are_slots=False
    ) -> None:
        if not self.rwkv:
            return
        vocab = self.rwkv_penalties.shape[1]
        _rwkv_advance[(idx_mapping.numel(), triton.cdiv(vocab, 1024))](
            self.rwkv_penalties,
            self.penalty_decay.gpu,
            self.frequency_penalty.gpu,
            self.presence_penalty.gpu,
            idx_mapping,
            tokens,
            counts,
            starts,
            tokens.stride(0),
            vocab,
            1024,
            rows_are_slots,
            enable_fp_fusion=False,
        )

    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
        if not np.any(self.use_penalty[ctx.idx_mapping_np]):
            # No request uses penalties. Skip the kernel launch.
            return logits

        if self.rwkv:
            vocab = logits.shape[-1]
            _rwkv_apply[(logits.shape[0], triton.cdiv(vocab, 1024))](
                logits,
                self.rwkv_penalties,
                self.penalty_decay.gpu,
                self.frequency_penalty.gpu,
                self.presence_penalty.gpu,
                ctx.expanded_idx_mapping,
                ctx.input_ids,
                ctx.expanded_local_pos,
                logits.stride(0),
                vocab,
                1024,
                enable_fp_fusion=False,
            )
            return logits

        assert self.prompt_bin_mask is not None and self.output_bin_counts is not None
        apply_penalties(
            logits,
            ctx.expanded_idx_mapping,
            ctx.input_ids,
            ctx.expanded_local_pos,
            self.repetition_penalty.gpu,
            self.frequency_penalty.gpu,
            self.presence_penalty.gpu,
            self.prompt_bin_mask,
            self.output_bin_counts,
        )
        return logits


@triton.jit
def _penalties_kernel(
    logits_ptr,
    logits_stride,
    expanded_idx_mapping_ptr,
    token_ids_ptr,
    expanded_local_pos_ptr,
    repetition_penalty_ptr,
    frequency_penalty_ptr,
    presence_penalty_ptr,
    prompt_bin_mask_ptr,
    prompt_bin_mask_stride,
    output_bin_counts_ptr,
    output_bin_counts_stride,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
):
    token_idx = tl.program_id(0).to(tl.int64)
    req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx)
    rep_penalty = tl.load(repetition_penalty_ptr + req_state_idx)
    freq_penalty = tl.load(frequency_penalty_ptr + req_state_idx)
    pres_penalty = tl.load(presence_penalty_ptr + req_state_idx)

    use_rep_penalty = rep_penalty != 1.0
    use_freq_penalty = freq_penalty != 0.0
    use_pres_penalty = pres_penalty != 0.0
    use_penalty = use_rep_penalty or use_freq_penalty or use_pres_penalty
    if not use_penalty:
        # Early return to avoid loading logits.
        return

    block_idx = tl.program_id(1)
    block = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block < vocab_size
    logits = tl.load(logits_ptr + token_idx * logits_stride + block, mask=mask)
    logits = logits.to(tl.float32)

    base_output_counts = tl.load(
        output_bin_counts_ptr + req_state_idx * output_bin_counts_stride + block,
        mask=mask,
        other=0,
    )

    # Accumulate draft token counts from previous positions directly into
    # output_bin_counts (preserves its native tensor layout, avoiding an
    # expensive shared-memory layout conversion after the loop).
    pos = tl.load(expanded_local_pos_ptr + token_idx)
    start_idx = token_idx - pos
    output_bin_counts = base_output_counts
    for prev_pos in tl.range(pos):
        prev_token = tl.load(token_ids_ptr + start_idx + prev_pos + 1)
        token_match = block == prev_token
        output_bin_counts = output_bin_counts + token_match.to(tl.int32)
    output_bin_mask = output_bin_counts > 0

    # Apply repetition penalties.
    if use_rep_penalty:
        packed_block = block_idx * BLOCK_SIZE // 32 + tl.arange(0, BLOCK_SIZE // 32)
        packed_mask = tl.load(
            prompt_bin_mask_ptr + req_state_idx * prompt_bin_mask_stride + packed_block,
            mask=packed_block < tl.cdiv(vocab_size, 32),
            other=0,
        )
        prompt_bin_mask = (packed_mask[:, None] >> (tl.arange(0, 32)[None, :])) & 1
        prompt_bin_mask = prompt_bin_mask.to(tl.int1)
        prompt_bin_mask = prompt_bin_mask.reshape(BLOCK_SIZE)

        # If token appears in prompt or output, apply, otherwise use 1.0 for no-op.
        scale = tl.where(prompt_bin_mask | output_bin_mask, rep_penalty, 1.0)
        # If logits are positive, divide by penalty, otherwise multiply by penalty.
        logits *= tl.where(logits > 0, 1.0 / scale, scale)

    # Apply frequency penalties.
    logits -= freq_penalty * output_bin_counts
    # Apply presence penalties.
    logits -= pres_penalty * output_bin_mask
    # Store back to logits.
    tl.store(logits_ptr + token_idx * logits_stride + block, logits, mask=mask)


def apply_penalties(
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    token_ids: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    repetition_penalty: torch.Tensor,
    frequency_penalty: torch.Tensor,
    presence_penalty: torch.Tensor,
    prompt_bin_mask: torch.Tensor,
    output_bin_counts: torch.Tensor,
) -> None:
    num_tokens, vocab_size = logits.shape
    BLOCK_SIZE = 8192
    num_blocks = triton.cdiv(vocab_size, BLOCK_SIZE)
    _penalties_kernel[(num_tokens, num_blocks)](
        logits,
        logits.stride(0),
        expanded_idx_mapping,
        token_ids,
        expanded_local_pos,
        repetition_penalty,
        frequency_penalty,
        presence_penalty,
        prompt_bin_mask,
        prompt_bin_mask.stride(0),
        output_bin_counts,
        output_bin_counts.stride(0),
        vocab_size,
        BLOCK_SIZE=BLOCK_SIZE,
    )


@triton.jit
def _bincount_kernel(
    expanded_idx_mapping_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    prompt_len_ptr,
    prefill_len_ptr,
    prompt_bin_mask_ptr,
    prompt_bin_mask_stride,
    output_bin_counts_ptr,
    output_bin_counts_stride,
    BLOCK_SIZE: tl.constexpr,
):
    token_idx = tl.program_id(0)
    block_idx = tl.program_id(1)
    req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx)

    prefill_len = tl.load(prefill_len_ptr + req_state_idx)
    if block_idx * BLOCK_SIZE >= prefill_len:
        return

    prompt_len = tl.load(prompt_len_ptr + req_state_idx)
    block = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    if block_idx * BLOCK_SIZE < prompt_len:
        mask = block < prompt_len
        prompt_tokens = tl.load(
            all_token_ids_ptr + req_state_idx * all_token_ids_stride + block, mask=mask
        )
        idx = prompt_tokens // 32
        bit_idx = prompt_tokens % 32
        bit = tl.full((BLOCK_SIZE,), 1, tl.int32) << bit_idx
        tl.atomic_or(
            prompt_bin_mask_ptr + req_state_idx * prompt_bin_mask_stride + idx,
            bit,
            mask=mask,
        )

    if (block_idx + 1) * BLOCK_SIZE >= prompt_len:
        mask = block < prefill_len
        mask &= block >= prompt_len
        output_tokens = tl.load(
            all_token_ids_ptr + req_state_idx * all_token_ids_stride + block, mask=mask
        )
        tl.atomic_add(
            output_bin_counts_ptr
            + req_state_idx * output_bin_counts_stride
            + output_tokens,
            1,
            mask=mask,
        )


def bincount(
    expanded_idx_mapping: torch.Tensor,
    all_token_ids: torch.Tensor,
    prompt_len: torch.Tensor,
    prefill_len: torch.Tensor,
    prompt_bin_mask: torch.Tensor,
    output_bin_counts: torch.Tensor,
    max_prefill_len: int,
) -> None:
    # Use index_fill_ instead of `tensor[idx] = 0` to avoid sync.
    idx_long = expanded_idx_mapping.long()
    prompt_bin_mask.index_fill_(0, idx_long, 0)
    output_bin_counts.index_fill_(0, idx_long, 0)
    num_tokens = expanded_idx_mapping.shape[0]
    BLOCK_SIZE = 1024
    num_blocks = triton.cdiv(max_prefill_len, BLOCK_SIZE)
    _bincount_kernel[(num_tokens, num_blocks)](
        expanded_idx_mapping,
        all_token_ids,
        all_token_ids.stride(0),
        prompt_len,
        prefill_len,
        prompt_bin_mask,
        prompt_bin_mask.stride(0),
        output_bin_counts,
        output_bin_counts.stride(0),
        BLOCK_SIZE=BLOCK_SIZE,
    )


def use_penalty(sampling_params: SamplingParams) -> bool:
    return (
        sampling_params.repetition_penalty != 1.0
        or sampling_params.frequency_penalty != 0.0
        or sampling_params.presence_penalty != 0.0
    )


@triton.jit
def _rwkv_penalty_step(penalties, columns, token, decay, frequency, presence):
    seen = (penalties != 0) | (penalties.to(tl.int32, bitcast=True) < 0)
    sampled = columns == token
    # Keep presence fixed and decay only the accumulated frequency penalty.
    decayed = tl.fma(penalties, decay, (1.0 - decay) * presence)
    base = tl.where(seen, decayed, tl.where(sampled, presence, 0.0))
    updated = base + tl.where(sampled, frequency, 0.0)
    # Rapid-Sampling marks seen tokens with negative zero when penalties cancel.
    bits = updated.to(tl.uint32, bitcast=True)
    history = tl.where((seen | sampled) & (updated == 0), 0x80000000, 0).to(tl.uint32)
    return (bits | history).to(tl.float32, bitcast=True)


@triton.jit
def _rwkv_advance(
    Penalties,
    Decays,
    Frequencies,
    Presences,
    Slots,
    Tokens,
    Counts,
    Starts,
    TokenStride,
    Vocab,
    Block: tl.constexpr,
    RowsAreSlots: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(Slots + row)
    count = tl.load(Counts + row)
    if slot < 0 or count == 0:
        return
    decay = tl.load(Decays + slot)
    frequency = tl.load(Frequencies + slot)
    presence = tl.load(Presences + slot)
    if frequency == 0 and presence == 0:
        return
    cols = tl.program_id(1) * Block + tl.arange(0, Block)
    ptr = Penalties + slot.to(tl.int64) * Vocab + cols
    penalties = tl.load(ptr, cols < Vocab, other=0.0)
    token_row = slot if RowsAreSlots else row
    start = 0 if Starts is None else tl.load(Starts + row)
    for i in range(count):
        token = tl.load(Tokens + token_row.to(tl.int64) * TokenStride + start + i)
        penalties = _rwkv_penalty_step(
            penalties, cols, token, decay, frequency, presence
        )
    tl.store(ptr, penalties, cols < Vocab)


@triton.jit
def _rwkv_apply(
    Logits,
    Penalties,
    Decays,
    Frequencies,
    Presences,
    Slots,
    Tokens,
    LocalPos,
    LogitStride,
    Vocab,
    Block: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(Slots + row)
    frequency = tl.load(Frequencies + slot)
    presence = tl.load(Presences + slot)
    if frequency == 0 and presence == 0:
        return
    decay = tl.load(Decays + slot)
    cols = tl.program_id(1) * Block + tl.arange(0, Block)
    penalties = tl.load(
        Penalties + slot.to(tl.int64) * Vocab + cols, cols < Vocab, other=0.0
    )
    depth = tl.load(LocalPos + row)
    for i in range(depth):
        token = tl.load(Tokens + row - depth + i + 1)
        penalties = _rwkv_penalty_step(
            penalties, cols, token, decay, frequency, presence
        )
    ptr = Logits + row.to(tl.int64) * LogitStride + cols
    logits = tl.load(ptr, cols < Vocab, other=0.0).to(tl.float32)
    tl.store(ptr, logits - penalties, cols < Vocab)
