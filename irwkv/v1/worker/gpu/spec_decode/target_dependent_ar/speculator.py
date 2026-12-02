# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from irwkv.triton_utils import tl, triton
from irwkv.v1.worker.gpu.input_batch import InputBatch


@triton.jit
def _prepare_prefill_inputs(
    Out,
    Last,
    Lengths,
    Input,
    Cu,
    Slots,
    SeqLens,
    AllTokens,
    AllTokensStride,
    Sampled,
    SampledStride,
    NumSampled,
    NumRejected,
    Block: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(Slots + row)
    start = tl.load(Cu + row)
    end = tl.load(Cu + row + 1) - tl.load(NumRejected + row)
    accepted = end - start
    count = tl.load(NumSampled + row)
    if count > 0:
        next_token = tl.load(Sampled + row.to(tl.int64) * SampledStride + count - 1)
    else:
        seq_len = tl.load(SeqLens + row)
        next_token = tl.load(
            AllTokens
            + slot.to(tl.int64) * AllTokensStride
            + tl.minimum(seq_len, AllTokensStride - 1)
        ).to(tl.int64)

    # Shift the target input by one. The accepted prefix ends in the bonus
    # token (or the next prompt token during chunked prefill).
    for offset in range(tl.cdiv(accepted - 1, Block)):
        lanes = offset * Block + tl.arange(0, Block)
        token = tl.load(Input + start + lanes + 1, lanes < accepted - 1, other=0)
        tl.store(Out + start + lanes, token, lanes < accepted - 1)
    tl.store(Out + end - 1, next_token)
    tl.store(Last + row, end - 1)
    tl.store(Lengths + row, accepted)


def prepare_prefill_inputs(
    draft_ids: torch.Tensor,
    last_token_indices: torch.Tensor,
    accepted_lens: torch.Tensor,
    input_batch: InputBatch,
    all_token_ids: torch.Tensor,
    sampled: torch.Tensor,
    num_sampled: torch.Tensor,
    num_rejected: torch.Tensor,
) -> None:
    _prepare_prefill_inputs[(input_batch.num_reqs,)](
        draft_ids,
        last_token_indices,
        accepted_lens,
        input_batch.input_ids,
        input_batch.query_start_loc,
        input_batch.idx_mapping,
        input_batch.seq_lens,
        all_token_ids,
        all_token_ids.stride(0),
        sampled,
        sampled.stride(0),
        num_sampled,
        num_rejected,
        256,
    )
