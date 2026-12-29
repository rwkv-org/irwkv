# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterator

import numpy as np
import torch

from irwkv.triton_utils import tl, triton
from irwkv.v1.outputs import LogprobsTensors
from irwkv.v1.worker.gpu.input_batch import InputBatch, get_num_sampled_and_rejected
from irwkv.v1.worker.gpu.metrics.logits import get_num_nans
from irwkv.v1.worker.gpu.sample.logprob import compute_topk_scores
from irwkv.v1.worker.gpu.sample.output import SamplerOutput, SamplingMaskTensors
from irwkv.v1.worker.gpu.sample.sampler import RawGrammarLogits, Sampler
from irwkv.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample

MAX_CHUNK_BYTES = 2**30
_FP32_BYTES = 4


def get_max_chunk_logits(vocab_size: int) -> int:
    """Largest number of logits rows one verification chunk may hold."""
    return max(1, MAX_CHUNK_BYTES // (vocab_size * _FP32_BYTES))


def _iter_request_chunks(
    cu_num_logits: np.ndarray, max_chunk_logits: int
) -> Iterator[tuple[int, int]]:
    """Yield maximally packed request ranges without splitting requests."""
    assert max_chunk_logits > 0
    num_reqs = cu_num_logits.size - 1
    start = 0
    while start < num_reqs:
        max_logit = int(cu_num_logits[start]) + max_chunk_logits
        end = int(np.searchsorted(cu_num_logits, max_logit, side="right") - 1)
        end = min(num_reqs, max(start + 1, end))
        yield start, end
        start = end


@triton.jit
def _flatten_sampled_kernel(
    # [num_logits]
    flat_sampled_ptr,
    # [num_reqs, num_speculative_steps + 1]
    sampled_ptr,
    sampled_stride,
    # [num_reqs]
    num_sampled_ptr,
    # [num_reqs + 1]
    cu_num_logits_ptr,
):
    req_idx = tl.program_id(0)
    start_idx = tl.load(cu_num_logits_ptr + req_idx)
    num_sampled = tl.load(num_sampled_ptr + req_idx)
    for i in range(num_sampled):
        token_id = tl.load(sampled_ptr + req_idx * sampled_stride + i)
        tl.store(flat_sampled_ptr + start_idx + i, token_id)


@triton.jit
def _gather_draft_sampled_kernel(
    # [num_logits]
    draft_sampled_ptr,
    # [num_logits]
    pos_ptr,
    # [num_tokens]
    input_ids_ptr,
    # [num_tokens]
    positions_ptr,
    # [num_logits]
    logits_indices_ptr,
    # [num_logits]
    expanded_idx_mapping_ptr,
    # [num_logits]
    expanded_local_pos_ptr,
    # [max_num_reqs]
    prefill_len_ptr,
    num_logits,
    BLOCK_SIZE: tl.constexpr,
):
    block = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block < num_logits
    token_idx = tl.load(logits_indices_ptr + block, mask=mask)
    token_id = tl.load(input_ids_ptr + token_idx, mask=mask)
    pos = tl.load(positions_ptr + token_idx, mask=mask)
    req_state_idx = tl.load(expanded_idx_mapping_ptr + block, mask=mask)
    local_pos = tl.load(expanded_local_pos_ptr + block, mask=mask)
    prefill_len = tl.load(prefill_len_ptr + req_state_idx, mask=mask)
    # Drafts are only proposed after sampling past the prefill, so any draft
    # slots in a step starting within the prefill are placeholders (e.g. the
    # padded first step after a P/D remote KV load).
    is_placeholder = (local_pos > 0) & (pos - local_pos < prefill_len)
    token_id = tl.where(is_placeholder, -1, token_id)
    tl.store(draft_sampled_ptr + block, token_id, mask=mask)
    tl.store(pos_ptr + block, pos, mask=mask)


def gather_draft_sampled(
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    logits_indices: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    prefill_len: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather the input token and position of each logits row.

    Draft rows of requests that have not yet sampled past their prefill are
    set to -1 so that the rejection kernels reject them.
    """
    num_logits = logits_indices.shape[0]
    draft_sampled = input_ids.new_empty(num_logits)
    pos = positions.new_empty(num_logits)
    BLOCK_SIZE = 1024
    _gather_draft_sampled_kernel[(triton.cdiv(num_logits, BLOCK_SIZE),)](
        draft_sampled,
        pos,
        input_ids,
        positions,
        logits_indices,
        expanded_idx_mapping,
        expanded_local_pos,
        prefill_len,
        num_logits,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return draft_sampled, pos


class RejectionSampler:
    def __init__(self, sampler: Sampler, num_drafts: int) -> None:
        self.sampler = sampler
        self.num_drafts = num_drafts

    def __call__(
        self,
        logits: torch.Tensor,
        batch: InputBatch,
        draft_logits: torch.Tensor | None,
        *,
        raw_grammar: RawGrammarLogits | None = None,
    ) -> SamplerOutput:
        sampler = self.sampler
        states = sampler.sampling_states
        num_nans = get_num_nans(logits) if sampler.compute_nans else None
        inputs, positions = gather_draft_sampled(
            batch.input_ids,
            batch.positions,
            batch.logits_indices,
            batch.expanded_idx_mapping,
            batch.expanded_local_pos,
            sampler.req_states.prefill_len.gpu,
        )
        dims = sampler.get_logprobs_dims(batch.idx_mapping_np)
        max_kept = (
            int(states.top_k.np[batch.idx_mapping_np].max())
            if sampler.return_sampling_mask
            else None
        )
        sampled_chunks, count_chunks, logprob_chunks, mask_chunks = [], [], [], []
        boundaries = batch.cu_num_logits_np
        upper_bounds = batch.seq_lens_cpu_upper_bound.numpy()
        for start, end in _iter_request_chunks(
            boundaries, get_max_chunk_logits(logits.shape[1])
        ):
            lo, hi = int(boundaries[start]), int(boundaries[end])
            cu = batch.cu_num_logits[start : end + 1] - lo
            slots = batch.expanded_idx_mapping[lo:hi]
            local_pos = batch.expanded_local_pos[lo:hi]
            idx = batch.idx_mapping[start:end]
            raw = logits[lo:hi]
            processed = sampler.apply_sampling_params(
                raw,
                slots,
                idx,
                batch.idx_mapping_np[start:end],
                positions[lo:hi],
                inputs[lo:hi],
                local_pos,
                upper_bounds[start:end],
            )
            sampled, counts = rejection_sample(
                processed,
                draft_logits,
                inputs[lo:hi],
                cu,
                positions[lo:hi],
                idx,
                slots,
                local_pos,
                states.temperature.gpu,
                states.seeds.gpu,
                self.num_drafts,
                use_fp64=sampler.use_fp64_gumbel,
            )
            if dims is not None:
                flat = sampled.new_zeros(hi - lo)
                _flatten_sampled_kernel[(end - start,)](
                    flat, sampled, sampled.stride(0), counts, cu, num_warps=1
                )
                top_k, token_ids_count = dims
                mode = sampler.logprobs_mode
                if raw_grammar is not None:
                    raw = raw_grammar.restore(raw, offset=lo)
                logprob_chunks.append(
                    compute_topk_scores(
                        processed if mode.startswith("processed") else raw,
                        top_k,
                        flat,
                        (boundaries[start : end + 1] - lo).tolist(),
                        logprob_token_ids_state=sampler.logprob_token_ids_state,
                        expanded_idx_mapping=slots,
                        max_per_req_token_ids=token_ids_count,
                        logits_mode=mode.endswith("_logits"),
                    )
                )
            if max_kept is not None:
                mask_chunks.append(
                    SamplingMaskTensors.from_logits(
                        processed,
                        cu,
                        counts,
                        max_kept,
                        self.num_drafts + 1,
                    )
                )
            del processed
            sampled_chunks.append(sampled)
            count_chunks.append(counts)

        output = (
            sampled_chunks[0] if len(sampled_chunks) == 1 else torch.cat(sampled_chunks)
        )
        counts = count_chunks[0] if len(count_chunks) == 1 else torch.cat(count_chunks)
        counts, rejected = get_num_sampled_and_rejected(
            counts,
            batch.seq_lens,
            batch.cu_num_logits,
            batch.idx_mapping,
            sampler.req_states.prefill_len.gpu,
        )
        logprobs = None
        if logprob_chunks:
            logprobs = (
                logprob_chunks[0]
                if len(logprob_chunks) == 1
                else LogprobsTensors.cat(
                    logprob_chunks, cu_num_generated_tokens=boundaries.tolist()
                )
            )
        masks = None
        if mask_chunks:
            masks = (
                mask_chunks[0]
                if len(mask_chunks) == 1
                else SamplingMaskTensors.cat(mask_chunks)
            )
        return SamplerOutput(
            sampled_token_ids=output,
            logprobs_tensors=logprobs,
            num_nans=num_nans,
            num_sampled=counts,
            num_rejected=rejected,
            sampling_mask_tensors=masks,
        )
