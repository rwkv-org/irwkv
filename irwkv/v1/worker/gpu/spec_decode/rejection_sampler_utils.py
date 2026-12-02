# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from irwkv.triton_utils import tl, tldevice, triton
from irwkv.v1.worker.gpu.sample.gumbel import (
    gumbel_noised_argmax,
    murmur3_uniform32,
)


@triton.jit(do_not_specialize=["Rows"])
def _local_stats(
    Target,
    Draft,
    Stats,
    Slots,
    Depth,
    Temperature,
    Rows,
    TargetStride: tl.constexpr,
    DraftRow: tl.constexpr,
    DraftStep: tl.constexpr,
    Vocab: tl.constexpr,
    Blocks: tl.constexpr,
    Block: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if tl.load(Depth + row + 1, row + 1 < Rows, 0) == 0:
        # The bonus row is drawn directly from the target.
        return
    part = tl.program_id(1)
    cols = part * Block + tl.arange(0, Block)
    logits = tl.load(Target + row * TargetStride + cols, cols < Vocab, -float("inf"))
    logits = logits.to(tl.float32)
    logits = tl.where(logits == logits, logits, -float("inf"))
    peak = tl.max(logits, 0)
    ptr = Stats + (row * Blocks + part) * 5
    tl.store(ptr, peak)
    slot = tl.load(Slots + row).to(tl.int64)
    temp = tl.load(Temperature + slot)
    if temp == 0:
        tl.store(ptr + 2, part * Block + tl.argmax(logits, 0))
    else:
        total = tl.sum(tl.exp(logits - tl.where(peak == -float("inf"), 0.0, peak)), 0)
        tl.store(ptr + 1, total)
        if Draft is not None:
            depth = tl.load(Depth + row)
            proposal = tl.load(
                Draft + slot * DraftRow + depth * DraftStep + cols,
                cols < Vocab,
                -float("inf"),
            )
            qmax = tl.max(proposal, 0)
            qsum = tl.sum(
                tl.exp(proposal - tl.where(qmax == -float("inf"), 0.0, qmax)), 0
            )
            tl.store(ptr + 3, qmax)
            tl.store(ptr + 4, qsum)


@triton.jit
def _logsumexp(Stats, parts, valid):
    peaks = tl.load(Stats + parts * 5, valid, -float("inf"))
    sums = tl.load(Stats + parts * 5 + 1, valid, 0.0)
    peak = tl.max(peaks, 0)
    shift = tl.where(peak == -float("inf"), 0.0, peak)
    return shift + tl.log(tl.sum(tl.exp(peaks - shift) * sums, 0))


@triton.jit
def _verify(
    Target,
    Draft,
    Stats,
    Inputs,
    Positions,
    Indptr,
    Slots,
    Temperature,
    Seeds,
    Out,
    Accepted,
    Norms,
    TargetStride: tl.constexpr,
    DraftRow: tl.constexpr,
    DraftStep: tl.constexpr,
    Width: tl.constexpr,
    Blocks: tl.constexpr,
    Parts: tl.constexpr,
    Vocab: tl.constexpr,
):
    row = tl.program_id(0)
    start = tl.load(Indptr + row).to(tl.int64)
    end = tl.load(Indptr + row + 1).to(tl.int64)
    slot = tl.load(Slots + row).to(tl.int64)
    greedy = tl.load(Temperature + slot) == 0.0
    seed = tl.load(Seeds + slot)
    steps = end - start - 1
    parts = tl.arange(0, Parts)
    accepted = tl.full((), 0, tl.int32)
    pnorm = 0.0
    qnorm = 0.0
    rejecting = True
    for step in range(steps):
        if rejecting:
            logit_row = start + step
            draft = tl.load(Inputs + logit_row + 1).to(tl.int64)
            valid = (draft >= 0) & (draft < Vocab)
            stats = Stats + logit_row * Blocks * 5
            if greedy:
                peaks = tl.load(stats + parts * 5, parts < Blocks, -float("inf"))
                part = tl.argmax(peaks, 0)
                target = tl.load(stats + part * 5 + 2).to(tl.int64)
                keep = valid & (target == draft)
            else:
                pnorm = _logsumexp(stats, parts, parts < Blocks)
                pos = tl.load(Positions + logit_row)
                offset = tl.full((), 0xFFFFFFFF, tl.uint32)
                logu = tl.log(murmur3_uniform32(seed, pos, offset))
                logp = (
                    tl.load(
                        Target + logit_row * TargetStride + draft, valid, -float("inf")
                    )
                    - pnorm
                )
                logq = 0.0
                if Draft is not None:
                    qnorm = _logsumexp(stats + 3, parts, parts < Blocks)
                    logq = (
                        tl.load(
                            Draft + slot * DraftRow + step * DraftStep + draft,
                            valid,
                            -float("inf"),
                        )
                        - qnorm
                    )
                keep = valid & (logp >= logu + logq)
                target = draft
            tl.store(Out + row * Width + step, tl.where(keep, draft, target))
            accepted += keep.to(tl.int32)
            rejecting = keep
    tl.store(Accepted + row, accepted)
    tl.store(Norms + 2 * row, pnorm)
    tl.store(Norms + 2 * row + 1, qnorm)


@triton.jit
def _resample(
    Target,
    Draft,
    Inputs,
    Positions,
    Indptr,
    Slots,
    Temperature,
    Seeds,
    Accepted,
    Norms,
    PartialValue,
    PartialIndex,
    TargetStride: tl.constexpr,
    DraftRow: tl.constexpr,
    DraftStep: tl.constexpr,
    Vocab: tl.constexpr,
    Blocks: tl.constexpr,
    Block: tl.constexpr,
    UseFP64: tl.constexpr,
):
    row = tl.program_id(0)
    part = tl.program_id(1)
    start = tl.load(Indptr + row).to(tl.int64)
    end = tl.load(Indptr + row + 1).to(tl.int64)
    depth = tl.load(Accepted + row)
    logit_row = start + depth
    bonus = logit_row == end - 1
    slot = tl.load(Slots + row).to(tl.int64)
    temp = tl.load(Temperature + slot)
    if temp == 0 and not bonus:
        return
    cols = part * Block + tl.arange(0, Block)
    mask = cols < Vocab
    logits = tl.load(Target + logit_row * TargetStride + cols, mask, -float("inf"))
    logits = logits.to(tl.float32)
    logits = tl.where(logits == logits, logits, -float("inf"))
    if not bonus:
        draft = tl.load(Inputs + logit_row + 1)
        if draft >= 0 and draft < Vocab:
            if Draft is None:
                logits = tl.where(cols == draft, -float("inf"), logits)
            else:
                p = logits - tl.load(Norms + 2 * row)
                q = tl.load(
                    Draft + slot * DraftRow + depth * DraftStep + cols,
                    mask,
                    -float("inf"),
                ) - tl.load(Norms + 2 * row + 1)
                # Stable log(max(p - q, 0)) in normalized log space.
                logits = tl.where(
                    p > q, p + tl.log(-tldevice.expm1(q - p)), -float("inf")
                )
    seed = tl.load(Seeds + slot)
    pos = tl.load(Positions + logit_row)
    value, index = gumbel_noised_argmax(
        logits, cols, mask, seed, pos, temp, USE_FP64=UseFP64, APPLY_TEMPERATURE=False
    )
    tl.store(PartialValue + row * Blocks + part, value)
    tl.store(PartialIndex + row * Blocks + part, part * Block + index)


@triton.jit
def _insert_resampled(
    Out,
    Accepted,
    Indptr,
    Slots,
    Temperature,
    Values,
    Indices,
    Width: tl.constexpr,
    Blocks: tl.constexpr,
    Parts: tl.constexpr,
):
    row = tl.program_id(0)
    count = tl.load(Accepted + row)
    steps = tl.load(Indptr + row + 1) - tl.load(Indptr + row) - 1
    slot = tl.load(Slots + row)
    if count == steps or tl.load(Temperature + slot) != 0.0:
        parts = tl.arange(0, Parts)
        scores = tl.load(Values + row * Blocks + parts, parts < Blocks, -float("inf"))
        part = tl.argmax(scores, 0)
        token = tl.load(Indices + row * Blocks + part)
        tl.store(Out + row * Width + count, token)
    tl.store(Accepted + row, count + 1)


def rejection_sample(
    target_logits: torch.Tensor,
    draft_logits: torch.Tensor | None,
    draft_sampled: torch.Tensor,
    cu_num_logits: torch.Tensor,
    pos: torch.Tensor,
    idx_mapping: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    temperature: torch.Tensor,
    seeds: torch.Tensor,
    num_speculative_steps: int,
    *,
    use_fp64: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Verify the draft prefix, then sample only its first rejection or bonus row."""
    rows, vocab = target_logits.shape
    requests = idx_mapping.numel()
    block = 4096
    blocks = triton.cdiv(vocab, block)
    parts = triton.next_power_of_2(blocks)
    draft_row, draft_step = (
        draft_logits.stride()[:2] if draft_logits is not None else (0, 0)
    )
    stats = target_logits.new_empty((rows, blocks, 5), dtype=torch.float32)
    out = idx_mapping.new_empty((requests, num_speculative_steps + 1))
    counts = idx_mapping.new_empty(requests, dtype=torch.int32)
    norms = target_logits.new_empty((requests, 2), dtype=torch.float32)
    values = target_logits.new_empty(
        (requests, blocks), dtype=torch.float64 if use_fp64 else torch.float32
    )
    indices = idx_mapping.new_empty((requests, blocks), dtype=torch.int32)
    width = out.shape[1]
    stride = target_logits.stride(0)
    _local_stats[(rows, blocks)](
        target_logits,
        draft_logits,
        stats,
        expanded_idx_mapping,
        expanded_local_pos,
        temperature,
        rows,
        stride,
        draft_row,
        draft_step,
        vocab,
        blocks,
        block,
    )
    _verify[(requests,)](
        target_logits,
        draft_logits,
        stats,
        draft_sampled,
        pos,
        cu_num_logits,
        idx_mapping,
        temperature,
        seeds,
        out,
        counts,
        norms,
        stride,
        draft_row,
        draft_step,
        width,
        blocks,
        parts,
        vocab,
        num_warps=1,
    )
    _resample[(requests, blocks)](
        target_logits,
        draft_logits,
        draft_sampled,
        pos,
        cu_num_logits,
        idx_mapping,
        temperature,
        seeds,
        counts,
        norms,
        values,
        indices,
        stride,
        draft_row,
        draft_step,
        vocab,
        blocks,
        block,
        use_fp64,
    )
    _insert_resampled[(requests,)](
        out,
        counts,
        cu_num_logits,
        idx_mapping,
        temperature,
        values,
        indices,
        width,
        blocks,
        parts,
        num_warps=1,
    )
    return out, counts
