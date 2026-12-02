# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from irwkv.triton_utils import tl, triton


@triton.jit
def _expert_offsets(
    Ids,
    Cursors,
    Padded,
    Size: tl.constexpr,
    Experts: tl.constexpr,
    Bins: tl.constexpr,
    Block: tl.constexpr,
):
    bins = tl.arange(0, Bins)
    lanes = tl.arange(0, 1024)
    counts = tl.full((Bins,), 0, tl.int32)
    for start in range(tl.cdiv(Size, 1024)):
        ids = tl.load(
            Ids + start * 1024 + lanes, start * 1024 + lanes < Size, other=-1
        ).to(tl.int32)
        ids = tl.where(ids < Experts, ids, -1)
        counts += tl.histogram(ids, Bins)
    blocks = tl.cdiv(counts, Block)
    offsets = (tl.cumsum(blocks) - blocks) * Block
    tl.store(Cursors + bins, offsets, bins < Experts)
    tl.store(Padded, tl.sum(blocks, 0) * Block)


@triton.jit
def _assign_tokens(
    Ids,
    Cursors,
    Sorted,
    BlockExperts,
    Size: tl.constexpr,
    Experts: tl.constexpr,
    Block: tl.constexpr,
    Tile: tl.constexpr,
):
    routes = tl.program_id(0) * Tile + tl.arange(0, Tile)
    expert = tl.load(Ids + routes, routes < Size, other=-1).to(tl.int32)
    valid = (expert >= 0) & (expert < Experts)
    offset = tl.atomic_add(Cursors + expert, 1, valid, sem="relaxed")
    tl.store(Sorted + offset, routes, valid)
    tl.store(BlockExperts + offset // Block, expert, valid & (offset % Block == 0))


def moe_align_block_size_triton(
    topk_ids: torch.Tensor, num_experts: int, block_size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Group flattened token routes by expert and pad each group to a tile."""
    size = topk_ids.numel()
    capacity = min(size, num_experts) * (block_size - 1) + size
    capacity = triton.cdiv(capacity, block_size) * block_size
    sorted_ids = topk_ids.new_full((capacity,), size, dtype=torch.int32)
    expert_ids = topk_ids.new_empty((capacity // block_size,), dtype=torch.int32)
    padded = topk_ids.new_empty((), dtype=torch.int32)
    cursors = topk_ids.new_empty((num_experts,), dtype=torch.int32)
    with torch.accelerator.device_index(topk_ids.device.index):
        _expert_offsets[(1,)](
            topk_ids,
            cursors,
            padded,
            size,
            num_experts,
            triton.next_power_of_2(num_experts),
            block_size,
        )
        _assign_tokens[(triton.cdiv(size, 256),)](
            topk_ids,
            cursors,
            sorted_ids,
            expert_ids,
            size,
            num_experts,
            block_size,
            256,
        )
    return sorted_ids, expert_ids, padded


@triton.jit
def fused_moe_kernel(
    A,
    B,
    C,
    AScale,
    BScale,
    RouteWeights,
    Sorted,
    Experts,
    Padded,
    Routes: tl.constexpr,
    NumExperts: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    InputTopK: tl.constexpr,
    Naive: tl.constexpr,
    FP8: tl.constexpr,
    SCALE_EXPERT_STRIDE: tl.constexpr,
    SCALE_CHANNEL_STRIDE: tl.constexpr,
    RELU2: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    M: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    tile = tl.program_id(0)
    if Naive:
        expert = tl.load(Sorted + tile).to(tl.int32)
        routes = tl.where(tl.arange(0, M) == 0, tile, Routes)
    else:
        if tile * M >= tl.load(Padded):
            return
        expert = tl.load(Experts + tile)
        routes = tl.load(Sorted + tile * M + tl.arange(0, M))
    valid = routes < Routes
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    if expert < 0 or expert >= NumExperts:
        tl.store(
            C + routes[:, None] * N + cols[None, :],
            0,
            valid[:, None] & (cols[None, :] < N),
        )
        return
    rows = routes // InputTopK
    k = tl.arange(0, BK)
    acc = tl.full((M, BN), 0, tl.float32)
    for start in range(tl.cdiv(K, BK)):
        channels = start * BK + k
        a = tl.load(
            A + rows[:, None] * K + channels[None, :],
            valid[:, None] & (channels[None, :] < K),
            other=0.0,
        )
        b = tl.load(
            B + (expert.to(tl.int64) * N + cols[None, :]) * K + channels[:, None],
            (cols[None, :] < N) & (channels[:, None] < K),
            other=0.0,
        )
        acc = tl.dot(a, b, acc)
    if FP8:
        a_scale = tl.load(AScale + rows, valid, other=0)
        b_scale = tl.load(
            BScale + expert * SCALE_EXPERT_STRIDE + cols * SCALE_CHANNEL_STRIDE,
            cols < N,
            other=0.0,
        )
        acc = acc * a_scale[:, None] * b_scale[None, :]
    rounded = acc.to(tl.bfloat16).to(tl.float32)
    if RELU2:
        positive = tl.maximum(rounded, 0.0)
        acc = positive * positive
    if MUL_ROUTED_WEIGHT:
        weights = tl.load(RouteWeights + routes, valid, other=0)
        acc = rounded * weights[:, None]
    tl.store(
        C + routes[:, None] * N + cols[None, :],
        acc,
        valid[:, None] & (cols[None, :] < N),
    )


@triton.jit
def _quantize_rows(X, Quantized, Scales, Width: tl.constexpr, Block: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, Block)
    x = tl.load(X + row * Width + cols, cols < Width, other=0).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(x), 0), 1e-12) / 448.0
    tl.store(Scales + row, scale)
    tl.store(Quantized + row * Width + cols, x / scale, cols < Width)


@triton.jit
def _moe_sum(
    X,
    Out,
    TopkIds,
    NumExperts: tl.constexpr,
    Width: tl.constexpr,
    TopK: tl.constexpr,
    Routes: tl.constexpr,
    Block: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.program_id(1) * Block + tl.arange(0, Block)
    experts = tl.arange(0, Routes)
    route = tl.load(TopkIds + row * TopK + experts, experts < TopK, other=-1)
    valid = (route >= 0) & (route < NumExperts)
    x = tl.load(
        X + (row * TopK + experts[:, None]) * Width + cols[None, :],
        valid[:, None] & (cols[None, :] < Width),
        other=0,
    )
    tl.store(Out + row * Width + cols, tl.sum(x.to(tl.float32), 0), cols < Width)


def _quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    quantized = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scales = x.new_empty((x.shape[0],), dtype=torch.float32)
    _quantize_rows[(x.shape[0],)](
        x, quantized, scales, x.shape[1], triton.next_power_of_2(x.shape[1])
    )
    return quantized, scales


def fused_moe(
    hidden_states: torch.Tensor,
    up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    use_fp8_w8a8: bool = False,
    a_scale: torch.Tensor | None = None,
    up_scale: torch.Tensor | None = None,
    down_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run a non-gated routed MLP with squared ReLU and per-channel FP8 scales."""
    num_tokens, top_k = topk_ids.shape
    num_experts, intermediate, hidden = up_proj.shape
    if num_tokens == 0:
        return hidden_states.new_empty((0, hidden))

    num_routes = num_tokens * top_k
    if num_routes > 512 and intermediate >= 128:
        block_m, block_n, num_stages = (32 if num_routes < 4096 else 64), 128, 4
    else:
        block_m, block_n, num_stages = 16, 64, 3
    block_k = 64
    up_expert_stride = 0 if up_scale is None else up_scale.stride(0)
    down_expert_stride = 0 if down_scale is None else down_scale.stride(0)
    up_channel_stride = (
        up_scale.stride(1)
        if up_scale is not None and up_scale.numel() > num_experts
        else 0
    )
    down_channel_stride = (
        down_scale.stride(1)
        if down_scale is not None and down_scale.numel() > num_experts
        else 0
    )
    naive_block_assignment = num_routes <= 64
    if naive_block_assignment:
        sorted_ids = expert_ids = padded = topk_ids
        num_blocks = num_routes
    else:
        sorted_ids, expert_ids, padded = moe_align_block_size_triton(
            topk_ids, num_experts, block_m
        )
        num_blocks = expert_ids.numel()

    with torch.accelerator.device_index(hidden_states.device.index):
        if use_fp8_w8a8 and a_scale is None:
            hidden_states, a_scale = _quantize(hidden_states)
        activated = hidden_states.new_empty(
            (num_routes, intermediate), dtype=torch.bfloat16
        )
        fused_moe_kernel[(num_blocks, triton.cdiv(intermediate, block_n))](
            hidden_states,
            up_proj,
            activated,
            a_scale,
            up_scale,
            topk_weights,
            sorted_ids,
            expert_ids,
            padded,
            num_routes,
            num_experts,
            intermediate,
            hidden,
            top_k,
            naive_block_assignment,
            use_fp8_w8a8,
            up_expert_stride,
            up_channel_stride,
            True,
            False,
            block_m,
            block_n,
            block_k,
            num_warps=4,
            num_stages=num_stages,
        )
        down_a_scale = None
        if use_fp8_w8a8:
            activated, down_a_scale = _quantize(activated)
        routed = hidden_states.new_empty((num_routes, hidden), dtype=torch.bfloat16)
        fused_moe_kernel[(num_blocks, triton.cdiv(hidden, block_n))](
            activated,
            down_proj,
            routed,
            down_a_scale,
            down_scale,
            topk_weights,
            sorted_ids,
            expert_ids,
            padded,
            num_routes,
            num_experts,
            hidden,
            intermediate,
            1,
            naive_block_assignment,
            use_fp8_w8a8,
            down_expert_stride,
            down_channel_stride,
            False,
            True,
            block_m,
            block_n,
            block_k,
            num_warps=4,
            num_stages=num_stages,
        )
        out = routed.new_empty((num_tokens, hidden), dtype=torch.bfloat16)
        _moe_sum[(num_tokens, triton.cdiv(hidden, 128))](
            routed,
            out,
            topk_ids,
            num_experts,
            hidden,
            top_k,
            triton.next_power_of_2(top_k),
            128,
        )
    return out
