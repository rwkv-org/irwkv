# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import lru_cache
from typing import TYPE_CHECKING, cast

import torch

if TYPE_CHECKING:
    from flashinfer.fused_moe import MoELayer
    from flashinfer.fused_moe.cutile.moe import Workspace


@lru_cache(maxsize=64)
def _get_moe_layer(
    device: torch.device,
    num_experts: int,
    top_k: int,
    intermediate_size: int,
    backend_key: str,
    hidden_size: int,
    token_capacity: int,
    _stream_handle: int,
) -> "MoELayer | None":
    # Scratch is sized by hidden width and token bucket and cannot be shared
    # by concurrent launches on separate streams.
    from flashinfer.fused_moe import (
        BackendOptions,
        CuTileBf16Config,
        CuTileFp8PerTensorBf16Config,
        CuTileNvfp4Bf16Config,
        ExecutionConfig,
        ExpertConfig,
        MoEConfig,
        MoELayer,
        QuantConfig,
        QuantFormat,
        ReLU2,
        RoutingConfig,
        SM12xNvfp4Bf16Config,
    )

    candidate: (
        CuTileBf16Config
        | CuTileFp8PerTensorBf16Config
        | CuTileNvfp4Bf16Config
        | SM12xNvfp4Bf16Config
    )
    if backend_key == "cutile_bf16":
        candidate = CuTileBf16Config()
        weight_format = QuantFormat.BF16
    elif backend_key == "cutile_fp8_per_tensor":
        candidate = CuTileFp8PerTensorBf16Config()
        weight_format = QuantFormat.FP8PerTensor
    else:
        candidate = (
            CuTileNvfp4Bf16Config()
            if backend_key == "cutile_nvfp4"
            else SM12xNvfp4Bf16Config()
        )
        weight_format = QuantFormat.NVFP4

    try:
        return MoELayer(
            MoEConfig(
                routing=RoutingConfig(num_experts=num_experts, top_k=top_k),
                quant=QuantConfig(weight=weight_format, activation=QuantFormat.BF16),
                experts=ExpertConfig(intermediate_size=intermediate_size),
                activation=ReLU2(),
                backend=BackendOptions(candidates=(candidate,)),
                execution=ExecutionConfig(tune_max_num_tokens=token_capacity),
            ),
            device=device,
        )
    except RuntimeError:
        if weight_format == QuantFormat.FP8PerTensor:
            return None
        raise


def _cutlass_fp8_moe(
    hidden_states: torch.Tensor,
    up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    up_scale: torch.Tensor,
    down_scale: torch.Tensor,
) -> torch.Tensor:
    from flashinfer.fused_moe import ActivationType, cutlass_fused_moe

    hidden = hidden_states.shape[1]
    x_absmax = hidden_states.float().abs().amax().clamp_min(1e-12)
    x_scale = (x_absmax / 448.0).reshape(())
    x_fp8 = (
        (hidden_states.float() / x_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    )
    # Estimate post-ReLU^2 dynamic range without host sync (CUDA-graph safe).
    act_scale = (
        (((x_absmax * up_scale.amax() * 448.0 * (hidden**0.5) * 0.25) ** 2) / 448.0)
        .clamp_min(1e-6)
        .reshape(())
    )
    return cutlass_fused_moe(
        x_fp8,
        topk_ids,
        topk_weights,
        up_proj,
        down_proj,
        output_dtype=torch.bfloat16,
        quant_scales=[
            (up_scale * x_scale).float(),
            act_scale.reciprocal().float(),
            (down_scale * act_scale).float(),
            x_scale.float(),
        ],
        activation_type=ActivationType.Relu2,
    )[0]


def _allocate_lora_workspace(
    device: torch.device,
    num_experts: int,
    top_k: int,
    token_capacity: int,
    block_size: int,
    _stream_handle: int,
) -> "Workspace":
    from flashinfer.fused_moe.cutile import moe

    return moe.allocate_workspace(
        num_tokens=token_capacity,
        hidden_size=0,
        intermediate_size=0,
        num_experts=num_experts,
        top_k=top_k,
        is_gated=False,
        block_sizes=(block_size,),
        device=device,
        allocate_activation_output=False,
    )


_get_lora_workspace = lru_cache(maxsize=64)(_allocate_lora_workspace)


def _cutile_lora_moe(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    weights: dict[str, torch.Tensor],
    precision: str,
    up_lora: tuple[torch.Tensor, torch.Tensor],
    down_lora: tuple[torch.Tensor, torch.Tensor],
    scaling: float,
    native_nvfp4_lora: bool,
) -> torch.Tensor:
    import flashrwkv2
    from flashinfer.fused_moe.cutile import fp8, moe

    tokens, hidden = hidden_states.shape
    top_k = topk_ids.shape[1]
    assignments = tokens * top_k
    experts, intermediate, _ = up_lora[1].shape
    stream = torch.cuda.current_stream(hidden_states.device)
    block_size = 16 if assignments <= 16 * experts else 32
    if precision != "nvfp4":
        scratch = torch.empty(
            assignments
            * (intermediate if native_nvfp4_lora else max(intermediate, hidden)),
            dtype=torch.float32,
            device=hidden_states.device,
        )
        config = moe.GemmConfig(tile_n=128, tile_k=128, occupancy=2)

        def project(key: str, k: int, rows: torch.Tensor, out: torch.Tensor) -> None:
            if precision == "fp8":
                fp8.grouped_gemm(
                    rows,
                    workspace.activation_out,
                    weights[key],
                    weights[f"{key}_scale"],
                    *routing,
                    out,
                    top_k=k,
                    block_size=block_size,
                    config=config,
                    activation_fp8=False,
                    block_scaled=False,
                    weight_fp4=False,
                )
            else:
                moe._grouped_gemm(
                    rows,
                    weights[key],
                    *routing,
                    out,
                    top_k=k,
                    block_size=block_size,
                    config=config,
                )

    if native_nvfp4_lora and precision == "nvfp4":
        from flashrwkv2 import cmix_grouped_nvfp4_layout, cmix_grouped_nvfp4_mm

        block_size = 16
        layout = cmix_grouped_nvfp4_layout(topk_ids.flatten(), experts)
        routing = layout[3], layout[4], layout[0][-1:]
    else:
        # Keep captured pointers in the graph pool across eager evictions.
        capturing = torch.cuda.is_current_stream_capturing()
        allocate = _allocate_lora_workspace if capturing else _get_lora_workspace
        workspace = allocate(
            hidden_states.device,
            experts,
            top_k,
            tokens if capturing else 1 << max(6, (tokens - 1).bit_length()),
            block_size,
            stream.cuda_stream,
        )
        routing = moe._permute(topk_ids, experts, block_size, workspace)

    if native_nvfp4_lora:
        if precision == "nvfp4":

            def pack(key: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                return (
                    weights[key],
                    weights[f"{key}_scale"].view(torch.uint8),
                    weights[f"{key}_global_scale"],
                )

            up = cmix_grouped_nvfp4_mm(hidden_states, pack("w1"), *layout, top_k=top_k)
        else:
            up = scratch[: assignments * intermediate].view(assignments, intermediate)
            project("w1", top_k, hidden_states, up)
        h = flashrwkv2.cmix_routed_lora_h(
            hidden_states, up_lora[0], *routing, block_size=block_size, top_k=top_k
        )
        activated = flashrwkv2.cmix_routed_lora_expand(
            h,
            up_lora[1],
            up,
            *routing,
            block_size=block_size,
            scaling=scaling,
            relu_squared=True,
        )
        h = flashrwkv2.cmix_routed_lora_h(
            activated, down_lora[0], *routing, block_size=block_size, top_k=1
        )
        if precision == "nvfp4":
            result = flashrwkv2.cmix_grouped_nvfp4_down(
                activated, up, pack("w2"), layout, h, down_lora[1], scaling
            )
        else:
            frozen = up.relu().square()
            tail = torch.empty(
                (assignments, hidden), dtype=torch.float32, device=up.device
            )

            def down(rows: torch.Tensor) -> torch.Tensor:
                high = rows.bfloat16()
                out = torch.empty_like(tail)
                project("w2", 1, high, out)
                project("w2", 1, (rows - high).bfloat16(), tail)
                return out.add_(tail)

            delta = flashrwkv2.cmix_routed_lora_expand(
                h,
                down_lora[1],
                down(activated - frozen),
                *routing,
                block_size=block_size,
                scaling=scaling,
                relu_squared=False,
            )
            result = down(frozen).add_(delta)
        return _combine_lora(result, topk_weights)

    x = hidden_states
    low = None
    for key, (a, b), k, relu_squared in (
        ("w1", up_lora, top_k, True),
        ("w2", down_lora, 1, False),
    ):
        if precision == "nvfp4":
            projected = flashrwkv2.infer_cmix_routed_lora_nvfp4(
                x,
                weights[key],
                weights[f"{key}_scale"],
                weights[f"{key}_global_scale"],
                a,
                b,
                *routing,
                block_size=block_size,
                top_k=k,
                scaling=scaling,
                relu_squared=relu_squared,
                fp32_output=not relu_squared,
                x_low=low,
                split_output=relu_squared,
            )
            if relu_squared:
                x, low = projected
            else:
                x = projected
            continue

        # Unsorted output keeps each route in its original token/top-k slot.
        base = scratch[: assignments * b.shape[1]].view(assignments, b.shape[1])

        if not relu_squared:
            high = x.bfloat16()
            low = (x - high).bfloat16()
            x = high
        project(key, k, x, base)
        if low is not None:
            tail = torch.empty_like(base)
            project(key, k, low, tail)
            base.add_(tail)
        x = flashrwkv2.infer_cmix_routed_lora_bf16(
            x,
            base,
            a,
            b,
            *routing,
            block_size=block_size,
            top_k=k,
            scaling=scaling,
            relu_squared=relu_squared,
            fp32_output=True,
        )

    return _combine_lora(x, topk_weights)


def _combine_lora(x: torch.Tensor, topk_weights: torch.Tensor) -> torch.Tensor:
    import cuda.tile as ct
    from flashinfer.fused_moe.cutile import moe
    from flashinfer.fused_moe.cutile.indexing import needs_int64_indexing

    tokens, top_k = topk_weights.shape
    hidden = x.shape[-1]
    stream = torch.cuda.current_stream(x.device)
    output = x.new_empty((tokens, hidden), dtype=torch.float32)
    tile_h = moe._combine_tile_h(tokens, hidden)
    ct.launch(
        stream,
        (tokens, (hidden + tile_h - 1) // tile_h),
        moe._combine_i64 if needs_int64_indexing(x, output) else moe._combine,
        (
            x.reshape(-1),
            topk_weights.reshape(-1),
            output.view(-1),
            top_k,
            hidden,
            tile_h,
        ),
    )
    return output


def fused_moe(
    hidden_states: torch.Tensor,
    up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    precision: str = "bf16",
    expert_weight_only: bool = False,
    native_nvfp4_lora: bool = False,
    up_scale: torch.Tensor | None = None,
    down_scale: torch.Tensor | None = None,
    up_global_scale: torch.Tensor | None = None,
    down_global_scale: torch.Tensor | None = None,
    up_proj_lora_a: torch.Tensor | None = None,
    up_proj_lora_b: torch.Tensor | None = None,
    down_proj_lora_a: torch.Tensor | None = None,
    down_proj_lora_b: torch.Tensor | None = None,
    expert_lora_scale: float = 1.0,
) -> torch.Tensor:
    """Run a routed MLP with squared ReLU on BF16 activations."""
    num_tokens, hidden = hidden_states.shape
    if num_tokens == 0:
        dtype = torch.float32 if up_proj_lora_a is not None else hidden_states.dtype
        return hidden_states.new_empty((0, hidden), dtype=dtype)

    topk_ids = topk_ids.to(dtype=torch.int32, memory_format=torch.contiguous_format)
    topk_weights = topk_weights.to(
        dtype=torch.float32, memory_format=torch.contiguous_format
    )
    if precision == "bf16" and not expert_weight_only:
        from flashinfer.fused_moe import ActivationType, cutlass_fused_moe

        return cutlass_fused_moe(
            hidden_states,
            topk_ids,
            topk_weights,
            up_proj,
            down_proj,
            output_dtype=torch.bfloat16,
            quant_scales=[],
            activation_type=ActivationType.Relu2,
        )[0]

    from flashinfer.fused_moe import MoEActivationPack, MoEWeightPack

    if precision == "bf16":
        backend_key = "cutile_bf16"
        weights = {"w1": up_proj.transpose(1, 2), "w2": down_proj.transpose(1, 2)}
    else:
        assert up_scale is not None and down_scale is not None
        weights = {
            "w1": up_proj,
            "w2": down_proj,
            "w1_scale": up_scale,
            "w2_scale": down_scale,
        }
        backend_key = "cutile_fp8_per_tensor"

    if precision == "nvfp4":
        assert up_global_scale is not None and down_global_scale is not None
        weights["w1_global_scale"] = up_global_scale
        weights["w2_global_scale"] = down_global_scale
        if expert_weight_only:
            backend_key = "cutile_nvfp4"
            # cuTile exposes the existing swizzled 128x4 scale tiles as a 5D view.
            for key in ("w1_scale", "w2_scale"):
                experts, rows, groups = weights[key].shape
                weights[key] = weights[key].view(
                    experts, rows // 128, groups // 4, 32, 16
                )
        else:
            backend_key = "sm12x_nvfp4_bf16"

    if up_proj_lora_a is not None:
        assert up_proj_lora_b is not None
        assert down_proj_lora_a is not None and down_proj_lora_b is not None
        return _cutile_lora_moe(
            hidden_states,
            topk_ids,
            topk_weights,
            weights,
            precision,
            (up_proj_lora_a, up_proj_lora_b),
            (down_proj_lora_a, down_proj_lora_b),
            expert_lora_scale,
            native_nvfp4_lora,
        )

    num_experts, intermediate_size, _ = up_proj.shape
    # Keep FlashInfer's default tuning range for normal batches.
    token_capacity = 1 << max(13, (num_tokens - 1).bit_length())
    layer = _get_moe_layer(
        hidden_states.device,
        num_experts,
        topk_ids.shape[1],
        intermediate_size,
        backend_key,
        hidden,
        token_capacity,
        torch.cuda.current_stream(hidden_states.device).cuda_stream,
    )
    if layer is None:
        if expert_weight_only:
            raise RuntimeError(
                "RWKV-7S expert_weight_only requires FlashInfer cuTile FP8 W8A16 "
                "MoE. Check GPU support and the tileiras compiler. "
                "The W8A8 fallback is disabled."
            )
        return _cutlass_fp8_moe(
            hidden_states,
            up_proj,
            down_proj,
            topk_weights,
            topk_ids,
            weights["w1_scale"],
            weights["w2_scale"],
        )
    return cast(
        torch.Tensor,
        layer(
            MoEActivationPack(
                hidden_states, None, topk_ids=topk_ids, topk_weights=topk_weights
            ),
            MoEWeightPack({backend_key: weights}),
        ),
    )


@torch.no_grad()
def quantize_fp8_expert_weight(
    weight_bf16: torch.Tensor,
    out_weight: torch.Tensor,
    out_scale: torch.Tensor,
) -> None:
    """Quantize each expert with one FP32 dequantization scale."""
    for expert in range(weight_bf16.shape[0]):
        weight = weight_bf16[expert].to(device=out_weight.device, dtype=torch.float32)
        scale = weight.abs().amax().clamp_min_(1e-12) / 448.0
        out_weight[expert].copy_((weight / scale).clamp_(-448.0, 448.0))
        out_scale[expert].copy_(scale)


@torch.no_grad()
def quantize_nvfp4_expert_weight(
    weight_bf16: torch.Tensor,
    out_weight: torch.Tensor,
    out_scale: torch.Tensor,
    out_global_scale: torch.Tensor,
) -> None:
    """Write packed NVFP4 weights and swizzled block scales in place."""
    from flashinfer import fp4_quantize

    for expert in range(weight_bf16.shape[0]):
        weight = weight_bf16[expert].to(out_weight.device).contiguous()
        if weight.dtype == torch.float32:
            weight = weight.to(torch.bfloat16)
        gs = ((448.0 * 6.0) / weight.float().abs().amax().clamp_min_(1e-12)).reshape(1)
        quantized, scale = fp4_quantize(
            weight, gs, sf_vec_size=16, is_sf_swizzled_layout=True
        )
        out_weight[expert].copy_(quantized.view(torch.uint8))
        out_scale[expert].copy_(scale.view(torch.float8_e4m3fn))
        out_global_scale[expert : expert + 1].copy_(gs.reciprocal())
