# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import lru_cache
from typing import TYPE_CHECKING, cast

import torch

if TYPE_CHECKING:
    from flashinfer.fused_moe import MoELayer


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


def fused_moe(
    hidden_states: torch.Tensor,
    up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    precision: str = "bf16",
    expert_weight_only: bool = False,
    up_scale: torch.Tensor | None = None,
    down_scale: torch.Tensor | None = None,
    up_global_scale: torch.Tensor | None = None,
    down_global_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run a routed MLP with squared ReLU on BF16 activations."""
    num_tokens, hidden = hidden_states.shape
    if num_tokens == 0:
        return hidden_states.new_empty((0, hidden))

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
