# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native RWKV-7 inference backed exclusively by FlashRWKV2."""

from collections.abc import Collection, Iterable, Sequence
from functools import cache
from itertools import islice
from typing import Any, Protocol

import torch
from torch import nn
from torch.nn import functional as F

from irwkv.config import IrwkvConfig
from irwkv.distributed.parallel_state import get_pp_group
from irwkv.model_executor.layers.attention_layer_base import AttentionLayerBase
from irwkv.model_executor.layers.fused_moe import (
    quantize_fp8_expert_weight,
    quantize_nvfp4_expert_weight,
)
from irwkv.model_executor.layers.linear import ReplicatedLinear
from irwkv.model_executor.layers.logits_processor import LogitsProcessor
from irwkv.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from irwkv.model_executor.model_loader.weight_utils import default_weight_loader
from irwkv.model_executor.models.interfaces import (
    HasInnerState,
    IsAttentionFree,
    SupportsMambaPrefixCaching,
    SupportsPP,
)
from irwkv.sequence import IntermediateTensors
from irwkv.triton_utils import tl, triton
from irwkv.utils.torch_utils import async_tensor_h2d
from irwkv.v1.attention.backends.rwkv_attn import (
    RwkvAttentionBackend,
    RwkvAttentionMetadata,
    RwkvStateSpec,
    get_rwkv_metadata,
)

from .utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    extract_layer_index,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
)

_FLASHRWKV2_VERSION = "0.2.0a12"


class _FlashRWKVStateHandle(Protocol):
    @property
    def memory_layout(self) -> dict[str, int]: ...

    def reset_slots_(self, indices: torch.Tensor) -> None: ...

    def copy_slots_(
        self,
        source: "_FlashRWKVStateHandle",
        source_indices: torch.Tensor,
        destination_indices: torch.Tensor,
        *,
        validated_metadata: object | None = None,
    ) -> None: ...

    def materialize_slots_(self, indices: torch.Tensor) -> None: ...


_FLASHRWKV2_APIS = (
    "infer_cmix_forward_varlen",
    "infer_embedding_ln0_forward_varlen",
    "infer_head_linear_all_forward_varlen",
    "infer_post_norm_output_forward_varlen",
    "infer_sampling_forward_varlen",
    "infer_tmix_postnorm_tokenshift_forward_varlen",
    "infer_tmix_readout_forward_varlen",
    "infer_tmix_wkv7_recurrent_fp16_forward_varlen",
    "infer_tmix_wkv7_recurrent_fp32io16_forward_varlen",
    "infer_tmix_wkv_prepare_forward_varlen",
    "prepare_tmix_wkv7_recurrent_fp32io16_state_from_tensor",
    "prepare_tmix_wkv7_recurrent_fp16_state_from_tensor",
    "prepare_tmix_wkv7_recurrent_metadata",
    "pretrain_cmix_shared_experts_bf16",
    "setup_sampling_states",
)

_FLASHRWKV2_FP8_APIS = (
    "infer_tmix_wkv_prepare_wfp8e4m3_abf16_forward_varlen",
    "infer_tmix_wkv_prepare_wfp8e4m3_afp8e4m3_forward_varlen",
    "infer_tmix_readout_wfp8e4m3_abf16_forward_varlen",
    "infer_tmix_readout_wfp8e4m3_afp8e4m3_forward_varlen",
)


@cache
def _load_flashrwkv2(fp8: bool = False) -> Any:
    try:
        import flashrwkv2
    except ImportError as error:
        raise RuntimeError(
            f"RWKV requires FlashRWKV2 {_FLASHRWKV2_VERSION} with the public "
            "recurrent-state provider API"
        ) from error

    version = getattr(flashrwkv2, "__version__", None)
    if version != _FLASHRWKV2_VERSION:
        raise RuntimeError(
            f"RWKV requires FlashRWKV2 {_FLASHRWKV2_VERSION}, got {version!r}"
        )
    required_apis = _FLASHRWKV2_APIS + (_FLASHRWKV2_FP8_APIS if fp8 else ())
    missing = [name for name in required_apis if not hasattr(flashrwkv2, name)]
    if missing:
        raise RuntimeError(
            "FlashRWKV2 is missing required public APIs: " + ", ".join(missing)
        )
    return flashrwkv2


def _validate_config(config: Any, architecture_version: str = "rwkv7") -> None:
    if getattr(config, "architecture_version", None) != architecture_version:
        raise ValueError(f"RWKV requires architecture_version={architecture_version!r}")
    if config.head_size != 64:
        raise ValueError("RWKV requires head_size=64")
    if config.hidden_size % config.head_size:
        raise ValueError("RWKV hidden_size must be divisible by head_size")
    if config.num_attention_heads != config.hidden_size // config.head_size:
        raise ValueError("RWKV num_attention_heads must equal hidden_size // head_size")
    if (
        architecture_version == "rwkv7"
        and config.intermediate_size != 4 * config.hidden_size
    ):
        raise ValueError("RWKV intermediate_size must equal 4 * hidden_size")
    if config.tie_word_embeddings:
        raise ValueError("RWKV requires untied embedding and LM-head weights")


def _add_lora(layer: nn.Module, config: Any, target: str, prefix: str) -> None:
    """Register an unmerged FP32 PEFT LoRA/NoRA adapter on a bias-free layer."""
    lora = getattr(config, "rwkv_lora", None)
    if lora is None or target not in lora["target_modules"]:
        return
    rank = lora["r"]
    out_features, in_features = layer.weight.shape
    layer.lora_A = ReplicatedLinear(
        in_features,
        rank,
        bias=False,
        params_dtype=torch.float32,
        prefix=f"{prefix}.lora_A",
    )
    layer.lora_B = ReplicatedLinear(
        rank,
        out_features,
        bias=False,
        params_dtype=torch.float32,
        prefix=f"{prefix}.lora_B",
    )
    nn.init.zeros_(layer.lora_A.weight)
    nn.init.zeros_(layer.lora_B.weight)
    layer.lora_scale = lora["lora_alpha"] / rank
    layer.use_nora = lora["use_nora"]


def _projection_weight(layer: Any) -> torch.Tensor:
    return getattr(layer, "merged_weight", layer.weight)


def _lora_kwargs(layer: Any, prefix: str) -> dict[str, Any]:
    """FlashRWKV2 keyword arguments for the raw adapter of one projection."""
    if not hasattr(layer, "lora_A") or hasattr(layer, "merged_weight"):
        return {}
    return {
        f"{prefix}lora_a": layer.lora_A.weight,
        f"{prefix}lora_b": layer.lora_B.weight,
        f"{prefix}lora_scale": layer.lora_scale,
        f"{prefix}use_nora": layer.use_nora,
    }


def _register_fp8_weight(
    layer: nn.Module, name: str, shape: tuple[int, ...], *, per_expert: bool = False
) -> None:
    layer.register_parameter(
        name,
        nn.Parameter(
            torch.empty(shape, dtype=torch.float8_e4m3fn), requires_grad=False
        ),
    )
    scale = torch.empty(shape[:1] if per_expert else shape[:-1], dtype=torch.float32)
    scale.dummy_weight_value = 1.0
    scale.weight_loader = _load_quantized_scale
    layer.register_buffer(f"{name}_scale", scale)
    # The checkpoint and runtime layouts agree. Keep the resident tensors while
    # checkpoint data streams in, including in layerwise reload mode.
    layer._load_weights_in_place = True


def _load_quantized_scale(param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
    if loaded_weight.dtype != param.dtype:
        raise ValueError(
            f"Checkpoint scale must be {param.dtype}, got {loaded_weight.dtype}"
        )
    if (
        param.dtype == torch.float32
        and loaded_weight.ndim == param.ndim + 1
        and 1 in loaded_weight.shape
        and loaded_weight.numel() == param.numel()
    ):
        loaded_weight = loaded_weight.reshape(param.shape)
    default_weight_loader(param, loaded_weight)


def _quantize_fp8_rows(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    values = values.float()
    scale = values.abs().amax(dim=-1, keepdim=True).clamp_min_(1e-12) / 448.0
    return (values / scale).clamp_(-448.0, 448.0).to(torch.float8_e4m3fn), scale


class RwkvFp8Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        _register_fp8_weight(self, "weight", (out_features, in_features))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        num_tokens = inputs.shape[0]
        if num_tokens <= 32:
            out = F.linear(inputs, self.weight.to(torch.bfloat16))
            return (out.float() * self.weight_scale).to(torch.bfloat16)

        if num_tokens % 16:
            inputs = F.pad(inputs, (0, 0, 0, -num_tokens % 16))
        inputs_fp8, input_scale = _quantize_fp8_rows(inputs)
        return torch._scaled_mm(
            inputs_fp8,
            self.weight.T,
            scale_a=input_scale,
            scale_b=self.weight_scale[None, :],
            out_dtype=torch.bfloat16,
            use_fast_accum=False,
        )[:num_tokens]


@triton.jit
def _copy_align_slots(
    Pool,
    Sources,
    Destinations,
    Active,
    LayerStride: tl.constexpr,
    SlotSize: tl.constexpr,
    Layers: tl.constexpr,
    Tile: tl.constexpr,
):
    tiles: tl.constexpr = tl.cdiv(SlotSize, Tile)
    active = tl.load(Active)
    for work in range(tl.program_id(0), active * Layers * tiles, tl.num_programs(0)):
        row = work // (Layers * tiles)
        layer = (work // tiles % Layers).to(tl.int64) * LayerStride
        offset = (work % tiles) * Tile + tl.arange(0, Tile)
        src = tl.load(Sources + row).to(tl.int64)
        dst = tl.load(Destinations + row).to(tl.int64)
        values = tl.load(Pool + layer + src * SlotSize + offset, offset < SlotSize, 0)
        tl.store(Pool + layer + dst * SlotSize + offset, values, offset < SlotSize)


class RwkvStateLayer(nn.Module, AttentionLayerBase):
    """One scheduler-visible state layer for all local RWKV decoder layers."""

    def __init__(
        self,
        irwkv_config: IrwkvConfig,
        num_local_layers: int,
        prefix: str,
    ) -> None:
        super().__init__()
        if num_local_layers <= 0:
            raise ValueError("each RWKV pipeline rank must own a decoder layer")

        config = irwkv_config.model_config.hf_config
        self.prefix = prefix
        self.num_local_layers = num_local_layers
        self.hidden_size = config.hidden_size
        self.head_size = config.head_size
        self.num_heads = config.num_attention_heads
        self.state_dtype = (
            torch.float16
            if irwkv_config.cache_config.mamba_ssm_cache_dtype == "float16"
            else torch.float32
        )
        self._irwkv_config = irwkv_config
        self._spec: RwkvStateSpec | None = None
        self._num_slots = 0
        self._tmix_shift_pool: torch.Tensor | None = None
        self._cmix_shift_pool: torch.Tensor | None = None
        self._wkv_state_pool: torch.Tensor | None = None
        self._wkv_handles: list[_FlashRWKVStateHandle] = []
        self._live_graph_tickets: list[object] = []
        self.kv_cache = torch.tensor([])

        static_context = irwkv_config.compilation_config.static_forward_context
        if prefix in static_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        static_context[prefix] = self

    def _prepare_state(self, state: torch.Tensor) -> _FlashRWKVStateHandle:
        flashrwkv2 = _load_flashrwkv2()
        if self.state_dtype == torch.float16:
            return flashrwkv2.prepare_tmix_wkv7_recurrent_fp16_state_from_tensor(state)
        return flashrwkv2.prepare_tmix_wkv7_recurrent_fp32io16_state_from_tensor(state)

    def _build_spec(self, irwkv_config: IrwkvConfig) -> RwkvStateSpec:
        layer_count = self.num_local_layers
        block_size = irwkv_config.cache_config.mamba_block_size
        assert block_size is not None
        # The provider's layout is per slot and independent of pool capacity.
        probe = torch.empty(
            (1, self.num_heads, self.head_size, self.head_size),
            dtype=self.state_dtype,
            device=irwkv_config.device_config.device,
        )
        layout = self._prepare_state(probe).memory_layout
        return RwkvStateSpec(
            block_size=block_size,
            shapes=(
                (layer_count, self.hidden_size),
                (layer_count, self.hidden_size),
                (layer_count, self.num_heads, self.head_size, self.head_size),
            ),
            dtypes=(torch.bfloat16, torch.bfloat16, self.state_dtype),
            external_bytes_per_page=layer_count * layout["private_bytes_per_slot"],
            mamba_cache_mode=irwkv_config.cache_config.mamba_cache_mode,
            num_prefill_checkpoint_blocks=0,
            num_speculative_blocks=getattr(irwkv_config, "num_speculative_tokens", 0),
        )

    def get_kv_cache_spec(self, irwkv_config: IrwkvConfig) -> RwkvStateSpec:
        if self._spec is None:
            self._spec = self._build_spec(irwkv_config)
        return self._spec

    def get_attn_backend(self) -> type[RwkvAttentionBackend]:
        return RwkvAttentionBackend

    @staticmethod
    def _typed_view(
        raw: torch.Tensor,
        offset: int,
        shape: tuple[int, ...],
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, int]:
        elements = 1
        for size in shape:
            elements *= size
        byte_count = elements * torch.empty((), dtype=dtype).element_size()
        view = raw[offset : offset + byte_count].view(dtype).view(shape)
        return view, offset + byte_count

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        spec = self.get_kv_cache_spec(self._irwkv_config)
        self._num_slots = kv_cache.shape[0]
        total_bytes = self._num_slots * spec.state_content_size_bytes
        raw = kv_cache.as_strided((total_bytes,), (1,)).view(torch.int8)
        offset = 0
        layer_count = self.num_local_layers
        slot_count = self._num_slots

        self._tmix_shift_pool, offset = self._typed_view(
            raw,
            offset,
            (layer_count, slot_count, self.hidden_size),
            torch.bfloat16,
        )
        self._cmix_shift_pool, offset = self._typed_view(
            raw,
            offset,
            (layer_count, slot_count, self.hidden_size),
            torch.bfloat16,
        )
        wkv_state_pool, offset = self._typed_view(
            raw,
            offset,
            (layer_count, slot_count, self.num_heads, self.head_size, self.head_size),
            self.state_dtype,
        )
        if offset != total_bytes:
            raise ValueError("RWKV state pool layout does not fill its allocation")

        self._wkv_handles = []
        for layer_idx in range(layer_count):
            handle = self._prepare_state(wkv_state_pool[layer_idx])
            layout = handle.memory_layout
            base = wkv_state_pool[layer_idx, 0].nbytes
            private = layout["private_bytes_per_slot"]
            if (
                private * layer_count != spec.external_bytes_per_page
                or layout["bytes_per_slot"] != base + private
                or layout["fixed_workspace_nbytes"] != 0
                or layout["total_nbytes"] != slot_count * (base + private)
            ):
                raise RuntimeError(
                    "FlashRWKV2 allocated a different recurrent state layout "
                    "than it reported during cache planning"
                )
            self._wkv_handles.append(handle)
        self._wkv_state_pool = (
            wkv_state_pool if spec.external_bytes_per_page == 0 else None
        )
        self.kv_cache = kv_cache

    def clear_kv_cache(self) -> None:
        self._wkv_handles.clear()
        self._tmix_shift_pool = None
        self._cmix_shift_pool = None
        self._wkv_state_pool = None
        self._num_slots = 0
        self._live_graph_tickets.clear()
        self.kv_cache = torch.tensor([])

    @property
    def state_pool_size(self) -> int:
        if self._num_slots == 0:
            raise RuntimeError("RWKV state pool has not been bound")
        return self._num_slots

    def get_layer_state(
        self, local_layer_idx: int
    ) -> tuple[torch.Tensor, object, torch.Tensor]:
        if self._tmix_shift_pool is None or self._cmix_shift_pool is None:
            raise RuntimeError("RWKV state pool has not been bound")
        return (
            self._tmix_shift_pool[local_layer_idx],
            self._wkv_handles[local_layer_idx],
            self._cmix_shift_pool[local_layer_idx],
        )

    def _slot_tensor(self, slot_ids: Sequence[int] | torch.Tensor) -> torch.Tensor:
        if self._tmix_shift_pool is None:
            raise RuntimeError("RWKV state pool has not been bound")
        device = self._tmix_shift_pool.device
        if device.type == "cpu":
            return torch.as_tensor(
                slot_ids, dtype=torch.int32, device=device
            ).contiguous()
        if isinstance(slot_ids, torch.Tensor) and not slot_ids.is_cpu:
            return slot_ids.to(
                device=device, dtype=torch.int32, non_blocking=True
            ).contiguous()
        return async_tensor_h2d(slot_ids, dtype=torch.int32, device=device).contiguous()

    def reset_state_slots(self, slot_ids: Sequence[int] | torch.Tensor) -> None:
        indices = self._slot_tensor(slot_ids)
        if indices.numel() == 0:
            return
        long_indices = indices.long()
        assert self._tmix_shift_pool is not None
        assert self._cmix_shift_pool is not None
        self._tmix_shift_pool.index_fill_(1, long_indices, 0)
        self._cmix_shift_pool.index_fill_(1, long_indices, 0)
        if self._wkv_state_pool is not None:
            self._wkv_state_pool.index_fill_(1, long_indices, 0)
        else:
            for handle in self._wkv_handles:
                handle.reset_slots_(indices)

    def copy_state_slots(
        self,
        source_ids: Sequence[int] | torch.Tensor,
        destination_ids: Sequence[int] | torch.Tensor,
    ) -> None:
        source = self._slot_tensor(source_ids)
        destination = self._slot_tensor(destination_ids)
        if source.numel() != destination.numel():
            raise ValueError("RWKV state copy source/destination lengths differ")
        if source.numel() == 0:
            return
        source_long = source.long()
        destination_long = destination.long()
        assert self._tmix_shift_pool is not None
        assert self._cmix_shift_pool is not None
        tmix_values = self._tmix_shift_pool.index_select(1, source_long)
        cmix_values = self._cmix_shift_pool.index_select(1, source_long)
        self._tmix_shift_pool.index_copy_(1, destination_long, tmix_values)
        self._cmix_shift_pool.index_copy_(1, destination_long, cmix_values)
        if self._wkv_state_pool is not None:
            # Snapshot one layer at a time to bound workspace even when slots overlap.
            for layer_pool in self._wkv_state_pool:
                values = layer_pool.index_select(0, source_long)
                layer_pool.index_copy_(0, destination_long, values)
                del values
        else:
            for handle in self._wkv_handles:
                handle.copy_slots_(handle, source, destination)

    def copy_align_state_slots(
        self,
        sources: torch.Tensor,
        destinations: torch.Tensor,
        active: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> None:
        for pool in (
            self._tmix_shift_pool,
            self._cmix_shift_pool,
            self._wkv_state_pool,
        ):
            if pool is None:
                continue
            width = pool.stride(1)
            layers = pool.shape[0]
            programs = min(256, sources.numel() * triton.cdiv(width, 1024) * layers)
            _copy_align_slots[(programs,)](
                pool, sources, destinations, active, pool.stride(0), width, layers, 1024
            )
        if self._wkv_state_pool is None:
            capacity = sources.numel()
            ticket = _load_flashrwkv2().prepare_tmix_wkv7_recurrent_metadata(
                cu_seqlens,
                destinations,
                state_pool_size=self.state_pool_size,
                token_capacity=capacity,
                sequence_capacity=capacity,
                max_seqlen_capacity=1,
                num_active_tokens=active,
                num_active_sequences=active,
            )
            for handle in self._wkv_handles:
                handle.copy_slots_(
                    handle, sources, destinations, validated_metadata=ticket
                )

    def copy_state_block_pairs(self, block_copies: Sequence[tuple[int, int]]) -> None:
        if not block_copies:
            return
        source, destination = zip(*block_copies, strict=True)
        self.copy_state_slots(source, destination)

    def materialize_state_slots(self, slot_ids: Sequence[int] | torch.Tensor) -> None:
        indices = self._slot_tensor(slot_ids)
        for handle in self._wkv_handles:
            handle.materialize_slots_(indices)

    @staticmethod
    def _spec_metadata_args(metadata: RwkvAttentionMetadata) -> dict:
        if metadata.spec_state_indices is None:
            return {}
        return {
            "spec_state_indices": metadata.spec_state_indices,
            "prev_accepted_idx": metadata.prev_accepted_idx,
        }

    def _prepare_live_ticket(self, metadata: RwkvAttentionMetadata) -> object:
        flashrwkv2 = _load_flashrwkv2()
        assert metadata.num_active_tokens is not None
        assert metadata.num_active_sequences is not None
        return flashrwkv2.prepare_tmix_wkv7_recurrent_metadata(
            metadata.cu_seqlens,
            metadata.state_indices,
            state_pool_size=self.state_pool_size,
            token_capacity=metadata.token_capacity,
            sequence_capacity=metadata.sequence_capacity,
            max_seqlen_capacity=metadata.max_seqlen_capacity,
            num_active_tokens=metadata.num_active_tokens,
            num_active_sequences=metadata.num_active_sequences,
            **self._spec_metadata_args(metadata),
        )

    def prepare_metadata_ticket(self, metadata: RwkvAttentionMetadata) -> object:
        if metadata.is_live:
            ticket = self._prepare_live_ticket(metadata)
            if metadata.retain_ticket:
                self._live_graph_tickets.append(ticket)
            return ticket
        flashrwkv2 = _load_flashrwkv2()
        return flashrwkv2.prepare_tmix_wkv7_recurrent_metadata(
            metadata.cu_seqlens,
            metadata.state_indices,
            state_pool_size=self.state_pool_size,
            total_tokens=metadata.token_capacity,
            max_seqlen=metadata.max_seqlen,
            **self._spec_metadata_args(metadata),
        )

    def warmup_live_metadata(self, metadata: RwkvAttentionMetadata) -> None:
        self._live_graph_tickets.append(self._prepare_live_ticket(metadata))


class RwkvAttention(nn.Module):
    v1_canonical: torch.Tensor

    def __init__(
        self, config: Any, layer_idx: int, prefix: str, *, fp8: bool = False
    ) -> None:
        super().__init__()
        channels = config.hidden_size
        dtype = torch.bfloat16
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = channels
        self.head_size = config.head_size
        self.num_heads = config.num_attention_heads
        self.fp8 = fp8

        for name in ("x_r", "x_w", "x_k", "x_v", "x_a", "x_g"):
            setattr(self, name, nn.Parameter(torch.empty(channels, dtype=dtype)))
        self.w0 = nn.Parameter(torch.empty(channels, dtype=dtype))
        self.w1 = nn.Parameter(
            torch.empty(channels, config.decay_low_rank_dim, dtype=dtype)
        )
        self.w2 = nn.Parameter(
            torch.empty(config.decay_low_rank_dim, channels, dtype=dtype)
        )
        self.a0 = nn.Parameter(torch.empty(channels, dtype=dtype))
        self.a1 = nn.Parameter(
            torch.empty(channels, config.a_low_rank_dim, dtype=dtype)
        )
        self.a2 = nn.Parameter(
            torch.empty(config.a_low_rank_dim, channels, dtype=dtype)
        )
        if layer_idx != 0:
            self.v0 = nn.Parameter(torch.empty(channels, dtype=dtype))
            self.v1 = nn.Parameter(
                torch.empty(channels, config.v_low_rank_dim, dtype=dtype)
            )
            self.v2 = nn.Parameter(
                torch.empty(config.v_low_rank_dim, channels, dtype=dtype)
            )
        self.g1 = nn.Parameter(
            torch.empty(channels, config.gate_low_rank_dim, dtype=dtype)
        )
        self.g2 = nn.Parameter(
            torch.empty(config.gate_low_rank_dim, channels, dtype=dtype)
        )
        self.k_k = nn.Parameter(torch.empty(channels, dtype=dtype))
        self.k_a = nn.Parameter(torch.empty(channels, dtype=dtype))
        self.r_k = nn.Parameter(
            torch.empty(self.num_heads, self.head_size, dtype=dtype)
        )

        for name in ("r_proj", "k_proj", "v_proj", "o_proj"):
            proj_prefix = f"{prefix}.{name}"
            proj = (
                RwkvFp8Linear(channels, channels)
                if fp8
                else ReplicatedLinear(
                    channels,
                    channels,
                    bias=False,
                    params_dtype=dtype,
                    prefix=proj_prefix,
                )
            )
            _add_lora(proj, config, name, proj_prefix)
            setattr(self, name, proj)
        self.g_norm = nn.GroupNorm(
            self.num_heads,
            channels,
            eps=config.group_norm_epsilon,
            affine=True,
            dtype=dtype,
        )

        for name in (
            "w1_canonical",
            "a1_canonical",
            "g1_canonical",
            "v1_canonical",
            "w2_canonical",
            "a2_canonical",
            "g2_canonical",
            "v2_canonical",
            "layer_zero_v0",
            "layer_zero_v1_runtime",
            "layer_zero_v2_runtime",
        ):
            self.register_buffer(
                name, torch.empty(0, dtype=torch.float32), persistent=False
            )

    @torch.no_grad()
    def process_weights_after_loading(self) -> None:
        names: tuple[str, ...] = ("w1", "a1", "g1", "w2", "a2", "g2")
        if self.layer_idx != 0:
            names += ("v1", "v2")
        for name in names:
            canonical_name = f"{name}_canonical"
            canonical = getattr(self, canonical_name)
            weight = getattr(self, name).T
            if canonical.numel():
                canonical.copy_(weight)
            else:
                setattr(self, canonical_name, weight.contiguous())

        if self.layer_idx == 0 and not self.v1_canonical.numel():
            rank = self.config.v_low_rank_dim
            self.v1_canonical = self.w1.new_zeros((rank, self.hidden_size))
            self.v2_canonical = self.w1.new_zeros((self.hidden_size, rank))
            self.layer_zero_v0 = self.w1.new_zeros(self.hidden_size)
            self.layer_zero_v1_runtime = self.w1.new_zeros((self.hidden_size, rank))
            self.layer_zero_v2_runtime = self.w1.new_zeros((rank, self.hidden_size))

    def profile_forward(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.fp8:
            receptance = self.r_proj(hidden_states)
            key = self.k_proj(hidden_states)
            value = self.v_proj(hidden_states)
            return self.o_proj(receptance + key + value), value
        receptance, _ = self.r_proj(hidden_states)
        key, _ = self.k_proj(hidden_states)
        value, _ = self.v_proj(hidden_states)
        output, _ = self.o_proj(receptance + key + value)
        return output, value

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        layer_norm: nn.LayerNorm,
        v_first: torch.Tensor | None,
        attention_shift: torch.Tensor,
        wkv_state: object,
        metadata: RwkvAttentionMetadata,
        state_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flashrwkv2 = _load_flashrwkv2(self.fp8)
        ticket = metadata.validated_metadata
        residual, xr, xw, xk, xv, xa, xg = (
            flashrwkv2.infer_tmix_postnorm_tokenshift_forward_varlen(
                hidden_states.contiguous(),
                residual.contiguous(),
                layer_norm.weight.contiguous(),
                layer_norm.bias.contiguous(),
                self.x_r,
                self.x_w,
                self.x_k,
                self.x_v,
                self.x_a,
                self.x_g,
                shift_state_pool=attention_shift,
                cu_seqlens=metadata.cu_seqlens,
                state_indices=metadata.state_indices,
                max_seqlen=metadata.max_seqlen,
                eps=self.config.layer_norm_epsilon,
                validated_metadata=ticket,
            )
        )
        if self.layer_idx == 0:
            v0 = self.layer_zero_v0
            v1_runtime = self.layer_zero_v1_runtime
            v2_runtime = self.layer_zero_v2_runtime
        else:
            v0 = self.v0
            v1_runtime = self.v1
            v2_runtime = self.v2

        prepare = flashrwkv2.infer_tmix_wkv_prepare_forward_varlen
        readout = flashrwkv2.infer_tmix_readout_forward_varlen
        scales = {}
        output_args: tuple[torch.Tensor, ...] = (_projection_weight(self.o_proj),)
        if self.fp8:
            # Token capacity is fixed for each CUDA graph.
            mode = "wfp8e4m3_abf16" if xr.shape[0] <= 32 else "wfp8e4m3_afp8e4m3"
            prepare = getattr(
                flashrwkv2, f"infer_tmix_wkv_prepare_{mode}_forward_varlen"
            )
            readout = getattr(flashrwkv2, f"infer_tmix_readout_{mode}_forward_varlen")
            scales = {
                "receptance_weight_scale": self.r_proj.weight_scale,
                "key_weight_scale": self.k_proj.weight_scale,
                "value_weight_scale": self.v_proj.weight_scale,
            }
            output_args = (self.o_proj.weight, self.o_proj.weight_scale)

        receptance, decay, key, value, recurrent_a, recurrent_b, gate, v_first = (
            prepare(
                xr,
                xw,
                xk,
                xv,
                xa,
                xg,
                _projection_weight(self.r_proj),
                _projection_weight(self.k_proj),
                _projection_weight(self.v_proj),
                self.w1_canonical,
                self.a1_canonical,
                self.g1_canonical,
                self.v1_canonical,
                self.w2_canonical,
                self.a2_canonical,
                self.g2_canonical,
                self.v2_canonical,
                v0,
                self.k_k,
                self.a0,
                self.k_a,
                v_first=v_first,
                w1_runtime=self.w1,
                a1_runtime=self.a1,
                g1_runtime=self.g1,
                v1_runtime=v1_runtime,
                w2_runtime=self.w2,
                a2_runtime=self.a2,
                g2_runtime=self.g2,
                v2_runtime=v2_runtime,
                **scales,
                **_lora_kwargs(self.r_proj, "receptance_"),
                **_lora_kwargs(self.k_proj, "key_"),
                **_lora_kwargs(self.v_proj, "value_"),
                head_size=self.head_size,
                batch_size=metadata.batch_size,
                max_seqlen=metadata.max_seqlen,
            )
        )
        recurrent = (
            flashrwkv2.infer_tmix_wkv7_recurrent_fp16_forward_varlen
            if state_dtype == torch.float16
            else flashrwkv2.infer_tmix_wkv7_recurrent_fp32io16_forward_varlen
        )
        wkv_output = recurrent(
            receptance.view(-1, self.num_heads, self.head_size),
            decay.view(-1, self.num_heads, self.head_size),
            key.view(-1, self.num_heads, self.head_size),
            value.view(-1, self.num_heads, self.head_size),
            recurrent_a.view(-1, self.num_heads, self.head_size),
            recurrent_b.view(-1, self.num_heads, self.head_size),
            state=wkv_state,
            cu_seqlens=metadata.cu_seqlens,
            state_indices=metadata.state_indices,
            decay_bias=self.w0,
            max_seqlen=metadata.max_seqlen,
            validated_metadata=ticket,
        )
        output = readout(
            wkv_output.view(-1, self.hidden_size),
            receptance,
            key,
            value,
            self.r_k.flatten().contiguous(),
            self.g_norm.weight,
            self.g_norm.bias,
            gate,
            *output_args,
            **_lora_kwargs(self.o_proj, "output_"),
            head_size=self.head_size,
            batch_size=metadata.batch_size,
            max_seqlen=metadata.max_seqlen,
        )
        return output, residual, v_first


class RwkvFeedForward(nn.Module):
    def __init__(
        self, config: Any, prefix: str, *, quantization: str | None = None
    ) -> None:
        super().__init__()
        # Dense ChannelMix uses the fused BF16 provider in either mode.
        self.config = config
        self.x_k = nn.Parameter(torch.empty(config.hidden_size, dtype=torch.bfloat16))
        self.key = ReplicatedLinear(
            config.hidden_size,
            config.intermediate_size,
            bias=False,
            params_dtype=torch.bfloat16,
            prefix=f"{prefix}.key",
        )
        self.value = ReplicatedLinear(
            config.intermediate_size,
            config.hidden_size,
            bias=False,
            params_dtype=torch.bfloat16,
            prefix=f"{prefix}.value",
        )
        _add_lora(self.key, config, "mlp.key", f"{prefix}.key")
        _add_lora(self.value, config, "mlp.value", f"{prefix}.value")
        self.value.weight.data = torch.empty_like(
            self.value.weight.T, memory_format=torch.contiguous_format
        )
        self.value.weight.weight_loader = self.weight_loader

    @staticmethod
    def weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
        default_weight_loader(param, loaded_weight.T)

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        layer_norm: nn.LayerNorm,
        feed_forward_shift: torch.Tensor,
        metadata: RwkvAttentionMetadata,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        flashrwkv2 = _load_flashrwkv2()
        return flashrwkv2.infer_cmix_forward_varlen(
            hidden_states.contiguous(),
            residual.contiguous(),
            layer_norm.weight,
            layer_norm.bias,
            self.x_k,
            self.key.weight,
            self.value.weight,
            shift_state_pool=feed_forward_shift,
            cu_seqlens=metadata.cu_seqlens,
            state_indices=metadata.state_indices,
            max_seqlen=metadata.max_seqlen,
            eps=self.config.layer_norm_epsilon,
            validated_metadata=metadata.validated_metadata,
            deterministic=torch.are_deterministic_algorithms_enabled(),
            **_lora_kwargs(self.key, "key_"),
            **_lora_kwargs(self.value, "value_"),
        )


def _use_fp8_dense(config: Any, quantization: str | None) -> bool:
    return quantization in ("fp8", "nvfp4_mixed") and not (
        config.architecture_version == "rwkv7s"
        and (
            getattr(config, "expert_weight_only", False) is True
            or getattr(config, "native_nvfp4_lora", False) is True
        )
    )


class RwkvDecoderLayer(nn.Module):
    feed_forward_cls = RwkvFeedForward

    def __init__(
        self, config: Any, prefix: str, *, quantization: str | None = None
    ) -> None:
        super().__init__()
        layer_idx = extract_layer_index(prefix)
        self.linear_attn = RwkvAttention(
            config,
            layer_idx,
            f"{prefix}.linear_attn",
            fp8=_use_fp8_dense(config, quantization),
        )
        self.mlp = self.feed_forward_cls(
            config, f"{prefix}.mlp", quantization=quantization
        )
        self.input_layernorm = nn.LayerNorm(
            config.hidden_size,
            eps=config.layer_norm_epsilon,
            dtype=torch.bfloat16,
        )
        self.post_attention_layernorm = nn.LayerNorm(
            config.hidden_size,
            eps=config.layer_norm_epsilon,
            dtype=torch.bfloat16,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        v_first: torch.Tensor | None,
        state: tuple[torch.Tensor, object, torch.Tensor] | None,
        metadata: RwkvAttentionMetadata | None,
        state_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if metadata is None:
            hidden_states, _ = self.linear_attn.profile_forward(hidden_states)
            channel, _ = self.mlp.key(hidden_states)
            return torch.relu(channel) @ self.mlp.value.weight, residual, v_first

        assert state is not None
        attention_shift, wkv_state, feed_forward_shift = state
        attention_output, residual, v_first = self.linear_attn(
            hidden_states,
            residual,
            self.input_layernorm,
            v_first,
            attention_shift,
            wkv_state,
            metadata,
            state_dtype,
        )
        hidden_states, residual = self.mlp(
            residual,
            attention_output,
            self.post_attention_layernorm,
            feed_forward_shift,
            metadata,
        )
        return hidden_states, residual, v_first


class RwkvModel(nn.Module):
    architecture_version = "rwkv7"
    decoder_layer_cls = RwkvDecoderLayer
    state_layer_cls = RwkvStateLayer

    def __init__(self, *, irwkv_config: IrwkvConfig, prefix: str) -> None:
        super().__init__()
        config = irwkv_config.model_config.hf_config
        _validate_config(config, self.architecture_version)
        self.config = config
        self._fold_embedding_norm = not irwkv_config.model_config.enable_prompt_embeds
        quantization = getattr(irwkv_config.model_config, "quantization", None)
        if _use_fp8_dense(config, quantization):
            _load_flashrwkv2(fp8=True)

        if get_pp_group().is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                params_dtype=torch.bfloat16,
                prefix=maybe_prefix(prefix, "embed_tokens"),
                disable_tp=True,
            )
            self.embedding_norm = nn.LayerNorm(
                config.hidden_size,
                eps=config.layer_norm_epsilon,
                dtype=torch.bfloat16,
            )
            self._embedding_norm_folded = False
            self.register_buffer(
                "_embedding_norm_folded_buffer", torch.tensor(False), persistent=False
            )
            self._embedding_norm_folded_buffer.weight_loader_numel = 0
        else:
            self.embed_tokens = PPMissingLayer()
            self.embedding_norm = PPMissingLayer()

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: self.decoder_layer_cls(
                config, prefix, quantization=quantization
            ),
            prefix=maybe_prefix(prefix, "layers"),
        )
        state_prefix = maybe_prefix(prefix, f"layers.{self.start_layer}.rwkv_state")
        self.rwkv_state = self.state_layer_cls(
            irwkv_config,
            self.end_layer - self.start_layer,
            state_prefix,
        )

        if get_pp_group().is_last_rank:
            self.norm = nn.LayerNorm(
                config.hidden_size,
                eps=config.layer_norm_epsilon,
                dtype=torch.bfloat16,
            )
        else:
            self.norm = PPMissingLayer()
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual", "v_first"], config.hidden_size
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    @torch.no_grad()
    def _process_embedding_norm(self) -> None:
        if get_pp_group().is_first_rank and self._fold_embedding_norm:
            flashrwkv2 = _load_flashrwkv2()
            embedding = self.embed_tokens.weight
            for start in range(0, embedding.shape[0], 4096):
                end = min(start + 4096, embedding.shape[0])
                embedding[start:end].copy_(
                    flashrwkv2.infer_embedding_ln0_forward_varlen(
                        embedding[start:end],
                        self.embedding_norm.weight,
                        self.embedding_norm.bias,
                        eps=self.config.layer_norm_epsilon,
                    )
                )
            self._embedding_norm_folded = True
            self._embedding_norm_folded_buffer.fill_(True)

    def process_weights_after_loading(self, *, include_embedding: bool = True) -> None:
        if include_embedding:
            self._process_embedding_norm()
        for layer in islice(self.layers, self.start_layer, self.end_layer):
            assert isinstance(layer, RwkvDecoderLayer)
            layer.linear_attn.process_weights_after_loading()

    def _embed(
        self, input_ids: torch.Tensor | None, inputs_embeds: torch.Tensor | None
    ) -> torch.Tensor:
        if inputs_embeds is None:
            assert input_ids is not None
            inputs_embeds = self.embed_input_ids(input_ids)
            if self._embedding_norm_folded:
                return inputs_embeds
        return _load_flashrwkv2().infer_embedding_ln0_forward_varlen(
            inputs_embeds.to(torch.bfloat16).contiguous(),
            self.embedding_norm.weight,
            self.embedding_norm.bias,
            eps=self.config.layer_norm_epsilon,
        )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None,
    ) -> torch.Tensor | IntermediateTensors:
        flashrwkv2 = _load_flashrwkv2()
        if get_pp_group().is_first_rank:
            hidden_states = self._embed(input_ids, inputs_embeds)
            residual = torch.zeros_like(hidden_states)
            v_first = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]
            v_first = intermediate_tensors["v_first"]

        metadata = get_rwkv_metadata()
        if metadata is not None and metadata.validated_metadata is None:
            metadata.validated_metadata = self.rwkv_state.prepare_metadata_ticket(
                metadata
            )
        for local_idx, layer in enumerate(
            islice(self.layers, self.start_layer, self.end_layer)
        ):
            assert isinstance(layer, RwkvDecoderLayer)
            state = (
                None if metadata is None else self.rwkv_state.get_layer_state(local_idx)
            )
            hidden_states, residual, v_first = layer(
                hidden_states,
                residual,
                v_first,
                state,
                metadata,
                self.rwkv_state.state_dtype,
            )
        if metadata is None:
            residual = torch.zeros_like(hidden_states)
            v_first = torch.zeros_like(hidden_states)

        if not get_pp_group().is_last_rank:
            assert v_first is not None
            return IntermediateTensors(
                {
                    "hidden_states": hidden_states,
                    "residual": residual,
                    "v_first": v_first,
                }
            )
        return flashrwkv2.infer_post_norm_output_forward_varlen(
            hidden_states,
            residual,
            self.norm.weight,
            self.norm.bias,
            eps=self.config.layer_norm_epsilon,
        )


class RwkvForCausalLM(
    nn.Module,
    HasInnerState,
    IsAttentionFree,
    SupportsPP,
    SupportsMambaPrefixCaching,
):
    model_cls = RwkvModel
    _merged_lora_layers: dict[str, Any] | None = None

    def __init__(self, *, irwkv_config: IrwkvConfig, prefix: str = "") -> None:
        super().__init__()
        config = irwkv_config.model_config.hf_config
        self.config = config
        self.irwkv_config = irwkv_config
        self.model = self.model_cls(
            irwkv_config=irwkv_config, prefix=maybe_prefix(prefix, "model")
        )
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                params_dtype=torch.bfloat16,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
            _add_lora(self.lm_head, config, "lm_head", maybe_prefix(prefix, "lm_head"))
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(config.vocab_size, logits_as_input=True)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )
        self._reload_names: set[str] = set()
        self._weights_processed = False
        lora = getattr(config, "rwkv_lora", None)
        if config.architecture_version == "rwkv7s" and lora is not None:
            self._merged_lora_layers = {}
            for name, layer in self.named_modules():
                if not hasattr(layer, "lora_A") or layer.weight.dtype != torch.bfloat16:
                    continue
                layer.register_buffer(
                    "merged_weight", layer.weight.new_empty(0), persistent=False
                )
                self._merged_lora_layers[name] = layer
        self._expert_lora_weights = {
            name
            for name, _ in self.named_parameters()
            if name.endswith(("_proj_lora_a", "_proj_lora_b"))
        }
        self._quantized_weights = {
            name: (
                param.dtype,
                (f"{name}_scale", f"{name}_global_scale")
                if param.dtype == torch.uint8
                else (f"{name}_scale",),
            )
            for name, param in self.named_parameters()
            if param.dtype in (torch.float8_e4m3fn, torch.uint8)
        }

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def get_rwkv_state_layer(self) -> RwkvStateLayer:
        return self.model.rwkv_state

    @staticmethod
    def get_model_state_cls():
        from irwkv.v1.worker.gpu.model_states.rwkv import RwkvModelState

        return RwkvModelState

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        del positions, kwargs
        return self.model(input_ids, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        logits = _load_flashrwkv2().infer_head_linear_all_forward_varlen(
            hidden_states,
            _projection_weight(self.lm_head),
            **_lora_kwargs(self.lm_head, ""),
        )
        return self.logits_processor(
            self.lm_head, logits[..., : self.config.vocab_size]
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        from irwkv.model_executor.model_loader.reload import weight_update_active

        loaded: set[str] = set()

        def checkpoint_weights():
            for name, tensor in weights:
                if name.startswith(("mtp.", "autodeco.")):
                    continue
                quantized = self._quantized_weights.get(name)
                if quantized is None or tensor.dtype == quantized[0]:
                    yield name, tensor
                    continue
                _, scale_names = quantized
                self._quantize_weight(name, scale_names, tensor)
                loaded.update((name, *scale_names))

        loaded.update(AutoWeightsLoader(self).load_weights(checkpoint_weights()))
        if weight_update_active():
            self._reload_names.update(loaded)
        else:
            self._verify_checkpoint_weights(loaded)
            if self._weights_processed:
                self.merge_lora_weights(loaded)
        return loaded

    @torch.no_grad()
    def _quantize_weight(
        self, name: str, scale_names: tuple[str, ...], tensor: torch.Tensor
    ) -> None:
        weight = self.get_parameter(name)
        scale = self.get_buffer(scale_names[0])
        shape = weight.shape
        if weight.dtype == torch.uint8:
            shape = torch.Size((*shape[:-1], 2 * shape[-1]))
        if tensor.shape != shape or tensor.dtype not in (
            torch.bfloat16,
            torch.float16,
            torch.float32,
        ):
            raise ValueError(
                f"Invalid checkpoint tensor for {name}: {tensor.dtype}, "
                f"shape {tuple(tensor.shape)}. Expected a BF16, FP16 or FP32 "
                f"tensor of shape {tuple(shape)}, or a packed {weight.dtype} "
                f"tensor of shape {tuple(weight.shape)}."
            )
        if weight.dtype == torch.uint8:
            quantize_nvfp4_expert_weight(
                tensor, weight, scale, self.get_buffer(scale_names[1])
            )
            return
        if weight.ndim == 3:
            quantize_fp8_expert_weight(tensor, weight, scale)
            return

        for source, target, scales in zip(
            tensor.split(1024),
            weight.split(1024),
            scale.split(1024),
            strict=True,
        ):
            quantized, row_scale = _quantize_fp8_rows(source.to(weight.device))
            target.copy_(quantized)
            scales.copy_(row_scale.squeeze(-1))

    def _verify_checkpoint_weights(self, loaded: set[str]) -> None:
        if not self._expert_lora_weights.isdisjoint(loaded):
            missing = self._expert_lora_weights - loaded
            if missing:
                raise ValueError(f"Expert LoRA update is missing {sorted(missing)}")
        for weight, (_, scale_names) in self._quantized_weights.items():
            names = (weight, *scale_names)
            if any(name in loaded for name in names):
                for name in names:
                    if name not in loaded:
                        raise ValueError(
                            f"Quantized checkpoint update is missing {name!r}"
                        )

    def get_checkpoint_optional_weights(self, loaded_weights: set[str]) -> set[str]:
        adapter_weights = {
            name
            for name, _ in self.named_parameters()
            if name.endswith((".lora_A.weight", ".lora_B.weight"))
        }
        # Dense and routed adapters can each be omitted as a whole.
        if not adapter_weights.isdisjoint(loaded_weights):
            adapter_weights.clear()
        if self._expert_lora_weights.isdisjoint(loaded_weights):
            adapter_weights.update(self._expert_lora_weights)
        return adapter_weights

    def abort_reload(self) -> None:
        self._reload_names.clear()

    @torch.no_grad()
    def merge_lora_weights(
        self, loaded: set[str] | None = None, *, active: Collection[str] | None = None
    ) -> None:
        """Refresh RWKV-7S execution weights from the unmodified checkpoint bases."""
        if self._merged_lora_layers is None:
            return
        for name, layer in self._merged_lora_layers.items():
            if loaded is not None and not any(
                f"{name}.{suffix}" in loaded
                for suffix in ("weight", "lora_A.weight", "lora_B.weight")
            ):
                continue
            weight = layer.weight
            if active is not None and name not in active:
                layer.merged_weight.copy_(weight)
                continue
            with torch.autocast(weight.device.type, enabled=False):
                a = layer.lora_A.weight.float()
                if layer.use_nora:
                    a = a / (a.norm(dim=-2, keepdim=True) + 1e-6)
                b = layer.lora_B.weight.float()
                merged = (b @ a).mul_(layer.lora_scale).add_(weight).to(weight.dtype)
            if layer.merged_weight.numel():
                layer.merged_weight.copy_(merged)
            else:
                layer.merged_weight = merged

    def process_weights_after_loading(self) -> None:
        embedding_name = "model.embed_tokens.weight"
        loaded = self._reload_names if self._weights_processed else None
        try:
            if loaded is not None:
                self._verify_checkpoint_weights(loaded)
            if loaded is not None and get_pp_group().is_first_rank:
                norm_changed = any(
                    name.startswith("model.embedding_norm.") for name in loaded
                )
                if (
                    self.model._fold_embedding_norm
                    and norm_changed
                    and embedding_name not in loaded
                ):
                    raise ValueError(
                        "Reloading RWKV embedding normalization requires the "
                        "unfolded embedding weight in the same update."
                    )
            self.model.process_weights_after_loading(
                include_embedding=loaded is None or embedding_name in loaded
            )
            self.merge_lora_weights(loaded)
        finally:
            self._reload_names.clear()
        self._weights_processed = True

    def process_weights_after_tensorizer_loading(self) -> None:
        if get_pp_group().is_first_rank:
            self.model._embedding_norm_folded = bool(
                self.model._embedding_norm_folded_buffer.item()
            )
            if self.model._embedding_norm_folded:
                if not self.model._fold_embedding_norm:
                    raise ValueError(
                        "Tensorized model was saved without prompt embeddings enabled. "
                        "Reserialize it with prompt embeddings enabled."
                    )
            else:
                self.model._process_embedding_norm()
        self.merge_lora_weights()
        self._weights_processed = True
