# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native RWKV-7 inference backed exclusively by FlashRWKV2."""

from collections.abc import Iterable, Sequence
from functools import cache
from importlib import import_module
from itertools import islice
from typing import Any, Protocol

import torch
from torch import nn

from irwkv.config import IrwkvConfig
from irwkv.distributed.parallel_state import get_pp_group
from irwkv.model_executor.layers.attention_layer_base import AttentionLayerBase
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

_FLASHRWKV2_VERSION = "0.2.0a5"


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
    "infer_sampling_six_parameter_forward_varlen",
    "infer_tmix_postnorm_tokenshift_forward_varlen",
    "infer_tmix_readout_forward_varlen",
    "infer_tmix_wkv7_recurrent_fp16_forward_varlen",
    "infer_tmix_wkv7_recurrent_fp32io16_forward_varlen",
    "infer_tmix_wkv_prepare_forward_varlen",
    "prepare_tmix_wkv7_recurrent_fp32io16_state_from_tensor",
    "prepare_tmix_wkv7_recurrent_fp16_state_from_tensor",
    "prepare_tmix_wkv7_recurrent_metadata",
    "setup_sampling_states",
    "mtp.DraftLoop",
)


@cache
def _load_flashrwkv2() -> Any:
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
    missing = []
    for name in _FLASHRWKV2_APIS:
        module, _, attr = name.rpartition(".")
        try:
            owner = flashrwkv2
            if module:
                owner = getattr(flashrwkv2, module, None)
                if owner is None:
                    owner = import_module(f"flashrwkv2.{module}")
        except ImportError:
            missing.append(name)
        else:
            if not hasattr(owner, attr):
                missing.append(name)
    if missing:
        raise RuntimeError(
            "FlashRWKV2 is missing required public APIs: " + ", ".join(missing)
        )
    return flashrwkv2


def _wkv_recurrent(state_dtype: torch.dtype) -> Any:
    flashrwkv2 = _load_flashrwkv2()
    if state_dtype == torch.float16:
        return flashrwkv2.infer_tmix_wkv7_recurrent_fp16_forward_varlen
    return flashrwkv2.infer_tmix_wkv7_recurrent_fp32io16_forward_varlen


def _validate_config(config: Any) -> None:
    if getattr(config, "architecture_version", None) != "rwkv7":
        raise ValueError("RWKV requires architecture_version='rwkv7'")
    if config.head_size != 64:
        raise ValueError("RWKV requires head_size=64")
    if config.hidden_size % config.head_size:
        raise ValueError("RWKV hidden_size must be divisible by head_size")
    if config.num_attention_heads != config.hidden_size // config.head_size:
        raise ValueError("RWKV num_attention_heads must equal hidden_size // head_size")
    if config.intermediate_size != 4 * config.hidden_size:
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


def _lora_kwargs(layer: Any, prefix: str) -> dict[str, Any]:
    """FlashRWKV2 keyword arguments for the raw adapter of one projection."""
    if not hasattr(layer, "lora_A"):
        return {}
    return {
        f"{prefix}lora_a": layer.lora_A.weight,
        f"{prefix}lora_b": layer.lora_B.weight,
        f"{prefix}lora_scale": layer.lora_scale,
        f"{prefix}use_nora": layer.use_nora,
    }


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
        self.mtp_depth = getattr(config, "mtp_depth", 0)
        max_num_seqs = irwkv_config.scheduler_config.max_num_seqs
        configured_max_batch = getattr(config, "mtp_max_batch_size", 0)
        self.mtp_max_batch_size = (
            min(max_num_seqs, configured_max_batch or max_num_seqs)
            if self.mtp_depth
            else 0
        )
        self._spec_scratch_handle: _FlashRWKVStateHandle | None = None
        self._spec_wkv_cache: torch.Tensor | None = None
        self._spec_norm_tmix: torch.Tensor | None = None
        self._spec_norm_cmix: torch.Tensor | None = None
        self._spec_commit: torch.Tensor | None = None
        self._spec_rows: torch.Tensor | None = None
        self._spec_positions: torch.Tensor | None = None
        self._spec_commit_graphs: dict[
            int,
            tuple[
                torch.cuda.CUDAGraph,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                object,
            ],
        ] = {}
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

    def allocate_spec_workspace(self, device: torch.device) -> None:
        if not self.mtp_depth or self._spec_scratch_handle is not None:
            return
        batch = self.mtp_max_batch_size
        tokens = batch * (self.mtp_depth + 1)
        layers = self.num_local_layers
        channels = self.hidden_size
        scratch = torch.empty(
            (batch, self.num_heads, self.head_size, self.head_size),
            device=device,
            dtype=self.state_dtype,
        )
        self._spec_scratch_handle = self._prepare_state(scratch)
        self._spec_wkv_cache = torch.empty(
            (layers, 5, tokens, channels), device=device, dtype=torch.bfloat16
        )
        self._spec_norm_tmix = self._spec_wkv_cache.new_empty(
            (layers, tokens, channels)
        )
        self._spec_norm_cmix = torch.empty_like(self._spec_norm_tmix)
        self._spec_commit = self._spec_wkv_cache.new_empty((5, tokens, channels))
        self._spec_rows = torch.arange(batch, dtype=torch.int32, device=device)
        self._spec_positions = torch.arange(tokens, dtype=torch.int32, device=device)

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
        self.allocate_spec_workspace(kv_cache.device)

    def clear_kv_cache(self) -> None:
        self._wkv_handles.clear()
        self._tmix_shift_pool = None
        self._cmix_shift_pool = None
        self._wkv_state_pool = None
        self._num_slots = 0
        self._live_graph_tickets.clear()
        self._spec_scratch_handle = None
        self._spec_wkv_cache = None
        self._spec_norm_tmix = None
        self._spec_norm_cmix = None
        self._spec_commit = None
        self._spec_rows = None
        self._spec_positions = None
        self._spec_commit_graphs.clear()
        self.kv_cache = torch.tensor([])

    @property
    def state_pool_size(self) -> int:
        if self._num_slots == 0:
            raise RuntimeError("RWKV state pool has not been bound")
        return self._num_slots

    def get_layer_state(
        self, local_layer_idx: int
    ) -> tuple[torch.Tensor, _FlashRWKVStateHandle, torch.Tensor]:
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
        elif self.mtp_depth:
            ticket = self._prepare_slot_copy_ticket(destination)
            for handle in self._wkv_handles:
                handle.copy_slots_(
                    handle, source, destination, validated_metadata=ticket
                )
        else:
            for handle in self._wkv_handles:
                handle.copy_slots_(handle, source, destination)

    def copy_state_block_pairs(self, block_copies: Sequence[tuple[int, int]]) -> None:
        if not block_copies:
            return
        source, destination = zip(*block_copies, strict=True)
        self.copy_state_slots(source, destination)

    def materialize_state_slots(self, slot_ids: Sequence[int] | torch.Tensor) -> None:
        indices = self._slot_tensor(slot_ids)
        for handle in self._wkv_handles:
            handle.materialize_slots_(indices)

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
        )

    def prepare_metadata_ticket(self, metadata: RwkvAttentionMetadata) -> object:
        if metadata.is_live:
            assert metadata.num_active_tokens is not None
            assert metadata.num_active_sequences is not None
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
        )

    def warmup_live_metadata(self, metadata: RwkvAttentionMetadata) -> None:
        self._live_graph_tickets.append(self._prepare_live_ticket(metadata))

    def _prepare_slot_copy_ticket(self, slots: torch.Tensor) -> object:
        count = slots.numel()
        offsets = torch.arange(count + 1, dtype=torch.int32, device=slots.device)
        return _load_flashrwkv2().prepare_tmix_wkv7_recurrent_metadata(
            offsets,
            slots,
            state_pool_size=self.state_pool_size,
            token_capacity=count,
            sequence_capacity=count,
            max_seqlen_capacity=1,
            num_active_tokens=offsets[-1:],
            num_active_sequences=offsets[-1:],
        )

    def prepare_spec_metadata(self, metadata: RwkvAttentionMetadata) -> None:
        spec = metadata.spec
        assert spec is not None and self._spec_rows is not None
        spec.scratch_indices = self._spec_rows[: metadata.sequence_capacity]
        assert metadata.num_active_tokens is not None
        assert metadata.num_active_sequences is not None
        prepare = _load_flashrwkv2().prepare_tmix_wkv7_recurrent_metadata
        spec.scratch_ticket = prepare(
            metadata.cu_seqlens,
            spec.scratch_indices,
            state_pool_size=self._spec_rows.numel(),
            token_capacity=metadata.token_capacity,
            sequence_capacity=metadata.sequence_capacity,
            max_seqlen_capacity=metadata.max_seqlen_capacity,
            num_active_tokens=metadata.num_active_tokens,
            num_active_sequences=metadata.num_active_sequences,
        )
        ordinary = spec.ordinary_rows
        if ordinary.numel():
            main_slots = metadata.state_indices.index_select(0, ordinary)
            scratch_slots = spec.scratch_indices.index_select(0, ordinary)
            ticket = self._prepare_slot_copy_ticket(main_slots)
            spec.ordinary_copy = scratch_slots, main_slots, ticket
        if metadata.retain_ticket:
            self._live_graph_tickets.append(spec.scratch_ticket)

    def _commit_wkv(
        self,
        slots: torch.Tensor,
        prefix_lens: torch.Tensor,
        offsets: torch.Tensor,
        active_sequences: torch.Tensor,
        decay_biases: Sequence[torch.Tensor],
    ) -> object:
        assert self._spec_wkv_cache is not None and self._spec_commit is not None
        assert self._spec_positions is not None
        width = self.mtp_depth + 1
        batch = slots.numel()
        capacity = batch * width
        torch.cumsum(prefix_lens, 0, dtype=torch.int32, out=offsets[1:])
        positions = self._spec_positions[:capacity]
        rows = torch.searchsorted(offsets[1:], positions, right=True).clamp_max_(
            batch - 1
        )
        gather = (rows * width + positions - offsets[rows]).clamp_max_(capacity - 1)
        ticket = _load_flashrwkv2().prepare_tmix_wkv7_recurrent_metadata(
            offsets,
            slots,
            state_pool_size=self.state_pool_size,
            token_capacity=capacity,
            sequence_capacity=batch,
            max_seqlen_capacity=width,
            num_active_tokens=offsets[-1:],
            num_active_sequences=active_sequences,
        )
        recurrent = _wkv_recurrent(self.state_dtype)
        # Keep each plane contiguous, including when this batch is below capacity.
        packed = self._spec_commit.flatten()[: 5 * capacity * self.hidden_size].view(
            5, capacity, self.num_heads, self.head_size
        )
        for saved, handle, decay_bias in zip(
            self._spec_wkv_cache, self._wkv_handles, decay_biases, strict=True
        ):
            saved = saved.view(5, -1, self.num_heads, self.head_size)
            torch.index_select(saved, 1, gather, out=packed)
            recurrent(
                None,
                *packed.unbind(),
                state=handle,
                cu_seqlens=offsets,
                state_indices=slots,
                decay_bias=decay_bias,
                max_seqlen=width,
                validated_metadata=ticket,
                save=False,
            )
        return ticket

    def capture_spec_commit_graphs(
        self,
        capacities: Sequence[int],
        decay_biases: Sequence[torch.Tensor],
    ) -> None:
        if (
            not self.mtp_depth
            or not self._wkv_handles
            or self._spec_wkv_cache is None
            or not self._spec_wkv_cache.is_cuda
        ):
            return
        device = self._spec_wkv_cache.device
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        pool = next(
            (entry[0].pool() for entry in self._spec_commit_graphs.values()), None
        )
        for capacity in capacities:
            if capacity in self._spec_commit_graphs:
                continue
            with torch.cuda.stream(stream):
                slots = torch.zeros(capacity, dtype=torch.int32, device=device)
                prefix_lens = torch.zeros(capacity, dtype=torch.int32, device=device)
                offsets = torch.zeros(capacity + 1, dtype=torch.int32, device=device)
                active_sequences = torch.zeros(1, dtype=torch.int32, device=device)
                for _ in range(2):
                    self._commit_wkv(
                        slots, prefix_lens, offsets, active_sequences, decay_biases
                    )
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool, stream=stream):
                ticket = self._commit_wkv(
                    slots, prefix_lens, offsets, active_sequences, decay_biases
                )
            if pool is None:
                pool = graph.pool()
            self._spec_commit_graphs[capacity] = (
                graph,
                slots,
                prefix_lens,
                active_sequences,
                ticket,
            )
        torch.cuda.current_stream(device).wait_stream(stream)

    def commit_spec(
        self,
        slots: torch.Tensor,
        prefix_lens: torch.Tensor,
        decay_biases: Sequence[torch.Tensor],
    ) -> None:
        assert self._spec_rows is not None
        assert self._tmix_shift_pool is not None and self._cmix_shift_pool is not None
        assert self._spec_norm_tmix is not None and self._spec_norm_cmix is not None
        width = self.mtp_depth + 1
        batch = slots.numel()
        capacity = (
            next((size for size in self._spec_commit_graphs if size >= batch), None)
            if slots.is_cuda
            else None
        )
        if capacity is not None:
            graph, g_slots, g_prefix, g_active, _ = self._spec_commit_graphs[capacity]
            g_slots[:batch].copy_(slots)
            g_prefix[:batch].copy_(prefix_lens)
            if batch < capacity:
                g_slots[batch:].zero_()
                g_prefix[batch:].zero_()
            g_active.fill_(batch)
            graph.replay()
        else:
            offsets = slots.new_zeros(batch + 1)
            self._commit_wkv(
                slots,
                prefix_lens,
                offsets,
                self._spec_rows[batch - 1 : batch] + 1,
                decay_biases,
            )
        last = (self._spec_rows[:batch] * width + prefix_lens - 1).long()
        shift_slots = slots.long()
        self._tmix_shift_pool.index_copy_(
            1, shift_slots, self._spec_norm_tmix.index_select(1, last)
        )
        self._cmix_shift_pool.index_copy_(
            1, shift_slots, self._spec_norm_cmix.index_select(1, last)
        )


class RwkvAttention(nn.Module):
    v1_canonical: torch.Tensor

    def __init__(self, config: Any, layer_idx: int, prefix: str) -> None:
        super().__init__()
        channels = config.hidden_size
        dtype = torch.bfloat16
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = channels
        self.head_size = config.head_size
        self.num_heads = config.num_attention_heads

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

        self.r_proj = ReplicatedLinear(
            channels,
            channels,
            bias=False,
            params_dtype=dtype,
            prefix=f"{prefix}.r_proj",
        )
        self.k_proj = ReplicatedLinear(
            channels,
            channels,
            bias=False,
            params_dtype=dtype,
            prefix=f"{prefix}.k_proj",
        )
        self.v_proj = ReplicatedLinear(
            channels,
            channels,
            bias=False,
            params_dtype=dtype,
            prefix=f"{prefix}.v_proj",
        )
        self.o_proj = ReplicatedLinear(
            channels,
            channels,
            bias=False,
            params_dtype=dtype,
            prefix=f"{prefix}.o_proj",
        )
        for name in ("r_proj", "k_proj", "v_proj", "o_proj"):
            _add_lora(getattr(self, name), config, name, f"{prefix}.{name}")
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
        saved_norm: torch.Tensor | None = None,
        saved_wkv: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flashrwkv2 = _load_flashrwkv2()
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
                save_normalized=saved_norm,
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

        receptance, decay, key, value, recurrent_a, recurrent_b, gate, v_first = (
            flashrwkv2.infer_tmix_wkv_prepare_forward_varlen(
                xr,
                xw,
                xk,
                xv,
                xa,
                xg,
                self.r_proj.weight,
                self.k_proj.weight,
                self.v_proj.weight,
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
                **_lora_kwargs(self.r_proj, "receptance_"),
                **_lora_kwargs(self.k_proj, "key_"),
                **_lora_kwargs(self.v_proj, "value_"),
                head_size=self.head_size,
                batch_size=metadata.batch_size,
                max_seqlen=metadata.max_seqlen,
            )
        )
        recurrent = _wkv_recurrent(state_dtype)
        spec = metadata.spec
        if saved_wkv is not None:
            assert spec is not None
            for dest, source in zip(
                saved_wkv.unbind(),
                (decay, key, value, recurrent_a, recurrent_b),
                strict=True,
            ):
                if spec.ordinary_rows.numel():
                    torch.index_select(source, 0, spec.token_indices, out=dest)
                else:
                    dest.copy_(source)
        wkv_output = recurrent(
            receptance.view(-1, self.num_heads, self.head_size),
            decay.view(-1, self.num_heads, self.head_size),
            key.view(-1, self.num_heads, self.head_size),
            value.view(-1, self.num_heads, self.head_size),
            recurrent_a.view(-1, self.num_heads, self.head_size),
            recurrent_b.view(-1, self.num_heads, self.head_size),
            state=wkv_state,
            cu_seqlens=metadata.cu_seqlens,
            state_indices=metadata.state_indices
            if spec is None
            else spec.scratch_indices,
            decay_bias=self.w0,
            max_seqlen=metadata.max_seqlen,
            validated_metadata=ticket if spec is None else spec.scratch_ticket,
            save=False,
        )
        output = flashrwkv2.infer_tmix_readout_forward_varlen(
            wkv_output.view(-1, self.hidden_size),
            receptance,
            key,
            value,
            self.r_k.flatten().contiguous(),
            self.g_norm.weight,
            self.g_norm.bias,
            gate,
            self.o_proj.weight,
            **_lora_kwargs(self.o_proj, "output_"),
            head_size=self.head_size,
            batch_size=metadata.batch_size,
            max_seqlen=metadata.max_seqlen,
        )
        return output, residual, v_first


class RwkvFeedForward(nn.Module):
    def __init__(self, config: Any, prefix: str) -> None:
        super().__init__()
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
        saved_norm: torch.Tensor | None = None,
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
            save_normalized=saved_norm,
            deterministic=torch.are_deterministic_algorithms_enabled(),
            **_lora_kwargs(self.key, "key_"),
            **_lora_kwargs(self.value, "value_"),
        )


class RwkvDecoderLayer(nn.Module):
    def __init__(self, config: Any, prefix: str) -> None:
        super().__init__()
        layer_idx = extract_layer_index(prefix)
        self.linear_attn = RwkvAttention(config, layer_idx, f"{prefix}.linear_attn")
        self.mlp = RwkvFeedForward(config, f"{prefix}.mlp")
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
        saved_tmix: torch.Tensor | None = None,
        saved_cmix: torch.Tensor | None = None,
        saved_wkv: torch.Tensor | None = None,
        mixed_norm: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if metadata is None:
            receptance, _ = self.linear_attn.r_proj(hidden_states)
            key, _ = self.linear_attn.k_proj(hidden_states)
            value, _ = self.linear_attn.v_proj(hidden_states)
            hidden_states, _ = self.linear_attn.o_proj(receptance + key + value)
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
            saved_tmix if mixed_norm is None else mixed_norm,
            saved_wkv,
        )
        if mixed_norm is not None:
            assert metadata.spec is not None
            torch.index_select(
                mixed_norm, 0, metadata.spec.token_indices, out=saved_tmix
            )
        hidden_states, residual = self.mlp(
            residual,
            attention_output,
            self.post_attention_layernorm,
            feed_forward_shift,
            metadata,
            saved_cmix if mixed_norm is None else mixed_norm,
        )
        if mixed_norm is not None:
            assert metadata.spec is not None
            torch.index_select(
                mixed_norm, 0, metadata.spec.token_indices, out=saved_cmix
            )
        return hidden_states, residual, v_first


class RwkvModel(nn.Module):
    def __init__(self, *, irwkv_config: IrwkvConfig, prefix: str) -> None:
        super().__init__()
        config = irwkv_config.model_config.hf_config
        _validate_config(config)
        self.config = config
        mtp_enabled = getattr(config, "mtp_depth", 0) > 0
        self._fold_embedding_norm = not (
            irwkv_config.model_config.enable_prompt_embeds or mtp_enabled
        )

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
            lambda prefix: RwkvDecoderLayer(config, prefix),
            prefix=maybe_prefix(prefix, "layers"),
        )
        state_prefix = maybe_prefix(prefix, f"layers.{self.start_layer}.rwkv_state")
        self.rwkv_state = RwkvStateLayer(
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

    def forward(
        self,
        input_ids: torch.Tensor | None,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None,
    ) -> torch.Tensor | IntermediateTensors:
        flashrwkv2 = _load_flashrwkv2()
        if get_pp_group().is_first_rank:
            use_folded_embedding = inputs_embeds is None and self._embedding_norm_folded
            if inputs_embeds is None:
                assert input_ids is not None
                inputs_embeds = self.embed_input_ids(input_ids)
            if use_folded_embedding:
                hidden_states = inputs_embeds
            else:
                inputs_embeds = inputs_embeds.to(torch.bfloat16).contiguous()
                hidden_states = flashrwkv2.infer_embedding_ln0_forward_varlen(
                    inputs_embeds,
                    self.embedding_norm.weight,
                    self.embedding_norm.bias,
                    eps=self.config.layer_norm_epsilon,
                )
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
        spec = metadata.spec if metadata is not None else None
        mixed_norm = None
        state_layer = self.rwkv_state
        scratch = spec_norm_tmix = spec_norm_cmix = spec_wkv_cache = None
        cached_tokens = 0
        if spec is not None:
            assert metadata is not None
            if spec.scratch_ticket is None:
                state_layer.prepare_spec_metadata(metadata)
            if spec.ordinary_copy is not None:
                mixed_norm = torch.empty_like(hidden_states)
            cached_tokens = spec.token_indices.numel()
            scratch = state_layer._spec_scratch_handle
            spec_norm_tmix = state_layer._spec_norm_tmix
            spec_norm_cmix = state_layer._spec_norm_cmix
            spec_wkv_cache = state_layer._spec_wkv_cache
            assert scratch is not None and spec_wkv_cache is not None
            assert spec_norm_tmix is not None and spec_norm_cmix is not None
        for local_idx, layer in enumerate(
            islice(self.layers, self.start_layer, self.end_layer)
        ):
            assert isinstance(layer, RwkvDecoderLayer)
            state = None if metadata is None else state_layer.get_layer_state(local_idx)
            saved_tmix = saved_cmix = saved_wkv = None
            if spec is not None:
                assert state is not None and metadata is not None
                assert scratch is not None and spec_wkv_cache is not None
                assert spec_norm_tmix is not None and spec_norm_cmix is not None
                tmix, main, cmix = state
                scratch.copy_slots_(
                    main,
                    metadata.state_indices,
                    spec.scratch_indices,
                    validated_metadata=metadata.validated_metadata,
                )
                state = (tmix, scratch, cmix)
                saved_tmix = spec_norm_tmix[local_idx, :cached_tokens]
                saved_cmix = spec_norm_cmix[local_idx, :cached_tokens]
                saved_wkv = spec_wkv_cache[local_idx, :, :cached_tokens]
            hidden_states, residual, v_first = layer(
                hidden_states,
                residual,
                v_first,
                state,
                metadata,
                state_layer.state_dtype,
                saved_tmix,
                saved_cmix,
                saved_wkv,
                mixed_norm,
            )
            if spec is not None and spec.ordinary_copy is not None:
                assert scratch is not None
                source, destination, ticket = spec.ordinary_copy
                main.copy_slots_(
                    scratch, source, destination, validated_metadata=ticket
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


_MTP_TENSOR_NAMES = (
    "proj.weight",
    "gate.weight",
    "up.weight",
    "down.weight",
    "norm_e.weight",
    "norm_e.bias",
    "norm_h.weight",
    "norm_h.bias",
    "norm_mlp.weight",
    "norm_mlp.bias",
    "norm_out.weight",
    "norm_out.bias",
)


class RwkvForCausalLM(
    nn.Module,
    HasInnerState,
    IsAttentionFree,
    SupportsPP,
    SupportsMambaPrefixCaching,
):
    def __init__(self, *, irwkv_config: IrwkvConfig, prefix: str = "") -> None:
        super().__init__()
        config = irwkv_config.model_config.hf_config
        self.config = config
        self.irwkv_config = irwkv_config
        self.model = RwkvModel(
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
        self._mtp_weights: dict[str, torch.Tensor] = {}
        self.draft_loop = None
        if getattr(config, "mtp_depth", 0):
            for name in _MTP_TENSOR_NAMES:
                buf_name = f"_mtp_{name.replace('.', '_')}"
                self.register_buffer(buf_name, torch.empty(0, dtype=torch.bfloat16))
                getattr(self, buf_name).weight_loader_numel = 0

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def embed_for_mtp(self, input_ids: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.embedding(input_ids, self.model.embed_tokens.weight)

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
    ) -> torch.Tensor | IntermediateTensors:
        del positions, kwargs
        return self.model(input_ids, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        logits = _load_flashrwkv2().infer_head_linear_all_forward_varlen(
            hidden_states, self.lm_head.weight, **_lora_kwargs(self.lm_head, "")
        )
        return self.logits_processor(
            self.lm_head, logits[..., : self.config.vocab_size]
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        from irwkv.model_executor.model_loader.reload import weight_update_active

        def base_weights():
            for name, tensor in weights:
                if name.startswith("mtp."):
                    if getattr(self.config, "mtp_depth", 0):
                        key = name.replace("mtp.blocks.0.", "mtp.", 1)
                        self._mtp_weights[key] = tensor
                else:
                    yield name, tensor

        loaded = AutoWeightsLoader(self).load_weights(base_weights())
        if weight_update_active():
            self._reload_names.update(loaded)
        return loaded

    def get_checkpoint_optional_weights(self, loaded_weights: set[str]) -> set[str]:
        adapter_weights = {
            name
            for name, _ in self.named_parameters()
            if name.endswith((".lora_A.weight", ".lora_B.weight"))
        }
        # A base checkpoint can omit the zero-initialized adapter as a whole.
        return adapter_weights if adapter_weights.isdisjoint(loaded_weights) else set()

    def process_weights_after_loading(self) -> None:
        embedding_name = "model.embed_tokens.weight"
        loaded = self._reload_names if self._weights_processed else None
        try:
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
            if getattr(self.config, "mtp_depth", 0) and (
                self.draft_loop is None or self._mtp_weights
            ):
                self._load_draft_loop()
        finally:
            self._reload_names.clear()
        self._weights_processed = True

    def _load_draft_loop(self) -> None:
        from flashrwkv2.mtp import DraftLoop
        from safetensors.torch import load_file

        weights = self._mtp_weights
        if not weights and getattr(self, "_mtp_proj_weight", torch.empty(0)).numel():
            weights = {
                f"mtp.{name}": getattr(self, f"_mtp_{name.replace('.', '_')}")
                for name in _MTP_TENSOR_NAMES
            }
        if not weights and (sidecar := getattr(self.config, "irwkv_mtp_sidecar", None)):
            weights = {
                name.replace("mtp.blocks.0.", "mtp.", 1): tensor
                for name, tensor in load_file(sidecar).items()
            }
        if not weights:
            raise ValueError("RWKV LightMTP is enabled but no MTP weights were loaded.")
        loop = DraftLoop.from_state_dict(
            weights,
            self.lm_head.weight[: self.config.vocab_size],
            depth=self.config.mtp_depth,
            eps=self.config.mtp_norm_epsilon or self.config.layer_norm_epsilon,
            **_lora_kwargs(self.lm_head, ""),
        )
        # Keep serializable buffer views on the module without duplicating VRAM.
        for name in _MTP_TENSOR_NAMES:
            key = name.replace(".", "_")
            buf = loop._weights[key].data
            buf.weight_loader_numel = 0
            setattr(self, f"_mtp_{key}", buf)
        # The provider owns the runtime format and its shared LM-head reference.
        object.__setattr__(self, "draft_loop", loop)
        self._mtp_weights.clear()

    def process_weights_after_tensorizer_loading(self) -> None:
        if get_pp_group().is_first_rank:
            self.model._embedding_norm_folded = bool(
                self.model._embedding_norm_folded_buffer.item()
            )
            if self.model._embedding_norm_folded:
                if not self.model._fold_embedding_norm:
                    raise ValueError(
                        "Tensorized model uses a folded embedding. Reserialize it "
                        "with prompt embeddings or LightMTP enabled."
                    )
            else:
                self.model._process_embedding_norm()
        if getattr(self.config, "mtp_depth", 0):
            self._load_draft_loop()
        self._weights_processed = True
