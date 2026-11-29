# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Attention metadata for FlashRWKV2 recurrent state."""

from dataclasses import dataclass
from typing import Any

import torch

from irwkv.config import IrwkvConfig
from irwkv.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
)
from irwkv.v1.attention.backends.registry import MambaAttentionBackendEnum
from irwkv.v1.attention.backends.utils import mamba_get_block_table_tensor
from irwkv.v1.kv_cache_interface import KVCacheLayout, KVCacheSpec, MambaSpec


@dataclass(frozen=True)
class RwkvStateSpec(MambaSpec):
    """Scheduler-owned BF16 shifts and configurable recurrent state."""

    mamba_type: MambaAttentionBackendEnum = MambaAttentionBackendEnum.RWKV
    external_bytes_per_page: int = 0

    @property
    def requires_block_zeroing(self) -> bool:
        return True

    def is_uniform_with_collection(
        self, kv_cache_specs: dict[str, KVCacheSpec]
    ) -> bool:
        # PP stages can hold different layer counts but need the same slot IDs.
        return all(
            isinstance(spec, RwkvStateSpec)
            and spec.mamba_cache_mode == self.mamba_cache_mode
            and spec.num_prefill_checkpoint_blocks == self.num_prefill_checkpoint_blocks
            and spec.prefill_checkpoint_alignment == self.prefill_checkpoint_alignment
            and spec.tp_replicated == self.tp_replicated
            for spec in kv_cache_specs.values()
        )


class RwkvAttentionBackend(AttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "RWKV_ATTN"

    @staticmethod
    def get_impl_cls():
        raise NotImplementedError("RWKV executes through its fused model layer")

    @staticmethod
    def get_builder_cls() -> type["RwkvAttentionMetadataBuilder"]:
        return RwkvAttentionMetadataBuilder

    @classmethod
    def is_ssm(cls) -> bool:
        return True

    @classmethod
    def supports_kv_connector(cls) -> bool:
        return False

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        return (KVCacheLayout.LBNHC,)


@dataclass
class RwkvAttentionMetadata:
    cu_seqlens: torch.Tensor
    state_indices: torch.Tensor
    batch_size: int
    max_seqlen: int
    token_capacity: int
    sequence_capacity: int
    max_seqlen_capacity: int
    num_active_tokens: torch.Tensor | None = None
    num_active_sequences: torch.Tensor | None = None
    validated_metadata: object | None = None
    retain_ticket: bool = False
    spec: "RwkvSpecMetadata | None" = None

    @property
    def is_live(self) -> bool:
        return self.num_active_tokens is not None


@dataclass
class RwkvSpecMetadata:
    token_indices: torch.Tensor
    ordinary_rows: torch.Tensor
    scratch_indices: torch.Tensor | None = None
    scratch_ticket: object | None = None
    ordinary_copy: tuple[torch.Tensor, torch.Tensor, object] | None = None


class RwkvAttentionMetadataBuilder(AttentionMetadataBuilder[RwkvAttentionMetadata]):
    kv_cache_spec: RwkvStateSpec

    _cudagraph_support = AttentionCGSupport.ALWAYS
    reorder_batch_threshold = None

    def __init__(
        self,
        kv_cache_spec: RwkvStateSpec,
        layer_names: list[str],
        irwkv_config: IrwkvConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, irwkv_config, device)
        self.kv_cache_spec = kv_cache_spec
        self._state_layer = irwkv_config.compilation_config.static_forward_context[
            layer_names[0]
        ]
        self._mtp_enabled = self._state_layer.mtp_depth > 0
        self._device = device
        self._live_buffers: dict[
            tuple[int, int, int],
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        ] = {}
        self._live_query_layouts: dict[
            tuple[int, int, int], tuple[torch.Tensor, int]
        ] = {}
        self._captured_descriptors: set[tuple[int, int, int]] = set()
        cudagraph_mode = irwkv_config.compilation_config.cudagraph_mode
        self._use_live_metadata = bool(
            cudagraph_mode is not None and cudagraph_mode.has_full_cudagraphs()
        )

    def _state_indices(self, metadata: CommonAttentionMetadata) -> torch.Tensor:
        return mamba_get_block_table_tensor(
            metadata.block_table_tensor,
            metadata.seq_lens,
            self.kv_cache_spec,
            self.irwkv_config.cache_config.mamba_cache_mode,
        )[:, 0].contiguous()

    @staticmethod
    def _active_shape(metadata: CommonAttentionMetadata) -> tuple[int, int, int]:
        query_lens = torch.diff(metadata.query_start_loc_cpu)
        num_active_tokens = int(metadata.query_start_loc_cpu[-1])
        num_active_sequences = int(torch.count_nonzero(query_lens))
        max_seqlen = max(int(query_lens.max()), 1)
        return num_active_tokens, num_active_sequences, max_seqlen

    def _build_live(
        self,
        metadata: CommonAttentionMetadata,
        state_indices: torch.Tensor,
        *,
        for_capture: bool,
    ) -> RwkvAttentionMetadata:
        sequence_capacity = metadata.num_reqs
        token_capacity = metadata.num_actual_tokens
        max_seqlen_capacity = metadata.max_query_len
        descriptor = (
            sequence_capacity,
            token_capacity,
            max_seqlen_capacity,
        )
        buffers = self._live_buffers.get(descriptor)
        if buffers is None:
            buffers = (
                torch.empty(
                    sequence_capacity + 1,
                    dtype=torch.int32,
                    device=self._device,
                ),
                torch.empty(
                    sequence_capacity,
                    dtype=torch.int32,
                    device=self._device,
                ),
                torch.empty(1, dtype=torch.int32, device=self._device),
                torch.empty(1, dtype=torch.int32, device=self._device),
            )
            self._live_buffers[descriptor] = buffers
        (
            cu_seqlens,
            live_state_indices,
            num_active_tokens,
            num_active_sequences,
        ) = buffers
        live_state_indices.copy_(state_indices[:sequence_capacity])

        if for_capture:
            cu_seqlens.copy_(metadata.query_start_loc[: sequence_capacity + 1])
            num_active_tokens.zero_()
            num_active_sequences.zero_()
            batch_size = sequence_capacity
            self._live_query_layouts.pop(descriptor, None)
        else:
            query_layout = metadata.query_start_loc_cpu[: sequence_capacity + 1]
            cached_layout = self._live_query_layouts.get(descriptor)
            if cached_layout is None or not torch.equal(cached_layout[0], query_layout):
                num_tokens, batch_size, _ = self._active_shape(metadata)
                cu_seqlens.copy_(metadata.query_start_loc[: sequence_capacity + 1])
                num_active_tokens.fill_(num_tokens)
                num_active_sequences.fill_(batch_size)
                self._live_query_layouts[descriptor] = (
                    query_layout.clone(),
                    batch_size,
                )
            else:
                _, batch_size = cached_layout

        rwkv_metadata = RwkvAttentionMetadata(
            cu_seqlens=cu_seqlens,
            state_indices=live_state_indices,
            batch_size=batch_size,
            max_seqlen=max_seqlen_capacity,
            token_capacity=token_capacity,
            sequence_capacity=sequence_capacity,
            max_seqlen_capacity=max_seqlen_capacity,
            num_active_tokens=num_active_tokens,
            num_active_sequences=num_active_sequences,
            retain_ticket=for_capture,
        )
        if for_capture:
            self._captured_descriptors.add(descriptor)
            self._state_layer.warmup_live_metadata(rwkv_metadata)
        elif descriptor not in self._captured_descriptors:
            rwkv_metadata.validated_metadata = (
                self._state_layer.prepare_metadata_ticket(rwkv_metadata)
            )
        return rwkv_metadata

    def build_for_cudagraph_capture(
        self, common_attn_metadata: CommonAttentionMetadata
    ) -> RwkvAttentionMetadata:
        return self._build_live(
            common_attn_metadata,
            self._state_indices(common_attn_metadata),
            for_capture=True,
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> RwkvAttentionMetadata:
        del common_prefix_len, fast_build
        state_indices = self._state_indices(common_attn_metadata)
        descriptor = (
            common_attn_metadata.num_reqs,
            common_attn_metadata.num_actual_tokens,
            common_attn_metadata.max_query_len,
        )
        if self._use_live_metadata and (
            not self._mtp_enabled or descriptor in self._captured_descriptors
        ):
            return self._build_live(
                common_attn_metadata, state_indices, for_capture=False
            )

        num_tokens, batch_size, max_seqlen = self._active_shape(common_attn_metadata)
        metadata = RwkvAttentionMetadata(
            cu_seqlens=common_attn_metadata.query_start_loc,
            state_indices=state_indices,
            batch_size=batch_size,
            max_seqlen=max_seqlen,
            token_capacity=num_tokens,
            sequence_capacity=batch_size,
            max_seqlen_capacity=max_seqlen,
        )
        if self._mtp_enabled:
            metadata.num_active_tokens = metadata.cu_seqlens[-1:]
            metadata.num_active_sequences = state_indices.new_full((1,), batch_size)
        metadata.validated_metadata = self._state_layer.prepare_metadata_ticket(
            metadata
        )
        return metadata


def get_rwkv_metadata() -> RwkvAttentionMetadata | None:
    """Return the current RWKV metadata without importing the model module."""
    from irwkv.forward_context import get_forward_context

    raw_metadata: Any = get_forward_context().attn_metadata
    if isinstance(raw_metadata, RwkvAttentionMetadata):
        return raw_metadata
    if isinstance(raw_metadata, list):
        raw_metadata = raw_metadata[0]
    if not isinstance(raw_metadata, dict):
        return None
    for metadata in raw_metadata.values():
        if isinstance(metadata, RwkvAttentionMetadata):
            return metadata
    return None
