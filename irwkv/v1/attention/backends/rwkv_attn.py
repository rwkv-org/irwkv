# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Attention metadata for FlashRWKV2 recurrent state."""

from dataclasses import dataclass
from typing import Any

import numpy as np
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
from irwkv.v1.worker.gpu.buffer_utils import UvaBackedTensor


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
            and spec.num_speculative_blocks == self.num_speculative_blocks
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
    rosa_slot_indices: torch.Tensor | None = None
    rosa_ticket: object | None = None
    rosa_live_layout: tuple[torch.Tensor, np.ndarray | None] | None = None
    spec_state_indices: torch.Tensor | None = None
    prev_accepted_idx: torch.Tensor | None = None

    @property
    def is_live(self) -> bool:
        return self.num_active_tokens is not None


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
        self._device = device
        if (
            hasattr(self._state_layer, "rosa_state")
            or kv_cache_spec.num_speculative_blocks
        ):
            capacity = irwkv_config.scheduler_config.max_num_seqs
            self._request_staging = UvaBackedTensor((capacity, 2), torch.int32)
            self._dummy_request_slots = np.arange(capacity, dtype=np.int32) + capacity

        self._live_buffers: dict[
            tuple[int, int, int],
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        ] = {}
        self._live_query_layouts: dict[
            tuple[int, int, int], tuple[torch.Tensor, int]
        ] = {}
        self._spec_buffers: dict[
            tuple[int, int, int], tuple[torch.Tensor, torch.Tensor]
        ] = {}
        self._rosa_slots: dict[tuple[int, int, int], torch.Tensor] = {}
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
        )

    def _stage_requests(
        self, metadata: CommonAttentionMetadata, capacity: int
    ) -> torch.Tensor:
        staging = self._request_staging.np[:capacity]
        staging[:, 0] = self._dummy_request_slots[:capacity]
        staging[:, 1] = 0
        if metadata.req_idx is not None:
            req_idx = metadata.req_idx[:capacity]
            np.copyto(staging[: len(req_idx), 0], req_idx, where=req_idx >= 0)
        if metadata.is_prefilling is not None:
            prefilling = metadata.is_prefilling.numpy()[:capacity]
            staging[: len(prefilling), 1] = prefilling
        return self._request_staging.copy_to_uva(capacity)

    def _get_spec_slots(
        self,
        metadata: CommonAttentionMetadata,
        state_indices: torch.Tensor,
        staged: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        width = self.kv_cache_spec.num_speculative_blocks + 1
        if width == 1:
            return None, None
        assert staged is not None
        rows = state_indices.shape[0]
        spec_indices = state_indices[:, :width].contiguous().clone()
        lengths = (
            metadata.query_start_loc[1 : rows + 1] - metadata.query_start_loc[:rows]
        )
        spec_indices[:, 1].masked_fill_((lengths > width) | (staged[:, 1] != 0), -1)
        accepted = self._state_layer.num_accepted_tokens_gpu
        slots = staged[:, 0].long()
        valid = slots < accepted.numel()
        previous = torch.where(
            valid, accepted[slots.clamp_max(accepted.numel() - 1)] - 1, 0
        )
        return spec_indices, previous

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
        live_state_indices.copy_(state_indices[:sequence_capacity, 0])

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

        has_rosa = hasattr(self._state_layer, "rosa_state")
        staged = (
            self._stage_requests(metadata, sequence_capacity)
            if has_rosa or self.kv_cache_spec.num_speculative_blocks
            else None
        )
        rosa_slots = staged[:, 0] if has_rosa and staged is not None else None
        if rosa_slots is not None:
            live_slots = self._rosa_slots.get(descriptor)
            if live_slots is None:
                rosa_slots = rosa_slots.clone()
                self._rosa_slots[descriptor] = rosa_slots
            else:
                live_slots.copy_(rosa_slots)
                rosa_slots = live_slots

        spec_indices, previous = self._get_spec_slots(metadata, state_indices, staged)
        if spec_indices is not None:
            stable = self._spec_buffers.get(descriptor)
            if stable is None:
                self._spec_buffers[descriptor] = spec_indices, previous
            else:
                stable[0].copy_(spec_indices)
                stable[1].copy_(previous)
                spec_indices, previous = stable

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
            rosa_slot_indices=rosa_slots,
            spec_state_indices=spec_indices,
            prev_accepted_idx=previous,
        )
        if has_rosa and not for_capture:
            rwkv_metadata.rosa_live_layout = (
                metadata.query_start_loc_cpu[: sequence_capacity + 1],
                metadata.req_idx,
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
        if self._use_live_metadata:
            return self._build_live(
                common_attn_metadata, state_indices, for_capture=False
            )

        num_tokens, batch_size, max_seqlen = self._active_shape(common_attn_metadata)
        has_rosa = hasattr(self._state_layer, "rosa_state")
        staged = (
            self._stage_requests(common_attn_metadata, batch_size)
            if has_rosa or self.kv_cache_spec.num_speculative_blocks
            else None
        )
        spec_indices, previous = self._get_spec_slots(
            common_attn_metadata, state_indices, staged
        )
        metadata = RwkvAttentionMetadata(
            cu_seqlens=common_attn_metadata.query_start_loc,
            state_indices=state_indices[:, 0].contiguous(),
            batch_size=batch_size,
            max_seqlen=max_seqlen,
            token_capacity=num_tokens,
            sequence_capacity=batch_size,
            max_seqlen_capacity=max_seqlen,
            rosa_slot_indices=(
                staged[:, 0].contiguous() if has_rosa and staged is not None else None
            ),
            spec_state_indices=spec_indices,
            prev_accepted_idx=previous,
        )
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
