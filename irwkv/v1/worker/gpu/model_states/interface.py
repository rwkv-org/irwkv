# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, ClassVar, cast

import torch
import torch.nn as nn

from irwkv.config import IrwkvConfig
from irwkv.config.compilation import CUDAGraphMode
from irwkv.model_executor.models.interfaces import (
    SupportsEncoderCudaGraph,
    supports_encoder_cudagraph,
)
from irwkv.tasks import GenerationTask
from irwkv.v1.attention.backend import AttentionCGSupport
from irwkv.v1.core.sched.output import NewRequestData
from irwkv.v1.kv_cache_interface import KVCacheConfig
from irwkv.v1.worker.encoder_cudagraph import EncoderCudaGraphManager
from irwkv.v1.worker.gpu.block_table import BlockTables
from irwkv.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from irwkv.v1.worker.gpu.mm.encoder_cache import EncoderCache
from irwkv.v1.worker.gpu.mm.encoder_runner import EncoderRunner
from irwkv.v1.worker.gpu.states import RequestState
from irwkv.v1.worker.gpu.structured_outputs import StructuredOutputsWorker
from irwkv.v1.worker.utils import AttentionGroup


class ModelSpecificAttnMetadata:
    """Base class for model-specific attention metadata."""

    def get_extra_common_attn_kwargs(
        self, kv_cache_group_id: int, num_reqs: int
    ) -> dict[str, Any]:
        return {}

    def get_extra_attn_kwargs(
        self, attn_metadata_builder: Any, num_reqs: int
    ) -> dict[str, Any]:
        return {}


class ModelState(ABC):
    requires_cudagraph_max_query_len: ClassVar[bool] = False
    supports_prompt_embeds: ClassVar[bool] = False
    """Whether this state implements user-provided prompt embeddings."""

    def __init__(
        self,
        irwkv_config: IrwkvConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ) -> None:
        self.irwkv_config = irwkv_config
        self.model_config = irwkv_config.model_config
        self.scheduler_config = irwkv_config.scheduler_config
        self.model = model
        self.device = device

        self.max_num_reqs = self.scheduler_config.max_num_seqs
        self.max_num_tokens = self.scheduler_config.max_num_batched_tokens
        self.inputs_embeds_size = self.model_config.get_inputs_embeds_size()
        self.dtype = self.model_config.dtype

        self.supports_mm_inputs = encoder_cache is not None
        if encoder_cache is not None:
            enable_encoder_cuda_graph = (
                not self.model_config.enforce_eager
                and irwkv_config.compilation_config.cudagraph_mm_encoder
                and supports_encoder_cudagraph(model)
            )
            cudagraph_manager = (
                EncoderCudaGraphManager(
                    irwkv_config=irwkv_config,
                    device=device,
                    dtype=self.dtype,
                    model=cast(SupportsEncoderCudaGraph, model),
                )
                if enable_encoder_cuda_graph
                else None
            )

            self.encoder_cache = encoder_cache
            observability_config = irwkv_config.observability_config
            self.encoder_runner = EncoderRunner(
                model=self.model,
                max_num_tokens=self.max_num_tokens,
                hidden_size=self.inputs_embeds_size,
                encoder_cache=encoder_cache,
                dtype=self.dtype,
                device=self.device,
                cudagraph_manager=cudagraph_manager,
                enable_timing=bool(
                    observability_config
                    and observability_config.enable_mm_processor_stats
                ),
            )

    @property
    def max_model_len(self) -> int:
        # Auto-fit can reduce the limit after model state initialization.
        return self.model_config.max_model_len

    def get_supported_generation_tasks(self) -> tuple[GenerationTask, ...]:
        from irwkv.model_executor.models.interfaces import (
            supports_realtime,
            supports_transcription,
        )
        from irwkv.model_executor.models.interfaces_base import is_text_generation_model

        supported_tasks = list[GenerationTask]()
        if is_text_generation_model(self.model):
            supported_tasks.append("generate")
        if supports_transcription(self.model):
            if self.model.supports_transcription_only:
                return ("transcription",)
            supported_tasks.append("transcription")
        if supports_realtime(self.model):
            supported_tasks.append("realtime")
        return tuple(supported_tasks)

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        return None

    def remove_request(self, req_id: str) -> None:
        return None

    def preempt_request(self, req_id: str) -> None:
        return None

    def apply_staged_writes(self) -> None:
        return None

    def reset_recurrent_state(self) -> None:
        """Reset model-owned recurrent state in place."""
        return None

    def initialize_kv_cache(
        self, kv_cache_config: KVCacheConfig, block_tables: BlockTables
    ) -> None:
        """Hook run after the KV cache tensors are allocated and bound."""
        return None

    def capture_inner_cudagraphs(
        self,
        input_buffers: InputBuffers,
        block_tables: BlockTables,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
    ) -> None:
        """Capture the CUDA graphs this state runs inside the model's forward."""
        return None

    def reset_kv_cache_blocks(self, block_ids: Sequence[int]) -> bool:
        """Reset model-owned state for freshly allocated scheduler blocks."""
        return False

    def copy_kv_cache_blocks(self, block_copies: Sequence[tuple[int, int]]) -> bool:
        """Apply simultaneous model-owned state copies for scheduler blocks."""
        return False

    def get_additional_cg_support(self) -> tuple[AttentionCGSupport, str | None]:
        """Cudagraph support of attention groups this ModelState builds outside
        ``init_attn_backend`` (e.g. encoder-only layers).

        Returns the minimum support level and its backend name. The default of
        ``ALWAYS`` imposes no extra constraint on the runner's cudagraph mode.
        """
        return AttentionCGSupport.ALWAYS, None

    def preprocess_state(
        self,
        input_batch: InputBatch,
        block_tables: tuple[torch.Tensor, ...],
        kv_cache_config: KVCacheConfig,
        num_computed_tokens: torch.Tensor,
    ) -> None:
        """Hook run on real batches before the forward pass (after block tables
        are gathered). Used by mamba "align" prefix caching to pre-copy state
        across block boundaries. No-op by default."""
        return None

    def postprocess_state(
        self,
        idx_mapping: torch.Tensor,
        num_sampled: torch.Tensor,
        num_computed_tokens: torch.Tensor | None = None,
    ) -> None:
        return None

    @abstractmethod
    def prepare_inputs_embeds(
        self,
        scheduled_encoder_inputs: dict[str, list[int]],
        input_batch: InputBatch,
        req_states: RequestState,
    ) -> torch.Tensor | None:
        """Prepare the ``inputs_embeds`` tensor for the current forward pass."""
        raise NotImplementedError

    def dummy_inputs_embeds(self, num_tokens: int) -> torch.Tensor | None:
        """Pre-allocated inputs_embeds buffer for dummy runs (contents unused)."""
        return None

    def execute_mm_encoder(
        self, scheduled_encoder_inputs: dict[str, list[int]]
    ) -> None:
        """Run the multi-modal encoder and cache its outputs by `mm_hash`.

        The encode half of `get_mm_embeddings`, without the gather, for callers
        that run no language model.
        """
        mm_hashes, mm_kwargs = self.encoder_runner.prepare_mm_inputs(
            scheduled_encoder_inputs
        )
        if mm_kwargs:
            with self.encoder_runner.timed_encoder_operation(
                scheduled_encoder_inputs.keys()
            ):
                encoder_outputs = self.encoder_runner.execute_mm_encoder(mm_kwargs)
            self.encoder_cache.encoder_outputs.update(zip(mm_hashes, encoder_outputs))

    def gather_mm_embeddings(
        self, input_batch: InputBatch
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        """Gather cached multimodal embeddings."""
        return self.encoder_runner.gather_mm_embeddings(
            input_batch.req_ids,
            input_batch.num_tokens,
            input_batch.num_scheduled_tokens,
            input_batch.query_start_loc_np,
            input_batch.prefill_len_np,
            input_batch.num_computed_tokens_np,
        )

    @abstractmethod
    def prepare_inputs(
        self, input_batch: InputBatch, req_states: RequestState
    ) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def prepare_attn(
        self,
        input_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        for_capture: bool = False,
        ubatch_idx: int = 0,
    ) -> dict[str, Any]:
        raise NotImplementedError

    def custom_sampler(self, sampler: Any) -> Any | None:
        """Wrap or replace the default sampler.

        Called after model loading with the already-constructed base
        ``Sampler``. Return ``None`` to keep it, or a replacement sampler.
        """
        return None

    def custom_sample(
        self,
        model: nn.Module,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        grammar_output: Any | None,
    ) -> Any | None:
        """Optionally sample directly from hidden states."""
        return None

    structured_outputs_worker: StructuredOutputsWorker | None = None
    """The runner's grammar bitmask worker, bound once samplers are set up, for
    ``custom_sample`` implementations that apply grammar masks themselves."""

    num_new_sampled_tokens_per_step: int = 1
    """New tokens sampled on each decode step 
    (excluding accepted draft tokens, a.k.a num bonus tokens)."""
