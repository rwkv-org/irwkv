# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MRV2 request state for RWKV recurrent-state lifecycle management."""

import copy
from collections.abc import Sequence
from typing import Any, cast

import numpy as np
import torch
import torch.nn as nn

from irwkv.config import IrwkvConfig
from irwkv.model_executor.models.rwkv import _load_flashrwkv2
from irwkv.sampling_params import SamplingParams
from irwkv.utils.torch_utils import async_tensor_h2d
from irwkv.v1.core.sched.output import NewRequestData
from irwkv.v1.kv_cache_interface import KVCacheConfig
from irwkv.v1.worker.gpu.buffer_utils import UvaBackedTensor
from irwkv.v1.worker.gpu.input_batch import InputBatch, get_num_sampled_and_rejected
from irwkv.v1.worker.gpu.mm.encoder_cache import EncoderCache
from irwkv.v1.worker.gpu.model_states.default import DefaultModelState
from irwkv.v1.worker.gpu.sample.bad_words import BadWordsState
from irwkv.v1.worker.gpu.sample.logit_bias import LogitBiasState
from irwkv.v1.worker.gpu.sample.logits_processor.interface import LogitsContext
from irwkv.v1.worker.gpu.sample.output import SamplerOutput
from irwkv.v1.worker.gpu.sample.sampler import Sampler
from irwkv.v1.worker.gpu.structured_outputs import StructuredOutputsWorker


class _RwkvSamplingGraph:
    def __init__(
        self,
        model: nn.Module,
        sample: Any,
        penalties: torch.Tensor,
        states: torch.Tensor,
        capacity: int,
    ) -> None:
        device = penalties.device
        hidden_size = model.lm_head.weight.shape[1]
        generator = torch.Generator(device=device).manual_seed(0)
        self.hidden_states = torch.randn(
            capacity,
            hidden_size,
            dtype=torch.bfloat16,
            device=device,
            generator=generator,
        )
        self.slot_indices = torch.arange(capacity, dtype=torch.int32, device=device)
        self.presence_penalty = torch.zeros(capacity, device=device)
        self.frequency_penalty = torch.zeros(capacity, device=device)
        self.penalty_decay = torch.ones(capacity, device=device)
        self.temperature = torch.zeros(capacity, device=device)
        self.top_k = torch.full((capacity,), -1, dtype=torch.int32, device=device)
        self.top_p = torch.ones(capacity, device=device)
        self.num_active = torch.full((1,), capacity, dtype=torch.int32, device=device)

        def compute_logits() -> torch.Tensor:
            return model.compute_logits(self.hidden_states)

        def sample_logits(logits: torch.Tensor) -> torch.Tensor:
            return sample(
                logits,
                penalties,
                states,
                self.slot_indices,
                presence_penalty=self.presence_penalty,
                frequency_penalty=self.frequency_penalty,
                penalty_decay=self.penalty_decay,
                temperature=self.temperature,
                top_k=self.top_k,
                top_p=self.top_p,
                sample_capacity=capacity,
                num_active_samples=self.num_active,
            )

        capture_stream = torch.cuda.Stream(device=device)
        capture_stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(capture_stream):
            for _ in range(2):
                sample_logits(compute_logits())
        torch.cuda.current_stream(device).wait_stream(capture_stream)
        # Separate graphs let grammar and min-p mask logits before sampling.
        self.logits_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.logits_graph, stream=capture_stream):
            self.logits = compute_logits()
        self.sample_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(
            self.sample_graph, pool=self.logits_graph.pool(), stream=capture_stream
        ):
            self.sampled = sample_logits(self.logits)


class RwkvSampler(Sampler):
    """FlashRWKV2 Rapid-Sampling with state isolated by request slot."""

    def __init__(
        self,
        sampler: Sampler,
        model: nn.Module,
        capture_graphs: bool,
    ) -> None:
        self.__dict__.update(sampler.__dict__)
        if self.logits_processors[3:]:
            raise ValueError(
                "RWKV Rapid-Sampling does not support custom logits processors"
            )
        flashrwkv2 = _load_flashrwkv2()
        self._sample = flashrwkv2.infer_sampling_six_parameter_forward_varlen
        self._setup_sampling_states = flashrwkv2.setup_sampling_states
        max_num_reqs = self.sampling_states.max_num_reqs
        vocab_size = self.sampling_states.vocab_size
        device = self.req_states.device

        self._logit_bias_state = cast(LogitBiasState, self.logits_processors[0])
        self._bad_words_state = cast(BadWordsState, self.logits_processors[2])
        self._rapid_penalties = torch.zeros(
            max_num_reqs, vocab_size, dtype=torch.float32, device=device
        )
        self._rapid_sampling_states = self._setup_sampling_states(0, max_num_reqs)
        self._presence_penalty = UvaBackedTensor(max_num_reqs, dtype=torch.float32)
        self._frequency_penalty = UvaBackedTensor(max_num_reqs, dtype=torch.float32)
        self._penalty_decay = UvaBackedTensor(max_num_reqs, dtype=torch.float32)
        self._penalty_decay.np.fill(1.0)
        self._penalty_decay.copy_to_uva()
        self._active_rows = UvaBackedTensor(max_num_reqs, dtype=torch.int64)
        self._active_slots = UvaBackedTensor(max_num_reqs, dtype=torch.int32)
        self._preserved_requests: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self._new_requests: list[
            tuple[int, tuple[torch.Tensor, torch.Tensor] | None]
        ] = []
        self._input_batch: InputBatch | None = None
        self._graph_cu_num_logits = UvaBackedTensor(max_num_reqs + 1, dtype=torch.int32)
        self._sampling_graphs: dict[int, _RwkvSamplingGraph] = {}
        if capture_graphs:
            capacities = (1, 2, 4, 8, 16, 32, 64, 128, 256, 320, 512)
            for capacity in capacities:
                if capacity <= max_num_reqs:
                    self._sampling_graphs[capacity] = _RwkvSamplingGraph(
                        model,
                        self._sample,
                        self._rapid_penalties,
                        self._rapid_sampling_states,
                        capacity,
                    )
            if max_num_reqs not in self._sampling_graphs:
                self._sampling_graphs[max_num_reqs] = _RwkvSamplingGraph(
                    model,
                    self._sample,
                    self._rapid_penalties,
                    self._rapid_sampling_states,
                    max_num_reqs,
                )

    def sample_hidden_states(
        self,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        grammar_output: Any | None,
        structured_outputs_worker: StructuredOutputsWorker | None = None,
    ) -> SamplerOutput | None:
        idx_mapping_np = input_batch.idx_mapping_np
        if (
            self.compute_nans
            or self.get_logprobs_dims(idx_mapping_np) is not None
            or np.any(self.needs_logits_processing[idx_mapping_np])
            or not self._sampling_graphs
        ):
            return None

        num_reqs = input_batch.num_reqs
        finishes_prefill = (
            input_batch.num_computed_prefill_tokens_np[:num_reqs]
            + input_batch.num_scheduled_tokens[:num_reqs]
            >= input_batch.prefill_len_np[:num_reqs]
        )
        active_rows_np = np.flatnonzero(finishes_prefill)
        num_active = len(active_rows_np)
        if num_active == 0:
            return None

        apply_grammar_bitmask = None
        if grammar_output is not None:
            assert structured_outputs_worker is not None
            # Offsets into the compacted graph logits: one row per sampling
            # request, none for requests still mid-prefill. The scheduler never
            # asks the latter for a grammar mask.
            cu_num_logits_np = self._graph_cu_num_logits.np[: num_reqs + 1]
            cu_num_logits_np[0] = 0
            np.cumsum(finishes_prefill, out=cu_num_logits_np[1:])
            graph_batch = copy.copy(input_batch)
            graph_batch.cu_num_logits_np = cu_num_logits_np
            graph_batch.cu_num_logits = self._graph_cu_num_logits.copy_to_uva(
                num_reqs + 1
            )

            def apply_grammar_bitmask(logits: torch.Tensor) -> None:
                structured_outputs_worker.apply_grammar_bitmask(
                    logits,
                    graph_batch,
                    grammar_output.structured_output_request_ids,
                    grammar_output.grammar_bitmask,
                )

        capacity = next(size for size in self._sampling_graphs if size >= num_active)
        sampling_graph = self._sampling_graphs[capacity]
        active_slots_np = idx_mapping_np[active_rows_np]
        self._active_rows.np[:num_active] = active_rows_np
        self._active_slots.np[:num_active] = active_slots_np
        active_rows = self._active_rows.copy_to_uva(num_active)
        active_slots = self._active_slots.copy_to_uva(num_active)
        active_slots_i64 = input_batch.idx_mapping[active_rows]

        sampling_graph.hidden_states[:num_active].copy_(
            hidden_states.index_select(0, active_rows)
        )
        sampling_graph.slot_indices[:num_active].copy_(active_slots)
        sampling_graph.presence_penalty[:num_active].copy_(
            self._presence_penalty.gpu[active_slots_i64]
        )
        sampling_graph.frequency_penalty[:num_active].copy_(
            self._frequency_penalty.gpu[active_slots_i64]
        )
        sampling_graph.penalty_decay[:num_active].copy_(
            self._penalty_decay.gpu[active_slots_i64]
        )
        sampling_graph.temperature[:num_active].copy_(
            self.sampling_states.temperature.gpu[active_slots_i64]
        )
        sampling_graph.top_k[:num_active].copy_(
            self.sampling_states.top_k.gpu[active_slots_i64]
        )
        sampling_graph.top_p[:num_active].copy_(
            self.sampling_states.top_p.gpu[active_slots_i64]
        )
        sampling_graph.num_active.fill_(num_active)
        sampling_graph.logits_graph.replay()
        if apply_grammar_bitmask is not None:
            apply_grammar_bitmask(sampling_graph.logits)
        if np.any(self.sampling_states.min_p.np[active_slots_np]):
            self._apply_min_p(
                sampling_graph.logits[:num_active],
                active_slots_i64,
                sampling_graph.temperature[:num_active],
            )
        sampling_graph.sample_graph.replay()

        sampled = torch.zeros(num_reqs, dtype=torch.int64, device=hidden_states.device)
        sampled[active_rows] = sampling_graph.sampled[:num_active].to(torch.int64)
        num_sampled, num_rejected = get_num_sampled_and_rejected(
            input_batch.seq_lens.new_ones(num_reqs),
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            self.req_states.prefill_len.gpu,
        )
        return SamplerOutput(
            sampled_token_ids=sampled.view(-1, 1),
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
        )

    def stage_request(self, req_idx: int, req_id: str) -> None:
        self._new_requests.append((req_idx, self._preserved_requests.pop(req_id, None)))

    def preempt_request(self, req_id: str) -> None:
        req_idx = self.req_states.req_id_to_index[req_id]
        state = self._rapid_sampling_states[req_idx]
        penalties = self._rapid_penalties[req_idx]
        self._preserved_requests[req_id] = (
            torch.empty_like(state, device="cpu", pin_memory=state.is_cuda).copy_(
                state, non_blocking=True
            ),
            torch.empty_like(
                penalties, device="cpu", pin_memory=penalties.is_cuda
            ).copy_(penalties, non_blocking=True),
        )

    def remove_request(self, req_id: str) -> None:
        if req_id not in self.req_states.req_id_to_index:
            self._preserved_requests.pop(req_id, None)

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> None:
        self.sampling_states.add_request(req_idx, sampling_params)
        self._logit_bias_state.add_request(req_idx, sampling_params)
        self._bad_words_state.add_request(req_idx, sampling_params)
        self.logprob_token_ids_state.add_request(req_idx, sampling_params)
        self.thinking_budget_state.add_request(req_idx, sampling_params)

        self._presence_penalty.np[req_idx] = sampling_params.presence_penalty
        self._frequency_penalty.np[req_idx] = sampling_params.frequency_penalty
        self._penalty_decay.np[req_idx] = sampling_params.penalty_decay
        self.needs_logits_processing[req_idx] = (
            self._logit_bias_state.use_logit_bias[req_idx]
            or self._bad_words_state.num_bad_words.np[req_idx] > 0
            or (
                self.thinking_budget_state.enabled
                and self.thinking_budget_state.use_thinking_budget[req_idx]
            )
        )

    def apply_staged_writes(self) -> None:
        self.sampling_states.apply_staged_writes()
        self._logit_bias_state.apply_staged_writes()
        self._bad_words_state.apply_staged_writes()
        self.logprob_token_ids_state.apply_staged_writes()
        self.thinking_budget_state.apply_staged_writes()
        self._presence_penalty.copy_to_uva()
        self._frequency_penalty.copy_to_uva()
        self._penalty_decay.copy_to_uva()

        for req_idx, preserved in self._new_requests:
            if preserved is None:
                seed = int(self.sampling_states.seeds.np[req_idx])
                request_state = self._setup_sampling_states(seed, 1)
                self._rapid_sampling_states[req_idx].copy_(request_state[0])
                self._rapid_penalties[req_idx].zero_()
            else:
                request_state, penalties = preserved
                # Snapshot and restore are ordered on the model execution stream.
                self._rapid_sampling_states[req_idx].copy_(
                    request_state, non_blocking=True
                )
                self._rapid_penalties[req_idx].copy_(penalties, non_blocking=True)
        self._new_requests.clear()

    def __call__(
        self,
        logits: torch.Tensor,
        input_batch: InputBatch,
    ) -> SamplerOutput:
        self._input_batch = input_batch
        return super().__call__(logits, input_batch)

    def _apply_logits_processors(
        self,
        logits: torch.Tensor,
        slots: torch.Tensor,
        slots_np: np.ndarray,
        pos: torch.Tensor,
        input_ids: torch.Tensor,
        local_pos: torch.Tensor,
        seq_lens_upper_bound_np: np.ndarray,
    ) -> torch.Tensor:
        if not np.any(self.needs_logits_processing[slots_np]):
            return logits

        logits = torch.empty_like(logits, dtype=torch.float32).copy_(logits)
        ctx = LogitsContext(
            expanded_idx_mapping=slots,
            idx_mapping=slots,
            idx_mapping_np=slots_np,
            expanded_local_pos=local_pos,
            input_ids=input_ids,
            pos=pos,
            seq_lens_upper_bound_np=seq_lens_upper_bound_np,
        )
        logits = self._logit_bias_state.apply(logits, ctx)
        logits = self._bad_words_state.apply(logits, ctx)
        self.thinking_budget_state.apply(logits, ctx)
        return logits

    def _apply_min_p(
        self,
        logits: torch.Tensor,
        slots: torch.Tensor,
        temperature: torch.Tensor,
    ) -> None:
        # Compute the cutoff in unscaled logit space using Rapid-Sampling's
        # current penalties and effective temperature. The provider still
        # applies both controls and updates the persistent state.
        logits.nan_to_num_(nan=0.0, posinf=torch.inf, neginf=-torch.inf)
        scores = self._rapid_penalties.index_select(0, slots)
        torch.sub(logits, scores, out=scores)
        min_p = self.sampling_states.min_p.gpu[slots]
        cutoff = temperature.clamp(0.001, 1000.0) * min_p.log()
        threshold = scores.amax(dim=-1) + cutoff
        logits.masked_fill_(scores < threshold[:, None], -torch.inf)

    def sample(
        self,
        logits: torch.Tensor,
        expanded_idx_mapping: torch.Tensor,
        idx_mapping: torch.Tensor,
        idx_mapping_np: np.ndarray,
        pos: torch.Tensor,
        input_ids: torch.Tensor,
        expanded_local_pos: torch.Tensor,
        seq_lens_upper_bound_np: np.ndarray,
        return_logprobs: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del return_logprobs
        input_batch = self._input_batch
        assert input_batch is not None
        if expanded_idx_mapping.shape != idx_mapping.shape:
            raise ValueError("RWKV Rapid-Sampling does not support expanded logits")

        num_reqs = input_batch.num_reqs
        finishes_prefill = (
            input_batch.num_computed_prefill_tokens_np[:num_reqs]
            + input_batch.num_scheduled_tokens[:num_reqs]
            >= input_batch.prefill_len_np[:num_reqs]
        )
        active_rows_np = np.flatnonzero(finishes_prefill)
        num_active = len(active_rows_np)
        sampled = torch.zeros(num_reqs, dtype=torch.int64, device=logits.device)
        if num_active == 0:
            return sampled, logits

        active_slots_np = idx_mapping_np[active_rows_np]
        self._active_rows.np[:num_active] = active_rows_np
        self._active_slots.np[:num_active] = active_slots_np
        active_rows = self._active_rows.copy_to_uva(num_active)
        active_slots = self._active_slots.copy_to_uva(num_active)
        active_slots_i64 = idx_mapping[active_rows]
        active_logits = logits if num_active == num_reqs else logits[active_rows]
        active_logits = self._apply_logits_processors(
            active_logits,
            active_slots_i64,
            active_slots_np,
            pos[active_rows],
            input_ids[active_rows],
            expanded_local_pos[active_rows],
            seq_lens_upper_bound_np[active_rows_np],
        )
        temperature = self.sampling_states.temperature.gpu[active_slots_i64]
        if np.any(self.sampling_states.min_p.np[active_slots_np]):
            if active_logits is logits:
                active_logits = active_logits.clone()
            self._apply_min_p(active_logits, active_slots_i64, temperature)
        sampled_active = self._sample(
            active_logits,
            self._rapid_penalties,
            self._rapid_sampling_states,
            active_slots,
            presence_penalty=self._presence_penalty.gpu[active_slots_i64],
            frequency_penalty=self._frequency_penalty.gpu[active_slots_i64],
            penalty_decay=self._penalty_decay.gpu[active_slots_i64],
            temperature=temperature,
            top_k=self.sampling_states.top_k.gpu[active_slots_i64],
            top_p=self.sampling_states.top_p.gpu[active_slots_i64],
        )
        sampled[active_rows] = sampled_active.to(torch.int64)
        return sampled, logits


class RwkvModelState(DefaultModelState):
    """Route scheduler block lifecycle events through FlashRWKV2 state handles."""

    requires_cudagraph_max_query_len = True

    def __init__(
        self,
        irwkv_config: IrwkvConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ) -> None:
        super().__init__(irwkv_config, model, encoder_cache, device)
        self._state_layer = model.get_rwkv_state_layer()
        self._align_mode = irwkv_config.cache_config.mamba_cache_mode == "align"
        block_size = irwkv_config.cache_config.mamba_block_size
        assert block_size is not None
        self._block_size = block_size
        self._state_block_columns = np.full(self.max_num_reqs, -1, dtype=np.int32)
        self._state_num_computed_tokens = np.zeros(self.max_num_reqs, dtype=np.int64)
        self._rwkv_group_id: int | None = None
        self._sampler: RwkvSampler | None = None
        self._model = model
        self.mtp_depth = getattr(model.config, "mtp_depth", 0)
        self.mtp_speculator = None
        self._mtp_eligible_mask = np.zeros(self.max_num_reqs, dtype=bool)
        self._mtp_verify_slots: torch.Tensor | None = None
        self._align_verify_slots: tuple[np.ndarray, torch.Tensor] | None = None
        self._align_commit_counts: tuple[np.ndarray, torch.Tensor] | None = None
        cudagraph_mode = irwkv_config.compilation_config.cudagraph_mode
        self._capture_sampling_graphs = bool(
            cudagraph_mode is not None and cudagraph_mode.has_full_cudagraphs()
        )
        if self.mtp_depth:
            from irwkv.v1.worker.gpu.rwkv_mtp_spec import RwkvMtpSpeculator

            self.mtp_speculator = RwkvMtpSpeculator(
                model, self.max_num_reqs, self._capture_sampling_graphs
            )

    def custom_sampler(self, sampler: Any) -> Any:
        self._sampler = RwkvSampler(
            sampler,
            self._model,
            self._capture_sampling_graphs,
        )
        return self._sampler

    def custom_sample(
        self,
        model: nn.Module,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        grammar_output: Any | None,
    ) -> SamplerOutput | None:
        del model
        if self._sampler is None:
            return None
        return self._sampler.sample_hidden_states(
            hidden_states,
            input_batch,
            grammar_output,
            self.structured_outputs_worker,
        )

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        super().add_request(req_index, new_req_data)
        if self.mtp_speculator is not None:
            from irwkv.v1.worker.gpu.rwkv_mtp_spec import mtp_eligible

            self._apply_align_commit_counts()
            params = new_req_data.sampling_params
            self._mtp_eligible_mask[req_index] = params is not None and mtp_eligible(
                params, self._model.config.vocab_size
            )
        if self._sampler is not None:
            self._sampler.stage_request(req_index, new_req_data.req_id)
        self._state_block_columns[req_index] = (
            new_req_data.num_computed_tokens - 1
        ) // self._block_size
        self._state_num_computed_tokens[req_index] = new_req_data.num_computed_tokens

    def preempt_request(self, req_id: str) -> None:
        if self._sampler is not None:
            self._sampler.preempt_request(req_id)

    def remove_request(self, req_id: str) -> None:
        super().remove_request(req_id)
        if self._sampler is not None:
            self._sampler.remove_request(req_id)

    def reset_kv_cache_blocks(self, block_ids: Sequence[int]) -> bool:
        self._state_layer.reset_state_slots(block_ids)
        return True

    def copy_kv_cache_blocks(self, block_copies: Sequence[tuple[int, int]]) -> bool:
        self._state_layer.copy_state_block_pairs(block_copies)
        return True

    def _get_rwkv_group_id(self, kv_cache_config: KVCacheConfig) -> int:
        if self._rwkv_group_id is None:
            layer_name = self._state_layer.prefix
            group_ids = [
                group_id
                for group_id, group in enumerate(kv_cache_config.kv_cache_groups)
                if layer_name in group.layer_names
            ]
            assert len(group_ids) == 1
            self._rwkv_group_id = group_ids[0]
        return self._rwkv_group_id

    def _stage_state_coordinates(self, *coords: np.ndarray) -> torch.Tensor:
        coordinates = np.stack(coords)
        if self.device.type == "cpu":
            return torch.as_tensor(coordinates, dtype=torch.int64)
        return async_tensor_h2d(coordinates, dtype=torch.int64, device=self.device)

    def prepare_attn(self, input_batch, *args, **kwargs):
        result = super().prepare_attn(input_batch, *args, **kwargs)
        if input_batch.spec_verify_rows is None:
            return result

        from irwkv.v1.attention.backends.rwkv_attn import RwkvSpecMetadata

        metadata = result[self._state_layer.prefix]
        rows = input_batch.spec_verify_rows
        starts = input_batch.query_start_loc_np[rows]
        width = self.mtp_depth + 1
        tokens = (starts[:, None] + np.arange(width)).reshape(-1)
        mask = np.ones(input_batch.num_reqs, dtype=bool)
        mask[rows] = False
        metadata.spec = RwkvSpecMetadata(
            self._stage_state_coordinates(tokens)[0],
            self._stage_state_coordinates(np.flatnonzero(mask))[0],
        )
        self._mtp_verify_slots = metadata.state_indices.index_select(
            0, self._stage_state_coordinates(rows)[0]
        )
        if not metadata.is_live:
            metadata.num_active_tokens = metadata.cu_seqlens[-1:]
            metadata.num_active_sequences = metadata.state_indices.new_full(
                (1,), metadata.batch_size
            )
            metadata.validated_metadata = None
        return result

    def verify_mtp(self, hidden_states, input_batch, sample, grammar_output):
        assert self.mtp_speculator is not None and self._sampler is not None
        assert self._mtp_verify_slots is not None
        return self.mtp_speculator.verify(
            hidden_states,
            input_batch,
            self._mtp_verify_slots,
            sample,
            grammar_output,
            compute_nans=self._sampler.compute_nans,
        )

    def draft_mtp(self, hidden_states, batch, sampled, last):
        assert self.mtp_speculator is not None and self._sampler is not None
        slots = batch.idx_mapping_np
        finishes_prefill = (
            batch.num_computed_prefill_tokens_np + batch.num_scheduled_tokens
            >= batch.prefill_len_np
        )
        eligible = (
            finishes_prefill
            & self._mtp_eligible_mask[slots]
            & ~self._sampler.needs_logits_processing[slots]
        )
        rows_np = np.flatnonzero(eligible)
        if not rows_np.size:
            return None
        rows = self._stage_state_coordinates(rows_np)[0]
        tokens = sampled.sampled_token_ids[rows, sampled.num_sampled[rows].long() - 1]
        drafts = self.mtp_speculator.draft(hidden_states[last[rows]], tokens)
        return [batch.req_ids[row] for row in rows_np], batch.idx_mapping[rows], drafts

    def preprocess_state(
        self,
        input_batch: InputBatch,
        block_tables: tuple[torch.Tensor, ...],
        kv_cache_config: KVCacheConfig,
        num_computed_tokens: torch.Tensor,
    ) -> None:
        if not self._align_mode or input_batch.num_reqs == 0:
            return

        num_reqs = input_batch.num_reqs
        req_indices = input_batch.idx_mapping_np[:num_reqs]
        if self.mtp_depth:
            self._apply_align_commit_counts()
            if (verify_rows := input_batch.spec_verify_rows) is not None:
                slots = req_indices[verify_rows]
                self._align_verify_slots = (
                    slots,
                    self._stage_state_coordinates(slots)[0],
                )
        computed = self._state_num_computed_tokens[req_indices]
        query_lens = input_batch.num_scheduled_tokens[:num_reqs]
        old_columns = self._state_block_columns[req_indices]
        new_columns = (computed + query_lens - 1) // self._block_size
        block_table = block_tables[self._get_rwkv_group_id(kv_cache_config)]
        reset_rows_np = np.flatnonzero(old_columns < 0)
        if reset_rows_np.size:
            reset_coords = self._stage_state_coordinates(
                reset_rows_np, new_columns[reset_rows_np]
            )
            reset_indices = block_table[reset_coords[0], reset_coords[1]].contiguous()
            self._state_layer.reset_state_slots(reset_indices)
        row_indices_np = np.flatnonzero(
            (old_columns >= 0) & (old_columns != new_columns)
        )
        if row_indices_np.size:
            copy_coords = self._stage_state_coordinates(
                row_indices_np,
                old_columns[row_indices_np],
                new_columns[row_indices_np],
            )
            rows = copy_coords[0]
            source_indices = block_table[rows, copy_coords[1]].contiguous()
            destination_indices = block_table[rows, copy_coords[2]].contiguous()
            self._state_layer.copy_state_slots(source_indices, destination_indices)
        self._state_block_columns[req_indices] = new_columns
        self._state_num_computed_tokens[req_indices] = computed + query_lens
        del num_computed_tokens

    def postprocess_state(
        self,
        idx_mapping: torch.Tensor,
        num_sampled: torch.Tensor,
        num_computed_tokens: torch.Tensor | None = None,
    ) -> None:
        if self._align_verify_slots is None:
            return
        assert num_computed_tokens is not None
        slots, device_slots = self._align_verify_slots
        # AsyncOutput fences this copy before synchronous MTP schedules again.
        counts = num_computed_tokens[device_slots].to("cpu", non_blocking=True)
        self._align_commit_counts = (slots, counts)
        self._align_verify_slots = None

    def _apply_align_commit_counts(self) -> None:
        if self._align_commit_counts is not None:
            slots, counts = self._align_commit_counts
            self._state_num_computed_tokens[slots] = counts.numpy()
            self._align_commit_counts = None
