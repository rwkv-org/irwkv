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
from irwkv.triton_utils import tl, triton
from irwkv.utils.torch_utils import async_tensor_h2d
from irwkv.v1.core.sched.output import NewRequestData
from irwkv.v1.kv_cache_interface import KVCacheConfig
from irwkv.v1.outputs import LogprobsTensors
from irwkv.v1.worker.gpu.buffer_utils import UvaBackedTensor
from irwkv.v1.worker.gpu.input_batch import InputBatch
from irwkv.v1.worker.gpu.metrics.logits import get_num_nans
from irwkv.v1.worker.gpu.mm.encoder_cache import EncoderCache
from irwkv.v1.worker.gpu.model_states.default import DefaultModelState
from irwkv.v1.worker.gpu.sample.bad_words import BadWordsState
from irwkv.v1.worker.gpu.sample.logit_bias import LogitBiasState
from irwkv.v1.worker.gpu.sample.logits_processor.interface import LogitsContext
from irwkv.v1.worker.gpu.sample.logprob import compute_topk_scores
from irwkv.v1.worker.gpu.sample.output import SamplerOutput
from irwkv.v1.worker.gpu.sample.penalties import use_penalty
from irwkv.v1.worker.gpu.sample.sampler import Sampler
from irwkv.v1.worker.gpu.spec_decode.autoregressive.cudagraph_utils import (
    SpeculativeCudaGraph,
)
from irwkv.v1.worker.gpu.structured_outputs import StructuredOutputsWorker


def _sampling_graph_capacities(max_num_reqs: int) -> list[int]:
    capacities = (1, 2, 4, 8, 16, 32, 64, 128, 256, 320, 512)
    return [size for size in capacities if size < max_num_reqs] + [max_num_reqs]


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
        self.min_p = torch.zeros(capacity, device=device)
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
                min_p=self.min_p,
                return_processed_logprobs=False,
                sample_capacity=capacity,
                num_active_samples=self.num_active,
            )

        capture_stream = torch.cuda.Stream(device=device)
        capture_stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(capture_stream):
            for _ in range(2):
                sample_logits(compute_logits())
        torch.cuda.current_stream(device).wait_stream(capture_stream)
        # Separate graphs let grammar mask logits before sampling.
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
        self._sample = flashrwkv2.infer_sampling_forward_varlen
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
        self._needs_logprobs = np.zeros(max_num_reqs, dtype=bool)
        self._canonical_sampling = np.zeros(max_num_reqs, dtype=bool)
        self._graph_cu_num_logits = UvaBackedTensor(max_num_reqs + 1, dtype=torch.int32)
        self._sampling_graphs: dict[int, _RwkvSamplingGraph] = {}
        if capture_graphs:
            for capacity in _sampling_graph_capacities(max_num_reqs):
                self._sampling_graphs[capacity] = _RwkvSamplingGraph(
                    model,
                    self._sample,
                    self._rapid_penalties,
                    self._rapid_sampling_states,
                    capacity,
                )

    def _stage_active(
        self,
        active_rows_np: np.ndarray,
        idx_mapping: torch.Tensor,
        idx_mapping_np: np.ndarray,
    ) -> tuple[np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor]:
        num_active = len(active_rows_np)
        active_slots_np = idx_mapping_np[active_rows_np]
        self._active_rows.np[:num_active] = active_rows_np
        self._active_slots.np[:num_active] = active_slots_np
        active_rows = self._active_rows.copy_to_uva(num_active)
        active_slots = self._active_slots.copy_to_uva(num_active)
        return active_slots_np, active_rows, active_slots, idx_mapping[active_rows]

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
            or np.any(self._needs_logprobs[idx_mapping_np])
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
        _, active_rows, active_slots, active_slots_i64 = self._stage_active(
            active_rows_np, input_batch.idx_mapping, idx_mapping_np
        )

        sampling_graph.hidden_states[:num_active].copy_(
            hidden_states
            if num_active == num_reqs
            else hidden_states.index_select(0, active_rows)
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
        sampling_graph.min_p[:num_active].copy_(
            self.sampling_states.min_p.gpu[active_slots_i64]
        )
        sampling_graph.num_active.fill_(num_active)
        sampling_graph.logits_graph.replay()
        if apply_grammar_bitmask is not None:
            apply_grammar_bitmask(sampling_graph.logits)
        sampling_graph.sample_graph.replay()

        sampled_active = sampling_graph.sampled[:num_active].to(torch.int64)
        if num_active == num_reqs:
            sampled = sampled_active
        else:
            sampled = sampled_active.new_zeros(num_reqs)
            sampled[active_rows] = sampled_active
        return self._get_sampler_output(input_batch, sampled)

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
        needs_sampling_params = self.sampling_states.add_request(
            req_idx, sampling_params
        )
        self._needs_logprobs[req_idx] = sampling_params.num_logprobs is not None
        # SamplingStates normalizes disabled top-k. Masks precede Rapid-Sampling.
        self._canonical_sampling[req_idx] = (
            not needs_sampling_params
            and sampling_params.temperature == 1.0
            and not use_penalty(sampling_params)
        )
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
        *,
        raw_grammar: tuple[np.ndarray, torch.Tensor] | None = None,
    ) -> SamplerOutput:
        if input_batch.expanded_idx_mapping.shape != input_batch.idx_mapping.shape:
            raise ValueError("RWKV Rapid-Sampling does not support expanded logits")

        num_nans = get_num_nans(logits) if self.compute_nans else None
        num_reqs = input_batch.num_reqs
        finishes_prefill = (
            input_batch.num_computed_prefill_tokens_np[:num_reqs]
            + input_batch.num_scheduled_tokens[:num_reqs]
            >= input_batch.prefill_len_np[:num_reqs]
        )
        active_rows_np = np.flatnonzero(finishes_prefill)
        num_active = len(active_rows_np)
        if num_active == 0:
            sampled = logits.new_zeros(num_reqs, dtype=torch.int64)
            return self._get_sampler_output(input_batch, sampled, num_nans=num_nans)

        # RAPID's return_processed_logprobs applies to an entire launch. Group
        # by score source on the host, then scatter only the selected scores.
        num_rapid = 0
        if self.logprobs_mode == "processed_logprobs":
            active_slots_np = input_batch.idx_mapping_np[active_rows_np]
            rapid = (
                self._needs_logprobs[active_slots_np]
                & ~self._canonical_sampling[active_slots_np]
            )
            num_rapid = int(np.count_nonzero(rapid))
            if 0 < num_rapid < num_active:
                active_rows_np = np.concatenate(
                    (active_rows_np[rapid], active_rows_np[~rapid])
                )

        slots_np, rows, slots, slots_i64 = self._stage_active(
            active_rows_np, input_batch.idx_mapping, input_batch.idx_mapping_np
        )
        sampled = None
        logprobs = None
        for start, end, use_rapid in (
            (0, num_rapid, True),
            (num_rapid, num_active, False),
        ):
            if start == end:
                continue
            batch = slice(start, end)
            batch_rows, batch_rows_np = rows[batch], active_rows_np[batch]
            batch_slots_np = slots_np[batch]
            first, last = batch_rows_np[0], batch_rows_np[-1]
            source = (
                slice(first, last + 1)
                if last - first + 1 == end - start
                else batch_rows
            )
            all_grammar = raw_grammar is not None and len(
                raw_grammar[0]
            ) == np.count_nonzero(self._needs_logprobs[batch_slots_np])
            indices = input_batch.logits_indices[source]
            sampled_active, scores = self.sample(
                logits[source],
                slots_i64[batch],
                slots[batch],
                batch_slots_np,
                input_batch.positions[indices],
                input_batch.input_ids[indices],
                input_batch.expanded_local_pos[source],
                input_batch.seq_lens_cpu_upper_bound.numpy()[batch_rows_np],
                return_logprobs=use_rapid,
                preserve_logits=not all_grammar,
            )
            if end - start == num_reqs:
                sampled = sampled_active
            else:
                if sampled is None:
                    sampled = sampled_active.new_zeros(num_reqs)
                sampled[batch_rows] = sampled_active
            dims = self.get_logprobs_dims(batch_slots_np)
            if dims is None:
                continue

            scored_slots = slots_i64[batch]
            scored_tokens = sampled_active
            needs_scores = self._needs_logprobs[batch_slots_np]
            if not np.all(needs_scores):
                # Keep unscored requests in the sampling launch. Compact only
                # the rows needed by the normalization and ranking kernels.
                selected = np.flatnonzero(needs_scores)
                first, last = selected[0], selected[-1]
                score_rows = (
                    slice(first, last + 1)
                    if last - first + 1 == len(selected)
                    else async_tensor_h2d(selected, device=logits.device)
                )
                batch_rows = batch_rows[score_rows]
                if not all_grammar:
                    scores = scores[score_rows]
                scored_tokens = sampled_active[score_rows]
                scored_slots = scored_slots[score_rows]
            if raw_grammar is not None:
                # Raw modes use one launch in batch order. Restore only masked
                # rows after sampling, accounting for prefill and score compaction.
                grammar_rows, raw = raw_grammar
                if all_grammar:
                    scores = raw
                else:
                    positions = np.searchsorted(
                        batch_rows_np[needs_scores], grammar_rows
                    )
                    scores.index_copy_(
                        0, async_tensor_h2d(positions, device=logits.device), raw
                    )
            result = compute_topk_scores(
                scores,
                dims[0],
                scored_tokens,
                logprob_token_ids_state=self.logprob_token_ids_state,
                expanded_idx_mapping=scored_slots,
                max_per_req_token_ids=dims[1],
                logits_mode=self.logprobs_mode == "raw_logits",
                already_normalized=use_rapid,
            )
            del scores
            if result.logprobs.shape[0] == num_reqs:
                logprobs = result
            else:
                if logprobs is None:
                    all_dims = self.get_logprobs_dims(slots_np)
                    assert all_dims is not None
                    shape = (num_reqs, 1 + max(all_dims))
                    logprobs = LogprobsTensors(
                        sampled_active.new_zeros(shape),
                        result.logprobs.new_full(shape, -torch.inf),
                        sampled_active.new_zeros(num_reqs),
                    )
                width = result.logprobs.shape[1]
                logprobs.logprob_token_ids[batch_rows, :width] = (
                    result.logprob_token_ids
                )
                logprobs.logprobs[batch_rows, :width] = result.logprobs
                logprobs.selected_token_ranks[batch_rows] = result.selected_token_ranks

        assert sampled is not None
        return self._get_sampler_output(input_batch, sampled, logprobs, num_nans)

    def _apply_logits_processors(
        self,
        logits: torch.Tensor,
        slots: torch.Tensor,
        slots_np: np.ndarray,
        pos: torch.Tensor,
        input_ids: torch.Tensor,
        local_pos: torch.Tensor,
        seq_lens_upper_bound_np: np.ndarray,
        preserve_logits: bool,
    ) -> torch.Tensor:
        if not np.any(self.needs_logits_processing[slots_np]):
            return logits

        if (
            preserve_logits
            and self.logprobs_mode != "processed_logprobs"
            and np.any(self._needs_logprobs[slots_np])
        ):
            logits = logits.clone()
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
        *,
        preserve_logits: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return_processed_logprobs = (
            return_logprobs and self.logprobs_mode == "processed_logprobs"
        )
        active_logits = self._apply_logits_processors(
            logits,
            expanded_idx_mapping,
            idx_mapping_np,
            pos,
            input_ids,
            expanded_local_pos,
            seq_lens_upper_bound_np,
            preserve_logits,
        )
        # RAPID's scalar defaults match canonical sampling. Avoid gathering
        # six control tensors from UVA in the common rollout path.
        controls = {}
        if not np.all(self._canonical_sampling[idx_mapping_np]):
            controls = {
                "presence_penalty": self._presence_penalty.gpu[expanded_idx_mapping],
                "frequency_penalty": self._frequency_penalty.gpu[expanded_idx_mapping],
                "temperature": self.sampling_states.temperature.gpu[
                    expanded_idx_mapping
                ],
                "top_k": self.sampling_states.top_k.gpu[expanded_idx_mapping],
                "top_p": self.sampling_states.top_p.gpu[expanded_idx_mapping],
                "min_p": self.sampling_states.min_p.gpu[expanded_idx_mapping],
            }
        result = self._sample(
            active_logits,
            self._rapid_penalties,
            self._rapid_sampling_states,
            idx_mapping.int(),
            penalty_decay=self._penalty_decay.gpu[expanded_idx_mapping],
            return_processed_logprobs=return_processed_logprobs,
            **controls,
        )
        if return_processed_logprobs:
            sampled, scores = result
        else:
            sampled = result
            scores = (
                active_logits if self.logprobs_mode == "processed_logprobs" else logits
            )
        return sampled.to(torch.int64), scores


@triton.jit
def _align_state_transfer(
    Slots,
    Columns,
    Accepted,
    Computed,
    Queries,
    Table,
    Sources,
    Destinations,
    Active,
    TableStride: tl.constexpr,
    Rows: tl.constexpr,
    BlockSize: tl.constexpr,
    Tile: tl.constexpr,
    Postprocess: tl.constexpr,
):
    rows = tl.arange(0, Tile)
    valid = rows < Rows
    slots = tl.load(Slots + rows, valid, 0)
    old = tl.load(Columns + slots, valid, -1)
    accepted = tl.load(Accepted + slots, valid, 1)
    computed = tl.load(Computed + slots, valid, 0)
    if Postprocess:
        boundary = computed // BlockSize * BlockSize
        first = computed - accepted + 1
        src_col = old + boundary - first
        dst_col = boundary // BlockSize - 1
        move = valid & (old >= 0) & (boundary > 0) & (boundary >= first)
        # A boundary in the running base slot is necessarily the last accepted row.
        tl.store(Accepted + slots, 1, move & (dst_col == old))
    else:
        start = tl.load(Queries + rows, valid, 0)
        end = tl.load(Queries + rows + 1, valid, 0)
        dst_col = (computed + end - start - 1) // BlockSize
        src_col = old + accepted - 1
        move = valid & (old != dst_col)
        tl.store(Columns + slots, dst_col, valid)
        tl.store(Accepted + slots, 1, move)

    # The reserved null slot contains the initial zero state.
    source = tl.load(
        Table + rows.to(tl.int64) * TableStride + src_col, move & (old >= 0), 0
    )
    destination = tl.load(Table + rows.to(tl.int64) * TableStride + dst_col, move, 0)
    move &= (destination > 0) & (source != destination)
    prefix = tl.cumsum(move.to(tl.int32))
    tl.store(Sources + prefix - 1, source, move)
    tl.store(Destinations + prefix - 1, destination, move)
    tl.store(Active, tl.sum(move.to(tl.int32), 0))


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
        self._speculative = irwkv_config.speculative_config is not None
        self._rosa_postprocess_graph: SpeculativeCudaGraph | None = None
        if self._speculative:
            self.num_accepted_tokens_gpu = torch.ones(
                self.max_num_reqs, dtype=torch.int32, device=device
            )
            self._state_layer.num_accepted_tokens_gpu = self.num_accepted_tokens_gpu
            if self._align_mode:
                self._state_block_columns_gpu = torch.full_like(
                    self.num_accepted_tokens_gpu, -1
                )
                self._align_sources = torch.zeros_like(self.num_accepted_tokens_gpu)
                self._align_destinations = torch.zeros_like(self._align_sources)
                self._align_active = self._align_sources.new_zeros(1)
                self._align_cu = torch.arange(
                    self.max_num_reqs + 1, dtype=torch.int32, device=device
                )
                self._align_block_table: torch.Tensor | None = None
        cudagraph_mode = irwkv_config.compilation_config.cudagraph_mode
        self._capture_sampling_graphs = bool(
            cudagraph_mode is not None and cudagraph_mode.has_full_cudagraphs()
        )

    def reset_recurrent_state(self) -> None:
        rosa_state = getattr(self._state_layer, "rosa_state", None)
        if rosa_state is not None:
            rosa_state.lengths.zero_()
        if self._speculative:
            self.num_accepted_tokens_gpu.fill_(1)
            if self._align_mode:
                self._state_block_columns_gpu.fill_(-1)
                torch.arange(self.max_num_reqs + 1, out=self._align_cu)

    def custom_sampler(self, sampler: Any) -> Any:
        if self._speculative:
            return None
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
        sampler = self._sampler
        if sampler is None:
            return None
        output = sampler.sample_hidden_states(
            hidden_states,
            input_batch,
            grammar_output,
            self.structured_outputs_worker,
        )
        if (
            output is not None
            or grammar_output is None
            or sampler.logprobs_mode == "processed_logprobs"
            or not np.any(sampler._needs_logprobs[input_batch.idx_mapping_np])
        ):
            return output

        # The runner masks logits in place. Save only structured requests
        # that need raw scores, before the mask or any other processor.
        grammar_ids = set(grammar_output.structured_output_request_ids)
        rows = np.array(
            [
                i
                for i, req_id in enumerate(input_batch.req_ids)
                if req_id in grammar_ids
                and sampler._needs_logprobs[input_batch.idx_mapping_np[i]]
            ],
            dtype=np.int64,
        )
        if not rows.size:
            return None
        logits = model.compute_logits(hidden_states)
        raw = (
            logits.clone()
            if len(rows) == len(logits)
            else logits.index_select(0, async_tensor_h2d(rows, device=logits.device))
        )
        assert self.structured_outputs_worker is not None
        self.structured_outputs_worker.apply_grammar_bitmask(
            logits,
            input_batch,
            grammar_output.structured_output_request_ids,
            grammar_output.grammar_bitmask,
        )
        return sampler(logits, input_batch, raw_grammar=(rows, raw))

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        super().add_request(req_index, new_req_data)
        if self._speculative:
            self.num_accepted_tokens_gpu[req_index : req_index + 1].fill_(1)
            if self._align_mode:
                self._state_block_columns_gpu[req_index : req_index + 1].fill_(
                    (new_req_data.num_computed_tokens - 1) // self._block_size
                )
        rosa_state = getattr(self._state_layer, "rosa_state", None)
        if rosa_state is not None:
            prefix_len = new_req_data.num_computed_tokens
            if prefix_len:
                token_ids = new_req_data.prefill_token_ids
                if token_ids is None:
                    token_ids = new_req_data.prompt_token_ids
                assert token_ids is not None
                prefix = async_tensor_h2d(
                    token_ids[:prefix_len], dtype=torch.int32, device=self.device
                )
                rosa_state.tokens[req_index, :prefix_len].copy_(prefix)
            rosa_state.lengths[req_index : req_index + 1].fill_(prefix_len)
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

    def _migrate_align_state(
        self, slots: torch.Tensor, computed: torch.Tensor, queries: torch.Tensor | None
    ) -> None:
        table = self._align_block_table
        assert table is not None
        rows = slots.numel()
        sources = self._align_sources[:rows]
        destinations = self._align_destinations[:rows]
        _align_state_transfer[(1,)](
            slots,
            self._state_block_columns_gpu,
            self.num_accepted_tokens_gpu,
            computed,
            queries,
            table,
            sources,
            destinations,
            self._align_active,
            table.stride(0),
            rows,
            self._block_size,
            triton.next_power_of_2(rows),
            queries is None,
        )
        self._state_layer.copy_align_state_slots(
            sources, destinations, self._align_active, self._align_cu[: rows + 1]
        )

    def preprocess_state(
        self,
        input_batch: InputBatch,
        block_tables: tuple[torch.Tensor, ...],
        kv_cache_config: KVCacheConfig,
        num_computed_tokens: torch.Tensor,
    ) -> None:
        if not self._align_mode or input_batch.num_reqs == 0:
            return

        if getattr(self, "_speculative", False):
            self._align_block_table = block_tables[
                self._get_rwkv_group_id(kv_cache_config)
            ]
            self._migrate_align_state(
                input_batch.idx_mapping,
                num_computed_tokens,
                input_batch.query_start_loc,
            )
            return

        num_reqs = input_batch.num_reqs
        req_indices = input_batch.idx_mapping_np[:num_reqs]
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

    def capture_inner_cudagraphs(
        self, input_buffers, block_tables, attn_groups, kv_cache_config
    ) -> None:
        rosa_state = getattr(self._state_layer, "rosa_state", None)
        if (
            self._speculative
            and rosa_state is not None
            and self._rosa_postprocess_graph is None
        ):
            self._rosa_advance_slots = torch.zeros(
                self.max_num_reqs, device=self.device, dtype=torch.int32
            )
            self._rosa_advance_lens = torch.zeros_like(self._rosa_advance_slots)
            self._rosa_advance_count = self._rosa_advance_slots.new_zeros(1)

            def advance():
                rosa_state.advance_slots_(
                    self._rosa_advance_slots,
                    self._rosa_advance_lens,
                    num_active_sequences=self._rosa_advance_count,
                )

            self._rosa_postprocess_graph = SpeculativeCudaGraph(
                self.device, advance, pool=None
            )

    def postprocess_speculative_state(
        self,
        idx_mapping: torch.Tensor,
        num_sampled: torch.Tensor,
        computed_delta: torch.Tensor,
        num_computed_tokens: torch.Tensor,
    ) -> None:
        self.num_accepted_tokens_gpu.index_copy_(
            0, idx_mapping, num_sampled.clamp_min(1).to(torch.int32)
        )
        if self._align_mode:
            self._migrate_align_state(idx_mapping, num_computed_tokens, None)
            self._align_block_table = None
        rosa_state = getattr(self._state_layer, "rosa_state", None)
        if rosa_state is None:
            return
        if self._rosa_postprocess_graph is None:
            rosa_state.lengths.index_add_(
                0, idx_mapping, computed_delta.to(torch.int32)
            )
            return
        count = idx_mapping.numel()
        self._rosa_advance_slots[:count].copy_(idx_mapping)
        self._rosa_advance_lens[:count].copy_(computed_delta)
        self._rosa_advance_count.fill_(count)
        self._rosa_postprocess_graph.replay()
