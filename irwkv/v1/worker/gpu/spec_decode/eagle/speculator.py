# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from irwkv.config import IrwkvConfig
from irwkv.model_executor.models.rwkv7s import Rwkv7sForCausalLM
from irwkv.v1.attention.backends.rwkv_attn import RwkvAttentionMetadata
from irwkv.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from irwkv.v1.worker.gpu.input_batch import InputBatch
from irwkv.v1.worker.gpu.model_states.rwkv import _sampling_graph_capacities
from irwkv.v1.worker.gpu.sample.gumbel import gumbel_sample
from irwkv.v1.worker.gpu.sample.output import SamplerOutput
from irwkv.v1.worker.gpu.sample.states import SamplingStates
from irwkv.v1.worker.gpu.spec_decode.autoregressive.cudagraph_utils import (
    SpeculativeCudaGraph,
)
from irwkv.v1.worker.gpu.spec_decode.eagle.utils import load_eagle_model
from irwkv.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    prepare_prefill_inputs,
)


class EagleSpeculator:
    def __init__(
        self, config: IrwkvConfig, device: torch.device, target: Rwkv7sForCausalLM
    ) -> None:
        spec = config.speculative_config
        assert spec is not None
        self.model = load_eagle_model(config, target)
        self.num_steps = spec.num_speculative_tokens
        self.probabilistic = spec.draft_sample_method == "probabilistic"
        self.device = device
        self.max_num_reqs = config.scheduler_config.max_num_seqs
        max_tokens = config.scheduler_config.max_num_batched_tokens
        self.model.initialize_state(
            device, config.model_config.max_model_len, self.num_steps
        )
        self.draft_tokens = torch.zeros(
            self.max_num_reqs, self.num_steps, dtype=torch.int64, device=device
        )
        self.draft_logits = (
            torch.zeros(
                self.max_num_reqs,
                self.num_steps,
                self.model.config.vocab_size,
                dtype=torch.float32,
                device=device,
            )
            if self.probabilistic
            else None
        )
        self.use_graphs = (
            config.compilation_config.cudagraph_mode.has_full_cudagraphs()
            and not config.model_config.enforce_eager
        )
        self.pool = torch.cuda.graph_pool_handle() if self.use_graphs else None
        self._live_tickets: list[RwkvAttentionMetadata] = []
        self.prefill_graphs: dict[tuple[int, int, int], SpeculativeCudaGraph] = {}
        self.decode_graphs: dict[int, SpeculativeCudaGraph] = {}
        self.draft_ids = torch.zeros(max_tokens, dtype=torch.int64, device=device)
        self.draft_hidden = torch.zeros(
            max_tokens,
            self.model.config.hidden_size,
            dtype=torch.bfloat16,
            device=device,
        )
        self.slots = torch.arange(
            self.max_num_reqs, 2 * self.max_num_reqs, dtype=torch.int32, device=device
        )
        self.dummy_slots = self.slots.clone()
        self.cu = self.slots.new_zeros(self.max_num_reqs + 1)
        self.decode_cu = torch.arange(
            self.max_num_reqs + 1, dtype=torch.int32, device=device
        )
        self.decode_rows = self.decode_cu[:-1]
        self.accepted_lens = self.slots.new_zeros(self.max_num_reqs)
        self.last_indices = self.draft_tokens.new_zeros(self.max_num_reqs)
        self.sample_positions = self.last_indices.clone()
        self.seeds = self.last_indices.clone()
        self.temperatures = self.draft_hidden.new_zeros(
            self.max_num_reqs, dtype=torch.float32
        )
        self.active_reqs = self.slots.new_zeros(1)
        self.active_tokens = self.slots.new_zeros(1)

    def reset_state(self) -> None:
        self.model.reset_state()
        # Captured graphs and live metadata reference these buffers in place.
        torch.arange(self.max_num_reqs, 2 * self.max_num_reqs, out=self.dummy_slots)
        self.slots.copy_(self.dummy_slots)
        torch.arange(self.max_num_reqs + 1, out=self.decode_cu)
        self.draft_tokens.zero_()
        if self.draft_logits is not None:
            self.draft_logits.zero_()

    def _sample(
        self, hidden: torch.Tensor, positions: torch.Tensor, step: int
    ) -> torch.Tensor:
        if not self.probabilistic:
            return self.model.get_top_tokens(hidden)
        logits = self.model.compute_logits(hidden)
        n = hidden.shape[0]
        temps = self.temperatures[:n]
        active = self.decode_rows[:n] < self.active_reqs
        divisor = torch.where(temps == 0, 1.0, temps)
        logits.div_(divisor[:, None])
        logits.masked_fill_(~active[:, None], 0.0)
        assert self.draft_logits is not None
        tokens = gumbel_sample(
            logits,
            self.decode_rows[:n].long(),
            self.temperatures,
            self.seeds,
            positions,
            apply_temperature=False,
            is_drafting=True,
            logits_cache=self.draft_logits[:, step],
            logits_cache_slots=self.slots[:n],
        )
        return tokens.masked_fill_(~active, 0)

    def _prefill(self, num_tokens: int, num_reqs: int, max_query_len: int):
        metadata = RwkvAttentionMetadata(
            cu_seqlens=self.cu[: num_reqs + 1],
            state_indices=self.slots[:num_reqs],
            batch_size=num_reqs,
            max_seqlen=max_query_len,
            token_capacity=num_tokens,
            sequence_capacity=num_reqs,
            max_seqlen_capacity=max_query_len,
            num_active_tokens=self.active_tokens,
            num_active_sequences=self.active_reqs,
        )
        normed, feedback = self.model(
            self.draft_ids[:num_tokens],
            self.sample_positions[:num_reqs],
            self.draft_hidden[:num_tokens],
            metadata=metadata,
            seq_accepted_lens=self.accepted_lens[:num_reqs],
        )
        if torch.cuda.is_current_stream_capturing():
            self._live_tickets.append(metadata)
        last = self.last_indices[:num_reqs]
        drafts = self._sample(normed[last], self.sample_positions[:num_reqs], 0)
        return drafts, feedback[last]

    def _decode(self, num_reqs: int):
        metadata = RwkvAttentionMetadata(
            cu_seqlens=self.decode_cu[: num_reqs + 1],
            state_indices=self.slots[:num_reqs],
            batch_size=num_reqs,
            max_seqlen=1,
            token_capacity=num_reqs,
            sequence_capacity=num_reqs,
            max_seqlen_capacity=1,
            num_active_tokens=self.active_reqs,
            num_active_sequences=self.active_reqs,
        )
        metadata.validated_metadata = self.model.prepare_metadata(metadata)
        if torch.cuda.is_current_stream_capturing():
            self._live_tickets.append(metadata)
        slots = self.slots[:num_reqs]
        self.model.on_prefill_end(slots, metadata.validated_metadata)
        inputs = self.draft_ids[:num_reqs]
        feedback = self.draft_hidden[:num_reqs]
        drafts = []
        positions = self.sample_positions[:num_reqs]
        for step in range(1, self.num_steps):
            normed, last = self.model(
                inputs, positions, feedback, metadata=metadata, is_decode=True
            )
            tokens = self._sample(normed, positions + step, step)
            drafts.append(tokens)
            inputs, feedback = tokens, last
        self.model.on_multi_step_decode_end(slots)
        return torch.stack(drafts, dim=1)

    def capture(self, descriptors: list[BatchExecutionDescriptor]) -> None:
        if not self.use_graphs:
            return
        self.active_reqs.zero_()
        self.active_tokens.zero_()
        self.last_indices.zero_()
        self.slots.copy_(self.dummy_slots)
        for desc in descriptors:
            if desc.max_query_len != self.num_steps + 1:
                continue
            num_tokens = desc.num_tokens
            num_reqs = desc.num_reqs or min(num_tokens, self.max_num_reqs)
            key = (num_tokens, num_reqs, desc.max_query_len)
            if key not in self.prefill_graphs:
                self.prefill_graphs[key] = SpeculativeCudaGraph(
                    self.device, lambda key=key: self._prefill(*key), self.pool
                )
        if self.num_steps > 1:
            for num_reqs in _sampling_graph_capacities(self.max_num_reqs):
                if num_reqs not in self.decode_graphs:
                    self.decode_graphs[num_reqs] = SpeculativeCudaGraph(
                        self.device, lambda n=num_reqs: self._decode(n), self.pool
                    )

    def propose(
        self,
        batch: InputBatch,
        aux_hidden_states: list[torch.Tensor],
        output: SamplerOutput,
        all_token_ids: torch.Tensor,
        states: SamplingStates,
    ) -> None:
        n = batch.num_reqs
        prefill_graph = (
            self.prefill_graphs.get(
                (
                    batch.num_tokens_after_padding,
                    batch.num_reqs_after_padding,
                    batch.max_query_len,
                )
            )
            if batch.decode_graph_eligible and batch.max_query_len is not None
            else None
        )
        token_capacity = (
            batch.num_tokens_after_padding
            if prefill_graph is not None
            else batch.num_tokens
        )
        req_capacity = batch.num_reqs_after_padding if prefill_graph is not None else n

        slots = self.slots[:n]
        slots.copy_(batch.idx_mapping)
        self.slots[n:req_capacity].copy_(self.dummy_slots[n:req_capacity])
        self.cu[: req_capacity + 1].copy_(batch.query_start_loc[: req_capacity + 1])
        self.active_reqs.fill_(n)
        self.active_tokens.fill_(batch.num_tokens)
        self.draft_ids[:token_capacity].zero_()
        prepare_prefill_inputs(
            self.draft_ids,
            self.last_indices,
            self.accepted_lens,
            batch,
            all_token_ids,
            output.sampled_token_ids,
            output.num_sampled,
            output.num_rejected,
        )
        self.last_indices[n:req_capacity].zero_()
        self.accepted_lens[n:req_capacity].zero_()
        self.draft_hidden[:token_capacity].copy_(
            self.model.combine_hidden_states(
                torch.cat(
                    [hidden[:token_capacity] for hidden in aux_hidden_states], dim=-1
                )
            )
        )
        self.sample_positions[:n].copy_(batch.positions[self.last_indices[:n]] + 1)
        slot_indices = batch.idx_mapping
        self.seeds[:n].copy_(states.seeds.gpu[slot_indices])
        self.temperatures[:n].copy_(states.temperature.gpu[slot_indices])
        draft, feedback = (
            prefill_graph.replay()
            if prefill_graph is not None
            else self._prefill(
                token_capacity, req_capacity, int(batch.num_scheduled_tokens.max())
            )
        )
        self.draft_tokens[:, 0].index_copy_(0, slot_indices, draft[:n])

        if self.num_steps > 1:
            decode_cap = next((size for size in self.decode_graphs if size >= n), None)
            capacity = decode_cap if decode_cap is not None else n
            self.slots[n:capacity].copy_(self.dummy_slots[n:capacity])
            self.draft_ids[:n].copy_(draft[:n])
            self.draft_ids[n:capacity].zero_()
            self.draft_hidden[:n].copy_(feedback[:n])
            self.draft_hidden[n:capacity].zero_()
            drafts = (
                self.decode_graphs[capacity].replay()
                if decode_cap is not None
                else self._decode(n)
            )
            self.draft_tokens[:, 1:].index_copy_(0, slot_indices, drafts[:n])
