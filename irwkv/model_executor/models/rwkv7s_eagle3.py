# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any
from weakref import ref

import torch
from torch import nn

from irwkv.config import IrwkvConfig
from irwkv.v1.attention.backends.rwkv_attn import RwkvAttentionMetadata
from irwkv.v1.worker.gpu.sample.greedy_argmax import greedy_argmax

from .interfaces import HasInnerState, IsAttentionFree, SupportsEagle3
from .rwkv import RwkvAttention, RwkvFeedForward, _load_flashrwkv2
from .rwkv7s import Rwkv7sForCausalLM
from .utils import AutoWeightsLoader, maybe_prefix


class Rwkv7sEagle3FeedForward(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        hidden, rank = config.hidden_size, config.deep_embed_dim
        self.x_k = nn.Parameter(torch.empty(hidden))
        self.up_proj = nn.Linear(hidden, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, hidden, bias=False)
        self.down_proj.weight.data = torch.empty_like(
            self.down_proj.weight.T, memory_format=torch.contiguous_format
        )
        self.down_proj.weight.weight_loader = RwkvFeedForward.weight_loader
        self.s_emb = nn.Embedding(config.vocab_size, rank * rank)
        self.s1 = nn.Parameter(torch.empty(hidden, rank))
        self.s2 = nn.Parameter(torch.empty(rank, hidden))
        self.s0 = nn.Parameter(torch.empty(hidden))
        self.rosa_emb = nn.Embedding(config.vocab_size, config.rosa_dim)
        self.rosa_proj = nn.Linear(config.rosa_dim, hidden, bias=False)

    def forward(self, hidden, residual, norm, input_ids, rosa_ids, shift, metadata):
        flashrwkv2 = _load_flashrwkv2()
        normed = torch.empty_like(hidden)
        residual, mixed = flashrwkv2.infer_cmix_forward_varlen(
            hidden,
            residual,
            norm.weight,
            norm.bias,
            self.x_k,
            self.up_proj.weight,
            self.down_proj.weight,
            shift_state_pool=shift,
            cu_seqlens=metadata.cu_seqlens,
            state_indices=metadata.state_indices,
            max_seqlen=metadata.max_seqlen,
            eps=norm.eps,
            validated_metadata=metadata.validated_metadata,
            save_normalized=normed,
        )
        return flashrwkv2.infer_cmix_deepembed_rosa_forward_varlen(
            mixed,
            normed=normed,
            input_ids=input_ids,
            s_emb=self.s_emb.weight,
            s1=self.s1,
            s2=self.s2,
            s0=self.s0,
            rosa_tokens=rosa_ids,
            rosa_emb=self.rosa_emb.weight,
            rosa_proj=self.rosa_proj.weight,
            residual=residual,
        )


class Rwkv7sEagle3DecoderLayer(nn.Module):
    def __init__(self, config, prefix: str) -> None:
        super().__init__()
        self.linear_attn = RwkvAttention(config, 0, f"{prefix}.linear_attn")
        self.mlp = Rwkv7sEagle3FeedForward(config)
        self.input_layernorm = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_epsilon
        )
        self.post_attention_layernorm = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_epsilon
        )

    def forward(self, hidden, input_ids, rosa_ids, state, metadata):
        attn, residual, _ = self.linear_attn(
            hidden,
            torch.zeros_like(hidden),
            self.input_layernorm,
            None,
            state.tmix_shift,
            state.wkv_handle,
            metadata,
            state.dtype,
        )
        return self.mlp(
            attn,
            residual,
            self.post_attention_layernorm,
            input_ids,
            rosa_ids,
            state.cmix_shift,
            metadata,
        )


class Eagle3Rwkv7sModel(nn.Module):
    def __init__(self, config, prefix: str) -> None:
        super().__init__()
        hidden = config.hidden_size
        eps = config.layer_norm_epsilon
        num_aux = len(config.eagle_aux_hidden_state_layer_ids)
        self.embed_tokens = nn.Embedding(config.vocab_size, hidden)
        self.embedding_norm = nn.LayerNorm(hidden, eps=eps)
        self.fc_norm = nn.ModuleList(
            nn.LayerNorm(config.target_hidden_size, eps=eps) for _ in range(num_aux)
        )
        self.fc = nn.Linear(num_aux * config.target_hidden_size, hidden, bias=False)
        self.norm_e = nn.LayerNorm(hidden, eps=eps)
        self.norm_h = nn.LayerNorm(hidden, eps=eps)
        self.eh_proj = nn.Linear(2 * hidden, hidden, bias=False)
        self.layers = nn.ModuleList(
            [Rwkv7sEagle3DecoderLayer(config, f"{prefix}.layers.0")]
        )
        self.norm = nn.LayerNorm(hidden, eps=eps)


@dataclass
class _DraftRecurrentState:
    tmix_shift: torch.Tensor
    wkv_handle: Any
    cmix_shift: torch.Tensor
    dtype: torch.dtype
    wkv_pool: torch.Tensor | None = None

    def reset_slots(self, slots: torch.Tensor) -> None:
        long_slots = slots.long()
        self.tmix_shift.index_fill_(0, long_slots, 0)
        self.cmix_shift.index_fill_(0, long_slots, 0)
        if self.wkv_pool is not None:
            self.wkv_pool.index_fill_(0, long_slots, 0)
        else:
            self.wkv_handle.reset_slots_(slots)

    def copy_slots(
        self,
        source: "_DraftRecurrentState",
        slots: torch.Tensor,
        validated_metadata: object | None = None,
    ) -> None:
        for dest, src in (
            (self.tmix_shift, source.tmix_shift),
            (self.cmix_shift, source.cmix_shift),
        ):
            dest.index_copy_(0, slots.long(), src.index_select(0, slots.long()))
        self.wkv_handle.copy_slots_(
            source.wkv_handle, slots, slots, validated_metadata=validated_metadata
        )


class Eagle3Rwkv7sForCausalLM(
    nn.Module, SupportsEagle3, HasInnerState, IsAttentionFree
):
    def __init__(self, *, irwkv_config: IrwkvConfig, prefix: str = "") -> None:
        super().__init__()
        config = irwkv_config.model_config.hf_config
        self.config = config
        if config.num_hidden_layers != 1:
            raise ValueError("RWKV-7S EAGLE-3 supports one draft layer")
        self.model = Eagle3Rwkv7sModel(config, maybe_prefix(prefix, "model"))
        self.lm_head = nn.Linear(
            config.hidden_size, config.draft_vocab_size, bias=False
        )
        self.register_buffer(
            "d2t", torch.zeros(config.draft_vocab_size, dtype=torch.long)
        )
        self.register_buffer(
            "t2d", torch.arange(config.vocab_size) < config.draft_vocab_size
        )
        self.register_buffer(
            "_target_vocab_ids", torch.arange(config.draft_vocab_size), persistent=False
        )
        self._target_vocab_ids.weight_loader_numel = 0
        self.has_own_embed_tokens = True
        self._own_embedding_norm_folded = False
        self._shared_embedding_model: Any = None
        self.max_num_reqs = irwkv_config.scheduler_config.max_num_seqs
        self.max_model_len = irwkv_config.model_config.max_model_len

    def initialize_state(
        self, device: torch.device, max_model_len: int, num_speculative_tokens: int
    ) -> None:
        flashrwkv2 = _load_flashrwkv2()
        config = self.config
        slots = 2 * self.max_num_reqs
        if config.wkv_mode == "fp16":
            dtype = torch.float16
            prepare = flashrwkv2.prepare_tmix_wkv7_recurrent_fp16_state_from_tensor
        else:
            dtype = torch.float32
            prepare = flashrwkv2.prepare_tmix_wkv7_recurrent_fp32io16_state_from_tensor

        def allocate_state():
            shape = (
                slots,
                config.num_attention_heads,
                config.head_size,
                config.head_size,
            )
            wkv_tensor = torch.zeros(shape, dtype=dtype, device=device)
            wkv = prepare(wkv_tensor)
            wkv_pool = (
                wkv_tensor if wkv.memory_layout["private_bytes_per_slot"] == 0 else None
            )
            shift = torch.zeros(
                slots, config.hidden_size, dtype=torch.bfloat16, device=device
            )
            return _DraftRecurrentState(
                shift, wkv, torch.zeros_like(shift), dtype, wkv_pool
            )

        self.persistent_state = allocate_state()
        self.decode_state = allocate_state()
        self.rosa_state = flashrwkv2.prepare_cmix_rosa_state(
            slots, max_model_len + num_speculative_tokens + 2, device=device
        )
        self._saved_rosa_lengths = torch.empty(
            self.max_num_reqs, dtype=torch.int32, device=device
        )

    def reset_state(self) -> None:
        slots = torch.arange(
            2 * self.max_num_reqs,
            dtype=torch.int32,
            device=self.rosa_state.tokens.device,
        )
        self.persistent_state.reset_slots(slots)
        self.decode_state.reset_slots(slots)
        self.rosa_state.lengths.zero_()

    def add_request(self, req_index: int, prefix: torch.Tensor | None = None) -> None:
        slots = torch.full(
            (1,), req_index, dtype=torch.int32, device=self.rosa_state.tokens.device
        )
        self.persistent_state.reset_slots(slots)
        prefix_len = 0 if prefix is None else prefix.numel()
        if prefix is not None:
            self.rosa_state.tokens[req_index, :prefix_len].copy_(prefix)
        self.rosa_state.lengths[req_index : req_index + 1].fill_(prefix_len)

    def on_prefill_end(
        self, slots: torch.Tensor, validated_metadata: object | None = None
    ) -> None:
        self.decode_state.copy_slots(self.persistent_state, slots, validated_metadata)
        self._saved_rosa_lengths[: slots.numel()].copy_(
            self.rosa_state.lengths[slots.long()]
        )

    def on_multi_step_decode_end(self, slots: torch.Tensor) -> None:
        self.rosa_state.lengths.index_copy_(
            0, slots.long(), self._saved_rosa_lengths[: slots.numel()]
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded = AutoWeightsLoader(self).load_weights(weights)
        self.has_own_embed_tokens = "model.embed_tokens.weight" in loaded
        return loaded

    def get_checkpoint_optional_weights(self, loaded_weights: set[str]) -> set[str]:
        if "model.embed_tokens.weight" not in loaded_weights:
            return {
                "model.embed_tokens.weight",
                "model.embedding_norm.weight",
                "model.embedding_norm.bias",
            }
        return set()

    @torch.no_grad()
    def process_weights_after_loading(self) -> None:
        self.model.layers[0].linear_attn.process_weights_after_loading()
        if self.has_own_embed_tokens and not self._own_embedding_norm_folded:
            weights = self.model.embed_tokens.weight
            norm = self.model.embedding_norm
            normalize = _load_flashrwkv2().infer_embedding_ln0_forward_varlen
            for chunk in weights.split(4096):
                chunk.copy_(normalize(chunk, norm.weight, norm.bias, eps=norm.eps))
            self._own_embedding_norm_folded = True
        torch.arange(self.d2t.numel(), out=self._target_vocab_ids)
        self._target_vocab_ids.add_(self.d2t)

    def maybe_share_target_embed(self, target: Rwkv7sForCausalLM) -> None:
        if not self.has_own_embed_tokens:
            self.model.embed_tokens = target.model.embed_tokens
            self.model.embedding_norm = target.model.embedding_norm
            self._shared_embedding_model = ref(target.model)

    def combine_hidden_states(self, hidden_states: torch.Tensor) -> torch.Tensor:
        chunks = hidden_states.split(self.config.target_hidden_size, dim=-1)
        return self.model.fc(
            torch.cat(
                [
                    norm(chunk.to(norm.weight.dtype))
                    for norm, chunk in zip(self.model.fc_norm, chunks, strict=True)
                ],
                dim=-1,
            )
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = self.lm_head(hidden_states).float()
        expanded = logits.new_full(
            (logits.shape[0], self.config.vocab_size), -torch.inf
        )
        return expanded.index_copy_(1, self._target_vocab_ids, logits)

    def get_top_tokens(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self._target_vocab_ids[greedy_argmax(self.lm_head(hidden_states))]

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        if layers != self.get_eagle3_default_aux_hidden_state_layers():
            raise ValueError(
                "The draft projection is tied to its configured target layers"
            )

    def get_eagle3_default_aux_hidden_state_layers(self) -> tuple[int, ...]:
        return tuple(self.config.eagle_aux_hidden_state_layer_ids)

    def prepare_metadata(
        self,
        metadata: RwkvAttentionMetadata,
        seq_accepted_lens: torch.Tensor | None = None,
    ) -> object:
        if metadata.is_live:
            layout = dict(
                token_capacity=metadata.token_capacity,
                sequence_capacity=metadata.sequence_capacity,
                max_seqlen_capacity=metadata.max_seqlen_capacity,
                num_active_tokens=metadata.num_active_tokens,
                num_active_sequences=metadata.num_active_sequences,
            )
        else:
            layout = dict(
                total_tokens=metadata.token_capacity, max_seqlen=metadata.max_seqlen
            )
        return _load_flashrwkv2().prepare_tmix_wkv7_recurrent_metadata(
            metadata.cu_seqlens,
            metadata.state_indices,
            state_pool_size=2 * self.max_num_reqs,
            seq_accepted_lens=seq_accepted_lens,
            **layout,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        *,
        metadata: RwkvAttentionMetadata,
        seq_accepted_lens: torch.Tensor | None = None,
        is_decode: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del positions
        flashrwkv2 = _load_flashrwkv2()
        state = self.decode_state if is_decode else self.persistent_state
        if metadata.validated_metadata is None:
            metadata.validated_metadata = self.prepare_metadata(
                metadata, seq_accepted_lens
            )
        rosa_ids = flashrwkv2.infer_cmix_rosa_forward_varlen(
            input_ids,
            state=self.rosa_state,
            cu_seqlens=metadata.cu_seqlens,
            state_indices=metadata.state_indices,
            max_seqlen=metadata.max_seqlen,
            validated_metadata=metadata.validated_metadata,
        )
        embeds = self.model.embed_tokens(input_ids)
        shared = self._shared_embedding_model
        folded = (
            self._own_embedding_norm_folded
            if shared is None
            else shared()._embedding_norm_folded
        )
        if not folded:
            embeds = flashrwkv2.infer_embedding_ln0_forward_varlen(
                embeds,
                self.model.embedding_norm.weight,
                self.model.embedding_norm.bias,
                eps=self.model.embedding_norm.eps,
            )
        hidden_states = hidden_states + self.model.eh_proj(
            torch.cat(
                (self.model.norm_e(embeds), self.model.norm_h(hidden_states)), dim=-1
            )
        )
        feedback = self.model.layers[0](
            hidden_states, input_ids, rosa_ids, state, metadata
        )
        return self.model.norm(feedback), feedback
