# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from itertools import islice
from typing import Any

import torch
from torch import nn

from irwkv.config import IrwkvConfig
from irwkv.config.model import get_rwkv7s_expert_lora_rank
from irwkv.distributed import get_pp_group
from irwkv.model_executor.layers.fused_moe import fused_moe
from irwkv.model_executor.utils import set_weight_attrs
from irwkv.sequence import IntermediateTensors
from irwkv.utils.math_utils import round_up
from irwkv.v1.attention.backends.rwkv_attn import (
    RwkvAttentionMetadata,
    get_rwkv_metadata,
)

from .interfaces import SupportsEagle3
from .rwkv import (
    RwkvDecoderLayer,
    RwkvForCausalLM,
    RwkvFp8Linear,
    RwkvModel,
    RwkvStateLayer,
    _load_flashrwkv2,
    _load_quantized_scale,
    _register_fp8_weight,
    _use_fp8_dense,
)
from .utils import extract_layer_index, make_empty_intermediate_tensors_factory


class Rwkv7sStateLayer(RwkvStateLayer):
    def __init__(
        self, irwkv_config: IrwkvConfig, num_local_layers: int, prefix: str
    ) -> None:
        super().__init__(irwkv_config, num_local_layers, prefix)
        self._rosa_eager_tickets: dict[tuple[int, int, int], tuple[tuple, object]] = {}
        self.num_speculative_blocks = irwkv_config.num_speculative_tokens
        self.max_num_reqs = irwkv_config.scheduler_config.max_num_seqs
        self.rosa_state = _load_flashrwkv2().prepare_cmix_rosa_state(
            2 * self.max_num_reqs,
            irwkv_config.model_config.max_model_len + self.num_speculative_blocks + 2,
            device=irwkv_config.device_config.device,
        )

    def clear_kv_cache(self) -> None:
        super().clear_kv_cache()
        self.rosa_state.lengths.zero_()
        self._rosa_eager_tickets.clear()

    def _prepare_rosa_ticket(self, metadata: RwkvAttentionMetadata) -> object:
        flashrwkv2 = _load_flashrwkv2()
        slots = metadata.rosa_slot_indices
        assert slots is not None
        if metadata.is_live:
            return flashrwkv2.prepare_tmix_wkv7_recurrent_metadata(
                metadata.cu_seqlens,
                slots,
                state_pool_size=self.rosa_state.lengths.numel(),
                token_capacity=metadata.token_capacity,
                sequence_capacity=metadata.sequence_capacity,
                max_seqlen_capacity=metadata.max_seqlen_capacity,
                num_active_tokens=metadata.num_active_tokens,
                num_active_sequences=metadata.num_active_sequences,
            )
        return flashrwkv2.prepare_tmix_wkv7_recurrent_metadata(
            metadata.cu_seqlens,
            slots,
            state_pool_size=self.rosa_state.lengths.numel(),
            total_tokens=metadata.token_capacity,
            max_seqlen=metadata.max_seqlen,
        )

    def warmup_live_metadata(self, metadata: RwkvAttentionMetadata) -> None:
        super().warmup_live_metadata(metadata)
        metadata.rosa_ticket = self._prepare_rosa_ticket(metadata)

    def _rosa_ticket(self, metadata: RwkvAttentionMetadata) -> object:
        descriptor = (
            metadata.sequence_capacity,
            metadata.token_capacity,
            metadata.max_seqlen_capacity,
        )
        if metadata.retain_ticket and torch.cuda.is_current_stream_capturing():
            # Replaying the graph must refresh the provider's metadata snapshots.
            ticket = self._prepare_rosa_ticket(metadata)
            self._live_graph_tickets.append(ticket)
            return ticket
        if metadata.rosa_ticket is not None:
            return metadata.rosa_ticket
        if metadata.rosa_live_layout is None:
            return self._prepare_rosa_ticket(metadata)

        # The provider snapshots values and binds the ticket to this CUDA stream.
        # Reuse an eager ticket only while its inputs and layout are identical.
        queries, slots = metadata.rosa_live_layout
        key = (
            id(metadata.cu_seqlens),
            id(metadata.rosa_slot_indices),
            torch.cuda.current_stream(metadata.cu_seqlens.device),
            queries.numpy().tobytes(),
            slots.tobytes() if slots is not None else None,
        )
        cached = self._rosa_eager_tickets.get(descriptor)
        if cached is None or cached[0] != key:
            cached = (key, self._prepare_rosa_ticket(metadata))
            self._rosa_eager_tickets[descriptor] = cached
        return cached[1]

    def compute_rosa(
        self, input_ids: torch.Tensor, metadata: RwkvAttentionMetadata
    ) -> torch.Tensor:
        flashrwkv2 = _load_flashrwkv2()
        ticket = self._rosa_ticket(metadata)
        slots = metadata.rosa_slot_indices
        return flashrwkv2.infer_cmix_rosa_forward_varlen(
            input_ids,
            state=self.rosa_state,
            cu_seqlens=metadata.cu_seqlens,
            state_indices=slots,
            max_seqlen=metadata.max_seqlen,
            validated_metadata=ticket,
            commit=self.num_speculative_blocks == 0,
        )


class Rwkv7sMLP(nn.Module):
    def __init__(self, hidden: int, intermediate: int, *, fp8: bool = False) -> None:
        super().__init__()
        self.fp8 = fp8
        if fp8:
            self.up_proj = RwkvFp8Linear(hidden, intermediate)
            self.down_proj = RwkvFp8Linear(intermediate, hidden)
        else:
            self.up_proj = nn.Linear(hidden, intermediate, bias=False)
            self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.fp8:
            return self.down_proj(self.up_proj(hidden_states).relu().square())
        return _load_flashrwkv2().pretrain_cmix_shared_experts_bf16(
            hidden_states, self.up_proj.weight, self.down_proj.weight
        )


class Rwkv7sTopkRouter(nn.Module):
    def __init__(self, config: Any) -> None:
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.routed_scaling_factor = config.routed_scaling_factor
        self.norm_topk_prob = config.norm_topk_prob
        self.weight = nn.Parameter(
            torch.empty(config.num_experts, config.hidden_size, dtype=torch.float32)
        )
        self.register_buffer(
            "e_score_correction_bias",
            torch.zeros(config.num_experts, dtype=torch.float32),
        )


class Rwkv7sExperts(nn.Module):
    up_proj: nn.Parameter
    down_proj: nn.Parameter
    routed_experts: torch.Tensor | None = None

    def __init__(self, config: Any, *, precision: str = "bf16") -> None:
        super().__init__()
        experts = config.num_experts
        hidden = config.hidden_size
        intermediate = config.moe_intermediate_size
        self.precision = precision
        self.native_nvfp4_lora = getattr(config, "native_nvfp4_lora", False) is True
        self.expert_weight_only = getattr(config, "expert_weight_only", False) is True
        rank = get_rwkv7s_expert_lora_rank(config)
        scale = getattr(config, "expert_lora_scale", 1.0)
        if self.native_nvfp4_lora and (not rank or self.expert_weight_only):
            raise ValueError(
                "native_nvfp4_lora needs adapters and expert_weight_only=False"
            )
        if self.native_nvfp4_lora and (hidden % 128 or intermediate % 128):
            raise ValueError(
                "native_nvfp4_lora requires hidden_size and moe_intermediate_size "
                "to be multiples of 128"
            )
        if rank:
            if not (self.expert_weight_only or self.native_nvfp4_lora):
                raise ValueError(
                    "expert_lora_rank requires expert_weight_only=True "
                    "or native_nvfp4_lora=True"
                )
            if not (
                type(scale) in (int, float)
                and abs(scale) <= torch.finfo(torch.float32).max
            ):
                raise ValueError("expert_lora_scale must be a finite FP32 number")
        self.expert_lora_scale = scale
        factor_dtype = torch.float32 if self.native_nvfp4_lora else torch.bfloat16
        # Consume each projection before the transfer buffer is reused.
        self._load_weights_in_place = True
        for name, rows, cols in (
            ("up_proj", intermediate, hidden),
            ("down_proj", hidden, intermediate),
        ):
            if rank:
                for suffix, shape in (("a", (rank, cols)), ("b", (rows, rank))):
                    factor = nn.Parameter(
                        torch.zeros(experts, *shape, dtype=factor_dtype),
                        requires_grad=False,
                    )
                    set_weight_attrs(factor, {"dummy_weight_value": 0.0})
                    self.register_parameter(f"{name}_lora_{suffix}", factor)
            if precision == "fp8":
                _register_fp8_weight(self, name, (experts, rows, cols), per_expert=True)
            elif precision == "nvfp4":
                self.register_parameter(
                    name,
                    nn.Parameter(
                        torch.empty(experts, rows, cols // 2, dtype=torch.uint8),
                        requires_grad=False,
                    ),
                )
                # FlashInfer stores block scales in complete 128x4 tiles.
                scale = torch.empty(
                    experts,
                    round_up(rows, 128),
                    round_up(cols // 16, 4),
                    dtype=torch.float8_e4m3fn,
                )
                global_scale = torch.empty(experts, dtype=torch.float32)
                for suffix, buffer in (
                    ("_scale", scale),
                    ("_global_scale", global_scale),
                ):
                    set_weight_attrs(
                        buffer,
                        {
                            "weight_loader": _load_quantized_scale,
                            "dummy_weight_value": 1.0,
                        },
                    )
                    self.register_buffer(f"{name}{suffix}", buffer)
            else:
                if self.expert_weight_only:
                    # Expose the checkpoint shape over cuTile's native storage.
                    weight = torch.empty(
                        (experts, cols, rows), dtype=torch.bfloat16
                    ).transpose(1, 2)
                else:
                    weight = torch.empty(experts, rows, cols, dtype=torch.bfloat16)
                self.register_parameter(name, nn.Parameter(weight))

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> torch.Tensor:
        if self.routed_experts is not None:
            self.routed_experts[: topk_ids.shape[0]].copy_(topk_ids)
        return fused_moe(
            hidden_states,
            self.up_proj,
            self.down_proj,
            topk_weights,
            topk_ids,
            precision=self.precision,
            expert_weight_only=self.expert_weight_only
            or (self.native_nvfp4_lora and self.precision == "fp8"),
            native_nvfp4_lora=self.native_nvfp4_lora,
            up_scale=getattr(self, "up_proj_scale", None),
            down_scale=getattr(self, "down_proj_scale", None),
            up_global_scale=getattr(self, "up_proj_global_scale", None),
            down_global_scale=getattr(self, "down_proj_global_scale", None),
            up_proj_lora_a=getattr(self, "up_proj_lora_a", None),
            up_proj_lora_b=getattr(self, "up_proj_lora_b", None),
            down_proj_lora_a=getattr(self, "down_proj_lora_a", None),
            down_proj_lora_b=getattr(self, "down_proj_lora_b", None),
            expert_lora_scale=self.expert_lora_scale,
        )


class Rwkv7sFeedForward(nn.Module):
    def __init__(
        self, config: Any, prefix: str, *, quantization: str | None = None
    ) -> None:
        super().__init__()
        edge_layers = getattr(config, "low_precision_edge_layers", None)
        if edge_layers is None:
            checkpoint_quantization = getattr(config, "quantization_config", None) or {}
            edge_layers = checkpoint_quantization.get("edge_layers", 1)
        if type(edge_layers) is not int or edge_layers < 0:
            raise ValueError(
                "RWKV-7S low_precision_edge_layers must be a nonnegative integer."
            )

        precision = "fp8" if quantization in ("fp8", "nvfp4_mixed") else "bf16"
        if quantization == "nvfp4_mixed":
            layer_idx = extract_layer_index(prefix)
            if edge_layers <= layer_idx < config.num_hidden_layers - edge_layers:
                precision = "nvfp4"
        hidden, rank = config.hidden_size, config.deep_embed_dim
        self.x_k = nn.Parameter(torch.empty(hidden))
        self.gate = Rwkv7sTopkRouter(config)
        self.experts = Rwkv7sExperts(config, precision=precision)
        self.shared_experts = Rwkv7sMLP(
            hidden,
            config.shared_expert_intermediate_size,
            fp8=_use_fp8_dense(config, quantization),
        )
        self.s_emb = nn.Embedding(config.vocab_size, rank * rank)
        self.s1 = nn.Parameter(torch.empty(hidden, rank))
        self.s2 = nn.Parameter(torch.empty(rank, hidden))
        self.s0 = nn.Parameter(torch.empty(hidden))
        self.rosa_emb = nn.Embedding(config.vocab_size, config.rosa_dim)
        self.rosa_proj = nn.Linear(config.rosa_dim, hidden, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        layer_norm: nn.LayerNorm,
        feed_forward_shift: torch.Tensor,
        metadata: RwkvAttentionMetadata,
        input_ids: torch.Tensor,
        rosa_tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        flashrwkv2 = _load_flashrwkv2()
        summed, normed, mixed, weights, experts, _, _ = (
            flashrwkv2.infer_cmix_postnorm_tokenshift_forward_varlen(
                hidden_states,
                residual,
                layer_norm.weight,
                layer_norm.bias,
                self.x_k,
                self.gate.weight,
                self.gate.top_k,
                shift_state_pool=feed_forward_shift,
                cu_seqlens=metadata.cu_seqlens,
                state_indices=metadata.state_indices,
                e_score_correction_bias=self.gate.e_score_correction_bias,
                routed_scaling_factor=self.gate.routed_scaling_factor,
                norm_topk_prob=self.gate.norm_topk_prob,
                max_seqlen=metadata.max_seqlen,
                eps=layer_norm.eps,
                validated_metadata=metadata.validated_metadata,
            )
        )
        routed = self.experts(mixed, experts, weights)
        wide = routed.dtype == torch.float32
        output = flashrwkv2.infer_cmix_deepembed_rosa_forward_varlen(
            routed,
            self.shared_experts(mixed),
            normed=normed,
            input_ids=input_ids,
            s_emb=self.s_emb.weight,
            s1=self.s1,
            s2=self.s2,
            s0=self.s0,
            rosa_tokens=rosa_tokens,
            rosa_emb=self.rosa_emb.weight,
            rosa_proj=self.rosa_proj.weight,
            residual=summed if wide else None,
        )
        # The wide epilogue already added the residual.
        return output, summed.zero_() if wide else summed


class Rwkv7sDecoderLayer(RwkvDecoderLayer):
    feed_forward_cls = Rwkv7sFeedForward

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        v_first: torch.Tensor | None,
        state: tuple[torch.Tensor, object, torch.Tensor] | None,
        metadata: RwkvAttentionMetadata | None,
        state_dtype: torch.dtype,
        input_ids: torch.Tensor | None = None,
        rosa_tokens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if metadata is None:
            # The profile run has no cache allocation yet.
            mixed, value = self.linear_attn.profile_forward(
                hidden_states.to(self.mlp.x_k.dtype)
            )
            scores, routes = (mixed.float() @ self.mlp.gate.weight.T).topk(
                self.mlp.gate.top_k
            )
            hidden_states = self.mlp.experts(mixed, routes, scores.sigmoid())
            return (
                (hidden_states + self.mlp.shared_experts(mixed)).to(residual.dtype),
                residual,
                value,
            )

        assert state is not None and input_ids is not None and rosa_tokens is not None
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
            attention_output.to(residual.dtype),
            self.post_attention_layernorm,
            feed_forward_shift,
            metadata,
            input_ids,
            rosa_tokens,
        )
        return hidden_states, residual, v_first


class Rwkv7sModel(RwkvModel):
    architecture_version = "rwkv7s"
    decoder_layer_cls = Rwkv7sDecoderLayer
    state_layer_cls = Rwkv7sStateLayer

    def __init__(self, *, irwkv_config: IrwkvConfig, prefix: str) -> None:
        super().__init__(irwkv_config=irwkv_config, prefix=prefix)
        self.loop_gate = nn.Parameter(
            torch.zeros(self.config.hidden_size, dtype=torch.float32)
        )
        self.set_aux_hidden_state_layers(())

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        self.aux_hidden_state_layers = layers
        self.native_nvfp4_lora = (
            getattr(self.config, "native_nvfp4_lora", False) is True
        )
        keys = [
            "hidden_states",
            "residual",
            "v_first",
            "prelude_hidden",
            *(f"aux_{i}" for i in dict.fromkeys(layers)),
        ]
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            keys,
            self.config.hidden_size,
            fp32_keys={key for key in keys if key != "v_first"}
            if self.native_nvfp4_lora
            else None,
        )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        if get_pp_group().is_first_rank:
            hidden_states = self._embed(input_ids, inputs_embeds)
            if self.native_nvfp4_lora:
                hidden_states = hidden_states.float()
            residual = torch.zeros_like(hidden_states)
            v_first = None
            prelude_hidden = hidden_states
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]
            v_first = intermediate_tensors["v_first"]
            prelude_hidden = intermediate_tensors["prelude_hidden"]

        metadata = get_rwkv_metadata()
        rosa_tokens = None
        if metadata is not None:
            assert input_ids is not None
            if metadata.validated_metadata is None:
                metadata.validated_metadata = self.rwkv_state.prepare_metadata_ticket(
                    metadata
                )
            rosa_tokens = self.rwkv_state.compute_rosa(input_ids, metadata)

        aux_hidden_states = {}
        if not get_pp_group().is_first_rank:
            assert intermediate_tensors is not None
            aux_hidden_states = {
                idx: intermediate_tensors[f"aux_{idx}"]
                for idx in self.aux_hidden_state_layers
                if idx < self.start_layer
            }
        loop_start = self.config.loop_layer_index_start
        loop_mid = (loop_start + self.config.loop_layer_index_end) // 2
        output_layers = (loop_start - 1, loop_mid - 1, *self.aux_hidden_state_layers)
        for idx, layer in enumerate(
            islice(self.layers, self.start_layer, self.end_layer), self.start_layer
        ):
            state = (
                None
                if metadata is None
                else self.rwkv_state.get_layer_state(idx - self.start_layer)
            )
            hidden_states, residual, v_first = layer(
                hidden_states,
                residual,
                v_first,
                state,
                metadata,
                self.rwkv_state.state_dtype,
                input_ids,
                rosa_tokens,
            )
            if idx not in output_layers:
                continue

            # Use the residual stream dtype for both inputs to the loop gate.
            summed = hidden_states + residual
            if idx in self.aux_hidden_state_layers:
                aux_hidden_states[idx] = summed
            if idx == loop_start - 1:
                prelude_hidden = summed
            elif idx == loop_mid - 1:
                delta = summed.float() - prelude_hidden.float()
                # The next fused post-norm adds the gated update to the prelude.
                hidden_states = (delta * self.loop_gate).to(prelude_hidden.dtype)
                residual = prelude_hidden
                del summed, delta

        if not get_pp_group().is_last_rank:
            return IntermediateTensors(
                {
                    "hidden_states": hidden_states,
                    "residual": residual,
                    "v_first": v_first,
                    "prelude_hidden": prelude_hidden,
                    **{
                        f"aux_{idx}": aux_hidden_states.get(idx, hidden_states)
                        for idx in self.aux_hidden_state_layers
                    },
                }
            )
        output = _load_flashrwkv2().infer_post_norm_output_forward_varlen(
            hidden_states,
            residual,
            self.norm.weight,
            self.norm.bias,
            eps=self.config.layer_norm_epsilon,
        )
        if self.aux_hidden_state_layers:
            return output, [aux_hidden_states[i] for i in self.aux_hidden_state_layers]
        return output


class Rwkv7sForCausalLM(RwkvForCausalLM, SupportsEagle3):
    model_cls = Rwkv7sModel
    requires_raw_input_tokens = True

    def init_routed_experts_capture(
        self, max_num_tokens: int, device: torch.device
    ) -> torch.Tensor:
        # Bind stable layer views before CUDA graph capture.
        buffer = torch.empty(
            (
                max_num_tokens,
                self.config.num_hidden_layers,
                self.config.num_experts_per_tok,
            ),
            dtype=torch.uint8 if self.config.num_experts <= 256 else torch.int16,
            device=device,
        )
        for idx, layer in enumerate(self.model.layers):
            layer.mlp.experts.routed_experts = buffer[:, idx]
        return buffer

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        if any(not 0 <= idx < self.config.num_hidden_layers for idx in layers):
            raise ValueError("EAGLE-3 auxiliary layer index is out of range")
        self.model.set_aux_hidden_state_layers(layers)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

    def get_eagle3_default_aux_hidden_state_layers(self) -> tuple[int, ...]:
        layers = self.config.num_hidden_layers
        return (layers // 3, 2 * layers // 3, layers - 1)
